# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Element-wise max of a short int64 vector across a DP group's CPU ranks.

The EP-DP lockstep runs one all-reduce of a handful of integers per engine step
(`TPUModelRunner._dp_coordinated_step`). Over vLLM's gloo CPU group that is a
ring of TCP exchanges on the serving thread of every rank, ahead of the step's
first device program.

`HostMaxAllReduce` (from vllm-torchtpu PR #4156) serves a group whose ranks
share one host: each rank writes its vector into its own row of a shared memory
block and reads every other row.

`HierarchicalMaxAllReduce` serves a group spread over several hosts: the ranks
of each host meet in that host's shared memory block, the first rank of each
host (its leader) all-reduces the host's max with the other leaders over a
gloo group of the leaders only, and publishes the result in the block for the
host's other ranks. A step then costs one leader exchange (two ranks on a
two-host slice) instead of a ring over every rank.

Rows are double-buffered by step parity: a rank can only start step g + 2 once
every rank has written step g + 1, which each did after reading step g (and, in
the hierarchical block, after reading the leader's result of step g). A writer
publishes its step after its values and readers load the step first; that
order holds without fences only under x86's store and load ordering, so other
CPUs keep the gloo path (`usable`).
"""

from __future__ import annotations

import contextlib
import mmap
import os
import platform
import socket
import tempfile
import time
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.distributed as dist

_SPIN_S = 1e-3
_SLEEP_S = 50e-6


def _x86() -> bool:
    return platform.machine() in ("x86_64", "AMD64")


def usable(group: dist.ProcessGroup) -> bool:
    """Whether every rank of the (CPU) group can map this host's shared memory,
    on a CPU whose memory order the protocol relies on. Collective."""
    from vllm.distributed.parallel_state import in_the_same_node_as

    same_node = all(in_the_same_node_as(group, source_rank=0))
    # Every rank sees the same machine type, because they share one host.
    return same_node and _x86()


def node_layout(
    group: dist.ProcessGroup, node_of_rank: Sequence[int] | None = None
) -> tuple[list[int], bool]:
    """(node index of each group rank, whether every rank runs on x86).

    Nodes are numbered in order of their lowest group rank. `node_of_rank`
    replaces the host names (tests run several "hosts" on one machine).
    Collective."""
    world = dist.get_world_size(group)
    mine = (socket.gethostname(), _x86())
    every: list[tuple[str, bool] | None] = [None] * world
    dist.all_gather_object(every, mine, group=group)
    keys: Sequence[object] = (
        node_of_rank if node_of_rank is not None else [e[0] for e in every]  # type: ignore[index]
    )
    assert len(keys) == world
    index: dict[object, int] = {}
    nodes = [index.setdefault(k, len(index)) for k in keys]
    return nodes, all(e[1] for e in every)  # type: ignore[index]


def _create_block(nbytes: int) -> tuple[str | None, str | None]:
    """(path, None) for a new zero-filled `nbytes` file in /dev/shm, or
    (None, error) with nothing left behind."""
    fd, path = None, None
    try:
        fd, path = tempfile.mkstemp(prefix="vllm_tpu_dp_max_", dir="/dev/shm")
        os.ftruncate(fd, nbytes)
        return path, None
    except OSError as e:
        if path is not None:
            with contextlib.suppress(OSError):
                os.unlink(path)
        return None, repr(e)
    finally:
        if fd is not None:
            os.close(fd)


def _map_block(path: str, nbytes: int) -> tuple[mmap.mmap | None, str | None]:
    try:
        with open(path, "r+b") as f:
            return mmap.mmap(f.fileno(), nbytes), None
    except OSError as e:
        return None, repr(e)


def _wait(ready: Callable[[], bool], timeout_s: float, what: Callable[[], str]) -> None:
    """Poll `ready`: yield the CPU (and the GIL) for the usual skew between
    ranks' steps, then sleep between polls so a long stall elsewhere does not
    hold a core."""
    if ready():
        return
    start = time.monotonic()
    deadline = start + timeout_s
    while not ready():
        now = time.monotonic()
        if now > deadline:
            raise TimeoutError(f"{what()} within {timeout_s:.0f} s")
        if now - start < _SPIN_S:
            os.sched_yield()
        else:
            time.sleep(_SLEEP_S)


class HostMaxAllReduce:
    """`all_reduce(MAX)` of a fixed-length int64 vector over a one-host group."""

    def __init__(self, group: dist.ProcessGroup, length: int, timeout_s: float):
        self._rank = dist.get_rank(group)
        self._world = dist.get_world_size(group)
        self._length = length
        self._timeout_s = timeout_s
        # [parity, rank, step + values]; zero-filled, so step 0 is "not written".
        shape = (2, self._world, 1 + length)
        nbytes = int(np.prod(shape)) * 8
        # [path, error]: rank 0's failure reaches every rank at once.
        created: list[str | None] = [None, None]
        if self._rank == 0:
            created[0], created[1] = _create_block(nbytes)
        src = dist.get_global_rank(group, 0)
        dist.broadcast_object_list(created, src=src, group=group)
        path, error = created
        if error is not None:
            raise RuntimeError(
                f"DP rank 0 could not create a block in /dev/shm: {error}"
            )
        assert path is not None
        mapped, error = _map_block(path, nbytes)
        # Every rank has mapped the block, or failed to, before rank 0 unlinks
        # it, and every rank learns of any rank's failure.
        errors: list[str | None] = [None] * self._world
        try:
            dist.all_gather_object(errors, error, group=group)
        finally:
            if self._rank == 0:
                os.unlink(path)  # the mappings keep the block alive
        failed = {r: e for r, e in enumerate(errors) if e is not None}
        if failed:
            if mapped is not None:
                mapped.close()
            raise RuntimeError(f"DP ranks could not map the /dev/shm block: {failed}")
        assert mapped is not None
        self._mmap = mapped
        self._rows = np.ndarray(shape, dtype=np.int64, buffer=self._mmap)
        self._step = 0

    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        """The element-wise max of `values` over the group, as a new tensor."""
        assert values.dtype == torch.int64 and values.shape == (self._length,)
        self._step += 1
        step = self._step
        rows = self._rows[step % 2]
        mine = rows[self._rank]
        mine[1:] = values.numpy()
        mine[0] = step  # publish after the values
        for r in range(self._world):
            _wait(
                lambda r=r: rows[r, 0] == step,
                self._timeout_s,
                lambda r=r: f"DP rank {r} did not publish step {step}",
            )
        return torch.from_numpy(rows[:, 1:].max(axis=0))


class HierarchicalMaxAllReduce:
    """`all_reduce(MAX)` of a fixed-length int64 vector over a multi-host group:
    shared memory within each host, gloo between the hosts' leaders."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        length: int,
        timeout_s: float,
        nodes: Sequence[int],
    ):
        from datetime import timedelta

        rank = dist.get_rank(group)
        world = dist.get_world_size(group)
        assert len(nodes) == world
        self._length = length
        self._timeout_s = timeout_s
        node = nodes[rank]
        local = [r for r in range(world) if nodes[r] == node]
        self._local_index = local.index(rank)
        self._local_world = len(local)
        self._is_leader = self._local_index == 0
        num_nodes = len(set(nodes))
        leaders = sorted(min(r for r in range(world) if nodes[r] == n)
                         for n in set(nodes))
        # [parity, local rank | result, step + values]; zero-filled, so step 0
        # is "not written". Row `local_world` holds the leader's result.
        shape = (2, self._local_world + 1, 1 + length)
        nbytes = int(np.prod(shape)) * 8

        # Each leader creates its host's block; every rank learns every
        # leader's (path, error) in one collective over the whole group.
        created: tuple[str | None, str | None] = (None, None)
        if self._is_leader:
            created = _create_block(nbytes)
        every: list[tuple[str | None, str | None] | None] = [None] * world
        dist.all_gather_object(every, created, group=group)
        create_errors = {
            r: every[r][1] for r in leaders if every[r][1] is not None  # type: ignore[index]
        }
        if create_errors:
            for r in leaders:  # blocks other leaders did create
                if r == rank and every[r][0] is not None:  # type: ignore[index]
                    with contextlib.suppress(OSError):
                        os.unlink(every[r][0])  # type: ignore[index, arg-type]
            raise RuntimeError(
                f"DP host leaders could not create a block in /dev/shm: {create_errors}"
            )
        path = every[local[0]][0]  # type: ignore[index]
        assert path is not None
        mapped, error = _map_block(path, nbytes)
        errors: list[str | None] = [None] * world
        try:
            dist.all_gather_object(errors, error, group=group)
        finally:
            if self._is_leader:
                os.unlink(path)  # the mappings keep the block alive
        failed = {r: e for r, e in enumerate(errors) if e is not None}
        if failed:
            if mapped is not None:
                mapped.close()
            raise RuntimeError(f"DP ranks could not map their /dev/shm block: {failed}")
        assert mapped is not None
        self._mmap = mapped
        self._rows = np.ndarray(shape, dtype=np.int64, buffer=self._mmap)

        # The leaders' gloo group: only its members call new_group.
        self._leader_group: dist.ProcessGroup | None = None
        if self._is_leader and num_nodes > 1:
            self._leader_group = dist.new_group(
                ranks=[dist.get_global_rank(group, r) for r in leaders],
                backend="gloo",
                timeout=timedelta(seconds=timeout_s),
                use_local_synchronization=True,
            )
        self._step = 0

    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        """The element-wise max of `values` over the group, as a new tensor."""
        assert values.dtype == torch.int64 and values.shape == (self._length,)
        self._step += 1
        step = self._step
        rows = self._rows[step % 2]
        result = rows[self._local_world]
        if not self._is_leader:
            mine = rows[self._local_index]
            mine[1:] = values.numpy()
            mine[0] = step  # publish after the values
            _wait(
                lambda: result[0] == step,
                self._timeout_s,
                lambda: f"DP host leader did not publish the result of step {step}",
            )
            return torch.from_numpy(result[1:].copy())
        for r in range(1, self._local_world):
            _wait(
                lambda r=r: rows[r, 0] == step,
                self._timeout_s,
                lambda r=r: f"DP host-local rank {r} did not publish step {step}",
            )
        host_max = np.maximum(values.numpy(), rows[1 : self._local_world, 1:].max(axis=0)) \
            if self._local_world > 1 else values.numpy().copy()
        out = torch.from_numpy(np.ascontiguousarray(host_max))
        if self._leader_group is not None:
            dist.all_reduce(out, op=dist.ReduceOp.MAX, group=self._leader_group)
        result[1:] = out.numpy()
        result[0] = step  # publish after the values
        return out


def make_max_allreduce(
    group: dist.ProcessGroup,
    length: int,
    timeout_s: float,
    node_of_rank: Sequence[int] | None = None,
) -> tuple[Callable[[torch.Tensor], torch.Tensor] | None, str]:
    """A shared-memory reducer for the group and a description, or (None,
    reason) when gloo should stay. Collective over the group."""
    nodes, x86 = node_layout(group, node_of_rank)
    if not x86:
        return None, "gloo (not every rank is on x86)"
    num_nodes = len(set(nodes))
    world = dist.get_world_size(group)
    if num_nodes == 1:
        return HostMaxAllReduce(group, length, timeout_s), "shared memory (one host)"
    if num_nodes == world:
        return None, "gloo (one rank per host)"
    return (
        HierarchicalMaxAllReduce(group, length, timeout_s, nodes),
        f"shared memory per host + gloo between {num_nodes} host leaders",
    )
