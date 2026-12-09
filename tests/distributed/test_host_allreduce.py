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
"""HostMaxAllReduce and HierarchicalMaxAllReduce against gloo's
all_reduce(MAX). The hierarchical tests run several "hosts" on one machine by
giving the reducer a node of each rank."""

import errno
import json
import multiprocessing
import os
import platform
import random
import time
from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from vllm_torchtpu.distributed.host_allreduce import (
    HierarchicalMaxAllReduce,
    HostMaxAllReduce,
    make_max_allreduce,
    node_layout,
    usable,
)

LENGTH = 10
STEPS = 200
DEADLINE_S = 120

x86_only = pytest.mark.skipif(
    platform.machine() not in ("x86_64", "AMD64"), reason="x86-only reducer"
)


def _blocks() -> set[str]:
    return {p for p in os.listdir("/dev/shm") if p.startswith("vllm_tpu_dp_max_")}


def _run_ranks(target, world: int, init_file: str) -> None:
    """Run `target(rank, world, init_file)` in `world` spawned processes. A
    rank's exception exits it non-zero; then, or at the deadline, every rank
    still running is killed so none waits on a collective."""
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=target, args=(rank, world, init_file))
        for rank in range(world)
    ]
    for proc in procs:
        proc.start()
    deadline = time.monotonic() + DEADLINE_S
    try:
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            if any(p.exitcode not in (None, 0) for p in procs):
                break
            time.sleep(0.05)
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
            proc.join()
    assert [proc.exitcode for proc in procs] == [0] * world


def _init(rank: int, world: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world
    )


def _check_against_gloo(group: dist.ProcessGroup, reduce, seed: int) -> None:
    rng = random.Random(seed)
    sent, got = [], []
    for _ in range(STEPS):
        values = torch.tensor(
            [rng.randint(-(10**12), 10**12) for _ in range(LENGTH)],
            dtype=torch.int64,
        )
        if rng.random() < 0.2:  # ranks arrive out of step
            time.sleep(rng.random() * 2e-3)
        sent.append(values)
        got.append(reduce(values))
    # Checked once at the end, so the steps above ran without a resync.
    expected = torch.stack(sent)
    dist.all_reduce(expected, op=dist.ReduceOp.MAX, group=group)
    assert torch.equal(torch.stack(got), expected)


# --- HostMaxAllReduce (one host) -------------------------------------------


def _whole_world_worker(rank: int, world: int, init_file: str) -> None:
    _init(rank, world, init_file)
    group = dist.new_group(backend="gloo")
    assert usable(group)
    _check_against_gloo(group, HostMaxAllReduce(group, LENGTH, 60), seed=rank)
    dist.destroy_process_group()


@x86_only
def test_host_max_allreduce_matches_gloo(tmp_path):
    before = _blocks()
    _run_ranks(_whole_world_worker, 4, str(tmp_path / "init"))
    # Only blocks this test's ranks created count: another process on the host
    # may hold its own.
    assert not _blocks() - before


def _subgroup_worker(rank: int, world: int, init_file: str) -> None:
    _init(rank, world, init_file)
    # Like the DP groups under TP=2: group [1, 3]'s rank 0 is global rank 1.
    groups = [dist.new_group([0, 2], backend="gloo")]
    groups.append(dist.new_group([1, 3], backend="gloo"))
    group = groups[rank % 2]
    _check_against_gloo(group, HostMaxAllReduce(group, LENGTH, 60), seed=rank)
    dist.destroy_process_group()


@x86_only
def test_subgroups_whose_rank_0_is_not_global_rank_0(tmp_path):
    before = _blocks()
    _run_ranks(_subgroup_worker, 4, str(tmp_path / "init"))
    assert not _blocks() - before


def _setup_failure_worker(rank: int, world: int, init_file: str) -> None:
    """Rank 0 cannot size the block, or rank 1 cannot map it (see FAILURES)."""
    _init(rank, world, init_file)
    group = dist.new_group(backend="gloo")
    failing_rank, target = FAILURES[os.environ["HOST_ALLREDUCE_FAILURE"]]
    error = OSError(errno.ENOSPC, "No space left on device")
    fail = (
        patch(target, side_effect=error, create=True)
        if rank == failing_rank
        else nullcontext()
    )
    with fail, pytest.raises(RuntimeError, match="/dev/shm"):
        HostMaxAllReduce(group, 2, timeout_s=10)
    dist.destroy_process_group()


FAILURES = {
    "create": (0, "os.ftruncate"),
    "map": (1, "vllm_torchtpu.distributed.host_allreduce.open"),
}


@x86_only
@pytest.mark.parametrize("failure", list(FAILURES))
def test_a_failed_setup_fails_every_rank_and_leaves_no_file(
    tmp_path, monkeypatch, failure
):
    monkeypatch.setenv("HOST_ALLREDUCE_FAILURE", failure)
    before = _blocks()
    _run_ranks(_setup_failure_worker, 2, str(tmp_path / "init"))
    assert not _blocks() - before


@pytest.mark.parametrize(
    ("same_node", "machine", "expected"),
    [
        ([True, True], "x86_64", True),
        ([True, False], "x86_64", False),
        ([True, True], "aarch64", False),
    ],
)
def test_usable_needs_one_x86_host(monkeypatch, same_node, machine, expected):
    import vllm.distributed.parallel_state as parallel_state

    monkeypatch.setattr(
        parallel_state, "in_the_same_node_as", lambda group, source_rank: same_node
    )
    monkeypatch.setattr(platform, "machine", lambda: machine)
    assert usable(None) is expected


def _timeout_worker(rank: int, world: int, init_file: str) -> None:
    _init(rank, world, init_file)
    group = dist.new_group(backend="gloo")
    reduce = HostMaxAllReduce(group, 2, timeout_s=0.5)
    if rank == 0:  # rank 1 never publishes its step
        with pytest.raises(TimeoutError, match="rank 1"):
            reduce(torch.zeros(2, dtype=torch.int64))
    # Rank 1 waits here for rank 0's timeout (a CPU tensor, so no accelerator).
    dist.all_reduce(torch.zeros(1), group=group)
    dist.destroy_process_group()


@x86_only
def test_a_rank_that_never_publishes_times_out(tmp_path):
    _run_ranks(_timeout_worker, 2, str(tmp_path / "init"))


# --- HierarchicalMaxAllReduce (several hosts) -------------------------------


def _hier_worker(rank: int, world: int, init_file: str) -> None:
    """NODES (json, per group rank) groups the ranks into "hosts"; TP=2 runs
    two DP groups, [0, 2, ...] and [1, 3, ...], as under TP=2."""
    _init(rank, world, init_file)
    nodes = json.loads(os.environ["HIER_NODES"])
    tp = int(os.environ["HIER_TP"])
    groups = [
        dist.new_group(list(range(i, world, tp)), backend="gloo") for i in range(tp)
    ]
    group = groups[rank % tp]
    reduce, how = make_max_allreduce(group, LENGTH, 60, node_of_rank=nodes)
    assert isinstance(reduce, HierarchicalMaxAllReduce), how
    assert f"between {len(set(nodes))} host leaders" in how
    _check_against_gloo(group, reduce, seed=rank)
    dist.destroy_process_group()


@x86_only
@pytest.mark.parametrize(
    ("nodes", "tp"),
    [
        ([0, 0, 1, 1], 1),  # two hosts of two
        ([0, 0, 0, 1, 1, 1], 1),  # two hosts of three
        ([0, 1, 1, 1], 1),  # a host whose only rank is its leader
        ([0, 0, 1, 1, 2, 2], 1),  # three hosts: a three-leader gloo group
        ([1, 1, 0, 0], 1),  # host names in any order
        ([0, 0, 1, 1], 2),  # two DP groups of four (TP=2), eight ranks
    ],
)
def test_hierarchical_matches_gloo(tmp_path, monkeypatch, nodes, tp):
    monkeypatch.setenv("HIER_NODES", json.dumps(nodes))
    monkeypatch.setenv("HIER_TP", str(tp))
    before = _blocks()
    _run_ranks(_hier_worker, len(nodes) * tp, str(tmp_path / "init"))
    assert not _blocks() - before


def _choice_worker(rank: int, world: int, init_file: str) -> None:
    _init(rank, world, init_file)
    group = dist.new_group(backend="gloo")
    expected = {
        "one": HostMaxAllReduce,
        "per-rank": type(None),
        "two": HierarchicalMaxAllReduce,
    }
    layouts = {"one": [0] * world, "per-rank": list(range(world)), "two": [0, 0, 1, 1]}
    for name, nodes in layouts.items():
        reduce, how = make_max_allreduce(group, LENGTH, 60, node_of_rank=nodes)
        assert isinstance(reduce, expected[name]), (name, how)
    # The real host names: every spawned rank is on this host.
    assert node_layout(group) == ([0] * world, True)
    dist.destroy_process_group()


@x86_only
def test_make_max_allreduce_picks_by_layout(tmp_path):
    before = _blocks()
    _run_ranks(_choice_worker, 4, str(tmp_path / "init"))
    assert not _blocks() - before


def _hier_failure_worker(rank: int, world: int, init_file: str) -> None:
    """Host 1's leader (rank 2) cannot size its block."""
    _init(rank, world, init_file)
    group = dist.new_group(backend="gloo")
    error = OSError(errno.ENOSPC, "No space left on device")
    fail = (
        patch("os.ftruncate", side_effect=error) if rank == 2 else nullcontext()
    )
    with fail, pytest.raises(RuntimeError, match="/dev/shm"):
        HierarchicalMaxAllReduce(group, 2, 10, nodes=[0, 0, 1, 1])
    dist.destroy_process_group()


@x86_only
def test_hierarchical_failed_setup_fails_every_rank_and_leaves_no_file(tmp_path):
    before = _blocks()
    _run_ranks(_hier_failure_worker, 4, str(tmp_path / "init"))
    assert not _blocks() - before


def _hier_timeout_worker(rank: int, world: int, init_file: str) -> None:
    """Host 0 = ranks 0, 1. Leader 0 times out on rank 1, which never calls;
    rank 3 (host 1) times out on its leader, rank 2, which never calls."""
    _init(rank, world, init_file)
    group = dist.new_group(backend="gloo")
    reduce = HierarchicalMaxAllReduce(group, 2, 0.5, nodes=[0, 0, 1, 1])
    if rank == 0:
        with pytest.raises(TimeoutError, match="host-local rank 1"):
            reduce(torch.zeros(2, dtype=torch.int64))
    if rank == 3:
        with pytest.raises(TimeoutError, match="leader did not publish"):
            reduce(torch.zeros(2, dtype=torch.int64))
    dist.all_reduce(torch.zeros(1), group=group)
    dist.destroy_process_group()


@x86_only
def test_hierarchical_missing_ranks_time_out(tmp_path):
    _run_ranks(_hier_timeout_worker, 4, str(tmp_path / "init"))
