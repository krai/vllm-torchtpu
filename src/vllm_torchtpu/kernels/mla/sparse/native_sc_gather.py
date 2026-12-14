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
"""Combined native-SparseCore NOPE/ROPE gather for GLM-5.2.

Supports both the unified 576B (`uint32[pages, page_size * 9 // 8, 128]`,
`rope_cache=None`) and legacy split (`nope_cache`, `rope_cache`) SparseCore
cache layouts, as well as standard 4-token/row (`s128`) and packed 8-token/row
(`p64_128w`) ROPE output formats.

On generation-7 TPUs with `ring_slots >= 2`, uses a compact hand-rolled
128-row/step merged-sync strided ring (`_sring_kernel`, ~355 VLIW bundles,
one `sfence.stream.hbm` per 128 rows, wait-before-start full-duplex overlap,
zero VMEM NOPE copy, `sem=None` on push streams). Falls back cleanly to
`emit_pipeline` (`_kernel`) for tiny chunks (`T < 4`) or non-v7 hardware.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

NUM_CORES = 2
NUM_SUBCORES = 16
NUM_LANES = 16
ROPE_PACKING = 4
ROPE_PACKING_P64 = 8
QUADS_PER_ATOM = 16
OCCURRENCES_PER_ATOM = QUADS_PER_ATOM * ROPE_PACKING
ROPE_WORDS = 32  # max words per rope token (128B padded view)
UNIFIED_TOKEN_WORDS = 144  # 128 NOPE words (512B) + 16 ROPE words (64B)
UNIFIED_ROPE_WORDS = 16


def _delta_swap(x, y, shift, mask):
    tmp = jnp.bitwise_and(jnp.bitwise_xor(jnp.right_shift(x, shift), y), mask)
    return (
        jnp.bitwise_xor(x, jnp.left_shift(tmp, shift)),
        jnp.bitwise_xor(y, tmp),
    )


def transpose_quad(data: list[Any]) -> list[Any]:
    """Four tokens' banded words -> four bands of token-interleaved words.

    In: `data[t]` word `w` byte `b` is token `t`'s byte `b * n + w` (the
    `pack_tokens` banding, `n` words per token: 32 padded, 16 packed). Out:
    `data[b]` word `w` byte `t` is that same byte, which bitcasts to the
    four-token uint8 tile the TensorCore consumer reads. Pure jnp, so tests
    run it on CPU too.
    """
    data = list(data)
    low_16 = jnp.uint32(0x0000FFFF)
    low_byte_each_half = jnp.uint32(0x00FF00FF)
    data[0], data[2] = _delta_swap(data[0], data[2], 16, low_16)
    data[1], data[3] = _delta_swap(data[1], data[3], 16, low_16)
    data[0], data[1] = _delta_swap(data[0], data[1], 8, low_byte_each_half)
    data[2], data[3] = _delta_swap(data[2], data[3], 8, low_byte_each_half)
    return data


def _load_live_counts(live_hbm_ref: Any, live_vmem_ref: Any, live_sem_ref: Any):
    """Returns two i32 scalars broadcast into `live_hbm_ref` (`i32[2 * NUM_LANES]`).

    On SparseCore a scalar load is legal only from SMEM and SMEM only at rank 0
    (`jax/_src/pallas/mosaic/sc_lowering.py`), so the vector is DMA'd into VMEM
    and lane 0 of each half extracted (`valid_ref[pl.ds(0, 16)][0]`).
    """
    cp = pltpu.make_async_copy(live_hbm_ref, live_vmem_ref, live_sem_ref.at[0])
    cp.start()
    cp.wait()
    first = live_vmem_ref[pl.ds(0, NUM_LANES)][0]
    second = live_vmem_ref[pl.ds(NUM_LANES, NUM_LANES)][0]
    return first, second


def _rope_transpose_rolled(
    src_ref: Any,
    dst_ref: Any,
    *,
    col_off: int,
    step_rows: int,
    rope_words: int,
    pack_rope_p64: bool,
    zero_tail: bool,
):
    """Compact `lax.fori_loop` ROPE transpose keeping VLIW code size minimal."""
    if pack_rope_p64:
        assert rope_words == UNIFIED_ROPE_WORDS
        n_out_rows = step_rows // ROPE_PACKING_P64

        def _rt_p64(r, _):
            d0 = transpose_quad(
                [
                    src_ref[pl.ds((2 * r) * ROPE_PACKING + sl, 1), pl.ds(col_off, 16)]
                    for sl in range(ROPE_PACKING)
                ]
            )
            d1 = transpose_quad(
                [
                    src_ref[
                        pl.ds((2 * r + 1) * ROPE_PACKING + sl, 1), pl.ds(col_off, 16)
                    ]
                    for sl in range(ROPE_PACKING)
                ]
            )
            for band in range(ROPE_PACKING):
                dst_ref[pl.ds(r, 1), pl.ds(band * 16, 16)] = d0[band]
                dst_ref[pl.ds(r, 1), pl.ds(64 + band * 16, 16)] = d1[band]
            return 0

        lax.fori_loop(0, n_out_rows, _rt_p64, 0)
        return

    n_out_rows = step_rows // ROPE_PACKING

    def _rt_s128(row, _):
        d = transpose_quad(
            [
                src_ref[pl.ds(row * ROPE_PACKING + sl, 1), pl.ds(col_off, rope_words)]
                for sl in range(ROPE_PACKING)
            ]
        )
        for band in range(ROPE_PACKING):
            dst_ref[pl.ds(row, 1), pl.ds(band * rope_words, rope_words)] = d[band]
        if zero_tail and ROPE_PACKING * rope_words < 128:
            z = jnp.zeros((1, rope_words), jnp.uint32)
            for band in range(ROPE_PACKING, 128 // rope_words):
                dst_ref[pl.ds(row, 1), pl.ds(band * rope_words, rope_words)] = z
        return 0

    lax.fori_loop(0, n_out_rows, _rt_s128, 0)


def _rope_transpose_atom(
    load_row: Callable[[int], Any],
    rope_dst: Any,
    rope_words: int,
    *,
    zero_tail: bool,
    pack_rope_p64: bool = False,
):
    """Writes one atom's 64 gathered ROPE rows into `(16, 128)` or `(8, 128)`."""
    if pack_rope_p64:
        assert rope_words == UNIFIED_ROPE_WORDS
        for row in range(QUADS_PER_ATOM // 2):
            d0 = transpose_quad(
                [load_row((2 * row) * ROPE_PACKING + s) for s in range(ROPE_PACKING)]
            )
            d1 = transpose_quad(
                [
                    load_row((2 * row + 1) * ROPE_PACKING + s)
                    for s in range(ROPE_PACKING)
                ]
            )
            for band in range(ROPE_PACKING):
                rope_dst[pl.ds(row, 1), pl.ds(band * 16, 16)] = d0[band]
                rope_dst[pl.ds(row, 1), pl.ds(64 + band * 16, 16)] = d1[band]
        return

    for row in range(QUADS_PER_ATOM):
        data = [load_row(row * ROPE_PACKING + slot) for slot in range(ROPE_PACKING)]
        data = transpose_quad(data)
        for band in range(ROPE_PACKING):
            rope_dst[pl.ds(row, 1), pl.ds(band * rope_words, rope_words)] = data[band]
        if zero_tail:
            for band in range(ROPE_PACKING, 128 // rope_words):
                rope_dst[pl.ds(row, 1), pl.ds(band * rope_words, rope_words)] = (
                    jnp.zeros((1, rope_words), jnp.uint32)
                )


def _kernel(
    *args: Any,
    unified: bool,
    core_axis_name: str,
    subcore_axis_name: str,
    num_owners: int,
    atoms_per_batch: int,
    batches_per_owner: int,
    wait_mode: str,
    serve_pipelined: bool,
    live: bool,
    guard_tail: bool = False,
    rope_words: int = ROPE_WORDS,
    pack_rope_p64: bool = False,
    **scratch: Any,
):
    """Nested `emit_pipeline` fallback for tiny batches or non-v7 hardware."""
    idx = 0
    nope_hbm_ref = args[idx]
    idx += 1
    rope_hbm_ref = None
    if not unified:
        rope_hbm_ref = args[idx]
        idx += 1
    indices_hbm_ref = args[idx]
    idx += 1
    live_hbm_ref = None
    if live:
        live_hbm_ref = args[idx]
        idx += 1
    nope_out_hbm_ref = args[idx]
    rope_out_hbm_ref = args[idx + 1]
    live_vmem_ref = scratch.get("live_vmem_ref")
    live_sem_ref = scratch.get("live_sem_ref")

    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    live_batches = owner_batches = None
    if live_hbm_ref is not None:
        live_batches, owner_batches = _load_live_counts(
            live_hbm_ref, live_vmem_ref, live_sem_ref
        )
    r_rows_atom = QUADS_PER_ATOM // 2 if pack_rope_p64 else QUADS_PER_ATOM

    def serve_batch(indices_ref):
        owner_batch = pl.program_id(0)
        logical_batch = owner + owner_batch * num_owners
        occurrence_base = logical_batch * atoms_per_batch * OCCURRENCES_PER_ATOM

        def values(atom, stream):
            return indices_ref[0, atom, stream, :]

        def destinations(atom, stream):
            return pl.ds(
                occurrence_base + atom * OCCURRENCES_PER_ATOM + stream * NUM_LANES,
                NUM_LANES,
            )

        def body(*refs):
            atom = pl.program_id(0)
            if unified:
                kv_inputs = refs[:ROPE_PACKING]
                rope_output = refs[-1]
                nope_copies = []
                for stream in range(ROPE_PACKING):
                    copy = pltpu.make_async_copy(
                        kv_inputs[stream].at[:, pl.ds(0, 128)],
                        nope_out_hbm_ref.at[destinations(atom, stream), :],
                        None,
                    )
                    copy.start()
                    nope_copies.append(copy)
                if wait_mode == "before_rope":
                    for copy in nope_copies:
                        copy.wait()

                def load_row(rank):
                    return kv_inputs[rank // NUM_LANES][
                        pl.ds(rank % NUM_LANES, 1), pl.ds(128, rope_words)
                    ]

                _rope_transpose_atom(
                    load_row,
                    rope_output,
                    rope_words,
                    zero_tail=not pack_rope_p64,
                    pack_rope_p64=pack_rope_p64,
                )
                if wait_mode == "overlap_rope":
                    for copy in nope_copies:
                        copy.wait()
            else:
                nope_inputs = refs[:ROPE_PACKING]
                rope_inputs = refs[ROPE_PACKING : 2 * ROPE_PACKING]
                rope_output = refs[-1]
                nope_copies = []
                for stream in range(ROPE_PACKING):
                    copy = pltpu.make_async_copy(
                        nope_inputs[stream],
                        nope_out_hbm_ref.at[destinations(atom, stream), :],
                        None,
                    )
                    copy.start()
                    nope_copies.append(copy)
                if wait_mode == "before_rope":
                    for copy in nope_copies:
                        copy.wait()

                def load_row(rank):
                    return rope_inputs[rank // NUM_LANES][
                        pl.ds(rank % NUM_LANES, 1), pl.ds(0, rope_words)
                    ]

                _rope_transpose_atom(
                    load_row,
                    rope_output,
                    rope_words,
                    zero_tail=not pack_rope_p64,
                    pack_rope_p64=pack_rope_p64,
                )
                if wait_mode == "overlap_rope":
                    for copy in nope_copies:
                        copy.wait()

        rope_out_spec = pl.BlockSpec(
            (r_rows_atom, 128),
            lambda atom: (logical_batch * atoms_per_batch + atom, 0),
        )
        if unified:
            in_specs = tuple(
                pl.BlockSpec(
                    (pl.Indirect(NUM_LANES), UNIFIED_TOKEN_WORDS),
                    lambda atom, stream=stream: (values(atom, stream), 0),
                )
                for stream in range(ROPE_PACKING)
            )
            pipe_args = (*([nope_hbm_ref] * ROPE_PACKING), rope_out_hbm_ref)
        else:
            nope_specs = tuple(
                pl.BlockSpec(
                    (pl.Indirect(NUM_LANES), 128),
                    lambda atom, stream=stream: (values(atom, stream), 0),
                )
                for stream in range(ROPE_PACKING)
            )
            rope_specs = tuple(
                pl.BlockSpec(
                    (pl.Indirect(NUM_LANES), rope_words),
                    lambda atom, stream=stream: (values(atom, stream), 0),
                )
                for stream in range(ROPE_PACKING)
            )
            in_specs = nope_specs + rope_specs
            pipe_args = (
                *([nope_hbm_ref] * ROPE_PACKING),
                *([rope_hbm_ref] * ROPE_PACKING),
                rope_out_hbm_ref,
            )

        def run_inner():
            pltpu.emit_pipeline(
                body,
                grid=(atoms_per_batch,),
                in_specs=in_specs,
                out_specs=(rope_out_spec,),
                no_pipelining=not serve_pipelined,
            )(*pipe_args)

        if live_batches is not None and guard_tail:
            pl.when(logical_batch < live_batches)(run_inner)
        else:
            run_inner()

    indices_spec = pl.BlockSpec(
        (1, atoms_per_batch, ROPE_PACKING, NUM_LANES),
        lambda batch: (owner + batch * num_owners, 0, 0, 0),
    )
    if live_batches is None:
        pltpu.emit_pipeline(
            serve_batch,
            grid=(batches_per_owner,),
            in_specs=(indices_spec,),
        )(indices_hbm_ref)
    else:
        assert owner_batches is not None

        @pl.when(owner_batches > 0)
        def _serve_live():
            pltpu.emit_pipeline(
                serve_batch,
                grid=(owner_batches,),
                in_specs=(indices_spec,),
            )(indices_hbm_ref)


def _sring_kernel(
    *args: Any,
    unified: bool,
    core_axis_name: str,
    subcore_axis_name: str,
    num_owners: int,
    step_rows: int,
    steps_per_owner: int,
    ring_slots: int,
    live: bool,
    rope_words: int,
    pack_rope_p64: bool,
    **scratch: Any,
):
    """High-throughput 128-row/step merged-sync strided ring (`2,000+ GB/s`).

    Key properties verified on TPU v7x (`exp-ea3n48d5xm`, `exp-nrio6sjmgg`):
      - Large `step_rows` (`128` preferred, `64` fallback) issues 128-row
        `stream.indirect.gather` bursts with `ring_slots - 1` steps in flight
        (`384` rows = `221 KiB/TEC` at `r128 d4`).
      - Push streams pass `sem=None` (SC push ignores destination semaphores
        and lowers `.wait()` to `sfence.stream.hbm`).
      - Wait-before-start (`wbs`) merges `np(k-1).wait()` and `rp(k-1).wait()`
        BEFORE starting `np(k)` / `rp(k)` so `sfence.stream.hbm` never stalls
        behind the current step's outbound writes — 1 sync point per 128 rows
        (10x fewer `sfence`s than `emit_pipeline`) and true full-duplex overlap
        with TensorCore MLA.
      - Zero VMEM NOPE copy (`kv_buf[s, :, 0:128]` direct strided push for
        unified 576B; contiguous `nope_buf[s]` for dual-table).
      - Compact `lax.fori_loop` ROPE transpose keeps VLIW code to ~355 bundles.
      - When `live=True`, owners stripe steps round-robin (`owner + k * num_owners`)
        so partial/ragged chunks stay 100% load-balanced across all 32 TECs.
    """
    idx = 0
    nope_hbm_ref = args[idx]
    idx += 1
    rope_hbm_ref = None
    if not unified:
        rope_hbm_ref = args[idx]
        idx += 1
    indices_hbm_ref = args[idx]
    idx += 1
    live_hbm_ref = None
    if live:
        live_hbm_ref = args[idx]
        idx += 1
    nope_out_hbm_ref = args[idx]
    rope_out_hbm_ref = args[idx + 1]

    rope_out_buf = scratch["rope_out_buf"]
    idx_buf = scratch["idx_buf"]
    i_sem = scratch["i_sem"]
    if unified:
        kv_buf = scratch["kv_buf"]
        g_sem = scratch["g_sem"]
        nope_buf = rin_buf = gn_sem = gr_sem = None
    else:
        nope_buf = scratch["nope_buf"]
        rin_buf = scratch["rin_buf"]
        gn_sem = scratch["gn_sem"]
        gr_sem = scratch["gr_sem"]
        kv_buf = g_sem = None
    live_vmem_ref = scratch.get("live_vmem_ref")
    live_sem_ref = scratch.get("live_sem_ref")

    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    r_rows_step = (
        step_rows // ROPE_PACKING_P64 if pack_rope_p64 else step_rows // ROPE_PACKING
    )

    icp = pltpu.make_async_copy(indices_hbm_ref.at[owner], idx_buf, i_sem.at[0])
    icp.start()
    if not pack_rope_p64 and ROPE_PACKING * rope_words < 128:
        # Zero unused ROPE tail bands ONCE upfront while indices DMA arrives.
        z = jnp.zeros((16, rope_words), jnp.uint32)
        for h in range(2):
            for rr in range(r_rows_step // 16):
                for b in range(ROPE_PACKING, 128 // rope_words):
                    rope_out_buf[
                        h, pl.ds(rr * 16, 16), pl.ds(b * rope_words, rope_words)
                    ] = z
    icp.wait()

    if live_hbm_ref is not None:
        base_steps, rem_owners = _load_live_counts(
            live_hbm_ref, live_vmem_ref, live_sem_ref
        )
        active_steps = base_steps + jnp.where(
            owner < rem_owners, jnp.int32(1), jnp.int32(0)
        )
    else:
        active_steps = jnp.int32(steps_per_owner)

    def global_step(k):
        if live:
            return owner + k * num_owners
        return owner * steps_per_owner + k

    def start_gather(k, s):
        sel = idx_buf.at[pl.ds(k * step_rows, step_rows)]
        if unified:
            pltpu.make_async_copy(
                nope_hbm_ref.at[sel], kv_buf.at[s], g_sem.at[s]
            ).start()
        else:
            pltpu.make_async_copy(
                nope_hbm_ref.at[sel], nope_buf.at[s], gn_sem.at[s]
            ).start()
            pltpu.make_async_copy(
                rope_hbm_ref.at[sel], rin_buf.at[s], gr_sem.at[s]
            ).start()

    def wait_gather(k, s):
        sel = idx_buf.at[pl.ds(k * step_rows, step_rows)]
        if unified:
            pltpu.make_async_copy(
                nope_hbm_ref.at[sel], kv_buf.at[s], g_sem.at[s]
            ).wait()
        else:
            pltpu.make_async_copy(
                nope_hbm_ref.at[sel], nope_buf.at[s], gn_sem.at[s]
            ).wait()
            pltpu.make_async_copy(
                rope_hbm_ref.at[sel], rin_buf.at[s], gr_sem.at[s]
            ).wait()

    def np_cp(k, s):
        off = global_step(k) * step_rows
        src = kv_buf.at[s, :, pl.ds(0, 128)] if unified else nope_buf.at[s]
        return pltpu.make_async_copy(
            src,
            nope_out_hbm_ref.at[pl.ds(off, step_rows), :],
            None,
        )

    def rp_cp(k, h):
        off = global_step(k) * r_rows_step
        return pltpu.make_async_copy(
            rope_out_buf.at[h],
            rope_out_hbm_ref.at[pl.ds(off, r_rows_step), :],
            None,
        )

    @pl.when(active_steps > 0)
    def _run():
        for s in range(ring_slots - 1):
            if live:

                @pl.when(jnp.int32(s) < active_steps)
                def _p(s=s):
                    start_gather(jnp.int32(s), jnp.int32(s))

            else:
                start_gather(jnp.int32(s), jnp.int32(s))

        def step(k, carry):
            s = jnp.bitwise_and(k, ring_slots - 1)
            sp = jnp.bitwise_and(k - 1, ring_slots - 1)
            h = jnp.bitwise_and(k, 1)
            hp = jnp.bitwise_and(k - 1, 1)

            wait_gather(k, s)
            _rope_transpose_rolled(
                kv_buf.at[s] if unified else rin_buf.at[s],
                rope_out_buf.at[h],
                col_off=128 if unified else 0,
                step_rows=step_rows,
                rope_words=rope_words,
                pack_rope_p64=pack_rope_p64,
                zero_tail=False,
            )

            @pl.when(k >= 1)
            def _merged_wait():
                np_cp(k - 1, sp).wait()
                rp_cp(k - 1, hp).wait()

            @pl.when(k + ring_slots - 1 < active_steps)
            def _refill():
                start_gather(k + ring_slots - 1, sp)

            np_cp(k, s).start()
            rp_cp(k, h).start()
            return carry

        lax.fori_loop(0, active_steps, step, 0)
        last = active_steps - 1
        np_cp(last, jnp.bitwise_and(last, ring_slots - 1)).wait()
        rp_cp(last, jnp.bitwise_and(last, 1)).wait()


def _select_sring_step_rows(
    *,
    out_size: int,
    num_owners: int,
    ring_slots: int,
    unified: bool,
    rope_words: int,
    pack_rope_p64: bool,
    vmem_budget: int | None,
) -> tuple[int | None, int | None]:
    """Pick largest `step_rows` in `(128, 64)` that fits VMEM and ring depth.

    Returns `(step_rows, rejected_scratch_bytes)` where `rejected_scratch_bytes`
    is set only when every geometry-eligible step size exceeded `vmem_budget`.
    """
    rejected_bytes: int | None = None
    for step_rows in (128, 64):
        if out_size % (num_owners * step_rows) != 0:
            continue
        steps_per_owner = out_size // (num_owners * step_rows)
        if steps_per_owner < ring_slots + 2:
            continue
        r_rows_step = (
            step_rows // ROPE_PACKING_P64
            if pack_rope_p64
            else step_rows // ROPE_PACKING
        )
        rows_per_owner = steps_per_owner * step_rows
        token_words = UNIFIED_TOKEN_WORDS if unified else (128 + rope_words)
        scratch_bytes = 4 * (
            ring_slots * step_rows * token_words
            + 2 * r_rows_step * 128
            + rows_per_owner
            + 2 * NUM_LANES
        )
        if vmem_budget is not None and scratch_bytes > vmem_budget:
            rejected_bytes = scratch_bytes
            continue
        return step_rows, None
    return None, rejected_bytes


@functools.partial(
    jax.jit,
    static_argnames=(
        "out_size",
        "atoms_per_batch",
        "wait_mode",
        "serve_pipelined",
        "live_multiple",
        "ring_slots",
        "pack_rope_p64",
    ),
)
def dsa_gather_native_sc(
    nope_cache: jax.Array,
    rope_cache: jax.Array | None,
    indices: jax.Array,
    *,
    out_size: int,
    atoms_per_batch: int = 16,
    wait_mode: str = "overlap_rope",
    serve_pipelined: bool = True,
    num_live_indices: jax.Array | None = None,
    live_multiple: int = 1,
    ring_slots: int = 0,
    pack_rope_p64: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Gather explicit native-SC ``uint32`` KV cache rows.

    When ``rope_cache is None``, ``nope_cache`` is a unified 576B SparseCore
    cache ``uint32[..., 128]`` storing ``144`` words per token (128 NOPE + 16
    ROPE words). Otherwise ``nope_cache`` (128 words/token) and ``rope_cache``
    (16 or 32 words/token) are gathered from separate tables.

    When ``pack_rope_p64=True`` (requires 16-word 64B ROPE), returns packed
    ``uint32[out_size // 8, 128]`` (8 tokens per 128-word row, zero tail
    waste); otherwise returns ``uint32[out_size // 4, 128]`` with lanes past
    ``4 * rope_words`` zeroed.
    """
    if wait_mode not in ("overlap_rope", "before_rope"):
        raise ValueError(f"unknown {wait_mode=}")
    if ring_slots != 0 and (ring_slots < 2 or (ring_slots & (ring_slots - 1)) != 0):
        raise ValueError(f"ring_slots ({ring_slots}) must be 0 or a power of two >= 2")
    if nope_cache.dtype != jnp.uint32 or nope_cache.shape[-1] != 128:
        raise ValueError("native-SC cache must be explicit uint32[...,128]")
    if indices.dtype != jnp.int32 or indices.ndim != 2:
        raise ValueError("indices must be int32[query, topk]")
    if indices.size != out_size:
        raise ValueError(f"indices has {indices.size} values, expected {out_size}")

    unified = rope_cache is None
    if unified:
        if nope_cache.size <= 0 or nope_cache.size % UNIFIED_TOKEN_WORDS != 0:
            raise ValueError(
                f"unified cache ({nope_cache.size} words) must be a positive "
                f"multiple of {UNIFIED_TOKEN_WORDS}"
            )
        nope_rows_view = nope_cache.reshape(-1, UNIFIED_TOKEN_WORDS)
        rope_rows_view = None
        rope_words = UNIFIED_ROPE_WORDS
    else:
        if rope_cache.dtype != jnp.uint32 or rope_cache.shape[-1] != 128:
            raise ValueError("native-SC ROPE must be banded uint32[...,128]")
        nope_rows_view = nope_cache.reshape(-1, 128)
        num_tokens = nope_rows_view.shape[0]
        if num_tokens <= 0 or rope_cache.size % num_tokens != 0:
            raise ValueError(
                f"ROPE cache ({rope_cache.size} words) must divide evenly across "
                f"NOPE tokens ({num_tokens})"
            )
        rope_words = rope_cache.size // num_tokens
        if (
            rope_words <= 0
            or rope_words % NUM_LANES != 0
            or ROPE_PACKING * rope_words > 128
            or 128 % rope_words != 0
        ):
            raise ValueError(
                f"derived rope_words ({rope_words}) must be a positive multiple of "
                f"{NUM_LANES} dividing 128 with {ROPE_PACKING} * rope_words <= 128"
            )
        rope_rows_view = rope_cache.reshape(-1, rope_words)

    if pack_rope_p64:
        if rope_words != UNIFIED_ROPE_WORDS:
            raise ValueError(
                "pack_rope_p64 requires 16-word (64B) ROPE, "
                f"got rope_words={rope_words}"
            )
        if out_size % ROPE_PACKING_P64 != 0:
            raise ValueError(
                f"pack_rope_p64 requires out_size ({out_size}) divisible by "
                f"{ROPE_PACKING_P64}"
            )

    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core if tpu_info is not None else None
    if sc_info is not None and sc_info.num_lanes != NUM_LANES:
        raise ValueError(
            f"dsa_gather_native_sc requires a {NUM_LANES}-lane SparseCore, "
            f"got {sc_info.num_lanes}"
        )
    num_cores = sc_info.num_cores if sc_info is not None else NUM_CORES
    num_subcores = sc_info.num_subcores if sc_info is not None else NUM_SUBCORES
    num_owners = num_cores * num_subcores

    vmem_budget = (
        int(sc_info.vmem_capacity_bytes * 0.85) if sc_info is not None else None
    )
    step_rows: int | None = None
    if ring_slots >= 2:
        if tpu_info is not None and tpu_info.generation != 7:
            logger.warning_once(
                "dsa_gather_native_sc falling back to emit_pipeline: "
                "DMA ring is only validated on generation-7 TPUs "
                "(got generation=%s, ring_slots=%d).",
                tpu_info.generation,
                ring_slots,
            )
        else:
            step_rows, rejected_bytes = _select_sring_step_rows(
                out_size=out_size,
                num_owners=num_owners,
                ring_slots=ring_slots,
                unified=unified,
                rope_words=rope_words,
                pack_rope_p64=pack_rope_p64,
                vmem_budget=vmem_budget,
            )
            if step_rows is None and rejected_bytes is not None:
                logger.warning_once(
                    "dsa_gather_native_sc falling back to emit_pipeline: "
                    "ring_scratch_bytes=%d exceeds 85%% subcore VMEM budget=%d "
                    "(ring_slots=%d, out_size=%d, rope_words=%d).",
                    rejected_bytes,
                    vmem_budget,
                    ring_slots,
                    out_size,
                    rope_words,
                )

    use_ring = step_rows is not None
    live = num_live_indices is not None
    rope_out_rows = (
        out_size // ROPE_PACKING_P64 if pack_rope_p64 else out_size // ROPE_PACKING
    )
    mesh = plsc.VectorSubcoreMesh(
        num_cores=num_cores,
        num_subcores=num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )

    if use_ring:
        assert step_rows is not None
        steps_per_owner = out_size // (num_owners * step_rows)
        rows_per_owner = steps_per_owner * step_rows
        r_rows_step = (
            step_rows // ROPE_PACKING_P64
            if pack_rope_p64
            else step_rows // ROPE_PACKING
        )
        logger.info_once(
            "dsa_gather_native_sc: sring gather (%s, step_rows=%d, ring_slots=%d, "
            "rope_words=%d, p64=%s).",
            "unified" if unified else "dual",
            step_rows,
            ring_slots,
            rope_words,
            pack_rope_p64,
        )
        if live:
            idx_2d = jnp.swapaxes(
                indices.reshape(steps_per_owner, num_owners, step_rows), 0, 1
            ).reshape(num_owners, rows_per_owner)
        else:
            idx_2d = indices.reshape(num_owners, rows_per_owner)
        operands: list[jax.Array] = (
            [nope_rows_view, idx_2d]
            if unified
            else [nope_rows_view, rope_rows_view, idx_2d]
        )
        if unified:
            scratch_types: dict[str, Any] = {
                "kv_buf": pltpu.VMEM(
                    (ring_slots, step_rows, UNIFIED_TOKEN_WORDS), jnp.uint32
                ),
                "rope_out_buf": pltpu.VMEM((2, r_rows_step, 128), jnp.uint32),
                "idx_buf": pltpu.VMEM((rows_per_owner,), jnp.int32),
                "g_sem": pltpu.SemaphoreType.DMA((ring_slots,)),
                "i_sem": pltpu.SemaphoreType.DMA((1,)),
            }
        else:
            scratch_types = {
                "nope_buf": pltpu.VMEM((ring_slots, step_rows, 128), jnp.uint32),
                "rin_buf": pltpu.VMEM((ring_slots, step_rows, rope_words), jnp.uint32),
                "rope_out_buf": pltpu.VMEM((2, r_rows_step, 128), jnp.uint32),
                "idx_buf": pltpu.VMEM((rows_per_owner,), jnp.int32),
                "gn_sem": pltpu.SemaphoreType.DMA((ring_slots,)),
                "gr_sem": pltpu.SemaphoreType.DMA((ring_slots,)),
                "i_sem": pltpu.SemaphoreType.DMA((1,)),
            }
        if live:
            live_steps = jnp.clip(
                (jnp.asarray(num_live_indices, jnp.int32) + step_rows - 1) // step_rows,
                0,
                num_owners * steps_per_owner,
            )
            base_steps = live_steps // num_owners
            rem_owners = live_steps - base_steps * num_owners
            live_vec = jnp.concatenate(
                [
                    jnp.full((NUM_LANES,), base_steps, jnp.int32),
                    jnp.full((NUM_LANES,), rem_owners, jnp.int32),
                ]
            )
            operands.append(live_vec)
            scratch_types["live_vmem_ref"] = pltpu.VMEM((2 * NUM_LANES,), jnp.int32)
            scratch_types["live_sem_ref"] = pltpu.SemaphoreType.DMA((1,))

        body: Any = functools.partial(
            _sring_kernel,
            unified=unified,
            core_axis_name=mesh.core_axis_name,
            subcore_axis_name=mesh.subcore_axis_name,
            num_owners=num_owners,
            step_rows=step_rows,
            steps_per_owner=steps_per_owner,
            ring_slots=ring_slots,
            live=live,
            rope_words=rope_words,
            pack_rope_p64=pack_rope_p64,
        )
        name = (
            f"sc_native_sc_gather_{'u144' if unified else 'dual'}_"
            f"r{step_rows}_rw{rope_words}_ring{ring_slots}_"
            f"{'p64' if pack_rope_p64 else 's128'}{'_live' if live else ''}"
        )
        return core_map_helper.kernel(
            body,
            out_type=(
                jax.ShapeDtypeStruct((out_size, 128), jnp.uint32),
                jax.ShapeDtypeStruct((rope_out_rows, 128), jnp.uint32),
            ),
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=False,
                needs_layout_passes=True,
                disable_bounds_checks=True,
            ),
            scratch_types=scratch_types,
            mesh=mesh,
            name=name,
        )(*operands)

    # Fallback: emit_pipeline path (handles tiny batches, ring_slots=0, non-v7)
    max_possible_atoms = out_size // (num_owners * OCCURRENCES_PER_ATOM)
    if atoms_per_batch > max_possible_atoms > 0:
        atoms_per_batch = max_possible_atoms
    if atoms_per_batch <= 0:
        raise ValueError(
            f"atoms_per_batch ({atoms_per_batch}) must be > 0 "
            f"(out_size={out_size}, num_owners={num_owners})"
        )
    occurrences_per_batch = atoms_per_batch * OCCURRENCES_PER_ATOM
    owner_batch_size = num_owners * occurrences_per_batch
    if out_size % owner_batch_size != 0:
        raise ValueError(
            f"out_size ({out_size}) must be divisible by num_owners * "
            f"occurrences_per_batch ({owner_batch_size})"
        )
    num_batches = out_size // occurrences_per_batch
    batches_per_owner = num_batches // num_owners

    logger.info_once(
        "dsa_gather_native_sc: emit_pipeline gather (%s, ring_slots=%d, "
        "atoms_per_batch=%d, rope_words=%d, p64=%s).",
        "unified" if unified else "dual",
        ring_slots,
        atoms_per_batch,
        rope_words,
        pack_rope_p64,
    )
    idx_4d = indices.reshape(num_batches, atoms_per_batch, ROPE_PACKING, NUM_LANES)
    operands = (
        [nope_rows_view, idx_4d]
        if unified
        else [nope_rows_view, rope_rows_view, idx_4d]
    )
    scratch_types = {}
    guard_tail = False
    if live:
        live_b = jnp.clip(
            (jnp.asarray(num_live_indices, jnp.int32) + occurrences_per_batch - 1)
            // occurrences_per_batch,
            0,
            num_batches,
        )
        owner_b = (live_b + num_owners - 1) // num_owners
        live_vec = jnp.concatenate(
            [
                jnp.full((NUM_LANES,), live_b, jnp.int32),
                jnp.full((NUM_LANES,), owner_b, jnp.int32),
            ]
        )
        operands.append(live_vec)
        scratch_types["live_vmem_ref"] = pltpu.VMEM((2 * NUM_LANES,), jnp.int32)
        scratch_types["live_sem_ref"] = pltpu.SemaphoreType.DMA((1,))
        guard_tail = live_multiple % owner_batch_size != 0

    body = functools.partial(
        _kernel,
        unified=unified,
        core_axis_name=mesh.core_axis_name,
        subcore_axis_name=mesh.subcore_axis_name,
        num_owners=num_owners,
        atoms_per_batch=atoms_per_batch,
        batches_per_owner=batches_per_owner,
        wait_mode=wait_mode,
        serve_pipelined=serve_pipelined,
        live=live,
        guard_tail=guard_tail,
        rope_words=rope_words,
        pack_rope_p64=pack_rope_p64,
    )
    mode_tag = f"{wait_mode}_{'pipe' if serve_pipelined else 'nopipe'}"
    return core_map_helper.kernel(
        body,
        out_type=(
            jax.ShapeDtypeStruct((out_size, 128), jnp.uint32),
            jax.ShapeDtypeStruct((rope_out_rows, 128), jnp.uint32),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=(
            f"sc_native_sc_gather_{'u144' if unified else 'dual'}_"
            f"a{atoms_per_batch}_rw{rope_words}_{mode_tag}"
            f"{'_p64' if pack_rope_p64 else ''}{'_live' if live else ''}"
        ),
    )(*operands)
