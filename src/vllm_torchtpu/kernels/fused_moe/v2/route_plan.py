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
"""Fused EP MoE v2 routing exchange and routing plan as one TensorCore kernel.

Replaces the XLA stage between top-k and the fused kernel (the all-gather of
each shard's routing payload, the sharded routing plan, and the token-gather
and scale-slab scatters) and returns the same RoutePlan as
layer.xla_route_plan's default path, bit for bit.

1. Exchange: after an all-pairs barrier, each shard DMAs its payload (expert
   ids, row scales, per-expert counts) into row `me` of every peer's VMEM
   buffer.
2. Per-expert tables: vector passes over the count table transposed to
   [experts, ep]. Prefix sums and the pick of this shard's G experts (a one-hot
   matmul, so G needs no 8-alignment) run on the MXU. Every bf16 operand is an
   integer bf16 holds exactly (<= 256, or a power of two), and f32 accumulates
   them exactly.
3. Own selections: the arrival row and mirror position of each (token, k).
4. Slab tables: a vector pass bitmasks the gathered pairs routed to this
   shard's experts (about 1/ep of them). The scalar core walks the set bits,
   writes each pair's token number and row scale into SMEM, and copies out
   only the live rows. The aliased, zero-filled outputs keep zeros past them,
   as the scatter does.

With `vector_place` step 4's scalar walk is replaced by three vector passes,
for the wide shards where it dominates the kernel (one SMEM read-modify-write
chain per pair: ~150-190 us per MoE layer at 4096 pairs, job 6748):

  a. Rank: per source, a one-hot of this shard's experts over the pairs and a
     strict-upper-triangular 0/1 matmul give each live pair its rank in its
     (expert, source) run, so its local index (the source's live pairs in
     expert order) and its slab row.
  b. Compact: per source, a one-hot matmul over the pairs writes each live
     pair's byte planes (slab row + 1, token number, row scale bits) at its
     local index. A source's local order is its slab-row order.
  c. Fill: per 128-row block of the slab, every source's entries in it are a
     window of at most 128 consecutive local entries, whose start the count
     tables give; a one-hot matmul over the window places them. Rows nobody
     writes stay zero, as the scalar walk leaves them.

Every MXU operand is a byte or a 0/1 and every product sum has at most one
nonzero term, so f32 holds the result exactly and the tables match the
scalar walk bit for bit.

With `rows` the kernel also gathers the token rows the fused kernel reads
(the layer's q_l, [t_local, lane blocks, 128]): each shard DMAs its rows into
block `me` of every peer's [ep * t_local, ...] output right after the payload,
under the same barrier, and waits for them only at the end, so the transfer
runs under steps 2-6. That replaces the layer's separate XLA all-gather of
q_l, which XLA cannot overlap with this kernel: a second all-device ICI round
trip per MoE layer, latency-bound at decode sizes.
"""

import threading
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fused_moe.v2.host import (
    HIDDEN_LANE_BLOCK,
    ROWBLK,
    ROWBLK_SHIFT,
    act_scale_slab_rows,
    align_up,
    pow2_shift,
    smem_budget,
    token_gather_window_rows,
)

# The fused kernel holds 0; DeepSeek-V4's attention kernels 3 and 4. A barrier
# semaphore is per collective id, so this kernel's barrier never counts another
# kernel's signals.
ROUTE_PLAN_COLLECTIVE_ID = 5

LANES = HIDDEN_LANE_BLOCK
# bf16 holds every integer in [0, 256] exactly; every MXU operand below is one.
BF16_EXACT_MAX = 256
# The widest shard this kernel plans. Above BF16_EXACT_MAX a raw per-expert
# count can be an odd integer bf16 does not hold, so the one dot that takes raw
# counts splits them (_exact_dot_counts); every other count operand is
# ROWBLK-aligned, and even integers to 512 are bf16-exact. The live-pair
# bitmask (LANES * WORD_BITS pairs) caps t_local * topk at 4096 regardless.
# Shapes above BF16_EXACT_MAX are opt-in by the layer
# (MOE_FUSED_EP_V2_ROUTE_KERNEL_MAX_T_LOCAL).
ROUTE_PLAN_MAX_T_LOCAL = 512
# Above this many padded pairs the per-pair rank pass runs in RANK_CHUNK-row
# chunks on the MXU instead of one [pairs, pairs] element-wise compare, whose
# temporaries grow as pairs**2 (64 MiB per int32 array at 4096 pairs).
RANK_QUADRATIC_MAX_PAIRS = 2048
RANK_CHUNK = 512
# f32 accumulates integers exactly below 2**24.
F32_EXACT_MAX = 1 << 24
WORD_BITS = 32
# vector_place: pairs per rank-pass chunk (the triangular matrix is
# [chunk, chunk] bf16), and the byte planes a compacted entry carries:
# slab row + 1 (two bytes), token number (two), row scale bits (four).
PLACE_CHUNK = 512
PLACE_PLANES = 8
# vector_place: output blocks per compaction trip, and sources per fill dot.
COMPACT_UNROLL = 2
FILL_SOURCES = 8
BYTE_MAX = 1 << 16  # two byte planes hold values below this
# The kernel's SMEM scratch (the gathered pairs and the two slab tables) grows
# with ep * t_local * topk; a shape over the chip's SMEM fails to compile, so
# route_plan_supported refuses it and the layer keeps XLA. host.smem_budget's
# headroom covers what route_plan_smem_bytes leaves out (the rank prefetch
# among it).

# DMA semaphore slots.
_SEM_SEND, _SEM_RECV, _SEM_OWN, _SEM_ZERO, _SEM_PAIRS, _SEM_STAGE, _SEM_OUT = range(7)
# The token rows' exchange (rows=...), on slots of its own: its copies are a
# different size from the payload's, and a wait counts bytes.
_SEM_ROWS_SEND, _SEM_ROWS_RECV, _SEM_ROWS_OWN = range(7, 10)
_N_SEMS = 10


class RoutePlan(NamedTuple):
    """What the fused kernel and the combine take, as the XLA path builds it."""

    # (run_start, aligned_rows, contrib_off, push_dst) in ROWBLK blocks and the
    # true run rows, each [G, ep] i32: the kernel's transport/push tables.
    kernel_tables: tuple
    # [shard_stride + token_gather_window_rows(tile_m)] i32, padded.
    token_gather: jax.Array
    # [G] i32 each: rows and slab base of this shard's experts.
    expert_rows: jax.Array
    slab_base: jax.Array
    # [act_scale_slab_rows(shard_stride), 128] f32 or None (unquantized rows).
    scale_slab: jax.Array | None
    # [G] i32: the expert visit list.
    visit: jax.Array
    # [N_COUNTS, ep] i32.
    counts: jax.Array
    # [t_local, topk] i32 each: arrival row and mirror position per selection.
    pos: jax.Array
    mirror_pos: jax.Array


def route_plan_smem_bytes(*, ep, e_total, t_local, topk, shard_stride):
    """SMEM the kernel's scratch and scalar prefetches take, in bytes.

    Mirrors _build_route_plan's SMEM scratch_shapes plus the tokp prefetch.
    The pairs row width is the quantized one (the lane-aligned pair count plus
    the lane-aligned per-token scales), which is at least the unquantized TKp.
    """
    G = e_total // ep
    TKp = align_up(t_local * topk, LANES)
    psw = TKp + align_up(t_local, LANES)
    g8 = align_up(G, 8)
    st_rows = align_up(ep, 8) + g8 + 8
    tg_rows = shard_stride // LANES
    sc_rows = act_scale_slab_rows(shard_stride)
    words = ep * psw + (st_rows + tg_rows + sc_rows) * LANES + g8 + TKp
    return words * np.dtype(np.int32).itemsize


def route_plan_supported(
    *, ep, e_total, t_local, topk, block, tile_m, shard_stride, info=None
):
    """Whether the kernel covers this shape; the layer keeps XLA otherwise.

    The SMEM budget is this chip's (pltpu.get_tpu_info()) unless `info` is
    given, which is read only once every other condition holds.
    """
    T = ep * t_local
    return bool(
        1 < ep <= LANES
        and e_total % ep == 0
        # A count is the rows one shard sends one expert. A token selects an
        # expert at most once, so that is at most t_local; aligned up to
        # ROWBLK it is a bf16-exact MXU operand up to 512 (even integers),
        # and the raw counts are split where they pass 256.
        and align_up(t_local, ROWBLK) <= ROUTE_PLAN_MAX_T_LOCAL
        # The live-pair bitmask is one row of LANES words per source, so it
        # holds at most LANES * WORD_BITS of this shard's pairs.
        and t_local * topk <= LANES * WORD_BITS
        and T * topk + ROWBLK * e_total < F32_EXACT_MAX
        and block & (block - 1) == 0
        and tile_m & (tile_m - 1) == 0
        and tile_m <= BF16_EXACT_MAX
        and shard_stride % LANES == 0
        and token_gather_window_rows(tile_m) % LANES == 0
        and route_plan_smem_bytes(
            ep=ep,
            e_total=e_total,
            t_local=t_local,
            topk=topk,
            shard_stride=shard_stride,
        )
        <= smem_budget(info)
    )


def route_vector_place_supported(*, ep, t_local, shard_stride):
    """Whether vector_place's two-byte planes hold every value it carries.

    A slab row + 1 and a token number (source * t_local + local token) each
    ride two byte planes, and the fill pass indexes the per-block window
    starts by block on sublanes of one [blocks, LANES] table, FILL_SOURCES
    sources (or all of them, if fewer) to a dot.
    """
    return bool(
        shard_stride + 1 < BYTE_MAX
        and ep * t_local <= BYTE_MAX
        and ep <= LANES
        and (ep <= FILL_SOURCES or ep % FILL_SOURCES == 0)
    )


def _bit_index(lsb):
    """log2 of a one-hot int32 word (bit 31 included), branch-free."""
    b = jnp.where((lsb & jnp.int32(-65536)) != 0, 16, 0)  # 0xFFFF0000
    b = b + jnp.where((lsb & jnp.int32(-16711936)) != 0, 8, 0)  # 0xFF00FF00
    b = b + jnp.where((lsb & jnp.int32(-252645136)) != 0, 4, 0)  # 0xF0F0F0F0
    b = b + jnp.where((lsb & jnp.int32(-858993460)) != 0, 2, 0)  # 0xCCCCCCCC
    b = b + jnp.where((lsb & jnp.int32(-1431655766)) != 0, 1, 0)  # 0xAAAAAAAA
    return b


def _tree_sum(parts):
    """Sum a list pairwise, so its terms do not wait on one another."""
    while len(parts) > 1:
        parts = [
            parts[i] + parts[i + 1] if i + 1 < len(parts) else parts[i]
            for i in range(0, len(parts), 2)
        ]
    return parts[0]


def _as_bf16(a):
    """int32 -> bf16 through f32; exact for the small integers used here."""
    return a.astype(jnp.float32).astype(jnp.bfloat16)


def _exact_dot(lhs, rhs):
    """int32 lhs @ rhs through bf16, both holding small exact integers."""
    return jnp.dot(
        _as_bf16(lhs), _as_bf16(rhs), preferred_element_type=jnp.float32
    ).astype(jnp.int32)


def _exact_dot_counts(lhs, rhs, max_value):
    """_exact_dot for an rhs of raw counts up to `max_value`.

    bf16 holds every integer to 256 and every even one to 512, so above 256
    the count is split into its even part and its low bit, each exact, and
    the two products summed in int32. At or below 256 it is _exact_dot.
    """
    if max_value <= BF16_EXACT_MAX:
        return _exact_dot(lhs, rhs)
    return _exact_dot(lhs, rhs & jnp.int32(-2)) + _exact_dot(lhs, rhs & 1)


def _exact_dot_nt(lhs, rhs):
    """int32 lhs @ rhs.T through bf16 (contract both minor dims)."""
    return lax.dot_general(
        _as_bf16(lhs),
        _as_bf16(rhs),
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)


def _build_route_plan(
    *,
    ep,
    e_total,
    t_local,
    topk,
    block,
    tile_m,
    shard_stride,
    layout,
    quantized,
    rows=None,
    vector_place=False,
    _skip=frozenset(),
):
    """`rows` is (trailing shape, dtype) of the token rows to gather, or None.

    `vector_place` places the slab tables with vector passes instead of the
    scalar walk (see the module docstring).

    `_skip` is for timing only: the named stages are left out, so the tables
    come out wrong. Stages: "setup" (section 0's constant operands), "rank",
    "scale" (the per-pair scale bytes), "compact", "fill" (the vector passes)
    and "place" (all of sections 4-6, either path).
    """
    _skip = frozenset(_skip)
    if vector_place and not route_vector_place_supported(
        ep=ep, t_local=t_local, shard_stride=shard_stride
    ):
        raise ValueError(
            f"vector_place does not cover ep={ep} t_local={t_local} "
            f"shard_stride={shard_stride}"
        )
    G = e_total // ep
    TK = t_local * topk
    TKp = align_up(TK, LANES)
    scale_at, count_at, width = layout
    width_p = align_up(width, LANES)
    Ep = align_up(e_total, LANES)
    width_g = max(width_p, count_at + Ep)
    # Columns of the gathered payload the scalar loop reads: the pairs and,
    # where the rows are quantized, the row scales after them: one per token,
    # so t_local of them, which is more than one lane block past 128 tokens.
    psw = scale_at + align_up(t_local, LANES) if quantized else TKp
    n_words = -(-TK // WORD_BITS)
    ep8 = align_up(ep, 8)
    g8 = align_up(G, 8)
    st_t2 = ep8
    st_misc = ep8 + g8
    st_rows = st_misc + 8
    tg_rows = shard_stride // LANES
    tg_out_rows = (shard_stride + token_gather_window_rows(tile_m)) // LANES
    sc_rows = act_scale_slab_rows(shard_stride)
    # vector_place: the per-token scale lanes of a source's payload row, the
    # rank-pass chunk, the compacted entries' capacity per source (every pair
    # plus a fill window's overrun), and the block table's sublanes.
    t_lp = align_up(t_local, LANES)
    place_c = min(TKp, PLACE_CHUNK)
    qcap = TKp + 2 * LANES
    # The slab tables are filled 8 blocks (one aligned sublane group) at a
    # time, so their VMEM copies and the window-start table round up to 8.
    blk_v = align_up(max(sc_rows, tg_rows), 8)
    st_ns = st_misc + 1  # stage row: live pairs per source, source on lanes
    tile_shift = pow2_shift(tile_m, "tile_m")
    block_shift = pow2_shift(block, "block")
    mesh_id = pl.DeviceIdType.MESH

    def lane(shape):
        return lax.broadcasted_iota(jnp.int32, shape, len(shape) - 1)

    def sub(shape):
        return lax.broadcasted_iota(jnp.int32, shape, 0)

    def align_rows(x):
        return (x + (ROWBLK - 1)) & jnp.int32(-ROWBLK)

    def tok_of(p):
        """p // topk for int32 p < F32_EXACT_MAX, on the vector unit.

        (p + 0.5) / topk sits at least 0.5 / topk inside its integer
        interval, far past f32 rounding, so the floor is exact.
        """
        return jnp.floor(
            (p.astype(jnp.float32) + 0.5) * jnp.float32(1.0 / topk)
        ).astype(jnp.int32)

    def place_dot(planes, onehot_t):
        """planes [k, n] i32 bytes . onehot_t [m, n] 0/1 over n -> [k, m] f32."""
        return lax.dot_general(
            _as_bf16(planes),
            onehot_t,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def chunked_ranks(e_col, onehot, valid):
        """rank_all and rank_blk of the quadratic pass, a chunk of pairs at a time.

        A valid pair's rank_all counts the earlier pairs of its expert: a
        strict-lower-triangular 0/1 matmul against the expert one-hot over its
        chunk, plus a running per-expert count of every earlier chunk. Only an
        invalid pair reads rank_blk, and invalid pairs carry the one sentinel
        e_total, so its rank_blk counts the earlier sentinels of its routing
        block: the same matmul against a sentinel column, masked to the block.
        A block is a power of two no wider than MAX_ROUTING_BLOCK and divides
        RANK_CHUNK, so every chunk starts on a block boundary, no block spans
        two chunks and that term needs no carry. The last chunk may be short
        (TKp is a whole number of lane blocks, not of chunks). Every operand
        is 0/1 and every sum at most TKp, so f32 holds it exactly.
        """
        if RANK_CHUNK % block:
            raise ValueError(
                f"chunked ranks need the routing block ({block}) to divide "
                f"RANK_CHUNK ({RANK_CHUNK})"
            )
        p_r, j_r = sub((RANK_CHUNK, RANK_CHUNK)), lane((RANK_CHUNK, RANK_CHUNK))
        lower = j_r < p_r
        lower_blk = lower & (
            jnp.right_shift(j_r, block_shift) == jnp.right_shift(p_r, block_shift)
        )
        lower = _as_bf16(lower.astype(jnp.int32))
        lower_blk = _as_bf16(lower_blk.astype(jnp.int32))
        oh = jnp.where(valid, onehot, 0)  # a sentinel may alias a padding lane
        sentinel = jnp.where(
            (e_col == e_total) & (sub((TKp, LANES)) < TK) & (lane((TKp, LANES)) == 0),
            1,
            0,
        )
        carry = jnp.zeros((1, oh.shape[1]), jnp.float32)
        all_parts, blk_parts = [], []
        for start in range(0, TKp, RANK_CHUNK):
            n = min(RANK_CHUNK, TKp - start)
            rows = slice(start, start + n)
            oh_c = oh[rows]
            before_c = (
                jnp.dot(
                    lower[:n, :n], _as_bf16(oh_c), preferred_element_type=jnp.float32
                )
                + carry
            )
            all_parts.append(
                jnp.sum(jnp.where(oh_c == 1, before_c, 0.0), axis=1, keepdims=True)
            )
            blk_c = jnp.dot(
                lower_blk[:n, :n],
                _as_bf16(sentinel[rows]),
                preferred_element_type=jnp.float32,
            )
            blk_parts.append(blk_c[:, 0:1])
            carry = carry + jnp.sum(
                oh_c.astype(jnp.float32), axis=0, keepdims=True
            )
        rank_all = jnp.concatenate(all_parts, 0).astype(jnp.int32)
        rank_blk = jnp.concatenate(blk_parts, 0).astype(jnp.int32)
        return rank_all, rank_blk

    def kernel(*refs):
        # Inputs, outputs, scratch; the token rows' input and output only with
        # `rows`.
        refs = list(refs)
        rank_ref, tokp_ref, payload_ref, tg_zero_hbm, sc_zero_hbm = refs[:5]
        del refs[:5]
        rows_ref = refs.pop(0) if rows is not None else None
        (
            rs_ref,
            al_ref,
            co_ref,
            pd_ref,
            tr_ref,
            er_ref,
            sb_ref,
            visit_ref,
            counts_ref,
            pos_ref,
            mir_ref,
            tg_hbm,
            sc_hbm,
        ) = refs[:13]
        del refs[:13]
        rows_out = refs.pop(0) if rows is not None else None
        if vector_place:
            gbuf, stage, place_v, tg_v, sc_v, qa_v, qa_sm = refs[:7]
            stage_sm, tg_sm, sc_sm, upper_v, expand_v, sems = refs[7:]
        else:
            gbuf, stage, zbuf, pairs_sm, stage_sm, tg_sm, sc_sm, cnt_sm, sems = refs
        del tg_zero_hbm, sc_zero_hbm  # aliased by tg_hbm, sc_hbm
        me = rank_ref[0]
        first = me * G

        zeroing = []
        if vector_place:
            # -- 0. The data-independent operands, under the exchange. --------
            place_v[...] = jnp.zeros(place_v.shape, jnp.int32)
            tg_v[...] = jnp.zeros(tg_v.shape, jnp.int32)
            sc_v[...] = jnp.zeros(sc_v.shape, jnp.int32)
            # Built a lane chunk at a time, to keep each value a few vregs wide.
            for start in range(0, place_c if "setup" not in _skip else 0, LANES):
                upper_v[:, start : start + LANES] = _as_bf16(
                    (sub((place_c, LANES)) < start + lane((place_c, LANES))).astype(
                        jnp.int32
                    )
                )
            if quantized and "setup" not in _skip:
                # expand[t, p] = 1 where pair p is token t's.
                for start in range(0, TKp, LANES):
                    p_c = start + lane((t_lp, LANES))
                    expand_v[:, start : start + LANES] = _as_bf16(
                        (tok_of(p_c) == sub((t_lp, LANES))).astype(jnp.int32)
                    )
        else:
            # -- 0. Zero the SMEM slab windows, under the exchange. ---------
            zbuf[...] = jnp.zeros(zbuf.shape, jnp.int32)
            zeroing = [
                pltpu.make_async_copy(
                    zbuf.at[pl.ds(0, tg_rows)], tg_sm, sems.at[_SEM_ZERO]
                )
            ]
            if quantized:
                zeroing.append(pltpu.make_async_copy(zbuf, sc_sm, sems.at[_SEM_ZERO]))
            for c in zeroing:
                c.start()

        # -- 1. The exchange: row `me` of every shard's buffer. ---------------
        own_row = gbuf.at[pl.ds(me, 1), pl.ds(0, width_p)]
        own = pltpu.make_async_copy(payload_ref, own_row, sems.at[_SEM_OWN])
        own.start()
        barrier = pltpu.get_barrier_semaphore()
        # Peers in rotated order, so no shard is everyone's first target.
        peers = [lax.rem(me + i, jnp.int32(ep)) for i in range(1, ep)]
        for d in peers:
            pl.semaphore_signal(barrier, 1, device_id=(d,), device_id_type=mesh_id)
        pl.semaphore_wait(barrier, ep - 1)
        sends = []
        for d in peers:
            c = pltpu.make_async_remote_copy(
                payload_ref,
                own_row,
                sems.at[_SEM_SEND],
                sems.at[_SEM_RECV],
                device_id=(d,),
                device_id_type=mesh_id,
            )
            c.start()
            sends.append(c)
        # The token rows: block `me` of every shard's output, behind the
        # payload on the wire; waited for at the end.
        row_sends = []
        own_rows = None
        if rows is not None:
            assert rows_ref is not None and rows_out is not None
            row_dst = rows_out.at[pl.ds(me * t_local, t_local)]
            own_rows = pltpu.make_async_copy(rows_ref, row_dst, sems.at[_SEM_ROWS_OWN])
            own_rows.start()
            for d in peers:
                c = pltpu.make_async_remote_copy(
                    rows_ref,
                    row_dst,
                    sems.at[_SEM_ROWS_SEND],
                    sems.at[_SEM_ROWS_RECV],
                    device_id=(d,),
                    device_id_type=mesh_id,
                )
                c.start()
                row_sends.append(c)
        for c in sends:
            c.wait_recv()
        for c in sends:
            c.wait_send()
        own.wait()

        # The pairs (and row scales) go to SMEM for the scalar placement while
        # the vector unit builds the tables.
        pairs_copy = None
        if not vector_place:
            pairs_copy = pltpu.make_async_copy(
                gbuf.at[:, pl.ds(0, psw)], pairs_sm, sems.at[_SEM_PAIRS]
            )
            pairs_copy.start()

        # -- 2. Per-expert tables, transposed: expert on sublanes. ------------
        cnt = gbuf[:, pl.ds(count_at, Ep)]  # [ep, Ep]: rows_by_dest
        cnt = jnp.where(lane((ep, Ep)) < e_total, cnt, 0)
        if ep < LANES:
            cnt = jnp.concatenate([cnt, jnp.zeros((LANES - ep, Ep), jnp.int32)], 0)
        ct = cnt.T  # [Ep, 128]: run_rows[e, d]
        at = align_rows(ct)  # run_rows_aligned
        u = (sub((LANES, LANES)) < lane((LANES, LANES))).astype(jnp.int32)
        rsa = _exact_dot(at, u)  # run_start_aligned: prefix over d

        def run_tiles(a, rs):
            """mirror_run_tiles: the tiles a padded run of a rows at rs spans."""
            last = rs + jnp.maximum(a, 1) - 1
            return jnp.where(
                a > 0,
                jnp.right_shift(last, tile_shift) - jnp.right_shift(rs, tile_shift) + 1,
                0,
            )

        recv_rows = jnp.sum(at, axis=0, keepdims=True)  # [1, 128]
        recv_rows_all = jnp.sum(ct, axis=0, keepdims=True)
        recv_tiles_all = jnp.sum(run_tiles(at, rsa), axis=0, keepdims=True)
        # recv_base[d, me, 0]: every row of the experts before this shard's.
        pre = jnp.sum(jnp.where(sub((Ep, LANES)) < first, at, 0), axis=0, keepdims=True)
        # This shard's G experts, rows first .. first + G, by a one-hot pick:
        # a dynamic sublane window would need first, so G, 8-aligned. Only the
        # counts are picked; they are <= t_local, so bf16-exact. The run starts
        # are not (they reach the total row count), but a row of rsa = at @ u is
        # that row of at times u, so the picked counts give them exactly.
        pick = (lane((G, Ep)) == first + sub((G, Ep))).astype(jnp.int32)
        my_c = _exact_dot_counts(pick, ct, t_local)  # [G, 128]
        my_a = _exact_dot(pick, at)
        my_rsa = _exact_dot(my_a, u)
        my_tiles = run_tiles(my_a, my_rsa)

        ltg = (lane((G, G)) < sub((G, G))).astype(jnp.int32)
        grp_off = _exact_dot(ltg, my_a)  # [G, 128]: prefix over local experts
        er_col = jnp.sum(my_a, axis=1, keepdims=True)  # expert_rows [G, 1]
        sb_col = jnp.sum(grp_off, axis=1, keepdims=True)  # slab base [G, 1]
        out_total = jnp.sum(my_a, axis=0, keepdims=True)  # [1, 128]
        contrib_base = jnp.sum(my_rsa, axis=0, keepdims=True)  # prefix of out_total

        rs_ref[...] = jnp.right_shift(my_rsa, ROWBLK_SHIFT)[:, :ep]
        al_ref[...] = jnp.right_shift(my_a, ROWBLK_SHIFT)[:, :ep]
        co_ref[...] = jnp.right_shift(contrib_base + grp_off, ROWBLK_SHIFT)[:, :ep]
        pd_ref[...] = jnp.right_shift(pre + grp_off, ROWBLK_SHIFT)[:, :ep]
        tr_ref[...] = my_c[:, :ep]
        er_ref[...] = er_col
        sb_ref[...] = sb_col

        # The visit list: experts by (rows descending, index ascending).
        ones = jnp.ones((8, LANES), jnp.int32)
        er_row = _exact_dot_nt(ones, my_a)[0:1, :]  # [1, G]
        key_col = sub((G, 1)) - er_col * G
        key_row = lane((1, G)) - er_row * G
        rank_col = jnp.sum((key_row < key_col).astype(jnp.int32), axis=1, keepdims=True)
        perm_row = jnp.sum(
            jnp.where(rank_col == lane((G, G)), sub((G, G)), 0), axis=0, keepdims=True
        )
        visit_ref[...] = jnp.minimum(perm_row, G - 1)

        # The count table, row by row as shard_count_vector lays it out.
        mine = (lane((1, LANES)) == me).astype(jnp.int32)
        other = 1 - mine
        my_true = jnp.sum(my_c, axis=0, keepdims=True)
        my_tile_sum = jnp.sum(my_tiles, axis=0, keepdims=True)
        n_active = jnp.sum((er_col > 0).astype(jnp.int32), axis=0, keepdims=True)
        counts = jnp.concatenate(
            [
                my_true * other,
                (recv_rows_all - my_true) * mine,
                out_total * other,
                (recv_rows - out_total) * mine,
                n_active * mine,
                my_tile_sum * other,
                (recv_tiles_all - my_tile_sum) * mine,
                my_tile_sum * mine,
            ],
            axis=0,
        )
        counts_ref[...] = counts[:, :ep]

        # -- 3. This shard's own selections: arrival row and mirror slot. -----
        e_row = payload_ref[:, pl.ds(0, TKp)]  # [1, TKp]
        e_row = jnp.where(lane((1, TKp)) < TK, e_row, e_total)
        e_col = jnp.broadcast_to(e_row, (8, TKp)).T[:, 0:1]  # [TKp, 1]
        valid = (e_col >= 0) & (e_col < e_total)
        e_lane = lane((TKp, Ep))
        # recv_base[me, e] at e = the pair's expert: rows before it here.
        before = (e_lane < e_col).astype(jnp.int32)
        pos_base_all = _exact_dot(before, at)  # [TKp, 128]
        pos_base = jnp.sum(
            jnp.where(lane((TKp, LANES)) == me, pos_base_all, 0), axis=1, keepdims=True
        )
        onehot = (e_lane == e_col).astype(jnp.int32)
        rs_low_all = _exact_dot(onehot, rsa & (tile_m - 1))
        rs_low = jnp.sum(
            jnp.where(lane((TKp, LANES)) == me, rs_low_all, 0), axis=1, keepdims=True
        )
        if TKp <= RANK_QUADRATIC_MAX_PAIRS:
            p_sub, j_lane = sub((TKp, TKp)), lane((TKp, TKp))
            same = (e_col == e_row) & (j_lane < p_sub) & (j_lane < TK)
            rank_all = jnp.sum(same.astype(jnp.int32), axis=1, keepdims=True)
            same_blk = same & (
                jnp.right_shift(j_lane, block_shift)
                == jnp.right_shift(p_sub, block_shift)
            )
            rank_blk = jnp.sum(same_blk.astype(jnp.int32), axis=1, keepdims=True)
        else:
            rank_all, rank_blk = chunked_ranks(e_col, onehot, valid)
        pos = jnp.where(valid, pos_base + rank_all, rank_blk)
        mirror = jnp.where(
            valid,
            rank_all
            + (jnp.right_shift(pos_base, tile_shift) + 2 * e_col) * tile_m
            + rs_low,
            rank_blk,
        )
        pos_ref[...] = pos[:TK]
        mir_ref[...] = mirror[:TK]

        if "place" in _skip:
            if pairs_copy is not None:
                pairs_copy.wait()
            for c in zeroing:
                c.wait()
        elif vector_place:
            # -- 4v. The slab tables by vector passes (module docstring). ------
            t2 = sb_col + my_rsa  # [G, 128]: slab row where run (g, s) starts
            live_total = jnp.sum(er_col, axis=0, keepdims=True)  # [1, 1]
            # lst[g, s]: source s's live pairs to this shard's experts before
            # g, i.e. where its expert-g pairs start in its local order.
            lst = _exact_dot_counts(ltg, my_c, t_local)  # [G, 128]
            # qa[b, s]: source s's entries in slab rows below block b's.
            blk_lo = jnp.left_shift(sub((blk_v, LANES)), 7)
            qa = jnp.zeros((blk_v, LANES), jnp.int32)
            for g in range(G):
                qa = qa + jnp.clip(blk_lo - t2[g : g + 1, :], 0, my_c[g : g + 1, :])
            qa_v[...] = qa
            stage[pl.ds(st_misc, 8), :] = jnp.concatenate(
                [
                    jnp.where(lane((1, LANES)) == 0, live_total, 0),
                    my_true,
                    jnp.zeros((6, LANES), jnp.int32),
                ],
                0,
            )
            stage_copy = pltpu.make_async_copy(stage, stage_sm, sems.at[_SEM_STAGE])
            qa_copy = pltpu.make_async_copy(qa_v, qa_sm, sems.at[_SEM_PAIRS])
            stage_copy.start()
            qa_copy.start()
            tok_row = tok_of(lane((1, TKp)))

            def src_row(s, col, n):
                """Row s of gbuf's columns col..col + n, as [1, n].

                A dynamic single-sublane load is not lowered, so this loads the
                aligned group of 8 rows holding it (all ep rows below 8) and
                selects the row.
                """
                if ep % 8 == 0:
                    g0 = pl.multiple_of(jnp.left_shift(jnp.right_shift(s, 3), 3), 8)
                    grp, at, nr = gbuf[pl.ds(g0, 8), pl.ds(col, n)], s & 7, 8
                else:
                    grp, at, nr = gbuf[:, pl.ds(col, n)], s, ep
                return jnp.sum(
                    jnp.where(sub((nr, n)) == at, grp, 0), axis=0, keepdims=True
                )

            # a + b: per source, rank its live pairs, then compact them.
            def per_source_v(s, carry):
                e_s = src_row(s, 0, TKp)  # [1, TKp]
                g_s = e_s - first
                live_s = (g_s >= 0) & (g_s < G) & (lane((1, TKp)) < TK)
                t2_col = jnp.sum(
                    jnp.where(lane((G, LANES)) == s, t2, 0), axis=1, keepdims=True
                )
                lst_col = jnp.sum(
                    jnp.where(lane((G, LANES)) == s, lst, 0), axis=1, keepdims=True
                )
                run_before = jnp.zeros((G, 1), jnp.float32)
                q_parts, row_parts = [], []
                for start in range(0, TKp, place_c):
                    n = min(place_c, TKp - start)
                    g_c = g_s[:, start : start + n]
                    oh = (sub((G, n)) == g_c) & live_s[:, start : start + n]
                    oh_f = oh.astype(jnp.float32)
                    if "rank" in _skip:
                        before = jnp.broadcast_to(run_before, (G, n))
                    else:
                        before = (
                            jnp.dot(
                                _as_bf16(oh.astype(jnp.int32)),
                                upper_v[:n, :n],
                                preferred_element_type=jnp.float32,
                            )
                            + run_before
                        )
                    rank = jnp.sum(oh_f * before, axis=0, keepdims=True).astype(
                        jnp.int32
                    )
                    q_parts.append(
                        jnp.sum(jnp.where(oh, lst_col, 0), axis=0, keepdims=True) + rank
                    )
                    row_parts.append(
                        jnp.sum(jnp.where(oh, t2_col, 0), axis=0, keepdims=True) + rank
                    )
                    run_before = run_before + jnp.sum(oh_f, axis=1, keepdims=True)
                q_s = jnp.where(live_s, jnp.concatenate(q_parts, 1), -1)
                row1 = jnp.concatenate(row_parts, 1) + 1  # 0 marks no entry
                tok = s * t_local + tok_row
                planes = [
                    row1 & 255,
                    jnp.right_shift(row1, 8),
                    tok & 255,
                    jnp.right_shift(tok, 8),
                ]
                if quantized and "scale" not in _skip:
                    bits = src_row(s, scale_at, t_lp)  # [1, t_lp]
                    sbytes = jnp.concatenate(
                        [jnp.right_shift(bits, 8 * k) & 255 for k in range(4)]
                        + [jnp.zeros((4, t_lp), jnp.int32)],
                        0,
                    )
                    # [8, TKp]: the scale bytes of each pair's token
                    per_pair = jnp.concatenate(
                        [
                            jnp.dot(
                                _as_bf16(sbytes),
                                expand_v[:, start : start + min(place_c, TKp - start)],
                                preferred_element_type=jnp.float32,
                            )
                            for start in range(0, TKp, place_c)
                        ],
                        1,
                    ).astype(jnp.int32)
                    planes += [per_pair[k : k + 1] for k in range(4)]
                else:
                    planes.append(jnp.zeros((4, TKp), jnp.int32))
                planes = jnp.concatenate(planes, 0)  # [PLACE_PLANES, TKp]

                def compact(j, carry):
                    # COMPACT_UNROLL output blocks a trip, each a sum of
                    # independent chunk dots (a tree, not a chain), so the
                    # dots of a trip can overlap.
                    for u in range(COMPACT_UNROLL):
                        q0 = pl.multiple_of((j * COMPACT_UNROLL + u) * LANES, LANES)
                        parts = []
                        for start in range(0, TKp, place_c):
                            n = min(place_c, TKp - start)
                            hit = q_s[:, start : start + n] == q0 + sub((LANES, n))
                            parts.append(
                                place_dot(
                                    planes[:, start : start + n],
                                    _as_bf16(hit.astype(jnp.int32)),
                                )
                            )
                        place_v[s, :, pl.ds(q0, LANES)] = _tree_sum(parts).astype(
                            jnp.int32
                        )
                    return carry

                n_s = stage_sm[st_ns, s]
                if "compact" in _skip:
                    place_v[s, :, pl.ds(0, LANES)] = planes[:, :LANES]
                else:
                    # A trip's last blocks may run past n_s: they compact
                    # nothing (no q matches) into lanes below qcap.
                    per_trip = COMPACT_UNROLL * LANES
                    lax.fori_loop(0, (n_s + (per_trip - 1)) // per_trip, compact, carry)
                return carry

            carry0 = jnp.int32(0)
            stage_copy.wait()
            lax.fori_loop(0, ep, per_source_v, carry0)
            qa_copy.wait()

            # c: fill the slab from every source's window, 8 blocks at a time
            # so each store is one aligned sublane group.
            n_chunks = jnp.right_shift(stage_sm[st_misc, 0] + (LANES - 1), 7)

            n_src = min(ep, FILL_SOURCES)

            def fill_block(b):
                """Block b's [planes, 128] from every source's 256-entry window.

                n_src sources' windows go side by side into one dot, so a
                block is one wide MXU product instead of a chain of small
                ones; past FILL_SOURCES sources the groups are summed.
                """
                r1 = jnp.left_shift(b, 7) + 1 + sub((LANES, 2 * LANES))

                def sources(s0):
                    ws, hits = [], []
                    for k in range(n_src):
                        s = s0 + k
                        base = pl.multiple_of(
                            jnp.left_shift(jnp.right_shift(qa_sm[b, s], 7), 7), LANES
                        )
                        w = place_v[s, :, pl.ds(base, 2 * LANES)]  # [planes, 256]
                        ws.append(w)
                        hits.append((w[0:1] + jnp.left_shift(w[1:2], 8)) == r1)
                    hit = jnp.concatenate(hits, 1).astype(jnp.int32)
                    return place_dot(jnp.concatenate(ws, 1), _as_bf16(hit))

                if ep == n_src:
                    acc = sources(0)
                else:
                    acc = lax.fori_loop(
                        0,
                        ep // n_src,
                        lambda i, a: a + sources(i * n_src),
                        jnp.zeros((PLACE_PLANES, LANES), jnp.float32),
                    )
                return acc.astype(jnp.int32)

            def fill_group(i, carry):
                accs = [fill_block(i * 8 + k) for k in range(8)]
                g0 = pl.multiple_of(i * 8, 8)
                tg_v[pl.ds(g0, 8), :] = jnp.concatenate(
                    [a[2:3] | jnp.left_shift(a[3:4], 8) for a in accs], 0
                )
                if quantized:
                    sc_v[pl.ds(g0, 8), :] = jnp.concatenate(
                        [
                            a[4:5]
                            | jnp.left_shift(a[5:6], 8)
                            | jnp.left_shift(a[6:7], 16)
                            | jnp.left_shift(a[7:8], 24)
                            for a in accs
                        ],
                        0,
                    )
                return carry

            if "fill" not in _skip:
                lax.fori_loop(0, jnp.right_shift(n_chunks + 7, 3), fill_group, carry0)

            # -- 6v. Into the SMEM tables, then out as the scalar walk does. ---
            to_sm = [
                pltpu.make_async_copy(
                    tg_v.at[pl.ds(0, tg_rows)], tg_sm, sems.at[_SEM_ZERO]
                )
            ]
            if quantized:
                to_sm.append(
                    pltpu.make_async_copy(
                        sc_v.at[pl.ds(0, sc_rows)], sc_sm, sems.at[_SEM_ZERO]
                    )
                )
            for c in to_sm:
                c.start()
            for c in to_sm:
                c.wait()

            def chunk_copies_v(j):
                chunk = pl.ds(j, 1)
                cps = [
                    pltpu.make_async_copy(
                        tg_sm.at[chunk], tg_hbm.at[chunk], sems.at[_SEM_OUT]
                    )
                ]
                if quantized:
                    cps.append(
                        pltpu.make_async_copy(
                            sc_sm.at[chunk], sc_hbm.at[chunk], sems.at[_SEM_OUT]
                        )
                    )
                return cps

            def start_v(j, carry):
                for c in chunk_copies_v(j):
                    c.start()
                return carry

            def wait_v(j, carry):
                for c in chunk_copies_v(j):
                    c.wait()
                return carry

            lax.fori_loop(0, n_chunks, start_v, carry0)
            lax.fori_loop(0, n_chunks, wait_v, carry0)
        else:
            # -- 4. Which gathered pairs land here, as a bitmask per source. -----
            pr = gbuf[:, pl.ds(0, TKp)]  # [ep, TKp]
            live = (pr >= first) & (pr < first + G) & (lane((ep, TKp)) < TK)
            live = live.astype(jnp.int32)
            p_i, w_i = sub((TKp, LANES)), lane((TKp, LANES))
            in_word = jnp.right_shift(p_i, 5) == w_i
            bit = p_i & (WORD_BITS - 1)
            pow16 = jnp.left_shift(1, bit & 15)
            lo = _exact_dot(live, jnp.where(in_word & (bit < 16), pow16, 0))
            hi = _exact_dot(live, jnp.where(in_word & (bit >= 16), pow16, 0))
            words = lo | jnp.left_shift(hi, 16)  # [ep, 128]: n_words live
            # Row of the run (g, s) starts at: slab base + run start.
            t2 = sb_col + my_rsa  # [G, 128], s on lanes
            live_total = jnp.sum(er_col, axis=0, keepdims=True)  # [1, 1]
            stage[pl.ds(0, ep), :] = words
            stage[pl.ds(st_t2, G), :] = t2
            stage[pl.ds(st_misc, 8), :] = jnp.broadcast_to(
                jnp.where(lane((1, LANES)) == 0, live_total, 0), (8, LANES)
            )
            stage_copy = pltpu.make_async_copy(stage, stage_sm, sems.at[_SEM_STAGE])
            stage_copy.start()
            stage_copy.wait()
            pairs_copy.wait()
            for c in zeroing:
                c.wait()

            # -- 5. Scalar placement of the live pairs. --------------------------
            for g in range(G):
                cnt_sm[g] = jnp.int32(0)

            def per_source(s, carry):
                for w in range(n_words):

                    def place(m, *, w=w):
                        lsb = m & (-m)
                        p = w * WORD_BITS + _bit_index(lsb)
                        g = pairs_sm[s, p] - first
                        c = cnt_sm[g]
                        c = jnp.where(jnp.right_shift(c, 16) == s, c & 0xFFFF, 0)
                        row = stage_sm[st_t2 + g, s] + c
                        cnt_sm[g] = jnp.left_shift(s, 16) | (c + 1)
                        tl = tokp_ref[p]
                        r_hi = jnp.right_shift(row, 7)
                        r_lo = row & (LANES - 1)
                        tg_sm[r_hi, r_lo] = s * t_local + tl
                        if quantized:
                            sc_sm[r_hi, r_lo] = pairs_sm[s, scale_at + tl]
                        return m ^ lsb

                    lax.while_loop(lambda m: m != 0, place, stage_sm[s, w])
                return carry

            lax.fori_loop(0, ep, per_source, jnp.int32(0))

            # -- 6. The live row range out; the rest stays the aliased zero. ------
            n_chunks = jnp.right_shift(stage_sm[st_misc, 0] + (LANES - 1), 7)

            def chunk_copies(j):
                chunk = pl.ds(j, 1)
                cps = [
                    pltpu.make_async_copy(
                        tg_sm.at[chunk], tg_hbm.at[chunk], sems.at[_SEM_OUT]
                    )
                ]
                if quantized:
                    cps.append(
                        pltpu.make_async_copy(
                            sc_sm.at[chunk], sc_hbm.at[chunk], sems.at[_SEM_OUT]
                        )
                    )
                return cps

            def start(j, carry):
                for c in chunk_copies(j):
                    c.start()
                return carry

            def wait(j, carry):
                for c in chunk_copies(j):
                    c.wait()
                return carry

            lax.fori_loop(0, n_chunks, start, jnp.int32(0))
            lax.fori_loop(0, n_chunks, wait, jnp.int32(0))

        # -- 7. The token rows: every peer's block in, ours out. -------------
        # Every incoming copy is one block, the size of ours, so ep - 1 waits
        # of our own descriptors' size count them all in.
        for c in row_sends:
            c.wait_recv()
        for c in row_sends:
            c.wait_send()
        if own_rows is not None:
            own_rows.wait()

    vmem = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    i32 = jnp.int32
    out_shape = (
        *(jax.ShapeDtypeStruct((G, ep), i32) for _ in range(5)),
        jax.ShapeDtypeStruct((G, 1), i32),
        jax.ShapeDtypeStruct((G, 1), i32),
        jax.ShapeDtypeStruct((1, G), i32),
        jax.ShapeDtypeStruct((8, ep), i32),
        jax.ShapeDtypeStruct((TK, 1), i32),
        jax.ShapeDtypeStruct((TK, 1), i32),
        jax.ShapeDtypeStruct((tg_out_rows, LANES), i32),
        jax.ShapeDtypeStruct((sc_rows, LANES), i32),
    )
    in_specs = [vmem, hbm, hbm]
    out_specs = [vmem] * 11 + [hbm, hbm]
    if rows is not None:
        row_shape, row_dtype = rows
        # The token rows come in and go out in HBM; the kernel only DMAs them.
        in_specs.append(hbm)
        out_specs.append(hbm)
        out_shape = (
            *out_shape,
            jax.ShapeDtypeStruct((ep * t_local, *row_shape), jnp.dtype(row_dtype)),
        )
    if vector_place:
        scratch_shapes = (
            pltpu.VMEM((ep, width_g), i32),
            pltpu.VMEM((st_rows, LANES), i32),
            pltpu.VMEM((ep, PLACE_PLANES, qcap), i32),  # compacted entries
            pltpu.VMEM((blk_v, LANES), i32),  # token-gather table
            pltpu.VMEM((blk_v, LANES), i32),  # scale slab
            pltpu.VMEM((blk_v, LANES), i32),  # window starts
            pltpu.SMEM((blk_v, LANES), i32),
            pltpu.SMEM((st_rows, LANES), i32),
            pltpu.SMEM((tg_rows, LANES), i32),
            pltpu.SMEM((sc_rows, LANES), i32),
            pltpu.VMEM((place_c, place_c), jnp.bfloat16),  # strict upper
            # pair -> token one-hot; a placeholder when there are no scales
            pltpu.VMEM((t_lp, TKp) if quantized else (16, LANES), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((_N_SEMS,)),
        )
    else:
        scratch_shapes = (
            pltpu.VMEM((ep, width_g), i32),
            pltpu.VMEM((st_rows, LANES), i32),
            pltpu.VMEM((max(sc_rows, tg_rows), LANES), i32),
            pltpu.SMEM((ep, psw), i32),
            pltpu.SMEM((st_rows, LANES), i32),
            pltpu.SMEM((tg_rows, LANES), i32),
            pltpu.SMEM((sc_rows, LANES), i32),
            pltpu.SMEM((g8,), i32),
            pltpu.SemaphoreType.DMA((_N_SEMS,)),
        )
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
            grid=(),
        ),
        out_shape=out_shape,
        # Operands count the two scalar prefetches: (rank, tokp, payload,
        # tg_zero, sc_zero[, rows]).
        input_output_aliases={3: 11, 4: 12},
        compiler_params=pltpu.CompilerParams(
            # No has_side_effects: every output is consumed, and torch_tpu's
            # SPMD re-partitioning refuses a side-effecting custom call
            # ("Side-effect HLO must have sharding").
            collective_id=ROUTE_PLAN_COLLECTIVE_ID,
        ),
        name=f"fused_ep_moe_v2_route_plan_ep{ep}_g{G}_t{t_local}"
        + ("_rows" if rows is not None else "")
        + ("_vplace" if vector_place else ""),
    )
    tokp = np.zeros((TKp,), np.int32)
    tokp[:TK] = np.arange(TK) // topk

    def fn(payload, rank, token_rows=None):
        """payload [width] i32 (this shard's), rank [1, 1] i32 -> RoutePlan.

        Built with `rows`, it also takes this shard's token rows [t_local,
        *shape] and returns (RoutePlan, every shard's rows [ep * t_local,
        *shape] in shard order), what lax.all_gather(tiled=True) returns.
        """
        if (token_rows is None) != (rows is None):
            raise ValueError("token_rows must be given exactly when built with rows")
        if rows is not None:
            assert token_rows is not None
            if tuple(token_rows.shape) != (
                t_local,
                *rows[0],
            ) or token_rows.dtype != jnp.dtype(rows[1]):
                raise ValueError(
                    f"token_rows must be {jnp.dtype(rows[1])}{[t_local, *rows[0]]}, "
                    f"got {token_rows.dtype}{list(token_rows.shape)}"
                )
        if payload.dtype != jnp.int32 or tuple(payload.shape) != (width,):
            raise ValueError(
                f"payload must be int32[{width}], "
                f"got {payload.dtype}{list(payload.shape)}"
            )
        payload = jnp.pad(payload, (0, width_p - width)).reshape(1, width_p)
        operands = [
            rank.astype(i32).reshape(1),
            jnp.asarray(tokp),
            payload,
            jnp.zeros((tg_out_rows, LANES), i32),
            jnp.zeros((sc_rows, LANES), i32),
        ]
        if rows is not None:
            operands.append(token_rows)
        outs = call(*operands)
        rs, al, co, pd, tr, er, sb, visit, counts, pos, mir, tg, sc = outs[:13]
        plan = RoutePlan(
            kernel_tables=(rs, al, co, pd, tr),
            token_gather=tg.reshape(-1),
            expert_rows=er.reshape(G),
            slab_base=sb.reshape(G),
            scale_slab=lax.bitcast_convert_type(sc, jnp.float32) if quantized else None,
            visit=visit.reshape(G),
            counts=counts,
            pos=pos.reshape(t_local, topk),
            mirror_pos=mir.reshape(t_local, topk),
        )
        return plan if rows is None else (plan, outs[13])

    return fn


_CACHE = {}
_CACHE_LOCK = threading.Lock()


def build_route_plan(**kwargs):
    """Memoizing front door (pallas keys its trace cache on the kernel object)."""
    key = tuple(sorted((k, str(v)) for k, v in kwargs.items()))
    fn = _CACHE.get(key)
    if fn is None:
        with _CACHE_LOCK:
            fn = _CACHE.get(key)
            if fn is None:
                fn = _build_route_plan(**kwargs)
                _CACHE[key] = fn
    return fn
