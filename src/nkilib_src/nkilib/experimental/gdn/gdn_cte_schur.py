# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
GDN chunked prefill, SCHUR-COMPLEMENT intra-chunk inverse (level-major grouped).

The default algorithm behind `gdn_cte`, and the faster of the two at every benchmarked
shape (see the family README for the table). Same math as FLA/CUDA
chunk_gated_delta_rule; specific to this implementation is how (I + A)^-1 is formed and
how the work is ordered.

  INVERSE   Schur complement on a 2x2 block-triangular matrix, applied recursively:
            inv([[P, 0], [R, Q]]) = [[P^-1, 0], [-Q^-1 R P^-1, Q^-1]]. Block size doubles
            per level from 1 to CHUNK, so a CHUNK x CHUNK inverse is log2(CHUNK) = 7 merge
            levels. Written literally that is 127 tiny block operations; because every
            block of one level lands in a DISJOINT region of the same tile, one tile-wide
            chain resolves a whole level at once -- 12 matmuls instead of 127. No power of
            A is formed, so nothing depends on A being small.
  ORDER     the LOOP NEST IS INVERTED relative to a per-chunk implementation: the merge
            LEVEL is the outer loop and the CHUNK the inner one.

Three stages, by what each depends on:

  STAGE 1  per chunk, STATE-INDEPENDENT: load, cumulative gate, decay matrix M, A, and
           every state-independent stage-3 operand.
  LEVEL 0  the first merge level, LEVEL-MAJOR over the group like stage 2 -- NOT part of
           stage 1, which is per chunk.
  STAGE 2  the remaining block-merge levels, LEVEL-MAJOR over the group. Do not merge
           these sub-loops back into a per-chunk loop.
  STAGE 3  the recurrent part, sequential over the group. The only stage that touches the
           carried state.

Algorithm (per chunk of CHUNK tokens):
  1. log_G[s] = cumsum(g_log[..s]), as a prefix sum along the FREE axis on the vector engine
     -- one instruction for the whole group at once -- then transposed once so each chunk's
     per-token column is a free slice.
  2. A = beta * M * (k^T k); only its strictly lower triangle is ever read.
  3. (I + A)^-1 by the recursive block merge above. Level 0 (block size 1) is pure
     elementwise because Inv == I there, and it builds Inv, so its transpose hands the
     first merge level both orientations. Inv_T is what the levels carry, in the MATMUL
     OPERAND dtype; Inv is re-derived per level as its transpose.
  4. o = G * (q^T S0) + (M * (q^T k)) @ delta,  where delta = (I+A)^-1 b_vec and
     b_vec = beta*v - (beta*G) * (k^T S0)
  5. S_new = G_last * S0 + ((G_last / G) * k)^T @ delta.

NUMERICS. The COMPUTE DTYPE is the dtype of `query` at trace time: it sets the matmul
operands, the q/k/v tiles and `out`. The recurrent state is always fp32 (it accumulates
across the whole sequence) and PSUM accumulates fp32 whatever the operand width.

OPTIMIZATIONS over the original kernel, each tagged [name] where it appears in the code.
"2-byte" ones apply at a bf16/fp16 compute dtype only; fp32 keeps the original code there.
Measured on trn2, bf16, LNC=2; overall B=1 Hk=2 Hv=4 S=4096 went 535 -> 234 us.
  [lane-sets]    `lane_set_size` lanes share the group loop and stage 3 is emitted
                 step-major across them, so independent recurrences fill each other's
                 dependency waits (-15% at 2 lanes/core, -19% at 8).
  [kshare]       lanes of one (batch, key head) load q/k and compute k^T k, q^T k once
                 (S=4096: 269 -> 235 us).
  [overlap]      a lane set that is one share group of >= 2 lanes merges its group in two
                 halves and emits the first half's stage 3 between the second half's levels.
  [half-merge]   2-byte: a level changes only Inv_T's Q columns (the second block of every
                 pair) and reads only Inv's P columns, so stage 2 works on half-width tiles,
                 two chunks (a UNIT) per instruction; R's mask moves onto Mid's evacuation
                 and Inv comes from an identity matmul (304 -> 234 us).
  [psum-acc]     2-byte: stage 2's add accumulates in PSUM onto an identity-matmul seed.
  [gate-cols]    the per-chunk gate columns are computed for the whole group at once, and
                 beta rides log_G's transpose.
  [m-psum]       M is one exp activation reading the log_G spread from PSUM; a +BIG matmul
                 into the same bank masks the strict upper triangle.
  [hi-lo]        2-byte: the log_G spread is two bf16 matmuls (hi + lo), not one fp32.
  [wt-direct]    2-byte: W_T = (scale * M^T) * (k^T q), no transpose (240 -> 234 us).
  [a-stt]        A is one stt from PSUM, in the compute dtype, with no strict-lower mask.
  [narrow-masks] 2-byte: masks in the compute dtype, for the vector engine's 2x mode.
  [s3-order]     stage 3 emits the state update before the output (-3.7%).
  [state-split]  stage 3's two state writes: one at fp32; 2-byte with >= 2 lanes, the
                 vector engine writes fp32 and the scalar engine narrows (253 -> 234 us).
  [delta-copy]   delta is evacuated by a scalar-engine tensor_copy, not activation(copy).
"""

import math
from types import SimpleNamespace
from typing import Optional

import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from .gdn_cte_utils import (
    CHUNK,
    COPY_ENGINE,
    IDX_EYE,
    IDX_NEG_OFF,
    IDX_OFF0,
    IDX_TRIL_STRICT,
    IDX_UPPER_NEG,
    MAX_HEAD_DIM,
    N_MASKS,
    N_MERGE_LEVELS,
    group_layout,
    transpose_tile,
)

# Chunks per grouped inverse. `group_layout` CLAMPS it to the chunk count, then splits into
# full groups of that width plus one residual group of the remainder.
DEFAULT_GROUP_SIZE = 8

# Upper bound on `group_size`: an SBUF/PSUM bound. At the stage-2 peak a group holds several
# (CHUNK, CHUNK) tiles PER MEMBER -- the interaction, Inv_T, Inv, R, Mid and W_T -- plus one
# live PSUM bank per member, so the footprint grows with `group_size` at that multiple.
MAX_GROUP_SIZE = 16

# [lane-sets] Lanes per set. Each lane holds its own group of stage-2 tiles, so the footprint
# grows with `lane_set_size * group_size`; 4 measured best (group size 8 stays the optimum).
DEFAULT_LANE_SET_SIZE = 4
MAX_LANE_SET_SIZE = 4


def _round_robin(generators):
    """Advance each generator one step at a time, in turn, until all are exhausted."""
    done = object()
    generators = list(generators)
    while generators:
        generators = [gen for gen in generators if next(gen, done) is not done]


def gdn_cte_schur(
    query: nl.NkiTensor,
    key: nl.NkiTensor,
    value: nl.NkiTensor,
    g_log: nl.NkiTensor,
    beta: nl.NkiTensor,
    mask_pack: nl.NkiTensor,
    scale: float = 1.0,
    group_size: int = DEFAULT_GROUP_SIZE,
    recurrent_state: Optional[nl.NkiTensor] = None,
    lane_set_size: int = DEFAULT_LANE_SET_SIZE,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Chunked gated delta-rule (GDN) prefill kernel, Schur-complement intra-chunk inverse.

    Computes the gated delta-rule linear-attention recurrence in chunk-parallel form,
    forming (I + A)^-1 by a recursive Schur-complement block merge with the merge level as
    the OUTER loop, so each sub-loop emits `group_size` independent same-kind operations and
    the per-level dependency stall is amortized across the group. Requires S a multiple of
    CHUNK=128 and head dims at most MAX_HEAD_DIM=128. The grouping needs enough chunks to
    amortize; below `group_size` chunks the width is clamped to the chunk count, so the whole
    sequence runs as ONE group of everything it has.

    Dimensions:
        B: Batch size
        Hk: Key/query head count
        Hv: Value head count, a multiple of Hk (GQA ratio Hv // Hk)
        Dk: Key/query/state head dimension (<= 128; 128 is the efficient value)
        Dv: Value/state head dimension (<= 128, and independent of Dk)
        S: Sequence length (must be a multiple of CHUNK)
        CHUNK: Chunk length (128)
        GROUP: Chunks per grouped inverse (`group_size`), plus a residual group of
            S/CHUNK mod GROUP when the split is not exact

    Args:
        query (nl.NkiTensor): [B, Hk, S, Dk], Query tensor in HBM, TOKEN-major. ITS DTYPE
            SETS THE COMPUTE DTYPE for the whole kernel. Must be L2-normalized, see Notes.
        key (nl.NkiTensor): [B, Hk, S, Dk], Key tensor in HBM, TOKEN-major, L2-normalized,
            same dtype as `query`.
        value (nl.NkiTensor): [B, Hv, S, Dv], Value tensor in HBM, same dtype as `query`.
        g_log (nl.NkiTensor): [B, Hv, S], Per-token log-decay (negative) in HBM, fp32.
        beta (nl.NkiTensor): [B, Hv, S], Per-token update strength in (0, 1) in HBM.
        mask_pack (nl.NkiTensor): [N_MASKS, CHUNK, CHUNK], Constant mask pack in HBM,
            fp32. Build it with `build_mask_pack()`.
        scale (float): Query scaling, typically 1/sqrt(Dk). Applied ON DEVICE: free on the
            `W_T` transpose evacuation, which runs either way, plus ONE (CHUNK, 1) pass per
            chunk to carry it on the gate column when `scale != 1.0`.
        group_size (int): Chunks per grouped inverse, honored whenever the sequence has at
            least that many chunks: with `group_width = min(group_size, n_chunks)`, the chunk
            count runs as full groups of `group_width` plus one residual group of
            `n_chunks % group_width`. Defaults to DEFAULT_GROUP_SIZE, the measured optimum.
        recurrent_state (Optional[nl.NkiTensor]): [B, Hv, Dk, Dv] fp32, OPTIONAL MUTABLE IN/OUT.
            Supplied, it is aliased to the second output, updated IN PLACE, and its
            incoming contents are the initial state. Omitted, the output is allocated and
            the state starts at zero with no load emitted.
        lane_set_size (int): [lane-sets] Lanes (batch x value-head pairs) of a shard that go
            through the group loop together; the rest form one smaller set. 1 = one at a time.

    Returns:
        out (nl.NkiTensor): [B, Hv, S, Dv], Output hidden states in HBM in the compute
            dtype, HEAD-major and UN-normalized (no fused output epilogue).
        recurrent_state (nl.NkiTensor): [B, Hv, Dk, Dv], Final recurrent state, always fp32 --
            the caller's buffer when one was supplied.

    Notes:
        - S must be divisible by CHUNK=128; Dk and Dv must be at most MAX_HEAD_DIM=128.
          Dk = Dv is NOT required.
        - Hv must be divisible by Hk; value head h reads key/query head h // (Hv//Hk).
        - `group_size` is honored whenever the sequence has at least that many chunks, and
          clamped to the chunk count below that: full groups plus ONE residual group at its
          own width, so no padding beyond CHUNK is needed. The residual group
          changes only emission order -- output verified bit-identical to group_size=1.

    Pseudocode:
        # Every matmul below contracts its STATIONARY operand: nc_matmul(stationary=S,
        # moving=M) computes S^T @ M, so each product is written with that transpose explicit.
        state = recurrent_state or 0
        # group_width = min(group_size, n_chunks) chunks at a time, then one last group of
        # n_chunks % group_width if any
        for group in full_groups + ([residual_group] if n_chunks % group_width else []):
            log_G = cumsum(g_log[group])          # one vector instruction for the group
            # STAGE 1: per chunk, state-independent
            for member in range(n_group_chunks):
                M = exp(log_G[r] - log_G[s]) masked   # log_G from the group prefix sum
                A = beta * M * (k^T k)
                cache A, scale*W_T = (M * q^T k)^T, (G_last/G) * k^T, beta*v, and the
                      gate columns beta*G, scale*G, G_last
            # LEVEL 0 of the merge: elementwise, because Inv == I at block size 1
            for member: Inv[member]   = I - A[member] * off0
            for member: Inv_T[member] = transpose(Inv[member])
            # STAGE 2: block-merge levels, LEVEL-MAJOR over the group. Inv arrives from
            # level 0 already, so only later levels pay for the transpose.
            # (2-byte compute dtype: half-width and two chunks per instruction, [half-merge])
            for level in merge_levels:            # block sizes 2, 4, ... 64
                if level > 0: for member: Inv[member] = transpose(Inv_T[member])
                for member: R[member]     = A[member] * neg_off_mask
                for member: Mid[member]   = R[member]^T @ Inv_T[member]
                for member: Off_T[member] = Inv[member]^T @ Mid[member]   # left in PSUM
                for member: Inv_T[member] = Inv_T[member] + Off_T[member]
            # STAGE 3: recurrent, sequential over the group ([lane-sets]: each line for
            # every lane of the set before the next line)
            for member in range(n_group_chunks):
                b_vec = beta*v - (beta*G) * (k^T state)
                delta = Inv_T^T @ b_vec                # = (I + A)^-1 b_vec
                out[chunk] = (scale*G) * (q^T state) + (scale*W_T)^T @ delta
                state = G_last * state + ((G_last/G) * k)^T @ delta
        return out, state
    """
    batch, n_k_heads, seqlen, key_head_dim = query.shape
    n_v_heads = value.shape[1]
    value_head_dim = value.shape[-1]

    # q and k contract against each other in k^T k and q^T k, so their head dims must match.
    kernel_assert(
        key_head_dim == key.shape[-1],
        f"query and key must have the same head dim, got {key_head_dim} and {key.shape[-1]}",
    )
    kernel_assert(
        key_head_dim <= MAX_HEAD_DIM and value_head_dim <= MAX_HEAD_DIM,
        f"head dims must be at most MAX_HEAD_DIM={MAX_HEAD_DIM}, got key_head_dim="
        f"{key_head_dim} and value_head_dim={value_head_dim}",
    )
    kernel_assert(
        seqlen >= CHUNK and seqlen % CHUNK == 0,
        f"seqlen must be a positive multiple of CHUNK={CHUNK}, got {seqlen}",
    )
    kernel_assert(
        n_v_heads % n_k_heads == 0,
        f"n_v_heads must be divisible by n_k_heads, got {n_v_heads} and {n_k_heads}",
    )
    kernel_assert(
        mask_pack.shape[0] == N_MASKS,
        f"mask_pack must have {N_MASKS} planes, got {mask_pack.shape[0]} -- build it with build_mask_pack()",
    )
    kernel_assert(
        mask_pack.shape[1] == CHUNK and mask_pack.shape[2] == CHUNK,
        f"mask_pack planes must be {CHUNK}x{CHUNK}, got {mask_pack.shape[1]}x{mask_pack.shape[2]}",
    )
    kernel_assert(
        1 <= group_size <= MAX_GROUP_SIZE,
        f"group_size must be in [1, {MAX_GROUP_SIZE}], got {group_size}.",
    )
    kernel_assert(
        1 <= lane_set_size <= MAX_LANE_SET_SIZE,
        f"lane_set_size must be in [1, {MAX_LANE_SET_SIZE}], got {lane_set_size}.",
    )

    v_heads_per_k_head = n_v_heads // n_k_heads
    n_chunks = seqlen // CHUNK

    """SPMD SHARDING OVER (BATCH x VALUE HEAD) PAIRS. Call each pair a LANE: it owns one
    (Dk, Dv) recurrence, one slice of `out` and one slice of the state, and shares nothing with
    any other lane. So the whole `batch * n_v_heads` set is one flat list of independent work,
    and splitting it needs no communication and no reduction."""
    n_shards = nl.num_programs(axes=0)
    shard_id = nl.program_id(axis=0)
    n_lanes = batch * n_v_heads
    lanes_per_shard, extra_lanes = divmod(n_lanes, n_shards)
    if shard_id < extra_lanes:
        lanes_per_shard += 1
    lane_start = shard_id * (n_lanes // n_shards) + min(shard_id, extra_lanes)
    # `n_full_groups` groups of `group`, then ONE residual group of what is left, so
    # `group_size` holds at every sequence length (see `group_layout`).
    group_width, n_full_groups, residual = group_layout(n_chunks, group_size)
    group_widths = [group_width]
    group_counts = [n_full_groups]
    group_offsets = [0]
    if residual:
        group_widths.append(residual)
        group_counts.append(1)
        group_offsets.append(n_full_groups * group_width)

    # COMPUTE DTYPE from the query tensor: it governs the matmul operands, the q/k/v
    # tiles and `out`. The state and PSUM stay fp32.
    compute_dtype = query.dtype
    # The 2-byte-only optimizations (see the module docstring) switch on this.
    two_byte = compute_dtype != nl.float32

    out = nl.ndarray((batch, n_v_heads, seqlen, value_head_dim), dtype=compute_dtype, buffer=nl.shared_hbm)

    """`recurrent_state` is an OPTIONAL MUTABLE IN/OUT. Supplied -> a device operand aliased
    to output 1, so its incoming contents are the initial state and the caller's buffer is
    updated in place. Omitted -> allocate the output and start from zero, emitting no load."""
    state_is_input = recurrent_state is not None
    if not state_is_input:
        recurrent_state = nl.ndarray(
            (batch, n_v_heads, key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.shared_hbm
        )

    query_view = query.reshape((batch, n_k_heads, n_chunks, CHUNK, key_head_dim))
    key_view = key.reshape((batch, n_k_heads, n_chunks, CHUNK, key_head_dim))
    value_view = value.reshape((batch, n_v_heads, n_chunks, CHUNK, value_head_dim))
    # g_log is read as ROWS, a whole group at a time: the cumulative gate is a prefix sum
    # along the free axis, and the vector engine does one for every chunk of the group at once.
    g_log_row_view = g_log.reshape((batch, n_v_heads, n_chunks, CHUNK))
    # [gate-cols] beta is read as rows too, riding the cumulative gate's transpose.
    beta_row_view = beta.reshape((batch, n_v_heads, n_chunks, CHUNK))
    out_view = out.reshape((batch, n_v_heads, n_chunks, CHUNK, value_head_dim))

    # Constant masks, loaded once.
    upper_neg = nl.load(mask_pack[IDX_UPPER_NEG, :, :])
    # The identity serves the cumulative gate's partition spread, `off0` the elementwise
    # level 0 of the merge.
    eye_mat = nl.load(mask_pack[IDX_EYE, :, :])
    off0 = nl.load(mask_pack[IDX_OFF0, :, :])
    eye_operand = None
    if two_byte:
        # [psum-acc] [half-merge] The identity as a matmul operand (a pair must share a dtype).
        eye_operand = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
        nisa.activation(dst=eye_operand, op=nl.copy, data=eye_mat)
    """`neg_off_masks[i]` is the off-block mask for block size 2^(i+1). Level 0 has no plane
    because it is elementwise, so there is one fewer of these than there are merge levels."""
    neg_off_masks = []
    for level in range(N_MERGE_LEVELS - 1):
        neg_off_masks.append(nl.load(mask_pack[IDX_NEG_OFF + level, :, :]))
    if two_byte:
        # [narrow-masks] Exact: every mask entry is 0 or +-1.
        narrow_off0 = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=narrow_off0, src=off0)
        off0 = narrow_off0
        for level in range(len(neg_off_masks)):
            narrow_mask = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=narrow_mask, src=neg_off_masks[level])
            neg_off_masks[level] = narrow_mask

    # [m-psum] +1e29 (upper_neg's -1e9 * -1e20, still a finite bf16) on the strict upper
    # triangle, accumulated into the log_G spread so its exp() is exactly 0 there.
    # [wt-direct] The spread is 2*CHUNK wide; its right half gets -1e29 on the strict lower
    # triangle, so exp(spread - log_G[p] + ln(scale)) is scale * M^T.
    spread_width = 2 * CHUNK if two_byte else CHUNK
    upper_big = nl.ndarray((CHUNK, spread_width), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=upper_big[:, 0:CHUNK], data=upper_neg, op0=nl.multiply, operand0=-1.0e20)
    eye_bf16 = eye_operand
    if compute_dtype != nl.bfloat16:
        eye_bf16 = nl.ndarray((CHUNK, CHUNK), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.activation(dst=eye_bf16, op=nl.copy, data=eye_mat)
    eye_spread = eye_mat
    wt_log_scale = 0.0
    if two_byte:
        tril_strict = nl.load(mask_pack[IDX_TRIL_STRICT, :, :])
        nisa.tensor_scalar(dst=upper_big[:, CHUNK : 2 * CHUNK], data=tril_strict, op0=nl.multiply, operand0=-1.0e29)
        eye_spread = nl.ndarray((CHUNK, 2 * CHUNK), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=eye_spread[:, 0:CHUNK], src=eye_mat)
        nisa.tensor_copy(dst=eye_spread[:, CHUNK : 2 * CHUNK], src=eye_mat)
        wt_log_scale = float(math.log(scale))

    # [half-merge] Chunks pair up into UNITs. Per level: the off-block mask transposed and
    # restricted to the Q columns, for Mid's evacuation; I and off0 for level 0, per unit.
    unit_size = 2 if two_byte else 1
    neg_off_t_masks_q = []
    eye_u = None
    off0_u = None
    if two_byte:
        for level in range(N_MERGE_LEVELS - 1):
            blk = 2 ** (level + 1)
            n_pairs = CHUNK // (2 * blk)
            neg_off_t = transpose_tile(neg_off_masks[level], CHUNK, CHUNK)
            mask_q = nl.ndarray((CHUNK, unit_size, n_pairs, blk), dtype=compute_dtype, buffer=nl.sbuf)
            for j in range(unit_size):
                nisa.tensor_copy(dst=mask_q[:, j], src=neg_off_t.reshape_dim(1, (n_pairs, 2, blk))[:, :, 1, :])
            neg_off_t_masks_q.append(mask_q)
        eye_u = nl.ndarray((CHUNK, unit_size, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
        off0_u = nl.ndarray((CHUNK, unit_size, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
        for j in range(unit_size):
            nisa.tensor_copy(dst=eye_u[:, j, :], src=eye_mat)
            nisa.tensor_copy(dst=off0_u[:, j, :], src=off0)

    # [lane-sets] The shard's lanes in sets of `lane_set_size`, plus one smaller set of the rest.
    lane_stop = lane_start + lanes_per_shard
    for set_start in range(lane_start, lane_stop, lane_set_size):
        lanes = []
        for lane_idx in range(set_start, min(set_start + lane_set_size, lane_stop)):
            # Batch-major, so lane order matches the nested (batch, head) loops this replaced.
            batch_idx, v_head_idx = divmod(lane_idx, n_v_heads)
            k_head_idx = v_head_idx // v_heads_per_k_head
            if state_is_input:
                state = nl.load(recurrent_state[batch_idx, v_head_idx, :, :], dtype=nl.float32)
            else:
                # No DMA, but the tile must exist before the first chunk's k^T @ state.
                state = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=state, value=0.0)
            """`state` is carried fp32 and consumed by matmuls in the operand dtype, so both
            widths are live at once."""
            state_operand = nl.ndarray((key_head_dim, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            nisa.activation(dst=state_operand, op=nl.copy, data=state)
            lanes.append(
                SimpleNamespace(
                    batch_idx=batch_idx,
                    v_head_idx=v_head_idx,
                    k_head_idx=k_head_idx,
                    state=state,
                    state_operand=state_operand,
                )
            )
        n_set_lanes = len(lanes)
        # [kshare] Runs of lanes with the same (batch, key head): consecutive, as lanes are batch-major.
        share_groups = []
        for lane in lanes:
            leader = share_groups[-1][0] if share_groups else None
            if leader is not None and (leader.batch_idx, leader.k_head_idx) == (lane.batch_idx, lane.k_head_idx):
                share_groups[-1].append(lane)
            else:
                share_groups.append([lane])
        # [overlap] Only pays off when the set is one share group of several lanes.
        overlap_stage3 = len(share_groups) == 1 and n_set_lanes >= 2

        # One emission per DISTINCT group width.
        for schedule_idx in range(len(group_widths)):
            n_group_chunks = group_widths[schedule_idx]
            chunk_offset = group_offsets[schedule_idx]
            units = [list(range(u, min(u + unit_size, n_group_chunks))) for u in range(0, n_group_chunks, unit_size)]
            # [overlap] The merge splits after the first half of the units.
            n_first_units = max(1, len(units) // 2)
            first_half_members = sum(len(u) for u in units[:n_first_units])
            for group_idx in nl.sequential_range(group_counts[schedule_idx]):
                chunk_base = chunk_offset + group_idx * n_group_chunks
                """Per-chunk tiles live across the level loop. Indexed by a HOST int
                (static unroll), never a LoopVar: the tracer cannot index a Python list
                with a loop variable."""
                for lane in lanes:
                    lane.key_tiles = []
                    lane.key_t_tiles = []
                    lane.query_tiles = []
                    lane.beta_value_tiles = []
                    lane.beta_gate_tiles = []
                    lane.gate_scaled_tiles = []
                    lane.gate_last_tiles = []
                    lane.interaction_tiles = []
                    lane.inv_tiles = []
                    lane.inv_t_tiles = []
                    lane.w_t_tiles = []

                # [kshare] Stage 1, level 0 and stage 2 run per share group.
                for group_lanes in share_groups:
                    for lane in group_lanes:
                        batch_idx, v_head_idx = lane.batch_idx, lane.v_head_idx
                        """THE CUMULATIVE GATE, for every chunk of the group in one pass.
                        log_G[s] = cumsum(g_log[..s]) is a prefix sum along the free axis"""
                        g_log_rows = nl.ndarray((n_group_chunks, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.dma_copy(
                            dst=g_log_rows,
                            src=g_log_row_view[batch_idx, v_head_idx, chunk_base : chunk_base + n_group_chunks, :],
                            dge_mode=nisa.dge_mode.none,
                        )
                        # [gate-cols] Rows [G, 2G) hold beta, so one transpose turns both into columns.
                        gate_beta_rows = nl.ndarray((2 * n_group_chunks, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                        log_gate_rows = gate_beta_rows[0:n_group_chunks, :]
                        nisa.tensor_scalar_cumulative(
                            dst=log_gate_rows, src=g_log_rows, op0=nl.multiply, imm0=1.0, op1=nl.add
                        )
                        nisa.dma_copy(
                            dst=gate_beta_rows[n_group_chunks : 2 * n_group_chunks, :],
                            src=beta_row_view[batch_idx, v_head_idx, chunk_base : chunk_base + n_group_chunks, :],
                            dge_mode=nisa.dge_mode.none,
                        )
                        # (CHUNK, n_group_chunks): column `member_idx` is that chunk's log_G, per token.
                        gate_beta_cols = transpose_tile(gate_beta_rows, 2 * n_group_chunks, CHUNK)
                        log_gate_cols = gate_beta_cols[:, 0:n_group_chunks]
                        beta_cols = gate_beta_cols[:, n_group_chunks : 2 * n_group_chunks]

                        """THE GATE COLUMNS, all (CHUNK, 1) and all state-independent. Each is
                        consumed as a per-partition operand in stage 3, and each is fused with
                        whatever multiply it would otherwise need a separate pass for:
                        `beta*G` and `beta*v` make stage 3's b_vec one instruction, `scale*G`
                        carries the query scale so `state` needs only one cast, and
                        `G_last/G` carries the state update's decay ratio.
                        [gate-cols] Each is (CHUNK, n_group_chunks), for the whole group at once."""
                        gate_cols = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=gate_cols, op=nl.exp, data=log_gate_cols)
                        beta_gate_cols = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=beta_gate_cols, data1=gate_cols, data2=beta_cols, op=nl.multiply)
                        gate_scaled_cols = gate_cols
                        if scale != 1.0:
                            gate_scaled_cols = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=gate_scaled_cols, data=gate_cols, op0=nl.multiply, operand0=scale)
                        # Each chunk's total decay log_G[CHUNK - 1] down the partitions: an identity
                        # matmul whose stationary columns are all the group's last-token column.
                        log_gate_last = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(
                            dst=log_gate_last,
                            stationary=log_gate_rows[:, CHUNK - 1 : CHUNK].broadcast(1, CHUNK),
                            moving=eye_mat[0:n_group_chunks, 0:n_group_chunks],
                        )
                        # ratio[s] = exp(log_G_last - log_G[s])
                        log_ratio_cols = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=log_ratio_cols, data1=log_gate_last, data2=log_gate_cols, op=nl.subtract)
                        ratio_cols = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=ratio_cols, op=nl.exp, data=log_ratio_cols)
                        gate_last_cols = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=gate_last_cols, op=nl.exp, data=log_gate_last)
                        log_gate_hi = log_gate_lo = neg_log_gate_cols = None
                        if two_byte:
                            # [hi-lo] hi = bf16(log_G), lo = bf16(log_G - hi).
                            log_gate_hi = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.tensor_copy(dst=log_gate_hi, src=log_gate_cols)
                            log_gate_lo = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=log_gate_lo, data1=log_gate_cols, data2=log_gate_hi, op=nl.subtract)
                            # [wt-direct] Per-row bias of scale * M^T: ln(scale) - log_G[p].
                            neg_log_gate_cols = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(
                                dst=neg_log_gate_cols,
                                data=log_gate_cols,
                                op0=nl.multiply,
                                operand0=-1.0,
                                op1=nl.add,
                                operand1=wt_log_scale,
                            )
                        lane.cols = SimpleNamespace(
                            log_gate=log_gate_cols,
                            beta=beta_cols,
                            beta_gate=beta_gate_cols,
                            gate_scaled=gate_scaled_cols,
                            ratio=ratio_cols,
                            gate_last=gate_last_cols,
                            log_gate_hi=log_gate_hi,
                            log_gate_lo=log_gate_lo,
                            neg_log_gate=neg_log_gate_cols,
                        )
                        # [half-merge] A lives in unit tiles from the start.
                        lane.interaction_units = []
                        for unit in units:
                            lane.interaction_units.append(
                                nl.ndarray((CHUNK, len(unit), CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                            )

                    """STAGE 1: per chunk, load + M + A + every state-INDEPENDENT stage-3
                    operand. Emitted together so sibling chunks' vector work fills each other's
                    matmul stalls. Level 0 of the inverse is NOT here -- it follows this loop,
                    emitted level-major over the group like stage 2."""
                    batch_idx = group_lanes[0].batch_idx
                    k_head_idx = group_lanes[0].k_head_idx
                    for member_idx in range(n_group_chunks):
                        chunk_idx = chunk_base + member_idx
                        unit_idx, unit_pos = member_idx // unit_size, member_idx % unit_size

                        """q/k arrive TOKEN-major. dma_transpose does the permute INSIDE the load."""
                        q_tile = nl.ndarray((key_head_dim, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.dma_transpose(
                            dst=q_tile,
                            src=query_view[batch_idx, k_head_idx, chunk_idx, :, :],
                            dge_mode=nisa.dge_mode.none,
                        )
                        k_tile = nl.ndarray((key_head_dim, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.dma_transpose(
                            dst=k_tile,
                            src=key_view[batch_idx, k_head_idx, chunk_idx, :, :],
                            dge_mode=nisa.dge_mode.none,
                        )
                        """k a SECOND time, un-transposed, because the state update contracts
                        over tokens and so needs the token axis on partitions. A second load
                        rather than a tensor-engine transpose of `k_tile`: a load costs no
                        engine instruction at all, only HBM bandwidth and DMA queue time, and
                        the DMA engines run at well under half the utilization of the three
                        compute engines this would otherwise occupy."""
                        key_token_major = nl.ndarray((CHUNK, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.dma_copy(
                            dst=key_token_major,
                            src=key_view[batch_idx, k_head_idx, chunk_idx, :, :],
                            dge_mode=nisa.dge_mode.none,
                        )
                        # [kshare] k^T k and q^T k once for the share group.
                        key_gram = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=key_gram, stationary=k_tile, moving=k_tile)
                        query_key = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                        if two_byte:
                            # [wt-direct] k^T q, already in W_T's orientation.
                            nisa.nc_matmul(dst=query_key, stationary=k_tile, moving=q_tile)
                        else:
                            nisa.nc_matmul(dst=query_key, stationary=q_tile, moving=k_tile)

                        for lane in group_lanes:
                            v_head_idx = lane.v_head_idx
                            v_tile = nl.ndarray((CHUNK, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                            nisa.dma_copy(
                                dst=v_tile,
                                src=value_view[batch_idx, v_head_idx, chunk_idx, :, :],
                                dge_mode=nisa.dge_mode.none,
                            )
                            beta_col = lane.cols.beta[:, member_idx : member_idx + 1]
                            log_gate_col = lane.cols.log_gate[:, member_idx : member_idx + 1]

                            # [m-psum] The +BIG mask first, then log_G[s] on every row ([hi-lo] as hi + lo).
                            log_gate_bcast = nl.ndarray((CHUNK, spread_width), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(dst=log_gate_bcast, stationary=eye_bf16, moving=upper_big, accumulate=False)
                            if two_byte:
                                for part in (lane.cols.log_gate_hi, lane.cols.log_gate_lo):
                                    nisa.nc_matmul(
                                        dst=log_gate_bcast,
                                        stationary=part[:, member_idx : member_idx + 1].broadcast(1, CHUNK),
                                        moving=eye_spread,
                                        accumulate=True,
                                    )
                            else:
                                nisa.nc_matmul(
                                    dst=log_gate_bcast,
                                    stationary=log_gate_col.broadcast(1, CHUNK),
                                    moving=eye_spread,
                                    accumulate=True,
                                )
                            # M[r, s] = exp(log_G[r] - log_G[s]) for r >= s, 0 above the diagonal.
                            decay_matrix = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.activation(
                                dst=decay_matrix,
                                op=nl.exp,
                                data=log_gate_bcast[:, 0:CHUNK],
                                bias=log_gate_col,
                                scale=-1.0,
                            )

                            # [a-stt] A = beta * M * (k^T k), one instruction from PSUM.
                            interaction = lane.interaction_units[unit_idx][:, unit_pos, :]
                            nisa.scalar_tensor_tensor(
                                dst=interaction,
                                data=key_gram,
                                op0=nl.multiply,
                                operand0=beta_col,
                                op1=nl.multiply,
                                operand1=decay_matrix,
                            )
                            # beta*v, the state-independent half of stage 3's b_vec.
                            beta_value = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(dst=beta_value, data=v_tile, op0=nl.multiply, operand0=beta_col)

                            """W_T = (M * (q^T k))^T -- the output's intra-chunk operand. QK stays
                            in PSUM for the multiply to read, and THE QUERY SCALE RIDES ON THE
                            TRANSPOSE'S EVACUATION. Putting it here rather than on `delta` is what
                            lets stage 3 feed one unweighted `delta` to both of its matmuls."""
                            if two_byte:
                                # [wt-direct] scale * M^T straight from the spread's right half.
                                decay_t_scaled = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                                nisa.activation(
                                    dst=decay_t_scaled,
                                    op=nl.exp,
                                    data=log_gate_bcast[:, CHUNK : 2 * CHUNK],
                                    bias=lane.cols.neg_log_gate[:, member_idx : member_idx + 1],
                                    scale=1.0,
                                )
                                w_t = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                                nisa.tensor_tensor(dst=w_t, data1=decay_t_scaled, data2=query_key, op=nl.multiply)
                            else:
                                weighted_qk = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                                nisa.tensor_tensor(dst=weighted_qk, data1=decay_matrix, data2=query_key, op=nl.multiply)
                                w_t = transpose_tile(weighted_qk, CHUNK, CHUNK, out_dtype=compute_dtype, scale=scale)

                            """THE DECAY RATIO RIDES ON k, not on delta: it is indexed by the token,
                            which is the state-update matmul's contraction index, so it can sit on
                            either operand -- and this one is state-independent, which takes a whole
                            instruction off the recurrence's critical path."""
                            key_t = nl.ndarray((CHUNK, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                            nisa.tensor_scalar(
                                dst=key_t,
                                data=key_token_major,
                                op0=nl.multiply,
                                operand0=lane.cols.ratio[:, member_idx : member_idx + 1],
                                engine=nisa.engine.scalar,
                            )

                            lane.key_tiles.append(k_tile)
                            lane.key_t_tiles.append(key_t)
                            lane.query_tiles.append(q_tile)
                            lane.beta_value_tiles.append(beta_value)
                            lane.beta_gate_tiles.append(lane.cols.beta_gate[:, member_idx : member_idx + 1])
                            lane.gate_scaled_tiles.append(lane.cols.gate_scaled[:, member_idx : member_idx + 1])
                            lane.gate_last_tiles.append(
                                lane.cols.gate_last[0:key_head_dim, member_idx : member_idx + 1]
                            )
                            lane.interaction_tiles.append(interaction)
                            lane.w_t_tiles.append(w_t)

                    """LEVEL 0 of the merge, emitted LEVEL-MAJOR like stage 2 so the group's
                    same-kind operations issue back to back. It produces Inv rather than Inv_T
                    -- the transpose that follows then hands stage 2's first level both
                    orientations, so that level pays for no transpose of its own."""
                    # Block size 1 is PURE ELEMENTWISE: Inv == I there, so the merge reduces
                    # to Inv = I - (A * off0). [half-merge] One instruction per unit.
                    for lane in group_lanes:
                        lane.inv_units = []
                        lane.inv_t_units = []
                        for unit in units:
                            inv_u = nl.ndarray((CHUNK, len(unit), CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                            inv_t_u = nl.ndarray((CHUNK, len(unit), CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                            lane.inv_units.append(inv_u)
                            lane.inv_t_units.append(inv_t_u)
                            for j in range(len(unit)):
                                lane.inv_tiles.append(inv_u[:, j, :])
                                lane.inv_t_tiles.append(inv_t_u[:, j, :])
                    # The (lane, unit) pairs of this share group, the "members" of each level.
                    work = [(lane, unit_idx) for lane in group_lanes for unit_idx in range(len(units))]
                    masked_tiles = []
                    for lane, unit_idx in work:
                        width = len(units[unit_idx])
                        masked = nl.ndarray((CHUNK, width, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                        if two_byte:
                            nisa.tensor_tensor(
                                dst=masked,
                                data1=lane.interaction_units[unit_idx],
                                data2=off0_u[:, 0:width, :],
                                op=nl.multiply,
                            )
                        else:
                            nisa.tensor_tensor(
                                dst=masked[:, 0, :],
                                data1=lane.interaction_units[unit_idx][:, 0, :],
                                data2=off0,
                                op=nl.multiply,
                            )
                        masked_tiles.append(masked)
                    for work_idx, (lane, unit_idx) in enumerate(work):
                        width = len(units[unit_idx])
                        if two_byte:
                            nisa.tensor_tensor(
                                dst=lane.inv_units[unit_idx],
                                data1=eye_u[:, 0:width, :],
                                data2=masked_tiles[work_idx],
                                op=nl.subtract,
                            )
                        else:
                            nisa.tensor_tensor(
                                dst=lane.inv_units[unit_idx][:, 0, :],
                                data1=eye_mat,
                                data2=masked_tiles[work_idx][:, 0, :],
                                op=nl.subtract,
                            )
                    for lane, unit_idx in work:
                        width = len(units[unit_idx])
                        transposed = nl.ndarray((CHUNK, width, CHUNK), dtype=compute_dtype, buffer=nl.psum)
                        for j in range(width):
                            nisa.nc_transpose(
                                dst=transposed[:, j, :],
                                data=lane.inv_units[unit_idx][:, j, :],
                                engine=nisa.tensor_engine,
                            )
                        nisa.tensor_copy(dst=lane.inv_t_units[unit_idx], src=transposed, engine=COPY_ENGINE)

                    """STAGE 2: block-merge levels, LEVEL-MAJOR over the group. Each
                    sub-loop emits this group's `n_group_chunks` same-kind operations back to back
                    with no dependency between them; do NOT merge these sub-loops into a
                    per-chunk loop."""

                    def merge_level(level_idx, work):
                        if two_byte:
                            half_merge_level(level_idx, work)
                            return
                        members = [(lane, member_idx) for lane, unit_idx in work for member_idx in units[unit_idx]]
                        neg_off_mask = neg_off_masks[level_idx]
                        if level_idx > 0:
                            # Inv = P^-1, derived from the carried Inv_T rather than stored.
                            # Level 0 above already left it here.
                            for lane, member_idx in members:
                                lane.inv_tiles[member_idx] = transpose_tile(lane.inv_t_tiles[member_idx], CHUNK, CHUNK)
                        r_tiles = []
                        for lane, member_idx in members:
                            """R = -(A restricted to this level's off-blocks); the negation
                            rides in the host mask, and A stands in for I + A because no off
                            mask ever touches the diagonal."""
                            r_tile = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                            nisa.tensor_tensor(
                                dst=r_tile, data1=lane.interaction_tiles[member_idx], data2=neg_off_mask, op=nl.multiply
                            )
                            r_tiles.append(r_tile)
                        mid_tiles = []
                        for idx, (lane, member_idx) in enumerate(members):
                            # Mid = -R^T @ (Q^-1)^T
                            mid_psum = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(dst=mid_psum, stationary=r_tiles[idx], moving=lane.inv_t_tiles[member_idx])
                            mid_tile = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                            nisa.tensor_copy(dst=mid_tile, src=mid_psum, engine=COPY_ENGINE)
                            mid_tiles.append(mid_tile)
                        off_t_tiles = []
                        for idx, (lane, member_idx) in enumerate(members):
                            # Off_T = (P^-1)^T @ Mid, LEFT IN PSUM and consumed straight
                            # from there by the accumulate below.
                            off_t_psum = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(
                                dst=off_t_psum,
                                stationary=lane.inv_tiles[member_idx],
                                moving=mid_tiles[idx],
                                accumulate=False,
                            )
                            off_t_tiles.append(off_t_psum)
                        for idx, (lane, member_idx) in enumerate(members):
                            """Un-masked scatter-add, writing the compute dtype directly so
                            the accumulate and the operand format for the next level are ONE
                            stage."""
                            inv_t = lane.inv_t_tiles[member_idx]
                            nisa.tensor_tensor(dst=inv_t, data1=inv_t, data2=off_t_tiles[idx], op=nl.add)

                    def half_merge_level(level_idx, work):
                        """[half-merge] [psum-acc] One merge level on the P/Q column halves, per unit."""
                        blk = 2 ** (level_idx + 1)
                        n_pairs = CHUNK // (2 * blk)

                        def half_cols(t, which):
                            """P (which=0) or Q (which=1) columns of a (CHUNK, CHUNK) tile."""
                            return t.reshape_dim(1, (n_pairs, 2, blk))[:, :, which, :]

                        def unit_half_cols(t, which):
                            """P or Q columns of a (CHUNK, width, CHUNK) unit tile."""
                            return t.reshape_dim(2, (n_pairs, 2, blk))[:, :, :, which, :]

                        mid_tiles = []
                        for lane, unit_idx in work:
                            width = len(units[unit_idx])
                            if level_idx > 0:
                                # Inv's P columns from Inv_T by an identity matmul: exact, one nonzero term each.
                                inv_p = nl.ndarray((CHUNK, width, n_pairs, blk), dtype=nl.float32, buffer=nl.psum)
                                for j, member_idx in enumerate(units[unit_idx]):
                                    nisa.nc_matmul(
                                        dst=inv_p[:, j],
                                        stationary=lane.inv_t_tiles[member_idx],
                                        moving=half_cols(eye_operand, 0),
                                    )
                                nisa.tensor_copy(
                                    dst=unit_half_cols(lane.inv_units[unit_idx], 0),
                                    src=inv_p,
                                    engine=nisa.scalar_engine,
                                )
                            # Mid = -R^T @ Inv_T, Q columns only, with R's mask applied on the evacuation.
                            mid_psum = nl.ndarray((CHUNK, width, n_pairs, blk), dtype=nl.float32, buffer=nl.psum)
                            for j, member_idx in enumerate(units[unit_idx]):
                                nisa.nc_matmul(
                                    dst=mid_psum[:, j],
                                    stationary=lane.interaction_units[unit_idx][:, j, :],
                                    moving=unit_half_cols(lane.inv_t_units[unit_idx], 1)[:, j],
                                )
                            mid_u = nl.ndarray((CHUNK, width, n_pairs, blk), dtype=compute_dtype, buffer=nl.sbuf)
                            nisa.tensor_tensor(
                                dst=mid_u,
                                data1=mid_psum,
                                data2=neg_off_t_masks_q[level_idx][:, 0:width],
                                op=nl.multiply,
                            )
                            mid_tiles.append(mid_u)
                        sum_tiles = []
                        for work_idx, (lane, unit_idx) in enumerate(work):
                            width = len(units[unit_idx])
                            # [psum-acc] Inv_T(Q) + Inv^T @ Mid: one identity matmul seeds the unit's Q columns.
                            sum_psum = nl.ndarray((CHUNK, width, n_pairs, blk), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(
                                dst=sum_psum,
                                stationary=eye_operand,
                                moving=unit_half_cols(lane.inv_t_units[unit_idx], 1),
                                accumulate=False,
                            )
                            for j, member_idx in enumerate(units[unit_idx]):
                                nisa.nc_matmul(
                                    dst=sum_psum[:, j],
                                    stationary=lane.inv_tiles[member_idx],
                                    moving=mid_tiles[work_idx][:, j],
                                    accumulate=True,
                                )
                            sum_tiles.append(sum_psum)
                        for work_idx, (lane, unit_idx) in enumerate(work):
                            # In place: only the Q columns of Inv_T change at this level.
                            nisa.tensor_copy(
                                dst=unit_half_cols(lane.inv_t_units[unit_idx], 1),
                                src=sum_tiles[work_idx],
                                engine=nisa.scalar_engine,
                            )

                    # [overlap] The second half's levels are emitted during stage 3, below.
                    late_work, late_levels = [], []
                    if overlap_stage3:
                        late_work = [(lane, unit_idx) for lane, unit_idx in work if unit_idx >= n_first_units]
                        work = [(lane, unit_idx) for lane, unit_idx in work if unit_idx < n_first_units]
                        late_levels = list(range(len(neg_off_masks)))
                    for level_idx in range(len(neg_off_masks)):
                        merge_level(level_idx, work)

                for member_idx in range(n_group_chunks):
                    # [overlap] Late level L goes before step ceil(L * first_half_members / n_levels).
                    while late_levels and late_levels[0] * first_half_members <= member_idx * len(neg_off_masks):
                        merge_level(late_levels.pop(0), late_work)
                    chunk_idx = chunk_base + member_idx

                    # [lane-sets] Each `yield` ends a step; steps are emitted round-robin over the set.
                    def stage3_chunk(lane):
                        k_tile = lane.key_tiles[member_idx]
                        q_tile = lane.query_tiles[member_idx]
                        state, state_operand = lane.state, lane.state_operand

                        """b_vec = beta*v - (beta*G) * (k^T state), as ONE instruction: both
                        beta products are chunk-local and were hoisted into stage 1, and this
                        writes the MATMUL OPERAND dtype straight out of PSUM, so neither the
                        fp32 intermediate nor the cast that followed it exists any more."""
                        key_state = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=key_state, stationary=k_tile, moving=state_operand)
                        yield
                        b_vec_operand = nl.ndarray((CHUNK, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(
                            dst=b_vec_operand,
                            data=key_state,
                            op0=nl.multiply,
                            operand0=lane.beta_gate_tiles[member_idx],
                            op1=nl.subtract,
                            operand1=lane.beta_value_tiles[member_idx],
                            reverse1=True,
                        )
                        yield

                        # delta = (I + A)^-1 b_vec. Inv_T is exactly (I + A)^-T here and is
                        # ALREADY the matmul operand dtype, so no cast sits on this read.
                        delta_psum = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=delta_psum, stationary=lane.inv_t_tiles[member_idx], moving=b_vec_operand)
                        yield
                        """ONE evacuation of delta, feeding both matmuls below. The per-token weight each of
                        them wants -- the query scale, the decay ratio -- rides on the OTHER operand instead,
                        and both of those are state-independent."""
                        delta_operand = nl.ndarray((CHUNK, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                        # [delta-copy] ~266 ns per 128x128, against ~367 ns for activation(copy).
                        nisa.tensor_copy(dst=delta_operand, src=delta_psum, engine=nisa.scalar_engine)
                        yield

                        # [s3-order] The state first: the next chunk waits on it, nothing waits on the output.
                        # state = G_last * state + ((G_last/G) * k)^T @ delta, from PSUM.
                        contribution = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=contribution, stationary=lane.key_t_tiles[member_idx], moving=delta_operand)
                        yield
                        state_next = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                        if two_byte and n_set_lanes < 2:
                            """The same value again, narrow: the next chunk's matmul operand. Written from
                            `state` and `contribution` so it does not wait on `state_next`."""
                            state_operand_next = nl.ndarray(
                                (key_head_dim, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf
                            )
                            nisa.scalar_tensor_tensor(
                                dst=state_operand_next,
                                data=state,
                                op0=nl.multiply,
                                operand0=lane.gate_last_tiles[member_idx],
                                op1=nl.add,
                                operand1=contribution,
                            )
                        nisa.scalar_tensor_tensor(
                            dst=state_next,
                            data=state,
                            op0=nl.multiply,
                            operand0=lane.gate_last_tiles[member_idx],
                            op1=nl.add,
                            operand1=contribution,
                        )
                        yield
                        if not two_byte:
                            # [state-split] At fp32 one tile serves as both.
                            state_operand_next = state_next
                        elif n_set_lanes >= 2:
                            # [state-split] Several lanes: the scalar engine narrows, off the busy vector engine.
                            state_operand_next = nl.ndarray(
                                (key_head_dim, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf
                            )
                            nisa.tensor_copy(dst=state_operand_next, src=state_next, engine=nisa.scalar_engine)
                        yield

                        # o = (scale*G) * (q^T state) + (scale*W_T)^T @ delta, per the transpose
                        # convention in the Pseudocode: the matmul contracts its stationary operand.
                        intra_chunk_psum = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(
                            dst=intra_chunk_psum, stationary=lane.w_t_tiles[member_idx], moving=delta_operand
                        )
                        intra_chunk = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=intra_chunk, src=intra_chunk_psum, engine=COPY_ENGINE)
                        yield
                        query_state = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=query_state, stationary=q_tile, moving=state_operand)
                        yield
                        chunk_out = nl.ndarray((CHUNK, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(
                            dst=chunk_out,
                            data=query_state,
                            op0=nl.multiply,
                            operand0=lane.gate_scaled_tiles[member_idx],
                            op1=nl.add,
                            operand1=intra_chunk,
                        )
                        yield
                        lane.state, lane.state_operand = state_next, state_operand_next

                        nisa.dma_copy(
                            dst=out_view[lane.batch_idx, lane.v_head_idx, chunk_idx, :, :],
                            src=chunk_out,
                            dge_mode=nisa.dge_mode.none,
                        )

                    _round_robin(stage3_chunk(lane) for lane in lanes)

        for lane in lanes:
            nl.store(recurrent_state[lane.batch_idx, lane.v_head_idx, :, :], lane.state)

    return out, recurrent_state
