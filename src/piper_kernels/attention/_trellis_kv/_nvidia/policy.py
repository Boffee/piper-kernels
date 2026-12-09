"""NVIDIA SM8x/SM12x execution policies for Trellis V=1 L=11 KV freeze and decode.

Kept Triton-free so schedule selection can be inspected and unit-tested without
importing Triton. Shared host orchestration and portable Triton helpers live in
``_trellis_kv/triton.py``; Gluon GPU kernels live in ``encoder.py`` and
``attention.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import TRELLIS_KV_STATE_BITS

# NVIDIA SMEM lock-free hash-table sparse union capacity tiers (~62.5% max load factor):
# - 32 KB SMEM (4096 slots): 2-3 CTAs/SM for u_cap <= 2560 (topk <= 512 at up to 5x union).
# - 64 KB SMEM (8192 slots): 1-2 CTAs/SM for 2560 < u_cap <= 5120 (topk up to 2560, no sort).
NVIDIA_SPARSE_UNION_HASH_CAP_32K = 4096
NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K = 2560
NVIDIA_SPARSE_UNION_HASH_CAP_64K = 8192
NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K = 5120
# 31 guarantees (blk << 5) | dup_idx can never collide with EMPTY=0xffffffff even at blk=2^27-1,
# while still accommodating 32 identical copies for any blk < 2^27-1 with fallback armed.
NVIDIA_SPARSE_UNION_HASH_MAX_DUPS = 31
NVIDIA_SPARSE_UNION_HASH_WARPS = 16


@dataclass(frozen=True, slots=True)
class TrellisKVEncoderSchedule:
    """Resolved NVIDIA SM80+ launch schedule for fused V=1 L=11 Viterbi + traceback encoding."""

    groups_per_cta: int
    grp_threads: int
    states_per_thread: int
    double_buf: bool
    target_ctas_per_sm: int
    l2_budget_mb: int
    rht_num_warps: int = 4
    pairs_per_group: int = 4
    use_smem_bp: bool = False

    @property
    def threads(self) -> int:
        return self.groups_per_cta * self.grp_threads


@dataclass(frozen=True, slots=True)
class TrellisKVDecodeSchedule:
    """Resolved NVIDIA SM80+ launch schedule for paged / 4-token sparse Trellis decode."""

    mode: int
    block_m: int
    num_warps: int
    tile_tokens: int
    target_ctas_per_sm: int
    max_splits: int
    tail_block_m: int
    tail_block_n: int
    tail_num_warps: int
    tail_num_stages: int
    maxnreg: int | None = None
    warp_specialized: bool = False


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports native NVIDIA SM8x/SM12x Trellis KV kernels."""
    return target.supports_uint8_int8_mma


def _encoder_l2_budget_mb(target: AcceleratorTarget) -> int:
    """Choose persistent backpointer scratch cap (MiB) by NVIDIA architecture family."""
    if target.is_sm12x:
        return 256
    if target.is_cuda_capability(8, 9):
        return 192
    if target.is_cuda_capability(8, 0):
        return 192
    # SM86 (e.g., RTX 3090, 6 MiB L2) and conservative fallback for other SM8x parts.
    return 64


# Per-bitrate throughput-tier (4 pairs = 8 tokens/group) fused encoder geometry:
# (groups_per_cta, grp_threads, states_per_thread, double_buf, target_ctas_per_sm).
# - K=4..6 pack 4 independent 1-warp groups/CTA sharing one 8 KB codebook (zero CTA barriers,
#   zero idle sibling warps in fused traceback, 10-16 KB SMEM/CTA).
# - K=2..3 use 1 group/CTA (4w/2w) with 4 adjacent states/thread (4x LDS.128 reuse, vectorized
#   STG.64/STG.128 BP stores, parallel-warp traceback across all warps in the group).
_NVIDIA_ENCODER_GEOMETRY: dict[int, tuple[int, int, int, bool, int]] = {
    2: (1, 128, 4, True, 4),
    3: (1, 64, 4, False, 6),
    4: (4, 32, 4, False, 5),
    5: (4, 32, 2, False, 6),
    6: (4, 32, 1, False, 8),
}

# Small-N Tier 1 (1 pair = 2 tokens/CTA, in-SMEM backpointers + preloaded x_rot_t):
# (grp_threads, states_per_thread, double_buf). Selected whenever all 2-token pairs fit in
# a single resident SMEM wave across the GPU (<= smem_ctas_per_sm * num_sms).
_NVIDIA_ENCODER_1PAIR_SMEM_GEOMETRY: dict[int, tuple[int, int, bool]] = {
    2: (128, 4, True),
    3: (128, 2, True),
    4: (64, 2, True),
    5: (64, 1, True),
    6: (32, 1, False),
}

# Medium-N Tier 2 (1 pair = 2 tokens/group, L2 backpointers) upper cutoff in pairs/SM before
# switching to the 4-pair throughput tier.
_NVIDIA_ENCODER_1PAIR_L2_MAX_PAIRS_PER_SM: dict[int, int] = {
    2: 4,
    3: 24,
    4: 50,
    5: 50,
    6: 8,
}


def _smem_bytes_for_1pair_bp(bpw: int, head_dim: int, double_buf: bool) -> int:
    """Return total SMEM bytes/CTA for the 1-pair in-SMEM-BP + preloaded-x_rot_t tier."""
    cap = 1 << (TRELLIS_KV_STATE_BITS - bpw)
    q_bytes = (1 << TRELLIS_KV_STATE_BITS) * 4
    ws_words = max((2 if double_buf else 1) * cap, head_dim)
    bp_step_bytes = (cap // 2) if bpw == 2 else (cap if bpw <= 4 else cap * 2)
    return q_bytes + ws_words * 4 + head_dim * bp_step_bytes


def select_encoder_schedule(
    target: AcceleratorTarget,
    *,
    bpw: int,
    head_dim: int = 256,
    total_pairs: int | None = None,
    num_sms: int | None = None,
) -> TrellisKVEncoderSchedule:
    """Resolve NVIDIA SM80+ fused Viterbi + traceback encoder geometry and scratch budget.

    When ``total_pairs`` and ``num_sms`` are provided, selects between three SM-scaled tiers:
    1. Single-wave 1-pair in-SMEM BP + preloaded ``x_rot_t`` (lowest decode/MTP latency).
    2. Medium-batch 1-pair L2 BP (high SM occupancy without SMEM residency cliffs).
    3. Large-batch 4-pair L2 BP (maximum throughput for prefill/large page batches).
    """
    cap = 1 << (TRELLIS_KV_STATE_BITS - bpw)
    l2_budget_mb = _encoder_l2_budget_mb(target)
    if total_pairs is not None and num_sms is not None and total_pairs > 0 and num_sms > 0:
        smem_th, smem_states, smem_db = _NVIDIA_ENCODER_1PAIR_SMEM_GEOMETRY[bpw]
        smem_bytes = _smem_bytes_for_1pair_bp(bpw, head_dim, smem_db)
        smem_cap_bytes = 163_840 if target.is_cuda_capability(8, 0) else 98_304
        smem_ctas_per_sm = smem_cap_bytes // smem_bytes
        if smem_ctas_per_sm >= 1 and total_pairs <= smem_ctas_per_sm * num_sms:
            if smem_th * smem_states != cap:
                raise AssertionError(
                    f"1-pair SMEM geometry mismatch for bpw={bpw}: "
                    f"{smem_th} * {smem_states} != {cap}"
                )
            return TrellisKVEncoderSchedule(
                groups_per_cta=1,
                grp_threads=smem_th,
                states_per_thread=smem_states,
                double_buf=smem_db,
                target_ctas_per_sm=smem_ctas_per_sm,
                l2_budget_mb=l2_budget_mb,
                pairs_per_group=1,
                use_smem_bp=True,
            )

        max_pps = _NVIDIA_ENCODER_1PAIR_L2_MAX_PAIRS_PER_SM[bpw]
        if total_pairs <= max_pps * num_sms:
            _, grp_threads, states_per_thread, double_buf, _ = _NVIDIA_ENCODER_GEOMETRY[bpw]
            if grp_threads == 32:
                groups_per_cta = 1 if total_pairs <= 8 * num_sms else 4
                target_ctas = 12 if groups_per_cta == 1 else 10
            else:
                groups_per_cta = 1
                target_ctas = 6 if bpw == 2 else 8
            return TrellisKVEncoderSchedule(
                groups_per_cta=groups_per_cta,
                grp_threads=grp_threads,
                states_per_thread=states_per_thread,
                double_buf=double_buf,
                target_ctas_per_sm=target_ctas,
                l2_budget_mb=l2_budget_mb,
                pairs_per_group=1,
                use_smem_bp=False,
            )

    groups_per_cta, grp_threads, states_per_thread, double_buf, target_ctas_per_sm = (
        _NVIDIA_ENCODER_GEOMETRY[bpw]
    )
    if grp_threads * states_per_thread != cap:
        raise AssertionError(
            f"Encoder geometry mismatch for bpw={bpw}: {grp_threads} * {states_per_thread} != {cap}"
        )
    return TrellisKVEncoderSchedule(
        groups_per_cta=groups_per_cta,
        grp_threads=grp_threads,
        states_per_thread=states_per_thread,
        double_buf=double_buf,
        target_ctas_per_sm=target_ctas_per_sm,
        l2_budget_mb=l2_budget_mb,
        pairs_per_group=4,
        use_smem_bp=False,
    )


def _select_tail_schedule(
    target: AcceleratorTarget, head_dim: int, tail_m_real: int
) -> tuple[int, int, int, int]:
    """Choose ``(block_m, block_n, num_warps, num_stages)`` for live-tail FlashAttention."""
    if tail_m_real <= 128 and (head_dim == 128 or target.is_sm12x or tail_m_real < 64):
        return 16, 32, 4, 2
    if head_dim == 256:
        return 32, 32, 4, 2
    return 64, 64, 8, 2


def select_decode_schedule(
    target: AcceleratorTarget,
    *,
    head_dim: int,
    m_real: int,
    tail_m_real: int | None = None,
) -> TrellisKVDecodeSchedule:
    """Resolve NVIDIA SM80+ decode mode, tiling, occupancy, and live-tail staging.

    At ``head_dim == 256``, small-M tiers (``m_real <= 64``) pair warps along ``D``
    (Split-D: 128 dims/warp), while large-M prefill (``m_real > 64``) uses ``BLOCK_M=128``
    with warp-private SMEM Q staging (hybrid ``q_lo``-in-regs / ``q_hi``-in-SMEM on SM12x WS,
    full Q-in-SMEM on synchronous SM8x) so every consumer warp owns 16 Q rows x all 256 dims
    with zero Split-D exchange and zero spills across SM80/SM86/SM89/SM120/SM121.
    ``target_ctas_per_sm`` reflects the hardware register/SMEM residency tier so
    ``select_split_k`` fills one resident wave without tail-wave quantization.
    """
    eff_tail_m = m_real if tail_m_real is None else tail_m_real
    tail_bm, tail_bn, tail_nw, tail_stg = _select_tail_schedule(target, head_dim, eff_tail_m)
    if m_real <= 16:
        # MODE 0: 2 warps, 8 KB SMEM.
        # - SM12x: <= 168 regs -> 6 resident CTAs/SM (12 warps/SM, zero spills) to saturate GDDR7.
        # - SM8x:  <= 255 regs -> 4 resident CTAs/SM (8 warps/SM, zero spills on SM80/SM86/SM89).
        # Split-N (64 tok/tile) at D=128; Split-D (32 tok/tile, 128 dims/warp) at D=256.
        ctas_per_sm = 6 if target.is_sm12x else 4
        maxnreg = 168 if target.is_sm12x else 255
        return TrellisKVDecodeSchedule(
            mode=0,
            block_m=16,
            num_warps=2,
            tile_tokens=32 if head_dim == 256 else 64,
            target_ctas_per_sm=ctas_per_sm,
            max_splits=512,
            tail_block_m=tail_bm,
            tail_block_n=tail_bn,
            tail_num_warps=tail_nw,
            tail_num_stages=tail_stg,
            maxnreg=maxnreg,
        )
    if m_real <= 64:
        if head_dim == 256:
            # MODE 1 D=256 bm=64 Split-D: 4 M-warps x 2 D-halves = 8 consumer warps, 64 tok/tile.
            # SM12x uses 8 producer + 8 consumer warp specialization (84 KB SMEM, 2-stage ring).
            return TrellisKVDecodeSchedule(
                mode=1,
                block_m=64,
                num_warps=8,
                tile_tokens=64,
                target_ctas_per_sm=1,
                max_splits=256,
                tail_block_m=tail_bm,
                tail_block_n=tail_bn,
                tail_num_warps=tail_nw,
                tail_num_stages=tail_stg,
                warp_specialized=target.is_sm12x,
            )
        # MODE 1 D=128 bm=64: 4 consumer warps, 64 tok/tile -> 2 resident CTAs/SM.
        # - SM12x: +4 producer warps (8w/CTA, 36 KB 2-stage ring, maxnreg=128 -> 2 CTAs/SM).
        # - SM8x:  4 warps, 32 KB SMEM, maxnreg=255 -> 2 CTAs/SM.
        return TrellisKVDecodeSchedule(
            mode=1,
            block_m=64,
            num_warps=4,
            tile_tokens=64,
            target_ctas_per_sm=2,
            max_splits=256,
            tail_block_m=tail_bm,
            tail_block_n=tail_bn,
            tail_num_warps=tail_nw,
            tail_num_stages=tail_stg,
            maxnreg=128 if target.is_sm12x else 255,
            warp_specialized=target.is_sm12x,
        )
    # MODE 1 bm=128 (D=128 & D=256): 8 consumer warps, 64 tok/tile -> 1 resident CTA/SM.
    # SM12x adds 4 producer warps (12 warps total; 3-stage ring D=128, 2-stage hybrid-Q D=256).
    return TrellisKVDecodeSchedule(
        mode=1,
        block_m=128,
        num_warps=8,
        tile_tokens=64,
        target_ctas_per_sm=1,
        max_splits=256,
        tail_block_m=tail_bm,
        tail_block_n=tail_bn,
        tail_num_warps=tail_nw,
        tail_num_stages=tail_stg,
        warp_specialized=target.is_sm12x,
    )


def select_split_k(
    *,
    base_ctas: int,
    total_tiles: int,
    num_sms: int,
    bytes_per_split: int,
    schedule: TrellisKVDecodeSchedule,
) -> int:
    """Compute wave-aligned Split-KV count bounded by SM residency and 64 MiB workspace."""
    target_ctas = max(1, num_sms * schedule.target_ctas_per_sm)
    mem_cap_splits = max(1, (64 * 1024 * 1024) // max(1, bytes_per_split))
    if base_ctas <= 0 or total_tiles <= 1 or base_ctas >= target_ctas:
        return 1
    max_splits = min(total_tiles, schedule.max_splits, mem_cap_splits)
    # Floor division aligns total CTAs to one full resident wave (avoiding tail-wave cliffs).
    desired = min(max(1, max_splits), max(1, target_ctas // base_ctas))
    # Trim empty trailing splits that result from ceil(total_tiles / desired).
    tiles_per_split = (total_tiles + desired - 1) // desired
    return max(1, (total_tiles + tiles_per_split - 1) // tiles_per_split)


def select_sparse_union_schedule(
    target: AcceleratorTarget,
    *,
    head_dim: int,
    gqa: int,
    seq_q: int,
    max_blocks: int,
    per_query: bool,
) -> tuple[int, int, int] | None:
    """Return ``(group_q, block_m, max_union_ratio)`` for NVIDIA MODE 1 sparse union/windowing."""
    is_sm80 = target.is_cuda_capability(8, 0)
    max_pad = 4096 if is_sm80 else 8192
    min_seq_q = 16 if per_query else 2
    max_hash_blks = NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K // 2
    max_blk_limit = max(max_hash_blks, max_pad // 2) if per_query else max_pad
    if seq_q < min_seq_q or gqa < 1 or gqa > 16 or max_blocks < 1 or max_blocks > max_blk_limit:
        return None
    if per_query:
        # Per-query sparse prefill uses BLOCK_M=64 (2 CTAs/SM at D=128, tighter per-group unions),
        # except high-GQA D=256 (gqa >= 8, max_blocks <= 1024 on SM86+) where non-Split-D
        # BLOCK_M=128 packs 8-16 queries/group (MASK_WORDS=2) for higher arithmetic intensity.
        # Rare >2560-block routes fall back to the 4-bit Triton bitonic union (G_Q <= 16).
        if max_blocks <= max_hash_blks:
            use_d256_bm128 = (
                (head_dim == 256) and (gqa >= 8) and (max_blocks <= 1024) and (not is_sm80)
            )
            target_bm = 128 if use_d256_bm128 else 64
            group_q = min(16 if use_d256_bm128 else 32, target_bm // gqa, seq_q)
            block_m = 128 if (use_d256_bm128 and (group_q * gqa > 64)) else 64
            ratio_cap = NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K // max_blocks
            max_ratio = min(group_q, max(2, min(group_q // 2, 5)), ratio_cap)
            return None if group_q < 2 else (group_q, block_m, max_ratio)
        group_q = min(16, 64 // gqa, seq_q, max_pad // max_blocks)
        max_ratio = min(group_q, max(2, group_q // 2))
        return None if group_q < 2 else (group_q, 64, max_ratio)
    # 1-D shared sparse routes have zero union inflation; pack up to BLOCK_M=128 (G_Q <= 32).
    target_bm = 64 if is_sm80 else (128 if seq_q >= 128 else 64)
    group_q = min(32, target_bm // gqa, seq_q)
    if group_q < 2 or (seq_q * gqa) <= 16:
        return None
    block_m = 64 if (target_bm == 64 or (group_q * gqa <= 64)) else 128
    return group_q, block_m, 1


__all__ = [
    "NVIDIA_SPARSE_UNION_HASH_CAP_32K",
    "NVIDIA_SPARSE_UNION_HASH_CAP_64K",
    "NVIDIA_SPARSE_UNION_HASH_MAX_DUPS",
    "NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K",
    "NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K",
    "NVIDIA_SPARSE_UNION_HASH_WARPS",
    "TrellisKVDecodeSchedule",
    "TrellisKVEncoderSchedule",
    "select_decode_schedule",
    "select_encoder_schedule",
    "select_sparse_union_schedule",
    "select_split_k",
    "supports_target",
]
