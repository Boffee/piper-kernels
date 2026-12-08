"""NVIDIA MoE launch schedules for ConvRot INT8 and ConvRot Trellis."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights.trellis._layout import stored_bytes_bounds
from piper_kernels.weights.trellis._nvidia import gluon_w8a8_maxnreg

from .._schedule import (
    BATCH_MAX_ROWS,
    BUCKET_MAX_PAIRS,
    TRELLIS_GEMV_BATCH_BLOCK_M,
    TRELLIS_GEMV_SPARSE_BLOCK_M,
    TRELLIS_LARGE_SCRATCH_BYTES,
    TRELLIS_SCRATCH_BYTES,
    Int8GemvSchedule,
    Int8PrefillSchedule,
    MoeGemvPlan,
    cdiv,
)

NVIDIA_INT8_PREFILL_SPARSE_MAX_AVG_M = 16
NVIDIA_INT8_PREFILL_MID_MAX_AVG_M = 32
NVIDIA_MOE_RAW_INT8_GEMV_MAX_AVG_M = 4
NVIDIA_MOE_RAW_INT8_GEMV_BLOCK_M = 8


def select_int8_prefill_schedule(
    _target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
) -> Int8PrefillSchedule:
    """Resolve NVIDIA SM80+ ConvRot INT8 MoE grouped prefill schedule."""
    eff_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
    avg_m = cdiv(chunk_rows * top_k, max(1, eff_slots))
    if avg_m <= NVIDIA_INT8_PREFILL_SPARSE_MAX_AVG_M:
        return Int8PrefillSchedule(
            block_m=16,
            block_n=64,
            block_k=128,
            num_warps=4,
            num_stages=3,
        )
    if avg_m <= NVIDIA_INT8_PREFILL_MID_MAX_AVG_M:
        return Int8PrefillSchedule(
            block_m=32,
            block_n=64,
            block_k=128,
            num_warps=4,
            num_stages=3,
        )
    return Int8PrefillSchedule(
        block_m=64,
        block_n=128,
        block_k=128,
        num_warps=8,
        num_stages=3,
    )


def select_nvidia_int8_gemv_schedule(
    target: AcceleratorTarget,
    *,
    regime: str,
    rows: int,
    chunk_rows: int,
    top_k: int,
    expected_slots: int,
    logical_dtype: torch.dtype,
    out_features: int,
    in_features: int,
) -> Int8GemvSchedule | None:
    """Select SM80+ zero-SMEM Gluon ``dp4a`` ConvRot INT8 MoE GEMV schedule when eligible."""
    if (
        not target.cuda_capability_at_least(8, 0)
        or logical_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or out_features <= 0
        or in_features <= 0
        or in_features % 4 != 0
        or rows <= 0
        or chunk_rows <= 0
        or top_k <= 0
    ):
        return None
    if regime == "m1":
        return Int8GemvSchedule(block_m=1, warps_n=4)
    if regime == "prefill" and chunk_rows != rows:
        return None
    num_pairs = chunk_rows * top_k
    if num_pairs > BUCKET_MAX_PAIRS:
        return None
    if cdiv(num_pairs, max(1, expected_slots)) > NVIDIA_MOE_RAW_INT8_GEMV_MAX_AVG_M:
        return None
    return Int8GemvSchedule(block_m=NVIDIA_MOE_RAW_INT8_GEMV_BLOCK_M, warps_n=4)


_W8A8_GEMV_BLOCK_SIZES = (64, 128, 256)
_W8A8_GEMV_BLOCK_K = 128
FUSED_UP_SWIGLU_WARPS = 4
FUSED_DOWN_WARPS_K = 4
FUSED_DOWN_ROWS_PER_WARP = 2


@dataclass(frozen=True, slots=True)
class NvidiaMoeW8A8GemvSchedule:
    """Resolved NVIDIA SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV configuration."""

    block_m: int
    block_k: int
    num_warps: int
    rows_per_warp: int
    maxnreg: int | None = None
    fused_up_maxnreg: int | None = None
    fused_down_maxnreg: int | None = None
    fused_down_has_full: bool = True
    fused_down_tail_mode: int = 0

    @property
    def block_n(self) -> int:
        """Number of output rows computed by one CTA."""
        return self.rows_per_warp * self.num_warps


def _resolve_fused_down_plan(
    target: AcceleratorTarget,
    *,
    top_k: int,
    block_size: int,
) -> tuple[bool, int, int | None]:
    """Return ``(has_full, tail_mode, maxnreg)`` for M=1 fused parallel-expert ``down_proj``."""
    sm80_bs256_cap = 128 if (target.is_cuda_capability(8, 0) and block_size == 256) else None
    if top_k < 2:
        return True, 0, sm80_bs256_cap
    rem = top_k % FUSED_DOWN_WARPS_K
    if block_size == 64:
        # bs=64 already uses ~72-80 regs with a full pass; only enable the 1-row cooperative tail
        # for top_k=2 (no main loop, 40-48 regs, 0 spills) to avoid spilling or occupancy cliffs.
        if top_k == 2:
            return False, 2, None
        return True, 0, None
    if rem in (1, 2):
        has_full = top_k >= FUSED_DOWN_WARPS_K
        return has_full, rem, sm80_bs256_cap if has_full else None
    # rem in (0, 3): rem == 0 has no tail; rem == 3 already keeps 3/4 warps busy in 1 pass.
    return True, 0, sm80_bs256_cap


def select_trellis_w8a8_gemv_schedule(
    target: AcceleratorTarget,
    *,
    batched: bool,
    num_pairs: int,
    expected_slots: int,
    logical_dtype: torch.dtype,
    out_features: int,
    in_features: int,
    block_size: int,
    rows: int | None = None,
    is_down: bool = False,
) -> NvidiaMoeW8A8GemvSchedule | None:
    """Select the fused SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV schedule when eligible."""
    if (
        not target.cuda_capability_at_least(8, 0)
        or logical_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or out_features <= 0
        or in_features <= 0
        or block_size not in _W8A8_GEMV_BLOCK_SIZES
        or in_features % block_size != 0
    ):
        return None
    blocks_per_row = in_features // block_size
    _, max_width = stored_bytes_bounds(block_size)
    # Keep per-slot row_offsets (int32) and per-slot word offsets (< 2^31 words) in bounds.
    if out_features * max_width >= 2**31 or out_features * blocks_per_row * max_width >= 2**33:
        return None
    is_sm89 = target.is_cuda_capability(8, 9)
    # SM86/SM87 cap at 16 CTAs/SM (vs 24 on SM89/SM12x and 32 on SM80), so they keep
    # multi-warp CTAs to maintain warp occupancy and avoid ptxas spills.
    is_low_cta_sm8x = (
        target.is_cuda_capability(8) and not target.is_cuda_capability(8, 0) and not is_sm89
    )
    fused_up_maxnreg: int | None = None
    fused_down_has_full = True
    fused_down_tail_mode = 0
    fused_down_maxnreg: int | None = None
    if not batched:
        block_m = 1
        if (target.is_sm12x or is_low_cta_sm8x) and block_size == 256:
            # Unified whole-block bs=256 fits naturally in <=72 regs (0 spills, 24-48 warps/SM) at
            # 2 warps x 2 rows/warp on SM12x and SM86/SM87.
            num_warps = 2
            rows_per_warp = 2
            maxnreg = None
        else:
            num_warps = 2 if is_low_cta_sm8x else 1
            # On SM89 (24 CTAs/SM), 2 rows/warp in a 1-warp CTA fits <=80 regs naturally (0 spills,
            # full 24 CTAs/SM) and unlocks the 2-stage whole-block pipeline.
            rows_per_warp = 2 if (is_sm89 and block_size in (128, 256)) else 4
            # 1-warp m1 bs=128 naturally fits in 79-80 regs (sk=1) with 0 spills uncapped, whereas
            # explicit maxnreg=80 triggers spurious ptxas-blackwell spills on SM12x.
            maxnreg = None
        if is_down:
            fused_down_has_full, fused_down_tail_mode, fused_down_maxnreg = (
                _resolve_fused_down_plan(target, top_k=num_pairs, block_size=block_size)
            )
        else:
            # 4-warp paired-row fused SwiGLU up_proj fits in 64 regs with 0 spills across
            # SM80..SM121; SM12x prefers explicit maxnreg=64 for aggressive 2-stage scheduling,
            # while SM8x compiles naturally to 40-64 regs (0 spills, up to 48 warps/SM on SM89).
            fused_up_maxnreg = 64 if target.is_sm12x else None
    else:
        use_sparse_bm2 = (
            rows <= TRELLIS_GEMV_SPARSE_BLOCK_M
            if rows is not None
            else num_pairs <= max(1, expected_slots)
        )
        block_m = TRELLIS_GEMV_SPARSE_BLOCK_M if use_sparse_bm2 else TRELLIS_GEMV_BATCH_BLOCK_M
        if target.is_sm12x and block_size == 256:
            # Unified whole-block bs=256 naturally fits <=64 regs (bm=2, 2w x 2rpw) and ~72 regs
            # (bm=4, 4w x 2rpw) on SM12x with 0 spills and higher occupancy than 4-row/warp CTAs.
            num_warps = 2 if block_m == TRELLIS_GEMV_SPARSE_BLOCK_M else 4
            rows_per_warp = 2
            maxnreg = None
        else:
            # Single-warp sparse bs=128/256 CTAs unlock the zero-SMEM 2-stage whole-block pipeline:
            # always on SM80/SM12x (bs=128), and on SM89 at very sparse pair densities
            # (< 0.5 pairs/slot) before 4-warp CTA amortization wins at higher batch sizes.
            use_single_warp_batched = (
                not is_low_cta_sm8x
                and block_size in (128, 256)
                and block_m == TRELLIS_GEMV_SPARSE_BLOCK_M
                and (not is_sm89 or num_pairs * 2 < max(1, expected_slots))
            )
            num_warps = 1 if use_single_warp_batched else 4
            rows_per_warp = 4
            maxnreg = 80 if (target.is_sm12x and num_warps == 1 and block_size == 128) else None
    return NvidiaMoeW8A8GemvSchedule(
        block_m=block_m,
        block_k=_W8A8_GEMV_BLOCK_K,
        num_warps=num_warps,
        rows_per_warp=rows_per_warp,
        maxnreg=maxnreg,
        fused_up_maxnreg=fused_up_maxnreg,
        fused_down_maxnreg=fused_down_maxnreg,
        fused_down_has_full=fused_down_has_full,
        fused_down_tail_mode=fused_down_tail_mode,
    )


def use_trellis_w8a8_batched_decode(
    *,
    rows: int,
    top_k: int,
    expected_slots: int,
    up_block_size: int,
    down_block_size: int,
) -> bool:
    """Return True when SM80+ Trellis should use bucketed ``dp4a`` W8A8 GEMV over Gluon prefill."""
    num_pairs = rows * top_k
    if rows <= 1 or num_pairs > BUCKET_MAX_PAIRS:
        return False
    slots = max(1, expected_slots)
    if rows <= BATCH_MAX_ROWS:
        if (
            up_block_size in _W8A8_GEMV_BLOCK_SIZES
            and down_block_size in _W8A8_GEMV_BLOCK_SIZES
            and num_pairs <= slots * NVIDIA_MOE_GLUON_W8A8_MAX_AVG_M
        ):
            return num_pairs <= 2 * slots
        return True
    return num_pairs <= slots


type NvidiaMoeW8A8DecodePlan = MoeGemvPlan[NvidiaMoeW8A8GemvSchedule]


def select_trellis_w8a8_decode_plan(  # noqa: PLR0913 - pairs up/down decode eligibility
    target: AcceleratorTarget,
    *,
    regime: str,
    rows: int,
    chunk_rows: int,
    top_k: int,
    expected_slots: int,
    logical_dtype: torch.dtype,
    hidden_size: int,
    intermediate_size: int,
    gate_up_out: int,
    up_block_size: int,
    down_block_size: int,
    activation_fn: str = "swiglu",
    up_aligned: bool = True,
    down_aligned: bool = True,
) -> NvidiaMoeW8A8DecodePlan | None:
    """Select the paired SM80+ Trellis W8A8 ``dp4a`` GEMV decode plan when eligible."""
    if not target.cuda_capability_at_least(8, 0) or not (up_aligned and down_aligned):
        return None
    use_w8a8_decode = regime == "m1" or (
        chunk_rows == rows
        and use_trellis_w8a8_batched_decode(
            rows=rows,
            top_k=top_k,
            expected_slots=expected_slots,
            up_block_size=up_block_size,
            down_block_size=down_block_size,
        )
    )
    if not use_w8a8_decode:
        return None
    batched = regime != "m1"
    num_pairs = chunk_rows * top_k
    up_sched = select_trellis_w8a8_gemv_schedule(
        target,
        batched=batched,
        num_pairs=num_pairs,
        expected_slots=expected_slots,
        logical_dtype=logical_dtype,
        out_features=gate_up_out,
        in_features=hidden_size,
        block_size=up_block_size,
        rows=chunk_rows,
        is_down=False,
    )
    down_sched = select_trellis_w8a8_gemv_schedule(
        target,
        batched=batched,
        num_pairs=num_pairs,
        expected_slots=expected_slots,
        logical_dtype=logical_dtype,
        out_features=hidden_size,
        in_features=intermediate_size,
        block_size=down_block_size,
        rows=chunk_rows,
        is_down=True,
    )
    if up_sched is None or down_sched is None:
        return None
    use_fused_down = (regime == "m1") and (top_k >= 2)
    use_fused_up_swiglu = (
        (regime == "m1") and (activation_fn == "swiglu") and (gate_up_out == 2 * intermediate_size)
    )
    return MoeGemvPlan(
        batched=batched,
        up_schedule=up_sched,
        down_schedule=down_sched,
        use_fused_down=use_fused_down,
        use_fused_up_swiglu=use_fused_up_swiglu,
    )


NVIDIA_MOE_GLUON_W8A8_MAX_AVG_M = 512


@dataclass(frozen=True, slots=True)
class NvidiaMoeGluonW8A8Schedule:
    """Resolved NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` MoE grouped GEMM configuration."""

    block_m: int
    block_n: int
    block_k: int
    warps_m: int
    warps_n: int
    maxnreg: int | None = None

    @property
    def num_warps(self) -> int:
        """Total warps per CTA."""
        return self.warps_m * self.warps_n


def resolve_trellis_gluon_w8a8_schedule(
    target: AcceleratorTarget,
    *,
    avg_m: int,
    block_size: int,
    bucket_block_m: int | None = None,
) -> NvidiaMoeGluonW8A8Schedule | None:
    """Resolve NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` tile schedule for ``(avg_m, block_size)``."""
    if not target.cuda_capability_at_least(8, 0) or avg_m > NVIDIA_MOE_GLUON_W8A8_MAX_AVG_M:
        return None
    tier = (
        bucket_block_m
        if bucket_block_m is not None
        else (16 if avg_m <= 16 else (32 if avg_m <= 32 else (64 if avg_m <= 64 else 128)))
    )
    if tier == 16:
        cfg = (16, 32, 1, 4)
    elif tier == 32:
        cfg = (32, 32, 2, 2)
    elif tier == 64:
        cfg = (64, 64, 4, 2)
    elif tier == 128:
        cfg = (128, 64, 4, 4)
    else:
        return None
    block_m, block_n, warps_m, warps_n = cfg
    return NvidiaMoeGluonW8A8Schedule(
        block_m=block_m,
        block_n=block_n,
        block_k=128 if block_size in (128, 256) else 64,
        warps_m=warps_m,
        warps_n=warps_n,
        maxnreg=gluon_w8a8_maxnreg(target, block_size),
    )


def trellis_prefill_scratch_bytes(target: AcceleratorTarget) -> int:
    """Return bounded Trellis MoE prefill INT8 scratch budget matching target cache capacity."""
    return (
        TRELLIS_LARGE_SCRATCH_BYTES if target.is_cuda_capability(12, 0) else TRELLIS_SCRATCH_BYTES
    )
