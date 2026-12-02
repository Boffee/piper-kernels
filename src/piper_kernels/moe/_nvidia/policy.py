"""NVIDIA MoE launch schedules for SM12x NVFP4, ConvRot INT8, and ConvRot Trellis."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.trellis._layout import stored_bytes_bounds

from .._schedule import (
    NVFP4_DOT_BLOCK_K,
    NVFP4_DOT_BLOCK_N,
    NVFP4_DOT_NUM_WARPS_CUDA,
    NVFP4_GEMV_BLOCK_N,
    NVFP4_GEMV_NUM_WARPS,
    NVFP4_SM120_DOT_NUM_WARPS,
    NVFP4_SM120_GEMV_BLOCK_K,
    NVFP4_SM120_M1_SPLITK_CTA_MULT,
    NVFP4_SM120_PREFILL_BLOCK_K,
    PREFILL_NVFP4_BLOCK_K,
    PREFILL_NVFP4_DENSE_BLOCK_M,
    PREFILL_NVFP4_SPARSE_BLOCK_M,
    PREFILL_NVFP4_SPARSE_BLOCK_N,
    PREFILL_NVFP4_W4A4_DENSE_THRESHOLD,
    TRELLIS_GEMV_BATCH_BLOCK_M,
    TRELLIS_GEMV_GFX120X_SPARSE_BLOCK_M,
    TRELLIS_GEMV_NUM_WARPS,
    TRELLIS_LARGE_SCRATCH_BYTES,
    TRELLIS_SCRATCH_BYTES,
    Int8LaunchSchedule,
    Nvfp4BatchedSchedule,
    Nvfp4M1Schedule,
    Nvfp4PrefillSchedule,
    Nvfp4W4A4PrefillSchedule,
    TrellisMoeSchedule,
    cdiv,
    select_prefill_block_m,
)


def _require_nvfp4_sm12x(target: AcceleratorTarget) -> None:
    if not target.supports_nvfp4_w4a16:
        raise ValueError(
            "NVFP4 MoE requires NVIDIA SM12x (use ConvRot INT8 or ConvRot Trellis on other GPUs)"
        )


def select_nvfp4_m1_schedule(target: AcceleratorTarget) -> Nvfp4M1Schedule:
    """Resolve single-token NVFP4 MoE projection schedule for NVIDIA SM12x."""
    _require_nvfp4_sm12x(target)
    return Nvfp4M1Schedule(
        block_n=NVFP4_GEMV_BLOCK_N,
        block_k=NVFP4_SM120_GEMV_BLOCK_K,
        num_warps=NVFP4_GEMV_NUM_WARPS,
        splitk_cta_multiplier=NVFP4_SM120_M1_SPLITK_CTA_MULT,
    )


def select_nvfp4_batched_schedule(
    target: AcceleratorTarget,
    *,
    rows: int,
    active_dtype: torch.dtype,
    logical_dtype: torch.dtype,
) -> Nvfp4BatchedSchedule:
    """Resolve small-batch NVFP4 MoE schedule for NVIDIA SM12x."""
    _require_nvfp4_sm12x(target)
    use_dot = rows > 4 and (
        active_dtype in (torch.float16, torch.bfloat16)
        or (active_dtype is torch.float32 and logical_dtype is torch.bfloat16)
    )
    cast_fp32_to_bf16 = use_dot and active_dtype is torch.float32
    post_scale_only = not (use_dot and active_dtype is torch.float16)
    if use_dot:
        return Nvfp4BatchedSchedule(
            use_dot=True,
            cast_fp32_to_bf16=cast_fp32_to_bf16,
            post_scale_only=post_scale_only,
            block_n=NVFP4_DOT_BLOCK_N,
            block_k=NVFP4_DOT_BLOCK_K,
            num_warps=NVFP4_SM120_DOT_NUM_WARPS,
            single_dot=True,
        )
    return Nvfp4BatchedSchedule(
        use_dot=False,
        cast_fp32_to_bf16=False,
        post_scale_only=post_scale_only,
        block_n=NVFP4_GEMV_BLOCK_N,
        block_k=NVFP4_SM120_GEMV_BLOCK_K,
        num_warps=NVFP4_GEMV_NUM_WARPS,
        single_dot=False,
    )


def select_nvfp4_prefill_schedule(
    target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    active_dtype: torch.dtype,
    logical_dtype: torch.dtype,
) -> Nvfp4PrefillSchedule:
    """Resolve grouped prefill NVFP4 MoE schedule for NVIDIA SM12x."""
    _require_nvfp4_sm12x(target)
    force_fp32_dot = active_dtype is torch.float32 and logical_dtype is not torch.bfloat16
    cast_fp32_to_bf16 = (not force_fp32_dot) and (active_dtype is torch.float32)
    block_m = select_prefill_block_m(
        chunk_rows,
        top_k,
        num_slots,
        active_slots_hint,
        sparse_m=PREFILL_NVFP4_SPARSE_BLOCK_M,
        dense_m=PREFILL_NVFP4_DENSE_BLOCK_M,
    )
    if not force_fp32_dot:
        return Nvfp4PrefillSchedule(
            cast_fp32_to_bf16=cast_fp32_to_bf16,
            force_fp32_dot=False,
            block_m=block_m,
            block_n=NVFP4_DOT_BLOCK_N,
            block_k=NVFP4_SM120_PREFILL_BLOCK_K,
            num_warps=NVFP4_SM120_DOT_NUM_WARPS,
            single_dot=True,
        )
    return Nvfp4PrefillSchedule(
        cast_fp32_to_bf16=False,
        force_fp32_dot=True,
        block_m=block_m,
        block_n=PREFILL_NVFP4_SPARSE_BLOCK_N,
        block_k=PREFILL_NVFP4_BLOCK_K,
        num_warps=NVFP4_DOT_NUM_WARPS_CUDA,
        single_dot=False,
    )


def select_nvfp4_w4a4_prefill_schedule(
    target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
) -> Nvfp4W4A4PrefillSchedule:
    """Resolve grouped prefill NVFP4 W4A4 ``tl.dot_scaled`` schedule for NVIDIA SM12x."""
    _require_nvfp4_sm12x(target)
    eff_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
    avg_m = cdiv(chunk_rows * top_k, max(1, eff_slots))
    if avg_m <= PREFILL_NVFP4_W4A4_DENSE_THRESHOLD:
        return Nvfp4W4A4PrefillSchedule(
            block_m=32,
            block_n=128,
            block_k=256,
            num_warps=4,
            num_stages=3,
        )
    return Nvfp4W4A4PrefillSchedule(
        block_m=64,
        block_n=128,
        block_k=128,
        num_warps=8,
        num_stages=3,
    )


def select_int8_launch_schedule(_target: AcceleratorTarget) -> Int8LaunchSchedule:
    """Resolve NVIDIA ConvRot INT8 MoE K-tiling and pipeline-stage schedule."""
    return Int8LaunchSchedule(block_k=64, num_stages=2, lds_only_fences=False)


def select_trellis_schedule(
    target: AcceleratorTarget,
    *,
    batched: bool,
    num_pairs: int,
    expected_slots: int,
) -> TrellisMoeSchedule:
    """Resolve NVIDIA ConvRot Trellis MoE GEMV schedule for ``target``."""
    del num_pairs, expected_slots
    is_sm12x = target.is_sm12x
    block_m = TRELLIS_GEMV_BATCH_BLOCK_M if batched else 1
    return TrellisMoeSchedule(
        block_m=block_m,
        block_n=2 if is_sm12x else 1,
        num_warps=TRELLIS_GEMV_NUM_WARPS,
        unroll_k=2 if is_sm12x else 1,
        use_dp4a=True,
        use_sad_u8=False,
        split_x_loads=False,
        use_subtile_splitk=is_sm12x,
    )


_SM12X_W8A8_GEMV_BLOCK_SIZES = (64, 128, 192, 256)
_SM12X_W8A8_GEMV_BLOCK_K = 128


@dataclass(frozen=True, slots=True)
class NvidiaMoeW8A8GemvSchedule:
    """Resolved NVIDIA SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV configuration."""

    block_m: int
    block_k: int
    num_warps: int
    rows_per_warp: int
    maxnreg: int | None = None

    @property
    def block_n(self) -> int:
        """Number of output rows computed by one CTA."""
        return self.rows_per_warp * self.num_warps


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
    bytes_per_block: int,
    variable_rows: bool,
) -> NvidiaMoeW8A8GemvSchedule | None:
    """Select the fused SM80+ zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV schedule when eligible."""
    if (
        not target.cuda_capability_at_least(8, 0)
        or logical_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or out_features <= 0
        or in_features <= 0
        or block_size not in _SM12X_W8A8_GEMV_BLOCK_SIZES
        or in_features % block_size != 0
        or (not variable_rows and (bytes_per_block <= 0 or bytes_per_block % 4 != 0))
    ):
        return None
    if variable_rows:
        blocks_per_row = in_features // block_size
        _, max_width = stored_bytes_bounds(block_size)
        # Keep per-slot row_offsets (int32) and per-slot word offsets (< 2^31 words) in bounds.
        if out_features * max_width >= 2**31 or out_features * blocks_per_row * max_width >= 2**33:
            return None
    if not batched:
        block_m = 1
        # Consumer SM8x (SM86/SM87/SM89) caps at 16 CTAs/SM (vs 32 on SM80/SM90 and 24 on SM12x);
        # 2 warps/CTA doubles warp occupancy (32 vs 16 warps/SM) and eliminates ptxas spills.
        num_warps = (
            2 if (target.is_cuda_capability(8) and not target.is_cuda_capability(8, 0)) else 1
        )
        rows_per_warp = 4
    else:
        block_m = (
            TRELLIS_GEMV_GFX120X_SPARSE_BLOCK_M
            if num_pairs < max(1, expected_slots)
            else TRELLIS_GEMV_BATCH_BLOCK_M
        )
        num_warps = 4
        rows_per_warp = 4
    maxnreg = (
        96 if (target.is_sm12x and not batched and variable_rows and block_size == 256) else None
    )
    return NvidiaMoeW8A8GemvSchedule(
        block_m=block_m,
        block_k=_SM12X_W8A8_GEMV_BLOCK_K,
        num_warps=num_warps,
        rows_per_warp=rows_per_warp,
        maxnreg=maxnreg,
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

    @property
    def num_warps(self) -> int:
        """Total warps per CTA."""
        return self.warps_m * self.warps_n


@dataclass(frozen=True, slots=True)
class NvidiaMoeGluonPrefillPlan:
    """Resolved NVIDIA SM80+ Gluon W8A8 prefill schedules and shared bucket row height."""

    bucket_block_m: int
    up_schedule: NvidiaMoeGluonW8A8Schedule | None
    down_schedule: NvidiaMoeGluonW8A8Schedule | None


def _resolve_nvidia_gluon_w8a8_tier(
    tier: int, block_size: int
) -> NvidiaMoeGluonW8A8Schedule | None:
    block_k = 128 if block_size in (128, 256) else 64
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
        block_k=block_k,
        warps_m=warps_m,
        warps_n=warps_n,
    )


def select_trellis_gluon_w8a8_schedule(  # noqa: PLR0913 - mirrors MoE prefill eligibility inputs
    target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    out_features: int,
    in_features: int,
    block_size: int,
    bytes_per_block: int,
    variable_rows: bool,
    bucket_block_m: int | None = None,
    stream_bytes: int | None = None,
) -> NvidiaMoeGluonW8A8Schedule | None:
    """Select the fused SM80+ Gluon SMEM W8A8 ``mma_v2`` MoE schedule when eligible."""
    num_pairs = chunk_rows * top_k
    if (
        not target.cuda_capability_at_least(8, 0)
        or block_size not in _SM12X_W8A8_GEMV_BLOCK_SIZES
        or out_features <= 0
        or in_features <= 0
        or in_features % block_size != 0
        or num_slots <= 0
        or chunk_rows <= 0
        or top_k <= 0
        or num_pairs * in_features >= 2**31
        or num_pairs * out_features >= 2**31
    ):
        return None
    blocks_per_row = in_features // block_size
    if variable_rows:
        min_stored, max_stored = stored_bytes_bounds(block_size)
        min_bytes = out_features * blocks_per_row * min_stored
        if (
            out_features * max_stored >= 2**31
            or (stream_bytes is not None and (stream_bytes < min_bytes or stream_bytes >= 2**33))
            or (stream_bytes is None and out_features * blocks_per_row * max_stored >= 2**33)
        ):
            return None
    elif (
        bytes_per_block <= 0
        or bytes_per_block % 4 != 0
        or out_features * blocks_per_row * bytes_per_block >= 2**31
    ):
        return None
    eff_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
    avg_m = cdiv(num_pairs, max(1, eff_slots))
    if avg_m > NVIDIA_MOE_GLUON_W8A8_MAX_AVG_M:
        return None
    if bucket_block_m is not None:
        return _resolve_nvidia_gluon_w8a8_tier(bucket_block_m, block_size)
    tier = 16 if avg_m <= 16 else (32 if avg_m <= 32 else (64 if avg_m <= 64 else 128))
    return _resolve_nvidia_gluon_w8a8_tier(tier, block_size)


def select_trellis_gluon_prefill_pair(  # noqa: PLR0913 - pairs up/down prefill eligibility
    target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    fallback_block_m: int,
    hidden_size: int,
    intermediate_size: int,
    up_gate_out: int,
    up_block_size: int,
    down_block_size: int,
    up_bytes_per_block: int,
    down_bytes_per_block: int,
    up_variable_rows: bool,
    down_variable_rows: bool,
    up_eligible: bool = True,
    down_eligible: bool = True,
    up_stream_bytes: int | None = None,
    down_stream_bytes: int | None = None,
) -> NvidiaMoeGluonPrefillPlan:
    """Resolve aligned SM80+ Gluon W8A8 schedules and bucket tile height for one prefill chunk."""
    up_gluon = (
        select_trellis_gluon_w8a8_schedule(
            target,
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
            out_features=up_gate_out,
            in_features=hidden_size,
            block_size=up_block_size,
            bytes_per_block=up_bytes_per_block,
            variable_rows=up_variable_rows,
            stream_bytes=up_stream_bytes,
        )
        if up_eligible
        else None
    )
    dn_gluon = (
        select_trellis_gluon_w8a8_schedule(
            target,
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
            out_features=hidden_size,
            in_features=intermediate_size,
            block_size=down_block_size,
            bytes_per_block=down_bytes_per_block,
            variable_rows=down_variable_rows,
            stream_bytes=down_stream_bytes,
        )
        if down_eligible
        else None
    )
    if up_gluon is not None and dn_gluon is not None:
        return NvidiaMoeGluonPrefillPlan(
            bucket_block_m=up_gluon.block_m,
            up_schedule=up_gluon,
            down_schedule=dn_gluon,
        )
    up_aligned = (
        select_trellis_gluon_w8a8_schedule(
            target,
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
            out_features=up_gate_out,
            in_features=hidden_size,
            block_size=up_block_size,
            bytes_per_block=up_bytes_per_block,
            variable_rows=up_variable_rows,
            bucket_block_m=fallback_block_m,
            stream_bytes=up_stream_bytes,
        )
        if up_gluon is not None
        else None
    )
    dn_aligned = (
        select_trellis_gluon_w8a8_schedule(
            target,
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
            out_features=hidden_size,
            in_features=intermediate_size,
            block_size=down_block_size,
            bytes_per_block=down_bytes_per_block,
            variable_rows=down_variable_rows,
            bucket_block_m=fallback_block_m,
            stream_bytes=down_stream_bytes,
        )
        if dn_gluon is not None
        else None
    )
    return NvidiaMoeGluonPrefillPlan(
        bucket_block_m=fallback_block_m,
        up_schedule=up_aligned,
        down_schedule=dn_aligned,
    )


def trellis_prefill_scratch_bytes(target: AcceleratorTarget) -> int:
    """Return bounded Trellis MoE prefill INT8 scratch budget matching target cache capacity."""
    return (
        TRELLIS_LARGE_SCRATCH_BYTES if target.is_cuda_capability(12, 0) else TRELLIS_SCRATCH_BYTES
    )


def supports_trellis_int8_prefill(target: AcceleratorTarget) -> bool:
    """Return whether NVIDIA ``target`` supports Trellis INT8 W8A8 prefill scratch."""
    return target.cuda_capability_at_least(8)
