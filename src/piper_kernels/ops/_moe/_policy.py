"""Triton-free target schedule routers for MoE operators."""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

from . import _schedule
from ._amd import policy as _amd_policy
from ._nvidia import policy as _nvidia_policy


def select_int8_launch_schedule(target: AcceleratorTarget) -> _schedule.Int8LaunchSchedule:
    """Resolve the INT8 decode launch schedule for ``target``."""
    if target.is_nvidia_cuda:
        return _nvidia_policy.select_int8_launch_schedule(target)
    if target.is_amd_hip:
        return _amd_policy.select_int8_launch_schedule(target)
    return _schedule.default_int8_launch_schedule()


def select_int8_prefill_schedule(
    target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
) -> _schedule.Int8PrefillSchedule:
    """Resolve the INT8 grouped prefill schedule for ``target``."""
    if target.is_amd_hip:
        return _amd_policy.select_int8_prefill_schedule(
            target,
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
        )
    return _schedule.build_int8_prefill_schedule(
        select_int8_launch_schedule(target),
        chunk_rows=chunk_rows,
        top_k=top_k,
        num_slots=num_slots,
        active_slots_hint=active_slots_hint,
    )


def select_trellis_schedule(
    target: AcceleratorTarget,
    *,
    batched: bool,
    num_pairs: int,
    expected_slots: int,
) -> _schedule.TrellisMoeSchedule:
    """Resolve the Trellis GEMV schedule for ``target``."""
    if target.is_nvidia_cuda:
        return _nvidia_policy.select_trellis_schedule(
            target, batched=batched, num_pairs=num_pairs, expected_slots=expected_slots
        )
    if target.is_amd_hip:
        return _amd_policy.select_trellis_schedule(
            target, batched=batched, num_pairs=num_pairs, expected_slots=expected_slots
        )
    return _schedule.default_trellis_schedule(batched=batched)


def supports_trellis_int8_prefill(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` permits routing Trellis prefill through an INT8 backend."""
    if target.is_nvidia_cuda:
        return _nvidia_policy.supports_trellis_int8_prefill(target)
    return True


def trellis_prefill_scratch_bytes(target: AcceleratorTarget) -> int:
    """Return bounded Trellis MoE prefill INT8 scratch budget for ``target``."""
    if target.is_nvidia_cuda:
        return _nvidia_policy.trellis_prefill_scratch_bytes(target)
    return _schedule.TRELLIS_SCRATCH_BYTES


def _is_narrow_pre_sm80_16bit(target: AcceleratorTarget, dtype: torch.dtype) -> bool:
    return (
        target.is_nvidia_cuda
        and not target.cuda_capability_at_least(8, 0)
        and dtype in (torch.float16, torch.bfloat16)
    )


def select_unquantized_dot_options(
    target: AcceleratorTarget, dtype: torch.dtype
) -> tuple[bool, bool]:
    """Return ``(pipelined, cast_dot_fp32)`` for unquantized MoE ``tl.dot`` kernels."""
    pipelined = target.cuda_capability_at_least(8, 0) or target.is_hip_architecture(
        *GFX120X_ARCHITECTURES
    )
    cast_dot_fp32 = (
        target.is_nvidia_cuda
        and not target.cuda_capability_at_least(8, 0)
        and dtype is torch.bfloat16
    )
    return pipelined, cast_dot_fp32


def select_unquantized_prefill_schedule(
    target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    dtype: torch.dtype,
) -> _schedule.UnquantizedPrefillSchedule:
    """Resolve the unquantized FP16/BF16/FP32 grouped MoE GEMM schedule for ``target``."""
    pipelined, _ = select_unquantized_dot_options(target, dtype)
    return _schedule.select_unquantized_prefill_schedule(
        chunk_rows=chunk_rows,
        top_k=top_k,
        num_slots=num_slots,
        active_slots_hint=active_slots_hint,
        elem_bytes=dtype.itemsize,
        pipelined=pipelined,
        narrow_fp16_mma=_is_narrow_pre_sm80_16bit(target, dtype),
    )
