"""Triton-free target schedule routers for MoE operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights.trellis._layout import stored_bytes_bounds

from . import _schedule
from ._amd import policy as _amd_policy
from ._nvidia import policy as _nvidia_policy

type TrellisW8A8DecodePlan = (
    _nvidia_policy.NvidiaMoeW8A8DecodePlan | _amd_policy.Rdna4MoeInt8DecodePlan
)
type TrellisGluonW8A8Schedule = (
    _nvidia_policy.NvidiaMoeGluonW8A8Schedule | _amd_policy.Rdna4MoeGluonW8A8Schedule
)
type TrellisGluonPrefillPlan = _schedule.TrellisGluonPrefillPlan[TrellisGluonW8A8Schedule]

_TRELLIS_GLUON_BLOCK_SIZES = (64, 128, 256)


@dataclass(frozen=True, slots=True)
class Int8MoeExecutionPlan:
    """Resolved ConvRot INT8 MoE execution plan shared by runtime and offline compile."""

    kind: Literal["gemv", "prefill"]
    chunk_rows: int
    gemv_plan: _schedule.Int8GemvPlan | None = None


@dataclass(frozen=True, slots=True)
class TrellisMoeExecutionPlan:
    """Resolved ConvRot Trellis MoE execution plan shared by runtime and offline compile."""

    kind: Literal["w8a8_decode", "prefill"]
    chunk_rows: int
    decode_plan: TrellisW8A8DecodePlan | None = None


def select_raw_int8_gemv_plan(  # noqa: PLR0913 - shared runtime/compile raw INT8 GEMV router
    target: AcceleratorTarget,
    *,
    regime: str,
    rows: int,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    logical_dtype: torch.dtype,
    hidden_size: int,
    intermediate_size: int,
    gate_up_out: int,
) -> _schedule.Int8GemvPlan | None:
    """Resolve paired up/down ConvRot INT8 Gluon GEMV plan for NVIDIA SM80+ or AMD RDNA4."""
    if target.is_amd_hip:
        return _amd_policy.select_rdna4_int8_decode_plan(
            target,
            regime=regime,
            chunk_rows=chunk_rows,
            num_pairs=chunk_rows * top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
            logical_dtype=logical_dtype,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            gate_up_out=gate_up_out,
        )
    if target.is_nvidia_cuda:
        expected_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
        up = _nvidia_policy.select_nvidia_int8_gemv_schedule(
            target,
            regime=regime,
            rows=rows,
            chunk_rows=chunk_rows,
            top_k=top_k,
            expected_slots=expected_slots,
            logical_dtype=logical_dtype,
            out_features=gate_up_out,
            in_features=hidden_size,
        )
        dn = _nvidia_policy.select_nvidia_int8_gemv_schedule(
            target,
            regime=regime,
            rows=rows,
            chunk_rows=chunk_rows,
            top_k=top_k,
            expected_slots=expected_slots,
            logical_dtype=logical_dtype,
            out_features=hidden_size,
            in_features=intermediate_size,
        )
        if up is None or dn is None:
            return None
        return _schedule.MoeGemvPlan(
            batched=(regime != "m1"),
            up_schedule=up,
            down_schedule=dn,
            use_fused_down=(regime == "m1"),
        )
    return None


def plan_int8_moe_execution(
    target: AcceleratorTarget,
    *,
    rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    logical_dtype: torch.dtype,
    hidden_size: int,
    intermediate_size: int,
    gate_up_out: int,
    weights_aligned: bool = True,
) -> Int8MoeExecutionPlan:
    """Resolve whether ConvRot INT8 MoE runs zero-SMEM Gluon GEMV or grouped prefill."""
    bytes_per_pair = _schedule.prefill_bytes_per_pair(
        is_int8=True,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        gate_up_out=gate_up_out,
        logical_elem_bytes=logical_dtype.itemsize,
    )
    regime, chunk_rows = _schedule.select_moe_execution_regime(rows, top_k, bytes_per_pair)
    gemv_plan = (
        select_raw_int8_gemv_plan(
            target,
            regime=regime,
            rows=rows,
            chunk_rows=min(rows, chunk_rows),
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
            logical_dtype=logical_dtype,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            gate_up_out=gate_up_out,
        )
        if weights_aligned
        else None
    )
    if gemv_plan is not None:
        return Int8MoeExecutionPlan(
            kind="gemv",
            chunk_rows=chunk_rows,
            gemv_plan=gemv_plan,
        )
    prefill_chunk_rows = (
        chunk_rows
        if regime == "prefill"
        else _schedule.select_prefill_chunk_rows(rows, top_k, bytes_per_pair)
    )
    return Int8MoeExecutionPlan(kind="prefill", chunk_rows=prefill_chunk_rows)


def select_int8_prefill_schedule(
    target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
) -> _schedule.Int8PrefillSchedule:
    """Resolve the INT8 grouped prefill schedule for ``target``."""
    if target.is_nvidia_cuda:
        return _nvidia_policy.select_int8_prefill_schedule(
            target,
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
        )
    if target.is_amd_hip:
        return _amd_policy.select_int8_prefill_schedule(
            target,
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
        )
    return _schedule.default_int8_prefill_schedule(
        chunk_rows=chunk_rows,
        top_k=top_k,
        num_slots=num_slots,
        active_slots_hint=active_slots_hint,
    )


def plan_trellis_moe_execution(  # noqa: PLR0913 - shared runtime/compile plan inputs
    target: AcceleratorTarget,
    *,
    rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    logical_dtype: torch.dtype,
    hidden_size: int,
    intermediate_size: int,
    gate_up_out: int,
    up_block_size: int,
    down_block_size: int,
    activation_fn: str = "swiglu",
    up_aligned: bool = True,
    down_aligned: bool = True,
) -> TrellisMoeExecutionPlan:
    """Resolve whether ConvRot Trellis MoE runs fused W8A8 GEMV decode or grouped W8A8 prefill."""
    bytes_per_pair = _schedule.prefill_bytes_per_pair(
        is_int8=True,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        gate_up_out=gate_up_out,
        logical_elem_bytes=logical_dtype.itemsize,
    )
    regime, chunk_rows = _schedule.select_moe_execution_regime(rows, top_k, bytes_per_pair)
    expected_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
    decode_plan: TrellisW8A8DecodePlan | None = None
    if target.is_nvidia_cuda:
        decode_plan = _nvidia_policy.select_trellis_w8a8_decode_plan(
            target,
            regime=regime,
            rows=rows,
            chunk_rows=chunk_rows,
            top_k=top_k,
            expected_slots=expected_slots,
            logical_dtype=logical_dtype,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            gate_up_out=gate_up_out,
            up_block_size=up_block_size,
            down_block_size=down_block_size,
            activation_fn=activation_fn,
            up_aligned=up_aligned,
            down_aligned=down_aligned,
        )
    elif target.is_amd_hip and regime != "prefill":
        decode_plan = _amd_policy.select_trellis_int8_decode_plan(
            target,
            batched=(regime == "batched"),
            num_pairs=chunk_rows * top_k,
            expected_slots=expected_slots,
            logical_dtype=logical_dtype,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            gate_up_out=gate_up_out,
            up_block_size=up_block_size,
            down_block_size=down_block_size,
            chunk_rows=chunk_rows,
            activation_fn=activation_fn,
            up_aligned=up_aligned,
            down_aligned=down_aligned,
        )
    if decode_plan is not None:
        return TrellisMoeExecutionPlan(
            kind="w8a8_decode",
            chunk_rows=chunk_rows,
            decode_plan=decode_plan,
        )
    prefill_chunk_rows = (
        chunk_rows
        if regime == "prefill"
        else _schedule.select_prefill_chunk_rows(rows, top_k, bytes_per_pair)
    )
    return TrellisMoeExecutionPlan(kind="prefill", chunk_rows=prefill_chunk_rows)


def _select_trellis_gluon_w8a8_schedule(
    target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    out_features: int,
    in_features: int,
    block_size: int,
    bucket_block_m: int | None = None,
) -> TrellisGluonW8A8Schedule | None:
    """Validate shared int32/block-size bounds and resolve target Gluon W8A8 prefill schedule."""
    num_pairs = chunk_rows * top_k
    if (
        block_size not in _TRELLIS_GLUON_BLOCK_SIZES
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
    _, max_stored = stored_bytes_bounds(block_size)
    if out_features * max_stored >= 2**31 or out_features * blocks_per_row * max_stored >= 2**33:
        return None
    eff_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
    avg_m = _schedule.cdiv(num_pairs, max(1, eff_slots))
    if target.is_amd_hip:
        return _amd_policy.resolve_trellis_gluon_w8a8_schedule(
            target, avg_m=avg_m, block_size=block_size, bucket_block_m=bucket_block_m
        )
    if target.is_nvidia_cuda:
        return _nvidia_policy.resolve_trellis_gluon_w8a8_schedule(
            target, avg_m=avg_m, block_size=block_size, bucket_block_m=bucket_block_m
        )
    return None


def supports_moe_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports native GPU MoE kernel execution."""
    return _nvidia_policy.supports_target(target) or _amd_policy.supports_target(target)


def select_trellis_gluon_prefill_pair(  # noqa: PLR0913 - shared runtime/compile gluon prefill
    target: AcceleratorTarget,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    fallback_block_m: int,
    hidden_size: int,
    intermediate_size: int,
    gate_up_out: int,
    up_block_size: int,
    down_block_size: int,
    up_eligible: bool = True,
    down_eligible: bool = True,
) -> TrellisGluonPrefillPlan | None:
    """Resolve aligned fused Gluon W8A8 prefill schedules and bucket tile height for ``target``."""
    if not supports_moe_target(target):
        return None

    def _select_proj(
        out_features: int,
        in_features: int,
        block_size: int,
        *,
        eligible: bool,
        bucket_block_m: int | None = None,
    ) -> TrellisGluonW8A8Schedule | None:
        if not eligible:
            return None
        return _select_trellis_gluon_w8a8_schedule(
            target,
            chunk_rows=chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=active_slots_hint,
            out_features=out_features,
            in_features=in_features,
            block_size=block_size,
            bucket_block_m=bucket_block_m,
        )

    up_gluon = _select_proj(gate_up_out, hidden_size, up_block_size, eligible=up_eligible)
    dn_gluon = _select_proj(hidden_size, intermediate_size, down_block_size, eligible=down_eligible)
    if up_gluon is not None and dn_gluon is not None:
        return _schedule.TrellisGluonPrefillPlan(
            bucket_block_m=up_gluon.block_m,
            up_schedule=up_gluon,
            down_schedule=dn_gluon,
        )
    return _schedule.TrellisGluonPrefillPlan(
        bucket_block_m=fallback_block_m,
        up_schedule=_select_proj(
            gate_up_out,
            hidden_size,
            up_block_size,
            eligible=up_gluon is not None,
            bucket_block_m=fallback_block_m,
        ),
        down_schedule=_select_proj(
            hidden_size,
            intermediate_size,
            down_block_size,
            eligible=dn_gluon is not None,
            bucket_block_m=fallback_block_m,
        ),
    )


def trellis_prefill_scratch_bytes(target: AcceleratorTarget) -> int:
    """Return bounded Trellis MoE prefill INT8 scratch budget for ``target``."""
    if target.is_nvidia_cuda:
        return _nvidia_policy.trellis_prefill_scratch_bytes(target)
    return _schedule.TRELLIS_SCRATCH_BYTES
