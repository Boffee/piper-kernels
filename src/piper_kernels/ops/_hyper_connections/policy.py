"""Triton-free launch schedule dataclasses and target dispatch for ``hc_prepare``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ._amd import policy as amd_policy
from ._nvidia import policy as nvidia_policy
from .contracts import (
    HcPrepareInt8M1Schedule,
    HcPrepareM1Schedule,
    HcPrepareTcSchedule,
    snap_stream_aligned_split_k,
)


def select_hc_prepare_m1_schedule(
    target: AcceleratorTarget,
    *,
    num_sms: int,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    n_down: int,
) -> HcPrepareM1Schedule:
    """Dispatch dense ``M=1`` ``hc_prepare`` schedule selection to the vendor policy."""
    vendor_policy = amd_policy if target.is_amd_hip else nvidia_policy
    return vendor_policy.select_hc_prepare_m1_schedule(
        target,
        num_sms=num_sms,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        n_down=n_down,
    )


def select_hc_prepare_tc_schedule(
    target: AcceleratorTarget,
    *,
    num_sms: int,
    total_rows: int | None,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    n_down: int,
) -> HcPrepareTcSchedule:
    """Dispatch small-batch dense Tensor-Core/WMMA ``hc_prepare`` schedule selection."""
    vendor_policy = amd_policy if target.is_amd_hip else nvidia_policy
    return vendor_policy.select_hc_prepare_tc_schedule(
        target,
        num_sms=num_sms,
        total_rows=total_rows,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        n_down=n_down,
    )


def select_hc_prepare_int8_m1_schedule(
    target: AcceleratorTarget,
    *,
    num_streams: int,
    hidden_dim: int,
    rank: int,
) -> HcPrepareInt8M1Schedule:
    """Dispatch ``M=1`` ConvRot INT8 ``hc_prepare`` schedule selection to the vendor policy."""
    vendor_policy = amd_policy if target.is_amd_hip else nvidia_policy
    return vendor_policy.select_hc_prepare_int8_m1_schedule(
        target,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
    )


def select_hc_prepare_int8_tc_schedule(
    target: AcceleratorTarget,
    *,
    num_sms: int,
    total_rows: int | None,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    n_down: int,
) -> HcPrepareTcSchedule:
    """Dispatch small-batch ConvRot INT8 Tensor-Core/WMMA ``hc_prepare`` schedule selection."""
    vendor_policy = amd_policy if target.is_amd_hip else nvidia_policy
    return vendor_policy.select_hc_prepare_int8_tc_schedule(
        target,
        num_sms=num_sms,
        total_rows=total_rows,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        n_down=n_down,
    )


__all__ = [
    "HcPrepareInt8M1Schedule",
    "HcPrepareM1Schedule",
    "HcPrepareTcSchedule",
    "select_hc_prepare_int8_m1_schedule",
    "select_hc_prepare_int8_tc_schedule",
    "select_hc_prepare_m1_schedule",
    "select_hc_prepare_tc_schedule",
    "snap_stream_aligned_split_k",
]
