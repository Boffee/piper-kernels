"""Triton-free launch schedule dataclasses and target dispatch for ``hc_prepare``."""

from __future__ import annotations

from dataclasses import dataclass

from piper_kernels._triton.targets import AcceleratorTarget


@dataclass(frozen=True, slots=True)
class HcPrepareM1Schedule:
    """Launch schedule for the 2-kernel ``M=1`` fused ``hc_prepare`` path."""

    split_k: int
    down_block_n: int
    down_block_k: int
    down_num_warps: int
    down_num_stages: int
    up_block_h: int
    up_block_r: int
    up_num_warps: int
    up_num_stages: int


@dataclass(frozen=True, slots=True)
class HcPrepareTcSchedule:
    """Launch schedule for the 3-kernel small-batch Tensor-Core/WMMA ``hc_prepare`` path."""

    max_fused_rows: int
    split_k: int
    block_m: int
    down_block_n: int
    down_block_k: int
    down_num_warps: int
    down_num_stages: int
    reduce_block_n: int
    reduce_num_warps: int
    up_block_h: int
    up_block_r: int
    up_num_warps: int
    up_num_stages: int


def select_hc_prepare_m1_schedule(
    target: AcceleratorTarget,
    *,
    num_sms: int,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    n_down: int,
) -> HcPrepareM1Schedule:
    """Dispatch ``M=1`` ``hc_prepare`` schedule selection to the vendor policy."""
    if target.is_amd_hip:
        from ._amd import policy as amd_policy  # noqa: PLC0415

        return amd_policy.select_hc_prepare_m1_schedule(
            target,
            num_sms=num_sms,
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            rank=rank,
            n_down=n_down,
        )
    from ._nvidia import policy as nvidia_policy  # noqa: PLC0415

    return nvidia_policy.select_hc_prepare_m1_schedule(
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
    """Dispatch small-batch Tensor-Core/WMMA ``hc_prepare`` schedule selection."""
    if target.is_amd_hip:
        from ._amd import policy as amd_policy  # noqa: PLC0415

        return amd_policy.select_hc_prepare_tc_schedule(
            target,
            num_sms=num_sms,
            total_rows=total_rows,
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            rank=rank,
            n_down=n_down,
        )
    from ._nvidia import policy as nvidia_policy  # noqa: PLC0415

    return nvidia_policy.select_hc_prepare_tc_schedule(
        target,
        num_sms=num_sms,
        total_rows=total_rows,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        n_down=n_down,
    )


__all__ = [
    "HcPrepareM1Schedule",
    "HcPrepareTcSchedule",
    "select_hc_prepare_m1_schedule",
    "select_hc_prepare_tc_schedule",
]
