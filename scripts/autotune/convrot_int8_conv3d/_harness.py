"""Shared synthetic GPU workload builders for ConvRot INT8 Conv3D autotuning."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Protocol

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._conv3d.convrot.int8 import dispatch, kernels
from piper_kernels.ops._conv3d.convrot.int8.contracts import (
    Conv3dOperands,
    Conv3dPlanInputs,
    ConvolutionExecutionPlan,
    ConvolutionPlan,
    Int8Conv3dBackend,
    Padding,
    PreparationPlan,
)

from ..engine import StageHarness, default_int8_parity, triton_spills

CAUSAL_REFLECT_PADDING: Padding = (1, 1, 1, 1, 2, 0)
STRIDE_UNIT: tuple[int, int, int] = (1, 1, 1)

_SPATIAL_DIMS_BY_ROWS: dict[int, tuple[int, int, int]] = {
    96: (1, 8, 12),
    1024: (1, 32, 32),
    1280: (1, 32, 40),
    2048: (2, 32, 32),
    4096: (1, 64, 64),
    5040: (1, 60, 84),
    5120: (5, 32, 32),
    20160: (5, 48, 84),
    40800: (5, 68, 120),
    80640: (5, 96, 168),
    293760: (9, 136, 240),
}


def spatial_dims_for_rows(rows: int) -> tuple[int, int, int]:
    """Return ``(frames, height, width)`` with ``frames * height * width == rows``."""
    if rows in _SPATIAL_DIMS_BY_ROWS:
        return _SPATIAL_DIMS_BY_ROWS[rows]
    raise ValueError(f"Unsupported Conv3D autotune row count {rows}")


def group_size_for_channels(channels: int) -> int:
    """Return the largest supported ConvRot group size dividing ``channels``."""
    return next(group for group in (256, 64, 16) if channels % group == 0)


@dataclass(frozen=True, slots=True)
class PreparationFixture:
    """Deterministic synthetic activation tensors for Conv3D input preparation autotuning."""

    activation: torch.Tensor
    input_scale: torch.Tensor
    group_size: int
    norm_weight: torch.Tensor | None
    norm_bias: torch.Tensor | None
    norm_groups: int
    norm_epsilon: float


@dataclass(frozen=True, slots=True)
class PreparedConv3dFixture:
    """Deterministic synthetic prepared INT8 tensors for Conv3D convolution autotuning."""

    input_qdata: torch.Tensor
    operands: Conv3dOperands
    channels: int
    outputs: int
    frames: int
    height: int
    width: int


def make_preparation_fixture(
    dev: torch.device,
    *,
    channels: int,
    frames: int,
    height: int,
    width: int,
    group_norm: bool,
    dtype: torch.dtype = torch.float16,
    seed: int = 101,
) -> PreparationFixture:
    """Allocate deterministic NCTHW activation and optional GroupNorm tensors on ``dev``."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    activation = torch.randn(
        (1, channels, frames, height, width), generator=gen, device=dev, dtype=dtype
    )
    input_scale = torch.tensor(8.0 / 127.0, device=dev, dtype=torch.float32)
    group_size = group_size_for_channels(channels)
    norm_groups = min(32, channels)
    if group_norm:
        norm_weight = 1.0 + 0.1 * torch.randn(
            (channels,), generator=gen, device=dev, dtype=torch.float32
        )
        norm_bias = 0.1 * torch.randn((channels,), generator=gen, device=dev, dtype=torch.float32)
    else:
        norm_weight = None
        norm_bias = None
    return PreparationFixture(
        activation=activation,
        input_scale=input_scale,
        group_size=group_size,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=norm_groups,
        norm_epsilon=1e-6,
    )


def make_prepared_conv3d_fixture(
    dev: torch.device,
    *,
    channels: int,
    outputs: int,
    frames: int,
    height: int,
    width: int,
    with_bias_and_residual: bool = False,
    seed: int = 201,
) -> PreparedConv3dFixture:
    """Allocate deterministic prepared INT8 Conv3D tensors on ``dev``."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    input_qdata = torch.randint(
        -127, 128, (1, frames, height, width, channels), generator=gen, device=dev, dtype=torch.int8
    )
    weight_qdata = torch.randint(
        -127, 128, (outputs, 3, 3, 3, channels), generator=gen, device=dev, dtype=torch.int8
    )
    scale_norm = max(1.0, (27.0 * channels / 256.0) ** 0.5)
    weight_scale = (
        torch.rand((outputs, 1), generator=gen, device=dev, dtype=torch.float32) * 0.02 + 0.005
    ) / scale_norm
    input_scale = torch.tensor(8.0 / 127.0, device=dev, dtype=torch.float32)
    bias: torch.Tensor | None = None
    residual: torch.Tensor | None = None
    if with_bias_and_residual:
        bias = torch.randn((outputs,), generator=gen, device=dev, dtype=torch.float16) * 0.05
        residual = (
            torch.randn(
                (1, outputs, frames, height, width),
                generator=gen,
                device=dev,
                dtype=torch.float16,
            )
            * 0.1
        )
    operands = Conv3dOperands(
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        bias=bias,
        input_scale=input_scale,
        stride=STRIDE_UNIT,
        padding=CAUSAL_REFLECT_PADDING,
        spatial_reflection=True,
        residual=residual,
    )
    return PreparedConv3dFixture(
        input_qdata=input_qdata,
        operands=operands,
        channels=channels,
        outputs=outputs,
        frames=frames,
        height=height,
        width=width,
    )


class ConvolutionConfigLike(Protocol):
    """Structural contract for vendor Conv3D convolution leaf configs."""

    @property
    def block_m(self) -> int: ...

    @property
    def block_n(self) -> int: ...

    @property
    def block_k(self) -> int: ...

    @property
    def num_warps(self) -> int: ...

    @property
    def num_stages(self) -> int: ...


def build_preparation_harness[ShapeT, CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    to_plan: Callable[[CfgT], PreparationPlan],
    spill_specs: Callable[[ShapeT], Sequence[tuple[int, bool]]],
    workload_specs: Callable[[ShapeT], Sequence[tuple[int, int, bool]]],
    seed_base: int = 100,
) -> StageHarness[ShapeT, CfgT]:
    """Build a shared GPU preparation harness parameterized by vendor spill/workload specs."""

    @cache
    def _spill_fixture(channels: int, group_norm: bool) -> PreparationFixture:
        # Use odd non-power-of-two spatial dims so constexpr division is not folded to bit shifts.
        return make_preparation_fixture(
            dev,
            channels=channels,
            frames=3,
            height=17,
            width=19,
            group_norm=group_norm,
            seed=seed_base + 500 + channels + int(group_norm),
        )

    def _run_fixture(fix: PreparationFixture, cfg: CfgT) -> torch.Tensor:
        plan = to_plan(cfg)
        if fix.norm_weight is not None and fix.norm_bias is not None:
            return dispatch.prepare_group_norm_silu_input(
                fix.activation,
                fix.norm_weight,
                fix.norm_bias,
                fix.norm_groups,
                fix.norm_epsilon,
                fix.group_size,
                fix.input_scale,
                plan=plan,
                accelerator_backend=target.backend,
            )
        return dispatch.prepare_input(
            fix.activation,
            fix.group_size,
            fix.input_scale,
            plan=plan,
            accelerator_backend=target.backend,
        )

    def spills(shape: ShapeT, cfg: CfgT) -> int:
        fixtures = [_spill_fixture(ch, gn) for ch, gn in spill_specs(shape)]
        probes = [lambda f=fix, c=cfg: _run_fixture(f, c) for fix in fixtures]
        return triton_spills(
            kernels.prepare_channelwise_kernel,
            probes,
            include_amd_sgpr=target.is_amd_hip,
        )

    def runners(shape: ShapeT) -> list[Callable[[CfgT], torch.Tensor]]:
        out: list[Callable[[CfgT], torch.Tensor]] = []
        for idx, (channels, rows, group_norm) in enumerate(workload_specs(shape)):
            frames, height, width = spatial_dims_for_rows(rows)
            fix = make_preparation_fixture(
                dev,
                channels=channels,
                frames=frames,
                height=height,
                width=width,
                group_norm=group_norm,
                seed=seed_base + channels + rows + int(group_norm) + idx,
            )

            def _make_runner(f: PreparationFixture = fix) -> Callable[[CfgT], torch.Tensor]:
                return lambda cfg: _run_fixture(f, cfg)

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners, spills=spills, check=default_int8_parity)


def build_convolution_harness[CfgT: ConvolutionConfigLike](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_backend_for_cfg: Callable[[CfgT], Int8Conv3dBackend],
    spill_probe_specs: Callable[[CfgT], Sequence[tuple[int, int, int, int, int]]],
    workloads_for_tier: Callable[[int | None], Sequence[tuple[int, int]]],
    epilogue_on_second_workload: bool = False,
    seed_base: int = 200,
) -> StageHarness[tuple[int, int | None], CfgT]:
    """Build a shared GPU convolution harness parameterized by vendor backend and probes."""

    def resolve_plan(cfg: CfgT, fix: PreparedConv3dFixture) -> ConvolutionExecutionPlan:
        rows = fix.frames * fix.height * fix.width
        return make_backend_for_cfg(cfg).select_execution_plan(
            target,
            Conv3dPlanInputs(
                channels=fix.channels,
                outputs=fix.outputs,
                input_rows=rows,
                output_rows=rows,
                output_height=fix.height,
                weight_aligned=fix.operands.weight_qdata.data_ptr() % 16 == 0,
                group_norm=False,
            ),
            convolution_plan=ConvolutionPlan(
                block_m=cfg.block_m,
                block_n=cfg.block_n,
                block_k=cfg.block_k,
                num_warps=cfg.num_warps,
                num_stages=cfg.num_stages,
            ),
        )

    @cache
    def _spill_fixture(
        channels: int,
        outputs: int,
        frames: int,
        height: int,
        width: int,
        with_bias_and_residual: bool,
    ) -> PreparedConv3dFixture:
        return make_prepared_conv3d_fixture(
            dev,
            channels=channels,
            outputs=outputs,
            frames=frames,
            height=height,
            width=width,
            with_bias_and_residual=with_bias_and_residual,
            seed=seed_base + 500 + channels + outputs + height + int(with_bias_and_residual),
        )

    def _run_fixture(fix: PreparedConv3dFixture, cfg: CfgT) -> torch.Tensor:
        return dispatch.conv3d_prepared(
            fix.input_qdata,
            fix.operands,
            execution_plan=resolve_plan(cfg, fix),
        )

    def spills(_shape: tuple[int, int | None], cfg: CfgT) -> int:
        probes: list[Callable[[], object]] = []
        for channels, outputs, frames, height, width in spill_probe_specs(cfg):
            for with_epilogue in (False, True):
                fix = _spill_fixture(channels, outputs, frames, height, width, with_epilogue)
                probes.append(lambda f=fix, c=cfg: _run_fixture(f, c))
        return triton_spills(
            kernels.conv3d_kernel,
            probes,
            include_amd_sgpr=target.is_amd_hip,
        )

    def runners(shape: tuple[int, int | None]) -> list[Callable[[CfgT], torch.Tensor]]:
        rows, out_tier = shape
        frames, height, width = spatial_dims_for_rows(rows)
        out: list[Callable[[CfgT], torch.Tensor]] = []
        for idx, (outputs, channels) in enumerate(workloads_for_tier(out_tier)):
            fix = make_prepared_conv3d_fixture(
                dev,
                channels=channels,
                outputs=outputs,
                frames=frames,
                height=height,
                width=width,
                with_bias_and_residual=(epilogue_on_second_workload and idx == 1),
                seed=seed_base + rows + outputs + channels + idx,
            )

            def _make_runner(f: PreparedConv3dFixture = fix) -> Callable[[CfgT], torch.Tensor]:
                return lambda cfg: _run_fixture(f, cfg)

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners, spills=spills)


__all__ = [
    "CAUSAL_REFLECT_PADDING",
    "STRIDE_UNIT",
    "ConvolutionConfigLike",
    "PreparationFixture",
    "PreparedConv3dFixture",
    "build_convolution_harness",
    "build_preparation_harness",
    "group_size_for_channels",
    "make_preparation_fixture",
    "make_prepared_conv3d_fixture",
    "spatial_dims_for_rows",
]
