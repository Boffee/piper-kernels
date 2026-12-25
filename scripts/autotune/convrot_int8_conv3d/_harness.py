"""Shared synthetic GPU workload builders for V2 ConvRot INT8 Conv3D autotuning."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial

import torch

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import BlockConfig, TileConfig
from piper_kernels.ops._conv3d.convrot.int8 import dispatch
from piper_kernels.ops._conv3d.convrot.int8.contracts import (
    Conv3dOperands,
    Conv3dPlanInputs,
    ConvolutionExecutionPlan,
    ConvolutionPlan,
    Int8Conv3dBackend,
    Padding,
    PreparationPlan,
)

from .._v2 import make_wave_calibrator
from ..engine import (
    ColdWeightRing,
    StageHarness,
    all_launched_spills,
    default_int8_parity,
    run_cold_weight_ring,
)

type TileShape = tuple[int, int]

CAUSAL_REFLECT_PADDING: Padding = (1, 1, 1, 1, 2, 0)
STRIDE_UNIT: tuple[int, int, int] = (1, 1, 1)
_PREP_SPILL_SPECS: tuple[tuple[int, int, bool], ...] = tuple(
    (channels, group_size, group_norm)
    for channels, group_size in ((64, 16), (64, 64), (256, 256), (4096, 256))
    for group_norm in (False, True)
)
_PREP_WORKLOAD_SPECS: tuple[tuple[int, int, int, int, bool], ...] = (
    (64, 5, 68, 120, False),
    (256, 5, 68, 120, False),
    (256, 5, 68, 120, True),
    (512, 5, 48, 84, False),
    (1024, 5, 32, 32, True),
    (4096, 1, 32, 32, True),
)
_CONV_CALIB_CHANNELS = 256
_CONV_CALIB_M_WAVES = 2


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
    group_size: int | None = None,
    dtype: torch.dtype = torch.float16,
    seed: int = 101,
) -> PreparationFixture:
    """Allocate deterministic NCTHW activation and optional GroupNorm tensors on ``dev``."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    activation = torch.randn(
        (1, channels, frames, height, width), generator=gen, device=dev, dtype=dtype
    )
    input_scale = torch.tensor(8.0 / 127.0, device=dev, dtype=torch.float32)
    resolved_group = group_size_for_channels(channels) if group_size is None else group_size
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
        group_size=resolved_group,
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


def build_preparation_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    seed_base: int = 100,
) -> StageHarness[str, BlockConfig]:
    """Build a shared GPU preparation harness for tuning one fixed :class:`BlockConfig`."""

    @cache
    def _spill_fixture(channels: int, group_size: int, group_norm: bool) -> PreparationFixture:
        return make_preparation_fixture(
            dev,
            channels=channels,
            frames=3,
            height=17,
            width=19,
            group_norm=group_norm,
            group_size=group_size,
            seed=seed_base + 500 + channels + group_size + int(group_norm),
        )

    def _run_fixture(fix: PreparationFixture, cfg: BlockConfig) -> torch.Tensor:
        plan = PreparationPlan(block_m=cfg.block_size, num_warps=cfg.num_warps)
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
            )
        return dispatch.prepare_input(
            fix.activation,
            fix.group_size,
            fix.input_scale,
            plan=plan,
        )

    def spills(_shape: str, cfg: BlockConfig) -> int:
        probes = [
            partial(_run_fixture, _spill_fixture(ch, gs, gn), cfg)
            for ch, gs, gn in _PREP_SPILL_SPECS
        ]
        return all_launched_spills(target, probes)

    def runners(_shape: str) -> list[Callable[[BlockConfig], torch.Tensor]]:
        return [
            partial(
                _run_fixture,
                make_preparation_fixture(
                    dev,
                    channels=channels,
                    frames=frames,
                    height=height,
                    width=width,
                    group_norm=group_norm,
                    seed=seed_base + channels + frames * height * width + int(group_norm) + idx,
                ),
            )
            for idx, (channels, frames, height, width, group_norm) in enumerate(
                _PREP_WORKLOAD_SPECS
            )
        ]

    return StageHarness(runners=runners, spills=spills, check=default_int8_parity)


def build_convolution_wave_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    backend: Int8Conv3dBackend,
    tile_shapes: Sequence[TileShape],
    spill_probe_specs: Callable[[TileConfig], Sequence[tuple[int, int, int, int, int]]],
    seed_base: int = 200,
) -> StageHarness[TileShape, TileConfig]:
    """Build an exact-wave cold-L2 GPU harness for tuning a Conv3D :class:`WaveSchedule`."""
    num_mps = max(1, device_multiprocessor_count(dev))
    max_bm = max(bm for bm, _ in tile_shapes)
    max_bn = max(bn for _, bn in tile_shapes)
    calib_height = max(2, num_mps)
    calib_width = _CONV_CALIB_M_WAVES * max_bm
    sat_fix = make_prepared_conv3d_fixture(
        dev,
        channels=_CONV_CALIB_CHANNELS,
        outputs=max_bn,
        frames=1,
        height=calib_height,
        width=calib_width,
        seed=seed_base + 1,
    )
    ring = ColdWeightRing(dev, dtype=torch.int8)
    sat_views = ring.views(sat_fix.operands.weight_qdata, max_slots=160)

    def resolve_plan(cfg: TileConfig, fix: PreparedConv3dFixture) -> ConvolutionExecutionPlan:
        return backend.select_execution_plan(
            target,
            Conv3dPlanInputs.from_shapes(
                (1, fix.channels, fix.frames, fix.height, fix.width),
                fix.outputs,
                STRIDE_UNIT,
                CAUSAL_REFLECT_PADDING,
                num_multiprocessors=num_mps,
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
            seed=seed_base + 500 + channels + outputs + frames * height * width,
        )

    def spills(_shape: TileShape, cfg: TileConfig) -> int:
        probes: list[Callable[[], torch.Tensor]] = []
        for ch, out, fr, h, w in spill_probe_specs(cfg):
            for with_res in (False, True):
                fix = _spill_fixture(ch, out, fr, h, w, with_res)
                probes.append(
                    partial(
                        dispatch.conv3d_prepared,
                        fix.input_qdata,
                        fix.operands,
                        execution_plan=resolve_plan(cfg, fix),
                    )
                )
        return all_launched_spills(target, probes)

    def _run_sat(cfg: TileConfig) -> torch.Tensor:
        plan = resolve_plan(cfg, sat_fix)
        return run_cold_weight_ring(
            sat_views,
            lambda w: dispatch.conv3d_prepared(
                sat_fix.input_qdata,
                replace(sat_fix.operands, weight_qdata=w),
                execution_plan=plan,
            ),
        )

    def _cal_probe(
        cfg: TileConfig, base_ctas: int, _split_k: int, _k: int | None
    ) -> tuple[Callable[[], object], int]:
        height = max(2, num_mps)
        width_tiles = max(1, (base_ctas + height - 1) // height)
        fix = make_prepared_conv3d_fixture(
            dev,
            channels=_CONV_CALIB_CHANNELS,
            outputs=cfg.block_n,
            frames=1,
            height=height,
            width=width_tiles * cfg.block_m,
            seed=seed_base + 700 + width_tiles + cfg.block_m + cfg.block_n,
        )
        views = ring.views(fix.operands.weight_qdata, max_slots=2048)
        plan = resolve_plan(cfg, fix)
        return (
            lambda _f=fix, _v=views, _p=plan: run_cold_weight_ring(
                _v,
                lambda w: dispatch.conv3d_prepared(
                    _f.input_qdata,
                    replace(_f.operands, weight_qdata=w),
                    execution_plan=_p,
                ),
            ),
            len(views),
        )

    return StageHarness(
        runners=lambda _shape: _run_sat,
        spills=spills,
        calibrate=make_wave_calibrator(num_mps=num_mps, make_probe=_cal_probe),
    )


__all__ = [
    "CAUSAL_REFLECT_PADDING",
    "STRIDE_UNIT",
    "PreparationFixture",
    "PreparedConv3dFixture",
    "TileShape",
    "build_convolution_wave_harness",
    "build_preparation_harness",
    "group_size_for_channels",
    "make_preparation_fixture",
    "make_prepared_conv3d_fixture",
]
