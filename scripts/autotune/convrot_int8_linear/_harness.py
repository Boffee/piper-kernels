"""Shared synthetic W8A8 GPU workload builders for ConvRot INT8 linear autotuning."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import TileConfig
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_dispatch
from piper_kernels.ops._linear.convrot.int8.contracts import (
    GemmOperands,
    Int8LinearBackend,
    LinearExecutionPlan,
)

from .._v2 import make_wave_calibrator
from ..engine import ColdWeightRing, StageHarness, all_launched_spills, run_cold_weight_ring

_GEMM_CALIB_M_WAVES = 4
_GEMM_CALIB_K = 2048


@dataclass(frozen=True, slots=True)
class PreparedLinearFixture:
    """Deterministic synthetic prepared W8A8 ConvRot INT8 tensors on a target GPU."""

    operands: GemmOperands
    bias_operands: GemmOperands
    dtype: torch.dtype


def make_prepared_fixture(
    dev: torch.device,
    *,
    rows: int,
    out_features: int,
    in_features: int,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 101,
) -> PreparedLinearFixture:
    """Allocate deterministic prepared INT8 activations, weights, scales, and bias on ``dev``."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    input_qdata = torch.randint(
        -127, 128, (rows, in_features), generator=gen, device=dev, dtype=torch.int8
    )
    input_scale = torch.rand((rows,), generator=gen, device=dev, dtype=torch.float32) * 0.02 + 0.01
    weight_qdata = torch.randint(
        -127, 128, (out_features, in_features), generator=gen, device=dev, dtype=torch.int8
    )
    weight_scale = (
        torch.rand((out_features, 1), generator=gen, device=dev, dtype=torch.float32) * 0.02 + 0.005
    ) / max(1.0, (in_features / 256.0) ** 0.5)
    bias = torch.randn((out_features,), generator=gen, device=dev, dtype=dtype) * 0.1
    output = torch.empty((rows, out_features), device=dev, dtype=dtype)
    operands = GemmOperands(
        input_qdata=input_qdata,
        input_scale=input_scale,
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        bias=None,
        output=output,
        second_weight=weight_qdata,
        second_scale=weight_scale,
        second_bias=None,
        paired=False,
    )
    bias_operands = GemmOperands(
        input_qdata=input_qdata,
        input_scale=input_scale,
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        bias=bias,
        output=output,
        second_weight=weight_qdata,
        second_scale=weight_scale,
        second_bias=None,
        paired=False,
    )
    return PreparedLinearFixture(operands=operands, bias_operands=bias_operands, dtype=dtype)


def build_gemm_spill_probe(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_backend_for_cfg: Callable[[TileConfig], Int8LinearBackend],
    spill_probe_shapes: Callable[[TileConfig], tuple[Sequence[tuple[int, int, int]], bool]],
    num_sms: int | None = None,
    spill_seed_base: int = 700,
) -> Callable[[object, TileConfig], int]:
    """Build a shared zero-spill probe (including Split-K) for ConvRot INT8 GEMM tiles."""
    # Match runtime backend Split-K sizing (device_multiprocessor_count) when on a real GPU.
    splitk_sms = device_multiprocessor_count(dev) or num_sms

    @cache
    def resolve_plan(
        cfg: TileConfig,
        in_features: int,
        rows: int | None = None,
        out_features: int | None = None,
    ) -> LinearExecutionPlan:
        return make_backend_for_cfg(cfg).select_execution_plan(
            target,
            in_features=in_features,
            rows=rows,
            out_features=out_features,
            num_sms=splitk_sms,
        )

    @cache
    def _spill_fixture(m: int, n: int, k: int) -> PreparedLinearFixture:
        return make_prepared_fixture(
            dev, rows=m, out_features=n, in_features=k, seed=spill_seed_base + m + n + k
        )

    def _launch_probes(
        be: Int8LinearBackend,
        cfg: TileConfig,
        mnks: Sequence[tuple[int, int, int]],
    ) -> list[Callable[[], object]]:
        probes: list[Callable[[], object]] = []
        for m, n, k in mnks:
            fix = _spill_fixture(m, n, k)
            plan = resolve_plan(cfg, k, rows=m, out_features=n)
            for ops in (fix.operands, fix.bias_operands):
                probes.append(
                    lambda f=fix, o=ops, p=plan, b=be: b.launch_prepared_linear(
                        o, logical_dtype=f.dtype, execution_plan=p, target=target
                    )
                )
        return probes

    def spills(_shape: object, cfg: TileConfig) -> int:
        be = make_backend_for_cfg(cfg)
        mnks, check_splitk = spill_probe_shapes(cfg)
        probes = _launch_probes(be, cfg, mnks)
        if check_splitk and resolve_plan(cfg, 16384, rows=1, out_features=512).gemm_split_k > 1:
            probes.extend(_launch_probes(be, cfg, ((1, 512, 16384),)))
        return all_launched_spills(target, probes)

    return spills


def build_wave_gemm_harness[ShapeT: (tuple[int, int], tuple[str, int, int])](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    tile_shapes: Sequence[ShapeT],
    make_backend_for_cfg: Callable[[TileConfig], Int8LinearBackend],
    spill_probe_shapes: Callable[[TileConfig], tuple[Sequence[tuple[int, int, int]], bool]],
    num_sms: int | None = None,
    spill_seed_base: int = 700,
) -> StageHarness[ShapeT, TileConfig]:
    """Build an exact-wave cold-weight calibration harness for ``WaveSchedule`` GEMM tuning."""
    resolved_sms = max(1, device_multiprocessor_count(dev) if num_sms is None else num_sms)
    max_block_m = max(int(s[-2]) for s in tile_shapes)
    max_block_n = max(int(s[-1]) for s in tile_shapes)
    m_sat = _GEMM_CALIB_M_WAVES * max_block_m
    n_sat = max_block_n * resolved_sms

    spills: Callable[[ShapeT, TileConfig], int] = build_gemm_spill_probe(
        dev,
        target,
        make_backend_for_cfg=make_backend_for_cfg,
        spill_probe_shapes=spill_probe_shapes,
        num_sms=resolved_sms,
        spill_seed_base=spill_seed_base,
    )

    ring = ColdWeightRing(dev, dtype=torch.int8)
    sat_fix = make_prepared_fixture(dev, rows=m_sat, out_features=n_sat, in_features=_GEMM_CALIB_K)
    sat_views = ring.views(sat_fix.operands.weight_qdata)
    # Keep per-slot weights <= 1/4 of the eviction slab so ColdWeightRing retains >=4 cold slots
    # on both AMD (64 MiB MALL) and high-SM NVIDIA GPUs (e.g. 96 MiB L2 on sm120).
    max_cold_weight_bytes = max(1, ring.ring_bytes // 4)

    @cache
    def _shape_fixture(bm: int, bn: int) -> tuple[PreparedLinearFixture, tuple[torch.Tensor, ...]]:
        if bm >= max_block_m:
            return sat_fix, sat_views
        # Small/mid-M tiles (block_m < max_block_m) operate in the 1x cold-DRAM regime
        # (rows <= block_m) before promoting to larger block_m; screen them in that exact
        # regime so tournament winners stay aligned with cold-DRAM wave calibration.
        wave_bytes = resolved_sms * bn * _GEMM_CALIB_K
        waves = max(1, min(_GEMM_CALIB_M_WAVES, max_cold_weight_bytes // max(1, wave_bytes)))
        fix = make_prepared_fixture(
            dev,
            rows=bm,
            out_features=waves * resolved_sms * bn,
            in_features=_GEMM_CALIB_K,
            seed=spill_seed_base + 200 + bm + bn,
        )
        return fix, ring.views(fix.operands.weight_qdata)

    def runners(shape: ShapeT) -> list[Callable[[TileConfig], torch.Tensor]]:
        fix, views = _shape_fixture(int(shape[-2]), int(shape[-1]))

        def _run(cfg: TileConfig) -> torch.Tensor:
            be = make_backend_for_cfg(cfg)
            plan = be.select_execution_plan(target, in_features=_GEMM_CALIB_K)

            def _step(w: torch.Tensor) -> torch.Tensor:
                ops = replace(fix.operands, weight_qdata=w, second_weight=w)
                be.launch_prepared_linear(
                    ops, logical_dtype=fix.dtype, execution_plan=plan, target=target
                )
                return ops.output

            return run_cold_weight_ring(views, _step)

        return [_run]

    def _cal_probe(
        cfg: TileConfig, base_ctas: int, _split_k: int, _k: int | None
    ) -> tuple[Callable[[], object], int]:
        # Scale waves along N with fixed rows=block_m so w=1 and w_lo..w_hi share the exact
        # same 1x cold-DRAM weight-reuse regime (no L2/MALL weight reuse across M tiles).
        fix = make_prepared_fixture(
            dev,
            rows=cfg.block_m,
            out_features=base_ctas * cfg.block_n,
            in_features=_GEMM_CALIB_K,
            seed=spill_seed_base + 400 + base_ctas + cfg.block_m + cfg.block_n,
        )
        views = ring.views(fix.operands.weight_qdata, max_slots=2048)
        be = make_backend_for_cfg(cfg)
        plan = be.select_execution_plan(target, in_features=_GEMM_CALIB_K)

        def _run() -> torch.Tensor:
            def _step(w: torch.Tensor) -> torch.Tensor:
                ops = replace(fix.operands, weight_qdata=w, second_weight=w)
                be.launch_prepared_linear(
                    ops, logical_dtype=fix.dtype, execution_plan=plan, target=target
                )
                return ops.output

            return run_cold_weight_ring(views, _step)

        return _run, len(views)

    return StageHarness(
        runners=runners,
        spills=spills,
        calibrate=make_wave_calibrator(num_mps=resolved_sms, make_probe=_cal_probe),
    )


_MULTI_GEMM_WORKLOADS: tuple[tuple[int, tuple[int, ...], int], ...] = (
    (4, (4096, 1024, 1024), 4096),
    (8, (4096, 1024, 1024), 4096),
    (16, (4096, 1024, 1024), 4096),
    (4, (14336, 14336), 4096),
    (16, (14336, 14336), 4096),
)


def build_multi_gemm_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_backend_for_cfg: Callable[[TileConfig], Int8LinearBackend],
    seed_base: int = 800,
) -> StageHarness[str, TileConfig]:
    """Build a shared GPU harness for 2..4-projection INT8 small-batch multi-GEMM tuning."""

    @cache
    def linear_be(cfg: TileConfig) -> int8_dispatch.LinearBackend:
        return int8_dispatch.LinearBackend(make_backend_for_cfg(cfg))

    def _make_multi_inputs(
        rows: int, out_dims: tuple[int, ...], k: int, seed: int
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor | None],
        list[torch.Tensor | None],
    ]:
        gen = torch.Generator(device=dev).manual_seed(seed)
        q = torch.randint(-127, 128, (rows, k), generator=gen, device=dev, dtype=torch.int8)
        s = torch.rand((rows,), generator=gen, device=dev, dtype=torch.float32) * 0.02 + 0.01
        ws = [
            torch.randint(-127, 128, (n, k), generator=gen, device=dev, dtype=torch.int8)
            for n in out_dims
        ]
        w_scales = [
            (torch.rand((n, 1), generator=gen, device=dev, dtype=torch.float32) * 0.02 + 0.005)
            / max(1.0, (k / 256.0) ** 0.5)
            for n in out_dims
        ]
        biases: list[torch.Tensor | None] = [
            torch.randn((n,), generator=gen, device=dev, dtype=torch.bfloat16) * 0.1
            for n in out_dims
        ]
        no_biases: list[torch.Tensor | None] = [None] * len(out_dims)
        return q, s, ws, w_scales, no_biases, biases

    spill_cases = [
        _make_multi_inputs(rows, dims, 1024, seed_base + idx)
        for idx, (rows, dims) in enumerate(
            ((4, (512, 512)), (16, (512, 256, 256, 512)), (16, (513, 257)))
        )
    ]

    def spills(_shape: str, cfg: TileConfig) -> int:
        be = linear_be(cfg)
        probes: list[Callable[[], object]] = []
        for q, s, ws, w_scales, no_biases, biases in spill_cases:
            for active_biases in (no_biases, biases):
                probes.append(
                    lambda q_in=q, s_in=s, w_in=ws, ws_in=w_scales, b_in=active_biases: (
                        be.linear_prepared_multi(
                            q_in, s_in, w_in, ws_in, b_in, torch.bfloat16, target=target
                        )
                    )
                )
        return all_launched_spills(target, probes)

    def runners(_shape: str) -> list[Callable[[TileConfig], torch.Tensor]]:
        out: list[Callable[[TileConfig], torch.Tensor]] = []
        for idx, (rows, dims, k) in enumerate(_MULTI_GEMM_WORKLOADS):
            q, s, ws, w_scales, no_biases, _ = _make_multi_inputs(
                rows, dims, k, seed_base + 50 + idx
            )

            def _run(
                cfg: TileConfig,
                q_in: torch.Tensor = q,
                s_in: torch.Tensor = s,
                w_in: list[torch.Tensor] = ws,
                ws_in: list[torch.Tensor] = w_scales,
                b_in: list[torch.Tensor | None] = no_biases,
            ) -> torch.Tensor:
                outs = linear_be(cfg).linear_prepared_multi(
                    q_in, s_in, w_in, ws_in, b_in, torch.bfloat16, target=target
                )
                return outs[0]

            out.append(_run)
        return out

    return StageHarness(runners=runners, spills=spills)


__all__ = [
    "PreparedLinearFixture",
    "build_gemm_spill_probe",
    "build_multi_gemm_harness",
    "build_wave_gemm_harness",
    "make_prepared_fixture",
]
