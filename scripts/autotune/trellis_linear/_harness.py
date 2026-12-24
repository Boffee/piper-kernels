"""Shared synthetic W8A8 GPU workload builders for V2 ConvRot Trellis linear autotuning."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import DispatchThreshold
from piper_kernels.ops._linear.convrot.trellis import dispatch as trellis_dispatch
from piper_kernels.ops._linear.convrot.trellis.contracts import (
    LinearPlanInputs,
    PreparedLaunchFn,
    TrellisLinearBackend,
    align16,
)
from piper_kernels.weights.trellis import TrellisLayout

from ..engine import (
    ColdWeightRing,
    StageHarness,
    resolve_prod_tuning,
    run_cold_weight_ring,
)


@dataclass(frozen=True, slots=True)
class PreparedLinearFixture:
    """Deterministic synthetic prepared W8A8 Trellis linear tensors on a target GPU."""

    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    bitstreams: torch.Tensor
    block_scales: torch.Tensor
    scale: torch.Tensor
    row_offsets: torch.Tensor
    output: torch.Tensor
    block_size: int


_DEFAULT_CODE_BITS = 4.0

# Decode-to-prefill crossover workloads (N, K, block_size) shared across vendors.
GEMV_MAX_ROWS_WORKLOADS: tuple[tuple[int, int, int], ...] = (
    (1024, 4096, 256),
    (4096, 4096, 256),
    (14336, 5376, 256),
    (4096, 4096, 128),
)

# Fused-GEMM-to-scratch crossover workloads (N, K, block_size) shared across vendors.
GEMM_MAX_ROWS_WORKLOADS: tuple[tuple[int, int, int], ...] = (
    (4096, 4096, 256),
    (4096, 2048, 256),
    (12288, 4096, 256),
    (14336, 5376, 256),
)


def make_prepared_fixture(
    dev: torch.device,
    *,
    rows: int,
    out_features: int,
    in_features: int,
    block_size: int,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 101,
) -> PreparedLinearFixture:
    """Allocate deterministic prepared INT8 activations and 4-bpw Trellis weights on ``dev``."""
    blocks_per_row = in_features // block_size
    bytes_per_block = TrellisLayout.from_code_bits(block_size, _DEFAULT_CODE_BITS).bytes_per_block
    gen = torch.Generator(device=dev).manual_seed(seed)

    input_qdata = torch.randint(
        -127, 128, (rows, in_features), generator=gen, device=dev, dtype=torch.int8
    )
    input_scale = torch.rand((rows,), generator=gen, device=dev, dtype=torch.float32) * 0.02 + 0.01
    block_scales = torch.randint(
        1, 64, (out_features, blocks_per_row), generator=gen, device=dev, dtype=torch.uint8
    )
    scale = (
        torch.rand((out_features, 1), generator=gen, device=dev, dtype=torch.float32) * 0.002
        + 0.0003
    ) / max(1.0, (in_features / 256.0) ** 0.5)
    row_offsets = torch.arange(out_features + 1, device=dev, dtype=torch.int32) * bytes_per_block
    total_bytes = out_features * blocks_per_row * bytes_per_block
    bitstreams = torch.randint(0, 256, (total_bytes,), generator=gen, device=dev, dtype=torch.uint8)
    output = torch.empty((rows, out_features), device=dev, dtype=dtype)
    return PreparedLinearFixture(
        input_qdata=input_qdata,
        input_scale=input_scale,
        bitstreams=bitstreams,
        block_scales=block_scales,
        scale=scale,
        row_offsets=row_offsets,
        output=output,
        block_size=block_size,
    )


def fixture_plan_inputs(
    target: AcceleratorTarget,
    fixture: PreparedLinearFixture,
    *,
    num_sms: int,
) -> LinearPlanInputs:
    """Build exact ``LinearPlanInputs`` matching ``fixture``'s GPU tensor alignment."""
    rows, in_features = fixture.input_qdata.shape
    out_features = fixture.block_scales.shape[0]
    stream_bytes = fixture.bitstreams.numel()
    return LinearPlanInputs(
        target=target,
        rows=rows,
        out_features=out_features,
        in_features=in_features,
        block_size=fixture.block_size,
        num_sms=num_sms,
        stream_bytes=stream_bytes,
        min_stream_bytes=stream_bytes,
        x_ptr_align=align16(fixture.input_qdata.data_ptr()),
        bs_ptr_align=align16(fixture.bitstreams.data_ptr()),
        bs_len_align=align16(stream_bytes),
    )


def make_cached_plan_runner[CfgT](
    make_be: Callable[[CfgT], TrellisLinearBackend],
    fix: PreparedLinearFixture,
    inp: LinearPlanInputs,
    *,
    label: str,
    expected_plan: str | None = None,
    bitstream_ring: tuple[torch.Tensor, ...] | None = None,
) -> Callable[[CfgT], torch.Tensor]:
    """Return a runner that caches ``plan_prepared`` outside timed ``do_bench`` loops."""

    @cache
    def _resolve_launch(cfg: CfgT) -> PreparedLaunchFn:
        plan = make_be(cfg).plan_prepared(inp)
        if plan is None:
            raise RuntimeError(f"{label} candidate {cfg} did not plan for {inp}")
        if expected_plan is not None and plan.name != expected_plan:
            raise RuntimeError(
                f"{label} candidate {cfg} expected plan {expected_plan!r}, got {plan.name!r} "
                f"for {inp}"
            )
        return plan.launch

    def _run(cfg: CfgT) -> torch.Tensor:
        launch = _resolve_launch(cfg)

        def _step(bs_buf: torch.Tensor) -> torch.Tensor:
            launch(
                fix.input_qdata,
                fix.input_scale,
                bs_buf,
                fix.block_scales,
                fix.scale,
                fix.row_offsets,
                None,
                fix.output,
            )
            return fix.output

        if bitstream_ring is None:
            return _step(fix.bitstreams)
        return run_cold_weight_ring(bitstream_ring, _step)

    return _run


def build_gemv_max_rows_harness[ArchT, BackendT: TrellisLinearBackend](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    resolve: Callable[[AcceleratorTarget], ArchT | None],
    make_backend: Callable[[ArchT], BackendT],
    label: str,
    workloads: Sequence[tuple[int, int, int]] = GEMV_MAX_ROWS_WORKLOADS,
    seed_base: int = 520,
) -> StageHarness[int, bool]:
    """Build cold-L2 CUDA-Graph crossover harness comparing GEMV (True) vs GEMM (False)."""
    prod = resolve_prod_tuning(resolve, target)
    num_sms = max(1, device_multiprocessor_count(dev))

    @cache
    def make_be(limit: int) -> BackendT:
        return make_backend(replace(prod, gemv_max_rows=DispatchThreshold(limit=limit)))  # type: ignore[type-var]

    ring = ColdWeightRing(dev, dtype=torch.uint8, seed=seed_base)

    def runners(rows: int) -> list[Callable[[bool], torch.Tensor]]:
        out: list[Callable[[bool], torch.Tensor]] = []
        for idx, (n, k, bs) in enumerate(workloads):
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=n,
                in_features=k,
                block_size=bs,
                seed=seed_base + rows * 16 + idx,
            )
            inp = fixture_plan_inputs(target, fix, num_sms=num_sms)
            out.append(
                make_cached_plan_runner(
                    lambda enabled, m=rows: make_be(m if enabled else 0),
                    fix,
                    inp,
                    label=label,
                    bitstream_ring=ring.views(fix.bitstreams, max_slots=48),
                )
            )
        return out

    return StageHarness(runners=runners)


def build_gemm_max_rows_harness[ArchT, BackendT: TrellisLinearBackend](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    resolve: Callable[[AcceleratorTarget], ArchT | None],
    make_backend: Callable[[ArchT], BackendT],
    workloads: Sequence[tuple[int, int, int]] = GEMM_MAX_ROWS_WORKLOADS,
    seed_base: int = 620,
) -> StageHarness[int, bool]:
    """Build crossover harness comparing fused GEMM (True) vs scratch-decode fallback (False)."""
    prod = resolve_prod_tuning(resolve, target)
    gemv_limit: int = prod.gemv_max_rows.limit  # type: ignore[attr-defined]

    @cache
    def make_be(rows: int, use_fused: bool) -> BackendT:
        limit = rows if use_fused else gemv_limit
        return make_backend(replace(prod, gemm_max_rows=DispatchThreshold(limit=limit)))  # type: ignore[type-var]

    def runners(rows: int) -> list[Callable[[bool], torch.Tensor]]:
        out: list[Callable[[bool], torch.Tensor]] = []
        for idx, (n, k, bs) in enumerate(workloads):
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=n,
                in_features=k,
                block_size=bs,
                seed=seed_base + rows + idx,
            )

            def _run(
                use_fused: bool,
                f: PreparedLinearFixture = fix,
                m: int = rows,
            ) -> torch.Tensor:
                return trellis_dispatch.linear_prepared(
                    f.input_qdata,
                    f.input_scale,
                    f.bitstreams,
                    f.block_scales,
                    f.scale,
                    f.row_offsets,
                    None,
                    f.block_size,
                    f.output.dtype,
                    target=target,
                    backend=make_be(m, use_fused),
                )

            out.append(_run)
        return out

    return StageHarness(runners=runners)


__all__ = [
    "GEMM_MAX_ROWS_WORKLOADS",
    "GEMV_MAX_ROWS_WORKLOADS",
    "PreparedLinearFixture",
    "build_gemm_max_rows_harness",
    "build_gemv_max_rows_harness",
    "fixture_plan_inputs",
    "make_cached_plan_runner",
    "make_prepared_fixture",
]
