"""Shared synthetic W8A8 GPU workload builders for ConvRot Trellis linear autotuning."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear.convrot.trellis import dispatch as trellis_dispatch
from piper_kernels.ops._linear.convrot.trellis.contracts import (
    LinearPlanInputs,
    PreparedLaunchFn,
    TrellisLinearBackend,
    align16,
)
from piper_kernels.weights.trellis import TrellisLayout

from ..engine import (
    SpaceEntry,
    StageDefinition,
    StageHarness,
    VendorPlugin,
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


def make_prepared_fixture(
    dev: torch.device,
    *,
    rows: int,
    out_features: int,
    in_features: int,
    block_size: int,
    code_bits: float = 4.0,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 101,
) -> PreparedLinearFixture:
    """Allocate deterministic prepared INT8 activations and 4-bpw Trellis weights on ``dev``."""
    blocks_per_row = in_features // block_size
    bytes_per_block = TrellisLayout.from_code_bits(block_size, code_bits).bytes_per_block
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
        bscale_ptr_align=align16(fixture.block_scales.data_ptr()),
    )


def make_cached_plan_runner[CfgT](
    make_be: Callable[[CfgT], TrellisLinearBackend],
    fix: PreparedLinearFixture,
    inp: LinearPlanInputs,
    *,
    label: str,
    bitstream_ring: tuple[torch.Tensor, ...] | None = None,
) -> Callable[[CfgT], torch.Tensor]:
    """Return a runner that caches ``plan_prepared`` outside timed ``do_bench`` loops.

    When ``bitstream_ring`` is provided, parity/capture calls execute only slot 0 while
    timed CUDA-Graph benchmarks iterate over the full cold-weight ring with one hot
    shared activation tensor.
    """

    @cache
    def _resolve_launch(cfg: CfgT) -> PreparedLaunchFn:
        plan = make_be(cfg).plan_prepared(inp)
        if plan.kernel is None:
            raise RuntimeError(f"{label} candidate {cfg} did not plan for {inp}")
        return plan.kernel.launch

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


def register_scratch_stage[ArchT, BackendT: TrellisLinearBackend, CfgT: Hashable](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    description: str,
    space: tuple[SpaceEntry[CfgT], ...],
    workloads: Sequence[tuple[int, int, int, int]],
    seed_base: int,
) -> StageDefinition[str, CfgT]:
    """Register a vendor ``trellis_linear.scratch`` stage backed by ``vendor.field_backend``."""

    def _prepare(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, CfgT]:
        make_be = vendor.field_backend(target, "scratch")

        def runners(_shape: str) -> list[Callable[[CfgT], torch.Tensor]]:
            out: list[Callable[[CfgT], torch.Tensor]] = []
            for idx, (rows, n, k, bs) in enumerate(workloads):
                fix = make_prepared_fixture(
                    dev,
                    rows=rows,
                    out_features=n,
                    in_features=k,
                    block_size=bs,
                    seed=seed_base + idx,
                )

                def _run(cfg: CfgT, f: PreparedLinearFixture = fix) -> torch.Tensor:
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
                        backend=make_be(cfg),
                    )

                out.append(_run)
            return out

        return StageHarness(runners=runners)

    return vendor.register_field_stage(
        stage_id="trellis_linear.scratch",
        description=description,
        patch_field="scratch",
        space=space,
        spill_key=None,
        prepare=_prepare,
    )


__all__ = [
    "PreparedLinearFixture",
    "fixture_plan_inputs",
    "make_cached_plan_runner",
    "make_prepared_fixture",
    "register_scratch_stage",
]
