"""Shared V2 GPU workload builders, wave calibrators, and stage factories for MoE FFN."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache
from types import ModuleType
from typing import Any

import torch

from piper_kernels._input_activations import InputActivation, validate_activation_args
from piper_kernels._triton._amd.accumulator_seed import (
    GFX1201_INT8_ACCUMULATOR_SEED,
    GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION,
    gfx1201_int8_accumulator_seed,
)
from piper_kernels._triton.targets import (
    AcceleratorTarget,
    device_multiprocessor_count,
)
from piper_kernels._tuning import (
    BlockConfig,
    DispatchThreshold,
    TileConfig,
    WarpTileConfig,
)
from piper_kernels.ops._moe import _launch as moe_launch
from piper_kernels.ops._moe import dispatch as moe_dispatch
from piper_kernels.ops._moe.contracts import (
    Int8PrefillPlan,
    MoEBackend,
    MoEOperands,
    MoEWeightOperands,
    PrefillBucketOperands,
    TrellisGluonLaunchFn,
    TrellisGluonOperands,
    TrellisProjOperands,
)
from piper_kernels.ops._moe.kernels import moe_int8_down_fused_kernel, moe_int8_gemv_kernel
from piper_kernels.weights.trellis import TrellisLayout

from .._v2 import (
    make_wave_calibrator,
    prepare_fixed_field,
    prepare_trait_field,
    register_fixed_stage,
    register_threshold_stage,
    register_wave_schedule_stage,
)
from ..engine import (
    ColdWeightRing,
    StageDefinition,
    StageHarness,
    all_launched_spills,
    build_shaped_workload_harness,
    build_workload_stage_harness,
    is_benchmarking,
    resolve_prod_tuning,
    run_cold_weight_ring,
)

# lcm(1, 2, 3, 4) eliminates tail-wave quantization bias against 3-CTA/SM kernels.
_WAVE_CALIB_WAVES = 12
_WAVE_CALIB_K = 2048
_GLUON_CALIB_BLOCK_SIZE = 256
_GLUON_SPILL_BLOCK_SIZES = (256, 128, 64)
_SPILL_BM_SLOTS = (64, 2)
_INT8_GEMM_SHAPES: tuple[tuple[int, int], ...] = (
    (16, 64),
    (32, 64),
    (64, 64),
    (64, 128),
    (128, 128),
)


@dataclass(frozen=True, slots=True)
class MoEWorkloadSpec:
    """Synthetic routed MoE FFN workload geometry for benchmarking and spill probes."""

    rows: int
    num_slots: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    weight_kind: str = "convrot_trellis"
    block_size: int = 256
    group_size: int = 256
    active_slots_hint: int = 0
    activation_fn: InputActivation = "swiglu"
    dtype: torch.dtype = torch.bfloat16
    zipf_alpha: float = 0.0
    has_row_offsets: bool = False
    has_slot_map: bool = False
    accumulate: bool = False


@dataclass(frozen=True, slots=True)
class Int8GroupedOperands:
    """Pre-allocated single-projection exact-tile operands for ``moe.int8_gemm`` calibration."""

    x_q: torch.Tensor
    w_q: torch.Tensor
    buckets: PrefillBucketOperands
    x_scale: torch.Tensor
    w_scale: torch.Tensor
    output: torch.Tensor
    out_features: int
    in_features: int


@dataclass(frozen=True, slots=True)
class _WeightedReduceSpec:
    rows: int
    hidden_size: int
    top_k: int
    accumulate: bool = False
    use_compact_map: bool = True
    split_k: int = 1
    has_slot_map: bool = False


@dataclass(frozen=True, slots=True)
class _WeightedReduceFixture:
    spec: _WeightedReduceSpec
    down_partial: torch.Tensor
    input_scale: torch.Tensor | None
    weight_scale: torch.Tensor | None
    routing_ids: torch.Tensor
    expert_to_slot: torch.Tensor | None
    topk_weights_flat: torch.Tensor
    output: torch.Tensor
    num_slots: int


_INT8_GEMV_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(1, 16, 4096, 1536, 8, "convrot_int8"),
    MoEWorkloadSpec(8, 8, 2048, 1024, 2, "convrot_int8", zipf_alpha=0.7),
    MoEWorkloadSpec(16, 32, 4096, 1536, 4, "convrot_int8", zipf_alpha=0.7),
    MoEWorkloadSpec(8, 64, 2048, 768, 8, "convrot_int8", zipf_alpha=0.7),
)

_INT8_GEMV_SPILLS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(4, 8, 2048, 1024, 4, "convrot_int8"),
    MoEWorkloadSpec(1, 8, 2048, 1024, 2, "convrot_int8", has_slot_map=True),
    MoEWorkloadSpec(1, 1, 16384, 64, 1, "convrot_int8", group_size=64, activation_fn="relu2"),
    MoEWorkloadSpec(4, 1, 16384, 64, 1, "convrot_int8", group_size=64, activation_fn="relu2"),
)

_INT8_DOWN_FUSED_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(1, 16, 2048, 1024, 4, "convrot_int8"),
    MoEWorkloadSpec(1, 16, 4096, 1536, 8, "convrot_int8"),
    MoEWorkloadSpec(2, 32, 2048, 1024, 2, "convrot_int8"),
)

_INT8_DOWN_FUSED_SPILLS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(1, 8, 2048, 1024, 4, "convrot_int8"),
    MoEWorkloadSpec(1, 8, 2048, 1024, 4, "convrot_int8", has_slot_map=True),
    MoEWorkloadSpec(1, 8, 2048, 1024, 4, "convrot_int8", has_slot_map=True, accumulate=True),
)

_WEIGHTED_REDUCE_WORKLOADS: tuple[_WeightedReduceSpec, ...] = (
    _WeightedReduceSpec(rows=128, hidden_size=2048, top_k=2),
    _WeightedReduceSpec(rows=256, hidden_size=4096, top_k=8),
    _WeightedReduceSpec(rows=32, hidden_size=2048, top_k=8, use_compact_map=False),
)

_WEIGHTED_REDUCE_SPILLS: tuple[_WeightedReduceSpec, ...] = (
    _WeightedReduceSpec(rows=64, hidden_size=1024, top_k=2, accumulate=False),
    _WeightedReduceSpec(rows=64, hidden_size=1024, top_k=2, accumulate=True),
    _WeightedReduceSpec(rows=64, hidden_size=1024, top_k=8, accumulate=False),
    _WeightedReduceSpec(rows=64, hidden_size=1024, top_k=17, accumulate=True),
    _WeightedReduceSpec(
        rows=16,
        hidden_size=1024,
        top_k=8,
        accumulate=True,
        use_compact_map=False,
        split_k=2,
        has_slot_map=True,
    ),
)


def _alloc_int(
    dev: torch.device,
    shape: tuple[int, ...],
    low: int,
    high: int,
    *,
    dtype: torch.dtype,
    gen: torch.Generator | None,
) -> torch.Tensor:
    if gen is None:
        return torch.empty(shape, device=dev, dtype=dtype)
    return torch.randint(low, high, shape, generator=gen, device=dev, dtype=dtype)


def _alloc_f32(
    dev: torch.device,
    shape: tuple[int, ...],
    *,
    scale: float,
    bias: float,
    gen: torch.Generator | None,
) -> torch.Tensor:
    if gen is None:
        return torch.empty(shape, device=dev, dtype=torch.float32)
    return torch.rand(shape, generator=gen, device=dev, dtype=torch.float32) * scale + bias


def _make_routing(
    dev: torch.device,
    spec: MoEWorkloadSpec,
    *,
    seed: int,
    gen: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if gen is None:
        return (
            torch.empty((spec.rows, spec.top_k), device=dev, dtype=torch.int32),
            torch.empty((spec.rows, spec.top_k), device=dev, dtype=spec.dtype),
        )
    active = max(
        1,
        min(spec.num_slots, spec.active_slots_hint)
        if spec.active_slots_hint > 0
        else spec.num_slots,
    )
    if spec.zipf_alpha > 0.0 and active >= spec.top_k:
        cpu_gen = torch.Generator(device="cpu").manual_seed(seed ^ 0x5A17)
        ranks = torch.arange(1, active + 1, dtype=torch.float64)
        probs = (1.0 / (ranks**spec.zipf_alpha)).to(torch.float32)
        probs = probs / probs.sum()
        topk_ids = torch.multinomial(
            probs.unsqueeze(0).expand(spec.rows, active),
            num_samples=spec.top_k,
            replacement=False,
            generator=cpu_gen,
        ).to(device=dev, dtype=torch.int32)
    else:
        base = torch.arange(spec.rows * spec.top_k, device=dev, dtype=torch.int32).view(
            spec.rows, spec.top_k
        )
        topk_ids = base % active
    raw = torch.rand((spec.rows, spec.top_k), generator=gen, device=dev, dtype=torch.float32) + 0.1
    return topk_ids, (raw / raw.sum(dim=-1, keepdim=True)).to(dtype=spec.dtype)


def _make_trellis_projection_tensors(
    dev: torch.device,
    *,
    num_slots: int,
    out_features: int,
    in_features: int,
    block_size: int,
    gen: torch.Generator | None,
    has_row_offsets: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    blocks_per_row = in_features // block_size
    bytes_per_block = TrellisLayout.from_code_bits(block_size, 4.0).bytes_per_block
    bytes_per_row = blocks_per_row * bytes_per_block
    bitstreams = _alloc_int(
        dev, (num_slots, out_features, bytes_per_row), 0, 256, dtype=torch.uint8, gen=gen
    )
    row_offsets: torch.Tensor | None = None
    slot_offsets: torch.Tensor | None = None
    if has_row_offsets:
        bitstreams = bitstreams.reshape(-1)
        if gen is None:
            row_offsets = torch.empty((num_slots, out_features + 1), device=dev, dtype=torch.int32)
            slot_offsets = torch.empty((num_slots,), device=dev, dtype=torch.int64)
        else:
            row_offsets = (
                (torch.arange(out_features + 1, device=dev, dtype=torch.int32) * bytes_per_block)
                .unsqueeze(0)
                .expand(num_slots, -1)
                .contiguous()
            )
            slot_offsets = torch.arange(num_slots, device=dev, dtype=torch.int64) * (
                out_features * bytes_per_row
            )
    block_scales = _alloc_int(
        dev, (num_slots, out_features, blocks_per_row), 1, 64, dtype=torch.uint8, gen=gen
    )
    scale = _alloc_f32(
        dev,
        (num_slots, out_features),
        scale=0.002 / max(1.0, (in_features / 256.0) ** 0.5),
        bias=0.0003 / max(1.0, (in_features / 256.0) ** 0.5),
        gen=gen,
    )
    return bitstreams, block_scales, scale, row_offsets, slot_offsets


def _exact_tile_buckets(
    dev: torch.device,
    *,
    num_slots: int,
    block_m: int,
    tile_block_m: int | None = None,
) -> PrefillBucketOperands:
    rows = num_slots * block_m
    t_bm = block_m if tile_block_m is None else tile_block_m
    tiles_per_slot = (block_m + t_bm - 1) // t_bm
    max_tiles = num_slots * tiles_per_slot
    if dev.type == "meta":
        tile_t = torch.empty((max_tiles,), device=dev, dtype=torch.int32)
        pair_t = torch.empty((rows,), device=dev, dtype=torch.int32)
        slot_c = torch.empty((num_slots,), device=dev, dtype=torch.int32)
        return PrefillBucketOperands(tile_t, tile_t, tile_t, pair_t, pair_t, max_tiles, slot_c)
    slot_idx = torch.arange(num_slots, device=dev, dtype=torch.int32).repeat_interleave(
        tiles_per_slot
    )
    sub_idx = torch.arange(tiles_per_slot, device=dev, dtype=torch.int32).repeat(num_slots)
    tile_m_start = slot_idx * block_m + sub_idx * t_bm
    tile_m_len = torch.clamp(block_m - sub_idx * t_bm, min=0, max=t_bm)
    pair_ids = torch.arange(rows, device=dev, dtype=torch.int32)
    slot_counts = torch.full((num_slots,), block_m, device=dev, dtype=torch.int32)
    return PrefillBucketOperands(
        tile_slots=slot_idx,
        tile_m_start=tile_m_start,
        tile_m_len=tile_m_len,
        compact_to_pair=pair_ids,
        pair_to_compact=pair_ids,
        max_tiles=max_tiles,
        slot_counts=slot_counts,
    )


def make_int8_grouped_operands(
    dev: torch.device,
    *,
    block_m: int,
    num_slots: int,
    out_features: int,
    in_features: int,
    seed: int = 101,
) -> Int8GroupedOperands:
    """Allocate single-projection exact-tile ``Int8GroupedOperands`` on ``dev``."""
    gen = None if dev.type == "meta" else torch.Generator(device=dev).manual_seed(seed)
    rows = num_slots * block_m
    return Int8GroupedOperands(
        x_q=_alloc_int(dev, (rows, in_features), -127, 128, dtype=torch.int8, gen=gen),
        w_q=_alloc_int(
            dev, (num_slots, out_features, in_features), -127, 128, dtype=torch.int8, gen=gen
        ),
        buckets=_exact_tile_buckets(dev, num_slots=num_slots, block_m=block_m),
        x_scale=_alloc_f32(dev, (rows,), scale=0.01, bias=0.001, gen=gen),
        w_scale=_alloc_f32(dev, (num_slots, out_features), scale=0.004, bias=0.001, gen=gen),
        output=torch.empty((rows, out_features), device=dev, dtype=torch.bfloat16),
        out_features=out_features,
        in_features=in_features,
    )


def make_trellis_gluon_operands(
    dev: torch.device,
    *,
    block_m: int,
    num_slots: int,
    out_features: int,
    in_features: int,
    block_size: int,
    has_row_offsets: bool,
    seed: int = 101,
) -> TrellisGluonOperands:
    """Allocate single-projection exact-tile ``TrellisGluonOperands`` on ``dev``."""
    gen = None if dev.type == "meta" else torch.Generator(device=dev).manual_seed(seed)
    rows = num_slots * block_m
    qdata, bscale, rscale, roff, soff = _make_trellis_projection_tensors(
        dev,
        num_slots=num_slots,
        out_features=out_features,
        in_features=in_features,
        block_size=block_size,
        gen=gen,
        has_row_offsets=has_row_offsets,
    )
    return TrellisGluonOperands(
        x_q=_alloc_int(dev, (rows, in_features), -127, 128, dtype=torch.int8, gen=gen),
        x_scale=_alloc_f32(dev, (rows,), scale=0.01, bias=0.001, gen=gen),
        weight=TrellisProjOperands(qdata, bscale, rscale, roff, soff, block_size),
        buckets=_exact_tile_buckets(dev, num_slots=num_slots, block_m=block_m),
        output=torch.empty((rows, out_features), device=dev, dtype=torch.bfloat16),
        accumulator_seed=0,
        top_k=1,
        gather_free=False,
    )


def make_moe_fixture(
    dev: torch.device,
    spec: MoEWorkloadSpec,
    *,
    seed: int = 101,
) -> MoEOperands:
    """Allocate deterministic routed ``MoEOperands`` on ``dev`` (supports ``meta`` device)."""
    gen = None if dev.type == "meta" else torch.Generator(device=dev).manual_seed(seed)
    inp = (
        torch.empty((spec.rows, spec.hidden_size), device=dev, dtype=spec.dtype)
        if gen is None
        else torch.randn((spec.rows, spec.hidden_size), generator=gen, device=dev, dtype=spec.dtype)
        * 0.25
    )
    out = torch.zeros_like(inp) if (spec.accumulate and gen is not None) else torch.empty_like(inp)
    topk_ids, topk_weights = _make_routing(dev, spec, seed=seed, gen=gen)
    slot_map = (
        None
        if not spec.has_slot_map
        else (
            torch.empty((spec.num_slots,), device=dev, dtype=torch.int64)
            if gen is None
            else torch.arange(spec.num_slots, device=dev, dtype=torch.int64)
        )
    )
    gate_up_out = spec.intermediate_size * (2 if spec.activation_fn == "swiglu" else 1)
    activation = validate_activation_args(spec.activation_fn, require_activation=True, name="MoE")

    if spec.weight_kind == "convrot_int8":
        weights = MoEWeightOperands(
            gate_up_qdata=_alloc_int(
                dev,
                (spec.num_slots, gate_up_out, spec.hidden_size),
                -127,
                128,
                dtype=torch.int8,
                gen=gen,
            ),
            gate_up_scale=_alloc_f32(
                dev, (spec.num_slots, gate_up_out), scale=0.004, bias=0.001, gen=gen
            ),
            down_qdata=_alloc_int(
                dev,
                (spec.num_slots, spec.hidden_size, spec.intermediate_size),
                -127,
                128,
                dtype=torch.int8,
                gen=gen,
            ),
            down_scale=_alloc_f32(
                dev, (spec.num_slots, spec.hidden_size), scale=0.004, bias=0.001, gen=gen
            ),
            group_size=spec.group_size,
            activation=activation,
        )
    elif spec.weight_kind == "convrot_trellis":
        gu_q, gu_bs, gu_s, gu_ro, gu_so = _make_trellis_projection_tensors(
            dev,
            num_slots=spec.num_slots,
            out_features=gate_up_out,
            in_features=spec.hidden_size,
            block_size=spec.block_size,
            gen=gen,
            has_row_offsets=spec.has_row_offsets,
        )
        dn_q, dn_bs, dn_s, dn_ro, dn_so = _make_trellis_projection_tensors(
            dev,
            num_slots=spec.num_slots,
            out_features=spec.hidden_size,
            in_features=spec.intermediate_size,
            block_size=spec.block_size,
            gen=gen,
            has_row_offsets=spec.has_row_offsets,
        )
        weights = MoEWeightOperands(
            gate_up_qdata=gu_q,
            gate_up_scale=gu_s,
            down_qdata=dn_q,
            down_scale=dn_s,
            group_size=spec.group_size,
            activation=activation,
            gate_up_block_scales=gu_bs,
            down_block_scales=dn_bs,
            gate_up_row_offsets=gu_ro,
            down_row_offsets=dn_ro,
            gate_up_slot_offsets=gu_so,
            down_slot_offsets=dn_so,
            gate_up_block_size=spec.block_size,
            down_block_size=spec.block_size,
        )
    else:
        raise ValueError(f"Unsupported MoE autotune weight_kind: {spec.weight_kind!r}")

    return MoEOperands(
        input=inp,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        weights=weights,
        expert_to_slot=slot_map,
        out=out,
        accumulate=spec.accumulate,
        active_slots_hint=spec.active_slots_hint,
    )


def build_moe_workload_harness[CfgT, BackendT: MoEBackend](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    workloads: Sequence[MoEWorkloadSpec],
    spill_workloads: Sequence[MoEWorkloadSpec],
    make_be: Callable[[CfgT], BackendT],
    seed_base: int,
    spill_kernels: Sequence[object] | None = None,
) -> StageHarness[str, CfgT]:
    """Build a fixed-stage ``StageHarness`` dispatching ``moe_dispatch.run_moe_ffn``."""
    return build_workload_stage_harness(
        target,
        workloads=workloads,
        spill_workloads=spill_workloads,
        make_be=make_be,
        make_fixture=lambda spec, seed: make_moe_fixture(dev, spec, seed=seed),
        run_fixture=lambda ops, be: moe_dispatch.run_moe_ffn(ops, backend=be),
        seed_base=seed_base,
        spill_kernels=spill_kernels,
    )


def build_moe_shaped_harness[ShapeT, CfgT, BackendT: MoEBackend](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    workloads: Callable[[ShapeT], Sequence[MoEWorkloadSpec]],
    spill_workloads: Callable[[ShapeT, CfgT], Sequence[MoEWorkloadSpec]]
    | Sequence[MoEWorkloadSpec],
    make_be: Callable[[ShapeT, CfgT], BackendT],
    seed_base: int,
    runner_seed: Callable[[ShapeT, MoEWorkloadSpec, int], int],
    spill_kernels: Sequence[object] | None = None,
    make_spill_be: Callable[[ShapeT, CfgT], BackendT] | None = None,
) -> StageHarness[ShapeT, CfgT]:
    """Build a shaped ``StageHarness`` dispatching ``moe_dispatch.run_moe_ffn``."""
    return build_shaped_workload_harness(
        target,
        workloads=workloads,
        spill_workloads=spill_workloads,
        make_be=make_be,
        make_fixture=lambda spec, seed: make_moe_fixture(dev, spec, seed=seed),
        run_fixture=lambda ops, be: moe_dispatch.run_moe_ffn(ops, backend=be),
        seed_base=seed_base,
        runner_seed=runner_seed,
        spill_kernels=spill_kernels,
        make_spill_be=make_spill_be,
    )


def exact_wave_slot_dims(base_ctas: int, block_n: int) -> tuple[int, int]:
    """Factor ``base_ctas`` into ``(num_slots, out_features)`` with zero wave-tail remainder."""
    slots = max(1, math.gcd(max(1, base_ctas), 8))
    return slots, max(1, base_ctas // slots) * block_n


def launch_int8_grouped_probe(
    ops: Int8GroupedOperands,
    *,
    schedule: Int8PrefillPlan,
    accumulator_seed: int = 0,
    gather_free: bool = True,
    slot_window: bool = False,
    output: torch.Tensor | None = None,
) -> None:
    """Launch ``moe_int8_grouped_gemm_kernel`` for direct wave-schedule benchmarking/spills."""
    moe_launch.launch_int8_grouped_gemm(
        ops.x_q,
        ops.w_q,
        ops.buckets,
        ops.x_scale,
        ops.w_scale,
        ops.output if output is None else output,
        out_features=ops.out_features,
        in_features=ops.in_features,
        schedule=schedule,
        compiler_options=moe_launch.int8_prefill_compiler_options(schedule),
        aligned_nk=(
            ops.out_features % schedule.block_n == 0 and ops.in_features % schedule.block_k == 0
        ),
        accumulator_seed=accumulator_seed,
        slot_start=0,
        slot_end=int(ops.w_q.shape[0]),
        n_start=0,
        n_rows=ops.out_features,
        slot_window=slot_window,
        top_k=1,
        gather_free=gather_free,
    )


def _gfx1201_seed_enabled(target: AcceleratorTarget) -> bool:
    return (
        gfx1201_int8_accumulator_seed(target, GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION, 64) > 0
    )


@dataclass(frozen=True, slots=True)
class _GroupedWaveAdapter[CfgT: (TileConfig, WarpTileConfig), OpsT]:
    ring_dtype: torch.dtype
    cal_seed_base: int
    make_ops: Callable[[int, int, int, int, int], OpsT]
    with_buckets: Callable[[OpsT, PrefillBucketOperands], OpsT]
    with_weight: Callable[[OpsT, torch.Tensor], OpsT]
    weight_of: Callable[[OpsT], torch.Tensor]
    output_of: Callable[[OpsT], torch.Tensor]
    launch: Callable[[OpsT, CfgT, int], None]
    spills: Callable[[tuple[int, int], CfgT], int]


def _build_grouped_wave_harness[CfgT: (TileConfig, WarpTileConfig), OpsT](
    dev: torch.device,
    target: AcceleratorTarget,
    adapter: _GroupedWaveAdapter[CfgT, OpsT],
) -> StageHarness[tuple[int, int], CfgT]:
    """Shared 2-term ``ColdWeightRing`` wave harness for grouped MoE GEMM stages."""
    num_mps = max(1, device_multiprocessor_count(dev))
    calib_k = (
        GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION
        if _gfx1201_seed_enabled(target)
        else _WAVE_CALIB_K
    )
    ring = ColdWeightRing(dev, dtype=adapter.ring_dtype)

    def runners(shape: tuple[int, int]) -> list[Callable[[CfgT], torch.Tensor]]:
        bm, bn = shape
        total_ctas = _WAVE_CALIB_WAVES * num_mps
        slots, out_f = exact_wave_slot_dims(total_ctas, bn)
        sat_ops = adapter.make_ops(bm, slots, out_f, calib_k, 101)
        views = ring.views(adapter.weight_of(sat_ops))
        seed = gfx1201_int8_accumulator_seed(target, calib_k, total_ctas)

        @cache
        def _ops_for_bm(cfg_bm: int) -> OpsT:
            if cfg_bm == bm:
                return sat_ops
            return adapter.with_buckets(
                sat_ops,
                _exact_tile_buckets(dev, num_slots=slots, block_m=bm, tile_block_m=cfg_bm),
            )

        def _run(cfg: CfgT) -> torch.Tensor:
            base_ops = _ops_for_bm(cfg.block_m)
            out = adapter.output_of(base_ops)
            if not is_benchmarking():
                out.zero_()

            def _step(w: torch.Tensor) -> torch.Tensor:
                adapter.launch(adapter.with_weight(base_ops, w), cfg, seed)
                return out

            return run_cold_weight_ring(views, _step)

        return [_run]

    def _cal_probe(
        cfg: CfgT, base_ctas: int, _split_k: int, k: int | None
    ) -> tuple[Callable[[], object], int]:
        eff_k = calib_k if k is None else k
        slots, out_f = exact_wave_slot_dims(base_ctas, cfg.block_n)
        ops = adapter.make_ops(
            cfg.block_m,
            slots,
            out_f,
            eff_k,
            adapter.cal_seed_base + cfg.block_m + cfg.block_n + base_ctas + eff_k,
        )
        seed = gfx1201_int8_accumulator_seed(target, eff_k, base_ctas)
        views = ring.views(adapter.weight_of(ops), max_slots=1024)
        out = adapter.output_of(ops)

        def _step(w: torch.Tensor) -> torch.Tensor:
            adapter.launch(adapter.with_weight(ops, w), cfg, seed)
            return out

        return lambda: run_cold_weight_ring(views, _step), len(views)

    return StageHarness(
        runners=runners,
        spills=adapter.spills,
        calibrate=make_wave_calibrator(
            num_mps=num_mps,
            make_probe=_cal_probe,
            k_ref=calib_k,
            supports_split_k=lambda _cfg: False,
        ),
    )


def build_int8_gemm_wave_harness(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[tuple[int, int], TileConfig]:
    """Build a 2-term ``ColdWeightRing`` ``StageHarness`` for ``moe.int8_gemm``."""
    backend = moe_dispatch.select_backend(target)
    assert backend is not None
    use_amd_opts = backend.lds_only_fences(target)
    spill_bm, spill_slots = _SPILL_BM_SLOTS
    spill_variants = (
        make_int8_grouped_operands(
            dev,
            block_m=spill_bm,
            num_slots=spill_slots,
            out_features=512,
            in_features=1024,
            seed=701,
        ),
        make_int8_grouped_operands(
            dev,
            block_m=spill_bm,
            num_slots=spill_slots,
            out_features=528,
            in_features=1040,
            seed=702,
        ),
    )
    spill_fp32 = tuple(torch.empty_like(o.output, dtype=torch.float32) for o in spill_variants)
    seeds = (0, GFX1201_INT8_ACCUMULATOR_SEED) if _gfx1201_seed_enabled(target) else (0,)

    def _plan_for(cfg: TileConfig) -> Int8PrefillPlan:
        return Int8PrefillPlan(
            block_m=cfg.block_m,
            block_n=cfg.block_n,
            block_k=cfg.block_k,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            lds_only_fences=use_amd_opts,
            use_iterative_ilp=use_amd_opts,
        )

    def spills(_shape: tuple[int, int], cfg: TileConfig) -> int:
        sched = _plan_for(cfg)
        probes: list[Callable[[], object]] = [
            lambda o=ops, out32=fp32, s=sched, gf=gf, sw=sw, sd=sd: launch_int8_grouped_probe(
                o,
                schedule=s,
                accumulator_seed=sd,
                gather_free=gf,
                slot_window=sw,
                output=o.output if gf else out32,
            )
            for ops, fp32 in zip(spill_variants, spill_fp32, strict=True)
            for gf in (True, False)
            for sw in (False, True)
            for sd in seeds
        ]
        return all_launched_spills(target, probes)

    return _build_grouped_wave_harness(
        dev,
        target,
        _GroupedWaveAdapter(
            ring_dtype=torch.int8,
            cal_seed_base=710,
            make_ops=lambda bm, slots, out_f, in_f, sd: make_int8_grouped_operands(
                dev, block_m=bm, num_slots=slots, out_features=out_f, in_features=in_f, seed=sd
            ),
            with_buckets=lambda ops, buckets: replace(ops, buckets=buckets),
            with_weight=lambda ops, w: replace(ops, w_q=w),
            weight_of=lambda ops: ops.w_q,
            output_of=lambda ops: ops.output,
            launch=lambda ops, cfg, sd: launch_int8_grouped_probe(
                ops, schedule=_plan_for(cfg), accumulator_seed=sd
            ),
            spills=spills,
        ),
    )


def build_trellis_gemm_wave_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    launch_for_cfg: Callable[[WarpTileConfig, int], TrellisGluonLaunchFn],
) -> StageHarness[tuple[int, int], WarpTileConfig]:
    """Build a 2-term ``ColdWeightRing`` ``StageHarness`` for ``moe.trellis_gemm``."""
    spill_bm, spill_slots = _SPILL_BM_SLOTS
    spill_ops = {
        (bs, hro): make_trellis_gluon_operands(
            dev,
            block_m=spill_bm,
            num_slots=spill_slots,
            out_features=512,
            in_features=1024,
            block_size=bs,
            has_row_offsets=hro,
        )
        for bs in _GLUON_SPILL_BLOCK_SIZES
        for hro in (True, False)
    }
    spill_fp32 = torch.empty_like(next(iter(spill_ops.values())).output, dtype=torch.float32)
    seeds = (0, GFX1201_INT8_ACCUMULATOR_SEED) if _gfx1201_seed_enabled(target) else (0,)

    def spills(_shape: tuple[int, int], cfg: WarpTileConfig) -> int:
        probes: list[Callable[[], object]] = []
        for bs in _GLUON_SPILL_BLOCK_SIZES:
            launch = launch_for_cfg(cfg, bs)
            for sd in seeds:
                for hro in (True, False):
                    base_ops = spill_ops[(bs, hro)]
                    for gf in (False, True):
                        ops = replace(
                            base_ops,
                            accumulator_seed=sd,
                            gather_free=gf,
                            output=base_ops.output if gf else spill_fp32,
                        )
                        probes.append(lambda o=ops, fn=launch: fn(o))
        return all_launched_spills(target, probes)

    return _build_grouped_wave_harness(
        dev,
        target,
        _GroupedWaveAdapter(
            ring_dtype=torch.uint8,
            cal_seed_base=810,
            make_ops=lambda bm, slots, out_f, in_f, sd: replace(
                make_trellis_gluon_operands(
                    dev,
                    block_m=bm,
                    num_slots=slots,
                    out_features=out_f,
                    in_features=in_f,
                    block_size=_GLUON_CALIB_BLOCK_SIZE,
                    has_row_offsets=True,
                    seed=sd,
                ),
                gather_free=True,
            ),
            with_buckets=lambda ops, buckets: replace(ops, buckets=buckets),
            with_weight=lambda ops, w: replace(ops, weight=replace(ops.weight, qdata=w)),
            weight_of=lambda ops: ops.weight.qdata,
            output_of=lambda ops: ops.output,
            launch=lambda ops, cfg, sd: launch_for_cfg(cfg, _GLUON_CALIB_BLOCK_SIZE)(
                replace(ops, accumulator_seed=sd)
            ),
            spills=spills,
        ),
    )


def _make_weighted_reduce_fixture(
    dev: torch.device, spec: _WeightedReduceSpec, *, seed: int
) -> _WeightedReduceFixture:
    gen = None if dev.type == "meta" else torch.Generator(device=dev).manual_seed(seed)
    num_pairs = spec.rows * spec.top_k
    num_slots = 1 if spec.use_compact_map else max(spec.top_k, 16)
    if spec.use_compact_map:
        down_partial = (
            torch.empty((num_pairs, spec.hidden_size), device=dev, dtype=torch.float32)
            if gen is None
            else torch.randn(
                (num_pairs, spec.hidden_size), generator=gen, device=dev, dtype=torch.float32
            )
            * 0.25
        )
        input_scale: torch.Tensor | None = None
        weight_scale: torch.Tensor | None = None
        routing_ids = (
            torch.empty((num_pairs,), device=dev, dtype=torch.int32)
            if gen is None
            else torch.arange(num_pairs, device=dev, dtype=torch.int32)
        )
        expert_to_slot: torch.Tensor | None = None
    else:
        down_partial = _alloc_int(
            dev,
            (spec.split_k, num_pairs, spec.hidden_size),
            -64,
            64,
            dtype=torch.int32,
            gen=gen,
        )
        input_scale = _alloc_f32(dev, (num_pairs,), scale=0.01, bias=0.005, gen=gen)
        weight_scale = _alloc_f32(
            dev, (num_slots, spec.hidden_size), scale=0.01, bias=0.005, gen=gen
        )
        routing_ids = (
            torch.empty((num_pairs,), device=dev, dtype=torch.int64)
            if gen is None
            else (torch.arange(num_pairs, device=dev, dtype=torch.int64) % num_slots)
        )
        expert_to_slot = (
            None
            if not spec.has_slot_map
            else (
                torch.empty((num_slots,), device=dev, dtype=torch.int32)
                if gen is None
                else torch.arange(num_slots, device=dev, dtype=torch.int32)
            )
        )
    if gen is None:
        weights_flat = torch.empty((num_pairs,), device=dev, dtype=torch.bfloat16)
    else:
        raw = (
            torch.rand((spec.rows, spec.top_k), generator=gen, device=dev, dtype=torch.float32)
            + 0.1
        )
        weights_flat = (raw / raw.sum(dim=-1, keepdim=True)).to(torch.bfloat16).reshape(-1)
    out = (
        torch.zeros((spec.rows, spec.hidden_size), device=dev, dtype=torch.bfloat16)
        if (spec.accumulate and gen is not None)
        else torch.empty((spec.rows, spec.hidden_size), device=dev, dtype=torch.bfloat16)
    )
    return _WeightedReduceFixture(
        spec,
        down_partial,
        input_scale,
        weight_scale,
        routing_ids,
        expert_to_slot,
        weights_flat,
        out,
        num_slots,
    )


def build_weighted_reduce_harness(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, BlockConfig]:
    """Build a direct isolated ``StageHarness`` for ``moe_m1_weighted_reduce_kernel``."""
    backend = moe_dispatch.select_backend(target)
    assert backend is not None

    def _run_fix(fix: _WeightedReduceFixture, cfg: BlockConfig) -> torch.Tensor:
        s = fix.spec
        moe_launch.launch_weighted_reduce(
            fix.down_partial,
            fix.input_scale,
            fix.weight_scale,
            fix.routing_ids,
            fix.expert_to_slot,
            fix.topk_weights_flat,
            fix.output,
            hidden_size=s.hidden_size,
            num_experts=fix.num_slots,
            num_slots=fix.num_slots,
            num_pairs=s.rows * s.top_k,
            top_k=s.top_k,
            split_k=s.split_k,
            is_int8=not s.use_compact_map,
            has_slot_map=s.has_slot_map,
            accumulate=s.accumulate,
            max_grid_x=backend.max_grid_x(cfg.num_warps),
            num_warps=cfg.num_warps,
            use_compact_map=s.use_compact_map,
        )
        return fix.output

    return build_workload_stage_harness(
        target,
        workloads=_WEIGHTED_REDUCE_WORKLOADS,
        spill_workloads=_WEIGHTED_REDUCE_SPILLS,
        make_be=lambda cfg: cfg,
        make_fixture=lambda spec, seed: _make_weighted_reduce_fixture(dev, spec, seed=seed),
        run_fixture=_run_fix,
        seed_base=500,
    )


def build_moe_threshold_harness[BackendT: MoEBackend](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    tuning: ModuleType,
    make_backend: Callable[[Any], BackendT],
    stage_field: str,
    workloads_for_limit: Callable[[int], tuple[MoEWorkloadSpec, ...]],
    spill_spec: MoEWorkloadSpec,
    extra_overrides: dict[str, Any] | None = None,
    seed_base: int = 600,
) -> StageHarness[int, bool]:
    """Build a ``StageHarness[int, bool]`` for an MoE ``DispatchThreshold`` stage."""
    prod = resolve_prod_tuning(tuning.resolve_arch_tuning, target)
    base_arch = prod if not extra_overrides else replace(prod, **extra_overrides)

    @cache
    def _make_be(limit_pt: int, enabled: bool) -> BackendT:
        return make_backend(
            replace(base_arch, **{stage_field: DispatchThreshold(limit=limit_pt if enabled else 0)})
        )

    return build_moe_shaped_harness(
        dev,
        target,
        workloads=workloads_for_limit,
        spill_workloads=(spill_spec,),
        make_be=_make_be,
        seed_base=seed_base,
        runner_seed=lambda pt, _spec, idx: seed_base + pt * 7 + idx,
    )


def _gemv_threshold_workloads(pt: int, *, weight_kind: str) -> tuple[MoEWorkloadSpec, ...]:
    # 64 slots x (1536x4096 + 4096x768): 576 MiB INT8 / 288 MiB 4b Trellis (> 3x 96 MiB L2).
    is_trellis = weight_kind == "convrot_trellis"
    return (
        MoEWorkloadSpec(
            rows=(pt - 1) * 16 + 12,
            num_slots=64,
            hidden_size=4096,
            intermediate_size=768,
            top_k=4,
            weight_kind=weight_kind,
            block_size=256,
            zipf_alpha=0.7,
            has_row_offsets=is_trellis,
        ),
        MoEWorkloadSpec(
            rows=max(2, (pt - 1) * 8 + 6),
            num_slots=16,
            hidden_size=4096,
            intermediate_size=1024,
            top_k=2,
            weight_kind=weight_kind,
            block_size=256,
        ),
    )


def _trellis_gemm_max_avg_m_workloads(pt: int) -> tuple[MoEWorkloadSpec, ...]:
    # 12 slots x (2048x4096 = 96 MiB decoded > 64 MiB scratch) exercises real slot-windowing
    # while staying below max_prefill_pairs (24,576 <= 29,114 at pt=2048) for exact avg_m == pt.
    return (
        MoEWorkloadSpec(
            rows=pt * 3,
            num_slots=12,
            hidden_size=4096,
            intermediate_size=1024,
            top_k=4,
            weight_kind="convrot_trellis",
            block_size=256,
        ),
        MoEWorkloadSpec(
            rows=pt * 8,
            num_slots=16,
            hidden_size=2048,
            intermediate_size=1024,
            top_k=2,
            weight_kind="convrot_trellis",
            block_size=256,
            has_row_offsets=True,
        ),
    )


def register_shared_moe_stages[BackendT: MoEBackend](
    *,
    backends: tuple[str, ...],
    tuning: ModuleType,
    make_backend: Callable[[Any], BackendT],
    trellis_gemm_tile_shapes: tuple[tuple[int, int], ...],
    trellis_gemm_launcher: Callable[[WarpTileConfig, int], TrellisGluonLaunchFn],
) -> dict[str, StageDefinition[Any, Any]]:
    """Register the 8 vendor-identical V2 shared MoE stages in dependency order."""

    def _prepare_int8_fixed(
        stage_field: str,
        workloads: Sequence[MoEWorkloadSpec],
        spills: Sequence[MoEWorkloadSpec],
        seed_base: int,
        spill_kernels: Sequence[object],
    ) -> Callable[[torch.device, AcceleratorTarget], StageHarness[str, WarpTileConfig]]:
        def _prep(
            dev: torch.device, target: AcceleratorTarget
        ) -> StageHarness[str, WarpTileConfig]:
            prod = resolve_prod_tuning(tuning.resolve_arch_tuning, target)
            base = replace(prod, int8_gemv_max_avg_m=DispatchThreshold(limit=8))

            @cache
            def _make_be(cfg: WarpTileConfig) -> BackendT:
                return make_backend(replace(base, **{stage_field: cfg}))

            return build_moe_workload_harness(
                dev,
                target,
                workloads=workloads,
                spill_workloads=spills,
                make_be=_make_be,
                seed_base=seed_base,
                spill_kernels=spill_kernels,
            )

        return _prep

    int8_gemv = register_fixed_stage(
        stage_id="moe.int8_gemv",
        backends=backends,
        description="Tune zero-SMEM ConvRot INT8 MoE GEMV block_m and warps_n.",
        tuning=tuning,
        stage_field="int8_gemv",
        prepare=_prepare_int8_fixed(
            "int8_gemv", _INT8_GEMV_WORKLOADS, _INT8_GEMV_SPILLS, 200, (moe_int8_gemv_kernel,)
        ),
        use_cuda_graph=True,
    )
    int8_down_fused = register_fixed_stage(
        stage_id="moe.int8_down_fused",
        backends=backends,
        description="Tune unbatched fused ConvRot INT8 MoE down_proj warps_n and rows_per_warp.",
        tuning=tuning,
        stage_field="int8_down_fused",
        prepare=_prepare_int8_fixed(
            "int8_down_fused",
            _INT8_DOWN_FUSED_WORKLOADS,
            _INT8_DOWN_FUSED_SPILLS,
            240,
            (moe_int8_down_fused_kernel,),
        ),
        use_cuda_graph=True,
    )
    int8_gemm = register_wave_schedule_stage(
        stage_id="moe.int8_gemm",
        backends=backends,
        description="Tune grouped ConvRot INT8 MoE GEMM WaveSchedule[TileConfig] on cold DRAM.",
        tuning=tuning,
        stage_field="int8_gemm",
        tile_shapes=_INT8_GEMM_SHAPES,
        prune_dominated=False,
        prepare=build_int8_gemm_wave_harness,
        use_cuda_graph=True,
        cold_l2=False,
    )
    int8_gemv_max_avg_m = register_threshold_stage(
        stage_id="moe.int8_gemv_max_avg_m",
        backends=backends,
        description="Tune ConvRot INT8 MoE SIMT GEMV vs grouped TC/WMMA GEMM avg_m crossover.",
        tuning=tuning,
        stage_field="int8_gemv_max_avg_m",
        enable_reason="use SIMT dp4a/dot4 ConvRot INT8 MoE GEMV",
        disable_reason="use grouped Tensor Core/WMMA ConvRot INT8 MoE GEMM",
        prepare=lambda dev, target: build_moe_threshold_harness(
            dev,
            target,
            tuning=tuning,
            make_backend=make_backend,
            stage_field="int8_gemv_max_avg_m",
            workloads_for_limit=lambda pt: _gemv_threshold_workloads(
                pt, weight_kind="convrot_int8"
            ),
            spill_spec=MoEWorkloadSpec(
                rows=2,
                num_slots=4,
                hidden_size=1024,
                intermediate_size=512,
                top_k=2,
                weight_kind="convrot_int8",
            ),
            seed_base=610,
        ),
        use_cuda_graph=True,
    )
    trellis_gemm = register_wave_schedule_stage(
        stage_id="moe.trellis_gemm",
        backends=backends,
        description="Tune grouped Trellis W8A8 MoE GEMM WaveSchedule[WarpTileConfig] on cold DRAM.",
        tuning=tuning,
        stage_field="trellis_gemm",
        tile_shapes=trellis_gemm_tile_shapes,
        prune_dominated=False,
        prepare=lambda dev, target: build_trellis_gemm_wave_harness(
            dev, target, launch_for_cfg=trellis_gemm_launcher
        ),
        use_cuda_graph=True,
        cold_l2=False,
    )
    weighted_reduce = register_fixed_stage(
        stage_id="moe.weighted_reduce",
        backends=backends,
        description="Tune isolated MoE prefill router-weighted expert reduction BlockConfig.",
        tuning=tuning,
        stage_field="weighted_reduce",
        prepare=build_weighted_reduce_harness,
        use_cuda_graph=True,
    )
    trellis_gemv_max_avg_m = register_threshold_stage(
        stage_id="moe.trellis_gemv_max_avg_m",
        backends=backends,
        description="Tune Trellis MoE SIMT GEMV vs grouped MMA/WMMA GEMM avg_m crossover.",
        tuning=tuning,
        stage_field="trellis_gemv_max_avg_m",
        enable_reason="use bucketed SIMT Trellis W8A8 MoE GEMV",
        disable_reason="use grouped MMA/WMMA Trellis W8A8 MoE GEMM",
        prepare=lambda dev, target: build_moe_threshold_harness(
            dev,
            target,
            tuning=tuning,
            make_backend=make_backend,
            stage_field="trellis_gemv_max_avg_m",
            workloads_for_limit=lambda pt: _gemv_threshold_workloads(
                pt, weight_kind="convrot_trellis"
            ),
            spill_spec=MoEWorkloadSpec(
                rows=2,
                num_slots=4,
                hidden_size=1024,
                intermediate_size=512,
                top_k=2,
                weight_kind="convrot_trellis",
                block_size=256,
            ),
            extra_overrides={"trellis_gemm_max_avg_m": DispatchThreshold(limit=None)},
            seed_base=640,
        ),
        use_cuda_graph=True,
    )
    trellis_gemm_max_avg_m = register_threshold_stage(
        stage_id="moe.trellis_gemm_max_avg_m",
        backends=backends,
        description="Tune fused Trellis MoE GEMM vs chunked scratch-decode + INT8 GEMM crossover.",
        tuning=tuning,
        stage_field="trellis_gemm_max_avg_m",
        min_probe=64,
        max_probe=2048,
        enable_reason="use fused Trellis W8A8 MoE grouped GEMM",
        disable_reason="use chunked INT8 scratch-decode + ConvRot INT8 grouped GEMM",
        prepare=lambda dev, target: build_moe_threshold_harness(
            dev,
            target,
            tuning=tuning,
            make_backend=make_backend,
            stage_field="trellis_gemm_max_avg_m",
            workloads_for_limit=_trellis_gemm_max_avg_m_workloads,
            spill_spec=MoEWorkloadSpec(
                rows=64,
                num_slots=4,
                hidden_size=1024,
                intermediate_size=512,
                top_k=2,
                weight_kind="convrot_trellis",
                block_size=256,
            ),
            extra_overrides={"trellis_gemv_max_avg_m": DispatchThreshold(limit=0)},
            seed_base=670,
        ),
        use_cuda_graph=False,
        cold_l2=True,
    )
    return {
        "int8_gemv": int8_gemv,
        "int8_down_fused": int8_down_fused,
        "int8_gemm": int8_gemm,
        "int8_gemv_max_avg_m": int8_gemv_max_avg_m,
        "trellis_gemm": trellis_gemm,
        "weighted_reduce": weighted_reduce,
        "trellis_gemv_max_avg_m": trellis_gemv_max_avg_m,
        "trellis_gemm_max_avg_m": trellis_gemm_max_avg_m,
    }


__all__ = [
    "Int8GroupedOperands",
    "MoEWorkloadSpec",
    "build_int8_gemm_wave_harness",
    "build_moe_shaped_harness",
    "build_moe_threshold_harness",
    "build_moe_workload_harness",
    "build_trellis_gemm_wave_harness",
    "build_weighted_reduce_harness",
    "exact_wave_slot_dims",
    "launch_int8_grouped_probe",
    "make_int8_grouped_operands",
    "make_moe_fixture",
    "make_trellis_gluon_operands",
    "prepare_fixed_field",
    "prepare_trait_field",
    "register_shared_moe_stages",
]
