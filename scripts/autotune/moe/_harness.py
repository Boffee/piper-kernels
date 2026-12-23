"""Shared synthetic GPU workload builders and runners for MoE FFN autotuning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from piper_kernels._input_activations import InputActivation, validate_activation_args
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe import dispatch as moe_dispatch
from piper_kernels.ops._moe._tuning import (
    EpilogueConfig,
    Int8PrefillConfig,
    Int8PrefillRule,
    match_int8_prefill_config,
)
from piper_kernels.ops._moe.contracts import (
    MoEBackend,
    MoEOperands,
    MoEWeightOperands,
    PrefillBucketOperands,
    TrellisGluonOperands,
    TrellisProjOperands,
)
from piper_kernels.weights.trellis import TrellisLayout

from ..engine import (
    CandidateFamily,
    FixedCandidate,
    Guard,
    SpaceEntry,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    build_shaped_workload_harness,
    build_workload_stage_harness,
    compress_rules,
    register_stage,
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


@dataclass(frozen=True, slots=True)
class MoEFixture:
    """Pre-allocated deterministic GPU tensors wrapped in ``MoEOperands``."""

    spec: MoEWorkloadSpec
    operands: MoEOperands


INT8_PREFILL_BLOCK_M_GUARD = Guard(
    "block_m <= avg_m (avoid over-padded M-tiles)",
    lambda _t, m, c: c.block_m <= m,
)

_EPILOGUE_SPACE: tuple[CandidateFamily[EpilogueConfig], ...] = (
    CandidateFamily(
        EpilogueConfig,
        axes={
            "weighted_reduce_prefill_warps": (2, 4),
            "activate_prefill_narrow_warps": (2, 4),
        },
    ),
)

_EPILOGUE_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=128,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=2,
        weight_kind="convrot_int8",
    ),
    MoEWorkloadSpec(
        rows=128,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=512,
        top_k=4,
        weight_kind="convrot_trellis",
        block_size=256,
    ),
)

_EPILOGUE_SPILL_SPECS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=64,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=2,
        weight_kind="convrot_int8",
    ),
)

_TRELLIS_SCRATCH_SPACE: tuple[FixedCandidate[int], ...] = (
    FixedCandidate(16 * 1024 * 1024, reason="16 MiB Trellis prefill INT8 decode scratch window"),
    FixedCandidate(32 * 1024 * 1024, reason="32 MiB Trellis prefill INT8 decode scratch window"),
    FixedCandidate(64 * 1024 * 1024, reason="64 MiB Trellis prefill INT8 decode scratch window"),
)

# block_size=32 bypasses fused Gluon W8A8 prefill on both NVIDIA and AMD, deterministically
# exercising multi-slot chunking (I=2048 -> 16 MiB/slot) and N-slicing (I=4096 -> 32 MiB/slot).
_TRELLIS_SCRATCH_BASE_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=128,
        num_slots=8,
        hidden_size=4096,
        intermediate_size=2048,
        top_k=2,
        weight_kind="convrot_trellis",
        block_size=32,
        group_size=256,
    ),
    MoEWorkloadSpec(
        rows=128,
        num_slots=8,
        hidden_size=4096,
        intermediate_size=4096,
        top_k=2,
        weight_kind="convrot_trellis",
        block_size=32,
        group_size=256,
    ),
)


def _int8_prefill_workloads(avg_m: int) -> tuple[MoEWorkloadSpec, ...]:
    """Return synthetic ConvRot INT8 grouped MoE prefill workloads for ``avg_m``."""
    rows = avg_m * 4
    return (
        MoEWorkloadSpec(
            rows=rows,
            num_slots=8,
            hidden_size=2048,
            intermediate_size=1024,
            top_k=2,
            weight_kind="convrot_int8",
        ),
        MoEWorkloadSpec(
            rows=rows,
            num_slots=8,
            hidden_size=4096,
            intermediate_size=2048,
            top_k=2,
            weight_kind="convrot_int8",
        ),
    )


def _make_routing(
    dev: torch.device,
    *,
    rows: int,
    num_slots: int,
    top_k: int,
    active_slots_hint: int,
    dtype: torch.dtype,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    active_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
    base = torch.arange(rows * top_k, device=dev, dtype=torch.int32).view(rows, top_k)
    topk_ids = base % max(1, active_slots)
    raw = torch.rand((rows, top_k), generator=gen, device=dev, dtype=torch.float32) + 0.1
    topk_weights = (raw / raw.sum(dim=-1, keepdim=True)).to(dtype=dtype)
    return topk_ids, topk_weights


def _make_trellis_projection_tensors(
    dev: torch.device,
    *,
    num_slots: int,
    out_features: int,
    in_features: int,
    block_size: int,
    dtype: torch.dtype,
    gen: torch.Generator,
    has_row_offsets: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    del dtype
    blocks_per_row = in_features // block_size
    bytes_per_block = TrellisLayout.from_code_bits(block_size, 4.0).bytes_per_block
    bytes_per_row = blocks_per_row * bytes_per_block
    bitstreams = torch.randint(
        0,
        256,
        (num_slots, out_features, bytes_per_row),
        generator=gen,
        device=dev,
        dtype=torch.uint8,
    )
    row_offsets: torch.Tensor | None = None
    slot_offsets: torch.Tensor | None = None
    if has_row_offsets:
        slot_bytes = out_features * bytes_per_row
        bitstreams = bitstreams.reshape(-1)
        row_offsets = (
            (torch.arange(out_features + 1, device=dev, dtype=torch.int32) * bytes_per_row)
            .unsqueeze(0)
            .expand(num_slots, -1)
            .contiguous()
        )
        slot_offsets = torch.arange(num_slots + 1, device=dev, dtype=torch.int64) * slot_bytes
    block_scales = torch.randint(
        1,
        64,
        (num_slots, out_features, blocks_per_row),
        generator=gen,
        device=dev,
        dtype=torch.uint8,
    )
    scale = (
        torch.rand((num_slots, out_features), generator=gen, device=dev, dtype=torch.float32)
        * 0.002
        + 0.0003
    ) / max(1.0, (in_features / 256.0) ** 0.5)
    return bitstreams, block_scales, scale, row_offsets, slot_offsets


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
    gen = torch.Generator(device=dev).manual_seed(seed)
    rows = num_slots * block_m
    qdata, bscale, rscale, roff, soff = _make_trellis_projection_tensors(
        dev,
        num_slots=num_slots,
        out_features=out_features,
        in_features=in_features,
        block_size=block_size,
        dtype=torch.bfloat16,
        gen=gen,
        has_row_offsets=has_row_offsets,
    )
    slots = torch.arange(num_slots, device=dev, dtype=torch.int32)
    pair_ids = torch.arange(rows, device=dev, dtype=torch.int32)
    return TrellisGluonOperands(
        x_q=torch.randint(
            -127, 128, (rows, in_features), generator=gen, device=dev, dtype=torch.int8
        ),
        x_scale=torch.rand((rows,), generator=gen, device=dev, dtype=torch.float32) * 0.01 + 0.001,
        weight=TrellisProjOperands(qdata, bscale, rscale, roff, soff, block_size),
        buckets=PrefillBucketOperands(
            tile_slots=slots,
            tile_m_start=slots * block_m,
            tile_m_len=torch.full((num_slots,), block_m, device=dev, dtype=torch.int32),
            compact_to_pair=pair_ids,
            pair_to_compact=pair_ids,
            max_tiles=num_slots,
            slot_counts=torch.full((num_slots,), block_m, device=dev, dtype=torch.int32),
        ),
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
) -> MoEFixture:
    """Allocate deterministic routed MoE FFN operands on ``dev``."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    inp = (
        torch.randn((spec.rows, spec.hidden_size), generator=gen, device=dev, dtype=spec.dtype)
        * 0.25
    )
    out = torch.empty_like(inp)
    topk_ids, topk_weights = _make_routing(
        dev,
        rows=spec.rows,
        num_slots=spec.num_slots,
        top_k=spec.top_k,
        active_slots_hint=spec.active_slots_hint,
        dtype=spec.dtype,
        gen=gen,
    )
    gate_up_out = spec.intermediate_size * (2 if spec.activation_fn == "swiglu" else 1)

    if spec.weight_kind == "convrot_int8":
        gu_q = torch.randint(
            -127,
            128,
            (spec.num_slots, gate_up_out, spec.hidden_size),
            generator=gen,
            device=dev,
            dtype=torch.int8,
        )
        dn_q = torch.randint(
            -127,
            128,
            (spec.num_slots, spec.hidden_size, spec.intermediate_size),
            generator=gen,
            device=dev,
            dtype=torch.int8,
        )
        gu_s = (
            torch.rand(
                (spec.num_slots, gate_up_out), generator=gen, device=dev, dtype=torch.float32
            )
            * 0.004
            + 0.001
        )
        dn_s = (
            torch.rand(
                (spec.num_slots, spec.hidden_size), generator=gen, device=dev, dtype=torch.float32
            )
            * 0.004
            + 0.001
        )
        weights = MoEWeightOperands(
            gate_up_qdata=gu_q,
            gate_up_scale=gu_s,
            down_qdata=dn_q,
            down_scale=dn_s,
            group_size=spec.group_size,
            activation=validate_activation_args(
                spec.activation_fn, require_activation=True, name="MoE"
            ),
        )
    elif spec.weight_kind == "convrot_trellis":
        gu_q, gu_bs, gu_s, gu_ro, gu_so = _make_trellis_projection_tensors(
            dev,
            num_slots=spec.num_slots,
            out_features=gate_up_out,
            in_features=spec.hidden_size,
            block_size=spec.block_size,
            dtype=spec.dtype,
            gen=gen,
        )
        dn_q, dn_bs, dn_s, dn_ro, dn_so = _make_trellis_projection_tensors(
            dev,
            num_slots=spec.num_slots,
            out_features=spec.hidden_size,
            in_features=spec.intermediate_size,
            block_size=spec.block_size,
            dtype=spec.dtype,
            gen=gen,
        )
        weights = MoEWeightOperands(
            gate_up_qdata=gu_q,
            gate_up_scale=gu_s,
            down_qdata=dn_q,
            down_scale=dn_s,
            group_size=spec.group_size,
            activation=validate_activation_args(
                spec.activation_fn, require_activation=True, name="MoE"
            ),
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

    operands = MoEOperands(
        input=inp,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        weights=weights,
        out=out,
        active_slots_hint=spec.active_slots_hint,
    )
    return MoEFixture(spec=spec, operands=operands)


def run_moe_fixture(fix: MoEFixture, backend: MoEBackend) -> torch.Tensor:
    """Execute ``moe_dispatch.run_moe_ffn`` for ``fix`` using ``backend``."""
    return moe_dispatch.run_moe_ffn(fix.operands, backend=backend)


def build_int8_prefill_rules(
    report: StageReport[int, Int8PrefillConfig],
) -> tuple[Int8PrefillRule, ...]:
    """Losslessly compress winning ``avg_m`` INT8 prefill configs into ordered rules."""
    rows = compress_rules(report.results, exact_key=lambda _s: 0, range_key=lambda s: s)
    return tuple(Int8PrefillRule(max_avg_m=bound, cfg=cfg) for _, bound, cfg in rows)


def register_int8_prefill_stage[ArchT, BackendT: MoEBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    description: str,
    shapes: tuple[int, ...],
    space: tuple[SpaceEntry[Int8PrefillConfig], ...],
    spill_avg_m: int,
    seed_spill: int,
) -> StageDefinition[int, Int8PrefillConfig]:
    """Register the shared ``moe.int8_prefill`` stage for one accelerator vendor."""

    def _prepare(
        dev: torch.device, target: AcceleratorTarget
    ) -> StageHarness[int, Int8PrefillConfig]:
        make_be = vendor.rules_backend(target, "int8_prefill", lambda cfg: Int8PrefillRule(cfg=cfg))
        spill_spec = _int8_prefill_workloads(spill_avg_m)[0]
        return build_shaped_workload_harness(
            target,
            workloads=_int8_prefill_workloads,
            spill_workloads=(spill_spec,),
            make_be=lambda _shape, cfg: make_be(cfg),
            make_fixture=lambda spec, seed: make_moe_fixture(dev, spec, seed=seed),
            run_fixture=run_moe_fixture,
            seed_base=100,
            runner_seed=lambda avg_m, _spec, idx: 100 + avg_m + idx,
            spill_seed=lambda _spec: seed_spill,
        )

    return register_stage(
        StageDefinition[int, Int8PrefillConfig](
            stage_id="moe.int8_prefill",
            backends=vendor.backends,
            description=description,
            tuning=vendor.tuning,
            rules_field="int8_prefill",
            shapes=shapes,
            space=space,
            spill_key=lambda _m, c: c,
            prod_cfg=lambda arch, avg_m: match_int8_prefill_config(arch.int8_prefill, avg_m=avg_m),
            build_rules=build_int8_prefill_rules,
            candidate_rule=lambda avg_m, cfg: Int8PrefillRule(max_avg_m=avg_m, cfg=cfg),
            prepare=_prepare,
        )
    )


def make_trellis_gluon_prepare[ArchT, BackendT: MoEBackend, CfgT](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    build_probe_rules: Callable[[tuple[bool, int], CfgT], object],
    workloads_for_shape: Callable[[tuple[bool, int]], tuple[MoEWorkloadSpec, ...]],
    spill_avg_m: int,
    seed_spill: int,
) -> Callable[[torch.device, AcceleratorTarget], StageHarness[tuple[bool, int], CfgT]]:
    """Return a ``prepare(dev, target)`` closure for ``moe.trellis_gluon``."""

    def _prepare(
        dev: torch.device, target: AcceleratorTarget
    ) -> StageHarness[tuple[bool, int], CfgT]:
        make_be = vendor.rules_backend(target, "trellis_gluon", build_probe_rules)
        spill_by_flag = {
            flag: (workloads_for_shape((flag, spill_avg_m))[0],) for flag in (True, False)
        }
        return build_shaped_workload_harness(
            target,
            workloads=workloads_for_shape,
            spill_workloads=lambda shape, _cfg: spill_by_flag[shape[0]],
            make_be=make_be,
            make_fixture=lambda spec, seed: make_moe_fixture(dev, spec, seed=seed),
            run_fixture=run_moe_fixture,
            seed_base=400,
            runner_seed=lambda shape, _spec, idx: 400 + int(shape[0]) * 100 + shape[1] + idx,
            spill_seed=lambda spec: seed_spill + int(spec.block_size == 256),
        )

    return _prepare


def make_moe_field_prepare[ArchT, BackendT: MoEBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    patch_field: str,
    *,
    workloads: tuple[MoEWorkloadSpec, ...],
    spill_workloads: tuple[MoEWorkloadSpec, ...],
    seed_base: int = 100,
) -> Callable[[torch.device, AcceleratorTarget], StageHarness[str, Any]]:
    """Return a ``prepare(dev, target)`` closure for a single-shape MoE ``patch_field`` stage."""
    return vendor.prepare_field(
        patch_field,
        lambda dev, target, make_be: build_workload_stage_harness(
            target,
            workloads=workloads,
            spill_workloads=spill_workloads,
            make_be=make_be,
            make_fixture=lambda spec, seed: make_moe_fixture(dev, spec, seed=seed),
            run_fixture=run_moe_fixture,
            seed_base=seed_base,
        ),
    )


def register_epilogue_stage[ArchT, BackendT: MoEBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    description: str,
) -> StageDefinition[str, EpilogueConfig]:
    """Register the shared ``moe.epilogue`` stage for one accelerator vendor."""
    return vendor.register_field_stage(
        stage_id="moe.epilogue",
        description=description,
        patch_field="epilogue",
        space=_EPILOGUE_SPACE,
        prepare=make_moe_field_prepare(
            vendor,
            "epilogue",
            workloads=_EPILOGUE_WORKLOADS,
            spill_workloads=_EPILOGUE_SPILL_SPECS,
            seed_base=500,
        ),
    )


def register_trellis_scratch_stage[ArchT, BackendT: MoEBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    description: str,
    extra_workloads: tuple[MoEWorkloadSpec, ...] = (),
) -> StageDefinition[str, int]:
    """Register the shared ``moe.trellis_scratch_bytes`` stage for one accelerator vendor."""
    return vendor.register_field_stage(
        stage_id="moe.trellis_scratch_bytes",
        description=description,
        patch_field="trellis_scratch_bytes",
        space=_TRELLIS_SCRATCH_SPACE,
        spill_key=lambda _s, _v: True,
        prepare=make_moe_field_prepare(
            vendor,
            "trellis_scratch_bytes",
            workloads=(*_TRELLIS_SCRATCH_BASE_WORKLOADS, *extra_workloads),
            spill_workloads=(_TRELLIS_SCRATCH_BASE_WORKLOADS[0],),
            seed_base=550,
        ),
    )


__all__ = [
    "INT8_PREFILL_BLOCK_M_GUARD",
    "MoEFixture",
    "MoEWorkloadSpec",
    "build_int8_prefill_rules",
    "make_moe_field_prepare",
    "make_moe_fixture",
    "make_trellis_gluon_operands",
    "make_trellis_gluon_prepare",
    "register_epilogue_stage",
    "register_int8_prefill_stage",
    "register_trellis_scratch_stage",
    "run_moe_fixture",
]
