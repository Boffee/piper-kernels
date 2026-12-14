"""Shared synthetic GPU workload builders and runners for MoE FFN autotuning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from piper_kernels._input_activations import InputActivation
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe import dispatch as moe_dispatch
from piper_kernels.ops._moe._tuning import (
    EpilogueConfig,
    Int8PrefillConfig,
    Int8PrefillRule,
    match_int8_prefill_config,
)
from piper_kernels.ops._moe.contracts import MoEBackend, MoEOperands, MoEWeightOperands
from piper_kernels.ops._moe.kernels import (
    moe_int8_activate_quant_kernel,
    moe_int8_grouped_gemm_kernel,
    moe_m1_weighted_reduce_kernel,
)
from piper_kernels.weights import ConvRotTrellisTensor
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
    build_workload_stage_harness,
    compress_rules,
    max_kernel_spills,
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
    group_size: int,
    dtype: torch.dtype,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    blocks_per_row = in_features // block_size
    bytes_per_block = TrellisLayout.from_code_bits(block_size, 4.0).bytes_per_block
    bytes_per_row = blocks_per_row * bytes_per_block
    bitstreams_3d = torch.randint(
        0,
        256,
        (num_slots, out_features, bytes_per_row),
        generator=gen,
        device=dev,
        dtype=torch.uint8,
    )
    block_scales = torch.randint(
        1,
        64,
        (num_slots, out_features, blocks_per_row),
        generator=gen,
        device=dev,
        dtype=torch.uint8,
    )
    scale = (
        torch.rand((num_slots, out_features, 1), generator=gen, device=dev, dtype=torch.float32)
        * 0.002
        + 0.0003
    ) / max(1.0, (in_features / 256.0) ** 0.5)
    weight = ConvRotTrellisTensor.from_quantized(
        bitstreams_3d,
        block_scales,
        scale,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
    )
    assert weight.row_offsets is not None
    assert weight.slot_offsets is not None
    return (
        weight.bitstreams,
        weight.block_scales,
        weight.scale.squeeze(2),
        weight.row_offsets,
        weight.slot_offsets,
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
            activation_fn=spec.activation_fn,
        )
    elif spec.weight_kind == "convrot_trellis":
        gu_q, gu_bs, gu_s, gu_ro, gu_so = _make_trellis_projection_tensors(
            dev,
            num_slots=spec.num_slots,
            out_features=gate_up_out,
            in_features=spec.hidden_size,
            block_size=spec.block_size,
            group_size=spec.group_size,
            dtype=spec.dtype,
            gen=gen,
        )
        dn_q, dn_bs, dn_s, dn_ro, dn_so = _make_trellis_projection_tensors(
            dev,
            num_slots=spec.num_slots,
            out_features=spec.hidden_size,
            in_features=spec.intermediate_size,
            block_size=spec.block_size,
            group_size=spec.group_size,
            dtype=spec.dtype,
            gen=gen,
        )
        weights = MoEWeightOperands(
            gate_up_qdata=gu_q,
            gate_up_scale=gu_s,
            down_qdata=dn_q,
            down_scale=dn_s,
            group_size=spec.group_size,
            activation_fn=spec.activation_fn,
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


def make_moe_runner[CfgT](
    make_be: Callable[[CfgT], MoEBackend],
    fixture: MoEFixture,
) -> Callable[[CfgT], torch.Tensor]:
    """Return a timed runner calling ``moe_dispatch.run_moe_ffn`` with a patched backend."""

    def _run(cfg: CfgT) -> torch.Tensor:
        return moe_dispatch.run_moe_ffn(fixture.operands, backend=make_be(cfg))

    return _run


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
        spill_fix = make_moe_fixture(dev, _int8_prefill_workloads(spill_avg_m)[0], seed=seed_spill)

        def spills(_avg_m: int, cfg: Int8PrefillConfig) -> int:
            be = make_be(cfg)
            return max_kernel_spills(
                target,
                [
                    (
                        moe_int8_grouped_gemm_kernel,
                        [lambda: moe_dispatch.run_moe_ffn(spill_fix.operands, backend=be)],
                    )
                ],
            )

        def runners(avg_m: int) -> list[Callable[[Int8PrefillConfig], torch.Tensor]]:
            return [
                make_moe_runner(make_be, make_moe_fixture(dev, spec, seed=100 + avg_m + idx))
                for idx, spec in enumerate(_int8_prefill_workloads(avg_m))
            ]

        return StageHarness(runners=runners, spills=spills)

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
    kernel: object,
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
        spill_fixtures = {
            flag: make_moe_fixture(
                dev, workloads_for_shape((flag, spill_avg_m))[0], seed=seed_spill + int(flag)
            )
            for flag in (True, False)
        }

        def spills(shape: tuple[bool, int], cfg: CfgT) -> int:
            be = make_be(shape, cfg)
            fix = spill_fixtures[shape[0]]
            return max_kernel_spills(
                target,
                [(kernel, [lambda: moe_dispatch.run_moe_ffn(fix.operands, backend=be)])],
            )

        def runners(shape: tuple[bool, int]) -> list[Callable[[CfgT], torch.Tensor]]:
            return [
                make_moe_runner(
                    lambda cfg, s=shape: make_be(s, cfg),
                    make_moe_fixture(dev, spec, seed=400 + int(shape[0]) * 100 + shape[1] + idx),
                )
                for idx, spec in enumerate(workloads_for_shape(shape))
            ]

        return StageHarness(runners=runners, spills=spills)

    return _prepare


def make_moe_field_prepare[ArchT, BackendT: MoEBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    patch_field: str,
    *,
    workloads: tuple[MoEWorkloadSpec, ...],
    spill_pairs: tuple[tuple[object, tuple[MoEWorkloadSpec, ...]], ...],
    seed_base: int = 100,
) -> Callable[[torch.device, AcceleratorTarget], StageHarness[str, Any]]:
    """Return a ``prepare(dev, target)`` closure for a single-shape MoE ``patch_field`` stage."""
    return vendor.prepare_field(
        patch_field,
        lambda dev, target, make_be: build_workload_stage_harness(
            target,
            workloads=workloads,
            spill_pairs=spill_pairs,
            make_be=make_be,
            make_fixture=lambda spec, seed: make_moe_fixture(dev, spec, seed=seed),
            run_fixture=lambda fix, be: moe_dispatch.run_moe_ffn(fix.operands, backend=be),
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
            spill_pairs=(
                (moe_m1_weighted_reduce_kernel, _EPILOGUE_SPILL_SPECS),
                (moe_int8_activate_quant_kernel, _EPILOGUE_SPILL_SPECS),
            ),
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
            spill_pairs=((moe_int8_grouped_gemm_kernel, (_TRELLIS_SCRATCH_BASE_WORKLOADS[0],)),),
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
    "make_moe_runner",
    "make_trellis_gluon_prepare",
    "register_epilogue_stage",
    "register_int8_prefill_stage",
    "register_trellis_scratch_stage",
]
