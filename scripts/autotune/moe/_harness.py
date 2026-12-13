"""Shared synthetic GPU workload builders and runners for MoE FFN autotuning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe import dispatch as moe_dispatch
from piper_kernels.ops._moe._tuning import (
    EpilogueConfig,
    Int8PrefillConfig,
    Int8PrefillRule,
)
from piper_kernels.ops._moe.contracts import MoEBackend, MoEOperands, MoEWeightOperands
from piper_kernels.ops._moe.kernels import (
    int8_moe_activate_quant_kernel,
    moe_m1_weighted_reduce_kernel,
)
from piper_kernels.weights.trellis import TrellisLayout

from ..engine import (
    CandidateFamily,
    StageHarness,
    StageReport,
    compress_rules,
    triton_spills,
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
    activation: str = "swiglu"
    dtype: torch.dtype = torch.bfloat16


@dataclass(frozen=True, slots=True)
class MoEFixture:
    """Pre-allocated deterministic GPU tensors wrapped in ``MoEOperands``."""

    spec: MoEWorkloadSpec
    operands: MoEOperands


EPILOGUE_SPACE: tuple[CandidateFamily[EpilogueConfig], ...] = (
    CandidateFamily(
        EpilogueConfig,
        axes={
            "weighted_reduce_prefill_warps": (2, 4, 8),
            "activate_prefill_narrow_warps": (2, 4),
            "trellis_prefill_scratch_bytes": (
                16 * 1024 * 1024,
                32 * 1024 * 1024,
                64 * 1024 * 1024,
            ),
        },
    ),
)

EPILOGUE_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=128,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=2,
        weight_kind="convrot_int8",
    ),
    MoEWorkloadSpec(
        rows=512,
        num_slots=8,
        hidden_size=4096,
        intermediate_size=2048,
        top_k=8,
        weight_kind="convrot_trellis",
        block_size=256,
    ),
)

EPILOGUE_SPILL_SPECS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=64,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=1024,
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
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    blocks_per_row = in_features // block_size
    bytes_per_block = TrellisLayout.from_code_bits(block_size, 4.0).bytes_per_block
    bytes_per_row = blocks_per_row * bytes_per_block
    bytes_per_slot = out_features * bytes_per_row
    total_bytes = num_slots * bytes_per_slot
    qdata = torch.randint(0, 256, (total_bytes,), generator=gen, device=dev, dtype=torch.uint8)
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
    row_offsets = (
        (torch.arange(out_features + 1, device=dev, dtype=torch.int32) * bytes_per_row)
        .unsqueeze(0)
        .expand(num_slots, -1)
        .contiguous()
    )
    slot_offsets = torch.arange(num_slots, device=dev, dtype=torch.int64) * bytes_per_slot
    return qdata, block_scales, scale, row_offsets, slot_offsets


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
    gate_up_out = spec.intermediate_size * (2 if spec.activation in ("swiglu", "geglu") else 1)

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
            activation_fn=spec.activation,
        )
    elif spec.weight_kind == "convrot_trellis":
        gu_q, gu_bs, gu_s, gu_ro, gu_so = _make_trellis_projection_tensors(
            dev,
            num_slots=spec.num_slots,
            out_features=gate_up_out,
            in_features=spec.hidden_size,
            block_size=spec.block_size,
            gen=gen,
        )
        dn_q, dn_bs, dn_s, dn_ro, dn_so = _make_trellis_projection_tensors(
            dev,
            num_slots=spec.num_slots,
            out_features=spec.hidden_size,
            in_features=spec.intermediate_size,
            block_size=spec.block_size,
            gen=gen,
        )
        weights = MoEWeightOperands(
            gate_up_qdata=gu_q,
            gate_up_scale=gu_s,
            down_qdata=dn_q,
            down_scale=dn_s,
            group_size=spec.group_size,
            activation_fn=spec.activation,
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


def build_moe_stage_harness[CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    workloads: tuple[MoEWorkloadSpec, ...],
    spill_pairs: tuple[tuple[object, tuple[MoEWorkloadSpec, ...]], ...],
    make_be: Callable[[CfgT], MoEBackend],
    seed_base: int = 100,
    include_amd_sgpr: bool = False,
) -> StageHarness[str, CfgT]:
    """Build a single-shape ``StageHarness`` executing end-to-end MoE FFN runners and probes."""
    del target
    spill_fixtures = [
        (
            kernel,
            tuple(
                make_moe_fixture(dev, spec, seed=seed_base + 500 + ki * 17 + si)
                for si, spec in enumerate(specs)
            ),
        )
        for ki, (kernel, specs) in enumerate(spill_pairs)
    ]

    def spills(_shape: str, cfg: CfgT) -> int:
        be = make_be(cfg)
        total = 0
        for kernel, fixtures in spill_fixtures:
            probes: list[Callable[[], object]] = [
                lambda f=fix, b=be: moe_dispatch.run_moe_ffn(f.operands, backend=b)
                for fix in fixtures
            ]
            total += triton_spills(kernel, probes, include_amd_sgpr=include_amd_sgpr)
        return total

    def runners(_shape: str) -> list[Callable[[CfgT], torch.Tensor]]:
        return [
            make_moe_runner(make_be, make_moe_fixture(dev, spec, seed=seed_base + idx))
            for idx, spec in enumerate(workloads)
        ]

    return StageHarness(runners=runners, spills=spills)


def build_epilogue_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[EpilogueConfig], MoEBackend],
    include_amd_sgpr: bool = False,
) -> StageHarness[str, EpilogueConfig]:
    """Build the shared ``moe.epilogue`` harness probing weighted-reduce and activate-quant."""
    return build_moe_stage_harness(
        dev,
        target,
        workloads=EPILOGUE_WORKLOADS,
        spill_pairs=(
            (moe_m1_weighted_reduce_kernel, EPILOGUE_SPILL_SPECS),
            (int8_moe_activate_quant_kernel, EPILOGUE_SPILL_SPECS),
        ),
        make_be=make_be,
        seed_base=500,
        include_amd_sgpr=include_amd_sgpr,
    )


__all__ = [
    "EPILOGUE_SPACE",
    "EPILOGUE_SPILL_SPECS",
    "EPILOGUE_WORKLOADS",
    "MoEFixture",
    "MoEWorkloadSpec",
    "build_epilogue_harness",
    "build_int8_prefill_rules",
    "build_moe_stage_harness",
    "make_moe_fixture",
    "make_moe_runner",
]
