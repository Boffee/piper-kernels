"""NVIDIA SM8x/SM12x V2 autotune stages for ``prepare_attention_qkv``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache, partial

import torch

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels.attention._qkv_prepare._nvidia import backend as nv_backend
from piper_kernels.attention._qkv_prepare._nvidia import tuning as nv_tuning
from piper_kernels.attention._qkv_prepare.contracts import QKVPreparePlan
from piper_kernels.attention._qkv_prepare.dispatch import launch_prepare_attention_qkv

from .._v2 import prepare_trait_field, register_threshold_stage, register_trait_stage
from ..engine import StageHarness, all_launched_spills, resolve_prod_tuning
from ._harness import (
    HEAD_DIMS,
    QkvFixture,
    build_prepare_trait_harness,
    make_qkv_fixture,
    qkv_workloads,
)

_prepare_nv_trait = prepare_trait_field(
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
    stage_field="prepare",
    build_harness=lambda dev, target, make_be: build_prepare_trait_harness(
        dev,
        target,
        make_be,
        pdl_max_tokens=resolve_prod_tuning(
            nv_tuning.resolve_arch_tuning, target
        ).pdl_max_tokens.limit,
    ),
)


def _prepare_nv_pdl(dev: torch.device, target: AcceleratorTarget) -> StageHarness[int, bool]:
    resolve_prod_tuning(nv_tuning.resolve_arch_tuning, target)
    mps = device_multiprocessor_count(dev)

    @cache
    def _spill_fixture(
        tokens: int, q_heads: int, kv_heads: int, head_dim: int, rope_dim: int | None
    ) -> QkvFixture:
        return make_qkv_fixture(
            dev,
            tokens=tokens,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            rope_dim=rope_dim,
            seed=900 + tokens + head_dim + (rope_dim or 0),
        )

    def spills(tokens: int, use_pdl: bool) -> int:
        probes = [
            partial(
                launch_prepare_attention_qkv,
                _spill_fixture(tokens, qh, kvh, head_dim, rope_dim).operands,
                replace(
                    nv_backend.BACKEND.select_plan(
                        target,
                        total_tokens=tokens,
                        total_heads=qh + 2 * kvh,
                        head_dim=head_dim,
                        num_multiprocessors=mps,
                    ),
                    use_pdl=use_pdl,
                ),
            )
            for head_dim in HEAD_DIMS
            for qh, kvh, rope_dim in qkv_workloads(head_dim)
        ]
        return all_launched_spills(target, probes)

    def _run_one(
        fix: QkvFixture,
        plan_base: QKVPreparePlan,
        prod_a: torch.Tensor,
        prod_b: torch.Tensor,
        prod_out: torch.Tensor,
        use_pdl: bool,
    ) -> torch.Tensor:
        torch.mm(prod_a, prod_b, out=prod_out)
        launch_prepare_attention_qkv(fix.operands, replace(plan_base, use_pdl=use_pdl))
        return fix.operands.q_out

    def runners(tokens: int) -> list[Callable[[bool], torch.Tensor]]:
        gen = torch.Generator(device=dev).manual_seed(299 + tokens)
        prod_a = torch.randn((tokens, 256), generator=gen, device=dev, dtype=torch.bfloat16)
        prod_b = torch.randn((256, 256), generator=gen, device=dev, dtype=torch.bfloat16)
        prod_out = torch.empty((tokens, 256), device=dev, dtype=torch.bfloat16)
        return [
            partial(
                _run_one,
                make_qkv_fixture(
                    dev,
                    tokens=tokens,
                    q_heads=qh,
                    kv_heads=kvh,
                    head_dim=head_dim,
                    rope_dim=rope_dim,
                    seed=300 + tokens + head_dim + idx,
                ),
                nv_backend.BACKEND.select_plan(
                    target,
                    total_tokens=tokens,
                    total_heads=qh + 2 * kvh,
                    head_dim=head_dim,
                    num_multiprocessors=mps,
                ),
                prod_a,
                prod_b,
                prod_out,
            )
            for head_dim in HEAD_DIMS
            for idx, (qh, kvh, rope_dim) in enumerate(qkv_workloads(head_dim))
        ]

    return StageHarness(runners=runners, spills=spills)


PREPARE = register_trait_stage(
    stage_id="qkv_prepare.prepare",
    backends=("cuda",),
    description=(
        "Tune NVIDIA SM8x/SM12x prepare_attention_qkv TraitTable[BlockConfig] across "
        "head_dim buckets 64..1024."
    ),
    tuning=nv_tuning,
    stage_field="prepare",
    prepare=_prepare_nv_trait,
)

PDL_MAX_TOKENS = register_threshold_stage(
    stage_id="qkv_prepare.pdl_max_tokens",
    backends=("cuda",),
    description="Tune NVIDIA Blackwell PDL DispatchThreshold across token counts 1..4096.",
    tuning=nv_tuning,
    stage_field="pdl_max_tokens",
    prepare=_prepare_nv_pdl,
    enable_reason="PDL gdc_wait + gdc_launch_dependents",
    disable_reason="standard launch (PDL disabled)",
)

__all__ = ["PDL_MAX_TOKENS", "PREPARE"]
