"""NVIDIA SM8x/SM12x Model C autotuning stage definitions for ``prepare_attention_qkv``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache, partial

import torch

from piper_kernels._triton.targets import AcceleratorTarget, device_sm_count
from piper_kernels.attention._qkv_prepare._nvidia import backend as nv_backend
from piper_kernels.attention._qkv_prepare._nvidia import tuning as nv_tuning
from piper_kernels.attention._qkv_prepare.contracts import QKVPreparePlan
from piper_kernels.attention._qkv_prepare.dispatch import launch_prepare_attention_qkv
from piper_kernels.attention._qkv_prepare.kernels import qkv_prepare_kernel

from ..engine import (
    StageDefinition,
    StageHarness,
    compress_crossover_threshold,
    max_kernel_spills,
    pdl_toggle_space,
    register_stage,
    resolve_prod_tuning,
)
from ._harness import (
    HEAD_DIMS,
    TOKEN_TIERS,
    QkvFixture,
    make_qkv_fixture,
    qkv_workloads,
    register_prepare_stage,
)


def _prepare_nv_pdl(dev: torch.device, target: AcceleratorTarget) -> StageHarness[int, bool]:
    resolve_prod_tuning(nv_tuning.resolve_arch_tuning, target)
    sms = device_sm_count(dev)

    @cache
    def _spill_fixture(
        tokens: int, q_heads: int, kv_heads: int, head_dim: int, rope_dim: int
    ) -> QkvFixture:
        return make_qkv_fixture(
            dev,
            tokens=tokens,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            rope_dim=rope_dim,
            seed=900 + tokens + head_dim + rope_dim,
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
                        num_sms=sms,
                    ),
                    use_pdl=use_pdl,
                ),
            )
            for head_dim in HEAD_DIMS
            for qh, kvh, rope_dim in qkv_workloads(head_dim)
        ]
        return max_kernel_spills(target, ((qkv_prepare_kernel, probes),))

    def _run_one(
        fix: QkvFixture,
        plan_base: QKVPreparePlan,
        prod_a: torch.Tensor,
        prod_b: torch.Tensor,
        prod_out: torch.Tensor,
        use_pdl: bool,
    ) -> torch.Tensor:
        # Run a lightweight BF16 projection ahead of qkv_prepare_kernel so SM120 PDL
        # measures real producer-tail -> consumer-prologue overlap rather than a solo launch.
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
                    num_sms=sms,
                ),
                prod_a,
                prod_b,
                prod_out,
            )
            for head_dim in HEAD_DIMS
            for idx, (qh, kvh, rope_dim) in enumerate(qkv_workloads(head_dim))
        ]

    return StageHarness(runners=runners, spills=spills)


PREPARE = register_prepare_stage(
    backends=("cuda",),
    description=(
        "Tune NVIDIA SM8x/SM12x prepare_attention_qkv (num_warps, tokens_per_cta) rules "
        "across head_dim 64..1024 and token counts 1..4096."
    ),
    tuning=nv_tuning,
    resolve_arch_tuning=nv_tuning.resolve_arch_tuning,
    pdl_max_tokens=lambda prod: prod.prepare.pdl_max_tokens,
)

PREPARE_PDL = register_stage(
    StageDefinition[int, bool](
        stage_id="qkv_prepare.prepare_pdl",
        backends=("cuda",),
        description="Tune NVIDIA prepare.pdl_max_tokens crossover across token counts 1..4096.",
        tuning=nv_tuning,
        patch_field="prepare",
        shapes=TOKEN_TIERS,
        space=pdl_toggle_space(),
        spill_key=lambda tok, use_pdl: (tok, use_pdl),
        prod_cfg=lambda arch, tok: 0 < tok <= arch.prepare.pdl_max_tokens,
        build_patch=lambda rep: {
            "pdl_max_tokens": compress_crossover_threshold(rep.results, key=int)
        },
        candidate_patch=lambda tok, use_pdl: {"pdl_max_tokens": tok if use_pdl else 0},
        prepare=_prepare_nv_pdl,
        coarse_anchor_only=False,
        use_cuda_graph=True,
    )
)

__all__ = ["PREPARE", "PREPARE_PDL"]
