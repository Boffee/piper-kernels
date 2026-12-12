"""NVIDIA SM8x/SM12x Model C autotuning stage definitions for ``prepare_attention_qkv``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget, device_sm_count
from piper_kernels.attention._qkv_prepare._nvidia import backend as nv_backend
from piper_kernels.attention._qkv_prepare._nvidia import tuning as nv_tuning
from piper_kernels.attention._qkv_prepare._tuning import (
    PrepareConfig,
    PrepareRule,
    match_prepare_config,
)
from piper_kernels.attention._qkv_prepare.contracts import QKVPreparePlan
from piper_kernels.attention._qkv_prepare.dispatch import launch_prepare_attention_qkv
from piper_kernels.attention._qkv_prepare.kernels import prepare_attention_qkv_kernel

from ..engine import (
    FixedCandidate,
    Guard,
    StageDefinition,
    StageHarness,
    compress_crossover_threshold,
    register_stage,
    triton_spills,
)
from ._harness import (
    HEAD_DIMS,
    PREPARE_SPACE,
    QKV_PREPARE_SHAPES,
    TOKEN_TIERS,
    QkvFixture,
    build_prepare_harness,
    build_prepare_rules,
    make_qkv_fixture,
    qkv_workloads,
)


def _prepare_nv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], PrepareConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    return build_prepare_harness(dev, target, pdl_max_tokens=prod.prepare.pdl_max_tokens)


def _prepare_nv_pdl(dev: torch.device, target: AcceleratorTarget) -> StageHarness[int, bool]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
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
        probes: list[Callable[[], object]] = []
        for head_dim in HEAD_DIMS:
            for qh, kvh, rope_dim in qkv_workloads(head_dim):
                plan = replace(
                    nv_backend.BACKEND.select_plan(
                        target,
                        total_tokens=tokens,
                        total_heads=qh + 2 * kvh,
                        head_dim=head_dim,
                        num_sms=sms,
                    ),
                    use_pdl=use_pdl,
                )
                fix = _spill_fixture(tokens, qh, kvh, head_dim, rope_dim)
                probes.append(lambda f=fix, p=plan: launch_prepare_attention_qkv(f.operands, p))
        return triton_spills(prepare_attention_qkv_kernel, probes)

    def runners(tokens: int) -> list[Callable[[bool], torch.Tensor]]:
        out: list[Callable[[bool], torch.Tensor]] = []
        for head_dim in HEAD_DIMS:
            for idx, (qh, kvh, rope_dim) in enumerate(qkv_workloads(head_dim)):
                fix = make_qkv_fixture(
                    dev,
                    tokens=tokens,
                    q_heads=qh,
                    kv_heads=kvh,
                    head_dim=head_dim,
                    rope_dim=rope_dim,
                    seed=300 + tokens + head_dim + idx,
                )
                base_plan = nv_backend.BACKEND.select_plan(
                    target,
                    total_tokens=tokens,
                    total_heads=qh + 2 * kvh,
                    head_dim=head_dim,
                    num_sms=sms,
                )

                def _make_runner(
                    f: QkvFixture = fix, plan_base: QKVPreparePlan = base_plan
                ) -> Callable[[bool], torch.Tensor]:
                    def _run(use_pdl: bool) -> torch.Tensor:
                        launch_prepare_attention_qkv(
                            f.operands, replace(plan_base, use_pdl=use_pdl)
                        )
                        return f.operands.q_out

                    return _run

                out.append(_make_runner())
        return out

    return StageHarness(runners=runners, spills=spills)


PREPARE = register_stage(
    StageDefinition[tuple[int, int], PrepareConfig](
        stage_id="qkv_prepare.prepare",
        backends=("cuda",),
        description=(
            "Tune NVIDIA SM8x/SM12x prepare_attention_qkv (num_warps, tokens_per_cta) rules "
            "across head_dim 64..1024 and token counts 1..4096."
        ),
        tuning=nv_tuning,
        rules_field="prepare",
        shapes=QKV_PREPARE_SHAPES,
        space=PREPARE_SPACE,
        spill_key=lambda s, c: (s[0], c.num_warps, c.tokens_per_cta == 1),
        prod_cfg=lambda arch, s: match_prepare_config(
            arch.prepare.rules, head_dim=s[0], total_tokens=s[1]
        ),
        build_rules=build_prepare_rules,
        candidate_rule=lambda s, c: PrepareRule(max_head_dim=s[0], max_tokens=s[1], cfg=c),
        prepare=_prepare_nv,
        coarse_anchor_only=False,
    )
)

PREPARE_PDL = register_stage(
    StageDefinition[int, bool](
        stage_id="qkv_prepare.prepare_pdl",
        backends=("cuda",),
        description="Tune NVIDIA prepare.pdl_max_tokens crossover across token counts 1..4096.",
        tuning=nv_tuning,
        patch_field="prepare",
        shapes=TOKEN_TIERS,
        space=(
            FixedCandidate(False, reason="standard launch (PDL disabled)"),
            FixedCandidate(
                True,
                reason="PDL gdc_wait + gdc_launch_dependents",
                when=Guard("requires hardware PDL support", lambda t, _s: t.supports_pdl),
            ),
        ),
        spill_key=lambda tok, use_pdl: (tok, use_pdl),
        prod_cfg=lambda arch, tok: 0 < tok <= arch.prepare.pdl_max_tokens,
        build_patch=lambda rep: {
            "pdl_max_tokens": compress_crossover_threshold(rep.results, key=int)
        },
        candidate_patch=lambda tok, use_pdl: {"pdl_max_tokens": tok if use_pdl else 0},
        prepare=_prepare_nv_pdl,
        coarse_anchor_only=False,
    )
)

__all__ = ["PREPARE", "PREPARE_PDL"]
