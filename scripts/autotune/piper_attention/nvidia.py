"""NVIDIA SM8x/SM12x Model C autotuning stage definitions for dense Piper Attention."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from typing import cast

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._nvidia import launch as nv_launch
from piper_kernels.attention._piper._nvidia import tuning as nv_tuning
from piper_kernels.attention._piper._tuning import HEAD_DIM_VALUES
from piper_kernels.attention._piper.contracts import (
    WINDOW_MODES,
    NvidiaKernelVariant,
    PiperAttentionExecutionPlan,
    PreparedContextOperands,
    PreparedQueryOperands,
    WindowMode,
)

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    register_stage,
    resolve_prod_tuning,
)
from ._harness import (
    AttentionFixture,
    build_attention_harness,
    make_attention_fixture,
)

type NvidiaAttentionShape = tuple[int, WindowMode, bool]

NVIDIA_ATTENTION_SHAPES: tuple[NvidiaAttentionShape, ...] = tuple(
    (head_dim, window_mode, quantized_query)
    for head_dim in HEAD_DIM_VALUES
    for window_mode in WINDOW_MODES
    for quantized_query in (False, True)
)

_D256_STAGE_GUARD = Guard(
    "D=256 fits 99 KB SMEM with num_stages=2 only",
    lambda _t, s, c: s[0] != 256 or c.num_stages == 2,
)
_SM12X_WS_GUARD = Guard(
    "SM12x TMA warp_specialize requires sm120/sm121",
    lambda t, _s: t.architecture in ("sm120", "sm121"),
)

NVIDIA_ATTENTION_SPACE = (
    CandidateFamily(
        nv_tuning.NvidiaAttentionConfig,
        axes={
            "kernel": "sync",
            "block_m": (64, 128),
            "num_stages": (2, 3),
            "max_registers": Refine((None, 168, 200, 232, 240), coarse=None),
        },
        where=(_D256_STAGE_GUARD,),
        name="NvidiaAttentionConfig[sync]",
    ),
    CandidateFamily(
        nv_tuning.NvidiaAttentionConfig,
        axes={
            "kernel": "ws",
            "block_m": 128,
            "num_stages": (2, 3),
            "max_registers": None,
        },
        when=_SM12X_WS_GUARD,
        where=(_D256_STAGE_GUARD,),
        name="NvidiaAttentionConfig[ws]",
    ),
)


def build_nvidia_attention_rules(
    report: StageReport[NvidiaAttentionShape, nv_tuning.NvidiaAttentionConfig],
) -> tuple[nv_tuning.NvidiaAttentionRule, ...]:
    """Compress all ``(head_dim, window_mode, quantized_query)`` winners losslessly."""
    winners = {res.shape: res.winner for res in report.results}
    rules: list[nv_tuning.NvidiaAttentionRule] = []
    for head_dim in HEAD_DIM_VALUES:
        dim_cfgs = [winners[(head_dim, wm, qq)] for wm in WINDOW_MODES for qq in (False, True)]
        if len(set(dim_cfgs)) == 1:
            rules.append(nv_tuning.NvidiaAttentionRule(head_dim=head_dim, cfg=dim_cfgs[0]))
            continue
        if all(
            winners[(head_dim, wm, False)] == winners[(head_dim, wm, True)] for wm in WINDOW_MODES
        ):
            wm_winners = [(wm, winners[(head_dim, wm, False)]) for wm in WINDOW_MODES]
            counts = Counter(cfg for _, cfg in wm_winners)
            default_cfg = max((cfg for _, cfg in wm_winners), key=lambda c: counts[c])
            for wm, cfg in wm_winners:
                if cfg != default_cfg:
                    rules.append(
                        nv_tuning.NvidiaAttentionRule(
                            head_dim=head_dim,
                            window_mode=wm,
                            cfg=cfg,
                        )
                    )
            rules.append(nv_tuning.NvidiaAttentionRule(head_dim=head_dim, cfg=default_cfg))
            continue
        for qq in (False, True):
            wm_winners = [(wm, winners[(head_dim, wm, qq)]) for wm in WINDOW_MODES]
            counts = Counter(cfg for _, cfg in wm_winners)
            default_cfg = max(
                (cfg for _, cfg in wm_winners),
                key=lambda c: counts[c],
            )
            for wm, cfg in wm_winners:
                if cfg != default_cfg:
                    rules.append(
                        nv_tuning.NvidiaAttentionRule(
                            head_dim=head_dim,
                            window_mode=wm,
                            quantized_query=qq,
                            cfg=cfg,
                        )
                    )
            rules.append(
                nv_tuning.NvidiaAttentionRule(
                    head_dim=head_dim,
                    quantized_query=qq,
                    cfg=default_cfg,
                )
            )
    return tuple(rules)


def _plan_from_cfg(cfg: nv_tuning.NvidiaAttentionConfig) -> PiperAttentionExecutionPlan:
    return PiperAttentionExecutionPlan(
        block_m=cfg.block_m,
        kernel=cast(NvidiaKernelVariant, cfg.kernel),
        num_stages=cfg.num_stages,
        max_registers=cfg.max_registers,
    )


def _prepare_nvidia_context(fix: AttentionFixture) -> PreparedContextOperands:
    wl = fix.workload
    return nv_launch.prepare_context(
        fix.key_bhsd,
        fix.value_bhsd,
        is_causal=wl.is_causal,
        execution_plan=PiperAttentionExecutionPlan(block_m=64),
        window_left=wl.window_left,
        window_right=wl.window_right,
    )


def _prepare_nvidia_attention(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[NvidiaAttentionShape, nv_tuning.NvidiaAttentionConfig]:
    resolve_prod_tuning(nv_tuning.resolve_arch_tuning, target)
    spill_ctx_cache: dict[tuple[int, WindowMode], PreparedContextOperands] = {}
    spill_q_cache: dict[tuple[int, WindowMode], PreparedQueryOperands] = {}

    def _make_spill_launcher(
        shape: NvidiaAttentionShape,
        cfg: nv_tuning.NvidiaAttentionConfig,
        get_fixture: Callable[[int, WindowMode], AttentionFixture],
    ) -> Callable[[torch.Tensor, torch.Tensor | None], object]:
        key = (shape[0], shape[1])
        if key not in spill_ctx_cache:
            spill_ctx_cache[key] = _prepare_nvidia_context(get_fixture(*key))
        if key not in spill_q_cache:
            fix = get_fixture(*key)
            spill_q_cache[key] = nv_launch.prepare_query(
                fix.query_bhsd,
                fix.scale,
                execution_plan=PiperAttentionExecutionPlan(block_m=64),
            )
        ctx = replace(spill_ctx_cache[key], execution_plan=_plan_from_cfg(cfg))
        pq = spill_q_cache[key]
        return lambda out, lse: nv_launch.launch_attention_into(ctx, pq, out, lse=lse)

    def _make_runner(
        shape: NvidiaAttentionShape,
        fix: AttentionFixture,
        output: torch.Tensor,
    ) -> Callable[[nv_tuning.NvidiaAttentionConfig], torch.Tensor]:
        quantized_query = shape[2]
        base_ctx = _prepare_nvidia_context(fix)
        prequant_query = (
            nv_launch.prepare_query(
                fix.query_bhsd,
                fix.scale,
                execution_plan=PiperAttentionExecutionPlan(block_m=64),
            )
            if quantized_query
            else None
        )

        def _run(cfg: nv_tuning.NvidiaAttentionConfig) -> torch.Tensor:
            plan = _plan_from_cfg(cfg)
            ctx = replace(base_ctx, execution_plan=plan)
            pq = (
                prequant_query
                if prequant_query is not None
                else nv_launch.prepare_query(fix.query_bhsd, fix.scale, execution_plan=plan)
            )
            return nv_launch.launch_attention_into(ctx, pq, output)

        return _run

    return build_attention_harness(
        dev,
        target,
        qk_quantization="per_token",
        seed_base=100,
        make_runner=_make_runner,
        make_spill_launcher=_make_spill_launcher,
        make_fixture=make_attention_fixture,
    )


ATTENTION = register_stage(
    StageDefinition[NvidiaAttentionShape, nv_tuning.NvidiaAttentionConfig](
        stage_id="piper_attention.attention",
        backends=("cuda",),
        description=(
            "Tune NVIDIA dense Piper Attention (kernel, block_m, num_stages, "
            "max_registers) rules across head_dim 64/128/256, all window modes, "
            "and floating/pre-quantized queries with PTX spill verification."
        ),
        tuning=nv_tuning,
        rules_field="attention",
        shapes=NVIDIA_ATTENTION_SHAPES,
        space=NVIDIA_ATTENTION_SPACE,
        spill_key=lambda s, c: (s[0], s[1], c),
        prod_cfg=lambda arch, s: nv_tuning.match_attention_rule(
            arch.attention,
            head_dim=s[0],
            window_mode=s[1],
            quantized_query=s[2],
        ),
        build_rules=build_nvidia_attention_rules,
        candidate_rule=lambda s, c: nv_tuning.NvidiaAttentionRule(
            head_dim=s[0],
            window_mode=s[1],
            quantized_query=s[2],
            cfg=c,
        ),
        prepare=_prepare_nvidia_attention,
        coarse_anchor_only=False,
    )
)

__all__ = [
    "ATTENTION",
    "NVIDIA_ATTENTION_SHAPES",
    "NVIDIA_ATTENTION_SPACE",
    "NvidiaAttentionShape",
    "build_nvidia_attention_rules",
]
