"""NVIDIA SM8x/SM12x Model C autotuning stage definitions for dense Piper Attention."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._nvidia import launch as nv_launch
from piper_kernels.attention._piper._nvidia import tuning as nv_tuning
from piper_kernels.attention._piper._nvidia.kernels import dense_piper_attention_nvidia_kernel
from piper_kernels.attention._piper._tuning import HEAD_DIM_VALUES, LseMergeConfig
from piper_kernels.attention._piper.contracts import (
    WINDOW_MODES,
    PiperAttentionExecutionPlan,
    PreparedContextOperands,
    PreparedQueryOperands,
    WindowMode,
)

from ..engine import (
    CandidateFamily,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    register_stage,
    triton_spills,
)
from ._harness import (
    LSE_MERGE_SHAPES,
    LSE_MERGE_SPACE,
    AttentionFixture,
    attention_workloads,
    build_lse_merge_harness,
    build_lse_merge_patch,
    make_attention_checker,
    make_attention_fixture,
)

type NvidiaAttentionShape = tuple[int, WindowMode, bool]

NVIDIA_ATTENTION_SHAPES: tuple[NvidiaAttentionShape, ...] = tuple(
    (head_dim, window_mode, quantized_query)
    for head_dim in HEAD_DIM_VALUES
    for window_mode in WINDOW_MODES
    for quantized_query in (False, True)
)

NVIDIA_ATTENTION_SPACE = (
    CandidateFamily(
        nv_tuning.NvidiaAttentionConfig,
        axes={
            "block_m": (64, 128),
            "max_registers": Refine((None, 168, 200, 232, 240), coarse=None),
            "fuse_query_quantization": (False, True),
        },
    ),
)


def build_nvidia_attention_rules(
    report: StageReport[NvidiaAttentionShape, nv_tuning.NvidiaAttentionConfig],
) -> tuple[nv_tuning.NvidiaAttentionRule, ...]:
    """Compress all 12 ``(head_dim, window_mode, quantized_query)`` winners losslessly."""
    winners = {res.shape: res.winner for res in report.results}
    rules: list[nv_tuning.NvidiaAttentionRule] = []
    for head_dim in HEAD_DIM_VALUES:
        dim_cfgs = [winners[(head_dim, wm, qq)] for wm in WINDOW_MODES for qq in (False, True)]
        if len(set(dim_cfgs)) == 1 and not dim_cfgs[0].fuse_query_quantization:
            rules.append(nv_tuning.NvidiaAttentionRule(head_dim=head_dim, cfg=dim_cfgs[0]))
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
        max_registers=cfg.max_registers,
        fuse_query_quantization=cfg.fuse_query_quantization,
    )


def _prepare_nvidia_attention(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[NvidiaAttentionShape, nv_tuning.NvidiaAttentionConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")

    reference_by_shape: dict[tuple[int, ...], torch.Tensor] = {}

    @cache
    def _spill_fixture(head_dim: int, window_mode: WindowMode) -> AttentionFixture:
        wl = attention_workloads(head_dim, window_mode)[0]
        return make_attention_fixture(
            dev,
            wl,
            seed=500 + head_dim + WINDOW_MODES.index(window_mode),
            qk_quantization="per_thread",
            compute_reference=False,
        )

    @cache
    def _spill_context(head_dim: int, window_mode: WindowMode) -> PreparedContextOperands:
        fix = _spill_fixture(head_dim, window_mode)
        return nv_launch.prepare_context(
            fix.key_bhsd,
            fix.value_bhsd,
            is_causal=fix.workload.is_causal,
            execution_plan=PiperAttentionExecutionPlan(block_m=64),
            window_left=fix.workload.window_left,
            window_right=fix.workload.window_right,
        )

    @cache
    def _spill_query(
        head_dim: int,
        window_mode: WindowMode,
        block_m: int,
        fuse_q: bool,
    ) -> PreparedQueryOperands:
        fix = _spill_fixture(head_dim, window_mode)
        return nv_launch.prepare_query(
            fix.query_bhsd,
            fix.scale,
            execution_plan=PiperAttentionExecutionPlan(
                block_m=block_m,
                fuse_query_quantization=fuse_q,
            ),
        )

    def spills(shape: NvidiaAttentionShape, cfg: nv_tuning.NvidiaAttentionConfig) -> int:
        head_dim, window_mode, _ = shape
        fix = _spill_fixture(head_dim, window_mode)
        plan = _plan_from_cfg(cfg)
        ctx = replace(_spill_context(head_dim, window_mode), execution_plan=plan)
        pq = _spill_query(head_dim, window_mode, cfg.block_m, cfg.fuse_query_quantization)
        out = torch.empty_like(fix.query_bhsd)
        lse = torch.empty(fix.query_bhsd.shape[:3], device=dev, dtype=torch.float32)
        probes: list[Callable[[], object]] = [
            lambda: nv_launch.launch_attention_into(ctx, pq, out),
            lambda: nv_launch.launch_attention_into(ctx, pq, out, lse=lse),
        ]
        return triton_spills(dense_piper_attention_nvidia_kernel, probes)

    def runners(
        shape: NvidiaAttentionShape,
    ) -> list[Callable[[nv_tuning.NvidiaAttentionConfig], torch.Tensor]]:
        head_dim, window_mode, quantized_query = shape
        out_runners: list[Callable[[nv_tuning.NvidiaAttentionConfig], torch.Tensor]] = []
        for idx, wl in enumerate(attention_workloads(head_dim, window_mode)):
            fix = make_attention_fixture(
                dev,
                wl,
                seed=100 + head_dim + WINDOW_MODES.index(window_mode) * 10 + idx,
                qk_quantization="per_thread",
                compute_reference=(idx == 0),
            )
            if fix.reference_bhsd is not None:
                reference_by_shape[tuple(fix.reference_bhsd.shape)] = fix.reference_bhsd
            base_ctx = nv_launch.prepare_context(
                fix.key_bhsd,
                fix.value_bhsd,
                is_causal=wl.is_causal,
                execution_plan=PiperAttentionExecutionPlan(block_m=64),
                window_left=wl.window_left,
                window_right=wl.window_right,
            )
            prequant_queries: dict[int, PreparedQueryOperands] = {}
            if quantized_query:
                for bm in (64, 128):
                    prequant_queries[bm] = nv_launch.prepare_query(
                        fix.query_bhsd,
                        fix.scale,
                        execution_plan=PiperAttentionExecutionPlan(
                            block_m=bm,
                            fuse_query_quantization=False,
                        ),
                    )
            output = torch.empty_like(fix.query_bhsd)

            def _make_runner(
                f: AttentionFixture = fix,
                ctx_base: PreparedContextOperands = base_ctx,
                pq_map: dict[int, PreparedQueryOperands] = prequant_queries,
                out_buf: torch.Tensor = output,
                qq: bool = quantized_query,
            ) -> Callable[[nv_tuning.NvidiaAttentionConfig], torch.Tensor]:
                def _run(cfg: nv_tuning.NvidiaAttentionConfig) -> torch.Tensor:
                    plan = _plan_from_cfg(cfg)
                    ctx = replace(ctx_base, execution_plan=plan)
                    pq = (
                        pq_map[cfg.block_m]
                        if qq
                        else nv_launch.prepare_query(f.query_bhsd, f.scale, execution_plan=plan)
                    )
                    return nv_launch.launch_attention_into(ctx, pq, out_buf)

                return _run

            out_runners.append(_make_runner())
        return out_runners

    return StageHarness(
        runners=runners,
        spills=spills,
        check=make_attention_checker(reference_by_shape),
    )


def _prepare_nvidia_lse_merge(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[str, LseMergeConfig]:
    if nv_tuning.resolve_arch_tuning(target) is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    return build_lse_merge_harness(dev, include_amd_sgpr=False)


ATTENTION = register_stage(
    StageDefinition[NvidiaAttentionShape, nv_tuning.NvidiaAttentionConfig](
        stage_id="piper_attention.attention",
        backends=("cuda",),
        description=(
            "Tune NVIDIA SM8x/SM12x dense Piper Attention (block_m, max_registers, "
            "fuse_query_quantization) rules across head_dim 64/128, all window modes, "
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

LSE_MERGE = register_stage(
    StageDefinition[str, LseMergeConfig](
        stage_id="piper_attention.lse_merge",
        backends=("cuda",),
        description=(
            "Tune NVIDIA multi-wave LSE merge kernel warp count across contiguous, "
            "strided, and sink-enabled merge workloads with PTX spill verification."
        ),
        tuning=nv_tuning,
        patch_field="lse_merge",
        shapes=LSE_MERGE_SHAPES,
        space=LSE_MERGE_SPACE,
        prod_cfg=lambda arch, _s: arch.lse_merge,
        build_patch=build_lse_merge_patch,
        candidate_patch=lambda _s, c: {"num_warps": c.num_warps},
        prepare=_prepare_nvidia_lse_merge,
        coarse_anchor_only=False,
    )
)

__all__ = [
    "ATTENTION",
    "LSE_MERGE",
    "NVIDIA_ATTENTION_SHAPES",
    "NVIDIA_ATTENTION_SPACE",
    "NvidiaAttentionShape",
    "build_nvidia_attention_rules",
]
