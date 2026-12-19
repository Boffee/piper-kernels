"""Shared GPU workload harnesses and rule compression for ``prepare_attention_qkv``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from types import ModuleType

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._qkv_prepare._tuning import (
    NUM_WARPS_VALUES,
    TOKENS_PER_CTA_VALUES,
    PrepareConfig,
    PrepareRule,
    match_prepare_config,
)
from piper_kernels.attention._qkv_prepare.contracts import QKVPrepareOperands, QKVPreparePlan
from piper_kernels.attention._qkv_prepare.dispatch import launch_prepare_attention_qkv
from piper_kernels.ops import Norm

from ..engine import (
    CandidateFamily,
    StageDefinition,
    StageHarness,
    StageReport,
    all_launched_spills,
    collapse_interior_ties,
    collapse_runs,
    prune_subsumed_rules,
    register_stage,
    resolve_prod_tuning,
)

HEAD_DIMS: tuple[int, ...] = (64, 128, 256, 512, 1024)
TOKEN_TIERS: tuple[int, ...] = (1, 16, 64, 256, 1024, 4096)
QKV_PREPARE_SHAPES: tuple[tuple[int, int], ...] = tuple(
    (d, tok) for d in HEAD_DIMS for tok in TOKEN_TIERS
)
_PAGE_TOKENS = 16

PREPARE_SPACE: tuple[CandidateFamily[PrepareConfig], ...] = (
    CandidateFamily(
        PrepareConfig,
        axes={
            "num_warps": NUM_WARPS_VALUES,
            "tokens_per_cta": TOKENS_PER_CTA_VALUES,
        },
    ),
)


def qkv_workloads(head_dim: int) -> tuple[tuple[int, int, int | None], ...]:
    """Return representative ``(q_heads, kv_heads, rope_dim)`` tuples (full/partial RoPE + NoPE)."""
    if head_dim <= 64:
        return ((32, 8, 64), (16, 4, 32), (32, 4, None))
    if head_dim <= 128:
        return ((32, 8, 128), (32, 4, 64), (32, 2, None))
    if head_dim <= 256:
        return ((16, 2, 64), (16, 4, 256), (16, 2, None))
    if head_dim <= 512:
        return ((8, 2, 128), (8, 2, 512), (8, 2, None))
    return ((4, 1, 256), (4, 1, 1024), (4, 1, None))


def build_prepare_rules(
    report: StageReport[tuple[int, int], PrepareConfig],
) -> tuple[PrepareRule, ...]:
    """Compress 2-D ``(head_dim, total_tokens)`` winners into minimal first-match rules."""
    if not report.results:
        raise ValueError("build_prepare_rules received empty results")
    raw_by_d: dict[int, list[tuple[int, PrepareConfig]]] = {}
    for res in report.results:
        d, tok = res.shape
        raw_by_d.setdefault(d, []).append((tok, res.winner))

    by_d: dict[int, list[tuple[int | None, PrepareConfig]]] = {}
    for d, entries in raw_by_d.items():
        ordered = sorted(entries, key=lambda item: item[0])
        smoothed = zip(
            (tok for tok, _ in ordered),
            collapse_interior_ties([cfg for _, cfg in ordered]),
            strict=True,
        )
        by_d[d] = collapse_runs(smoothed)

    ordered_d = sorted(by_d)
    rules: list[PrepareRule] = []
    for idx, d in enumerate(ordered_d):
        d_bound = None if idx == len(ordered_d) - 1 else d
        for tok_bound, cfg in by_d[d]:
            rules.append(PrepareRule(max_head_dim=d_bound, max_tokens=tok_bound, cfg=cfg))
    pruned = prune_subsumed_rules(
        rules,
        exact=lambda _r: 0,
        bounds=lambda r: (r.max_head_dim, r.max_tokens),
        cfg=lambda r: r.cfg,
    )
    return tuple(pruned)


@dataclass(frozen=True, slots=True)
class QkvFixture:
    """Deterministic synthetic operands for ``prepare_attention_qkv`` GPU benchmarking."""

    operands: QKVPrepareOperands


def make_qkv_fixture(
    dev: torch.device,
    *,
    tokens: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    rope_dim: int | None,
    seed: int,
) -> QkvFixture:
    """Allocate a synthetic paged QK-Norm + optional RoPE + KV-scatter workload on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = torch.bfloat16
    q = torch.randn((1, tokens, q_heads, head_dim), generator=gen, dtype=dtype).to(dev)
    k = torch.randn((1, tokens, kv_heads, head_dim), generator=gen, dtype=dtype).to(dev)
    v = torch.randn((1, tokens, kv_heads, head_dim), generator=gen, dtype=dtype).to(dev)
    if rope_dim is None:
        cos: torch.Tensor | None = None
        sin: torch.Tensor | None = None
        positions: torch.Tensor | None = None
        q_norm = Norm.rms(eps=1e-5)
        k_norm = Norm.rms(eps=1e-5)
    else:
        max_pos = max(8192, tokens)
        angles = torch.randn((max_pos, rope_dim), generator=gen, dtype=torch.float32)
        cos = torch.cos(angles).to(dtype=dtype, device=dev)
        sin = torch.sin(angles).to(dtype=dtype, device=dev)
        positions = torch.arange(tokens, dtype=torch.int32, device=dev)
        q_norm = Norm.rms(torch.ones((head_dim,), dtype=dtype, device=dev))
        k_norm = Norm.rms(torch.ones((head_dim,), dtype=dtype, device=dev))
    num_pages = max(1, (tokens + _PAGE_TOKENS - 1) // _PAGE_TOKENS)
    k_cache = torch.zeros((num_pages, _PAGE_TOKENS, kv_heads, head_dim), dtype=dtype, device=dev)
    v_cache = torch.zeros((num_pages, _PAGE_TOKENS, kv_heads, head_dim), dtype=dtype, device=dev)
    slot_indices = torch.arange(tokens, dtype=torch.int32, device=dev)
    q_out = torch.empty((1, tokens, q_heads, head_dim), dtype=dtype, device=dev)
    k_out = torch.empty((0,), dtype=dtype, device=dev)
    return QkvFixture(
        operands=QKVPrepareOperands(
            query=q,
            key=k,
            cos=cos,
            sin=sin,
            value=v,
            q_norm=q_norm,
            k_norm=k_norm,
            positions=positions,
            q_out=q_out,
            k_out=k_out,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slot_indices,
            paged=True,
            return_k=False,
        )
    )


def build_prepare_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    pdl_max_tokens: int,
) -> StageHarness[tuple[int, int], PrepareConfig]:
    """Build a Model C harness for ``qkv_prepare.prepare`` rules on ``dev``."""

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
            seed=700 + tokens + head_dim + (rope_dim or 0),
        )

    def spills(shape: tuple[int, int], cfg: PrepareConfig) -> int:
        head_dim, _ = shape
        probe_tokens = max(16, cfg.tokens_per_cta)
        plan = QKVPreparePlan(
            num_warps=cfg.num_warps,
            tokens_per_cta=cfg.tokens_per_cta,
            use_pdl=0 < probe_tokens <= pdl_max_tokens,
        )
        probes = [
            partial(
                launch_prepare_attention_qkv,
                _spill_fixture(probe_tokens, qh, kvh, head_dim, rope_dim).operands,
                plan,
            )
            for qh, kvh, rope_dim in qkv_workloads(head_dim)
        ]
        return all_launched_spills(target, probes)

    def _run_one(fix: QkvFixture, pdl: bool, cfg: PrepareConfig) -> torch.Tensor:
        launch_prepare_attention_qkv(
            fix.operands,
            QKVPreparePlan(num_warps=cfg.num_warps, tokens_per_cta=cfg.tokens_per_cta, use_pdl=pdl),
        )
        return fix.operands.q_out

    def runners(shape: tuple[int, int]) -> list[Callable[[PrepareConfig], torch.Tensor]]:
        head_dim, tokens = shape
        use_pdl = 0 < tokens <= pdl_max_tokens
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
                    seed=100 + tokens + head_dim + idx,
                ),
                use_pdl,
            )
            for idx, (qh, kvh, rope_dim) in enumerate(qkv_workloads(head_dim))
        ]

    return StageHarness(runners=runners, spills=spills)


def register_prepare_stage[ArchT](
    *,
    backends: tuple[str, ...],
    description: str,
    tuning: ModuleType,
    resolve_arch_tuning: Callable[[AcceleratorTarget], ArchT | None],
    pdl_max_tokens: Callable[[ArchT], int] | None = None,
) -> StageDefinition[tuple[int, int], PrepareConfig]:
    """Register the ``qkv_prepare.prepare`` rule stage for one accelerator backend."""

    def _prepare(
        dev: torch.device, target: AcceleratorTarget
    ) -> StageHarness[tuple[int, int], PrepareConfig]:
        prod = resolve_prod_tuning(resolve_arch_tuning, target)
        limit = 0 if pdl_max_tokens is None else pdl_max_tokens(prod)
        return build_prepare_harness(dev, target, pdl_max_tokens=limit)

    return register_stage(
        StageDefinition[tuple[int, int], PrepareConfig](
            stage_id="qkv_prepare.prepare",
            backends=backends,
            description=description,
            tuning=tuning,
            rules_field="prepare",
            shapes=QKV_PREPARE_SHAPES,
            space=PREPARE_SPACE,
            spill_key=lambda s, c: (s[0], c.num_warps, c.tokens_per_cta == 1),
            prod_cfg=lambda arch, s: match_prepare_config(
                arch.prepare.rules, head_dim=s[0], total_tokens=s[1]
            ),
            build_rules=build_prepare_rules,
            candidate_rule=lambda s, c: PrepareRule(max_head_dim=s[0], max_tokens=s[1], cfg=c),
            prepare=_prepare,
            coarse_anchor_only=False,
            smooths_rules=True,
        )
    )


__all__ = [
    "HEAD_DIMS",
    "PREPARE_SPACE",
    "QKV_PREPARE_SHAPES",
    "TOKEN_TIERS",
    "PrepareConfig",
    "PrepareRule",
    "QkvFixture",
    "build_prepare_harness",
    "build_prepare_rules",
    "make_qkv_fixture",
    "match_prepare_config",
    "qkv_workloads",
    "register_prepare_stage",
]
