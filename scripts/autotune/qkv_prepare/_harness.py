"""Shared GPU workload harnesses and rule compression for ``prepare_attention_qkv``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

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
from piper_kernels.attention._qkv_prepare.kernels import prepare_attention_qkv_kernel

from ..engine import (
    CandidateFamily,
    StageHarness,
    StageReport,
    collapse_interior_ties,
    collapse_runs,
    prune_subsumed_rules,
    triton_spills,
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


def qkv_workloads(head_dim: int) -> tuple[tuple[int, int, int], ...]:
    """Return representative ``(q_heads, kv_heads, rope_dim)`` pairs (full + partial RoPE)."""
    if head_dim <= 64:
        return ((32, 8, 64), (16, 4, 32))
    if head_dim <= 128:
        return ((32, 8, 128), (32, 4, 64))
    if head_dim <= 256:
        return ((16, 2, 64), (16, 4, 256))
    if head_dim <= 512:
        return ((8, 2, 128), (8, 2, 512))
    return ((4, 1, 256), (4, 1, 1024))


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
    rope_dim: int,
    seed: int,
) -> QkvFixture:
    """Allocate a synthetic paged QK-Norm + RoPE + KV-scatter workload on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = torch.bfloat16
    q = torch.randn((1, tokens, q_heads, head_dim), generator=gen, dtype=dtype).to(dev)
    k = torch.randn((1, tokens, kv_heads, head_dim), generator=gen, dtype=dtype).to(dev)
    v = torch.randn((1, tokens, kv_heads, head_dim), generator=gen, dtype=dtype).to(dev)
    q_norm = torch.ones((head_dim,), dtype=dtype, device=dev)
    k_norm = torch.ones((head_dim,), dtype=dtype, device=dev)
    max_pos = max(8192, tokens)
    angles = torch.randn((max_pos, rope_dim), generator=gen, dtype=torch.float32)
    cos = torch.cos(angles).to(dtype=dtype, device=dev)
    sin = torch.sin(angles).to(dtype=dtype, device=dev)
    positions = torch.arange(tokens, dtype=torch.int32, device=dev)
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
            q_norm_weight=q_norm,
            k_norm_weight=k_norm,
            norm_eps=1e-6,
            norm_weight_offset=0.0,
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
        tokens: int, q_heads: int, kv_heads: int, head_dim: int, rope_dim: int
    ) -> QkvFixture:
        return make_qkv_fixture(
            dev,
            tokens=tokens,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            rope_dim=rope_dim,
            seed=700 + tokens + head_dim + rope_dim,
        )

    def spills(shape: tuple[int, int], cfg: PrepareConfig) -> int:
        head_dim, _ = shape
        probe_tokens = max(16, cfg.tokens_per_cta)
        plan = QKVPreparePlan(
            num_warps=cfg.num_warps,
            tokens_per_cta=cfg.tokens_per_cta,
            use_pdl=0 < probe_tokens <= pdl_max_tokens,
        )
        probes: list[Callable[[], object]] = []
        for qh, kvh, rope_dim in qkv_workloads(head_dim):
            fix = _spill_fixture(probe_tokens, qh, kvh, head_dim, rope_dim)
            probes.append(lambda f=fix, p=plan: launch_prepare_attention_qkv(f.operands, p))
        return triton_spills(
            prepare_attention_qkv_kernel, probes, include_amd_sgpr=target.is_amd_hip
        )

    def runners(
        shape: tuple[int, int],
    ) -> list[Callable[[PrepareConfig], torch.Tensor]]:
        head_dim, tokens = shape
        use_pdl = 0 < tokens <= pdl_max_tokens
        out: list[Callable[[PrepareConfig], torch.Tensor]] = []
        for idx, (qh, kvh, rope_dim) in enumerate(qkv_workloads(head_dim)):
            fix = make_qkv_fixture(
                dev,
                tokens=tokens,
                q_heads=qh,
                kv_heads=kvh,
                head_dim=head_dim,
                rope_dim=rope_dim,
                seed=100 + tokens + head_dim + idx,
            )

            def _make_runner(
                f: QkvFixture = fix, pdl: bool = use_pdl
            ) -> Callable[[PrepareConfig], torch.Tensor]:
                def _run(cfg: PrepareConfig) -> torch.Tensor:
                    launch_prepare_attention_qkv(
                        f.operands,
                        QKVPreparePlan(
                            num_warps=cfg.num_warps,
                            tokens_per_cta=cfg.tokens_per_cta,
                            use_pdl=pdl,
                        ),
                    )
                    return f.operands.q_out

                return _run

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners, spills=spills)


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
]
