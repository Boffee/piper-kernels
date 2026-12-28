"""Shared synthetic GPU workload harnesses for V2 ``prepare_attention_qkv`` autotuning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache, partial
from typing import Protocol

import torch

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import BlockConfig, DispatchThreshold, TraitValue
from piper_kernels.attention._qkv_prepare.contracts import (
    HEAD_DIM_BUCKETS,
    QKVPrepareOperands,
    QKVPreparePlan,
)
from piper_kernels.attention._qkv_prepare.dispatch import launch_prepare_attention_qkv
from piper_kernels.ops import Norm

from ..engine import StageHarness, all_launched_spills

HEAD_DIMS: tuple[int, ...] = HEAD_DIM_BUCKETS
_BENCH_TOKENS: tuple[int, ...] = (256, 4096)
_PAGE_TOKENS = 16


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


class _QkvPlanner(Protocol):
    def select_plan(
        self,
        target: AcceleratorTarget,
        *,
        total_tokens: int,
        total_heads: int,
        head_dim: int,
        num_multiprocessors: int = 0,
    ) -> QKVPreparePlan: ...


_DISABLED_PDL = DispatchThreshold(0)


def build_prepare_trait_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[tuple[TraitValue, ...], BlockConfig], _QkvPlanner],
    *,
    pdl_max_tokens: DispatchThreshold = _DISABLED_PDL,
) -> StageHarness[tuple[TraitValue, ...], BlockConfig]:
    """Build a V2 TraitTable harness tuning ``BlockConfig`` per ``head_dim`` bucket.

    Timed runners route through the vendor planner's ``select_plan`` so mid-prefill (256 tokens)
    and long-prefill (4096 tokens) measure the actual CU/SM occupancy-clamped ``tokens_per_cta``;
    spill probes still compile the raw unclamped candidate ``cfg.block_size``.
    """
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
            seed=700 + tokens + head_dim + (rope_dim or 0),
        )

    def _launch(fix: QkvFixture, plan: QKVPreparePlan) -> torch.Tensor:
        launch_prepare_attention_qkv(fix.operands, plan)
        return fix.operands.q_out

    def _run_planned(
        fix: QkvFixture,
        tokens: int,
        total_heads: int,
        trait_key: tuple[TraitValue, ...],
        cfg: BlockConfig,
    ) -> torch.Tensor:
        plan = make_be(trait_key, cfg).select_plan(
            target,
            total_tokens=tokens,
            total_heads=total_heads,
            head_dim=int(trait_key[0]),
            num_multiprocessors=mps,
        )
        return _launch(fix, replace(plan, use_pdl=False))

    def spills(trait_key: tuple[TraitValue, ...], cfg: BlockConfig) -> int:
        head_dim = int(trait_key[0])
        prefill_tokens = max(16, cfg.block_size)
        modes: list[tuple[int, int, bool]] = [
            # Prefill / saturated path (single_token = (block_size == 1), use_pdl=False).
            (prefill_tokens, cfg.block_size, False),
            # Small-token decode path (single_token=True, with PDL when arch enables PDL).
            (1, 1, pdl_max_tokens.enabled),
        ]
        if cfg.block_size > 1 and pdl_max_tokens.allows(prefill_tokens):
            # Multi-token PDL specialization (single_token=False, use_pdl=True).
            modes.append((prefill_tokens, cfg.block_size, True))
        probes = [
            partial(
                _launch,
                _spill_fixture(toks, qh, kvh, head_dim, rope_dim),
                QKVPreparePlan(num_warps=cfg.num_warps, tokens_per_cta=tpc, use_pdl=use_pdl),
            )
            for toks, tpc, use_pdl in modes
            for qh, kvh, rope_dim in qkv_workloads(head_dim)
        ]
        return all_launched_spills(target, probes)

    def runners(trait_key: tuple[TraitValue, ...]) -> list[Callable[[BlockConfig], torch.Tensor]]:
        head_dim = int(trait_key[0])
        return [
            partial(
                _run_planned,
                make_qkv_fixture(
                    dev,
                    tokens=toks,
                    q_heads=qh,
                    kv_heads=kvh,
                    head_dim=head_dim,
                    rope_dim=rope_dim,
                    seed=100 + toks + head_dim + idx,
                ),
                toks,
                qh + 2 * kvh,
                trait_key,
            )
            for toks in _BENCH_TOKENS
            for idx, (qh, kvh, rope_dim) in enumerate(qkv_workloads(head_dim))
        ]

    return StageHarness(runners=runners, spills=spills)


__all__ = [
    "HEAD_DIMS",
    "QkvFixture",
    "build_prepare_trait_harness",
    "make_qkv_fixture",
    "qkv_workloads",
]
