"""Shared GPU workload harnesses for Trellis KV autotuning (used by AMD & NVIDIA stages)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Protocol

import torch

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import TrellisKVPagePool
from piper_kernels.attention._trellis_kv import triton as trellis_triton
from piper_kernels.attention._trellis_kv._tuning import (
    ReduceRule,
    SparseUnionConfig,
    SparseUnionTuning,
    TailConfig,
    match_sparse_union_config,
)
from piper_kernels.attention._trellis_kv.contracts import TrellisKVBackend
from piper_kernels.attention._trellis_kv.dispatch import (
    freeze_trellis_kv_pages_dispatch,
    run_trellis_kv_attention_dispatch,
)

from ..engine import Guard, StageHarness, StageReport, compress_rules, triton_spills

FROZEN_PAGE_COUNTS = (32, 128, 512)
TAIL_SHAPES: tuple[tuple[int, int], ...] = tuple(
    (d, m) for d in (128, 256) for m in (8, 16, 32, 64, 128, 256)
)
REDUCE_SHAPES: tuple[int, ...] = (4, 8, 16, 32)
SPARSE_UNION_SHAPES: tuple[tuple[int, int, int, int], ...] = tuple(
    (d, gqa, seq_q, blks)
    for d in (128, 256)
    for gqa in (4, 8)
    for seq_q in (64, 256)
    for blks in (256, 512, 1024)
)
SPARSE_UNION_MIN_GROUP_GUARD = Guard(
    "at least 2 queries per union group (min(max_gq, bm // gqa, seq_q) >= 2)",
    lambda _t, s, c: min(c.max_gq, c.bm // s[1], s[2]) >= 2,
)


def build_reduce_rules[CfgT](report: StageReport[int, CfgT]) -> tuple[ReduceRule[CfgT], ...]:
    """Compress winning Split-KV reduction configs into minimal ``ReduceRule`` rows."""
    rows = compress_rules(report.results, exact_key=lambda _s: 0, range_key=lambda s: s)
    return tuple(ReduceRule(max_split_k=max_sk, cfg=cfg) for _, max_sk, cfg in rows)


class _HasSparseUnion(Protocol):
    sparse_union: SparseUnionTuning


def match_sparse_union_prod(
    arch: _HasSparseUnion, shape: tuple[int, int, int, int]
) -> SparseUnionConfig:
    """Look up the production per-query ``sparse_union`` config for ``(d, gqa, seq_q, blks)``."""
    return match_sparse_union_config(
        arch.sparse_union.rules,
        head_dim=shape[0],
        gqa=shape[1],
        seq_q=shape[2],
        max_blocks=shape[3],
        per_query=True,
    )


def make_pool(dev: torch.device, d: int, num_pages: int, *, bpw: int = 4) -> TrellisKVPagePool:
    """Create and encode a deterministic synthetic TrellisKVPagePool on ``dev``."""
    gen = torch.Generator(device=dev).manual_seed(42 + bpw)
    k = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
    v = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
    pool = TrellisKVPagePool.empty(
        num_pages, 2, d, page_tokens=64, key_bpw=bpw, value_bpw=bpw, device=dev
    )
    pids = torch.arange(num_pages, dtype=torch.int32, device=dev)
    freeze_trellis_kv_pages_dispatch(
        k,
        v,
        pids,
        pool.key_bitstreams,
        pool.key_scale,
        pool.value_bitstreams,
        pool.value_scale,
        key_bpw=bpw,
        value_bpw=bpw,
    )
    return pool


def make_q(dev: torch.device, d: int, m: int, seed_base: int) -> torch.Tensor:
    """Create a deterministic bf16 query tensor matching decode/MTP/prefill ``m`` buckets."""
    seq_q, gqa = ((1, m) if m <= 8 else (m // 8, 8)) if m <= 32 else (m, 4)
    gen = torch.Generator(device=dev).manual_seed(seed_base + d + m)
    return torch.randn((1, seq_q, 2 * gqa, d), generator=gen, device=dev, dtype=torch.bfloat16)


def run_attn(
    q: torch.Tensor,
    *,
    backend: TrellisKVBackend,
    pool: TrellisKVPagePool | None = None,
    pages: tuple[torch.Tensor | None, torch.Tensor | None, int] | None = None,
    sparse: tuple[torch.Tensor, torch.Tensor] | None = None,
    tail: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    window: tuple[int, int] = (-1, -1),
    bpw: int = 4,
) -> torch.Tensor:
    """Invoke production ``run_trellis_kv_attention_dispatch`` with an injected backend."""
    dev = q.device
    if pool is None:
        wpb = (bpw * q.shape[-1]) // 32
        empty_bs = torch.empty((0, 2, 64, wpb), dtype=torch.uint32, device=dev)
        empty_sc = torch.empty((0, 2, 64), dtype=torch.float32, device=dev)
        k_bs, k_sc, v_bs, v_sc = empty_bs, empty_sc, empty_bs, empty_sc
    else:
        k_bs, k_sc, v_bs, v_sc = (
            pool.key_bitstreams,
            pool.key_scale,
            pool.value_bitstreams,
            pool.value_scale,
        )
    pt, np_, hint = pages if pages is not None else (None, None, 0)
    bt, nb = sparse if sparse is not None else (None, None)
    tk, tv, tlen = tail if tail is not None else (None, None, None)
    out, _, _ = run_trellis_kv_attention_dispatch(
        q,
        k_bs,
        k_sc,
        v_bs,
        v_sc,
        pt,
        np_,
        block_indices=bt,
        num_blocks=nb,
        tail_key=tk,
        tail_value=tv,
        tail_len=tlen,
        sinks=None,
        scale=1.0 / math.sqrt(q.shape[-1]),
        is_causal=False,
        active_pages_hint=hint,
        window_left=window[0],
        window_right=window[1],
        key_bpw=bpw,
        value_bpw=bpw,
        backend=backend,
    )
    return out


def prepare_frozen_stage[CfgT](
    dev: torch.device,
    *,
    make_be: Callable[[int, CfgT], TrellisKVBackend],
    spills_fn: Callable[[tuple[int, int], CfgT], int | None] | None = None,
) -> StageHarness[tuple[int, int], CfgT]:
    """Bind 2k/8k/32k KV-context geomean runners for frozen paged attention."""
    pools = {d: make_pool(dev, d, max(FROZEN_PAGE_COUNTS), bpw=4) for d in (128, 256)}

    def runners(shape: tuple[int, int]) -> list[Callable[[CfgT], torch.Tensor]]:
        d, m = shape
        q = make_q(dev, d, m, 100)
        workloads = [
            (
                torch.arange(n, dtype=torch.int32, device=dev).unsqueeze(0),
                torch.tensor([n], dtype=torch.int32, device=dev),
                n,
            )
            for n in FROZEN_PAGE_COUNTS
        ]
        return [
            lambda cfg, w=w: run_attn(q, pool=pools[d], pages=w, backend=make_be(d, cfg))
            for w in workloads
        ]

    return StageHarness(runners=runners, spills=spills_fn)


def _make_tail_probes(
    dev: torch.device,
) -> dict[
    int,
    tuple[
        tuple[
            torch.Tensor,
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            tuple[torch.Tensor, torch.Tensor],
        ],
        ...,
    ],
]:
    # Probe all 3 sparse+window regimes of _live_tail_attn_kernel:
    # - seq_q=1:  PACK_GQA=True,  SPARSE_PER_QUERY=False (shared mask)
    # - seq_q=2:  PACK_GQA=True,  SPARSE_PER_QUERY=True  (per-query mask)
    # - seq_q=64: PACK_GQA=False, SPARSE_PER_QUERY=True  (prefill per-query mask)
    def _one(
        d: int, seq_q: int
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ]:
        return (
            torch.randn((1, seq_q, 16, d), device=dev, dtype=torch.bfloat16),
            (
                torch.randn((1, 256, 2, d), device=dev, dtype=torch.bfloat16),
                torch.randn((1, 256, 2, d), device=dev, dtype=torch.bfloat16),
                torch.tensor([256], dtype=torch.int32, device=dev),
            ),
            (
                torch.arange(16, dtype=torch.int32, device=dev)
                .view(1, 1, 1, 16)
                .expand(1, seq_q, 2, 16)
                .contiguous(),
                torch.full((1, seq_q), 16, dtype=torch.int32, device=dev),
            ),
        )

    return {d: tuple(_one(d, seq_q) for seq_q in (1, 2, 64)) for d in (128, 256)}


def prepare_tail_stage(
    dev: torch.device,
    *,
    make_be: Callable[[int, TailConfig], TrellisKVBackend],
) -> StageHarness[tuple[int, int], TailConfig]:
    """Bind live-tail attention runners and 3-regime sparse+window spill probes."""
    probe_inputs = _make_tail_probes(dev)
    empty_pages = (None, torch.zeros((1,), dtype=torch.int32, device=dev), 0)

    def spills(shape: tuple[int, int], cfg: TailConfig) -> int:
        be = make_be(shape[0], cfg)
        return triton_spills(
            trellis_triton._live_tail_attn_kernel,
            [
                lambda q_p=q_p, tail_p=tail_p, sparse_p=sparse_p: run_attn(
                    q_p,
                    backend=be,
                    pages=empty_pages,
                    tail=tail_p,
                    sparse=sparse_p,
                    window=(128, 128),
                )
                for q_p, tail_p, sparse_p in probe_inputs[shape[0]]
            ],
        )

    def runners(shape: tuple[int, int]) -> Callable[[TailConfig], torch.Tensor]:
        d, m = shape
        q = make_q(dev, d, m, 200)
        gen = torch.Generator(device=dev).manual_seed(250 + d + m)
        tail = (
            torch.randn((1, 256, 2, d), generator=gen, device=dev, dtype=torch.bfloat16),
            torch.randn((1, 256, 2, d), generator=gen, device=dev, dtype=torch.bfloat16),
            torch.tensor([256], dtype=torch.int32, device=dev),
        )
        return lambda cfg: run_attn(q, backend=make_be(d, cfg), tail=tail)

    return StageHarness(runners=runners, spills=spills)


def prepare_sparse_union_stage(
    dev: torch.device,
    *,
    make_be: Callable[[SparseUnionConfig], TrellisKVBackend],
) -> StageHarness[tuple[int, int, int, int], SparseUnionConfig]:
    """Bind low-drift (2) and moderate-drift (32) sparse-union routing runners."""
    num_pages = 256
    pools = {d: make_pool(dev, d, num_pages) for d in (128, 256)}
    pages = (
        torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0),
        torch.tensor([num_pages], dtype=torch.int32, device=dev),
        num_pages,
    )

    def runners(
        shape: tuple[int, int, int, int],
    ) -> list[Callable[[SparseUnionConfig], torch.Tensor]]:
        d, gqa, seq_q, max_blocks = shape
        gen = torch.Generator(device=dev).manual_seed(300 + d + gqa + seq_q + max_blocks)
        q = torch.randn((1, seq_q, 2 * gqa, d), generator=gen, device=dev, dtype=torch.bfloat16)
        base = torch.arange(max_blocks, dtype=torch.int32, device=dev)[None, :]
        nb = torch.full((1, seq_q), max_blocks, dtype=torch.int32, device=dev)
        sparse_regimes = [
            (
                (
                    (base + (torch.arange(seq_q, dtype=torch.int32, device=dev) * step)[:, None])
                    % (num_pages * 16)
                )
                .view(1, seq_q, 1, max_blocks)
                .expand(1, seq_q, 2, max_blocks)
                .contiguous(),
                nb,
            )
            for step in (2, 32)
        ]
        return [
            lambda cfg, sp=sp: run_attn(
                q,
                pool=pools[d],
                pages=pages,
                sparse=sp,
                backend=make_be(cfg),
            )
            for sp in sparse_regimes
        ]

    return StageHarness(runners=runners)


class _ReduceCfg(Protocol):
    block_s: int
    warps: int


def prepare_reduce_stage(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[int, Any]:
    """Bind ``_split_kv_reduce_unrotate_kernel`` across D=128 and D=256 for Split-KV tuning."""
    is_hip = target.backend == "hip"
    extra_kw: dict[str, Any] = lds_only_fence_options(True) if is_hip else {}
    reduce_kernel: Any = trellis_triton._split_kv_reduce_unrotate_kernel

    def runners(split_k: int) -> list[Callable[[_ReduceCfg], torch.Tensor]]:
        fns: list[Callable[[_ReduceCfg], torch.Tensor]] = []
        seq_q, q_heads, kv_heads, gqa = 16, 32, 4, 8
        m_out = seq_q * gqa
        total_rows = seq_q * q_heads
        for d in (128, 256):
            gen = torch.Generator(device=dev).manual_seed(400 + split_k + d)
            out_rot = torch.randn(
                (1, kv_heads, split_k, m_out, d), generator=gen, device=dev, dtype=torch.float32
            )
            lse = torch.randn(
                (1, kv_heads, split_k, m_out), generator=gen, device=dev, dtype=torch.float32
            )
            dummy = torch.empty((1,), device=dev, dtype=torch.float32)
            final_out = torch.empty((1, seq_q, q_heads, d), device=dev, dtype=torch.bfloat16)
            final_lse = torch.empty((1, q_heads, seq_q), device=dev, dtype=torch.float32)

            def _run(
                cfg: _ReduceCfg,
                *,
                d: int = d,
                out_rot: torch.Tensor = out_rot,
                lse: torch.Tensor = lse,
                dummy: torch.Tensor = dummy,
                final_out: torch.Tensor = final_out,
                final_lse: torch.Tensor = final_lse,
            ) -> torch.Tensor:
                with device_context(dev):
                    reduce_kernel[(total_rows,)](
                        out_rot,
                        lse,
                        dummy,
                        dummy,
                        dummy,
                        final_out,
                        final_lse,
                        0,
                        q_heads,
                        kv_heads,
                        seq_q,
                        m_out,
                        split_k,
                        1,
                        1,
                        GQA=gqa,
                        PACK_GQA=True,
                        D=d,
                        HAS_FROZEN=True,
                        HAS_TAIL=False,
                        HAS_SINKS=False,
                        BLOCK_S=cfg.block_s,
                        ACCEL_BACKEND=target.backend,
                        RECIP_SCALE=is_hip,
                        num_warps=cfg.warps,
                        **extra_kw,
                    )
                return final_out

            fns.append(_run)
        return fns

    return StageHarness(runners=runners)
