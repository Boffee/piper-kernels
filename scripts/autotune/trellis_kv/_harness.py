"""Shared GPU workload harnesses for Trellis KV autotuning (used by AMD & NVIDIA stages)."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping
from dataclasses import replace
from typing import Any, Protocol

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import TrellisKVPagePool
from piper_kernels.attention._trellis_kv import kernels as trellis_kernels
from piper_kernels.attention._trellis_kv._tuning import (
    ReduceRule,
    Rule,
    SparseUnionBitonicConfig,
    SparseUnionConfig,
    SparseUnionHashConfig,
    SparseUnionRule,
    SparseUnionSharedConfig,
    SparseUnionTuning,
    TailConfig,
    match_rule,
    match_sparse_union_config,
    match_split_k_rule,
)
from piper_kernels.attention._trellis_kv.contracts import TrellisKVBackend
from piper_kernels.attention._trellis_kv.dispatch import (
    freeze_trellis_kv_pages_dispatch,
    run_trellis_kv_attention_dispatch,
)

from ..engine import (
    CandidateFamily,
    FixedCandidate,
    Guard,
    Refine,
    SpaceEntry,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    compiled_spills,
    compress_rules,
    max_kernel_spills,
    register_stage,
)

KV_HEADS = 4
FROZEN_PAGE_COUNTS = (32, 128, 512)
FROZEN_BPWS = (4, 6)
TAIL_LENS = (64, 256)
TAIL_SHAPES: tuple[tuple[int, int], ...] = tuple(
    (d, m) for d in (128, 256) for m in (1, 8, 16, 32, 64, 128, 256)
)
REDUCE_SHAPES: tuple[int, ...] = (4, 8, 16, 32)
SPARSE_UNION_SHAPES: tuple[tuple[bool, int, int, int, int], ...] = tuple(
    (True, d, gqa, seq_q, blks)
    for d in (128, 256)
    for gqa in (4, 8, 16)
    for seq_q in (64, 256)
    for blks in (256, 512, 1024, 2048, 4096)
) + tuple(
    (False, d, gqa, seq_q, blks)
    for d in (128, 256)
    for gqa in (4, 8, 16)
    for seq_q in (64, 256)
    for blks in (512, 2048)
)
SPARSE_UNION_MIN_GROUP_GUARD = Guard(
    "at least 2 queries per union group (min(max_gq, bm // gqa, seq_q) >= 2)",
    lambda _t, s, c: min(c.max_gq, c.bm // s[2], s[3]) >= 2,
)


def build_dm_rules[CfgT](report: StageReport[tuple[int, int], CfgT]) -> tuple[Rule[CfgT], ...]:
    """Compress winning ``(head_dim, m)`` attention configs into minimal ``Rule`` rows."""
    rows = compress_rules(report.results, exact_key=lambda s: s[0], range_key=lambda s: s[1])
    return tuple(Rule(d=d, max_m=max_m, cfg=cfg) for d, max_m, cfg in rows)


def build_reduce_rules[CfgT](report: StageReport[int, CfgT]) -> tuple[ReduceRule[CfgT], ...]:
    """Compress winning Split-KV reduction configs into minimal ``ReduceRule`` rows."""
    rows = compress_rules(report.results, exact_key=lambda _s: 0, range_key=lambda s: s)
    return tuple(ReduceRule(max_split_k=max_sk, cfg=cfg) for _, max_sk, cfg in rows)


_SPARSE_UNION_GQA_BOUNDS = {4: 6, 8: 8, 16: 16}


def _merge_sparse_union_hash(
    prev_cfg: SparseUnionConfig, cur_cfg: SparseUnionConfig, cur_blks: int
) -> SparseUnionConfig | None:
    if prev_cfg == cur_cfg:
        return prev_cfg
    if (
        isinstance(prev_cfg, SparseUnionHashConfig)
        and isinstance(cur_cfg, SparseUnionHashConfig)
        and prev_cfg.bm == cur_cfg.bm
        and prev_cfg.max_gq == cur_cfg.max_gq
        and prev_cfg.max_ucap == cur_cfg.max_ucap
        and prev_cfg.max_ratio >= cur_cfg.max_ratio
        and cur_cfg.max_ratio == max(2, cur_cfg.max_ucap // cur_blks)
    ):
        return prev_cfg
    return None


def _compress_sparse_union_blocks(
    by_shape: dict[tuple[bool, int, int, int, int], SparseUnionConfig],
    blk_tiers: list[int],
    *,
    per_query: bool,
    head_dim: int,
    gqa: int,
    seq_q: int,
    keep_trailing_none: bool,
) -> list[tuple[int, SparseUnionConfig]]:
    runs: list[tuple[int, SparseUnionConfig]] = []
    for idx, blks in enumerate(blk_tiers):
        cfg = by_shape[(per_query, head_dim, gqa, seq_q, blks)]
        is_last = idx == len(blk_tiers) - 1
        if isinstance(cfg, SparseUnionHashConfig):
            nxt_cfg = (
                by_shape[(per_query, head_dim, gqa, seq_q, blk_tiers[idx + 1])]
                if not is_last
                else None
            )
            cap_ub = max(blks, cfg.max_ucap // 2)
            can_extend = is_last or (
                not isinstance(nxt_cfg, SparseUnionHashConfig) and cap_ub < blk_tiers[idx + 1]
            )
            ub = cap_ub if can_extend else blks
        elif isinstance(cfg, SparseUnionBitonicConfig):
            ub = max(blks, cfg.max_pad // 2) if is_last else blks
        elif isinstance(cfg, SparseUnionSharedConfig):
            ub = max(blks, 8192) if is_last else blks
        else:
            ub = blks
        if runs:
            merged = _merge_sparse_union_hash(runs[-1][1], cfg, blks)
            if merged is not None:
                runs[-1] = (max(runs[-1][0], ub), merged)
                continue
        runs.append((ub, cfg))
    if not keep_trailing_none:
        while runs and runs[-1][1] is None:
            runs.pop()
    return runs


def _emit_sparse_union_sq_rules(
    *,
    per_query: bool,
    d_val: int | None,
    min_gqa: int | None,
    max_gqa: int,
    sq_tiers: list[int],
    min_sq_base: int,
    prof: dict[int, list[tuple[int, SparseUnionConfig]]],
) -> list[SparseUnionRule]:
    rules: list[SparseUnionRule] = []
    if len(sq_tiers) == 2 and prof[sq_tiers[0]] != prof[sq_tiers[1]]:
        for max_b, cfg in prof[sq_tiers[1]]:
            rules.append(
                SparseUnionRule(
                    per_query=per_query,
                    d=d_val,
                    min_gqa=min_gqa,
                    max_gqa=max_gqa,
                    min_seq_q=128,
                    max_blocks=max_b,
                    cfg=cfg,
                )
            )
        for max_b, cfg in prof[sq_tiers[0]]:
            rules.append(
                SparseUnionRule(
                    per_query=per_query,
                    d=d_val,
                    min_gqa=min_gqa,
                    max_gqa=max_gqa,
                    min_seq_q=min_sq_base,
                    max_seq_q=sq_tiers[0],
                    max_blocks=max_b,
                    cfg=cfg,
                )
            )
    else:
        for max_b, cfg in prof[sq_tiers[0]]:
            rules.append(
                SparseUnionRule(
                    per_query=per_query,
                    d=d_val,
                    min_gqa=min_gqa,
                    max_gqa=max_gqa,
                    min_seq_q=min_sq_base,
                    max_blocks=max_b,
                    cfg=cfg,
                )
            )
    return rules


def _trim_sparse_union_d256_runs(
    raw: list[tuple[int, SparseUnionConfig]],
    base_sq: list[tuple[int, SparseUnionConfig]],
) -> list[tuple[int, SparseUnionConfig]]:
    trimmed = list(raw)
    base_max_ub = base_sq[-1][0] if base_sq else 0
    while (
        trimmed
        and trimmed[-1][1] is None
        and (trimmed[-2][0] if len(trimmed) >= 2 else 0) >= base_max_ub
    ):
        trimmed.pop()
    rem = list(base_sq)
    while (
        trimmed
        and rem
        and trimmed[-1] == rem[-1]
        and (trimmed[-2][0] if len(trimmed) >= 2 else 0) == (rem[-2][0] if len(rem) >= 2 else 0)
    ):
        trimmed.pop()
        rem.pop()
    return trimmed


def build_sparse_union_rules(
    report: StageReport[tuple[bool, int, int, int, int], SparseUnionConfig],
) -> tuple[SparseUnionRule, ...]:
    """Compress ``(per_query, d, gqa, seq_q, blks)`` winners into minimal ``SparseUnionRule``s."""
    by_shape = {r.shape: r.winner for r in report.results}
    out: list[SparseUnionRule] = []
    for pq in (True, False):
        pq_shapes = [s for s in by_shape if s[0] == pq]
        if not pq_shapes:
            continue
        min_sq_base = 16 if pq else 2
        blk_tiers = sorted({s[4] for s in pq_shapes})
        gqa_tiers = sorted({s[2] for s in pq_shapes})
        sq_tiers = sorted({s[3] for s in pq_shapes})
        d128_profs = {
            gqa: {
                sq: _compress_sparse_union_blocks(
                    by_shape,
                    blk_tiers,
                    per_query=pq,
                    head_dim=128,
                    gqa=gqa,
                    seq_q=sq,
                    keep_trailing_none=False,
                )
                for sq in sq_tiers
            }
            for gqa in gqa_tiers
        }

        for idx, gqa in enumerate(gqa_tiers):
            d256_clean = {
                sq: _compress_sparse_union_blocks(
                    by_shape,
                    blk_tiers,
                    per_query=pq,
                    head_dim=256,
                    gqa=gqa,
                    seq_q=sq,
                    keep_trailing_none=False,
                )
                for sq in sq_tiers
            }
            if d256_clean == d128_profs[gqa]:
                continue
            min_g = None if idx == 0 else _SPARSE_UNION_GQA_BOUNDS[gqa_tiers[idx - 1]] + 1
            max_g = _SPARSE_UNION_GQA_BOUNDS[gqa]
            d256_trimmed = {
                sq: _trim_sparse_union_d256_runs(
                    _compress_sparse_union_blocks(
                        by_shape,
                        blk_tiers,
                        per_query=pq,
                        head_dim=256,
                        gqa=gqa,
                        seq_q=sq,
                        keep_trailing_none=True,
                    ),
                    d128_profs[gqa][sq],
                )
                for sq in sq_tiers
            }
            out.extend(
                _emit_sparse_union_sq_rules(
                    per_query=pq,
                    d_val=256,
                    min_gqa=min_g,
                    max_gqa=max_g,
                    sq_tiers=sq_tiers,
                    min_sq_base=min_sq_base,
                    prof=d256_trimmed,
                )
            )

        base_runs: list[tuple[int | None, int, dict[int, list[tuple[int, SparseUnionConfig]]]]] = []
        for gqa in gqa_tiers:
            ub_gqa = _SPARSE_UNION_GQA_BOUNDS[gqa]
            prof = d128_profs[gqa]
            if base_runs and base_runs[-1][2] == prof:
                base_runs[-1] = (base_runs[-1][0], ub_gqa, prof)
            else:
                min_g = None if not base_runs else base_runs[-1][1] + 1
                base_runs.append((min_g, ub_gqa, prof))
        for min_g, max_g, prof in base_runs:
            eff_min = None if len(base_runs) == 1 else min_g
            out.extend(
                _emit_sparse_union_sq_rules(
                    per_query=pq,
                    d_val=None,
                    min_gqa=eff_min,
                    max_gqa=max_g,
                    sq_tiers=sq_tiers,
                    min_sq_base=min_sq_base,
                    prof=prof,
                )
            )
    return tuple(out)


def build_sparse_union_space(
    *,
    vendor: str,
    allowed_bms: tuple[int, ...],
    max_hash_ucap: int,
    bitonic_max_pad: int | Callable[[AcceleratorTarget], int],
    bitonic_pad_label: str,
) -> tuple[SpaceEntry[Any], ...]:
    """Build the shared 4-family search space for ``trellis_kv.sparse_union``."""
    max_bm = max(allowed_bms)
    pad_fn: Callable[[AcceleratorTarget], int]
    if isinstance(bitonic_max_pad, int):
        fixed_pad = bitonic_max_pad

        def _fixed_pad(_target: AcceleratorTarget, /) -> int:
            return fixed_pad

        pad_fn = _fixed_pad
        max_pad_axis: Any = fixed_pad
    else:
        pad_cb = bitonic_max_pad
        pad_fn = pad_cb

        def _max_pad_axis(target: AcceleratorTarget, _shape: object) -> tuple[int, ...]:
            return (pad_cb(target),)

        max_pad_axis = _max_pad_axis

    return (
        FixedCandidate(None, reason="baseline without sparse block union"),
        CandidateFamily(
            SparseUnionHashConfig,
            when=Guard(
                f"per-query hash requires >=2x block budget within {vendor} u_cap "
                f"({max_hash_ucap}) and >=2 grouped queries",
                lambda _t, s: (
                    s[0] and s[4] * 2 <= max_hash_ucap and min(32, max_bm // s[2], s[3]) >= 2
                ),
            ),
            axes={
                "bm": allowed_bms,
                "max_gq": (16, 32),
                "max_ucap": max_hash_ucap,
                "max_ratio": Refine(
                    lambda _t, s: tuple(r for r in (2, 3, 4, 5, 6, 8) if r * s[4] <= max_hash_ucap),
                    coarse=lambda _t, _s, vals: vals[-1],
                ),
            },
            where=(SPARSE_UNION_MIN_GROUP_GUARD,),
        ),
        CandidateFamily(
            SparseUnionBitonicConfig,
            when=Guard(
                f"per-query bitonic requires >=2x block budget within pad cap "
                f"({bitonic_pad_label}) and >=2 grouped queries",
                lambda t, s: s[0] and s[4] * 2 <= pad_fn(t) and min(16, 64 // s[2], s[3]) >= 2,
            ),
            axes={"bm": 64, "max_gq": 16, "max_ratio": 2, "max_pad": max_pad_axis},
        ),
        CandidateFamily(
            SparseUnionSharedConfig,
            when=Guard(
                "shared-mask union applies when per_query=False with >=2 grouped queries",
                lambda _t, s: (not s[0]) and min(32, max_bm // s[2], s[3]) >= 2,
            ),
            axes={"bm": allowed_bms, "max_gq": (16, 32)},
            where=(SPARSE_UNION_MIN_GROUP_GUARD,),
        ),
    )


class _HasSparseUnion(Protocol):
    sparse_union: SparseUnionTuning


def match_sparse_union_prod(
    arch: _HasSparseUnion, shape: tuple[bool, int, int, int, int]
) -> SparseUnionConfig:
    """Look up production ``sparse_union`` config for ``(per_query, d, gqa, seq_q, blks)``."""
    per_query, d, gqa, seq_q, blks = shape
    cfg = match_sparse_union_config(
        arch.sparse_union.rules,
        head_dim=d,
        gqa=gqa,
        seq_q=seq_q,
        max_blocks=blks,
        per_query=per_query,
    )
    if isinstance(cfg, SparseUnionHashConfig) and cfg.max_ratio * blks > cfg.max_ucap:
        return replace(cfg, max_ratio=max(2, cfg.max_ucap // blks))
    return cfg


def make_pool(
    dev: torch.device,
    d: int,
    num_pages: int,
    *,
    bpw: int = 4,
    kv_heads: int = KV_HEADS,
) -> TrellisKVPagePool:
    """Create and encode a deterministic synthetic TrellisKVPagePool on ``dev``."""
    gen = torch.Generator(device=dev).manual_seed(42 + bpw)
    k = torch.randn((num_pages, 64, kv_heads, d), generator=gen, device=dev, dtype=torch.bfloat16)
    v = torch.randn((num_pages, 64, kv_heads, d), generator=gen, device=dev, dtype=torch.bfloat16)
    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, d, page_tokens=64, key_bpw=bpw, value_bpw=bpw, device=dev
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


def make_q(
    dev: torch.device, d: int, m: int, seed_base: int, *, kv_heads: int = KV_HEADS
) -> torch.Tensor:
    """Create a deterministic bf16 query tensor matching decode/MTP/prefill ``m`` buckets."""
    seq_q, gqa = ((1, m) if m <= 8 else (m // 8, 8)) if m <= 32 else (m, 4)
    gen = torch.Generator(device=dev).manual_seed(seed_base + d + m)
    return torch.randn(
        (1, seq_q, kv_heads * gqa, d), generator=gen, device=dev, dtype=torch.bfloat16
    )


def run_attn(
    q: torch.Tensor,
    *,
    backend: TrellisKVBackend,
    pool: TrellisKVPagePool | None = None,
    pages: tuple[torch.Tensor | None, torch.Tensor | None, int] | None = None,
    sparse: tuple[torch.Tensor, torch.Tensor] | None = None,
    tail: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    window: tuple[int, int] = (-1, -1),
    is_causal: bool = False,
    query_offset_scalar: int = -1,
    convrot_group_size: int = 0,
) -> torch.Tensor:
    """Invoke production ``run_trellis_kv_attention_dispatch`` with an injected backend."""
    dev = q.device
    if pool is None:
        key_bpw = value_bpw = 4
        kv_heads = int(tail[0].shape[2]) if tail is not None else KV_HEADS
        wpb = (4 * q.shape[-1]) // 32
        empty_bs = torch.empty((0, kv_heads, 64, wpb), dtype=torch.uint32, device=dev)
        empty_sc = torch.empty((0, kv_heads, 64), dtype=torch.float32, device=dev)
        k_bs, k_sc, v_bs, v_sc = empty_bs, empty_sc, empty_bs, empty_sc
    else:
        key_bpw = int(pool.key_bpw)
        value_bpw = int(pool.value_bpw)
        k_bs, k_sc, v_bs, v_sc = pool.buffers()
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
        is_causal=is_causal,
        active_pages_hint=hint,
        window_left=window[0],
        window_right=window[1],
        query_offset_scalar=query_offset_scalar,
        convrot_group_size=convrot_group_size,
        key_bpw=key_bpw,
        value_bpw=value_bpw,
        backend=backend,
    )
    return out


def make_frozen_spill_probe[CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    kernel_for_cfg: Callable[[CfgT], object],
    make_be: Callable[[int, CfgT], TrellisKVBackend],
) -> Callable[[tuple[int, int], CfgT], int]:
    """Build a worst-case bpw=6 windowed register/scratch spill probe for frozen kernels."""
    pools_bpw6 = {d: make_pool(dev, d, 2, bpw=6) for d in (128, 256)}
    probe_pages = (
        torch.arange(2, dtype=torch.int32, device=dev).unsqueeze(0),
        torch.tensor([2], dtype=torch.int32, device=dev),
        2,
    )
    probe_q = {d: make_q(dev, d, 64, 150) for d in (128, 256)}

    def spills(shape: tuple[int, int], cfg: CfgT) -> int:
        d = shape[0]
        return max_kernel_spills(
            target,
            [
                (
                    kernel_for_cfg(cfg),
                    lambda: run_attn(
                        probe_q[d],
                        pool=pools_bpw6[d],
                        pages=probe_pages,
                        window=(64, 0),
                        backend=make_be(d, cfg),
                    ),
                )
            ],
        )

    return spills


def prepare_frozen_stage[CfgT](
    dev: torch.device,
    *,
    make_be: Callable[[int, CfgT], TrellisKVBackend],
    spills_fn: Callable[[tuple[int, int], CfgT], int | None] | None = None,
) -> StageHarness[tuple[int, int], CfgT]:
    """Bind 2k/8k/32k x bpw=(4, 6) geomean runners for frozen paged attention."""
    pools = {
        (d, bpw): make_pool(dev, d, max(FROZEN_PAGE_COUNTS), bpw=bpw)
        for d in (128, 256)
        for bpw in FROZEN_BPWS
    }

    def runners(shape: tuple[int, int]) -> list[Callable[[CfgT], torch.Tensor]]:
        d, m = shape
        q = make_q(dev, d, m, 100)
        workloads = [
            (
                bpw,
                (
                    torch.arange(n, dtype=torch.int32, device=dev).unsqueeze(0),
                    torch.tensor([n], dtype=torch.int32, device=dev),
                    n,
                ),
            )
            for n in FROZEN_PAGE_COUNTS
            for bpw in FROZEN_BPWS
        ]
        return [
            lambda cfg, bpw=bpw, w=w: run_attn(
                q, pool=pools[(d, bpw)], pages=w, backend=make_be(d, cfg)
            )
            for bpw, w in workloads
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
    # Probe all 3 sparse+window regimes of trellis_kv_live_tail_attn_kernel:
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
            torch.randn((1, seq_q, KV_HEADS * 8, d), device=dev, dtype=torch.bfloat16),
            (
                torch.randn((1, 256, KV_HEADS, d), device=dev, dtype=torch.bfloat16),
                torch.randn((1, 256, KV_HEADS, d), device=dev, dtype=torch.bfloat16),
                torch.tensor([256], dtype=torch.int32, device=dev),
            ),
            (
                torch.arange(16, dtype=torch.int32, device=dev)
                .view(1, 1, 1, 16)
                .expand(1, seq_q, KV_HEADS, 16)
                .contiguous(),
                torch.full((1, seq_q), 16, dtype=torch.int32, device=dev),
            ),
        )

    return {d: tuple(_one(d, seq_q) for seq_q in (1, 2, 64)) for d in (128, 256)}


_TAIL_I64_SIG: dict[str, str] = {
    "q_ptr": "*bf16",
    "tk_ptr": "*bf16",
    "tv_ptr": "*bf16",
    "tail_len_ptr": "*i32",
    "tail_out_ptr": "*fp32",
    "tail_lse_ptr": "*fp32",
    "q_sb": "i64",
    "q_sh": "i64",
    "q_ss": "i64",
    "tk_sb": "i64",
    "tk_sh": "i64",
    "tk_st": "i64",
    "tv_sb": "i64",
    "tv_sh": "i64",
    "tv_st": "i64",
    "seq_q": "i32",
    "tail_cap": "i32",
    "m_pad_tail": "i32",
    "tail_split_k": "i32",
    "num_eff_heads": "i32",
    "sm_scale": "fp32",
    "tail_left": "i64",
    "tail_right": "i64",
    "tail_mask_ptr": "*i32",
    "tm_sb": "i64",
    "tm_sh": "i64",
    "tm_sq": "i64",
    "mask_words": "i32",
}
_TAIL_I64_ATTRS = {(idx,): [["tt.divisibility", 16]] for idx in range(6)}


def _tail_i64_spills(
    target: AcceleratorTarget,
    shape: tuple[int, int],
    cfg: TailConfig,
) -> int:
    """Compile general-i64 live-tail regimes matching offline zero-spill compile tests."""
    d, m = shape
    is_hip = target.backend == "hip"
    assert target.architecture is not None
    if is_hip:
        gpu_target = GPUTarget("hip", target.architecture, 32)
        gqa, pack_modes = 8, (True,)
    else:
        gpu_target = GPUTarget("cuda", int(target.architecture.removeprefix("sm")), 32)
        gqa, pack_modes = 4, ((True, False) if m <= 64 else (False,))

    worst = 0
    options: dict[str, Any] = {"num_warps": cfg.warps, "num_stages": cfg.stages}
    for pack_gqa in pack_modes:
        for sparse_tail, sparse_pq in ((False, False), (True, False), (True, True)):
            compiled = triton.compile(
                ASTSource(
                    trellis_kernels.trellis_kv_live_tail_attn_kernel,
                    _TAIL_I64_SIG,
                    constexprs={
                        "gqa": gqa,
                        "pack_gqa": pack_gqa,
                        "has_left": True,
                        "has_right": True,
                        "block_m": cfg.bm,
                        "block_n": cfg.bn,
                        "head_dim": d,
                        "sparse_tail": sparse_tail,
                        "sparse_per_head": sparse_tail,
                        "sparse_per_query": sparse_pq,
                    },
                    attrs=_TAIL_I64_ATTRS,
                ),
                target=gpu_target,
                options=options,
            )
            if compiled is not None:
                worst = max(worst, compiled_spills(compiled, include_amd_sgpr=is_hip))
    return worst


def prepare_tail_stage(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[int, TailConfig], TrellisKVBackend],
) -> StageHarness[tuple[int, int], TailConfig]:
    """Bind short+long (64/256) live-tail runners and runtime + general-i64 spill probes."""
    probe_inputs = _make_tail_probes(dev)
    empty_pages = (None, torch.zeros((1,), dtype=torch.int32, device=dev), 0)

    def spills(shape: tuple[int, int], cfg: TailConfig) -> int:
        be = make_be(shape[0], cfg)
        rt_spills = max_kernel_spills(
            target,
            [
                (
                    trellis_kernels.trellis_kv_live_tail_attn_kernel,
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
            ],
        )
        return max(rt_spills, _tail_i64_spills(target, shape, cfg))

    def runners(shape: tuple[int, int]) -> list[Callable[[TailConfig], torch.Tensor]]:
        d, m = shape
        q = make_q(dev, d, m, 200)
        workloads = []
        for tlen in TAIL_LENS:
            gen = torch.Generator(device=dev).manual_seed(250 + d + m + tlen)
            tail = (
                torch.randn(
                    (1, tlen, KV_HEADS, d), generator=gen, device=dev, dtype=torch.bfloat16
                ),
                torch.randn(
                    (1, tlen, KV_HEADS, d), generator=gen, device=dev, dtype=torch.bfloat16
                ),
                torch.tensor([tlen], dtype=torch.int32, device=dev),
            )
            workloads.append(tail)
        return [lambda cfg, t=t: run_attn(q, backend=make_be(d, cfg), tail=t) for t in workloads]

    return StageHarness(runners=runners, spills=spills)


def prepare_sparse_union_stage(
    dev: torch.device,
    *,
    make_be: Callable[[bool, SparseUnionConfig], TrellisKVBackend],
) -> StageHarness[tuple[bool, int, int, int, int], SparseUnionConfig]:
    """Bind per-query (drift 2/32) and shared-mask sparse-union routing runners."""
    num_pages = 256
    pools = {d: make_pool(dev, d, num_pages) for d in (128, 256)}
    pages = (
        torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0),
        torch.tensor([num_pages], dtype=torch.int32, device=dev),
        num_pages,
    )

    def runners(
        shape: tuple[bool, int, int, int, int],
    ) -> list[Callable[[SparseUnionConfig], torch.Tensor]]:
        per_query, d, gqa, seq_q, max_blocks = shape
        gen = torch.Generator(device=dev).manual_seed(
            300 + int(per_query) * 17 + d + gqa + seq_q + max_blocks
        )
        q = torch.randn(
            (1, seq_q, KV_HEADS * gqa, d), generator=gen, device=dev, dtype=torch.bfloat16
        )
        base = torch.arange(max_blocks, dtype=torch.int32, device=dev)
        if not per_query:
            # Shared-mask union activates only with a bounded sparse window + query offsets.
            # Place blocks at the end of the page cache so causal masking spans the diagonal.
            total_blks = num_pages * 16
            shared_base = torch.arange(
                total_blks - max_blocks, total_blks, dtype=torch.int32, device=dev
            )
            bt = shared_base.view(1, 1, max_blocks).expand(1, KV_HEADS, max_blocks).contiguous()
            nb = torch.tensor([max_blocks], dtype=torch.int32, device=dev)
            q_offset = num_pages * 64 - seq_q
            return [
                lambda cfg: run_attn(
                    q,
                    pool=pools[d],
                    pages=pages,
                    sparse=(bt, nb),
                    is_causal=True,
                    query_offset_scalar=q_offset,
                    backend=make_be(False, cfg),
                )
            ]
        nb_pq = torch.full((1, seq_q), max_blocks, dtype=torch.int32, device=dev)
        sparse_regimes = [
            (
                (
                    (
                        base[None, :]
                        + (torch.arange(seq_q, dtype=torch.int32, device=dev) * step)[:, None]
                    )
                    % (num_pages * 16)
                )
                .view(1, seq_q, 1, max_blocks)
                .expand(1, seq_q, KV_HEADS, max_blocks)
                .contiguous(),
                nb_pq,
            )
            for step in (2, 32)
        ]
        return [
            lambda cfg, sp=sp: run_attn(
                q,
                pool=pools[d],
                pages=pages,
                sparse=sp,
                backend=make_be(True, cfg),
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
    """Bind ``trellis_kv_split_reduce_unrotate_kernel`` across decode/prefill & D=128/256."""
    is_hip = target.backend == "hip"
    extra_kw: dict[str, Any] = lds_only_fence_options(True) if is_hip else {}
    reduce_kernel: Any = trellis_kernels.trellis_kv_split_reduce_unrotate_kernel

    def _make_runner(split_k: int, seq_q: int, d: int) -> Callable[[_ReduceCfg], torch.Tensor]:
        kv_heads, gqa = KV_HEADS, 8
        q_heads = kv_heads * gqa
        m_out = seq_q * gqa
        total_rows = seq_q * q_heads
        gen = torch.Generator(device=dev).manual_seed(400 + split_k + seq_q * 7 + d)
        out_rot = torch.randn(
            (1, kv_heads, split_k, m_out, d), generator=gen, device=dev, dtype=torch.float32
        )
        lse = torch.randn(
            (1, kv_heads, split_k, m_out), generator=gen, device=dev, dtype=torch.float32
        )
        dummy = torch.empty((1,), device=dev, dtype=torch.float32)
        final_out = torch.empty((1, seq_q, q_heads, d), device=dev, dtype=torch.bfloat16)
        final_lse = torch.empty((1, q_heads, seq_q), device=dev, dtype=torch.float32)

        def _run(cfg: _ReduceCfg) -> torch.Tensor:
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
                    gqa=gqa,
                    pack_gqa=True,
                    head_dim=d,
                    has_frozen=True,
                    has_tail=False,
                    has_sinks=False,
                    block_s=cfg.block_s,
                    accelerator_backend=target.backend,
                    recip_scale=is_hip,
                    num_warps=cfg.warps,
                    **extra_kw,
                )
            return final_out

        return _run

    spill_probes = {d: _make_runner(32, 1, d) for d in (128, 256)}

    def runners(split_k: int) -> list[Callable[[_ReduceCfg], torch.Tensor]]:
        return [_make_runner(split_k, seq_q, d) for seq_q in (1, 16) for d in (128, 256)]

    def spills(_split_k: int, cfg: _ReduceCfg) -> int:
        return max_kernel_spills(
            target,
            [(reduce_kernel, [lambda fn=fn: fn(cfg) for fn in spill_probes.values()])],
        )

    return StageHarness(runners=runners, spills=spills)


def make_encoder_runner[CfgT](
    dev: torch.device,
    *,
    num_pages: int,
    d: int,
    bpw: int,
    seed_base: int,
    make_be: Callable[[CfgT], TrellisKVBackend],
    freeze_fn: Callable[..., object] = freeze_trellis_kv_pages_dispatch,
) -> Callable[[CfgT], torch.Tensor]:
    """Build a deterministic Viterbi page-encoder benchmark runner for ``(num_pages, d, bpw)``."""
    gen = torch.Generator(device=dev).manual_seed(seed_base + num_pages + d + bpw)
    k = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
    v = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
    pids = torch.arange(num_pages, dtype=torch.int32, device=dev)
    pool = TrellisKVPagePool.empty(
        num_pages, 2, d, page_tokens=64, key_bpw=bpw, value_bpw=bpw, device=dev
    )

    def _run(cfg: CfgT) -> torch.Tensor:
        freeze_fn(
            k,
            v,
            pids,
            pool.key_bitstreams,
            pool.key_scale,
            pool.value_bitstreams,
            pool.value_scale,
            key_bpw=bpw,
            value_bpw=bpw,
            backend=make_be(cfg),
        )
        return pool.key_bitstreams

    return _run


def register_tail_stage[ArchT, BackendT: TrellisKVBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    vendor_name: str,
    space: tuple[SpaceEntry[TailConfig], ...],
    spill_key: Callable[[tuple[int, int], TailConfig], Hashable],
    tail_overrides: Mapping[str, object],
) -> StageDefinition[tuple[int, int], TailConfig]:
    """Register a vendor ``trellis_kv.tail`` stage backed by ``vendor.rules_backend``."""

    def _prepare(
        dev: torch.device, target: AcceleratorTarget
    ) -> StageHarness[tuple[int, int], TailConfig]:
        make_be = vendor.rules_backend(
            target,
            "tail",
            lambda d, cfg: Rule(d=d, cfg=cfg),
            stage_overrides=tail_overrides,
        )
        return prepare_tail_stage(dev, target, make_be=make_be)

    return register_stage(
        StageDefinition(
            stage_id="trellis_kv.tail",
            backends=vendor.backends,
            description=(
                f"Tune {vendor_name} tail.rules across tail_len=64/256 with 3-regime spill checks."
            ),
            tuning=vendor.tuning,
            rules_field="tail",
            shapes=TAIL_SHAPES,
            space=space,
            spill_key=spill_key,
            prod_cfg=lambda arch, s: match_rule(arch.tail.rules, head_dim=s[0], m=s[1]),
            build_rules=build_dm_rules,
            candidate_rule=lambda s, c: Rule(d=s[0], max_m=s[1], cfg=c),
            prepare=_prepare,
        )
    )


def register_reduce_stage[ArchT, BackendT, CfgT: Hashable](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    description: str,
    space: tuple[SpaceEntry[CfgT], ...],
) -> StageDefinition[int, CfgT]:
    """Register a vendor ``trellis_kv.reduce`` stage."""
    return register_stage(
        StageDefinition(
            stage_id="trellis_kv.reduce",
            backends=vendor.backends,
            description=description,
            tuning=vendor.tuning,
            rules_field="reduce",
            shapes=REDUCE_SHAPES,
            space=space,
            spill_key=lambda _s, c: c,
            prod_cfg=lambda arch, sk: match_split_k_rule(
                arch.reduce.rules, has_frozen=True, split_k=sk
            ),
            build_rules=build_reduce_rules,
            candidate_rule=lambda sk, c: ReduceRule(max_split_k=sk, cfg=c),
            prepare=prepare_reduce_stage,
        )
    )


def register_sparse_union_stage[ArchT, BackendT: TrellisKVBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    vendor_name: str,
    allowed_bms: tuple[int, ...],
    max_hash_ucap: int,
    bitonic_max_pad: int | Callable[[AcceleratorTarget], int],
    bitonic_pad_label: str,
) -> StageDefinition[tuple[bool, int, int, int, int], SparseUnionConfig]:
    """Register a vendor ``trellis_kv.sparse_union`` stage backed by ``vendor.rules_backend``."""

    def _prepare(
        dev: torch.device, target: AcceleratorTarget
    ) -> StageHarness[tuple[bool, int, int, int, int], SparseUnionConfig]:
        make_be = vendor.rules_backend(
            target,
            "sparse_union",
            lambda pq, cfg: SparseUnionRule(per_query=pq, cfg=cfg),
        )
        return prepare_sparse_union_stage(dev, make_be=make_be)

    return register_stage(
        StageDefinition(
            stage_id="trellis_kv.sparse_union",
            backends=vendor.backends,
            description=(
                f"Tune {vendor_name} per-query and shared sparse_union.rules across gqa=4/8/16."
            ),
            tuning=vendor.tuning,
            rules_field="sparse_union",
            shapes=SPARSE_UNION_SHAPES,
            space=build_sparse_union_space(
                vendor=vendor_name,
                allowed_bms=allowed_bms,
                max_hash_ucap=max_hash_ucap,
                bitonic_max_pad=bitonic_max_pad,
                bitonic_pad_label=bitonic_pad_label,
            ),
            prod_cfg=match_sparse_union_prod,
            build_rules=build_sparse_union_rules,
            candidate_rule=lambda s, c: SparseUnionRule(per_query=s[0], cfg=c),
            prepare=_prepare,
        )
    )


__all__ = [
    "FROZEN_BPWS",
    "FROZEN_PAGE_COUNTS",
    "KV_HEADS",
    "REDUCE_SHAPES",
    "SPARSE_UNION_MIN_GROUP_GUARD",
    "SPARSE_UNION_SHAPES",
    "TAIL_LENS",
    "TAIL_SHAPES",
    "build_dm_rules",
    "build_reduce_rules",
    "build_sparse_union_rules",
    "build_sparse_union_space",
    "make_encoder_runner",
    "make_frozen_spill_probe",
    "make_pool",
    "make_q",
    "match_sparse_union_prod",
    "prepare_frozen_stage",
    "prepare_reduce_stage",
    "prepare_sparse_union_stage",
    "prepare_tail_stage",
    "register_reduce_stage",
    "register_sparse_union_stage",
    "register_tail_stage",
    "run_attn",
]
