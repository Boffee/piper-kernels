"""Shared GPU workload harnesses for Trellis KV autotuning (used by AMD & NVIDIA stages)."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

import torch

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import TrellisKVPagePool
from piper_kernels.attention._trellis_kv import kernels as trellis_kernels
from piper_kernels.attention._trellis_kv._tuning import (
    ReduceConfig,
    ReduceRule,
    Rule,
    SparseUnionRule,
    SparseUnionTuning,
    TailConfig,
    match_rule,
    match_sparse_union,
    match_split_k_rule,
)
from piper_kernels.attention._trellis_kv.contracts import TrellisKVBackend
from piper_kernels.attention._trellis_kv.dispatch import (
    freeze_trellis_kv_pages_dispatch,
    run_trellis_kv_attention_dispatch,
)

from ..engine import (
    FixedCandidate,
    Guard,
    SpaceEntry,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    all_launched_spills,
    compress_rules,
    register_stage,
    unaligned_spills,
)

KV_HEADS = 4
FROZEN_PAGE_COUNTS = (16, 32, 128, 512)
FROZEN_BPWS = (4, 6)
TAIL_LENS = (64, 256)
TAIL_SHAPES: tuple[tuple[int, int], ...] = tuple(
    (d, m) for d in (128, 256) for m in (1, 8, 16, 32, 64, 128, 256)
)
REDUCE_SHAPES: tuple[int, ...] = (4, 8, 16, 32)
_SPARSE_UNION_PQ_PAIRS: tuple[tuple[int, int], ...] = (
    (512, 1),
    (1024, 1),
    (2048, 1),
    (4096, 1),
    (256, 4),
    (512, 4),
    (1024, 4),
    (2048, 4),
    (4096, 4),
)
SPARSE_UNION_SHAPES: tuple[tuple[bool, int, int, int, int, int], ...] = tuple(
    (True, d, gqa, seq_q, blks, bt)
    for d in (128, 256)
    for gqa in (4, 8, 16)
    for seq_q in (8, 16, 64, 256)
    for blks, bt in _SPARSE_UNION_PQ_PAIRS
) + tuple(
    (False, d, gqa, seq_q, blks, bt)
    for d in (128, 256)
    for gqa in (4, 8, 16)
    for seq_q in (64, 256)
    for bt in (1, 4)
    for blks in (512, 2048)
)


def build_dm_rules[CfgT](report: StageReport[tuple[int, int], CfgT]) -> tuple[Rule[CfgT], ...]:
    """Compress winning ``(head_dim, m)`` attention configs into minimal ``Rule`` rows."""
    rows = compress_rules(report.results, exact_key=lambda s: s[0], range_key=lambda s: s[1])
    return tuple(Rule(d=d, max_m=max_m, cfg=cfg) for d, max_m, cfg in rows)


def build_reduce_rules(report: StageReport[int, ReduceConfig]) -> tuple[ReduceRule, ...]:
    """Compress winning Split-KV reduction configs into minimal ``ReduceRule`` rows."""
    rows = compress_rules(report.results, exact_key=lambda _s: 0, range_key=lambda s: s)
    return tuple(ReduceRule(max_split_k=max_sk, cfg=cfg) for _, max_sk, cfg in rows)


_SPARSE_UNION_GQA_BOUNDS = {4: 6, 8: 8, 16: 16}

type _SparseUnionRun1D = tuple[int, int | None]
type _CellAxis = Literal["gqa", "sq", "bt"]


@dataclass(frozen=True, slots=True)
class _SparseUnionCell:
    """One disjoint axis-aligned hyperrectangle of ``(d, gqa, seq_q, block_tokens)`` rules."""

    d: int | None
    gqa: tuple[int, int]
    sq: tuple[int, int]
    bt: tuple[int, int]
    runs: tuple[_SparseUnionRun1D, ...]


def _desired_sparse_union_ub_b(
    blks: int,
    *,
    per_query: bool,
    hash_cap_ub: int,
    bitonic_ub: int,
    max_band_blks: int | None,
) -> int:
    if not per_query:
        ub = max(blks, 8192)
    elif blks <= hash_cap_ub:
        ub = max(blks, hash_cap_ub)
    else:
        ub = max(blks, bitonic_ub)
    return min(ub, max_band_blks) if max_band_blks is not None else ub


def _compress_sparse_union_1d(
    pts: list[tuple[int, int | None]],
    *,
    per_query: bool,
    hash_cap_ub: int,
    bitonic_ub: int,
    max_band_blks: int | None,
    keep_trailing_none: bool,
) -> tuple[_SparseUnionRun1D, ...]:
    """Compress ascending ``(blks, bm)`` points for one ``block_tokens`` tier into minimal runs."""
    runs: list[_SparseUnionRun1D] = []
    for blks, bm in sorted(pts, key=lambda p: p[0]):
        if runs and runs[-1][1] == bm:
            runs[-1] = (blks, bm)
        else:
            runs.append((blks, bm))
    had_trailing_none = bool(runs and runs[-1][1] is None)
    if not keep_trailing_none:
        while runs and runs[-1][1] is None:
            runs.pop()
    if runs:
        last_b, last_bm = runs[-1]
        if last_bm is None:
            ub_b = max(last_b, max_band_blks) if max_band_blks is not None else last_b
        elif had_trailing_none:
            ub_b = last_b
        else:
            ub_b = _desired_sparse_union_ub_b(
                last_b,
                per_query=per_query,
                hash_cap_ub=hash_cap_ub,
                bitonic_ub=bitonic_ub,
                max_band_blks=max_band_blks,
            )
        runs[-1] = (ub_b, last_bm)
    return tuple(runs)


def _merge_cells_along_axis(
    cells: list[_SparseUnionCell], axis: _CellAxis
) -> list[_SparseUnionCell]:
    """Merge adjacent cells along index-range ``axis`` when all other fields match identically."""
    grouped: dict[_SparseUnionCell, list[tuple[int, int]]] = {}
    sentinel = (-1, -1)
    for cell in cells:
        rng: tuple[int, int] = getattr(cell, axis)
        key = replace(cell, **{axis: sentinel})
        grouped.setdefault(key, []).append(rng)
    merged: list[_SparseUnionCell] = []
    for key, ranges in grouped.items():
        ranges.sort()
        collapsed: list[tuple[int, int]] = []
        for lo, hi in ranges:
            if collapsed and collapsed[-1][1] + 1 == lo:
                collapsed[-1] = (collapsed[-1][0], hi)
            else:
                collapsed.append((lo, hi))
        for rng in collapsed:
            merged.append(replace(key, **{axis: rng}))
    return merged


def _merge_cells_across_d(cells: list[_SparseUnionCell]) -> list[_SparseUnionCell]:
    """Collapse identical ``d=128`` and ``d=256`` cells into ``d=None``."""
    by_rest: dict[_SparseUnionCell, set[int | None]] = {}
    for cell in cells:
        by_rest.setdefault(replace(cell, d=None), set()).add(cell.d)
    out: list[_SparseUnionCell] = []
    for base_cell, ds in by_rest.items():
        if ds == {128, 256}:
            out.append(base_cell)
        else:
            for d_val in sorted(d for d in ds if d is not None):
                out.append(replace(base_cell, d=d_val))
    return out


def _sq_tier_bounds(sq_tiers: list[int], min_sq_base: int) -> list[tuple[int, int | None]]:
    """Map sorted ``seq_q`` anchor tiers to disjoint inclusive ``(min_seq_q, max_seq_q)`` bounds."""
    lows = [
        min_sq_base if idx == 0 else (sq if sq <= 2 * sq_tiers[idx - 1] else sq // 2)
        for idx, sq in enumerate(sq_tiers)
    ]
    return [
        (lows[idx], lows[idx + 1] - 1 if idx + 1 < len(lows) else None) for idx in range(len(lows))
    ]


def _bt_tier_bounds(bt_tiers: list[int]) -> list[tuple[int | None, int | None]]:
    """Map sorted ``block_tokens`` tiers to disjoint inclusive ``(min_bt, max_bt)`` bounds."""
    return [
        (
            None if idx == 0 else bt_tiers[idx - 1] + 1,
            None if idx + 1 == len(bt_tiers) else bt_tiers[idx],
        )
        for idx in range(len(bt_tiers))
    ]


def _emit_merged_cells(
    cells: list[_SparseUnionCell],
    *,
    per_query: bool,
    gqa_tiers: list[int],
    sq_tiers: list[int],
    bt_tiers: list[int],
    min_sq_base: int,
) -> list[SparseUnionRule]:
    """Merge identical disjoint cells along ``bt -> sq -> gqa -> d`` and emit flat rules."""
    merged = _merge_cells_along_axis(cells, "bt")
    merged = _merge_cells_along_axis(merged, "sq")
    merged = _merge_cells_along_axis(merged, "gqa")
    merged = _merge_cells_across_d(merged)

    gqa_bounds = [
        (
            None if idx == 0 else _SPARSE_UNION_GQA_BOUNDS[gqa_tiers[idx - 1]] + 1,
            _SPARSE_UNION_GQA_BOUNDS[gqa],
        )
        for idx, gqa in enumerate(gqa_tiers)
    ]
    sq_bounds = _sq_tier_bounds(sq_tiers, min_sq_base)
    bt_bounds = _bt_tier_bounds(bt_tiers)

    merged.sort(key=lambda c: (c.d or 0, c.gqa[0], -c.sq[0], c.bt[0]))
    rules: list[SparseUnionRule] = []
    for cell in merged:
        g0, g1 = cell.gqa
        s0, s1 = cell.sq
        t0, t1 = cell.bt
        min_g, max_g = gqa_bounds[g0][0], gqa_bounds[g1][1]
        min_sq, max_sq = sq_bounds[s0][0], sq_bounds[s1][1]
        min_bt, max_bt = bt_bounds[t0][0], bt_bounds[t1][1]
        for max_b, bm in cell.runs:
            rules.append(
                SparseUnionRule(
                    per_query=per_query,
                    d=cell.d,
                    min_gqa=min_g,
                    max_gqa=max_g,
                    min_seq_q=min_sq,
                    max_seq_q=max_sq,
                    min_block_tokens=min_bt,
                    max_block_tokens=max_bt,
                    max_blocks=max_b,
                    bm=bm,
                )
            )
    return rules


def _build_band_runs(
    by_shape: Mapping[tuple[bool, int, int, int, int, int], int | None],
    *,
    per_query: bool,
    pairs: list[tuple[int, int]],
    gqa_tiers: list[int],
    sq_tiers: list[int],
    bt_tiers: list[int],
    hash_cap_ub: int,
    bitonic_ub: int,
    max_band_blks: int | None,
    later_runs: Mapping[tuple[int, int, int, int], tuple[_SparseUnionRun1D, ...]] | None = None,
) -> dict[tuple[int, int, int, int], tuple[_SparseUnionRun1D, ...]]:
    """Compress each ``(d, g_i, s_i, t_i)`` slice in one capacity band into 1-D block runs."""
    out: dict[tuple[int, int, int, int], tuple[_SparseUnionRun1D, ...]] = {}
    for d in (128, 256):
        for g_i, gqa in enumerate(gqa_tiers):
            for s_i, sq in enumerate(sq_tiers):
                for t_i, bt in enumerate(bt_tiers):
                    pts = [
                        (b, by_shape[(per_query, d, gqa, sq, b, bt)])
                        for b, pair_bt in pairs
                        if pair_bt == bt
                    ]
                    out[(d, g_i, s_i, t_i)] = _compress_sparse_union_1d(
                        pts,
                        per_query=per_query,
                        hash_cap_ub=hash_cap_ub,
                        bitonic_ub=bitonic_ub,
                        max_band_blks=max_band_blks,
                        keep_trailing_none=bool(later_runs and later_runs.get((d, g_i, s_i, t_i))),
                    )
    return out


def _cells_from_runs(
    band_runs: Mapping[tuple[int, int, int, int], tuple[_SparseUnionRun1D, ...]],
) -> list[_SparseUnionCell]:
    return [
        _SparseUnionCell(d=d, gqa=(g_i, g_i), sq=(s_i, s_i), bt=(t_i, t_i), runs=runs)
        for (d, g_i, s_i, t_i), runs in band_runs.items()
        if runs
    ]


def build_sparse_union_rules(
    report: StageReport[tuple[bool, int, int, int, int, int], int | None],
    *,
    hash_cap_ub: int = 2560,
    bitonic_ub: int = 4096,
) -> tuple[SparseUnionRule, ...]:
    """Compress ``(per_query, d, gqa, seq_q, blks, bt)`` ``bm`` winners into minimal rules."""
    by_shape = {r.shape: r.winner for r in report.results}
    out: list[SparseUnionRule] = []
    for pq in (True, False):
        pq_shapes = [s for s in by_shape if s[0] == pq]
        if not pq_shapes:
            continue
        blk_bt_pairs = sorted({(s[4], s[5]) for s in pq_shapes})
        gqa_tiers = sorted({s[2] for s in pq_shapes})
        sq_tiers = sorted({s[3] for s in pq_shapes})
        bt_tiers = sorted({s[5] for s in pq_shapes})
        min_sq_base = sq_tiers[0] if pq else 2
        if pq:
            low_pairs = [p for p in blk_bt_pairs if p[0] <= hash_cap_ub]
            high_pairs = [p for p in blk_bt_pairs if p[0] > hash_cap_ub]
            max_low_b = min(hash_cap_ub, min(p[0] for p in high_pairs) - 1) if high_pairs else None
            bands = tuple(b for b in ((low_pairs, max_low_b), (high_pairs, None)) if b[0])
        else:
            bands = ((blk_bt_pairs, None),)

        high_runs = (
            _build_band_runs(
                by_shape,
                per_query=pq,
                pairs=bands[1][0],
                gqa_tiers=gqa_tiers,
                sq_tiers=sq_tiers,
                bt_tiers=bt_tiers,
                hash_cap_ub=hash_cap_ub,
                bitonic_ub=bitonic_ub,
                max_band_blks=None,
            )
            if len(bands) == 2
            else {}
        )
        low_runs = _build_band_runs(
            by_shape,
            per_query=pq,
            pairs=bands[0][0],
            gqa_tiers=gqa_tiers,
            sq_tiers=sq_tiers,
            bt_tiers=bt_tiers,
            hash_cap_ub=hash_cap_ub,
            bitonic_ub=bitonic_ub,
            max_band_blks=bands[0][1],
            later_runs=high_runs,
        )
        for band_runs in (low_runs, high_runs) if len(bands) == 2 else (low_runs,):
            out.extend(
                _emit_merged_cells(
                    _cells_from_runs(band_runs),
                    per_query=pq,
                    gqa_tiers=gqa_tiers,
                    sq_tiers=sq_tiers,
                    bt_tiers=bt_tiers,
                    min_sq_base=min_sq_base,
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
) -> tuple[SpaceEntry[int | None], ...]:
    """Build the flat ``bm: int | None`` search space for ``trellis_kv.sparse_union``."""
    pad_fn: Callable[[AcceleratorTarget], int]
    if isinstance(bitonic_max_pad, int):
        fixed_pad = bitonic_max_pad

        def _fixed_pad(_target: AcceleratorTarget, /) -> int:
            return fixed_pad

        pad_fn = _fixed_pad
    else:
        pad_fn = bitonic_max_pad

    def _bm_allowed(bm: int) -> Guard[Any]:
        def _check(t: AcceleratorTarget, s: tuple[bool, int, int, int, int, int]) -> bool:
            pq, d, gqa, seq_q, blks, _bt = s
            if not pq:
                gq = min(32, bm // gqa, seq_q)
                return gq >= 2 and (bm == 64 or gq * gqa > bm // 2)
            if blks * 2 <= max_hash_ucap:
                gq = min(32, bm // gqa, seq_q)
                if gq < 2 or (bm > 64 and gq * gqa <= bm // 2):
                    return False
                return (not t.is_nvidia_cuda) or bm == 64 or d == 256
            return (
                bm == 64
                and blks * 2 <= pad_fn(t)
                and min(16, 64 // gqa, seq_q, pad_fn(t) // blks) >= 2
            )

        return Guard(
            f"tile bm={bm} fits {vendor} hash<={max_hash_ucap // 2} / "
            f"bitonic<={bitonic_pad_label} and fills >bm/2 rows",
            _check,
        )

    return (
        FixedCandidate(None, reason="baseline without sparse block union"),
        *(
            FixedCandidate(bm, reason=f"sparse union tile bm={bm}", when=_bm_allowed(bm))
            for bm in allowed_bms
        ),
    )


class _HasSparseUnion(Protocol):
    sparse_union: SparseUnionTuning


def match_sparse_union_prod(
    arch: _HasSparseUnion, shape: tuple[bool, int, int, int, int, int]
) -> int | None:
    """Return effective clamped ``sparse_union`` ``bm`` for ``(pq, d, gqa, seq_q, blks, bt)``."""
    per_query, d, gqa, seq_q, blks, block_tokens = shape
    sched = match_sparse_union(
        arch.sparse_union,
        head_dim=d,
        gqa=gqa,
        seq_q=seq_q,
        max_blocks=blks,
        per_query=per_query,
        block_tokens=block_tokens,
    )
    return None if sched is None else sched[1]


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


def run_attn(  # noqa: PLR0913
    q: torch.Tensor,
    *,
    backend: TrellisKVBackend,
    pool: TrellisKVPagePool | None = None,
    pages: tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
    sparse: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    block_tokens: int = 1,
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
    pt, np_ = pages if pages is not None else (None, None)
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
        block_tokens=block_tokens,
        tail_key=tk,
        tail_value=tv,
        tail_len=tlen,
        sinks=None,
        scale=1.0 / math.sqrt(q.shape[-1]),
        is_causal=is_causal,
        window_left=window[0],
        window_right=window[1],
        query_offset_scalar=query_offset_scalar,
        convrot_group_size=convrot_group_size,
        key_bpw=key_bpw,
        value_bpw=value_bpw,
        backend=backend,
    )
    return out


def prepare_frozen_stage[CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[int, CfgT], TrellisKVBackend],
    shapes: Sequence[tuple[int, int]],
    page_counts_for_m: Callable[[int], Sequence[int]] | None = None,
    include_amd_sgpr: Callable[[CfgT], bool] | None = None,
) -> StageHarness[tuple[int, int], CfgT]:
    """Bind short-to-long x bpw=(4, 6) runners and bpw=6 windowed spill probes for frozen KV."""
    pages_fn: Callable[[int], Sequence[int]] = (
        (lambda _m: FROZEN_PAGE_COUNTS) if page_counts_for_m is None else page_counts_for_m
    )
    max_pages = max(n for _, m in shapes for n in pages_fn(m))
    pools = {
        (d, bpw): make_pool(dev, d, max_pages, bpw=bpw) for d in (128, 256) for bpw in FROZEN_BPWS
    }
    # Keep separate 2-page pools so spill probes compile the unaligned num_pool_pages path.
    pools_bpw6 = {d: make_pool(dev, d, 2, bpw=6) for d in (128, 256)}
    probe_pages = (
        torch.arange(2, dtype=torch.int32, device=dev).unsqueeze(0),
        torch.tensor([2], dtype=torch.int32, device=dev),
    )
    probe_q = {d: make_q(dev, d, 64, 150) for d in (128, 256)}
    probe_bi_bt1 = torch.arange(32, dtype=torch.int32, device=dev).view(1, 1, 32)

    def spills(shape: tuple[int, int], cfg: CfgT) -> int:
        d = shape[0]
        be = make_be(d, cfg)
        check_sgpr = None if include_amd_sgpr is None else include_amd_sgpr(cfg)
        return all_launched_spills(
            target,
            [
                lambda: run_attn(
                    probe_q[d],
                    pool=pools_bpw6[d],
                    pages=probe_pages,
                    window=(64, 0),
                    backend=be,
                ),
                lambda: run_attn(
                    probe_q[d],
                    pool=pools_bpw6[d],
                    pages=probe_pages,
                    sparse=(probe_bi_bt1, None),
                    block_tokens=1,
                    window=(64, 0),
                    query_offset_scalar=64,
                    backend=be,
                ),
            ],
            include_amd_sgpr=check_sgpr,
        )

    def runners(shape: tuple[int, int]) -> list[Callable[[CfgT], torch.Tensor]]:
        d, m = shape
        q = make_q(dev, d, m, 100)
        workloads = [
            (
                bpw,
                (
                    torch.arange(n, dtype=torch.int32, device=dev).unsqueeze(0),
                    torch.tensor([n], dtype=torch.int32, device=dev),
                ),
            )
            for n in pages_fn(m)
            for bpw in FROZEN_BPWS
        ]
        return [
            lambda cfg, bpw=bpw, w=w: run_attn(
                q, pool=pools[(d, bpw)], pages=w, backend=make_be(d, cfg)
            )
            for bpw, w in workloads
        ]

    return StageHarness(runners=runners, spills=spills)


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


def prepare_tail_stage(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[int, TailConfig], TrellisKVBackend],
) -> StageHarness[tuple[int, int], TailConfig]:
    """Bind short+long (64/256) live-tail runners and runtime + general-i64 spill probes."""
    probe_inputs = _make_tail_probes(dev)
    empty_pages = (None, torch.zeros((1,), dtype=torch.int32, device=dev))

    def spills(shape: tuple[int, int], cfg: TailConfig) -> int:
        d, m = shape
        be = make_be(d, cfg)
        rt_probes = [
            lambda q_p=q_p, tail_p=tail_p, sparse_p=sparse_p, bt=bt: run_attn(
                q_p,
                backend=be,
                pages=empty_pages,
                tail=tail_p,
                sparse=sparse_p,
                block_tokens=bt,
                window=(128, 128),
            )
            for bt in (1, 4)
            for q_p, tail_p, sparse_p in probe_inputs[d]
        ]
        rt_spills = all_launched_spills(target, rt_probes)
        gqa = 8 if target.is_amd_hip else 4
        pack_modes = (True,) if target.is_amd_hip else ((True, False) if m <= 64 else (False,))
        i64_variants = tuple(
            (
                {},
                {
                    "gqa": gqa,
                    "pack_gqa": pack_gqa,
                    "sparse_tail": sparse_tail,
                    "sparse_per_head": sparse_tail,
                    "sparse_per_query": sparse_pq,
                    "block_tokens": bt,
                },
            )
            for pack_gqa in pack_modes
            for sparse_tail, sparse_pq, bt in (
                (False, False, 4),
                (True, False, 4),
                (True, True, 4),
                (True, False, 1),
                (True, True, 1),
            )
        )
        i64_spills = unaligned_spills(
            target,
            rt_probes[0],
            kernels=(trellis_kernels.trellis_kv_live_tail_attn_kernel,),
            keep_ptr_div16=True,
            widen_i64=lambda n: (
                n in ("tail_left", "tail_right") or n.endswith(("_sb", "_sh", "_ss", "_st", "_sq"))
            ),
            variants=i64_variants,
        )
        return max(rt_spills, i64_spills)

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
    make_be: Callable[[bool, int | None], TrellisKVBackend],
) -> StageHarness[tuple[bool, int, int, int, int, int], int | None]:
    """Bind per-query (low/high token drift) and shared-mask sparse-union routing runners."""
    num_pages = 256
    pools = {d: make_pool(dev, d, num_pages) for d in (128, 256)}
    pages = (
        torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0),
        torch.tensor([num_pages], dtype=torch.int32, device=dev),
    )

    def runners(
        shape: tuple[bool, int, int, int, int, int],
    ) -> list[Callable[[int | None], torch.Tensor]]:
        per_query, d, gqa, seq_q, max_blocks, block_tokens = shape
        total_blks = num_pages * (64 // block_tokens)
        gen = torch.Generator(device=dev).manual_seed(
            300 + int(per_query) * 17 + d + gqa + seq_q + max_blocks + block_tokens * 1009
        )
        q = torch.randn(
            (1, seq_q, KV_HEADS * gqa, d), generator=gen, device=dev, dtype=torch.bfloat16
        )
        base = torch.arange(max_blocks, dtype=torch.int32, device=dev)
        if not per_query:
            # Shared-mask union activates only with a bounded sparse window + query offsets.
            # Place blocks at the end of the page cache so causal masking spans the diagonal.
            shared_base = torch.arange(
                total_blks - max_blocks, total_blks, dtype=torch.int32, device=dev
            )
            bt = (
                shared_base.view(1, 1, 1, max_blocks)
                .expand(1, 1, KV_HEADS, max_blocks)
                .contiguous()
            )
            nb = torch.tensor([[max_blocks]], dtype=torch.int32, device=dev)
            q_offset = num_pages * 64 - seq_q
            return [
                lambda cfg: run_attn(
                    q,
                    pool=pools[d],
                    pages=pages,
                    sparse=(bt, nb),
                    block_tokens=block_tokens,
                    is_causal=True,
                    query_offset_scalar=q_offset,
                    backend=make_be(False, cfg),
                )
            ]
        nb_pq = torch.full((1, seq_q), max_blocks, dtype=torch.int32, device=dev)
        # Match token-level drift across block_tokens (8 / 128 tokens per query, capped at 12.5%
        # per-query turnover for small K so bt=1 K=256/512 don't degrade into 50% disjointness).
        step_lo = max(1, 8 // block_tokens)
        step_hi = max(step_lo, min(128 // block_tokens, max(1, max_blocks // 8)))
        sparse_regimes = [
            (
                (
                    (
                        base[None, :]
                        + (torch.arange(seq_q, dtype=torch.int32, device=dev) * step)[:, None]
                    )
                    % total_blks
                )
                .view(1, seq_q, 1, max_blocks)
                .expand(1, seq_q, KV_HEADS, max_blocks)
                .contiguous(),
                nb_pq,
            )
            for step in (step_lo, step_hi)
        ]
        return [
            lambda cfg, sp=sp: run_attn(
                q,
                pool=pools[d],
                pages=pages,
                sparse=sp,
                block_tokens=block_tokens,
                backend=make_be(True, cfg),
            )
            for sp in sparse_regimes
        ]

    return StageHarness(runners=runners)


_DEFAULT_REDUCE_WORKLOADS: tuple[tuple[int, int, int], ...] = (
    (KV_HEADS, 8, 1),
    (KV_HEADS, 8, 16),
)


def prepare_reduce_stage(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    workloads_for_split_k: Callable[[int], Sequence[tuple[int, int, int]]] | None = None,
) -> StageHarness[int, ReduceConfig]:
    """Bind ``trellis_kv_split_reduce_unrotate_kernel`` across decode/prefill & D=128/256."""
    extra_kw: dict[str, Any] = lds_only_fence_options(True) if target.is_amd_hip else {}
    reduce_kernel: Any = trellis_kernels.trellis_kv_split_reduce_unrotate_kernel
    workloads_fn: Callable[[int], Sequence[tuple[int, int, int]]] = (
        (lambda _sk: _DEFAULT_REDUCE_WORKLOADS)
        if workloads_for_split_k is None
        else workloads_for_split_k
    )

    def _make_runner(
        split_k: int,
        seq_q: int,
        d: int,
        *,
        kv_heads: int = KV_HEADS,
        gqa: int = 8,
    ) -> Callable[[ReduceConfig], torch.Tensor]:
        q_heads = kv_heads * gqa
        m_out = seq_q * gqa
        total_rows = seq_q * q_heads
        gen = torch.Generator(device=dev).manual_seed(400 + split_k + seq_q * 7 + d + kv_heads * 13)
        out_rot = torch.randn(
            (1, kv_heads, split_k, m_out, d), generator=gen, device=dev, dtype=torch.float32
        )
        lse = torch.randn(
            (1, kv_heads, split_k, m_out), generator=gen, device=dev, dtype=torch.float32
        )
        dummy = torch.empty((1,), device=dev, dtype=torch.float32)
        final_out = torch.empty((1, seq_q, q_heads, d), device=dev, dtype=torch.bfloat16)
        final_lse = torch.empty((1, q_heads, seq_q), device=dev, dtype=torch.float32)

        def _run(cfg: ReduceConfig) -> torch.Tensor:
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
                    num_warps=cfg.warps,
                    **extra_kw,
                )
            return final_out

        return _run

    spill_probes = {d: _make_runner(32, 1, d) for d in (128, 256)}

    def runners(split_k: int) -> list[Callable[[ReduceConfig], torch.Tensor]]:
        return [
            _make_runner(split_k, seq_q, d, kv_heads=kvh, gqa=gqa)
            for kvh, gqa, seq_q in workloads_fn(split_k)
            for d in (128, 256)
        ]

    def spills(_split_k: int, cfg: ReduceConfig) -> int:
        return all_launched_spills(
            target,
            [lambda fn=fn: fn(cfg) for fn in spill_probes.values()],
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


def register_frozen_stage[ArchT, BackendT: TrellisKVBackend, CfgT: Hashable](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    description: str,
    shapes: tuple[tuple[int, int], ...],
    space: tuple[SpaceEntry[Any], ...],
    spill_key: Callable[[tuple[int, int], CfgT], Hashable],
    page_counts_for_m: Callable[[int], Sequence[int]] | None = None,
    include_amd_sgpr: Callable[[CfgT], bool] | None = None,
    use_cuda_graph: bool = False,
) -> StageDefinition[tuple[int, int], CfgT]:
    """Register a vendor ``trellis_kv.frozen`` stage backed by ``vendor.rules_backend``."""

    def _prepare(
        dev: torch.device, target: AcceleratorTarget
    ) -> StageHarness[tuple[int, int], CfgT]:
        make_be = vendor.rules_backend(target, "frozen", lambda d, cfg: Rule(d=d, cfg=cfg))
        return prepare_frozen_stage(
            dev,
            target,
            make_be=make_be,
            shapes=shapes,
            page_counts_for_m=page_counts_for_m,
            include_amd_sgpr=include_amd_sgpr,
        )

    return register_stage(
        StageDefinition(
            stage_id="trellis_kv.frozen",
            backends=vendor.backends,
            description=description,
            tuning=vendor.tuning,
            rules_field="frozen",
            shapes=shapes,
            space=space,
            spill_key=spill_key,
            prod_cfg=lambda arch, s: match_rule(arch.frozen.rules, head_dim=s[0], m=s[1]),
            build_rules=build_dm_rules,
            candidate_rule=lambda s, c: Rule(d=s[0], max_m=s[1], cfg=c),
            prepare=_prepare,
            use_cuda_graph=use_cuda_graph,
        )
    )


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


def register_reduce_stage[ArchT, BackendT](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    description: str,
    space: tuple[SpaceEntry[ReduceConfig], ...],
    shapes: tuple[int, ...] = REDUCE_SHAPES,
    workloads_for_split_k: Callable[[int], Sequence[tuple[int, int, int]]] | None = None,
    use_cuda_graph: bool = False,
) -> StageDefinition[int, ReduceConfig]:
    """Register a vendor ``trellis_kv.reduce`` stage."""
    return register_stage(
        StageDefinition(
            stage_id="trellis_kv.reduce",
            backends=vendor.backends,
            description=description,
            tuning=vendor.tuning,
            rules_field="reduce",
            shapes=shapes,
            space=space,
            spill_key=lambda _s, c: c,
            prod_cfg=lambda arch, sk: match_split_k_rule(
                arch.reduce.rules, has_frozen=True, split_k=sk
            ),
            build_rules=build_reduce_rules,
            candidate_rule=lambda sk, c: ReduceRule(max_split_k=sk, cfg=c),
            prepare=lambda dev, target: prepare_reduce_stage(
                dev, target, workloads_for_split_k=workloads_for_split_k
            ),
            use_cuda_graph=use_cuda_graph,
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
) -> StageDefinition[tuple[bool, int, int, int, int, int], int | None]:
    """Register a vendor ``trellis_kv.sparse_union`` stage backed by ``vendor.rules_backend``."""

    def _prepare(
        dev: torch.device, target: AcceleratorTarget
    ) -> StageHarness[tuple[bool, int, int, int, int, int], int | None]:
        make_be = vendor.rules_backend(
            target,
            "sparse_union",
            lambda pq, bm: SparseUnionRule(per_query=pq, bm=bm),
        )
        return prepare_sparse_union_stage(dev, make_be=make_be)

    return register_stage(
        StageDefinition(
            stage_id="trellis_kv.sparse_union",
            backends=vendor.backends,
            description=(
                f"Tune {vendor_name} per-query and shared sparse_union.rules across "
                "gqa=4/8/16 and block_tokens=1/4."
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
            build_rules=lambda rep: build_sparse_union_rules(rep, hash_cap_ub=max_hash_ucap // 2),
            candidate_rule=lambda s, c: SparseUnionRule(per_query=s[0], bm=c),
            prepare=_prepare,
            coarse_anchor_only=False,
            use_cuda_graph=True,
        )
    )


__all__ = [
    "FROZEN_BPWS",
    "FROZEN_PAGE_COUNTS",
    "KV_HEADS",
    "REDUCE_SHAPES",
    "SPARSE_UNION_SHAPES",
    "TAIL_LENS",
    "TAIL_SHAPES",
    "build_dm_rules",
    "build_reduce_rules",
    "build_sparse_union_rules",
    "build_sparse_union_space",
    "make_encoder_runner",
    "make_pool",
    "make_q",
    "match_sparse_union_prod",
    "prepare_frozen_stage",
    "prepare_reduce_stage",
    "prepare_sparse_union_stage",
    "prepare_tail_stage",
    "register_frozen_stage",
    "register_reduce_stage",
    "register_sparse_union_stage",
    "register_tail_stage",
    "run_attn",
]
