"""Shared Triton-free pure integer geometry and stage preparation for 1-shot Trellis KV planning."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from ._tuning import Rule, SparseUnionTuning, TailConfig, match_rule, match_sparse_union
from .contracts import (
    EMPTY_KWARGS,
    TRELLIS_KV_SPARSE_BLOCK_TOKENS,
    AttentionInputs,
    AttentionPlan,
    FrozenPassPlan,
    HashUnionPlan,
)

if TYPE_CHECKING:
    import torch


class _FrozenTileConfig(Protocol):
    @property
    def bm(self) -> int: ...
    @property
    def tile(self) -> int: ...


def cdiv(a: int, b: int) -> int:
    """Return integer ceiling division ``ceil(a / b)`` without importing Triton."""
    return (a + b - 1) // b


def _next_power_of_2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


@dataclass(frozen=True, slots=True)
class BaseGeometry:
    """Pre-tuning shape geometry derived purely from ``AttentionInputs``."""

    gqa: int
    pack_gqa_tail: bool
    h_eff_tail: int
    m_real_tail: int
    blks4_per_page: int
    max_valid_blk: int
    wants_union: bool
    use_per_query_frozen: bool
    pack_gqa_frozen: bool
    h_eff_frozen: int
    total_tokens: int
    total_rows: int


@dataclass(frozen=True, slots=True)
class FrozenGeometry:
    """Frozen-stage padding, sparse-union capacity, bitonic warps, and Split-KV tile geometry."""

    use_sparse_union: bool
    frozen_group_q: int
    n_union_groups: int
    u_cap: int
    use_hash_union: bool
    needs_fallback: bool
    bitonic_union_pad: int
    bitonic_union_warps: int
    m_pad: int
    m_out: int
    m_pad_per_q: int
    m_out_per_q: int
    m_blocks: int
    total_tiles: int
    base_ctas: int
    bytes_per_split: int


@dataclass(frozen=True, slots=True)
class PreparedStages[FrozenT: _FrozenTileConfig]:
    """Shared geometry and rule matches prepared before vendor Split-K, reduce, and PDL choices."""

    base: BaseGeometry
    frozen: FrozenGeometry
    frozen_cfg: FrozenT | None
    fallback_cfg: FrozenT | None
    tail_cfg: TailConfig
    use_fused_small_tail: bool
    m_pad_tail: int
    m_blocks_tail: int
    tail_split_k: int


def compute_base_geometry(inp: AttentionInputs) -> BaseGeometry:
    """Compute vendor-neutral pre-tuning geometry from ``AttentionInputs``."""
    gqa = inp.q_heads // inp.kv_heads
    # PACK_GQA packs (q, gqa) into one M-tile when seq_q < 64 so low-M kernels fill tensor cores.
    pack_gqa_tail = inp.seq_q < 64
    h_eff_tail = inp.kv_heads if pack_gqa_tail else inp.q_heads
    m_real_tail = (gqa * inp.seq_q) if pack_gqa_tail else inp.seq_q
    blks4_per_page = inp.page_tokens // TRELLIS_KV_SPARSE_BLOCK_TOKENS
    max_valid_blk = inp.max_pages * blks4_per_page
    wants_union = (
        inp.has_frozen
        and 0 < max_valid_blk <= (1 << 27)
        and (inp.sparse_per_query or (inp.has_sparse_window and inp.seq_q > 1))
    )
    use_per_query_frozen = inp.is_sparse and (
        inp.sparse_per_query or (inp.has_sparse_window and inp.seq_q > 1)
    )
    pack_gqa_frozen = True if use_per_query_frozen else pack_gqa_tail
    h_eff_frozen = inp.kv_heads if use_per_query_frozen else h_eff_tail
    total_tokens = inp.batch * inp.seq_q
    return BaseGeometry(
        gqa=gqa,
        pack_gqa_tail=pack_gqa_tail,
        h_eff_tail=h_eff_tail,
        m_real_tail=m_real_tail,
        blks4_per_page=blks4_per_page,
        max_valid_blk=max_valid_blk,
        wants_union=wants_union,
        use_per_query_frozen=use_per_query_frozen,
        pack_gqa_frozen=pack_gqa_frozen,
        h_eff_frozen=h_eff_frozen,
        total_tokens=total_tokens,
        total_rows=total_tokens * inp.q_heads,
    )


def _empty_frozen_geometry(inp: AttentionInputs) -> FrozenGeometry:
    return FrozenGeometry(
        use_sparse_union=False,
        frozen_group_q=1,
        n_union_groups=1,
        u_cap=inp.max_blocks,
        use_hash_union=False,
        needs_fallback=False,
        bitonic_union_pad=32,
        bitonic_union_warps=4,
        m_pad=1,
        m_out=1,
        m_pad_per_q=1,
        m_out_per_q=1,
        m_blocks=0,
        total_tiles=0,
        base_ctas=0,
        bytes_per_split=0,
    )


def _match_fallback_m0[FrozenT: _FrozenTileConfig](
    rules: tuple[Rule[FrozenT], ...],
    *,
    head_dim: int,
    gqa: int,
) -> FrozenT | None:
    """Return a MODE 0 (``bm == 16``) fallback config for ``head_dim``, or ``None``."""
    if gqa > 16:
        return None
    matched = match_rule(rules, head_dim=head_dim, m=gqa)
    if matched.bm == 16:
        return matched
    eff_head_dim = 256 if head_dim == 256 else 128
    for rule in rules:
        if rule.d == eff_head_dim and rule.cfg.bm == 16:
            return rule.cfg
    return None


def _reconcile_union_with_frozen(
    union: tuple[int, int, int, bool] | None,
    *,
    frozen_bm: int,
    gqa: int,
    per_query: bool,
) -> tuple[int, int, int, bool] | None:
    """Ensure sparse-union grouping fits inside ``frozen_bm`` and uses MODE 1 (``bm >= 64``)."""
    if union is None or frozen_bm < 64:
        return None
    group_q, _union_bm, max_ratio, use_hash = union
    if group_q * gqa <= frozen_bm:
        return union
    shrunk_gq = min(group_q, frozen_bm // gqa)
    shrunk_ratio = min(shrunk_gq, max_ratio)
    if shrunk_gq < 2 or (per_query and shrunk_ratio < 2):
        return None
    return (shrunk_gq, frozen_bm, shrunk_ratio, use_hash)


def _estimate_frozen_tiles(
    inp: AttentionInputs,
    base: BaseGeometry,
    *,
    use_sparse_union: bool,
    u_cap: int,
    frozen_tile: int,
) -> int:
    if inp.is_sparse:
        tile_blks4 = frozen_tile // TRELLIS_KV_SPARSE_BLOCK_TOKENS
        hint_blks = (
            inp.max_blocks
            if inp.active_pages_hint <= 0
            else min(inp.max_blocks, inp.active_pages_hint * base.blks4_per_page)
        )
        est_blks = (
            min(u_cap, max(hint_blks, hint_blks + (hint_blks // 2)))
            if (use_sparse_union and inp.sparse_per_query)
            else hint_blks
        )
        return max(1, cdiv(est_blks, tile_blks4))
    hint_pages = (
        inp.max_pages if inp.active_pages_hint <= 0 else min(inp.max_pages, inp.active_pages_hint)
    )
    if inp.frozen_left >= 0:
        hint_pages = min(hint_pages, cdiv(inp.seq_q + inp.frozen_left, inp.page_tokens))
    return max(1, cdiv(max(1, hint_pages) * inp.page_tokens, frozen_tile))


def compute_frozen_geometry(
    inp: AttentionInputs,
    base: BaseGeometry,
    *,
    union: tuple[int, int, int, bool] | None,
    m_real_frozen: int,
    frozen_bm: int,
    frozen_tile: int,
    hash_max_dups: int,
    sparse_union_max_warps: int,
) -> FrozenGeometry:
    """Compute frozen-stage M-padding, sparse-union capacity, fallback, and tile counts."""
    use_sparse_union = union is not None
    use_compact_m_out = (frozen_bm == 16) and (not use_sparse_union)

    frozen_group_q = 1
    n_union_groups = 1
    u_cap = inp.max_blocks
    use_hash_union = False
    needs_fallback = False
    bitonic_union_pad = 32
    bitonic_union_warps = 4

    if union is not None:
        frozen_group_q, _union_bm, max_union_ratio, union_wants_hash = union
        if frozen_bm < 64 or frozen_group_q * base.gqa > frozen_bm:
            raise ValueError(
                f"Sparse-union group ({frozen_group_q} * gqa={base.gqa}) "
                f"exceeds frozen MODE 1 tile block_m={frozen_bm}"
            )
        n_union_groups = cdiv(inp.seq_q, frozen_group_q)
        u_cap = min(frozen_group_q * inp.max_blocks, max_union_ratio * inp.max_blocks)
        use_hash_union = bool(union_wants_hash and hash_max_dups > 0)
        needs_fallback = inp.sparse_per_query and (
            (u_cap < (frozen_group_q * inp.max_blocks))
            or (use_hash_union and inp.max_blocks > hash_max_dups)
        )
        if not use_hash_union:
            raw_items = (
                (frozen_group_q * inp.max_blocks) if inp.sparse_per_query else inp.max_blocks
            )
            bitonic_union_pad = max(32, _next_power_of_2(raw_items))
            bitonic_union_warps = min(sparse_union_max_warps, max(4, bitonic_union_pad // 256))
        m_pad_per_q = frozen_bm
        m_out_per_q = m_pad_per_q
        m_blocks = n_union_groups
        # Trailing 16 guard rows keep MODE 0 fallback's 16-row Q loads strictly in-bounds.
        m_pad = n_union_groups * frozen_bm + (16 if needs_fallback else 0)
        m_out = m_pad
    elif base.use_per_query_frozen:
        m_blocks_per_q = cdiv(base.gqa, frozen_bm)
        m_pad_per_q = m_blocks_per_q * frozen_bm
        m_out_per_q = base.gqa if use_compact_m_out else m_pad_per_q
        m_blocks = inp.seq_q * m_blocks_per_q
        m_pad = inp.seq_q * m_pad_per_q
        m_out = inp.seq_q * m_out_per_q
    else:
        m_pad_per_q = 1
        m_out_per_q = 1
        m_pad = cdiv(m_real_frozen, frozen_bm) * frozen_bm
        m_out = m_real_frozen if use_compact_m_out else m_pad
        m_blocks = m_pad // frozen_bm

    total_tiles = _estimate_frozen_tiles(
        inp,
        base,
        use_sparse_union=use_sparse_union,
        u_cap=u_cap,
        frozen_tile=frozen_tile,
    )

    base_ctas = inp.batch * base.h_eff_frozen * m_blocks
    bytes_per_split = inp.batch * base.h_eff_frozen * m_out * inp.head_dim * 4
    return FrozenGeometry(
        use_sparse_union=use_sparse_union,
        frozen_group_q=frozen_group_q,
        n_union_groups=n_union_groups,
        u_cap=u_cap,
        use_hash_union=use_hash_union,
        needs_fallback=needs_fallback,
        bitonic_union_pad=bitonic_union_pad,
        bitonic_union_warps=bitonic_union_warps,
        m_pad=m_pad,
        m_out=m_out,
        m_pad_per_q=m_pad_per_q,
        m_out_per_q=m_out_per_q,
        m_blocks=m_blocks,
        total_tiles=total_tiles,
        base_ctas=base_ctas,
        bytes_per_split=bytes_per_split,
    )


def compute_tail_geometry(
    inp: AttentionInputs,
    base: BaseGeometry,
    *,
    use_fused_small_tail: bool,
    tail_bm: int,
    tail_bn: int,
    tail_target_ctas: int,
    tail_max_splits: int,
) -> tuple[int, int, int]:
    """Return ``(m_pad_tail, m_blocks_tail, tail_split_k)`` for separate live-tail execution."""
    if not inp.has_tail or use_fused_small_tail:
        return 1, 0, 1
    m_pad_tail = cdiv(base.m_real_tail, tail_bm) * tail_bm
    m_blocks_tail = m_pad_tail // tail_bm
    tail_tiles = cdiv(inp.tail_cap, tail_bn)
    base_ctas_t = inp.batch * base.h_eff_tail * m_blocks_tail
    tail_split_k = min(
        max(1, tail_tiles),
        tail_max_splits,
        max(1, cdiv(tail_target_ctas, max(1, base_ctas_t))),
    )
    use_sparse_tail_mask = inp.is_sparse and (inp.tail_cap >= TRELLIS_KV_SPARSE_BLOCK_TOKENS)
    if use_sparse_tail_mask:
        # Each 32-bit tail-mask word covers 32 * 4 = 128 tokens inside _live_tail_attn_kernel.
        tail_split_k = max(tail_split_k, cdiv(tail_tiles, max(1, 128 // tail_bn)))
    return m_pad_tail, m_blocks_tail, tail_split_k


def prepare_attention_stages[FrozenT: _FrozenTileConfig](
    inp: AttentionInputs,
    *,
    sparse_union: SparseUnionTuning,
    frozen_rules: tuple[Rule[FrozenT], ...],
    tail_rules: tuple[Rule[TailConfig], ...],
    hash_max_dups: int,
    fused_tail_max_seq_q: int,
    fused_tail_max_cap: int,
    tail_target_ctas: int,
    tail_max_splits: int,
) -> PreparedStages[FrozenT]:
    """Resolve shared sparse-union, frozen, fallback, and live-tail geometry and rules."""
    base = compute_base_geometry(inp)
    union = (
        match_sparse_union(
            sparse_union.rules,
            head_dim=inp.head_dim,
            gqa=base.gqa,
            seq_q=inp.seq_q,
            max_blocks=inp.max_blocks,
            per_query=inp.sparse_per_query,
        )
        if base.wants_union
        else None
    )
    non_union_m_real = base.gqa if base.use_per_query_frozen else base.m_real_tail
    m_real_frozen = union[1] if union is not None else non_union_m_real

    frozen_cfg: FrozenT | None = None
    fallback_cfg: FrozenT | None = None
    if inp.has_frozen:
        frozen_cfg = match_rule(frozen_rules, head_dim=inp.head_dim, m=m_real_frozen)
        if union is not None:
            reconciled = _reconcile_union_with_frozen(
                union,
                frozen_bm=frozen_cfg.bm,
                gqa=base.gqa,
                per_query=inp.sparse_per_query,
            )
            if reconciled is None:
                union = None
                m_real_frozen = non_union_m_real
                frozen_cfg = match_rule(frozen_rules, head_dim=inp.head_dim, m=m_real_frozen)
            else:
                union = reconciled
        fg = compute_frozen_geometry(
            inp,
            base,
            union=union,
            m_real_frozen=m_real_frozen,
            frozen_bm=frozen_cfg.bm,
            frozen_tile=frozen_cfg.tile,
            hash_max_dups=hash_max_dups,
            sparse_union_max_warps=sparse_union.max_warps,
        )
        if fg.needs_fallback:
            fallback_cfg = _match_fallback_m0(frozen_rules, head_dim=inp.head_dim, gqa=base.gqa)
            if fallback_cfg is None:
                # Sparse-union overflow fallback requires MODE 0 (bm=16) and gqa <= 16.
                m_real_frozen = non_union_m_real
                frozen_cfg = match_rule(frozen_rules, head_dim=inp.head_dim, m=m_real_frozen)
                fg = compute_frozen_geometry(
                    inp,
                    base,
                    union=None,
                    m_real_frozen=m_real_frozen,
                    frozen_bm=frozen_cfg.bm,
                    frozen_tile=frozen_cfg.tile,
                    hash_max_dups=hash_max_dups,
                    sparse_union_max_warps=sparse_union.max_warps,
                )
    else:
        fg = _empty_frozen_geometry(inp)

    use_fused_small_tail = (
        inp.has_tail
        and (inp.seq_q <= fused_tail_max_seq_q)
        and (inp.tail_cap <= fused_tail_max_cap)
    )
    tail_cfg = match_rule(tail_rules, head_dim=inp.head_dim, m=base.m_real_tail)
    m_pad_tail, m_blocks_tail, tail_split_k = compute_tail_geometry(
        inp,
        base,
        use_fused_small_tail=use_fused_small_tail,
        tail_bm=tail_cfg.bm,
        tail_bn=tail_cfg.bn,
        tail_target_ctas=tail_target_ctas,
        tail_max_splits=tail_max_splits,
    )
    return PreparedStages(
        base=base,
        frozen=fg,
        frozen_cfg=frozen_cfg,
        fallback_cfg=fallback_cfg,
        tail_cfg=tail_cfg,
        use_fused_small_tail=use_fused_small_tail,
        m_pad_tail=m_pad_tail,
        m_blocks_tail=m_blocks_tail,
        tail_split_k=tail_split_k,
    )


def build_attention_plan[FrozenT: _FrozenTileConfig](  # noqa: PLR0913 - final plan assembly
    prep: PreparedStages[FrozenT],
    *,
    accel_backend: Literal["cuda", "hip"],
    eff_split_k: int,
    frozen_pass: FrozenPassPlan | None,
    fallback_pass: FrozenPassPlan | None,
    hash_union: HashUnionPlan | None,
    reduce_block_s: int,
    reduce_num_warps: int,
    use_last_cta_quant: bool = False,
    recip_scale: bool = False,
    prep_kwargs: Mapping[str, object] = EMPTY_KWARGS,
    tail_kwargs: Mapping[str, object] = EMPTY_KWARGS,
    reduce_kwargs: Mapping[str, object] = EMPTY_KWARGS,
    quant_stride64_kwargs: Mapping[str, object] = EMPTY_KWARGS,
    quant_groups_kwargs: Mapping[str, object] = EMPTY_KWARGS,
    run_pre_reduce: (
        Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, int]] | None
    ) = None,
) -> AttentionPlan:
    """Assemble a flat 1-shot ``AttentionPlan`` from prepared stages and vendor choices."""
    base = prep.base
    fg = prep.frozen
    tail = prep.tail_cfg
    return AttentionPlan(
        accel_backend=accel_backend,
        gqa=base.gqa,
        total_tokens=base.total_tokens,
        total_rows=base.total_rows,
        blks4_per_page=base.blks4_per_page,
        max_valid_blk=base.max_valid_blk,
        pack_gqa_tail=base.pack_gqa_tail,
        h_eff_tail=base.h_eff_tail,
        use_per_query_frozen=base.use_per_query_frozen,
        pack_gqa_frozen=base.pack_gqa_frozen,
        h_eff_frozen=base.h_eff_frozen,
        use_sparse_union=fg.use_sparse_union,
        frozen_group_q=fg.frozen_group_q,
        n_union_groups=fg.n_union_groups,
        u_cap=fg.u_cap,
        m_pad=fg.m_pad,
        m_out=fg.m_out,
        m_pad_per_q=fg.m_pad_per_q,
        m_out_per_q=fg.m_out_per_q,
        m_blocks=fg.m_blocks,
        eff_split_k=eff_split_k,
        frozen_pass=frozen_pass,
        fallback_pass=fallback_pass,
        hash_union=hash_union,
        bitonic_union_pad=fg.bitonic_union_pad,
        bitonic_union_warps=fg.bitonic_union_warps,
        use_fused_small_tail=prep.use_fused_small_tail,
        tail_block_m=tail.bm,
        tail_block_n=tail.bn,
        tail_num_warps=tail.warps,
        tail_num_stages=tail.stages,
        m_pad_tail=prep.m_pad_tail,
        m_blocks_tail=prep.m_blocks_tail,
        tail_split_k=prep.tail_split_k,
        reduce_block_s=reduce_block_s,
        reduce_num_warps=reduce_num_warps,
        use_last_cta_quant=use_last_cta_quant,
        recip_scale=recip_scale,
        prep_kwargs=prep_kwargs,
        tail_kwargs=tail_kwargs,
        reduce_kwargs=reduce_kwargs,
        quant_stride64_kwargs=quant_stride64_kwargs,
        quant_groups_kwargs=quant_groups_kwargs,
        run_pre_reduce=run_pre_reduce,
    )


__all__ = [
    "BaseGeometry",
    "FrozenGeometry",
    "PreparedStages",
    "build_attention_plan",
    "cdiv",
    "compute_base_geometry",
    "compute_frozen_geometry",
    "compute_tail_geometry",
    "prepare_attention_stages",
]
