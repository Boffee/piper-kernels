"""Shared Triton-free rule types, matchers, and physical clamps for Trellis KV tuning."""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Vendor-neutral stage config dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TailConfig:
    """Live-tail FlashAttention kernel tile config."""

    bm: int
    bn: int
    warps: int
    stages: int


@dataclass(frozen=True, slots=True)
class ReduceConfig:
    """Split-KV unrotate reduction kernel ``(BLOCK_S, num_warps)`` config."""

    block_s: int
    warps: int


# ---------------------------------------------------------------------------
# Flat first-match-wins tuning rules and shared containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Rule[T]:
    """Flat first-match-wins tuning rule matching ``(d == head_dim, m <= max_m)``."""

    d: int
    cfg: T
    max_m: int | None = None


@dataclass(frozen=True, slots=True)
class ReduceRule:
    """Flat first-match-wins Split-KV reduction rule matching ``split_k <= max_split_k``."""

    cfg: ReduceConfig
    max_split_k: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SparseUnionRule:
    """First-match sparse-union rule mapping shape bounds to target ``bm``."""

    per_query: bool
    d: int | None = None
    min_gqa: int | None = None
    max_gqa: int | None = None
    min_seq_q: int | None = None
    max_seq_q: int | None = None
    min_block_tokens: int | None = None
    max_block_tokens: int | None = None
    max_blocks: int | None = None
    max_tokens: int | None = None
    bm: int | None


@dataclass(frozen=True, slots=True)
class SparseUnionTuning:
    """Sparse-union hardware limits and first-match ``bm`` rule table."""

    max_warps: int
    hash_max_ucap: int
    bitonic_max_pad: int
    rules: tuple[SparseUnionRule, ...]
    hash_max_ratio: int = 5
    shared_min_rows: int = 17


# ---------------------------------------------------------------------------
# Pure table matchers and physical tile/capacity clamps
# ---------------------------------------------------------------------------


def in_bounds(value: int, low: int | None, high: int | None) -> bool:
    """Return whether ``value`` satisfies optional inclusive lower/upper bounds."""
    return (low is None or value >= low) and (high is None or value <= high)


def match_rule[T](rules: tuple[Rule[T], ...], *, head_dim: int, m: int) -> T:
    """Return the first rule matching ``(head_dim, m <= max_m)``."""
    eff_head_dim = 256 if head_dim == 256 else 128
    for rule in rules:
        if rule.d == eff_head_dim and (rule.max_m is None or m <= rule.max_m):
            return rule.cfg
    raise ValueError(f"No tuning rule matched head_dim={head_dim}, m={m}")


def match_split_k_rule(
    rules: tuple[ReduceRule, ...],
    *,
    has_frozen: bool,
    split_k: int,
) -> ReduceConfig:
    """Return the first reduction rule matching ``split_k`` (or ``1`` when ``not has_frozen``)."""
    eff_sk = split_k if has_frozen else 1
    for rule in rules:
        if rule.max_split_k is None or eff_sk <= rule.max_split_k:
            return rule.cfg
    return rules[-1].cfg


def _shrink_bm(target_bm: int, active_rows: int) -> int:
    if target_bm <= 64 or active_rows <= 64:
        return 64
    if target_bm <= 128 or active_rows <= 128:
        return 128
    return 256


def clamp_sparse_union(
    su: SparseUnionTuning,
    bm: int | None,
    *,
    gqa: int,
    seq_q: int,
    max_blocks: int,
    per_query: bool,
) -> tuple[int, int, int, bool] | None:
    """Apply physical tile, sequence, and SMEM/LDS capacity clamps to a matched ``bm``.

    Returns ``(group_q, block_m, max_ratio, use_hash)`` or ``None`` when union is skipped.
    """
    if bm is None or gqa < 1 or seq_q < 1 or max_blocks < 1:
        return None
    result: tuple[int, int, int, bool] | None = None
    if not per_query:
        group_q = min(32, bm // gqa, seq_q)
        if seq_q * gqa >= su.shared_min_rows and group_q >= 2:
            result = (group_q, _shrink_bm(bm, group_q * gqa), 1, False)
    elif max_blocks * 2 <= su.hash_max_ucap:
        group_q = min(32, bm // gqa, seq_q)
        ratio = min(group_q, su.hash_max_ratio, su.hash_max_ucap // max_blocks)
        if group_q >= 2 and ratio >= 2:
            result = (group_q, _shrink_bm(bm, group_q * gqa), ratio, True)
    elif max_blocks * 2 <= su.bitonic_max_pad:
        group_q = min(16, bm // gqa, seq_q, su.bitonic_max_pad // max_blocks)
        ratio = min(group_q, 2)
        if group_q >= 2 and ratio >= 2:
            result = (group_q, _shrink_bm(bm, group_q * gqa), ratio, False)
    return result


def match_sparse_union_bm(
    rules: tuple[SparseUnionRule, ...],
    *,
    head_dim: int,
    gqa: int,
    seq_q: int,
    max_blocks: int,
    per_query: bool,
    block_tokens: int = 1,
) -> int | None:
    """Return the first matching rule's target ``bm`` before physical clamps (or ``None``)."""
    if gqa < 1 or seq_q < 1 or max_blocks < 1 or block_tokens < 1:
        return None
    tokens = max_blocks * block_tokens
    for rule in rules:
        if rule.per_query != per_query:
            continue
        if rule.d is not None and rule.d != head_dim:
            continue
        if not in_bounds(gqa, rule.min_gqa, rule.max_gqa):
            continue
        if not in_bounds(seq_q, rule.min_seq_q, rule.max_seq_q):
            continue
        if not in_bounds(block_tokens, rule.min_block_tokens, rule.max_block_tokens):
            continue
        if rule.max_blocks is not None and max_blocks > rule.max_blocks:
            continue
        if rule.max_tokens is not None and tokens > rule.max_tokens:
            continue
        return rule.bm
    return None


def match_sparse_union(
    su: SparseUnionTuning,
    *,
    head_dim: int,
    gqa: int,
    seq_q: int,
    max_blocks: int,
    per_query: bool,
    block_tokens: int = 1,
) -> tuple[int, int, int, bool] | None:
    """Match the first ``SparseUnionRule`` in ``su`` and apply physical tile/capacity clamps."""
    bm = match_sparse_union_bm(
        su.rules,
        head_dim=head_dim,
        gqa=gqa,
        seq_q=seq_q,
        max_blocks=max_blocks,
        per_query=per_query,
        block_tokens=block_tokens,
    )
    return clamp_sparse_union(
        su, bm, gqa=gqa, seq_q=seq_q, max_blocks=max_blocks, per_query=per_query
    )


def is_power_of_2(n: int) -> bool:
    """Return whether ``n`` is a positive power of 2."""
    return n > 0 and (n & (n - 1)) == 0


def wave_align_split_k(
    *,
    total_tiles: int,
    base_ctas: int,
    target_ctas: int,
    max_cfg_splits: int,
    workspace_bytes: int,
    bytes_per_split: int,
    desired_splits: int | None = None,
) -> int:
    """Clamp and wave-align Split-KV count within tile, residency, and workspace bounds."""
    if base_ctas <= 0 or total_tiles <= 1 or base_ctas >= target_ctas:
        return 1
    mem_cap_splits = max(1, workspace_bytes // max(1, bytes_per_split))
    max_splits = min(total_tiles, max_cfg_splits, mem_cap_splits)
    raw_desired = max(1, target_ctas // base_ctas) if desired_splits is None else desired_splits
    desired = min(max(1, max_splits), max(1, raw_desired))
    tiles_per_split = (total_tiles + desired - 1) // desired
    return max(1, (total_tiles + tiles_per_split - 1) // tiles_per_split)


def validate_head_dim_rules[T](
    rules: tuple[Rule[T], ...],
    *,
    stage: str,
) -> dict[int, list[Rule[T]]]:
    """Validate catch-all ``max_m=None`` completeness for ``d in (128, 256)`` and group by ``d``."""
    grouped: dict[int, list[Rule[T]]] = {}
    for d in (128, 256):
        d_rules = [r for r in rules if r.d == d]
        if not any(r.max_m is None for r in d_rules):
            raise ValueError(f"{stage}.rules missing catch-all (max_m=None) rule for d={d}")
        grouped[d] = d_rules
    return grouped


def validate_reduce_rules(
    rules: tuple[ReduceRule, ...],
    *,
    vendor: str,
    max_warps: int = 32,
) -> None:
    """Validate catch-all completeness and physical bounds for shared ``ReduceConfig`` rules."""
    if not any(r.max_split_k is None for r in rules):
        raise ValueError("reduce.rules missing catch-all (max_split_k=None) rule")
    for r in rules:
        rc = r.cfg
        if not is_power_of_2(rc.block_s) or not is_power_of_2(rc.warps) or rc.warps > max_warps:
            raise ValueError(f"Invalid {vendor} ReduceConfig: {rc}")


def validate_tail_rules(rules: tuple[Rule[TailConfig], ...], *, vendor: str) -> None:
    """Validate catch-all completeness and physical bounds for shared ``TailConfig`` rules."""
    for d, t_rules in validate_head_dim_rules(rules, stage="tail").items():
        for r in t_rules:
            c = r.cfg
            if (
                c.bm not in (16, 32, 64)
                or c.bn not in (16, 32, 64)
                or not is_power_of_2(c.warps)
                or c.stages < 1
            ):
                raise ValueError(f"Invalid {vendor} TailConfig for d={d}: {c}")


def validate_sparse_union_tuning(
    su: SparseUnionTuning,
    *,
    allowed_bms: tuple[int, ...],
    max_hash_ucap: int,
    vendor: str,
) -> None:
    """Validate hardware bounds and rule tile targets for ``SparseUnionTuning``."""
    if su.max_warps < 1 or su.max_warps > 16 or not is_power_of_2(su.max_warps):
        raise ValueError(
            f"sparse_union.max_warps must be a power of 2 in 1..16, got {su.max_warps}"
        )
    if not 1 <= su.hash_max_ucap <= max_hash_ucap:
        raise ValueError(
            f"Invalid {vendor} sparse_union.hash_max_ucap: {su.hash_max_ucap} "
            f"(must be in 1..{max_hash_ucap})"
        )
    if su.hash_max_ratio < 2:
        raise ValueError(f"Invalid {vendor} sparse_union.hash_max_ratio: {su.hash_max_ratio}")
    if su.bitonic_max_pad != 0 and (
        su.bitonic_max_pad < 32 or not is_power_of_2(su.bitonic_max_pad)
    ):
        raise ValueError(f"Invalid {vendor} sparse_union.bitonic_max_pad: {su.bitonic_max_pad}")
    if su.shared_min_rows < 1:
        raise ValueError(f"Invalid {vendor} sparse_union.shared_min_rows: {su.shared_min_rows}")
    for rule in su.rules:
        if (
            (rule.min_block_tokens is not None and rule.min_block_tokens < 1)
            or (rule.max_block_tokens is not None and rule.max_block_tokens < 1)
            or (
                rule.min_block_tokens is not None
                and rule.max_block_tokens is not None
                and rule.min_block_tokens > rule.max_block_tokens
            )
        ):
            raise ValueError(f"Invalid {vendor} SparseUnionRule block_tokens bounds: {rule}")
        if (rule.max_blocks is not None and rule.max_blocks < 1) or (
            rule.max_tokens is not None and rule.max_tokens < 1
        ):
            raise ValueError(f"Invalid {vendor} SparseUnionRule block/token bounds: {rule}")
        if rule.bm is not None and rule.bm not in allowed_bms:
            raise ValueError(
                f"Invalid {vendor} SparseUnionRule bm={rule.bm} (allowed: {allowed_bms}): {rule}"
            )


__all__ = [
    "ReduceConfig",
    "ReduceRule",
    "Rule",
    "SparseUnionRule",
    "SparseUnionTuning",
    "TailConfig",
    "clamp_sparse_union",
    "in_bounds",
    "is_power_of_2",
    "match_rule",
    "match_sparse_union",
    "match_sparse_union_bm",
    "match_split_k_rule",
    "validate_head_dim_rules",
    "validate_reduce_rules",
    "validate_sparse_union_tuning",
    "validate_tail_rules",
    "wave_align_split_k",
]
