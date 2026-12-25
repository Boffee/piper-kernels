"""Pure-CPU Model C stage definitions, tuning-table validation, coverage, and plugin registry."""

from __future__ import annotations

import importlib
import json
import pkgutil
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from functools import cache
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any

import torch
import triton

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import CLOSED_TUNING_TYPES, TuningSchema
from piper_kernels._tuning_io import (
    _deserialize_value as _legacy_deserialize_value,
)
from piper_kernels._tuning_io import (
    load_arch_tunings,
)
from piper_kernels._tuning_io import (
    resolve_raw_tuning as _legacy_resolve_raw_tuning,
)

from ._io import (
    ShapeResult,
    StageReport,
    WaveTileCalibration,
    _validate_atomic_patch_value,
    compute_source_hash,
    prepare_tuning_patch,
)
from ._space import (
    CandidateFamily,
    CandidateValidator,
    FixedCandidate,
    Guard,
    Refine,
    SpaceEntry,
    expand_coarse_space,
    expand_refine_space,
    format_space_description,
)

type CandidateRunner[CfgT] = Callable[[CfgT], Any]
type RulesBuilder = Callable[[StageReport[Any, Any]], tuple[Any, ...]]
type PatchBuilder = Callable[[StageReport[Any, Any]], object]

_CACHE_MISS = object()


@dataclass(frozen=True, slots=True)
class ParityBaseline[CfgT]:
    """Parity-only baseline config for a searched shape absent from production."""

    cfg: CfgT


@dataclass(frozen=True, slots=True)
class StageHarness[ShapeT, CfgT]:
    """GPU benchmark harness created lazily by ``StageDefinition.prepare(dev, target)``."""

    runners: Callable[[ShapeT], CandidateRunner[CfgT] | Sequence[CandidateRunner[CfgT]]]
    spills: Callable[[ShapeT, CfgT], int | None] | None = None
    check: Callable[[torch.Tensor, torch.Tensor], bool] | None = None
    prod_cfg: Callable[[ShapeT], CfgT | ParityBaseline[CfgT]] | None = None
    calibrate: (
        Callable[
            [ShapeT, CfgT, Callable[[Callable[[], object]], float]],
            WaveTileCalibration | None,
        ]
        | None
    ) = None


@dataclass(frozen=True, slots=True)
class StageDefinition[ShapeT, CfgT]:
    """Pure-CPU autotune stage contract paired with a lazy GPU ``prepare`` harness."""

    stage_id: str
    backends: tuple[str, ...]
    description: str
    shapes: Sequence[ShapeT] | Callable[[AcceleratorTarget], Sequence[ShapeT]]
    space: tuple[SpaceEntry[Any], ...]
    prepare: Callable[[torch.device, AcceleratorTarget], StageHarness[ShapeT, CfgT]]
    prod_cfg: Callable[[Any, ShapeT], CfgT | ParityBaseline[CfgT]] | None = None
    spill_key: Callable[[ShapeT, CfgT], Hashable] | None = None
    tuning: ModuleType | None = None
    rules_field: str | None = None
    build_rules: RulesBuilder | None = None
    candidate_rule: Callable[[ShapeT, CfgT], object] | None = None
    patch_field: str | None = None
    build_patch: PatchBuilder | None = None
    candidate_patch: Callable[[ShapeT, CfgT], object] | None = None
    validate_candidate: Callable[[AcceleratorTarget, ShapeT, CfgT], None] | None = None
    coarse_anchor_only: bool = True
    use_cuda_graph: bool = False
    cold_l2: bool = True
    max_spill_bytes: int = 0
    smooths_rules: bool = False

    def _validate_field_bindings(self) -> None:
        if self.rules_field is not None and self.patch_field is not None:
            raise ValueError(
                f"stage {self.stage_id!r}: set at most one of rules_field and patch_field"
            )
        if self.build_rules is not None and self.build_patch is not None:
            raise ValueError(
                f"stage {self.stage_id!r}: set at most one of build_rules and build_patch"
            )
        if self.rules_field is not None and (
            self.build_patch is not None or self.candidate_patch is not None
        ):
            raise ValueError(
                f"stage {self.stage_id!r}: rules_field cannot be combined with "
                "build_patch or candidate_patch"
            )
        if self.patch_field is not None and (
            self.build_rules is not None or self.candidate_rule is not None
        ):
            raise ValueError(
                f"stage {self.stage_id!r}: patch_field cannot be combined with "
                "build_rules or candidate_rule"
            )
        if self.target_field is not None and self.tuning is None:
            field_arg = "rules_field" if self.rules_field is not None else "patch_field"
            raise ValueError(f"stage {self.stage_id!r}: {field_arg!r} requires 'tuning' to be set")
        if (
            sum(
                cb is not None
                for cb in (self.candidate_rule, self.candidate_patch, self.validate_candidate)
            )
            > 1
        ):
            raise ValueError(
                f"stage {self.stage_id!r}: set at most one of candidate_rule, "
                "candidate_patch, and validate_candidate"
            )
        if self.candidate_rule is not None and (self.tuning is None or self.rules_field is None):
            raise ValueError(
                f"stage {self.stage_id!r}: candidate_rule requires writable tuning and rules_field"
            )
        if self.candidate_patch is not None and (self.tuning is None or self.patch_field is None):
            raise ValueError(
                f"stage {self.stage_id!r}: candidate_patch requires writable tuning and patch_field"
            )
        if self.smooths_rules and self.rules_field is None:
            raise ValueError(f"stage {self.stage_id!r}: smooths_rules requires rules_field")

    def _validate_writable_tuning(self) -> None:
        assert self.tuning is not None
        assert self.target_field is not None
        arch_tunings: Any = getattr(self.tuning, "ARCH_TUNINGS", None)
        if not isinstance(arch_tunings, Mapping) or not arch_tunings:
            raise ValueError(f"{self.tuning.__name__} must export non-empty ARCH_TUNINGS")
        for arch_name, table in arch_tunings.items():
            if not hasattr(table, self.target_field):
                raise ValueError(
                    f"stage {self.stage_id!r}: "
                    f"{self.tuning.__name__}.ARCH_TUNINGS[{arch_name!r}] "
                    f"has no attribute {self.target_field!r}"
                )
            if self.rules_field is not None and not hasattr(
                getattr(table, self.rules_field), "rules"
            ):
                raise ValueError(
                    f"stage {self.stage_id!r}: "
                    f"{self.tuning.__name__}.ARCH_TUNINGS[{arch_name!r}].{self.rules_field} "
                    "has no 'rules' attribute (use patch_field for scalar/non-rule stages)"
                )
        if self.rules_field is not None and self.build_rules is None:
            raise ValueError(
                f"stage {self.stage_id!r}: writable stage requires explicit build_rules"
            )
        if self.patch_field is not None and self.build_patch is None:
            raise ValueError(
                f"stage {self.stage_id!r}: writable stage requires explicit build_patch"
            )
        if (
            self.candidate_rule is None
            and self.candidate_patch is None
            and self.validate_candidate is None
        ):
            req = (
                "candidate_rule or validate_candidate"
                if self.rules_field is not None
                else "candidate_patch or validate_candidate"
            )
            raise ValueError(f"stage {self.stage_id!r}: writable stage requires {req}")

    def __post_init__(self) -> None:
        self._validate_field_bindings()
        if self.is_writable:
            self._validate_writable_tuning()
        if self.max_spill_bytes < 0:
            raise ValueError(
                f"stage {self.stage_id!r}: max_spill_bytes must be >= 0, got {self.max_spill_bytes}"
            )
        if not isinstance(self.space, tuple) or not self.space:
            raise ValueError(f"stage {self.stage_id!r}: space must be a non-empty tuple")
        for entry in self.space:
            if not isinstance(entry, (CandidateFamily, FixedCandidate)):
                raise ValueError(
                    f"stage {self.stage_id!r}: space entries must be CandidateFamily or "
                    f"FixedCandidate, got {entry!r}"
                )

    def resolve_shapes(self, target: AcceleratorTarget) -> list[ShapeT]:
        return list(self.shapes(target) if callable(self.shapes) else self.shapes)

    @property
    def op(self) -> str:
        return self.stage_id.partition(".")[0]

    @property
    def stage_name(self) -> str:
        return self.stage_id.partition(".")[2]

    @property
    def target_field(self) -> str | None:
        return self.rules_field if self.rules_field is not None else self.patch_field

    @property
    def is_writable(self) -> bool:
        return self.tuning is not None and self.target_field is not None

    @property
    def dest_label(self) -> str:
        if self.rules_field is not None:
            return f" -> {self.rules_field}.rules"
        if self.patch_field is not None:
            return f" -> {self.patch_field}"
        return " (report)"

    @property
    def has_refine(self) -> bool:
        return any(isinstance(entry, CandidateFamily) and entry.has_refine for entry in self.space)


def bound_sort_key(bound: int | None) -> tuple[int, int]:
    """Sort finite upper bounds ascending with ``None`` (unbounded catch-all) last."""
    return (1, 0) if bound is None else (0, bound)


def collapse_interior_ties[CfgT](cfgs: Sequence[CfgT]) -> list[CfgT]:
    """Collapse isolated 1-point ``A -> B -> A`` interior jitter flips in ``cfgs``."""
    out = list(cfgs)
    for idx in range(1, len(out) - 1):
        if out[idx - 1] == out[idx + 1] and out[idx] != out[idx - 1]:
            out[idx] = out[idx - 1]
    return out


def enforce_monotonic_key[CfgT](
    cfgs: Sequence[CfgT],
    *,
    key: Callable[[CfgT], int],
    preserve_last: bool = False,
) -> list[CfgT]:
    """Enforce monotonically non-decreasing ``key(cfg)`` across an ordered tier series."""
    if len(cfgs) <= 1:
        return list(cfgs)
    out = list(cfgs)
    if preserve_last:
        steady = out[-1]
        steady_key = key(steady)
        for idx in range(len(out) - 1):
            if key(out[idx]) > steady_key:
                out[idx] = steady
    stop = len(out) - 1 if preserve_last else len(out)
    for idx in range(1, stop):
        if key(out[idx]) < key(out[idx - 1]):
            out[idx] = out[idx - 1]
    return out


def cap_tier_keys[CfgT](
    weights: Sequence[int],
    cfgs: Sequence[CfgT],
    *,
    key: Callable[[CfgT], int],
    limit: int = 3,
    can_promote: Callable[[int, CfgT, CfgT], bool] | None = None,
) -> list[CfgT]:
    """Drop lowest-weight interior ``key(cfg)`` buckets until ``<= limit`` distinct keys remain."""
    out = list(cfgs)
    while len({key(c) for c in out}) > limit:
        distinct = sorted({key(c) for c in out})
        interior = distinct[1:-1]
        drop_val = min(
            interior,
            key=lambda val: (sum(weights[i] for i, c in enumerate(out) if key(c) == val), val),
        )
        old = list(out)
        for idx, cur in enumerate(old):
            if key(cur) != drop_val:
                continue
            prev_cfg = next(
                (old[j] for j in range(idx - 1, -1, -1) if key(old[j]) != drop_val), None
            )
            next_cfg = next(
                (old[j] for j in range(idx + 1, len(old)) if key(old[j]) != drop_val), None
            )
            if (
                next_cfg is not None
                and can_promote is not None
                and can_promote(weights[idx], cur, next_cfg)
            ):
                out[idx] = next_cfg
            elif prev_cfg is not None:
                out[idx] = prev_cfg
            elif next_cfg is not None:
                out[idx] = next_cfg
    return out


def smooth_monotonic_tier[CfgT](
    weights: Sequence[int],
    cfgs: Sequence[CfgT],
    *,
    key: Callable[[CfgT], int],
    limit: int = 3,
    preserve_last: bool = False,
    can_promote: Callable[[int, CfgT, CfgT], bool] | None = None,
) -> list[CfgT]:
    """Enforce monotonic ``key(cfg)``, collapse 1-point interior ties, and cap distinct keys."""
    if len(cfgs) <= 1:
        return list(cfgs)
    out = enforce_monotonic_key(cfgs, key=key, preserve_last=preserve_last)
    out = collapse_interior_ties(out)
    return cap_tier_keys(weights, out, key=key, limit=limit, can_promote=can_promote)


def collapse_runs[CfgT](
    entries: Iterable[tuple[int | None, CfgT]],
    *,
    min_bound: int | None = None,
) -> list[tuple[int | None, CfgT]]:
    """Sort ``(bound, cfg)`` pairs, merge adjacent identical ``cfg`` runs, and open the tail."""
    ordered = sorted(entries, key=lambda item: bound_sort_key(item[0]))
    runs: list[tuple[int | None, CfgT]] = []
    for raw_bound, cfg in ordered:
        bound = (
            max(min_bound, raw_bound)
            if (min_bound is not None and raw_bound is not None)
            else raw_bound
        )
        if runs and runs[-1][1] == cfg:
            runs[-1] = (bound, cfg)
        else:
            runs.append((bound, cfg))
    return [(None if idx == len(runs) - 1 else bound, cfg) for idx, (bound, cfg) in enumerate(runs)]


def prune_identical_tiers[ValT](
    by_tier: Mapping[int | None, Sequence[ValT]],
) -> list[int | None]:
    """Order ``int | None`` tiers and drop any finite tier identical to the next wider tier."""
    ordered = sorted(by_tier, key=bound_sort_key)
    return [
        tier
        for idx, tier in enumerate(ordered)
        if not (
            tier is not None
            and idx + 1 < len(ordered)
            and list(by_tier[tier]) == list(by_tier[ordered[idx + 1]])
        )
    ]


def compress_rules[ShapeT, KeyT: Hashable, CfgT](
    results: Sequence[ShapeResult[ShapeT, CfgT]],
    *,
    exact_key: Callable[[ShapeT], KeyT],
    range_key: Callable[[ShapeT], int],
) -> list[tuple[KeyT, int | None, CfgT]]:
    """Collapse consecutive identical winners along ``range_key`` into minimal Rule rows."""
    by_exact: dict[KeyT, list[tuple[int | None, CfgT]]] = defaultdict(list)
    for res in results:
        by_exact[exact_key(res.shape)].append((range_key(res.shape), res.winner))
    compressed: list[tuple[KeyT, int | None, CfgT]] = []
    for key, entries in by_exact.items():
        for bound, cfg in collapse_runs(entries):
            compressed.append((key, bound, cfg))
    return compressed


def _denoise_legal_sequence[ShapeT, CfgT](
    shapes: Sequence[ShapeT],
    cfgs: Sequence[CfgT],
    *,
    is_legal: Callable[[ShapeT, CfgT], bool] | None,
) -> list[CfgT]:
    """Apply ``collapse_interior_ties`` while accepting replacements only if ``is_legal`` passes."""
    if len(cfgs) < 3:
        return list(cfgs)
    denoised = collapse_interior_ties(cfgs)
    return [
        new_cfg
        if (new_cfg != old_cfg and (is_legal is None or is_legal(shape, new_cfg)))
        else old_cfg
        for shape, old_cfg, new_cfg in zip(shapes, cfgs, denoised, strict=True)
    ]


def _denoise_interval_runs[ShapeT, KeyT: Hashable, CfgT](
    entries: Sequence[tuple[ShapeT, KeyT, int | None, int | None, int | None]],
    winners: list[CfgT],
    *,
    is_legal: Callable[[ShapeT, CfgT], bool] | None,
) -> None:
    """Denoise 1-point interior flips along contiguous finite ``(lo, hi)`` runs in place."""
    slices: dict[tuple[KeyT, int | None], list[tuple[int, int, int]]] = defaultdict(list)
    for idx, (_shape, exact, lo, hi, tier) in enumerate(entries):
        if lo is not None and hi is not None:
            slices[(exact, tier)].append((lo, hi, idx))
    for slice_items in slices.values():
        runs: list[list[tuple[int, int, int]]] = []
        for item in sorted(slice_items):
            if runs and runs[-1][-1][1] + 1 == item[0]:
                runs[-1].append(item)
            else:
                runs.append([item])
        for run in runs:
            indices = [idx for _, _, idx in run]
            denoised = _denoise_legal_sequence(
                [entries[i][0] for i in indices],
                [winners[i] for i in indices],
                is_legal=is_legal,
            )
            for idx, cfg in zip(indices, denoised, strict=True):
                winners[idx] = cfg


def compress_interval_rules[ShapeT, KeyT: Hashable, CfgT](
    results: Sequence[ShapeResult[ShapeT, CfgT]],
    *,
    exact_key: Callable[[ShapeT], KeyT],
    interval_key: Callable[[ShapeT], tuple[int | None, int | None]],
    tier_key: Callable[[ShapeT], int | None] | None = None,
    denoise: bool = True,
    is_legal: Callable[[ShapeT, CfgT], bool] | None = None,
) -> list[tuple[KeyT, int | None, int | None, int | None, CfgT]]:
    """Denoise and merge contiguous ``(lo, hi)`` interval + upper-bound tier rules.

    Preserves the first-seen emission order of ``(exact_key, lo, hi)`` buckets from ``results``.
    When ``denoise`` is True, collapses isolated 1-point ``A -> B -> A`` interior flips along
    each contiguous finite ``(lo, hi)`` run (per ``(exact_key, tier)``) and along each bucket's
    ordered ``tier_key`` sequence, accepting replacements only when ``is_legal`` passes.
    Consecutive identical tier configs collapse via :func:`collapse_runs`, and adjacent
    contiguous finite ``(lo, hi)`` bands with identical ``(exact_key, tiers)`` merge into one
    combined interval.
    """
    entries: list[tuple[ShapeT, KeyT, int | None, int | None, int | None]] = []
    winners: list[CfgT] = []
    for res in results:
        lo, hi = interval_key(res.shape)
        tier = None if tier_key is None else tier_key(res.shape)
        entries.append((res.shape, exact_key(res.shape), lo, hi, tier))
        winners.append(res.winner)

    if denoise:
        _denoise_interval_runs(entries, winners, is_legal=is_legal)

    grouped: dict[tuple[KeyT, int | None, int | None], list[tuple[int | None, ShapeT, CfgT]]] = {}
    for (shape, exact, lo, hi, tier), cfg in zip(entries, winners, strict=True):
        grouped.setdefault((exact, lo, hi), []).append((tier, shape, cfg))

    merged: list[tuple[KeyT, int | None, int | None, list[tuple[int | None, CfgT]]]] = []
    for (exact, lo, hi), raw_tiers in grouped.items():
        ordered_tiers = sorted(raw_tiers, key=lambda item: bound_sort_key(item[0]))
        tier_cfgs = [cfg for _, _, cfg in ordered_tiers]
        if denoise:
            tier_cfgs = _denoise_legal_sequence(
                [shape for _, shape, _ in ordered_tiers], tier_cfgs, is_legal=is_legal
            )
        tiers = collapse_runs(
            (tier, cfg) for (tier, _, _), cfg in zip(ordered_tiers, tier_cfgs, strict=True)
        )
        if (
            merged
            and lo is not None
            and hi is not None
            and merged[-1][0] == exact
            and merged[-1][2] is not None
            and merged[-1][2] + 1 == lo
            and merged[-1][3] == tiers
        ):
            merged[-1] = (exact, merged[-1][1], hi, tiers)
        else:
            merged.append((exact, lo, hi, tiers))

    return [(exact, lo, hi, tier, cfg) for exact, lo, hi, tiers in merged for tier, cfg in tiers]


def compress_crossover_threshold[ShapeT, CfgT](
    results: Sequence[ShapeResult[ShapeT, CfgT]],
    *,
    key: Callable[[ShapeT], int],
    active: Callable[[CfgT], bool] = bool,
    disabled: int = 0,
) -> int:
    """Compress ordered fast-path vs. fallback winners into a single ``<= threshold`` cutoff."""
    if not results:
        return disabled
    ordered = sorted(results, key=lambda r: key(r.shape))
    points = [key(r.shape) for r in ordered]
    flags = collapse_interior_ties([1 if active(r.winner) else 0 for r in ordered])
    monotonic = [-v for v in enforce_monotonic_key([-f for f in flags], key=int)]
    active_points = [pt for pt, flag in zip(points, monotonic, strict=True) if flag == 1]
    return active_points[-1] if active_points else disabled


def _bound_le(narrow: int | None, broad: int | None) -> bool:
    return broad is None or (narrow is not None and narrow <= broad)


def _exact_parts(val: object) -> tuple[object, ...]:
    return val if isinstance(val, tuple) else (val,)


def _exact_covers(narrow: object, broad: object) -> bool:
    return all(
        b is None or a == b for a, b in zip(_exact_parts(narrow), _exact_parts(broad), strict=True)
    )


def _exact_overlaps(left: object, right: object) -> bool:
    return all(
        a is None or b is None or a == b
        for a, b in zip(_exact_parts(left), _exact_parts(right), strict=True)
    )


def prune_subsumed_rules[RuleT](
    rules: Sequence[RuleT],
    *,
    exact: Callable[[RuleT], Hashable],
    bounds: Callable[[RuleT], tuple[int | None, ...]],
    cfg: Callable[[RuleT], object],
) -> list[RuleT]:
    """Drop rules covered by a later same-``cfg`` rule with no conflicting overlap in between.

    ``exact(rule)`` returns a scalar or tuple of exact-match fields where ``None`` acts as a
    wildcard; ``bounds(rule)`` returns upper-bound fields (``None`` means unbounded / catch-all).
    Scans right-to-left in one pass, skipping provably disjoint intervening rules.
    """
    kept_rev: list[tuple[RuleT, Hashable, tuple[int | None, ...], object]] = []
    for rule in reversed(rules):
        ex, bnds, r_cfg = exact(rule), bounds(rule), cfg(rule)
        subsumed = False
        for _later, l_ex, l_bnds, l_cfg in reversed(kept_rev):
            if l_cfg == r_cfg:
                if _exact_covers(ex, l_ex) and all(
                    _bound_le(a, b) for a, b in zip(bnds, l_bnds, strict=True)
                ):
                    subsumed = True
                    break
                continue
            if _exact_overlaps(ex, l_ex):
                break
        if not subsumed:
            kept_rev.append((rule, ex, bnds, r_cfg))
    return [rule for rule, _, _, _ in reversed(kept_rev)]


def resolve_tuning_arch(tuning_mod: ModuleType, target: AcceleratorTarget) -> str:
    """Resolve ``target`` to its exact canonical architecture key in ``tuning_mod.ARCH_TUNINGS``."""
    mod: Any = tuning_mod
    arch_tunings: Any = getattr(mod, "ARCH_TUNINGS", None)
    if (
        isinstance(arch_tunings, Mapping)
        and target.architecture in arch_tunings
        and mod.resolve_arch_tuning(target) is not None
    ):
        return str(target.architecture)
    raise KeyError(f"Unsupported tuning target {target} in {tuning_mod.__name__}")


def resolve_prod_tuning[ArchT](
    resolve_arch_tuning: Callable[[AcceleratorTarget], ArchT | None],
    target: AcceleratorTarget,
) -> ArchT:
    """Resolve ``target``'s production arch tuning table or raise ``ValueError``."""
    prod = resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported {target.backend.upper()} target {target}")
    return prod


PDL_SUPPORT_GUARD: Guard[Callable[[AcceleratorTarget, object], bool]] = Guard(
    "requires hardware PDL support", lambda t, _s: t.supports_pdl
)


def pdl_toggle_space(
    enable_reason: str = "PDL gdc_wait + gdc_launch_dependents",
    *,
    disable_reason: str = "standard launch (PDL disabled)",
) -> tuple[FixedCandidate[bool], FixedCandidate[bool]]:
    """Return the standard ``(False, True)`` PDL space guarded by ``target.supports_pdl``."""
    return (
        FixedCandidate(False, reason=disable_reason),
        FixedCandidate(True, reason=enable_reason, when=PDL_SUPPORT_GUARD),
    )


def apply_stage_patch[ArchT](base_table: ArchT, field_name: str, patch: object) -> ArchT:
    """Return a copy of ``base_table`` with ``patch`` applied to ``field_name``."""
    if not hasattr(base_table, field_name):
        raise ValueError(f"{type(base_table).__name__} has no attribute {field_name!r}")
    if isinstance(patch, CLOSED_TUNING_TYPES):
        return replace(base_table, **{field_name: patch})  # type: ignore[type-var]
    current = getattr(base_table, field_name)
    label = f"{type(base_table).__name__}.{field_name}"
    if is_dataclass(current) and not isinstance(current, type):
        if not isinstance(patch, Mapping):
            raise TypeError(
                f"{label} is dataclass {type(current).__name__}; "
                f"pass a field mapping patch instead of {type(patch).__name__}"
            )
        valid_fields = {f.name for f in fields(current)}
        unknown = sorted(set(patch) - valid_fields)
        if unknown:
            raise ValueError(
                f"Unknown field(s) {unknown} for {type(current).__name__} "
                f"(valid: {sorted(valid_fields)})"
            )
        updates: dict[str, object] = {}
        for key, val in patch.items():
            key_str = str(key)
            _validate_atomic_patch_value(val, label=f"{label}.{key_str}")
            updates[key_str] = (
                tuple(val)
                if isinstance(val, list) and isinstance(getattr(current, key_str), tuple)
                else val
            )
        return replace(base_table, **{field_name: replace(current, **updates)})  # type: ignore[type-var]
    if isinstance(patch, Mapping):
        raise TypeError(f"{label} is {type(current).__name__}, cannot apply mapping patch")
    _validate_atomic_patch_value(patch, label=label)
    coerced = tuple(patch) if isinstance(patch, list) and isinstance(current, tuple) else patch
    return replace(base_table, **{field_name: coerced})  # type: ignore[type-var]


def build_stage_patch(
    defn: StageDefinition[Any, Any],
    report: StageReport[Any, Any],
) -> object:
    """Convert ``report`` into the structured patch payload for ``defn``."""
    if defn.build_rules is not None:
        return {"rules": tuple(defn.build_rules(report))}
    if defn.build_patch is not None:
        raw = defn.build_patch(report)
        return dict(raw) if isinstance(raw, Mapping) else raw
    raise ValueError(f"Stage {defn.stage_id!r} has no build_rules or build_patch")


def validate_stage_patch(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    patch: object,
) -> str:
    """Validate ``patch`` against ``defn.tuning.validate_tuning`` and return the resolved arch."""
    if defn.tuning is None or defn.target_field is None:
        raise ValueError(f"Stage {defn.stage_id!r} is report-only (no tuning module bound)")
    mod: Any = defn.tuning
    arch_name = resolve_tuning_arch(defn.tuning, target)
    candidate = apply_stage_patch(mod.ARCH_TUNINGS[arch_name], defn.target_field, patch)
    mod.validate_tuning(candidate, arch=arch_name)
    return arch_name


def validate_stage_rules(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    rules: Sequence[object],
) -> str:
    """Validate ``rules`` against ``defn.tuning.validate_tuning`` and return the resolved arch."""
    if defn.tuning is None or defn.rules_field is None:
        raise ValueError(f"Stage {defn.stage_id!r} is report-only (no tuning module bound)")
    return validate_stage_patch(defn, target, {"rules": tuple(rules)})


def write_stage_patch(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    patch: object,
    *,
    provenance: Mapping[str, Any] | None = None,
    dest_override: Path | None = None,
) -> tuple[Path, bool]:
    """Validate ``patch`` and update ``tuning.json`` (or ``tuning/<arch>.json``) in place."""
    if defn.tuning is None or defn.target_field is None:
        raise ValueError(f"Stage {defn.stage_id!r} is report-only (no tuning module bound)")
    arch_name = resolve_tuning_arch(defn.tuning, target)
    mod: Any = defn.tuning
    dest: Path = mod.TUNING_DATA_PATH if dest_override is None else dest_override
    tag_types: Mapping[str, type[Any]] = getattr(mod, "TAG_TYPES", MappingProxyType({}))
    arch_cls = type(mod.ARCH_TUNINGS[arch_name])
    schema = getattr(mod, "SCHEMA", None)
    is_v2 = isinstance(schema, TuningSchema)
    if is_v2:
        before = schema.load(dest)[arch_name]
    else:
        before = load_arch_tunings(dest, arch_cls, tag_types=tag_types)[arch_name]
    expected = apply_stage_patch(before, defn.target_field, patch)
    mod.validate_tuning(expected, arch=arch_name)
    # Prepare and fully validate the serialized round-trip in memory before mutating disk.
    target_file, changed, updated_text, patched_raw = prepare_tuning_patch(
        dest,
        arch_name,
        defn.target_field,
        patch,
        tag_types=tag_types,
        provenance=provenance,
        provenance_key=defn.target_field if is_v2 else defn.stage_name,
    )
    if is_v2:
        reloaded = schema.deserialize_arch(patched_raw, arch_name, source_name=dest.name)
        schema.validate_raw_provenance(patched_raw[arch_name], arch=arch_name)
    else:
        merged = _legacy_resolve_raw_tuning(patched_raw, arch_name)
        reloaded = _legacy_deserialize_value(
            arch_cls, merged, tag_types=tag_types, path=f"{dest.name}:{arch_name}"
        )
    mod.validate_tuning(reloaded, arch=arch_name)
    if reloaded != expected:
        raise RuntimeError(
            f"Persisted tuning mismatch for {defn.stage_id} ({arch_name}) in {dest}: "
            "reloaded table does not equal expected patched table"
        )
    if changed:
        target_file.write_text(updated_text, encoding="utf-8")
    return dest, changed


def write_stage_rules(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    rules: Sequence[object],
    *,
    provenance: Mapping[str, Any] | None = None,
    dest_override: Path | None = None,
) -> tuple[Path, bool]:
    """Validate ``rules`` and update ``tuning.json`` (or ``tuning/<arch>.json``) in place."""
    if defn.tuning is None or defn.rules_field is None:
        raise ValueError(f"Stage {defn.stage_id!r} is report-only (no tuning module bound)")
    return write_stage_patch(
        defn,
        target,
        {"rules": tuple(rules)},
        provenance=provenance,
        dest_override=dest_override,
    )


def _memoize_validation[KeyT](
    validate_fn: Callable[[], None],
    cache_dict: dict[KeyT, str | None],
    key: KeyT,
) -> None:
    try:
        err: object = cache_dict.get(key, _CACHE_MISS)
    except TypeError:
        validate_fn()
        return
    if err is not _CACHE_MISS:
        if isinstance(err, str):
            raise ValueError(err)
        return
    try:
        validate_fn()
    except ValueError as exc:
        cache_dict[key] = str(exc)
        raise
    cache_dict[key] = None


def make_candidate_validator[ShapeT, CfgT](
    defn: StageDefinition[ShapeT, CfgT],
    target: AcceleratorTarget,
) -> CandidateValidator[ShapeT, CfgT] | None:
    """Return a single-candidate legality validator backed by ``validate_tuning``."""
    if defn.validate_candidate is not None:
        raw_validator = defn.validate_candidate
        seen_cand: dict[tuple[AcceleratorTarget, ShapeT, CfgT], str | None] = {}

        def _cached_validate(tgt: AcceleratorTarget, shape: ShapeT, cfg: CfgT) -> None:
            _memoize_validation(
                lambda: raw_validator(tgt, shape, cfg), seen_cand, (tgt, shape, cfg)
            )

        return _cached_validate
    if defn.candidate_patch is not None:
        assert defn.tuning is not None
        assert defn.patch_field is not None
        mod: Any = defn.tuning
        patch_field = defn.patch_field
        arch_name = resolve_tuning_arch(defn.tuning, target)
        base_tbl = mod.ARCH_TUNINGS[arch_name]
        cand_patch_fn = defn.candidate_patch
        seen_patch: dict[tuple[AcceleratorTarget, ShapeT, CfgT], str | None] = {}

        def _validate_patch(tgt: AcceleratorTarget, shape: ShapeT, cfg: CfgT) -> None:
            def _check() -> None:
                patch = cand_patch_fn(shape, cfg)
                if tgt == target:
                    mod.validate_tuning(
                        apply_stage_patch(base_tbl, patch_field, patch), arch=arch_name
                    )
                else:
                    validate_stage_patch(defn, tgt, patch)

            _memoize_validation(_check, seen_patch, (tgt, shape, cfg))

        return _validate_patch
    if defn.candidate_rule is None:
        return None
    assert defn.tuning is not None
    assert defn.rules_field is not None
    mod = defn.tuning
    field_name = defn.rules_field
    arch_name = resolve_tuning_arch(defn.tuning, target)
    base_tbl = mod.ARCH_TUNINGS[arch_name]
    stage_obj = getattr(base_tbl, field_name)
    base_rules: tuple[object, ...] = tuple(stage_obj.rules)
    cand_rule_fn = defn.candidate_rule
    seen_rule: dict[tuple[AcceleratorTarget, object], str | None] = {}

    def _validate_rule(tgt: AcceleratorTarget, shape: ShapeT, cfg: CfgT) -> None:
        rule = cand_rule_fn(shape, cfg)

        def _check() -> None:
            if tgt == target:
                candidate_tbl = replace(
                    base_tbl, **{field_name: replace(stage_obj, rules=(rule, *base_rules))}
                )
                mod.validate_tuning(candidate_tbl, arch=arch_name)
            else:
                validate_stage_rules(defn, tgt, (rule, *base_rules))

        _memoize_validation(_check, seen_rule, (tgt, rule))

    return _validate_rule


def _validate_shape_space(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    base_table: object,
    shape: object,
    arch_name: str,
    validator: CandidateValidator[Any, Any] | None,
) -> tuple[list[Any], int]:
    core, exps = expand_coarse_space(defn.space, target, shape, validator=validator)
    if not core:
        raise ValueError(f"{defn.stage_id} ({arch_name}) shape={shape}: search space empty")
    full_set = set(core)
    for entry, exp in zip(defn.space, exps, strict=True):
        if exp.active and not exp.candidates:
            raise ValueError(
                f"{defn.stage_id} ({arch_name}) shape={shape}: active family {entry.label!r} "
                f"produced 0 legal kept candidates (raw={exp.raw_count}, legal={exp.legal_count})"
            )
        if isinstance(entry, CandidateFamily) and entry.has_refine and exp.active:
            fam_refined = expand_refine_space(
                (entry,), target, shape, exp.candidates, validator=validator
            )
            if not fam_refined:
                raise ValueError(
                    f"{defn.stage_id} ({arch_name}) shape={shape}: active refine family "
                    f"{entry.label!r} produced 0 legal refined candidates"
                )
            full_set.update(fam_refined)
    if defn.prod_cfg is not None:
        prod = defn.prod_cfg(base_table, shape)
        if not isinstance(prod, ParityBaseline):
            if validator is not None:
                validator(target, shape, prod)
            if defn.is_writable and prod not in full_set:
                raise ValueError(
                    f"{defn.stage_id} ({arch_name}) shape={shape}: production config {prod!r} "
                    "is outside the declared search space"
                )
    return core, len(full_set)


def validate_stage_space(defn: StageDefinition[Any, Any]) -> None:
    """Exhaustively validate ``defn``'s pure-CPU search space across every supported GPU arch."""
    if defn.tuning is None:
        return
    mod: Any = defn.tuning
    backend = defn.backends[0]
    for arch_name, base_table in mod.ARCH_TUNINGS.items():
        target = AcceleratorTarget(backend=backend, architecture=arch_name)
        shapes = defn.resolve_shapes(target)
        if not shapes:
            raise ValueError(f"{defn.stage_id} ({arch_name}): shapes resolved empty")
        validator = make_candidate_validator(defn, target)
        sample_results: list[ShapeResult[Any, Any]] = []
        for shape in shapes:
            core, total_count = _validate_shape_space(
                defn, target, base_table, shape, arch_name, validator
            )
            sample_results.append(ShapeResult(shape, core[0], 1.0, 0, None, None, total_count))
        if defn.is_writable:
            assert defn.target_field is not None
            fake_report = StageReport(defn.stage_id, tuple(sample_results), 0.0, 0.0, 0.0)
            validate_stage_patch(defn, target, build_stage_patch(defn, fake_report))
            if defn.prod_cfg is not None:
                prod_results = tuple(
                    ShapeResult(s, prod, 1.0, 0, prod, 1.0, 1)
                    for s in shapes
                    for prod in (defn.prod_cfg(base_table, s),)
                    if not isinstance(prod, ParityBaseline)
                )
                if not prod_results:
                    raise ValueError(
                        f"{defn.stage_id} ({arch_name}): prod_cfg returned ParityBaseline "
                        "for all shapes"
                    )
                prod_patch = build_stage_patch(
                    defn, StageReport(defn.stage_id, prod_results, 0.0, 0.0, 0.0)
                )
                validate_stage_patch(defn, target, prod_patch)
                rebuilt = apply_stage_patch(base_table, defn.target_field, prod_patch)
                builder_name = "build_rules" if defn.build_rules is not None else "build_patch"
                for res in prod_results:
                    matched = defn.prod_cfg(rebuilt, res.shape)
                    if matched != res.winner:
                        raise ValueError(
                            f"{defn.stage_id} ({arch_name}) shape={res.shape!r}: {builder_name} "
                            f"round-trip mismatch (matched {matched!r}, expected {res.winner!r})"
                        )


def describe_stage_space(defn: StageDefinition[Any, Any], target: AcceleratorTarget) -> str:
    """Evaluate ``defn.space`` on CPU for ``target`` and format a readable spec sheet."""
    shapes = defn.resolve_shapes(target)
    validator = make_candidate_validator(defn, target)
    prod_by_shape: dict[Any, Any] | None = None
    if defn.prod_cfg is not None and defn.tuning is not None:
        mod: Any = defn.tuning
        arch_tuning = mod.resolve_arch_tuning(target)
        prod_by_shape = {
            s: prod
            for s in shapes
            if not isinstance((prod := defn.prod_cfg(arch_tuning, s)), ParityBaseline)
        }
    dest_label = (
        f" -> {defn.rules_field}.rules"
        if defn.rules_field is not None
        else (f" -> {defn.patch_field}" if defn.patch_field is not None else " (report-only)")
    )
    return format_space_description(
        stage_id=defn.stage_id,
        target=target,
        dest_label=dest_label,
        shapes=shapes,
        space=defn.space,
        validator=validator,
        prod_by_shape=prod_by_shape,
    )


def _iter_vendor_tuning_modules() -> list[tuple[str, str, Any]]:
    """Discover all vendor ``tuning.py`` modules with non-empty ``ARCH_TUNINGS``."""
    src_root = Path(__file__).resolve().parents[2] / "src" / "piper_kernels"
    modules: list[tuple[str, str, Any]] = []
    for path in sorted(src_root.rglob("tuning.py")):
        rel = path.relative_to(src_root)
        if len(rel.parts) < 2 or rel.parts[-2] not in ("_nvidia", "_amd"):
            continue
        mod_name = "piper_kernels." + ".".join((*rel.parts[:-1], "tuning"))
        mod: Any = importlib.import_module(mod_name)
        arch_tunings = getattr(mod, "ARCH_TUNINGS", None)
        if isinstance(arch_tunings, Mapping) and arch_tunings:
            modules.append(("/".join(rel.parts[:-1]), mod_name, next(iter(arch_tunings.values()))))
    return modules


def stage_coverage_summary() -> list[tuple[str, str, str]]:
    """Return ``(module_label, stage_name, status)`` across all modern ``tuning.py`` modules."""
    registered: dict[tuple[str, str], str] = {}
    for s in discover_plugins():
        if s.tuning is not None:
            key = (s.tuning.__name__, s.target_field or s.stage_name)
            status = "writable" if s.is_writable else "report-only"
            if registered.get(key) != "writable":
                registered[key] = status

    return [
        (label, f.name, registered.get((mod_name, f.name), "manual-only"))
        for label, mod_name, sample in _iter_vendor_tuning_modules()
        for f in fields(sample)
    ]


# Static hardware/ABI/layout policy fields that live inside tuning dataclasses for validation
# or CPU-fallback tests and are intentionally not swept as runtime performance knobs.
_INVARIANT_LEAF_FIELDS: frozenset[str] = frozenset(
    {
        "bitonic_max_pad",
        "hash_max_ratio",
        "hash_max_ucap",
        "max_warps",
        "shared_min_rows",
    }
)


def _axis_distinct_values(
    raw: object,
    targets_and_shapes: Sequence[tuple[AcceleratorTarget, Any]],
) -> set[Any]:
    """Collect distinct candidate values offered by one axis specification across targets/shapes."""
    spec = raw.values if isinstance(raw, Refine) else raw
    if callable(spec):
        out: set[Any] = set()
        for tgt, sh in targets_and_shapes:
            resolved = spec(tgt, sh)
            if isinstance(resolved, Sequence) and not isinstance(resolved, str):
                out.update(resolved)
            else:
                out.add(resolved)
        return out
    if isinstance(spec, Sequence) and not isinstance(spec, str):
        return set(spec)
    return {spec}


def _tuned_fields_from_space(
    defn: StageDefinition[Any, Any],
    targets_and_shapes: Sequence[tuple[AcceleratorTarget, Any]],
    section_fields: tuple[str, ...],
) -> set[str]:
    """Infer dataclass leaf fields that vary across ``defn.space``."""
    values_by_field: dict[str, set[Any]] = {name: set() for name in section_fields}
    for entry in defn.space:
        if isinstance(entry, FixedCandidate) and is_dataclass(entry.value):
            for name in section_fields:
                if hasattr(entry.value, name):
                    values_by_field[name].add(getattr(entry.value, name))
        elif isinstance(entry, CandidateFamily):
            for axis_key, raw in entry.axes.items():
                vals = _axis_distinct_values(raw, targets_and_shapes)
                names = axis_key if isinstance(axis_key, tuple) else (axis_key,)
                for idx, name in enumerate(names):
                    if name in values_by_field:
                        if isinstance(axis_key, tuple):
                            values_by_field[name].update(
                                row[idx] for row in vals if isinstance(row, Sequence)
                            )
                        else:
                            values_by_field[name].update(vals)
    return {name for name, vals in values_by_field.items() if len(vals) > 1}


def _collect_patch_stage_leaves(defn: StageDefinition[Any, Any]) -> set[str]:
    """Return the set of leaf field names swept by a writable ``patch_field`` stage."""
    assert defn.tuning is not None
    assert defn.target_field is not None
    arch_tunings: Any = getattr(defn.tuning, "ARCH_TUNINGS", None)
    if not isinstance(arch_tunings, Mapping) or not arch_tunings:
        return set()
    section_val = getattr(next(iter(arch_tunings.values())), defn.target_field)
    if not is_dataclass(section_val):
        return set()
    section_fields = tuple(f.name for f in fields(section_val))
    targets_and_shapes = [
        (tgt, sh)
        for arch_name in arch_tunings
        for tgt in (AcceleratorTarget(defn.backends[0], str(arch_name)),)
        for sh in defn.resolve_shapes(tgt)
    ]
    first_tgt = targets_and_shapes[0][0]
    first_shapes = defn.resolve_shapes(first_tgt)
    validator = make_candidate_validator(defn, first_tgt)
    sample_results = tuple(
        ShapeResult(
            sh,
            expand_coarse_space(defn.space, first_tgt, sh, validator=validator)[0][0],
            1.0,
            0,
            None,
            None,
            1,
        )
        for sh in first_shapes
    )
    patch = build_stage_patch(defn, StageReport(defn.stage_id, sample_results, 0.0, 0.0, 0.0))
    if isinstance(patch, CLOSED_TUNING_TYPES):
        return set(section_fields)
    if isinstance(patch, Mapping):
        return {str(k) for k in patch}
    if is_dataclass(patch):
        return _tuned_fields_from_space(defn, targets_and_shapes, section_fields) or set(
            section_fields
        )
    return set()


def leaf_coverage_summary() -> list[tuple[str, str, str, str]]:
    """Return ``(module_label, section_name, field_name, status)`` across all tuning dataclasses.

    Classifies every leaf inside dataclass sections across all vendor ``tuning.py`` modules as:
    - ``"writable"``: swept by a registered writable rule or patch stage,
    - ``"invariant"``: static hardware/ABI/layout policy field intentionally excluded from tuning,
    - ``"untuned"``: runtime performance/crossover knob not currently swept by any stage.
    """
    tuned_leaves: dict[tuple[str, str], set[str]] = {}
    for s in discover_plugins():
        if s.tuning is None or not s.is_writable or s.target_field is None:
            continue
        bucket = tuned_leaves.setdefault((s.tuning.__name__, s.target_field), set())
        bucket.add("rules") if s.rules_field is not None else bucket.update(
            _collect_patch_stage_leaves(s)
        )

    rows: list[tuple[str, str, str, str]] = []
    for label, mod_name, sample in _iter_vendor_tuning_modules():
        for f in fields(sample):
            val = getattr(sample, f.name)
            if not is_dataclass(val):
                continue
            tuned = tuned_leaves.get((mod_name, f.name), set())
            for sf in fields(val):
                status = (
                    "writable"
                    if sf.name in tuned
                    else ("invariant" if sf.name in _INVARIANT_LEAF_FIELDS else "untuned")
                )
                rows.append((label, f.name, sf.name, status))
    return rows


def _read_raw_arch_entry(source: Path, arch: str) -> dict[str, Any] | None:
    if source.is_dir():
        target_file = source / f"{arch}.json"
        if not target_file.is_file():
            return None
        loaded = json.loads(target_file.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    if not source.is_file():
        return None
    root = json.loads(source.read_text(encoding="utf-8"))
    entry = root.get(arch) if isinstance(root, dict) else None
    return entry if isinstance(entry, dict) else None


def stage_provenance_status(
    arch: str,
    *,
    selectors: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Inspect provenance freshness for every registered stage supporting ``arch``."""
    all_stages = discover_plugins()
    matched = match_stage_selectors(all_stages, selectors) if selectors else list(all_stages)
    cur_torch = torch.__version__
    cur_triton = triton.__version__
    out: list[dict[str, Any]] = []
    for defn in matched:
        if defn.tuning is None:
            continue
        mod: Any = defn.tuning
        arch_tunings: Any = getattr(mod, "ARCH_TUNINGS", None)
        if not isinstance(arch_tunings, Mapping) or arch not in arch_tunings:
            continue
        dest: Path = mod.TUNING_DATA_PATH
        raw = _read_raw_arch_entry(dest, arch) or {}
        raw_prov = raw.get("provenance")
        prov: dict[str, Any] = raw_prov if isinstance(raw_prov, dict) else {}
        is_v2 = isinstance(getattr(mod, "SCHEMA", None), TuningSchema)
        primary_key = defn.target_field if (is_v2 and defn.target_field) else defn.stage_name
        fallback_key = defn.stage_name if primary_key == defn.target_field else defn.target_field
        stage_prov = prov.get(primary_key)
        if not isinstance(stage_prov, dict) and fallback_key:
            stage_prov = prov.get(fallback_key)
        cur_hash = compute_source_hash(defn.tuning)

        if isinstance(stage_prov, dict) and stage_prov.get("source") == "autotuned":
            reasons: list[str] = []
            saved_hash = stage_prov.get("src_hash")
            if not saved_hash:
                reasons.append("no src_hash")
            elif cur_hash is not None and saved_hash != cur_hash:
                reasons.append(f"src_hash {saved_hash}->{cur_hash}")
            if stage_prov.get("triton") != cur_triton:
                reasons.append(f"triton {stage_prov.get('triton')}->{cur_triton}")
            if stage_prov.get("torch") != cur_torch:
                reasons.append(f"torch {stage_prov.get('torch')}->{cur_torch}")
            status = "STALE" if reasons else "FRESH"
            detail = ", ".join(reasons) if reasons else f"git={stage_prov.get('git', '?')}"
        elif raw.get("inherits") and defn.target_field not in raw:
            status = "INHERITED"
            detail = f"from {raw['inherits']}"
        else:
            status = "MANUAL"
            detail = str(prov.get("source", "manual"))

        out.append(
            {
                "stage_id": defn.stage_id,
                "arch": arch,
                "status": status,
                "detail": detail,
                "src_hash": cur_hash,
                "use_cuda_graph": defn.use_cuda_graph,
            }
        )
    return out


_REGISTRY: list[StageDefinition[Any, Any]] = []
_REGISTERED_KEYS: set[tuple[str, str]] = set()
_DISCOVERED = False


def register_stage[ShapeT, CfgT](
    defn: StageDefinition[ShapeT, CfgT],
) -> StageDefinition[ShapeT, CfgT]:
    """Validate and register a Model C ``StageDefinition`` (rejecting duplicate entries)."""
    op, sep, stage_name = defn.stage_id.partition(".")
    if not sep or not op or not stage_name:
        raise ValueError(f"stage_id must have form '<op>.<stage>', got {defn.stage_id!r}")
    if not defn.backends:
        raise ValueError(f"stage {defn.stage_id!r} must declare at least one backend")
    norm_backends = tuple(b.strip().lower() for b in defn.backends)
    for b in norm_backends:
        key = (defn.stage_id, b)
        if key in _REGISTERED_KEYS:
            raise ValueError(f"Duplicate autotune stage registration for {key!r}")

    normalized = replace(defn, backends=norm_backends)
    for b in norm_backends:
        _REGISTERED_KEYS.add((normalized.stage_id, b))
    _REGISTRY.append(normalized)
    return normalized


def _single_field_patch(val: object) -> object:
    return asdict(val) if is_dataclass(val) and not isinstance(val, type) else val


def _identity_spill_key(_shape: str, cfg: Hashable) -> Hashable:
    return cfg


@dataclass(frozen=True, slots=True)
class VendorPlugin[ArchT, BackendT]:
    """Bound vendor tuning/backend surface for one autotune ``amd.py`` / ``nvidia.py`` module."""

    backends: tuple[str, ...]
    tuning: ModuleType
    resolve: Callable[[AcceleratorTarget], ArchT | None]
    make_backend: Callable[[ArchT], BackendT]

    def resolve_prod(self, target: AcceleratorTarget) -> ArchT:
        """Resolve ``target``'s production arch tuning table or raise ``ValueError``."""
        return resolve_prod_tuning(self.resolve, target)

    def field_backend(
        self, target: AcceleratorTarget, field_name: str
    ) -> Callable[[object], BackendT]:
        """Return a cached ``cfg -> BackendT`` builder overriding ``field_name`` on ``target``."""
        prod = self.resolve_prod(target)

        @cache
        def _make(cfg: object) -> BackendT:
            return self.make_backend(replace(prod, **{field_name: cfg}))  # type: ignore[type-var]

        return _make

    def rules_backend[*Args](
        self,
        target: AcceleratorTarget,
        rules_field: str,
        build_rules: Callable[[*Args], object],
        *,
        prepend: bool = False,
        stage_overrides: Mapping[str, object] | None = None,
    ) -> Callable[[*Args], BackendT]:
        """Return a cached backend builder overriding ``rules_field.rules`` on ``target``.

        ``build_rules`` may return either a single rule object or a ``tuple``/``list`` of rules.
        """
        prod = self.resolve_prod(target)
        base_stage = getattr(prod, rules_field)
        tail_rules: tuple[object, ...] = tuple(base_stage.rules) if prepend else ()
        overrides = dict(stage_overrides) if stage_overrides is not None else {}

        @cache
        def _make(*args: *Args) -> BackendT:
            built = build_rules(*args)
            new_rules: tuple[object, ...] = (
                tuple(built) if isinstance(built, (tuple, list)) else (built,)
            )
            patched_stage = replace(base_stage, rules=(*new_rules, *tail_rules), **overrides)
            return self.make_backend(replace(prod, **{rules_field: patched_stage}))  # type: ignore[type-var]

        return _make

    def prepare_field[CfgT](
        self,
        field_name: str,
        build: Callable[
            [torch.device, AcceleratorTarget, Callable[[CfgT], BackendT]],
            StageHarness[str, CfgT],
        ],
    ) -> Callable[[torch.device, AcceleratorTarget], StageHarness[str, CfgT]]:
        """Build a lazy ``prepare`` callback wired to ``self.field_backend(target, field_name)``."""

        def _prepare(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, CfgT]:
            return build(dev, target, self.field_backend(target, field_name))

        return _prepare

    def register_field_stage[CfgT: Hashable](
        self,
        *,
        stage_id: str,
        description: str,
        patch_field: str,
        space: tuple[SpaceEntry[CfgT], ...],
        prepare: Callable[[torch.device, AcceleratorTarget], StageHarness[str, CfgT]],
        shape: str | None = None,
        spill_key: Callable[[str, CfgT], Hashable] | None = _identity_spill_key,
        use_cuda_graph: bool = False,
        cold_l2: bool = True,
        max_spill_bytes: int = 0,
    ) -> StageDefinition[str, CfgT]:
        """Register a single-shape scalar or dataclass ``patch_field`` stage for this vendor."""
        shape_label = patch_field if shape is None else shape
        return register_stage(
            StageDefinition[str, CfgT](
                stage_id=stage_id,
                backends=self.backends,
                description=description,
                tuning=self.tuning,
                patch_field=patch_field,
                shapes=(shape_label,),
                space=space,
                spill_key=spill_key,
                prod_cfg=lambda arch, _s: getattr(arch, patch_field),
                build_patch=lambda rep: _single_field_patch(rep.results[0].winner),
                candidate_patch=lambda _s, cfg: _single_field_patch(cfg),
                prepare=prepare,
                coarse_anchor_only=False,
                use_cuda_graph=use_cuda_graph,
                cold_l2=cold_l2,
                max_spill_bytes=max_spill_bytes,
            )
        )

    def register_pdl_stage(
        self,
        *,
        stage_id: str,
        description: str,
        enable_reason: str,
        prepare: Callable[[torch.device, AcceleratorTarget], StageHarness[str, bool]],
        patch_field: str = "use_pdl",
        shape: str | None = None,
        disable_reason: str = "standard launch (PDL disabled)",
        use_cuda_graph: bool = True,
        max_spill_bytes: int = 0,
    ) -> StageDefinition[str, bool]:
        """Register a standard NVIDIA boolean PDL toggle stage for this vendor."""
        return self.register_field_stage(
            stage_id=stage_id,
            description=description,
            patch_field=patch_field,
            shape=shape,
            space=pdl_toggle_space(enable_reason, disable_reason=disable_reason),
            spill_key=lambda _s, on: on,
            prepare=prepare,
            use_cuda_graph=use_cuda_graph,
            max_spill_bytes=max_spill_bytes,
        )


def discover_plugins() -> tuple[StageDefinition[Any, Any], ...]:
    """Auto-import every flat plugin or plugin subpackage under ``scripts/autotune/`` once."""
    global _DISCOVERED  # noqa: PLW0603
    if not _DISCOVERED:
        pkg_dir = Path(__file__).resolve().parent
        for mod in sorted(pkgutil.iter_modules([str(pkg_dir)]), key=lambda m: m.name):
            if mod.name.startswith("_") or mod.name == "engine":
                continue
            if mod.ispkg:
                sub_dir = pkg_dir / mod.name
                for sub in sorted(pkgutil.iter_modules([str(sub_dir)]), key=lambda m: m.name):
                    if not sub.name.startswith("_"):
                        importlib.import_module(f"{__package__}.{mod.name}.{sub.name}")
            else:
                importlib.import_module(f"{__package__}.{mod.name}")
        _DISCOVERED = True
    return tuple(_REGISTRY)


_CTA_COST_PRECISION = 2
_CTA_COST_FLOOR = 0.01


def normalize_tile_cta_costs[ShapeT, TileT](
    report: StageReport[ShapeT, TileT],
    *,
    work_scale: Callable[[TileT], float],
    label: str = "normalize_tile_cta_costs",
) -> dict[str, tuple[TileT, ...]]:
    """Build a ``{"tiles": ...}`` patch with ``cta_cost`` normalized to the first tile."""
    if not report.results:
        raise ValueError(f"{label} received empty results")
    raw = [res.winner_ms * work_scale(res.winner) for res in report.results]
    base = raw[0]
    if not (0.0 < base < float("inf")):
        raise ValueError(f"{label} received invalid base cost {base}")
    return {
        "tiles": tuple(
            replace(
                res.winner,  # type: ignore[type-var]
                cta_cost=max(_CTA_COST_FLOOR, round(cost / base, _CTA_COST_PRECISION)),
            )
            for res, cost in zip(report.results, raw, strict=True)
        )
    }


def match_stage_selectors(
    stages: Sequence[StageDefinition[Any, Any]],
    selectors: Sequence[str],
    *,
    known_stages: Sequence[StageDefinition[Any, Any]] | None = None,
) -> list[StageDefinition[Any, Any]]:
    """Validate ``selectors`` against ``known_stages`` and return matching stages in order."""
    pool = stages if known_stages is None else known_stages
    known = {s.stage_id for s in pool} | {s.op for s in pool}
    tokens = [tok for raw in selectors if (tok := raw.strip())]
    for tok in tokens:
        if tok not in known:
            raise ValueError(f"Unknown selector {tok!r}. Known: {sorted(known)}")
    out: list[StageDefinition[Any, Any]] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for tok in tokens:
        for s in stages:
            key = (s.stage_id, s.backends)
            if tok in {s.stage_id, s.op} and key not in seen:
                seen.add(key)
                out.append(s)
    return out


def select_stages(
    selectors: Sequence[str], *, target: AcceleratorTarget, run_all: bool = False
) -> list[StageDefinition[Any, Any]]:
    """Resolve op/stage selectors against stages compatible with ``target.backend``."""
    all_stages = discover_plugins()
    compat = [s for s in all_stages if target.backend in s.backends]
    if run_all:
        return compat
    if not selectors:
        raise ValueError("Pass '<op>' / '<op>.<stage>' selectors, or --all / --list.")
    return match_stage_selectors(compat, selectors, known_stages=all_stages)


__all__ = [
    "PDL_SUPPORT_GUARD",
    "CandidateRunner",
    "ParityBaseline",
    "PatchBuilder",
    "RulesBuilder",
    "StageDefinition",
    "StageHarness",
    "VendorPlugin",
    "apply_stage_patch",
    "bound_sort_key",
    "build_stage_patch",
    "cap_tier_keys",
    "collapse_interior_ties",
    "collapse_runs",
    "compress_crossover_threshold",
    "compress_interval_rules",
    "compress_rules",
    "describe_stage_space",
    "discover_plugins",
    "enforce_monotonic_key",
    "leaf_coverage_summary",
    "make_candidate_validator",
    "match_stage_selectors",
    "normalize_tile_cta_costs",
    "pdl_toggle_space",
    "prune_identical_tiers",
    "prune_subsumed_rules",
    "register_stage",
    "resolve_prod_tuning",
    "resolve_tuning_arch",
    "select_stages",
    "smooth_monotonic_tier",
    "stage_coverage_summary",
    "stage_provenance_status",
    "validate_stage_patch",
    "validate_stage_rules",
    "validate_stage_space",
    "write_stage_patch",
    "write_stage_rules",
]
