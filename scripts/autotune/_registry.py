"""Pure-CPU Model C stage definitions, tuning-table validation, coverage, and plugin registry."""

from __future__ import annotations

import importlib
import pkgutil
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from ._io import ShapeResult, StageReport, write_tuning_stage
from ._space import (
    CandidateFamily,
    CandidateValidator,
    FixedCandidate,
    SpaceEntry,
    expand_coarse_space,
    expand_refine_space,
    format_space_description,
)

type CandidateRunner[CfgT] = Callable[[CfgT], Any]
type RulesBuilder = Callable[[StageReport[Any, Any]], tuple[Any, ...]]


@dataclass(frozen=True, slots=True)
class StageHarness[ShapeT, CfgT]:
    """GPU benchmark harness created lazily by ``StageDefinition.prepare(dev, target)``."""

    runners: Callable[[ShapeT], CandidateRunner[CfgT] | Sequence[CandidateRunner[CfgT]]]
    spills: Callable[[ShapeT, CfgT], int | None] | None = None
    check: Callable[[torch.Tensor, torch.Tensor], bool] | None = None
    prod_cfg: Callable[[ShapeT], CfgT] | None = None


@dataclass(frozen=True, slots=True)
class StageDefinition[ShapeT, CfgT]:
    """Pure-CPU autotune stage contract paired with a lazy GPU ``prepare`` harness."""

    stage_id: str
    backends: tuple[str, ...]
    description: str
    shapes: Sequence[ShapeT] | Callable[[AcceleratorTarget], Sequence[ShapeT]]
    space: tuple[SpaceEntry[Any], ...]
    prepare: Callable[[torch.device, AcceleratorTarget], StageHarness[ShapeT, CfgT]]
    prod_cfg: Callable[[Any, ShapeT], CfgT] | None = None
    spill_key: Callable[[ShapeT, CfgT], Hashable] | None = None
    tuning: ModuleType | None = None
    rules_field: str | None = None
    build_rules: RulesBuilder | None = None
    candidate_rule: Callable[[ShapeT, CfgT], object] | None = None
    validate_candidate: Callable[[AcceleratorTarget, ShapeT, CfgT], None] | None = None
    coarse_anchor_only: bool = True

    def __post_init__(self) -> None:
        if self.rules_field is not None and self.tuning is None:
            raise ValueError(f"stage {self.stage_id!r}: 'rules_field' requires 'tuning' to be set")
        if self.candidate_rule is not None and self.validate_candidate is not None:
            raise ValueError(
                f"stage {self.stage_id!r}: set at most one of candidate_rule and validate_candidate"
            )
        if self.candidate_rule is not None and not self.is_writable:
            raise ValueError(
                f"stage {self.stage_id!r}: candidate_rule requires writable tuning and rules_field"
            )
        if self.tuning is not None and self.rules_field is not None:
            arch_tunings: Any = getattr(self.tuning, "ARCH_TUNINGS", None)
            if not isinstance(arch_tunings, Mapping) or not arch_tunings:
                raise ValueError(f"{self.tuning.__name__} must export non-empty ARCH_TUNINGS")
            for arch_name, table in arch_tunings.items():
                if not hasattr(table, self.rules_field):
                    raise ValueError(
                        f"stage {self.stage_id!r}: "
                        f"{self.tuning.__name__}.ARCH_TUNINGS[{arch_name!r}] "
                        f"has no attribute {self.rules_field!r}"
                    )
            if self.build_rules is None:
                raise ValueError(
                    f"stage {self.stage_id!r}: writable stage requires explicit build_rules"
                )
            if self.candidate_rule is None and self.validate_candidate is None:
                raise ValueError(
                    f"stage {self.stage_id!r}: writable stage requires candidate_rule or "
                    "validate_candidate"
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
    def is_writable(self) -> bool:
        return self.tuning is not None and self.rules_field is not None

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


def _bound_le(narrow: int | None, broad: int | None) -> bool:
    return broad is None or (narrow is not None and narrow <= broad)


def prune_subsumed_rules[RuleT](
    rules: Sequence[RuleT],
    *,
    exact: Callable[[RuleT], Hashable],
    bounds: Callable[[RuleT], tuple[int | None, ...]],
    cfg: Callable[[RuleT], object],
) -> list[RuleT]:
    """Drop any rule immediately followed by a broader rule with identical ``exact`` and ``cfg``.

    Each element of ``bounds(rule)`` is an upper bound (``None`` means unbounded / catch-all).
    Iterates to a fixed point so multi-dimensional subsumption chains collapse cleanly.
    """
    out = list(rules)
    changed = True
    while changed:
        changed = False
        pruned: list[RuleT] = []
        for idx, rule in enumerate(out):
            if idx + 1 < len(out):
                nxt = out[idx + 1]
                if (
                    exact(rule) == exact(nxt)
                    and cfg(rule) == cfg(nxt)
                    and all(_bound_le(a, b) for a, b in zip(bounds(rule), bounds(nxt), strict=True))
                ):
                    changed = True
                    continue
            pruned.append(rule)
        out = pruned
    return out


def resolve_tuning_arch(tuning_mod: ModuleType, target: AcceleratorTarget) -> str:
    """Resolve ``target`` to its canonical architecture key in ``tuning_mod.ARCH_TUNINGS``."""
    mod: Any = tuning_mod
    resolved = mod.resolve_arch_tuning(target)
    for arch_name, table in mod.ARCH_TUNINGS.items():
        if table is resolved:
            return str(arch_name)
    for arch_name, table in mod.ARCH_TUNINGS.items():
        if table == resolved:
            return str(arch_name)
    raise KeyError(f"Could not match resolved tuning for {target} in {tuning_mod.__name__}")


def validate_stage_rules(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    rules: Sequence[object],
) -> str:
    """Validate ``rules`` against ``defn.tuning.validate_tuning`` and return the resolved arch."""
    if defn.tuning is None or defn.rules_field is None:
        raise ValueError(f"Stage {defn.stage_id!r} is report-only (no tuning module bound)")
    mod: Any = defn.tuning
    arch_name = resolve_tuning_arch(defn.tuning, target)
    base = mod.ARCH_TUNINGS[arch_name]
    stage_obj = getattr(base, defn.rules_field)
    candidate = replace(base, **{defn.rules_field: replace(stage_obj, rules=tuple(rules))})
    mod.validate_tuning(candidate, arch=arch_name)
    return arch_name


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
    arch_name = validate_stage_rules(defn, target, rules)
    mod: Any = defn.tuning
    dest: Path = mod.TUNING_DATA_PATH if dest_override is None else dest_override
    tag_types: Mapping[str, type[Any]] = getattr(mod, "TAG_TYPES", MappingProxyType({}))
    changed = write_tuning_stage(
        dest,
        arch_name,
        defn.rules_field,
        rules,
        tag_types=tag_types,
        provenance=provenance,
    )
    if changed:
        reloaded = load_arch_tunings(dest, type(mod.ARCH_TUNINGS[arch_name]), tag_types=tag_types)
        mod.validate_tuning(reloaded[arch_name], arch=arch_name)
    return dest, changed


def make_candidate_validator[ShapeT, CfgT](
    defn: StageDefinition[ShapeT, CfgT],
    target: AcceleratorTarget,
) -> CandidateValidator[ShapeT, CfgT] | None:
    """Return a single-candidate legality validator backed by ``validate_tuning``."""
    if defn.validate_candidate is not None:
        return defn.validate_candidate
    if defn.candidate_rule is None:
        return None
    assert defn.tuning is not None
    assert defn.rules_field is not None
    mod: Any = defn.tuning
    field_name = defn.rules_field
    arch_name = resolve_tuning_arch(defn.tuning, target)
    base_tbl = mod.ARCH_TUNINGS[arch_name]
    stage_obj = getattr(base_tbl, field_name)
    base_rules: tuple[object, ...] = tuple(stage_obj.rules)
    cand_rule_fn = defn.candidate_rule

    def _validate_rule(tgt: AcceleratorTarget, shape: ShapeT, cfg: CfgT) -> None:
        rule = cand_rule_fn(shape, cfg)
        if tgt == target:
            candidate_tbl = replace(
                base_tbl, **{field_name: replace(stage_obj, rules=(rule, *base_rules))}
            )
            mod.validate_tuning(candidate_tbl, arch=arch_name)
        else:
            validate_stage_rules(defn, tgt, (rule, *base_rules))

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
        if defn.is_writable and defn.build_rules is not None:
            fake_report = StageReport(defn.stage_id, tuple(sample_results), 0.0, 0.0, 0.0)
            validate_stage_rules(defn, target, defn.build_rules(fake_report))
            if defn.prod_cfg is not None:
                assert defn.rules_field is not None
                prod_results = tuple(
                    ShapeResult(s, prod, 1.0, 0, prod, 1.0, 1)
                    for s in shapes
                    for prod in (defn.prod_cfg(base_table, s),)
                )
                prod_rules = tuple(
                    defn.build_rules(StageReport(defn.stage_id, prod_results, 0.0, 0.0, 0.0))
                )
                validate_stage_rules(defn, target, prod_rules)
                stage_obj = getattr(base_table, defn.rules_field)
                rebuilt = replace(
                    base_table, **{defn.rules_field: replace(stage_obj, rules=prod_rules)}
                )
                for res in prod_results:
                    matched = defn.prod_cfg(rebuilt, res.shape)
                    if matched != res.winner:
                        raise ValueError(
                            f"{defn.stage_id} ({arch_name}) shape={res.shape!r}: build_rules "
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
        prod_by_shape = {s: defn.prod_cfg(arch_tuning, s) for s in shapes}
    dest_label = f" -> {defn.rules_field}.rules" if defn.is_writable else " (report-only)"
    return format_space_description(
        stage_id=defn.stage_id,
        target=target,
        dest_label=dest_label,
        shapes=shapes,
        space=defn.space,
        validator=validator,
        prod_by_shape=prod_by_shape,
    )


def stage_coverage_summary() -> list[tuple[str, str, str]]:
    """Return ``(module_label, stage_name, status)`` across all modern ``tuning.py`` modules."""
    stages = discover_plugins()
    registered: dict[tuple[str, str], str] = {}
    for s in stages:
        if s.tuning is not None:
            key = (s.tuning.__name__, s.rules_field or s.stage_id.partition(".")[2])
            registered[key] = "writable" if s.is_writable else "report-only"

    src_root = Path(__file__).resolve().parents[2] / "src" / "piper_kernels"
    rows: list[tuple[str, str, str]] = []
    for path in sorted(src_root.rglob("tuning.py")):
        rel = path.relative_to(src_root)
        if len(rel.parts) < 2 or rel.parts[-2] not in ("_nvidia", "_amd"):
            continue
        mod_name = "piper_kernels." + ".".join((*rel.parts[:-1], "tuning"))
        mod: Any = importlib.import_module(mod_name)
        arch_tunings = getattr(mod, "ARCH_TUNINGS", None)
        if not isinstance(arch_tunings, Mapping) or not arch_tunings:
            continue
        sample = next(iter(arch_tunings.values()))
        label = "/".join(rel.parts[:-1])
        for f in fields(sample):
            sub = getattr(sample, f.name)
            if is_dataclass(sub) and hasattr(sub, "rules"):
                status = registered.get((mod_name, f.name), "manual-only")
                rows.append((label, f.name, status))
    return rows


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
    "CandidateRunner",
    "RulesBuilder",
    "StageDefinition",
    "StageHarness",
    "bound_sort_key",
    "cap_tier_keys",
    "collapse_interior_ties",
    "collapse_runs",
    "compress_rules",
    "describe_stage_space",
    "discover_plugins",
    "enforce_monotonic_key",
    "make_candidate_validator",
    "match_stage_selectors",
    "prune_identical_tiers",
    "prune_subsumed_rules",
    "register_stage",
    "resolve_tuning_arch",
    "select_stages",
    "stage_coverage_summary",
    "validate_stage_rules",
    "validate_stage_space",
    "write_stage_rules",
]
