"""Declarative search-space primitives for Model C offline GPU autotuning.

Every autotune stage describes its candidate space as a tuple of ``CandidateFamily`` and
``FixedCandidate`` specs rather than ad-hoc Python loops:

- ``CandidateFamily`` declares one config dataclass's knob bounds (fixed scalars, coarse tuples,
  coupled tuple axes, dynamic ``(target, shape) -> Sequence`` axes, and ``Refine`` secondary axes),
  optional ``derive`` formulas, an optional ``when`` ``Guard``, and heuristic ``where`` ``Guard``s.
- Physical/ABI legality is NOT duplicated in plugins: ``expand_coarse_space`` and
  ``expand_refine_space`` filter candidates through the op's own ``validate_tuning`` /
  ``validate_candidate`` callback (catching only ``ValueError`` so real code bugs crash loudly).
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from types import MappingProxyType
from typing import Any, cast

from piper_kernels._triton.targets import AcceleratorTarget

type AxisKey = str | tuple[str, ...]
type AxisValues = tuple[Any, ...] | Callable[[AcceleratorTarget, Any], Sequence[Any]]
type DeriveFn = Callable[[AcceleratorTarget, Any, Mapping[str, Any]], Any]
type CandidateValidator[ShapeT, CfgT] = Callable[[AcceleratorTarget, ShapeT, CfgT], None]

_EMPTY_DERIVE: Mapping[str, DeriveFn] = MappingProxyType({})
_EMPTY_AXES: Mapping[AxisKey, tuple[Any, ...]] = MappingProxyType({})
_EMPTY_REFINE: Mapping[AxisKey, tuple[Any, tuple[Any, ...]]] = MappingProxyType({})


def _axis_label(key: AxisKey) -> str:
    return key if isinstance(key, str) else f"({', '.join(key)})"


def _validate_axis_values(key: AxisKey, vals: tuple[Any, ...], *, label: str) -> None:
    if not vals:
        raise ValueError(f"{label}: axis {_axis_label(key)!r} resolved to empty values")
    if len(vals) != len(set(vals)):
        raise ValueError(f"{label}: axis {_axis_label(key)!r} has duplicate values {vals!r}")
    if isinstance(key, tuple):
        width = len(key)
        for item in vals:
            if not isinstance(item, tuple) or len(item) != width:
                raise ValueError(
                    f"{label}: coupled axis {_axis_label(key)!r} expected {width}-tuples, "
                    f"got {item!r}"
                )


def _assign_axis_value(target: dict[str, Any], key: AxisKey, value: object) -> None:
    if isinstance(key, str):
        target[key] = value
    else:
        assert isinstance(value, tuple)
        for name, item in zip(key, value, strict=True):
            target[name] = item


def _extract_axis_value(cfg: object, key: AxisKey) -> object:
    return getattr(cfg, key) if isinstance(key, str) else tuple(getattr(cfg, n) for n in key)


@dataclass(frozen=True, slots=True)
class Guard[PredT]:
    """Named search-space predicate paired with a mandatory human-readable rationale."""

    reason: str
    predicate: PredT

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise ValueError("Guard.reason must be a non-empty explanation")
        if not callable(self.predicate):
            raise ValueError(f"Guard.predicate must be callable, got {self.predicate!r}")


@dataclass(frozen=True, slots=True)
class Refine:
    """Secondary knob axis swept only on coarse tournament finalists."""

    values: AxisValues
    coarse: Any = MISSING

    def __post_init__(self) -> None:
        if isinstance(self.values, (list, set)):
            raise ValueError("Refine.values must be an immutable tuple or callable, not list/set")
        if not isinstance(self.values, tuple) and not callable(self.values):
            raise ValueError(f"Refine.values must be tuple or callable, got {self.values!r}")
        if isinstance(self.values, tuple):
            _validate_axis_values("values", self.values, label="Refine")
            if (
                self.coarse is not MISSING
                and not callable(self.coarse)
                and self.coarse not in self.values
            ):
                raise ValueError(
                    f"Refine coarse seed {self.coarse!r} is not in values {self.values!r}"
                )


@dataclass(frozen=True, slots=True)
class FixedCandidate[CfgT]:
    """Single literal candidate (e.g. ``None`` to benchmark disabling an optional stage)."""

    value: CfgT
    reason: str
    when: Guard[Callable[[AcceleratorTarget, Any], bool]] | None = None

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise ValueError("FixedCandidate.reason must be a non-empty explanation")
        if self.when is not None and not isinstance(self.when, Guard):
            raise ValueError(f"FixedCandidate.when must be a Guard, got {self.when!r}")

    @property
    def label(self) -> str:
        return f"Fixed({self.value!r})"


def _validate_axis_entry(
    key: AxisKey,
    spec: object,
    *,
    dc_fields: Mapping[str, Any],
    seen: set[str],
    label: str,
) -> None:
    if isinstance(key, str):
        names = (key,)
    elif isinstance(key, tuple) and len(key) >= 2 and all(isinstance(k, str) for k in key):
        names = key
    else:
        raise ValueError(
            f"{label}: invalid axis key {key!r} (expected field name or tuple of >=2 names)"
        )
    for field_name in names:
        if field_name not in dc_fields:
            raise ValueError(f"{label}: unknown field {field_name!r} (valid: {sorted(dc_fields)})")
        if field_name in seen:
            raise ValueError(f"{label}: duplicate field specification for {field_name!r}")
        seen.add(field_name)

    if isinstance(spec, (list, set)):
        raise ValueError(
            f"{label}: axis {_axis_label(key)!r} must use tuple (not list/set) for immutability"
        )
    if isinstance(spec, Refine):
        if isinstance(spec.values, tuple):
            _validate_axis_values(key, spec.values, label=label)
    elif isinstance(spec, tuple):
        _validate_axis_values(key, spec, label=label)
    elif isinstance(key, tuple) and not callable(spec):
        raise ValueError(
            f"{label}: coupled axis {_axis_label(key)!r} must be tuple, callable, or Refine"
        )


@dataclass(frozen=True, slots=True)
class CandidateFamily[CfgT]:
    """Declarative search-space table for one config dataclass family."""

    cfg_cls: type[CfgT]
    axes: Mapping[AxisKey, Any]
    derive: Mapping[str, DeriveFn] = field(default=_EMPTY_DERIVE)
    when: Guard[Callable[[AcceleratorTarget, Any], bool]] | None = None
    where: tuple[Guard[Callable[[AcceleratorTarget, Any, CfgT], bool]], ...] = ()
    name: str | None = None

    def __post_init__(self) -> None:
        if not is_dataclass(self.cfg_cls) or not isinstance(self.cfg_cls, type):
            raise ValueError(
                f"CandidateFamily.cfg_cls must be a dataclass type, got {self.cfg_cls!r}"
            )
        label = self.label
        dc_fields = {f.name: f for f in fields(self.cfg_cls) if f.init}
        seen: set[str] = set()
        for key, spec in self.axes.items():
            _validate_axis_entry(key, spec, dc_fields=dc_fields, seen=seen, label=label)
        for field_name, fn in self.derive.items():
            if field_name not in dc_fields:
                raise ValueError(
                    f"{label}: unknown derive field {field_name!r} (valid: {sorted(dc_fields)})"
                )
            if field_name in seen:
                raise ValueError(f"{label}: field {field_name!r} specified in both axes and derive")
            if not callable(fn):
                raise ValueError(f"{label}: derive[{field_name!r}] must be callable")
            seen.add(field_name)
        missing = [
            f.name
            for f in dc_fields.values()
            if f.default is MISSING and f.default_factory is MISSING and f.name not in seen
        ]
        if missing:
            raise ValueError(
                f"{label}: missing required field(s) {sorted(missing)} for {self.cfg_cls.__name__}"
            )
        if self.when is not None and not isinstance(self.when, Guard):
            raise ValueError(f"{label}: when must be a Guard, got {self.when!r}")
        if not all(isinstance(g, Guard) for g in self.where):
            raise ValueError(f"{label}: where entries must all be Guard instances")
        object.__setattr__(self, "axes", MappingProxyType(dict(self.axes)))
        object.__setattr__(self, "derive", MappingProxyType(dict(self.derive)))

    @property
    def label(self) -> str:
        return self.name or self.cfg_cls.__name__

    @property
    def has_refine(self) -> bool:
        return any(isinstance(spec, Refine) for spec in self.axes.values())


type SpaceEntry[CfgT] = CandidateFamily[CfgT] | FixedCandidate[CfgT]


@dataclass(frozen=True, slots=True)
class FamilyExpansion[CfgT]:
    """Per-shape expansion statistics and resolved bounds for one space entry."""

    label: str
    active: bool
    raw_count: int = 0
    legal_count: int = 0
    candidates: tuple[CfgT, ...] = ()
    resolved_axes: Mapping[AxisKey, tuple[Any, ...]] = field(default=_EMPTY_AXES)
    resolved_refine: Mapping[AxisKey, tuple[Any, tuple[Any, ...]]] = field(default=_EMPTY_REFINE)


def _resolve_spec_values(
    key: AxisKey, spec: object, target: AcceleratorTarget, shape: object, *, label: str
) -> tuple[Any, ...]:
    if callable(spec):
        vals = tuple(cast(Sequence[Any], spec(target, shape)))
        _validate_axis_values(key, vals, label=label)
        return vals
    return spec if isinstance(spec, tuple) else (spec,)


def _resolve_refine(
    key: AxisKey, spec: Refine, target: AcceleratorTarget, shape: object, *, label: str
) -> tuple[Any, tuple[Any, ...]]:
    vals = _resolve_spec_values(key, spec.values, target, shape, label=label)
    if spec.coarse is MISSING:
        seed = vals[len(vals) // 2]
    elif callable(spec.coarse):
        seed = spec.coarse(target, shape, vals)
    else:
        seed = spec.coarse
    if seed not in vals:
        raise ValueError(
            f"{label}: Refine coarse seed {seed!r} for {_axis_label(key)!r} "
            f"not in resolved values {vals!r} at shape={shape!r}"
        )
    return seed, vals


def _resolve_family_axes(
    fam: CandidateFamily[Any], target: AcceleratorTarget, shape: object
) -> tuple[dict[AxisKey, tuple[Any, ...]], dict[AxisKey, tuple[Any, tuple[Any, ...]]]]:
    resolved_axes: dict[AxisKey, tuple[Any, ...]] = {}
    resolved_refine: dict[AxisKey, tuple[Any, tuple[Any, ...]]] = {}
    for key, spec in fam.axes.items():
        if isinstance(spec, Refine):
            resolved_refine[key] = _resolve_refine(key, spec, target, shape, label=fam.label)
        else:
            resolved_axes[key] = _resolve_spec_values(key, spec, target, shape, label=fam.label)
    return resolved_axes, resolved_refine


def _is_legal[ShapeT, CfgT](
    validator: CandidateValidator[ShapeT, CfgT] | None,
    target: AcceleratorTarget,
    shape: ShapeT,
    cfg: CfgT,
) -> bool:
    if validator is None:
        return True
    try:
        validator(target, shape, cfg)
    except ValueError:
        return False
    return True


def _eval_family_fields[ShapeT, CfgT](
    fam: CandidateFamily[CfgT],
    vals_dict: dict[str, Any],
    target: AcceleratorTarget,
    shape: ShapeT,
    *,
    validator: CandidateValidator[ShapeT, CfgT] | None,
) -> tuple[CfgT, bool, bool]:
    for field_name, fn in fam.derive.items():
        vals_dict[field_name] = fn(target, shape, vals_dict)
    cfg = fam.cfg_cls(**vals_dict)
    if not _is_legal(validator, target, shape, cfg):
        return cfg, False, False
    return cfg, True, all(g.predicate(target, shape, cfg) for g in fam.where)


def _expand_fixed_coarse[ShapeT, CfgT](
    entry: FixedCandidate[CfgT],
    target: AcceleratorTarget,
    shape: ShapeT,
    *,
    validator: CandidateValidator[ShapeT, CfgT] | None,
) -> FamilyExpansion[CfgT]:
    if entry.when is not None and not entry.when.predicate(target, shape):
        return FamilyExpansion(label=entry.label, active=False)
    if not _is_legal(validator, target, shape, entry.value):
        return FamilyExpansion(label=entry.label, active=True, raw_count=1, legal_count=0)
    return FamilyExpansion(
        label=entry.label, active=True, raw_count=1, legal_count=1, candidates=(entry.value,)
    )


def _expand_family_coarse[ShapeT, CfgT](
    fam: CandidateFamily[CfgT],
    target: AcceleratorTarget,
    shape: ShapeT,
    *,
    validator: CandidateValidator[ShapeT, CfgT] | None,
) -> FamilyExpansion[CfgT]:
    if fam.when is not None and not fam.when.predicate(target, shape):
        return FamilyExpansion(label=fam.label, active=False)
    resolved_axes, resolved_refine = _resolve_family_axes(fam, target, shape)
    keys = tuple(fam.axes.keys())
    domains = [(resolved_refine[k][0],) if k in resolved_refine else resolved_axes[k] for k in keys]
    raw_count = legal_count = 0
    kept: list[CfgT] = []
    for combo in itertools.product(*domains):
        raw_count += 1
        vals_dict: dict[str, Any] = {}
        for key, val in zip(keys, combo, strict=True):
            _assign_axis_value(vals_dict, key, val)
        cfg, is_legal, is_kept = _eval_family_fields(
            fam, vals_dict, target, shape, validator=validator
        )
        legal_count += int(is_legal)
        if is_kept:
            kept.append(cfg)
    return FamilyExpansion(
        label=fam.label,
        active=True,
        raw_count=raw_count,
        legal_count=legal_count,
        candidates=tuple(dict.fromkeys(kept)),
        resolved_axes=MappingProxyType(resolved_axes),
        resolved_refine=MappingProxyType(resolved_refine),
    )


def expand_coarse_space[ShapeT, CfgT](
    space: Sequence[SpaceEntry[CfgT]],
    target: AcceleratorTarget,
    shape: ShapeT,
    *,
    validator: CandidateValidator[ShapeT, CfgT] | None = None,
) -> tuple[list[CfgT], list[FamilyExpansion[CfgT]]]:
    """Expand coarse candidates and per-family stats across ``space`` for ``(target, shape)``."""
    expansions = [
        _expand_fixed_coarse(entry, target, shape, validator=validator)
        if isinstance(entry, FixedCandidate)
        else _expand_family_coarse(entry, target, shape, validator=validator)
        for entry in space
    ]
    cands = list(dict.fromkeys(c for exp in expansions for c in exp.candidates))
    return cands, expansions


def _match_finalist_base(
    fin: object, non_refine: Mapping[AxisKey, tuple[Any, ...]]
) -> dict[str, Any] | None:
    base_fields: dict[str, Any] = {}
    for key, domain in non_refine.items():
        val = _extract_axis_value(fin, key)
        if val not in domain:
            return None
        _assign_axis_value(base_fields, key, val)
    return base_fields


def _expand_family_refine[ShapeT, CfgT](
    fam: CandidateFamily[CfgT],
    target: AcceleratorTarget,
    shape: ShapeT,
    finalists: Sequence[CfgT],
    *,
    validator: CandidateValidator[ShapeT, CfgT] | None,
) -> list[CfgT]:
    if not fam.has_refine or (fam.when is not None and not fam.when.predicate(target, shape)):
        return []
    matching = [fin for fin in finalists if isinstance(fin, fam.cfg_cls)]
    if not matching:
        return []
    resolved_axes, resolved_refine = _resolve_family_axes(fam, target, shape)
    refine_keys = tuple(resolved_refine.keys())
    refine_domains = [resolved_refine[k][1] for k in refine_keys]
    out: list[CfgT] = []
    for fin in matching:
        base_fields = _match_finalist_base(fin, resolved_axes)
        if base_fields is None:
            continue
        for combo in itertools.product(*refine_domains):
            vals_dict = dict(base_fields)
            for key, val in zip(refine_keys, combo, strict=True):
                _assign_axis_value(vals_dict, key, val)
            cfg, _, is_kept = _eval_family_fields(
                fam, vals_dict, target, shape, validator=validator
            )
            if is_kept:
                out.append(cfg)
    return list(dict.fromkeys(out))


def expand_refine_space[ShapeT, CfgT](
    space: Sequence[SpaceEntry[CfgT]],
    target: AcceleratorTarget,
    shape: ShapeT,
    finalists: Sequence[CfgT],
    *,
    validator: CandidateValidator[ShapeT, CfgT] | None = None,
) -> list[CfgT]:
    """Expand secondary ``Refine`` axes on ``finalists`` across all active families."""
    if not finalists:
        return []
    return list(
        dict.fromkeys(
            cand
            for entry in space
            if isinstance(entry, CandidateFamily)
            for cand in _expand_family_refine(entry, target, shape, finalists, validator=validator)
        )
    )


def _format_variants[T](counts: Counter[T], fmt: Callable[[T], str]) -> str:
    if len(counts) == 1:
        return fmt(next(iter(counts)))
    return " | ".join(f"{fmt(val)} [{n} shapes]" for val, n in counts.items())


def _describe_axes(
    entry: CandidateFamily[Any], active: Sequence[FamilyExpansion[Any]]
) -> list[str]:
    lines = ["    axes:"]
    for key, spec in entry.axes.items():
        klabel = _axis_label(key)
        if isinstance(spec, Refine):
            counts = Counter(e.resolved_refine[key] for e in active)
            text = _format_variants(counts, lambda p: f"Refine({p[1]!r}, coarse={p[0]!r})")
        else:
            counts = Counter(e.resolved_axes[key] for e in active)
            is_fixed = not isinstance(spec, tuple) and not callable(spec)
            text = _format_variants(
                counts,
                lambda v, fx=is_fixed: f"{v[0]!r} (fixed)" if fx and len(v) == 1 else repr(v),
            )
        lines.append(f"      {klabel}: {text}")
    return lines


def _describe_entry(
    idx: int, entry: SpaceEntry[Any], exps: Sequence[FamilyExpansion[Any]], total_shapes: int
) -> list[str]:
    active = [e for e in exps if e.active]
    lines = [f"  Family {idx}: {entry.label} (active on {len(active)}/{total_shapes} shapes)"]
    if isinstance(entry, FixedCandidate):
        lines.append(f"    reason: {entry.reason}")
        if entry.when is not None:
            lines.append(f"    when: {entry.when.reason}")
        return lines
    if entry.when is not None:
        lines.append(f"    when: {entry.when.reason}")
    if active:
        lines.extend(_describe_axes(entry, active))
    if entry.derive:
        lines.append(f"    derive: {', '.join(entry.derive)}")
    if entry.where:
        lines.append("    where:")
        lines.extend(f"      - {g.reason}" for g in entry.where)
    if active:
        raw_lo, raw_hi = min(e.raw_count for e in active), max(e.raw_count for e in active)
        leg_lo, leg_hi = min(e.legal_count for e in active), max(e.legal_count for e in active)
        kept_lo, kept_hi = (
            min(len(e.candidates) for e in active),
            max(len(e.candidates) for e in active),
        )
        lines.append(
            f"    coarse/shape: raw {raw_lo}..{raw_hi} -> legal {leg_lo}..{leg_hi} "
            f"-> kept {kept_lo}..{kept_hi}"
        )
    return lines


def format_space_description[ShapeT, CfgT](
    *,
    stage_id: str,
    target: AcceleratorTarget,
    dest_label: str,
    shapes: Sequence[ShapeT],
    space: Sequence[SpaceEntry[CfgT]],
    validator: CandidateValidator[ShapeT, CfgT] | None = None,
    prod_by_shape: Mapping[ShapeT, CfgT] | None = None,
) -> str:
    """Evaluate ``space`` on CPU across ``shapes`` and format a human-readable spec sheet."""
    per_entry: list[list[FamilyExpansion[CfgT]]] = [[] for _ in space]
    uncovered: list[tuple[ShapeT, CfgT]] = []
    total_coarse = total_refined = 0

    for shape in shapes:
        core, exps = expand_coarse_space(space, target, shape, validator=validator)
        for idx, exp in enumerate(exps):
            per_entry[idx].append(exp)
        refined = expand_refine_space(space, target, shape, core, validator=validator)
        full_set = set(core) | set(refined)
        total_coarse += len(core)
        total_refined += len(full_set)
        if prod_by_shape is not None and shape in prod_by_shape:
            prod = prod_by_shape[shape]
            if prod not in full_set:
                uncovered.append((shape, prod))

    lines = [
        f"=== {stage_id} ({target.backend}:{target.architecture}{dest_label}, "
        f"{len(shapes)} shapes, {total_coarse} coarse / {total_refined} total candidates) ==="
    ]
    for idx, (entry, exps) in enumerate(zip(space, per_entry, strict=True), start=1):
        lines.extend(_describe_entry(idx, entry, exps, len(shapes)))

    if prod_by_shape is not None:
        covered = len(prod_by_shape) - len(uncovered)
        lines.append(
            f"  Production coverage: {covered}/{len(prod_by_shape)} shapes inside declared space"
        )
        lines.extend(f"    outside: shape={s!r} prod={p!r}" for s, p in uncovered[:4])
        if len(uncovered) > 4:
            lines.append(f"    ... (+{len(uncovered) - 4} more)")
    return "\n".join(lines)


__all__ = [
    "AxisKey",
    "AxisValues",
    "CandidateFamily",
    "CandidateValidator",
    "DeriveFn",
    "FamilyExpansion",
    "FixedCandidate",
    "Guard",
    "Refine",
    "SpaceEntry",
    "expand_coarse_space",
    "expand_refine_space",
    "format_space_description",
]
