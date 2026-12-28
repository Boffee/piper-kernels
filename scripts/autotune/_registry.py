"""Pure-CPU V2 stage definitions, tuning-table validation, coverage, and plugin registry."""

from __future__ import annotations

import importlib
import json
import pkgutil
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import triton

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import CLOSED_TUNING_TYPES, DispatchThreshold, TuningSchema

from ._io import (
    ShapeResult,
    StageReport,
    WaveTileCalibration,
    compute_source_hash,
    prepare_tuning_patch,
)

type CandidateRunner[CfgT] = Callable[[CfgT], Any]
type CandidateValidator[ShapeT, CfgT] = Callable[[AcceleratorTarget, ShapeT, CfgT], None]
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
    calibrate: (
        Callable[
            [ShapeT, CfgT, Callable[[Callable[[], object]], float]],
            WaveTileCalibration | None,
        ]
        | None
    ) = None


@dataclass(frozen=True, slots=True)
class AdaptiveThresholdSearch:
    """Adaptive doubling + bisection search bounds for a ``DispatchThreshold`` stage."""

    min_limit: int = 0
    max_limit: int | None = None
    min_probe: int = 1
    max_probe: int = 4096
    bisect_steps: int = 2

    def __post_init__(self) -> None:
        if type(self.min_limit) is not int or self.min_limit < 0:
            raise ValueError(f"min_limit must be int >= 0, got {self.min_limit!r}")
        if self.max_limit is not None and (
            type(self.max_limit) is not int or self.max_limit <= self.min_limit
        ):
            raise ValueError(
                f"max_limit must be int > min_limit ({self.min_limit}), got {self.max_limit!r}"
            )
        if type(self.min_probe) is not int or self.min_probe <= self.min_limit:
            raise ValueError(
                f"min_probe ({self.min_probe!r}) must exceed min_limit ({self.min_limit})"
            )
        if type(self.max_probe) is not int or self.max_probe < self.min_probe:
            raise ValueError(
                f"max_probe ({self.max_probe!r}) must be >= min_probe ({self.min_probe})"
            )
        if self.max_limit is not None and self.min_probe > self.max_limit:
            raise ValueError(
                f"min_probe ({self.min_probe}) must be <= max_limit ({self.max_limit})"
            )
        if type(self.bisect_steps) is not int or self.bisect_steps < 0:
            raise ValueError(f"bisect_steps must be int >= 0, got {self.bisect_steps!r}")

    @property
    def upper_probe(self) -> int:
        """Return the highest point probed during offline bracketing."""
        return self.max_probe if self.max_limit is None else min(self.max_limit, self.max_probe)

    def resolve_patch(self, results: Sequence[ShapeResult[int, bool]]) -> DispatchThreshold:
        """Compress adaptive probe results into a ``DispatchThreshold`` (``None`` if unbounded)."""
        cutoff = compress_crossover_threshold(results, key=int, disabled=self.min_limit)
        if self.max_limit is None and cutoff >= self.upper_probe:
            return DispatchThreshold(limit=None)
        return DispatchThreshold(limit=cutoff)


@dataclass(frozen=True, slots=True)
class StageDefinition[ShapeT, CfgT]:
    """Pure-CPU V2 autotune stage contract paired with a lazy GPU ``prepare`` harness."""

    stage_id: str
    backends: tuple[str, ...]
    description: str
    shapes: Sequence[ShapeT] | Callable[[AcceleratorTarget], Sequence[ShapeT]]
    candidates: Callable[[AcceleratorTarget, ShapeT], Sequence[CfgT]]
    prepare: Callable[[torch.device, AcceleratorTarget], StageHarness[ShapeT, CfgT]]
    tuning: ModuleType
    patch_field: str
    build_patch: PatchBuilder
    validate_candidate: Callable[[AcceleratorTarget, ShapeT, CfgT], None]
    prod_cfg: Callable[[Any, ShapeT], CfgT | ParityBaseline[CfgT]] | None = None
    spill_key: Callable[[ShapeT, CfgT], Hashable] | None = None
    describe_space: tuple[str, ...] = ()
    use_cuda_graph: bool = False
    cold_l2: bool = True
    threshold_search: AdaptiveThresholdSearch | None = None

    def _validate_tuning_binding(self) -> None:
        schema = getattr(self.tuning, "SCHEMA", None)
        if not isinstance(schema, TuningSchema):
            raise TypeError(f"{self.tuning.__name__} must export SCHEMA: TuningSchema")
        arch_tunings: Any = getattr(self.tuning, "ARCH_TUNINGS", None)
        if not isinstance(arch_tunings, Mapping) or not arch_tunings:
            raise ValueError(f"{self.tuning.__name__} must export non-empty ARCH_TUNINGS")
        for arch_name, table in arch_tunings.items():
            if not hasattr(table, self.patch_field):
                raise ValueError(
                    f"stage {self.stage_id!r}: "
                    f"{self.tuning.__name__}.ARCH_TUNINGS[{arch_name!r}] "
                    f"has no attribute {self.patch_field!r}"
                )
        if not callable(self.build_patch):
            raise ValueError(
                f"stage {self.stage_id!r}: build_patch must be callable, got {self.build_patch!r}"
            )
        if not callable(self.validate_candidate):
            raise ValueError(
                f"stage {self.stage_id!r}: validate_candidate must be callable, "
                f"got {self.validate_candidate!r}"
            )

    def __post_init__(self) -> None:
        self._validate_tuning_binding()
        if not callable(self.candidates):
            raise ValueError(
                f"stage {self.stage_id!r}: candidates must be callable, got {self.candidates!r}"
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
    def dest_label(self) -> str:
        return f" -> {self.patch_field}"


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
    flags = [1 if active(r.winner) else 0 for r in ordered]
    # Collapse isolated 1-point interior jitter flips (1->0->1 or 0->1->0).
    for idx in range(1, len(flags) - 1):
        if flags[idx - 1] == flags[idx + 1] and flags[idx] != flags[idx - 1]:
            flags[idx] = flags[idx - 1]
    # Keep the longest active prefix from index 0 (monotonic 1..1, 0..0).
    cutoff = disabled
    for pt, flag in zip(points, flags, strict=True):
        if flag != 1:
            break
        cutoff = pt
    return cutoff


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


def apply_stage_patch[ArchT](base_table: ArchT, field_name: str, patch: object) -> ArchT:
    """Return a copy of ``base_table`` with closed L0 ``patch`` applied to ``field_name``."""
    if not hasattr(base_table, field_name):
        raise ValueError(f"{type(base_table).__name__} has no attribute {field_name!r}")
    if not isinstance(patch, CLOSED_TUNING_TYPES):
        raise TypeError(
            f"{type(base_table).__name__}.{field_name} patch must be a closed L0 tuning type, "
            f"got {type(patch).__name__}"
        )
    return replace(base_table, **{field_name: patch})  # type: ignore[type-var]


def validate_stage_patch(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    patch: object,
) -> str:
    """Validate ``patch`` against ``defn.tuning.validate_tuning`` and return the resolved arch."""
    mod: Any = defn.tuning
    arch_name = resolve_tuning_arch(defn.tuning, target)
    candidate = apply_stage_patch(mod.ARCH_TUNINGS[arch_name], defn.patch_field, patch)
    mod.validate_tuning(candidate, arch=arch_name)
    return arch_name


def write_stage_patch(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    patch: object,
    *,
    provenance: Mapping[str, Any] | None = None,
    dest_override: Path | None = None,
) -> tuple[Path, bool]:
    """Validate ``patch`` and update ``tuning.json`` in place."""
    arch_name = resolve_tuning_arch(defn.tuning, target)
    mod: Any = defn.tuning
    dest: Path = mod.TUNING_DATA_PATH if dest_override is None else dest_override
    schema = getattr(mod, "SCHEMA", None)
    if not isinstance(schema, TuningSchema):
        raise TypeError(f"{mod.__name__} must export SCHEMA: TuningSchema")
    original_text = dest.read_text(encoding="utf-8")
    raw_before: dict[str, dict[str, Any]] = json.loads(original_text)
    before = schema.deserialize_arch(raw_before, arch_name, source_name=dest.name)
    expected = apply_stage_patch(before, defn.patch_field, patch)
    mod.validate_tuning(expected, arch=arch_name)
    # Prepare and fully validate the serialized round-trip in memory before mutating disk.
    target_file, changed, updated_text, patched_raw = prepare_tuning_patch(
        dest,
        arch_name,
        defn.patch_field,
        patch,
        provenance=provenance,
        stage_names=tuple(schema.stages),
        raw_tables=raw_before,
        original_text=original_text,
    )
    reloaded = schema.deserialize_arch(patched_raw, arch_name, source_name=dest.name)
    schema.validate_raw_provenance(patched_raw[arch_name], arch=arch_name)
    mod.validate_tuning(reloaded, arch=arch_name)
    if reloaded != expected:
        raise RuntimeError(
            f"Persisted tuning mismatch for {defn.stage_id} ({arch_name}) in {dest}: "
            "reloaded table does not equal expected patched table"
        )
    if changed:
        target_file.write_text(updated_text, encoding="utf-8")
    return dest, changed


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
) -> CandidateValidator[ShapeT, CfgT]:
    """Return a memoized single-candidate legality validator for ``defn``."""
    raw_validator = defn.validate_candidate
    seen_cand: dict[tuple[AcceleratorTarget, ShapeT, CfgT], str | None] = {}

    def _cached_validate(tgt: AcceleratorTarget, shape: ShapeT, cfg: CfgT) -> None:
        _memoize_validation(lambda: raw_validator(tgt, shape, cfg), seen_cand, (tgt, shape, cfg))

    return _cached_validate


def expand_candidates[ShapeT, CfgT](
    defn: StageDefinition[ShapeT, CfgT],
    target: AcceleratorTarget,
    shape: ShapeT,
    *,
    validator: CandidateValidator[ShapeT, CfgT] | None = None,
) -> tuple[list[CfgT], int]:
    """Return deduplicated, legality-filtered candidates and raw count for ``(target, shape)``."""
    raw = defn.candidates(target, shape)
    check = make_candidate_validator(defn) if validator is None else validator
    seen: set[CfgT] = set()
    kept: list[CfgT] = []
    for cand in raw:
        try:
            check(target, shape, cand)
        except ValueError:
            continue
        if cand not in seen:
            seen.add(cand)
            kept.append(cand)
    return kept, len(raw)


def _validate_shape_space(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    base_table: object,
    shape: object,
    arch_name: str,
    validator: CandidateValidator[Any, Any],
) -> list[Any]:
    cands, raw_count = expand_candidates(defn, target, shape, validator=validator)
    if not cands:
        raise ValueError(
            f"{defn.stage_id} ({arch_name}) shape={shape}: search space empty (raw={raw_count})"
        )
    if defn.prod_cfg is not None:
        prod = defn.prod_cfg(base_table, shape)
        if not isinstance(prod, ParityBaseline):
            validator(target, shape, prod)
            if prod not in cands:
                raise ValueError(
                    f"{defn.stage_id} ({arch_name}) shape={shape}: production config {prod!r} "
                    "is outside the declared search space"
                )
    return cands


def _validate_adaptive_threshold_space(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    base_table: object,
    arch_name: str,
    validator: CandidateValidator[Any, Any],
) -> None:
    ts = defn.threshold_search
    assert ts is not None
    prod_thr = getattr(base_table, defn.patch_field)
    validate_stage_patch(defn, target, prod_thr)

    probe_points: set[int] = {ts.min_probe, ts.upper_probe}
    if prod_thr.limit is not None and ts.min_probe <= prod_thr.limit <= ts.upper_probe:
        probe_points.add(prod_thr.limit)
    ordered_points = sorted(probe_points)
    cands_by_pt: dict[int, list[Any]] = {}
    for pt in ordered_points:
        cands_by_pt[pt] = _validate_shape_space(defn, target, base_table, pt, arch_name, validator)

    def _check_patch(pairs: Sequence[tuple[int, bool]]) -> None:
        rep = StageReport(
            defn.stage_id,
            tuple(ShapeResult(pt, flag, 1.0, 0, flag, 1.0, 2) for pt, flag in pairs),
            0.0,
            0.0,
            0.0,
        )
        validate_stage_patch(defn, target, defn.build_patch(rep))

    _check_patch(((ts.min_probe, False),))
    if True in cands_by_pt[ts.min_probe]:
        if ts.min_probe < ts.upper_probe:
            _check_patch(((ts.min_probe, True), (ts.upper_probe, False)))
        if True in cands_by_pt[ts.upper_probe]:
            _check_patch(((ts.min_probe, True), (ts.upper_probe, True)))

    # Synthesize prod_cfg outcomes over reachable probe points and verify build_patch round-trip.
    if defn.prod_cfg is not None:
        prod_results = tuple(
            ShapeResult(pt, flag, 1.0, 0, flag, 1.0, 2)
            for pt in ordered_points
            for flag in (defn.prod_cfg(base_table, pt),)
        )
        prod_patch = defn.build_patch(StageReport(defn.stage_id, prod_results, 0.0, 0.0, 0.0))
        validate_stage_patch(defn, target, prod_patch)
        if prod_patch != prod_thr:
            raise ValueError(
                f"{defn.stage_id} ({arch_name}): shipped {prod_thr!r} is unreachable or "
                f"failed build_patch round-trip (rebuilt {prod_patch!r}; "
                f"probe={ts.min_probe}..{ts.upper_probe}, max_limit={ts.max_limit!r})"
            )


def validate_stage_space(defn: StageDefinition[Any, Any]) -> None:
    """Exhaustively validate ``defn``'s pure-CPU search space across every supported GPU arch."""
    mod: Any = defn.tuning
    backend = defn.backends[0]
    for arch_name, base_table in mod.ARCH_TUNINGS.items():
        target = AcceleratorTarget(backend=backend, architecture=arch_name)
        validator = make_candidate_validator(defn)
        if defn.threshold_search is not None:
            _validate_adaptive_threshold_space(defn, target, base_table, arch_name, validator)
            continue
        shapes = defn.resolve_shapes(target)
        if not shapes:
            raise ValueError(f"{defn.stage_id} ({arch_name}): shapes resolved empty")
        sample_results: list[ShapeResult[Any, Any]] = []
        for shape in shapes:
            cands = _validate_shape_space(defn, target, base_table, shape, arch_name, validator)
            sample_results.append(ShapeResult(shape, cands[0], 1.0, 0, None, None, len(cands)))
        fake_report = StageReport(defn.stage_id, tuple(sample_results), 0.0, 0.0, 0.0)
        validate_stage_patch(defn, target, defn.build_patch(fake_report))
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
            prod_patch = defn.build_patch(StageReport(defn.stage_id, prod_results, 0.0, 0.0, 0.0))
            validate_stage_patch(defn, target, prod_patch)
            rebuilt = apply_stage_patch(base_table, defn.patch_field, prod_patch)
            for res in prod_results:
                matched = defn.prod_cfg(rebuilt, res.shape)
                if matched != res.winner:
                    raise ValueError(
                        f"{defn.stage_id} ({arch_name}) shape={res.shape!r}: build_patch "
                        f"round-trip mismatch (matched {matched!r}, expected {res.winner!r})"
                    )


def describe_stage_space(defn: StageDefinition[Any, Any], target: AcceleratorTarget) -> str:
    """Evaluate ``defn``'s V2 search space on CPU for ``target`` and format a readable spec."""
    validator = make_candidate_validator(defn)
    lines = [f"=== {defn.stage_id} ({target.backend}:{target.architecture}){defn.dest_label} ==="]
    for spec_line in defn.describe_space:
        lines.append(f"  {spec_line}")
    if defn.threshold_search is not None:
        ts = defn.threshold_search
        mod: Any = defn.tuning
        arch_tuning = mod.resolve_arch_tuning(target)
        prod_thr = getattr(arch_tuning, defn.patch_field)
        min_cands, _ = expand_candidates(defn, target, ts.min_probe, validator=validator)
        max_cands, _ = expand_candidates(defn, target, ts.upper_probe, validator=validator)
        max_lbl = "unbounded" if ts.max_limit is None else str(ts.max_limit)
        lines.append(
            f"  Adaptive search: min_probe={ts.min_probe}, upper_probe={ts.upper_probe}, "
            f"bisect_steps={ts.bisect_steps}, max_limit={max_lbl}"
        )
        lines.append(
            f"  Endpoint candidates: @{ts.min_probe}={min_cands}, @{ts.upper_probe}={max_cands}"
        )
        try:
            validate_stage_patch(defn, target, prod_thr)
            lines.append(f"  Production coverage: 1/1 threshold valid ({prod_thr!r})")
        except ValueError:
            lines.append(f"  Production coverage: 0/1 threshold valid ({prod_thr!r})")
            lines.append(f"    outside: threshold={prod_thr!r}")
        return "\n".join(lines)
    shapes = defn.resolve_shapes(target)
    prod_by_shape: dict[Any, Any] | None = None
    if defn.prod_cfg is not None:
        mod = defn.tuning
        arch_tuning = mod.resolve_arch_tuning(target)
        prod_by_shape = {
            s: prod
            for s in shapes
            if not isinstance((prod := defn.prod_cfg(arch_tuning, s)), ParityBaseline)
        }
    lines.append(f"  Shapes ({len(shapes)}): {shapes}")
    total_raw = total_kept = 0
    covered = 0
    outside: list[str] = []
    for shape in shapes:
        cands, raw_count = expand_candidates(defn, target, shape, validator=validator)
        total_raw += raw_count
        total_kept += len(cands)
        if prod_by_shape is not None and shape in prod_by_shape:
            prod = prod_by_shape[shape]
            if prod in cands:
                covered += 1
            else:
                outside.append(f"outside: shape={shape} prod={prod!r}")
    lines.append(f"  Candidates: {total_kept} legal across {len(shapes)} shapes (raw={total_raw})")
    if prod_by_shape is not None:
        lines.append(f"  Production coverage: {covered}/{len(prod_by_shape)} shapes in space")
        for msg in outside:
            lines.append(f"    {msg}")
    return "\n".join(lines)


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
    registered = {(s.tuning.__name__, s.patch_field) for s in discover_plugins()}
    return [
        (label, f.name, "writable" if (mod_name, f.name) in registered else "manual-only")
        for label, mod_name, sample in _iter_vendor_tuning_modules()
        for f in fields(sample)
    ]


def _torch_backend_family(local_tag: str) -> str:
    if local_tag.startswith("rocm"):
        return "rocm"
    if local_tag.startswith("cu"):
        return "cu"
    return local_tag


def _torch_version_stale(saved: object, current: str) -> bool:
    """Compare PyTorch versions across same-backend updates without false cross-host staleness."""
    if not isinstance(saved, str) or not saved:
        return True
    saved_base, _, saved_tag = saved.partition("+")
    cur_base, _, cur_tag = current.partition("+")
    if saved_base != cur_base:
        return True
    if _torch_backend_family(saved_tag) == _torch_backend_family(cur_tag):
        return saved_tag != cur_tag
    return False


def _read_raw_tables(source: Path, cache: dict[Path, dict[str, Any]]) -> dict[str, Any]:
    if source not in cache:
        if source.is_file():
            loaded = json.loads(source.read_text(encoding="utf-8"))
            cache[source] = loaded if isinstance(loaded, dict) else {}
        else:
            cache[source] = {}
    return cache[source]


def _eval_arch_stage_status(
    raw_tables: Mapping[str, Any],
    arch: str,
    patch_field: str,
    *,
    cur_hash: str | None,
    cur_torch: str,
    cur_triton: str,
    visited: set[str],
) -> tuple[str, str]:
    raw_entry = raw_tables.get(arch)
    raw: dict[str, Any] = raw_entry if isinstance(raw_entry, dict) else {}
    raw_prov = raw.get("provenance")
    prov: dict[str, Any] = raw_prov if isinstance(raw_prov, dict) else {}
    stage_prov = prov.get(patch_field)

    if (
        patch_field in raw
        and isinstance(stage_prov, dict)
        and stage_prov.get("source") == "autotuned"
    ):
        reasons: list[str] = []
        saved_hash = stage_prov.get("src_hash")
        if not saved_hash:
            reasons.append("no src_hash")
        elif cur_hash is not None and saved_hash != cur_hash:
            reasons.append(f"src_hash {saved_hash}->{cur_hash}")
        if stage_prov.get("triton") != cur_triton:
            reasons.append(f"triton {stage_prov.get('triton')}->{cur_triton}")
        if _torch_version_stale(stage_prov.get("torch"), cur_torch):
            reasons.append(f"torch {stage_prov.get('torch')}->{cur_torch}")
        if reasons:
            return "STALE", ", ".join(reasons)
        return "FRESH", f"git={stage_prov.get('git', '?')}"

    parent = raw.get("inherits")
    if isinstance(parent, str) and patch_field not in raw and parent not in visited:
        visited.add(arch)
        p_status, p_detail = _eval_arch_stage_status(
            raw_tables,
            parent,
            patch_field,
            cur_hash=cur_hash,
            cur_torch=cur_torch,
            cur_triton=cur_triton,
            visited=visited,
        )
        if p_status == "STALE":
            detail = (
                p_detail
                if p_detail.startswith("inherited from ")
                else f"inherited from {parent}: {p_detail}"
            )
            return "STALE", detail
        suffix = " (manual)" if p_status == "MANUAL" or p_detail.endswith(" (manual)") else ""
        return "INHERITED", f"from {parent}{suffix}"

    return "MANUAL", str(prov.get("source", "manual"))


def stage_provenance_status(
    arch: str,
    *,
    selectors: Sequence[str] = (),
    torch_version: str | None = None,
    triton_version: str | None = None,
) -> list[dict[str, Any]]:
    """Inspect provenance freshness for every registered stage supporting ``arch``."""
    all_stages = discover_plugins()
    matched = match_stage_selectors(all_stages, selectors) if selectors else list(all_stages)
    cur_torch = torch.__version__ if torch_version is None else torch_version
    cur_triton = triton.__version__ if triton_version is None else triton_version
    raw_cache: dict[Path, dict[str, Any]] = {}
    hash_cache: dict[ModuleType, str | None] = {}
    out: list[dict[str, Any]] = []
    for defn in matched:
        mod: Any = defn.tuning
        arch_tunings: Any = getattr(mod, "ARCH_TUNINGS", None)
        if not isinstance(arch_tunings, Mapping) or arch not in arch_tunings:
            continue
        raw_tables = _read_raw_tables(mod.TUNING_DATA_PATH, raw_cache)
        if defn.tuning not in hash_cache:
            hash_cache[defn.tuning] = compute_source_hash(defn.tuning)
        cur_hash = hash_cache[defn.tuning]
        status, detail = _eval_arch_stage_status(
            raw_tables,
            arch,
            defn.patch_field,
            cur_hash=cur_hash,
            cur_torch=cur_torch,
            cur_triton=cur_triton,
            visited=set(),
        )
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
    """Validate and register a V2 ``StageDefinition`` (rejecting duplicate entries)."""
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
    "AdaptiveThresholdSearch",
    "CandidateRunner",
    "CandidateValidator",
    "ParityBaseline",
    "PatchBuilder",
    "StageDefinition",
    "StageHarness",
    "apply_stage_patch",
    "compress_crossover_threshold",
    "describe_stage_space",
    "discover_plugins",
    "expand_candidates",
    "make_candidate_validator",
    "match_stage_selectors",
    "register_stage",
    "resolve_prod_tuning",
    "resolve_tuning_arch",
    "select_stages",
    "stage_coverage_summary",
    "stage_provenance_status",
    "validate_stage_patch",
    "validate_stage_space",
    "write_stage_patch",
]
