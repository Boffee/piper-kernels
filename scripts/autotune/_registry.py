"""Pure-CPU V2 stage definitions, tuning-table validation, coverage, and plugin registry."""

from __future__ import annotations

import importlib
import json
import pkgutil
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import triton

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import CLOSED_TUNING_TYPES, TuningSchema

from ._io import (
    ShapeResult,
    StageReport,
    WaveTileCalibration,
    compute_source_hash,
    prepare_tuning_patch,
)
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
    """Pure-CPU V2 autotune stage contract paired with a lazy GPU ``prepare`` harness."""

    stage_id: str
    backends: tuple[str, ...]
    description: str
    shapes: Sequence[ShapeT] | Callable[[AcceleratorTarget], Sequence[ShapeT]]
    space: tuple[SpaceEntry[Any], ...]
    prepare: Callable[[torch.device, AcceleratorTarget], StageHarness[ShapeT, CfgT]]
    prod_cfg: Callable[[Any, ShapeT], CfgT | ParityBaseline[CfgT]] | None = None
    spill_key: Callable[[ShapeT, CfgT], Hashable] | None = None
    tuning: ModuleType | None = None
    patch_field: str | None = None
    build_patch: PatchBuilder | None = None
    validate_candidate: Callable[[AcceleratorTarget, ShapeT, CfgT], None] | None = None
    coarse_anchor_only: bool = True
    use_cuda_graph: bool = False
    cold_l2: bool = True
    max_spill_bytes: int = 0

    def _validate_field_bindings(self) -> None:
        if self.patch_field is not None and self.tuning is None:
            raise ValueError(f"stage {self.stage_id!r}: 'patch_field' requires 'tuning' to be set")

    def _validate_writable_tuning(self) -> None:
        assert self.tuning is not None
        assert self.patch_field is not None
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
        if self.build_patch is None:
            raise ValueError(
                f"stage {self.stage_id!r}: writable stage requires explicit build_patch"
            )
        if self.validate_candidate is None:
            raise ValueError(f"stage {self.stage_id!r}: writable stage requires validate_candidate")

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
    def is_writable(self) -> bool:
        return self.tuning is not None and self.patch_field is not None

    @property
    def dest_label(self) -> str:
        return f" -> {self.patch_field}" if self.patch_field is not None else " (report)"

    @property
    def has_refine(self) -> bool:
        return any(isinstance(entry, CandidateFamily) and entry.has_refine for entry in self.space)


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


def build_stage_patch(
    defn: StageDefinition[Any, Any],
    report: StageReport[Any, Any],
) -> object:
    """Convert ``report`` into the structured V2 patch payload for ``defn``."""
    if defn.build_patch is not None:
        return defn.build_patch(report)
    raise ValueError(f"Stage {defn.stage_id!r} has no build_patch")


def validate_stage_patch(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    patch: object,
) -> str:
    """Validate ``patch`` against ``defn.tuning.validate_tuning`` and return the resolved arch."""
    if defn.tuning is None or defn.patch_field is None:
        raise ValueError(f"Stage {defn.stage_id!r} is report-only (no tuning module bound)")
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
    """Validate ``patch`` and update ``tuning.json`` (or ``tuning/<arch>.json``) in place."""
    if defn.tuning is None or defn.patch_field is None:
        raise ValueError(f"Stage {defn.stage_id!r} is report-only (no tuning module bound)")
    arch_name = resolve_tuning_arch(defn.tuning, target)
    mod: Any = defn.tuning
    dest: Path = mod.TUNING_DATA_PATH if dest_override is None else dest_override
    schema = getattr(mod, "SCHEMA", None)
    if not isinstance(schema, TuningSchema):
        raise TypeError(f"{mod.__name__} must export SCHEMA: TuningSchema")
    before = schema.load(dest)[arch_name]
    expected = apply_stage_patch(before, defn.patch_field, patch)
    mod.validate_tuning(expected, arch=arch_name)
    # Prepare and fully validate the serialized round-trip in memory before mutating disk.
    target_file, changed, updated_text, patched_raw = prepare_tuning_patch(
        dest,
        arch_name,
        defn.patch_field,
        patch,
        provenance=provenance,
        provenance_key=defn.patch_field,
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
    return None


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
        validator = make_candidate_validator(defn)
        sample_results: list[ShapeResult[Any, Any]] = []
        for shape in shapes:
            core, total_count = _validate_shape_space(
                defn, target, base_table, shape, arch_name, validator
            )
            sample_results.append(ShapeResult(shape, core[0], 1.0, 0, None, None, total_count))
        if defn.is_writable:
            assert defn.patch_field is not None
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
                rebuilt = apply_stage_patch(base_table, defn.patch_field, prod_patch)
                for res in prod_results:
                    matched = defn.prod_cfg(rebuilt, res.shape)
                    if matched != res.winner:
                        raise ValueError(
                            f"{defn.stage_id} ({arch_name}) shape={res.shape!r}: build_patch "
                            f"round-trip mismatch (matched {matched!r}, expected {res.winner!r})"
                        )


def describe_stage_space(defn: StageDefinition[Any, Any], target: AcceleratorTarget) -> str:
    """Evaluate ``defn.space`` on CPU for ``target`` and format a readable spec sheet."""
    shapes = defn.resolve_shapes(target)
    validator = make_candidate_validator(defn)
    prod_by_shape: dict[Any, Any] | None = None
    if defn.prod_cfg is not None and defn.tuning is not None:
        mod: Any = defn.tuning
        arch_tuning = mod.resolve_arch_tuning(target)
        prod_by_shape = {
            s: prod
            for s in shapes
            if not isinstance((prod := defn.prod_cfg(arch_tuning, s)), ParityBaseline)
        }
    dest_label = f" -> {defn.patch_field}" if defn.patch_field is not None else " (report-only)"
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
            key = (s.tuning.__name__, s.patch_field or s.stage_name)
            status = "writable" if s.is_writable else "report-only"
            if registered.get(key) != "writable":
                registered[key] = status

    return [
        (label, f.name, registered.get((mod_name, f.name), "manual-only"))
        for label, mod_name, sample in _iter_vendor_tuning_modules()
        for f in fields(sample)
    ]


def _collect_patch_stage_leaves(defn: StageDefinition[Any, Any]) -> set[str]:
    """Return the set of leaf field names owned by a writable V2 ``patch_field`` stage."""
    assert defn.tuning is not None
    assert defn.patch_field is not None
    arch_tunings: Any = getattr(defn.tuning, "ARCH_TUNINGS", None)
    if not isinstance(arch_tunings, Mapping) or not arch_tunings:
        return set()
    section_val = getattr(next(iter(arch_tunings.values())), defn.patch_field)
    if isinstance(section_val, CLOSED_TUNING_TYPES) and is_dataclass(section_val):
        return {f.name for f in fields(section_val)}
    return set()


def leaf_coverage_summary() -> list[tuple[str, str, str, str]]:
    """Return ``(module_label, section_name, field_name, status)`` across all tuning dataclasses.

    Classifies every leaf inside V2 closed-vocabulary tuning sections across all vendor
    ``tuning.py`` modules as ``"writable"`` or ``"untuned"``.
    """
    tuned_leaves: dict[tuple[str, str], set[str]] = {}
    for s in discover_plugins():
        if s.tuning is None or not s.is_writable or s.patch_field is None:
            continue
        bucket = tuned_leaves.setdefault((s.tuning.__name__, s.patch_field), set())
        bucket.update(_collect_patch_stage_leaves(s))

    rows: list[tuple[str, str, str, str]] = []
    for label, mod_name, sample in _iter_vendor_tuning_modules():
        for f in fields(sample):
            val = getattr(sample, f.name)
            if not is_dataclass(val):
                continue
            tuned = tuned_leaves.get((mod_name, f.name), set())
            for sf in fields(val):
                rows.append((label, f.name, sf.name, "writable" if sf.name in tuned else "untuned"))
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
        stage_prov = prov.get(defn.patch_field or defn.stage_name)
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
        elif raw.get("inherits") and defn.patch_field not in raw:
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
    "CandidateRunner",
    "ParityBaseline",
    "PatchBuilder",
    "StageDefinition",
    "StageHarness",
    "apply_stage_patch",
    "build_stage_patch",
    "compress_crossover_threshold",
    "describe_stage_space",
    "discover_plugins",
    "leaf_coverage_summary",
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
