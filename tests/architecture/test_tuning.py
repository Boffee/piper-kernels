"""Live tuning.json table invariants and contract-owned stage vocabulary checks."""

from __future__ import annotations

import ast
import dataclasses
import importlib
import sys
import typing
from pathlib import Path

import pytest

from .test_archetypes import four_role_vendor_tuning_modules

# Vendor tuning modules intentionally supporting a strict subset of canonical GPUs.
_EXPECTED_SUBSET_ARCHS: dict[str, frozenset[str]] = {}


def _stage_vocabulary_violations(
    shared_stages: object,
    vendor_declared: typing.Mapping[str, object],
    vendor_fields: typing.Mapping[str, set[str]],
) -> list[str]:
    def _valid(name: object) -> bool:
        return (
            isinstance(name, str)
            and name.isidentifier()
            and name == name.lower()
            and not name.startswith("_")
        )

    if (
        not isinstance(shared_stages, frozenset)
        or not shared_stages
        or not all(_valid(s) for s in shared_stages)
    ):
        return [
            "contracts.SHARED_STAGES must be non-empty frozenset of lowercase identifiers, "
            f"got {shared_stages!r}"
        ]

    issues: list[str] = []
    parsed: dict[str, frozenset[str]] = {}
    for vendor in sorted(vendor_declared):
        declared = vendor_declared[vendor]
        if not isinstance(declared, frozenset) or not all(_valid(s) for s in declared):
            issues.append(
                f"{vendor}: VENDOR_STAGES must be frozenset of lowercase identifiers, "
                f"got {declared!r}"
            )
            continue
        parsed[vendor] = declared
        fields = vendor_fields[vendor]
        if both := shared_stages & declared:
            issues.append(
                f"{vendor}: stages in both SHARED_STAGES and VENDOR_STAGES: {sorted(both)}"
            )
        if undeclared := fields - (shared_stages | declared):
            issues.append(f"{vendor}: undeclared ArchTuning fields {sorted(undeclared)}")
        if stale := declared - fields:
            issues.append(f"{vendor}: stale VENDOR_STAGES not on ArchTuning: {sorted(stale)}")
        if missing := shared_stages - fields:
            issues.append(f"{vendor}: missing SHARED_STAGES on ArchTuning: {sorted(missing)}")

    vendors = sorted(parsed)
    for idx, v1 in enumerate(vendors):
        for v2 in vendors[idx + 1 :]:
            if overlap := parsed[v1] & parsed[v2]:
                issues.append(
                    f"{v1} and {v2} share VENDOR_STAGES {sorted(overlap)}; promote to SHARED_STAGES"
                )
    return issues


def test_all_tuning_tables_satisfy_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate every JSON-backed GPU tuning table, provenance, and resolve_arch_tuning."""
    tuning_io = importlib.import_module("piper_kernels._tuning_io")
    targets_mod = importlib.import_module("piper_kernels._triton.targets")
    target_cls = targets_mod.AcceleratorTarget
    supported_nv = frozenset(targets_mod.SUPPORTED_NVIDIA_ARCHITECTURES)
    supported_amd = frozenset(targets_mod.SUPPORTED_AMD_ARCHITECTURES)
    unlisted = (
        target_cls("cpu", "cpu"),
        *(target_cls("cuda", a) for a in ("sm75", "sm87", "sm90", "sm100", "sm122")),
        *(target_cls("hip", a) for a in ("gfx942", "gfx1100", "gfx1250")),
    )
    for vendors in four_role_vendor_tuning_modules().values():
        for mod_name in sorted(vendors.values()):
            mod = importlib.import_module(mod_name)
            data_path = getattr(mod, "TUNING_DATA_PATH", None)
            arch_tunings = getattr(mod, "ARCH_TUNINGS", None)
            validator = getattr(mod, "validate_tuning", None)
            resolve_arch = getattr(mod, "resolve_arch_tuning", None)
            assert isinstance(data_path, Path), f"{mod_name}: bad TUNING_DATA_PATH"
            assert data_path.exists(), f"{mod_name}: missing {data_path}"
            assert isinstance(arch_tunings, typing.Mapping), f"{mod_name}: bad ARCH_TUNINGS"
            assert arch_tunings, f"{mod_name}: empty ARCH_TUNINGS"
            assert callable(validator), f"{mod_name}: missing validate_tuning"
            assert callable(resolve_arch), f"{mod_name}: missing resolve_arch_tuning"
            assert not hasattr(mod, "supports_target"), f"{mod_name}: redundant supports_target"

            is_nv = "._nvidia." in mod_name
            backend = "cuda" if is_nv else "hip"
            allowed_archs = supported_nv if is_nv else supported_amd
            expected_archs = _EXPECTED_SUBSET_ARCHS.get(mod_name, allowed_archs)
            assert set(arch_tunings) == expected_archs, (
                f"{mod_name}: arch keys {sorted(arch_tunings)} != expected {sorted(expected_archs)}"
            )
            omitted = tuple(
                target_cls(backend, arch) for arch in sorted(allowed_archs - expected_archs)
            )
            other_vendor = target_cls("hip", "gfx1201") if is_nv else target_cls("cuda", "sm120")
            for unsupported in (*unlisted, other_vendor, *omitted):
                assert resolve_arch(unsupported) is None, (
                    f"{mod_name}: expected None for {unsupported}"
                )
            if is_nv:
                for arch_name, table in arch_tunings.items():
                    assert resolve_arch(target_cls(backend, arch_name)) is table
            else:
                for platform in ("linux", "win32"):
                    with monkeypatch.context() as mp:
                        mp.setattr(sys, "platform", platform)
                        for arch_name, table in arch_tunings.items():
                            assert resolve_arch(target_cls(backend, arch_name)) is table
                with monkeypatch.context() as mp:
                    mp.setattr(sys, "platform", "darwin")
                    for arch_name in arch_tunings:
                        assert resolve_arch(target_cls(backend, arch_name)) is None
            raw_tables = tuning_io.read_raw_tuning_tables(data_path)
            assert set(arch_tunings) == set(raw_tables)
            for arch_name, raw_entry in raw_tables.items():
                prov = raw_entry.get("provenance")
                assert isinstance(prov, dict), f"{data_path}:{arch_name} missing provenance dict"
                assert prov, f"{data_path}:{arch_name} empty provenance"
            for arch_name, table in arch_tunings.items():
                validator(table, arch=arch_name)


def test_four_role_stage_vocabulary() -> None:
    """Verify every 4-role feature owns SHARED_STAGES in contracts.py + disjoint VENDOR_STAGES."""
    offenders: dict[str, list[str]] = {}
    for feature_rel, vendor_mods in sorted(four_role_vendor_tuning_modules().items()):
        contracts_mod = importlib.import_module(
            "piper_kernels." + ".".join((*feature_rel.parts, "contracts"))
        )
        vendor_declared: dict[str, object] = {}
        vendor_fields: dict[str, set[str]] = {}
        for vendor, mod_name in sorted(vendor_mods.items()):
            mod = importlib.import_module(mod_name)
            vendor_declared[vendor] = getattr(mod, "VENDOR_STAGES", None)
            sample = next(iter(mod.ARCH_TUNINGS.values()))
            vendor_fields[vendor] = {f.name for f in dataclasses.fields(type(sample))}
        if issues := _stage_vocabulary_violations(
            getattr(contracts_mod, "SHARED_STAGES", None), vendor_declared, vendor_fields
        ):
            offenders[feature_rel.as_posix()] = issues
    assert not offenders, f"Stage vocabulary violations: {offenders}"


def test_stage_vocabulary_detector_catches_overlap() -> None:
    """Verify stage vocabulary detector flags overlapping VENDOR_STAGES."""
    assert _stage_vocabulary_violations(
        frozenset({"gemm"}),
        {"_amd": frozenset({"gemv"}), "_nvidia": frozenset({"gemv"})},
        {"_amd": {"gemv", "gemm"}, "_nvidia": {"gemv", "gemm"}},
    )


def test_tuning_pdl_capability_and_no_hardcoded_arch_sets() -> None:
    """Verify PDL checks use AcceleratorTarget capabilities with no hardcoded arch sets."""
    targets_mod = importlib.import_module("piper_kernels._triton.targets")
    target_cls = targets_mod.AcceleratorTarget
    supported_nv = tuple(targets_mod.SUPPORTED_NVIDIA_ARCHITECTURES)
    all_archs = frozenset(supported_nv) | frozenset(targets_mod.SUPPORTED_AMD_ARCHITECTURES)
    pdl_checked = 0
    hardcoded_sets: list[str] = []

    for vendors in four_role_vendor_tuning_modules().values():
        for mod_name in sorted(vendors.values()):
            mod = importlib.import_module(mod_name)
            sample = next(iter(mod.ARCH_TUNINGS.values()))
            field_names = {f.name for f in dataclasses.fields(type(sample))}
            if "use_pdl" in field_names:
                pdl_checked += 1
                for arch in supported_nv:
                    if not target_cls("cuda", arch).supports_pdl:
                        patched = dataclasses.replace(mod.ARCH_TUNINGS[arch], use_pdl=True)
                        with pytest.raises(ValueError, match="use_pdl"):
                            mod.validate_tuning(patched, arch=arch)

            mod_file = getattr(mod, "__file__", None)
            assert isinstance(mod_file, str)
            tree = ast.parse(Path(mod_file).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, (ast.Set, ast.Tuple, ast.List)):
                    elts = [
                        e.value
                        for e in node.elts
                        if isinstance(e, ast.Constant) and isinstance(e.value, str)
                    ]
                    if (
                        len(elts) >= 2
                        and len(elts) == len(node.elts)
                        and all(e in all_archs for e in elts)
                    ):
                        hardcoded_sets.append(f"{mod_name}:{node.lineno}: {elts!r}")

    assert pdl_checked >= 7
    assert not hardcoded_sets, (
        "Use AcceleratorTarget capability predicates / SUPPORTED_*_ARCHITECTURES instead of "
        f"hardcoded architecture sets: {hardcoded_sets}"
    )
