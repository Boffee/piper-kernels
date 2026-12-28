"""Live tuning.json invariants, stage vocabulary, and two-sided V2 closed-tuning CI wall."""

from __future__ import annotations

import ast
import dataclasses
import importlib
import re
import sys
import typing
from pathlib import Path

import pytest

from ._helpers import SRC_ROOT, assert_exact_allowlist
from .test_archetypes import four_role_vendor_tuning_modules

# Explicit CI allowlist of permitted DispatchThreshold stages with 1-line asymptotic rationale.
_ALLOWED_DISPATCH_THRESHOLDS: dict[tuple[str, str], str] = {
    (
        "attention/_qkv_prepare",
        "pdl_max_tokens",
    ): "Blackwell PDL producer-tail overlap threshold (0 disables PDL on non-PDL GPUs)",
    (
        "attention/_trellis_kv",
        "fused_tail_max_cap",
    ): "Fused 1-D SIMT live-tail inside Split-KV reduce vs separate 2-D FlashAttention crossover",
    (
        "attention/_trellis_kv",
        "last_cta_quant_max_tokens",
    ): "Serial last-CTA ConvRot INT8 head quant inside reduce vs parallel quant crossover (AMD)",
    (
        "ops/_hyper_connections",
        "tc_max_rows",
    ): "Fused 2-kernel TC/WMMA hc_prepare vs BLAS GEMM + hc_gate_mix prefill row crossover",
    (
        "ops/_hyper_connections",
        "int8_tc_max_rows",
    ): "Fused 4-kernel INT8 TC/WMMA hc_prepare vs ConvRot INT8 F.linear + hc_gate_mix crossover",
    (
        "ops/_linear/convrot/int8",
        "dp4a_gemv_max_rows",
    ): "Zero-SMEM Gluon dp4a SIMT decode GEMV vs Tensor Core Triton GEMM row crossover",
    (
        "ops/_linear/convrot/trellis",
        "gemv_max_rows",
    ): "SIMT dp4a/dot4 Trellis decode GEMV vs MMA/WMMA Trellis GEMM row crossover",
    (
        "ops/_linear/convrot/trellis",
        "gemm_max_rows",
    ): "Fused Trellis decode-GEMM vs chunked scratch-decode + ConvRotInt8 GEMM row crossover",
    (
        "ops/_moe",
        "int8_gemv_max_avg_m",
    ): "Zero-SMEM SIMT dp4a/dot4 ConvRot INT8 MoE GEMV vs TC/WMMA grouped GEMM density crossover",
    (
        "ops/_moe",
        "trellis_gemv_max_avg_m",
    ): "SIMT dp4a/dot4 Trellis MoE decode GEMV vs MMA/WMMA Trellis grouped GEMM density crossover",
    (
        "ops/_moe",
        "trellis_gemm_max_avg_m",
    ): "Fused Trellis MoE decode-GEMM vs chunked scratch-decode + INT8 grouped GEMM crossover",
    (
        "ops/_moe_router",
        "tc_max_rows",
    ): "Split-K TC projection vs cuBLAS/rocBLAS GEMM + Stage-2 topk crossover",
    (
        "ops/_moe_router",
        "simt_max_rows",
    ): "Split-K FP32 SIMT projection vs cuBLAS/rocBLAS GEMM + Stage-2 topk crossover",
    (
        "ops/_moe_router",
        "fused_simt_max_rows",
    ): "Single-launch O(M*E*H) fused SIMT vs 2-stage O(E*H) Split-K TC crossover",
    (
        "ops/_recurrent",
        "split_v_norm_max_seq_len",
    ): "Serial last-CTA split-V RMSNorm epilogue vs parallel rms_norm_triton launch crossover",
}

_KNOB_NAME_RE = re.compile(
    r"(?:^|_)(?:warps?|stages?|block_[mnks]|block_size|tile|maxnreg|waves_per_eu|"
    r"tokens_per_cta|group_size_m|split_k)(?:$|_)",
    re.IGNORECASE,
)
_LAUNCH_KNOB_NAMES: frozenset[str] = frozenset(
    {
        "block_k",
        "block_m",
        "block_n",
        "block_size",
        "group_size_m",
        "maxnreg",
        "num_stages",
        "num_warps",
        "tokens_per_cta",
        "waves_per_eu",
    }
)
_RUNTIME_DIM_NAMES: frozenset[str] = frozenset(
    {
        "avg_m",
        "batch",
        "cols",
        "input_rows",
        "k",
        "key_blocks",
        "m",
        "n",
        "num_tokens",
        "output_rows",
        "outputs",
        "query_blocks",
        "rows",
        "seq",
        "seq_len",
        "sequence_length",
        "token_count",
        "tokens",
        "total_tokens",
    }
)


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


def _is_int_literal(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
    ):
        return -node.operand.value
    return None


def _is_knob_scalar(node: ast.AST) -> bool:
    if _is_int_literal(node) is not None:
        return True
    return isinstance(node, ast.Constant) and (
        node.value is None or isinstance(node.value, (bool, str))
    )


def _is_knob_key(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, str, bool)):
        return True
    if isinstance(node, ast.Tuple) and node.elts:
        return all(_is_knob_key(elt) for elt in node.elts)
    return False


def _is_knob_value(node: ast.AST) -> bool:
    if _is_knob_scalar(node):
        return True
    if isinstance(node, ast.Tuple) and node.elts:
        return all(_is_knob_scalar(elt) for elt in node.elts)
    return False


def _unwrap_dict_call(node: ast.AST) -> ast.Dict | None:
    if isinstance(node, ast.Dict):
        return node
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        func_name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
        )
        if func_name in ("MappingProxyType", "dict") and isinstance(node.args[0], ast.Dict):
            return node.args[0]
    return None


def _expr_is_knob_dict(node: ast.AST) -> bool:
    mapping = _unwrap_dict_call(node)
    if mapping is None or len(mapping.keys) < 2:
        return False
    return all(k is not None and _is_knob_key(k) for k in mapping.keys) and all(
        _is_knob_value(v) for v in mapping.values
    )


def _node_reads_plan_attr(node: ast.AST) -> bool:
    if not isinstance(node, ast.Attribute):
        return False
    cur: ast.AST = node.value
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return isinstance(cur, ast.Name)


def _extract_dim_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name) and node.id.lower() in _RUNTIME_DIM_NAMES:
        return node.id
    if isinstance(node, ast.Attribute) and node.attr.lower() in _RUNTIME_DIM_NAMES:
        return node.attr
    return None


def _side_a_stage_violations(
    feature_rel: str,
    mod_name: str,
    arch_name: str,
    table: object,
    v2: typing.Any,
    seen_thresholds: set[tuple[str, str]],
) -> list[str]:
    closed_types: tuple[type[object], ...] = v2.CLOSED_TUNING_TYPES
    dispatch_thr_cls = v2.DispatchThreshold
    wave_sched_cls = v2.WaveSchedule
    wave_tile_cls = v2.WaveTile
    tile_types = (v2.TileConfig, v2.WarpTileConfig)
    max_tiles: int = v2.MAX_WAVE_SCHEDULE_TILES

    issues: list[str] = []
    for f in dataclasses.fields(type(table)):
        val = getattr(table, f.name)
        if not isinstance(val, closed_types):
            issues.append(
                f"{mod_name}[{arch_name}]: stage {f.name!r} uses non-L0 type {type(val).__name__!r}"
            )
        elif isinstance(val, dispatch_thr_cls):
            seen_thresholds.add((feature_rel, f.name))
            if (feature_rel, f.name) not in _ALLOWED_DISPATCH_THRESHOLDS:
                issues.append(
                    f"{mod_name}[{arch_name}]: stage {f.name!r} uses DispatchThreshold "
                    "without an entry in _ALLOWED_DISPATCH_THRESHOLDS"
                )
        elif isinstance(val, wave_sched_cls):
            if not (1 <= len(val.tiles) <= max_tiles):
                issues.append(
                    f"{mod_name}[{arch_name}]: {f.name} has {len(val.tiles)} tiles "
                    f"(expected 1..{max_tiles})"
                )
            for idx, entry in enumerate(val.tiles):
                if not isinstance(entry, wave_tile_cls) or not isinstance(entry.config, tile_types):
                    issues.append(
                        f"{mod_name}[{arch_name}]: {f.name}.tiles[{idx}] must be "
                        "WaveTile[TileConfig | WarpTileConfig]"
                    )
    return issues


def _side_a_tuning_violations(
    feature_rel: str,
    mod: object,
    mod_name: str,
    seen_thresholds: set[tuple[str, str]],
) -> list[str]:
    """Enforce Side A (data/schema) closed-vocabulary rules on a V2 vendor ``tuning.py``."""
    v2 = importlib.import_module("piper_kernels._tuning")
    issues: list[str] = []

    mod_file = getattr(mod, "__file__", None)
    assert isinstance(mod_file, str)
    mod_path = Path(mod_file)
    assert mod_path.name == "tuning.py", (
        f"{mod_name}: expected single-file tuning.py, got {mod_path}"
    )
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.endswith("ArchTuning"):
            issues.append(
                f"{mod_name}({mod_path.name}):L{node.lineno}: custom tuning class "
                f"{node.name!r} forbidden (use closed L0 types from piper_kernels._tuning)"
            )

    schema = getattr(mod, "SCHEMA", None)
    if not isinstance(schema, v2.TuningSchema):
        issues.append(f"{mod_name}: V2 tuning module must export SCHEMA: TuningSchema")
    else:
        data_path = getattr(mod, "TUNING_DATA_PATH", None)
        if isinstance(data_path, Path) and data_path.exists():
            raw_tables = v2.read_raw_tuning_tables(data_path)
            for arch_name, raw_entry in raw_tables.items():
                try:
                    schema.validate_raw_provenance(raw_entry, arch=arch_name)
                except ValueError as exc:
                    issues.append(f"{mod_name}[{arch_name}]: {exc}")

    for arch_name, table in getattr(mod, "ARCH_TUNINGS", {}).items():
        issues.extend(
            _side_a_stage_violations(feature_rel, mod_name, arch_name, table, v2, seen_thresholds)
        )
    return issues


def _check_branch_knob_pair(target: ast.AST, value: ast.AST, lineno: int, label: str) -> list[str]:
    if isinstance(target, ast.Name) and target.id.lower() in _LAUNCH_KNOB_NAMES:
        if (lit := _is_int_literal(value)) is not None:
            return [
                f"{label}:L{lineno}: conditional literal assignment to launch knob "
                f"{target.id!r} ({lit}); move into tuning.py"
            ]
    elif (
        isinstance(target, (ast.Tuple, ast.List))
        and isinstance(value, (ast.Tuple, ast.List))
        and len(target.elts) == len(value.elts)
    ):
        issues: list[str] = []
        for t_elt, v_elt in zip(target.elts, value.elts, strict=True):
            issues.extend(_check_branch_knob_pair(t_elt, v_elt, lineno, label))
        return issues
    return []


def _check_branch_knob_assign(stmt: ast.AST, label: str) -> list[str]:
    issues: list[str] = []
    if isinstance(stmt, ast.Assign):
        for target in stmt.targets:
            issues.extend(_check_branch_knob_pair(target, stmt.value, stmt.lineno, label))
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        issues.extend(_check_branch_knob_pair(stmt.target, stmt.value, stmt.lineno, label))
    return issues


def _check_kernel_launch_call(node: ast.Call, label: str) -> list[str]:
    issues: list[str] = []
    plan_driven: list[str] = []
    hardcoded: list[tuple[str, int]] = []
    for kw in node.keywords:
        if kw.arg is None or kw.arg.lower() not in _LAUNCH_KNOB_NAMES:
            continue
        if isinstance(kw.value, ast.IfExp) and (
            _is_int_literal(kw.value.body) is not None
            or _is_int_literal(kw.value.orelse) is not None
        ):
            issues.append(
                f"{label}:L{kw.lineno}: conditional literal kwarg {kw.arg!r} in kernel "
                "launch; move into tuning.py"
            )
        elif _node_reads_plan_attr(kw.value):
            plan_driven.append(kw.arg)
        elif (lit := _is_int_literal(kw.value)) is not None:
            hardcoded.append((kw.arg, lit))
    if plan_driven and hardcoded:
        issues.append(
            f"{label}:L{node.lineno}: half-tuned kernel launch mixes plan-driven "
            f"{plan_driven} with hardcoded {hardcoded}; source all launch knobs from tuning.py"
        )
    return issues


def _check_shape_threshold_compare(node: ast.Compare, label: str) -> list[str]:
    issues: list[str] = []
    operands = [node.left, *node.comparators]
    for left, op, right in zip(operands[:-1], node.ops, operands[1:], strict=True):
        if not isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            continue
        dim_name: str | None = None
        threshold: int | None = None
        if (left_dim := _extract_dim_name(left)) is not None:
            dim_name, threshold = left_dim, _is_int_literal(right)
        elif (right_dim := _extract_dim_name(right)) is not None:
            dim_name, threshold = right_dim, _is_int_literal(left)
        if dim_name is not None and threshold is not None and threshold > 1:
            issues.append(
                f"{label}:L{node.lineno}: hidden shape threshold comparing {dim_name!r} against "
                f"literal {threshold}; use WaveSchedule or an allowlisted DispatchThreshold"
            )
    return issues


def _check_assign_knobs(
    targets: list[ast.expr], value: ast.expr, lineno: int, label: str
) -> list[str]:
    issues: list[str] = []
    if _expr_is_knob_dict(value):
        for target in targets:
            if isinstance(target, ast.Name) and _KNOB_NAME_RE.search(target.id):
                issues.append(
                    f"{label}:L{lineno}: hidden launch-knob lookup dict "
                    f"{target.id!r}; use TraitTable in tuning.py"
                )
    elif isinstance(value, ast.IfExp) and (
        _is_int_literal(value.body) is not None or _is_int_literal(value.orelse) is not None
    ):
        for target in targets:
            if isinstance(target, ast.Name) and target.id.lower() in _LAUNCH_KNOB_NAMES:
                issues.append(
                    f"{label}:L{lineno}: conditional literal expression for launch "
                    f"knob {target.id!r}; move into tuning.py"
                )
    return issues


def _side_b_source_violations(source: str, label: str) -> list[str]:
    """Enforce Side B (code) AST wall blocking hidden tuning logic in runtime orchestration."""
    tree = ast.parse(source, filename=label)
    issues: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            issues.extend(_check_assign_knobs(node.targets, node.value, node.lineno, label))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            issues.extend(_check_assign_knobs([node.target], node.value, node.lineno, label))
        elif isinstance(node, ast.If):
            for stmt in (*node.body, *node.orelse):
                issues.extend(_check_branch_knob_assign(stmt, label))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            issues.extend(_check_kernel_launch_call(node, label))
        elif isinstance(node, ast.Compare):
            issues.extend(_check_shape_threshold_compare(node, label))

    return issues


_SIDE_B_SKIP_FILES: frozenset[str] = frozenset(
    {
        "__init__.py",
        "contracts.py",
        "kernels.py",
        "ops.py",
        "reference.py",
        "tuning.py",
        "validation.py",
    }
)
_SIDE_B_SKIP_DIRS: frozenset[str] = frozenset({"__pycache__", "kernels"})


def _side_b_feature_violations(feature_rel: Path) -> list[str]:
    """Scan all runtime orchestration files of a V2 4-role feature against Side B AST rules."""
    feat_dir = SRC_ROOT / feature_rel
    targets: list[Path] = []
    for path in sorted(feat_dir.rglob("*.py")):
        rel_parts = path.relative_to(feat_dir).parts
        if any(part in _SIDE_B_SKIP_DIRS for part in rel_parts[:-1]):
            continue
        if path.name in _SIDE_B_SKIP_FILES:
            continue
        targets.append(path)
    issues: list[str] = []
    for path in targets:
        rel_label = path.relative_to(SRC_ROOT).as_posix()
        issues.extend(_side_b_source_violations(path.read_text(encoding="utf-8"), rel_label))
    return issues


def _assert_raw_tuning_hygiene(
    data_path: Path,
    raw_tables: typing.Mapping[str, typing.Mapping[str, typing.Any]],
    stage_names: tuple[str, ...],
    *,
    is_nv: bool,
) -> None:
    """Enforce no dead inherits, consistent arch provenance, and canonical RDNA4 root."""
    allowed_prov_keys = frozenset({"source", "notes", *stage_names})
    for arch_name, raw_entry in raw_tables.items():
        prov = raw_entry.get("provenance")
        assert isinstance(prov, dict), f"{data_path}:{arch_name} missing provenance dict"
        assert prov, f"{data_path}:{arch_name} empty provenance"
        unknown_prov = set(prov) - allowed_prov_keys
        assert not unknown_prov, (
            f"{data_path}:{arch_name} unknown provenance key(s): {sorted(unknown_prov)}"
        )
        orphan_stages = [s for s in stage_names if s in prov and s not in raw_entry]
        assert not orphan_stages, (
            f"{data_path}:{arch_name} provenance defines non-local stage(s): {orphan_stages}"
        )
        all_local = all(stage in raw_entry for stage in stage_names)
        if "inherits" in raw_entry:
            assert not all_local, (
                f"{data_path}:{arch_name} carries dead 'inherits': {raw_entry['inherits']!r} "
                "despite defining every stage locally"
            )
        all_autotuned = all_local and all(
            isinstance(prov.get(stage), dict) and prov[stage].get("source") == "autotuned"
            for stage in stage_names
        )
        expected_source = "autotuned" if all_autotuned else "manual"
        assert prov.get("source") == expected_source, (
            f"{data_path}:{arch_name} provenance.source={prov.get('source')!r}, "
            f"expected {expected_source!r}"
        )
    if not is_nv:
        assert "inherits" not in raw_tables["gfx1201"], (
            f"{data_path}: gfx1201 must be the canonical RDNA4 root (no 'inherits')"
        )
        g0_prov = raw_tables["gfx1200"].get("provenance", {})
        if not isinstance(g0_prov, dict) or g0_prov.get("source") != "autotuned":
            assert raw_tables["gfx1200"].get("inherits") == "gfx1201", (
                f"{data_path}: un-tuned gfx1200 must inherit gfx1201"
            )


def test_all_tuning_tables_satisfy_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate every JSON-backed GPU tuning table, provenance, and resolve_arch_tuning."""
    v2_tuning = importlib.import_module("piper_kernels._tuning")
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
            assert data_path.is_file(), f"{mod_name}: missing single-file {data_path}"
            assert data_path.name == "tuning.json", (
                f"{mod_name}: expected tuning.json, got {data_path}"
            )
            assert isinstance(arch_tunings, typing.Mapping), f"{mod_name}: bad ARCH_TUNINGS"
            assert arch_tunings, f"{mod_name}: empty ARCH_TUNINGS"
            assert callable(validator), f"{mod_name}: missing validate_tuning"
            assert callable(resolve_arch), f"{mod_name}: missing resolve_arch_tuning"
            assert not hasattr(mod, "supports_target"), f"{mod_name}: redundant supports_target"

            is_nv = "._nvidia." in mod_name
            backend = "cuda" if is_nv else "hip"
            allowed_archs = supported_nv if is_nv else supported_amd
            assert set(arch_tunings) == allowed_archs, (
                f"{mod_name}: arch keys {sorted(arch_tunings)} != expected {sorted(allowed_archs)}"
            )
            other_vendor = target_cls("hip", "gfx1201") if is_nv else target_cls("cuda", "sm120")
            for unsupported in (*unlisted, other_vendor):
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
            raw_tables = v2_tuning.read_raw_tuning_tables(data_path)
            assert set(arch_tunings) == set(raw_tables)
            _assert_raw_tuning_hygiene(data_path, raw_tables, tuple(mod.SCHEMA.stages), is_nv=is_nv)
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


def _check_mod_pdl_capabilities(
    mod: typing.Any,
    supported_nv: tuple[str, ...],
    target_cls: typing.Any,
    v2: typing.Any,
) -> int:
    sample = next(iter(mod.ARCH_TUNINGS.values()))
    field_names = {f.name for f in dataclasses.fields(type(sample))}
    checked = 0
    if "pdl_max_tokens" in field_names and isinstance(sample.pdl_max_tokens, v2.DispatchThreshold):
        checked += 1
        for arch in supported_nv:
            if not target_cls("cuda", arch).supports_pdl:
                for bad_limit in (16, None):
                    patched = dataclasses.replace(
                        mod.ARCH_TUNINGS[arch],
                        pdl_max_tokens=v2.DispatchThreshold(limit=bad_limit),
                    )
                    with pytest.raises(ValueError, match="pdl"):
                        mod.validate_tuning(patched, arch=arch)
    return checked


def test_tuning_pdl_capability_and_no_hardcoded_arch_sets() -> None:
    """Verify PDL checks use AcceleratorTarget capabilities with no hardcoded arch sets."""
    targets_mod = importlib.import_module("piper_kernels._triton.targets")
    v2 = importlib.import_module("piper_kernels._tuning")
    target_cls = targets_mod.AcceleratorTarget
    supported_nv = tuple(targets_mod.SUPPORTED_NVIDIA_ARCHITECTURES)
    all_archs = frozenset(supported_nv) | frozenset(targets_mod.SUPPORTED_AMD_ARCHITECTURES)
    pdl_checked = 0
    hardcoded_sets: list[str] = []

    for vendors in four_role_vendor_tuning_modules().values():
        for mod_name in sorted(vendors.values()):
            mod = importlib.import_module(mod_name)
            pdl_checked += _check_mod_pdl_capabilities(mod, supported_nv, target_cls, v2)

            mod_file = getattr(mod, "__file__", None)
            assert isinstance(mod_file, str)
            for candidate_path in (Path(mod_file), Path(mod_file).with_name("backend.py")):
                if not candidate_path.is_file():
                    continue
                tree = ast.parse(candidate_path.read_text(encoding="utf-8"))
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
                            hardcoded_sets.append(
                                f"{mod_name}({candidate_path.name}):{node.lineno}: {elts!r}"
                            )

    assert pdl_checked >= 1
    assert not hardcoded_sets, (
        "Use AcceleratorTarget capability predicates / SUPPORTED_*_ARCHITECTURES instead of "
        f"hardcoded architecture sets: {hardcoded_sets}"
    )


def test_v2_two_sided_tuning_wall() -> None:
    """Enforce Side A (data) and Side B (code) closed-tuning walls on 100% of 4-role features."""
    feature_map = four_role_vendor_tuning_modules()
    violations: dict[str, list[str]] = {}
    seen_thresholds: set[tuple[str, str]] = set()
    for feature_rel, vendor_mods in sorted(feature_map.items()):
        rel_key = feature_rel.as_posix()
        issues: list[str] = []
        for mod_name in sorted(vendor_mods.values()):
            mod = importlib.import_module(mod_name)
            issues.extend(_side_a_tuning_violations(rel_key, mod, mod_name, seen_thresholds))
        issues.extend(_side_b_feature_violations(feature_rel))
        if issues:
            violations[rel_key] = issues

    assert not violations, (
        "Features violated the two-sided V2 closed-tuning CI wall:\n"
        + "\n".join(f"  {feat}: {errs}" for feat, errs in violations.items())
    )
    assert_exact_allowlist(
        seen_thresholds,
        frozenset(_ALLOWED_DISPATCH_THRESHOLDS),
        label="DispatchThreshold",
        guidance="keep _ALLOWED_DISPATCH_THRESHOLDS exact (remove stale entries when deleted)",
    )


def test_side_b_tuning_wall_detectors_catch_violations() -> None:
    """Prove red-first that Side B AST detectors catch every class of hidden code-side slop."""
    assert _side_b_source_violations("_FUSED_QK_WARPS = {64: 2, 128: 4, 256: 4}\n", "test.py")
    assert _side_b_source_violations(
        "_WARP_MAP = MappingProxyType({(64, True): 2, (128, False): None})\n", "test.py"
    )
    assert _side_b_source_violations("_TILE_WARPS = dict({64: 2, 128: 4})\n", "test.py")
    assert _side_b_source_violations("if flag:\n    block_m = 32\n", "test.py")
    assert _side_b_source_violations("if flag:\n    block_m, block_n = 64, 64\n", "test.py")
    assert _side_b_source_violations("num_warps = 8 if flag else 4\n", "test.py")
    assert _side_b_source_violations("num_warps: int = 8 if flag else 4\n", "test.py")
    assert _side_b_source_violations(
        "my_kernel[(1,)](x, block_m=plan.block_m, num_warps=4, num_stages=1)\n", "test.py"
    )
    assert _side_b_source_violations(
        "my_kernel[(1,)](x, block_m=plan.convolution.block_m, num_warps=4)\n", "test.py"
    )
    assert _side_b_source_violations("if total_tokens <= 64:\n    pass\n", "test.py")
    assert _side_b_source_violations("if 0 < total_tokens <= 64:\n    pass\n", "test.py")
    assert _side_b_source_violations("if inputs.output_rows <= 64:\n    pass\n", "test.py")
    # Clean code: untuned utility kernel constant + allowlisted threshold + alignment checks pass.
    clean = (
        "if total_tokens > 0 and total_tokens <= threshold.limit and total_tokens % 16 == 0:\n"
        "    helper_kernel[(1,)](x, num_warps=4)\n"
        "    main_kernel[(1,)](\n"
        "        x, block_m=plan.convolution.block_m, num_warps=plan.convolution.num_warps\n"
        "    )\n"
    )
    assert not _side_b_source_violations(clean, "clean.py")
