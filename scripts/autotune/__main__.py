"""Universal CLI for offline GPU autotuning across all registered operator stages.

Examples:
    PYTHONPATH=src python -m scripts.autotune --list
    PYTHONPATH=src python -m scripts.autotune --describe trellis_kv.tail --arch sm120
    HIP_VISIBLE_DEVICES=0 PYTHONPATH=src python -m scripts.autotune \
        trellis_kv.tail --require-zero-spill
    PYTHONPATH=src python -m scripts.autotune trellis_kv --write --json artifacts/tune.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import MISSING
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch
from triton import knobs

from piper_kernels._triton.targets import AcceleratorTarget

from ._io import to_json_data
from .engine import (
    PrecompilePool,
    StageDefinition,
    StageReport,
    TournamentConfig,
    default_compile_workers,
    describe_stage_space,
    discover_plugins,
    ephemeral_triton_cache,
    format_report,
    make_provenance,
    match_stage_selectors,
    report_to_dict,
    run_stage,
    select_stages,
    stage_coverage_summary,
    write_json_run,
    write_stage_patch,
    write_stage_rules,
)


def _active_gpu() -> tuple[torch.device, AcceleratorTarget, str] | None:
    if not torch.cuda.is_available():
        return None
    dev = torch.device("cuda:0")
    return dev, AcceleratorTarget.from_device(dev), torch.cuda.get_device_name(dev)


def _print_list() -> None:
    active = _active_gpu()
    backend = active[1].backend if active else None
    header = (
        f"Active GPU: {active[2]} ({active[1].backend}:{active[1].architecture})\n\n"
        if active
        else "Active GPU: none detected (showing all registered stages)\n\n"
    )
    sys.stdout.write(header)
    for s in discover_plugins():
        compat = (
            "" if backend is None else (" [compatible]" if backend in s.backends else " [other]")
        )
        sys.stdout.write(f"  {s.stage_id:<26s} ({','.join(s.backends)}){s.dest_label}{compat}\n")
        if s.description:
            sys.stdout.write(f"      {s.description}\n")

    coverage = stage_coverage_summary()
    if coverage:
        sys.stdout.write("\nTuning table coverage (all tuning.json *.rules stages):\n")
        for label, stage_name, status in coverage:
            sys.stdout.write(f"  {label:<40s} {stage_name:<16s} [{status}]\n")


def _default_arch_for_stage(defn: StageDefinition[Any, Any]) -> str:
    if defn.tuning is not None:
        arch_tunings: Any = getattr(defn.tuning, "ARCH_TUNINGS", None)
        if arch_tunings:
            return str(next(iter(arch_tunings)))
    return "default"


def _resolve_describe_pairs(
    selectors: Sequence[str],
    *,
    arch: str | None,
    run_all: bool,
) -> list[tuple[StageDefinition[Any, Any], AcceleratorTarget]]:
    all_stages = discover_plugins()
    matched = match_stage_selectors(all_stages, selectors) if selectors else list(all_stages)
    active = _active_gpu()
    pairs: list[tuple[StageDefinition[Any, Any], AcceleratorTarget]] = []
    for s in matched:
        if arch is not None:
            arch_tunings: Any = getattr(s.tuning, "ARCH_TUNINGS", None) if s.tuning else None
            if arch_tunings and arch not in arch_tunings:
                continue
            pairs.append((s, AcceleratorTarget(backend=s.backends[0], architecture=arch)))
        elif active is not None and active[1].backend in s.backends:
            pairs.append((s, active[1]))
        elif active is None or run_all:
            arch_name = _default_arch_for_stage(s)
            pairs.append((s, AcceleratorTarget(backend=s.backends[0], architecture=arch_name)))
    return pairs


def _print_describe(selectors: Sequence[str], *, arch: str | None, run_all: bool) -> None:
    try:
        pairs = _resolve_describe_pairs(selectors, arch=arch, run_all=run_all)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not pairs:
        hint = f" for --arch {arch!r}" if arch else ""
        raise SystemExit(f"No stages matched {list(selectors)!r}{hint}.")
    for idx, (defn, target) in enumerate(pairs):
        if idx:
            sys.stdout.write("\n")
        sys.stdout.write(describe_stage_space(defn, target) + "\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m scripts.autotune")
    parser.add_argument("selectors", nargs="*", help="Op or stage names (e.g. trellis_kv.tail).")
    parser.add_argument("--list", action="store_true", help="List registered stages and exit.")
    parser.add_argument(
        "--describe",
        action="store_true",
        help="Print declarative search space, bounds, guards, and prod coverage (CPU).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Target architecture key for --describe (e.g. sm120, sm86, gfx1201).",
    )
    parser.add_argument("--all", action="store_true", help="Tune/describe all compatible stages.")
    parser.add_argument("--write", action="store_true", help="Update tuning JSON table in place.")
    parser.add_argument(
        "--require-zero-spill", action="store_true", help="Drop spilling candidates."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="CPU workers for parallel Triton pre-compile (default: auto, 1 to disable).",
    )
    parser.add_argument(
        "--exhaustive-coarse",
        action="store_true",
        help="Benchmark all workload runners during coarse screening instead of anchor-only.",
    )
    parser.add_argument(
        "--persist-cache",
        action="store_true",
        help="Keep compiled kernels in persistent TRITON_CACHE_DIR instead of a tmpfs/temp dir.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to save a provenance-tagged JSON summary of this run.",
    )
    return parser


def _emit_stage_result(
    defn: StageDefinition[Any, Any],
    report: StageReport[Any, Any],
    target: AcceleratorTarget,
    *,
    write: bool,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Print, optionally persist, and serialize one tuned stage report."""
    sys.stdout.write(format_report(report) + "\n")
    rules: tuple[Any, ...] | None = None
    patch: object = MISSING
    tag_types = getattr(defn.tuning, "TAG_TYPES", MappingProxyType({}))
    if defn.build_rules is not None:
        rules = defn.build_rules(report)
        sys.stdout.write(f"\n{defn.rules_field or 'rules'}:\n")
        for rule in rules:
            sys.stdout.write(f"    {json.dumps(to_json_data(rule, tag_types=tag_types))}\n")
        if write and defn.is_writable:
            dest, changed = write_stage_rules(defn, target, rules, provenance=provenance)
            sys.stdout.write(
                f"[{'UPDATED' if changed else 'UNCHANGED'}] {dest}::{defn.rules_field}\n"
            )
    elif defn.build_patch is not None:
        patch = defn.build_patch(report)
        sys.stdout.write(f"\n{defn.patch_field or 'patch'}:\n")
        sys.stdout.write(f"    {json.dumps(to_json_data(patch, tag_types=tag_types))}\n")
        if write and defn.is_writable:
            dest, changed = write_stage_patch(defn, target, patch, provenance=provenance)
            sys.stdout.write(
                f"[{'UPDATED' if changed else 'UNCHANGED'}] {dest}::{defn.patch_field}\n"
            )
    elif write:
        sys.stdout.write(f"[SKIP WRITE] {defn.stage_id} emits a report only.\n")
    sys.stdout.write("\n")
    return report_to_dict(
        report, stage_id=defn.stage_id, rules=rules, patch=patch, tag_types=tag_types
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Run the universal offline autotuner CLI."""
    args = _build_parser().parse_args(argv)
    if args.list:
        _print_list()
        return
    if args.describe:
        _print_describe(args.selectors, arch=args.arch, run_all=args.all)
        return

    active = _active_gpu()
    if active is None:
        raise SystemExit(
            "No CUDA/ROCm GPU detected. Use --list or --describe to inspect registered stages."
        )
    dev, target, gpu_name = active
    workers = default_compile_workers() if args.workers is None else max(1, args.workers)
    opts = TournamentConfig(
        require_zero_spill=args.require_zero_spill,
        coarse_anchor_only=not args.exhaustive_coarse,
        compile_workers=workers,
    )
    try:
        stages = select_stages(args.selectors, target=target, run_all=args.all)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not stages:
        raise SystemExit(f"No stages matched {args.selectors!r} on {target.backend}.")

    use_ephemeral = not args.persist_cache and not os.environ.get("TRITON_CACHE_DIR")
    cache_ctx = (
        ephemeral_triton_cache(store_binary_only=(target.backend == "cuda"))
        if use_ephemeral
        else nullcontext(Path(str(knobs.cache.dir)))
    )

    t0 = time.perf_counter()
    prov = make_provenance(gpu_name=gpu_name, target=target)
    json_stages: list[dict[str, Any]] = []
    with (
        torch.inference_mode(),
        cache_ctx as cache_dir,
        PrecompilePool(max_workers=workers) as compile_pool,
    ):
        cache_tag = "ephemeral" if use_ephemeral else "persistent"
        sys.stdout.write(
            f"Autotuning {[s.stage_id for s in stages]} on {gpu_name} "
            f"({target.backend}:{target.architecture}, zero_spill={opts.require_zero_spill}, "
            f"workers={workers}, anchor_coarse={opts.coarse_anchor_only}, "
            f"cache={cache_tag}:{cache_dir}, write={args.write})\n\n"
        )
        for defn in stages:
            report = run_stage(defn, dev, target, opts, compile_pool=compile_pool)
            json_stages.append(
                _emit_stage_result(defn, report, target, write=args.write, provenance=prov)
            )
    if args.json is not None:
        write_json_run(
            args.json,
            target=target,
            gpu_name=gpu_name,
            opts=opts,
            stages=json_stages,
        )
        sys.stdout.write(f"[WROTE JSON] {args.json}\n")
    sys.stdout.write(f"TOTAL: {time.perf_counter() - t0:.1f}s\n")


if __name__ == "__main__":
    main()
