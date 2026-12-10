"""Universal CLI for offline GPU autotuning across all registered operator stages.

Examples:
    PYTHONPATH=src python -m scripts.autotune --list
    HIP_VISIBLE_DEVICES=0 PYTHONPATH=src python -m scripts.autotune \
        trellis_kv.tail --require-zero-spill
    PYTHONPATH=src python -m scripts.autotune trellis_kv --write --json artifacts/tune.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch

from piper_kernels._triton.targets import AcceleratorTarget

from ._io import to_json_data
from .engine import (
    TournamentConfig,
    discover_plugins,
    format_report,
    make_provenance,
    report_to_dict,
    select_stages,
    tune_stage_grid,
    write_json_run,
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
        dest = f" -> {s.stage}.rules" if s.is_writable else " (report)"
        sys.stdout.write(f"  {s.stage_id:<26s} ({','.join(s.backends)}){dest}{compat}\n")
        if s.description:
            sys.stdout.write(f"      {s.description}\n")


def main(argv: Sequence[str] | None = None) -> None:
    """Run the universal offline autotuner CLI."""
    parser = argparse.ArgumentParser(prog="python -m scripts.autotune")
    parser.add_argument("selectors", nargs="*", help="Op or stage names (e.g. trellis_kv.tail).")
    parser.add_argument("--list", action="store_true", help="List registered stages and exit.")
    parser.add_argument("--all", action="store_true", help="Tune all compatible stages.")
    parser.add_argument("--write", action="store_true", help="Update tuning JSON table in place.")
    parser.add_argument(
        "--require-zero-spill", action="store_true", help="Drop spilling candidates."
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to save a provenance-tagged JSON summary of this run.",
    )
    args = parser.parse_args(argv)
    if args.list:
        _print_list()
        return

    active = _active_gpu()
    if active is None:
        raise SystemExit("No CUDA/ROCm GPU detected. Use --list to inspect registered stages.")
    dev, target, gpu_name = active
    opts = TournamentConfig(require_zero_spill=args.require_zero_spill)
    try:
        stages = select_stages(args.selectors, target=target, run_all=args.all)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not stages:
        raise SystemExit(f"No stages matched {args.selectors!r} on {target.backend}.")

    sys.stdout.write(
        f"Autotuning {[s.stage_id for s in stages]} on {gpu_name} "
        f"({target.backend}:{target.architecture}, zero_spill={opts.require_zero_spill}, "
        f"write={args.write})\n\n"
    )
    t0 = time.perf_counter()
    prov = make_provenance(gpu_name=gpu_name, target=target)
    json_stages: list[dict[str, Any]] = []
    with torch.inference_mode():
        for reg in stages:
            report = tune_stage_grid(reg.build(dev, target), opts)
            sys.stdout.write(format_report(report) + "\n")
            rules: tuple[Any, ...] | None = None
            tag_types = getattr(reg.tuning, "TAG_TYPES", MappingProxyType({}))
            if reg.build_rules is not None:
                rules = reg.build_rules(report)
                sys.stdout.write(f"\n{reg.stage or 'rules'}:\n")
                for rule in rules:
                    sys.stdout.write(f"    {json.dumps(to_json_data(rule, tag_types=tag_types))}\n")
                if args.write and reg.is_writable:
                    dest, changed = write_stage_rules(reg, target, rules, provenance=prov)
                    sys.stdout.write(
                        f"[{'UPDATED' if changed else 'UNCHANGED'}] {dest}::{reg.stage}\n"
                    )
            elif args.write:
                sys.stdout.write(f"[SKIP WRITE] {reg.stage_id} emits a report only.\n")
            json_stages.append(
                report_to_dict(report, stage_id=reg.stage_id, rules=rules, tag_types=tag_types)
            )
            sys.stdout.write("\n")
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
