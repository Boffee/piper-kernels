"""Universal CLI for offline GPU autotuning across all registered operator stages.

Examples:
    PYTHONPATH=src python -m scripts.autotune --list
    HIP_VISIBLE_DEVICES=0 PYTHONPATH=src python -m scripts.autotune \
        trellis_kv.tail --require-zero-spill
    HIP_VISIBLE_DEVICES=0 PYTHONPATH=src python -m scripts.autotune trellis_kv --write
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence

import torch

from piper_kernels._triton.targets import AcceleratorTarget

from .engine import (
    TournamentConfig,
    discover_plugins,
    format_report,
    select_stages,
    tune_stage_grid,
    update_python_tuple,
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
        dest = f" -> {s.table}" if (s.table and s.target_file) else " (report)"
        sys.stdout.write(f"  {s.stage_id:<26s} ({','.join(s.backends)}){dest}{compat}\n")
        if s.description:
            sys.stdout.write(f"      {s.description}\n")


def main(argv: Sequence[str] | None = None) -> None:
    """Run the universal offline autotuner CLI."""
    parser = argparse.ArgumentParser(prog="python -m scripts.autotune")
    parser.add_argument("selectors", nargs="*", help="Op or stage names (e.g. trellis_kv.tail).")
    parser.add_argument("--list", action="store_true", help="List registered stages and exit.")
    parser.add_argument("--all", action="store_true", help="Tune all compatible stages.")
    parser.add_argument("--write", action="store_true", help="Patch GPU tuning .py table in place.")
    parser.add_argument("--no-format", action="store_true", help="Skip ruff format after --write.")
    parser.add_argument(
        "--require-zero-spill", action="store_true", help="Drop spilling candidates."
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
    with torch.inference_mode():
        for reg in stages:
            report = tune_stage_grid(reg.build(dev, target), opts)
            sys.stdout.write(format_report(report) + "\n")
            if reg.format_rules is not None:
                lines = reg.format_rules(report)
                sys.stdout.write(f"\n{reg.table or 'RULES'}:\n")
                sys.stdout.writelines(f"    {line},\n" for line in lines)
                if args.write and reg.table and reg.target_file is not None:
                    dest = reg.target_file(target)
                    changed = update_python_tuple(
                        dest, reg.table, lines, format_with_ruff=not args.no_format
                    )
                    sys.stdout.write(
                        f"[{'UPDATED' if changed else 'UNCHANGED'}] {dest}::{reg.table}\n"
                    )
            elif args.write:
                sys.stdout.write(f"[SKIP WRITE] {reg.stage_id} emits a report only.\n")
            sys.stdout.write("\n")
    sys.stdout.write(f"TOTAL: {time.perf_counter() - t0:.1f}s\n")


if __name__ == "__main__":
    main()
