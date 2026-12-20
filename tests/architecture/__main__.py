"""CLI for generating ARCHITECTURE.md and printing the Restructuring X-Ray report."""

from __future__ import annotations

import argparse
import sys

from ._report import ARCHITECTURE_DOC_PATH, format_xray_report, render_architecture_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tests.architecture",
        description="Generate/verify ARCHITECTURE.md and print the Restructuring X-Ray report.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print the At-a-Glance Structural Scorecard and Restructuring Hotspots.",
    )
    doc_mode = parser.add_mutually_exclusive_group()
    doc_mode.add_argument(
        "--write-doc",
        action="store_true",
        help="Regenerate ARCHITECTURE.md from tests/architecture/ registries.",
    )
    doc_mode.add_argument(
        "--check-doc",
        action="store_true",
        help="Fail if ARCHITECTURE.md is out of date with tests/architecture/.",
    )
    args = parser.parse_args(argv)

    run_report = args.report or not (args.write_doc or args.check_doc)
    if run_report:
        sys.stdout.write(format_xray_report() + "\n")

    if args.write_doc or args.check_doc:
        rendered = render_architecture_doc()
        if args.write_doc:
            ARCHITECTURE_DOC_PATH.write_text(rendered, encoding="utf-8", newline="\n")
            sys.stdout.write(f"Wrote {ARCHITECTURE_DOC_PATH.name}\n")
        elif args.check_doc:
            current = (
                ARCHITECTURE_DOC_PATH.read_text(encoding="utf-8")
                if ARCHITECTURE_DOC_PATH.is_file()
                else None
            )
            if current != rendered:
                sys.stderr.write(
                    "ARCHITECTURE.md is out of date; run:\n"
                    "  uv run python -m tests.architecture --write-doc\n"
                )
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
