"""Audit every resolved package in ``uv.lock`` against OSV via ``pip-audit``.

Parses ``uv.lock`` directly so Linux, Windows, and CUDA wheels plus Git-pinned
dependencies are audited offline from ``uv sync`` and without PyPI local-version
404 skips (Git-pinned packages are queried by resolved PEP 440 version string
rather than commit ancestry). Runs with zero project dependencies beyond stdlib
and ``uvx``.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path

PIP_AUDIT_VERSION = "2.10.1"
PIP_AUDIT_EXCLUDE_NEWER = "2026-11-14T00:00:00Z"
DEFAULT_LOCKFILE = Path(__file__).resolve().parents[1] / "uv.lock"

# Documented exclusions: only ignore advisories whose vulnerable code paths are
# verified unreachable in Piper Kernels and lack an upstream fix.
IGNORED_VULNS: tuple[tuple[str, str], ...] = ()

_PACKAGE_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_PEP440_PUBLIC_VERSION_RE = re.compile(
    r"^(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?$",
    re.IGNORECASE,
)
_PEP503_SEP_RE = re.compile(r"[-_.]+")


def load_locked_requirements(lockfile: Path) -> list[list[str]]:
    """Extract deduplicated ``name==version`` requirement layers from ``uv.lock``.

    Canonicalizes package names per PEP 503 and strips PEP 440 local version suffixes
    (such as ``+cu132``) so platform variants deduplicate and OSV matches upstream
    releases cleanly. Multi-version packages across environment markers are split
    into separate layers so ``pip-audit`` never aborts on duplicates.
    """
    data = tomllib.loads(lockfile.read_text(encoding="utf-8"))
    packages = data.get("package")
    if not isinstance(packages, list):
        raise ValueError(f"Expected [[package]] entries in {lockfile}")

    by_name: dict[str, set[str]] = defaultdict(set)
    for entry in packages:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid package table in {lockfile}")
        source = entry.get("source")
        if isinstance(source, dict) and "editable" in source:
            continue
        name = entry.get("name")
        version = entry.get("version")
        if not isinstance(name, str) or not name or not isinstance(version, str) or not version:
            raise ValueError(f"Package entry missing string name/version in {lockfile}: {entry!r}")
        if not _PACKAGE_NAME_RE.fullmatch(name):
            raise ValueError(f"Invalid package name in {lockfile}: {name!r}")
        normalized_version = version.split("+", 1)[0]
        if not _PEP440_PUBLIC_VERSION_RE.fullmatch(normalized_version):
            raise ValueError(f"Invalid PEP 440 version in {lockfile} for {name!r}: {version!r}")
        canonical_name = _PEP503_SEP_RE.sub("-", name).lower()
        by_name[canonical_name].add(normalized_version)

    if not by_name:
        raise ValueError(f"No auditable packages found in {lockfile}")

    sorted_versions = {name: sorted(versions) for name, versions in by_name.items()}
    max_depth = max(len(versions) for versions in sorted_versions.values())
    return [
        [
            f"{name}=={sorted_versions[name][depth]}"
            for name in sorted(sorted_versions)
            if depth < len(sorted_versions[name])
        ]
        for depth in range(max_depth)
    ]


def audit_lockfile(lockfile: Path) -> int:
    """Run ``pip-audit`` against OSV for every package layer in ``lockfile``."""
    uvx = shutil.which("uvx")
    if uvx is None:
        raise RuntimeError("uvx executable not found on PATH")

    layers = load_locked_requirements(lockfile)
    first_failure = 0
    for layer in layers:
        with tempfile.TemporaryDirectory(prefix="piper-audit-") as tmp_dir:
            req_path = Path(tmp_dir) / "requirements.txt"
            req_path.write_text("\n".join(layer) + "\n", encoding="utf-8")
            cmd = [
                uvx,
                "--no-config",
                "--isolated",
                "--exclude-newer",
                PIP_AUDIT_EXCLUDE_NEWER,
                "--from",
                f"pip-audit=={PIP_AUDIT_VERSION}",
                "pip-audit",
                "--no-deps",
                "--disable-pip",
                "--strict",
                "-s",
                "osv",
                "-r",
                str(req_path),
            ]
            for vuln_id, _reason in IGNORED_VULNS:
                cmd.extend(["--ignore-vuln", vuln_id])
            completed = subprocess.run(cmd, check=False)
            if completed.returncode != 0 and first_failure == 0:
                first_failure = completed.returncode
    return first_failure


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for auditing ``uv.lock``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lockfile",
        type=Path,
        default=DEFAULT_LOCKFILE,
        help="Path to uv.lock (defaults to repository uv.lock)",
    )
    args = parser.parse_args(argv)
    return audit_lockfile(args.lockfile)


if __name__ == "__main__":
    raise SystemExit(main())
