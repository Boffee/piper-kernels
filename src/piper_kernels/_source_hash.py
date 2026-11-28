"""Stdlib-only package source digest helper shared by cache keys."""

from __future__ import annotations

import hashlib
from pathlib import Path


def package_source_digest(package_root: Path) -> bytes:
    """Return the SHA-256 digest of all Python module sources under ``package_root``."""
    hasher = hashlib.sha256()
    for path in sorted(package_root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        hasher.update(path.relative_to(package_root).as_posix().encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.digest()


__all__ = ["package_source_digest"]
