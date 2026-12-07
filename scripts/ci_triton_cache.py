"""Track and prune CI Triton compiler cache entries.

Linux CI restores the previous ``main`` Triton cache archive so unchanged kernels
reuse compiled binaries, then saves a new snapshot on ``main`` pushes. Without
pruning, stale hash directories from past commits accumulate monotonically across
every merge until archive extraction/compression dominates CI runtime and pushes
the repository past GitHub Actions' 10 GiB cache quota.

During ``main`` test runs, ``TRITON_CACHE_MANAGER`` points at
:class:`TrackingFileCacheManager`, which records every accessed cache key
(including keys touched by ``pytest-xdist`` workers and child subprocesses) as an
empty marker file in ``PIPER_CI_TRITON_USED_KEYS_DIR``. After tests finish,
``prune`` removes every top-level entry in ``TRITON_CACHE_DIR`` whose name is
neither a recorded Triton key nor the matching lowercase hex hash directory used
by ``tests/_nvidia_resources.py`` for ``ptxas_spill_stores.json`` sidecars.
"""

import argparse
import base64
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from triton import knobs
from triton.runtime.cache import FileCacheManager

USED_KEYS_DIR_ENV = "PIPER_CI_TRITON_USED_KEYS_DIR"
TRACKED_CACHE_DIR_ENV = "PIPER_CI_TRITON_TRACK_CACHE_DIR"


@dataclass(frozen=True, slots=True)
class PruneStats:
    """Summary of a Triton cache pruning pass."""

    recorded_keys: int
    kept_entries: int
    kept_bytes: int
    removed_entries: int
    removed_bytes: int
    skipped: bool = False


def _is_safe_key_name(name: str) -> bool:
    return bool(name) and name not in {".", ".."} and "/" not in name and "\\" not in name


def _decode_base32_key_to_hex(key: str) -> str | None:
    """Decode Triton's unpadded uppercase base32 cache directory name back to hex.

    Triton passes ``_base32(sha256_hex)`` to ``FileCacheManager`` while
    ``CompiledKernel.hash`` (and therefore ``tests/_nvidia_resources.py`` spill
    sidecar directories) uses the lowercase hex digest directly.
    """
    padded = key + "=" * (-len(key) % 8)
    try:
        raw = base64.b32decode(padded, casefold=False)
    except ValueError:
        return None
    return raw.hex() if raw else None


def _record_used_key(used_keys_dir: Path, key: str) -> None:
    if not _is_safe_key_name(key):
        return
    marker = used_keys_dir / key
    if marker.exists():
        return
    used_keys_dir.mkdir(parents=True, exist_ok=True)
    marker.touch(exist_ok=True)


class TrackingFileCacheManager(FileCacheManager):
    """Triton ``FileCacheManager`` that records accessed cache keys for CI pruning."""

    def __init__(self, key: str, override: bool = False, dump: bool = False) -> None:
        super().__init__(key, override=override, dump=dump)
        if override or dump:
            return
        used_dir = os.environ.get(USED_KEYS_DIR_ENV)
        if not used_dir:
            return
        tracked_root = os.environ.get(TRACKED_CACHE_DIR_ENV)
        if tracked_root:
            active_root = knobs.cache.dir
            if not active_root or Path(active_root).resolve() != Path(tracked_root).resolve():
                return
        _record_used_key(Path(used_dir), key)


def _path_size_bytes(path: Path) -> int:
    if path.is_symlink() or path.is_file():
        try:
            return path.lstat().st_size
        except OSError:
            return 0
    total = 0
    for root, _, filenames in os.walk(path):
        root_path = Path(root)
        for filename in filenames:
            try:
                total += (root_path / filename).lstat().st_size
            except OSError:
                continue
    return total


def _remove_entry(entry: Path) -> None:
    if entry.is_dir() and not entry.is_symlink():
        shutil.rmtree(entry)
    else:
        entry.unlink()


def prune_cache(cache_dir: Path, used_keys_dir: Path) -> PruneStats:
    """Delete top-level ``cache_dir`` entries not referenced by ``used_keys_dir``."""
    used_keys = (
        {entry.name for entry in used_keys_dir.iterdir() if entry.is_file()}
        if used_keys_dir.is_dir()
        else set()
    )
    if not used_keys:
        return PruneStats(
            recorded_keys=0,
            kept_entries=0,
            kept_bytes=0,
            removed_entries=0,
            removed_bytes=0,
            skipped=True,
        )

    keep_names: set[str] = set()
    for key in used_keys:
        keep_names.add(key)
        decoded_hex = _decode_base32_key_to_hex(key)
        if decoded_hex is not None:
            keep_names.add(decoded_hex)

    if not cache_dir.is_dir():
        return PruneStats(
            recorded_keys=len(used_keys),
            kept_entries=0,
            kept_bytes=0,
            removed_entries=0,
            removed_bytes=0,
            skipped=False,
        )

    kept_entries = 0
    kept_bytes = 0
    removed_entries = 0
    removed_bytes = 0
    for entry in cache_dir.iterdir():
        size = _path_size_bytes(entry)
        if entry.name in keep_names:
            kept_entries += 1
            kept_bytes += size
        else:
            removed_entries += 1
            removed_bytes += size
            _remove_entry(entry)

    return PruneStats(
        recorded_keys=len(used_keys),
        kept_entries=kept_entries,
        kept_bytes=kept_bytes,
        removed_entries=removed_entries,
        removed_bytes=removed_bytes,
        skipped=False,
    )


def _format_mib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MiB"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prune unused CI Triton cache entries.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prune_parser = subparsers.add_parser(
        "prune",
        help="Remove entries from cache_dir not present in used_keys_dir.",
    )
    prune_parser.add_argument("cache_dir", type=Path)
    prune_parser.add_argument("used_keys_dir", type=Path)

    args = parser.parse_args(argv)
    if args.command == "prune":
        stats = prune_cache(args.cache_dir, args.used_keys_dir)
        if stats.skipped:
            sys.stdout.write(
                "::warning::No Triton cache keys were recorded; "
                "skipping pruning to preserve the restored cache.\n"
            )
            return 0
        sys.stdout.write(
            f"Pruned Triton cache ({stats.recorded_keys} keys recorded): "
            f"kept {stats.kept_entries} entries ({_format_mib(stats.kept_bytes)}), "
            f"removed {stats.removed_entries} stale entries "
            f"({_format_mib(stats.removed_bytes)}).\n"
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
