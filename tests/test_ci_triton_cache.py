"""Tests for CI Triton compiler cache tracking and stale-entry pruning."""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import triton
import triton.language as tl
from _nvidia_resources import _SPILL_STORES_SIDECAR, compile_with_spill_stores
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.compiler import get_cache_invalidating_env_vars

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_ci_triton_cache():
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    return importlib.import_module("ci_triton_cache")


@triton.jit
def _tiny_scale_kernel(x_ptr, y_ptr, block_size: tl.constexpr, scale: tl.constexpr):
    offsets = tl.arange(0, block_size)
    tl.store(y_ptr + offsets, tl.load(x_ptr + offsets) * scale)


def _source(*, scale: int = 2) -> ASTSource:
    return ASTSource(
        _tiny_scale_kernel,
        {"x_ptr": "*fp32", "y_ptr": "*fp32"},
        constexprs={"block_size": 32, "scale": scale},
    )


def test_tracking_manager_preserves_cache_hash_and_env_vars(monkeypatch, tmp_path: Path) -> None:
    ci_cache = _load_ci_triton_cache()
    target = GPUTarget("cuda", 120, 32)
    source = _source(scale=2)

    with monkeypatch.context() as base_env:
        base_env.delenv("TRITON_CACHE_MANAGER", raising=False)
        base_env.setenv("TRITON_CACHE_DIR", str(tmp_path / "baseline"))
        baseline_env_vars = get_cache_invalidating_env_vars()
        baseline_compiled = triton.compile(source, target=target, options={"num_warps": 4})

    tracked_dir = tmp_path / "tracked"
    used_dir = tmp_path / "used"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tracked_dir))
    monkeypatch.setenv("TRITON_CACHE_MANAGER", "ci_triton_cache:TrackingFileCacheManager")
    monkeypatch.setenv(ci_cache.USED_KEYS_DIR_ENV, str(used_dir))
    monkeypatch.setenv(ci_cache.TRACKED_CACHE_DIR_ENV, str(tracked_dir))

    assert get_cache_invalidating_env_vars() == baseline_env_vars
    tracked_compiled = triton.compile(source, target=target, options={"num_warps": 4})
    assert tracked_compiled.hash == baseline_compiled.hash


def _seed_stale_entries(cache_dir: Path) -> tuple[Path, Path, Path]:
    stale_triton_dir = cache_dir / "STALEENTRYAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    stale_triton_dir.mkdir()
    (stale_triton_dir / "old.cubin").write_bytes(b"stale-cubin")
    stale_sidecar_dir = cache_dir / ("0" * 64)
    stale_sidecar_dir.mkdir()
    (stale_sidecar_dir / _SPILL_STORES_SIDECAR).write_text("{}", encoding="utf-8")
    stale_file = cache_dir / "stray.tmp"
    stale_file.write_text("stray", encoding="utf-8")
    return stale_triton_dir, stale_sidecar_dir, stale_file


def test_tracking_manager_preserves_live_kernels_and_sidecars_and_prunes_stale(
    monkeypatch, tmp_path: Path
) -> None:
    ci_cache = _load_ci_triton_cache()
    cache_dir = tmp_path / "triton-cache"
    cold_used_dir = tmp_path / "cold-used-keys"
    warm_used_dir = tmp_path / "warm-used-keys"
    cache_dir.mkdir()
    cold_used_dir.mkdir()
    warm_used_dir.mkdir()
    stale_paths = _seed_stale_entries(cache_dir)

    target = GPUTarget("cuda", 120, 32)
    source = _source(scale=2)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("TRITON_CACHE_MANAGER", "ci_triton_cache:TrackingFileCacheManager")
    monkeypatch.setenv(ci_cache.USED_KEYS_DIR_ENV, str(cold_used_dir))
    monkeypatch.setenv(ci_cache.TRACKED_CACHE_DIR_ENV, str(cache_dir))

    compiled, spill_stores = compile_with_spill_stores(source, target, {"num_warps": 4})
    assert spill_stores == 0
    assert (cache_dir / compiled.hash / _SPILL_STORES_SIDECAR).is_file()

    # Simulate a second warm-only run restoring the already-populated cache.
    monkeypatch.setenv(ci_cache.USED_KEYS_DIR_ENV, str(warm_used_dir))
    events: list[bool] = []
    with triton.knobs.compilation.scope():
        triton.knobs.compilation.listener = lambda **kwargs: events.append(
            bool(kwargs["cache_hit"])
        )
        warm_compiled, warm_spills = compile_with_spill_stores(source, target, {"num_warps": 4})
    assert events == [True]
    assert warm_compiled.hash == compiled.hash
    assert warm_spills == 0

    stats = ci_cache.prune_cache(cache_dir, warm_used_dir)
    assert not stats.skipped
    assert (stats.recorded_keys, stats.kept_entries, stats.removed_entries) == (1, 2, 3)
    assert all(not path.exists() for path in stale_paths)

    # Post-prune warm repeat with default FileCacheManager hits both binary and sidecar.
    monkeypatch.delenv("TRITON_CACHE_MANAGER")
    events.clear()

    def _forbid_subprocess(*args, **kwargs):
        raise AssertionError("post-prune warm hit must not invoke ptxas")

    with triton.knobs.compilation.scope(), monkeypatch.context() as patched:
        patched.setattr(subprocess, "run", _forbid_subprocess)
        triton.knobs.compilation.listener = lambda **kwargs: events.append(
            bool(kwargs["cache_hit"])
        )
        post_compiled, post_spills = compile_with_spill_stores(source, target, {"num_warps": 4})
    assert events == [True]
    assert post_compiled.hash == compiled.hash
    assert post_spills == 0


def test_tracking_manager_records_child_subprocess_and_ignores_other_cache_dirs(
    monkeypatch, tmp_path: Path
) -> None:
    ci_cache = _load_ci_triton_cache()
    tracked_cache = tmp_path / "tracked-cache"
    other_cache = tmp_path / "other-cache"
    used_dir = tmp_path / "used-keys"
    tracked_cache.mkdir()
    other_cache.mkdir()
    used_dir.mkdir()

    # Compilations targeting a different TRITON_CACHE_DIR must not pollute used_dir.
    monkeypatch.setenv("TRITON_CACHE_MANAGER", "ci_triton_cache:TrackingFileCacheManager")
    monkeypatch.setenv(ci_cache.USED_KEYS_DIR_ENV, str(used_dir))
    monkeypatch.setenv(ci_cache.TRACKED_CACHE_DIR_ENV, str(tracked_cache))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(other_cache))
    triton.compile(_source(scale=3), target=GPUTarget("cuda", 120, 32), options={"num_warps": 4})
    assert list(used_dir.iterdir()) == []

    # A child subprocess inheriting CI env vars records its compiled key in used_dir.
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_SCRIPTS_DIR}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(_SCRIPTS_DIR)
    )
    env["TRITON_CACHE_DIR"] = str(tracked_cache)
    script = """
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

@triton.jit
def _k(x_ptr, y_ptr, n: tl.constexpr):
    off = tl.arange(0, n)
    tl.store(y_ptr + off, tl.load(x_ptr + off) + 1.0)

src = ASTSource(_k, {"x_ptr": "*fp32", "y_ptr": "*fp32"}, constexprs={"n": 32})
triton.compile(src, target=GPUTarget("cuda", 120, 32), options={"num_warps": 4})
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    recorded = [entry.name for entry in used_dir.iterdir() if entry.is_file()]
    assert len(recorded) == 1
    assert (tracked_cache / recorded[0]).is_dir()


def test_prune_skips_safely_when_no_keys_recorded(tmp_path: Path, capsys) -> None:
    ci_cache = _load_ci_triton_cache()
    cache_dir = tmp_path / "triton-cache"
    used_dir = tmp_path / "empty-used-keys"
    existing = cache_dir / "KEEPME"
    existing.mkdir(parents=True)
    (existing / "kernel.cubin").write_bytes(b"keep")
    used_dir.mkdir()

    rc = ci_cache.main(["prune", str(cache_dir), str(used_dir)])
    captured = capsys.readouterr()

    assert rc == 0
    assert "::warning::" in captured.out
    assert (existing / "kernel.cubin").is_file()
