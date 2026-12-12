"""Repository-wide pytest configuration."""

import hashlib
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from filelock import FileLock

# Small CPU references benefit from process parallelism, not a full thread pool
# per xdist worker. Set defaults before importing torch and inherit them in child
# processes; explicit caller settings still take precedence.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", os.environ["OMP_NUM_THREADS"])
# Each xdist worker already provides process-level parallelism; letting each
# worker spawn Inductor's default multi-process compile pool forks dozens of
# redundant children per worker and slows down GPU test runs.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

_CUSTOM_OP_DEF_RE = re.compile(r"\n[ \t]*def ")
_DEF_HEADER_END_RE = re.compile(r":(?:[ \t]*#[^\n]*)?\n")
_SCOPED_IND_DIR_RE = re.compile(r"^piper-[0-9a-f]{12}$")


def custom_op_schema_digest(src_root: Path | None = None) -> str:
    """Hash custom_op registrations/signatures so schema changes never hit stale FX caches."""
    root = (
        src_root
        if src_root is not None
        else Path(__file__).resolve().parents[1] / "src" / "piper_kernels"
    )
    hasher = hashlib.sha256()
    if root.is_dir():
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            try:
                raw = path.read_bytes()
            except OSError:
                continue
            if b"custom_op(" not in raw:
                continue
            text = raw.decode("utf-8", errors="replace")
            idx = 0
            while True:
                pos = text.find("custom_op(", idx)
                if pos == -1:
                    break
                start = text.rfind("\n", 0, pos) + 1
                def_match = _CUSTOM_OP_DEF_RE.search(text, pos)
                if def_match is None:
                    break
                end_match = _DEF_HEADER_END_RE.search(text, def_match.end())
                if end_match is None:
                    break
                hasher.update(text[start : end_match.start() + 1].encode("utf-8"))
                hasher.update(b"\0")
                idx = end_match.end()
    return hasher.hexdigest()[:12]


def configure_inductor_cache_dir(*, digest: str | None = None) -> None:
    """Keep pytest Inductor caches on disk, scoped by custom_op schema digest."""
    configured = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if configured:
        base_dir = Path(configured)
    elif sys.platform == "linux":
        xdg_cache = os.environ.get("XDG_CACHE_HOME")
        cache_root = Path(xdg_cache) if xdg_cache else Path.home() / ".cache"
        base_dir = cache_root / "torch" / "inductor"
    else:
        return
    if _SCOPED_IND_DIR_RE.match(base_dir.name):
        base_dir = base_dir.parent
    resolved_digest = digest if digest is not None else custom_op_schema_digest()
    cache_dir = base_dir / f"piper-{resolved_digest}"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir)


configure_inductor_cache_dir()


@pytest.hookimpl(tryfirst=True, optionalhook=True)
def pytest_xdist_auto_num_workers(config: pytest.Config) -> int | None:
    """Bound ``-n auto`` by what actually speeds the suite up.

    Past about 16 workers, worker start-up and memory outweigh parallelism: a
    48-worker CPU-only run was slower than 16 workers while using 2.6 times the
    RAM. Workers that run GPU tests also share one device: on an RTX 5090, 8
    workers peak near 19 GiB and 16 near 27 GiB, so runs with a visible
    accelerator default to 8. Set ``PYTEST_XDIST_AUTO_NUM_WORKERS`` to override,
    for example for a larger or smaller device.
    """
    if config.option.collectonly:
        return 0  # Collection gains nothing from workers that each import PyTorch.
    if os.environ.get("PYTEST_XDIST_AUTO_NUM_WORKERS"):
        return None  # xdist's own hook honors the explicit override.
    cores = os.process_cpu_count() or 1
    return min(cores, 8 if _accelerator_visible() else 16)


def _accelerator_visible() -> bool:
    """Match the tests' own GPU gate, which also covers ROCm and hidden devices."""
    # CI and the pre-commit hook hide CUDA this way; skip importing torch for them.
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return False
    import torch  # noqa: PLC0415 - deferred so the hidden-CUDA path stays light.

    return torch.cuda.is_available()


@pytest.fixture
def large_device_memory(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Run tests that need gigabytes of device memory one at a time.

    Such tests check free device memory and then allocate. On different xdist
    workers, two of them could both pass the check and then run out of memory
    together. Every worker's base temporary directory shares one parent, which
    scopes the lock to the test session. Each test returns its worker's cached
    device memory before releasing the lock: no other process can use memory
    that a worker's caching allocator keeps reserved.
    """
    with FileLock(tmp_path_factory.getbasetemp().parent / "large_device_memory.lock"):
        yield
        import torch  # noqa: PLC0415 - deferred like _accelerator_visible's import.

        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
