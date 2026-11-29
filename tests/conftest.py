"""Repository-wide pytest configuration."""

import os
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


def _default_inductor_cache_dir() -> None:
    """Keep Linux pytest Inductor caches on disk instead of tmpfs /tmp."""
    if sys.platform != "linux" or os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
        return
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    cache_root = Path(xdg_cache) if xdg_cache else Path.home() / ".cache"
    cache_dir = cache_root / "torch" / "inductor"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir)


_default_inductor_cache_dir()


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
