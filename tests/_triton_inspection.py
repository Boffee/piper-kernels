"""Minimal Triton compiled-artifact lookup and launch-capture helpers for tests."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any


@contextmanager
def capture_triton_launch_metadata() -> Iterator[list[dict[str, Any]]]:
    """Record every Triton kernel launch's metadata dict via ``launch_enter_hook``."""
    import triton  # noqa: PLC0415 - keep importable without eager Triton import

    records: list[dict[str, Any]] = []

    def _on_launch(metadata: Any) -> None:
        get_fn = getattr(metadata, "get", None)
        data = get_fn() if callable(get_fn) else metadata
        if isinstance(data, Mapping):
            records.append(dict(data))

    triton.knobs.runtime.launch_enter_hook.add(_on_launch)
    try:
        yield records
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_on_launch)


@contextmanager
def capture_triton_launches() -> Iterator[list[str]]:
    """Record every launched Triton kernel's name via ``launch_enter_hook``."""
    import triton  # noqa: PLC0415 - keep importable without eager Triton import

    names: list[str] = []

    def _on_launch(metadata: Any) -> None:
        get_fn = getattr(metadata, "get", None)
        data = get_fn() if callable(get_fn) else metadata
        if isinstance(data, Mapping) and "name" in data:
            names.append(str(data["name"]))

    triton.knobs.runtime.launch_enter_hook.add(_on_launch)
    try:
        yield names
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_on_launch)


def record_triton_launches[T](fn: Callable[[], T]) -> tuple[T, list[str]]:
    """Run ``fn()`` and return ``(result, launched_kernel_names)``."""
    with capture_triton_launches() as launched:
        result = fn()
    return result, launched


def compiled_artifact(
    jit_kernel: object,
    artifact: str,
    *,
    specialization_index: int | None = None,
) -> str | bytes:
    """Return one TTIR/TTGIR/LLVM/PTX/cubin artifact from a compiled Triton JIT cache."""
    device_caches = getattr(jit_kernel, "device_caches", None)
    if not isinstance(device_caches, Mapping):
        raise RuntimeError("JIT object does not expose Triton's device_caches mapping")

    specializations: list[object] = []
    for _device_index, device_cache in sorted(device_caches.items()):
        if not isinstance(device_cache, tuple) or not device_cache:
            raise RuntimeError("unsupported Triton device_cache layout")
        kernel_cache = device_cache[0]
        if not isinstance(kernel_cache, Mapping):
            raise RuntimeError("Triton compiled-specialization cache is not a mapping")
        specializations.extend(
            compiled
            for _key, compiled in sorted(kernel_cache.items(), key=lambda item: str(item[0]))
        )
    if not specializations:
        raise RuntimeError("no compiled Triton specializations found")

    if specialization_index is None:
        if len(specializations) != 1:
            raise RuntimeError(
                f"expected one compiled specialization, found {len(specializations)}; "
                "select specialization_index explicitly"
            )
        specialization_index = 0
    compiled = specializations[specialization_index]
    assembly = getattr(compiled, "asm", None)
    if not isinstance(assembly, Mapping):
        raise RuntimeError("compiled Triton kernel does not expose an asm mapping")
    value = assembly.get(artifact)
    if not isinstance(value, (str, bytes)):
        available = ", ".join(sorted(assembly)) or "none"
        raise RuntimeError(
            f"compiled specialization has no {artifact!r} artifact; available: {available}"
        )
    return value
