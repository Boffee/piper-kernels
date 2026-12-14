"""Device ownership for host-side accelerator probing and kernel execution.

Capabilities belong to the requested device. Each host launcher establishes
that device for Triton, which reads its device and stream from runtime state.
The framework context restores the caller's device, including on exceptions;
it leaves each device's current stream unchanged.
"""

import os
import re
import threading
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch
import triton
import triton.runtime

from piper_kernels._triton.targets import AcceleratorTarget, device_sm_count

_LOAD_LOCKS_GUARD = threading.Lock()
_DEVICE_LOAD_LOCKS: dict[int, threading.Lock] = {}
_LOADED_KERNELS: set[tuple[object, ...]] = set()


def _device_load_lock(device_index: int) -> threading.Lock:
    lock = _DEVICE_LOAD_LOCKS.get(device_index)
    if lock is not None:
        return lock
    with _LOAD_LOCKS_GUARD:
        return _DEVICE_LOAD_LOCKS.setdefault(device_index, threading.Lock())


def cdiv(numerator: int, denominator: int) -> int:
    """Return ceiling integer division ``ceil(numerator / denominator)``."""
    return (numerator + denominator - 1) // denominator


def parse_triton_version(version: str) -> tuple[int, int]:
    """Parse ``(major, minor)`` from a Triton version string (e.g. ``'3.9.0+git'``)."""
    parts = [int(part) for part in re.findall(r"\d+", version)[:2]]
    if not parts:
        return (0, 0)
    if len(parts) == 1:
        return (parts[0], 0)
    return (parts[0], parts[1])


def triton_version() -> tuple[int, int]:
    """Return the installed Triton ``(major, minor)`` version tuple."""
    return parse_triton_version(triton.__version__)


def device_context(device: torch.device) -> AbstractContextManager[object]:
    """Use the framework's device guard without naming a vendor."""
    if device.type in ("cpu", "meta"):
        return nullcontext()
    device_module = torch.get_device_module(device)
    guard = getattr(device_module, "device", None)
    if guard is None:
        raise RuntimeError(f"No device context is available for {device.type}")
    return guard(device)


def supports_device(device: torch.device) -> bool:
    """Probe whether ``device`` is a supported canonical GPU with an active Triton driver."""
    if device.type in ("cpu", "meta"):
        return False
    try:
        active = triton.runtime.driver.active
        if getattr(active.get_active_torch_device(), "type", None) != device.type:
            return False
        with device_context(device):
            active_device = active.get_active_torch_device()
            if device.index is not None and getattr(active_device, "index", None) != device.index:
                return False
            return AcceleratorTarget.from_compiler_target(active.get_current_target()).is_supported
    except RuntimeError, AttributeError, TypeError:
        # Only probing can fail closed. Never catch/retry a kernel failure after
        # an in-place operation may already have mutated its output.
        return False


def launch_serialized_kernel(
    kernel: Any,  # noqa: ANN401
    *,
    device: torch.device,
    grid: tuple[int, ...],
    args: tuple[object, ...],
    constexprs: dict[str, object],
    num_warps: int,
    warmup_only: bool = False,
) -> None:
    """Compile/load once per device under a lock, then launch on ``device``.

    NVIDIA's ``cuModuleLoadData`` synchronizes the entire CUDA context across streams,
    and Triton's ``JITFunction.run`` does not lock cold compile/module-load calls.
    Serializing cold ``warmup`` + handle initialization per device guarantees that
    concurrent same-device streams never load a module while a peer kernel is already
    spinning in ``tl.atomic_poll``.
    """
    ptr_dtypes = tuple(
        arg.dtype if isinstance(arg, torch.Tensor) else arg
        for arg in args
        if isinstance(arg, (torch.Tensor, torch.dtype))
    )
    with device_context(device):
        dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
        key = (
            os.getpid(),
            dev_idx,
            id(kernel),
            ptr_dtypes,
            tuple(sorted(constexprs.items())),
            num_warps,
        )
        if key not in _LOADED_KERNELS:
            with _device_load_lock(dev_idx):
                if key not in _LOADED_KERNELS:
                    compiled = kernel.warmup(*args, grid=grid, num_warps=num_warps, **constexprs)
                    if compiled is not None:
                        _ = compiled.run  # Force _init_handles() -> load_binary without launching.
                        _LOADED_KERNELS.add(key)
        if not warmup_only:
            kernel[grid](*args, num_warps=num_warps, **constexprs)


__all__ = [
    "cdiv",
    "device_context",
    "device_sm_count",
    "launch_serialized_kernel",
    "parse_triton_version",
    "supports_device",
    "triton_version",
]
