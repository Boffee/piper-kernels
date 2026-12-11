"""Device ownership for host-side accelerator probing and kernel execution.

Capabilities belong to the requested device. Each host launcher establishes
that device for Triton, which reads its device and stream from runtime state.
The framework context restores the caller's device, including on exceptions;
it leaves each device's current stream unchanged.
"""

import re
from contextlib import AbstractContextManager, nullcontext

import torch
import triton
import triton.runtime

_SM_COUNT_CACHE: dict[int, int] = {}


def device_sm_count(device: torch.device | int) -> int:
    """Return cached multiprocessor count for a CUDA/ROCm device, or ``0`` if unavailable."""
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return 0
        if device.index is not None:
            device_index = int(device.index)
        elif not torch.cuda.is_available():
            return 0
        else:
            device_index = torch.cuda.current_device()
    else:
        device_index = int(device)
    cached = _SM_COUNT_CACHE.get(device_index)
    if cached is not None:
        return cached
    if not torch.cuda.is_available():
        return 0
    count = getattr(torch.cuda.get_device_properties(device_index), "multi_processor_count", None)
    if type(count) is not int or count <= 0:
        return 0
    _SM_COUNT_CACHE[device_index] = count
    return count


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
    """Probe the requested Triton device, independently of the caller's current GPU."""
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
            target = active.get_current_target()
            backend = getattr(target, "backend", None)
            architecture = getattr(target, "arch", None)
            # Compiler baseline, independent of any tuned matrix-operation policy.
            return isinstance(backend, str) and (
                backend != "cuda" or (isinstance(architecture, int) and architecture >= 70)
            )
    except RuntimeError, AttributeError:
        # Only probing can fail closed. Never catch/retry a kernel failure after
        # an in-place operation may already have mutated its output.
        return False
