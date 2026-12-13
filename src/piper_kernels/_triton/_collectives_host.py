"""Host serialized kernel loader and fused row-all-reduce predicate for collectives."""

# Triton JITFunction warmup/grid launches pass constexprs and num_warps dynamically.
# pyright: reportAttributeAccessIssue=false, reportIndexIssue=false

from __future__ import annotations

import os
import threading

import torch

from .runtime import device_context

_FUSED_ROW_MAX_WIDTH = 8192

_LOAD_LOCKS_GUARD = threading.Lock()
_DEVICE_LOAD_LOCKS: dict[int, threading.Lock] = {}
_LOADED_KERNELS: set[tuple[object, ...]] = set()


def _device_load_lock(device_index: int) -> threading.Lock:
    lock = _DEVICE_LOAD_LOCKS.get(device_index)
    if lock is not None:
        return lock
    with _LOAD_LOCKS_GUARD:
        return _DEVICE_LOAD_LOCKS.setdefault(device_index, threading.Lock())


def _launch_kernel(
    kernel: object,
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


def _cdiv(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def can_fuse_all_reduce_rows(
    rows: int,
    row_width: int,
    elem_bytes: int,
    *,
    slot_bytes: int,
    max_blocks: int,
) -> bool:
    """Return whether a ``[rows, row_width]`` payload fits the 1-CTA-per-row fused path."""
    if rows <= 0 or row_width <= 0 or rows > max_blocks or row_width > _FUSED_ROW_MAX_WIDTH:
        return False
    vec_elems = 16 // elem_bytes
    row_stride_slot = _cdiv(row_width, vec_elems) * vec_elems
    return rows * row_stride_slot * elem_bytes <= slot_bytes


__all__ = [
    "_cdiv",
    "_launch_kernel",
    "can_fuse_all_reduce_rows",
]
