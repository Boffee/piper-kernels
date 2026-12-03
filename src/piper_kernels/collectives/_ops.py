"""Boundary validation and host launchers for GPU-driven Triton collective operators."""

from __future__ import annotations

import torch
from torch._subclasses.fake_tensor import FakeTensor

from ._mailbox import CollectiveMailbox, _require_int

_SUPPORTED_REDUCE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_mailbox(mailbox: object) -> CollectiveMailbox:
    if not isinstance(mailbox, CollectiveMailbox):
        raise TypeError(f"mailbox must be a CollectiveMailbox, got {type(mailbox).__name__}")
    return mailbox


def _resolve_timeout_ns(mailbox: CollectiveMailbox, timeout_ns: int | None) -> int:
    if timeout_ns is None:
        return mailbox.timeout_ns
    return _require_int(timeout_ns, name="timeout_ns", minimum=0)


def _validate_tensor_arg(
    tensor: object,
    *,
    name: str,
    device: torch.device,
    supported_dtypes: tuple[torch.dtype, ...],
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.layout is not torch.strided:
        raise ValueError(f"{name} must use strided layout")
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError(f"{name} must not use negated or conjugated views")
    if torch.is_grad_enabled() and tensor.requires_grad:
        raise RuntimeError(
            "piper_kernels.collectives does not support autograd; wrap calls in inference_mode()"
        )
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in supported_dtypes:
        raise ValueError(f"{name} dtype must be one of {supported_dtypes}, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return tensor


def _tensors_partially_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True when two contiguous tensors overlap without being identical spans."""
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    if isinstance(a, FakeTensor) or isinstance(b, FakeTensor) or a.device.type == "meta":
        return False
    pa = a.untyped_storage().data_ptr()
    pb = b.untyped_storage().data_ptr()
    if pa == 0 or pb == 0 or pa != pb:
        return False
    a_start = a.storage_offset() * a.element_size()
    b_start = b.storage_offset() * b.element_size()
    a_end = a_start + a.numel() * a.element_size()
    b_end = b_start + b.numel() * b.element_size()
    if a_start == b_start and a_end == b_end:
        return False
    return bool(a_start < b_end and b_start < a_end)


def all_reduce(
    tensor: torch.Tensor,
    mailbox: CollectiveMailbox,
    *,
    out: torch.Tensor | None = None,
    timeout_ns: int | None = None,
) -> torch.Tensor:
    """Compute an FP32-accumulated SUM all-reduce across ranks via ``mailbox``.

    Supports ``float16``, ``bfloat16``, and ``float32`` contiguous GPU tensors of
    arbitrary size (single-chunk register-resident path for decode payloads, automatic
    multi-chunk streaming for larger tensors). In-place execution (``out is tensor``)
    is supported; partial aliasing between ``tensor`` and ``out`` is rejected before
    launch.

    On a peer timeout, any timed-out block skips writing its slice to ``out`` and
    latches the failing monotonic step into ``mailbox.status`` (leaving ``out``
    untouched when a peer never enters the collective). If a peer stalls mid-launch
    or during a multi-chunk transfer, blocks or chunks whose peer handshake already
    completed may have written their slices to ``out``, so callers must treat ``out``
    contents as unspecified once ``mailbox.status != 0``. Subsequent launches on the
    same mailbox short-circuit immediately so captured CUDA/HIP Graphs exit safely
    without triggering driver timeouts. Zero-element tensors return immediately
    without synchronizing peers or advancing ``mailbox.state``.
    """
    mb = _validate_mailbox(mailbox)
    resolved_timeout = _resolve_timeout_ns(mb, timeout_ns)
    inp = _validate_tensor_arg(
        tensor,
        name="tensor",
        device=mb.device,
        supported_dtypes=_SUPPORTED_REDUCE_DTYPES,
    )

    if out is not None:
        result = _validate_tensor_arg(
            out,
            name="out",
            device=mb.device,
            supported_dtypes=(inp.dtype,),
        )
        if tuple(result.shape) != tuple(inp.shape):
            raise ValueError(f"out must have shape {tuple(inp.shape)}, got {tuple(result.shape)}")
        if _tensors_partially_overlap(inp, result):
            raise ValueError(
                "out must either be disjoint from tensor or match its exact storage span"
            )
        if result.is_inference() and not torch.is_inference_mode_enabled():
            raise RuntimeError("Cannot mutate an inference tensor outside InferenceMode")
        if result._is_view() and torch.is_inference_mode_enabled() and not result.is_inference():
            raise RuntimeError("Cannot mutate a non-inference tensor view in inference_mode")
    else:
        result = torch.empty_like(inp)

    if inp.numel() == 0:
        return result

    from .triton import launch_all_reduce  # noqa: PLC0415 - keep package import Triton-free

    launch_all_reduce(
        inp,
        result,
        mb.data_ptrs,
        mb.flag_ptrs,
        mb.state,
        rank=mb.rank,
        world_size=mb.world_size,
        slot_bytes=mb.specs.slot_bytes,
        num_slots=mb.specs.num_slots,
        flag_row_stride=mb.specs.flag_row_stride,
        max_blocks=mb.specs.max_blocks,
        is_p2p_push=mb.transport == "p2p_push",
        timeout_ns=resolved_timeout,
    )
    if out is not None:
        torch.autograd.graph.increment_version(result)
    return result


def barrier(
    mailbox: CollectiveMailbox,
    *,
    timeout_ns: int | None = None,
) -> None:
    """Execute a zero-payload GPU-driven barrier across all ranks sharing ``mailbox``.

    Advances ``mailbox.state[0]`` by 1 on success, or latches the timed-out step into
    ``mailbox.status`` on timeout. Capturable in CUDA/HIP Graphs.
    """
    mb = _validate_mailbox(mailbox)
    resolved_timeout = _resolve_timeout_ns(mb, timeout_ns)

    from .triton import launch_barrier  # noqa: PLC0415 - keep package import Triton-free

    launch_barrier(
        mb.flag_ptrs,
        mb.state,
        device=mb.device,
        rank=mb.rank,
        world_size=mb.world_size,
        num_slots=mb.specs.num_slots,
        flag_row_stride=mb.specs.flag_row_stride,
        is_p2p_push=mb.transport == "p2p_push",
        timeout_ns=resolved_timeout,
    )
