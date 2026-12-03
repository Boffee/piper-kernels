"""Boundary validation and host launchers for GPU-driven Triton collective operators."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch._subclasses.fake_tensor import FakeTensor

from ._mailbox import CollectiveMailbox, _require_int

_SUPPORTED_REDUCE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SUPPORTED_COPY_ELEMENT_SIZES = (1, 2, 4, 8)


def _validate_mailbox(mailbox: object) -> CollectiveMailbox:
    if not isinstance(mailbox, CollectiveMailbox):
        raise TypeError(f"mailbox must be a CollectiveMailbox, got {type(mailbox).__name__}")
    return mailbox


def _resolve_timeout_ns(mailbox: CollectiveMailbox, timeout_ns: int | None) -> int:
    if timeout_ns is None:
        return mailbox.timeout_ns
    return _require_int(timeout_ns, name="timeout_ns", minimum=0)


def _normalize_dim(dim: object, ndim: int) -> int:
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise TypeError(f"dim must be an integer, got {type(dim).__name__}")
    if ndim < 1:
        raise ValueError("tensor must have at least 1 dimension")
    if not (-ndim <= dim < ndim):
        raise ValueError(f"dim {dim} out of range for {ndim}-D tensor")
    return dim % ndim


def _validate_tensor_arg(
    tensor: object,
    *,
    name: str,
    device: torch.device,
    supported_dtypes: tuple[torch.dtype, ...] | None,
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
    if supported_dtypes is not None:
        if tensor.dtype not in supported_dtypes:
            raise ValueError(f"{name} dtype must be one of {supported_dtypes}, got {tensor.dtype}")
    elif (
        tensor.is_complex()
        or tensor.is_quantized
        or tensor.element_size() not in _SUPPORTED_COPY_ELEMENT_SIZES
    ):
        raise ValueError(
            f"{name} dtype {tensor.dtype} is not supported for byte-copy collectives "
            f"(requires non-complex, non-quantized dtype with element size in "
            f"{_SUPPORTED_COPY_ELEMENT_SIZES})"
        )
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return tensor


def _validate_out_arg(
    out: object,
    *,
    device: torch.device,
    expected_shape: tuple[int, ...],
    expected_dtype: torch.dtype,
) -> torch.Tensor:
    result = _validate_tensor_arg(
        out,
        name="out",
        device=device,
        supported_dtypes=(expected_dtype,),
    )
    if tuple(result.shape) != expected_shape:
        raise ValueError(f"out must have shape {expected_shape}, got {tuple(result.shape)}")
    if result.is_inference() and not torch.is_inference_mode_enabled():
        raise RuntimeError("Cannot mutate an inference tensor outside InferenceMode")
    if result._is_view() and torch.is_inference_mode_enabled() and not result.is_inference():
        raise RuntimeError("Cannot mutate a non-inference tensor view in inference_mode")
    return result


def _storage_byte_span(tensor: torch.Tensor) -> tuple[int, int, int] | None:
    """Return ``(storage_ptr, start_byte, end_byte)`` or ``None`` if empty/fake/meta."""
    if tensor.numel() == 0 or isinstance(tensor, FakeTensor) or tensor.device.type == "meta":
        return None
    ptr = tensor.untyped_storage().data_ptr()
    if ptr == 0:
        return None
    start = int(tensor.storage_offset()) * tensor.element_size()
    end = start + int(tensor.numel()) * tensor.element_size()
    return ptr, start, end


def _spans_overlap(a: tuple[int, int, int] | None, b: tuple[int, int, int] | None) -> bool:
    if a is None or b is None or a[0] != b[0]:
        return False
    return bool(a[1] < b[2] and b[1] < a[2])


def _tensors_exact_span(a: torch.Tensor, b: torch.Tensor) -> bool:
    span_a = _storage_byte_span(a)
    span_b = _storage_byte_span(b)
    return span_a is not None and span_a == span_b


def _check_disjoint_or_exact(inp: torch.Tensor, out: torch.Tensor) -> bool:
    """Validate ``out`` is disjoint from or identical in storage span to ``inp``.

    Returns True when ``out`` matches ``inp``'s exact byte span (in-place).
    """
    span_in = _storage_byte_span(inp)
    span_out = _storage_byte_span(out)
    if not _spans_overlap(span_in, span_out):
        return False
    if span_in == span_out:
        return True
    raise ValueError("out must either be disjoint from tensor or match its exact storage span")


def _check_shard_aliasing(
    *,
    full: torch.Tensor,
    shard: torch.Tensor,
    rank: int,
    shard_bytes: int,
    outer: int,
    message: str,
) -> bool:
    """Validate ``shard`` is disjoint from ``full`` or matches ``full``'s ``rank``-th shard.

    Returns True when ``shard`` occupies ``full``'s exact ``rank``-th contiguous shard.
    """
    span_full = _storage_byte_span(full)
    span_shard = _storage_byte_span(shard)
    if span_full is None or span_shard is None or not _spans_overlap(span_full, span_shard):
        return False
    if outer == 1:
        expected_start = span_full[1] + rank * shard_bytes
        if span_shard[1] == expected_start and span_shard[2] == expected_start + shard_bytes:
            return True
    raise ValueError(message)


def _validate_splits(
    splits: object,
    *,
    name: str,
    world_size: int,
) -> list[int]:
    if not isinstance(splits, Sequence) or isinstance(splits, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of {world_size} non-negative ints")
    if len(splits) != world_size:
        raise ValueError(f"{name} must have length {world_size}, got {len(splits)}")
    return [_require_int(s, name=f"{name}[{i}]", minimum=0) for i, s in enumerate(splits)]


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
        result = _validate_out_arg(
            out,
            device=mb.device,
            expected_shape=tuple(inp.shape),
            expected_dtype=inp.dtype,
        )
        _check_disjoint_or_exact(inp, result)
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


def reduce_scatter(
    tensor: torch.Tensor,
    mailbox: CollectiveMailbox,
    *,
    dim: int = 0,
    out: torch.Tensor | None = None,
    timeout_ns: int | None = None,
) -> torch.Tensor:
    """Compute an FP32-accumulated SUM reduce-scatter along ``dim`` via ``mailbox``.

    Splits ``tensor`` evenly along ``dim`` across ``mailbox.world_size`` ranks and
    reduces shard ``mailbox.rank`` in canonical rank order ``0..world_size-1``.
    Supports ``float16``, ``bfloat16``, and ``float32`` contiguous GPU tensors of
    arbitrary size with automatic multi-chunk streaming. When ``prod(shape[:dim]) == 1``
    (including ``dim=0`` and single-row ``dim=-1``), ``out`` may either be disjoint
    from ``tensor`` or alias ``tensor``'s own ``mailbox.rank``-th shard; any other
    overlap is rejected before launch.

    Timeout/poison-latch and zero-element semantics match :func:`all_reduce`.
    """
    mb = _validate_mailbox(mailbox)
    resolved_timeout = _resolve_timeout_ns(mb, timeout_ns)
    inp = _validate_tensor_arg(
        tensor,
        name="tensor",
        device=mb.device,
        supported_dtypes=_SUPPORTED_REDUCE_DTYPES,
    )
    resolved_dim = _normalize_dim(dim, inp.ndim)
    if inp.shape[resolved_dim] % mb.world_size != 0:
        raise ValueError(
            f"tensor.shape[{resolved_dim}] ({inp.shape[resolved_dim]}) must be divisible "
            f"by world_size ({mb.world_size})"
        )

    out_shape_list = list(inp.shape)
    out_shape_list[resolved_dim] //= mb.world_size
    out_shape = tuple(out_shape_list)
    outer = math.prod(inp.shape[:resolved_dim])
    inner = out_shape[resolved_dim] * math.prod(inp.shape[resolved_dim + 1 :])

    if out is not None:
        result = _validate_out_arg(
            out,
            device=mb.device,
            expected_shape=out_shape,
            expected_dtype=inp.dtype,
        )
        _check_shard_aliasing(
            full=inp,
            shard=result,
            rank=mb.rank,
            shard_bytes=result.numel() * result.element_size(),
            outer=outer,
            message=(
                "out must either be disjoint from tensor or match tensor's own rank shard "
                "when prod(shape[:dim]) == 1"
            ),
        )
    else:
        result = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    if result.numel() == 0:
        return result

    from .triton import launch_reduce_scatter  # noqa: PLC0415 - keep package import Triton-free

    launch_reduce_scatter(
        inp,
        result,
        mb.data_ptrs,
        mb.flag_ptrs,
        mb.state,
        outer=outer,
        inner=inner,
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


def all_gather(
    tensor: torch.Tensor,
    mailbox: CollectiveMailbox,
    *,
    dim: int = 0,
    out: torch.Tensor | None = None,
    timeout_ns: int | None = None,
) -> torch.Tensor:
    """Gather contiguous tensors from all ranks and concatenate along ``dim``.

    Supports all non-complex, non-quantized contiguous strided GPU dtypes with element
    sizes in ``(1, 2, 4, 8)`` (including ``bool``, ``int8``/``uint8``/``fp8``,
    ``fp16``/``bf16``, ``fp32``/``int32``, and ``fp64``/``int64``) with automatic
    multi-chunk streaming. When ``prod(shape[:dim]) == 1``, ``tensor`` may alias
    ``out``'s ``mailbox.rank``-th shard in place (skipping the local self-copy); any
    other overlap is rejected before launch.

    Timeout/poison-latch and zero-element semantics match :func:`all_reduce`.
    """
    mb = _validate_mailbox(mailbox)
    resolved_timeout = _resolve_timeout_ns(mb, timeout_ns)
    inp = _validate_tensor_arg(
        tensor,
        name="tensor",
        device=mb.device,
        supported_dtypes=None,
    )
    resolved_dim = _normalize_dim(dim, inp.ndim)

    out_shape_list = list(inp.shape)
    out_shape_list[resolved_dim] *= mb.world_size
    out_shape = tuple(out_shape_list)
    outer = math.prod(inp.shape[:resolved_dim])
    inner_bytes = math.prod(inp.shape[resolved_dim:]) * inp.element_size()
    skip_self_copy = False

    if out is not None:
        result = _validate_out_arg(
            out,
            device=mb.device,
            expected_shape=out_shape,
            expected_dtype=inp.dtype,
        )
        skip_self_copy = _check_shard_aliasing(
            full=result,
            shard=inp,
            rank=mb.rank,
            shard_bytes=inp.numel() * inp.element_size(),
            outer=outer,
            message=(
                "out must either be disjoint from tensor or contain tensor at out's own "
                "rank shard when prod(shape[:dim]) == 1"
            ),
        )
    else:
        result = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    if inp.numel() == 0:
        return result

    from .triton import launch_all_gather  # noqa: PLC0415 - keep package import Triton-free

    launch_all_gather(
        inp,
        result,
        mb.data_ptrs,
        mb.flag_ptrs,
        mb.state,
        outer=outer,
        inner_bytes=inner_bytes,
        skip_self_copy=skip_self_copy,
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


def broadcast(
    tensor: torch.Tensor,
    mailbox: CollectiveMailbox,
    *,
    src: int = 0,
    out: torch.Tensor | None = None,
    timeout_ns: int | None = None,
) -> torch.Tensor:
    """Broadcast rank ``src``'s contiguous tensor to all ranks sharing ``mailbox``.

    Supports all non-complex, non-quantized contiguous strided GPU dtypes with element
    sizes in ``(1, 2, 4, 8)`` and arbitrary shapes (including 0-D scalars). In-place
    execution (``out is tensor``) is supported; partial aliasing between ``tensor``
    and ``out`` is rejected before launch.

    Timeout/poison-latch and zero-element semantics match :func:`all_reduce`.
    """
    mb = _validate_mailbox(mailbox)
    resolved_src = _require_int(src, name="src", minimum=0, maximum=mb.world_size - 1)
    resolved_timeout = _resolve_timeout_ns(mb, timeout_ns)
    inp = _validate_tensor_arg(
        tensor,
        name="tensor",
        device=mb.device,
        supported_dtypes=None,
    )

    is_inplace = False
    if out is not None:
        result = _validate_out_arg(
            out,
            device=mb.device,
            expected_shape=tuple(inp.shape),
            expected_dtype=inp.dtype,
        )
        is_inplace = _check_disjoint_or_exact(inp, result)
    else:
        result = torch.empty_like(inp)

    if inp.numel() == 0:
        return result

    from .triton import launch_broadcast  # noqa: PLC0415 - keep package import Triton-free

    launch_broadcast(
        inp,
        result,
        mb.data_ptrs,
        mb.flag_ptrs,
        mb.state,
        src_rank=resolved_src,
        is_inplace=is_inplace,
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


def _resolve_all_to_all_splits(
    inp: torch.Tensor,
    out: object,
    *,
    input_split_sizes: Sequence[int] | None,
    output_split_sizes: Sequence[int] | None,
    world_size: int,
    rank: int,
) -> tuple[list[int], list[int]]:
    if input_split_sizes is None:
        if inp.shape[0] % world_size != 0:
            raise ValueError(
                f"tensor.shape[0] ({inp.shape[0]}) must be divisible by world_size "
                f"({world_size}) when input_split_sizes is None"
            )
        in_splits = [inp.shape[0] // world_size] * world_size
    else:
        in_splits = _validate_splits(
            input_split_sizes, name="input_split_sizes", world_size=world_size
        )
        if sum(in_splits) != inp.shape[0]:
            raise ValueError(
                f"sum(input_split_sizes) ({sum(in_splits)}) must equal tensor.shape[0] "
                f"({inp.shape[0]})"
            )

    if output_split_sizes is None:
        ref_rows = (
            out.shape[0]
            if (out is not None and isinstance(out, torch.Tensor) and out.ndim >= 1)
            else inp.shape[0]
        )
        ref_name = (
            "out"
            if (out is not None and isinstance(out, torch.Tensor) and out.ndim >= 1)
            else "tensor"
        )
        if ref_rows % world_size != 0:
            raise ValueError(
                f"{ref_name}.shape[0] ({ref_rows}) must be divisible by world_size "
                f"({world_size}) when output_split_sizes is None"
            )
        out_splits = [ref_rows // world_size] * world_size
    else:
        out_splits = _validate_splits(
            output_split_sizes, name="output_split_sizes", world_size=world_size
        )

    if in_splits[rank] != out_splits[rank]:
        raise ValueError(
            f"self split mismatch for rank {rank}: input_split_sizes[{rank}] "
            f"({in_splits[rank]}) != output_split_sizes[{rank}] ({out_splits[rank]})"
        )
    return in_splits, out_splits


def all_to_all(
    tensor: torch.Tensor,
    mailbox: CollectiveMailbox,
    *,
    output_split_sizes: Sequence[int] | None = None,
    input_split_sizes: Sequence[int] | None = None,
    out: torch.Tensor | None = None,
    timeout_ns: int | None = None,
) -> torch.Tensor:
    """Exchange dim-0 slices pairwise across all ranks sharing ``mailbox``.

    Supports both equal splits (``input_split_sizes=None`` and
    ``output_split_sizes=None``, requiring ``tensor.shape[0] % world_size == 0``) and
    static unequal splits (for MoE expert-parallel dispatch/combine), across all
    non-complex, non-quantized contiguous strided GPU dtypes with element sizes in
    ``(1, 2, 4, 8)``.

    Caller contract:
    - All ranks in a group must either omit both split arguments (equal-split path) or
      supply at least one split argument (unequal-split path).
    - When unequal splits are used, every rank participates in the exchange even if its
      own input or output has zero rows, and all ranks automatically agree on the global
      chunk count inside chunk 0 with zero extra barriers.
    - In-place execution (``out is tensor``) is supported only when
      ``input_split_sizes == output_split_sizes``; otherwise ``out`` must be disjoint
      from ``tensor``.

    Timeout/poison-latch semantics match :func:`all_reduce`.
    """
    mb = _validate_mailbox(mailbox)
    resolved_timeout = _resolve_timeout_ns(mb, timeout_ns)
    inp = _validate_tensor_arg(
        tensor,
        name="tensor",
        device=mb.device,
        supported_dtypes=None,
    )
    if inp.ndim < 1:
        raise ValueError("all_to_all requires tensor with at least 1 dimension")

    is_unequal = input_split_sizes is not None or output_split_sizes is not None
    in_splits, out_splits = _resolve_all_to_all_splits(
        inp,
        out,
        input_split_sizes=input_split_sizes,
        output_split_sizes=output_split_sizes,
        world_size=mb.world_size,
        rank=mb.rank,
    )

    out_shape = (sum(out_splits), *inp.shape[1:])
    is_inplace = False
    if out is not None:
        result = _validate_out_arg(
            out,
            device=mb.device,
            expected_shape=out_shape,
            expected_dtype=inp.dtype,
        )
        if in_splits == out_splits:
            is_inplace = _check_disjoint_or_exact(inp, result)
        elif _spans_overlap(_storage_byte_span(inp), _storage_byte_span(result)):
            raise ValueError("out must be disjoint from tensor when input and output splits differ")
    else:
        result = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    if not is_unequal and inp.numel() == 0:
        return result

    row_bytes = math.prod(inp.shape[1:]) * inp.element_size()
    send_bytes = [s * row_bytes for s in in_splits]
    recv_bytes = [r * row_bytes for r in out_splits]

    from .triton import launch_all_to_all  # noqa: PLC0415 - keep package import Triton-free

    launch_all_to_all(
        inp,
        result,
        mb.data_ptrs,
        mb.flag_ptrs,
        mb.state,
        send_bytes=send_bytes,
        recv_bytes=recv_bytes,
        is_unequal=is_unequal,
        is_inplace=is_inplace,
        rank=mb.rank,
        world_size=mb.world_size,
        slot_bytes=mb.specs.slot_bytes,
        num_slots=mb.specs.num_slots,
        flag_row_stride=mb.specs.flag_row_stride,
        max_blocks=mb.specs.max_blocks,
        is_p2p_push=mb.transport == "p2p_push",
        timeout_ns=resolved_timeout,
    )
    if out is not None and result.numel() > 0:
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
