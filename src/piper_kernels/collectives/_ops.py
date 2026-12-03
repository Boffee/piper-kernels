"""Boundary validation and host launchers for GPU-driven Triton collective operators."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._validation import validate_finite_float

from ._mailbox import CollectiveMailbox, _require_int
from ._triton import (
    can_fuse_all_reduce_rows,
    launch_all_gather,
    launch_all_reduce,
    launch_all_reduce_fused_rows,
    launch_all_to_all,
    launch_barrier,
    launch_broadcast,
    launch_reduce_scatter,
)

_SUPPORTED_REDUCE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SUPPORTED_COPY_ELEMENT_SIZES = (1, 2, 4, 8)
_VALID_NORM_GATE_TYPES = frozenset({"silu", "sigmoid"})
NormGateType = Literal["silu", "sigmoid"]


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
    _check_tensor_mutability(result, name="out")
    return result


def _tensor_storage_key(tensor: torch.Tensor) -> int | None:
    """Return a storage identity key (data_ptr for real tensors, _cdata for FakeTensors)."""
    if torch.compiler.is_compiling() or tensor.device.type == "meta":
        return None
    if isinstance(tensor, FakeTensor):
        if (
            isinstance(tensor.storage_offset(), torch.SymInt)
            or any(isinstance(d, torch.SymInt) for d in tensor.shape)
            or any(isinstance(s, torch.SymInt) for s in tensor.stride())
        ):
            return None
        return int(tensor.untyped_storage()._cdata)
    ptr = tensor.untyped_storage().data_ptr()
    return None if ptr == 0 else int(ptr)


def _storage_byte_span(tensor: torch.Tensor) -> tuple[int, int, int] | None:
    """Return ``(storage_key, start_byte, end_byte)`` or ``None`` if empty/meta/symbolic."""
    if tensor.numel() == 0:
        return None
    key = _tensor_storage_key(tensor)
    if key is None:
        return None
    start = int(tensor.storage_offset()) * tensor.element_size()
    end = start + int(tensor.numel()) * tensor.element_size()
    return key, start, end


def _spans_overlap(a: tuple[int, int, int] | None, b: tuple[int, int, int] | None) -> bool:
    if a is None or b is None or a[0] != b[0]:
        return False
    return bool(a[1] < b[2] and b[1] < a[2])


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


def _check_tensor_mutability(tensor: torch.Tensor, *, name: str) -> None:
    if tensor.is_inference() and not torch.is_inference_mode_enabled():
        raise RuntimeError(f"Cannot mutate inference {name} outside InferenceMode")
    if tensor._is_view() and torch.is_inference_mode_enabled() and not tensor.is_inference():
        raise RuntimeError(f"Cannot mutate a non-inference {name} view in inference_mode")


def _can_view_2d_unit_last(tensor: torch.Tensor) -> bool:
    if tensor.ndim < 1 or tensor.stride(-1) != 1:
        return False
    if tensor.ndim <= 2 or tensor.is_contiguous():
        return True
    prev_stride: int | None = None
    for dim, stride in zip(tensor.shape[:-1], tensor.stride()[:-1], strict=True):
        if dim == 1:
            continue
        if prev_stride is not None and prev_stride != dim * stride:
            return False
        prev_stride = stride
    return True


def _as_2d_view(tensor: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    if tensor.ndim == 2:
        return tensor
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    return tensor.view(rows, width)


def _strided_byte_span(tensor: torch.Tensor) -> tuple[int, int, int] | None:
    """Return conservative ``(storage_key, start_byte, end_byte)`` for any strided tensor."""
    if tensor.numel() == 0:
        return None
    key = _tensor_storage_key(tensor)
    if key is None:
        return None
    elem_bytes = tensor.element_size()
    start = int(tensor.storage_offset()) * elem_bytes
    span = sum((s - 1) * st for s, st in zip(tensor.shape, tensor.stride(), strict=True) if s > 0)
    return key, start, start + (span + 1) * elem_bytes


def _validate_aux_tensor(
    tensor: object,
    *,
    name: str,
    device: torch.device,
    allowed_dtypes: tuple[torch.dtype, ...],
    expected_shape: tuple[int, ...],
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
    if tensor.dtype not in allowed_dtypes:
        raise ValueError(f"{name} dtype must be one of {allowed_dtypes}, got {tensor.dtype}")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(tensor.shape)}")
    return tensor


def _validate_residual_arg(
    residual: object,
    *,
    inp: torch.Tensor,
    w_span: tuple[int, int, int] | None,
    g_span: tuple[int, int, int] | None,
) -> tuple[torch.Tensor, tuple[int, int, int] | None]:
    res = _validate_aux_tensor(
        residual,
        name="residual",
        device=inp.device,
        allowed_dtypes=(inp.dtype,),
        expected_shape=tuple(inp.shape),
    )
    _check_tensor_mutability(res, name="residual")
    if res.numel() > 0 and any(
        size > 1 and stride <= 0 for size, stride in zip(res.shape, res.stride(), strict=True)
    ):
        raise ValueError("residual must not use broadcast or negative strides")
    if not _can_view_2d_unit_last(res):
        raise ValueError("residual must be contiguous or 2-D row-strided with unit last stride")
    res_span = _strided_byte_span(res)
    inp_span = _storage_byte_span(inp)
    if _spans_overlap(inp_span, res_span) and inp_span != res_span:
        raise ValueError(
            "residual must either be disjoint from tensor or match its exact storage span"
        )
    if _spans_overlap(res_span, w_span) or _spans_overlap(res_span, g_span):
        raise ValueError("residual must be disjoint from norm_weight and norm_gate")
    return res, res_span


@dataclass(frozen=True, slots=True)
class _AllReduceEpilogue:
    residual: torch.Tensor | None
    has_rms_norm: bool
    norm_weight: torch.Tensor | None
    norm_eps: float
    norm_weight_offset: float
    norm_gate: torch.Tensor | None
    norm_gate_type: NormGateType
    out_is_residual: bool


def _validate_all_reduce_epilogue(
    inp: torch.Tensor,
    out_tensor: torch.Tensor | None,
    *,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float | None,
    norm_gate: torch.Tensor | None,
    norm_gate_type: NormGateType,
) -> _AllReduceEpilogue | None:
    """Validate optional fused residual/RMSNorm args for :func:`all_reduce`."""
    if norm_gate_type not in _VALID_NORM_GATE_TYPES:
        raise ValueError(
            f"norm_gate_type must be one of {sorted(_VALID_NORM_GATE_TYPES)}, "
            f"got {norm_gate_type!r}"
        )
    has_rms_norm = any(
        arg is not None for arg in (norm_weight, norm_eps, norm_weight_offset, norm_gate)
    )
    if not has_rms_norm and residual is None:
        return None
    if inp.ndim < 1:
        raise ValueError("all_reduce with residual or norm_* requires tensor with ndim >= 1")

    resolved_eps = (
        1e-6
        if norm_eps is None
        else validate_finite_float(norm_eps, "norm_eps must be finite and non-negative")
    )
    if resolved_eps < 0.0:
        raise ValueError(f"norm_eps must be non-negative, got {resolved_eps}")
    resolved_offset = (
        0.0
        if norm_weight_offset is None
        else validate_finite_float(norm_weight_offset, "norm_weight_offset must be a finite float")
    )
    if resolved_offset != 0.0 and norm_weight is None:
        raise ValueError("norm_weight_offset requires norm_weight to be provided")

    allowed_aux_dtypes = (inp.dtype, torch.float32)
    w_span = (
        _strided_byte_span(
            _validate_aux_tensor(
                norm_weight,
                name="norm_weight",
                device=inp.device,
                allowed_dtypes=allowed_aux_dtypes,
                expected_shape=(inp.shape[-1],),
            )
        )
        if norm_weight is not None
        else None
    )
    g_span = (
        _strided_byte_span(
            _validate_aux_tensor(
                norm_gate,
                name="norm_gate",
                device=inp.device,
                allowed_dtypes=allowed_aux_dtypes,
                expected_shape=tuple(inp.shape),
            )
        )
        if norm_gate is not None
        else None
    )
    res_span = (
        _validate_residual_arg(residual, inp=inp, w_span=w_span, g_span=g_span)[1]
        if residual is not None
        else None
    )

    out_is_residual = False
    if out_tensor is not None:
        out_span = _storage_byte_span(out_tensor)
        if _spans_overlap(out_span, w_span) or _spans_overlap(out_span, g_span):
            raise ValueError("out must be disjoint from norm_weight and norm_gate")
        if res_span is not None and _spans_overlap(out_span, res_span):
            if has_rms_norm or out_span != res_span:
                raise ValueError(
                    "out must be disjoint from residual when norm_* is enabled "
                    "and must not partially overlap residual"
                )
            out_is_residual = True

    return _AllReduceEpilogue(
        residual=residual,
        has_rms_norm=has_rms_norm,
        norm_weight=norm_weight,
        norm_eps=resolved_eps,
        norm_weight_offset=resolved_offset,
        norm_gate=norm_gate,
        norm_gate_type=norm_gate_type,
        out_is_residual=out_is_residual,
    )


def _all_reduce_epilogue_fallback(
    inp: torch.Tensor,
    out_tensor: torch.Tensor | None,
    mb: CollectiveMailbox,
    epilogue: _AllReduceEpilogue,
    *,
    timeout_ns: int,
) -> torch.Tensor:
    # Reduce into a fresh buffer so residual/input aliasing is never clobbered before adding.
    reduced = torch.empty_like(inp)
    launch_all_reduce(
        inp,
        reduced,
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
        timeout_ns=timeout_ns,
    )
    if epilogue.has_rms_norm:
        from piper_kernels.ops._recurrent import _ops as recurrent_ops  # noqa: PLC0415

        normed = recurrent_ops.rms_norm(
            reduced,
            epilogue.norm_weight,
            gate=epilogue.norm_gate,
            gate_type=epilogue.norm_gate_type,
            eps=epilogue.norm_eps,
            weight_offset=epilogue.norm_weight_offset,
            residual=epilogue.residual,
        )
        if epilogue.residual is not None:
            torch.autograd.graph.increment_version(epilogue.residual)
        if out_tensor is not None:
            out_tensor.copy_(normed)
            return out_tensor
        return normed

    assert epilogue.residual is not None
    updated = (epilogue.residual.to(torch.float32) + reduced.to(torch.float32)).to(
        epilogue.residual.dtype
    )
    epilogue.residual.copy_(updated)
    if out_tensor is not None:
        if not epilogue.out_is_residual:
            out_tensor.copy_(updated)
        return out_tensor
    return updated


def all_reduce(
    tensor: torch.Tensor,
    mailbox: CollectiveMailbox,
    *,
    out: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float | None = None,
    norm_gate: torch.Tensor | None = None,
    norm_gate_type: NormGateType = "silu",
    timeout_ns: int | None = None,
) -> torch.Tensor:
    """Compute an FP32-accumulated SUM all-reduce across ranks via ``mailbox``.

    Supports ``float16``, ``bfloat16``, and ``float32`` contiguous GPU tensors of
    arbitrary size (single-chunk register-resident path for decode payloads, automatic
    multi-chunk streaming for larger tensors). In-place execution (``out is tensor``)
    is supported; partial aliasing between ``tensor`` and ``out`` is rejected before
    launch.

    When ``residual`` and/or any ``norm_*`` option (``norm_weight``, ``norm_eps``,
    ``norm_weight_offset``, ``norm_gate``) is provided, updates ``residual`` in place
    to ``(residual + reduced).to(residual.dtype)`` and/or applies FP32-accumulated
    generalized RMSNorm before writing the output. For decode shapes that fit in one
    mailbox slot with ``rows <= mailbox.specs.max_blocks`` and ``hidden_dim <= 8192``,
    ``all_reduce (+ residual_add) (+ rms_norm)`` runs in a single 1-CTA-per-row
    Triton kernel; larger shapes fall back transparently to chunked ``all_reduce``
    followed by the epilogue.

    On a peer timeout, any timed-out block skips writing its slice to ``out`` (and
    on the single-CTA-per-row fused path skips mutating ``residual``) and latches the
    failing monotonic step into ``mailbox.status`` (leaving ``out`` and ``residual``
    untouched when a peer never enters the collective on the single-chunk path). Once
    ``mailbox.status != 0``, callers must treat ``out`` and ``residual`` contents as
    unspecified. Subsequent launches on the same mailbox short-circuit immediately so
    captured CUDA/HIP Graphs exit safely without triggering driver timeouts.
    Zero-element tensors return immediately without synchronizing peers, advancing
    ``mailbox.state``, or mutating ``residual``.
    """
    mb = _validate_mailbox(mailbox)
    resolved_timeout = _resolve_timeout_ns(mb, timeout_ns)
    inp = _validate_tensor_arg(
        tensor,
        name="tensor",
        device=mb.device,
        supported_dtypes=_SUPPORTED_REDUCE_DTYPES,
    )

    out_tensor: torch.Tensor | None = None
    if out is not None:
        out_tensor = _validate_out_arg(
            out,
            device=mb.device,
            expected_shape=tuple(inp.shape),
            expected_dtype=inp.dtype,
        )
        _check_disjoint_or_exact(inp, out_tensor)

    epilogue = _validate_all_reduce_epilogue(
        inp,
        out_tensor,
        residual=residual,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
        norm_gate=norm_gate,
        norm_gate_type=norm_gate_type,
    )

    if inp.numel() == 0:
        return out_tensor if out_tensor is not None else torch.empty_like(inp)

    if epilogue is None:
        result = out_tensor if out_tensor is not None else torch.empty_like(inp)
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
        if out_tensor is not None:
            torch.autograd.graph.increment_version(result)
        return result

    hidden_dim = inp.shape[-1]
    rows = inp.numel() // hidden_dim
    if can_fuse_all_reduce_rows(
        rows,
        hidden_dim,
        inp.element_size(),
        slot_bytes=mb.specs.slot_bytes,
        max_blocks=mb.specs.max_blocks,
    ):
        result = out_tensor if out_tensor is not None else torch.empty_like(inp)
        gate_2d: torch.Tensor | None = None
        if epilogue.norm_gate is not None:
            gate_src = (
                epilogue.norm_gate
                if _can_view_2d_unit_last(epilogue.norm_gate)
                else epilogue.norm_gate.contiguous()
            )
            gate_2d = _as_2d_view(gate_src, rows, hidden_dim)
        launch_all_reduce_fused_rows(
            _as_2d_view(inp, rows, hidden_dim),
            _as_2d_view(result, rows, hidden_dim),
            mb.data_ptrs,
            mb.flag_ptrs,
            mb.state,
            residual_2d=(
                None
                if epilogue.residual is None
                else _as_2d_view(epilogue.residual, rows, hidden_dim)
            ),
            has_rms_norm=epilogue.has_rms_norm,
            norm_weight=epilogue.norm_weight,
            norm_eps=epilogue.norm_eps,
            norm_weight_offset=epilogue.norm_weight_offset,
            norm_gate_2d=gate_2d,
            norm_gate_type=epilogue.norm_gate_type,
            store_out=not epilogue.out_is_residual,
            rank=mb.rank,
            world_size=mb.world_size,
            slot_bytes=mb.specs.slot_bytes,
            num_slots=mb.specs.num_slots,
            flag_row_stride=mb.specs.flag_row_stride,
            is_p2p_push=mb.transport == "p2p_push",
            timeout_ns=resolved_timeout,
        )
        if epilogue.residual is not None:
            torch.autograd.graph.increment_version(epilogue.residual)
        if out_tensor is not None and not epilogue.out_is_residual:
            torch.autograd.graph.increment_version(result)
        return result

    return _all_reduce_epilogue_fallback(
        inp,
        out_tensor,
        mb,
        epilogue,
        timeout_ns=resolved_timeout,
    )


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
