"""Pure-Python target probing, mailbox contract checks, and operand validation for collectives.

Kept free of Triton, ``@jit``, ``device_context``, and ``dispatch`` imports so CPU/meta
validation and capability tests remain portable.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from piper_kernels._rms_norm.reference import NormGateType
from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels._validation import (
    INT64_MAX,
    check_tensor_mutability,
    require_int_in_range,
    spans_overlap,
    storage_byte_span,
    strided_byte_span,
    tensors_may_overlap,
    validate_finite_float,
)

CollectiveOp = Literal["all_reduce", "reduce_scatter", "all_gather", "barrier"]
CollectiveTransport = Literal["p2p_push", "host_mapped"]

_MIN_WORLD_SIZE = 2
MAX_WORLD_SIZE = 4
_MIN_NUM_SLOTS = 2
_MIN_SLOT_BYTES = 256
_SLOT_BYTES_ALIGNMENT = 256
_MIN_MAX_BLOCKS = 1
_MAX_MAX_BLOCKS = 64
ALIGNMENT_BYTES = 128
_FLAG_CACHELINE_ELEMENTS = ALIGNMENT_BYTES // 8  # 16 int64 elements = 128 bytes
STATE_ELEMENTS = 3  # [step, arrive, status]
SUPPORTED_OPS: tuple[CollectiveOp, ...] = (
    "all_reduce",
    "reduce_scatter",
    "all_gather",
    "barrier",
)
SUPPORTED_TRANSPORTS: tuple[CollectiveTransport, ...] = ("p2p_push", "host_mapped")
SUPPORTED_REDUCE_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)
_SUPPORTED_COPY_ELEMENT_SIZES: tuple[int, ...] = (1, 2, 4, 8)
_VALID_NORM_GATE_TYPES = frozenset({"silu", "sigmoid"})
LINUX_DEFAULT_TIMEOUT_NS = 2_000_000_000
WINDOWS_DEFAULT_TIMEOUT_NS = 250_000_000


@dataclass(frozen=True, slots=True)
class AllReduceEpilogue:
    """Validated optional residual-add and RMSNorm epilogue operands for ``all_reduce``."""

    residual: torch.Tensor | None
    has_rms_norm: bool
    norm_weight: torch.Tensor | None
    norm_eps: float
    norm_weight_offset: float
    norm_gate: torch.Tensor | None
    norm_gate_type: NormGateType
    out_is_residual: bool


def resolve_probe_device(device: torch.device | str | int | None) -> torch.device:
    """Resolve a user-supplied device specification without initializing CUDA unnecessarily."""
    if device is None:
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")
    if isinstance(device, bool):
        raise TypeError("device must be a torch.device, str, int, or None, got bool")
    if isinstance(device, int):
        if device < 0:
            raise ValueError(f"device index must be non-negative, got {device}")
        return torch.device("cuda", device)
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def target_unsupported_reason(target: AcceleratorTarget) -> str | None:
    """Return a diagnostic reason when ``target`` lacks required ISA/coherence support."""
    if target.is_supported:
        return None
    if target.is_nvidia_cuda:
        return (
            f"unsupported NVIDIA architecture {target.architecture!r}; "
            f"supported: {', '.join(SUPPORTED_NVIDIA_ARCHITECTURES)}"
        )
    if target.is_amd_hip:
        return (
            f"unsupported AMD architecture {target.architecture!r}; requires system-scope "
            f"cache coherence support ({', '.join(SUPPORTED_AMD_ARCHITECTURES)})"
        )
    return f"unsupported accelerator backend {target.backend!r}"


def probe_target(
    device: torch.device | str | int | None,
    *,
    has_collective_primitives: bool = True,
) -> tuple[AcceleratorTarget | None, str | None]:
    """Probe whether ``device`` satisfies OS, accelerator target, and Triton requirements."""
    if sys.platform not in ("linux", "win32"):
        return None, f"unsupported platform {sys.platform!r}; requires Linux or Windows"
    resolved = resolve_probe_device(device)
    if resolved.type != "cuda":
        return None, "requires a CUDA or ROCm GPU"
    try:
        target = AcceleratorTarget.from_device(resolved)
    except (AssertionError, RuntimeError) as error:
        return None, f"unable to query accelerator target: {error}"
    reason = target_unsupported_reason(target)
    if reason is not None:
        return None, reason
    if not has_collective_primitives:
        return None, "requires Triton >= 3.9 with tl.atomic_store and tl.atomic_poll"
    return target, None


def validate_control_tensor(
    tensor: object,
    *,
    name: str,
    expected_shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Validate a contiguous ``int64`` mailbox pointer/state control tensor on ``device``."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.layout is not torch.strided:
        raise ValueError(f"{name} must use strided layout")
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError(f"{name} must not use negated or conjugated views")
    if tensor.requires_grad:
        raise ValueError(f"{name} must not require grad")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype is not torch.int64:
        raise ValueError(f"{name} must have dtype int64, got {tensor.dtype}")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return tensor


def validate_mailbox_control_tensors(
    data_ptrs: object,
    flag_ptrs: object,
    state: object,
    *,
    world_size: int,
    state_shape: tuple[int, ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate ``data_ptrs``, ``flag_ptrs``, and ``state`` plus non-aliasing with ``state``."""
    ptr_shape = (world_size,)
    validated_data_ptrs = validate_control_tensor(
        data_ptrs,
        name="data_ptrs",
        expected_shape=ptr_shape,
        device=device,
    )
    validated_flag_ptrs = validate_control_tensor(
        flag_ptrs,
        name="flag_ptrs",
        expected_shape=ptr_shape,
        device=device,
    )
    validated_state = validate_control_tensor(
        state,
        name="state",
        expected_shape=state_shape,
        device=device,
    )
    if tensors_may_overlap(validated_state, validated_data_ptrs) or tensors_may_overlap(
        validated_state, validated_flag_ptrs
    ):
        raise ValueError("state must not alias data_ptrs or flag_ptrs")
    return validated_data_ptrs, validated_flag_ptrs, validated_state


def validate_mailbox_specs_args(
    world_size: int,
    *,
    transport: CollectiveTransport,
    slot_bytes: int,
    num_slots: int,
    max_blocks: int,
) -> tuple[int, CollectiveTransport, int, int, int, int, tuple[int, int, int], int]:
    """Validate mailbox geometry parameters and compute exact per-rank buffer byte sizes."""
    validated_world = require_int_in_range(
        world_size,
        name="world_size",
        minimum=_MIN_WORLD_SIZE,
        maximum=MAX_WORLD_SIZE,
    )
    if transport not in SUPPORTED_TRANSPORTS:
        raise ValueError(f"transport must be one of {SUPPORTED_TRANSPORTS}, got {transport!r}")
    validated_slot_bytes = require_int_in_range(
        slot_bytes,
        name="slot_bytes",
        minimum=_MIN_SLOT_BYTES,
    )
    if validated_slot_bytes % _SLOT_BYTES_ALIGNMENT != 0:
        raise ValueError(
            f"slot_bytes must be a multiple of {_SLOT_BYTES_ALIGNMENT}, got {validated_slot_bytes}"
        )
    validated_num_slots = require_int_in_range(
        num_slots,
        name="num_slots",
        minimum=_MIN_NUM_SLOTS,
    )
    validated_max_blocks = require_int_in_range(
        max_blocks,
        name="max_blocks",
        minimum=_MIN_MAX_BLOCKS,
        maximum=_MAX_MAX_BLOCKS,
    )

    if transport == "p2p_push":
        data_bytes_per_rank = validated_world * validated_num_slots * validated_slot_bytes
    else:
        data_bytes_per_rank = validated_num_slots * validated_slot_bytes

    flag_row_stride = (
        (validated_max_blocks + _FLAG_CACHELINE_ELEMENTS - 1) // _FLAG_CACHELINE_ELEMENTS
    ) * _FLAG_CACHELINE_ELEMENTS
    flag_shape = (validated_num_slots, validated_world, flag_row_stride)
    flag_bytes_per_rank = validated_num_slots * validated_world * flag_row_stride * 8
    if data_bytes_per_rank > INT64_MAX:
        raise ValueError(
            f"data_bytes_per_rank ({data_bytes_per_rank}) exceeds int64 limit ({INT64_MAX})"
        )
    if flag_bytes_per_rank > INT64_MAX:
        raise ValueError(
            f"flag_bytes_per_rank ({flag_bytes_per_rank}) exceeds int64 limit ({INT64_MAX})"
        )
    return (
        validated_world,
        transport,
        validated_num_slots,
        validated_slot_bytes,
        validated_max_blocks,
        data_bytes_per_rank,
        flag_shape,
        flag_bytes_per_rank,
    )


def validate_warmup_args(
    ops: Sequence[CollectiveOp] | Literal["all"],
    *,
    dtypes: Sequence[torch.dtype],
    include_unaligned: bool,
) -> tuple[tuple[CollectiveOp, ...], tuple[torch.dtype, ...]]:
    """Validate ``CollectiveMailbox.warmup`` arguments and deduplicate ops and dtypes."""
    if not isinstance(include_unaligned, bool):
        raise TypeError(f"include_unaligned must be a bool, got {type(include_unaligned).__name__}")
    if ops == "all":
        resolved_ops: tuple[CollectiveOp, ...] = SUPPORTED_OPS
    else:
        if isinstance(ops, (str, bytes)) or not isinstance(ops, Sequence):
            raise TypeError(
                f"ops must be 'all' or a sequence of {SUPPORTED_OPS}, got {type(ops).__name__}"
            )
        validated_ops: list[CollectiveOp] = []
        for op in ops:
            if op not in SUPPORTED_OPS:
                raise ValueError(f"unsupported collective op {op!r}; expected {SUPPORTED_OPS}")
            if op not in validated_ops:
                validated_ops.append(op)
        resolved_ops = tuple(validated_ops)

    if isinstance(dtypes, (str, bytes)) or not isinstance(dtypes, Sequence):
        raise TypeError(
            f"dtypes must be a sequence of {SUPPORTED_REDUCE_DTYPES}, got {type(dtypes).__name__}"
        )
    validated_dtypes: list[torch.dtype] = []
    for dtype in dtypes:
        if dtype not in SUPPORTED_REDUCE_DTYPES:
            raise ValueError(
                f"unsupported reduction dtype {dtype!r}; expected {SUPPORTED_REDUCE_DTYPES}"
            )
        if dtype not in validated_dtypes:
            validated_dtypes.append(dtype)
    return resolved_ops, tuple(validated_dtypes)


def resolve_timeout_ns(default_timeout_ns: int, timeout_ns: int | None) -> int:
    """Resolve an optional per-call ``timeout_ns`` override against a mailbox default."""
    if timeout_ns is None:
        return default_timeout_ns
    return require_int_in_range(timeout_ns, name="timeout_ns", minimum=0, maximum=INT64_MAX)


def normalize_dim(dim: object, ndim: int) -> int:
    """Validate and canonicalize a collective dimension index into ``[0, ndim)``."""
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise TypeError(f"dim must be an integer, got {type(dim).__name__}")
    if ndim < 1:
        raise ValueError("tensor must have at least 1 dimension")
    if not (-ndim <= dim < ndim):
        raise ValueError(f"dim {dim} out of range for {ndim}-D tensor")
    return dim % ndim


def validate_tensor_arg(
    tensor: object,
    *,
    name: str,
    device: torch.device,
    supported_dtypes: tuple[torch.dtype, ...] | None,
) -> torch.Tensor:
    """Validate a contiguous collective payload tensor on ``device``."""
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


def validate_out_arg(
    out: object,
    *,
    device: torch.device,
    expected_shape: tuple[int, ...],
    expected_dtype: torch.dtype,
) -> torch.Tensor:
    """Validate a caller-owned contiguous output buffer and its mutability."""
    result = validate_tensor_arg(
        out,
        name="out",
        device=device,
        supported_dtypes=(expected_dtype,),
    )
    if tuple(result.shape) != expected_shape:
        raise ValueError(f"out must have shape {expected_shape}, got {tuple(result.shape)}")
    check_tensor_mutability(result, name="out")
    return result


def check_disjoint_or_exact(inp: torch.Tensor, out: torch.Tensor) -> bool:
    """Validate ``out`` is disjoint from or identical in storage span to ``inp``.

    Returns True when ``out`` matches ``inp``'s exact byte span (in-place).
    """
    span_in = storage_byte_span(inp)
    span_out = storage_byte_span(out)
    if not spans_overlap(span_in, span_out):
        return False
    if span_in == span_out:
        return True
    raise ValueError("out must either be disjoint from tensor or match its exact storage span")


def check_shard_aliasing(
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
    span_full = storage_byte_span(full)
    span_shard = storage_byte_span(shard)
    if span_full is None or span_shard is None or not spans_overlap(span_full, span_shard):
        return False
    if outer == 1:
        expected_start = span_full[1] + rank * shard_bytes
        if span_shard[1] == expected_start and span_shard[2] == expected_start + shard_bytes:
            return True
    raise ValueError(message)


def can_view_2d_unit_last(tensor: torch.Tensor) -> bool:
    """Return whether ``tensor`` can be viewed as a 2-D row-strided tensor with unit last stride."""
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


def as_2d_view(tensor: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    """Return a zero-copy 2-D ``(rows, width)`` view of ``tensor``."""
    if tensor.ndim == 2:
        return tensor
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    return tensor.view(rows, width)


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
    check_tensor_mutability(res, name="residual")
    if res.numel() > 0 and any(
        size > 1 and stride <= 0 for size, stride in zip(res.shape, res.stride(), strict=True)
    ):
        raise ValueError("residual must not use broadcast or negative strides")
    if not can_view_2d_unit_last(res):
        raise ValueError("residual must be contiguous or 2-D row-strided with unit last stride")
    res_span = strided_byte_span(res)
    inp_span = storage_byte_span(inp)
    if spans_overlap(inp_span, res_span) and inp_span != res_span:
        raise ValueError(
            "residual must either be disjoint from tensor or match its exact storage span"
        )
    if spans_overlap(res_span, w_span) or spans_overlap(res_span, g_span):
        raise ValueError("residual must be disjoint from norm_weight and norm_gate")
    return res, res_span


def validate_all_reduce_epilogue(
    inp: torch.Tensor,
    out_tensor: torch.Tensor | None,
    *,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float | None,
    norm_gate: torch.Tensor | None,
    norm_gate_type: NormGateType,
) -> AllReduceEpilogue | None:
    """Validate optional fused residual/RMSNorm args for ``all_reduce``."""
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
        strided_byte_span(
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
        strided_byte_span(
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
        out_span = storage_byte_span(out_tensor)
        if spans_overlap(out_span, w_span) or spans_overlap(out_span, g_span):
            raise ValueError("out must be disjoint from norm_weight and norm_gate")
        if res_span is not None and spans_overlap(out_span, res_span):
            if has_rms_norm or out_span != res_span:
                raise ValueError(
                    "out must be disjoint from residual when norm_* is enabled "
                    "and must not partially overlap residual"
                )
            out_is_residual = True

    return AllReduceEpilogue(
        residual=residual,
        has_rms_norm=has_rms_norm,
        norm_weight=norm_weight,
        norm_eps=resolved_eps,
        norm_weight_offset=resolved_offset,
        norm_gate=norm_gate,
        norm_gate_type=norm_gate_type,
        out_is_residual=out_is_residual,
    )


__all__ = [
    "ALIGNMENT_BYTES",
    "LINUX_DEFAULT_TIMEOUT_NS",
    "MAX_WORLD_SIZE",
    "STATE_ELEMENTS",
    "SUPPORTED_OPS",
    "SUPPORTED_REDUCE_DTYPES",
    "SUPPORTED_TRANSPORTS",
    "WINDOWS_DEFAULT_TIMEOUT_NS",
    "AllReduceEpilogue",
    "CollectiveOp",
    "CollectiveTransport",
    "as_2d_view",
    "can_view_2d_unit_last",
    "check_disjoint_or_exact",
    "check_shard_aliasing",
    "normalize_dim",
    "probe_target",
    "resolve_probe_device",
    "resolve_timeout_ns",
    "target_unsupported_reason",
    "validate_all_reduce_epilogue",
    "validate_control_tensor",
    "validate_mailbox_control_tensors",
    "validate_mailbox_specs_args",
    "validate_out_arg",
    "validate_tensor_arg",
    "validate_warmup_args",
]
