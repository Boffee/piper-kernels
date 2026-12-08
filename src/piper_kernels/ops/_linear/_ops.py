"""Optimized linear operators and reusable prepared-input projections."""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from typing import Literal, TypeGuard

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.fake_tensor import is_fake as _is_fake_tensor
from torch.nn import functional as F  # noqa: N812

from piper_kernels._input_activations import (
    ActivationSpec,
    InputActivation,
    apply_activation_spec,
    input_activation_width,
    validate_activation_spec,
)
from piper_kernels._rms_norm import (
    NormGateType,
    rms_norm_impl,
    validate_rms_norm,
    validate_rms_norm_residual,
)
from piper_kernels._triton import runtime
from piper_kernels._triton._collectives import can_fuse_all_reduce_rows
from piper_kernels._validation import (
    INT64_MAX,
    check_tensor_mutability,
    require_int_in_range,
    require_strided,
    spans_overlap,
    strided_byte_span,
    tensors_may_overlap,
)
from piper_kernels._validation import reject_autograd as _reject_autograd
from piper_kernels.collectives import CollectiveMailbox, all_reduce
from piper_kernels.weights._convrot.int8 import triton as int8_triton
from piper_kernels.weights._convrot.int8._quantization import (
    validate_activation_scale as validate_int8_activation_scale,
)
from piper_kernels.weights._convrot.int8._quantization import (
    validate_storage as validate_int8_storage,
)
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.trellis.tensor import (
    ConvRotTrellisTensor,
)
from piper_kernels.weights._convrot.trellis.tensor import (
    validate_storage as validate_trellis_storage,
)
from piper_kernels.weights._dispatch import QuantizedWeight, is_slot_contiguous
from piper_kernels.weights._views import require_untransposed

from . import _bias, _multi_gemv_triton
from ._dispatch import linear_autocast_dtype
from ._storage import same_tensor_storage
from .convrot.int8 import _backend as int8_backend
from .convrot.int8 import _functional as _int8_functional  # noqa: F401
from .convrot.int8 import _ops as int8_ops
from .convrot.trellis import _functional as _trellis_functional  # noqa: F401
from .convrot.trellis import _ops as trellis_ops

_VALID_NORM_GATE_TYPES = frozenset({"silu", "sigmoid"})
_DEFAULT_ACTIVATION = ActivationSpec()

type PreparedActivationFormat = Literal[
    "dense",
    "convrot_int8",
]
type LinearProjectionSpec = torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]


def _is_convrot_int8(weight: object) -> TypeGuard[ConvRotInt8Tensor]:
    return isinstance(weight, ConvRotInt8Tensor)


def _is_convrot_trellis(weight: object) -> TypeGuard[ConvRotTrellisTensor]:
    return isinstance(weight, ConvRotTrellisTensor)


def _validate_stacked_prepare_weight(weight: torch.Tensor) -> None:
    """Validate a 3-D ``[num_slots, out, in]`` weight for ``prepare_input``."""
    if isinstance(weight, QuantizedWeight):
        if not (_is_convrot_int8(weight) or _is_convrot_trellis(weight)):
            raise TypeError(
                f"Prepared input does not support quantized weight type {type(weight).__name__}"
            )
        weight._validate_storage_for_export()
        return
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            f"MoE 3-D weight dtype must be float16, bfloat16, or float32, got {weight.dtype}"
        )
    require_strided(weight, name="MoE 3-D weight")
    if not is_slot_contiguous(weight):
        raise ValueError("MoE 3-D weight must be contiguous per expert slot")


@dataclass(frozen=True, slots=True)
class PreparedActivation:
    """Reusable prepared activation snapshot shared across linear, FFN, MoE, and attention ops."""

    format: PreparedActivationFormat
    data: torch.Tensor
    logical_dtype: torch.dtype
    leading_shape: tuple[int | torch.SymInt, ...]
    in_features: int | torch.SymInt
    scale: torch.Tensor | None = None
    group_size: int = 0
    input_scale_source: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class _NormSpec:
    """Validated optional residual-add, RMSNorm, and input-gating spec for preparation."""

    residual: torch.Tensor | None
    has_rms_norm: bool
    weight: torch.Tensor | None
    eps: float
    weight_offset: float
    gate: torch.Tensor | None
    gate_type: NormGateType
    norm_out: torch.Tensor | None = None
    grouped_in_row: bool = False
    flatten_groups: bool = False
    gate_broadcast_width: int = 1


@dataclass(frozen=True, slots=True)
class _CollectiveSpec:
    """Validated optional all-reduce mailbox specification for input preparation."""

    mailbox: CollectiveMailbox
    timeout_ns: int


def _check_norm_options(  # noqa: PLR0913
    *,
    activation_fn: InputActivation | None,
    up_first: bool,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float | None,
    norm_gate: torch.Tensor | None,
    norm_gate_type: str,
    norm_out: torch.Tensor | None = None,
    input_gate: torch.Tensor | None = None,
    input_gate_type: str = "sigmoid",
) -> tuple[bool, bool]:
    for type_name, gate_type in (
        ("norm_gate_type", norm_gate_type),
        ("input_gate_type", input_gate_type),
    ):
        if gate_type not in _VALID_NORM_GATE_TYPES:
            raise ValueError(
                f"{type_name} must be one of {sorted(_VALID_NORM_GATE_TYPES)}, got {gate_type!r}"
            )
    has_rms_norm = any(
        arg is not None for arg in (norm_weight, norm_eps, norm_weight_offset, norm_gate)
    )
    if norm_out is not None and not has_rms_norm:
        raise ValueError("norm_out requires at least one norm_* option")
    if input_gate is not None and has_rms_norm:
        raise ValueError(
            "Cannot combine input_gate with norm_* options; use norm_gate for gated RMSNorm"
        )
    has_any = has_rms_norm or residual is not None or input_gate is not None
    if not has_any:
        return False, False
    if activation_fn is not None or up_first:
        raise ValueError(
            "Cannot combine residual, norm_*, or input_gate options with activation_fn or up_first"
        )
    for name, tensor in (
        ("residual", residual),
        ("norm_weight", norm_weight),
        ("norm_gate", norm_gate),
        ("norm_out", norm_out),
        ("input_gate", input_gate),
    ):
        if tensor is not None and (
            not isinstance(tensor, torch.Tensor) or isinstance(tensor, QuantizedWeight)
        ):
            raise TypeError(f"{name} must be a dense torch.Tensor, got {type(tensor).__name__}")
    return True, has_rms_norm


def _validate_norm_out(
    norm_out: torch.Tensor,
    *,
    x: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_gate: torch.Tensor | None,
) -> None:
    require_strided(norm_out, name="norm_out", allow_neg_conj=False)
    if norm_out.device != x.device:
        raise ValueError(f"norm_out must be on {x.device}, got {norm_out.device}")
    if norm_out.dtype is not x.dtype:
        raise ValueError(f"norm_out dtype must match input ({x.dtype}), got {norm_out.dtype}")
    if tuple(norm_out.shape) != tuple(x.shape):
        raise ValueError(
            f"norm_out shape {tuple(norm_out.shape)} must match input shape {tuple(x.shape)}"
        )
    if not torch.compiler.is_compiling():
        check_tensor_mutability(norm_out, name="norm_out")
    if (
        not torch.compiler.is_compiling()
        and not norm_out.is_contiguous()
        and not any(isinstance(d, torch.SymInt) for d in norm_out.shape)
        and not any(isinstance(s, torch.SymInt) for s in norm_out.stride())
        and norm_out.numel() > 0
        and any(
            size > 1 and stride <= 0
            for size, stride in zip(norm_out.shape, norm_out.stride(), strict=True)
        )
    ):
        raise ValueError("norm_out must not use broadcast or negative strides")
    for other_name, other in (
        ("residual", residual),
        ("norm_weight", norm_weight),
        ("norm_gate", norm_gate),
    ):
        if other is not None and norm_out is other:
            raise ValueError(f"norm_out must be disjoint from {other_name}")
    if not torch.compiler.is_compiling():
        out_span = strided_byte_span(norm_out)
        for other_name, other in (
            ("residual", residual),
            ("norm_weight", norm_weight),
            ("norm_gate", norm_gate),
        ):
            if other is not None and (
                tensors_may_overlap(norm_out, other)
                or spans_overlap(out_span, strided_byte_span(other))
            ):
                raise ValueError(f"norm_out must be disjoint from {other_name}")
        in_span = strided_byte_span(x)
        if spans_overlap(in_span, out_span) and in_span != out_span:
            raise ValueError(
                "norm_out must either be disjoint from input or match its exact storage span"
            )


def _validate_input_gate(
    input: torch.Tensor,  # noqa: A002
    input_gate: torch.Tensor,
    *,
    residual: torch.Tensor | None,
) -> int:
    require_strided(input_gate, name="input_gate", allow_neg_conj=True)
    if input_gate.device != input.device:
        raise ValueError(f"input_gate must share device {input.device}, got {input_gate.device}")
    allowed_dtypes = (
        (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        if input.dtype is torch.float64
        else (torch.float16, torch.bfloat16, torch.float32)
    )
    if input_gate.dtype not in allowed_dtypes:
        dtype_list = ", ".join(str(dt).removeprefix("torch.") for dt in allowed_dtypes)
        raise ValueError(f"input_gate must use {dtype_list}, got {input_gate.dtype}")
    if input_gate.ndim != input.ndim or tuple(input_gate.shape[:-1]) != tuple(input.shape[:-1]):
        raise ValueError(
            f"input_gate leading shape must match input {tuple(input.shape[:-1])}, "
            f"got {tuple(input_gate.shape)}"
        )
    in_cols = input.shape[-1]
    gate_cols = input_gate.shape[-1]
    if not isinstance(in_cols, torch.SymInt) and in_cols == 0:
        if gate_cols != 0:
            raise ValueError(
                f"input_gate shape {tuple(input_gate.shape)} must match input shape "
                f"{tuple(input.shape)}"
            )
        broadcast_width = 1
    elif gate_cols < 1 or in_cols % gate_cols != 0:
        raise ValueError(
            f"input_gate last dimension ({gate_cols}) must be a positive divisor of "
            f"input features ({in_cols})"
        )
    else:
        broadcast_width = int(in_cols // gate_cols)
    if residual is not None:
        if residual is input_gate:
            raise ValueError("residual must be disjoint from input_gate")
        if not torch.compiler.is_compiling() and (
            tensors_may_overlap(residual, input_gate)
            or spans_overlap(strided_byte_span(residual), strided_byte_span(input_gate))
        ):
            raise ValueError("residual must be disjoint from input_gate")
    return broadcast_width


def _parse_norm_spec(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002
    *,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float | None,
    norm_gate: torch.Tensor | None,
    norm_gate_type: NormGateType,
    norm_out: torch.Tensor | None = None,
    input_gate: torch.Tensor | None = None,
    input_gate_type: NormGateType = "sigmoid",
    grouped_in_row: bool = False,
    flatten_groups: bool = False,
    reject_autograd: bool,
    operator: str,
) -> _NormSpec:
    has_rms_norm = any(
        arg is not None for arg in (norm_weight, norm_eps, norm_weight_offset, norm_gate)
    )
    if grouped_in_row and not flatten_groups:
        assert norm_weight is not None
        assert norm_weight.ndim == 2
        g, h = norm_weight.shape
        if norm_gate is not None:
            require_strided(norm_gate, name="gate", allow_neg_conj=True)
            if tuple(norm_gate.shape) != tuple(input.shape):
                raise ValueError(
                    f"gate shape {tuple(norm_gate.shape)} must match x shape {tuple(input.shape)}"
                )
        if residual is not None:
            validate_rms_norm_residual(residual, x=input)
        val_x = input.unflatten(-1, (g, h))
        val_gate = None if norm_gate is None else norm_gate.unflatten(-1, (g, h))
        val_res = None if residual is None else residual.unflatten(-1, (g, h))
    else:
        val_x, val_gate, val_res = input, norm_gate, residual
    gate_broadcast_width = 1
    if has_rms_norm:
        resolved_eps, resolved_offset = validate_rms_norm(
            val_x,
            norm_weight,
            val_gate,
            norm_gate_type,
            norm_eps,
            norm_weight_offset,
            val_res,
        )
        resolved_gate = norm_gate
        resolved_gate_type = norm_gate_type
    else:
        if residual is not None:
            if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise ValueError(
                    f"residual add requires float16, bfloat16, or float32 input, got {input.dtype}"
                )
            validate_rms_norm_residual(residual, x=input)
        if input_gate is not None:
            gate_broadcast_width = _validate_input_gate(input, input_gate, residual=residual)
        resolved_eps = 1e-6
        resolved_offset = 0.0
        resolved_gate = input_gate
        resolved_gate_type = input_gate_type
    if norm_out is not None:
        _validate_norm_out(
            norm_out,
            x=input,
            residual=residual,
            norm_weight=norm_weight,
            norm_gate=norm_gate,
        )
    if reject_autograd or residual is not None or norm_out is not None:
        _reject_autograd(input, norm_weight, resolved_gate, residual, norm_out, operator=operator)
    return _NormSpec(
        residual=residual,
        has_rms_norm=has_rms_norm,
        weight=norm_weight,
        eps=resolved_eps,
        weight_offset=resolved_offset,
        gate=resolved_gate,
        gate_type=resolved_gate_type,
        norm_out=norm_out,
        grouped_in_row=grouped_in_row,
        flatten_groups=flatten_groups,
        gate_broadcast_width=gate_broadcast_width,
    )


def _validate_collective_input(input: torch.Tensor, device: torch.device) -> None:  # noqa: A002
    require_strided(input, name="input", allow_neg_conj=False)
    _reject_autograd(input, operator="piper_kernels.collectives")
    if input.device != device:
        raise ValueError(f"input must be on {device}, got {input.device}")
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if input.dtype not in supported_dtypes:
        raise ValueError(f"input dtype must be one of {supported_dtypes}, got {input.dtype}")
    if not input.is_contiguous():
        raise ValueError("input must be contiguous")


def _parse_collective_spec(
    input: torch.Tensor,  # noqa: A002
    *,
    mailbox: CollectiveMailbox | None,
    collective_timeout_ns: int | None,
    norm_spec: _NormSpec | None,
) -> _CollectiveSpec | None:
    if mailbox is None:
        if collective_timeout_ns is not None:
            raise ValueError("collective_timeout_ns requires mailbox to be provided")
        return None
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "mailbox collectives are eager/CUDA-Graph operations and do not support torch.compile"
        )
    if not isinstance(mailbox, CollectiveMailbox):
        raise TypeError(f"mailbox must be a CollectiveMailbox, got {type(mailbox).__name__}")
    mb = mailbox
    resolved_timeout = (
        mb.timeout_ns
        if collective_timeout_ns is None
        else require_int_in_range(
            collective_timeout_ns, name="timeout_ns", minimum=0, maximum=INT64_MAX
        )
    )
    _validate_collective_input(input, mb.device)
    if norm_spec is not None:
        if norm_spec.weight is not None and (
            norm_spec.weight.is_neg() or norm_spec.weight.is_conj()
        ):
            raise ValueError("norm_weight must not use negated or conjugated views with mailbox")
        if norm_spec.gate is not None and (norm_spec.gate.is_neg() or norm_spec.gate.is_conj()):
            gate_name = "norm_gate" if norm_spec.has_rms_norm else "input_gate"
            raise ValueError(f"{gate_name} must not use negated or conjugated views with mailbox")
        if norm_spec.residual is not None:
            check_tensor_mutability(norm_spec.residual, name="residual")
            if not _can_view_2d(norm_spec.residual, flatten_groups=norm_spec.flatten_groups):
                raise ValueError(
                    "residual must be contiguous or 2-D row-strided with unit last stride "
                    "when mailbox is provided"
                )
        if norm_spec.norm_out is not None and not _can_view_2d(
            norm_spec.norm_out, flatten_groups=norm_spec.flatten_groups
        ):
            raise ValueError(
                "norm_out must be contiguous or 2-D row-strided with unit last stride "
                "when mailbox is provided"
            )
    return _CollectiveSpec(mailbox=mb, timeout_ns=resolved_timeout)


def _can_view_2d(tensor: torch.Tensor, *, flatten_groups: bool = False) -> bool:
    """Return whether ``tensor`` is zero-copy 2-D-viewable with unit last stride."""
    if tensor.ndim < (2 if flatten_groups else 1) or tensor.stride(-1) != 1:
        return False
    if tensor.is_contiguous():
        return True
    if flatten_groups:
        g_dim, h_dim = tensor.shape[-2], tensor.shape[-1]
        if (isinstance(g_dim, torch.SymInt) or g_dim != 1) and tensor.stride(-2) != h_dim:
            return False
        outer_shape, outer_strides = tensor.shape[:-2], tensor.stride()[:-2]
    else:
        if tensor.ndim <= 2:
            return True
        outer_shape, outer_strides = tensor.shape[:-1], tensor.stride()[:-1]
    prev_stride: int | torch.SymInt | None = None
    for dim, stride in zip(outer_shape, outer_strides, strict=True):
        if not isinstance(dim, torch.SymInt) and dim == 1:
            continue
        if prev_stride is not None and prev_stride != dim * stride:
            return False
        prev_stride = stride
    return True


def _as_2d_view(
    tensor: torch.Tensor,
    rows: int | torch.SymInt,
    width: int | torch.SymInt,
    *,
    flatten_groups: bool = False,
) -> torch.Tensor:
    if flatten_groups:
        return tensor.view(rows, width)
    if tensor.ndim == 2:
        return tensor
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    return tensor.view(rows, width)


def _apply_input_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    gate_type: NormGateType,
    broadcast_width: int,
) -> torch.Tensor:
    with _autocast_disabled(x.device):
        calc_dtype = (
            torch.float64
            if x.dtype is torch.float64 or gate.dtype is torch.float64
            else torch.float32
        )
        gate_f = gate.to(dtype=calc_dtype)
        if broadcast_width > 1:
            gate_f = gate_f.repeat_interleave(broadcast_width, dim=-1)
        gate_act = torch.sigmoid(gate_f) if gate_type == "sigmoid" else F.silu(gate_f)
        return (x.to(dtype=calc_dtype) * gate_act).to(dtype=x.dtype)


def _apply_norm_or_residual_fallback(
    input: torch.Tensor,  # noqa: A002
    norm_spec: _NormSpec,
) -> torch.Tensor:
    if norm_spec.has_rms_norm:
        if norm_spec.grouped_in_row and not norm_spec.flatten_groups:
            assert norm_spec.weight is not None
            assert norm_spec.weight.ndim == 2
            g, h = norm_spec.weight.shape
            x_in = input.unflatten(-1, (g, h))
            gate_in = None if norm_spec.gate is None else norm_spec.gate.unflatten(-1, (g, h))
            res_in = (
                None if norm_spec.residual is None else norm_spec.residual.unflatten(-1, (g, h))
            )
            direct_out = (
                norm_spec.norm_out.unflatten(-1, (g, h))
                if norm_spec.norm_out is not None and norm_spec.norm_out.is_contiguous()
                else None
            )
            with _autocast_disabled(input.device):
                out_unflat = rms_norm_impl(
                    x_in,
                    norm_spec.weight,
                    gate=gate_in,
                    gate_type=norm_spec.gate_type,
                    eps=norm_spec.eps,
                    weight_offset=norm_spec.weight_offset,
                    residual=res_in,
                    out=direct_out,
                )
            wrote_directly = direct_out is not None and out_unflat is direct_out
            out = out_unflat.flatten(-2)
        else:
            direct_out = (
                norm_spec.norm_out
                if norm_spec.norm_out is not None and norm_spec.norm_out.is_contiguous()
                else None
            )
            with _autocast_disabled(input.device):
                out = rms_norm_impl(
                    input,
                    norm_spec.weight,
                    gate=norm_spec.gate,
                    gate_type=norm_spec.gate_type,
                    eps=norm_spec.eps,
                    weight_offset=norm_spec.weight_offset,
                    residual=norm_spec.residual,
                    out=direct_out,
                )
            wrote_directly = direct_out is not None and out is direct_out
        if norm_spec.norm_out is not None and input.device.type != "meta":
            if wrote_directly:
                if not torch.compiler.is_compiling():
                    torch.autograd.graph.increment_version(norm_spec.norm_out)
            else:
                norm_spec.norm_out.copy_(out)
        return out.flatten(-2) if norm_spec.flatten_groups else out
    current = input
    if norm_spec.residual is not None:
        residual = norm_spec.residual
        if current.device.type == "meta" or (
            not isinstance(current.numel(), torch.SymInt) and current.numel() == 0
        ):
            return torch.empty(current.shape, dtype=current.dtype, device=current.device)
        with _autocast_disabled(current.device):
            updated = (residual.to(torch.float32) + current.to(torch.float32)).to(residual.dtype)
            residual.copy_(updated)
            current = updated
    if norm_spec.gate is not None:
        return _apply_input_gate(
            current, norm_spec.gate, norm_spec.gate_type, norm_spec.gate_broadcast_width
        )
    return current


def _apply_collective_norm_or_residual(
    input: torch.Tensor,  # noqa: A002
    collective_spec: _CollectiveSpec | None,
    norm_spec: _NormSpec | None,
) -> torch.Tensor:
    if collective_spec is None:
        return input if norm_spec is None else _apply_norm_or_residual_fallback(input, norm_spec)
    mb = collective_spec.mailbox
    if norm_spec is None:
        return all_reduce(input, mb, timeout_ns=collective_spec.timeout_ns)
    if norm_spec.weight is not None and norm_spec.weight.ndim == 2:
        reduced = all_reduce(input, mb, timeout_ns=collective_spec.timeout_ns)
        return (
            (reduced.flatten(-2) if norm_spec.flatten_groups else reduced)
            if mb._is_warmup_only()
            else _apply_norm_or_residual_fallback(reduced, norm_spec)
        )
    if not norm_spec.has_rms_norm and norm_spec.gate is not None:
        reduced = all_reduce(
            input,
            mb,
            residual=norm_spec.residual,
            timeout_ns=collective_spec.timeout_ns,
        )
        return (
            reduced
            if mb._is_warmup_only()
            else _apply_input_gate(
                reduced, norm_spec.gate, norm_spec.gate_type, norm_spec.gate_broadcast_width
            )
        )
    norm_out = norm_spec.norm_out
    out_arg = norm_out if (norm_out is not None and norm_out.is_contiguous()) else None
    result = all_reduce(
        input,
        mb,
        out=out_arg,
        residual=norm_spec.residual,
        norm_weight=norm_spec.weight if norm_spec.has_rms_norm else None,
        norm_eps=norm_spec.eps if norm_spec.has_rms_norm else None,
        norm_weight_offset=(
            norm_spec.weight_offset
            if (norm_spec.has_rms_norm and norm_spec.weight is not None)
            else None
        ),
        norm_gate=norm_spec.gate if norm_spec.has_rms_norm else None,
        norm_gate_type=norm_spec.gate_type,
        timeout_ns=collective_spec.timeout_ns,
    )
    if not mb._is_warmup_only() and norm_out is not None and out_arg is None and result.numel() > 0:
        norm_out.copy_(result)
    return result


def _autocast_disabled(device: torch.device) -> AbstractContextManager[object]:
    if torch.amp.autocast_mode.is_autocast_available(device.type):
        return torch.amp.autocast(device.type, enabled=False)
    return nullcontext()


def _in_fake_mode() -> bool:
    return detect_fake_mode() is not None


def _validate_supported_weight(weight: object) -> torch.Tensor:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"Linear weight must be a torch.Tensor, got {type(weight).__name__}")
    if isinstance(weight, QuantizedWeight):
        if not (_is_convrot_int8(weight) or _is_convrot_trellis(weight)):
            raise TypeError(
                f"Prepared linear does not support quantized weight type {type(weight).__name__}"
            )
        require_untransposed(weight, "linear")
    if weight.ndim != 2:
        raise ValueError(f"Linear weight must be 2-D, got {weight.ndim}-D")
    return weight


def _autocast_effective_dtype(
    tensor: torch.Tensor,
    device_type: str,
    autocast_dtype: torch.dtype | None,
) -> torch.dtype:
    if (
        autocast_dtype is not None
        and tensor.is_floating_point()
        and tensor.device.type == device_type
        and tensor.dtype is not torch.float64
    ):
        return autocast_dtype
    return tensor.dtype


def _cast_for_autocast(tensor: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    return tensor if tensor.dtype is target_dtype else tensor.to(dtype=target_dtype)


def _validate_input_metadata(input: object, caller: str) -> torch.Tensor:  # noqa: A002
    if not isinstance(input, torch.Tensor) or isinstance(input, QuantizedWeight):
        raise TypeError(f"{caller} requires a dense tensor input")
    if input.ndim == 0 or not input.is_floating_point():
        raise ValueError("Linear input must be a non-scalar floating-point tensor")
    if input.layout is not torch.strided:
        raise ValueError("Linear input must use strided layout")
    return input


def _resolve_input_layout(
    input: torch.Tensor,  # noqa: A002
    in_features: int | torch.SymInt,
    *,
    activation_fn: InputActivation | None,
    norm_weight: torch.Tensor | None,
    min_leading_dims: int = 0,
) -> tuple[tuple[int | torch.SymInt, ...], bool, bool]:
    """Resolve ``(leading_shape, grouped_in_row, flatten_groups)`` for linear/MoE inputs."""
    if norm_weight is not None and norm_weight.ndim == 2:
        num_groups, group_dim = norm_weight.shape
        if input.ndim >= 2 and input.shape[-2] == num_groups and input.shape[-1] == group_dim:
            if in_features == group_dim and len(input.shape[:-1]) >= min_leading_dims:
                return tuple(input.shape[:-1]), False, False
            if in_features == num_groups * group_dim and len(input.shape[:-2]) >= min_leading_dims:
                return tuple(input.shape[:-2]), True, True
        elif (
            input.shape[-1] == num_groups * group_dim
            and in_features == num_groups * group_dim
            and len(input.shape[:-1]) >= min_leading_dims
        ):
            return tuple(input.shape[:-1]), True, False
        raise ValueError(
            f"Linear input shape {tuple(input.shape)} with grouped norm_weight "
            f"{tuple(norm_weight.shape)} is incompatible with in_features {in_features}"
        )
    expected_features = in_features * input_activation_width(activation_fn)
    if input.shape[-1] != expected_features:
        raise ValueError(
            f"Linear input has {input.shape[-1]} features, expected {expected_features}"
        )
    leading = tuple(input.shape[:-1])
    if len(leading) < min_leading_dims:
        raise ValueError(
            f"MoE input must have shape [..., {in_features}], got {tuple(input.shape)}"
        )
    return leading, False, False


def _validate_prepare_metadata(
    input: torch.Tensor,  # noqa: A002
    weight: torch.Tensor,
    *,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    activation_fn: InputActivation | None,
    norm_weight: torch.Tensor | None = None,
    min_leading_dims: int = 0,
) -> tuple[int | torch.SymInt, tuple[int | torch.SymInt, ...], bool, bool]:
    in_features = weight.shape[-1]
    leading_shape, grouped_in_row, flatten_groups = _resolve_input_layout(
        input,
        in_features,
        activation_fn=activation_fn,
        norm_weight=norm_weight,
        min_leading_dims=min_leading_dims,
    )
    if input.device != weight.device:
        raise ValueError(
            f"Linear input and weight must share a device, got {input.device}/{weight.device}"
        )
    if input_dtype is not weight_dtype:
        raise ValueError(
            f"Linear input must match the weight's logical dtype, got {input_dtype}/{weight_dtype}"
        )
    if (
        (weight.ndim == 3 or isinstance(weight, QuantizedWeight))
        and torch.is_grad_enabled()
        and input.requires_grad
    ):
        raise RuntimeError(
            "Quantized or MoE input preparation does not support autograd; "
            "detach inputs or use no_grad"
        )
    return in_features, leading_shape, grouped_in_row, flatten_groups


def _prepare_dense_activation(
    input: torch.Tensor,  # noqa: A002
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    activation_spec: ActivationSpec,
) -> PreparedActivation:
    activated = apply_activation_spec(input, activation_spec)
    if activated.dtype is not logical_dtype:
        activated = activated.to(dtype=logical_dtype)
    return PreparedActivation(
        format="dense",
        data=activated,
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
    )


def _try_fused_convrot_int8_collective(
    input: torch.Tensor,  # noqa: A002
    *,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    rows: int | torch.SymInt,
    group_size: int,
    input_scale_source: torch.Tensor | None,
    collective_spec: _CollectiveSpec,
    norm_spec: _NormSpec | None,
) -> PreparedActivation | None:
    if (
        input.device.type != "cuda"
        or _in_fake_mode()
        or isinstance(rows, torch.SymInt)
        or isinstance(in_features, torch.SymInt)
        or (norm_spec is not None and norm_spec.weight is not None and norm_spec.weight.ndim == 2)
        or (norm_spec is not None and not norm_spec.has_rms_norm and norm_spec.gate is not None)
        or not runtime.supports_device(input.device)
    ):
        return None
    if input_scale_source is not None and (
        input_scale_source.is_neg() or input_scale_source.is_conj()
    ):
        return None
    mb = collective_spec.mailbox
    warmup_only = mb._is_warmup_only()
    if warmup_only and (mb._is_fake_or_meta() or isinstance(input, FakeTensor)):
        return PreparedActivation(
            format="convrot_int8",
            data=input.new_empty((*leading_shape, in_features), dtype=torch.int8),
            logical_dtype=logical_dtype,
            leading_shape=leading_shape,
            in_features=in_features,
            scale=input.new_empty(leading_shape, dtype=torch.float32),
            group_size=group_size,
            input_scale_source=input_scale_source,
        )
    if not can_fuse_all_reduce_rows(
        rows,
        in_features,
        input.element_size(),
        slot_bytes=mb.specs.slot_bytes,
        max_blocks=mb.specs.max_blocks,
    ):
        return None

    inp_2d = _as_2d_view(input, rows, in_features)
    res_2d = (
        None
        if (norm_spec is None or norm_spec.residual is None)
        else _as_2d_view(norm_spec.residual, rows, in_features)
    )
    gate_2d: torch.Tensor | None = None
    if norm_spec is not None and norm_spec.gate is not None:
        if _can_view_2d(norm_spec.gate):
            gate_2d = _as_2d_view(norm_spec.gate, rows, in_features)
        elif warmup_only:
            gate_2d = torch.empty(
                (rows, in_features),
                dtype=norm_spec.gate.dtype,
                device=norm_spec.gate.device,
            )
        else:
            gate_2d = _as_2d_view(norm_spec.gate.contiguous(), rows, in_features)
    norm_out_2d = (
        None
        if (norm_spec is None or norm_spec.norm_out is None)
        else _as_2d_view(norm_spec.norm_out, rows, in_features)
    )
    with _autocast_disabled(input.device):
        q_2d, s_1d = int8_triton.all_reduce_rms_norm_rotate_quantize_input(
            inp_2d,
            group_size,
            mb.data_ptrs,
            mb.flag_ptrs,
            mb.state,
            rank=mb.rank,
            world_size=mb.world_size,
            slot_bytes=mb.specs.slot_bytes,
            num_slots=mb.specs.num_slots,
            flag_row_stride=mb.specs.flag_row_stride,
            is_p2p_push=mb.transport == "p2p_push",
            timeout_ns=collective_spec.timeout_ns,
            residual_2d=res_2d,
            has_rms_norm=False if norm_spec is None else norm_spec.has_rms_norm,
            norm_weight=None if norm_spec is None else norm_spec.weight,
            norm_eps=1e-6 if norm_spec is None else norm_spec.eps,
            norm_weight_offset=0.0 if norm_spec is None else norm_spec.weight_offset,
            norm_gate_2d=gate_2d,
            norm_gate_type="silu" if norm_spec is None else norm_spec.gate_type,
            norm_out_2d=norm_out_2d,
            input_scale=input_scale_source,
            warmup_only=warmup_only,
        )
    if norm_spec is not None and not warmup_only:
        if norm_spec.residual is not None:
            torch.autograd.graph.increment_version(norm_spec.residual)
        if norm_spec.norm_out is not None:
            torch.autograd.graph.increment_version(norm_spec.norm_out)
    return PreparedActivation(
        format="convrot_int8",
        data=q_2d.view((*leading_shape, in_features)),
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
        scale=s_1d.view(leading_shape),
        group_size=group_size,
        input_scale_source=input_scale_source,
    )


def _try_fused_convrot_int8_norm(
    input: torch.Tensor,  # noqa: A002
    *,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    rows: int | torch.SymInt,
    group_size: int,
    input_scale_source: torch.Tensor | None,
    norm_spec: _NormSpec,
) -> PreparedActivation | None:
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and _in_fake_mode()
    flatten_groups = norm_spec.flatten_groups
    grouped_ok = True
    if norm_spec.weight is not None and norm_spec.weight.ndim == 2:
        g_dim, h_dim = norm_spec.weight.shape
        if isinstance(g_dim, torch.SymInt) or isinstance(h_dim, torch.SymInt):
            grouped_ok = False
        elif norm_spec.grouped_in_row:
            grouped_ok = int8_triton.can_fuse_grouped_in_row(g_dim, h_dim, group_size)
        else:
            grouped_ok = g_dim > 0 and h_dim > 0
    triton_ok = (
        grouped_ok
        and input.device.type == "cuda"
        and not is_standalone_fake
        and not isinstance(in_features, torch.SymInt)
        and _can_view_2d(input, flatten_groups=flatten_groups)
        and (
            norm_spec.residual is None
            or _can_view_2d(norm_spec.residual, flatten_groups=flatten_groups)
        )
        and (norm_spec.gate is None or _can_view_2d(norm_spec.gate, flatten_groups=flatten_groups))
        and (
            norm_spec.norm_out is None
            or _can_view_2d(norm_spec.norm_out, flatten_groups=flatten_groups)
        )
    )
    if triton_ok and not is_compiling:
        read_tensors = tuple(
            t
            for t in (input, norm_spec.weight, norm_spec.gate, input_scale_source)
            if t is not None
        )
        if any(t.is_neg() or t.is_conj() for t in read_tensors):
            triton_ok = False
    if not (triton_ok and (is_compiling or runtime.supports_device(input.device))):
        return None
    inp = torch.resolve_neg(torch.resolve_conj(input)) if is_compiling else input
    n_weight = (
        torch.resolve_neg(torch.resolve_conj(norm_spec.weight))
        if is_compiling and norm_spec.weight is not None
        else norm_spec.weight
    )
    n_gate = (
        torch.resolve_neg(torch.resolve_conj(norm_spec.gate))
        if is_compiling and norm_spec.gate is not None
        else norm_spec.gate
    )
    static_scale = (
        torch.resolve_neg(torch.resolve_conj(input_scale_source))
        if is_compiling and input_scale_source is not None
        else input_scale_source
    )
    inp_2d = _as_2d_view(inp, rows, in_features, flatten_groups=flatten_groups)
    res_2d = (
        None
        if norm_spec.residual is None
        else _as_2d_view(norm_spec.residual, rows, in_features, flatten_groups=flatten_groups)
    )
    gate_cols = (
        in_features
        if norm_spec.gate_broadcast_width == 1
        else (in_features // norm_spec.gate_broadcast_width)
    )
    gate_2d = (
        None
        if n_gate is None
        else _as_2d_view(n_gate, rows, gate_cols, flatten_groups=flatten_groups)
    )
    norm_out_2d = (
        None
        if norm_spec.norm_out is None
        else _as_2d_view(norm_spec.norm_out, rows, in_features, flatten_groups=flatten_groups)
    )
    with _autocast_disabled(input.device):
        q_2d, s_1d = int8_triton.rms_norm_rotate_quantize_input(
            inp_2d,
            group_size,
            residual_2d=res_2d,
            has_rms_norm=norm_spec.has_rms_norm,
            norm_weight=n_weight,
            norm_eps=norm_spec.eps,
            norm_weight_offset=norm_spec.weight_offset,
            norm_gate_2d=gate_2d,
            norm_gate_type=norm_spec.gate_type,
            gate_broadcast_width=norm_spec.gate_broadcast_width,
            norm_out_2d=norm_out_2d,
            input_scale=static_scale,
            grouped_in_row=norm_spec.grouped_in_row,
        )
    if not is_compiling:
        if norm_spec.residual is not None:
            torch.autograd.graph.increment_version(norm_spec.residual)
        if norm_spec.norm_out is not None:
            torch.autograd.graph.increment_version(norm_spec.norm_out)
    return PreparedActivation(
        format="convrot_int8",
        data=q_2d.view((*leading_shape, in_features)),
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
        scale=s_1d.view(leading_shape),
        group_size=group_size,
        input_scale_source=input_scale_source,
    )


def _prepare_convrot_int8(
    input: torch.Tensor,  # noqa: A002
    *,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    group_size: int,
    activation_spec: ActivationSpec = _DEFAULT_ACTIVATION,
    input_scale_source: torch.Tensor | None = None,
    norm_spec: _NormSpec | None = None,
    collective_spec: _CollectiveSpec | None = None,
) -> PreparedActivation:
    activation_fn = activation_spec.activation_fn
    up_first = activation_spec.up_first
    if input.device.type not in ("cuda", "meta"):
        raise ValueError(
            "ConvRot INT8 input preparation requires a supported CUDA or ROCm GPU, "
            f"got {input.device}"
        )
    if norm_spec is not None or collective_spec is not None:
        rows = math.prod(leading_shape)
        if (
            input.device.type == "meta"
            or (not isinstance(rows, torch.SymInt) and rows == 0)
            or (not isinstance(in_features, torch.SymInt) and in_features == 0)
        ):
            return PreparedActivation(
                format="convrot_int8",
                data=input.new_empty((*leading_shape, in_features), dtype=torch.int8),
                logical_dtype=logical_dtype,
                leading_shape=leading_shape,
                in_features=in_features,
                scale=input.new_empty(leading_shape, dtype=torch.float32),
                group_size=group_size,
                input_scale_source=input_scale_source,
            )
        source = input
        if collective_spec is not None:
            if activation_fn is None and not up_first:
                fused = _try_fused_convrot_int8_collective(
                    input,
                    logical_dtype=logical_dtype,
                    leading_shape=leading_shape,
                    in_features=in_features,
                    rows=rows,
                    group_size=group_size,
                    input_scale_source=input_scale_source,
                    collective_spec=collective_spec,
                    norm_spec=norm_spec,
                )
                if fused is not None:
                    return fused
            source = all_reduce(
                input, collective_spec.mailbox, timeout_ns=collective_spec.timeout_ns
            )
            if collective_spec.mailbox._is_warmup_only():
                return PreparedActivation(
                    format="convrot_int8",
                    data=input.new_empty((*leading_shape, in_features), dtype=torch.int8),
                    logical_dtype=logical_dtype,
                    leading_shape=leading_shape,
                    in_features=in_features,
                    scale=input.new_empty(leading_shape, dtype=torch.float32),
                    group_size=group_size,
                    input_scale_source=input_scale_source,
                )
        if norm_spec is not None:
            if activation_fn is None and not up_first:
                fused = _try_fused_convrot_int8_norm(
                    source,
                    logical_dtype=logical_dtype,
                    leading_shape=leading_shape,
                    in_features=in_features,
                    rows=rows,
                    group_size=group_size,
                    input_scale_source=input_scale_source,
                    norm_spec=norm_spec,
                )
                if fused is not None:
                    return fused
            source = _apply_norm_or_residual_fallback(source, norm_spec)
    else:
        source = input.resolve_neg().resolve_conj()

    with _autocast_disabled(source.device):
        qdata, row_scales = int8_ops.prepare_input(
            source,
            group_size,
            activation_fn,
            input_scale_source,
            up_first=up_first,
            gate_bound=activation_spec.gate_bound,
            up_bound=activation_spec.up_bound,
            gate_alpha=activation_spec.gate_alpha,
            up_bias=activation_spec.up_bias,
        )
    return PreparedActivation(
        format="convrot_int8",
        data=qdata,
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
        scale=row_scales,
        group_size=group_size,
        input_scale_source=input_scale_source,
    )


def _prepare_stacked_dense_input(
    converted_input: torch.Tensor,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    norm_spec: _NormSpec | None,
    collective_spec: _CollectiveSpec | None,
) -> PreparedActivation:
    is_fake = (
        _in_fake_mode()
        or isinstance(converted_input, FakeTensor)
        or _is_fake_tensor(converted_input)
    )
    if converted_input.device.type not in ("cuda", "meta") or (
        converted_input.device.type == "cuda"
        and not torch.compiler.is_compiling()
        and not is_fake
        and not runtime.supports_device(converted_input.device)
    ):
        raise ValueError(
            "MoE input preparation requires a supported CUDA or ROCm GPU, "
            f"got {converted_input.device}"
        )
    rows = math.prod(leading_shape)
    if (isinstance(rows, int) and rows == 0) or converted_input.device.type == "meta":
        return PreparedActivation(
            format="dense",
            data=converted_input.new_empty((*leading_shape, in_features), dtype=logical_dtype),
            logical_dtype=logical_dtype,
            leading_shape=leading_shape,
            in_features=in_features,
        )
    source = _apply_collective_norm_or_residual(converted_input, collective_spec, norm_spec)
    if collective_spec is not None and collective_spec.mailbox._is_warmup_only():
        return PreparedActivation(
            format="dense",
            data=converted_input.new_empty((*leading_shape, in_features), dtype=logical_dtype),
            logical_dtype=logical_dtype,
            leading_shape=leading_shape,
            in_features=in_features,
        )
    resolved = source.resolve_neg().resolve_conj()
    needs_clone = (
        not resolved.is_contiguous()
        or (norm_spec is None and collective_spec is None)
        or (norm_spec is not None and norm_spec.norm_out is not None)
    )
    data = resolved.clone(memory_format=torch.contiguous_format) if needs_clone else resolved
    return PreparedActivation(
        format="dense",
        data=data,
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
    )


def _prepare_validated_input(
    converted_input: torch.Tensor,
    converted_weight: torch.Tensor,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    activation_spec: ActivationSpec,
    norm_spec: _NormSpec | None = None,
    collective_spec: _CollectiveSpec | None = None,
) -> PreparedActivation:
    if _is_convrot_int8(converted_weight):
        return _prepare_convrot_int8(
            converted_input,
            logical_dtype=converted_weight.dtype,
            leading_shape=leading_shape,
            in_features=in_features,
            group_size=converted_weight.group_size,
            activation_spec=activation_spec,
            input_scale_source=converted_weight.act_per_tensor_scale,
            norm_spec=norm_spec,
            collective_spec=collective_spec,
        )

    if _is_convrot_trellis(converted_weight):
        if converted_input.device.type not in ("cuda", "meta"):
            raise ValueError(
                "ConvRot Trellis input preparation requires a supported CUDA or ROCm GPU, "
                f"got {converted_input.device}"
            )
        return _prepare_convrot_int8(
            converted_input,
            logical_dtype=converted_weight.dtype,
            leading_shape=leading_shape,
            in_features=in_features,
            group_size=converted_weight.group_size,
            activation_spec=activation_spec,
            input_scale_source=None,
            norm_spec=norm_spec,
            collective_spec=collective_spec,
        )

    if converted_weight.ndim == 3:
        return _prepare_stacked_dense_input(
            converted_input,
            converted_weight.dtype,
            leading_shape,
            in_features,
            norm_spec,
            collective_spec,
        )

    converted_input = _apply_collective_norm_or_residual(
        converted_input, collective_spec, norm_spec
    )
    if collective_spec is not None and collective_spec.mailbox._is_warmup_only():
        return PreparedActivation(
            format="dense",
            data=converted_input.new_empty(
                (*leading_shape, in_features), dtype=converted_weight.dtype
            ),
            logical_dtype=converted_weight.dtype,
            leading_shape=leading_shape,
            in_features=in_features,
        )

    return _prepare_dense_activation(
        converted_input,
        converted_weight.dtype,
        leading_shape,
        in_features,
        activation_spec,
    )


def prepare_input(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weight: torch.Tensor,
    *,
    activation_fn: InputActivation | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float | None = None,
    norm_gate: torch.Tensor | None = None,
    norm_gate_type: NormGateType = "silu",
    norm_out: torch.Tensor | None = None,
    input_gate: torch.Tensor | None = None,
    input_gate_type: NormGateType = "sigmoid",
    mailbox: CollectiveMailbox | None = None,
    collective_timeout_ns: int | None = None,
) -> PreparedActivation:
    """Prepare ``input`` once for reuse across compatible linear, FFN, and MoE operators.

    Supports dense floating-point 2-D and 3-D weights, ``ConvRotInt8Tensor``
    (2-D and 3-D), and ``ConvRotTrellisTensor`` (2-D and 3-D). 2-D and 3-D
    ``ConvRotTrellisTensor`` weights always emit the exact same rotated INT8
    snapshot as dynamic ``ConvRotInt8Tensor`` with matching ``group_size``,
    enabling a single preparation pass to feed sibling projections, dense FFNs,
    and routed MoE experts.

    When ``residual`` and/or any ``norm_*`` option (``norm_weight``, ``norm_eps``,
    ``norm_weight_offset``, ``norm_gate``) is provided (mutually exclusive with
    ``activation_fn``/``up_first`` and ``input_gate``), applies optional in-place
    FP32-accumulated residual addition (``residual = (residual + input).to(residual.dtype)``,
    inference-only) and optional generalized RMSNorm before encoding the snapshot.
    Alternatively, optional ``input_gate`` (mutually exclusive with ``norm_*`` and
    ``activation_fn``/``up_first``) applies ungated ``x * sigmoid(input_gate)``
    (``input_gate_type="sigmoid"``) or ``x * silu(input_gate)``
    (``input_gate_type="silu"``) in FP32 (or FP64 for FP64 dense inputs) right
    before encoding, supporting elementwise ``[..., K]`` or per-group scalar
    broadcast ``[..., G]`` (where ``K % G == 0``) gates in a single fused
    ``ConvRot + INT8`` pass on GPU.
    ``norm_weight`` may be 1-D ``[H]`` or grouped 2-D ``[G, H]``; grouped weights
    normalize each group independently over ``H`` and compose with both per-group
    ``[out, H]`` and flattened ``[out, G * H]`` weights (accepting ``[..., G, H]``
    or flattened ``[..., G * H]`` inputs). Optional ``norm_out`` (requires at least
    one ``norm_*`` option) writes the pre-rotation normalized hidden state into
    caller-owned storage (e.g. to feed an MoE router or Hyper-Connections gate mix
    while reusing the rotated INT8 snapshot for projections/experts). When ``mailbox``
    (a :class:`~piper_kernels.collectives.CollectiveMailbox`) is provided, performs an
    FP32-accumulated SUM ``all_reduce`` across ranks before residual/norm/encoding;
    for decode shapes fitting one mailbox slot with ``rows <= mailbox.specs.max_blocks``
    and ``hidden_dim <= 8192``, ``all_reduce (+ residual_add) (+ rms_norm) (+ norm_out)
    + ConvRot + INT8 quantize`` runs as a single fused Triton kernel.
    """
    validated_input = _validate_input_metadata(input, "prepare_input")
    activation_spec = validate_activation_spec(
        activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    has_norm_or_residual, _ = _check_norm_options(
        activation_fn=activation_spec.activation_fn,
        up_first=activation_spec.up_first,
        residual=residual,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
        norm_gate=norm_gate,
        norm_gate_type=norm_gate_type,
        norm_out=norm_out,
        input_gate=input_gate,
        input_gate_type=input_gate_type,
    )
    is_stacked = isinstance(weight, torch.Tensor) and weight.ndim == 3
    if is_stacked:
        if activation_spec.activation_fn is not None:
            raise ValueError("MoE input preparation does not support activation_fn")
        if activation_spec.up_first:
            raise ValueError("MoE input preparation does not support up_first=True")
        _validate_stacked_prepare_weight(weight)
    else:
        weight = _validate_supported_weight(weight)
    autocast_dtype = None if is_stacked else linear_autocast_dtype(validated_input)
    input_dtype = _autocast_effective_dtype(
        validated_input, validated_input.device.type, autocast_dtype
    )
    if (
        residual is not None or norm_out is not None or mailbox is not None
    ) and input_dtype is not validated_input.dtype:
        raise ValueError(
            "residual, norm_out, and mailbox cannot be used when autocast casts input from "
            f"{validated_input.dtype} to {input_dtype}"
        )
    weight_dtype = _autocast_effective_dtype(weight, validated_input.device.type, autocast_dtype)
    in_features, leading_shape, grouped_in_row, flatten_groups = _validate_prepare_metadata(
        validated_input,
        weight,
        input_dtype=input_dtype,
        weight_dtype=weight_dtype,
        activation_fn=activation_spec.activation_fn,
        norm_weight=norm_weight,
        min_leading_dims=1 if is_stacked else 0,
    )
    if not is_stacked:
        _validate_weight_contract(
            validated_input.device,
            weight,
            None,
            weight_dtype=weight_dtype,
        )
    converted_input = _cast_for_autocast(validated_input, input_dtype)
    norm_spec = (
        _parse_norm_spec(
            converted_input,
            residual=residual,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            norm_weight_offset=norm_weight_offset,
            norm_gate=norm_gate,
            norm_gate_type=norm_gate_type,
            norm_out=norm_out,
            input_gate=input_gate,
            input_gate_type=input_gate_type,
            grouped_in_row=grouped_in_row,
            flatten_groups=flatten_groups,
            reject_autograd=(
                is_stacked
                or isinstance(weight, QuantizedWeight)
                or residual is not None
                or norm_out is not None
                or mailbox is not None
            ),
            operator="MoE input preparation" if is_stacked else "prepare_input",
        )
        if has_norm_or_residual
        else None
    )
    collective_spec = _parse_collective_spec(
        converted_input,
        mailbox=mailbox,
        collective_timeout_ns=collective_timeout_ns,
        norm_spec=norm_spec,
    )
    converted_weight = weight if is_stacked else _cast_for_autocast(weight, weight_dtype)
    return _prepare_validated_input(
        converted_input,
        converted_weight,
        leading_shape,
        in_features,
        activation_spec,
        norm_spec,
        collective_spec,
    )


def _validate_bias_metadata(
    bias: torch.Tensor | None,
    *,
    out_features: int | torch.SymInt,
    device: torch.device,
    bias_dtype: torch.dtype | None,
    name: str,
    dense_dtype: torch.dtype | None = None,
) -> None:
    if bias is None:
        return
    if not isinstance(bias, torch.Tensor) or isinstance(bias, QuantizedWeight):
        raise TypeError(f"{name} bias must be a dense tensor or None, got {type(bias).__name__}")
    if tuple(bias.shape) != (out_features,):
        raise ValueError(f"{name} bias must have shape {(out_features,)}, got {tuple(bias.shape)}")
    if bias.device != device:
        raise ValueError(f"{name} bias must share device {device}, got {bias.device}")
    effective_dtype = bias.dtype if bias_dtype is None else bias_dtype
    if dense_dtype is not None:
        if effective_dtype is not dense_dtype:
            raise ValueError(
                f"{name} bias dtype {effective_dtype} must match weight dtype {dense_dtype}"
            )
    elif effective_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        _bias.validate_dtype(bias, name)
    if bias.layout is not torch.strided:
        raise ValueError(f"{name} bias must use strided layout")


def _validate_weight_contract(
    device: torch.device,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    weight_dtype: torch.dtype,
) -> None:
    if _is_convrot_int8(weight):
        weight._require_matrix("linear")
        validate_int8_storage(weight.qdata, weight.scale, weight.group_size, weight_dtype)
        validate_int8_activation_scale(weight.act_per_tensor_scale, device)
        if torch.is_grad_enabled() and (
            weight.scale.requires_grad or (bias is not None and bias.requires_grad)
        ):
            raise RuntimeError(
                "ConvRot linear does not support autograd; detach its inputs or use no_grad"
            )
        return
    if _is_convrot_trellis(weight):
        validate_trellis_storage(
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            weight.block_size,
            weight.group_size,
            weight_dtype,
            act_per_tensor_scale=weight.act_per_tensor_scale,
            require_contiguous=True,
        )
        if torch.is_grad_enabled() and (
            weight.scale.requires_grad
            or weight.block_scales.requires_grad
            or (bias is not None and bias.requires_grad)
        ):
            raise RuntimeError(
                "ConvRot linear does not support autograd; detach its inputs or use no_grad"
            )
        return


def _execute_convrot_int8_prepared(
    prepared: PreparedActivation,
    weight: ConvRotInt8Tensor,
    canonical_bias: torch.Tensor | None,
) -> torch.Tensor:
    assert prepared.scale is not None
    if prepared.data.device.type == "meta":
        return prepared.data.new_empty(
            (*prepared.leading_shape, weight.shape[0]), dtype=prepared.logical_dtype
        )
    if prepared.data.device.type != "cuda":
        raise ValueError(
            f"ConvRot INT8 linear requires a supported CUDA or ROCm GPU, got {prepared.data.device}"
        )
    is_compiling = torch.compiler.is_compiling()
    if not is_compiling and (
        isinstance(prepared.data, FakeTensor) or _is_fake_tensor(prepared.data)
    ):
        return int8_ops.linear_prepared(
            prepared.data,
            prepared.scale,
            weight.qdata,
            weight.scale,
            canonical_bias,
            prepared.logical_dtype,
        )
    backend = int8_backend.require_linear_backend(prepared.data)
    if is_compiling:
        return int8_ops.linear_prepared(
            prepared.data,
            prepared.scale,
            weight.qdata,
            weight.scale,
            canonical_bias,
            prepared.logical_dtype,
        )
    return backend.linear_prepared(
        prepared.data,
        prepared.scale,
        weight.qdata,
        weight.scale,
        canonical_bias,
        prepared.logical_dtype,
    )


def _execute_validated_linear_prepared(
    prepared: PreparedActivation,
    weight: torch.Tensor,
    canonical_bias: torch.Tensor | None,
) -> torch.Tensor:
    if _is_convrot_int8(weight):
        return _execute_convrot_int8_prepared(prepared, weight, canonical_bias)

    if _is_convrot_trellis(weight):
        assert prepared.scale is not None
        return trellis_ops.linear(
            prepared.data,
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            canonical_bias,
            weight.block_size,
            weight.group_size,
            prepared.scale,
            weight.dtype,
        )

    return F.linear(prepared.data, weight, canonical_bias)


def _validate_prepared_int8_snapshot(
    prepared: PreparedActivation,
    *,
    group_size: int,
    expected_scale_source: torch.Tensor | None,
    weight_type_name: str,
) -> None:
    if (
        prepared.format != "convrot_int8"
        or prepared.scale is None
        or prepared.data.dtype is not torch.int8
        or prepared.data.layout is not torch.strided
        or not prepared.data.is_contiguous()
        or tuple(prepared.data.shape) != (*prepared.leading_shape, prepared.in_features)
        or prepared.scale.dtype is not torch.float32
        or prepared.scale.layout is not torch.strided
        or not prepared.scale.is_contiguous()
        or prepared.scale.device != prepared.data.device
        or tuple(prepared.scale.shape) != tuple(prepared.leading_shape)
        or prepared.group_size != group_size
        or not same_tensor_storage(prepared.input_scale_source, expected_scale_source)
    ):
        raise ValueError(f"Prepared activation is incompatible with {weight_type_name} weight")
    if torch.is_grad_enabled() and prepared.scale.requires_grad:
        raise RuntimeError(
            "ConvRot linear does not support autograd; detach its inputs or use no_grad"
        )


def _validate_prepared_dense_snapshot(prepared: PreparedActivation) -> None:
    if (
        prepared.format != "dense"
        or prepared.data.dtype is not prepared.logical_dtype
        or prepared.data.layout is not torch.strided
        or tuple(prepared.data.shape) != (*prepared.leading_shape, prepared.in_features)
    ):
        raise ValueError(
            f"Prepared activation format {prepared.format!r} is incompatible with dense weight"
        )


def _validate_prepared_compatibility(
    prepared: PreparedActivation,
    weight: torch.Tensor,
) -> None:
    if _is_convrot_int8(weight):
        _validate_prepared_int8_snapshot(
            prepared,
            group_size=weight.group_size,
            expected_scale_source=weight.act_per_tensor_scale,
            weight_type_name="ConvRotInt8Tensor",
        )
        return
    if _is_convrot_trellis(weight):
        _validate_prepared_int8_snapshot(
            prepared,
            group_size=weight.group_size,
            expected_scale_source=None,
            weight_type_name="ConvRotTrellisTensor",
        )
        return
    _validate_prepared_dense_snapshot(prepared)


def _validate_prepared_linear_operands(
    prepared: PreparedActivation,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.dtype, torch.Tensor | None, torch.dtype | None]:
    weight = _validate_supported_weight(weight)
    if bias is not None and (
        not isinstance(bias, torch.Tensor) or isinstance(bias, QuantizedWeight)
    ):
        raise TypeError(f"Linear bias must be a dense tensor or None, got {type(bias).__name__}")
    autocast_dtype = linear_autocast_dtype(weight)
    weight_dtype = _autocast_effective_dtype(weight, prepared.data.device.type, autocast_dtype)
    bias_dtype = (
        None
        if bias is None
        else _autocast_effective_dtype(bias, prepared.data.device.type, autocast_dtype)
    )
    if weight.device != prepared.data.device:
        raise ValueError(
            f"Prepared activation and weight must share a device, "
            f"got {prepared.data.device}/{weight.device}"
        )
    if weight.shape[1] != prepared.in_features:
        raise ValueError(
            f"Weight input features {weight.shape[1]} must match prepared activation width "
            f"{prepared.in_features}"
        )
    if weight_dtype is not prepared.logical_dtype:
        raise ValueError(
            f"Weight logical dtype {weight_dtype} must match prepared activation dtype "
            f"{prepared.logical_dtype}"
        )
    _validate_prepared_compatibility(prepared, weight)
    _validate_bias_metadata(
        bias,
        out_features=weight.shape[0],
        device=weight.device,
        bias_dtype=bias_dtype,
        name="Linear",
        dense_dtype=(None if isinstance(weight, QuantizedWeight) else weight_dtype),
    )
    _validate_weight_contract(prepared.data.device, weight, bias, weight_dtype=weight_dtype)
    return weight, weight_dtype, bias, bias_dtype


def linear(
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply ``weight`` (and optional ``bias``) to a dense tensor or :class:`PreparedActivation`."""
    if isinstance(input, PreparedActivation):
        weight, weight_dtype, bias, bias_dtype = _validate_prepared_linear_operands(
            input, weight, bias
        )
        converted_weight = _cast_for_autocast(weight, weight_dtype)
        converted_bias = (
            None
            if bias is None
            else _cast_for_autocast(bias, bias_dtype if bias_dtype is not None else bias.dtype)
        )
        canonical_bias = (
            converted_bias
            if converted_bias is None or not isinstance(converted_weight, QuantizedWeight)
            else converted_bias.contiguous()
        )
        return _execute_validated_linear_prepared(input, converted_weight, canonical_bias)
    if not isinstance(input, torch.Tensor) or isinstance(input, QuantizedWeight):
        raise TypeError(
            f"Expected dense torch.Tensor or PreparedActivation, got {type(input).__name__}"
        )
    return F.linear(input, weight, bias)


def _normalize_projection(spec: LinearProjectionSpec) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(spec, torch.Tensor):
        return _validate_supported_weight(spec), None
    if isinstance(spec, tuple) and len(spec) == 2:
        weight, bias = spec
        if bias is not None and (
            not isinstance(bias, torch.Tensor) or isinstance(bias, QuantizedWeight)
        ):
            raise TypeError(
                f"Linear bias must be a dense tensor or None, got {type(bias).__name__}"
            )
        return _validate_supported_weight(weight), bias
    raise TypeError("Each projection must be a weight tensor or a (weight, bias) pair")


type _PrepDescriptor = tuple[PreparedActivationFormat, torch.dtype, int, torch.Tensor | None]
type _PreparedSpec = tuple[torch.Tensor, torch.Tensor | None, int | torch.SymInt, _PrepDescriptor]


def _weight_prep_descriptor(weight: torch.Tensor) -> _PrepDescriptor:
    if _is_convrot_int8(weight):
        return (
            "convrot_int8",
            weight.dtype,
            weight.group_size,
            weight.act_per_tensor_scale,
        )
    if _is_convrot_trellis(weight):
        return ("convrot_int8", weight.dtype, weight.group_size, None)
    return ("dense", weight.dtype, 0, None)


def _descriptors_match(left: _PrepDescriptor, right: _PrepDescriptor) -> bool:
    l_fmt, l_dtype, l_gs, l_scale = left
    r_fmt, r_dtype, r_gs, r_scale = right
    return (
        l_fmt == r_fmt
        and l_dtype is r_dtype
        and l_gs == r_gs
        and same_tensor_storage(l_scale, r_scale)
    )


def _find_matching_prepared_index(
    cache: list[tuple[_PrepDescriptor, PreparedActivation]],
    descriptor: _PrepDescriptor,
) -> int | None:
    for idx, (cached_descriptor, _prepared) in enumerate(cache):
        if _descriptors_match(cached_descriptor, descriptor):
            return idx
    return None


def _group_batched_projections(
    prepared_specs: Sequence[_PreparedSpec],
    prepared_per_spec: Sequence[tuple[int, PreparedActivation]],
) -> tuple[
    dict[tuple[int, torch.dtype], list[tuple[int, ConvRotInt8Tensor, torch.Tensor | None]]],
    dict[tuple[int, int, torch.dtype], list[tuple[int, ConvRotTrellisTensor, torch.Tensor | None]]],
    dict[tuple[int, torch.dtype], list[tuple[int, torch.Tensor, torch.Tensor | None]]],
]:
    int8_groups: dict[
        tuple[int, torch.dtype],
        list[tuple[int, ConvRotInt8Tensor, torch.Tensor | None]],
    ] = {}
    trellis_groups: dict[
        tuple[int, int, torch.dtype],
        list[tuple[int, ConvRotTrellisTensor, torch.Tensor | None]],
    ] = {}
    float_groups: dict[
        tuple[int, torch.dtype],
        list[tuple[int, torch.Tensor, torch.Tensor | None]],
    ] = {}
    grad_enabled = torch.is_grad_enabled()

    for idx, ((weight, bias, _in_f, _desc), (prep_idx, prepared)) in enumerate(
        zip(prepared_specs, prepared_per_spec, strict=True)
    ):
        if _is_convrot_int8(weight):
            int8_groups.setdefault((prep_idx, weight.dtype), []).append((idx, weight, bias))
        elif _is_convrot_trellis(weight):
            trellis_groups.setdefault((prep_idx, weight.block_size, weight.dtype), []).append(
                (idx, weight, bias)
            )
        elif (
            not isinstance(weight, QuantizedWeight)
            and weight.device.type in ("cuda", "meta")
            and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and not (
                grad_enabled
                and (
                    prepared.data.requires_grad
                    or weight.requires_grad
                    or (bias is not None and bias.requires_grad)
                )
            )
        ):
            float_groups.setdefault((prep_idx, weight.dtype), []).append((idx, weight, bias))
    return int8_groups, trellis_groups, float_groups


def _execute_batched_projections(
    prepared_specs: Sequence[_PreparedSpec],
    prepared_per_spec: Sequence[tuple[int, PreparedActivation]],
) -> tuple[torch.Tensor, ...]:
    """Batch compatible sibling INT8, Trellis, and float projections into fused launches."""
    outputs: list[torch.Tensor | None] = [None] * len(prepared_specs)
    int8_groups, trellis_groups, float_groups = _group_batched_projections(
        prepared_specs, prepared_per_spec
    )

    for (_prep_idx, logical_dtype), entries in int8_groups.items():
        if len(entries) < 2:
            continue
        prepared = prepared_per_spec[entries[0][0]][1]
        assert prepared.scale is not None
        batch_outs = int8_ops.linear_projections(
            prepared.data,
            prepared.scale,
            [w.qdata for _, w, _ in entries],
            [w.scale for _, w, _ in entries],
            [b for _, _, b in entries],
            logical_dtype,
        )
        for (idx, _, _), out in zip(entries, batch_outs, strict=True):
            outputs[idx] = out

    for (_prep_idx, block_size, logical_dtype), entries in trellis_groups.items():
        if len(entries) < 2:
            continue
        prepared = prepared_per_spec[entries[0][0]][1]
        assert prepared.scale is not None
        batch_outs = trellis_ops.linear_projections(
            prepared.data,
            prepared.scale,
            [w.bitstreams for _, w, _ in entries],
            [w.block_scales for _, w, _ in entries],
            [w.scale for _, w, _ in entries],
            [w.row_offsets for _, w, _ in entries],
            [b for _, _, b in entries],
            block_size,
            logical_dtype,
        )
        for (idx, _, _), out in zip(entries, batch_outs, strict=True):
            outputs[idx] = out

    for (_prep_idx, _dtype), entries in float_groups.items():
        if len(entries) < 2 and not _multi_gemv_triton.is_single_narrow_gemv_eligible(
            entries[0][1]
        ):
            continue
        prepared = prepared_per_spec[entries[0][0]][1]
        batch_outs = _multi_gemv_triton.unquantized_linear_projections(
            prepared.data,
            [w for _, w, _ in entries],
            [b for _, _, b in entries],
        )
        for (idx, _, _), out in zip(entries, batch_outs, strict=True):
            outputs[idx] = out

    for idx, ((weight, bias, _in_f, _desc), (_prep_idx, prepared)) in enumerate(
        zip(prepared_specs, prepared_per_spec, strict=True)
    ):
        if outputs[idx] is None:
            outputs[idx] = _execute_validated_linear_prepared(prepared, weight, bias)

    return tuple(out for out in outputs if out is not None)


def _validate_projection_siblings(
    validated_input: torch.Tensor,
    normalized: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    autocast_dtype: torch.dtype | None,
    input_dtype: torch.dtype,
    activation_fn: InputActivation | None,
    norm_weight: torch.Tensor | None = None,
) -> tuple[
    list[
        tuple[
            torch.Tensor, torch.dtype, torch.Tensor | None, torch.dtype | None, int | torch.SymInt
        ]
    ],
    bool,
    tuple[int | torch.SymInt, ...],
    bool,
    bool,
]:
    validated_specs: list[
        tuple[
            torch.Tensor, torch.dtype, torch.Tensor | None, torch.dtype | None, int | torch.SymInt
        ]
    ] = []
    any_quantized = False
    leading_shape: tuple[int | torch.SymInt, ...] = tuple(validated_input.shape[:-1])
    grouped_in_row = False
    flatten_groups = False
    expected_in_features: int | torch.SymInt | None = None
    if not normalized and norm_weight is not None and norm_weight.ndim == 2:
        g, h = norm_weight.shape
        if not (
            validated_input.ndim >= 2
            and validated_input.shape[-2] == g
            and validated_input.shape[-1] == h
        ) and (validated_input.shape[-1] == g * h):
            grouped_in_row = True
    for weight, bias in normalized:
        if isinstance(weight, QuantizedWeight):
            any_quantized = True
        weight_dtype = _autocast_effective_dtype(
            weight, validated_input.device.type, autocast_dtype
        )
        in_features, cur_leading, cur_grouped, cur_flatten = _validate_prepare_metadata(
            validated_input,
            weight,
            input_dtype=input_dtype,
            weight_dtype=weight_dtype,
            activation_fn=activation_fn,
            norm_weight=norm_weight,
        )
        if expected_in_features is None:
            expected_in_features = in_features
            leading_shape = cur_leading
            grouped_in_row = cur_grouped
            flatten_groups = cur_flatten
        elif in_features != expected_in_features or cur_flatten != flatten_groups:
            raise ValueError(
                f"All sibling projections must share in_features {expected_in_features}, "
                f"got {in_features}"
            )
        bias_dtype = (
            None
            if bias is None
            else _autocast_effective_dtype(bias, validated_input.device.type, autocast_dtype)
        )
        _validate_bias_metadata(
            bias,
            out_features=weight.shape[0],
            device=weight.device,
            bias_dtype=bias_dtype,
            name="Linear",
            dense_dtype=(None if isinstance(weight, QuantizedWeight) else weight_dtype),
        )
        _validate_weight_contract(validated_input.device, weight, bias, weight_dtype=weight_dtype)
        validated_specs.append((weight, weight_dtype, bias, bias_dtype, in_features))
    return validated_specs, any_quantized, leading_shape, grouped_in_row, flatten_groups


def _convert_projection_specs(
    validated_specs: Sequence[
        tuple[
            torch.Tensor, torch.dtype, torch.Tensor | None, torch.dtype | None, int | torch.SymInt
        ]
    ],
    *,
    warmup_only: bool = False,
) -> tuple[list[_PreparedSpec], int]:
    prepared_specs: list[_PreparedSpec] = []
    unique_descriptors: list[_PrepDescriptor] = []
    for weight, weight_dtype, bias, bias_dtype, in_features in validated_specs:
        converted_weight = _cast_for_autocast(weight, weight_dtype)
        converted_bias = (
            None
            if bias is None
            else _cast_for_autocast(bias, bias_dtype if bias_dtype is not None else bias.dtype)
        )
        canonical_bias = (
            converted_bias
            if (
                converted_bias is None
                or warmup_only
                or not isinstance(converted_weight, QuantizedWeight)
            )
            else converted_bias.contiguous()
        )
        descriptor = _weight_prep_descriptor(converted_weight)
        if not any(_descriptors_match(existing, descriptor) for existing in unique_descriptors):
            unique_descriptors.append(descriptor)
        prepared_specs.append((converted_weight, canonical_bias, in_features, descriptor))
    return prepared_specs, len(unique_descriptors)


def _prepare_projection_inputs(
    converted_input: torch.Tensor,
    prepared_specs: Sequence[_PreparedSpec],
    num_unique_descriptors: int,
    leading_shape: tuple[int | torch.SymInt, ...],
    activation_spec: ActivationSpec,
    norm_spec: _NormSpec | None,
    collective_spec: _CollectiveSpec | None,
    *,
    warmup_only: bool = False,
) -> list[tuple[int, PreparedActivation]]:
    """Prepare and deduplicate sibling inputs, fusing ``norm_out`` into ConvRot when eligible."""
    cache: list[tuple[_PrepDescriptor, PreparedActivation]] = []
    prep_input = converted_input
    prep_norm_spec = norm_spec
    prep_collective_spec = collective_spec
    if (norm_spec is not None or collective_spec is not None) and num_unique_descriptors > 1:
        can_fuse_norm_out = (
            norm_spec is not None
            and norm_spec.has_rms_norm
            and activation_spec.activation_fn is None
            and not activation_spec.up_first
        )
        quant_spec = (
            next((s for s in prepared_specs if s[3][0] == "convrot_int8"), None)
            if can_fuse_norm_out
            else None
        )
        if quant_spec is not None:
            assert norm_spec is not None
            quant_weight, _, quant_in_features, quant_descriptor = quant_spec
            norm_buf = torch.empty(
                converted_input.shape,
                dtype=converted_input.dtype,
                device=converted_input.device,
            )
            fused_prepared = _prepare_validated_input(
                converted_input,
                quant_weight,
                leading_shape,
                quant_in_features,
                activation_spec,
                replace(norm_spec, norm_out=norm_buf),
                collective_spec,
            )
            cache.append((quant_descriptor, fused_prepared))
            prep_input = norm_buf.flatten(-2) if norm_spec.flatten_groups else norm_buf
        else:
            prep_input = _apply_collective_norm_or_residual(
                converted_input, collective_spec, norm_spec
            )
        if warmup_only:
            return []
        prep_norm_spec = None
        prep_collective_spec = None

    prepared_per_spec: list[tuple[int, PreparedActivation]] = []
    for converted_weight, _canonical_bias, in_features, descriptor in prepared_specs:
        match_idx = _find_matching_prepared_index(cache, descriptor)
        if match_idx is None:
            prepared = _prepare_validated_input(
                prep_input,
                converted_weight,
                leading_shape,
                in_features,
                activation_spec,
                prep_norm_spec,
                prep_collective_spec,
            )
            if warmup_only:
                return []
            match_idx = len(cache)
            cache.append((descriptor, prepared))
        prepared_per_spec.append((match_idx, cache[match_idx][1]))
    return prepared_per_spec


def _run_prepared_linear_projections(
    prepared: PreparedActivation,
    projections: Sequence[LinearProjectionSpec],
) -> tuple[torch.Tensor, ...]:
    if isinstance(projections, torch.Tensor):
        raise TypeError("projections must be a sequence of weights or (weight, bias) pairs")
    normalized = [_normalize_projection(spec) for spec in projections]
    validated_specs: list[
        tuple[
            torch.Tensor, torch.dtype, torch.Tensor | None, torch.dtype | None, int | torch.SymInt
        ]
    ] = []
    any_quantized = False
    for weight, bias in normalized:
        if isinstance(weight, QuantizedWeight):
            any_quantized = True
        v_weight, weight_dtype, v_bias, bias_dtype = _validate_prepared_linear_operands(
            prepared, weight, bias
        )
        validated_specs.append((v_weight, weight_dtype, v_bias, bias_dtype, prepared.in_features))
    if any_quantized:
        if prepared.data.device.type not in ("cuda", "meta"):
            raise ValueError(
                "Quantized linear projections require a supported CUDA or ROCm GPU, "
                f"got {prepared.data.device}"
            )
        if prepared.data.device.type == "cuda" and (
            torch.compiler.is_compiling()
            or not (isinstance(prepared.data, FakeTensor) or _is_fake_tensor(prepared.data))
        ):
            int8_backend.require_linear_backend(prepared.data)
    if not normalized:
        return ()
    prepared_specs, _ = _convert_projection_specs(validated_specs)
    prepared_per_spec = [(0, prepared) for _ in prepared_specs]
    return _execute_batched_projections(prepared_specs, prepared_per_spec)


def linear_projections(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    projections: Sequence[LinearProjectionSpec],
    *,
    activation_fn: InputActivation | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float | None = None,
    norm_gate: torch.Tensor | None = None,
    norm_gate_type: NormGateType = "silu",
    input_gate: torch.Tensor | None = None,
    input_gate_type: NormGateType = "sigmoid",
    mailbox: CollectiveMailbox | None = None,
    collective_timeout_ns: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Run multiple sibling linear projections sharing ``input`` with shared preparation.

    ``input`` may be a dense floating-point tensor or an already-prepared
    :class:`PreparedActivation` (mutually exclusive with ``activation_fn``,
    ``up_first``, ``residual``, ``norm_*``, ``input_gate``, and ``mailbox``).
    Each element of ``projections`` is either a 2-D weight tensor or a
    ``(weight, bias)`` tuple. Sibling weights sharing the same preparation contract
    (including mixed ``ConvRotInt8Tensor`` and ``ConvRotTrellisTensor`` weights with
    matching ``group_size``) share a single input preparation call.

    Optional ``residual``, ``norm_*`` (including grouped 2-D ``norm_weight: [G, H]``),
    ``input_gate`` / ``input_gate_type``, and ``mailbox`` / ``collective_timeout_ns``
    arguments follow the same contract as :func:`prepare_input` (including disjoint
    ``residual`` storage from sibling weights, biases, and ``input_gate``): when all
    siblings share one preparation descriptor, ``(all_reduce +) (residual_add +)
    (rms_norm | input_gate)`` fuses directly into that single preparation pass; when
    siblings span multiple preparation formats, the collective, residual update, and
    norm/gate still run once (fusing ``norm_out`` into the first ``ConvRot``
    preparation pass whenever ``norm_*`` is active) so neither ``mailbox`` nor
    ``residual`` is ever applied twice.
    """
    if isinstance(input, PreparedActivation):
        if (
            any(
                opt is not None
                for opt in (
                    activation_fn,
                    gate_bound,
                    up_bound,
                    gate_alpha,
                    up_bias,
                    residual,
                    norm_weight,
                    norm_eps,
                    norm_weight_offset,
                    norm_gate,
                    input_gate,
                    mailbox,
                    collective_timeout_ns,
                )
            )
            or up_first
        ):
            raise ValueError(
                "Cannot combine PreparedActivation input with activation_fn, up_first, "
                "residual, norm_*, input_gate, or mailbox options"
            )
        return _run_prepared_linear_projections(input, projections)
    validated_input = _validate_input_metadata(input, "linear_projections")
    if isinstance(projections, torch.Tensor):
        raise TypeError("projections must be a sequence of weights or (weight, bias) pairs")
    activation_spec = validate_activation_spec(
        activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    has_norm_or_residual, _ = _check_norm_options(
        activation_fn=activation_spec.activation_fn,
        up_first=activation_spec.up_first,
        residual=residual,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
        norm_gate=norm_gate,
        norm_gate_type=norm_gate_type,
        input_gate=input_gate,
        input_gate_type=input_gate_type,
    )
    normalized = [_normalize_projection(spec) for spec in projections]
    autocast_dtype = linear_autocast_dtype(validated_input)
    input_dtype = _autocast_effective_dtype(
        validated_input, validated_input.device.type, autocast_dtype
    )
    if (residual is not None or mailbox is not None) and input_dtype is not validated_input.dtype:
        raise ValueError(
            "residual and mailbox cannot be used when autocast casts input from "
            f"{validated_input.dtype} to {input_dtype}"
        )

    # Validate all sibling metadata up front before mutating, allocating, or casting any tensor.
    validated_specs, any_quantized, leading_shape, grouped_in_row, flatten_groups = (
        _validate_projection_siblings(
            validated_input,
            normalized,
            autocast_dtype=autocast_dtype,
            input_dtype=input_dtype,
            activation_fn=activation_spec.activation_fn,
            norm_weight=norm_weight,
        )
    )
    converted_input = _cast_for_autocast(validated_input, input_dtype)
    norm_spec = (
        _parse_norm_spec(
            converted_input,
            residual=residual,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            norm_weight_offset=norm_weight_offset,
            norm_gate=norm_gate,
            norm_gate_type=norm_gate_type,
            input_gate=input_gate,
            input_gate_type=input_gate_type,
            grouped_in_row=grouped_in_row,
            flatten_groups=flatten_groups,
            reject_autograd=any_quantized or residual is not None or mailbox is not None,
            operator="linear_projections",
        )
        if has_norm_or_residual
        else None
    )
    collective_spec = _parse_collective_spec(
        converted_input,
        mailbox=mailbox,
        collective_timeout_ns=collective_timeout_ns,
        norm_spec=norm_spec,
    )
    if any_quantized:
        if validated_input.device.type not in ("cuda", "meta"):
            raise ValueError(
                "Quantized linear projections require a supported CUDA or ROCm GPU, "
                f"got {validated_input.device}"
            )
        if validated_input.device.type == "cuda" and (
            torch.compiler.is_compiling()
            or not (isinstance(validated_input, FakeTensor) or _is_fake_tensor(validated_input))
        ):
            int8_backend.require_linear_backend(validated_input)
    if not normalized:
        if collective_spec is not None or (
            norm_spec is not None and norm_spec.residual is not None
        ):
            res_only = (
                _NormSpec(
                    residual=norm_spec.residual,
                    has_rms_norm=False,
                    weight=None,
                    eps=1e-6,
                    weight_offset=0.0,
                    gate=None,
                    gate_type="silu",
                )
                if (norm_spec is not None and norm_spec.residual is not None)
                else None
            )
            _apply_collective_norm_or_residual(converted_input, collective_spec, res_only)
        return ()

    warmup_only = collective_spec is not None and collective_spec.mailbox._is_warmup_only()
    prepared_specs, num_unique_descriptors = _convert_projection_specs(
        validated_specs, warmup_only=warmup_only
    )
    prepared_per_spec = _prepare_projection_inputs(
        converted_input,
        prepared_specs,
        num_unique_descriptors,
        leading_shape,
        activation_spec,
        norm_spec,
        collective_spec,
        warmup_only=warmup_only,
    )
    if warmup_only:
        return tuple(
            torch.empty(
                (*leading_shape, w.shape[0]),
                dtype=w.dtype,
                device=converted_input.device,
            )
            for w, _, _, _ in prepared_specs
        )
    return _execute_batched_projections(prepared_specs, prepared_per_spec)


__all__ = [
    "LinearProjectionSpec",
    "PreparedActivation",
    "PreparedActivationFormat",
    "linear",
    "linear_projections",
    "prepare_input",
]
