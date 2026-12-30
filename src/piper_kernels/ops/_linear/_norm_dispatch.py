"""Collective all-reduce, RMSNorm, residual add, and input-gate helpers for linear ops."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._rms_norm import Norm, NormGateType, rms_norm_impl
from piper_kernels._validation import (
    INT64_MAX,
    autocast_disabled,
    check_tensor_mutability,
    reject_autograd,
    require_int_in_range,
    require_strided,
)
from piper_kernels.collectives import CollectiveMailbox, all_reduce

from .validation import NormSpec


def can_view_2d(tensor: torch.Tensor, *, flatten_groups: bool = False) -> bool:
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


def as_2d_view(
    tensor: torch.Tensor,
    rows: int | torch.SymInt,
    width: int | torch.SymInt,
    *,
    flatten_groups: bool = False,
) -> torch.Tensor:
    """Reshape a zero-copy 2-D-viewable tensor into ``(rows, width)``."""
    if flatten_groups:
        return tensor.view(rows, width)
    if tensor.ndim == 2:
        return tensor
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    return tensor.view(rows, width)


@dataclass(frozen=True, slots=True)
class CollectiveSpec:
    """Validated optional all-reduce mailbox specification for input preparation."""

    mailbox: CollectiveMailbox
    timeout_ns: int


def _validate_collective_input(x: torch.Tensor, device: torch.device) -> None:
    require_strided(x, name="input", allow_neg_conj=False)
    reject_autograd(x, operator="piper_kernels.collectives")
    if x.device != device:
        raise ValueError(f"input must be on {device}, got {x.device}")
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if x.dtype not in supported_dtypes:
        raise ValueError(f"input dtype must be one of {supported_dtypes}, got {x.dtype}")
    if not x.is_contiguous():
        raise ValueError("input must be contiguous")


def parse_collective_spec(
    x: torch.Tensor,
    *,
    mailbox: CollectiveMailbox | None,
    collective_timeout_ns: int | None,
    norm_spec: NormSpec | None,
) -> CollectiveSpec | None:
    """Validate and bundle optional all-reduce mailbox parameters."""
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
    _validate_collective_input(x, mb.device)
    if norm_spec is not None:
        if norm_spec.input_norm_weight is not None and (
            norm_spec.input_norm_weight.is_neg() or norm_spec.input_norm_weight.is_conj()
        ):
            raise ValueError(
                "input_norm.weight must not use negated or conjugated views with mailbox"
            )
        if norm_spec.weight is not None and (
            norm_spec.weight.is_neg() or norm_spec.weight.is_conj()
        ):
            raise ValueError("norm.weight must not use negated or conjugated views with mailbox")
        if norm_spec.gate is not None and (norm_spec.gate.is_neg() or norm_spec.gate.is_conj()):
            gate_name = "norm.gate" if norm_spec.has_rms_norm else "input_gate"
            raise ValueError(f"{gate_name} must not use negated or conjugated views with mailbox")
        if norm_spec.residual is not None:
            check_tensor_mutability(norm_spec.residual, name="residual")
            if not can_view_2d(norm_spec.residual, flatten_groups=norm_spec.flatten_groups):
                raise ValueError(
                    "residual must be contiguous or 2-D row-strided with unit last stride "
                    "when mailbox is provided"
                )
        if norm_spec.norm_out is not None and not can_view_2d(
            norm_spec.norm_out, flatten_groups=norm_spec.flatten_groups
        ):
            raise ValueError(
                "norm_out must be contiguous or 2-D row-strided with unit last stride "
                "when mailbox is provided"
            )
    return CollectiveSpec(mailbox=mb, timeout_ns=resolved_timeout)


def _apply_input_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    gate_type: NormGateType,
    broadcast_width: int,
) -> torch.Tensor:
    with autocast_disabled(x.device):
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


def apply_norm_or_residual_fallback(
    x: torch.Tensor,
    norm_spec: NormSpec,
    *,
    residual_only: bool = False,
) -> torch.Tensor:
    """Apply unfused sandwich norm, residual add, RMSNorm, and optional input gate."""
    if norm_spec.has_rms_norm or norm_spec.input_norm is not None:
        if (
            not residual_only
            and norm_spec.has_rms_norm
            and norm_spec.grouped_in_row
            and not norm_spec.flatten_groups
        ):
            assert norm_spec.norm is not None
            assert norm_spec.weight is not None
            g, h = norm_spec.weight.shape
            gate_in = None if norm_spec.gate is None else norm_spec.gate.unflatten(-1, (g, h))
            res_in = (
                None if norm_spec.residual is None else norm_spec.residual.unflatten(-1, (g, h))
            )
            direct_out = (
                norm_spec.norm_out.unflatten(-1, (g, h))
                if norm_spec.norm_out is not None and norm_spec.norm_out.is_contiguous()
                else None
            )
            norm_in = (
                norm_spec.norm
                if gate_in is None
                else Norm._create(
                    name="rms",
                    weight=norm_spec.weight,
                    bias=None,
                    eps=norm_spec.eps,
                    weight_offset=norm_spec.weight_offset,
                    gate=gate_in,
                    gate_type=norm_spec.gate_type,
                    norm_before_gate=norm_spec.norm_before_gate,
                )
            )
            with autocast_disabled(x.device):
                out_unflat = rms_norm_impl(
                    x.unflatten(-1, (g, h)), norm_in, residual=res_in, out=direct_out
                )
            wrote_directly = direct_out is not None and out_unflat is direct_out
            out = out_unflat.flatten(-2)
        else:
            norm_arg = None if residual_only else norm_spec.norm
            direct_out = (
                norm_spec.residual
                if (norm_arg is None and (residual_only or norm_spec.gate is not None))
                else (
                    norm_spec.norm_out
                    if norm_spec.norm_out is not None and norm_spec.norm_out.is_contiguous()
                    else None
                )
            )
            with autocast_disabled(x.device):
                out = rms_norm_impl(
                    x,
                    norm_arg,
                    residual=norm_spec.residual,
                    input_norm=norm_spec.input_norm,
                    out=direct_out,
                )
            wrote_directly = direct_out is not None and out is direct_out
        if not residual_only and norm_spec.norm_out is not None and x.device.type != "meta":
            if wrote_directly:
                if not torch.compiler.is_compiling():
                    torch.autograd.graph.increment_version(norm_spec.norm_out)
            else:
                norm_spec.norm_out.copy_(out)
        if residual_only:
            return out
        current = out.flatten(-2) if norm_spec.flatten_groups else out
        if not norm_spec.has_rms_norm and norm_spec.gate is not None:
            return _apply_input_gate(
                current, norm_spec.gate, norm_spec.gate_type, norm_spec.gate_broadcast_width
            )
        return current
    current = x
    if norm_spec.residual is not None:
        residual = norm_spec.residual
        if current.device.type == "meta" or (
            not isinstance(current.numel(), torch.SymInt) and current.numel() == 0
        ):
            return torch.empty(current.shape, dtype=current.dtype, device=current.device)
        with autocast_disabled(current.device):
            updated = (residual.to(torch.float32) + current.to(torch.float32)).to(residual.dtype)
            residual.copy_(updated)
            current = updated
    if not residual_only and norm_spec.gate is not None:
        return _apply_input_gate(
            current, norm_spec.gate, norm_spec.gate_type, norm_spec.gate_broadcast_width
        )
    return current


def apply_collective_norm_or_residual(
    x: torch.Tensor,
    collective_spec: CollectiveSpec | None,
    norm_spec: NormSpec | None,
    *,
    residual_only: bool = False,
) -> torch.Tensor:
    """Apply optional collective all-reduce, sandwich norm, residual add, RMSNorm, and gate."""
    if collective_spec is None:
        return (
            x
            if norm_spec is None
            else apply_norm_or_residual_fallback(x, norm_spec, residual_only=residual_only)
        )
    mb = collective_spec.mailbox
    if norm_spec is None:
        return all_reduce(x, mb, timeout_ns=collective_spec.timeout_ns)
    if residual_only:
        return all_reduce(
            x,
            mb,
            residual=norm_spec.residual,
            input_norm=norm_spec.input_norm,
            timeout_ns=collective_spec.timeout_ns,
        )
    if norm_spec.weight is not None and norm_spec.weight.ndim == 2:
        reduced = all_reduce(x, mb, timeout_ns=collective_spec.timeout_ns)
        return (
            (reduced.flatten(-2) if norm_spec.flatten_groups else reduced)
            if mb._is_warmup_only()
            else apply_norm_or_residual_fallback(reduced, norm_spec)
        )
    if not norm_spec.has_rms_norm and norm_spec.gate is not None:
        reduced = all_reduce(
            x,
            mb,
            residual=norm_spec.residual,
            input_norm=norm_spec.input_norm,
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
        x,
        mb,
        out=out_arg,
        residual=norm_spec.residual,
        input_norm=norm_spec.input_norm,
        norm=norm_spec.norm,
        timeout_ns=collective_spec.timeout_ns,
    )
    if not mb._is_warmup_only() and norm_out is not None and out_arg is None and result.numel() > 0:
        norm_out.copy_(result)
    return result


__all__ = [
    "CollectiveSpec",
    "apply_collective_norm_or_residual",
    "apply_norm_or_residual_fallback",
    "as_2d_view",
    "can_view_2d",
    "parse_collective_spec",
]
