"""Layer 0 generalized RMSNorm validation, reference, and Triton execution helpers.

Shared across ``ops/`` (public ``rms_norm``, fused ``prepare_input``) and
``collectives/`` (``all_reduce`` epilogue fallback) so every domain uses one
exact mathematical and validation contract without crossing layer boundaries.
"""

from __future__ import annotations

import torch
from torch._guards import detect_fake_mode

from piper_kernels._triton import runtime
from piper_kernels._validation import reject_autograd, require_strided, validate_finite_float

from ._host import (
    can_launch_rms_norm,
    collapse_1d_elem_stride,
    collapse_2d_row_stride,
    collapse_outer_dims,
    collapse_outer_dims_with_residual,
    rms_norm_triton,
)
from .reference import (
    NormGateType,
    ResidualScaleMode,
    apply_residual_combine_reference,
    rms_norm_reference,
)
from .triton import rms_norm_kernel

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_VALID_NORM_GATE_TYPES = frozenset({"silu", "sigmoid"})
_VALID_RESIDUAL_SCALE_MODES = frozenset({"identity", "hc_sigmoid"})


def validate_rms_norm_residual(
    residual: torch.Tensor,
    *,
    x: torch.Tensor,
    allow_broadcast_group: bool = False,
) -> None:
    """Validate optional in-place ``residual`` operand metadata for RMSNorm."""
    require_strided(residual, name="residual", allow_neg_conj=False)
    if residual.device != x.device:
        raise ValueError(f"residual must be on {x.device}, got {residual.device}")
    if residual.dtype is not x.dtype:
        raise ValueError(f"residual dtype must match x ({x.dtype}), got {residual.dtype}")
    if allow_broadcast_group:
        if residual.ndim < 2 or tuple(x.shape) != (*residual.shape[:-2], residual.shape[-1]):
            raise ValueError(
                "residual_scale requires residual shape [..., num_groups, hidden_dim] matching "
                f"x shape [..., hidden_dim], got residual {tuple(residual.shape)} and "
                f"x {tuple(x.shape)}"
            )
    elif tuple(residual.shape) != tuple(x.shape):
        raise ValueError(
            f"residual shape {tuple(residual.shape)} must match x shape {tuple(x.shape)}"
        )
    if (
        not torch.compiler.is_compiling()
        and residual.is_inference()
        and not torch.is_inference_mode_enabled()
    ):
        raise RuntimeError(
            "Inplace update to inference tensor outside InferenceMode is not allowed."
        )
    if (
        not torch.compiler.is_compiling()
        and not residual.is_contiguous()
        and not any(isinstance(d, torch.SymInt) for d in residual.shape)
        and not any(isinstance(s, torch.SymInt) for s in residual.stride())
        and residual.numel() > 0
        and any(
            size > 1 and stride <= 0
            for size, stride in zip(residual.shape, residual.stride(), strict=True)
        )
    ):
        raise ValueError("residual must not use broadcast or negative strides")


def _validate_residual_scale(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    residual_scale: torch.Tensor | None,
    residual_scale_mode: str,
) -> None:
    if residual_scale_mode not in _VALID_RESIDUAL_SCALE_MODES:
        raise ValueError(
            f"residual_scale_mode must be one of {sorted(_VALID_RESIDUAL_SCALE_MODES)}, "
            f"got {residual_scale_mode!r}"
        )
    if residual_scale is None:
        if residual_scale_mode != "identity":
            raise ValueError("residual_scale_mode requires residual_scale to be provided")
        return
    if residual is None:
        raise ValueError("residual_scale requires residual to be provided")
    require_strided(residual_scale, name="residual_scale", allow_neg_conj=True)
    if residual_scale.device != x.device:
        raise ValueError(f"residual_scale must be on {x.device}, got {residual_scale.device}")
    if residual_scale.dtype not in (x.dtype, torch.float32):
        raise ValueError(
            f"residual_scale dtype must match x ({x.dtype}) or float32, got {residual_scale.dtype}"
        )
    if tuple(residual_scale.shape) != tuple(residual.shape[:-1]):
        raise ValueError(
            f"residual_scale shape {tuple(residual_scale.shape)} must match "
            f"residual leading+group shape {tuple(residual.shape[:-1])}"
        )


def _validate_residual_aux(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    residual_aux: torch.Tensor | None,
    residual_aux_gate: torch.Tensor | None,
) -> None:
    if residual_aux is not None:
        if residual is None:
            raise ValueError("residual_aux requires residual to be provided")
        require_strided(residual_aux, name="residual_aux", allow_neg_conj=True)
        if residual_aux.device != x.device:
            raise ValueError(f"residual_aux must be on {x.device}, got {residual_aux.device}")
        if residual_aux.dtype not in (x.dtype, torch.float32):
            raise ValueError(
                f"residual_aux dtype must match x ({x.dtype}) or float32, got {residual_aux.dtype}"
            )
        if tuple(residual_aux.shape) != tuple(x.shape):
            raise ValueError(
                f"residual_aux shape {tuple(residual_aux.shape)} must match "
                f"x shape {tuple(x.shape)}"
            )
    if residual_aux_gate is None:
        return
    if residual_aux is None:
        raise ValueError("residual_aux_gate requires residual_aux to be provided")
    require_strided(residual_aux_gate, name="residual_aux_gate", allow_neg_conj=True)
    if residual_aux_gate.device != x.device:
        raise ValueError(f"residual_aux_gate must be on {x.device}, got {residual_aux_gate.device}")
    if residual_aux_gate.dtype not in (x.dtype, torch.float32):
        raise ValueError(
            f"residual_aux_gate dtype must match x ({x.dtype}) or float32, "
            f"got {residual_aux_gate.dtype}"
        )
    expected_scalar = tuple(x.shape[:-1])
    expected_col = (*expected_scalar, 1)
    if tuple(residual_aux_gate.shape) not in (expected_scalar, expected_col):
        raise ValueError(
            f"residual_aux_gate shape {tuple(residual_aux_gate.shape)} must match "
            f"{expected_col} or {expected_scalar}"
        )


def _validate_residual_combine_extras(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    residual_scale: torch.Tensor | None,
    residual_scale_mode: str,
    residual_aux: torch.Tensor | None,
    residual_aux_gate: torch.Tensor | None,
) -> None:
    _validate_residual_scale(x, residual, residual_scale, residual_scale_mode)
    _validate_residual_aux(x, residual, residual_aux, residual_aux_gate)


def _validate_rms_norm_weight(
    weight: torch.Tensor | None,
    *,
    norm_target: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    resolved_offset: float,
) -> None:
    hidden_dim = norm_target.shape[-1]
    if weight is None:
        if isinstance(resolved_offset, torch.SymFloat):
            torch._check(
                resolved_offset == 0.0, lambda: "weight_offset requires weight to be provided"
            )
        elif resolved_offset != 0.0:
            raise ValueError("weight_offset requires weight to be provided")
        return
    require_strided(weight, name="weight", allow_neg_conj=True)
    if weight.device != device:
        raise ValueError(f"weight must be on {device}, got {weight.device}")
    if weight.dtype not in (dtype, torch.float32):
        raise ValueError(f"weight dtype must match x ({dtype}) or float32, got {weight.dtype}")
    if weight.ndim == 1:
        if weight.shape[0] != hidden_dim:
            raise ValueError(f"weight must have shape [{hidden_dim}], got {tuple(weight.shape)}")
        return
    if weight.ndim == 2:
        if norm_target.ndim < 2:
            raise ValueError(
                "2-D grouped weight requires x with at least 2 dimensions, "
                f"got x shape {tuple(norm_target.shape)} and weight shape {tuple(weight.shape)}"
            )
        if weight.shape[0] != norm_target.shape[-2] or weight.shape[1] != hidden_dim:
            raise ValueError(
                f"weight must have shape [{hidden_dim}] or "
                f"[{norm_target.shape[-2]}, {hidden_dim}], got {tuple(weight.shape)}"
            )
        return
    expected = (
        f"[{hidden_dim}] or [{norm_target.shape[-2]}, {hidden_dim}]"
        if norm_target.ndim >= 2
        else f"[{hidden_dim}]"
    )
    raise ValueError(f"weight must have shape {expected}, got {tuple(weight.shape)}")


def _validate_rms_norm_tensors(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    gate: torch.Tensor | None,
    residual: torch.Tensor | None,
    resolved_offset: float,
    *,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: str = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
) -> None:
    if residual is not None:
        validate_rms_norm_residual(residual, x=x, allow_broadcast_group=residual_scale is not None)
    _validate_residual_combine_extras(
        x,
        residual,
        residual_scale,
        residual_scale_mode,
        residual_aux,
        residual_aux_gate,
    )

    norm_target = residual if (residual is not None and residual_scale is not None) else x
    device = x.device
    dtype = x.dtype
    _validate_rms_norm_weight(
        weight,
        norm_target=norm_target,
        device=device,
        dtype=dtype,
        resolved_offset=resolved_offset,
    )

    if gate is not None:
        require_strided(gate, name="gate", allow_neg_conj=True)
        if gate.device != device:
            raise ValueError(f"gate must be on {device}, got {gate.device}")
        if gate.dtype not in (dtype, torch.float32):
            raise ValueError(f"gate dtype must match x ({dtype}) or float32, got {gate.dtype}")
        if tuple(gate.shape) != tuple(norm_target.shape):
            raise ValueError(
                f"gate shape {tuple(gate.shape)} must match x shape {tuple(norm_target.shape)}"
            )


def validate_rms_norm(  # noqa: PLR0913
    x: torch.Tensor,
    weight: torch.Tensor | None,
    gate: torch.Tensor | None,
    gate_type: str,
    eps: float | None,
    weight_offset: float | None,
    residual: torch.Tensor | None = None,
    *,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: str = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Validate generalized RMSNorm metadata and return resolved ``(eps, weight_offset)``."""
    require_strided(x, name="x", allow_neg_conj=True)
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension, got shape {tuple(x.shape)}")
    if x.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"x dtype must be float16, bfloat16, or float32, got {x.dtype}")
    if gate_type not in _VALID_NORM_GATE_TYPES:
        raise ValueError(
            f"gate_type must be one of {sorted(_VALID_NORM_GATE_TYPES)}, got {gate_type!r}"
        )
    if eps is None:
        resolved_eps = 1e-6
    else:
        resolved_eps = validate_finite_float(eps, "rms_norm eps must be finite and non-negative")
        if torch.compiler.is_compiling() or isinstance(resolved_eps, torch.SymFloat):
            torch._check(resolved_eps >= 0.0, lambda: "rms_norm eps must be non-negative")
        elif resolved_eps < 0.0:
            raise ValueError(f"rms_norm eps must be non-negative, got {resolved_eps}")
    resolved_offset = (
        0.0
        if weight_offset is None
        else validate_finite_float(weight_offset, "rms_norm weight_offset must be a finite float")
    )
    _validate_rms_norm_tensors(
        x,
        weight,
        gate,
        residual,
        resolved_offset,
        residual_scale=residual_scale,
        residual_scale_mode=residual_scale_mode,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
    )
    if residual is not None:
        reject_autograd(
            x,
            weight,
            gate,
            residual,
            residual_scale,
            residual_aux,
            residual_aux_gate,
            operator="rms_norm with residual",
        )
    return resolved_eps, resolved_offset


def _resolve_opt(tensor: torch.Tensor | None) -> torch.Tensor | None:
    return None if tensor is None else torch.resolve_neg(torch.resolve_conj(tensor))


def rms_norm_impl(  # noqa: PLR0913
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    gate: torch.Tensor | None = None,
    gate_type: NormGateType = "silu",
    eps: float | None = None,
    weight_offset: float | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    apply_norm: bool = True,
) -> torch.Tensor:
    """Internal generalized RMSNorm / in-place residual-combine dispatcher."""
    if not apply_norm and (
        residual is None or weight is not None or gate is not None or out is not None
    ):
        raise ValueError("apply_norm=False requires residual and rejects weight, gate, and out")
    resolved_eps, resolved_offset = validate_rms_norm(
        x,
        weight,
        gate,
        gate_type,
        eps,
        weight_offset,
        residual,
        residual_scale=residual_scale,
        residual_scale_mode=residual_scale_mode,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
    )
    if x.device.type not in ("cuda", "meta"):
        raise ValueError(f"rms_norm requires a supported CUDA or ROCm GPU, got {x.device}")
    all_tensors = tuple(
        t
        for t in (x, weight, gate, residual, residual_scale, residual_aux, residual_aux_gate)
        if t is not None
    )
    out_shape = residual.shape if residual is not None else x.shape
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors)
    is_empty = x.numel() == 0 or (residual is not None and residual.numel() == 0)
    if (x.device.type == "meta" or is_empty) and not needs_grad:
        return (
            residual
            if (not apply_norm and residual is not None)
            else torch.empty(out_shape, dtype=x.dtype, device=x.device)
        )
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and (detect_fake_mode(all_tensors) is not None)
    if (
        x.device.type == "cuda"
        and not is_compiling
        and not is_standalone_fake
        and not needs_grad
        and not runtime.supports_device(x.device)
    ):
        raise ValueError(f"rms_norm requires a supported CUDA or ROCm GPU, got {x.device}")
    hidden_dim = x.shape[-1]
    triton_ok = (
        (x.device.type == "cuda")
        and (not needs_grad)
        and (not is_standalone_fake)
        and (not isinstance(hidden_dim, torch.SymInt))
        and (x.stride(-1) == 1)
        and (gate is None or gate.stride(-1) == 1)
        and (residual is None or residual.stride(-1) == 1)
        and (residual_aux is None or residual_aux.stride(-1) == 1)
    )
    if triton_ok and not is_compiling:
        triton_ok = not any(t.is_neg() or t.is_conj() for t in all_tensors)
    if triton_ok:
        if is_compiling:
            x = torch.resolve_neg(torch.resolve_conj(x))
            weight, gate = _resolve_opt(weight), _resolve_opt(gate)
            residual_scale = _resolve_opt(residual_scale)
            residual_aux = _resolve_opt(residual_aux)
            residual_aux_gate = _resolve_opt(residual_aux_gate)
        if can_launch_rms_norm(
            x,
            gate,
            residual,
            residual_scale=residual_scale,
            residual_aux=residual_aux,
            residual_aux_gate=residual_aux_gate,
        ):
            direct_out = (
                out
                if (
                    out is not None
                    and out.is_contiguous()
                    and x.is_contiguous()
                    and tuple(out.shape) == tuple(out_shape)
                    and out.dtype is x.dtype
                    and out.device == x.device
                )
                else None
            )
            return rms_norm_triton(
                x,
                weight,
                gate=gate,
                gate_type=gate_type,
                eps=resolved_eps,
                weight_offset=resolved_offset,
                residual=residual,
                residual_scale=residual_scale,
                residual_scale_mode=residual_scale_mode,
                residual_aux=residual_aux,
                residual_aux_gate=residual_aux_gate,
                out=direct_out,
                apply_norm=apply_norm,
            )

    if not apply_norm:
        assert residual is not None
        apply_residual_combine_reference(
            x,
            residual,
            residual_scale=residual_scale,
            residual_scale_mode=residual_scale_mode,
            residual_aux=residual_aux,
            residual_aux_gate=residual_aux_gate,
        )
        return residual

    return rms_norm_reference(
        x,
        weight,
        gate=gate,
        gate_type=gate_type,
        eps=resolved_eps,
        weight_offset=resolved_offset,
        residual=residual,
        residual_scale=residual_scale,
        residual_scale_mode=residual_scale_mode,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
    )


def rms_norm(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional.rms_norm
    weight: torch.Tensor | None = None,
    *,
    gate: torch.Tensor | None = None,
    gate_type: NormGateType = "silu",
    eps: float | None = None,
    weight_offset: float | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply FP32-accumulated RMSNorm with optional residual combine, scale, and gate.

    Supports plain RMSNorm (``gate=None``), 1-D ``weight`` of shape ``[hidden_dim]``
    or 2-D per-group ``weight`` of shape ``[num_groups, hidden_dim]`` matching
    the normalized tensor's last two dimensions (normalizing each group independently
    over ``hidden_dim``), zero-centered ``(weight_offset + weight)`` scaling (e.g.
    ``weight_offset=1.0``; defaults to ``0.0``), gated RMSNorm (``gate_type="silu"``
    or ``"sigmoid"``), and fused in-place residual addition (inference-only):

    - Plain residual (``residual_scale=None``): ``residual`` has shape matching ``input``
      and is updated in place to ``(residual + delta).to(residual.dtype)``, where
      ``delta = input`` (or ``input + residual_aux`` / ``input + sigmoid(residual_aux_gate) *
      residual_aux`` when ``residual_aux`` is provided).
    - Scaled multi-stream residual (``residual_scale`` of shape ``[..., num_groups]``):
      ``residual`` has shape ``[..., num_groups, hidden_dim]``, ``input`` (and optional
      ``residual_aux``) has shape ``[..., hidden_dim]`` broadcast across streams, and
      ``residual`` is updated in place to ``(residual + scale * delta).to(residual.dtype)``
      where ``scale = residual_scale`` (``residual_scale_mode="identity"``) or
      ``2 * sigmoid(residual_scale / num_groups)`` (``residual_scale_mode="hc_sigmoid"``).

    Callers supplying ``residual`` must ensure its elements do not internally alias
    and its storage is disjoint from read inputs and partially-overlapping views of
    ``input`` (an identical full alias ``residual is input`` is allowed when
    ``residual_scale=None``); these aliasing preconditions are not scanned at runtime.
    Runs a single fused Triton kernel on supported GPUs (eager, CUDA Graph, and
    ``torch.compile``), with GPU PyTorch fallback for autograd (when ``residual=None``)
    and non-Triton layouts.
    """
    return rms_norm_impl(
        input,
        weight,
        gate=gate,
        gate_type=gate_type,
        eps=eps,
        weight_offset=weight_offset,
        residual=residual,
        residual_scale=residual_scale,
        residual_scale_mode=residual_scale_mode,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
    )


__all__ = [
    "NormGateType",
    "ResidualScaleMode",
    "can_launch_rms_norm",
    "collapse_1d_elem_stride",
    "collapse_2d_row_stride",
    "collapse_outer_dims",
    "collapse_outer_dims_with_residual",
    "rms_norm",
    "rms_norm_impl",
    "rms_norm_kernel",
    "rms_norm_reference",
    "rms_norm_triton",
    "validate_rms_norm",
    "validate_rms_norm_residual",
]
