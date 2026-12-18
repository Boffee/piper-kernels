"""Metadata validation for generalized RMSNorm and fused residual-combine operands."""

from __future__ import annotations

from typing import Literal

import torch

from piper_kernels._validation import (
    decode_compile_float,
    encode_compile_float,
    reject_autograd,
    require_strided,
    validate_finite_float,
)

type NormGateType = Literal["silu", "sigmoid"]
type NormName = Literal["rms", "layer"]

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_VALID_NORM_GATE_TYPES = frozenset({"silu", "sigmoid"})
_VALID_RESIDUAL_SCALE_MODES = frozenset({"identity", "hc_sigmoid"})


def _validate_norm_eps(eps: float, *, prefix: str) -> float:
    resolved_eps = validate_finite_float(eps, f"{prefix} eps must be finite and non-negative")
    if torch.compiler.is_compiling() or isinstance(resolved_eps, torch.SymFloat):
        torch._check(resolved_eps >= 0.0, lambda: f"{prefix} eps must be non-negative")
    elif resolved_eps < 0.0:
        raise ValueError(f"{prefix} eps must be non-negative, got {resolved_eps}")
    return resolved_eps


def _validate_norm_weight_offset(
    weight_offset: float,
    *,
    has_weight: bool,
    prefix: str,
) -> float:
    resolved_offset = validate_finite_float(
        weight_offset, f"{prefix} weight_offset must be a finite float"
    )
    if not has_weight:
        if isinstance(resolved_offset, torch.SymFloat):
            torch._check(
                resolved_offset == 0.0,
                lambda: f"{prefix} weight_offset requires weight to be provided",
            )
        elif resolved_offset != 0.0:
            raise ValueError(f"{prefix} weight_offset requires weight to be provided")
    return resolved_offset


def _elide_default_float(value: float, *, default: float) -> float | None:
    """Return ``None`` for eager default-valued floats so canonical configs match."""
    if (
        not torch.compiler.is_compiling()
        and not isinstance(value, (torch.SymFloat, torch.SymInt))
        and value == default
    ):
        return None
    return value


def _format_tensor_summary(tensor: torch.Tensor) -> str:
    return (
        f"Tensor(shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={str(tensor.device)!r})"
    )


class Norm:
    """Immutable normalization specification constructed via :meth:`rms` or :meth:`layer`."""

    __slots__ = (
        "_bias",
        "_eps",
        "_gate",
        "_gate_type",
        "_name",
        "_norm_before_gate",
        "_weight",
        "_weight_offset",
    )

    _name: NormName
    _weight: torch.Tensor | None
    _bias: torch.Tensor | None
    _eps: str | float | None
    _weight_offset: str | float | None
    _gate: torch.Tensor | None
    _gate_type: NormGateType
    _norm_before_gate: bool

    def __init__(self) -> None:
        raise TypeError("Construct Norm via Norm.rms(...) or Norm.layer(...)")

    @classmethod
    def _create(
        cls,
        *,
        name: NormName,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float | None,
        weight_offset: float | None,
        gate: torch.Tensor | None,
        gate_type: NormGateType,
        norm_before_gate: bool,
    ) -> Norm:
        obj = object.__new__(cls)
        object.__setattr__(obj, "_name", name)
        object.__setattr__(obj, "_weight", weight)
        object.__setattr__(obj, "_bias", bias)
        object.__setattr__(obj, "_eps", encode_compile_float(eps))
        object.__setattr__(obj, "_weight_offset", encode_compile_float(weight_offset))
        object.__setattr__(obj, "_gate", gate)
        object.__setattr__(obj, "_gate_type", gate_type)
        object.__setattr__(obj, "_norm_before_gate", norm_before_gate)
        return obj

    @classmethod
    def rms(
        cls,
        weight: torch.Tensor | None = None,
        *,
        eps: float | None = None,
        weight_offset: float | None = None,
        gate: torch.Tensor | None = None,
        gate_type: NormGateType = "silu",
        norm_before_gate: bool = True,
    ) -> Norm:
        """Create an RMSNorm specification with optional scale, offset, and gating.

        ``eps`` defaults to ``1e-6`` and ``weight_offset`` defaults to ``0.0``
        (``None`` avoids Dynamo symbolizing default float kwargs under ``dynamic=True``).
        """
        if weight is not None and not isinstance(weight, torch.Tensor):
            raise TypeError(
                f"Norm.rms weight must be a Tensor or None, got {type(weight).__name__}"
            )
        if gate is not None and not isinstance(gate, torch.Tensor):
            raise TypeError(f"Norm.rms gate must be a Tensor or None, got {type(gate).__name__}")
        if gate_type not in _VALID_NORM_GATE_TYPES:
            raise ValueError(
                f"Norm.rms gate_type must be one of {sorted(_VALID_NORM_GATE_TYPES)}, "
                f"got {gate_type!r}"
            )
        if not isinstance(norm_before_gate, bool):
            raise TypeError(
                f"Norm.rms norm_before_gate must be a bool, got {type(norm_before_gate).__name__}"
            )
        if not norm_before_gate and gate is None:
            raise ValueError("Norm.rms norm_before_gate=False requires gate to be provided")
        stored_eps = (
            None
            if eps is None
            else _elide_default_float(_validate_norm_eps(eps, prefix="Norm.rms"), default=1e-6)
        )
        stored_offset = (
            None
            if weight_offset is None
            else _elide_default_float(
                _validate_norm_weight_offset(
                    weight_offset, has_weight=weight is not None, prefix="Norm.rms"
                ),
                default=0.0,
            )
        )
        return cls._create(
            name="rms",
            weight=weight,
            bias=None,
            eps=stored_eps,
            weight_offset=stored_offset,
            gate=gate,
            gate_type=gate_type,
            norm_before_gate=norm_before_gate,
        )

    @classmethod
    def layer(
        cls,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        *,
        eps: float | None = None,
        weight_offset: float | None = None,
    ) -> Norm:
        """Create a LayerNorm specification with optional affine weight, bias, and offset.

        ``eps`` defaults to ``1e-6`` and ``weight_offset`` defaults to ``0.0``.
        """
        if weight is not None and not isinstance(weight, torch.Tensor):
            raise TypeError(
                f"Norm.layer weight must be a Tensor or None, got {type(weight).__name__}"
            )
        if bias is not None and not isinstance(bias, torch.Tensor):
            raise TypeError(f"Norm.layer bias must be a Tensor or None, got {type(bias).__name__}")
        stored_eps = (
            None
            if eps is None
            else _elide_default_float(_validate_norm_eps(eps, prefix="Norm.layer"), default=1e-6)
        )
        stored_offset = (
            None
            if weight_offset is None
            else _elide_default_float(
                _validate_norm_weight_offset(
                    weight_offset, has_weight=weight is not None, prefix="Norm.layer"
                ),
                default=0.0,
            )
        )
        return cls._create(
            name="layer",
            weight=weight,
            bias=bias,
            eps=stored_eps,
            weight_offset=stored_offset,
            gate=None,
            gate_type="silu",
            norm_before_gate=True,
        )

    @property
    def name(self) -> Literal["rms", "layer"]:
        """Return the canonical normalization name."""
        return self._name

    @property
    def is_gated(self) -> bool:
        """Return whether this normalization carries a gate tensor."""
        return self._gate is not None

    # Private decoded accessors (excluded from public API snapshot).

    @property
    def _eps_opt(self) -> float | None:
        return decode_compile_float(self._eps)

    @property
    def _weight_offset_opt(self) -> float | None:
        return decode_compile_float(self._weight_offset)

    @property
    def _eps_value(self) -> float:
        val = self._eps_opt
        return 1e-6 if val is None else val

    @property
    def _weight_offset_value(self) -> float:
        val = self._weight_offset_opt
        return 0.0 if val is None else val

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Norm is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Norm is immutable")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Norm):
            return NotImplemented
        return (
            self._name == other._name
            and self._weight is other._weight
            and self._bias is other._bias
            and self._eps_value == other._eps_value
            and self._weight_offset_value == other._weight_offset_value
            and self._gate is other._gate
            and self._gate_type == other._gate_type
            and self._norm_before_gate == other._norm_before_gate
        )

    def __hash__(self) -> int:
        return hash(
            (
                self._name,
                id(self._weight),
                id(self._bias),
                self._eps_value,
                self._weight_offset_value,
                id(self._gate),
                self._gate_type,
                self._norm_before_gate,
            )
        )

    def __repr__(self) -> str:
        parts: list[str] = []
        if self._weight is not None:
            parts.append(f"weight={_format_tensor_summary(self._weight)}")
        if self._name == "layer" and self._bias is not None:
            parts.append(f"bias={_format_tensor_summary(self._bias)}")
        eps_val = self._eps_opt
        if eps_val is not None and (isinstance(eps_val, torch.SymFloat) or eps_val != 1e-6):
            parts.append(f"eps={eps_val!r}")
        offset_val = self._weight_offset_opt
        if offset_val is not None and (isinstance(offset_val, torch.SymFloat) or offset_val != 0.0):
            parts.append(f"weight_offset={offset_val!r}")
        if self._name == "rms":
            if self._gate is not None:
                parts.append(f"gate={_format_tensor_summary(self._gate)}")
            if self._gate_type != "silu":
                parts.append(f"gate_type={self._gate_type!r}")
            if not self._norm_before_gate:
                parts.append("norm_before_gate=False")
        return f"Norm.{self._name}({', '.join(parts)})"


def validate_norm_instance(
    norm: object,
    *,
    operator: str,
    allowed_names: tuple[NormName, ...] = ("rms",),
    allow_gate: bool = True,
) -> Norm:
    """Validate that ``norm`` is a ``Norm`` supported by ``operator``."""
    if not isinstance(norm, Norm):
        raise TypeError(f"{operator} norm must be a Norm or None, got {type(norm).__name__}")
    if norm.name not in allowed_names:
        supported = ", ".join(f"Norm.{k}" for k in allowed_names)
        raise ValueError(f"{operator} does not support Norm.{norm.name} (supported: {supported})")
    if not allow_gate and norm.is_gated:
        raise ValueError(f"{operator} does not support gated Norm")
    return norm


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
    norm_before_gate: bool = True,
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
    if not isinstance(norm_before_gate, bool):
        raise TypeError(f"norm_before_gate must be a bool, got {type(norm_before_gate).__name__}")
    if not norm_before_gate and gate is None:
        raise ValueError("norm_before_gate=False requires gate to be provided")
    resolved_eps = 1e-6 if eps is None else _validate_norm_eps(eps, prefix="rms_norm")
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


__all__ = [
    "Norm",
    "NormGateType",
    "NormName",
    "validate_norm_instance",
    "validate_rms_norm",
    "validate_rms_norm_residual",
]
