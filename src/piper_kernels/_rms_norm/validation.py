"""Metadata validation for generalized RMSNorm and fused residual-combine operands."""

from __future__ import annotations

from typing import Literal, NamedTuple

import torch

from piper_kernels._validation import (
    decode_compile_float,
    encode_compile_float,
    reject_autograd,
    require_strided,
    tensors_may_overlap,
    validate_finite_float,
)

type NormGateType = Literal["silu", "sigmoid"]
type NormName = Literal["rms", "layer"]

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_VALID_NORM_GATE_TYPES = frozenset({"silu", "sigmoid"})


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
    arg_name: str = "norm",
    allowed_names: tuple[NormName, ...] = ("rms",),
    allow_gate: bool = True,
) -> Norm:
    """Validate that ``norm`` is a ``Norm`` supported by ``operator``."""
    if not isinstance(norm, Norm):
        raise TypeError(f"{operator} {arg_name} must be a Norm or None, got {type(norm).__name__}")
    if norm.name not in allowed_names:
        supported = ", ".join(f"Norm.{k}" for k in allowed_names)
        prefix = operator if arg_name == "norm" else f"{operator} {arg_name}"
        raise ValueError(f"{prefix} does not support Norm.{norm.name} (supported: {supported})")
    if not allow_gate and norm.is_gated:
        prefix = operator if arg_name == "norm" else f"{operator} {arg_name}"
        raise ValueError(f"{prefix} does not support gated Norm")
    return norm


def validate_input_norm(
    input_norm: object,
    residual: torch.Tensor | None,
    *,
    operator: str,
) -> Norm | None:
    """Validate optional ungated ``Norm.rms`` ``input_norm`` paired with ``residual``."""
    if input_norm is None:
        return None
    resolved = validate_norm_instance(
        input_norm,
        operator=operator,
        arg_name="input_norm",
        allowed_names=("rms",),
        allow_gate=False,
    )
    if residual is None:
        raise ValueError("input_norm requires residual to be provided")
    return resolved


class InputNormLaunchArgs(NamedTuple):
    """Unpacked kernel arguments and constexpr flags for optional ``input_norm``."""

    weight: torch.Tensor
    stride: int | torch.SymInt
    eps: float
    weight_offset: float
    has_input_norm: bool
    has_weight: bool
    is_unit_stride: bool


def unpack_input_norm_launch_args(
    input_norm: Norm | None,
    fallback_tensor: torch.Tensor,
    *,
    resolve_views: bool = False,
) -> InputNormLaunchArgs:
    """Extract kernel pointer, stride, scalars, and constexpr flags from optional ``input_norm``."""
    if input_norm is None:
        return InputNormLaunchArgs(fallback_tensor, 0, 1e-6, 0.0, False, False, False)
    w = input_norm._weight
    if resolve_views and w is not None:
        w = torch.resolve_neg(torch.resolve_conj(w))
    stride: int | torch.SymInt = w.stride(0) if w is not None else 0
    return InputNormLaunchArgs(
        w if w is not None else fallback_tensor,
        stride,
        input_norm._eps_value,
        input_norm._weight_offset_value,
        True,
        w is not None,
        isinstance(stride, int) and stride == 1,
    )


def validate_rms_norm_residual(
    residual: torch.Tensor,
    *,
    x: torch.Tensor,
) -> None:
    """Validate optional single-stream in-place ``residual`` operand metadata for RMSNorm."""
    require_strided(residual, name="residual", allow_neg_conj=False)
    if residual.device != x.device:
        raise ValueError(f"residual must be on {x.device}, got {residual.device}")
    if residual.dtype is not x.dtype:
        raise ValueError(f"residual dtype must match x ({x.dtype}), got {residual.dtype}")
    if tuple(residual.shape) != tuple(x.shape):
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


def validate_rms_norm_weight(
    weight: torch.Tensor | None,
    *,
    norm_target: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    resolved_offset: float = 0.0,
    name: str = "weight",
    allow_grouped: bool = True,
) -> None:
    """Validate optional 1-D or 2-D grouped RMSNorm weight metadata against ``norm_target``."""
    hidden_dim = norm_target.shape[-1]
    if weight is None:
        if isinstance(resolved_offset, torch.SymFloat):
            torch._check(
                resolved_offset == 0.0, lambda: "weight_offset requires weight to be provided"
            )
        elif resolved_offset != 0.0:
            raise ValueError("weight_offset requires weight to be provided")
        return
    require_strided(weight, name=name, allow_neg_conj=True)
    if weight.device != device:
        raise ValueError(f"{name} must be on {device}, got {weight.device}")
    if weight.dtype not in (dtype, torch.float32):
        raise ValueError(f"{name} dtype must match x ({dtype}) or float32, got {weight.dtype}")
    if weight.ndim == 1:
        if weight.shape[0] != hidden_dim:
            raise ValueError(f"{name} must have shape [{hidden_dim}], got {tuple(weight.shape)}")
        return
    if allow_grouped and weight.ndim == 2:
        if norm_target.ndim < 2:
            raise ValueError(
                f"2-D grouped {name} requires x with at least 2 dimensions, "
                f"got x shape {tuple(norm_target.shape)} and {name} shape {tuple(weight.shape)}"
            )
        if weight.shape[0] != norm_target.shape[-2] or weight.shape[1] != hidden_dim:
            raise ValueError(
                f"{name} must have shape [{hidden_dim}] or "
                f"[{norm_target.shape[-2]}, {hidden_dim}], got {tuple(weight.shape)}"
            )
        return
    expected = (
        f"[{hidden_dim}] or [{norm_target.shape[-2]}, {hidden_dim}]"
        if (allow_grouped and norm_target.ndim >= 2)
        else f"[{hidden_dim}]"
    )
    raise ValueError(f"{name} must have shape {expected}, got {tuple(weight.shape)}")


def _validate_rms_norm_tensors(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    gate: torch.Tensor | None,
    residual: torch.Tensor | None,
    resolved_offset: float,
    input_norm: Norm | None = None,
    *,
    has_rms_norm: bool = True,
) -> None:
    if residual is not None:
        validate_rms_norm_residual(residual, x=x)

    device = x.device
    dtype = x.dtype
    if has_rms_norm:
        validate_rms_norm_weight(
            weight,
            norm_target=x,
            device=device,
            dtype=dtype,
            resolved_offset=resolved_offset,
        )
    if input_norm is not None:
        validate_rms_norm_weight(
            input_norm._weight,
            norm_target=x,
            device=device,
            dtype=dtype,
            resolved_offset=input_norm._weight_offset_value,
            name="input_norm.weight",
            allow_grouped=False,
        )

    if has_rms_norm and gate is not None:
        require_strided(gate, name="gate", allow_neg_conj=True)
        if gate.device != device:
            raise ValueError(f"gate must be on {device}, got {gate.device}")
        if gate.dtype not in (dtype, torch.float32):
            raise ValueError(f"gate dtype must match x ({dtype}) or float32, got {gate.dtype}")
        if tuple(gate.shape) != tuple(x.shape):
            raise ValueError(f"gate shape {tuple(gate.shape)} must match x shape {tuple(x.shape)}")

    if residual is not None and not torch.compiler.is_compiling():
        in_weight = None if input_norm is None else input_norm._weight
        for other_name, other in (
            ("input_norm.weight", in_weight),
            ("weight", weight if has_rms_norm else None),
            ("gate", gate if has_rms_norm else None),
        ):
            if other is not None and (residual is other or tensors_may_overlap(residual, other)):
                raise ValueError(f"residual must be disjoint from {other_name}")


def validate_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    gate: torch.Tensor | None,
    gate_type: str,
    eps: float | None,
    weight_offset: float | None,
    residual: torch.Tensor | None = None,
    *,
    norm_before_gate: bool = True,
    input_norm: Norm | None = None,
    has_rms_norm: bool = True,
) -> tuple[float, float]:
    """Validate generalized RMSNorm metadata and return resolved ``(eps, weight_offset)``."""
    require_strided(x, name="x", allow_neg_conj=True)
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension, got shape {tuple(x.shape)}")
    if x.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"x dtype must be float16, bfloat16, or float32, got {x.dtype}")
    if not has_rms_norm and residual is None:
        raise ValueError("has_rms_norm=False requires residual to be provided")
    resolved_in = validate_input_norm(input_norm, residual, operator="rms_norm")
    if has_rms_norm:
        if gate_type not in _VALID_NORM_GATE_TYPES:
            raise ValueError(
                f"gate_type must be one of {sorted(_VALID_NORM_GATE_TYPES)}, got {gate_type!r}"
            )
        if not isinstance(norm_before_gate, bool):
            raise TypeError(
                f"norm_before_gate must be a bool, got {type(norm_before_gate).__name__}"
            )
        if not norm_before_gate and gate is None:
            raise ValueError("norm_before_gate=False requires gate to be provided")
        resolved_eps = 1e-6 if eps is None else _validate_norm_eps(eps, prefix="rms_norm")
        resolved_offset = (
            0.0
            if weight_offset is None
            else validate_finite_float(
                weight_offset, "rms_norm weight_offset must be a finite float"
            )
        )
    else:
        resolved_eps, resolved_offset = 1e-6, 0.0
    _validate_rms_norm_tensors(
        x, weight, gate, residual, resolved_offset, resolved_in, has_rms_norm=has_rms_norm
    )
    if residual is not None:
        reject_autograd(
            x,
            weight if has_rms_norm else None,
            gate if has_rms_norm else None,
            residual,
            None if resolved_in is None else resolved_in._weight,
            operator="rms_norm with residual",
        )
    return resolved_eps, resolved_offset


__all__ = [
    "InputNormLaunchArgs",
    "Norm",
    "NormGateType",
    "NormName",
    "unpack_input_norm_launch_args",
    "validate_input_norm",
    "validate_norm_instance",
    "validate_rms_norm",
    "validate_rms_norm_residual",
    "validate_rms_norm_weight",
]
