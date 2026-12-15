"""Portable activations that a linear backend can absorb during input preparation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch

from piper_kernels._validation import validate_finite_float, validate_positive_finite_float

from .kernels import GELU_TANH_CUBIC_COEFFICIENT, GELU_TANH_SCALE_COEFFICIENT

type InputActivation = Literal["gelu_tanh", "swiglu"]
type PreparedActivationFormat = Literal["unquantized", "convrot_int8"]

LOGICAL_DTYPE_KINDS: dict[torch.dtype, str] = {
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
}

_INPUT_ACTIVATIONS = ("gelu_tanh", "swiglu")
_SUPPORTED_INPUT_ACTIVATIONS = (None, *_INPUT_ACTIVATIONS)


def _is_symbolic_scalar(value: object) -> bool:
    return isinstance(value, (torch.SymFloat, torch.SymInt))


def _require_default_scalar(value: float, expected: float, message: str) -> None:
    if _is_symbolic_scalar(value):
        torch._check(value == expected, lambda: message)
        return
    if value != expected:
        raise ValueError(message)


def validate_input_activation(activation_fn: str | None) -> None:
    """Validate a portable input-activation name."""
    if activation_fn not in _SUPPORTED_INPUT_ACTIVATIONS:
        raise ValueError(
            f"unsupported input activation {activation_fn!r}; "
            "expected 'gelu_tanh', 'swiglu', or None"
        )


def validate_up_first(up_first: object) -> bool:
    """Validate a boolean SwiGLU half-order flag."""
    if not isinstance(up_first, bool):
        raise TypeError(f"up_first must be a boolean, got {type(up_first).__name__}")
    return up_first


def parse_input_activation(activation_fn: str, *, name: str = "FFN") -> InputActivation:
    """Validate and narrow a required input-activation name."""
    if activation_fn not in _INPUT_ACTIVATIONS:
        raise ValueError(
            f"{name} activation must be 'gelu_tanh' or 'swiglu', got {activation_fn!r}"
        )
    return activation_fn


def input_activation_width(activation_fn: str | None) -> int:
    """Return how many source columns produce one activated column."""
    validate_input_activation(activation_fn)
    return 2 if activation_fn == "swiglu" else 1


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
class ActivationSpec:
    """Normalized activation configuration shared across linear, FFN, and MoE."""

    activation_fn: InputActivation | None = None
    up_first: bool = False
    gate_bound: float | None = None
    up_bound: float | None = None
    gate_alpha: float | None = None
    up_bias: float | None = None

    @property
    def is_gated(self) -> bool:
        return self.activation_fn == "swiglu"

    @property
    def is_clamped(self) -> bool:
        return self.gate_bound is not None or self.up_bound is not None

    @property
    def has_affine(self) -> bool:
        return (
            self.gate_alpha is not None
            and (_is_symbolic_scalar(self.gate_alpha) or self.gate_alpha != 1.0)
        ) or (
            self.up_bias is not None and (_is_symbolic_scalar(self.up_bias) or self.up_bias != 0.0)
        )

    @property
    def gate_bound_value(self) -> float:
        return math.inf if self.gate_bound is None else self.gate_bound

    @property
    def up_bound_value(self) -> float:
        return math.inf if self.up_bound is None else self.up_bound

    @property
    def gate_alpha_value(self) -> float:
        return 1.0 if self.gate_alpha is None else self.gate_alpha

    @property
    def up_bias_value(self) -> float:
        return 0.0 if self.up_bias is None else self.up_bias

    def swiglu_kernel_kwargs(self) -> dict[str, Any]:
        """Return concrete Triton launch kwargs for parameterized SwiGLU."""
        return {
            "gate_bound": float(self.gate_bound_value),
            "up_bound": float(self.up_bound_value),
            "gate_alpha": float(self.gate_alpha_value),
            "up_bias": float(self.up_bias_value),
            "is_clamped": self.is_clamped,
            "has_affine": self.has_affine,
        }


def validate_activation_spec(
    activation_fn: str | None,
    *,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    require_activation: bool = False,
    name: str = "Input",
) -> ActivationSpec:
    """Validate and normalize activation name, half order, bounds, slope, and up bias."""
    if require_activation:
        if activation_fn is None:
            raise ValueError(f"{name} activation must be 'gelu_tanh' or 'swiglu', got None")
        parsed: InputActivation | None = parse_input_activation(activation_fn, name=name)
    else:
        validate_input_activation(activation_fn)
        parsed = cast(InputActivation | None, activation_fn)
    validate_up_first(up_first)

    resolved_alpha = (
        None
        if gate_alpha is None
        else validate_positive_finite_float(
            gate_alpha, f"{name} gate_alpha must be finite and positive"
        )
    )
    resolved_bias = (
        None
        if up_bias is None
        else validate_finite_float(up_bias, f"{name} up_bias must be finite")
    )

    if parsed != "swiglu":
        if gate_bound is not None or up_bound is not None:
            raise ValueError(f"{name} activation={parsed!r} does not accept gate_bound or up_bound")
        if resolved_alpha is not None:
            _require_default_scalar(
                resolved_alpha,
                1.0,
                f"{name} activation={parsed!r} does not accept gate_alpha != 1.0",
            )
        if resolved_bias is not None:
            _require_default_scalar(
                resolved_bias,
                0.0,
                f"{name} activation={parsed!r} does not accept up_bias != 0.0",
            )
        return ActivationSpec(activation_fn=parsed, up_first=up_first)

    resolved_gate_bound = (
        None
        if gate_bound is None
        else validate_positive_finite_float(
            gate_bound, f"{name} gate_bound must be finite and positive"
        )
    )
    resolved_up_bound = (
        None
        if up_bound is None
        else validate_positive_finite_float(
            up_bound, f"{name} up_bound must be finite and positive"
        )
    )
    return ActivationSpec(
        activation_fn=parsed,
        up_first=up_first,
        gate_bound=resolved_gate_bound,
        up_bound=resolved_up_bound,
        gate_alpha=resolved_alpha,
        up_bias=resolved_bias,
    )


def apply_activation_spec(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    spec: ActivationSpec,
) -> torch.Tensor:
    """Apply a validated ``ActivationSpec`` with FP32 intermediate arithmetic."""
    if spec.activation_fn == "gelu_tanh":
        return torch.nn.functional.gelu(input.float(), approximate="tanh")
    if spec.activation_fn == "swiglu":
        first, second = input.float().chunk(2, dim=-1)
        up, gate = (first, second) if spec.up_first else (second, first)
        if spec.gate_bound is not None:
            gate = torch.clamp(gate, max=spec.gate_bound)
        if spec.up_bound is not None:
            up = torch.clamp(up, min=-spec.up_bound, max=spec.up_bound)
        if spec.has_affine:
            return (up + spec.up_bias_value) * (gate * torch.sigmoid(spec.gate_alpha_value * gate))
        return up * torch.nn.functional.silu(gate)
    return input


def apply_input_activation(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    activation_fn: str | None,
    *,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> torch.Tensor:
    """Apply a supported activation with FP32 intermediate arithmetic.

    For ``"swiglu"``, inputs are ordered ``[gate | up]`` by default and
    ``[up | gate]`` when ``up_first=True``.
    """
    return apply_activation_spec(
        input,
        validate_activation_spec(
            activation_fn,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
        ),
    )


__all__ = [
    "GELU_TANH_CUBIC_COEFFICIENT",
    "GELU_TANH_SCALE_COEFFICIENT",
    "LOGICAL_DTYPE_KINDS",
    "ActivationSpec",
    "InputActivation",
    "PreparedActivation",
    "apply_activation_spec",
    "apply_input_activation",
    "input_activation_width",
    "parse_input_activation",
    "validate_activation_spec",
    "validate_input_activation",
    "validate_up_first",
]
