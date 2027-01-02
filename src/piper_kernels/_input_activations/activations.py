"""Portable activation configs, validation, and PyTorch evaluation (Triton-free)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, overload

import torch

from piper_kernels._validation import (
    autocast_disabled,
    decode_compile_float,
    encode_compile_float,
    require_strided,
    validate_finite_float,
    validate_positive_finite_float,
)

type InputActivation = Literal["gelu", "gelu_tanh", "relu2", "swiglu"]
type PreparedActivationFormat = Literal["unquantized", "convrot_int8"]

LOGICAL_DTYPE_KINDS: dict[torch.dtype, str] = {
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
}

_ACTIVATION_CALL_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)
_INPUT_ACTIVATIONS = ("gelu", "gelu_tanh", "relu2", "swiglu")
_SUPPORTED_INPUT_ACTIVATIONS = (None, *_INPUT_ACTIVATIONS)


def _is_symbolic_scalar(value: object) -> bool:
    return isinstance(value, (torch.SymFloat, torch.SymInt))


def _require_default_scalar(value: float, expected: float, message: str) -> None:
    if _is_symbolic_scalar(value):
        torch._check(value == expected, lambda: message)
        return
    if value != expected:
        raise ValueError(message)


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


def slice_prepared_seq(prepared: PreparedActivation, start: int, stop: int) -> PreparedActivation:
    """Slice ``[start:stop]`` along the sequence axis of a 3-D ``PreparedActivation``."""
    b, win_len = prepared.leading_shape[0], stop - start
    if prepared.format == "unquantized":
        return replace(prepared, data=prepared.data[:, start:stop], leading_shape=(b, win_len))
    assert prepared.scale is not None
    return replace(
        prepared,
        data=prepared.data[:, start:stop].contiguous(),
        scale=prepared.scale[:, start:stop].contiguous(),
        leading_shape=(b, win_len),
    )


# Omit ``slots=True``: Python 3.14 frozen+slots raises TypeError on @property writes.
@dataclass(frozen=True, init=False, repr=False)
class Activation:
    """Immutable activation configuration for linear, FFN, and MoE operators.

    Construct via classmethod factories: :meth:`swiglu`, :meth:`gelu`,
    :meth:`gelu_tanh`, or :meth:`relu2`. Instances are directly callable
    (``activation(input)``) for portable PyTorch evaluation matching the fused
    operators' FP32 intermediate math. Modifier terms are consistent across
    activations: ``bound`` applies hard clipping (``min``/``clamp``) and
    ``softcap`` applies smooth tanh capping (``c * tanh(x / c)``), prefixed by
    the operand they cap.
    """

    _name: Literal["gelu", "gelu_tanh", "relu2", "swiglu"]
    _up_first: bool
    _gate_bound: str | float | None
    _up_bound: str | float | None
    _gate_alpha: str | float | None
    _up_bias: str | float | None
    _input_softcap: str | float | None

    def __init__(self) -> None:
        raise TypeError(
            "Construct Activation via Activation.swiglu(), Activation.gelu(), "
            "Activation.gelu_tanh(), or Activation.relu2()"
        )

    @classmethod
    def _create(
        cls,
        *,
        name: Literal["gelu", "gelu_tanh", "relu2", "swiglu"],
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
        gate_alpha: float | None = None,
        up_bias: float | None = None,
        input_softcap: float | None = None,
    ) -> Activation:
        obj = object.__new__(cls)
        object.__setattr__(obj, "_name", name)
        object.__setattr__(obj, "_up_first", up_first)
        object.__setattr__(obj, "_gate_bound", encode_compile_float(gate_bound))
        object.__setattr__(obj, "_up_bound", encode_compile_float(up_bound))
        object.__setattr__(obj, "_gate_alpha", encode_compile_float(gate_alpha))
        object.__setattr__(obj, "_up_bias", encode_compile_float(up_bias))
        object.__setattr__(obj, "_input_softcap", encode_compile_float(input_softcap))
        return obj

    @classmethod
    def swiglu(
        cls,
        *,
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
        gate_alpha: float | None = None,
        up_bias: float | None = None,
    ) -> Activation:
        """Create a gated SwiGLU activation over paired ``[gate | up]`` (or ``[up | gate]``) inputs.

        Evaluates ``(up + up_bias) * (gate * sigmoid(gate_alpha * gate))`` in FP32
        after optional ``gate = min(gate, gate_bound)`` and
        ``up = clamp(up, -up_bound, up_bound)`` hard clipping.
        """
        return validate_activation_args(
            "swiglu",
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            require_activation=True,
            name="Activation",
        )

    @classmethod
    def gelu(cls, *, input_softcap: float | None = None) -> Activation:
        """Create an exact (erf-based) GELU activation with optional pre-activation softcap.

        Matches ``torch.nn.functional.gelu(..., approximate="none")``. When
        ``input_softcap`` is set, applies ``c * tanh(x / c)`` to the input
        before GELU in FP32.
        """
        return validate_activation_args(
            "gelu",
            input_softcap=input_softcap,
            require_activation=True,
            name="Activation",
        )

    @classmethod
    def gelu_tanh(cls, *, input_softcap: float | None = None) -> Activation:
        """Create a tanh-approximate GELU activation with optional pre-activation softcap.

        When ``input_softcap`` is set, applies ``c * tanh(x / c)`` to the input
        before GELU in FP32.
        """
        return validate_activation_args(
            "gelu_tanh",
            input_softcap=input_softcap,
            require_activation=True,
            name="Activation",
        )

    @classmethod
    def relu2(cls, *, input_softcap: float | None = None) -> Activation:
        """Create a Squared-ReLU activation ``relu(x)^2`` with optional pre-activation softcap.

        When ``input_softcap`` is set, applies ``c * tanh(x / c)`` to the input
        before ``relu(·)^2`` in FP32 (so outputs saturate at ``c^2``).
        """
        return validate_activation_args(
            "relu2",
            input_softcap=input_softcap,
            require_activation=True,
            name="Activation",
        )

    @property
    def name(self) -> Literal["gelu", "gelu_tanh", "relu2", "swiglu"]:
        """Return the canonical activation name."""
        return self._name

    @property
    def is_gated(self) -> bool:
        """Return whether this activation consumes paired ``2 * I`` gated inputs."""
        return self._name == "swiglu"

    def __call__(
        self,
        input: torch.Tensor,  # noqa: A002 - match torch.nn.functional / piper_kernels.ops terminology
    ) -> torch.Tensor:
        """Apply this activation with FP32 intermediates (FP64 for ``float64``) in ``input.dtype``.

        Accepts unquantized strided floating-point tensors in ``float16``,
        ``bfloat16``, ``float32``, or ``float64`` on any device (CPU, CUDA/ROCm,
        ``meta``, or ``FakeTensorMode``) with full autograd and ``torch.compile``
        support. Evaluates with autocast disabled so intermediate math matches
        the fused ``ffn``, ``moe_ffn``, and ``prepare_input`` contracts. For
        gated activations (:attr:`is_gated`), ``input`` must have ``ndim >= 1``
        and an even last dimension (halved in the output).
        """
        if getattr(type(input), "_is_piper_quantized_weight", False):
            raise TypeError(
                f"Activation input must be an unquantized torch.Tensor, got {type(input).__name__}"
            )
        tensor = require_strided(input, name="Activation input", allow_neg_conj=True)
        if tensor.dtype not in _ACTIVATION_CALL_DTYPES:
            raise ValueError(
                "Activation input must have dtype float16, bfloat16, float32, or float64, "
                f"got {tensor.dtype}"
            )
        if self.is_gated:
            if tensor.ndim < 1:
                raise ValueError(
                    f"Activation.{self._name}() input must be at least 1-D, got 0-D tensor"
                )
            last_dim = tensor.shape[-1]
            if isinstance(last_dim, torch.SymInt) or torch.compiler.is_compiling():
                msg = f"Activation.{self._name}() input last dimension must be even"
                torch._check(last_dim % 2 == 0, lambda: msg)
            elif last_dim % 2 != 0:
                raise ValueError(
                    f"Activation.{self._name}() input last dimension must be even, got {last_dim}"
                )
        with autocast_disabled(tensor.device):
            return apply_activation(tensor, self).to(dtype=tensor.dtype)

    def __repr__(self) -> str:
        args: list[str] = []
        if self._name == "swiglu":
            if self._up_first:
                args.append("up_first=True")
            if self._gate_bound is not None:
                args.append(f"gate_bound={self._gate_bound_opt!r}")
            if self._up_bound is not None:
                args.append(f"up_bound={self._up_bound_opt!r}")
            if self._gate_alpha is not None:
                args.append(f"gate_alpha={self._gate_alpha_opt!r}")
            if self._up_bias is not None:
                args.append(f"up_bias={self._up_bias_opt!r}")
        elif self._input_softcap is not None:
            args.append(f"input_softcap={self._input_softcap_opt!r}")
        return f"Activation.{self._name}({', '.join(args)})"

    # Private decoded accessors & kernel launch helpers (excluded from public API snapshot).

    @property
    def _gate_bound_opt(self) -> float | None:
        return decode_compile_float(self._gate_bound)

    @property
    def _up_bound_opt(self) -> float | None:
        return decode_compile_float(self._up_bound)

    @property
    def _gate_alpha_opt(self) -> float | None:
        return decode_compile_float(self._gate_alpha)

    @property
    def _up_bias_opt(self) -> float | None:
        return decode_compile_float(self._up_bias)

    @property
    def _input_softcap_opt(self) -> float | None:
        return decode_compile_float(self._input_softcap)

    @property
    def _is_clamped(self) -> bool:
        return self._gate_bound is not None or self._up_bound is not None

    @property
    def _has_affine(self) -> bool:
        alpha = self._gate_alpha_opt
        bias = self._up_bias_opt
        return (alpha is not None and (_is_symbolic_scalar(alpha) or alpha != 1.0)) or (
            bias is not None and (_is_symbolic_scalar(bias) or bias != 0.0)
        )

    @property
    def _has_softcap(self) -> bool:
        return self._input_softcap is not None

    @property
    def _gate_bound_value(self) -> float:
        val = self._gate_bound_opt
        return math.inf if val is None else val

    @property
    def _up_bound_value(self) -> float:
        val = self._up_bound_opt
        return math.inf if val is None else val

    @property
    def _gate_alpha_value(self) -> float:
        val = self._gate_alpha_opt
        return 1.0 if val is None else val

    @property
    def _up_bias_value(self) -> float:
        val = self._up_bias_opt
        return 0.0 if val is None else val

    @property
    def _input_softcap_value(self) -> float:
        val = self._input_softcap_opt
        return 1.0 if val is None else val

    def _swiglu_kernel_kwargs(self) -> dict[str, Any]:
        return {
            "gate_bound": float(self._gate_bound_value),
            "up_bound": float(self._up_bound_value),
            "gate_alpha": float(self._gate_alpha_value),
            "up_bias": float(self._up_bias_value),
            "is_clamped": self._is_clamped,
            "has_affine": self._has_affine,
        }

    def _kernel_kwargs(self) -> dict[str, Any]:
        return {
            **self._swiglu_kernel_kwargs(),
            "input_softcap": float(self._input_softcap_value),
            "has_softcap": self._has_softcap,
        }

    def _pack_op_params(self) -> list[float] | None:
        if self._name == "swiglu":
            if not self._is_clamped and not self._has_affine:
                return None
            return [
                self._gate_bound_value,
                self._up_bound_value,
                self._gate_alpha_value,
                self._up_bias_value,
            ]
        softcap = self._input_softcap_opt
        return None if softcap is None else [softcap]


def pack_activation_op_params(activation: Activation | None) -> list[float] | None:
    """Pack optional :class:`Activation` float modifiers for a ``custom_op`` ``float[]?`` arg."""
    return None if activation is None else activation._pack_op_params()


def activation_name(activation: Activation | None) -> InputActivation | None:
    """Return the canonical activation name, or ``None`` for identity."""
    return None if activation is None else activation.name


def activation_width(activation: Activation | None) -> int:
    """Return how many source columns produce one activated column (2 for SwiGLU, else 1)."""
    return 2 if activation is not None and activation.is_gated else 1


def activation_kernel_kwargs(activation: Activation | None) -> dict[str, Any]:
    """Return concrete Triton launch kwargs for an optional activation."""
    if activation is not None:
        return activation._kernel_kwargs()
    return {
        "gate_bound": math.inf,
        "up_bound": math.inf,
        "gate_alpha": 1.0,
        "up_bias": 0.0,
        "is_clamped": False,
        "has_affine": False,
        "input_softcap": 1.0,
        "has_softcap": False,
    }


@overload
def parse_activation(
    activation: object,
    *,
    require_activation: Literal[True],
    name: str = "Input",
) -> Activation: ...


@overload
def parse_activation(
    activation: object,
    *,
    require_activation: Literal[False] = False,
    name: str = "Input",
) -> Activation | None: ...


def parse_activation(
    activation: object,
    *,
    require_activation: bool = False,
    name: str = "Input",
) -> Activation | None:
    """Validate a public :class:`Activation` (or optional ``None``)."""
    if activation is None:
        if require_activation:
            raise TypeError(
                f"{name} activation must be an Activation (e.g. Activation.swiglu()), got None"
            )
        return None
    if not isinstance(activation, Activation):
        expected = "an Activation" if require_activation else "an Activation or None"
        raise TypeError(
            f"{name} activation must be {expected} (e.g. Activation.swiglu()), "
            f"got {type(activation).__name__}"
        )
    return activation


@overload
def validate_activation_args(
    activation_fn: str | None,
    *,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    input_softcap: float | None = None,
    require_activation: Literal[True],
    name: str = "Input",
) -> Activation: ...


@overload
def validate_activation_args(
    activation_fn: str | None,
    *,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    input_softcap: float | None = None,
    require_activation: Literal[False] = False,
    name: str = "Input",
) -> Activation | None: ...


def _validate_activation_name(
    activation_fn: str | None,
    *,
    require_activation: bool,
    name: str,
) -> InputActivation | None:
    if require_activation:
        if activation_fn not in _INPUT_ACTIVATIONS:
            raise ValueError(
                f"{name} activation must be 'gelu', 'gelu_tanh', 'relu2', or 'swiglu', "
                f"got {activation_fn!r}"
            )
        return activation_fn
    if activation_fn not in _SUPPORTED_INPUT_ACTIVATIONS:
        raise ValueError(
            f"unsupported input activation {activation_fn!r}; "
            "expected 'gelu', 'gelu_tanh', 'relu2', 'swiglu', or None"
        )
    return activation_fn


def validate_activation_args(
    activation_fn: str | None,
    *,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    input_softcap: float | None = None,
    require_activation: bool = False,
    name: str = "Input",
) -> Activation | None:
    """Validate flat ``custom_op`` activation primitives and return an :class:`Activation`."""
    parsed = _validate_activation_name(
        activation_fn, require_activation=require_activation, name=name
    )

    if not isinstance(up_first, bool):
        raise TypeError(f"up_first must be a boolean, got {type(up_first).__name__}")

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
        if up_first:
            raise ValueError(f"{name} activation={parsed!r} does not accept up_first=True")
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
        if parsed is None:
            if input_softcap is not None:
                raise ValueError(f"{name} activation=None does not accept input_softcap")
            return None
        resolved_softcap = (
            None
            if input_softcap is None
            else validate_positive_finite_float(
                input_softcap, f"{name} input_softcap must be finite and positive"
            )
        )
        return Activation._create(name=parsed, input_softcap=resolved_softcap)

    if input_softcap is not None:
        raise ValueError(f"{name} activation='swiglu' does not accept input_softcap")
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
    canonical_alpha = (
        None
        if resolved_alpha is None
        or (
            not torch.compiler.is_compiling()
            and not _is_symbolic_scalar(resolved_alpha)
            and resolved_alpha == 1.0
        )
        else resolved_alpha
    )
    canonical_bias = (
        None
        if resolved_bias is None
        or (
            not torch.compiler.is_compiling()
            and not _is_symbolic_scalar(resolved_bias)
            and resolved_bias == 0.0
        )
        else resolved_bias
    )
    return Activation._create(
        name="swiglu",
        up_first=up_first,
        gate_bound=resolved_gate_bound,
        up_bound=resolved_up_bound,
        gate_alpha=canonical_alpha,
        up_bias=canonical_bias,
    )


def _unpack_optional_bound(value: float) -> float | None:
    if not _is_symbolic_scalar(value) and value == math.inf:
        return None
    return value


@overload
def validate_activation_op_args(
    activation_fn: str | None,
    *,
    up_first: bool = False,
    act_params: Sequence[float] | None = None,
    require_activation: Literal[True],
    name: str = "Input",
) -> Activation: ...


@overload
def validate_activation_op_args(
    activation_fn: str | None,
    *,
    up_first: bool = False,
    act_params: Sequence[float] | None = None,
    require_activation: Literal[False] = False,
    name: str = "Input",
) -> Activation | None: ...


def validate_activation_op_args(
    activation_fn: str | None,
    *,
    up_first: bool = False,
    act_params: Sequence[float] | None = None,
    require_activation: bool = False,
    name: str = "Input",
) -> Activation | None:
    """Validate flat ``custom_op`` activation name, ``up_first``, and packed ``act_params``."""
    parsed = _validate_activation_name(
        activation_fn, require_activation=require_activation, name=name
    )
    if act_params is None:
        return validate_activation_args(parsed, up_first=up_first, name=name)
    if not isinstance(act_params, Sequence) or isinstance(act_params, (str, bytes)):
        raise TypeError(
            f"{name} act_params must be a sequence of floats or None, "
            f"got {type(act_params).__name__}"
        )
    if parsed is None:
        raise ValueError(f"{name} activation=None does not accept act_params")
    if parsed == "swiglu":
        if len(act_params) != 4:
            raise ValueError(
                f"{name} activation='swiglu' act_params must have length 4 "
                f"[gate_bound, up_bound, gate_alpha, up_bias], got {len(act_params)}"
            )
        return validate_activation_args(
            "swiglu",
            up_first=up_first,
            gate_bound=_unpack_optional_bound(act_params[0]),
            up_bound=_unpack_optional_bound(act_params[1]),
            gate_alpha=act_params[2],
            up_bias=act_params[3],
            require_activation=True,
            name=name,
        )
    if len(act_params) != 1:
        raise ValueError(
            f"{name} activation={parsed!r} act_params must have length 1 "
            f"[input_softcap], got {len(act_params)}"
        )
    return validate_activation_args(
        parsed,
        up_first=up_first,
        input_softcap=act_params[0],
        require_activation=True,
        name=name,
    )


def apply_activation(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    activation: Activation | None,
) -> torch.Tensor:
    """Apply a validated :class:`Activation` (or identity) in FP32 (FP64 for ``float64``)."""
    if activation is None:
        return input
    calc_dtype = torch.float64 if input.dtype is torch.float64 else torch.float32
    if activation.name in ("gelu", "gelu_tanh", "relu2"):
        values = input.to(dtype=calc_dtype)
        softcap = activation._input_softcap_opt
        if softcap is not None:
            values = softcap * torch.tanh(values / softcap)
        if activation.name == "gelu":
            return torch.nn.functional.gelu(values, approximate="none")
        if activation.name == "gelu_tanh":
            return torch.nn.functional.gelu(values, approximate="tanh")
        values = torch.nn.functional.relu(values)
        return values * values
    first, second = input.to(dtype=calc_dtype).chunk(2, dim=-1)
    up, gate = (first, second) if activation._up_first else (second, first)
    gate_bound = activation._gate_bound_opt
    up_bound = activation._up_bound_opt
    if gate_bound is not None:
        gate = torch.clamp(gate, max=gate_bound)
    if up_bound is not None:
        up = torch.clamp(up, min=-up_bound, max=up_bound)
    if activation._has_affine:
        return (up + activation._up_bias_value) * (
            gate * torch.sigmoid(activation._gate_alpha_value * gate)
        )
    return up * torch.nn.functional.silu(gate)


DEFAULT_SWIGLU_ACTIVATION = Activation.swiglu()


__all__ = [
    "DEFAULT_SWIGLU_ACTIVATION",
    "LOGICAL_DTYPE_KINDS",
    "Activation",
    "InputActivation",
    "PreparedActivation",
    "PreparedActivationFormat",
    "activation_kernel_kwargs",
    "activation_name",
    "activation_width",
    "apply_activation",
    "pack_activation_op_params",
    "parse_activation",
    "slice_prepared_seq",
    "validate_activation_args",
    "validate_activation_op_args",
]
