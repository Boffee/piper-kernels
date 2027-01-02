"""Metadata validation and immutable ``Norm`` specification for generalized normalization."""

from __future__ import annotations

import math
from collections.abc import Callable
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
    """Immutable normalization specification constructed via :meth:`rms` or :meth:`layer`.

    Core factories configure the normalization statistic and optional static affine
    parameters (1-D ``[H]`` or grouped 2-D ``[G, H]``). Chain :meth:`gated` for
    per-element SiLU/sigmoid gating or :meth:`modulated` for adaptive per-token /
    indexed scale-and-shift modulation (AdaLN, AdaLN-Zero, FiLM, AdaRMSNorm).
    """

    __slots__ = (
        "_bias",
        "_eps",
        "_gate",
        "_gate_type",
        "_mod_indices",
        "_mod_python_indexing",
        "_mod_scale",
        "_mod_scale_offset",
        "_mod_shift",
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
    _mod_scale: torch.Tensor | None
    _mod_shift: torch.Tensor | None
    _mod_indices: torch.Tensor | None
    _mod_scale_offset: str | float | None
    _mod_python_indexing: bool

    def __init__(self) -> None:
        raise TypeError("Construct Norm via Norm.rms(...) or Norm.layer(...)")

    @classmethod
    def _create_base(
        cls,
        *,
        name: NormName,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float | None,
        weight_offset: float | None,
    ) -> Norm:
        obj = object.__new__(cls)
        object.__setattr__(obj, "_name", name)
        object.__setattr__(obj, "_weight", weight)
        object.__setattr__(obj, "_bias", bias)
        object.__setattr__(obj, "_eps", encode_compile_float(eps))
        object.__setattr__(obj, "_weight_offset", encode_compile_float(weight_offset))
        object.__setattr__(obj, "_gate", None)
        object.__setattr__(obj, "_gate_type", "silu")
        object.__setattr__(obj, "_norm_before_gate", True)
        object.__setattr__(obj, "_mod_scale", None)
        object.__setattr__(obj, "_mod_shift", None)
        object.__setattr__(obj, "_mod_indices", None)
        object.__setattr__(obj, "_mod_scale_offset", None)
        object.__setattr__(obj, "_mod_python_indexing", True)
        return obj

    def _copy_slots(
        self,
        *,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        gate: torch.Tensor | None = None,
        mod_scale: torch.Tensor | None = None,
        mod_shift: torch.Tensor | None = None,
        mod_indices: torch.Tensor | None = None,
        mod_scale_offset: str | float | None = None,
        mod_python_indexing: bool = True,
    ) -> Norm:
        obj = object.__new__(Norm)
        object.__setattr__(obj, "_name", self._name)
        object.__setattr__(obj, "_weight", weight)
        object.__setattr__(obj, "_bias", bias)
        object.__setattr__(obj, "_eps", self._eps)
        object.__setattr__(obj, "_weight_offset", self._weight_offset)
        object.__setattr__(obj, "_gate", gate)
        object.__setattr__(obj, "_gate_type", self._gate_type)
        object.__setattr__(obj, "_norm_before_gate", self._norm_before_gate)
        object.__setattr__(obj, "_mod_scale", mod_scale)
        object.__setattr__(obj, "_mod_shift", mod_shift)
        object.__setattr__(obj, "_mod_indices", mod_indices)
        object.__setattr__(obj, "_mod_scale_offset", mod_scale_offset)
        object.__setattr__(obj, "_mod_python_indexing", mod_python_indexing)
        return obj

    def _with_gate(self, gate: torch.Tensor) -> Norm:
        """Return a copy of this gated ``Norm`` with ``gate`` replaced."""
        return self._copy_slots(weight=self._weight, bias=self._bias, gate=gate)

    def _with_modulated(
        self,
        scale: torch.Tensor | None,
        shift: torch.Tensor | None,
        *,
        indices: torch.Tensor | None = None,
        python_indexing: bool | None = None,
    ) -> Norm:
        """Return a copy of this modulated ``Norm`` with modulation operands replaced."""
        return self._copy_slots(
            weight=self._weight,
            bias=self._bias,
            mod_scale=scale,
            mod_shift=shift,
            mod_indices=indices,
            mod_scale_offset=self._mod_scale_offset,
            mod_python_indexing=(
                self._mod_python_indexing if python_indexing is None else python_indexing
            ),
        )

    def _map_tensors(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        include_indices: bool = False,
    ) -> Norm:
        """Apply ``fn`` to each active tensor field, returning ``self`` if none change."""
        weight = None if self._weight is None else fn(self._weight)
        bias = None if self._bias is None else fn(self._bias)
        gate = None if self._gate is None else fn(self._gate)
        mod_scale = None if self._mod_scale is None else fn(self._mod_scale)
        mod_shift = None if self._mod_shift is None else fn(self._mod_shift)
        mod_indices = (
            fn(self._mod_indices)
            if include_indices and self._mod_indices is not None
            else self._mod_indices
        )
        if (
            weight is self._weight
            and bias is self._bias
            and gate is self._gate
            and mod_scale is self._mod_scale
            and mod_shift is self._mod_shift
            and mod_indices is self._mod_indices
        ):
            return self
        return self._copy_slots(
            weight=weight,
            bias=bias,
            gate=gate,
            mod_scale=mod_scale,
            mod_shift=mod_shift,
            mod_indices=mod_indices,
            mod_scale_offset=self._mod_scale_offset,
            mod_python_indexing=self._mod_python_indexing,
        )

    def _clone_base(self) -> Norm:
        return self._copy_slots(weight=self._weight, bias=self._bias)

    @classmethod
    def _build_core(
        cls,
        *,
        name: NormName,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float | None,
        weight_offset: float | None,
    ) -> Norm:
        prefix = f"Norm.{name}"
        if weight is not None and not isinstance(weight, torch.Tensor):
            raise TypeError(
                f"{prefix} weight must be a Tensor or None, got {type(weight).__name__}"
            )
        if bias is not None and not isinstance(bias, torch.Tensor):
            raise TypeError(f"{prefix} bias must be a Tensor or None, got {type(bias).__name__}")
        stored_eps = (
            None
            if eps is None
            else _elide_default_float(_validate_norm_eps(eps, prefix=prefix), default=1e-6)
        )
        stored_offset = (
            None
            if weight_offset is None
            else _elide_default_float(
                _validate_norm_weight_offset(
                    weight_offset, has_weight=weight is not None, prefix=prefix
                ),
                default=0.0,
            )
        )
        return cls._create_base(
            name=name,
            weight=weight,
            bias=bias,
            eps=stored_eps,
            weight_offset=stored_offset,
        )

    @classmethod
    def rms(
        cls,
        weight: torch.Tensor | None = None,
        *,
        eps: float | None = None,
        weight_offset: float | None = None,
    ) -> Norm:
        """Create an RMSNorm specification with optional scale and additive offset.

        ``eps`` defaults to ``1e-6`` and ``weight_offset`` defaults to ``0.0``
        (``None`` avoids Dynamo symbolizing default float kwargs under ``dynamic=True``).
        Chain :meth:`gated` or :meth:`modulated` for gated or adaptive RMSNorm.
        """
        return cls._build_core(
            name="rms", weight=weight, bias=None, eps=eps, weight_offset=weight_offset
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
        Chain :meth:`gated` or :meth:`modulated` for gated or adaptive LayerNorm (AdaLN).
        """
        return cls._build_core(
            name="layer", weight=weight, bias=bias, eps=eps, weight_offset=weight_offset
        )

    def gated(
        self,
        gate: torch.Tensor,
        *,
        gate_type: NormGateType = "silu",
        norm_before_gate: bool = True,
    ) -> Norm:
        """Return a new gated ``Norm`` applying ``silu(gate)`` or ``sigmoid(gate)``."""
        if self.is_gated:
            raise ValueError("Norm is already gated")
        if self.is_modulated:
            raise ValueError("Cannot combine gated and modulated Norm")
        if not isinstance(gate, torch.Tensor):
            raise TypeError(f"Norm.gated gate must be a Tensor, got {type(gate).__name__}")
        if gate_type not in _VALID_NORM_GATE_TYPES:
            raise ValueError(
                f"Norm.gated gate_type must be one of {sorted(_VALID_NORM_GATE_TYPES)}, "
                f"got {gate_type!r}"
            )
        if not isinstance(norm_before_gate, bool):
            raise TypeError(
                f"Norm.gated norm_before_gate must be a bool, got {type(norm_before_gate).__name__}"
            )
        obj = self._clone_base()
        object.__setattr__(obj, "_gate", gate)
        object.__setattr__(obj, "_gate_type", gate_type)
        object.__setattr__(obj, "_norm_before_gate", norm_before_gate)
        return obj

    def modulated(
        self,
        scale: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
        *,
        indices: torch.Tensor | None = None,
        scale_offset: float | None = None,
        python_indexing: bool = True,
    ) -> Norm:
        """Return an adaptively modulated ``Norm``: ``y * (scale_offset + scale) + shift``.

        Supports shared ``[H]`` / ``[1, ..., 1, H]``, broadcast (e.g. ``[B, 1, H]``),
        per-row ``[*leading, H]``, or indexed ``[N_cond, H]`` modulation tables selected
        by ``indices`` (1-D ``[rows]`` or ``[*leading]`` ``int32``/``int64``).
        ``scale_offset`` defaults to ``1.0`` (AdaLN-Zero ``(1 + scale) * y + shift``);
        pass ``scale_offset=0.0`` for FiLM / pre-shifted modulation tables.
        """
        if self.is_modulated:
            raise ValueError("Norm is already modulated")
        if self.is_gated:
            raise ValueError("Cannot combine gated and modulated Norm")
        if scale is None and shift is None:
            raise ValueError("Norm.modulated requires scale and/or shift to be provided")
        if scale is not None and not isinstance(scale, torch.Tensor):
            raise TypeError(
                f"Norm.modulated scale must be a Tensor or None, got {type(scale).__name__}"
            )
        if shift is not None and not isinstance(shift, torch.Tensor):
            raise TypeError(
                f"Norm.modulated shift must be a Tensor or None, got {type(shift).__name__}"
            )
        if indices is not None and not isinstance(indices, torch.Tensor):
            raise TypeError(
                f"Norm.modulated indices must be a Tensor or None, got {type(indices).__name__}"
            )
        if not isinstance(python_indexing, bool):
            raise TypeError(
                "Norm.modulated python_indexing must be a bool, "
                f"got {type(python_indexing).__name__}"
            )
        if indices is None and not python_indexing:
            raise ValueError("Norm.modulated python_indexing=False requires indices to be provided")
        if scale is None:
            if scale_offset is not None:
                raise ValueError("Norm.modulated scale_offset requires scale to be provided")
            stored_scale_offset: float | None = None
        else:
            stored_scale_offset = (
                None
                if scale_offset is None
                else _elide_default_float(
                    validate_finite_float(
                        scale_offset, "Norm.modulated scale_offset must be a finite float"
                    ),
                    default=1.0,
                )
            )
        obj = self._clone_base()
        object.__setattr__(obj, "_mod_scale", scale)
        object.__setattr__(obj, "_mod_shift", shift)
        object.__setattr__(obj, "_mod_indices", indices)
        object.__setattr__(obj, "_mod_scale_offset", encode_compile_float(stored_scale_offset))
        object.__setattr__(obj, "_mod_python_indexing", python_indexing)
        return obj

    @property
    def name(self) -> Literal["rms", "layer"]:
        """Return the canonical normalization name."""
        return self._name

    @property
    def is_gated(self) -> bool:
        """Return whether this normalization carries a gate tensor."""
        return self._gate is not None

    @property
    def is_modulated(self) -> bool:
        """Return whether this normalization carries adaptive scale/shift modulation."""
        return self._mod_scale is not None or self._mod_shift is not None

    # Private decoded accessors (excluded from public API snapshot).

    @property
    def _affine_ref(self) -> torch.Tensor | None:
        return self._weight if self._weight is not None else self._bias

    @property
    def _eps_opt(self) -> float | None:
        return decode_compile_float(self._eps)

    @property
    def _weight_offset_opt(self) -> float | None:
        return decode_compile_float(self._weight_offset)

    @property
    def _mod_scale_offset_opt(self) -> float | None:
        return decode_compile_float(self._mod_scale_offset)

    @property
    def _eps_value(self) -> float:
        val = self._eps_opt
        return 1e-6 if val is None else val

    @property
    def _weight_offset_value(self) -> float:
        val = self._weight_offset_opt
        return 0.0 if val is None else val

    @property
    def _mod_scale_offset_value(self) -> float:
        val = self._mod_scale_offset_opt
        return 1.0 if val is None else val

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Norm is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Norm is immutable")

    def _iter_tensors(
        self,
        *,
        prefix: str = "",
        include_indices: bool = False,
    ) -> tuple[tuple[str, torch.Tensor], ...]:
        """Return ``(name, tensor)`` pairs for all active tensor fields on this ``Norm``."""
        fields: list[tuple[str, torch.Tensor | None]] = [
            ("weight", self._weight),
            ("bias", self._bias),
            ("gate", self._gate),
            ("mod_scale", self._mod_scale),
            ("mod_shift", self._mod_shift),
        ]
        if include_indices:
            fields.append(("mod_indices", self._mod_indices))
        return tuple((f"{prefix}{name}", t) for name, t in fields if t is not None)

    def _key(self) -> tuple[object, ...]:
        return (
            self._name,
            id(self._weight),
            id(self._bias),
            self._eps_value,
            self._weight_offset_value,
            id(self._gate),
            self._gate_type,
            self._norm_before_gate,
            id(self._mod_scale),
            id(self._mod_shift),
            id(self._mod_indices),
            self._mod_scale_offset_value,
            self._mod_python_indexing,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Norm):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def _format_modulated_repr(self) -> str:
        m_parts: list[str] = []
        if self._mod_scale is not None:
            m_parts.append(f"scale={_format_tensor_summary(self._mod_scale)}")
        if self._mod_shift is not None:
            m_parts.append(f"shift={_format_tensor_summary(self._mod_shift)}")
        if self._mod_indices is not None:
            m_parts.append(f"indices={_format_tensor_summary(self._mod_indices)}")
        so_val = self._mod_scale_offset_opt
        if so_val is not None and (isinstance(so_val, torch.SymFloat) or so_val != 1.0):
            m_parts.append(f"scale_offset={so_val!r}")
        if not self._mod_python_indexing:
            m_parts.append("python_indexing=False")
        return f".modulated({', '.join(m_parts)})"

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
        base = f"Norm.{self._name}({', '.join(parts)})"
        if self.is_gated:
            assert self._gate is not None
            g_parts = [f"gate={_format_tensor_summary(self._gate)}"]
            if self._gate_type != "silu":
                g_parts.append(f"gate_type={self._gate_type!r}")
            if not self._norm_before_gate:
                g_parts.append("norm_before_gate=False")
            return f"{base}.gated({', '.join(g_parts)})"
        if self.is_modulated:
            return f"{base}{self._format_modulated_repr()}"
        return base


def validate_norm_instance(
    norm: object,
    *,
    operator: str,
    arg_name: str = "norm",
    allowed_names: tuple[NormName, ...] = ("rms",),
    allow_gate: bool = True,
    allow_modulation: bool = False,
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
    if not allow_modulation and norm.is_modulated:
        prefix = operator if arg_name == "norm" else f"{operator} {arg_name}"
        raise ValueError(f"{prefix} does not support modulated Norm")
    return norm


def validate_input_norm(
    input_norm: object,
    residual: torch.Tensor | None,
    *,
    operator: str,
    allowed_names: tuple[NormName, ...] = ("rms",),
) -> Norm | None:
    """Validate optional ungated, unmodulated ``input_norm`` paired with ``residual``."""
    if input_norm is None:
        return None
    resolved = validate_norm_instance(
        input_norm,
        operator=operator,
        arg_name="input_norm",
        allowed_names=allowed_names,
        allow_gate=False,
        allow_modulation=False,
    )
    if residual is None:
        raise ValueError("input_norm requires residual to be provided")
    return resolved


class InputNormLaunchArgs(NamedTuple):
    """Unpacked kernel arguments and constexpr flags for optional ``input_norm``."""

    weight: torch.Tensor
    stride: int | torch.SymInt
    bias: torch.Tensor
    bias_stride: int | torch.SymInt
    eps: float
    weight_offset: float
    has_input_norm: bool
    is_layer_norm: bool
    has_weight: bool
    has_bias: bool
    is_unit_stride: bool
    bias_is_unit_stride: bool


def unpack_input_norm_launch_args(
    input_norm: Norm | None,
    fallback_tensor: torch.Tensor,
    *,
    resolve_views: bool = False,
) -> InputNormLaunchArgs:
    """Extract kernel pointers, strides, scalars, and constexpr flags from ``input_norm``."""
    if input_norm is None:
        return InputNormLaunchArgs(
            fallback_tensor,
            0,
            fallback_tensor,
            0,
            1e-6,
            0.0,
            False,
            False,
            False,
            False,
            False,
            False,
        )
    w = input_norm._weight
    b = input_norm._bias
    if resolve_views:
        if w is not None:
            w = torch.resolve_neg(torch.resolve_conj(w))
        if b is not None:
            b = torch.resolve_neg(torch.resolve_conj(b))
    w_stride: int | torch.SymInt = w.stride(0) if w is not None else 0
    b_stride: int | torch.SymInt = b.stride(0) if b is not None else 0
    return InputNormLaunchArgs(
        w if w is not None else fallback_tensor,
        w_stride,
        b if b is not None else fallback_tensor,
        b_stride,
        input_norm._eps_value,
        input_norm._weight_offset_value,
        True,
        input_norm.name == "layer",
        w is not None,
        b is not None,
        isinstance(w_stride, int) and w_stride == 1,
        isinstance(b_stride, int) and b_stride == 1,
    )


def validate_norm_residual(
    residual: torch.Tensor,
    *,
    x: torch.Tensor,
    dtype: torch.dtype | None = None,
) -> None:
    """Validate optional single-stream in-place ``residual`` operand metadata."""
    require_strided(residual, name="residual", allow_neg_conj=False)
    if residual.device != x.device:
        raise ValueError(f"residual must be on {x.device}, got {residual.device}")
    expected_dtype = x.dtype if dtype is None else dtype
    if residual.dtype is not expected_dtype:
        raise ValueError(f"residual dtype must match x ({expected_dtype}), got {residual.dtype}")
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


def _require_norm_param_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    require_strided(tensor, name=name, allow_neg_conj=True)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in (dtype, torch.float32):
        raise ValueError(f"{name} dtype must match x ({dtype}) or float32, got {tensor.dtype}")


def _validate_affine_tensor(
    tensor: torch.Tensor,
    *,
    norm_target: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
    allow_grouped: bool,
) -> None:
    hidden_dim = norm_target.shape[-1]
    _require_norm_param_tensor(tensor, name=name, device=device, dtype=dtype)
    if tensor.ndim == 1:
        if tensor.shape[0] != hidden_dim:
            raise ValueError(f"{name} must have shape [{hidden_dim}], got {tuple(tensor.shape)}")
        return
    if allow_grouped and tensor.ndim == 2:
        if norm_target.ndim < 2:
            raise ValueError(
                f"2-D grouped {name} requires x with at least 2 dimensions, "
                f"got x shape {tuple(norm_target.shape)} and {name} shape {tuple(tensor.shape)}"
            )
        if tensor.shape[0] != norm_target.shape[-2] or tensor.shape[1] != hidden_dim:
            raise ValueError(
                f"{name} must have shape [{hidden_dim}] or "
                f"[{norm_target.shape[-2]}, {hidden_dim}], got {tuple(tensor.shape)}"
            )
        return
    expected = (
        f"[{hidden_dim}] or [{norm_target.shape[-2]}, {hidden_dim}]"
        if (allow_grouped and norm_target.ndim >= 2)
        else f"[{hidden_dim}]"
    )
    raise ValueError(f"{name} must have shape {expected}, got {tuple(tensor.shape)}")


def validate_norm_weight(
    weight: torch.Tensor | None,
    *,
    norm_target: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    resolved_offset: float = 0.0,
    name: str = "weight",
    allow_grouped: bool = True,
) -> None:
    """Validate optional 1-D or 2-D grouped norm weight metadata against ``norm_target``."""
    if weight is None:
        if isinstance(resolved_offset, torch.SymFloat):
            torch._check(
                resolved_offset == 0.0, lambda: "weight_offset requires weight to be provided"
            )
        elif resolved_offset != 0.0:
            raise ValueError("weight_offset requires weight to be provided")
        return
    _validate_affine_tensor(
        weight,
        norm_target=norm_target,
        device=device,
        dtype=dtype,
        name=name,
        allow_grouped=allow_grouped,
    )


def _validate_norm_bias(
    bias: torch.Tensor | None,
    *,
    norm_target: torch.Tensor,
    weight: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
    name: str = "bias",
    allow_grouped: bool = True,
) -> None:
    """Validate optional 1-D or 2-D grouped LayerNorm bias metadata against ``norm_target``."""
    if bias is None:
        return
    _validate_affine_tensor(
        bias,
        norm_target=norm_target,
        device=device,
        dtype=dtype,
        name=name,
        allow_grouped=allow_grouped,
    )
    if weight is not None and tuple(bias.shape) != tuple(weight.shape):
        raise ValueError(
            f"{name} shape {tuple(bias.shape)} must match weight shape {tuple(weight.shape)}"
        )


def _is_broadcastable_mod_shape(
    mod_shape: tuple[int | torch.SymInt, ...],
    leading_shape: tuple[int | torch.SymInt, ...],
    hidden_dim: int | torch.SymInt,
) -> bool:
    if len(mod_shape) < 1 or len(mod_shape) > len(leading_shape) + 1:
        return False
    if mod_shape[-1] != hidden_dim:
        return False
    mod_lead = mod_shape[:-1]
    pad = len(leading_shape) - len(mod_lead)
    padded = (1,) * pad + mod_lead
    for m_dim, x_dim in zip(padded, leading_shape, strict=True):
        if (isinstance(m_dim, torch.SymInt) or m_dim != 1) and m_dim != x_dim:
            return False
    return True


def _validate_indexed_modulation(
    scale: torch.Tensor | None,
    shift: torch.Tensor | None,
    indices: torch.Tensor,
    *,
    leading_shape: tuple[int | torch.SymInt, ...],
    hidden_dim: int | torch.SymInt,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    require_strided(indices, name="mod_indices", allow_neg_conj=False)
    if indices.device != device:
        raise ValueError(f"mod_indices must be on {device}, got {indices.device}")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"mod_indices dtype must be int32 or int64, got {indices.dtype}")
    if not indices.is_contiguous():
        raise ValueError("mod_indices must be contiguous")
    rows = math.prod(leading_shape)
    valid_shape = (indices.ndim == 1 and indices.shape[0] == rows) or (
        tuple(indices.shape) == tuple(leading_shape)
    )
    if not valid_shape:
        raise ValueError(
            f"mod_indices must have shape ({rows},) or {tuple(leading_shape)}, "
            f"got {tuple(indices.shape)}"
        )
    num_cond: int | torch.SymInt | None = None
    for name, tensor in (("mod_scale", scale), ("mod_shift", shift)):
        if tensor is None:
            continue
        _require_norm_param_tensor(tensor, name=name, device=device, dtype=dtype)
        if tensor.ndim != 2 or tensor.shape[1] != hidden_dim:
            raise ValueError(
                f"indexed {name} must have shape [N_cond, {hidden_dim}], got {tuple(tensor.shape)}"
            )
        if not isinstance(tensor.shape[0], torch.SymInt) and tensor.shape[0] < 1:
            raise ValueError(f"indexed {name} must be nonempty, got {tuple(tensor.shape)}")
        if num_cond is not None and tensor.shape[0] != num_cond:
            raise ValueError(
                f"indexed mod_scale and mod_shift must have matching row count, "
                f"got {num_cond} and {tensor.shape[0]}"
            )
        num_cond = tensor.shape[0]


def _validate_norm_modulation(
    spec: Norm,
    *,
    leading_shape: tuple[int | torch.SymInt, ...],
    hidden_dim: int | torch.SymInt,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Validate adaptive modulation tensors (``scale``, ``shift``, ``indices``)."""
    if not spec.is_modulated:
        return
    if spec._affine_ref is not None and spec._affine_ref.ndim == 2:
        raise ValueError("modulated Norm cannot be combined with 2-D grouped weight or bias")
    scale = spec._mod_scale
    shift = spec._mod_shift
    indices = spec._mod_indices
    if indices is not None:
        _validate_indexed_modulation(
            scale,
            shift,
            indices,
            leading_shape=leading_shape,
            hidden_dim=hidden_dim,
            device=device,
            dtype=dtype,
        )
        return
    for name, tensor in (("mod_scale", scale), ("mod_shift", shift)):
        if tensor is None:
            continue
        _require_norm_param_tensor(tensor, name=name, device=device, dtype=dtype)
        if not _is_broadcastable_mod_shape(tuple(tensor.shape), leading_shape, hidden_dim):
            raise ValueError(
                f"{name} shape {tuple(tensor.shape)} is not broadcastable to "
                f"{(*leading_shape, hidden_dim)}"
            )


def _validate_norm_tensors(
    x: torch.Tensor,
    spec: Norm | None,
    residual: torch.Tensor | None,
    input_norm: Norm | None,
    *,
    dtype: torch.dtype | None = None,
) -> None:
    resolved_dtype = x.dtype if dtype is None else dtype
    if residual is not None:
        validate_norm_residual(residual, x=x, dtype=resolved_dtype)

    device = x.device
    if spec is not None:
        validate_norm_weight(
            spec._weight,
            norm_target=x,
            device=device,
            dtype=resolved_dtype,
            resolved_offset=spec._weight_offset_value,
        )
        _validate_norm_bias(
            spec._bias,
            norm_target=x,
            weight=spec._weight,
            device=device,
            dtype=resolved_dtype,
        )
        if spec._gate is not None:
            _require_norm_param_tensor(spec._gate, name="gate", device=device, dtype=resolved_dtype)
            if tuple(spec._gate.shape) != tuple(x.shape):
                raise ValueError(
                    f"gate shape {tuple(spec._gate.shape)} must match x shape {tuple(x.shape)}"
                )
        _validate_norm_modulation(
            spec,
            leading_shape=tuple(x.shape[:-1]),
            hidden_dim=x.shape[-1],
            device=device,
            dtype=resolved_dtype,
        )
    if input_norm is not None:
        validate_norm_weight(
            input_norm._weight,
            norm_target=x,
            device=device,
            dtype=resolved_dtype,
            resolved_offset=input_norm._weight_offset_value,
            name="input_norm.weight",
            allow_grouped=False,
        )
        _validate_norm_bias(
            input_norm._bias,
            norm_target=x,
            weight=input_norm._weight,
            device=device,
            dtype=resolved_dtype,
            name="input_norm.bias",
            allow_grouped=False,
        )

    if residual is not None and not torch.compiler.is_compiling():
        disjoint_checks = (
            *(input_norm._iter_tensors(prefix="input_norm.") if input_norm is not None else ()),
            *(spec._iter_tensors(include_indices=True) if spec is not None else ()),
        )
        for other_name, other in disjoint_checks:
            if residual is other or tensors_may_overlap(residual, other):
                raise ValueError(f"residual must be disjoint from {other_name}")


def validate_norm(
    x: torch.Tensor,
    spec: Norm | None,
    *,
    residual: torch.Tensor | None = None,
    input_norm: Norm | None = None,
    dtype: torch.dtype | None = None,
    operator: str = "norm",
) -> tuple[Norm | None, Norm | None]:
    """Validate generalized single-stream norm metadata and return ``(spec, input_norm)``."""
    require_strided(x, name="x", allow_neg_conj=True)
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension, got shape {tuple(x.shape)}")
    resolved_dtype = x.dtype if dtype is None else dtype
    if resolved_dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"x dtype must be float16, bfloat16, or float32, got {resolved_dtype}")
    if spec is None and residual is None:
        raise ValueError("norm requires a Norm spec or residual to be provided")
    resolved_spec = (
        None
        if spec is None
        else validate_norm_instance(
            spec,
            operator=operator,
            arg_name="spec",
            allowed_names=("rms", "layer"),
            allow_gate=True,
            allow_modulation=True,
        )
    )
    resolved_in = validate_input_norm(
        input_norm, residual, operator=operator, allowed_names=("rms", "layer")
    )
    if (
        resolved_in is not None
        and resolved_spec is not None
        and resolved_spec._affine_ref is not None
        and resolved_spec._affine_ref.ndim == 2
    ):
        raise ValueError("input_norm cannot be combined with 2-D grouped norm weight or bias")
    _validate_norm_tensors(x, resolved_spec, residual, resolved_in, dtype=resolved_dtype)
    if residual is not None:
        reject_autograd(
            x,
            residual,
            *(t for _, t in (resolved_spec._iter_tensors() if resolved_spec is not None else ())),
            *(t for _, t in (resolved_in._iter_tensors() if resolved_in is not None else ())),
            operator=f"{operator} with residual",
        )
    return resolved_spec, resolved_in


def unflatten_grouped_in_row(
    x: torch.Tensor,
    norm: Norm,
) -> tuple[torch.Tensor, Norm]:
    """Unflatten a grouped-in-row ``[..., G * D]`` tensor (and optional gate) to ``[..., G, D]``."""
    affine_ref = norm._affine_ref
    assert affine_ref is not None
    g, h = affine_ref.shape
    norm_in = norm if norm._gate is None else norm._with_gate(norm._gate.unflatten(-1, (g, h)))
    return x.unflatten(-1, (g, h)), norm_in


def norm_per_group_dim(norm: Norm | None, *, grouped_in_row: bool) -> int | None:
    """Return group count ``G`` for per-group 2-D norms (not grouped-in-row), else ``None``."""
    if (
        norm is not None
        and not grouped_in_row
        and norm._affine_ref is not None
        and norm._affine_ref.ndim == 2
        and isinstance(norm._affine_ref.shape[0], int)
    ):
        return norm._affine_ref.shape[0]
    return None


def norm_row_alignment(norm: Norm | None, *, grouped_in_row: bool) -> int:
    """Return required chunk-row alignment (``G`` for per-group 2-D norms, else ``1``)."""
    group_dim = norm_per_group_dim(norm, grouped_in_row=grouped_in_row)
    return group_dim if group_dim is not None and group_dim > 1 else 1


def validate_grouped_input_norm(
    spec: object,
    ref_tensor: torch.Tensor,
    *,
    in_features: int | torch.SymInt,
    dtype: torch.dtype,
    has_prepared: bool,
    operator: str,
    arg_name: str = "norm",
) -> tuple[Norm | None, bool]:
    """Validate optional 1-D or grouped 2-D ``Norm`` on a 3-D ``[B, S, H]`` input tensor."""
    if spec is None:
        return None, False
    if has_prepared:
        raise ValueError(f"Cannot combine PreparedActivation input with {arg_name}")
    resolved = validate_norm_instance(
        spec,
        operator=operator,
        arg_name=arg_name,
        allowed_names=("rms", "layer"),
        allow_gate=True,
        allow_modulation=True,
    )
    for field_name, tensor in resolved._iter_tensors(include_indices=True):
        if not isinstance(tensor, torch.Tensor) or hasattr(tensor, "_storage_tensors"):
            raise TypeError(
                f"{operator} {arg_name}.{field_name} must be an unquantized torch.Tensor, "
                f"got {type(tensor).__name__}"
            )
    affine_ref = resolved._affine_ref
    grouped_in_row = False
    if affine_ref is not None and affine_ref.ndim == 2:
        g_dim, d_dim = affine_ref.shape
        if g_dim * d_dim != in_features:
            raise ValueError(
                f"{operator} 2-D grouped {arg_name} affine {tuple(affine_ref.shape)} "
                f"must satisfy G * D == in_features ({in_features})"
            )
        if resolved._gate is not None:
            require_strided(resolved._gate, name="gate", allow_neg_conj=True)
            if tuple(resolved._gate.shape) != tuple(ref_tensor.shape):
                raise ValueError(
                    f"gate shape {tuple(resolved._gate.shape)} must match input shape "
                    f"{tuple(ref_tensor.shape)}"
                )
        val_x, val_norm = unflatten_grouped_in_row(ref_tensor, resolved)
        grouped_in_row = True
    else:
        val_x, val_norm = ref_tensor, resolved
    validate_norm(val_x, val_norm, dtype=dtype, operator=operator)
    return resolved, grouped_in_row


__all__ = [
    "InputNormLaunchArgs",
    "Norm",
    "NormGateType",
    "NormName",
    "norm_per_group_dim",
    "norm_row_alignment",
    "unflatten_grouped_in_row",
    "unpack_input_norm_launch_args",
    "validate_grouped_input_norm",
    "validate_input_norm",
    "validate_norm",
    "validate_norm_instance",
    "validate_norm_residual",
    "validate_norm_weight",
]
