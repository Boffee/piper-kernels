"""Pure-Python compile-safe metadata validation for ``candidate_selector``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    INT64_MAX,
    require_int_in_range,
    require_strided,
    validate_finite_float,
    validate_nonnegative_int,
)

SUPPORTED_FLOAT_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)
SUPPORTED_INT_DTYPES: tuple[torch.dtype, ...] = (torch.int32, torch.int64)
MAX_TOP_K = 64

_INT64_MIN = -(1 << 63)
_UINT64_MAX = (1 << 64) - 1

type _Dim = int | torch.SymInt


@dataclass(frozen=True, slots=True)
class SelectorControls:
    """Validated scalar defaults and optional GPU control tensors for ``candidate_selector``."""

    temperature: float = 0.0
    temperature_tensor: torch.Tensor | None = None
    seed: int = 0
    seed_tensor: torch.Tensor | None = None
    pos: int = 0
    pos_tensor: torch.Tensor | None = None

    @property
    def may_be_stochastic(self) -> bool:
        return (
            self.temperature_tensor is not None
            or isinstance(self.temperature, torch.SymFloat)
            or self.temperature > 0.0
        )


def _require_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device | None,
    dtypes: tuple[torch.dtype, ...],
    ndim: int | None = None,
    shapes: tuple[tuple[_Dim, ...], ...] | None = None,
) -> torch.Tensor:
    tensor = require_strided(tensor, name=name, allow_neg_conj=False)
    if device is not None and tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        allowed = ", ".join(str(dt) for dt in dtypes)
        raise ValueError(f"{name} must have dtype in ({allowed}), got {tensor.dtype}")
    if ndim is not None and tensor.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got {tensor.ndim}-D")
    if shapes is not None and tuple(tensor.shape) not in shapes:
        expected = shapes[0] if len(shapes) == 1 else " or ".join(str(s) for s in shapes)
        raise ValueError(f"{name} must have shape {expected}, got {tuple(tensor.shape)}")
    return tensor


def _validate_scalar_temperature(value: float) -> float:
    scalar = validate_finite_float(value, "temperature must be a finite float")
    if torch.compiler.is_compiling() or isinstance(scalar, torch.SymFloat):
        torch._check(scalar >= 0.0, lambda: "temperature must be >= 0.0")
    elif scalar < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {scalar}")
    return scalar


def _validate_scalar_seed(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, torch.SymInt)):
        raise TypeError(f"seed must be an integer or Tensor, got {type(value).__name__}")
    if isinstance(value, torch.SymInt):
        torch._check(value >= _INT64_MIN, lambda: "seed must fit in 64 bits")
        torch._check(value <= INT64_MAX, lambda: "seed must fit in signed int64 when symbolic")
        return cast(int, value)
    if value < _INT64_MIN or value > _UINT64_MAX:
        raise ValueError(f"seed must fit in 64-bit signed or unsigned integer, got {value}")
    return value - (1 << 64) if value > INT64_MAX else int(value)


def _split_control[T](
    value: T | torch.Tensor,
    *,
    name: str,
    default: T,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    shapes: tuple[tuple[_Dim, ...], ...],
) -> tuple[T | None, torch.Tensor | None]:
    if isinstance(value, torch.Tensor):
        return default, _require_tensor(
            value, name=name, device=device, dtypes=dtypes, shapes=shapes
        )
    return None, None


def validate_candidate_selector(
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden_gate: torch.Tensor,
    anchor_ids: torch.Tensor,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    *,
    temperature: float | torch.Tensor = 0.0,
    seed: int | torch.Tensor = 0,
    pos: int | torch.Tensor = 0,
    return_probs: bool = False,
) -> SelectorControls:
    """Validate shapes, dtypes, devices, and controls at the ``candidate_selector`` boundary."""
    if not isinstance(return_probs, bool):
        raise TypeError(f"return_probs must be a bool, got {type(return_probs).__name__}")

    candidate_ids = _require_tensor(
        candidate_ids, name="candidate_ids", device=None, dtypes=SUPPORTED_INT_DTYPES, ndim=3
    )
    device = candidate_ids.device
    batch, seq_len, top_k = candidate_ids.shape
    require_int_in_range(
        top_k, name="candidate_ids top_k", minimum=1, maximum=MAX_TOP_K, allow_symint=True
    )

    _require_tensor(
        unary_logits,
        name="unary_logits",
        device=device,
        dtypes=SUPPORTED_FLOAT_DTYPES,
        shapes=((batch, seq_len, top_k),),
    )
    hidden_gate = _require_tensor(
        hidden_gate, name="hidden_gate", device=device, dtypes=SUPPORTED_FLOAT_DTYPES, ndim=3
    )
    if hidden_gate.shape[:2] != (batch, seq_len):
        raise ValueError(
            f"hidden_gate leading shape must be ({batch}, {seq_len}), "
            f"got {tuple(hidden_gate.shape[:2])}"
        )
    rank = require_int_in_range(
        hidden_gate.shape[2], name="hidden_gate rank", minimum=1, allow_symint=True
    )

    _require_tensor(
        anchor_ids,
        name="anchor_ids",
        device=device,
        dtypes=SUPPORTED_INT_DTYPES,
        shapes=((batch,),),
    )
    predecessor_codebook = _require_tensor(
        predecessor_codebook,
        name="predecessor_codebook",
        device=device,
        dtypes=SUPPORTED_FLOAT_DTYPES,
        ndim=2,
    )
    vocab_size = require_int_in_range(
        predecessor_codebook.shape[0],
        name="predecessor_codebook vocab_size",
        minimum=1,
        allow_symint=True,
    )
    if predecessor_codebook.shape[1] != rank:
        raise ValueError(
            f"predecessor_codebook rank must match hidden_gate ({rank}), "
            f"got {predecessor_codebook.shape[1]}"
        )
    _require_tensor(
        successor_codebook,
        name="successor_codebook",
        device=device,
        dtypes=SUPPORTED_FLOAT_DTYPES,
        shapes=((vocab_size, rank),),
    )

    ctrl_shapes: tuple[tuple[_Dim, ...], ...] = ((), (1,), (batch,))
    temp_val, temp_t = _split_control(
        temperature,
        name="temperature",
        default=0.0,
        device=device,
        dtypes=SUPPORTED_FLOAT_DTYPES,
        shapes=ctrl_shapes,
    )
    seed_val, seed_t = _split_control(
        seed, name="seed", default=0, device=device, dtypes=SUPPORTED_INT_DTYPES, shapes=ctrl_shapes
    )
    pos_val, pos_t = _split_control(
        pos, name="pos", default=0, device=device, dtypes=SUPPORTED_INT_DTYPES, shapes=ctrl_shapes
    )

    return SelectorControls(
        temperature=_validate_scalar_temperature(cast(float, temperature))
        if temp_val is None
        else temp_val,
        temperature_tensor=temp_t,
        seed=_validate_scalar_seed(cast(int, seed)) if seed_val is None else seed_val,
        seed_tensor=seed_t,
        pos=validate_nonnegative_int(cast(int, pos), "pos must be a non-negative integer")
        if pos_val is None
        else pos_val,
        pos_tensor=pos_t,
    )


def supports_candidate_selector_target(device: torch.device) -> bool:
    """Return True when ``device``'s accelerator target supports native selector kernels."""
    return device.type == "cuda" and AcceleratorTarget.from_device(device).is_supported


def require_supported_candidate_selector_device(
    device: torch.device,
    *,
    operator: str,
    check_target: bool = True,
) -> None:
    """Raise ``ValueError`` when ``device`` cannot run the native GPU selector kernel."""
    if device.type == "meta":
        return
    if device.type != "cuda":
        raise ValueError(f"{operator} requires a CUDA/ROCm GPU device, got {device}")
    if check_target and not supports_candidate_selector_target(device):
        raise ValueError(
            f"{operator} is not supported on GPU target {AcceleratorTarget.from_device(device)}"
        )


__all__ = [
    "MAX_TOP_K",
    "SUPPORTED_FLOAT_DTYPES",
    "SUPPORTED_INT_DTYPES",
    "SelectorControls",
    "require_supported_candidate_selector_device",
    "supports_candidate_selector_target",
    "validate_candidate_selector",
]
