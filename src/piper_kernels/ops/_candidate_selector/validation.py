"""Pure-Python compile-safe metadata validation for ``candidate_selector``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    require_int_in_range,
    require_strided,
    validate_nonnegative_finite_float,
    validate_nonnegative_int,
    validate_seed_int64,
)

SUPPORTED_FLOAT_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)
SUPPORTED_INT_DTYPES: tuple[torch.dtype, ...] = (torch.int32, torch.int64)
MAX_TOP_K = 64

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


def _validate_control[T](
    value: T | torch.Tensor,
    *,
    name: str,
    default: T,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    shapes: tuple[tuple[_Dim, ...], ...],
    validate_scalar: Callable[[T], T],
) -> tuple[T, torch.Tensor | None]:
    if isinstance(value, torch.Tensor):
        return default, _require_tensor(
            value, name=name, device=device, dtypes=dtypes, shapes=shapes
        )
    return validate_scalar(value), None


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
    temp_val, temp_t = _validate_control(
        temperature,
        name="temperature",
        default=0.0,
        device=device,
        dtypes=SUPPORTED_FLOAT_DTYPES,
        shapes=ctrl_shapes,
        validate_scalar=lambda v: validate_nonnegative_finite_float(
            v, "temperature must be finite and >= 0.0"
        ),
    )
    seed_val, seed_t = _validate_control(
        seed,
        name="seed",
        default=0,
        device=device,
        dtypes=SUPPORTED_INT_DTYPES,
        shapes=ctrl_shapes,
        validate_scalar=validate_seed_int64,
    )
    pos_val, pos_t = _validate_control(
        pos,
        name="pos",
        default=0,
        device=device,
        dtypes=SUPPORTED_INT_DTYPES,
        shapes=ctrl_shapes,
        validate_scalar=lambda v: validate_nonnegative_int(v, "pos must be a non-negative integer"),
    )

    return SelectorControls(
        temperature=temp_val,
        temperature_tensor=temp_t,
        seed=seed_val,
        seed_tensor=seed_t,
        pos=pos_val,
        pos_tensor=pos_t,
    )


def require_supported_candidate_selector_device(
    device: torch.device,
    *,
    operator: str,
) -> None:
    """Reject non-GPU/non-meta devices using pure metadata (zero hardware probe)."""
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"{operator} requires a CUDA/ROCm GPU device, got {device}")


def require_supported_candidate_selector_target(
    device: torch.device,
    *,
    operator: str,
) -> None:
    """Reject CPU and unsupported GPU targets before launching the native selector kernel."""
    if device.type != "cuda":
        raise ValueError(f"{operator} requires a CUDA/ROCm GPU device, got {device}")
    target = AcceleratorTarget.from_device(device)
    if not target.is_supported:
        raise ValueError(f"{operator} is not supported on GPU target {target}")


__all__ = [
    "MAX_TOP_K",
    "SUPPORTED_FLOAT_DTYPES",
    "SUPPORTED_INT_DTYPES",
    "SelectorControls",
    "require_supported_candidate_selector_device",
    "require_supported_candidate_selector_target",
    "validate_candidate_selector",
]
