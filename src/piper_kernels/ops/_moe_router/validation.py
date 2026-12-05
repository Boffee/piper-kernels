"""Pure-Python metadata, shape, dtype, and scalar validation for ``moe_router``.

Keep this module free of Triton imports so portable CPU, fake-tensor, and
``torch.compile`` paths can validate arguments without initializing GPU drivers.
"""

from __future__ import annotations

from typing import Literal, cast

import torch

from piper_kernels._validation import require_strided, validate_finite_float

type MoERouterScoring = Literal["softmax", "sigmoid"]

SUPPORTED_SCORING: tuple[MoERouterScoring, ...] = ("softmax", "sigmoid")
SUPPORTED_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)


def _check_positive_dim(dim: int | torch.SymInt, name: str) -> None:
    if isinstance(dim, torch.SymInt):
        torch._check(dim >= 1, lambda: f"moe_router {name} must be >= 1")
    elif dim < 1:
        raise ValueError(f"moe_router {name} must be >= 1, got {dim}")


def _check_equal_dim(
    actual: int | torch.SymInt,
    expected: int | torch.SymInt,
    message: str,
) -> None:
    if isinstance(actual, torch.SymInt) or isinstance(expected, torch.SymInt):
        torch._check(actual == expected, lambda: message)
    elif actual != expected:
        raise ValueError(f"{message}, got {actual} and {expected}")


def _validate_optional_expert_vector(
    tensor: torch.Tensor | None,
    *,
    name: str,
    num_experts: int | torch.SymInt,
    device: torch.device,
    allowed_dtypes: tuple[torch.dtype, ...],
) -> None:
    if tensor is None:
        return
    require_strided(tensor, name=name)
    if tensor.device != device:
        raise ValueError(f"moe_router {name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in allowed_dtypes:
        raise ValueError(
            f"moe_router {name} dtype must be one of {allowed_dtypes}, got {tensor.dtype}"
        )
    if tensor.ndim != 1:
        raise ValueError(f"moe_router {name} must be 1-D [num_experts], got {tuple(tensor.shape)}")
    _check_equal_dim(
        tensor.shape[0],
        num_experts,
        f"moe_router {name} length must match weight num_experts",
    )


def validate_moe_router_scoring(scoring: str) -> MoERouterScoring:
    """Validate and narrow a router scoring function name."""
    if not isinstance(scoring, str):
        raise TypeError(f"moe_router scoring must be a str, got {type(scoring).__name__}")
    if scoring not in SUPPORTED_SCORING:
        raise ValueError(f"moe_router scoring must be one of {SUPPORTED_SCORING}, got {scoring!r}")
    return cast(MoERouterScoring, scoring)


def validate_moe_router(
    input: torch.Tensor,  # noqa: A002 - match linear/moe_ffn terminology
    weight: torch.Tensor,
    *,
    top_k: int,
    bias: torch.Tensor | None = None,
    scoring: str = "softmax",
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    scaling_factor: float = 1.0,
) -> tuple[MoERouterScoring, float]:
    """Validate all metadata, shapes, dtypes, devices, and scalar flags for ``moe_router``."""
    require_strided(input, name="input")
    if input.ndim < 1:
        raise ValueError(
            f"moe_router input must have shape [..., hidden_size], got {tuple(input.shape)}"
        )
    if input.dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            f"moe_router input must be float16, bfloat16, or float32, got {input.dtype}"
        )
    hidden_size = input.shape[-1]
    _check_positive_dim(hidden_size, "hidden_size")
    device = input.device

    require_strided(weight, name="weight")
    if weight.ndim != 2:
        raise ValueError(
            f"moe_router weight must be 2-D [num_experts, hidden_size], got {tuple(weight.shape)}"
        )
    if weight.device != device:
        raise ValueError(f"moe_router weight must be on {device}, got {weight.device}")
    allowed_weight_dtypes = (input.dtype, torch.float32)
    if weight.dtype not in allowed_weight_dtypes:
        raise ValueError(
            f"moe_router weight dtype must match input ({input.dtype}) or float32, "
            f"got {weight.dtype}"
        )
    num_experts, weight_hidden = weight.shape
    _check_positive_dim(num_experts, "num_experts")
    _check_equal_dim(
        weight_hidden,
        hidden_size,
        "moe_router weight hidden_size must match input.shape[-1]",
    )

    if isinstance(top_k, bool) or not isinstance(top_k, (int, torch.SymInt)):
        raise TypeError(f"moe_router top_k must be an integer, got {type(top_k).__name__}")
    if isinstance(top_k, torch.SymInt) or isinstance(num_experts, torch.SymInt):
        torch._check(top_k >= 1, lambda: "moe_router top_k must be >= 1")
        torch._check(top_k <= num_experts, lambda: "moe_router top_k must be <= num_experts")
    elif top_k < 1 or top_k > num_experts:
        raise ValueError(f"moe_router top_k must be in [1, {num_experts}], got {top_k}")

    resolved_scoring = validate_moe_router_scoring(scoring)

    if not isinstance(renormalize, bool):
        raise TypeError(f"moe_router renormalize must be a bool, got {type(renormalize).__name__}")

    resolved_scale = validate_finite_float(
        scaling_factor,
        "moe_router scaling_factor must be a finite float",
    )

    allowed_vec_dtypes = tuple(dict.fromkeys((input.dtype, weight.dtype, torch.float32)))
    _validate_optional_expert_vector(
        bias,
        name="bias",
        num_experts=num_experts,
        device=device,
        allowed_dtypes=allowed_vec_dtypes,
    )
    _validate_optional_expert_vector(
        correction_bias,
        name="correction_bias",
        num_experts=num_experts,
        device=device,
        allowed_dtypes=allowed_vec_dtypes,
    )

    return resolved_scoring, resolved_scale


__all__ = [
    "SUPPORTED_DTYPES",
    "SUPPORTED_SCORING",
    "MoERouterScoring",
    "validate_moe_router",
    "validate_moe_router_scoring",
]
