"""Pure-Python metadata, shape, dtype, and scalar validation for ``moe_router``.

Keep this module free of Triton imports so portable CPU, fake-tensor, and
``torch.compile`` paths can validate arguments without initializing GPU drivers.
"""

from __future__ import annotations

from typing import Literal, cast

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import require_strided, validate_finite_float
from piper_kernels.weights._convrot._prepare import (
    validate_convrot_prep_args,
    validate_prepare_for_weight,
)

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


def _validate_weight_2d(
    tensor: torch.Tensor,
    *,
    name: str,
    rows_label: str,
    hidden_size: int | torch.SymInt,
    device: torch.device,
    input_dtype: torch.dtype,
) -> int | torch.SymInt:
    require_strided(tensor, name=name)
    if tensor.ndim != 2:
        raise ValueError(
            f"moe_router {name} must be 2-D [{rows_label}, hidden_size], got {tuple(tensor.shape)}"
        )
    if tensor.device != device:
        raise ValueError(f"moe_router {name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in (input_dtype, torch.float32):
        raise ValueError(
            f"moe_router {name} dtype must match input ({input_dtype}) or float32, "
            f"got {tensor.dtype}"
        )
    num_rows, weight_hidden = tensor.shape
    _check_positive_dim(num_rows, rows_label)
    _check_equal_dim(
        weight_hidden,
        hidden_size,
        f"moe_router {name} hidden_size must match input.shape[-1]",
    )
    return num_rows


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


def _validate_shared_experts(
    *,
    num_shared_experts: int | torch.SymInt | None,
    shared_gate_weight: torch.Tensor | None,
    hidden_size: int | torch.SymInt,
    device: torch.device,
    input_dtype: torch.dtype,
) -> int | torch.SymInt:
    if num_shared_experts is not None:
        if isinstance(num_shared_experts, bool) or not isinstance(
            num_shared_experts, (int, torch.SymInt)
        ):
            raise TypeError(
                "moe_router num_shared_experts must be an integer or None, "
                f"got {type(num_shared_experts).__name__}"
            )
        if isinstance(num_shared_experts, torch.SymInt):
            torch._check(
                num_shared_experts >= 0,
                lambda: "moe_router num_shared_experts must be >= 0",
            )
        elif num_shared_experts < 0:
            raise ValueError(
                f"moe_router num_shared_experts must be >= 0, got {num_shared_experts}"
            )

    if shared_gate_weight is None:
        return 0 if num_shared_experts is None else num_shared_experts

    num_shared_gates = _validate_weight_2d(
        shared_gate_weight,
        name="shared_gate_weight",
        rows_label="num_shared_gates",
        hidden_size=hidden_size,
        device=device,
        input_dtype=input_dtype,
    )
    if num_shared_experts is None:
        return num_shared_gates
    _check_positive_dim(num_shared_experts, "num_shared_experts")
    if isinstance(num_shared_gates, torch.SymInt) or isinstance(num_shared_experts, torch.SymInt):
        torch._check(
            (num_shared_gates == 1) | (num_shared_experts == num_shared_gates),
            lambda: (
                "moe_router num_shared_experts must match shared_gate_weight rows "
                "unless shared_gate_weight has 1 row"
            ),
        )
    elif num_shared_gates not in (1, num_shared_experts):
        raise ValueError(
            f"moe_router num_shared_experts ({num_shared_experts}) must match "
            f"shared_gate_weight rows ({num_shared_gates}) unless shared_gate_weight has 1 row"
        )
    return num_shared_experts


def validate_moe_router_scoring(scoring: str) -> MoERouterScoring:
    """Validate and narrow a router scoring function name."""
    if not isinstance(scoring, str):
        raise TypeError(f"moe_router scoring must be a str, got {type(scoring).__name__}")
    if scoring not in SUPPORTED_SCORING:
        raise ValueError(f"moe_router scoring must be one of {SUPPORTED_SCORING}, got {scoring!r}")
    return scoring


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
    num_shared_experts: int | None = None,
    shared_gate_weight: torch.Tensor | None = None,
) -> tuple[MoERouterScoring, float, int]:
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

    num_experts = _validate_weight_2d(
        weight,
        name="weight",
        rows_label="num_experts",
        hidden_size=hidden_size,
        device=device,
        input_dtype=input.dtype,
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
    resolved_shared = _validate_shared_experts(
        num_shared_experts=num_shared_experts,
        shared_gate_weight=shared_gate_weight,
        hidden_size=hidden_size,
        device=device,
        input_dtype=input.dtype,
    )

    return resolved_scoring, resolved_scale, cast(int, resolved_shared)


def validate_moe_router_convrot_prep(
    convrot_group_size: int | torch.SymInt,
    convrot_input_scale: torch.Tensor | None,
    *,
    hidden_size: int | torch.SymInt,
    device: torch.device,
) -> int:
    """Validate low-level ConvRot activation preparation args for ``piper_kernels::moe_router``."""
    return validate_convrot_prep_args(
        convrot_group_size,
        convrot_input_scale,
        operator="moe_router",
        in_features=hidden_size,
        device=device,
        in_features_label="hidden_size",
    )


def validate_moe_router_prepare_for(
    prepare_for: torch.Tensor,
    *,
    input: torch.Tensor,  # noqa: A002 - match linear/moe_ffn terminology
) -> tuple[int, torch.Tensor | None]:
    """Validate optional 2-D/3-D ``prepare_for`` weight and return ``(group_size, input_scale)``."""
    return validate_prepare_for_weight(
        prepare_for,
        operator="moe_router",
        device=input.device,
        dtype=input.dtype,
        in_features=input.shape[-1],
        allow_3d=True,
        input_shape=tuple(input.shape),
        in_features_label="hidden_size",
    )


def supports_moe_router_target(device: torch.device) -> bool:
    """Return True when ``device``'s accelerator target supports native ``moe_router`` kernels."""
    return device.type == "cuda" and AcceleratorTarget.from_device(device).is_supported


def require_supported_moe_router_device(device: torch.device, *, check_target: bool) -> None:
    """Reject CPU and unsupported GPU targets before launching or mutating."""
    if device.type not in ("cuda", "meta") or (
        check_target and device.type == "cuda" and not supports_moe_router_target(device)
    ):
        raise ValueError(f"moe_router requires a supported CUDA or ROCm GPU, got {device}")


__all__ = [
    "SUPPORTED_DTYPES",
    "SUPPORTED_SCORING",
    "MoERouterScoring",
    "require_supported_moe_router_device",
    "supports_moe_router_target",
    "validate_moe_router",
    "validate_moe_router_convrot_prep",
    "validate_moe_router_prepare_for",
    "validate_moe_router_scoring",
]
