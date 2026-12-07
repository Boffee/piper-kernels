"""Select dense Piper execution from operand-device metadata."""

import sys
from typing import Protocol

import torch

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

from ._amd.gluon import run_attention as amd_attention
from ._nvidia import policy as nvidia_policy
from ._nvidia.gluon_async_copy import run_attention as nvidia_attention
from ._nvidia.policy import (
    select_execution_plan as select_nvidia_execution_plan,  # noqa: F401
)


class AttentionImplementation(Protocol):
    """Callable contract for dense Piper Attention native backends."""

    def __call__(  # noqa: PLR0913
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: float,
        is_causal: bool,
        *,
        window_left: int | None = None,
        window_right: int | None = None,
        sinks: torch.Tensor | None = None,
        return_lse: bool = False,
        output: torch.Tensor | None = None,
        lse: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...


def supports_amd_target(target: AcceleratorTarget) -> bool:
    """Return whether target uses the four-wave Q64/K64 ROCm RDNA4 dense Piper kernel."""
    return sys.platform in ("linux", "win32") and target.is_hip_architecture(*GFX120X_ARCHITECTURES)


def select_backend(target: AcceleratorTarget) -> AttentionImplementation | None:
    """Return the native implementation for ``target``, or ``None`` when unsupported."""
    if nvidia_policy.supports_target(target):
        return nvidia_attention
    if supports_amd_target(target):
        return amd_attention
    return None
