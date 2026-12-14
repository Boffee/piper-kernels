"""Unified deferred implementation, runnable operation harness, and backend capability checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from piper_kernels._triton.targets import AcceleratorTarget

from .quality import QualityCheck

# Backend tuning tables stay lazy so --list does not import every feature package.
# ruff: noqa: PLC0415

type NativeBackend = Literal[
    "piper",
    "sparse_piper",
    "convrot_int8_linear",
    "convrot_int8_conv3d",
    "convrot_int8_piper",
    "convrot_int8_sparse_piper",
]


@dataclass
class Operation[OutputT = torch.Tensor]:
    """Resident inputs/weights; run executes the measured operation call."""

    run: Callable[[], OutputT]
    check: Callable[[OutputT], QualityCheck] | None = None
    configuration: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Implementation[OperationT = Operation[torch.Tensor]]:
    """Defer allocation and compilation until this implementation is measured."""

    name: str
    build: Callable[[], OperationT]
    unsupported_reason: str | None = None
    configuration: Mapping[str, Any] = field(default_factory=dict)


def supports_native_backend(backend: NativeBackend, target: AcceleratorTarget) -> bool:
    """Return whether ``target`` has a native NVIDIA or AMD tuning entry for ``backend``."""
    match backend:
        case "piper":
            from piper_kernels.attention._piper._amd import tuning as amd
            from piper_kernels.attention._piper._nvidia import tuning as nv
        case "sparse_piper":
            from piper_kernels.attention._sparse_piper._amd import tuning as amd
            from piper_kernels.attention._sparse_piper._nvidia import tuning as nv
        case "convrot_int8_linear":
            from piper_kernels.ops._linear.convrot.int8._amd import tuning as amd
            from piper_kernels.ops._linear.convrot.int8._nvidia import tuning as nv
        case "convrot_int8_conv3d":
            from piper_kernels.ops._conv3d.convrot.int8._amd import tuning as amd
            from piper_kernels.ops._conv3d.convrot.int8._nvidia import tuning as nv
        case "convrot_int8_piper":
            from piper_kernels.attention._projected.convrot.int8_piper._amd import tuning as amd
            from piper_kernels.attention._projected.convrot.int8_piper._nvidia import tuning as nv
        case "convrot_int8_sparse_piper":
            from piper_kernels.attention._projected.convrot.int8_sparse_piper._amd import (
                tuning as amd,
            )
            from piper_kernels.attention._projected.convrot.int8_sparse_piper._nvidia import (
                tuning as nv,
            )
    return (nv.resolve_arch_tuning(target) or amd.resolve_arch_tuning(target)) is not None
