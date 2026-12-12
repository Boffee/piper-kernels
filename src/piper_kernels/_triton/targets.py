"""Backend-aware hardware facts required by Triton kernels."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import torch

SUPPORTED_NVIDIA_ARCHITECTURES: tuple[str, ...] = ("sm80", "sm86", "sm89", "sm120", "sm121")
SUPPORTED_AMD_ARCHITECTURES: tuple[str, ...] = ("gfx1200", "gfx1201")
SUPPORTED_AMD_PLATFORMS: tuple[str, ...] = ("linux", "win32")
# Deprecated alias retained temporarily for unmigrated Waves 2-3 callers; delete in Wave 4.
GFX120X_ARCHITECTURES = SUPPORTED_AMD_ARCHITECTURES

GFX1201_INT8_ACCUMULATOR_SEED = 0x155555
GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION = 4096
# Two output workgroups per WGP on 32-WGP gfx1201.
GFX1201_MIN_FULL_GRID_TILES = 64


@dataclass(frozen=True, slots=True)
class AcceleratorSpec:
    """Immutable hardware capabilities and physical limits for one supported GPU architecture."""

    backend: Literal["cuda", "hip"]
    architecture: str
    max_shared_mem_bytes: int
    max_threads_per_cta: int
    cus_per_unit: int
    supports_tma: bool = False
    supports_pdl: bool = False
    supports_warp_specialization: bool = False
    supports_uint8_int8_mma: bool = False
    supports_wmma_iu8: bool = False


ACCELERATOR_SPECS: Mapping[tuple[str, str], AcceleratorSpec] = MappingProxyType(
    {
        ("cuda", "sm80"): AcceleratorSpec(
            backend="cuda",
            architecture="sm80",
            max_shared_mem_bytes=163_840,
            max_threads_per_cta=1024,
            cus_per_unit=1,
            supports_uint8_int8_mma=True,
        ),
        ("cuda", "sm86"): AcceleratorSpec(
            backend="cuda",
            architecture="sm86",
            max_shared_mem_bytes=98_304,
            max_threads_per_cta=1024,
            cus_per_unit=1,
            supports_uint8_int8_mma=True,
        ),
        ("cuda", "sm89"): AcceleratorSpec(
            backend="cuda",
            architecture="sm89",
            max_shared_mem_bytes=98_304,
            max_threads_per_cta=1024,
            cus_per_unit=1,
            supports_uint8_int8_mma=True,
        ),
        ("cuda", "sm120"): AcceleratorSpec(
            backend="cuda",
            architecture="sm120",
            max_shared_mem_bytes=98_304,
            max_threads_per_cta=1024,
            cus_per_unit=1,
            supports_tma=True,
            supports_pdl=True,
            supports_warp_specialization=True,
            supports_uint8_int8_mma=True,
        ),
        ("cuda", "sm121"): AcceleratorSpec(
            backend="cuda",
            architecture="sm121",
            max_shared_mem_bytes=98_304,
            max_threads_per_cta=1024,
            cus_per_unit=1,
            supports_tma=True,
            supports_pdl=True,
            supports_warp_specialization=True,
            supports_uint8_int8_mma=True,
        ),
        ("hip", "gfx1200"): AcceleratorSpec(
            backend="hip",
            architecture="gfx1200",
            max_shared_mem_bytes=65_536,
            max_threads_per_cta=1024,
            cus_per_unit=2,
            supports_wmma_iu8=True,
        ),
        ("hip", "gfx1201"): AcceleratorSpec(
            backend="hip",
            architecture="gfx1201",
            max_shared_mem_bytes=65_536,
            max_threads_per_cta=1024,
            cus_per_unit=2,
            supports_wmma_iu8=True,
        ),
    }
)


def _normalize_architecture(architecture: object | None) -> str | None:
    """Return a canonical architecture name without optional feature suffixes."""
    if architecture is None:
        return None
    normalized = str(architecture).strip().lower().partition(":")[0]
    return normalized or None


@dataclass(frozen=True, slots=True)
class AcceleratorTarget:
    """Describe accelerator facts using compiler backend names such as CUDA/HIP."""

    backend: str
    architecture: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", self.backend.strip().lower())
        object.__setattr__(
            self,
            "architecture",
            _normalize_architecture(self.architecture),
        )

    @classmethod
    def from_device(cls, device: torch.device) -> AcceleratorTarget:
        """Resolve ``device`` without requiring Triton to be installed."""
        if device.type != "cuda":
            return cls(backend=device.type)
        if getattr(torch.version, "hip", None) is not None:
            properties = torch.cuda.get_device_properties(device)
            return cls(
                backend="hip",
                architecture=getattr(properties, "gcnArchName", None),
            )
        major, minor = torch.cuda.get_device_capability(device)  # noqa: TID251 - canonical target probe
        return cls(backend="cuda", architecture=f"sm{major}{minor}")

    @classmethod
    def from_compiler_target(cls, target: object) -> AcceleratorTarget:
        """Normalize a compiler target exposing ``backend`` and ``arch``."""
        backend = getattr(target, "backend", None)
        if not isinstance(backend, str):
            raise TypeError("compiler target must expose a string backend")
        backend = backend.strip().lower()
        architecture = getattr(target, "arch", None)
        if backend == "cuda":
            architecture = f"sm{architecture}" if isinstance(architecture, int) else None
        elif not isinstance(architecture, str):
            architecture = None
        return cls(backend=backend, architecture=architecture)

    @property
    def is_nvidia_cuda(self) -> bool:
        """Return whether this target uses NVIDIA's CUDA backend."""
        return self.backend == "cuda"

    @property
    def is_amd_hip(self) -> bool:
        """Return whether this target uses AMD's HIP backend."""
        return self.backend == "hip"

    @property
    def accelerator_spec(self) -> AcceleratorSpec | None:
        """Return the immutable hardware spec for this target, or ``None`` if unsupported."""
        if self.architecture is None:
            return None
        return ACCELERATOR_SPECS.get((self.backend, self.architecture))

    @property
    def is_supported_nvidia_cuda(self) -> bool:
        """Return whether this target is an explicitly supported NVIDIA CUDA architecture."""
        return self.is_nvidia_cuda and self.architecture in SUPPORTED_NVIDIA_ARCHITECTURES

    @property
    def is_supported_amd_hip(self) -> bool:
        """Return whether this target is an explicitly supported AMD HIP architecture on this OS."""
        return (
            sys.platform in SUPPORTED_AMD_PLATFORMS
            and self.is_amd_hip
            and self.architecture in SUPPORTED_AMD_ARCHITECTURES
        )

    @property
    def is_supported_target(self) -> bool:
        """Return whether this target is an explicitly supported NVIDIA or AMD accelerator."""
        return self.is_supported_nvidia_cuda or self.is_supported_amd_hip

    @property
    def supports_tma(self) -> bool:
        """Return whether this target supports NVIDIA Tensor Memory Accelerator (TMA)."""
        spec = self.accelerator_spec
        return spec is not None and spec.supports_tma

    @property
    def supports_pdl(self) -> bool:
        """Return whether this target supports Programmatic Dependent Launch (PDL)."""
        spec = self.accelerator_spec
        return spec is not None and spec.supports_pdl

    @property
    def supports_warp_specialization(self) -> bool:
        """Return whether this target supports dynamic register warp specialization."""
        spec = self.accelerator_spec
        return spec is not None and spec.supports_warp_specialization

    @property
    def supports_uint8_int8_mma(self) -> bool:
        """Return whether Piper Attention's NVIDIA UINT8-by-INT8 MMAv2 lowering is supported."""
        spec = self.accelerator_spec
        return spec is not None and spec.supports_uint8_int8_mma

    @property
    def supports_wmma_iu8(self) -> bool:
        """Return whether this target supports AMD wave32 INT8/UINT8 WMMA instructions."""
        spec = self.accelerator_spec
        return spec is not None and spec.supports_wmma_iu8

    @property
    def max_shared_mem_bytes(self) -> int | None:
        """Return the usable per-CTA dynamic shared memory / LDS budget in bytes, or ``None``."""
        spec = self.accelerator_spec
        return None if spec is None else spec.max_shared_mem_bytes

    @property
    def max_threads_per_cta(self) -> int | None:
        """Return the maximum thread count per CTA / workgroup, or ``None`` if unsupported."""
        spec = self.accelerator_spec
        return None if spec is None else spec.max_threads_per_cta

    @property
    def cus_per_unit(self) -> int | None:
        """Return compute units per reported multiprocessor (1 SM on CUDA, 2 CUs/WGP on HIP)."""
        spec = self.accelerator_spec
        return None if spec is None else spec.cus_per_unit

    # Legacy family/capability helpers retained temporarily for unmigrated Waves 2-3 callers;
    # delete in Wave 4 once all features use explicit AcceleratorSpec/ARCH_TUNINGS lookups.

    def is_architecture(self, *architectures: str) -> bool:
        """Match one of the exact canonical architecture names."""
        return self.architecture is not None and self.architecture in (
            _normalize_architecture(architecture) for architecture in architectures
        )

    def is_hip_architecture(self, *architectures: str) -> bool:
        """Match one of the exact canonical AMD HIP architecture names."""
        return self.is_amd_hip and self.is_architecture(*architectures)

    @property
    def cuda_capability(self) -> tuple[int, int] | None:
        """Return the CUDA compute capability encoded by an ``smXX`` architecture."""
        if not self.is_nvidia_cuda or self.architecture is None:
            return None
        encoded = self.architecture.removeprefix("sm")
        if encoded == self.architecture or not encoded.isdecimal():
            return None
        capability = int(encoded)
        return divmod(capability, 10)

    def is_cuda_capability(self, major: int, minor: int | None = None) -> bool:
        """Match a CUDA compute-capability family or exact target."""
        capability = self.cuda_capability
        if capability is None:
            return False
        target_major, target_minor = capability
        return target_major == major and (minor is None or target_minor == minor)

    def cuda_capability_at_least(self, major: int, minor: int = 0) -> bool:
        """Return whether this is a CUDA target at or above a capability."""
        capability = self.cuda_capability
        return capability is not None and capability >= (major, minor)

    @property
    def is_sm12x(self) -> bool:
        """Return whether this target is a consumer Blackwell SM12x CUDA GPU."""
        return self.is_cuda_capability(12)


def gfx1201_int8_accumulator_seed(
    target: AcceleratorTarget, reduction_width: int, output_tiles: int
) -> int:
    """Return the ``0x155555`` zero-crossing seed for long INT8 reductions on gfx1201.

    For reductions of 4,096+ INT8 elements across a full grid (>= 64 output tiles) on
    ``gfx1201``, seeding INT32 accumulators with ``0x155555`` centers partial sums away
    from the signed zero crossing, sustaining higher matrix clock frequency on a stock
    RX 9070 XT. Kernels subtract the seed in INT32 before scaling; each INT8 product
    contributes at most ``128 * 128``, bounding the overflow-safe reduction width.
    """
    seed = GFX1201_INT8_ACCUMULATOR_SEED
    if (
        target.is_hip_architecture("gfx1201")
        and output_tiles >= GFX1201_MIN_FULL_GRID_TILES
        and GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION
        <= reduction_width
        <= (2**31 - 1 - seed) // (128 * 128)
    ):
        return seed
    return 0
