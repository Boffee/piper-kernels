"""Backend-aware hardware facts required by Triton kernels."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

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

_BLACKWELL_ARCHITECTURES = frozenset({"sm120", "sm121"})
_MAX_SHARED_MEM_BYTES: Mapping[str, int] = MappingProxyType(
    {
        "sm80": 163_840,
        "sm86": 98_304,
        "sm89": 98_304,
        "sm120": 98_304,
        "sm121": 98_304,
        "gfx1200": 65_536,
        "gfx1201": 65_536,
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
    def is_known_architecture(self) -> bool:
        """Return whether ``(backend, architecture)`` is a canonical target GPU (OS-independent)."""
        if self.backend == "cuda":
            return self.architecture in SUPPORTED_NVIDIA_ARCHITECTURES
        if self.backend == "hip":
            return self.architecture in SUPPORTED_AMD_ARCHITECTURES
        return False

    @property
    def is_supported(self) -> bool:
        """Return whether this target is a supported GPU on the current host OS."""
        return self.is_known_architecture and (
            self.backend != "hip" or sys.platform in SUPPORTED_AMD_PLATFORMS
        )

    def resolve_tuning[T](self, tunings: Mapping[str, T]) -> T | None:
        """Return ``tunings[architecture]`` when this target is supported, else ``None``."""
        if not self.is_supported or self.architecture is None:
            return None
        return tunings.get(self.architecture)

    @property
    def supports_tma(self) -> bool:
        """Return whether this target supports NVIDIA Tensor Memory Accelerator (TMA)."""
        return self.backend == "cuda" and self.architecture in _BLACKWELL_ARCHITECTURES

    @property
    def supports_pdl(self) -> bool:
        """Return whether this target supports Programmatic Dependent Launch (PDL)."""
        return self.backend == "cuda" and self.architecture in _BLACKWELL_ARCHITECTURES

    @property
    def supports_uint8_int8_mma(self) -> bool:
        """Return whether Piper Attention's NVIDIA UINT8-by-INT8 MMAv2 lowering is supported."""
        return self.backend == "cuda" and self.architecture in SUPPORTED_NVIDIA_ARCHITECTURES

    @property
    def max_shared_mem_bytes(self) -> int | None:
        """Return the usable per-CTA dynamic shared memory / LDS budget in bytes, or ``None``."""
        if not self.is_known_architecture or self.architecture is None:
            return None
        return _MAX_SHARED_MEM_BYTES[self.architecture]

    # Legacy family/capability helpers retained temporarily for unmigrated Waves 2-3 callers;
    # delete in Wave 4 once all features use explicit target capabilities and ARCH_TUNINGS lookups.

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


def int8_accumulator_seed_for_width(
    reduction_width: int,
    output_tiles: int,
    *,
    min_tiles: int = GFX1201_MIN_FULL_GRID_TILES,
) -> int:
    """Return ``0x155555`` when ``(reduction_width, output_tiles)`` fits the safe seed window."""
    seed = GFX1201_INT8_ACCUMULATOR_SEED
    if (
        output_tiles >= min_tiles
        and GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION
        <= reduction_width
        <= (2**31 - 1 - seed) // (128 * 128)
    ):
        return seed
    return 0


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
    if not target.is_hip_architecture("gfx1201"):
        return 0
    return int8_accumulator_seed_for_width(reduction_width, output_tiles)


_SM_COUNT_CACHE: dict[int, int] = {}


def device_sm_count(device: torch.device | int) -> int:
    """Return cached multiprocessor count for a CUDA/ROCm device, or ``0`` if unavailable."""
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return 0
        if device.index is not None:
            device_index = int(device.index)
        elif not torch.cuda.is_available():
            return 0
        else:
            device_index = torch.cuda.current_device()
    else:
        device_index = int(device)
    cached = _SM_COUNT_CACHE.get(device_index)
    if cached is not None:
        return cached
    if not torch.cuda.is_available():
        return 0
    count = getattr(torch.cuda.get_device_properties(device_index), "multi_processor_count", None)
    if type(count) is not int or count <= 0:
        return 0
    if not torch.compiler.is_compiling():
        _SM_COUNT_CACHE[device_index] = count
    return count
