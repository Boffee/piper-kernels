"""Backend-aware hardware facts required by Triton kernels."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import torch
from torch._guards import detect_fake_mode  # noqa: TID251 - L0 leaf cannot import _validation

SUPPORTED_NVIDIA_ARCHITECTURES: tuple[str, ...] = ("sm80", "sm86", "sm89", "sm120", "sm121")
SUPPORTED_AMD_ARCHITECTURES: tuple[str, ...] = ("gfx1200", "gfx1201")
SUPPORTED_AMD_PLATFORMS: tuple[str, ...] = ("linux", "win32")

# Largest K avoiding signed int32 wrap on 128 x 128 worst-case int8 products.
INT8_MAX_REDUCTION_WIDTH = (2**31 - 1) // (128 * 128)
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
# Typical multiprocessor counts (SMs on NVIDIA CUDA, WGPs on AMD RDNA4 HIP) used only as
# a fallback when planning without a live device handle (e.g. CPU tests or symbolic tracing).
_DEFAULT_MULTIPROCESSOR_COUNT: Mapping[str, int] = MappingProxyType(
    {
        "sm80": 108,
        "sm86": 82,
        "sm89": 128,
        "sm120": 170,
        "sm121": 48,
        "gfx1200": 16,
        "gfx1201": 32,
    }
)
# Typical last-level cache sizes in bytes (L2 cache on NVIDIA CUDA, Infinity Cache on AMD RDNA4).
# Live CUDA queries exact ``L2_cache_size``; HIP/CPU/meta fall back to these hardware sizes
# because HIP's ``L2_cache_size`` reports the per-SE L2 rather than the 32/64 MiB Infinity Cache.
_DEFAULT_LAST_LEVEL_CACHE_BYTES: Mapping[str, int] = MappingProxyType(
    {
        "sm80": 40 * 1024 * 1024,
        "sm86": 6 * 1024 * 1024,
        "sm89": 48 * 1024 * 1024,
        "sm120": 96 * 1024 * 1024,
        "sm121": 24 * 1024 * 1024,
        "gfx1200": 32 * 1024 * 1024,
        "gfx1201": 64 * 1024 * 1024,
    }
)
_MIN_SHARED_MEM_BYTES_BY_BACKEND: Mapping[str, int] = MappingProxyType(
    {
        "cuda": min(_MAX_SHARED_MEM_BYTES[arch] for arch in SUPPORTED_NVIDIA_ARCHITECTURES),
        "hip": min(_MAX_SHARED_MEM_BYTES[arch] for arch in SUPPORTED_AMD_ARCHITECTURES),
    }
)
# Physical resident warp/wave32 slots per compute unit (SM on CUDA, CU = half-WGP on RDNA4).
_MAX_WARPS_PER_CU: Mapping[str, int] = MappingProxyType(
    {
        "sm80": 64,
        "sm86": 48,
        "sm89": 48,
        "sm120": 48,
        "sm121": 48,
        "gfx1200": 32,
        "gfx1201": 32,
    }
)
_MIN_WARPS_PER_CU_BY_BACKEND: Mapping[str, int] = MappingProxyType(
    {
        "cuda": min(_MAX_WARPS_PER_CU[arch] for arch in SUPPORTED_NVIDIA_ARCHITECTURES),
        "hip": min(_MAX_WARPS_PER_CU[arch] for arch in SUPPORTED_AMD_ARCHITECTURES),
    }
)
WARP_SIZE = 32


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
    def max_shared_mem_bytes(self) -> int | None:
        """Return the usable per-CTA dynamic shared memory / LDS budget in bytes, or ``None``."""
        if not self.is_known_architecture or self.architecture is None:
            return None
        return _MAX_SHARED_MEM_BYTES[self.architecture]

    @property
    def default_multiprocessor_count(self) -> int | None:
        """Return typical SM (CUDA) or WGP (RDNA4 HIP) count for this arch, or ``None``."""
        if not self.is_known_architecture or self.architecture is None:
            return None
        return _DEFAULT_MULTIPROCESSOR_COUNT[self.architecture]

    @property
    def default_last_level_cache_bytes(self) -> int | None:
        """Return typical LLC size in bytes (L2 on CUDA, Infinity Cache on RDNA4), or ``None``."""
        if not self.is_known_architecture or self.architecture is None:
            return None
        return _DEFAULT_LAST_LEVEL_CACHE_BYTES[self.architecture]

    @property
    def cus_per_multiprocessor(self) -> int | None:
        """Return compute units per multiprocessor (1 per NVIDIA SM, 2 per RDNA4 WGP)."""
        if not self.is_known_architecture:
            return None
        return 2 if self.is_amd_hip else 1

    @property
    def max_warps_per_cu(self) -> int | None:
        """Return physical warp / wave32 capacity per compute unit (SM on CUDA, CU on RDNA4)."""
        if not self.is_known_architecture or self.architecture is None:
            return None
        return _MAX_WARPS_PER_CU[self.architecture]

    @property
    def warp_size(self) -> int | None:
        """Return hardware warp / wave32 lane width for known targets, or ``None``."""
        if not self.is_known_architecture:
            return None
        return WARP_SIZE


def resolve_max_shared_mem_bytes(target: AcceleratorTarget) -> int:
    """Return usable per-CTA dynamic shared memory / LDS budget in bytes for ``target``."""
    if (smem := target.max_shared_mem_bytes) is not None:
        return smem
    if (
        target.architecture is None
        and (fallback := _MIN_SHARED_MEM_BYTES_BY_BACKEND.get(target.backend)) is not None
    ):
        return fallback
    raise ValueError(f"Unsupported accelerator target for shared memory query: {target!r}")


def resolve_max_warps_per_cu(target: AcceleratorTarget) -> int:
    """Return physical warp / wave32 capacity per compute unit for ``target``."""
    if (warps := target.max_warps_per_cu) is not None:
        return warps
    if (
        target.architecture is None
        and (fallback := _MIN_WARPS_PER_CU_BY_BACKEND.get(target.backend)) is not None
    ):
        return fallback
    raise ValueError(f"Unsupported accelerator target for warp capacity query: {target!r}")


def resolve_warp_size(target: AcceleratorTarget) -> int:
    """Return hardware warp / wave32 lane width for ``target``."""
    if (warp := target.warp_size) is not None:
        return warp
    if target.architecture is None and (target.is_nvidia_cuda or target.is_amd_hip):
        return WARP_SIZE
    raise ValueError(f"Unsupported accelerator target for warp size query: {target!r}")


def resolve_multiprocessor_count(target: AcceleratorTarget, count: int = 0) -> int:
    """Return ``count`` when positive, else ``target.default_multiprocessor_count`` (floor 1)."""
    if count > 0:
        return count
    return target.default_multiprocessor_count or 1


def resolve_compute_unit_count(target: AcceleratorTarget, count: int = 0) -> int:
    """Return physical compute units: SMs on NVIDIA CUDA, CUs (2 per WGP) on AMD RDNA4."""
    return resolve_multiprocessor_count(target, count) * (target.cus_per_multiprocessor or 1)


def resolve_last_level_cache_bytes(target: AcceleratorTarget, cache_bytes: int = 0) -> int:
    """Return ``cache_bytes`` when positive, else ``target.default_last_level_cache_bytes``."""
    if cache_bytes > 0:
        return cache_bytes
    return target.default_last_level_cache_bytes or 0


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
    if not (target.backend == "hip" and target.architecture == "gfx1201"):
        return 0
    return int8_accumulator_seed_for_width(reduction_width, output_tiles)


_SM_COUNT_CACHE: dict[int, int] = {}
_LLC_BYTES_CACHE: dict[int, int] = {}


def _resolve_cuda_device_index(device: torch.device | int) -> int | None:
    if detect_fake_mode() is not None or (
        isinstance(device, torch.device) and device.type != "cuda"
    ):
        return None
    if isinstance(device, torch.device):
        if device.index is not None:
            return int(device.index)
        if not torch.cuda.is_available():
            return None
        return torch.cuda.current_device()
    return int(device)


def device_multiprocessor_count(device: torch.device | int) -> int:
    """Return cached multiprocessor count (SMs on CUDA, WGPs on RDNA4) or ``0``."""
    device_index = _resolve_cuda_device_index(device)
    if device_index is None:
        return 0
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


def device_last_level_cache_bytes(device: torch.device | int) -> int:
    """Return cached CUDA L2 cache size in bytes, or ``0`` on HIP/CPU/meta/fake devices.

    HIP's ``L2_cache_size`` reports the per-SE L2 rather than RDNA4's Infinity Cache, so HIP
    returns ``0`` and callers resolve via :func:`resolve_last_level_cache_bytes`.
    """
    if getattr(torch.version, "hip", None) is not None:
        return 0
    device_index = _resolve_cuda_device_index(device)
    if device_index is None:
        return 0
    cached = _LLC_BYTES_CACHE.get(device_index)
    if cached is not None:
        return cached
    if not torch.cuda.is_available():
        return 0
    size = getattr(torch.cuda.get_device_properties(device_index), "L2_cache_size", None)
    if type(size) is not int or size <= 0:
        return 0
    if not torch.compiler.is_compiling():
        _LLC_BYTES_CACHE[device_index] = size
    return size
