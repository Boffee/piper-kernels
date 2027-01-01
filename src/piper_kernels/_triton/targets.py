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

_BLACKWELL_ARCHITECTURES = frozenset({"sm120", "sm121"})
# Architectures with native hardware scalar/vector FP8 E4M3FN conversion instructions
# (cvt.rn.f16x2.e4m3x2 on Ada/Blackwell; Ampere lacks FP8 and RDNA4 has WMMA-only FP8
# whose Triton scalar emulation is slower than direct bit-decode).
_NATIVE_FP8_CVT_ARCHITECTURES = frozenset({"sm89", "sm120", "sm121"})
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
# Physical shared memory / LDS capacity per multiprocessor (SM on CUDA, WGP on RDNA4).
_MAX_SHARED_MEM_BYTES_PER_MP: Mapping[str, int] = MappingProxyType(
    {
        "sm80": 167_936,
        "sm86": 102_400,
        "sm89": 102_400,
        "sm120": 102_400,
        "sm121": 102_400,
        "gfx1200": 131_072,
        "gfx1201": 131_072,
    }
)
_MIN_SHARED_MEM_BYTES_PER_MP_BY_BACKEND: Mapping[str, int] = MappingProxyType(
    {
        "cuda": min(_MAX_SHARED_MEM_BYTES_PER_MP[arch] for arch in SUPPORTED_NVIDIA_ARCHITECTURES),
        "hip": min(_MAX_SHARED_MEM_BYTES_PER_MP[arch] for arch in SUPPORTED_AMD_ARCHITECTURES),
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
# Physical resident CTA / workgroup slots per compute unit (SM on CUDA, CU = half-WGP on RDNA4).
_MAX_BLOCKS_PER_CU: Mapping[str, int] = MappingProxyType(
    {
        "sm80": 32,
        "sm86": 16,
        "sm89": 24,
        "sm120": 24,
        "sm121": 24,
        "gfx1200": 16,
        "gfx1201": 16,
    }
)
_MIN_BLOCKS_PER_CU_BY_BACKEND: Mapping[str, int] = MappingProxyType(
    {
        "cuda": min(_MAX_BLOCKS_PER_CU[arch] for arch in SUPPORTED_NVIDIA_ARCHITECTURES),
        "hip": min(_MAX_BLOCKS_PER_CU[arch] for arch in SUPPORTED_AMD_ARCHITECTURES),
    }
)
WARP_SIZE = 32

# Hardware grid-dimension ceilings (CUDA caps gridDim.x at 2^31-1 and gridDim.y at 65,535;
# HIP caps total work-items along X at 2^32-1 and gridDim.y at 65,535).
MAX_GRID_DIM_Y = 65_535
CUDA_MAX_GRID_X = 0x7FFF_FFFF
HIP_MAX_WORKITEMS_X = 0xFFFF_FFFF

# NVIDIA SM80-SM121 per-SM register file & CTA SMEM reservation facts.
NVIDIA_SM_REGFILE_WORDS = 65_536
NVIDIA_MAX_REGS_PER_THREAD = 255
NVIDIA_WARP_REG_ALLOC_GRANULARITY = 256
NVIDIA_SMEM_ALLOC_GRANULARITY = 128
NVIDIA_CTA_RESERVED_SMEM_BYTES = 1024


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
    def supports_native_fp8_cvt(self) -> bool:
        """Return whether this target has native hardware scalar/vector FP8 E4M3FN conversion."""
        return self.backend == "cuda" and self.architecture in _NATIVE_FP8_CVT_ARCHITECTURES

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
    def max_blocks_per_cu(self) -> int | None:
        """Return physical CTA / workgroup capacity per compute unit (SM on CUDA, CU on RDNA4)."""
        if not self.is_known_architecture or self.architecture is None:
            return None
        return _MAX_BLOCKS_PER_CU[self.architecture]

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


def resolve_shared_mem_bytes_per_mp(target: AcceleratorTarget) -> int:
    """Return physical shared memory / LDS capacity per multiprocessor (SM/WGP) in bytes."""
    if target.is_known_architecture and target.architecture is not None:
        return _MAX_SHARED_MEM_BYTES_PER_MP[target.architecture]
    if (
        target.architecture is None
        and (fallback := _MIN_SHARED_MEM_BYTES_PER_MP_BY_BACKEND.get(target.backend)) is not None
    ):
        return fallback
    raise ValueError(f"Unsupported accelerator target for shared memory query: {target!r}")


def _cus_per_multiprocessor(target: AcceleratorTarget) -> int:
    if (cus := target.cus_per_multiprocessor) is not None:
        return cus
    return 2 if target.is_amd_hip else 1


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


def resolve_max_warps_per_mp(target: AcceleratorTarget) -> int:
    """Return physical warp / wave32 capacity per multiprocessor (SM on CUDA, WGP on RDNA4)."""
    return resolve_max_warps_per_cu(target) * _cus_per_multiprocessor(target)


def resolve_max_blocks_per_cu(target: AcceleratorTarget) -> int:
    """Return physical CTA / workgroup capacity per compute unit for ``target``."""
    if (blocks := target.max_blocks_per_cu) is not None:
        return blocks
    if (
        target.architecture is None
        and (fallback := _MIN_BLOCKS_PER_CU_BY_BACKEND.get(target.backend)) is not None
    ):
        return fallback
    raise ValueError(f"Unsupported accelerator target for block capacity query: {target!r}")


def hip_max_grid_x(num_warps: int) -> int:
    """Return the safe HIP ``gridDim.x`` block cap for ``num_warps`` wave32s/CTA."""
    if num_warps <= 0:
        raise ValueError(f"num_warps must be positive, got {num_warps}")
    return HIP_MAX_WORKITEMS_X // (num_warps * WARP_SIZE)


def nvidia_single_cta_maxnreg(
    num_warps: int,
    *,
    cap: int = NVIDIA_MAX_REGS_PER_THREAD,
) -> int:
    """Return the single-CTA register-per-thread cap fitting one NVIDIA SM register file.

    Accounts for SM80-SM121's 4 warp-scheduler sub-partitions and 256-register-per-warp
    allocation granularity so both power-of-2 and non-power-of-2 warp counts fit cleanly.
    """
    if num_warps <= 0:
        raise ValueError(f"num_warps must be positive, got {num_warps}")
    warps_per_sub = (num_warps + 3) // 4
    sub_regs = NVIDIA_SM_REGFILE_WORDS // 4
    regs_per_warp = (
        (sub_regs // warps_per_sub) // NVIDIA_WARP_REG_ALLOC_GRANULARITY
    ) * NVIDIA_WARP_REG_ALLOC_GRANULARITY
    return min(cap, regs_per_warp // WARP_SIZE)


def nvidia_max_active_ctas_per_sm(
    target: AcceleratorTarget,
    *,
    n_regs: int,
    shared_bytes: int,
    num_warps: int,
    regs_per_sm: int | None = None,
    max_threads_per_sm: int | None = None,
    smem_per_sm: int | None = None,
    max_blocks_per_sm: int | None = None,
) -> int:
    """Compute exact SM80-SM121 resident CTAs/SM from compiled register & SMEM footprint."""
    if not target.is_nvidia_cuda:
        raise ValueError(
            f"nvidia_max_active_ctas_per_sm requires an NVIDIA CUDA target, got {target!r}"
        )
    resolved_regs = NVIDIA_SM_REGFILE_WORDS if regs_per_sm is None else regs_per_sm
    resolved_max_threads = (
        resolve_max_warps_per_cu(target) * WARP_SIZE
        if max_threads_per_sm is None
        else max_threads_per_sm
    )
    resolved_smem = resolve_shared_mem_bytes_per_mp(target) if smem_per_sm is None else smem_per_sm
    resolved_max_blocks = (
        resolve_max_blocks_per_cu(target) if max_blocks_per_sm is None else max_blocks_per_sm
    )
    if num_warps <= 0:
        raise ValueError(f"num_warps must be positive, got {num_warps}")
    if n_regs < 0 or shared_bytes < 0:
        raise ValueError(
            f"n_regs and shared_bytes must be non-negative, got {(n_regs, shared_bytes)!r}"
        )
    if (
        resolved_regs <= 0
        or resolved_max_threads <= 0
        or resolved_smem <= 0
        or resolved_max_blocks <= 0
    ):
        raise ValueError(
            "SM occupancy limits must be positive, got "
            f"{(resolved_regs, resolved_max_threads, resolved_smem, resolved_max_blocks)!r}"
        )
    warps_cap = max(1, resolved_max_threads // (num_warps * WARP_SIZE))
    if n_regs > 0:
        # SM80-SM121 allocate registers across 4 warp schedulers in 256-reg/warp (8/thread) units.
        granularity = NVIDIA_WARP_REG_ALLOC_GRANULARITY
        regs_per_warp = -(-(n_regs * WARP_SIZE) // granularity) * granularity
        sub_warps = (resolved_regs // 4) // regs_per_warp
        reg_cap = (4 * sub_warps) // num_warps
    else:
        reg_cap = warps_cap
    # SM80-SM121 allocate per-CTA SMEM in 128 B units plus 1 KiB driver reservation (cuOccupancy).
    if shared_bytes > 0:
        aligned_smem = (
            (shared_bytes + NVIDIA_SMEM_ALLOC_GRANULARITY - 1)
            // NVIDIA_SMEM_ALLOC_GRANULARITY
            * NVIDIA_SMEM_ALLOC_GRANULARITY
        )
        smem_cap = resolved_smem // (aligned_smem + NVIDIA_CTA_RESERVED_SMEM_BYTES)
    else:
        smem_cap = warps_cap
    return max(1, min(resolved_max_blocks, warps_cap, reg_cap, smem_cap))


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
    return resolve_multiprocessor_count(target, count) * _cus_per_multiprocessor(target)


def resolve_last_level_cache_bytes(target: AcceleratorTarget, cache_bytes: int = 0) -> int:
    """Return ``cache_bytes`` when positive, else ``target.default_last_level_cache_bytes``."""
    if cache_bytes > 0:
        return cache_bytes
    return target.default_last_level_cache_bytes or 0


_SM_COUNT_CACHE: dict[int, int] = {}
_LLC_BYTES_CACHE: dict[int, int] = {}


def _resolve_cuda_device_index(device: torch.device | int) -> int | None:
    if (not torch.compiler.is_dynamo_compiling() and detect_fake_mode() is not None) or (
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
    is_compiling = torch.compiler.is_compiling()
    if not is_compiling:
        cached = _SM_COUNT_CACHE.get(device_index)
        if cached is not None:
            return cached
    if not torch.cuda.is_available():
        return 0
    count = getattr(torch.cuda.get_device_properties(device_index), "multi_processor_count", None)
    if type(count) is not int or count <= 0:
        return 0
    if not is_compiling:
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
    is_compiling = torch.compiler.is_compiling()
    if not is_compiling:
        cached = _LLC_BYTES_CACHE.get(device_index)
        if cached is not None:
            return cached
    if not torch.cuda.is_available():
        return 0
    size = getattr(torch.cuda.get_device_properties(device_index), "L2_cache_size", None)
    if type(size) is not int or size <= 0:
        return 0
    if not is_compiling:
        _LLC_BYTES_CACHE[device_index] = size
    return size
