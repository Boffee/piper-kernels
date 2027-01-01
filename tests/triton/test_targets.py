"""Tests for explicit accelerator targets, capabilities, and seed helpers."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.source import ConstantSource
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels._triton import targets as targets_mod
from piper_kernels._triton._amd.accumulator_seed import (
    GFX1201_INT8_ACCUMULATOR_SEED,
    GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION,
    GFX1201_MIN_FULL_GRID_TILES,
    gfx1201_int8_accumulator_seed,
)
from piper_kernels._triton.grid import (
    dodge_rdna4_wave_cliff,
    select_row_tile_config,
    warp32_launch_config,
)
from piper_kernels._triton.targets import (
    CUDA_MAX_GRID_X,
    HIP_MAX_WORKITEMS_X,
    INT8_MAX_REDUCTION_WIDTH,
    MAX_GRID_DIM_Y,
    NVIDIA_CTA_RESERVED_SMEM_BYTES,
    NVIDIA_MAX_REGS_PER_THREAD,
    NVIDIA_SM_REGFILE_WORDS,
    NVIDIA_WARP_REG_ALLOC_GRANULARITY,
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    WARP_SIZE,
    AcceleratorTarget,
    device_last_level_cache_bytes,
    device_multiprocessor_count,
    hip_max_grid_x,
    nvidia_max_active_ctas_per_sm,
    nvidia_single_cta_maxnreg,
    resolve_compute_unit_count,
    resolve_last_level_cache_bytes,
    resolve_max_blocks_per_cu,
    resolve_max_shared_mem_bytes,
    resolve_max_warps_per_cu,
    resolve_max_warps_per_mp,
    resolve_multiprocessor_count,
    resolve_shared_mem_bytes_per_mp,
    resolve_warp_size,
)


def test_cpu_supports_no_accelerator_features() -> None:
    device = torch.device("cpu")
    target = AcceleratorTarget.from_device(device)

    assert target == AcceleratorTarget(backend="cpu")
    assert not target.is_nvidia_cuda
    assert not target.is_amd_hip
    assert not target.is_known_architecture
    assert not target.is_supported
    assert not target.supports_tma
    assert not target.supports_pdl
    assert not target.supports_native_fp8_cvt
    assert target.max_shared_mem_bytes is None
    assert target.resolve_tuning({"cpu": 1}) is None


@pytest.mark.parametrize(
    ("capability", "supported", "tma_pdl", "smem_bytes"),
    [
        ((7, 5), False, False, None),
        ((8, 0), True, False, 163_840),
        ((8, 6), True, False, 98_304),
        ((8, 7), False, False, None),
        ((8, 9), True, False, 98_304),
        ((9, 0), False, False, None),
        ((10, 0), False, False, None),
        ((11, 0), False, False, None),
        ((12, 0), True, True, 98_304),
        ((12, 1), True, True, 98_304),
        ((12, 2), False, False, None),
    ],
)
def test_nvidia_explicit_accelerator_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    supported: bool,
    tma_pdl: bool,
    smem_bytes: int | None,
) -> None:
    device = torch.device("cuda")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: capability)

    target = AcceleratorTarget.from_device(device)
    arch = f"sm{capability[0]}{capability[1]}"

    assert target == AcceleratorTarget(backend="cuda", architecture=arch)
    assert target.is_nvidia_cuda
    assert not target.is_amd_hip
    assert target.is_known_architecture is supported
    assert target.is_supported is supported
    assert target.supports_tma is tma_pdl
    assert target.supports_pdl is tma_pdl
    assert target.supports_native_fp8_cvt is (arch in ("sm89", "sm120", "sm121"))
    assert target.max_shared_mem_bytes == smem_bytes
    table = {name: name for name in SUPPORTED_NVIDIA_ARCHITECTURES}
    assert target.resolve_tuning(table) == (arch if supported else None)


@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_amd_platform_and_tuning_resolution(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    expected_supported = platform in ("linux", "win32")
    amd_table = {name: name for name in SUPPORTED_AMD_ARCHITECTURES}
    nv_table = {name: name for name in SUPPORTED_NVIDIA_ARCHITECTURES}

    for unsupported_hip in ("gfx90a", "gfx942", "gfx1100", "gfx1151", "gfx1250"):
        target = AcceleratorTarget(backend="hip", architecture=unsupported_hip)
        assert not target.is_known_architecture
        assert not target.is_supported
        assert target.max_shared_mem_bytes is None
        assert target.resolve_tuning(amd_table) is None

    for supported_hip in SUPPORTED_AMD_ARCHITECTURES:
        target = AcceleratorTarget(backend="hip", architecture=supported_hip)
        assert target.is_known_architecture
        assert target.is_supported is expected_supported
        assert not target.supports_tma
        assert not target.supports_pdl
        assert not target.supports_native_fp8_cvt
        assert target.max_shared_mem_bytes == 65_536
        assert target.resolve_tuning(amd_table) == (supported_hip if expected_supported else None)
        assert target.resolve_tuning(nv_table) is None

    # Cross-vendor spoofed architectures must never resolve or report known.
    assert not AcceleratorTarget(backend="hip", architecture="sm120").is_known_architecture
    assert AcceleratorTarget(backend="hip", architecture="sm120").resolve_tuning(nv_table) is None
    assert not AcceleratorTarget(backend="cuda", architecture="gfx1201").is_known_architecture
    assert (
        AcceleratorTarget(backend="cuda", architecture="gfx1201").resolve_tuning(amd_table) is None
    )


def test_explicit_target_normalization_and_retired_family_helpers() -> None:
    target = AcceleratorTarget(backend="CUDA", architecture=" SM121:xnack- ")

    assert target == AcceleratorTarget(backend="cuda", architecture="sm121")
    assert target.supports_tma
    assert target.supports_pdl
    assert not AcceleratorTarget(backend="hip").supports_tma
    assert not AcceleratorTarget(backend="hip").supports_pdl
    for arch, supported, tma_pdl in (
        ("sm70", False, False),
        ("sm75", False, False),
        ("sm80", True, False),
        ("sm86", True, False),
        ("sm87", False, False),
        ("sm89", True, False),
        ("sm90", False, False),
        ("sm100", False, False),
        ("sm120", True, True),
        ("sm121", True, True),
        ("sm122", False, False),
    ):
        cuda_target = AcceleratorTarget(backend="cuda", architecture=arch)
        assert cuda_target.is_known_architecture is supported
        assert cuda_target.is_supported is supported
        assert cuda_target.supports_tma is tma_pdl
        assert cuda_target.supports_pdl is tma_pdl

    # Retired arch-family helpers and legacy aliases must stay deleted.
    for retired_attr in (
        "cuda_capability",
        "cuda_capability_at_least",
        "is_architecture",
        "is_cuda_capability",
        "is_hip_architecture",
        "is_sm12x",
        "supports_uint8_int8_mma",
    ):
        assert not hasattr(AcceleratorTarget, retired_attr)
    assert not hasattr(targets_mod, "GFX120X_ARCHITECTURES")


def test_compiler_target_normalizes_architecture_identity() -> None:
    target = AcceleratorTarget.from_compiler_target(SimpleNamespace(backend="cuda", arch=121))

    assert target == AcceleratorTarget(backend="cuda", architecture="sm121")
    for architecture in ("gfx1200", "gfx1201"):
        target = AcceleratorTarget.from_compiler_target(
            SimpleNamespace(backend="hip", arch=architecture)
        )
        assert target == AcceleratorTarget(backend="hip", architecture=architecture)
        assert target.is_amd_hip
        assert target.is_known_architecture


def test_rocm_preserves_normalized_architecture_without_nvidia_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DeviceProperties:
        gcnArchName = "gfx1201:sramecc+:xnack-"  # noqa: N815

    device = torch.device("cuda")
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: DeviceProperties())

    def unexpected_capability_query(_device: torch.device) -> tuple[int, int]:
        raise AssertionError("ROCm must be rejected before interpreting its capability")

    monkeypatch.setattr(torch.cuda, "get_device_capability", unexpected_capability_query)

    target = AcceleratorTarget.from_device(device)
    assert target == AcceleratorTarget(backend="hip", architecture="gfx1201")
    assert target.is_amd_hip
    assert target.is_known_architecture
    assert not target.is_nvidia_cuda
    assert not target.supports_tma
    assert not target.supports_pdl


def test_gfx1201_int8_accumulator_seed_thresholds() -> None:
    gfx1201 = AcceleratorTarget(backend="hip", architecture="gfx1201")
    gfx1200 = AcceleratorTarget(backend="hip", architecture="gfx1200")
    sm120 = AcceleratorTarget(backend="cuda", architecture="sm120")
    max_safe_k = (2**31 - 1 - GFX1201_INT8_ACCUMULATOR_SEED) // (128 * 128)

    assert (
        gfx1201_int8_accumulator_seed(
            gfx1201, GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION, GFX1201_MIN_FULL_GRID_TILES
        )
        == GFX1201_INT8_ACCUMULATOR_SEED
    )
    assert (
        gfx1201_int8_accumulator_seed(gfx1201, max_safe_k, GFX1201_MIN_FULL_GRID_TILES)
        == GFX1201_INT8_ACCUMULATOR_SEED
    )
    assert gfx1201_int8_accumulator_seed(gfx1201, max_safe_k + 1, GFX1201_MIN_FULL_GRID_TILES) == 0
    assert (
        gfx1201_int8_accumulator_seed(
            gfx1201, GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION - 1, GFX1201_MIN_FULL_GRID_TILES
        )
        == 0
    )
    assert (
        gfx1201_int8_accumulator_seed(
            gfx1201, GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION, GFX1201_MIN_FULL_GRID_TILES - 1
        )
        == 0
    )
    assert (
        gfx1201_int8_accumulator_seed(
            gfx1200, GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION, GFX1201_MIN_FULL_GRID_TILES
        )
        == 0
    )
    assert (
        gfx1201_int8_accumulator_seed(
            sm120, GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION, GFX1201_MIN_FULL_GRID_TILES
        )
        == 0
    )


def test_device_multiprocessor_count_cpu_and_meta_avoid_cuda_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_probe(*_args: object, **_kwargs: object) -> object:
        raise AssertionError(
            "CPU/meta/FakeTensor device_multiprocessor_count must not probe torch.cuda"
        )

    with FakeTensorMode():
        monkeypatch.setattr(torch.cuda, "is_available", unexpected_probe)
        monkeypatch.setattr(torch.cuda, "current_device", unexpected_probe)
        monkeypatch.setattr(torch.cuda, "get_device_properties", unexpected_probe)

        assert device_multiprocessor_count(torch.device("cuda:1")) == 0
        assert device_multiprocessor_count(torch.device("cuda")) == 0
    assert device_multiprocessor_count(torch.device("cpu")) == 0
    assert device_multiprocessor_count(torch.device("meta")) == 0


def test_device_multiprocessor_count_caches_eager_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    synthetic_index = 127

    def fake_props(device_index: int) -> SimpleNamespace:
        calls.append(device_index)
        return SimpleNamespace(multi_processor_count=128)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_props)

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert device_multiprocessor_count(torch.device("cuda", synthetic_index)) == 128
    assert device_multiprocessor_count(torch.device("cuda", synthetic_index)) == 128
    assert calls == [synthetic_index, synthetic_index]

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    assert device_multiprocessor_count(torch.device("cuda", synthetic_index)) == 128
    assert device_multiprocessor_count(synthetic_index) == 128
    assert calls == [synthetic_index, synthetic_index, synthetic_index]


def test_default_multiprocessor_count_warp_size_and_resolver() -> None:
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    cpu = AcceleratorTarget("cpu")
    assert sm120.default_multiprocessor_count == 170
    assert gfx1201.default_multiprocessor_count == 32
    assert sm120.cus_per_multiprocessor == 1
    assert gfx1201.cus_per_multiprocessor == 2
    assert cpu.cus_per_multiprocessor is None
    assert cpu.default_multiprocessor_count is None
    assert sm120.warp_size == 32
    assert gfx1201.warp_size == 32
    assert cpu.warp_size is None
    assert resolve_multiprocessor_count(sm120, 64) == 64
    assert resolve_multiprocessor_count(sm120, 0) == 170
    assert resolve_multiprocessor_count(gfx1201) == 32
    assert resolve_multiprocessor_count(cpu) == 1
    assert resolve_compute_unit_count(sm120, 64) == 64
    assert resolve_compute_unit_count(sm120, 0) == 170
    assert resolve_compute_unit_count(gfx1201, 16) == 32
    assert resolve_compute_unit_count(gfx1201) == 64
    assert resolve_compute_unit_count(cpu) == 1
    assert WARP_SIZE == 32
    assert INT8_MAX_REDUCTION_WIDTH == (2**31 - 1) // (128 * 128)
    assert resolve_warp_size(sm120) == 32
    assert resolve_warp_size(gfx1201) == 32
    assert resolve_warp_size(AcceleratorTarget("cuda")) == 32
    assert resolve_warp_size(AcceleratorTarget("hip")) == 32
    assert AcceleratorTarget("cuda", "sm80").max_warps_per_cu == 64
    assert sm120.max_warps_per_cu == 48
    assert gfx1201.max_warps_per_cu == 32
    assert cpu.max_warps_per_cu is None
    assert resolve_max_warps_per_cu(AcceleratorTarget("cuda", "sm80")) == 64
    assert resolve_max_warps_per_cu(sm120) == 48
    assert resolve_max_warps_per_cu(AcceleratorTarget("cuda")) == 48
    assert resolve_max_warps_per_cu(gfx1201) == 32
    assert resolve_max_warps_per_cu(AcceleratorTarget("hip")) == 32
    for unsupported in (
        cpu,
        AcceleratorTarget("cuda", "sm75"),
        AcceleratorTarget("cuda", "sm90"),
        AcceleratorTarget("hip", "gfx942"),
    ):
        with pytest.raises(ValueError, match="Unsupported accelerator target"):
            resolve_warp_size(unsupported)
        with pytest.raises(ValueError, match="Unsupported accelerator target"):
            resolve_max_shared_mem_bytes(unsupported)
        with pytest.raises(ValueError, match="Unsupported accelerator target"):
            resolve_max_warps_per_cu(unsupported)
    assert resolve_max_shared_mem_bytes(AcceleratorTarget("cuda", "sm80")) == 163_840
    assert resolve_max_shared_mem_bytes(sm120) == 98_304
    assert resolve_max_shared_mem_bytes(AcceleratorTarget("cuda")) == 98_304
    assert resolve_max_shared_mem_bytes(gfx1201) == 65_536
    assert resolve_max_shared_mem_bytes(AcceleratorTarget("hip")) == 65_536


def test_hardware_occupancy_grid_and_regfile_resolvers() -> None:
    sm80 = AcceleratorTarget("cuda", "sm80")
    sm86 = AcceleratorTarget("cuda", "sm86")
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    cpu = AcceleratorTarget("cpu")

    assert resolve_max_warps_per_mp(sm80) == 64
    assert resolve_max_warps_per_mp(sm120) == 48
    assert resolve_max_warps_per_mp(AcceleratorTarget("cuda")) == 48
    assert resolve_max_warps_per_mp(gfx1200) == 64
    assert resolve_max_warps_per_mp(gfx1201) == 64
    assert resolve_max_warps_per_mp(AcceleratorTarget("hip")) == 64
    assert (sm80.max_blocks_per_cu, sm86.max_blocks_per_cu, sm120.max_blocks_per_cu) == (32, 16, 24)
    assert (gfx1200.max_blocks_per_cu, gfx1201.max_blocks_per_cu, cpu.max_blocks_per_cu) == (
        16,
        16,
        None,
    )
    assert resolve_max_blocks_per_cu(sm80) == 32
    assert resolve_max_blocks_per_cu(sm86) == 16
    assert resolve_max_blocks_per_cu(sm120) == 24
    assert resolve_max_blocks_per_cu(AcceleratorTarget("cuda")) == 16
    assert resolve_max_blocks_per_cu(gfx1200) == 16
    assert resolve_max_blocks_per_cu(gfx1201) == 16
    assert resolve_max_blocks_per_cu(AcceleratorTarget("hip")) == 16
    assert resolve_shared_mem_bytes_per_mp(sm80) == 167_936
    assert resolve_shared_mem_bytes_per_mp(sm120) == 102_400
    assert resolve_shared_mem_bytes_per_mp(AcceleratorTarget("cuda")) == 102_400
    assert resolve_shared_mem_bytes_per_mp(gfx1200) == 131_072
    assert resolve_shared_mem_bytes_per_mp(gfx1201) == 131_072
    assert resolve_shared_mem_bytes_per_mp(AcceleratorTarget("hip")) == 131_072
    assert resolve_compute_unit_count(AcceleratorTarget("hip"), 16) == 32
    assert (MAX_GRID_DIM_Y, CUDA_MAX_GRID_X, HIP_MAX_WORKITEMS_X) == (
        65_535,
        0x7FFF_FFFF,
        0xFFFF_FFFF,
    )
    assert hip_max_grid_x(1) == HIP_MAX_WORKITEMS_X // WARP_SIZE
    assert hip_max_grid_x(4) == HIP_MAX_WORKITEMS_X // (4 * WARP_SIZE)
    assert (
        NVIDIA_SM_REGFILE_WORDS,
        NVIDIA_MAX_REGS_PER_THREAD,
        NVIDIA_WARP_REG_ALLOC_GRANULARITY,
        NVIDIA_CTA_RESERVED_SMEM_BYTES,
    ) == (65_536, 255, 256, 1024)
    assert nvidia_single_cta_maxnreg(4) == 255
    assert nvidia_single_cta_maxnreg(12) == 168
    assert nvidia_single_cta_maxnreg(16) == 128
    assert nvidia_single_cta_maxnreg(4, cap=128) == 128
    for bad_warps in (0, -1):
        with pytest.raises(ValueError, match="num_warps must be positive"):
            hip_max_grid_x(bad_warps)
        with pytest.raises(ValueError, match="num_warps must be positive"):
            nvidia_single_cta_maxnreg(bad_warps)
    for unsupported in (
        cpu,
        AcceleratorTarget("cuda", "sm75"),
        AcceleratorTarget("cuda", "sm90"),
        AcceleratorTarget("hip", "gfx942"),
    ):
        with pytest.raises(ValueError, match="Unsupported accelerator target"):
            resolve_max_warps_per_mp(unsupported)
        with pytest.raises(ValueError, match="Unsupported accelerator target"):
            resolve_max_blocks_per_cu(unsupported)
        with pytest.raises(ValueError, match="Unsupported accelerator target"):
            resolve_shared_mem_bytes_per_mp(unsupported)


def test_last_level_cache_bytes_defaults_and_device_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm121 = AcceleratorTarget("cuda", "sm121")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    cpu = AcceleratorTarget("cpu")

    assert sm120.default_last_level_cache_bytes == 96 * 1024 * 1024
    assert sm121.default_last_level_cache_bytes == 24 * 1024 * 1024
    assert gfx1200.default_last_level_cache_bytes == 32 * 1024 * 1024
    assert gfx1201.default_last_level_cache_bytes == 64 * 1024 * 1024
    assert cpu.default_last_level_cache_bytes is None

    assert resolve_last_level_cache_bytes(sm120, 64 * 1024 * 1024) == 64 * 1024 * 1024
    assert resolve_last_level_cache_bytes(sm120, 0) == 96 * 1024 * 1024
    assert resolve_last_level_cache_bytes(gfx1201) == 64 * 1024 * 1024
    assert resolve_last_level_cache_bytes(cpu) == 0

    with FakeTensorMode():
        assert device_last_level_cache_bytes(torch.device("cuda")) == 0
    assert device_last_level_cache_bytes(torch.device("cpu")) == 0
    assert device_last_level_cache_bytes(torch.device("meta")) == 0

    calls: list[int] = []
    synthetic_index = 126

    def fake_props(device_index: int) -> SimpleNamespace:
        calls.append(device_index)
        return SimpleNamespace(L2_cache_size=64 * 1024 * 1024)

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_props)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    assert device_last_level_cache_bytes(torch.device("cuda", synthetic_index)) == 64 * 1024 * 1024
    assert device_last_level_cache_bytes(synthetic_index) == 64 * 1024 * 1024
    assert calls == [synthetic_index]

    # HIP returns 0 so callers fall back to RDNA4's Infinity Cache size, not per-SE L2.
    monkeypatch.setattr(torch.version, "hip", "7.0")
    assert device_last_level_cache_bytes(torch.device("cuda", synthetic_index)) == 0


def test_rdna4_wave_grid_scales_period_by_target_and_live_wgps() -> None:
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    sm120 = AcceleratorTarget("cuda", "sm120")

    # Non-HIP targets pass grid_x through unchanged; non-positive grid_x is preserved.
    assert dodge_rdna4_wave_cliff(2048, 1, target=sm120) == 2048
    assert dodge_rdna4_wave_cliff(2048, 1, target=AcceleratorTarget("hip", "gfx942")) == 2048
    assert dodge_rdna4_wave_cliff(2048, 1, target=AcceleratorTarget("hip")) == 2048
    assert dodge_rdna4_wave_cliff(0, 4, target=gfx1201) == 0
    assert dodge_rdna4_wave_cliff(0, 16, target=gfx1200) == 0

    # gfx1201 (32 WGPs * 64 waves/WGP = 2048): dodges [2048-lead..2048] to 2048+32.
    assert dodge_rdna4_wave_cliff(1024, 1, target=gfx1201) == 1024
    assert dodge_rdna4_wave_cliff(2032, 1, target=gfx1201) == 2032
    assert dodge_rdna4_wave_cliff(2033, 1, target=gfx1201) == 2080
    assert dodge_rdna4_wave_cliff(2048, 1, target=gfx1201) == 2080
    assert dodge_rdna4_wave_cliff(508, 4, target=gfx1201) == 508
    assert dodge_rdna4_wave_cliff(509, 4, target=gfx1201) == 520
    assert dodge_rdna4_wave_cliff(512, 4, target=gfx1201) == 520
    # 4-SE round-robin window at nw=8 (253..256 -> 260) and nw=16 (125..128 -> 130).
    assert dodge_rdna4_wave_cliff(252, 8, target=gfx1201) == 252
    assert dodge_rdna4_wave_cliff(253, 8, target=gfx1201) == 260
    assert dodge_rdna4_wave_cliff(124, 16, target=gfx1201) == 124
    assert dodge_rdna4_wave_cliff(125, 16, target=gfx1201) == 130
    assert dodge_rdna4_wave_cliff(128, 16, target=gfx1201) == 130
    # 2-D grid_other accounts for total waves across grid_x * grid_other.
    assert dodge_rdna4_wave_cliff(254, 4, grid_other=2, target=gfx1201) == 254
    assert dodge_rdna4_wave_cliff(255, 4, grid_other=2, target=gfx1201) == 260
    assert dodge_rdna4_wave_cliff(256, 4, grid_other=2, target=gfx1201) == 260

    # gfx1200 (16 WGPs * 64 waves/WGP = 1024): dodges both 1024 and 2048 waves.
    assert dodge_rdna4_wave_cliff(1008, 1, target=gfx1200) == 1008
    assert dodge_rdna4_wave_cliff(1009, 1, target=gfx1200) == 1040
    assert dodge_rdna4_wave_cliff(1024, 1, target=gfx1200) == 1040
    assert dodge_rdna4_wave_cliff(2048, 1, target=gfx1200) == 2064
    assert dodge_rdna4_wave_cliff(256, 4, target=gfx1200) == 260

    # Explicit live WGP count overrides arch defaults (e.g., 28-WGP SKU -> 1792-wave period).
    assert dodge_rdna4_wave_cliff(1792, 1, target=gfx1201, num_wgps=28) == 1792 + 28
    assert dodge_rdna4_wave_cliff(2048, 1, target=gfx1201, num_wgps=28) == 2048

    # Padding is idempotent and skips futile padding when waves_per_cta >= period - lead.
    padded = dodge_rdna4_wave_cliff(256, 4, target=gfx1200)
    assert dodge_rdna4_wave_cliff(padded, 4, target=gfx1200) == padded
    assert dodge_rdna4_wave_cliff(8, 1024, target=gfx1200) == 8

    assert select_row_tile_config(16) == (256, 1)
    assert select_row_tile_config(256) == (256, 1)
    assert select_row_tile_config(257) == (512, 2)
    assert select_row_tile_config(512) == (512, 2)
    assert select_row_tile_config(513) == (1024, 4)
    assert select_row_tile_config(4096) == (1024, 4)

    # warp32_launch_config dodges RDNA4 wave cliffs both with and without warp32 rotation.
    assert warp32_launch_config(gfx1200, 256, 1024, 256, default_num_warps=4) == (True, 4, 260)
    assert warp32_launch_config(gfx1201, 256, 1024, 256, default_num_warps=4) == (True, 4, 256)
    assert warp32_launch_config(gfx1201, 512, 1024, 256, default_num_warps=4) == (True, 4, 520)
    assert warp32_launch_config(gfx1201, 448, 1024, 256, default_num_warps=4, num_wgps=28) == (
        True,
        4,
        455,
    )
    assert warp32_launch_config(gfx1201, 128, 8192, 256, default_num_warps=16) == (False, 16, 130)
    assert warp32_launch_config(sm120, 512, 1024, 256, default_num_warps=4) == (True, 4, 512)


def test_nvidia_max_active_ctas_per_sm() -> None:
    sm86 = AcceleratorTarget("cuda", "sm86")
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm80 = AcceleratorTarget("cuda", "sm80")

    # Hardware max_blocks_per_sm caps tiny 1-warp kernels (48 warps/SM > 16 or 24 blocks/SM).
    assert nvidia_max_active_ctas_per_sm(sm86, n_regs=16, shared_bytes=0, num_warps=1) == 16
    assert nvidia_max_active_ctas_per_sm(sm120, n_regs=16, shared_bytes=0, num_warps=1) == 24
    assert nvidia_max_active_ctas_per_sm(sm80, n_regs=16, shared_bytes=0, num_warps=1) == 32

    # 4-subpartition register allocation: n_regs=64 -> 2048 regs/warp -> 8 warps/sub -> 32 warps/SM.
    # For 4-warp CTAs -> 8 CTAs/SM; for n_regs=72 -> 2304 regs/warp -> 7 warps/sub -> 7 CTAs/SM.
    assert nvidia_max_active_ctas_per_sm(sm120, n_regs=64, shared_bytes=0, num_warps=4) == 8
    assert nvidia_max_active_ctas_per_sm(sm120, n_regs=72, shared_bytes=0, num_warps=4) == 7

    # 128 B SMEM granularity + 1 KiB per-CTA reservation (matches cuOccupancy):
    # 33,024 B aligns to 33,024 (+1,024 = 34,048 -> 3 CTAs/102,400 B);
    # 33,025 B aligns to 33,152 (+1,024 = 34,176 -> 2 CTAs/102,400 B);
    # 49,152 (+1,024 = 50,176 -> 2) vs 50,688 (+1,024 = 51,712 -> 1).
    assert nvidia_max_active_ctas_per_sm(sm120, n_regs=32, shared_bytes=33_024, num_warps=4) == 3
    assert nvidia_max_active_ctas_per_sm(sm120, n_regs=32, shared_bytes=33_025, num_warps=4) == 2
    assert nvidia_max_active_ctas_per_sm(sm120, n_regs=32, shared_bytes=49_152, num_warps=4) == 2
    assert nvidia_max_active_ctas_per_sm(sm120, n_regs=32, shared_bytes=50_688, num_warps=4) == 1

    # Oversized SMEM / register demand still floors at 1 active CTA; invalid inputs fail closed.
    assert nvidia_max_active_ctas_per_sm(sm120, n_regs=255, shared_bytes=98_304, num_warps=8) == 1
    assert nvidia_max_active_ctas_per_sm(sm120, n_regs=0, shared_bytes=0, num_warps=8) == 6
    with pytest.raises(ValueError, match="NVIDIA CUDA target"):
        nvidia_max_active_ctas_per_sm(
            AcceleratorTarget("hip", "gfx1201"), n_regs=32, shared_bytes=0, num_warps=4
        )
    with pytest.raises(ValueError, match="num_warps must be positive"):
        nvidia_max_active_ctas_per_sm(sm120, n_regs=32, shared_bytes=0, num_warps=0)
    with pytest.raises(ValueError, match="non-negative"):
        nvidia_max_active_ctas_per_sm(sm120, n_regs=-1, shared_bytes=0, num_warps=4)
    with pytest.raises(ValueError, match="non-negative"):
        nvidia_max_active_ctas_per_sm(sm120, n_regs=32, shared_bytes=-1, num_warps=4)
    with pytest.raises(ValueError, match="SM occupancy limits must be positive"):
        nvidia_max_active_ctas_per_sm(
            sm120, n_regs=32, shared_bytes=0, num_warps=4, max_threads_per_sm=0
        )
    with pytest.raises(ValueError, match="SM occupancy limits must be positive"):
        nvidia_max_active_ctas_per_sm(sm120, n_regs=32, shared_bytes=0, num_warps=4, regs_per_sm=0)


def test_device_property_probes_under_torch_compile() -> None:
    """Verify device MP/LLC probes trace fullgraph=True with 0 dict-guard recompiles."""
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    counter = CompileCounterWithBackend("eager")

    @torch.compile(backend=counter, fullgraph=True, dynamic=True)
    def fn_cpu(x: torch.Tensor) -> torch.Tensor:
        wgps = device_multiprocessor_count(x.device)
        llc = device_last_level_cache_bytes(x.device)
        _, _, grid_x = warp32_launch_config(
            gfx1201, x.shape[0], 1024, 256, default_num_warps=4, num_wgps=wgps
        )
        grid_1d = dodge_rdna4_wave_cliff(x.shape[0], 16, target=gfx1201, num_wgps=wgps)
        grid_2d = dodge_rdna4_wave_cliff(x.shape[0], 4, grid_other=2, target=gfx1201, num_wgps=wgps)
        return x + (wgps + llc + grid_x * 0 + (grid_1d + grid_2d) * 0)

    torch.compiler.reset()
    try:
        out1 = fn_cpu(torch.ones((16, 4)))
        out2 = fn_cpu(torch.ones((128, 4)))
        out3 = fn_cpu(torch.ones((256, 4)))
        out4 = fn_cpu(torch.ones((512, 4)))
        assert counter.frame_count == 1
        torch.testing.assert_close(out1, torch.ones((16, 4)))
        torch.testing.assert_close(out2, torch.ones((128, 4)))
        torch.testing.assert_close(out3, torch.ones((256, 4)))
        torch.testing.assert_close(out4, torch.ones((512, 4)))

        # On CPU-only hosts, verify compiling before eager cache dicts are populated installs no
        # dict-missing guards on _SM_COUNT_CACHE / _LLC_BYTES_CACHE (live GPU coverage below).
        if not torch.cuda.is_available():
            synthetic_index = 125
            targets_mod._SM_COUNT_CACHE.pop(synthetic_index, None)
            targets_mod._LLC_BYTES_CACHE.pop(synthetic_index, None)
            counter_idx = CompileCounterWithBackend("eager")

            @torch.compile(backend=counter_idx, fullgraph=True, dynamic=True)
            def fn_cuda_idx(x: torch.Tensor) -> torch.Tensor:
                wgps = device_multiprocessor_count(synthetic_index)
                llc = device_last_level_cache_bytes(synthetic_index)
                return x + (wgps + llc)

            a = fn_cuda_idx(torch.zeros((8,)))
            targets_mod._SM_COUNT_CACHE[synthetic_index] = 28
            targets_mod._LLC_BYTES_CACHE[synthetic_index] = 32 * 1024 * 1024
            b = fn_cuda_idx(torch.zeros((16,)))
            assert counter_idx.frame_count == 1
            torch.testing.assert_close(a, torch.zeros((8,)))
            torch.testing.assert_close(b, torch.zeros((16,)))
    finally:
        targets_mod._SM_COUNT_CACHE.pop(125, None)
        targets_mod._LLC_BYTES_CACHE.pop(125, None)
        torch.compiler.reset()


def test_dodge_rdna4_wave_cliff_unbacked_symint_and_zero() -> None:
    """Verify data-dependent unbacked SymInts and ShapeEnv SymInt(0) trace with 0 guards."""
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    counter = CompileCounterWithBackend("eager")

    @torch.compile(backend=counter, fullgraph=True, dynamic=True)
    def fn_unbacked(mask: torch.Tensor) -> torch.Tensor:
        n = mask.nonzero().shape[0]
        g = dodge_rdna4_wave_cliff(n, 4, target=gfx1201, num_wgps=32)
        return mask.new_full((1,), g, dtype=torch.int64)

    torch.compiler.reset()
    try:
        for count, expected_grid in ((0, 0), (5, 5), (512, 520)):
            mask = torch.zeros((600,), dtype=torch.bool)
            if count > 0:
                mask[:count] = True
            assert int(fn_unbacked(mask).item()) == expected_grid
        assert counter.frame_count == 1
    finally:
        torch.compiler.reset()

    shape_env = ShapeEnv()
    s0 = shape_env.create_symintnode(
        shape_env.create_symbol(
            0, source=ConstantSource("s0"), positive=False, do_not_specialize_zero_one=True
        ),
        hint=0,
    )
    padded_s0 = dodge_rdna4_wave_cliff(s0, 4, target=gfx1201, num_wgps=32)
    assert isinstance(padded_s0, torch.SymInt)
    assert int(padded_s0.node.hint) == 0
    assert not shape_env.guards


@pytest.mark.gpu
def test_device_property_probes_gpu_compile_before_eager() -> None:
    """Verify live GPU device probes constant-fold under torch.compile with 1 frame."""
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    device = torch.device("cuda", torch.cuda.current_device())
    dev_idx = int(device.index)
    expected_mps = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
    targets_mod._SM_COUNT_CACHE.pop(dev_idx, None)
    targets_mod._LLC_BYTES_CACHE.pop(dev_idx, None)
    counter = CompileCounterWithBackend("eager")

    @torch.compile(backend=counter, fullgraph=True, dynamic=True)
    def fn_gpu(x: torch.Tensor) -> torch.Tensor:
        wgps = device_multiprocessor_count(x.device)
        llc = device_last_level_cache_bytes(x.device)
        return x + float(wgps) + float(llc * 0)

    torch.compiler.reset()
    try:
        a = fn_gpu(torch.zeros((8,), device=device))
        assert device_multiprocessor_count(device) == expected_mps
        _ = device_last_level_cache_bytes(device)
        b = fn_gpu(torch.zeros((16,), device=device))
        assert counter.frame_count == 1
        torch.testing.assert_close(a, torch.full((8,), float(expected_mps), device=device))
        torch.testing.assert_close(b, torch.full((16,), float(expected_mps), device=device))
    finally:
        torch.compiler.reset()
