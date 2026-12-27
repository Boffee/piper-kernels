"""Tests for explicit accelerator targets, capabilities, and seed helpers."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels._triton import targets as targets_mod
from piper_kernels._triton.targets import (
    GFX1201_INT8_ACCUMULATOR_SEED,
    GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION,
    GFX1201_MIN_FULL_GRID_TILES,
    INT8_MAX_REDUCTION_WIDTH,
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    WARP_SIZE,
    AcceleratorTarget,
    device_last_level_cache_bytes,
    device_multiprocessor_count,
    gfx1201_int8_accumulator_seed,
    int8_accumulator_seed_for_width,
    resolve_compute_unit_count,
    resolve_last_level_cache_bytes,
    resolve_max_shared_mem_bytes,
    resolve_max_warps_per_cu,
    resolve_multiprocessor_count,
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
        int8_accumulator_seed_for_width(
            GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION, 32, min_tiles=32
        )
        == GFX1201_INT8_ACCUMULATOR_SEED
    )
    assert (
        int8_accumulator_seed_for_width(
            GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION, 31, min_tiles=32
        )
        == 0
    )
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
