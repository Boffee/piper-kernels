"""Tests for explicit accelerator specs and hardware capability predicates."""

import sys
from types import SimpleNamespace

import pytest
import torch

from piper_kernels._triton.targets import (
    ACCELERATOR_SPECS,
    GFX1201_INT8_ACCUMULATOR_SEED,
    GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION,
    GFX1201_MIN_FULL_GRID_TILES,
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
    gfx1201_int8_accumulator_seed,
)


def test_cpu_supports_no_accelerator_features() -> None:
    device = torch.device("cpu")
    target = AcceleratorTarget.from_device(device)

    assert target == AcceleratorTarget(backend="cpu")
    assert target.accelerator_spec is None
    assert not target.is_nvidia_cuda
    assert not target.is_amd_hip
    assert not target.is_supported_nvidia_cuda
    assert not target.is_supported_amd_hip
    assert not target.is_supported_target
    assert not target.is_sm12x
    assert not target.supports_tma
    assert not target.supports_pdl
    assert not target.supports_warp_specialization
    assert not target.supports_uint8_int8_mma
    assert not target.supports_wmma_iu8
    assert target.max_shared_mem_bytes is None
    assert target.max_threads_per_cta is None
    assert target.cus_per_unit is None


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
def test_nvidia_explicit_accelerator_specs(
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

    assert target == AcceleratorTarget(
        backend="cuda",
        architecture=f"sm{capability[0]}{capability[1]}",
    )
    assert target.cuda_capability == capability
    assert target.is_nvidia_cuda
    assert not target.is_amd_hip
    assert target.is_supported_nvidia_cuda is supported
    assert target.is_supported_target is supported
    assert (target.accelerator_spec is not None) is supported
    assert target.supports_uint8_int8_mma is supported
    assert target.supports_tma is tma_pdl
    assert target.supports_pdl is tma_pdl
    assert target.supports_warp_specialization is tma_pdl
    assert not target.supports_wmma_iu8
    assert target.max_shared_mem_bytes == smem_bytes
    assert target.max_threads_per_cta == (1024 if supported else None)
    assert target.cus_per_unit == (1 if supported else None)


def test_supported_architecture_tables_match_specs() -> None:
    expected_keys = {
        *(("cuda", arch) for arch in SUPPORTED_NVIDIA_ARCHITECTURES),
        *(("hip", arch) for arch in SUPPORTED_AMD_ARCHITECTURES),
    }
    assert SUPPORTED_NVIDIA_ARCHITECTURES == ("sm80", "sm86", "sm89", "sm120", "sm121")
    assert SUPPORTED_AMD_ARCHITECTURES == ("gfx1200", "gfx1201")
    assert set(ACCELERATOR_SPECS) == expected_keys
    for (backend, arch), spec in ACCELERATOR_SPECS.items():
        assert spec.backend == backend
        assert spec.architecture == arch


@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_amd_platform_and_spec_matching(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    expected_supported = platform in ("linux", "win32")

    for unsupported_hip in ("gfx90a", "gfx942", "gfx1100", "gfx1151", "gfx1250"):
        target = AcceleratorTarget(backend="hip", architecture=unsupported_hip)
        assert target.accelerator_spec is None
        assert not target.is_supported_amd_hip
        assert not target.is_supported_target
        assert not target.supports_wmma_iu8
        assert target.max_shared_mem_bytes is None
        assert target.cus_per_unit is None

    for supported_hip in SUPPORTED_AMD_ARCHITECTURES:
        target = AcceleratorTarget(backend="hip", architecture=supported_hip)
        assert target.accelerator_spec is not None
        assert target.is_supported_amd_hip is expected_supported
        assert target.is_supported_target is expected_supported
        assert not target.is_supported_nvidia_cuda
        assert target.supports_wmma_iu8
        assert not target.supports_tma
        assert not target.supports_pdl
        assert not target.supports_warp_specialization
        assert not target.supports_uint8_int8_mma
        assert target.max_shared_mem_bytes == 65_536
        assert target.max_threads_per_cta == 1024
        assert target.cus_per_unit == 2


def test_cuda_capability_matching_distinguishes_family_and_exact_target() -> None:
    target = AcceleratorTarget(backend="cuda", architecture="SM121")

    assert target.architecture == "sm121"
    assert target.is_architecture("sm121")
    assert not target.is_architecture("sm120", "gfx1201")
    assert target.is_cuda_capability(12)
    assert target.is_cuda_capability(12, 1)
    assert target.cuda_capability_at_least(12)
    assert target.cuda_capability_at_least(8, 9)
    assert not target.is_cuda_capability(12, 0)
    assert not target.is_cuda_capability(11)
    assert not target.cuda_capability_at_least(12, 2)
    assert target.supports_uint8_int8_mma
    assert target.supports_tma
    assert target.supports_pdl
    assert target.supports_warp_specialization
    assert not AcceleratorTarget(backend="hip").is_cuda_capability(12)
    assert not AcceleratorTarget(backend="hip").cuda_capability_at_least(7, 5)
    for arch, sm12x_expected, supported_expected in (
        ("sm70", False, False),
        ("sm75", False, False),
        ("sm80", False, True),
        ("sm86", False, True),
        ("sm87", False, False),
        ("sm89", False, True),
        ("sm90", False, False),
        ("sm100", False, False),
        ("sm120", True, True),
        ("sm121", True, True),
    ):
        cuda_target = AcceleratorTarget(backend="cuda", architecture=arch)
        assert cuda_target.is_sm12x is sm12x_expected
        assert cuda_target.is_supported_nvidia_cuda is supported_expected


def test_compiler_target_normalizes_architecture_identity() -> None:
    target = AcceleratorTarget.from_compiler_target(SimpleNamespace(backend="cuda", arch=121))

    assert target == AcceleratorTarget(backend="cuda", architecture="sm121")
    for architecture in ("gfx1200", "gfx1201"):
        target = AcceleratorTarget.from_compiler_target(
            SimpleNamespace(backend="hip", arch=architecture)
        )
        other_architecture = "gfx1201" if architecture == "gfx1200" else "gfx1200"
        assert target == AcceleratorTarget(backend="hip", architecture=architecture)
        assert target.is_architecture(architecture)
        assert not target.is_architecture(other_architecture)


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
    assert target.is_architecture("gfx1200", "gfx1201")
    assert target.is_hip_architecture("gfx1200", "gfx1201")
    assert target.is_hip_architecture("gfx1201")
    assert not target.is_hip_architecture("gfx1200")
    assert not AcceleratorTarget(backend="hip", architecture="gfx1250").is_hip_architecture(
        "gfx1200", "gfx1201"
    )
    assert not AcceleratorTarget(backend="cuda", architecture="gfx1201").is_hip_architecture(
        "gfx1200", "gfx1201"
    )
    assert not target.is_nvidia_cuda
    assert not target.is_sm12x
    assert target.cuda_capability is None
    assert not target.supports_uint8_int8_mma
    assert target.supports_wmma_iu8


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
