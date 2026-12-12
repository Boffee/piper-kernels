"""Tests for explicit accelerator targets, capabilities, and seed helpers."""

import sys
from types import SimpleNamespace

import pytest
import torch

from piper_kernels._triton.targets import (
    GFX1201_INT8_ACCUMULATOR_SEED,
    GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION,
    GFX1201_MIN_FULL_GRID_TILES,
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
    device_sm_count,
    gfx1201_int8_accumulator_seed,
    int8_accumulator_seed_for_width,
)


def test_cpu_supports_no_accelerator_features() -> None:
    device = torch.device("cpu")
    target = AcceleratorTarget.from_device(device)

    assert target == AcceleratorTarget(backend="cpu")
    assert not target.is_nvidia_cuda
    assert not target.is_amd_hip
    assert not target.is_known_architecture
    assert not target.is_supported
    assert not target.is_sm12x
    assert not target.supports_tma
    assert not target.supports_pdl
    assert not target.supports_uint8_int8_mma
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
    assert target.cuda_capability == capability
    assert target.is_nvidia_cuda
    assert not target.is_amd_hip
    assert target.is_known_architecture is supported
    assert target.is_supported is supported
    assert target.supports_uint8_int8_mma is supported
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
        assert not target.supports_uint8_int8_mma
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
        assert cuda_target.is_supported is supported_expected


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


def test_device_sm_count_cpu_and_meta_avoid_cuda_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_probe(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("CPU/meta device_sm_count must not probe torch.cuda")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_probe)
    monkeypatch.setattr(torch.cuda, "get_device_properties", unexpected_probe)

    assert device_sm_count(torch.device("cpu")) == 0
    assert device_sm_count(torch.device("meta")) == 0


def test_device_sm_count_caches_eager_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    synthetic_index = 127

    def fake_props(device_index: int) -> SimpleNamespace:
        calls.append(device_index)
        return SimpleNamespace(multi_processor_count=128)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_props)

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert device_sm_count(torch.device("cuda", synthetic_index)) == 128
    assert device_sm_count(torch.device("cuda", synthetic_index)) == 128
    assert calls == [synthetic_index, synthetic_index]

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    assert device_sm_count(torch.device("cuda", synthetic_index)) == 128
    assert device_sm_count(synthetic_index) == 128
    assert calls == [synthetic_index, synthetic_index, synthetic_index]
