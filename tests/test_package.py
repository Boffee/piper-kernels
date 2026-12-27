"""Public-surface behavioral smoke tests (API snapshots live in tests/architecture/)."""

import typing

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from _accelerators import forbid_device_probes

from piper_kernels._validation import autocast_disabled
from piper_kernels.attention import SparseIndexerKeyCache, merge_attention_lse
from piper_kernels.cache import SlotDirectory
from piper_kernels.ops import (
    PreparedActivationFormat,
    causal_conv1d,
    gated_delta_net,
    hc_prepare,
    prepare_input,
)
from piper_kernels.weights import (
    SUPPORTED_WEIGHT_FORMATS,
    ConvRotInt8Tensor,
    ConvRotTrellisTensor,
    WeightFormatId,
    resolve_weight_format,
)


def test_public_surface_runtime_contracts() -> None:
    with pytest.raises(TypeError, match=r"SlotDirectory\.empty"):
        SlotDirectory()

    default_idx_cache = SparseIndexerKeyCache.empty(1, 4, 64)
    assert default_idx_cache.device == torch.device("cpu")
    assert typing.get_args(WeightFormatId.__value__) == SUPPORTED_WEIGHT_FORMATS
    assert typing.get_args(PreparedActivationFormat.__value__) == ("unquantized", "convrot_int8")
    assert resolve_weight_format("convrot_int8") is ConvRotInt8Tensor
    assert resolve_weight_format("convrot_trellis") is ConvRotTrellisTensor

    with pytest.raises(ValueError, match="'silu' or None"):
        causal_conv1d(
            torch.zeros(1, 4, 8),
            torch.zeros(8, 3),
            activation="none",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="'silu' or None"):
        hc_prepare(
            torch.zeros(1, 2, 8),
            torch.zeros(4, 16),
            torch.zeros(16, 4),
            activation="none",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="'silu' or None"):
        gated_delta_net(
            torch.zeros(1, 1, 1, 8),
            torch.zeros(1, 1, 1, 8),
            torch.zeros(1, 1, 1, 8),
            None,
            torch.zeros(1, 1, 1),
            conv_activation="none",  # type: ignore[arg-type]
        )

    weight = ConvRotInt8Tensor.from_quantized(
        torch.ones(4, 16, dtype=torch.int8, device="meta"),
        torch.ones(4, 1, device="meta"),
        group_size=16,
        logical_dtype=torch.bfloat16,
    )
    out = F.linear(torch.empty(2, 16, dtype=torch.bfloat16, device="meta"), weight)
    assert out.shape == (2, 4)


def test_import_avoids_cuda_probes_is_torchao_free_and_rejects_cpu_compute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CPU quantized compute rejects cleanly without CUDA probes or mutation.

    Cold-process import isolation (torchao-free, lazy DTensor, zero CUDA init) is
    verified in tests/triton/test_optional_dependencies.py.
    """
    forbid_device_probes(monkeypatch, "probe")
    weight = ConvRotInt8Tensor.from_quantized(
        torch.ones(7, 32, dtype=torch.int8),
        torch.ones(7, 1),
        group_size=16,
        logical_dtype=torch.float32,
    )
    qdata_before = weight.qdata.clone()
    scale_before = weight.scale.clone()
    for call in (
        lambda: F.linear(torch.ones(2, 32), weight),
        lambda: prepare_input(torch.ones(2, 32), weight),
        lambda: weight.add_(torch.ones(7, 32)),
        lambda: weight.addmm_(torch.ones(7, 2), torch.ones(2, 32)),
    ):
        with pytest.raises(ValueError, match=r"CUDA|GPU|device|CPU|supported"):
            call()
    assert torch.equal(weight.qdata, qdata_before)
    assert torch.equal(weight.scale, scale_before)
    assert hasattr(torch.ops.piper_kernels, "convrot_int8_prepare_input")


def test_merge_attention_lse_cpu_contract() -> None:
    q = torch.randn(1, 4, 2, 64, dtype=torch.bfloat16)
    out = torch.randn_like(q)
    lse = torch.randn(1, 4, 2, dtype=torch.float32)
    merged_out, merged_lse = merge_attention_lse(
        [out, torch.full_like(out, float("nan"))],
        [lse, torch.full_like(lse, -float("inf"))],
    )
    assert merged_out.shape == q.shape
    assert merged_lse.shape == lse.shape
    assert torch.isfinite(merged_out).all()
    assert torch.isfinite(merged_lse).all()


def test_autocast_disabled_contract() -> None:
    """Verify autocast_disabled is a no-op on meta and disables active autocast under compile."""
    with autocast_disabled(torch.device("meta")):
        meta_out = torch.empty(2, 4, device="meta", dtype=torch.float32) + 1.0
    assert meta_out.device.type == "meta"

    def _f32_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        with autocast_disabled(a.device):
            return a @ b

    compiled = torch.compile(_f32_matmul, fullgraph=True, dynamic=True)
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for dev in devices:
        a = torch.randn(4, 8, device=dev, dtype=torch.float32)
        b = torch.randn(8, 4, device=dev, dtype=torch.float32)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16):
            assert _f32_matmul(a, b).dtype is torch.float32
            assert compiled(a, b).dtype is torch.float32
