"""Pipeline comparisons preserve operation identity and bounded storage."""

from dataclasses import replace
from unittest.mock import Mock
from weakref import ref

import pytest
import torch
from _accelerators import mock_cuda_target
from lib import suite_pipeline as pipeline
from lib.cases import PipelineCase
from torch._subclasses.fake_tensor import FakeTensorMode


def _case(**overrides):
    return replace(
        PipelineCase(
            id="test",
            sequence=65,
            heads=2,
            kv_heads=1,
            head_dim=64,
            width=128,
            rotary_dim=32,
        ),
        **overrides,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_projection_preserves_dtype_and_reproducible_packed_storage(dtype):
    kwargs = {"dtype": dtype, "device": torch.device("cpu"), "seed": 14}
    first = pipeline._projection(128, 64, **kwargs)
    second = pipeline._projection(128, 64, **kwargs)
    assert first.weight.dtype is dtype
    assert first.weight.qdata.dtype is torch.int8
    assert first.weight.group_size == 64
    torch.testing.assert_close(first.weight.qdata, second.weight.qdata, atol=0, rtol=0)
    torch.testing.assert_close(first.weight.scale, second.weight.scale, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize("keep_ratio", [None, 0.5])
def test_pipeline_uses_case_dimensions_and_query_head_budget(keep_ratio):
    device = torch.device("cuda")
    case = _case(keep_ratio=keep_ratio)
    model = pipeline.Pipeline(case, device)
    hidden = torch.randn(1, case.sequence, case.width, dtype=torch.bfloat16, device=device)
    angles = torch.randn(case.sequence, case.rotary_dim, device=device)
    with torch.no_grad():
        result = model(hidden, angles.cos(), angles.sin())
        fused = model.fused(hidden, angles.cos(), angles.sin())
    assert result.shape == hidden.shape
    assert result.dtype == hidden.dtype
    assert fused.shape == hidden.shape
    assert fused.dtype == hidden.dtype
    assert model.key.weight.shape == (case.kv_heads * case.head_dim, case.width)
    assert torch.isfinite(result).all()
    assert torch.isfinite(fused).all()
    torch.testing.assert_close(fused, result, atol=5e-2, rtol=5e-2)


def test_unsupported_device_does_not_allocate_inputs_or_models(monkeypatch):
    unexpected = Mock(side_effect=AssertionError("allocated before support check"))
    monkeypatch.setattr(pipeline, "Pipeline", unexpected)
    monkeypatch.setattr(torch, "empty", unexpected)
    implementations = pipeline.implementations(_case(), torch.device("cpu"))
    assert len(implementations) == 2
    assert all(item.unsupported_reason for item in implementations)
    unexpected.assert_not_called()


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_sparse_gqa_and_d256_streaming_pipeline_supported(monkeypatch, head_dim):
    mock_cuda_target(monkeypatch, (12, 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with FakeTensorMode():
        implementations = pipeline.implementations(
            _case(keep_ratio=0.5, head_dim=head_dim, width=2 * head_dim, rotary_dim=head_dim),
            torch.device("cuda:0"),
        )
    assert [item.unsupported_reason for item in implementations] == [None, None]


def test_build_samples_reference_then_releases_full_output(monkeypatch):
    outputs = []

    def forward(hidden, cos, sin):
        tensor = torch.ones_like(hidden)
        outputs.append(ref(tensor))
        return tensor

    class _FakeModel:
        dtype = torch.bfloat16

        def eval(self):
            return self

        def __call__(self, hidden, cos, sin):
            return forward(hidden, cos, sin)

        def fused(self, hidden, cos, sin):
            return forward(hidden, cos, sin)

    monkeypatch.setattr(pipeline, "Pipeline", lambda *args: _FakeModel())
    case = _case(sequence=8193)
    for fused in (False, True):
        outputs.clear()
        operation = pipeline._build(case, torch.device("cpu"), fused=fused)
        assert outputs[0]() is None
        actual = operation.run()
        quality = operation.check(actual)
        assert quality.sample_count == 64 * case.width
        assert quality.total_count == case.sequence * case.width
        assert quality.metrics.relative_l2_error == 0
        actual[:, -1] += 1
        assert operation.check(actual).metrics.relative_l2_error > 0
        actual[:, -1] = float("nan")
        assert operation.check(actual).metrics.actual_nonfinite_count == case.width
