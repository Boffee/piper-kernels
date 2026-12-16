"""Dense Piper target selection and fake execution must use metadata only."""

import sys
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
from _accelerators import (
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_rocm_target,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import piper_attention
from piper_kernels.attention._piper import (
    dispatch as _dispatch,
)
from piper_kernels.attention._piper import (
    validation as _validation,
)
from piper_kernels.attention._piper._amd import backend as _amd_backend
from piper_kernels.attention._piper._amd import launch as _amd_launch
from piper_kernels.attention._piper._nvidia import backend as _nvidia_backend
from piper_kernels.attention._piper._nvidia import launch as _nvidia_launch
from piper_kernels.attention._piper.contracts import (
    PreparedContextOperands,
    PreparedQueryOperands,
)


class _CustomOpRecorder(TorchDispatchMode):
    def __init__(self) -> None:
        self.ops: list[object] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func)
        return func(*args, **(kwargs or {}))


def _assert_fake_cuda_emits_custom_op() -> None:
    with (
        forbid_triton_driver("fake dispatch must not launch Triton"),
        FakeTensorMode(),
        _CustomOpRecorder() as recorder,
    ):
        query = torch.empty(1, 16, 2, 64, device="cuda:0", dtype=torch.bfloat16)
        output = piper_attention(query, query, query)
        assert output.shape == query.shape
        assert output.dtype == query.dtype
        assert output.device == query.device
    assert torch.ops.piper_kernels.piper_attention.default in recorder.ops


@pytest.mark.parametrize("architecture", ["gfx1200", "gfx1201", "gfx942", "gfx1100", "sm120", None])
@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_amd_target_gate(monkeypatch, architecture, platform):
    monkeypatch.setattr(sys, "platform", platform)
    mock_rocm_target(monkeypatch, architecture)
    target = AcceleratorTarget("hip", architecture)
    expected_native = platform in ("linux", "win32") and architecture in ("gfx1200", "gfx1201")
    assert _dispatch.supports_amd_target(target) is expected_native
    assert _dispatch.select_backend(target) is (_amd_backend.BACKEND if expected_native else None)


@pytest.mark.parametrize(
    ("architecture", "capability", "expected_native"),
    [
        ("sm75", (7, 5), False),
        ("sm80", (8, 0), True),
        ("sm86", (8, 6), True),
        ("sm89", (8, 9), True),
        ("sm90", (9, 0), False),
        ("sm100", (10, 0), False),
        ("sm120", (12, 0), True),
        ("sm121", (12, 1), True),
    ],
)
def test_nvidia_target_gate(monkeypatch, architecture, capability, expected_native):
    mock_cuda_target(monkeypatch, capability)
    target = AcceleratorTarget("cuda", architecture)
    assert _dispatch.select_backend(target) is (
        _nvidia_backend.BACKEND if expected_native else None
    )


@pytest.mark.parametrize("architecture", ["sm80", "sm89", "sm90", "sm100", "sm120", "sm121"])
def test_native_quantized_query_target_gate(architecture):
    assert _dispatch.supports_quantized_query(AcceleratorTarget("cuda", architecture)) is (
        architecture in ("sm89", "sm120", "sm121")
    )


@pytest.mark.parametrize(
    "target",
    [
        AcceleratorTarget("cuda", "sm80"),
        AcceleratorTarget("cuda", "sm86"),
        AcceleratorTarget("cuda", "sm89"),
        AcceleratorTarget("cuda", "sm120"),
        AcceleratorTarget("cuda", "sm121"),
        AcceleratorTarget("hip", "gfx1200"),
        AcceleratorTarget("hip", "gfx1201"),
    ],
)
def test_select_qk_quantization_is_unified_per_token(target):
    assert _dispatch.select_qk_quantization(target) == "per_token"


@pytest.mark.parametrize("architecture", ["gfx1200", "gfx1201", "gfx1100", "gfx942"])
@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_native_amd_target_gate(monkeypatch, architecture, platform):
    monkeypatch.setattr(sys, "platform", platform)
    target = AcceleratorTarget("hip", architecture)
    expected = platform in ("linux", "win32") and architecture in ("gfx1200", "gfx1201")
    assert _dispatch.supports_quantized_query(target) is expected
    assert _dispatch.supports_quantized_query(target) is _dispatch.supports_amd_target(target)


def test_cpu_rejected_and_meta_supported(monkeypatch):
    forbid_device_probes(monkeypatch, "CPU/meta execution must not inspect hardware")
    torch.manual_seed(7)
    cpu_q, cpu_k, cpu_v = [
        torch.randn(1, 8, 2, 64, device="cpu", dtype=torch.bfloat16) for _ in range(3)
    ]
    with (
        forbid_triton_driver("CPU rejection must not launch Triton"),
        pytest.raises(ValueError, match="requires a supported"),
    ):
        piper_attention(cpu_q, cpu_k, cpu_v)

    meta_q = torch.empty(1, 8, 2, 64, device="meta", dtype=torch.bfloat16)
    with (
        forbid_triton_driver("meta execution must not launch Triton"),
        _CustomOpRecorder() as rec,
    ):
        output = piper_attention(meta_q, meta_q, meta_q)
    assert torch.ops.piper_kernels.piper_attention.default in rec.ops
    assert output.shape == meta_q.shape
    assert output.dtype == meta_q.dtype
    assert output.device == meta_q.device


def test_fake_execution_and_empty_batch_do_not_launch_backend(monkeypatch):
    forbid_device_probes(monkeypatch, "fake execution must not inspect hardware")
    with forbid_triton_driver("fake execution must not launch kernels"):
        _assert_fake_cuda_emits_custom_op()

        meta_empty = torch.empty(0, 65, 6, 64, device="meta", dtype=torch.bfloat16)
        assert piper_attention(meta_empty, meta_empty, meta_empty).shape == meta_empty.shape

        cpu_empty = torch.empty(0, 65, 6, 64, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="requires a supported"):
            piper_attention(cpu_empty, cpu_empty, cpu_empty)

        with FakeTensorMode():
            cpu_fake = torch.empty(1, 16, 2, 64, device="cpu", dtype=torch.bfloat16)
            with pytest.raises(ValueError, match="requires a supported"):
                piper_attention(cpu_fake, cpu_fake, cpu_fake)

            query = torch.empty(2, 6, 193, 128, device="cuda:0", dtype=torch.bfloat16).transpose(
                1, 2
            )
            key = torch.empty(2, 257, 2, 128, device="cuda:0", dtype=query.dtype)
            output, lse = torch.ops.piper_kernels.piper_attention.default(
                query, key, key, 128**-0.5, False
            )
            assert output.shape == query.shape
            assert output.dtype == query.dtype
            assert output.is_contiguous()
            assert lse.shape == (0,)
            assert lse.dtype is torch.float32

            empty = torch.empty(0, 65, 6, 64, device="cuda:0", dtype=torch.bfloat16)
            empty_out, _ = torch.ops.piper_kernels.piper_attention.default(
                empty, empty, empty, 64**-0.5, False
            )
            assert empty_out.shape == empty.shape


def test_direct_custom_op_rejects_cpu_and_unsupported_gpu(monkeypatch):
    cpu_q = torch.zeros(1, 5, 3, 64, dtype=torch.float16)
    cpu_k = torch.zeros(1, 7, 1, 64, dtype=cpu_q.dtype)
    with (
        forbid_triton_driver("CPU custom op rejection must not launch Triton"),
        pytest.raises(ValueError, match="requires a supported"),
    ):
        torch.ops.piper_kernels.piper_attention.default(cpu_q, cpu_k, cpu_k, 64**-0.5, False)

    mock_cuda_target(monkeypatch, (7, 5))
    assert _dispatch.select_backend(AcceleratorTarget("cuda", "sm75")) is None


def _fake_prepared_operands(*, block_m: int | None, query_length: int = 193, key_length: int = 257):
    plan = None
    if block_m is not None:
        probe = torch.empty((2, 6, query_length, 64), device="cuda:0", dtype=torch.bfloat16)
        plan = replace(_dispatch.default_execution_plan(probe, False), block_m=block_m)
    key_tiles = (key_length + 63) // 64
    key_storage = key_tiles * 64
    key_chunks = (key_length + 1023) // 1024
    query_storage = (query_length + 63) // 64 * 64
    context = PreparedContextOperands(
        key=torch.empty((2, 2, key_storage, 64), device="cuda:0", dtype=torch.int8),
        value=torch.empty((2, 2, key_tiles, 64, 64), device="cuda:0", dtype=torch.int8),
        key_scale=torch.empty((2, 2, key_storage), device="cuda:0", dtype=torch.float32),
        key_center=torch.empty((2, 2, key_chunks, 64), device="cuda:0", dtype=torch.float32),
        value_scale_multiplier=torch.empty(
            (2, 2, key_storage), device="cuda:0", dtype=torch.float32
        ),
        value_mean=torch.empty((2, 2, key_chunks, 64), device="cuda:0", dtype=torch.float32),
        key_length=key_length,
        is_causal=False,
        execution_plan=plan,
    )
    query = PreparedQueryOperands(
        data=torch.empty((2, 6, query_storage, 64), device="cuda:0", dtype=torch.int8),
        scale=torch.empty((2, 6, query_storage), device="cuda:0", dtype=torch.float32),
        shape=(2, 6, query_length, 64),
        dtype=torch.bfloat16,
    )
    return context, query


@pytest.mark.parametrize(
    ("start", "rows", "origin", "causal", "error"),
    [
        (-64, 1, 0, False, ValueError),
        (1, 1, 0, False, ValueError),
        (True, 1, 0, False, TypeError),
        (0, 0, 0, False, ValueError),
        (0, -1, 0, False, ValueError),
        (0, True, 0, False, TypeError),
        (0, 1.5, 0, False, TypeError),
        (256, None, 0, False, ValueError),
        (128, 66, 0, False, ValueError),
        (0, 1, -64, False, ValueError),
        (0, 1, 1, False, ValueError),
        (0, 1, True, False, TypeError),
        (128, 65, 128, True, ValueError),
    ],
)
def test_window_and_offset_validation_rejects_unaligned_or_overflowing_metadata(
    start, rows, origin, causal, error
):
    window_error = (
        "Piper Attention (query_start|query_rows|global_row_offset|query window|causal query)"
    )
    with pytest.raises(error, match=window_error):
        _validation.resolve_query_window(
            193,
            query_start=start,
            query_rows=rows,
            global_row_offset=origin,
            block_rows=64,
            key_length=257,
            is_causal=causal,
        )


def test_window_and_offset_validation_accepts_valid_noncausal_and_full_tail_ranges():
    _validation.validate_query_offset(128, block_rows=128, name="global_row_offset")
    with pytest.raises(ValueError, match="multiple of 128"):
        _validation.validate_query_offset(64, block_rows=128, name="global_row_offset")
    assert (
        _validation.resolve_query_window(
            193,
            query_start=64,
            query_rows=None,
            global_row_offset=256,
            block_rows=64,
            key_length=257,
            is_causal=False,
        )
        == 129
    )


@pytest.mark.parametrize(
    "invalid", ["shape", "dtype", "device", "feature_stride", "overlap", "broadcast", "layout"]
)
def test_output_and_lse_buffer_validation_uses_fake_metadata(monkeypatch, invalid):
    forbid_device_probes(monkeypatch, "buffer metadata validation must not probe hardware")
    with FakeTensorMode():
        query_shape = (2, 6, 65, 64)
        device = torch.device("cuda:0")
        output = torch.empty(
            (2, 6, 128, 64) if invalid == "shape" else query_shape,
            dtype=torch.float32 if invalid == "dtype" else torch.bfloat16,
            device="cpu" if invalid == "device" else device,
            layout=torch.sparse_coo if invalid == "layout" else torch.strided,
        )
        lse = torch.empty(
            (2, 6, 64) if invalid == "shape" else (2, 6, 65),
            dtype=torch.bfloat16 if invalid == "dtype" else torch.float32,
            device="cpu" if invalid == "device" else device,
            layout=torch.sparse_coo if invalid == "layout" else torch.strided,
        )
        if invalid == "feature_stride":
            output = torch.empty((2, 6, 65, 128), device=device, dtype=torch.bfloat16)[..., ::2]
            lse = lse.as_strided((2, 6, 65), (6 * 65, 65, 0))
        elif invalid == "overlap":
            output = output.as_strided(query_shape, (6 * 65 * 64, 65 * 64, 32, 1))
            lse = lse.as_strided((2, 6, 65), (6 * 65, 32, 1))
        elif invalid == "broadcast":
            output = output[:1].expand(query_shape)
            lse = lse[:1].expand((2, 6, 65))

        with pytest.raises(ValueError, match="Piper Attention output"):
            _validation.validate_output_buffer(
                output, shape=query_shape, dtype=torch.bfloat16, device=device
            )
        with pytest.raises(ValueError, match="Piper Attention lse"):
            _validation.validate_lse_buffer(lse, shape=(2, 6, 65), device=device)

        padded_output = torch.empty((2, 80, 6, 64), device=device, dtype=torch.bfloat16)[
            :, :65
        ].transpose(1, 2)
        padded_lse = torch.empty((2, 80, 6), device=device, dtype=torch.float32)[:, :65].transpose(
            1, 2
        )
        _validation.validate_output_buffer(
            padded_output, shape=query_shape, dtype=torch.bfloat16, device=device
        )
        _validation.validate_lse_buffer(padded_lse, shape=(2, 6, 65), device=device)


@pytest.mark.parametrize("target_kind", ["nvidia", "amd"])
def test_prepared_window_output_and_origin_rejected_before_device_entry(monkeypatch, target_kind):
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        context, query = _fake_prepared_operands(block_m=128 if target_kind == "nvidia" else None)
        causal_context = replace(context, is_causal=True)
        causal_query = replace(query, global_row_offset=128)
        floating_query = torch.empty((2, 6, 65, 64), device="cuda:0", dtype=torch.bfloat16)
        bad_output = torch.empty((2, 6, 128, 64), device="cuda:0", dtype=torch.bfloat16)
        good_output = torch.empty((2, 6, 65, 64), device="cuda:0", dtype=torch.bfloat16)
        bad_lse = torch.empty((2, 6, 65), device="cuda:0", dtype=torch.bfloat16)

    guard = Mock(side_effect=AssertionError("invalid prepared launch entered device context"))
    monkeypatch.setattr(torch.cuda, "device", guard)
    with forbid_triton_driver("invalid prepared call must not touch Triton"):
        launch_fn = (
            _nvidia_launch.launch_attention_into
            if target_kind == "nvidia"
            else _amd_launch.launch_attention_into
        )
        with pytest.raises(ValueError, match="Piper Attention output"):
            launch_fn(context, query, bad_output, query_start=0, query_rows=65)
        with pytest.raises(ValueError, match="Piper Attention lse"):
            launch_fn(context, query, good_output, query_start=0, query_rows=65, lse=bad_lse)
        with pytest.raises(ValueError, match="causal query window"):
            launch_fn(causal_context, causal_query, good_output, query_start=128, query_rows=65)
        if target_kind == "nvidia":
            assert context.execution_plan is not None
            with pytest.raises(ValueError, match="global_row_offset"):
                _nvidia_launch.prepare_query(
                    floating_query,
                    0.125,
                    execution_plan=context.execution_plan,
                    global_row_offset=64,
                )
        else:
            with pytest.raises(ValueError, match="global_row_offset"):
                _amd_launch.prepare_query(floating_query, 0.125, global_row_offset=1)
    guard.assert_not_called()
