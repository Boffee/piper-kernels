"""Public contracts and dispatch device-context checks for Piper Attention."""

import pytest
import torch
from _accelerators import mock_cuda_target, uint8_int8_mma_available
from torch._subclasses.fake_tensor import FakeTensorMode

import piper_kernels
from piper_kernels.attention import piper_attention
from piper_kernels.attention._piper import dispatch as piper_dispatch
from piper_kernels.attention._piper._nvidia import launch as piper_nvidia_launch
from piper_kernels.attention._piper.reference import reference_piper_attention


@pytest.fixture
def attention():
    return piper_attention


def _public_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query = torch.randn(1, 16, 2, 64, dtype=torch.float16)
    return query, torch.randn_like(query), torch.randn_like(query)


def _inputs(device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query = torch.randn(1, 2, 16, 64, device=device, dtype=torch.float16)
    return query, torch.randn_like(query), torch.randn_like(query)


def test_package_attention_exports_piper_attention() -> None:
    assert piper_kernels.attention.piper_attention is piper_attention
    assert "piper_attention" in piper_kernels.attention.__all__
    assert not hasattr(piper_kernels, "piper_attention")


def test_public_api_rejects_cpu_and_supports_meta() -> None:
    torch.manual_seed(50)
    query = torch.randn(1, 9, 1, 64, dtype=torch.float16)
    key = torch.randn(1, 11, 1, 64, dtype=torch.float16)
    value = torch.randn_like(key)

    with torch.no_grad(), pytest.raises(ValueError, match="requires a supported"):
        piper_attention(query, key, value, scale=0.2)

    expected = reference_piper_attention(query, key, value, scale=0.2, is_causal=False)
    assert expected.shape == query.shape
    assert expected.dtype is query.dtype

    meta_q = torch.empty_like(query, device="meta")
    meta_k = torch.empty_like(key, device="meta")
    meta_out = piper_attention(meta_q, meta_k, meta_k, scale=0.2)
    assert meta_out.device.type == "meta"
    assert meta_out.shape == query.shape
    assert meta_out.dtype is query.dtype


@pytest.mark.parametrize("dtype", [torch.float32, torch.int8])
def test_rejects_unsupported_dtype(attention, dtype: torch.dtype) -> None:
    query = torch.zeros((1, 8, 1, 64), dtype=dtype)

    with pytest.raises(ValueError, match="float16 or bfloat16"):
        attention(query, query, query)


def test_rejects_mismatched_dtypes(attention) -> None:
    query, key, value = _public_inputs()

    with pytest.raises(ValueError, match="share a dtype"):
        attention(query, key.to(torch.bfloat16), value)


def test_rejects_unsupported_head_dimension(attention) -> None:
    query = torch.randn(1, 8, 1, 32, dtype=torch.float16)

    with pytest.raises(ValueError, match="head dimensions 64 and 128"):
        attention(query, query, query)


def test_rejects_mismatched_key_value_lengths(attention) -> None:
    query, key, value = _public_inputs()

    with pytest.raises(ValueError, match="key/value lengths"):
        attention(query, key, value[:, :-1])


def test_rejects_rectangular_causal_inputs(attention) -> None:
    query, key, value = _public_inputs()

    with pytest.raises(ValueError, match="equal query and key lengths"):
        attention(query[:, :-1], key, value, is_causal=True)


@pytest.mark.parametrize(("query_length", "key_length"), [(0, 8), (8, 0)])
def test_rejects_empty_sequences(attention, query_length: int, key_length: int) -> None:
    query = torch.empty((1, query_length, 1, 64), dtype=torch.float16)
    key = torch.empty((1, key_length, 1, 64), dtype=torch.float16)

    with pytest.raises(ValueError, match="does not accept empty"):
        attention(query, key, key)


def test_rejects_noncontiguous_head_dimension(attention) -> None:
    storage = torch.randn(1, 8, 1, 128, dtype=torch.float16)
    query = storage[..., ::2]

    with pytest.raises(ValueError, match="head dimension must be contiguous"):
        attention(query, query, query)


def test_rejects_autograd(attention) -> None:
    query, key, value = _public_inputs()
    query.requires_grad_(True)

    with pytest.raises(RuntimeError, match="inference-only"):
        attention(query, key, value)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("inf"), float("nan")])
def test_rejects_invalid_scale(attention, scale: float) -> None:
    query, key, value = _public_inputs()

    with pytest.raises(ValueError, match="finite and positive"):
        attention(query, key, value, scale=scale)


def test_native_mixed_int8_hook_uses_query_device_before_preprocessing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    guarded_devices: list[torch.device] = []

    class PreprocessingReachedError(RuntimeError):
        pass

    class DeviceGuard:
        def __init__(self, device: torch.device) -> None:
            guarded_devices.append(device)

        def __enter__(self) -> None:
            events.append("device-enter")

        def __exit__(self, *_args: object) -> None:
            events.append("device-exit")

    def record_hook() -> None:
        events.append("hook")

    def stop_at_preprocessing(*_args: object, **_kwargs: object) -> None:
        events.append("preprocessing")
        raise PreprocessingReachedError

    mock_cuda_target(monkeypatch, (8, 0))
    monkeypatch.setattr(torch.cuda, "device", DeviceGuard)
    monkeypatch.setattr(
        piper_nvidia_launch,
        "install_uint8_int8_dot_hook",
        record_hook,
    )
    monkeypatch.setattr(
        piper_nvidia_launch,
        "prepare_chunk_centered_key",
        stop_at_preprocessing,
    )
    with FakeTensorMode():
        query, key, value = _inputs("cuda:0")
    plan = piper_dispatch.default_execution_plan(
        query,
        True,
    )

    with pytest.raises(PreprocessingReachedError):
        piper_nvidia_launch.prepare_attention(
            query,
            key,
            value,
            64**-0.5,
            True,
            execution_plan=plan,
        )

    assert guarded_devices == [query.device]
    assert events == ["device-enter", "hook", "preprocessing", "device-exit"]


@pytest.mark.gpu
@pytest.mark.skipif(
    not uint8_int8_mma_available(),
    reason="requires NVIDIA SM8x or consumer Blackwell SM12x mixed-sign MMAv2",
)
def test_gpu_native_mixed_int8_hook_uses_query_device_before_preprocessing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triton  # noqa: PLC0415 - GPU-only hook inspection keeps CPU collection Triton-free

    events: list[str] = []
    guarded_devices: list[torch.device] = []
    saw_hook_before_kernel = False
    original_device = torch.cuda.device

    class DeviceGuard:
        def __init__(self, device: torch.device) -> None:
            guarded_devices.append(torch.device(device))
            self._inner = original_device(device)

        def __enter__(self) -> None:
            events.append("device-enter")
            return self._inner.__enter__()

        def __exit__(self, *args: object) -> None:
            events.append("device-exit")
            return self._inner.__exit__(*args)

    def observe_launch(_metadata: object) -> None:
        nonlocal saw_hook_before_kernel
        if not saw_hook_before_kernel:
            assert events[-1:] == ["device-enter"]
            assert triton.knobs.runtime.add_stages_inspection_hook is not None
            saw_hook_before_kernel = True

    monkeypatch.setattr(triton.knobs.runtime, "add_stages_inspection_hook", None)
    monkeypatch.setattr(torch.cuda, "device", DeviceGuard)
    query = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.float16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)

    triton.knobs.runtime.launch_enter_hook.add(observe_launch)
    try:
        with torch.no_grad():
            output = piper_attention(query, key, value, is_causal=True)
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(observe_launch)

    assert torch.isfinite(output).all()
    assert saw_hook_before_kernel
    assert query.device in guarded_devices
    assert events[0] == "device-enter"
    assert events[-1] == "device-exit"
    assert triton.knobs.runtime.add_stages_inspection_hook is not None
