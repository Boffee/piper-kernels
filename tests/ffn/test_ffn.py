"""Contract tests for the unified ``piper_kernels.ops._ffn.ffn`` operator."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from _accelerators import (
    convrot_int8_w8a8_available,
    exact_gfx1201_available,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    rdna4_available,
    sm8x_available,
    sm12x_available,
    sm80_plus_available,
)
from _compile_capture import AotTargetCapture, FunctionalTargetCapturePass, TargetCapturePass
from _oracles import InputCastCounter, apply_activation
from _trellis_fixtures import make_trellis_2d
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate
from torch.nn import functional as F  # noqa: N812
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels.ops import (
    Activation,
    PreparedActivation,
    ffn,
    linear,
    prepare_input,
)
from piper_kernels.ops._ffn.reference import apply_residual, ffn_slice
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_linear_dispatch
from piper_kernels.ops._linear.convrot.int8 import reference as int8_reference
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor, QuantizedWeight
from piper_kernels.weights.trellis import TrellisLayout

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_trellis_w8a8 = pytest.mark.skipif(
    not (sm80_plus_available() or rdna4_available()),
    reason="requires NVIDIA SM80+ or AMD RDNA4 for Trellis W8A8",
)
_int8_gpu = pytest.mark.skipif(
    not convrot_int8_w8a8_available(),
    reason="requires an optimized ConvRot INT8 GPU backend",
)


_DEFAULT_SWIGLU = Activation.swiglu()


def _reference_ffn(
    x: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    gate_up_bias: torch.Tensor | None = None,
    down_bias: torch.Tensor | None = None,
    activation: Activation = _DEFAULT_SWIGLU,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    python_indexing: bool = True,
) -> torch.Tensor:
    """Reference FFN matching the unified operator's quantized/unquantized contract."""
    if not isinstance(gate_up_weight, (ConvRotInt8Tensor, ConvRotTrellisTensor)) and not isinstance(
        down_weight, (ConvRotInt8Tensor, ConvRotTrellisTensor)
    ):
        output = ffn_slice(x, gate_up_weight, down_weight, gate_up_bias, down_bias, activation)
    else:
        prep_in = prepare_input(x, gate_up_weight)
        projected = linear(prep_in, gate_up_weight, gate_up_bias)
        prep_act = prepare_input(
            projected,
            down_weight,
            activation=activation,
        )
        output = linear(prep_act, down_weight, down_bias)

    return apply_residual(
        output,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=None,
    )


def _make_weight(
    kind: str,
    out_features: int,
    in_features: int,
    *,
    dtype: torch.dtype,
    device: str | torch.device,
    seed: int,
    group_size: int = 64,
    static_scale: float | None = None,
) -> torch.Tensor:
    torch.manual_seed(seed)
    source = torch.randn(out_features, in_features, dtype=dtype, device="cpu") * 0.05
    if kind == "dense":
        return source.to(device)
    if kind == "convrot_int8":
        act_scale = (
            None if static_scale is None else torch.tensor(static_scale, dtype=torch.float32)
        )
        return ConvRotInt8Tensor.from_hp(
            source, group_size=group_size, act_per_tensor_scale=act_scale
        ).to(device)
    if kind in ("convrot_trellis", "convrot_trellis_var"):
        act_scale = (
            None if static_scale is None else torch.tensor(static_scale, dtype=torch.float32)
        )
        block_size = 64
        widths: tuple[int, ...] | None = None
        if kind == "convrot_trellis_var":
            lo = TrellisLayout.from_code_bits(block_size, 3.0).bytes_per_block
            hi = TrellisLayout.from_code_bits(block_size, 5.5).bytes_per_block
            mid = (((lo + hi) // 2) // 4) * 4
            widths = (lo, mid, hi)
        return make_trellis_2d(
            out_features,
            in_features,
            block_size=block_size,
            group_size=group_size,
            dtype=dtype,
            device=device,
            widths=widths,
            act_per_tensor_scale=act_scale,
            block_scale_range=(1, 200),
            seed=seed,
        )
    raise AssertionError(f"unknown weight kind {kind!r}")


# ---------------------------------------------------------------------------
# Lazy-import & CPU quantized rejection contracts
# ---------------------------------------------------------------------------


def test_ffn_import_is_lazy_and_rejects_cpu_quantized() -> None:
    """Verify dense CPU FFN works and CPU quantized FFN rejects without mutating buffers.

    Cold-process lazy-DTensor import isolation is verified in
    tests/triton/test_optional_dependencies.py.
    """
    torch.manual_seed(11)
    x = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    gu_dense = torch.randn(256, 64, dtype=torch.bfloat16) * 0.05
    down_dense = torch.randn(64, 128, dtype=torch.bfloat16) * 0.05
    out_dense = ffn(x, gu_dense, down_dense)
    assert out_dense.shape == (2, 5, 64)

    gu_i8 = ConvRotInt8Tensor.from_hp(gu_dense, group_size=64)
    down_i8 = ConvRotInt8Tensor.from_hp(down_dense, group_size=64)
    gu_tr = make_trellis_2d(256, 64, block_size=64, group_size=64, seed=12)
    down_tr = make_trellis_2d(64, 128, block_size=64, group_size=64, seed=13)
    for gu_w, down_w in ((gu_i8, down_i8), (gu_tr, down_tr), (gu_tr, down_i8)):
        out_buf = torch.full((2, 5, 64), -7.0, dtype=torch.bfloat16)
        res_buf = torch.full((2, 5, 64), 3.0, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            ffn(x, gu_w, down_w, residual=res_buf, out=out_buf)
        assert torch.all(out_buf == -7.0)
        assert torch.all(res_buf == 3.0)


# ---------------------------------------------------------------------------
# CPU Dense FFN & autograd contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "activation", "with_bias", "chunk_rows"),
    [
        (torch.bfloat16, Activation.swiglu(), False, None),
        (torch.bfloat16, Activation.swiglu(up_first=True), True, 3),
        (torch.bfloat16, Activation.gelu_tanh(), True, None),
        (torch.bfloat16, Activation.relu2(input_softcap=16.0), False, 3),
        (torch.float16, Activation.swiglu(), True, 3),
        (torch.float16, Activation.gelu_tanh(input_softcap=16.0), False, None),
        (torch.float16, Activation.relu2(), True, 3),
        (torch.float32, Activation.swiglu(up_first=True), False, None),
        (torch.float32, Activation.gelu_tanh(input_softcap=16.0), True, 3),
        (torch.float32, Activation.relu2(input_softcap=16.0), True, None),
        (torch.float64, Activation.swiglu(), True, None),
        (torch.float64, Activation.relu2(), False, 3),
    ],
)
def test_cpu_dense_ffn_matches_reference(
    dtype: torch.dtype,
    activation: Activation,
    with_bias: bool,
    chunk_rows: int | None,
) -> None:
    torch.manual_seed(201)
    hidden, intermediate, out_features = 32, 48, 24
    gu_rows = 2 * intermediate if activation.is_gated else intermediate
    x = torch.randn(2, 5, hidden, dtype=dtype)
    gu = torch.randn(gu_rows, hidden, dtype=dtype) * 0.1
    down = torch.randn(out_features, intermediate, dtype=dtype) * 0.1
    gu_bias = torch.randn(gu_rows, dtype=dtype) * 0.05 if with_bias else None
    down_bias = torch.randn(out_features, dtype=dtype) * 0.05 if with_bias else None

    actual = ffn(
        x,
        gu,
        down,
        gate_up_bias=gu_bias,
        down_bias=down_bias,
        activation=activation,
        chunk_rows=chunk_rows,
    )
    expected = _reference_ffn(
        x,
        gu,
        down,
        gate_up_bias=gu_bias,
        down_bias=down_bias,
        activation=activation,
    )
    tol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-5
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    ("chunk_rows", "mode", "out_mode"),
    [
        (None, "none", "none"),
        (3, "none", "contiguous_dst"),
        (None, "none", "strided_dst"),
        (None, "ungated", "residual"),
        (3, "ungated", "none"),
        (None, "direct_gate", "contiguous_dst"),
        (3, "direct_gate", "residual"),
        (None, "broadcast_gate", "strided_dst"),
        (3, "indexed", "residual"),
        (None, "indexed", "strided_dst"),
    ],
)
def test_cpu_dense_ffn_residual_and_out_contracts(
    chunk_rows: int | None,
    mode: str,
    out_mode: str,
) -> None:
    torch.manual_seed(202)
    x = torch.randn(2, 4, 32, dtype=torch.float32)
    gu = torch.randn(64, 32, dtype=torch.float32) * 0.1
    down = torch.randn(24, 32, dtype=torch.float32) * 0.1
    residual = None if mode == "none" else torch.randn(2, 4, 24, dtype=torch.float32)
    residual_orig = None if residual is None else residual.clone()

    residual_gate: torch.Tensor | None = None
    residual_gate_indices: torch.Tensor | None = None
    python_indexing = True
    if mode == "direct_gate":
        residual_gate = torch.randn(24, dtype=torch.float32)
    elif mode == "broadcast_gate":
        residual_gate = torch.randn(1, 4, 24, dtype=torch.float32)
    elif mode == "indexed":
        residual_gate = torch.randn(3, 24, dtype=torch.float32)
        residual_gate_indices = torch.tensor([-1, 0, 2, -2, 1, 0, -3, 2], dtype=torch.int64)
        python_indexing = True

    backing: torch.Tensor | None = None
    out: torch.Tensor | None = None
    if out_mode == "residual":
        out = residual
    elif out_mode == "contiguous_dst":
        out = torch.empty(2, 4, 24, dtype=torch.float32)
    elif out_mode == "strided_dst":
        backing = torch.full((2, 4, 48), -77.0, dtype=torch.float32)
        out = backing[..., ::2]

    expected = _reference_ffn(
        x,
        gu,
        down,
        residual=residual_orig,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
    )
    actual = ffn(
        x,
        gu,
        down,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        chunk_rows=chunk_rows,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    if out is not None:
        assert actual is out
    if residual is not None and out is not residual:
        assert residual_orig is not None
        torch.testing.assert_close(residual, residual_orig, rtol=0, atol=0)
    if backing is not None:
        assert torch.all(backing[..., 1::2] == -77.0)


@pytest.mark.parametrize("chunk_rows", [None, 3])
@pytest.mark.parametrize("with_residual", [False, True])
def test_cpu_dense_ffn_autograd(chunk_rows: int | None, with_residual: bool) -> None:
    torch.manual_seed(203)
    x = torch.randn(2, 4, 16, dtype=torch.float64, requires_grad=True)
    gu = (torch.randn(32, 16, dtype=torch.float64) * 0.1).requires_grad_(True)
    down = (torch.randn(12, 16, dtype=torch.float64) * 0.1).requires_grad_(True)
    gu_b = torch.randn(32, dtype=torch.float64, requires_grad=True)
    down_b = torch.randn(12, dtype=torch.float64, requires_grad=True)
    res = torch.randn(2, 4, 12, dtype=torch.float64, requires_grad=True) if with_residual else None
    gate = torch.randn(12, dtype=torch.float64, requires_grad=True) if with_residual else None

    out = ffn(
        x,
        gu,
        down,
        gate_up_bias=gu_b,
        down_bias=down_b,
        residual=res,
        residual_gate=gate,
        chunk_rows=chunk_rows,
    )
    loss = out.square().sum()
    loss.backward()
    actual_grads = [t.grad.clone() for t in (x, gu, down, gu_b, down_b, res, gate) if t is not None]

    for t in (x, gu, down, gu_b, down_b, res, gate):
        if t is not None:
            t.grad = None
    ref_out = _reference_ffn(
        x,
        gu,
        down,
        gate_up_bias=gu_b,
        down_bias=down_b,
        residual=res,
        residual_gate=gate,
    )
    ref_out.square().sum().backward()
    expected_grads = [
        t.grad.clone() for t in (x, gu, down, gu_b, down_b, res, gate) if t is not None
    ]
    for actual_g, expected_g in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_g, expected_g, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("shape", [(0, 64), (2, 0, 64), (4, 64)])
def test_cpu_empty_ffn_returns_empty_without_launching(shape: tuple[int, ...]) -> None:
    out_features = 0 if shape == (4, 64) else 32
    x = torch.empty(shape, dtype=torch.bfloat16)
    gu = torch.empty(128, 64, dtype=torch.bfloat16)
    down = torch.empty(out_features, 64, dtype=torch.bfloat16)
    out = ffn(x, gu, down)
    assert out.shape == (*shape[:-1], out_features)
    assert out.dtype is torch.bfloat16
    dst = torch.empty((*shape[:-1], out_features), dtype=torch.bfloat16)
    assert ffn(x, gu, down, out=dst) is dst


# ---------------------------------------------------------------------------
# GPU Quantized & Mixed FFN indexed-gate contracts
# ---------------------------------------------------------------------------


@_gpu
@_int8_gpu
@_trellis_w8a8
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("gu_kind", "down_kind", "activation"),
    [
        ("convrot_int8", "convrot_int8", Activation.swiglu()),
        ("convrot_int8", "convrot_int8", Activation.relu2()),
        ("convrot_trellis", "convrot_trellis", Activation.swiglu()),
        ("convrot_trellis", "convrot_trellis", Activation.gelu_tanh()),
        ("convrot_trellis_var", "convrot_trellis_var", Activation.swiglu(up_first=True)),
        ("convrot_trellis_var", "convrot_trellis_var", Activation.relu2()),
        ("convrot_trellis", "convrot_int8", Activation.swiglu(up_first=True)),
        ("convrot_int8", "dense", Activation.gelu_tanh()),
        ("dense", "convrot_trellis", Activation.swiglu()),
    ],
)
def test_gpu_quantized_and_mixed_ffn_with_indexed_gate_matches_reference(
    gu_kind: str,
    down_kind: str,
    activation: Activation,
) -> None:
    hidden, intermediate, out_features = 64, 64, 32
    gu_rows = 2 * intermediate if activation.is_gated else intermediate
    dtype = torch.bfloat16
    device = torch.device("cuda")
    torch.manual_seed(301)
    x = torch.randn(2, 3, hidden, device=device, dtype=dtype) * 0.2
    gu = _make_weight(gu_kind, gu_rows, hidden, dtype=dtype, device=device, seed=302)
    down = _make_weight(down_kind, out_features, intermediate, dtype=dtype, device=device, seed=303)
    gu_bias = torch.randn(gu_rows, device=device, dtype=dtype) * 0.02
    down_bias = torch.randn(out_features, device=device, dtype=dtype) * 0.02
    residual = torch.randn(2, 3, out_features, device=device, dtype=dtype) * 0.1
    gate = torch.randn(2, out_features, device=device, dtype=dtype) * 0.5
    indices = torch.tensor([0, 1, 0, 1, 1, 0], device=device, dtype=torch.int64)

    with torch.no_grad():
        actual = ffn(
            x,
            gu,
            down,
            gate_up_bias=gu_bias,
            down_bias=down_bias,
            activation=activation,
            residual=residual,
            residual_gate=gate,
            residual_gate_indices=indices,
        )
        expected = _reference_ffn(
            x,
            gu,
            down,
            gate_up_bias=gu_bias,
            down_bias=down_bias,
            activation=activation,
            residual=residual,
            residual_gate=gate,
            residual_gate_indices=indices,
        )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# Probe-free meta & FakeTensorMode contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("device", "gu_kind", "down_kind"),
    [
        ("meta", "dense", "dense"),
        ("meta", "convrot_int8", "convrot_int8"),
        ("meta", "convrot_trellis", "convrot_trellis"),
        ("meta", "convrot_trellis", "convrot_int8"),
        ("cpu", "dense", "dense"),
        ("cuda", "dense", "dense"),
        ("cuda", "convrot_int8", "convrot_int8"),
        ("cuda", "convrot_trellis", "convrot_trellis"),
        ("cuda", "convrot_trellis", "convrot_int8"),
    ],
)
def test_meta_and_fake_tensor_are_probe_free(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    gu_kind: str,
    down_kind: str,
) -> None:
    hidden, intermediate, out_features = 64, 64, 32
    gu_cpu = _make_weight(
        gu_kind, 2 * intermediate, hidden, dtype=torch.bfloat16, device="cpu", seed=401
    )
    down_cpu = _make_weight(
        down_kind, out_features, intermediate, dtype=torch.bfloat16, device="cpu", seed=402
    )

    guard = forbid_device_probes(monkeypatch, "meta/FakeTensor ffn probed device")

    with forbid_triton_driver():
        if device == "meta":
            x = torch.empty(
                2,
                5,
                hidden,
                dtype=torch.bfloat16,
                device="meta",
                requires_grad=(gu_kind == "dense"),
            )
            gu = gu_cpu.to("meta")
            down = down_cpu.to("meta")
            out = ffn(x, gu, down)
            assert out.device.type == "meta"
            assert out.shape == (2, 5, out_features)
            assert out.dtype is torch.bfloat16
            assert out.requires_grad is (gu_kind == "dense")
        else:
            with FakeTensorMode() as fake_mode:
                x = torch.empty(2, 5, hidden, dtype=torch.bfloat16, device=device)
                gu = fake_mode.from_tensor(gu_cpu).to(device)
                down = fake_mode.from_tensor(down_cpu).to(device)
                dst = torch.empty(2, 5, out_features, dtype=torch.bfloat16, device=device)
                out = ffn(x, gu, down)
                assert out.shape == (2, 5, out_features)
                assert out.device.type == device
                assert ffn(x, gu, down, out=dst) is dst
    assert guard.call_count == 0


# ---------------------------------------------------------------------------
# Boundary validation & no-mutation-on-error contracts
# ---------------------------------------------------------------------------


def test_validation_errors_and_no_mutation_on_failure() -> None:
    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    gu = _make_weight("convrot_int8", 128, 64, dtype=torch.bfloat16, device="cpu", seed=501)
    down = _make_weight("convrot_int8", 32, 64, dtype=torch.bfloat16, device="cpu", seed=502)

    with pytest.raises(TypeError, match="unquantized tensor or PreparedActivation input"):
        ffn(gu, gu, down)
    with pytest.raises(ValueError, match="non-scalar floating-point"):
        ffn(torch.tensor(1.0, dtype=torch.bfloat16), gu, down)
    with pytest.raises(ValueError, match="non-scalar floating-point"):
        ffn(torch.ones(2, 64, dtype=torch.int32), gu, down)
    with pytest.raises(TypeError, match="activation must be an Activation"):
        ffn(x, gu, down, activation="relu")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="activation must be an Activation"):
        ffn(x, gu, down, activation=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="up_first"):
        Activation.swiglu(up_first=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="chunk_rows"):
        ffn(x, gu, down, chunk_rows=0)
    with pytest.raises(ValueError, match="chunk_rows"):
        ffn(x, gu, down, chunk_rows=True)
    with pytest.raises(ValueError, match="2-D"):
        ffn(x, torch.randn(2, 128, 64, dtype=torch.bfloat16), down)
    with pytest.raises(NotImplementedError, match="transposed"):
        ffn(x, gu.t(), down)
    with pytest.raises(ValueError, match="features"):
        ffn(torch.randn(2, 32, dtype=torch.bfloat16), gu, down)
    with pytest.raises(ValueError, match="gate_up_weight"):
        ffn(x, gu, down, activation=Activation.gelu_tanh())
    with pytest.raises(ValueError, match="gate_up_weight"):
        ffn(x, gu, down, activation=Activation.relu2())
    with pytest.raises(ValueError, match="logical dtype"):
        ffn(x.float(), gu, down)
    with pytest.raises(ValueError, match="gate_up bias"):
        ffn(x, gu, down, gate_up_bias=torch.zeros(64, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="residual_gate requires residual"):
        ffn(x, gu, down, residual_gate=torch.ones(32, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="residual_gate_indices requires residual_gate"):
        ffn(
            x,
            gu,
            down,
            residual=torch.zeros(2, 4, 32, dtype=torch.bfloat16),
            residual_gate_indices=torch.zeros(8, dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="broadcastable"):
        ffn(
            x,
            gu,
            down,
            residual=torch.zeros(2, 4, 32, dtype=torch.bfloat16),
            residual_gate=torch.ones(5, 32, dtype=torch.bfloat16),
        )

    # Unsupported quantized format.
    class _UnsupportedQuantizedWeight(QuantizedWeight):
        def __new__(cls):
            return torch.Tensor._make_wrapper_subclass(
                cls, (128, 64), dtype=torch.bfloat16, requires_grad=False
            )

    unsupported_w = _UnsupportedQuantizedWeight()
    with pytest.raises(TypeError, match="does not support quantized"):
        ffn(x, unsupported_w, down)


def test_validation_no_mutation_and_no_autocast_on_failure() -> None:
    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    gu = _make_weight("convrot_int8", 128, 64, dtype=torch.bfloat16, device="cpu", seed=503)
    down = _make_weight("convrot_int8", 32, 64, dtype=torch.bfloat16, device="cpu", seed=504)

    # Quantized autograd rejected without mutating out.
    out = torch.full((2, 4, 32), -9.0, dtype=torch.bfloat16)
    x_grad = x.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="inference-only"):
        ffn(x_grad, gu, down, out=out)
    assert torch.all(out == -9.0)

    # Dense out= with autograd rejected without mutating out.
    dense_gu = torch.randn(128, 64, dtype=torch.bfloat16, requires_grad=True)
    dense_down = torch.randn(32, 64, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="out="):
        ffn(x, dense_gu, dense_down, out=out)
    assert torch.all(out == -9.0)

    # Validation failure never casts input under autocast.
    x_fp32 = torch.randn(2, 4, 64, dtype=torch.float32)
    with (
        torch.autocast("cpu", dtype=torch.bfloat16),
        InputCastCounter(x_fp32) as casts,
        pytest.raises(ValueError, match="gate_up bias"),
    ):
        ffn(x_fp32, gu, down, gate_up_bias=torch.zeros(7, dtype=torch.bfloat16))
    assert casts.count == 0

    # CPU quantized rejection never mutates out/residual or casts under autocast.
    res = torch.full((2, 4, 32), 5.0, dtype=torch.bfloat16)
    with (
        torch.autocast("cpu", dtype=torch.bfloat16),
        InputCastCounter(x_fp32) as casts_cpu,
        pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"),
    ):
        ffn(x_fp32, gu, down, residual=res, out=out)
    assert casts_cpu.count == 0
    assert torch.all(out == -9.0)
    assert torch.all(res == 5.0)


# ---------------------------------------------------------------------------
# GPU ConvRot INT8 fast path contracts
# ---------------------------------------------------------------------------


@_gpu
@_int8_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("dtype", "activation", "static_scale", "chunk_rows"),
    [
        (torch.bfloat16, Activation.swiglu(), None, None),
        (torch.bfloat16, Activation.swiglu(up_first=True), 0.05, 64),
        (torch.bfloat16, Activation.gelu_tanh(), None, 64),
        (torch.bfloat16, Activation.relu2(), 0.05, None),
        (torch.float16, Activation.swiglu(), 0.05, 64),
        (torch.float16, Activation.swiglu(up_first=True), None, None),
        (torch.float16, Activation.gelu_tanh(), 0.05, None),
        (torch.float16, Activation.relu2(), None, 64),
    ],
)
def test_gpu_convrot_int8_ffn_matches_reference(
    dtype: torch.dtype,
    activation: Activation,
    static_scale: float | None,
    chunk_rows: int | None,
) -> None:
    hidden, intermediate, out_features = 256, 512, 192
    gu_rows = 2 * intermediate if activation.is_gated else intermediate
    torch.manual_seed(601)
    x = torch.randn(2, 65, hidden, device="cuda", dtype=dtype) * 0.2
    gu = _make_weight(
        "convrot_int8",
        gu_rows,
        hidden,
        dtype=dtype,
        device="cuda",
        seed=602,
        static_scale=static_scale,
    )
    down = _make_weight(
        "convrot_int8",
        out_features,
        intermediate,
        dtype=dtype,
        device="cuda",
        seed=603,
        # SwiGLU outputs are O(0.005..0.05) for x*0.2 & w*0.05; match down's static scale so
        # INT8 quantization uses realistic dynamic range instead of degenerate {-1, 0, 1} bins.
        static_scale=None if static_scale is None else 0.001,
    )
    gu_bias = torch.randn(gu_rows, device="cuda", dtype=torch.float32) * 0.02
    down_bias = torch.randn(out_features, device="cuda", dtype=dtype) * 0.02

    with torch.no_grad():
        actual = ffn(
            x,
            gu,
            down,
            gate_up_bias=gu_bias,
            down_bias=down_bias,
            activation=activation,
            chunk_rows=chunk_rows,
        )
        expected = _reference_ffn(
            x,
            gu,
            down,
            gate_up_bias=gu_bias,
            down_bias=down_bias,
            activation=activation,
        )
    rel_l2 = ((actual.float() - expected.float()).norm() / expected.float().norm()).item()
    assert rel_l2 < 1e-2


@_gpu
@_int8_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("gate_mode", "out_mode"),
    [
        ("none", "none"),
        ("none", "dst"),
        ("none", "strided_dst"),
        ("channel", "residual"),
        ("per_row", "none"),
        ("broadcast", "dst"),
        ("indexed_python", "residual"),
        ("indexed_raw", "strided_dst"),
    ],
)
def test_gpu_convrot_int8_ffn_residual_and_out_contracts(
    gate_mode: str,
    out_mode: str,
) -> None:
    torch.manual_seed(610)
    hidden, intermediate, out_features = 256, 256, 128
    x = torch.randn(2, 65, hidden, device="cuda", dtype=torch.bfloat16) * 0.2
    gu = _make_weight(
        "convrot_int8", 2 * intermediate, hidden, dtype=torch.bfloat16, device="cuda", seed=611
    )
    down = _make_weight(
        "convrot_int8", out_features, intermediate, dtype=torch.bfloat16, device="cuda", seed=612
    )
    residual = torch.randn(2, 65, out_features, device="cuda", dtype=torch.bfloat16) * 0.5
    residual_orig = residual.clone()

    residual_gate: torch.Tensor | None = None
    residual_gate_indices: torch.Tensor | None = None
    python_indexing = True
    if gate_mode == "channel":
        residual_gate = torch.randn(out_features, device="cuda", dtype=torch.bfloat16) * 0.5
    elif gate_mode == "per_row":
        residual_gate = torch.randn(2, 65, out_features, device="cuda", dtype=torch.bfloat16) * 0.5
    elif gate_mode == "broadcast":
        residual_gate = torch.randn(1, 65, out_features, device="cuda", dtype=torch.bfloat16) * 0.5
    elif gate_mode == "indexed_python":
        residual_gate = torch.randn(4, out_features, device="cuda", dtype=torch.bfloat16) * 0.5
        residual_gate_indices = torch.randint(-4, 4, (130,), device="cuda", dtype=torch.int64)
        python_indexing = True
    elif gate_mode == "indexed_raw":
        residual_gate = torch.randn(4, out_features, device="cuda", dtype=torch.bfloat16) * 0.5
        residual_gate_indices = torch.randint(0, 4, (130,), device="cuda", dtype=torch.int32)
        python_indexing = False

    backing: torch.Tensor | None = None
    out: torch.Tensor | None = None
    if out_mode == "residual":
        out = residual
    elif out_mode == "dst":
        out = torch.empty_like(residual)
    elif out_mode == "strided_dst":
        backing = torch.full((2, 65, 2 * out_features), -33.0, device="cuda", dtype=torch.bfloat16)
        out = backing[..., ::2]

    with torch.no_grad():
        expected = _reference_ffn(
            x,
            gu,
            down,
            residual=residual_orig,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
        )
        actual = ffn(
            x,
            gu,
            down,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
            out=out,
            chunk_rows=64,
        )

    rel_l2 = ((actual.float() - expected.float()).norm() / expected.float().norm()).item()
    assert rel_l2 < 1e-2
    if out is not None:
        assert actual.data_ptr() == out.data_ptr()
    if out is not residual:
        torch.testing.assert_close(residual, residual_orig, rtol=0, atol=0)
    if backing is not None:
        assert torch.all(backing[..., 1::2] == -33.0)


# ---------------------------------------------------------------------------
# GPU ConvRot Trellis & Mixed-Format FFN contracts
# ---------------------------------------------------------------------------


@_gpu
@_trellis_w8a8
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("kind", "activation"),
    [
        ("convrot_trellis", Activation.swiglu()),
        ("convrot_trellis_var", Activation.swiglu()),
        ("convrot_trellis_var", Activation.swiglu(up_first=True)),
        ("convrot_trellis", Activation.gelu_tanh()),
        ("convrot_trellis_var", Activation.relu2()),
    ],
)
def test_gpu_convrot_trellis_ffn_matches_reference(
    kind: str,
    activation: Activation,
) -> None:
    hidden, intermediate, out_features = 256, 256, 128
    gu_rows = 2 * intermediate if activation.is_gated else intermediate
    dtype = torch.bfloat16
    torch.manual_seed(801)
    x = torch.randn(2, 40, hidden, device="cuda", dtype=dtype) * 0.2
    gu = _make_weight(kind, gu_rows, hidden, dtype=dtype, device="cuda", seed=802)
    down = _make_weight(kind, out_features, intermediate, dtype=dtype, device="cuda", seed=803)
    gu_bias = torch.randn(gu_rows, device="cuda", dtype=dtype) * 0.02
    down_bias = torch.randn(out_features, device="cuda", dtype=dtype) * 0.02
    residual = torch.randn(2, 40, out_features, device="cuda", dtype=dtype) * 0.3

    with torch.no_grad():
        expected = _reference_ffn(
            x,
            gu,
            down,
            gate_up_bias=gu_bias,
            down_bias=down_bias,
            activation=activation,
            residual=residual.clone(),
        )
        actual = ffn(
            x,
            gu,
            down,
            gate_up_bias=gu_bias,
            down_bias=down_bias,
            activation=activation,
            residual=residual,
            out=residual,
            chunk_rows=32,
        )
    assert actual.data_ptr() == residual.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


@_gpu
@_trellis_w8a8
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("gu_kind", "down_kind"),
    [
        ("convrot_trellis", "convrot_int8"),
        ("convrot_int8", "convrot_trellis"),
        ("convrot_trellis", "dense"),
        ("dense", "convrot_int8"),
    ],
)
def test_gpu_mixed_format_ffn_matches_reference(gu_kind: str, down_kind: str) -> None:
    hidden, intermediate, out_features = 256, 256, 128
    dtype = torch.bfloat16
    torch.manual_seed(810)
    x = torch.randn(2, 24, hidden, device="cuda", dtype=dtype) * 0.2
    gu = _make_weight(gu_kind, 2 * intermediate, hidden, dtype=dtype, device="cuda", seed=811)
    down = _make_weight(down_kind, out_features, intermediate, dtype=dtype, device="cuda", seed=812)

    with torch.no_grad():
        expected = _reference_ffn(x, gu, down)
        actual = ffn(x, gu, down, chunk_rows=16)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# Autocast single-cast & SM70 portable compile fallback contracts
# ---------------------------------------------------------------------------


@_gpu
@_int8_gpu
@pytest.mark.gpu
def test_gpu_autocast_converts_input_once() -> None:
    torch.manual_seed(901)
    x_fp32 = torch.randn(16, 256, device="cuda", dtype=torch.float32) * 0.2
    gu = _make_weight("convrot_int8", 512, 256, dtype=torch.bfloat16, device="cuda", seed=902)
    down = _make_weight("convrot_int8", 128, 256, dtype=torch.bfloat16, device="cuda", seed=903)

    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16),
        InputCastCounter(x_fp32) as casts,
    ):
        actual = ffn(x_fp32, gu, down)
    assert casts.count == 1
    assert actual.dtype is torch.bfloat16
    with torch.no_grad():
        expected = ffn(x_fp32.to(torch.bfloat16), gu, down)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@_gpu
@pytest.mark.gpu
def test_sm70_rejects_convrot_int8_ffn_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if torch.version.hip is not None:
        pytest.skip("SM70 capability mock runs on NVIDIA CUDA builds")
    torch.manual_seed(910)
    x = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    gu = _make_weight("convrot_int8", 256, 128, dtype=torch.bfloat16, device="cuda", seed=911)
    down = _make_weight("convrot_int8", 64, 128, dtype=torch.bfloat16, device="cuda", seed=912)
    res = torch.full((8, 64), 3.0, device="cuda", dtype=torch.bfloat16)
    out = torch.full((8, 64), -11.0, device="cuda", dtype=torch.bfloat16)
    res_ver = res._version
    out_ver = out._version
    mock_cuda_target(monkeypatch, (7, 0))

    with torch.no_grad():
        with pytest.raises(ValueError, match="unavailable"):
            ffn(x, gu, down, residual=res, out=out)
        assert torch.all(res == 3.0)
        assert torch.all(out == -11.0)
        assert res._version == res_ver
        assert out._version == out_ver

        # PyTorch 2.15 Dynamo rejects tracing unittest.mock.Mock; use a plain callable for compile.
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (7, 0))
        torch.compiler.reset()
        compiled = torch.compile(
            lambda inp: ffn(inp, gu, down),
            backend="eager",
            fullgraph=True,
            dynamic=True,
        )
        with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="unavailable"):
            compiled(x)


# ---------------------------------------------------------------------------
# torch.compile (fullgraph + dynamic), opcheck, and CUDA Graph contracts
# ---------------------------------------------------------------------------


@_gpu
@_int8_gpu
@_trellis_w8a8
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("gu_kind", "down_kind", "expected_op"),
    [
        ("convrot_int8", "convrot_int8", "piper_kernels.convrot_int8_ffn.default"),
        ("convrot_trellis", "convrot_trellis", "piper_kernels.convrot_trellis_linear.default"),
        ("convrot_trellis", "convrot_int8", "piper_kernels.convrot_trellis_linear.default"),
    ],
)
def test_gpu_ffn_fullgraph_dynamic_compile_reuses_single_frame(
    gu_kind: str,
    down_kind: str,
    expected_op: str,
) -> None:
    hidden, intermediate, out_features = 256, 256, 128
    dtype = torch.bfloat16
    gu = _make_weight(gu_kind, 2 * intermediate, hidden, dtype=dtype, device="cuda", seed=920)
    down = _make_weight(down_kind, out_features, intermediate, dtype=dtype, device="cuda", seed=921)

    if gu_kind == down_kind:
        capture: TargetCapturePass | AotTargetCapture = TargetCapturePass()
        compiled = torch.compile(
            lambda inp: ffn(inp, gu, down),
            fullgraph=True,
            dynamic=True,
            options={"post_grad_custom_pre_pass": capture},
        )
    else:
        capture = AotTargetCapture()
        compiled = torch.compile(
            lambda inp: ffn(inp, gu, down),
            backend=capture.backend(),
            fullgraph=True,
            dynamic=True,
        )

    with torch.no_grad():
        for seq in (65, 130):
            x = torch.randn(1, seq, hidden, device="cuda", dtype=dtype) * 0.2
            actual = compiled(x)
            eager = ffn(x, gu, down)
            torch.testing.assert_close(actual, eager, rtol=1e-2, atol=1e-2)

    assert capture.calls == 1
    assert expected_op in capture.target_names


@_gpu
@_int8_gpu
@pytest.mark.gpu
def test_gpu_ffn_inplace_residual_compile_emits_update_op() -> None:
    hidden, intermediate = 256, 256
    dtype = torch.bfloat16
    gu = _make_weight(
        "convrot_int8", 2 * intermediate, hidden, dtype=dtype, device="cuda", seed=930
    )
    down = _make_weight("convrot_int8", hidden, intermediate, dtype=dtype, device="cuda", seed=931)
    gate = torch.randn(4, hidden, device="cuda", dtype=dtype) * 0.2

    capture = FunctionalTargetCapturePass()
    compiled = torch.compile(
        lambda inp, gi: ffn(
            inp,
            gu,
            down,
            residual=inp,
            residual_gate=gate,
            residual_gate_indices=gi,
            out=inp,
        ),
        fullgraph=True,
        dynamic=True,
        options={"post_grad_custom_pre_pass": capture},
    )

    with torch.no_grad():
        for seq in (65, 130):
            x = torch.randn(1, seq, hidden, device="cuda", dtype=dtype) * 0.2
            gi = torch.randint(0, 4, (seq,), device="cuda", dtype=torch.int64)
            expected = ffn(
                x.clone(),
                gu,
                down,
                residual=x.clone(),
                residual_gate=gate,
                residual_gate_indices=gi,
            )
            result = compiled(x, gi)
            assert result.data_ptr() == x.data_ptr()
            torch.testing.assert_close(x, expected, rtol=1e-2, atol=1e-2)

    assert capture.calls == 1
    assert "piper_kernels.convrot_int8_ffn_update_.default" in capture.target_names


@_gpu
@_int8_gpu
@pytest.mark.gpu
def test_gpu_ffn_custom_ops_pass_opcheck() -> None:
    hidden, intermediate = 256, 256
    dtype = torch.bfloat16
    gu = _make_weight(
        "convrot_int8", 2 * intermediate, hidden, dtype=dtype, device="cuda", seed=940
    )
    down = _make_weight("convrot_int8", hidden, intermediate, dtype=dtype, device="cuda", seed=941)
    x = torch.randn(1, 65, hidden, device="cuda", dtype=dtype) * 0.2
    gate = torch.randn(3, hidden, device="cuda", dtype=dtype) * 0.2
    indices = torch.randint(0, 3, (65,), device="cuda", dtype=torch.int32)

    # Trigger public registration of both plain and update custom ops via compile.
    counter = CompileCounterWithBackend("eager")
    with torch.no_grad():
        torch.compile(lambda inp: ffn(inp, gu, down), backend=counter, fullgraph=True)(x)
        torch.compile(
            lambda inp, gi: ffn(
                inp,
                gu,
                down,
                residual=inp,
                residual_gate=gate,
                residual_gate_indices=gi,
                out=inp,
            ),
            backend=counter,
            fullgraph=True,
        )(x.clone(), indices)

    assert isinstance(gu, ConvRotInt8Tensor)
    assert isinstance(down, ConvRotInt8Tensor)
    for up_first in (False, True):
        torch.library.opcheck(
            torch.ops.piper_kernels.convrot_int8_ffn.default,
            (
                x,
                gu.qdata,
                gu.scale,
                None,
                gu.group_size,
                down.qdata,
                down.scale,
                None,
                down.group_size,
                "swiglu",
                64,
                None,
                None,
                up_first,
            ),
        )
    torch.library.opcheck(
        torch.ops.piper_kernels.convrot_int8_ffn_update_.default,
        (
            x,
            gu.qdata,
            gu.scale,
            None,
            gu.group_size,
            down.qdata,
            down.scale,
            None,
            down.group_size,
            "swiglu",
            x.clone(),
            gate,
            indices,
            True,
            64,
            None,
            None,
            None,
            None,
            False,
        ),
    )


@_gpu
@_int8_gpu
@pytest.mark.gpu
def test_gpu_ffn_cuda_graph_capture_and_replay() -> None:
    hidden, intermediate = 256, 256
    dtype = torch.bfloat16
    gu = _make_weight(
        "convrot_int8", 2 * intermediate, hidden, dtype=dtype, device="cuda", seed=950
    )
    down = _make_weight("convrot_int8", hidden, intermediate, dtype=dtype, device="cuda", seed=951)
    gate = torch.randn(3, hidden, device="cuda", dtype=dtype) * 0.2
    indices = torch.randint(0, 3, (128,), device="cuda", dtype=torch.int32)

    static_in = torch.randn(1, 128, hidden, device="cuda", dtype=dtype) * 0.2
    static_res = torch.randn(1, 128, hidden, device="cuda", dtype=dtype) * 0.2

    with torch.no_grad():
        # Warmup outside capture.
        ffn(
            static_in,
            gu,
            down,
            residual=static_res.clone(),
            residual_gate=gate,
            residual_gate_indices=indices,
            out=static_res.clone(),
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = ffn(
                static_in,
                gu,
                down,
                residual=static_res,
                residual_gate=gate,
                residual_gate_indices=indices,
                out=static_res,
            )

        fresh_in = torch.randn_like(static_in) * 0.2
        fresh_res = torch.randn_like(static_res) * 0.2
        expected = ffn(
            fresh_in,
            gu,
            down,
            residual=fresh_res.clone(),
            residual_gate=gate,
            residual_gate_indices=indices,
        )
        static_in.copy_(fresh_in)
        static_res.copy_(fresh_res)
        graph.replay()
        torch.cuda.synchronize()
        assert static_out.data_ptr() == static_res.data_ptr()
        torch.testing.assert_close(static_out, expected, rtol=0, atol=0)


@_gpu
@_int8_gpu
@_trellis_w8a8
@pytest.mark.gpu
def test_gpu_mixed_int8_and_trellis_and_noncontiguous_inputs() -> None:
    torch.manual_seed(960)
    hidden, intermediate, out_features = 256, 256, 128
    dtype = torch.bfloat16
    x_backing = torch.randn(2, 33, 2 * hidden, device="cuda", dtype=dtype) * 0.2
    x = x_backing[..., ::2]
    res_backing = torch.randn(2, 33, 2 * out_features, device="cuda", dtype=dtype) * 0.3
    res = res_backing[..., ::2]
    assert not x.is_contiguous()
    assert not res.is_contiguous()

    gu_i8 = _make_weight(
        "convrot_int8", 2 * intermediate, hidden, dtype=dtype, device="cuda", seed=961
    )
    down_i8 = _make_weight(
        "convrot_int8", out_features, intermediate, dtype=dtype, device="cuda", seed=962
    )
    down_tr = _make_weight(
        "convrot_trellis", out_features, intermediate, dtype=dtype, device="cuda", seed=963
    )

    with torch.no_grad():
        actual_i8 = ffn(x, gu_i8, down_i8, residual=res)
        expected_i8 = _reference_ffn(x.contiguous(), gu_i8, down_i8, residual=res.contiguous())
        rel_i8 = (
            (actual_i8.float() - expected_i8.float()).norm() / expected_i8.float().norm()
        ).item()
        assert rel_i8 < 1e-2

        actual_mixed = ffn(x, gu_i8, down_tr, residual=res)
        expected_mixed = _reference_ffn(x.contiguous(), gu_i8, down_tr, residual=res.contiguous())
        rel_mixed = (
            (actual_mixed.float() - expected_mixed.float()).norm() / expected_mixed.float().norm()
        ).item()
        assert rel_mixed < 2e-2


@_gpu
@_int8_gpu
@pytest.mark.gpu
def test_gpu_validation_failure_does_not_mutate_out() -> None:
    hidden, intermediate = 256, 256
    dtype = torch.bfloat16
    x = torch.randn(1, 32, hidden, device="cuda", dtype=dtype)
    gu = _make_weight(
        "convrot_int8", 2 * intermediate, hidden, dtype=dtype, device="cuda", seed=970
    )
    down = _make_weight("convrot_int8", hidden, intermediate, dtype=dtype, device="cuda", seed=971)
    residual = torch.ones(1, 32, hidden, device="cuda", dtype=dtype)
    out = torch.full((1, 32, hidden), -42.0, device="cuda", dtype=dtype)
    bad_indices = torch.zeros(31, device="cuda", dtype=torch.int32)
    gate = torch.ones(2, hidden, device="cuda", dtype=dtype)

    with pytest.raises(ValueError, match="residual_gate_indices"):
        ffn(
            x,
            gu,
            down,
            residual=residual,
            residual_gate=gate,
            residual_gate_indices=bad_indices,
            out=out,
        )
    assert torch.all(out == -42.0)


@pytest.mark.parametrize("chunk_rows", [None, 1])
def test_aliased_out_protects_input_and_operands_cpu(chunk_rows: int | None) -> None:
    torch.manual_seed(980)
    gu = torch.randn(32, 16, dtype=torch.float32) * 0.2
    down = torch.randn(16, 16, dtype=torch.float32) * 0.2

    # Case 1: out is input while residual is a separate zero tensor.
    x = torch.randn(4, 16, dtype=torch.float32)
    residual = torch.zeros_like(x)
    expected = _reference_ffn(x, gu, down, residual=residual)
    x_buf = x.clone()
    actual = ffn(x_buf, gu, down, residual=residual, out=x_buf, chunk_rows=chunk_rows)
    assert actual is x_buf
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    # Case 2: out is a shifted overlapping view of input.
    buf = torch.randn(6, 16, dtype=torch.float32)
    expected_shifted = _reference_ffn(buf[:-1].clone(), gu, down)
    actual_shifted = ffn(buf[:-1], gu, down, out=buf[1:], chunk_rows=chunk_rows)
    assert actual_shifted.data_ptr() == buf[1:].data_ptr()
    torch.testing.assert_close(actual_shifted, expected_shifted, rtol=1e-5, atol=1e-5)

    # Case 3: out aliases residual_gate.
    x3 = torch.randn(4, 16, dtype=torch.float32)
    r3 = torch.randn(4, 16, dtype=torch.float32)
    gate3 = torch.randn(4, 16, dtype=torch.float32)
    expected_gate = _reference_ffn(x3, gu, down, residual=r3, residual_gate=gate3)
    gate3_buf = gate3.clone()
    actual_gate = ffn(
        x3, gu, down, residual=r3, residual_gate=gate3_buf, out=gate3_buf, chunk_rows=chunk_rows
    )
    assert actual_gate is gate3_buf
    torch.testing.assert_close(actual_gate, expected_gate, rtol=1e-5, atol=1e-5)


@_gpu
@_int8_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("compiled", [False, True])
def test_gpu_aliased_out_input_with_separate_residual(compiled: bool) -> None:
    torch.manual_seed(981)
    hidden, intermediate = 256, 256
    dtype = torch.bfloat16
    gu = _make_weight(
        "convrot_int8", 2 * intermediate, hidden, dtype=dtype, device="cuda", seed=982
    )
    down = _make_weight("convrot_int8", hidden, intermediate, dtype=dtype, device="cuda", seed=983)
    x = torch.randn(1, 32, hidden, device="cuda", dtype=dtype) * 0.2
    residual = torch.zeros_like(x)

    chunk_rows = None if compiled else 16
    with torch.no_grad():
        expected = ffn(x.clone(), gu, down, residual=residual.clone(), chunk_rows=chunk_rows)
        if compiled:
            fn = torch.compile(
                lambda inp, res: ffn(inp, gu, down, residual=res, out=inp.view_as(inp)),
                fullgraph=True,
                dynamic=True,
            )
            x_buf = x.clone()
            actual = fn(x_buf, residual)
        else:
            x_buf = x.clone()
            actual = ffn(x_buf, gu, down, residual=residual, out=x_buf, chunk_rows=chunk_rows)
    assert actual.data_ptr() == x_buf.data_ptr()
    assert expected.abs().max().item() > 0.0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("empty_kind", ["zero_rows", "zero_out_features"])
def test_cpu_dense_empty_ffn_preserves_autograd(empty_kind: str) -> None:
    rows = 0 if empty_kind == "zero_rows" else 3
    out_features = 12 if empty_kind == "zero_rows" else 0
    x = torch.randn(rows, 16, dtype=torch.float64, requires_grad=True)
    gu = torch.randn(32, 16, dtype=torch.float64, requires_grad=True)
    down = torch.randn(out_features, 16, dtype=torch.float64, requires_grad=True)
    gu_b = torch.randn(32, dtype=torch.float64, requires_grad=True)
    down_b = torch.randn(out_features, dtype=torch.float64, requires_grad=True)
    res = torch.randn(rows, out_features, dtype=torch.float64, requires_grad=True)
    gate = torch.randn(out_features, dtype=torch.float64, requires_grad=True)

    out = ffn(
        x,
        gu,
        down,
        gate_up_bias=gu_b,
        down_bias=down_b,
        residual=res,
        residual_gate=gate,
    )
    assert out.shape == (rows, out_features)
    assert out.requires_grad
    grads = torch.autograd.grad(out.sum(), (x, gu, down, gu_b, down_b, res, gate))
    for tensor, grad in zip((x, gu, down, gu_b, down_b, res, gate), grads, strict=True):
        assert grad.shape == tensor.shape
        assert torch.all(grad == 0)


@_gpu
@pytest.mark.gpu
def test_gpu_dense_chunked_residual_matches_unchunked() -> None:
    torch.manual_seed(984)
    x = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16)
    gu = torch.randn(64, 32, device="cuda", dtype=torch.bfloat16) * 0.1
    down = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16) * 0.1
    res = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(16, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        unchunked = ffn(x, gu, down, residual=res, residual_gate=gate)
        chunked = ffn(x, gu, down, residual=res, residual_gate=gate, chunk_rows=1)
    torch.testing.assert_close(chunked, unchunked, rtol=1e-2, atol=1e-2)


def test_ffn_rejects_dtensor_operands() -> None:
    if not dist.is_available():
        pytest.skip("requires torch.distributed")
    created_pg = not dist.is_initialized()
    if created_pg:
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=1)
    try:
        mesh = DeviceMesh("cpu", [0])
        dx = DTensor.from_local(torch.randn(2, 16), mesh, [Replicate()], run_check=False)
        gu = torch.randn(32, 16)
        down = torch.randn(16, 16)
        with pytest.raises(TypeError, match="plain local tensors"):
            ffn(dx, gu, down)
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize(
    "activation",
    [Activation.swiglu(), Activation.gelu_tanh(), Activation.relu2()],
)
def test_ffn_prepared_input_dense_cpu_matches_direct(activation: Activation) -> None:
    torch.manual_seed(985)
    in_features, inter_features, out_features = 64, 64, 64
    gu_out = inter_features * (2 if activation.is_gated else 1)
    gu = _make_weight("dense", gu_out, in_features, dtype=torch.bfloat16, device="cpu", seed=1)
    down = _make_weight(
        "dense", out_features, inter_features, dtype=torch.bfloat16, device="cpu", seed=2
    )
    x = torch.randn(3, 2, in_features, dtype=torch.bfloat16) * 0.25
    res = torch.randn(3, 2, out_features, dtype=torch.bfloat16) * 0.25
    prep = prepare_input(x, gu)

    expected = ffn(x, gu, down, activation=activation)
    actual = ffn(prep, gu, down, activation=activation)
    assert torch.equal(actual, expected)

    expected_res = ffn(
        x,
        gu,
        down,
        activation=activation,
        residual=res,
        chunk_rows=2,
    )
    actual_res = ffn(
        prep,
        gu,
        down,
        activation=activation,
        residual=res,
        chunk_rows=2,
    )
    assert torch.equal(actual_res, expected_res)


@_gpu
@_int8_gpu
@_trellis_w8a8
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("gu_kind", "down_kind", "activation"),
    [
        ("convrot_int8", "convrot_int8", Activation.swiglu()),
        ("convrot_int8", "convrot_int8", Activation.relu2()),
        ("convrot_trellis", "convrot_trellis", Activation.swiglu()),
        ("convrot_trellis", "convrot_trellis", Activation.gelu_tanh()),
        ("convrot_trellis_var", "convrot_int8", Activation.relu2()),
    ],
)
def test_ffn_prepared_input_quantized_gpu_matches_direct(
    gu_kind: str,
    down_kind: str,
    activation: Activation,
) -> None:
    torch.manual_seed(985)
    device = torch.device("cuda")
    in_features, inter_features, out_features = 64, 64, 64
    gu_out = inter_features * (2 if activation.is_gated else 1)
    gu = _make_weight(gu_kind, gu_out, in_features, dtype=torch.bfloat16, device=device, seed=1)
    down = _make_weight(
        down_kind, out_features, inter_features, dtype=torch.bfloat16, device=device, seed=2
    )
    x = torch.randn(3, 2, in_features, device=device, dtype=torch.bfloat16) * 0.25
    res = torch.randn(3, 2, out_features, device=device, dtype=torch.bfloat16) * 0.25
    with torch.no_grad():
        prep = prepare_input(x, gu)
        expected = ffn(x, gu, down, activation=activation)
        actual = ffn(prep, gu, down, activation=activation)
        assert torch.equal(actual, expected)

        expected_res = ffn(
            x,
            gu,
            down,
            activation=activation,
            residual=res,
            chunk_rows=2,
        )
        actual_res = ffn(
            prep,
            gu,
            down,
            activation=activation,
            residual=res,
            chunk_rows=2,
        )
        assert torch.equal(actual_res, expected_res)


def test_ffn_prepared_input_dense_autograd_aliasing_meta_and_validation() -> None:
    torch.manual_seed(986)
    in_features, inter_features, out_features = 64, 64, 64
    gu = torch.randn(2 * inter_features, in_features, dtype=torch.float64, requires_grad=True)
    down = torch.randn(out_features, inter_features, dtype=torch.float64, requires_grad=True)
    x = torch.randn(5, in_features, dtype=torch.float64, requires_grad=True)
    prep = prepare_input(x, gu)

    out_direct = ffn(x, gu, down, chunk_rows=2)
    out_prep = ffn(prep, gu, down, chunk_rows=2)
    torch.testing.assert_close(out_prep, out_direct)
    grads_direct = torch.autograd.grad(out_direct.sum(), (x, gu, down), retain_graph=True)
    grads_prep = torch.autograd.grad(out_prep.sum(), (x, gu, down))
    for g_a, g_b in zip(grads_prep, grads_direct, strict=True):
        torch.testing.assert_close(g_a, g_b)

    # Aliasing protection when out overlaps PreparedActivation storage.
    buf = torch.randn(5, in_features, dtype=torch.bfloat16)
    gu_bf = gu.detach().to(torch.bfloat16)
    down_bf = down.detach().to(torch.bfloat16)
    x_shift = buf[:-1]
    out_shift = buf[1:]
    prep_shift = prepare_input(x_shift, gu_bf)
    expected_shift = ffn(x_shift.clone(), gu_bf, down_bf, chunk_rows=2)
    actual_shift = ffn(prep_shift, gu_bf, down_bf, out=out_shift, chunk_rows=2)
    assert actual_shift is out_shift
    assert torch.equal(actual_shift, expected_shift)

    # Validation errors.
    w_i8 = _make_weight(
        "convrot_int8", 2 * inter_features, in_features, dtype=torch.bfloat16, device="cpu", seed=3
    )
    w_i8_down = _make_weight(
        "convrot_int8", out_features, inter_features, dtype=torch.bfloat16, device="cpu", seed=4
    )
    w_i8_16 = _make_weight(
        "convrot_int8",
        2 * inter_features,
        in_features,
        dtype=torch.bfloat16,
        device="cpu",
        seed=5,
        group_size=16,
    )
    x_bf = torch.randn(3, in_features, dtype=torch.bfloat16)
    prep_i8 = PreparedActivation(
        format="convrot_int8",
        data=torch.zeros(3, in_features, dtype=torch.int8),
        logical_dtype=torch.bfloat16,
        leading_shape=(3,),
        in_features=in_features,
        scale=torch.ones(3, dtype=torch.float32),
        group_size=64,
    )
    with pytest.raises(TypeError):
        ffn(x_bf, w_i8, w_i8_down, prepared_input=prep_i8)  # type: ignore[call-arg]
    bad_width = PreparedActivation(
        format="convrot_int8",
        data=torch.zeros(3, in_features + 16, dtype=torch.int8),
        logical_dtype=torch.bfloat16,
        leading_shape=(3,),
        in_features=in_features + 16,
        scale=torch.ones(3, dtype=torch.float32),
        group_size=64,
    )
    with pytest.raises(ValueError, match="features"):
        ffn(bad_width, w_i8, w_i8_down)
    with pytest.raises(ValueError, match="logical dtype"):
        ffn(
            prepare_input(x_bf, gu_bf),
            gu.detach().float(),
            down.detach().float(),
        )
    with pytest.raises(ValueError, match="incompatible"):
        ffn(prep_i8, w_i8_16, w_i8_down)

    # Meta and FakeTensorMode accept valid PreparedActivation directly.
    x_meta = torch.empty((2, in_features), device="meta", dtype=torch.bfloat16)
    gu_meta = torch.empty((2 * inter_features, in_features), device="meta", dtype=torch.bfloat16)
    down_meta = torch.empty((out_features, inter_features), device="meta", dtype=torch.bfloat16)
    prep_meta = prepare_input(x_meta, gu_meta)
    assert ffn(prep_meta, gu_meta, down_meta).shape == (2, out_features)
    with FakeTensorMode():
        fx = torch.empty((2, in_features), dtype=torch.bfloat16)
        fgu = torch.empty((2 * inter_features, in_features), dtype=torch.bfloat16)
        fdown = torch.empty((out_features, inter_features), dtype=torch.bfloat16)
        fprep = prepare_input(fx, fgu)
        assert ffn(fprep, fgu, fdown).shape == (2, out_features)


@_int8_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "activation",
    [Activation.swiglu(), Activation.gelu_tanh(), Activation.relu2()],
)
def test_gpu_convrot_int8_ffn_prepared_input_eager_compiled_and_launch_count(
    activation: Activation,
) -> None:
    torch.manual_seed(987)
    device = torch.device("cuda")
    in_features, inter_features, out_features = 256, 256, 256
    gu_out = inter_features * (2 if activation.is_gated else 1)
    gu = _make_weight(
        "convrot_int8",
        gu_out,
        in_features,
        dtype=torch.bfloat16,
        device=device,
        seed=11,
        group_size=256,
    )
    down = _make_weight(
        "convrot_int8",
        out_features,
        inter_features,
        dtype=torch.bfloat16,
        device=device,
        seed=12,
        group_size=256,
    )
    x = torch.randn(6, in_features, device=device, dtype=torch.bfloat16) * 0.25
    res = torch.randn(6, out_features, device=device, dtype=torch.bfloat16) * 0.25
    prep = prepare_input(x, gu)

    # Eager (chunked + unchunked + residual in-place) matches direct execution bit-for-bit.
    expected = ffn(x, gu, down, activation=activation, chunk_rows=4)
    actual = ffn(
        prep,
        gu,
        down,
        activation=activation,
        chunk_rows=4,
    )
    assert torch.equal(actual, expected)

    res_direct = res.clone()
    res_prep = res.clone()
    ffn(
        x,
        gu,
        down,
        activation=activation,
        residual=res_direct,
        out=res_direct,
    )
    ffn(
        prep,
        gu,
        down,
        activation=activation,
        residual=res_prep,
        out=res_prep,
    )
    assert torch.equal(res_prep, res_direct)

    # Confirm PreparedActivation eliminates the gate_up input preparation launch on GPU.
    def _count_prep_launches(fn: Callable[[], torch.Tensor]) -> int:
        with capture_triton_launches() as launched:
            fn()
        return len([n for n in launched if any(tok in n.lower() for tok in ("rotate", "quantize"))])

    direct_preps = _count_prep_launches(lambda: ffn(x, gu, down, activation=activation))
    reused_preps = _count_prep_launches(lambda: ffn(prep, gu, down, activation=activation))
    assert reused_preps == direct_preps - 1

    # Fullgraph dynamic torch.compile with PreparedActivation for plain and residual update ops.
    compile_backend = "inductor" if activation.name == "swiglu" else "aot_eager"

    @torch.compile(backend=compile_backend, fullgraph=True, dynamic=True)
    def compiled_plain(inp: torch.Tensor) -> torch.Tensor:
        p = prepare_input(inp, gu)
        return ffn(p, gu, down, activation=activation)

    @torch.compile(backend=compile_backend, fullgraph=True, dynamic=True)
    def compiled_res(inp: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        p = prepare_input(inp, gu)
        return ffn(p, gu, down, activation=activation, residual=base)

    for rows in (3, 9):
        xi = torch.randn(rows, in_features, device=device, dtype=torch.bfloat16) * 0.25
        bi = torch.randn(rows, out_features, device=device, dtype=torch.bfloat16) * 0.25
        assert torch.equal(compiled_plain(xi), ffn(xi, gu, down, activation=activation))
        assert torch.equal(
            compiled_res(xi, bi),
            ffn(xi, gu, down, activation=activation, residual=bi),
        )


@pytest.mark.parametrize("up_first", [False, True])
@pytest.mark.parametrize(
    ("gate_bound", "up_bound", "gate_alpha", "up_bias"),
    [
        (7.0, 7.0, 1.702, 1.0),
        (8.0, 5.0, 1.5, 0.5),
        (7.0, None, None, None),
        (None, None, 1.702, 1.0),
    ],
)
def test_cpu_dense_ffn_parameterized_swiglu_parity_and_autograd(
    up_first: bool,
    gate_bound: float | None,
    up_bound: float | None,
    gate_alpha: float | None,
    up_bias: float | None,
) -> None:
    torch.manual_seed(1702 + int(up_first))
    hidden, intermediate, out_features = 24, 32, 20
    # Large scale saturates clamped bounds and amplifies slope/bias differences.
    x = (torch.randn(2, 5, hidden, dtype=torch.float32) * 3.0).requires_grad_(True)
    gu = (torch.randn(2 * intermediate, hidden, dtype=torch.float32) * 0.8).requires_grad_(True)
    down = (torch.randn(out_features, intermediate, dtype=torch.float32) * 0.5).requires_grad_(True)
    gu_bias = (torch.randn(2 * intermediate, dtype=torch.float32) * 0.25).requires_grad_(True)
    down_bias = (torch.randn(out_features, dtype=torch.float32) * 0.25).requires_grad_(True)
    act = Activation.swiglu(
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )

    actual = ffn(x, gu, down, gate_up_bias=gu_bias, down_bias=down_bias, activation=act)
    refs = [t.detach().clone().requires_grad_(True) for t in (x, gu, down, gu_bias, down_bias)]
    expected = _reference_ffn(
        refs[0], refs[1], refs[2], gate_up_bias=refs[3], down_bias=refs[4], activation=act
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    plain = _reference_ffn(
        x.detach(),
        gu.detach(),
        down.detach(),
        gate_up_bias=gu_bias.detach(),
        down_bias=down_bias.detach(),
        activation=Activation.swiglu(up_first=up_first),
    )
    assert float((actual.detach() - plain).abs().max().item()) > 1.0

    grad_out = torch.randn_like(actual)
    actual.backward(grad_out)
    expected.backward(grad_out)
    for actual_t, ref_t in zip((x, gu, down, gu_bias, down_bias), refs, strict=True):
        assert actual_t.grad is not None
        assert ref_t.grad is not None
        torch.testing.assert_close(actual_t.grad, ref_t.grad, rtol=1e-5, atol=1e-5)


@_gpu
@_int8_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("up_first", [False, True])
def test_gpu_convrot_int8_ffn_parameterized_swiglu_unfused_and_linear_projections(
    dtype: torch.dtype,
    up_first: bool,
) -> None:
    from piper_kernels.ops import linear_projections  # noqa: PLC0415

    torch.manual_seed(1710 + int(up_first) + (0 if dtype is torch.bfloat16 else 100))
    device = torch.device("cuda")
    tol = (2e-2, 2e-2) if dtype is torch.bfloat16 else (1e-2, 1e-2)

    gu_small = _make_weight("convrot_int8", 384, 128, dtype=dtype, device="cuda", seed=1711)
    down_small = _make_weight("convrot_int8", 128, 192, dtype=dtype, device="cuda", seed=1712)
    gu_bias_s = torch.randn(384, device=device, dtype=dtype) * 0.2
    down_bias_s = torch.randn(128, device=device, dtype=dtype) * 0.2
    x_small = torch.randn(17, 128, device=device, dtype=dtype) * 3.0
    res_small = torch.randn(17, 128, device=device, dtype=dtype) * 0.25

    with torch.inference_mode():
        proj_s = F.linear(x_small, gu_small, gu_bias_s)
        for g_b, u_b, alpha, bias in (
            (7.0, 7.0, 1.702, 1.0),
            (7.0, None, None, None),
            (None, None, 1.5, 0.5),
        ):
            act = Activation.swiglu(
                up_first=up_first,
                gate_bound=g_b,
                up_bound=u_b,
                gate_alpha=alpha,
                up_bias=bias,
            )
            out_s = ffn(
                x_small,
                gu_small,
                down_small,
                gate_up_bias=gu_bias_s,
                down_bias=down_bias_s,
                residual=res_small,
                activation=act,
            )
            down_ref_s = int8_reference.linear(
                proj_s,
                down_small.qdata,
                down_small.scale,
                down_small.group_size,
                down_bias_s,
                activation_fn="swiglu",
                up_first=up_first,
                gate_bound=g_b,
                up_bound=u_b,
                gate_alpha=alpha,
                up_bias=bias,
            )
            ref_s = (res_small.float() + down_ref_s.float()).to(dtype)
            torch.testing.assert_close(out_s, ref_s, rtol=tol[0], atol=tol[1])

            (lp_out,) = linear_projections(
                proj_s,
                [(down_small, down_bias_s)],
                activation=act,
            )
            torch.testing.assert_close(lp_out, down_ref_s, rtol=tol[0], atol=tol[1])


@_gpu
@_int8_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("up_first", [False, True])
def test_gpu_convrot_int8_ffn_parameterized_swiglu_fused_epilogue(
    dtype: torch.dtype,
    up_first: bool,
) -> None:
    torch.manual_seed(1715 + int(up_first) + (0 if dtype is torch.bfloat16 else 100))
    device = torch.device("cuda")
    # Shape crosses fused-SwiGLU dispatch thresholds on gfx1201 (rows > 64, I % 128 == 0),
    # SM12x TMA (rows * ceil(I / 256) >= 128 * 72), and SM8x async-copy
    # (rows >= 256, rows * ceil(I / 128) >= 256 * 48), with non-tile-multiple tail rows.
    rows, in_features, inter_features, out_features = 1029, 256, 2560, 256
    gu_big = _make_weight(
        "convrot_int8", 2 * inter_features, in_features, dtype=dtype, device="cuda", seed=1713
    )
    down_big = _make_weight(
        "convrot_int8", out_features, inter_features, dtype=dtype, device="cuda", seed=1714
    )
    gu_bias_b = torch.randn(2 * inter_features, device=device, dtype=dtype) * 0.2
    down_bias_b = torch.randn(out_features, device=device, dtype=dtype) * 0.2
    x_big = torch.randn(rows, in_features, device=device, dtype=dtype) * 3.0

    expected_fused_kernel: str | None = None
    if exact_gfx1201_available():
        expected_fused_kernel = "int8_paired_gemm_amd_kernel"
    elif sm12x_available():
        expected_fused_kernel = "int8_tma_swiglu_gemm_nvidia_kernel"
    elif sm8x_available():
        expected_fused_kernel = "int8_async_copy_swiglu_gemm_nvidia_kernel"

    with torch.inference_mode():
        first_out: torch.Tensor | None = None
        for idx, (g_b, u_b, alpha, bias) in enumerate(
            (
                (7.0, 7.0, 1.702, 1.0),
                (8.0, 5.0, 1.5, 0.5),
                (7.0, None, None, None),
                (None, None, 1.702, 1.0),
            )
        ):
            act = Activation.swiglu(
                up_first=up_first,
                gate_bound=g_b,
                up_bound=u_b,
                gate_alpha=alpha,
                up_bias=bias,
            )
            with capture_triton_launches() as launched:
                out = ffn(
                    x_big,
                    gu_big,
                    down_big,
                    gate_up_bias=gu_bias_b,
                    down_bias=down_bias_b,
                    activation=act,
                )
            if idx == 0:
                first_out = out
            if expected_fused_kernel is not None:
                assert any(expected_fused_kernel in name for name in launched), (
                    f"expected fused parameterized SwiGLU GEMM epilogue "
                    f"({expected_fused_kernel}), saw: {launched}"
                )
            ref = _reference_ffn(
                x_big,
                gu_big,
                down_big,
                gate_up_bias=gu_bias_b,
                down_bias=down_bias_b,
                activation=act,
            )
            rel_l2 = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
            assert rel_l2 < 1e-2

        out_plain = ffn(
            x_big,
            gu_big,
            down_big,
            gate_up_bias=gu_bias_b,
            down_bias=down_bias_b,
            activation=Activation.swiglu(up_first=up_first),
        )
        assert first_out is not None
        assert float((first_out.float() - out_plain.float()).abs().max().item()) > 0.5


@_gpu
@_int8_gpu
@_trellis_w8a8
@pytest.mark.gpu
def test_gpu_parameterized_swiglu_ffn_trellis_compile_opcheck_and_graph() -> None:
    torch.manual_seed(1720)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    gu_i8 = _make_weight("convrot_int8", 512, 256, dtype=dtype, device="cuda", seed=1721)
    down_i8 = _make_weight("convrot_int8", 256, 256, dtype=dtype, device="cuda", seed=1722)
    gu_tr = _make_weight("convrot_trellis", 512, 256, dtype=dtype, device="cuda", seed=1723)
    down_tr = _make_weight("convrot_trellis", 256, 256, dtype=dtype, device="cuda", seed=1724)
    gpt_oss = Activation.swiglu(gate_bound=7.0, up_bound=7.0, gate_alpha=1.702, up_bias=1.0)

    with torch.inference_mode():
        # ConvRot Trellis + mixed INT8/Trellis parity with parameterized SwiGLU.
        x_tr = torch.randn(32, 256, device=device, dtype=dtype) * 2.5
        for gu_w, down_w in ((gu_tr, down_tr), (gu_i8, down_tr), (gu_tr, down_i8)):
            actual = ffn(x_tr, gu_w, down_w, activation=gpt_oss)
            expected = _reference_ffn(x_tr, gu_w, down_w, activation=gpt_oss)
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

        # Fullgraph dynamic compile stays at 1 frame for both plain & parameterized SwiGLU.
        for use_params in (False, True):
            counter = CompileCounterWithBackend("inductor" if use_params else "aot_eager")

            if use_params:

                @torch.compile(backend=counter, fullgraph=True, dynamic=True)
                def compiled_fn(inp: torch.Tensor) -> torch.Tensor:
                    return ffn(
                        inp,
                        gu_i8,
                        down_i8,
                        activation=gpt_oss,
                    )

                ref_act = gpt_oss
            else:

                @torch.compile(backend=counter, fullgraph=True, dynamic=True)
                def compiled_fn(inp: torch.Tensor) -> torch.Tensor:
                    return ffn(inp, gu_i8, down_i8, activation=Activation.swiglu())

                ref_act = Activation.swiglu()

            for rows in (5, 19, 144):
                xi = torch.randn(rows, 256, device=device, dtype=dtype) * 2.5
                torch.testing.assert_close(
                    compiled_fn(xi),
                    ffn(xi, gu_i8, down_i8, activation=ref_act),
                    rtol=0,
                    atol=0,
                )
            assert counter.frame_count == 1

        @torch.compile(backend="eager", fullgraph=True, dynamic=True)
        def compiled_ffn_params(
            inp: torch.Tensor, g_b: float, u_b: float, alpha: float, bias: float
        ) -> torch.Tensor:
            return ffn(
                inp,
                gu_i8,
                down_i8,
                activation=Activation.swiglu(
                    gate_bound=g_b,
                    up_bound=u_b,
                    gate_alpha=alpha,
                    up_bias=bias,
                ),
            )

        for rows, g_b, u_b, alpha, bias in (
            (5, 7.0, 7.0, 1.702, 1.0),
            (19, 8.0, 6.0, 1.5, 0.5),
            (144, 5.5, 9.0, 2.0, -0.25),
        ):
            xi = torch.randn(rows, 256, device=device, dtype=dtype) * 2.5
            torch.testing.assert_close(
                compiled_ffn_params(xi, g_b, u_b, alpha, bias),
                ffn(
                    xi,
                    gu_i8,
                    down_i8,
                    activation=Activation.swiglu(
                        gate_bound=g_b,
                        up_bound=u_b,
                        gate_alpha=alpha,
                        up_bias=bias,
                    ),
                ),
                rtol=0,
                atol=0,
            )

        # opcheck on convrot_int8_ffn (raw & prepared) and convrot_int8_prepare_input.
        x_op = torch.randn(8, 256, device=device, dtype=dtype) * 2.0
        prep_op = prepare_input(x_op, gu_i8)
        assert prep_op.scale is not None
        for op_inp, op_scale, op_dt in (
            (x_op, None, None),
            (prep_op.data, prep_op.scale, dtype),
        ):
            torch.library.opcheck(
                torch.ops.piper_kernels.convrot_int8_ffn,
                (
                    op_inp,
                    gu_i8.qdata,
                    gu_i8.scale,
                    None,
                    gu_i8.group_size,
                    down_i8.qdata,
                    down_i8.scale,
                    None,
                    down_i8.group_size,
                    "swiglu",
                    64,
                    None,
                    None,
                    False,
                    op_scale,
                    [7.0, 7.0, 1.702, 1.0],
                    op_dt,
                ),
            )
        torch.library.opcheck(
            torch.ops.piper_kernels.convrot_int8_prepare_input,
            (
                torch.randn(8, 512, device=device, dtype=dtype) * 2.0,
                64,
                "swiglu",
                None,
                False,
                [7.0, 7.0, 1.702, 1.0],
            ),
        )

        # CUDA / HIP graph capture and replay.
        static_in = torch.randn(128, 256, device=device, dtype=dtype) * 2.5
        static_res = torch.randn(128, 256, device=device, dtype=dtype) * 0.25
        ffn(
            static_in,
            gu_i8,
            down_i8,
            residual=static_res.clone(),
            out=static_res.clone(),
            activation=gpt_oss,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = ffn(
                static_in,
                gu_i8,
                down_i8,
                residual=static_res,
                out=static_res,
                activation=gpt_oss,
            )
        fresh_in = torch.randn_like(static_in) * 2.5
        fresh_res = torch.randn_like(static_res) * 0.25
        expected_g = ffn(
            fresh_in,
            gu_i8,
            down_i8,
            residual=fresh_res.clone(),
            activation=gpt_oss,
        )
        static_in.copy_(fresh_in)
        static_res.copy_(fresh_res)
        graph.replay()
        torch.cuda.synchronize()
        assert static_out.data_ptr() == static_res.data_ptr()
        torch.testing.assert_close(static_out, expected_g, rtol=0, atol=0)


@pytest.mark.parametrize(
    "activation",
    [
        Activation.relu2(),
        Activation.relu2(input_softcap=16.0),
        Activation.gelu_tanh(input_softcap=16.0),
    ],
)
def test_cpu_dense_ffn_relu2_and_input_softcap_autograd(activation: Activation) -> None:
    torch.manual_seed(1730)
    hidden, intermediate, out_features = 24, 32, 20
    # Large input scale ensures softcap saturation is strongly exercised.
    x = (torch.randn(2, 5, hidden, dtype=torch.float32) * 8.0).requires_grad_(True)
    gu = (torch.randn(intermediate, hidden, dtype=torch.float32) * 0.8).requires_grad_(True)
    down = (torch.randn(out_features, intermediate, dtype=torch.float32) * 0.5).requires_grad_(True)
    gu_bias = (torch.randn(intermediate, dtype=torch.float32) * 0.25).requires_grad_(True)
    down_bias = (torch.randn(out_features, dtype=torch.float32) * 0.25).requires_grad_(True)

    actual = ffn(x, gu, down, gate_up_bias=gu_bias, down_bias=down_bias, activation=activation)
    refs = [t.detach().clone().requires_grad_(True) for t in (x, gu, down, gu_bias, down_bias)]
    expected = _reference_ffn(
        refs[0], refs[1], refs[2], gate_up_bias=refs[3], down_bias=refs[4], activation=activation
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    if activation._input_softcap is not None:
        uncapped = _reference_ffn(
            x.detach(),
            gu.detach(),
            down.detach(),
            gate_up_bias=gu_bias.detach(),
            down_bias=down_bias.detach(),
            activation=getattr(Activation, activation.name)(),
        )
        assert float((actual.detach() - uncapped).abs().max().item()) > 10.0

    grad_out = torch.randn_like(actual)
    actual.backward(grad_out)
    expected.backward(grad_out)
    for actual_t, ref_t in zip((x, gu, down, gu_bias, down_bias), refs, strict=True):
        assert actual_t.grad is not None
        assert ref_t.grad is not None
        torch.testing.assert_close(actual_t.grad, ref_t.grad, rtol=1e-5, atol=1e-5)


@_gpu
@_int8_gpu
@_trellis_w8a8
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gpu_relu2_and_input_softcap_ffn_linear_compile_opcheck_and_graph(  # noqa: PLR0915
    dtype: torch.dtype,
) -> None:
    from piper_kernels.ops import linear_projections  # noqa: PLC0415

    torch.manual_seed(1740 + (0 if dtype is torch.bfloat16 else 100))
    device = torch.device("cuda")

    gu_i8 = _make_weight("convrot_int8", 256, 256, dtype=dtype, device="cuda", seed=1741)
    down_i8 = _make_weight("convrot_int8", 128, 256, dtype=dtype, device="cuda", seed=1742)
    gu_tr = _make_weight("convrot_trellis", 256, 256, dtype=dtype, device="cuda", seed=1743)
    down_tr = _make_weight("convrot_trellis", 128, 256, dtype=dtype, device="cuda", seed=1744)
    gu_bias = torch.randn(256, device=device, dtype=dtype) * 0.2
    down_bias = torch.randn(128, device=device, dtype=dtype) * 0.2
    # Large input scale ensures pre-activation values exceed softcap=16.0.
    x = torch.randn(19, 256, device=device, dtype=dtype) * 8.0
    res = torch.randn(19, 128, device=device, dtype=dtype) * 0.25

    acts = (
        Activation.relu2(),
        Activation.relu2(input_softcap=16.0),
        Activation.gelu_tanh(input_softcap=16.0),
    )

    with torch.inference_mode():
        proj_i8 = F.linear(x, gu_i8, gu_bias)
        for act in acts:
            for gu_w, down_w in ((gu_i8, down_i8), (gu_tr, down_tr), (gu_tr, down_i8)):
                actual = ffn(
                    x,
                    gu_w,
                    down_w,
                    gate_up_bias=gu_bias,
                    down_bias=down_bias,
                    residual=res,
                    activation=act,
                )
                expected = _reference_ffn(
                    x,
                    gu_w,
                    down_w,
                    gate_up_bias=gu_bias,
                    down_bias=down_bias,
                    residual=res,
                    activation=act,
                )
                rel_l2 = (
                    (actual.float() - expected.float()).norm() / expected.float().norm()
                ).item()
                assert rel_l2 < 1e-2

            (lp_out,) = linear_projections(proj_i8, [(down_i8, down_bias)], activation=act)
            lp_ref = int8_reference.linear(
                proj_i8,
                down_i8.qdata,
                down_i8.scale,
                down_i8.group_size,
                down_bias,
                activation_fn=act.name,
                input_softcap=act._input_softcap_opt,
            )
            lp_rel_l2 = ((lp_out.float() - lp_ref.float()).norm() / lp_ref.float().norm()).item()
            assert lp_rel_l2 < 1e-2

        # Verify softcap makes a substantial difference vs uncapped relu2 on large inputs.
        out_uncapped = ffn(x, gu_i8, down_i8, activation=Activation.relu2())
        out_capped = ffn(x, gu_i8, down_i8, activation=Activation.relu2(input_softcap=16.0))
        assert float((out_uncapped.float() - out_capped.float()).abs().max().item()) > 1.0

        # Verify large input_softcap preserves small/unit inputs (no FP32 tanh cancellation to 0).
        x_unit = torch.randn(16, 256, device=device, dtype=dtype)
        proj_unit = F.linear(x_unit, gu_i8, gu_bias)
        for factory in (Activation.relu2, Activation.gelu_tanh):
            uncapped_ffn = ffn(x_unit, gu_i8, down_i8, activation=factory())
            huge_cap_ffn = ffn(x_unit, gu_i8, down_i8, activation=factory(input_softcap=1e8))
            torch.testing.assert_close(huge_cap_ffn, uncapped_ffn, rtol=1e-2, atol=1e-2)
            (uncapped_lp,) = linear_projections(
                proj_unit,
                [(down_i8, down_bias)],
                activation=factory(),
            )
            (huge_cap_lp,) = linear_projections(
                proj_unit,
                [(down_i8, down_bias)],
                activation=factory(input_softcap=1e8),
            )
            torch.testing.assert_close(huge_cap_lp, uncapped_lp, rtol=1e-2, atol=1e-2)

        # Fullgraph dynamic compile: 1 frame across dynamic rows, and handles dynamic cap.
        counter = CompileCounterWithBackend("inductor" if dtype is torch.bfloat16 else "aot_eager")
        fixed_cap = Activation.relu2(input_softcap=16.0)

        @torch.compile(backend=counter, fullgraph=True, dynamic=True)
        def compiled_fixed(inp: torch.Tensor) -> torch.Tensor:
            return ffn(inp, gu_i8, down_i8, activation=fixed_cap)

        for rows in (5, 19, 65):
            xi = torch.randn(rows, 256, device=device, dtype=dtype) * 6.0
            torch.testing.assert_close(
                compiled_fixed(xi),
                ffn(xi, gu_i8, down_i8, activation=fixed_cap),
                rtol=0,
                atol=0,
            )
        assert counter.frame_count == 1

        @torch.compile(backend="eager", fullgraph=True, dynamic=True)
        def compiled_softcap(inp: torch.Tensor, cap: float) -> torch.Tensor:
            return ffn(inp, gu_i8, down_i8, activation=Activation.relu2(input_softcap=cap))

        for rows, cap in ((5, 8.0), (19, 16.0), (65, 30.0)):
            xi = torch.randn(rows, 256, device=device, dtype=dtype) * 6.0
            torch.testing.assert_close(
                compiled_softcap(xi, cap),
                ffn(xi, gu_i8, down_i8, activation=Activation.relu2(input_softcap=cap)),
                rtol=0,
                atol=0,
            )

        if dtype is torch.bfloat16:
            # opcheck for relu2 + input_softcap on convrot_int8_ffn and convrot_int8_prepare_input.
            x_op = torch.randn(8, 256, device=device, dtype=dtype) * 6.0
            torch.library.opcheck(
                torch.ops.piper_kernels.convrot_int8_ffn,
                (
                    x_op,
                    gu_i8.qdata,
                    gu_i8.scale,
                    None,
                    gu_i8.group_size,
                    down_i8.qdata,
                    down_i8.scale,
                    None,
                    down_i8.group_size,
                    "relu2",
                    64,
                    None,
                    None,
                    False,
                    None,
                    [16.0],
                    None,
                ),
            )
            torch.library.opcheck(
                torch.ops.piper_kernels.convrot_int8_prepare_input,
                (
                    x_op,
                    64,
                    "relu2",
                    None,
                    False,
                    [16.0],
                ),
            )

            # CUDA / HIP graph capture & replay with Activation.relu2(input_softcap=16.0).
            static_in = torch.randn(32, 256, device=device, dtype=dtype) * 6.0
            static_res = torch.randn(32, 128, device=device, dtype=dtype) * 0.25
            act_cap = Activation.relu2(input_softcap=16.0)
            ffn(
                static_in,
                gu_i8,
                down_i8,
                residual=static_res.clone(),
                out=static_res.clone(),
                activation=act_cap,
            )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = ffn(
                    static_in,
                    gu_i8,
                    down_i8,
                    residual=static_res,
                    out=static_res,
                    activation=act_cap,
                )
            fresh_in = torch.randn_like(static_in) * 6.0
            fresh_res = torch.randn_like(static_res) * 0.25
            expected_g = ffn(
                fresh_in,
                gu_i8,
                down_i8,
                residual=fresh_res.clone(),
                activation=act_cap,
            )
            static_in.copy_(fresh_in)
            static_res.copy_(fresh_res)
            graph.replay()
            torch.cuda.synchronize()
            assert static_out.data_ptr() == static_res.data_ptr()
            torch.testing.assert_close(static_out, expected_g, rtol=0, atol=0)


def test_chunked_noncontiguous_ffn_flattens_input_once_cpu() -> None:
    """Chunked generic FFN flattens noncontiguous 3-D inputs once before slicing chunks."""
    torch.manual_seed(1801)
    base = torch.randn(5, 3, 16, dtype=torch.float32)
    x_nc = base.transpose(0, 1)  # [3, 5, 16], non-view-flattenable leading dims
    assert not x_nc.is_contiguous()
    gu = torch.randn(32, 16, dtype=torch.float32, requires_grad=True)
    down = torch.randn(16, 16, dtype=torch.float32, requires_grad=True)

    # Keep UntypedStorage refs alive across chunks so distinct per-chunk copies cannot
    # recycle the same address under no_grad().
    seen_gate_up_storages: list[torch.UntypedStorage] = []

    class _RecordGateUpInputMode(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func: Callable[..., object],
            types: tuple[type, ...],
            args: tuple[object, ...] = (),
            kwargs: dict[str, object] | None = None,
        ) -> object:
            if (
                func is torch.ops.aten.mm.default
                and len(args) >= 2
                and isinstance(args[0], torch.Tensor)
                and isinstance(args[1], torch.Tensor)
                and tuple(args[1].shape) == (16, 32)
            ):
                seen_gate_up_storages.append(args[0].untyped_storage())
            return func(*args, **(kwargs or {}))

    # 1) Dense tensor with autograd across 4 chunks shares one flattened input storage
    #    both in forward dispatch and in tensors retained for backward.
    base_grad = base.detach().clone().requires_grad_(True)
    x_grad = base_grad.transpose(0, 1)
    saved_input_storages: list[torch.UntypedStorage] = []
    full_input_bytes = base.numel() * base.element_size()

    def _pack_hook(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.untyped_storage().nbytes() == full_input_bytes:
            saved_input_storages.append(tensor.untyped_storage())
        return tensor

    with (
        _RecordGateUpInputMode(),
        torch.autograd.graph.saved_tensors_hooks(_pack_hook, lambda t: t),
    ):
        out_chunked = ffn(x_grad, gu, down, chunk_rows=4)
    assert len(seen_gate_up_storages) == 4
    assert len({s.data_ptr() for s in seen_gate_up_storages}) == 1
    assert len(saved_input_storages) >= 4
    assert len({s.data_ptr() for s in saved_input_storages}) == 1
    out_chunked.sum().backward()

    base_ref = base.detach().clone().requires_grad_(True)
    gu_ref = gu.detach().clone().requires_grad_(True)
    down_ref = down.detach().clone().requires_grad_(True)
    out_ref = ffn(base_ref.transpose(0, 1), gu_ref, down_ref, chunk_rows=64)
    out_ref.sum().backward()
    torch.testing.assert_close(out_chunked, out_ref, rtol=1e-5, atol=1e-5)
    assert base_grad.grad is not None
    assert base_ref.grad is not None
    assert gu.grad is not None
    assert gu_ref.grad is not None
    assert down.grad is not None
    assert down_ref.grad is not None
    torch.testing.assert_close(base_grad.grad, base_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gu.grad, gu_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(down.grad, down_ref.grad, rtol=1e-5, atol=1e-5)

    # 2) Noncontiguous dense PreparedActivation also flattens once across chunks.
    seen_gate_up_storages.clear()
    with torch.no_grad():
        prep_nc = prepare_input(x_nc, gu.detach())
        with _RecordGateUpInputMode():
            out_prep_chunked = ffn(prep_nc, gu.detach(), down.detach(), chunk_rows=4)
        out_prep_ref = ffn(x_nc, gu.detach(), down.detach(), chunk_rows=64)
    assert len(seen_gate_up_storages) == 4
    assert len({s.data_ptr() for s in seen_gate_up_storages}) == 1
    torch.testing.assert_close(out_prep_chunked, out_prep_ref, rtol=1e-5, atol=1e-5)


@pytest.fixture
def operations(monkeypatch):
    # Deliberately exposes no target, execution plan, or vendor kernel utilities.
    def prepare(
        input,  # noqa: A002
        group_size,
        *,
        activation: Activation | None = None,
        input_scale=None,
        out=None,
    ):
        eff_fn = None if activation is None else activation.name
        eff_up_first = False if activation is None else activation._up_first
        eff_softcap = None if activation is None else activation._input_softcap_opt
        prepared = int8_reference.prepare_input(
            apply_activation(input, eff_fn, up_first=eff_up_first, input_softcap=eff_softcap),
            group_size,
            input_scale=input_scale,
        )
        if out is None:
            return prepared
        for destination, source in zip(out, prepared, strict=True):
            destination.copy_(source)
        return out

    def project(qdata, scale, weight, weight_scale, bias, dtype, *, out, second_projection=None):
        result = int8_reference.linear_prepared(qdata, scale, weight, weight_scale, dtype, bias)
        if second_projection is not None:
            second_weight, second_scale, second_bias = second_projection
            second = int8_reference.linear_prepared(
                qdata, scale, second_weight, second_scale, dtype, second_bias
            )
            result = torch.cat((result, second), dim=-1)
        out.copy_(result)
        return out

    backend = SimpleNamespace(
        prepare_input=Mock(side_effect=prepare),
        linear_prepared=Mock(side_effect=project),
        supports_prepared_swiglu=Mock(return_value=False),
    )
    select = Mock(return_value=backend)
    monkeypatch.setattr(int8_linear_dispatch, "require_linear_backend", select)
    return backend, select


def _weight(rows, width, offset=0):
    return (
        ((torch.arange(rows * width).reshape(rows, width) + offset) % 7 - 3).to(torch.int8),
        torch.full((rows, 1), 0.03),
        torch.linspace(-0.1, 0.1, rows),
    )


@pytest.mark.parametrize("chunk_rows", [1, 4, 16])
@pytest.mark.parametrize("up_first", [False, True])
def test_ffn_uses_operations_with_fused_gate_up_and_reused_buffers(
    operations, chunk_rows, up_first
):
    backend, select = operations
    value = torch.linspace(-1, 1, 160).reshape(2, 5, 16)
    gate_up, down = _weight(64, 16), _weight(20, 32)
    actual = torch.ops.piper_kernels.convrot_int8_ffn(
        value,
        *gate_up,
        16,
        *down,
        16,
        "swiglu",
        chunk_rows,
        None,
        None,
        up_first,
    )
    projected = int8_reference.linear(value, *gate_up[:2], 16, gate_up[2])
    expected = int8_reference.linear(
        projected, *down[:2], 16, down[2], activation_fn="swiglu", up_first=up_first
    )
    # Chunked and full-batch CPU arithmetic can differ by FP32 roundoff.
    # Numerical agreement is approximate; dispatch and storage checks below stay exact.
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)
    select.assert_called_once_with(value)
    chunks = (10 + chunk_rows - 1) // chunk_rows
    assert backend.prepare_input.call_count == backend.linear_prepared.call_count == 2 * chunks
    preparations = backend.prepare_input.call_args_list
    assert [
        None if call.kwargs.get("activation") is None else call.kwargs["activation"].name
        for call in preparations
    ] == [None, "swiglu"] * chunks
    assert [
        False if call.kwargs.get("activation") is None else call.kwargs["activation"]._up_first
        for call in preparations[1::2]
    ] == [up_first] * chunks
    assert len({call.kwargs["out"][0].data_ptr() for call in preparations}) == 1
    assert len({call.kwargs["out"][1].data_ptr() for call in preparations}) == 1
    for index, call in enumerate(backend.linear_prepared.call_args_list):
        if index % 2 == 0:
            assert call.args[2] is gate_up[0]
            assert call.kwargs["out"].shape[-1] == 64
        else:
            assert call.args[2] is down[0]


@pytest.mark.parametrize("chunk_rows", [1, 4, 16])
@pytest.mark.parametrize("up_first", [False, True])
def test_ffn_uses_fused_swiglu_operation_and_halves_projection_workspace(
    operations, chunk_rows, up_first
):
    backend, select = operations
    value = torch.linspace(-1, 1, 160).reshape(2, 5, 16)
    gate_up, down = _weight(64, 16), _weight(20, 32)

    def project_swiglu(
        qdata,
        scale,
        weight,
        weight_scale,
        bias,
        second_projection,
        dtype,
        *,
        activation=None,
        out,
    ):
        second_weight, second_scale, second_bias = second_projection
        up_result = int8_reference.linear_prepared(qdata, scale, weight, weight_scale, dtype, bias)
        gate_result = int8_reference.linear_prepared(
            qdata, scale, second_weight, second_scale, dtype, second_bias
        )
        paired = torch.cat((gate_result, up_result), dim=-1)
        act_fn = "swiglu" if activation is None else activation.name
        out.copy_(apply_activation(paired, act_fn, dtype=dtype))
        return out

    backend.supports_prepared_swiglu = Mock(return_value=True)
    backend.linear_prepared_swiglu = Mock(side_effect=project_swiglu)

    actual = torch.ops.piper_kernels.convrot_int8_ffn(
        value,
        *gate_up,
        16,
        *down,
        16,
        "swiglu",
        chunk_rows,
        None,
        None,
        up_first,
    )
    projected = int8_reference.linear(value, *gate_up[:2], 16, gate_up[2])
    expected = int8_reference.linear(
        projected, *down[:2], 16, down[2], activation_fn="swiglu", up_first=up_first
    )
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)
    select.assert_called_once_with(value)
    backend.supports_prepared_swiglu.assert_called_once()
    chunks = (10 + chunk_rows - 1) // chunk_rows
    assert backend.linear_prepared_swiglu.call_count == chunks
    assert backend.linear_prepared.call_count == chunks
    assert [
        None if call.kwargs.get("activation") is None else call.kwargs["activation"].name
        for call in backend.prepare_input.call_args_list
    ] == [
        None,
        None,
    ] * chunks
    assert all(
        call.kwargs["out"].shape[-1] == 32 for call in backend.linear_prepared_swiglu.call_args_list
    )
    assert all(call.args[2] is down[0] for call in backend.linear_prepared.call_args_list)


def test_ffn_rejects_missing_backend_before_allocating_workspace(monkeypatch):
    value = torch.ones(5, 16)
    gate_up, down = _weight(64, 16), _weight(20, 32)
    forbid_device_probes(monkeypatch, "CPU FFN probed GPU hardware")
    allocate = Mock(side_effect=AssertionError("workspace allocated without a backend"))
    monkeypatch.setattr(torch, "empty", allocate)
    with pytest.raises(ValueError, match="optimized linear is unavailable"):
        torch.ops.piper_kernels.convrot_int8_ffn(value, *gate_up, 16, *down, 16, "swiglu", 4)
    allocate.assert_not_called()


@pytest.mark.parametrize("chunk_rows", [1, 4, 16])
def test_ffn_core_supports_one_source_gelu_topology(operations, chunk_rows):
    backend, select = operations
    value = torch.linspace(-1, 1, 160).reshape(2, 5, 16)
    up, down = _weight(32, 16), _weight(20, 32)
    actual = torch.ops.piper_kernels.convrot_int8_ffn(
        value, *up, 16, *down, 16, "gelu_tanh", chunk_rows
    )
    projected = int8_reference.linear(value, *up[:2], 16, up[2])
    expected = int8_reference.linear(
        projected,
        *down[:2],
        16,
        down[2],
        activation_fn="gelu_tanh",
    )
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)
    select.assert_called_once_with(value)
    chunks = (10 + chunk_rows - 1) // chunk_rows
    assert backend.prepare_input.call_count == backend.linear_prepared.call_count == 2 * chunks
    preparations = backend.prepare_input.call_args_list
    assert [
        None if call.kwargs.get("activation") is None else call.kwargs["activation"].name
        for call in preparations
    ] == [
        None,
        "gelu_tanh",
    ] * chunks
    assert all(
        call.kwargs["out"].shape[-1] == 32 for call in backend.linear_prepared.call_args_list[::2]
    )
