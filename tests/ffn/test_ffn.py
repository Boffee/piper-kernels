"""Contract tests for the unified ``piper_kernels.ffn.ffn`` operator."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import pytest
import torch
import torch.distributed as dist
from _accelerators import (
    convrot_int8_w8a8_available,
    exact_sm120_available,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    rdna4_available,
    run_without_triton,
    sm80_plus_available,
)
from _compile_capture import FunctionalTargetCapturePass, TargetCapturePass
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate
from torch.nn import functional as F  # noqa: N812
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels.ffn import ffn
from piper_kernels.gguf import GGUFQuantizationType
from piper_kernels.linear import linear_prepared, prepare_input
from piper_kernels.trellis import resolve_layout
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
from piper_kernels.weights.gguf import GgufTensor
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor

_T = TypeVar("_T")

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_trellis_w8a8 = pytest.mark.skipif(
    not (sm80_plus_available() or rdna4_available()),
    reason="requires NVIDIA SM80+ or AMD RDNA4 for Trellis W8A8",
)
_sm120 = pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")
_int8_gpu = pytest.mark.skipif(
    not convrot_int8_w8a8_available(),
    reason="requires an optimized ConvRot INT8 GPU backend",
)


def _reference_ffn(  # noqa: PLR0913
    x: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    gate_up_bias: torch.Tensor | None = None,
    down_bias: torch.Tensor | None = None,
    activation_fn: str = "swiglu",
    up_first: bool = False,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    python_indexing: bool = True,
) -> torch.Tensor:
    """Reference FFN matching the unified operator's quantized/dense contract."""
    if not isinstance(
        gate_up_weight, (ConvRotInt8Tensor, ConvRotTrellisTensor, PiperNVFP4Tensor)
    ) and not isinstance(down_weight, (ConvRotInt8Tensor, ConvRotTrellisTensor, PiperNVFP4Tensor)):
        projected = F.linear(x, gate_up_weight, gate_up_bias)
        if activation_fn == "gelu_tanh":
            activated = F.gelu(projected.float(), approximate="tanh").to(projected.dtype)
        else:
            first, second = projected.float().chunk(2, dim=-1)
            gate, up = (second, first) if up_first else (first, second)
            activated = (F.silu(gate) * up).to(projected.dtype)
        output = F.linear(activated, down_weight, down_bias)
    else:
        prep_in = prepare_input(x, gate_up_weight)
        projected = linear_prepared(prep_in, gate_up_weight, gate_up_bias)
        prep_act = prepare_input(
            projected,
            down_weight,
            activation_fn=activation_fn,  # type: ignore[arg-type]
            up_first=up_first,
        )
        output = linear_prepared(prep_act, down_weight, down_bias)

    if residual is None:
        return output
    if residual_gate is None:
        return (residual.float() + output.float()).to(output.dtype)
    if residual_gate_indices is not None:
        indices = (
            torch.where(
                residual_gate_indices < 0,
                residual_gate_indices + residual_gate.shape[0],
                residual_gate_indices,
            )
            if python_indexing
            else residual_gate_indices
        )
        selected = residual_gate.index_select(0, indices).reshape(output.shape)
        return (residual.float() + selected.float() * output.float()).to(output.dtype)
    return (residual.float() + residual_gate.float() * output.float()).to(output.dtype)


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
    high_first: bool = False,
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
        blocks_per_row = in_features // block_size
        generator = torch.Generator(device="cpu").manual_seed(seed)
        block_scales = torch.randint(
            1, 200, (out_features, blocks_per_row), dtype=torch.uint8, generator=generator
        )
        scale = (
            torch.rand((out_features, 1), dtype=torch.float32, generator=generator) * 0.02 + 0.005
        )
        row_offsets: torch.Tensor | None = None
        if kind == "convrot_trellis":
            bytes_per_block = resolve_layout(block_size, 4.0).bytes_per_block
            bitstreams = torch.randint(
                0,
                256,
                (out_features, blocks_per_row, bytes_per_block),
                dtype=torch.uint8,
                generator=generator,
            )
        else:
            lo = resolve_layout(block_size, 3.0).bytes_per_block
            hi = resolve_layout(block_size, 5.5).bytes_per_block
            mid = (((lo + hi) // 2) // 4) * 4
            choices = (lo, mid, hi)
            cumulative = [0]
            for row_idx in range(out_features):
                cumulative.append(cumulative[-1] + choices[row_idx % len(choices)] * blocks_per_row)
            row_offsets = torch.tensor(cumulative, dtype=torch.int32)
            bitstreams = torch.randint(
                0, 256, (cumulative[-1],), dtype=torch.uint8, generator=generator
            )
        return ConvRotTrellisTensor.from_quantized(
            bitstreams.to(device),
            block_scales.to(device),
            scale.to(device),
            block_size=block_size,
            group_size=group_size,
            logical_dtype=dtype,
            row_offsets=None if row_offsets is None else row_offsets.to(device),
            act_per_tensor_scale=None if act_scale is None else act_scale.to(device),
        )
    if kind in ("nvfp4_w4a4", "convrot_nvfp4_w4a4", "nvfp4_w4a16", "convrot_nvfp4_w4a16"):
        is_convrot = kind.startswith("convrot_")
        is_w4a4 = kind.endswith("_w4a4")
        act_quant = ("static" if static_scale is not None else "dynamic") if is_w4a4 else None
        act_scale = (
            torch.tensor(static_scale, dtype=torch.float32)
            if (is_w4a4 and static_scale is not None)
            else None
        )
        cls = ConvRotNVFP4Tensor if is_convrot else PiperNVFP4Tensor
        kwargs: dict[str, object] = {
            "compute_per_tensor_scale": True,
            "is_swizzled_scales": is_w4a4 or is_convrot,
            "act_quant": act_quant,
            "act_per_tensor_scale": act_scale,
        }
        if is_convrot:
            kwargs["group_size"] = group_size
        weight = cls.from_hp(source, **kwargs)  # type: ignore[arg-type]
        if high_first:
            weight.qdata = (((weight.qdata & 0x0F) << 4) | (weight.qdata >> 4)).to(torch.uint8)
            weight.high_first = True
        return weight.to(device)
    raise AssertionError(f"unknown weight kind {kind!r}")


class _InputCastCounter(TorchDispatchMode):
    """Count floating-point dtype conversions of a tracked dense input tensor."""

    def __init__(self, target: torch.Tensor) -> None:
        super().__init__()
        self._target_id = id(target)
        self.count = 0

    def __torch_dispatch__(
        self,
        func: Callable[..., _T],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> _T:
        if (
            func in (torch.ops.aten._to_copy.default, torch.ops.aten.to.dtype)
            and args
            and id(args[0]) == self._target_id
        ):
            self.count += 1
        return func(*args, **(kwargs or {}))


# ---------------------------------------------------------------------------
# Lazy-import & Triton-free CPU contracts
# ---------------------------------------------------------------------------


def test_ffn_import_is_lazy_and_cpu_runs_without_triton() -> None:
    run_without_triton("""
import sys
import torch
from piper_kernels.ffn import ffn

for forbidden in (
    "triton",
    "piper_kernels.linear",
    "piper_kernels.ffn._convrot_int8",
    "piper_kernels.ffn._nvfp4",
    "piper_kernels.weights.convrot",
    "piper_kernels.weights.nvfp4",
    "torch.distributed.tensor",
):
    assert not any(
        mod == forbidden or mod.startswith(forbidden + ".") for mod in sys.modules
    ), f"unexpected eager import of {forbidden}"

torch.manual_seed(11)
x = torch.randn(2, 5, 64, dtype=torch.bfloat16)
gu_dense = torch.randn(256, 64, dtype=torch.bfloat16) * 0.05
down_dense = torch.randn(64, 128, dtype=torch.bfloat16) * 0.05
out_dense = ffn(x, gu_dense, down_dense)
assert out_dense.shape == (2, 5, 64)

from piper_kernels.trellis import resolve_layout
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor

gu_i8 = ConvRotInt8Tensor.from_hp(gu_dense, group_size=64)
down_i8 = ConvRotInt8Tensor.from_hp(down_dense, group_size=64)
assert ffn(x, gu_i8, down_i8).shape == (2, 5, 64)

bpb = resolve_layout(64, 4.0).bytes_per_block
gu_tr = ConvRotTrellisTensor.from_quantized(
    torch.randint(0, 256, (256, 1, bpb), dtype=torch.uint8),
    torch.randint(1, 200, (256, 1), dtype=torch.uint8),
    torch.full((256, 1), 0.01, dtype=torch.float32),
    block_size=64,
    group_size=64,
    logical_dtype=torch.bfloat16,
)
down_tr = ConvRotTrellisTensor.from_quantized(
    torch.randint(0, 256, (64, 2, bpb), dtype=torch.uint8),
    torch.randint(1, 200, (64, 2), dtype=torch.uint8),
    torch.full((64, 1), 0.01, dtype=torch.float32),
    block_size=64,
    group_size=64,
    logical_dtype=torch.bfloat16,
)
assert ffn(x, gu_tr, down_tr).shape == (2, 5, 64)
assert ffn(x, gu_tr, down_i8).shape == (2, 5, 64)

gu_nv = PiperNVFP4Tensor.from_hp(
    gu_dense, compute_per_tensor_scale=True, is_swizzled_scales=True, act_quant="dynamic"
)
down_cnv = ConvRotNVFP4Tensor.from_hp(
    down_dense, group_size=64, compute_per_tensor_scale=True, is_swizzled_scales=True
)
assert ffn(x, gu_nv, down_cnv).shape == (2, 5, 64)

assert not any(mod == "triton" or mod.startswith("triton.") for mod in sys.modules)
""")


# ---------------------------------------------------------------------------
# CPU Dense FFN & autograd contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)],
)
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("chunk_rows", [None, 3])
def test_cpu_dense_ffn_matches_reference(
    dtype: torch.dtype,
    activation_fn: str,
    up_first: bool,
    with_bias: bool,
    chunk_rows: int | None,
) -> None:
    torch.manual_seed(201)
    hidden, intermediate, out_features = 32, 48, 24
    gu_rows = intermediate if activation_fn == "gelu_tanh" else 2 * intermediate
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
        activation_fn=activation_fn,  # type: ignore[arg-type]
        up_first=up_first,
        chunk_rows=chunk_rows,
    )
    expected = _reference_ffn(
        x,
        gu,
        down,
        gate_up_bias=gu_bias,
        down_bias=down_bias,
        activation_fn=activation_fn,
        up_first=up_first,
    )
    tol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-5
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("chunk_rows", [None, 3])
@pytest.mark.parametrize("mode", ["none", "ungated", "direct_gate", "broadcast_gate", "indexed"])
@pytest.mark.parametrize("out_mode", ["none", "residual", "contiguous_dst", "strided_dst"])
def test_cpu_dense_ffn_residual_and_out_contracts(
    chunk_rows: int | None,
    mode: str,
    out_mode: str,
) -> None:
    if out_mode == "residual" and mode == "none":
        pytest.skip("out=residual requires residual")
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
# CPU Quantized & Mixed FFN contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("gu_kind", "down_kind"),
    [
        ("convrot_int8", "convrot_int8"),
        ("convrot_trellis", "convrot_trellis"),
        ("convrot_trellis_var", "convrot_trellis_var"),
        ("nvfp4_w4a4", "nvfp4_w4a4"),
        ("convrot_nvfp4_w4a4", "convrot_nvfp4_w4a4"),
        ("nvfp4_w4a16", "nvfp4_w4a16"),
        ("convrot_nvfp4_w4a16", "convrot_nvfp4_w4a16"),
        ("convrot_trellis", "convrot_int8"),
        ("convrot_int8", "dense"),
        ("dense", "nvfp4_w4a16"),
        ("convrot_trellis", "convrot_nvfp4_w4a16"),
    ],
)
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)],
)
def test_cpu_quantized_and_mixed_ffn_matches_reference(
    gu_kind: str,
    down_kind: str,
    activation_fn: str,
    up_first: bool,
) -> None:
    hidden, intermediate, out_features = 64, 64, 32
    gu_rows = intermediate if activation_fn == "gelu_tanh" else 2 * intermediate
    dtype = torch.bfloat16
    torch.manual_seed(301)
    x = torch.randn(2, 3, hidden, dtype=dtype) * 0.2
    gu = _make_weight(gu_kind, gu_rows, hidden, dtype=dtype, device="cpu", seed=302)
    down = _make_weight(down_kind, out_features, intermediate, dtype=dtype, device="cpu", seed=303)
    gu_bias = torch.randn(gu_rows, dtype=dtype) * 0.02
    down_bias = torch.randn(out_features, dtype=dtype) * 0.02
    residual = torch.randn(2, 3, out_features, dtype=dtype) * 0.1
    gate = torch.randn(2, out_features, dtype=dtype) * 0.5
    indices = torch.tensor([0, 1, 0, 1, 1, 0], dtype=torch.int64)

    actual = ffn(
        x,
        gu,
        down,
        gate_up_bias=gu_bias,
        down_bias=down_bias,
        activation_fn=activation_fn,  # type: ignore[arg-type]
        up_first=up_first,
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
        activation_fn=activation_fn,
        up_first=up_first,
        residual=residual,
        residual_gate=gate,
        residual_gate_indices=indices,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Probe-free meta & FakeTensorMode contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["meta", "cpu", "cuda"])
@pytest.mark.parametrize(
    ("gu_kind", "down_kind"),
    [
        ("dense", "dense"),
        ("convrot_int8", "convrot_int8"),
        ("convrot_trellis", "convrot_trellis"),
        ("nvfp4_w4a4", "nvfp4_w4a4"),
        ("convrot_nvfp4_w4a4", "convrot_nvfp4_w4a4"),
        ("convrot_trellis", "convrot_int8"),
    ],
)
def test_meta_and_fake_tensor_are_probe_free(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    gu_kind: str,
    down_kind: str,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("FakeTensor cuda test runs via FakeTensorMode without CUDA")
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

    with pytest.raises(TypeError, match="dense tensor input"):
        ffn(gu, gu, down)
    with pytest.raises(ValueError, match="non-scalar floating-point"):
        ffn(torch.tensor(1.0, dtype=torch.bfloat16), gu, down)
    with pytest.raises(ValueError, match="non-scalar floating-point"):
        ffn(torch.ones(2, 64, dtype=torch.int32), gu, down)
    with pytest.raises(ValueError, match="activation"):
        ffn(x, gu, down, activation_fn="relu")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="up_first"):
        ffn(x, gu, down, up_first=1)  # type: ignore[arg-type]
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
        ffn(x, gu, down, activation_fn="gelu_tanh")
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

    # Unsupported quantized format (GgufTensor).
    gguf_w = GgufTensor.from_quantized(
        torch.zeros(128, 36, dtype=torch.uint8),
        quant_type=GGUFQuantizationType.Q4_0,
        logical_dtype=torch.bfloat16,
    )
    with pytest.raises(TypeError, match="does not support quantized"):
        ffn(x, gguf_w, down)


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
        _InputCastCounter(x_fp32) as casts,
        pytest.raises(ValueError, match="gate_up bias"),
    ):
        ffn(x_fp32, gu, down, gate_up_bias=torch.zeros(7, dtype=torch.bfloat16))
    assert casts.count == 0


# ---------------------------------------------------------------------------
# GPU ConvRot INT8 fast path contracts
# ---------------------------------------------------------------------------


@_gpu
@_int8_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)],
)
@pytest.mark.parametrize("static_scale", [None, 0.05])
@pytest.mark.parametrize("chunk_rows", [None, 64])
def test_gpu_convrot_int8_ffn_matches_reference(
    dtype: torch.dtype,
    activation_fn: str,
    up_first: bool,
    static_scale: float | None,
    chunk_rows: int | None,
) -> None:
    hidden, intermediate, out_features = 256, 512, 192
    gu_rows = intermediate if activation_fn == "gelu_tanh" else 2 * intermediate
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
        static_scale=static_scale,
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
            activation_fn=activation_fn,  # type: ignore[arg-type]
            up_first=up_first,
            chunk_rows=chunk_rows,
        )
        expected = _reference_ffn(
            x,
            gu,
            down,
            gate_up_bias=gu_bias,
            down_bias=down_bias,
            activation_fn=activation_fn,
            up_first=up_first,
        )
    rel_l2 = ((actual.float() - expected.float()).norm() / expected.float().norm()).item()
    assert rel_l2 < 1e-2


@_gpu
@_int8_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    "gate_mode",
    ["none", "channel", "per_row", "broadcast", "indexed_python", "indexed_raw"],
)
@pytest.mark.parametrize("out_mode", ["none", "residual", "dst", "strided_dst"])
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
# GPU NVFP4 & ConvRot NVFP4 (W4A4 + W4A16) contracts
# ---------------------------------------------------------------------------


@_gpu
@_sm120
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("gu_kind", "down_kind"),
    [
        ("nvfp4_w4a4", "nvfp4_w4a4"),
        ("convrot_nvfp4_w4a4", "convrot_nvfp4_w4a4"),
        ("nvfp4_w4a4", "convrot_nvfp4_w4a4"),
    ],
)
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)],
)
@pytest.mark.parametrize("static_scale", [None, 0.25])
@pytest.mark.parametrize("high_first", [False, True])
def test_gpu_nvfp4_w4a4_ffn_matches_reference(
    gu_kind: str,
    down_kind: str,
    activation_fn: str,
    up_first: bool,
    static_scale: float | None,
    high_first: bool,
) -> None:
    hidden, intermediate, out_features = 256, 256, 128
    gu_rows = intermediate if activation_fn == "gelu_tanh" else 2 * intermediate
    dtype = torch.bfloat16
    torch.manual_seed(701)
    x = torch.randn(2, 65, hidden, device="cuda", dtype=dtype) * 0.2
    gu = _make_weight(
        gu_kind,
        gu_rows,
        hidden,
        dtype=dtype,
        device="cuda",
        seed=702,
        static_scale=static_scale,
        high_first=high_first,
    )
    down = _make_weight(
        down_kind,
        out_features,
        intermediate,
        dtype=dtype,
        device="cuda",
        seed=703,
        static_scale=static_scale,
        high_first=high_first,
    )
    gu_bias = torch.randn(gu_rows, device="cuda", dtype=torch.float32) * 0.02
    down_bias = torch.randn(out_features, device="cuda", dtype=dtype) * 0.02
    residual = torch.randn(2, 65, out_features, device="cuda", dtype=dtype) * 0.5
    residual_orig = residual.clone()
    gate = torch.randn(3, out_features, device="cuda", dtype=dtype) * 0.5
    indices = torch.randint(-3, 3, (130,), device="cuda", dtype=torch.int64)

    with torch.no_grad():
        expected = _reference_ffn(
            x,
            gu,
            down,
            gate_up_bias=gu_bias,
            down_bias=down_bias,
            activation_fn=activation_fn,
            up_first=up_first,
            residual=residual_orig,
            residual_gate=gate,
            residual_gate_indices=indices,
            python_indexing=True,
        )
        # Non-128 chunk_rows must work consistently across all backends.
        actual = ffn(
            x,
            gu,
            down,
            gate_up_bias=gu_bias,
            down_bias=down_bias,
            activation_fn=activation_fn,  # type: ignore[arg-type]
            up_first=up_first,
            residual=residual,
            residual_gate=gate,
            residual_gate_indices=indices,
            python_indexing=True,
            out=residual,
            chunk_rows=64,
        )
    assert actual.data_ptr() == residual.data_ptr()
    rel_l2 = ((actual.float() - expected.float()).norm() / expected.float().norm()).item()
    assert rel_l2 < 2e-2


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["nvfp4_w4a16", "convrot_nvfp4_w4a16"])
@pytest.mark.parametrize("activation_fn", ["swiglu", "gelu_tanh"])
def test_gpu_nvfp4_w4a16_ffn_matches_reference(kind: str, activation_fn: str) -> None:
    hidden, intermediate, out_features = 256, 256, 128
    gu_rows = intermediate if activation_fn == "gelu_tanh" else 2 * intermediate
    dtype = torch.bfloat16
    torch.manual_seed(720)
    x = torch.randn(2, 33, hidden, device="cuda", dtype=dtype) * 0.2
    gu = _make_weight(kind, gu_rows, hidden, dtype=dtype, device="cuda", seed=721)
    down = _make_weight(kind, out_features, intermediate, dtype=dtype, device="cuda", seed=722)
    residual = torch.randn(2, 33, out_features, device="cuda", dtype=dtype) * 0.3

    with torch.no_grad():
        expected = _reference_ffn(
            x, gu, down, activation_fn=activation_fn, residual=residual.clone()
        )
        actual = ffn(
            x,
            gu,
            down,
            activation_fn=activation_fn,  # type: ignore[arg-type]
            residual=residual,
            out=residual,
            chunk_rows=32,
        )
    assert actual.data_ptr() == residual.data_ptr()
    rel_l2 = ((actual.float() - expected.float()).norm() / expected.float().norm()).item()
    assert rel_l2 < 1e-2


# ---------------------------------------------------------------------------
# GPU ConvRot Trellis & Mixed-Format FFN contracts
# ---------------------------------------------------------------------------


@_gpu
@_trellis_w8a8
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["convrot_trellis", "convrot_trellis_var"])
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)],
)
def test_gpu_convrot_trellis_ffn_matches_reference(
    kind: str,
    activation_fn: str,
    up_first: bool,
) -> None:
    hidden, intermediate, out_features = 256, 256, 128
    gu_rows = intermediate if activation_fn == "gelu_tanh" else 2 * intermediate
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
            activation_fn=activation_fn,
            up_first=up_first,
            residual=residual.clone(),
        )
        actual = ffn(
            x,
            gu,
            down,
            gate_up_bias=gu_bias,
            down_bias=down_bias,
            activation_fn=activation_fn,  # type: ignore[arg-type]
            up_first=up_first,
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
        ("nvfp4_w4a16", "dense"),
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
        _InputCastCounter(x_fp32) as casts,
    ):
        actual = ffn(x_fp32, gu, down)
    assert casts.count == 1
    assert actual.dtype is torch.bfloat16
    with torch.no_grad():
        expected = ffn(x_fp32.to(torch.bfloat16), gu, down)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@_gpu
@pytest.mark.gpu
def test_sm70_compiled_convrot_int8_ffn_falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(910)
    x = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    gu = _make_weight("convrot_int8", 256, 128, dtype=torch.bfloat16, device="cuda", seed=911)
    down = _make_weight("convrot_int8", 64, 128, dtype=torch.bfloat16, device="cuda", seed=912)
    mock_cuda_target(monkeypatch, (7, 0))

    def _capture_eager(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable:
        return gm.forward

    torch.compiler.reset()
    with torch.no_grad():
        compiled = torch.compile(
            lambda inp: ffn(inp, gu, down),
            backend=_capture_eager,
            fullgraph=True,
            dynamic=True,
        )
        actual = compiled(x)
        expected = _reference_ffn(x.cpu(), gu.cpu(), down.cpu()).cuda()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# torch.compile (fullgraph + dynamic), opcheck, and CUDA Graph contracts
# ---------------------------------------------------------------------------


@_gpu
@_sm120
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("gu_kind", "down_kind", "expected_op"),
    [
        ("convrot_int8", "convrot_int8", "piper_kernels.convrot_int8_ffn.default"),
        ("nvfp4_w4a4", "nvfp4_w4a4", "piper_kernels.nvfp4_ffn.default"),
        ("convrot_nvfp4_w4a4", "convrot_nvfp4_w4a4", "piper_kernels.nvfp4_ffn.default"),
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

    capture = TargetCapturePass()
    torch.compiler.reset()
    compiled = torch.compile(
        lambda inp: ffn(inp, gu, down),
        fullgraph=True,
        dynamic=True,
        options=capture.wrap_options({}),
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
@_sm120
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("kind", "expected_update_op"),
    [
        ("convrot_int8", "piper_kernels.convrot_int8_ffn_update_.default"),
        ("nvfp4_w4a4", "piper_kernels.nvfp4_ffn_update_.default"),
        ("convrot_nvfp4_w4a4", "piper_kernels.nvfp4_ffn_update_.default"),
    ],
)
def test_gpu_ffn_inplace_residual_compile_emits_update_op(
    kind: str,
    expected_update_op: str,
) -> None:
    hidden, intermediate = 256, 256
    dtype = torch.bfloat16
    gu = _make_weight(kind, 2 * intermediate, hidden, dtype=dtype, device="cuda", seed=930)
    down = _make_weight(kind, hidden, intermediate, dtype=dtype, device="cuda", seed=931)
    gate = torch.randn(4, hidden, device="cuda", dtype=dtype) * 0.2

    capture = FunctionalTargetCapturePass()
    torch.compiler.reset()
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
        options=capture.wrap_options({}),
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
    assert expected_update_op in capture.target_names


@_gpu
@_sm120
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["convrot_int8", "convrot_nvfp4_w4a4"])
def test_gpu_ffn_custom_ops_pass_opcheck(kind: str) -> None:
    hidden, intermediate = 256, 256
    dtype = torch.bfloat16
    gu = _make_weight(kind, 2 * intermediate, hidden, dtype=dtype, device="cuda", seed=940)
    down = _make_weight(kind, hidden, intermediate, dtype=dtype, device="cuda", seed=941)
    x = torch.randn(1, 65, hidden, device="cuda", dtype=dtype) * 0.2
    gate = torch.randn(3, hidden, device="cuda", dtype=dtype) * 0.2
    indices = torch.randint(0, 3, (65,), device="cuda", dtype=torch.int32)

    # Trigger public registration of both plain and update custom ops via compile.
    counter = CompileCounterWithBackend("eager")
    torch.compiler.reset()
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

    if kind == "convrot_int8":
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
    else:
        assert isinstance(gu, ConvRotNVFP4Tensor)
        assert isinstance(down, ConvRotNVFP4Tensor)
        nvfp4_opcheck_utils = (
            "test_autograd_registration",
            "test_faketensor",
            "test_aot_dispatch_static",
        )
        for up_first in (False, True):
            torch.library.opcheck(
                torch.ops.piper_kernels.nvfp4_ffn.default,
                (
                    x,
                    gu.qdata,
                    gu.scale,
                    gu.per_tensor_scale,
                    None,
                    None,
                    True,
                    gu.group_size,
                    gu.high_first,
                    down.qdata,
                    down.scale,
                    down.per_tensor_scale,
                    None,
                    None,
                    True,
                    down.group_size,
                    down.high_first,
                    "swiglu",
                    64,
                    up_first,
                ),
                test_utils=nvfp4_opcheck_utils,
            )
        torch.library.opcheck(
            torch.ops.piper_kernels.nvfp4_ffn_update_.default,
            (
                x,
                gu.qdata,
                gu.scale,
                gu.per_tensor_scale,
                None,
                None,
                True,
                gu.group_size,
                gu.high_first,
                down.qdata,
                down.scale,
                down.per_tensor_scale,
                None,
                None,
                True,
                down.group_size,
                down.high_first,
                "swiglu",
                x.clone(),
                gate,
                indices,
                True,
                64,
                None,
                None,
                False,
            ),
            test_utils=nvfp4_opcheck_utils,
        )


@_gpu
@_sm120
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["convrot_int8", "convrot_nvfp4_w4a4"])
def test_gpu_ffn_cuda_graph_capture_and_replay(kind: str) -> None:
    hidden, intermediate = 256, 256
    dtype = torch.bfloat16
    gu = _make_weight(kind, 2 * intermediate, hidden, dtype=dtype, device="cuda", seed=950)
    down = _make_weight(kind, hidden, intermediate, dtype=dtype, device="cuda", seed=951)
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
@_sm120
@pytest.mark.gpu
def test_gpu_mixed_int8_and_convrot_nvfp4_and_noncontiguous_inputs() -> None:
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
    down_nv = _make_weight(
        "convrot_nvfp4_w4a4", out_features, intermediate, dtype=dtype, device="cuda", seed=963
    )

    with torch.no_grad():
        actual_i8 = ffn(x, gu_i8, down_i8, residual=res)
        expected_i8 = _reference_ffn(x.contiguous(), gu_i8, down_i8, residual=res.contiguous())
        rel_i8 = (
            (actual_i8.float() - expected_i8.float()).norm() / expected_i8.float().norm()
        ).item()
        assert rel_i8 < 1e-2

        actual_mixed = ffn(x, gu_i8, down_nv, residual=res)
        expected_mixed = _reference_ffn(x.contiguous(), gu_i8, down_nv, residual=res.contiguous())
        rel_mixed = (
            (actual_mixed.float() - expected_mixed.float()).norm() / expected_mixed.float().norm()
        ).item()
        assert rel_mixed < 2e-2


@_gpu
@_sm120
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["convrot_int8", "convrot_nvfp4_w4a4"])
def test_gpu_validation_failure_does_not_mutate_out(kind: str) -> None:
    hidden, intermediate = 256, 256
    dtype = torch.bfloat16
    x = torch.randn(1, 32, hidden, device="cuda", dtype=dtype)
    gu = _make_weight(kind, 2 * intermediate, hidden, dtype=dtype, device="cuda", seed=970)
    down = _make_weight(kind, hidden, intermediate, dtype=dtype, device="cuda", seed=971)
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
@_sm120
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["convrot_int8", "convrot_nvfp4_w4a4"])
@pytest.mark.parametrize("compiled", [False, True])
def test_gpu_aliased_out_input_with_separate_residual(kind: str, compiled: bool) -> None:
    torch.manual_seed(981)
    hidden, intermediate = 256, 256
    dtype = torch.bfloat16
    gu = _make_weight(kind, 2 * intermediate, hidden, dtype=dtype, device="cuda", seed=982)
    down = _make_weight(kind, hidden, intermediate, dtype=dtype, device="cuda", seed=983)
    x = torch.randn(1, 32, hidden, device="cuda", dtype=dtype) * 0.2
    residual = torch.zeros_like(x)

    chunk_rows = None if compiled else 16
    with torch.no_grad():
        expected = ffn(x.clone(), gu, down, residual=residual.clone(), chunk_rows=chunk_rows)
        if compiled:
            torch.compiler.reset()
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
def test_gpu_dense_chunked_residual_works_without_triton() -> None:
    run_without_triton("""
import sys
import torch
from piper_kernels.ffn import ffn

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
assert not any(mod == "triton" or mod.startswith("triton.") for mod in sys.modules)
""")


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
    ("gu_kind", "down_kind"),
    [
        ("dense", "dense"),
        ("convrot_int8", "convrot_int8"),
        ("convrot_trellis", "convrot_trellis"),
        ("convrot_trellis_var", "convrot_int8"),
        ("nvfp4_w4a4", "nvfp4_w4a4"),
        ("convrot_nvfp4_w4a4", "convrot_nvfp4_w4a4"),
        ("nvfp4_w4a16", "dense"),
    ],
)
@pytest.mark.parametrize("activation_fn", ["swiglu", "gelu_tanh"])
def test_ffn_prepared_input_cpu_matches_direct(
    gu_kind: str,
    down_kind: str,
    activation_fn: str,
) -> None:
    torch.manual_seed(985)
    in_features, inter_features, out_features = 64, 64, 64
    gu_out = inter_features * (2 if activation_fn == "swiglu" else 1)
    gu = _make_weight(gu_kind, gu_out, in_features, dtype=torch.bfloat16, device="cpu", seed=1)
    down = _make_weight(
        down_kind, out_features, inter_features, dtype=torch.bfloat16, device="cpu", seed=2
    )
    x = torch.randn(3, 2, in_features, dtype=torch.bfloat16) * 0.25
    res = torch.randn(3, 2, out_features, dtype=torch.bfloat16) * 0.25
    prep = prepare_input(x, gu)

    expected = ffn(x, gu, down, activation_fn=activation_fn)  # type: ignore[arg-type]
    actual = ffn(x, gu, down, activation_fn=activation_fn, prepared_input=prep)  # type: ignore[arg-type]
    assert torch.equal(actual, expected)

    # Whole-tensor prepared dynamic NVFP4 carries one global per-tensor scale across all rows,
    # whereas un-prepared generic chunking re-measures dynamic per-tensor amax per chunk.
    expected_res = ffn(
        x,
        gu,
        down,
        activation_fn=activation_fn,  # type: ignore[arg-type]
        residual=res,
        chunk_rows=None if gu_kind.endswith("_w4a4") else 2,
    )
    actual_res = ffn(
        x,
        gu,
        down,
        activation_fn=activation_fn,  # type: ignore[arg-type]
        residual=res,
        chunk_rows=2,
        prepared_input=prep,
    )
    assert torch.equal(actual_res, expected_res)

    if gu_kind == "nvfp4_w4a4" and activation_fn == "swiglu":
        # Exercise 128-row scale-block slicing of NVFP4 PreparedInput across multiple chunks.
        x_wide = torch.randn(130, in_features, dtype=torch.bfloat16) * 0.25
        prep_wide = prepare_input(x_wide, gu)
        unchunked_wide = ffn(x_wide, gu, down, prepared_input=prep_wide)
        chunked_wide = ffn(x_wide, gu, down, chunk_rows=128, prepared_input=prep_wide)
        torch.testing.assert_close(chunked_wide, unchunked_wide, rtol=1e-2, atol=1e-2)


def test_ffn_prepared_nvfp4_chunked_runs_without_triton() -> None:
    run_without_triton("""
import sys
import torch
from piper_kernels.ffn import ffn
from piper_kernels.linear import prepare_input
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor

torch.manual_seed(988)
x = torch.randn(130, 64, dtype=torch.bfloat16) * 0.25
for weight_cls, extra in (
    (PiperNVFP4Tensor, {}),
    (ConvRotNVFP4Tensor, {"group_size": 64}),
):
    gu = weight_cls.from_hp(
        torch.randn(128, 64, dtype=torch.bfloat16) * 0.05,
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
        act_quant="dynamic",
        **extra,
    )
    down = weight_cls.from_hp(
        torch.randn(64, 64, dtype=torch.bfloat16) * 0.05,
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
        act_quant="dynamic",
        **extra,
    )
    prep = prepare_input(x, gu)
    unchunked = ffn(x, gu, down, prepared_input=prep)
    chunked = ffn(x, gu, down, chunk_rows=128, prepared_input=prep)
    torch.testing.assert_close(chunked, unchunked, rtol=1e-2, atol=1e-2)
assert not any(mod == "triton" or mod.startswith("triton.") for mod in sys.modules)
""")


def test_ffn_prepared_input_dense_autograd_aliasing_meta_and_validation() -> None:
    torch.manual_seed(986)
    in_features, inter_features, out_features = 64, 64, 64
    gu = torch.randn(2 * inter_features, in_features, dtype=torch.float64, requires_grad=True)
    down = torch.randn(out_features, inter_features, dtype=torch.float64, requires_grad=True)
    x = torch.randn(5, in_features, dtype=torch.float64, requires_grad=True)
    prep = prepare_input(x, gu)

    out_direct = ffn(x, gu, down, chunk_rows=2)
    out_prep = ffn(x, gu, down, chunk_rows=2, prepared_input=prep)
    torch.testing.assert_close(out_prep, out_direct)
    grads_direct = torch.autograd.grad(out_direct.sum(), (x, gu, down), retain_graph=True)
    grads_prep = torch.autograd.grad(out_prep.sum(), (x, gu, down))
    for g_a, g_b in zip(grads_prep, grads_direct, strict=True):
        torch.testing.assert_close(g_a, g_b)

    # Aliasing protection when out overlaps prepared_input storage.
    buf = torch.randn(5, in_features, dtype=torch.bfloat16)
    gu_bf = gu.detach().to(torch.bfloat16)
    down_bf = down.detach().to(torch.bfloat16)
    x_shift = buf[:-1]
    out_shift = buf[1:]
    prep_shift = prepare_input(x_shift, gu_bf)
    expected_shift = ffn(x_shift.clone(), gu_bf, down_bf, chunk_rows=2)
    actual_shift = ffn(
        x_shift, gu_bf, down_bf, out=out_shift, chunk_rows=2, prepared_input=prep_shift
    )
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
    prep_i8 = prepare_input(x_bf, w_i8)
    with pytest.raises(TypeError, match="PreparedInput"):
        ffn(x_bf, w_i8, w_i8_down, prepared_input=x_bf)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        ffn(
            torch.randn(4, in_features, dtype=torch.bfloat16),
            w_i8,
            w_i8_down,
            prepared_input=prep_i8,
        )
    with pytest.raises(ValueError, match="logical_dtype"):
        ffn(
            torch.randn(3, in_features, dtype=torch.float32),
            gu.detach().float(),
            down.detach().float(),
            prepared_input=prepare_input(x_bf, gu_bf),
        )
    with pytest.raises(ValueError, match="incompatible"):
        ffn(x_bf, w_i8_16, w_i8_down, prepared_input=prep_i8)

    # Meta and FakeTensorMode accept valid prepared_input and reject mismatched ones.
    x_meta = torch.empty((2, in_features), device="meta", dtype=torch.bfloat16)
    gu_meta = torch.empty((2 * inter_features, in_features), device="meta", dtype=torch.bfloat16)
    down_meta = torch.empty((out_features, inter_features), device="meta", dtype=torch.bfloat16)
    prep_meta = prepare_input(x_meta, gu_meta)
    assert ffn(x_meta, gu_meta, down_meta, prepared_input=prep_meta).shape == (2, out_features)
    with FakeTensorMode():
        fx = torch.empty((2, in_features), dtype=torch.bfloat16)
        fgu = torch.empty((2 * inter_features, in_features), dtype=torch.bfloat16)
        fdown = torch.empty((out_features, inter_features), dtype=torch.bfloat16)
        fprep = prepare_input(fx, fgu)
        assert ffn(fx, fgu, fdown, prepared_input=fprep).shape == (2, out_features)


@_int8_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("activation_fn", ["swiglu", "gelu_tanh"])
def test_gpu_convrot_int8_ffn_prepared_input_eager_compiled_and_launch_count(
    activation_fn: str,
) -> None:
    import triton  # noqa: PLC0415

    torch.manual_seed(987)
    device = torch.device("cuda")
    in_features, inter_features, out_features = 256, 256, 256
    gu_out = inter_features * (2 if activation_fn == "swiglu" else 1)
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
    expected = ffn(x, gu, down, activation_fn=activation_fn, chunk_rows=4)  # type: ignore[arg-type]
    actual = ffn(
        x,
        gu,
        down,
        activation_fn=activation_fn,  # type: ignore[arg-type]
        chunk_rows=4,
        prepared_input=prep,
    )
    assert torch.equal(actual, expected)

    res_direct = res.clone()
    res_prep = res.clone()
    ffn(
        x,
        gu,
        down,
        activation_fn=activation_fn,  # type: ignore[arg-type]
        residual=res_direct,
        out=res_direct,
    )
    ffn(
        x,
        gu,
        down,
        activation_fn=activation_fn,  # type: ignore[arg-type]
        residual=res_prep,
        out=res_prep,
        prepared_input=prep,
    )
    assert torch.equal(res_prep, res_direct)

    # Confirm prepared_input eliminates the gate_up input preparation launch on GPU.
    def _count_prep_launches(fn: Callable[[], torch.Tensor]) -> int:
        launched: list[str] = []

        def _hook(meta: object) -> None:
            get_fn = getattr(meta, "get", None)
            data = get_fn() if callable(get_fn) else None
            if isinstance(data, dict) and "name" in data:
                launched.append(str(data["name"]))

        triton.knobs.runtime.launch_enter_hook.add(_hook)
        try:
            fn()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(_hook)
        return len([n for n in launched if any(tok in n.lower() for tok in ("rotate", "quantize"))])

    direct_preps = _count_prep_launches(lambda: ffn(x, gu, down, activation_fn=activation_fn))  # type: ignore[arg-type]
    reused_preps = _count_prep_launches(
        lambda: ffn(x, gu, down, activation_fn=activation_fn, prepared_input=prep)  # type: ignore[arg-type]
    )
    assert reused_preps == direct_preps - 1

    # Fullgraph dynamic torch.compile with prepared_input for both plain and residual update ops.
    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_plain(inp: torch.Tensor) -> torch.Tensor:
        p = prepare_input(inp, gu)
        return ffn(inp, gu, down, activation_fn=activation_fn, prepared_input=p)  # type: ignore[arg-type]

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_res(inp: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        p = prepare_input(inp, gu)
        return ffn(inp, gu, down, activation_fn=activation_fn, residual=base, prepared_input=p)  # type: ignore[arg-type]

    for rows in (3, 9):
        xi = torch.randn(rows, in_features, device=device, dtype=torch.bfloat16) * 0.25
        bi = torch.randn(rows, out_features, device=device, dtype=torch.bfloat16) * 0.25
        assert torch.equal(compiled_plain(xi), ffn(xi, gu, down, activation_fn=activation_fn))  # type: ignore[arg-type]
        assert torch.equal(
            compiled_res(xi, bi),
            ffn(xi, gu, down, activation_fn=activation_fn, residual=bi),  # type: ignore[arg-type]
        )
