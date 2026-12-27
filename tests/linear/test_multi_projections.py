"""Contract, parity, opcheck, torch.compile, and graph tests for fused ``linear_projections``."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels.ops import Norm, linear, linear_projections, prepare_input, rms_norm
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor


def _make_convrot_int8(
    out_features: int,
    in_features: int,
    *,
    group_size: int = 256,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
    act_scale: torch.Tensor | None = None,
    seed: int = 42,
) -> ConvRotInt8Tensor:
    if str(device) == "meta":
        qdata = torch.empty((out_features, in_features), dtype=torch.int8, device="meta")
        scale = torch.empty((out_features,), dtype=torch.float32, device="meta")
    else:
        g = torch.Generator(device="cpu").manual_seed(seed)
        qdata = torch.randint(-127, 128, (out_features, in_features), generator=g, dtype=torch.int8)
        qdata = qdata.to(device)
        scale = (torch.rand((out_features,), generator=g, dtype=torch.float32) * 0.02 + 0.005).to(
            device
        )
    return ConvRotInt8Tensor.from_quantized(
        qdata,
        scale,
        group_size=group_size,
        logical_dtype=dtype,
        act_per_tensor_scale=act_scale,
    )


def _make_var_trellis(
    out_features: int,
    in_features: int,
    *,
    block_size: int = 256,
    group_size: int = 256,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
    seed: int = 42,
) -> ConvRotTrellisTensor:
    blocks = in_features // block_size
    if str(device) == "meta":
        # Fixed valid 4-bit row layout for zero-VRAM meta/FakeTensor tests.
        bpb = block_size // 2
        row_offsets = torch.empty((out_features + 1,), dtype=torch.int32, device="meta")
        bitstreams = torch.empty((out_features * bpb * blocks,), dtype=torch.uint8, device="meta")
        block_scales = torch.empty((out_features, blocks), dtype=torch.uint8, device="meta")
        scale = torch.empty((out_features, 1), dtype=torch.float32, device="meta")
        return ConvRotTrellisTensor.from_quantized(
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            block_size=block_size,
            group_size=group_size,
            logical_dtype=dtype,
        )

    bpb_choices = (
        [24, 32, 48]
        if block_size == 64
        else ([48, 64, 96] if block_size == 128 else [80, 96, 128, 160, 192])
    )
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, len(bpb_choices), (out_features,), generator=g)
    row_bpb = torch.tensor(bpb_choices, dtype=torch.int64)[idx]
    row_offsets = torch.zeros(out_features + 1, dtype=torch.int32)
    row_offsets[1:] = torch.cumsum(row_bpb, dim=0).to(torch.int32)
    total_bs = int(row_offsets[-1].item()) * blocks
    bitstreams = torch.randint(0, 256, (total_bs,), generator=g, dtype=torch.uint8).to(device)
    block_scales = torch.randint(1, 200, (out_features, blocks), generator=g, dtype=torch.uint8).to(
        device
    )
    scale = (torch.rand((out_features, 1), generator=g, dtype=torch.float32) * 0.02 + 0.005).to(
        device
    )
    return ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        row_offsets.to(device),
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
    )


# ---------------------------------------------------------------------------
# Portable meta / FakeTensor / CPU error contract tests
# ---------------------------------------------------------------------------


def test_meta_and_faketensor_multi_projection_contracts() -> None:
    x_meta = torch.empty((2, 3, 256), dtype=torch.bfloat16, device="meta")
    ws_int8 = [_make_convrot_int8(n, 256, device="meta") for n in (128, 64, 32, 16, 48)]
    outs_i8 = linear_projections(x_meta, ws_int8)
    assert len(outs_i8) == 5
    for out, n in zip(outs_i8, (128, 64, 32, 16, 48), strict=True):
        assert out.device.type == "meta"
        assert out.dtype is torch.bfloat16
        assert out.shape == (2, 3, n)

    ws_trellis = [_make_var_trellis(n, 256, device="meta") for n in (128, 64, 32, 16, 48)]
    outs_t = linear_projections(x_meta, ws_trellis)
    assert len(outs_t) == 5
    for out, n in zip(outs_t, (128, 64, 32, 16, 48), strict=True):
        assert out.device.type == "meta"
        assert out.dtype is torch.bfloat16
        assert out.shape == (2, 3, n)

    ws_fp = [torch.empty((n, 256), dtype=torch.bfloat16, device="meta") for n in (32, 16, 64)]
    outs_f = linear_projections(x_meta, ws_fp)
    assert len(outs_f) == 3
    for out, n in zip(outs_f, (32, 16, 64), strict=True):
        assert out.device.type == "meta"
        assert out.dtype is torch.bfloat16
        assert out.shape == (2, 3, n)

    # FakeTensorMode on cuda with symbolic leading dimension.
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_m = shape_env.create_unbacked_symint()
        torch._check(sym_m >= 1)
        x_fake = torch.empty((sym_m, 256), dtype=torch.bfloat16, device="cuda")
        w0 = torch.empty((64, 256), dtype=torch.bfloat16, device="cuda")
        w1 = torch.empty((32, 256), dtype=torch.bfloat16, device="cuda")
        outs_fake = torch.ops.piper_kernels.linear_projections.default(
            x_fake, [w0, w1], [None, None]
        )
        assert len(outs_fake) == 2
        assert outs_fake[0].shape == (sym_m, 64)
        assert outs_fake[1].shape == (sym_m, 32)

        q_fake = torch.empty((sym_m, 256), dtype=torch.int8, device="cuda")
        s_fake = torch.empty((sym_m,), dtype=torch.float32, device="cuda")
        wq0 = torch.empty((64, 256), dtype=torch.int8, device="cuda")
        wq1 = torch.empty((32, 256), dtype=torch.int8, device="cuda")
        ws0 = torch.empty((64,), dtype=torch.float32, device="cuda")
        ws1 = torch.empty((32,), dtype=torch.float32, device="cuda")
        outs_i8_fake = torch.ops.piper_kernels.convrot_int8_linear_projections.default(
            q_fake, s_fake, [wq0, wq1], [ws0, ws1], [None, None], torch.bfloat16
        )
        assert len(outs_i8_fake) == 2
        assert outs_i8_fake[0].shape == (sym_m, 64)
        assert outs_i8_fake[1].shape == (sym_m, 32)
        assert outs_i8_fake[0].dtype is torch.bfloat16


def test_meta_and_faketensor_mixed_norm_out_and_single_dense_contracts() -> None:
    x_meta = torch.empty((2, 3, 256), dtype=torch.bfloat16, device="meta")
    nw_meta = torch.empty((256,), dtype=torch.bfloat16, device="meta")
    wt0 = _make_var_trellis(128, 256, device="meta")
    wt1 = _make_var_trellis(64, 256, device="meta")
    wf = torch.empty((32, 256), dtype=torch.bfloat16, device="meta")
    outs_meta = linear_projections(x_meta, [wt0, wt1, wf], norm=Norm.rms(nw_meta, eps=1e-6))
    assert [o.shape for o in outs_meta] == [(2, 3, 128), (2, 3, 64), (2, 3, 32)]

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_m = shape_env.create_unbacked_symint()
        torch._check(sym_m >= 1)
        x_fake = torch.empty((sym_m, 256), dtype=torch.bfloat16, device="cuda")
        w0 = torch.empty((64, 256), dtype=torch.bfloat16, device="cuda")
        (single_fake,) = torch.ops.piper_kernels.linear_projections.default(x_fake, [w0], [None])
        assert single_fake.shape == (sym_m, 64)

        nw_fake = torch.empty((256,), dtype=torch.bfloat16, device="cuda")
        wi_fake = ConvRotInt8Tensor.from_quantized(
            torch.empty((128, 256), dtype=torch.int8, device="cuda"),
            torch.empty((128,), dtype=torch.float32, device="cuda"),
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        o_i_fake, o_d_fake = linear_projections(
            x_fake, [wi_fake, w0], norm=Norm.rms(nw_fake, eps=1e-6)
        )
        assert o_i_fake.shape == (sym_m, 128)
        assert o_d_fake.shape == (sym_m, 64)


def test_custom_op_cpu_and_validation_errors() -> None:
    x_cpu = torch.randn(4, 64, dtype=torch.bfloat16)
    w0 = torch.randn(16, 64, dtype=torch.bfloat16)
    w1 = torch.randn(32, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        torch.ops.piper_kernels.linear_projections.default(x_cpu, [w0, w1], [None, None])

    x_grad = torch.empty((4, 256), dtype=torch.bfloat16, device="meta", requires_grad=True)
    wt0 = _make_var_trellis(32, 256, device="meta")
    wt1 = _make_var_trellis(16, 256, device="meta")
    with pytest.raises(RuntimeError, match="autograd"):
        linear_projections(x_grad, [wt0, wt1])

    with pytest.raises(ValueError, match="non-empty"):
        torch.ops.piper_kernels.linear_projections.default(
            torch.empty((4, 64), dtype=torch.bfloat16, device="meta"), [], []
        )

    wi0 = _make_convrot_int8(32, 256, device="meta")
    wi1 = _make_convrot_int8(16, 256, device="meta")
    with pytest.raises(RuntimeError, match="autograd"):
        linear_projections(x_grad, [wi0, wi1])

    with pytest.raises(ValueError, match="non-empty"):
        torch.ops.piper_kernels.convrot_int8_linear_projections.default(
            torch.empty((4, 64), dtype=torch.int8, device="meta"),
            torch.empty((4,), dtype=torch.float32, device="meta"),
            [],
            [],
            [],
            torch.bfloat16,
        )

    # Public linear_projections on CPU still works for floating-point weights.
    cpu_outs = linear_projections(x_cpu, [w0, w1])
    torch.testing.assert_close(cpu_outs[0], F.linear(x_cpu, w0))
    torch.testing.assert_close(cpu_outs[1], F.linear(x_cpu, w1))


# ---------------------------------------------------------------------------
# GPU ConvRot INT8 multi-projection parity (bit-exact vs linear)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("m", "dims"),
    [
        pytest.param(0, (512, 256), id="m0-p2"),
        pytest.param(1, (512, 256), id="m1-p2-unequal"),
        pytest.param(1, (512, 128, 64), id="m1-p3-qkv"),
        pytest.param(1, (256, 128, 77, 33), id="m1-p4-unaligned-n"),
        pytest.param(1, (128, 64, 96, 32, 48), id="m1-p5-chunked-4+1"),
        pytest.param(1, (64, 32, 48, 16, 80, 24), id="m1-p6-chunked-4+2"),
        pytest.param(2, (512, 128, 64), id="m2-p3-qkv"),
        pytest.param(4, (256, 128, 77, 33), id="m4-p4-unaligned-n"),
        pytest.param(8, (128, 64, 96, 32, 48), id="m8-p5-chunked-4+1"),
        pytest.param(16, (512, 256), id="m16-p2-unequal"),
        pytest.param(32, (64, 32, 48, 16, 80, 24), id="m32-p6-chunked-4+2"),
    ],
)
def test_gpu_convrot_int8_multi_projection_bit_exact(m: int, dims: tuple[int, ...]) -> None:
    device = torch.device("cuda")
    in_features = 512
    ws = [
        _make_convrot_int8(n, in_features, group_size=256, seed=100 + i) for i, n in enumerate(dims)
    ]
    x = torch.randn((m, in_features), dtype=torch.bfloat16, device=device)
    nw = torch.ones((in_features,), dtype=torch.bfloat16, device=device)

    actual = linear_projections(x, ws, norm=Norm.rms(nw, eps=1e-6))
    prepared = prepare_input(x, ws[0], norm=Norm.rms(nw, eps=1e-6))
    expected = tuple(linear(prepared, w) for w in ws)

    assert len(actual) == len(dims)
    for out, ref in zip(actual, expected, strict=True):
        assert out.shape == ref.shape
        assert out.dtype is ref.dtype
        assert out.is_contiguous()
        assert torch.equal(out, ref)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("dtype", "m"),
    [
        pytest.param(torch.bfloat16, 1, id="bf16-m1"),
        pytest.param(torch.bfloat16, 4, id="bf16-m4"),
        pytest.param(torch.float16, 2, id="fp16-m2"),
        pytest.param(torch.float32, 1, id="fp32-m1"),
    ],
)
def test_gpu_convrot_int8_dtypes_mixed_biases_and_static_scale(dtype: torch.dtype, m: int) -> None:
    device = torch.device("cuda")
    in_features = 512
    act_scale = torch.tensor(0.05, dtype=torch.float32, device=device)
    ws = [
        _make_convrot_int8(n, in_features, dtype=dtype, act_scale=act_scale, seed=200 + i)
        for i, n in enumerate((256, 128, 64, 96))
    ]
    b0 = torch.randn((256,), dtype=dtype, device=device) * 0.1
    b2 = torch.randn((64,), dtype=torch.float32, device=device) * 0.1
    b3 = torch.randn((96,), dtype=dtype, device=device) * 0.1
    specs = [(ws[0], b0), ws[1], (ws[2], b2), (ws[3], b3)]

    x = torch.randn((m, in_features), dtype=dtype, device=device)
    actual = linear_projections(x, specs)
    prepared = prepare_input(x, ws[0])
    expected = (
        linear(prepared, ws[0], b0),
        linear(prepared, ws[1]),
        linear(prepared, ws[2], b2),
        linear(prepared, ws[3], b3),
    )
    for out, ref in zip(actual, expected, strict=True):
        assert torch.equal(out, ref)


# ---------------------------------------------------------------------------
# GPU Trellis multi-projection parity (bit-exact vs linear)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("m", "dims"),
    [
        pytest.param(0, (512, 256), id="m0-p2"),
        pytest.param(1, (512, 256), id="m1-p2-unequal"),
        pytest.param(1, (512, 128, 64), id="m1-p3-qkv"),
        pytest.param(1, (256, 128, 64, 32), id="m1-p4-quad"),
        pytest.param(1, (128, 64, 96, 32, 48), id="m1-p5-chunked-4+1"),
        pytest.param(1, (64, 32, 48, 16, 80, 24), id="m1-p6-chunked-4+2"),
        pytest.param(2, (512, 128, 64), id="m2-p3-qkv"),
        pytest.param(4, (256, 128, 64, 32), id="m4-p4-quad"),
        pytest.param(8, (128, 64, 96, 32, 48), id="m8-p5-chunked-4+1"),
        pytest.param(16, (64, 32, 48, 16, 80, 24), id="m16-p6-chunked-4+2"),
    ],
)
def test_gpu_trellis_multi_projection_bit_exact(m: int, dims: tuple[int, ...]) -> None:
    device = torch.device("cuda")
    in_features = 512
    ws = [
        _make_var_trellis(n, in_features, block_size=256, group_size=256, seed=10 + i)
        for i, n in enumerate(dims)
    ]
    x = torch.randn((m, in_features), dtype=torch.bfloat16, device=device)
    nw = torch.ones((in_features,), dtype=torch.bfloat16, device=device)

    actual = linear_projections(x, ws, norm=Norm.rms(nw, eps=1e-6))
    prepared = prepare_input(x, ws[0], norm=Norm.rms(nw, eps=1e-6))
    expected = tuple(linear(prepared, w) for w in ws)

    assert len(actual) == len(dims)
    for out, ref in zip(actual, expected, strict=True):
        assert out.shape == ref.shape
        assert out.dtype is ref.dtype
        assert out.is_contiguous()
        assert torch.equal(out, ref)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("dtype", "block_size"),
    [
        pytest.param(torch.bfloat16, 64, id="bf16-bs64"),
        pytest.param(torch.bfloat16, 128, id="bf16-bs128"),
        pytest.param(torch.bfloat16, 256, id="bf16-bs256"),
        pytest.param(torch.float16, 128, id="fp16-bs128"),
        pytest.param(torch.float32, 256, id="fp32-bs256"),
    ],
)
def test_gpu_trellis_multi_projection_dtypes_blocks_and_biases(
    dtype: torch.dtype,
    block_size: int,
) -> None:
    device = torch.device("cuda")
    in_features = 512
    dims = (128, 64, 96)
    ws = [
        _make_var_trellis(
            n, in_features, block_size=block_size, group_size=256, dtype=dtype, seed=50 + i
        )
        for i, n in enumerate(dims)
    ]
    # Test mixed None, logical_dtype, and float32 biases across siblings.
    biases: list[torch.Tensor | None] = [
        torch.randn((dims[0],), dtype=dtype, device=device) * 0.1,
        None,
        torch.randn((dims[2],), dtype=torch.float32, device=device) * 0.1,
    ]
    specs = list(zip(ws, biases, strict=True))
    x = torch.randn((2, 2, in_features), dtype=dtype, device=device)

    actual = linear_projections(x, specs)
    prepared = prepare_input(x, ws[0])
    expected = tuple(linear(prepared, w, b) for w, b in specs)

    for out, ref in zip(actual, expected, strict=True):
        assert out.shape == ref.shape
        assert out.dtype is ref.dtype
        assert torch.equal(out, ref)


# ---------------------------------------------------------------------------
# GPU floating-point & mixed-format multi-projection parity
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("m", "dtype", "dims"),
    [
        pytest.param(0, torch.bfloat16, (32, 32), id="m0-bf16-gdn-ab"),
        pytest.param(1, torch.bfloat16, (32, 32), id="m1-bf16-gdn-ab"),
        pytest.param(1, torch.bfloat16, (256, 64, 64), id="m1-bf16-qkv"),
        pytest.param(1, torch.bfloat16, (64, 32, 48, 16, 24), id="m1-bf16-p5"),
        pytest.param(2, torch.bfloat16, (256, 64, 64), id="m2-bf16-qkv"),
        pytest.param(4, torch.bfloat16, (64, 32, 48, 16, 24), id="m4-bf16-p5"),
        pytest.param(8, torch.bfloat16, (32, 32), id="m8-bf16-gdn-ab"),
        pytest.param(16, torch.bfloat16, (256, 64, 64), id="m16-bf16-qkv"),
        pytest.param(1, torch.float16, (32, 32), id="m1-fp16-gdn-ab"),
        pytest.param(4, torch.float16, (256, 64, 64), id="m4-fp16-qkv"),
        pytest.param(1, torch.float32, (64, 32, 48, 16, 24), id="m1-fp32-p5"),
        pytest.param(8, torch.float32, (256, 64, 64), id="m8-fp32-qkv"),
        pytest.param(13, torch.bfloat16, (32, 32), id="m13-bf16-narrow-pair"),
        pytest.param(16, torch.float16, (32, 32, 32), id="m16-fp16-narrow-triple"),
        pytest.param(31, torch.float32, (32, 32), id="m31-fp32-narrow-pair"),
    ],
)
def test_gpu_float_multi_projection_parity(
    m: int,
    dtype: torch.dtype,
    dims: tuple[int, ...],
) -> None:
    device = torch.device("cuda")
    in_features = 512
    x = torch.randn((m, in_features), dtype=dtype, device=device)
    ws = [torch.randn((n, in_features), dtype=dtype, device=device) * 0.05 for n in dims]
    bs: list[torch.Tensor | None] = [
        (torch.randn((n,), dtype=dtype, device=device) * 0.1 if i % 2 == 0 else None)
        for i, n in enumerate(dims)
    ]
    specs = list(zip(ws, bs, strict=True))

    actual = linear_projections(x, specs)
    expected = tuple(F.linear(x, w, b) for w, b in specs)

    tol = 2e-2 if dtype is torch.bfloat16 else (5e-3 if dtype is torch.float16 else 1e-4)
    for out, ref in zip(actual, expected, strict=True):
        assert out.shape == ref.shape
        assert out.dtype is ref.dtype
        assert out.is_contiguous()
        if m > 0:
            torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_mixed_formats_views_duplicate_weights_and_autograd() -> None:
    device = torch.device("cuda")
    in_features = 512

    # Interleaved ConvRotInt8 + Trellis + floating-point siblings preserve exact output order.
    wi0 = _make_convrot_int8(192, in_features, seed=3)
    wi1 = _make_convrot_int8(64, in_features, seed=4)
    wt0 = _make_var_trellis(256, in_features, seed=1)
    wt1 = _make_var_trellis(128, in_features, seed=2)
    wf0 = torch.randn((32, in_features), dtype=torch.bfloat16, device=device) * 0.05
    wf1 = torch.randn((32, in_features), dtype=torch.bfloat16, device=device) * 0.05
    nw = torch.ones((in_features,), dtype=torch.bfloat16, device=device)

    x = torch.randn((2, in_features), dtype=torch.bfloat16, device=device)
    outs = linear_projections(x, [wt0, wi0, wf0, wt1, wi1, wf1], norm=Norm.rms(nw, eps=1e-6))
    assert [o.shape for o in outs] == [(2, 256), (2, 192), (2, 32), (2, 128), (2, 64), (2, 32)]

    # Mixed quantized + dense formats fuse rms_norm + norm_out + ConvRot into one pass.
    x_norm = torch.empty_like(x)
    p_t = prepare_input(x, wt0, norm=Norm.rms(nw, eps=1e-6), norm_out=x_norm)
    torch.testing.assert_close(x_norm, rms_norm(x, nw, eps=1e-6), atol=1e-2, rtol=1e-2)
    assert torch.equal(outs[0], linear(p_t, wt0))
    assert torch.equal(outs[1], linear(p_t, wi0))
    assert torch.equal(outs[3], linear(p_t, wt1))
    assert torch.equal(outs[4], linear(p_t, wi1))
    torch.testing.assert_close(outs[2], F.linear(x_norm, wf0), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(outs[5], F.linear(x_norm, wf1), atol=2e-2, rtol=2e-2)

    # Duplicate weight aliasing, 1-D input, and lazy neg view on floating-point siblings.
    x_1d = torch.randn((in_features,), dtype=torch.bfloat16, device=device)
    dup_outs = linear_projections(torch._neg_view(x_1d), [wf0, wf0])
    ref_neg = F.linear(-x_1d, wf0)
    torch.testing.assert_close(dup_outs[0], ref_neg, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dup_outs[1], ref_neg, atol=2e-2, rtol=2e-2)

    # Autograd remains intact for floating-point projections when grad mode is active.
    xg = torch.randn((4, 64), dtype=torch.float32, device=device, requires_grad=True)
    wg0 = torch.randn((16, 64), dtype=torch.float32, device=device, requires_grad=True)
    wg1 = torch.randn((32, 64), dtype=torch.float32, device=device, requires_grad=True)
    og0, og1 = linear_projections(xg, [wg0, wg1])
    (og0.sum() + og1.sum()).backward()
    assert xg.grad is not None
    assert wg0.grad is not None
    assert wg1.grad is not None


# ---------------------------------------------------------------------------
# opcheck, torch.compile(fullgraph=True, dynamic=True), and CUDA Graph tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_opcheck_both_custom_ops() -> None:
    device = torch.device("cuda")
    in_features = 512
    wi0 = _make_convrot_int8(128, in_features, seed=13)
    wi1 = _make_convrot_int8(64, in_features, seed=14)
    wt0 = _make_var_trellis(128, in_features, seed=11)
    wt1 = _make_var_trellis(64, in_features, seed=12)
    bt0 = torch.randn((128,), dtype=torch.bfloat16, device=device) * 0.1
    wf0 = torch.randn((32, in_features), dtype=torch.bfloat16, device=device) * 0.05
    wf1 = torch.randn((32, in_features), dtype=torch.bfloat16, device=device) * 0.05
    bf1 = torch.randn((32,), dtype=torch.bfloat16, device=device) * 0.1

    int8_op = torch.ops.piper_kernels.convrot_int8_linear_projections.default
    trellis_op = torch.ops.piper_kernels.convrot_trellis_linear_projections.default
    float_op = torch.ops.piper_kernels.linear_projections.default

    for m in (1, 4, 32):
        x = torch.randn((m, in_features), dtype=torch.bfloat16, device=device)
        p = prepare_input(x, wt0)
        assert p.scale is not None
        torch.library.opcheck(
            int8_op,
            (
                p.data,
                p.scale,
                [wi0.qdata, wi1.qdata],
                [wi0.scale, wi1.scale],
                [bt0, None],
                torch.bfloat16,
            ),
        )
        torch.library.opcheck(
            trellis_op,
            (
                p.data,
                p.scale,
                [wt0.bitstreams, wt1.bitstreams],
                [wt0.block_scales, wt1.block_scales],
                [wt0.scale, wt1.scale],
                [wt0.row_offsets, wt1.row_offsets],
                [bt0, None],
                256,
                torch.bfloat16,
            ),
        )
        torch.library.opcheck(float_op, (x, [wf0, wf1], [None, bf1]))
        torch.library.opcheck(float_op, (x, [wf1], [bf1]))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_torch_compile_fullgraph_dynamic() -> None:
    device = torch.device("cuda")
    in_features = 512
    wi0 = _make_convrot_int8(192, in_features, seed=23)
    wi1 = _make_convrot_int8(64, in_features, seed=24)
    wt0 = _make_var_trellis(256, in_features, seed=21)
    wt1 = _make_var_trellis(128, in_features, seed=22)
    wf0 = torch.randn((32, in_features), dtype=torch.bfloat16, device=device) * 0.05
    wf1 = torch.randn((32, in_features), dtype=torch.bfloat16, device=device) * 0.05

    captured_targets: list[object] = []

    def inspect_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
        captured_targets.extend(
            node.target for node in gm.graph.nodes if node.op == "call_function"
        )
        return gm.forward

    def fn(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return linear_projections(x, [wi0, wi1, wt0, wt1, wf0, wf1])

    compiled_inspect = torch.compile(fn, fullgraph=True, dynamic=True, backend=inspect_backend)
    _ = compiled_inspect(torch.randn((2, in_features), dtype=torch.bfloat16, device=device))
    assert torch.ops.piper_kernels.convrot_int8_linear_projections.default in captured_targets
    assert torch.ops.piper_kernels.convrot_trellis_linear_projections.default in captured_targets
    assert torch.ops.piper_kernels.linear_projections.default in captured_targets

    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
    for m in (1, 2, 4, 16, 32):
        x = torch.randn((m, in_features), dtype=torch.bfloat16, device=device)
        oi0, oi1, ot0, ot1, of0, of1 = compiled(x)
        p_t = prepare_input(x, wt0)
        assert torch.equal(oi0, linear(p_t, wi0))
        assert torch.equal(oi1, linear(p_t, wi1))
        assert torch.equal(ot0, linear(p_t, wt0))
        assert torch.equal(ot1, linear(p_t, wt1))
        torch.testing.assert_close(of0, F.linear(x, wf0), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(of1, F.linear(x, wf1), atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("m", [1, 2, 4], ids=["graph-m1", "graph-m2", "graph-m4"])
def test_gpu_cuda_graph_capture_and_replay(m: int) -> None:
    device = torch.device("cuda")
    in_features = 512
    wi0 = _make_convrot_int8(192, in_features, seed=33)
    wi1 = _make_convrot_int8(64, in_features, seed=34)
    wt0 = _make_var_trellis(256, in_features, seed=31)
    wt1 = _make_var_trellis(128, in_features, seed=32)
    wf0 = torch.randn((32, in_features), dtype=torch.bfloat16, device=device) * 0.05
    wf1 = torch.randn((32, in_features), dtype=torch.bfloat16, device=device) * 0.05
    nw = torch.ones((in_features,), dtype=torch.bfloat16, device=device)

    x_buf = torch.randn((m, in_features), dtype=torch.bfloat16, device=device)
    _ = linear_projections(x_buf, [wi0, wi1, wt0, wt1, wf0, wf1], norm=Norm.rms(nw, eps=1e-6))
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        oi0, oi1, ot0, ot1, of0, of1 = linear_projections(
            x_buf, [wi0, wi1, wt0, wt1, wf0, wf1], norm=Norm.rms(nw, eps=1e-6)
        )
    torch.cuda.synchronize()

    x_new = torch.randn((m, in_features), dtype=torch.bfloat16, device=device)
    x_buf.copy_(x_new)
    graph.replay()
    torch.cuda.synchronize()

    x_norm = torch.empty_like(x_new)
    p_t = prepare_input(x_new, wt0, norm=Norm.rms(nw, eps=1e-6), norm_out=x_norm)
    assert torch.equal(oi0, linear(p_t, wi0))
    assert torch.equal(oi1, linear(p_t, wi1))
    assert torch.equal(ot0, linear(p_t, wt0))
    assert torch.equal(ot1, linear(p_t, wt1))
    torch.testing.assert_close(of0, F.linear(x_norm, wf0), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(of1, F.linear(x_norm, wf1), atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("m", "dtype", "out_features"),
    [
        pytest.param(0, torch.bfloat16, 64, id="m0-bf16-n64"),
        pytest.param(1, torch.bfloat16, 32, id="m1-bf16-n32"),
        pytest.param(1, torch.bfloat16, 64, id="m1-bf16-n64"),
        pytest.param(1, torch.bfloat16, 128, id="m1-bf16-n128"),
        pytest.param(1, torch.bfloat16, 256, id="m1-bf16-n256"),
        pytest.param(1, torch.bfloat16, 512, id="m1-bf16-n512"),
        pytest.param(2, torch.bfloat16, 128, id="m2-bf16-n128"),
        pytest.param(4, torch.bfloat16, 64, id="m4-bf16-n64"),
        pytest.param(8, torch.bfloat16, 256, id="m8-bf16-n256"),
        pytest.param(16, torch.bfloat16, 512, id="m16-bf16-n512"),
        pytest.param(1, torch.float16, 64, id="m1-fp16-n64"),
        pytest.param(4, torch.float16, 256, id="m4-fp16-n256"),
        pytest.param(1, torch.float32, 32, id="m1-fp32-n32"),
        pytest.param(8, torch.float32, 128, id="m8-fp32-n128"),
    ],
)
def test_gpu_single_narrow_float_projection_parity(
    m: int,
    dtype: torch.dtype,
    out_features: int,
) -> None:
    device = torch.device("cuda")
    in_features = 512
    x = torch.randn((m, in_features), dtype=dtype, device=device)
    w = torch.randn((out_features, in_features), dtype=dtype, device=device) * 0.05
    b = torch.randn((out_features,), dtype=dtype, device=device) * 0.1

    (out_nobias,) = linear_projections(x, [w])
    (out_bias,) = linear_projections(x, [(w, b)])
    ref_nobias = F.linear(x, w)
    ref_bias = F.linear(x, w, b)

    tol = 2e-2 if dtype is torch.bfloat16 else (5e-3 if dtype is torch.float16 else 1e-4)
    assert out_nobias.shape == ref_nobias.shape
    assert out_nobias.dtype is dtype
    assert out_bias.shape == ref_bias.shape
    assert out_bias.dtype is dtype
    if m > 0:
        torch.testing.assert_close(out_nobias, ref_nobias, atol=tol, rtol=tol)
        torch.testing.assert_close(out_bias, ref_bias, atol=tol, rtol=tol)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("quant_kind", ["trellis", "int8"])
@pytest.mark.parametrize("dense_first", [False, True], ids=["quant-first", "dense-first"])
def test_gpu_mixed_quantized_and_narrow_dense_fused_norm_out_dispatch(
    quant_kind: str,
    dense_first: bool,
) -> None:
    """Mixed quantized + narrow dense siblings fuse norm_out and use narrow Triton GEMV."""
    device = torch.device("cuda")
    in_features = 512
    if quant_kind == "trellis":
        wq0 = _make_var_trellis(256, in_features, seed=71)
        wq1 = _make_var_trellis(128, in_features, seed=72)
    else:
        wq0 = _make_convrot_int8(256, in_features, seed=71)
        wq1 = _make_convrot_int8(128, in_features, seed=72)
    w_narrow = torch.randn((64, in_features), dtype=torch.bfloat16, device=device) * 0.05
    b_narrow = torch.randn((64,), dtype=torch.bfloat16, device=device) * 0.1
    nw = torch.ones((in_features,), dtype=torch.bfloat16, device=device)

    specs: list[torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]] = (
        [(w_narrow, b_narrow), wq0, wq1] if dense_first else [wq0, wq1, (w_narrow, b_narrow)]
    )

    for m in (1, 4):
        x = torch.randn((m, in_features), dtype=torch.bfloat16, device=device)
        res = torch.randn_like(x)
        res_ref = res.clone()
        # Warm up kernels before recording launches.
        _ = linear_projections(x, specs, residual=res.clone(), norm=Norm.rms(nw, eps=1e-6))
        with capture_triton_launches() as launches:
            outs = linear_projections(
                x,
                specs,
                residual=res,
                norm=Norm.rms(nw, eps=1e-6),
            )
        assert launches.count("convrot_int8_rms_norm_rotate_quantize_rows_kernel") == 1, launches
        assert not any("rms_norm_kernel" in n for n in launches), launches
        assert not any(n == "convrot_int8_rotate_quantize_rows_kernel" for n in launches), launches
        assert "linear_unquantized_multi_gemv_kernel" in launches, launches

        x_norm = torch.empty_like(x)
        p_ref = prepare_input(
            x, wq0, residual=res_ref, norm=Norm.rms(nw, eps=1e-6), norm_out=x_norm
        )
        assert torch.equal(res, res_ref)
        if dense_first:
            od, o0, o1 = outs
        else:
            o0, o1, od = outs
        assert torch.equal(o0, linear(p_ref, wq0))
        assert torch.equal(o1, linear(p_ref, wq1))
        torch.testing.assert_close(od, F.linear(x_norm, w_narrow, b_narrow), atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_mixed_wide_dense_fuses_norm_out_without_narrow_gemv() -> None:
    """Wide single dense siblings (> 256 or K > 4096) fuse norm_out while staying on BLAS."""
    device = torch.device("cuda")
    in_features = 512
    wq = _make_var_trellis(128, in_features, seed=75)
    w_wide = torch.randn((512, in_features), dtype=torch.bfloat16, device=device) * 0.05
    nw = torch.ones((in_features,), dtype=torch.bfloat16, device=device)
    x1 = torch.randn((1, in_features), dtype=torch.bfloat16, device=device)
    _ = linear_projections(x1, [wq, w_wide], norm=Norm.rms(nw, eps=1e-6))
    with capture_triton_launches() as wide_launches:
        ow0, ow_d = linear_projections(x1, [wq, w_wide], norm=Norm.rms(nw, eps=1e-6))
    assert wide_launches.count("convrot_int8_rms_norm_rotate_quantize_rows_kernel") == 1, (
        wide_launches
    )
    assert not any("rms_norm_kernel" in n for n in wide_launches), wide_launches
    assert "linear_unquantized_multi_gemv_kernel" not in wide_launches, wide_launches
    x_norm1 = torch.empty_like(x1)
    p1 = prepare_input(x1, wq, norm=Norm.rms(nw, eps=1e-6), norm_out=x_norm1)
    assert torch.equal(ow0, linear(p1, wq))
    torch.testing.assert_close(ow_d, F.linear(x_norm1, w_wide), atol=2e-2, rtol=2e-2)

    wide_k = 8192
    x_8k = torch.randn((1, wide_k), dtype=torch.bfloat16, device=device)
    nw_8k = torch.ones((wide_k,), dtype=torch.bfloat16, device=device)
    wq_8k = _make_convrot_int8(64, wide_k, seed=79)
    wd_8k = torch.randn((64, wide_k), dtype=torch.bfloat16, device=device) * 0.05
    _ = linear_projections(x_8k, [wq_8k, wd_8k], norm=Norm.rms(nw_8k, eps=1e-6))
    with capture_triton_launches() as launches_8k:
        linear_projections(x_8k, [wq_8k, wd_8k], norm=Norm.rms(nw_8k, eps=1e-6))
    assert launches_8k.count("convrot_int8_rms_norm_rotate_quantize_rows_kernel") == 1, launches_8k
    assert not any("rms_norm_kernel" in n for n in launches_8k), launches_8k
    assert "linear_unquantized_multi_gemv_kernel" not in launches_8k, launches_8k


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_mixed_norm_out_narrow_dense_torch_compile_fullgraph_dynamic() -> None:
    """Full-graph dynamic compile preserves fused norm_out and narrow single-dense custom op."""
    device = torch.device("cuda")
    in_features = 512
    wt0 = _make_var_trellis(256, in_features, seed=81)
    wt1 = _make_var_trellis(128, in_features, seed=82)
    w_ab = torch.randn((64, in_features), dtype=torch.bfloat16, device=device) * 0.05
    nw = torch.ones((in_features,), dtype=torch.bfloat16, device=device)

    counter = CompileCounterWithBackend("inductor")

    def fn(x: torch.Tensor, res: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return linear_projections(x, [wt0, wt1, w_ab], residual=res, norm=Norm.rms(nw, eps=1e-6))

    compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for m in (3, 2, 4, 8, 16, 64, 68, 1):
            x = torch.randn((m, in_features), dtype=torch.bfloat16, device=device)
            res_c = torch.randn_like(x)
            res_e = res_c.clone()
            with capture_triton_launches() as launches:
                o0, o1, o_ab = compiled(x, res_c)
            assert launches.count("convrot_int8_rms_norm_rotate_quantize_rows_kernel") == 1, (
                m,
                launches,
            )
            assert not any("rms_norm_kernel" in n for n in launches), (m, launches)
            # w_ab=(64, 512): padded_rows * 64 * 512 < 2^21 for m <= 60 (CUDA) / <= 64 (ROCm).
            expect_fused = m <= 16 or (m == 64 and torch.version.hip is not None)
            assert ("linear_unquantized_multi_gemv_kernel" in launches) is expect_fused, (
                m,
                launches,
            )
            x_norm = torch.empty_like(x)
            p_e = prepare_input(
                x, wt0, residual=res_e, norm=Norm.rms(nw, eps=1e-6), norm_out=x_norm
            )
            assert torch.equal(res_c, res_e)
            assert torch.equal(o0, linear(p_e, wt0))
            assert torch.equal(o1, linear(p_e, wt1))
            torch.testing.assert_close(o_ab, F.linear(x_norm, w_ab), atol=2e-2, rtol=2e-2)
            if m == 68:
                assert counter.frame_count == 1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_unquantized_narrow_mac_budget_dispatch_and_parity() -> None:
    """Regression for #842: narrow BF16 siblings fuse past M=8 while heavy chunks stay on BLAS."""
    device = torch.device("cuda")
    is_cuda = torch.version.hip is None
    gen = torch.Generator(device="cpu").manual_seed(842)

    def _rand_bf16(shape: tuple[int, ...], scale: float) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(
            device=device, dtype=torch.bfloat16
        )

    def _ref(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        return F.linear(x.float(), w.float(), None if b is None else b.float()).to(x.dtype)

    def _check_dispatch(
        specs: list[torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]],
        in_features: int,
        cases: tuple[tuple[int, bool], ...],
        *,
        leading_batch: int | None = None,
    ) -> None:
        for m, expect_fused in cases:
            x_shape = (m, in_features) if leading_batch is None else (leading_batch, m, in_features)
            x = _rand_bf16(x_shape, 1.0)
            _ = linear_projections(x, specs)
            with capture_triton_launches() as launches:
                outs = linear_projections(x, specs)
            assert ("linear_unquantized_multi_gemv_kernel" in launches) is expect_fused, (
                in_features,
                m,
                launches,
            )
            for out, spec in zip(outs, specs, strict=True):
                w, b = spec if isinstance(spec, tuple) else (spec, None)
                torch.testing.assert_close(out, _ref(x, w, b), atol=2e-2, rtol=2e-2)

    # 1. Exact #842 shape: 2x (32, 2048) fuses through M=64 (incl. M=9/61) and yields at M=65.
    _check_dispatch(
        [
            (_rand_bf16((32, 2048), 2048**-0.5), _rand_bf16((32,), 0.1)),
            _rand_bf16((32, 2048), 2048**-0.5),
        ],
        2048,
        ((9, True), (12, True), (16, True), (32, True), (61, True), (64, True), (65, False)),
        leading_batch=1,
    )
    # 2. Single narrow (64, 2048): fuses through M=12 (<2M MACs CUDA); M=13 pads to 16 -> BLAS CUDA.
    _check_dispatch(
        [_rand_bf16((64, 2048), 2048**-0.5)],
        2048,
        ((9, True), (12, True), (13, not is_cuda), (17, False)),
    )
    # 3. Medium-wide 2x (256, 4096): fuses at M=4 (8.39M MACs) and yields to BLAS at M=8 (16.8M).
    _check_dispatch(
        [_rand_bf16((256, 4096), 4096**-0.5), _rand_bf16((256, 4096), 4096**-0.5)],
        4096,
        ((4, True), (8, False)),
    )
    # 4. Large-K (K=5120) narrow siblings stay fused within MAC budget; K=16384 yields to BLAS.
    _check_dispatch(
        [_rand_bf16((32, 5120), 5120**-0.5), _rand_bf16((32, 5120), 5120**-0.5)],
        5120,
        ((8, True), (12, True), (28, False)),
    )
    _check_dispatch(
        [_rand_bf16((32, 16384), 16384**-0.5), _rand_bf16((32, 16384), 16384**-0.5)],
        16384,
        ((8, False),),
    )
    # 5. Small-K per-CTA floor (eff_k=max(K, 512)): 2x(16, 128) fuses at M=512 and yields at M=516.
    _check_dispatch(
        [_rand_bf16((16, 128), 128**-0.5), _rand_bf16((16, 128), 128**-0.5)],
        128,
        ((512, True), (516, False)),
    )
    # 6. Consistency: empty sibling + wide N=512 stays on BLAS, and 5-sibling (4 wide + 1 narrow)
    #    fuses only the narrow trailing chunk at M=12 while keeping the wide chunk on BLAS.
    w_wide = _rand_bf16((512, 512), 512**-0.5)
    w_empty = torch.empty((0, 512), dtype=torch.bfloat16, device=device)
    x1 = _rand_bf16((1, 512), 1.0)
    with capture_triton_launches() as launches:
        ow, oe = linear_projections(x1, [w_wide, w_empty])
    assert "linear_unquantized_multi_gemv_kernel" not in launches, launches
    assert oe.shape == (1, 0)
    torch.testing.assert_close(ow, _ref(x1, w_wide), atol=2e-2, rtol=2e-2)

    w_heavy = _rand_bf16((1024, 512), 512**-0.5)
    w_narrow = _rand_bf16((64, 512), 512**-0.5)
    x12 = _rand_bf16((12, 512), 1.0)
    ws_five = [w_heavy, w_heavy, w_heavy, w_heavy, w_narrow]
    _ = linear_projections(x12, ws_five)
    with capture_triton_launches() as launches:
        outs_five = linear_projections(x12, ws_five)
    assert launches.count("linear_unquantized_multi_gemv_kernel") == 1, launches
    torch.testing.assert_close(outs_five[0], _ref(x12, w_heavy), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(outs_five[4], _ref(x12, w_narrow), atol=2e-2, rtol=2e-2)
