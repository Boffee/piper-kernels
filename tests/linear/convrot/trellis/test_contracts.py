"""Core tensor, validation, reference, and tuning contracts for ``ConvRotTrellisTensor``."""

from __future__ import annotations

import io
from dataclasses import replace
from itertools import product
from typing import Any

import pytest
import torch
from _compile_capture import TargetCapturePass
from _trellis_fixtures import uniform_to_variable
from _triton_inspection import record_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.nn import functional as F  # noqa: N812

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import (
    DispatchThreshold,
    TraitTable,
    WarpTileConfig,
    WaveSchedule,
    WaveTile,
)
from piper_kernels.ops import ffn, linear, linear_projections, prepare_input
from piper_kernels.ops._linear.convrot.trellis import reference as trellis_reference
from piper_kernels.ops._linear.convrot.trellis._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.trellis._amd import tuning as amd_tuning
from piper_kernels.ops._linear.convrot.trellis._nvidia import backend as nvidia_backend
from piper_kernels.ops._linear.convrot.trellis._nvidia import tuning as nvidia_tuning
from piper_kernels.ops._linear.convrot.trellis.contracts import (
    TRELLIS_GEMM_SPLITK_MAX,
    TRELLIS_GEMM_SPLITK_MAX_PART_BYTES,
    LinearPlanInputs,
    default_w8a8_scratch_budget,
    gemm_max_split_k,
)
from piper_kernels.weights import ConvRotTrellisTensor
from piper_kernels.weights.trellis import TrellisHessian

from ._helpers import (
    gpu_mark,
    make_trellis_inputs,
    make_weight,
    nvidia_mark,
    plan_amd_gemm,
    plan_nvidia_gemm,
    plan_nvidia_gemv,
    row_offsets_from_widths,
    tolerance,
    variable_row_widths,
)

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _w_storage(w: ConvRotTrellisTensor) -> tuple[Any, ...]:
    return (w.bitstreams, w.block_scales, w.scale, w.row_offsets)


def _plan_inp(
    target: AcceleratorTarget, rows: int, out_f: int, in_f: int, **kw: Any
) -> LinearPlanInputs:
    kw.setdefault("block_size", 256)
    kw.setdefault("num_sms", 170)
    return LinearPlanInputs(target=target, rows=rows, out_features=out_f, in_features=in_f, **kw)


def _assert_exact_seq(got: Any, exp: Any) -> None:
    for g, e in zip(got, exp, strict=True):
        torch.testing.assert_close(g, e, rtol=0, atol=0)


def test_from_quantized_reuses_contiguous_storage_and_canonicalizes_strided() -> None:
    bs, bsc, scale, offsets = make_trellis_inputs(8, 256, block_size=128)
    flat_scale = scale.view(-1)
    reused = ConvRotTrellisTensor.from_quantized(
        bs, bsc, flat_scale, offsets, block_size=128, group_size=64, logical_dtype=_FP16
    )
    assert (reused.shape, reused.dtype, reused.scale.shape) == ((8, 256), _FP16, (8, 1))
    assert [t.data_ptr() for t in _w_storage(reused)] == [
        t.data_ptr() for t in (bs, bsc, flat_scale, offsets)
    ]

    var_off = row_offsets_from_widths(variable_row_widths(8, 128))
    var_bs = torch.randint(0, 256, (2 * int(var_off[-1].item()),), dtype=torch.uint8)
    var_reused = ConvRotTrellisTensor.from_quantized(
        var_bs, bsc, flat_scale, var_off, block_size=128, group_size=64
    )
    assert var_reused.row_offsets is not None
    assert (var_reused.bitstreams.data_ptr(), var_reused.row_offsets.data_ptr()) == (
        var_bs.data_ptr(),
        var_off.data_ptr(),
    )

    s_bs, s_sc = torch.stack((bs, bs), dim=-1)[..., 0], bsc.t().contiguous().t()
    s_scale, s_off = (
        torch.stack((flat_scale, flat_scale), dim=1)[:, 0],
        torch.stack((offsets, offsets), dim=1)[:, 0],
    )
    assert not any(t.is_contiguous() for t in (s_bs, s_scale, s_off))
    canon = ConvRotTrellisTensor.from_quantized(
        s_bs, s_sc, s_scale, s_off, block_size=128, group_size=64
    )
    assert all(t.is_contiguous() for t in _w_storage(canon))
    assert torch.equal(canon.dequantize(_FP32), reused.dequantize(_FP32))


def test_from_hp_cpu_rejection() -> None:
    w = torch.randn(4, 256, dtype=_BF16)
    for kw, match in (
        ({"code_bits": 4.5}, "NVIDIA CUDA device"),
        ({"code_bits": torch.tensor([3.0, 4.0, 4.5, 5.0])}, "NVIDIA CUDA device"),
        ({"code_bits": 4.5, "hessian_damping": 0.01}, "hessian_damping requires hessian"),
    ):
        with pytest.raises(ValueError, match=match):
            ConvRotTrellisTensor.from_hp(w, group_size=64, **kw)


@pytest.mark.gpu
@nvidia_mark
def test_gpu_from_hp_forwards_hessian() -> None:
    torch.manual_seed(995)
    w = (torch.randn(16, 512, dtype=_BF16, device="cuda") * 0.02).contiguous()
    h = torch.eye(512, device="cuda") + 0.25
    pre = ConvRotTrellisTensor.from_hp(
        w, group_size=256, code_bits=3.0, hessian=TrellisHessian.from_hessian(h, group_size=256)
    )
    raw = ConvRotTrellisTensor.from_hp(w, group_size=256, code_bits=3.0, hessian=h)
    assert all(
        torch.equal(a, b) for a, b in zip(_w_storage(pre)[:3], _w_storage(raw)[:3], strict=True)
    )
    x = torch.randn(4, 512, dtype=_BF16, device="cuda") * 0.1
    rtol, atol = tolerance(_BF16)
    torch.testing.assert_close(
        F.linear(x, pre), F.linear(x, pre.dequantize()), rtol=rtol, atol=atol
    )


def test_views_transpose_conversion_serialization_and_matmul_contracts() -> None:
    w = make_weight(
        7, 256, block_size=128, group_size=64, dtype=_BF16, row_widths=variable_row_widths(7, 128)
    )
    x, bias = torch.randn(3, 256, dtype=_BF16), torch.randn(7, dtype=_FP32)

    assert w.t().shape == (256, 7)
    assert all(v.transposed for v in (w.transpose(0, 1), w.mT, w.permute(1, 0)))
    assert torch._C._is_alias_of(w.t(), w)
    assert torch.equal(w.t().dequantize(_FP32), w.dequantize(_FP32).t())
    deq = w.dequantize()
    for view in (w.view(w.shape), w.as_strided(w.shape, w.stride()), w.clone(), w.detach()):
        assert torch.equal(view.dequantize(), deq)

    fp16, copied = w.to(_FP16), w.to(dtype=_FP32, copy=True)
    assert (fp16.dtype, copied.dtype) == (_FP16, _FP32)
    assert fp16.bitstreams is w.bitstreams
    assert not torch._C._is_alias_of(copied, w)

    buf = io.BytesIO()
    torch.save(w.t(), buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=False)
    assert (type(loaded), loaded.transposed) == (ConvRotTrellisTensor, True)
    assert torch.equal(loaded.dequantize(_FP32), w.t().dequantize(_FP32))

    # CPU execution rejection across matmul entry points and small-block (bs=16, gs=16) linear.
    w_sm = make_weight(8, 64, block_size=16, group_size=16, dtype=_BF16, bytes_per_block=8)
    x_sm, b_sm = torch.randn(3, 64, dtype=_BF16), torch.randn(8, dtype=_FP32)
    for call in (
        lambda: F.linear(x, w),
        lambda: F.linear(x, w, bias),
        lambda: x @ w.t(),
        lambda: torch.mm(x, w.t()),
        lambda: torch.addmm(bias, x, w.t()),
        lambda: F.linear(x_sm, w_sm, b_sm),
    ):
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            call()
    assert trellis_reference.linear_w8a8(x_sm, *_w_storage(w_sm), b_sm, 16, 16).shape == (3, 8)


@pytest.mark.gpu
@gpu_mark
def test_gpu_matmul_and_addmm_contracts() -> None:
    w = make_weight(
        7,
        256,
        block_size=128,
        group_size=64,
        dtype=_BF16,
        device="cuda",
        row_widths=variable_row_widths(7, 128),
    )
    x = torch.randn(3, 256, dtype=_BF16, device="cuda")
    bias = torch.randn(7, dtype=_FP32, device="cuda")
    exp = F.linear(x, w)
    assert torch.equal(x @ w.t(), exp)
    assert torch.equal(torch.mm(x, w.t()), exp)
    assert torch.equal(torch.addmm(bias, x, w.t()), F.linear(x, w, bias))


def test_unsupported_block1_operations_raise_not_implemented() -> None:
    w = make_weight(4, 256, block_size=256, group_size=64)
    x, idx = torch.randn(2, 256, dtype=_BF16), torch.tensor([0, 2])
    z4_256 = torch.zeros(4, 256, dtype=_BF16)
    z4_2, z2_256 = torch.zeros(4, 2, dtype=_BF16), torch.zeros(2, 256, dtype=_BF16)
    for call in (
        lambda: F.embedding(idx, w.t()),
        lambda: F.embedding(idx, w, max_norm=1.0),
        lambda: w.add_(z4_256),
        lambda: w.addmm_(z4_2, z2_256),
        lambda: torch.ops.aten.add_.Tensor(w, z4_256),
        lambda: torch.ops.aten.addmm_.default(w, z4_2, z2_256),
        lambda: w.split(2, dim=0),
        lambda: w.new_zeros((2, 256)),
        lambda: w.view(-1),
        lambda: w[:2],
        lambda: F.linear(torch.randn(2, 4, dtype=_BF16), w.t()),
        lambda: torch.addmm(torch.zeros(4), x, w.t(), alpha=0.5, beta=1),
    ):
        with pytest.raises(NotImplementedError):
            call()


def test_boundary_validation_and_autograd_rejection() -> None:
    bs, bsc, scale, off = make_trellis_inputs(4, 256, block_size=128)
    unaligned_bs = torch.zeros(bs.numel() + 4, dtype=torch.uint8)[1 : 1 + bs.numel()]

    def _fq(
        b: torch.Tensor = bs, s: torch.Tensor = bsc, sc: torch.Tensor = scale, **kw: Any
    ) -> Any:
        kw.setdefault("block_size", 128)
        kw.setdefault("group_size", 64)
        return ConvRotTrellisTensor.from_quantized(b, s, sc, off, **kw)

    for match, call in (
        ("group size", lambda: _fq(group_size=32)),
        ("divisible by group size", lambda: _fq(bs[: bs.numel() // 2], bsc[:, :1], group_size=256)),
        ("logical dtype", lambda: _fq(logical_dtype=torch.int8)),
        ("share a device", lambda: _fq(bs.to("meta"))),
        ("1-D uint8", lambda: _fq(bs.view(4, 2, -1))),
        ("byte length must be a multiple of 4", lambda: _fq(bs[:-1])),
        ("storage offset must be 4-byte aligned", lambda: _fq(unaligned_bs)),
        (
            "must be contiguous",
            lambda: ConvRotTrellisTensor(
                torch.stack((bs, bs), dim=-1)[..., 0],
                bsc,
                scale,
                block_size=128,
                group_size=64,
                row_offsets=off,
            ),
        ),
    ):
        with pytest.raises(ValueError, match=match):
            call()

    w = _fq(logical_dtype=_BF16)
    x = torch.randn(2, 256, dtype=_BF16)
    for match, call in (
        ("expected 256", lambda: F.linear(torch.randn(2, 128, dtype=_BF16), w)),
        ("logical dtype", lambda: F.linear(torch.randn(2, 256, dtype=_FP32), w)),
        ("bias must have shape", lambda: F.linear(x, w, torch.zeros(3))),
        ("bias dtype", lambda: F.linear(x, w, torch.zeros(4, dtype=torch.int32))),
        ("dequantization output dtype", lambda: w.dequantize(torch.int8)),
    ):
        with pytest.raises(ValueError, match=match):
            call()

    # Reverse-mode autograd and forward-mode AD are rejected on every linear entry point.
    w_grad = _fq(sc=scale.clone().requires_grad_(True))
    w8 = make_weight(8, 256, block_size=128, group_size=64, dtype=_BF16)
    bias8 = torch.zeros(8, dtype=_FP32)
    with forward_ad.dual_level():
        dual_x = forward_ad.make_dual(x, torch.ones_like(x))
        dual_b = forward_ad.make_dual(bias8, torch.ones_like(bias8))
        for call in (
            lambda: F.linear(x.clone().requires_grad_(True), w),
            lambda: F.linear(x, w_grad),
            lambda: F.linear(x, w, torch.zeros(4, dtype=_FP32, requires_grad=True)),
            lambda: F.linear(dual_x, w8),
            lambda: F.linear(x, w8, dual_b),
            lambda: linear(dual_x, w8),
            lambda: prepare_input(dual_x, w8),
            lambda: linear_projections(dual_x, [w8, w8]),
        ):
            with pytest.raises(RuntimeError, match="does not support autograd"):
                call()


def test_direct_custom_ops_cpu_validation_and_error_precedence() -> None:
    lin_op = torch.ops.piper_kernels.convrot_trellis_linear.default
    proj_op = torch.ops.piper_kernels.convrot_trellis_linear_projections.default
    w0 = make_weight(8, 256, block_size=128, group_size=64, dtype=_BF16, seed=1601)
    w1 = make_weight(12, 256, block_size=128, group_size=64, dtype=_BF16, seed=1602)
    x_cpu = torch.randn(2, 256, dtype=_BF16)
    q_cpu = torch.randint(-127, 127, (2, 256), dtype=torch.int8)
    s_cpu = torch.ones(2, dtype=_FP32)
    w0_s = _w_storage(w0)
    pair = (
        [w0.bitstreams, w1.bitstreams],
        [w0.block_scales, w1.block_scales],
        [w0.scale, w1.scale],
        [w0.row_offsets, w1.row_offsets],
        [None, None],
    )
    cpu_err = "requires a supported CUDA or ROCm GPU"

    # Metadata errors precede CPU rejection on direct custom_op calls.
    for match, call in (
        ("expected 256", lambda: lin_op(torch.randn(2, 128, dtype=_BF16), *w0_s, None, 128, 64)),
        (
            "bias must have shape",
            lambda: lin_op(x_cpu, *w0_s, torch.zeros(3, dtype=_FP32), 128, 64),
        ),
        ("logical_dtype", lambda: lin_op(q_cpu, *w0_s, None, 128, 64, s_cpu, None)),
        (cpu_err, lambda: lin_op(x_cpu, *w0_s, None, 128, 64)),
        (cpu_err, lambda: lin_op(q_cpu, *w0_s, None, 128, 64, s_cpu, _BF16)),
        ("expected 256", lambda: proj_op(q_cpu[:, :128], s_cpu, *pair, 128, _BF16)),
        (cpu_err, lambda: proj_op(q_cpu, s_cpu, *pair, 128, _BF16)),
    ):
        with pytest.raises(ValueError, match=match):
            call()


@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
def test_meta_and_fake_tensor_shape_inference(variable_rows: bool) -> None:
    rw = variable_row_widths(6, 128) if variable_rows else None
    meta_w = make_weight(
        6, 256, block_size=128, group_size=64, dtype=_BF16, device="meta", row_widths=rw
    )
    meta_out = F.linear(
        torch.empty(2, 3, 256, dtype=_BF16, device="meta"),
        meta_w,
        torch.empty(6, dtype=_FP32, device="meta"),
    )
    assert (meta_w.dequantize(_FP16).shape, meta_w.dequantize(_FP16).dtype) == ((6, 256), _FP16)
    assert meta_w.t().dequantize().shape == (256, 6)
    assert (meta_out.device.type, meta_out.dtype, meta_out.shape) == ("meta", _BF16, (2, 3, 6))

    with FakeTensorMode():
        fake_w = make_weight(
            6, 256, block_size=128, group_size=64, dtype=_FP16, device="cuda", row_widths=rw
        )
        fake_out = F.linear(torch.empty(5, 256, dtype=_FP16, device="cuda"), fake_w)
        assert (fake_out.shape, fake_out.dtype, fake_w.dequantize().shape) == (
            (5, 6),
            _FP16,
            (6, 256),
        )


def test_direct_custom_ops_dynamic_symint_fake_tracing() -> None:
    lin_op = torch.ops.piper_kernels.convrot_trellis_linear.default
    proj_op = torch.ops.piper_kernels.convrot_trellis_linear_projections.default
    shape_env = ShapeEnv(specialize_zero_one=False)
    with FakeTensorMode(shape_env=shape_env):
        m, n0, n1, bpr, bs, gs = (shape_env.create_unbacked_symint() for _ in range(6))
        for sym, lo in ((m, 1), (n0, 1), (n1, 1), (bpr, 1), (bs, 16), (gs, 16)):
            torch._check(sym >= lo)
        k = bpr * bs

        def _f(shape: tuple[Any, ...], dt: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dt, device="cuda")

        x, q, s = _f((m, k), _BF16), _f((m, k), torch.int8), _f((m,), _FP32)
        bs0, bs1, bs_u0 = (
            _f((1024,), torch.uint8),
            _f((1024,), torch.uint8),
            _f((n0, bpr * 64), torch.uint8),
        )
        bsc, sc = (
            [_f((n0, bpr), torch.uint8), _f((n1, bpr), torch.uint8)],
            [_f((n0, 1), _FP32), _f((n1, 1), _FP32)],
        )
        ro0, ro1, b0 = _f((n0 + 1,), torch.int32), _f((n1 + 1,), torch.int32), _f((n0,), _FP32)

        out_unprep = lin_op(x, bs0, bsc[0], sc[0], ro0, b0, bs, gs)
        assert (out_unprep.shape, out_unprep.dtype) == ((m, n0), _BF16)
        out_p = lin_op(q, bs0, bsc[0], sc[0], ro0, b0, bs, gs, s, _FP16)
        assert (out_p.shape, out_p.dtype) == ((m, n0), _FP16)
        assert lin_op(x, bs_u0, bsc[0], sc[0], None, b0, bs, gs).shape == (m, n0)

        for bs_pair, ro_pair in (([bs0, bs1], [ro0, ro1]), ([bs_u0, bs1], [None, ro1])):
            outs = proj_op(q, s, bs_pair, bsc, sc, ro_pair, [b0, None], bs, _BF16)
            assert [(o.shape, o.dtype) for o in outs] == [((m, n0), _BF16), ((m, n1), _BF16)]


@pytest.mark.parametrize("dtype", [_FP16, _BF16, _FP32], ids=str)
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
@pytest.mark.parametrize(("bs", "in_f", "gs"), [(256, 256, 64), (128, 384, 16), (16, 64, 16)])
def test_reference_linear_matches_dequantized(
    dtype: torch.dtype, variable_rows: bool, bs: int, in_f: int, gs: int
) -> None:
    out_f = 9
    w = make_weight(
        out_f,
        in_f,
        block_size=bs,
        group_size=gs,
        dtype=dtype,
        row_widths=variable_row_widths(out_f, bs) if variable_rows else None,
        seed=out_f + bs,
    )
    bias = torch.randn(out_f, dtype=_FP32)
    for shape in ((in_f,), (2, 3, in_f)):
        x = torch.randn(shape, dtype=dtype) * 0.1
        actual = trellis_reference.linear_w8a8(x, *_w_storage(w), bias, bs, gs)
        assert (actual.dtype, actual.shape) == (dtype, (*shape[:-1], out_f))
        torch.testing.assert_close(
            actual, F.linear(x.float(), w.dequantize(_FP32), bias).to(dtype), rtol=5e-2, atol=5e-2
        )
    assert trellis_reference.linear_w8a8(
        torch.empty(0, in_f, dtype=dtype), *_w_storage(w), None, bs, gs
    ).shape == (0, out_f)
    empty_w = make_weight(out_f, 0, block_size=bs, group_size=gs, dtype=dtype)
    assert torch.equal(
        trellis_reference.linear_w8a8(
            torch.randn(2, 0, dtype=dtype), *_w_storage(empty_w), bias, bs, gs
        ),
        bias.to(dtype).expand(2, out_f),
    )


@pytest.mark.gpu
@gpu_mark
def test_gpu_autocast_and_aot_eager_compile() -> None:
    w = make_weight(6, 256, block_size=128, group_size=64, dtype=_FP32, device="cuda")
    x = torch.randn(4, 256, dtype=_BF16, device="cuda")
    with torch.amp.autocast("cuda", dtype=_BF16):
        auto_out = F.linear(x, w)
    bf16_w = w.to(_BF16)
    assert auto_out.dtype is _BF16
    torch.testing.assert_close(auto_out, F.linear(x, bf16_w), rtol=0, atol=0)

    torch.compiler.reset()
    try:
        compiled = torch.compile(
            lambda inp: F.linear(inp, bf16_w), backend="aot_eager", fullgraph=True, dynamic=True
        )
        for rows in (3, 12):
            inp = torch.randn(rows, 256, dtype=_BF16, device="cuda")
            torch.testing.assert_close(compiled(inp), F.linear(inp, bf16_w), rtol=0, atol=0)
    finally:
        torch.compiler.reset()


@pytest.mark.gpu
@gpu_mark
def test_trellis_swiglu_ffn_compiles_with_trellis_linear_ops() -> None:
    w_up = make_weight(64, 128, block_size=128, group_size=64, dtype=_BF16, device="cuda", seed=141)
    w_gate = make_weight(
        64, 128, block_size=128, group_size=64, dtype=_BF16, device="cuda", seed=142
    )
    w_down = make_weight(
        128, 64, block_size=64, group_size=64, dtype=_BF16, device="cuda", seed=143
    )

    def trellis_ffn(inp: torch.Tensor) -> torch.Tensor:
        return F.linear(F.silu(F.linear(inp, w_gate)) * F.linear(inp, w_up), w_down)

    torch.manual_seed(144)
    x = torch.randn(4, 128, dtype=_BF16, device="cuda") * 0.1
    eager = trellis_ffn(x)
    torch.compiler.reset()
    try:
        capture = TargetCapturePass()
        actual = torch.compile(
            trellis_ffn, fullgraph=True, options={"post_grad_custom_pre_pass": capture}
        )(x)
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, eager, rtol=1e-2, atol=1e-2)
        piper_targets = [
            t for t in capture.targets if getattr(t, "namespace", None) == "piper_kernels"
        ]
        assert piper_targets == [torch.ops.piper_kernels.convrot_trellis_linear.default] * 3
    finally:
        torch.compiler.reset()


def _assert_gemm_contract(sched: Any, arch: Any, rows: int, out_f: int, bs: int) -> None:
    assert sched is not None
    assert min(sched.block_m, sched.block_n, sched.warps_m, sched.warps_n) > 0
    assert (sched.block_m, sched.block_n) in {
        (e.config.block_m, e.config.block_n) for e in arch.gemm.tiles
    }
    assert sched.block_k in (64, 128)
    assert (bs % sched.block_k, bs // sched.block_k in (1, 2)) == (0, True)
    assert sched.num_warps == sched.warps_m * sched.warps_n
    assert _is_pow2(sched.split_k)
    assert 1 <= sched.split_k <= 8
    assert sched.split_k == 1 or sched.block_m <= nvidia_tuning.GEMM_SPLITK_MAX_BLOCK_M
    assert sched.split_k == 1 or sched.split_k * rows * out_f * 4 <= 16 * 1024 * 1024
    padded = ((rows + sched.block_m - 1) // sched.block_m) * sched.block_m
    assert ((sched.split_k - 1) * rows + padded) * out_f < 2**31


def _assert_gemv_schedule(
    sched: Any, accel: AcceleratorTarget, sms: int, rows: int, out_f: int, in_f: int, bs: int
) -> None:
    del sms
    assert sched is not None
    assert sched.block_m >= rows
    assert min(sched.block_n, sched.block_k, sched.rows_per_warp) > 0
    assert all(_is_pow2(v) for v in (sched.num_warps, sched.warps_k, sched.warps_n, sched.split_k))
    assert (sched.num_warps, sched.block_n) == (
        sched.warps_n * sched.warps_k,
        sched.warps_n * sched.rows_per_warp,
    )
    assert sched.warps_k == 1 or sched.warps_n == 1
    assert sched.split_k * rows * out_f * 4 <= 32 * 1024 * 1024
    assert (in_f // bs) % sched.warps_k == 0

    arch = nvidia_tuning.resolve_arch_tuning(accel)
    assert arch is not None
    cfg = arch.gemv.select(block_size=bs)
    assert 1 <= sched.rows_per_warp <= (cfg.block_n // cfg.warps_n)
    assert 1 <= sched.split_k <= 4
    assert sched.maxnreg == (cfg.maxnreg if (sched.split_k == 1 and sched.warps_k == 1) else None)
    assert sched.use_pdl is accel.supports_pdl


def test_sm12x_gluon_w8a8_policy_is_bounded() -> None:
    sm120_arch = nvidia_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", "sm120"))
    assert sm120_arch is not None
    assert sm120_arch.gemv_max_rows.limit == 8
    assert sm120_arch.gemm_max_rows.limit is None or sm120_arch.gemm_max_rows.limit >= 256

    def _gv(a: AcceleratorTarget, sms: int, r: int, n: int, k: int, bs: int) -> Any:
        return plan_nvidia_gemv(a, sms, r, out_features=n, in_features=k, block_size=bs)

    def _gm(
        a: AcceleratorTarget, sms: int, r: int, n: int, k: int, bs: int, sb: int | None = None
    ) -> Any:
        return plan_nvidia_gemm(
            a, sms, r, out_features=n, in_features=k, block_size=bs, stream_bytes=sb
        )

    for cc in (80, 86, 89, 120, 121):
        accel = AcceleratorTarget("cuda", f"sm{cc}")
        for r, (bs, k), n in product(
            (1, 2, 3, 4, 5, 8),
            ((64, 4096), (128, 4096), (256, 4096), (256, 16384)),
            (64, 1024, 2048, 4096, 14336),
        ):
            _assert_gemv_schedule(_gv(accel, 170, r, n, k, bs), accel, 170, r, n, k, bs)

        # Non-power-of-2 K clamps warps_k to the largest power-of-2 divisor of bpr; odd bpr stays 1.
        for sms, n, k, exp_wk, exp_sk_gt1 in (
            (170, 256, 7168, 4, False),
            (170, 512, 3072, 4, False),
            (170, 256, 1792, 1, False),
            (170, 2048, 1792, 1, False),
            (170, 64, 65536, 16, True),
            (80, 4096, 4096, 1, False),
        ):
            sk = _gv(accel, sms, 1, n, k, 256)
            _assert_gemv_schedule(sk, accel, sms, 1, n, k, 256)
            assert ((k // 256) % sk.warps_k, sk.warps_k, sk.split_k > 1) == (0, exp_wk, exp_sk_gt1)

        for r, n, k, bs in (
            (0, 4096, 4096, 256),
            (9, 4096, 4096, 256),
            (2, 4096, 4096, 32),
            (2, 4096, 4608, 192),
            (2, 4096, 4480, 224),
            (4, 4096, 2**30, 256),
        ):
            assert _gv(accel, 170, r, n, k, bs) is None

        arch = nvidia_tuning.resolve_arch_tuning(accel)
        assert arch is not None
        max_gemm = arch.gemm_max_rows.limit
        gemm_probe_rows = (
            (9, 16, 32, 64, 96, 128, 192, 256, 1024)
            if max_gemm is None
            else (9, 16, 32, 64, 96, 128, 192, 256, max_gemm)
        )
        for r, (bs, k), n in product(
            gemm_probe_rows,
            ((64, 4096), (128, 4096), (256, 4096), (256, 14336)),
            (4096, 14336),
        ):
            if n == 14336 and k == 14336:
                continue
            s = _gm(accel, 170, r, n, k, bs)
            _assert_gemm_contract(s, arch, r, n, bs)

        over_cases = (
            ()
            if max_gemm is None
            else (
                (max_gemm + 1, 4096, 4096, 256, None),
                (max_gemm + 1, 14336, 4096, 64, None),
                (max_gemm + 1, 14336, 4096, 128, None),
            )
        )
        for r, n, k, bs, sb in (
            (8, 4096, 4096, 256, None),
            *over_cases,
            (16, 4096, 4608, 192, None),
            (16, 4096, 4480, 320, None),
            (16, 4096, 4096, 32, None),
            (129, 8, 16_777_216, 256, None),
            (16, 64, 512, 256, 4),
        ):
            assert _gm(accel, 170, r, n, k, bs, sb) is None

    for unsup in ("sm75", "sm87", "sm90", "sm100"):
        other = AcceleratorTarget("cuda", unsup)
        assert _gv(other, 68, 2, 4096, 4096, 256) is None
        assert _gm(other, 68, 16, 4096, 4096, 256) is None

    # sm120 GEMM selects from its palette by wave occupancy + Split-K floor.
    sm120 = AcceleratorTarget("cuda", "sm120")
    narrow_16 = _gm(sm120, 170, 16, 4096, 4096, 256)
    narrow_256 = _gm(sm120, 170, 256, 256, 2048, 256)
    med_256 = _gm(sm120, 170, 256, 2048, 4096, 256)
    wide_256 = _gm(sm120, 170, 256, 248320, 2048, 256)
    assert narrow_16 is not None
    assert narrow_256 is not None
    assert med_256 is not None
    assert wide_256 is not None
    assert narrow_16.block_m <= 32
    assert narrow_16.split_k > 1
    assert narrow_256.block_m <= nvidia_tuning.GEMM_SPLITK_MAX_BLOCK_M
    assert narrow_256.split_k > 1
    assert med_256.block_m <= nvidia_tuning.GEMM_SPLITK_MAX_BLOCK_M
    assert med_256.split_k > 1
    assert (wide_256.block_m, wide_256.block_n, wide_256.split_k) == (256, 64, 1)
    assert _gm(sm120, 170, 256, 4096, 4096, 256) != _gm(sm120, 32, 256, 4096, 4096, 256)


def test_sm120_gemm_two_term_k_scaling() -> None:
    """Calibrated sm120 uses 2-term K-scaling; uncalibrated sm89 keeps the 256 KiB legacy guard."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm89 = AcceleratorTarget("cuda", "sm89")
    shallow = plan_nvidia_gemm(sm120, 170, 64, out_features=4096, in_features=512, block_size=256)
    deep = plan_nvidia_gemm(sm120, 170, 48, out_features=256, in_features=2048, block_size=256)
    tiny_sk = plan_nvidia_gemm(
        sm89, 170, 48, out_features=256, in_features=2048, block_size=256, stream_bytes=256 * 1024
    )
    tiny_sk_below = plan_nvidia_gemm(
        sm89,
        170,
        48,
        out_features=256,
        in_features=2048,
        block_size=256,
        stream_bytes=256 * 1024 - 4,
    )
    assert shallow is not None
    assert deep is not None
    assert tiny_sk is not None
    assert tiny_sk_below is not None
    assert shallow.split_k == 1
    assert deep.split_k > 1
    assert tiny_sk.split_k > 1
    assert tiny_sk_below.split_k == 1


def test_rdna4_gluon_w8a8_policy_is_bounded() -> None:
    """Verify AMD RDNA4 GEMM tile palette bounds, mechanical block_k, Split-K floor, and scaling."""

    def _gm(
        a: AcceleratorTarget, sms: int, r: int, n: int, k: int, bs: int, sb: int | None = None
    ) -> Any:
        return plan_amd_gemm(
            a, sms, r, out_features=n, in_features=k, block_size=bs, stream_bytes=sb
        )

    for arch_name in ("gfx1200", "gfx1201"):
        accel = AcceleratorTarget("hip", arch_name)
        arch = amd_tuning.resolve_arch_tuning(accel)
        assert arch is not None
        gemv_lim = arch.gemv_max_rows.limit
        gemm_lim = arch.gemm_max_rows.limit
        assert gemv_lim is not None
        assert 1 <= gemv_lim <= amd_tuning.GEMV_MULTIWARP_MAX_ROWS
        assert gemm_lim is None or gemm_lim > gemv_lim
        tile_map = {(e.config.block_m, e.config.block_n): e.config for e in arch.gemm.tiles}

        amd_probe_rows = (
            (gemv_lim + 1, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024)
            if gemm_lim is None
            else (gemv_lim + 1, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, gemm_lim)
        )
        for r, (bs, k), n in product(
            amd_probe_rows,
            ((64, 4096), (128, 4096), (256, 4096), (256, 14336)),
            (256, 2048, 4096, 14336),
        ):
            if n == 14336 and k == 14336:
                continue
            s = _gm(accel, 32, r, n, k, bs)
            assert s is not None
            tile = tile_map[(s.block_m, s.block_n)]
            assert s.block_k == amd_tuning.gemm_tile_block_k(tile, bs)
            assert bs % s.block_k == 0
            assert _is_pow2(s.split_k)
            assert 1 <= s.split_k <= 8
            assert s.split_k == 1 or s.split_k <= k // bs
            assert s.split_k == 1 or s.split_k * r * n * 4 <= 16 * 1024 * 1024
            padded = ((r + s.block_m - 1) // s.block_m) * s.block_m
            assert padded * k < 2**31
            assert padded * n < 2**31

        for r, n, k, bs, sb in (
            (gemv_lim, 4096, 4096, 256, None),
            (gemm_lim + 1, 4096, 4096, 256, None),
            (16, 4096, 4608, 192, None),
            (16, 4096, 4096, 32, None),
            (129, 8, 16_777_216, 256, None),
            (16, 64, 512, 256, 4),
            (16, 4096, 4096, 256, 2**33),
        ):
            assert _gm(accel, 32, r, n, k, bs, sb) is None
        assert _gm(accel, 32, 16, 4096, 4096, 256, 2**31) is not None

    for unsup in ("gfx942", "gfx1100"):
        assert _gm(AcceleratorTarget("hip", unsup), 32, 16, 4096, 4096, 256) is None

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    narrow_48 = _gm(gfx1201, 32, 48, 256, 4096, 256)
    wide_512 = _gm(gfx1201, 32, 512, 248320, 2048, 256)
    assert narrow_48 is not None
    assert wide_512 is not None
    assert narrow_48.block_m <= 64
    assert narrow_48.split_k > 1
    assert (wide_512.block_m, wide_512.block_n, wide_512.block_k, wide_512.split_k) == (
        512,
        128,
        64,
        1,
    )
    # Saturated medium/large M retains large unsplit tiles (>=2 waves on 32 WGPs keeps sk=1).
    for med_m, med_n in ((256, 4096), (512, 2048)):
        med = _gm(gfx1201, 32, med_m, med_n, 4096, 256)
        assert med is not None
        assert med.block_m >= 128
        assert med.split_k == 1
    # WGP-count scaling: 32 WGPs splits M=32 narrow/medium GEMM while 8 WGPs stays unsplit.
    sk_32 = _gm(gfx1201, 32, 32, 1024, 4096, 256)
    sk_8 = _gm(gfx1201, 8, 32, 1024, 4096, 256)
    assert sk_32 is not None
    assert sk_8 is not None
    assert sk_32.split_k > 1
    assert sk_8.split_k == 1


def test_rdna4_gemm_stream_bounds_and_pair8w_alignment() -> None:
    """Verify AMD GEMM enforces 32-bit row offsets and 8B alignment when block_k == 128."""
    for arch_name in ("gfx1200", "gfx1201"):
        accel = AcceleratorTarget("hip", arch_name)
        assert (
            amd_backend.BACKEND.plan_prepared(
                _plan_inp(accel, 16, 12_000_000, 256, block_size=256, num_sms=32, stream_bytes=None)
            )
            is None
        )
        # Both bs=256 and bs=128 select block_k=128 (use_pair_8w) and require 8B alignment.
        for bs in (128, 256):
            for bad_kw in (
                {"bs_ptr_align": 4, "bs_len_align": 4},
                {"min_stream_bytes": 4},
            ):
                assert (
                    amd_backend.BACKEND.plan_prepared(
                        _plan_inp(accel, 16, 4096, 4096, block_size=bs, num_sms=32, **bad_kw)
                    )
                    is None
                )
        bk64_plan = amd_backend.BACKEND.plan_prepared(
            _plan_inp(
                accel, 16, 4096, 4096, block_size=64, num_sms=32, bs_ptr_align=4, bs_len_align=4
            )
        )
        assert bk64_plan is not None
        assert bk64_plan.name == "gemm"


def test_rdna4_gemm_two_term_k_scaling() -> None:
    """2-term K-scaling suppresses shallow Split-K on calibrated gfx1201 and inherited gfx1200."""
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    shallow_k = plan_amd_gemm(gfx1201, 32, 16, out_features=256, in_features=512, block_size=256)
    deep_k = plan_amd_gemm(gfx1201, 32, 48, out_features=256, in_features=2048, block_size=256)
    narrow_64_deep = plan_amd_gemm(
        gfx1201, 32, 64, out_features=1024, in_features=8192, block_size=256
    )
    gfx1200_shallow = plan_amd_gemm(
        gfx1200, 32, 64, out_features=128, in_features=512, block_size=128
    )
    gfx1200_big_m = plan_amd_gemm(
        gfx1200, 32, 512, out_features=128, in_features=1024, block_size=256
    )
    assert shallow_k is not None
    assert deep_k is not None
    assert narrow_64_deep is not None
    assert gfx1200_shallow is not None
    assert gfx1200_big_m is not None
    assert shallow_k.split_k == 1
    assert deep_k.split_k > 1
    assert narrow_64_deep.block_m == 64
    assert narrow_64_deep.split_k > 1
    assert gfx1200_shallow.split_k == 1
    assert gfx1200_big_m.split_k == 1


def test_rdna4_multi_gemv_stays_fused_and_prefers_lds() -> None:
    """Verify multi-projection M=8 fusion, LDS preference over wave, and Split-K warps_k scaling."""
    for arch_name in ("gfx1200", "gfx1201"):
        accel = AcceleratorTarget("hip", arch_name)
        arch = amd_tuning.resolve_arch_tuning(accel)
        assert arch is not None
        multi_inp = _plan_inp(
            accel, amd_tuning.GEMV_MULTIWARP_MAX_ROWS, 4096, 4096, num_sms=32, num_projs=2
        )
        multi_plan = amd_backend.BACKEND.plan_multi(multi_inp)
        assert multi_plan is not None
        assert multi_plan.name == "gemv_multi_lds"
        compile_cands = amd_backend.BACKEND.plan_compile_candidates(multi_inp)
        assert any(cand.name == "gemv_multi_lds" for cand in compile_cands)

        odd_inp = _plan_inp(accel, 1, 1807, 4096, num_sms=32, num_projs=3)
        odd_plan = amd_backend.BACKEND.plan_multi(odd_inp)
        assert odd_plan is not None
        assert odd_plan.name == "gemv_multi_lds"

        disabled_be = amd_backend.make_backend(replace(arch, gemv_max_rows=DispatchThreshold(0)))
        disabled_plan = disabled_be.plan_multi(multi_inp)
        assert disabled_plan is not None
        assert disabled_plan.name == "gemm_multi"

        fully_disabled_be = amd_backend.make_backend(
            replace(arch, gemv_max_rows=DispatchThreshold(0), gemm_max_rows=DispatchThreshold(0))
        )
        assert fully_disabled_be.plan_multi(multi_inp) is None

    # On gfx1201 (gemv_max_rows=7), 8B-aligned bs=256 multi-proj M=8 stays on LDS multi-GEMV,
    # while single-proj M=8 and non-LDS 8B-aligned multi-proj M=8 (bs=128 or bpr > 16) fuse via
    # WMMA multi-GEMM; 4B-aligned bs=256 (block_k=128 needs 8B) yields safely to scratch fallback.
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    single_m8 = amd_backend.BACKEND.plan_prepared(_plan_inp(gfx1201, 8, 4096, 4096, num_sms=32))
    assert single_m8 is not None
    assert single_m8.name == "gemm"
    for multi_inp_case in (
        _plan_inp(gfx1201, 8, 4096, 4096, block_size=128, num_sms=32, num_projs=2),
        _plan_inp(gfx1201, 8, 4096, 8192, block_size=256, num_sms=32, num_projs=2),
    ):
        plan = amd_backend.BACKEND.plan_multi(multi_inp_case)
        assert plan is not None
        assert plan.name == "gemm_multi"
    unaligned_lds_multi_m8 = _plan_inp(
        gfx1201, 8, 4096, 4096, block_size=256, num_sms=32, num_projs=2, bs_len_align=4
    )
    assert amd_backend.BACKEND.plan_multi(unaligned_lds_multi_m8) is None
    m8_multi_cands = amd_backend.BACKEND.plan_compile_candidates(
        _plan_inp(gfx1201, 8, 4096, 4096, block_size=256, num_sms=32, num_projs=2)
    )
    assert [cand.name for cand in m8_multi_cands] == ["gemv_multi_lds", "gemm_multi"]

    # Both NVIDIA and AMD fuse M > gemv_max_rows through gemm_multi (including Split-K) and yield
    # to scratch fallback above gemm_max_rows or on unaligned pointers.
    for accel, be, tun_mod, sms, rows_ok in (
        (AcceleratorTarget("cuda", "sm120"), nvidia_backend.BACKEND, nvidia_tuning, 170, 16),
        (AcceleratorTarget("cuda", "sm80"), nvidia_backend.BACKEND, nvidia_tuning, 108, 16),
        (AcceleratorTarget("hip", "gfx1201"), amd_backend.BACKEND, amd_tuning, 32, 16),
        (AcceleratorTarget("hip", "gfx1200"), amd_backend.BACKEND, amd_tuning, 16, 16),
    ):
        qkv_plan = be.plan_multi(
            _plan_inp(accel, rows_ok, 5120, 2048, block_size=256, num_sms=sms, num_projs=3)
        )
        assert qkv_plan is not None
        assert qkv_plan.name == "gemm_multi"
        arch_tbl = tun_mod.ARCH_TUNINGS[accel.architecture]
        gemm_lim = arch_tbl.gemm_max_rows.limit
        assert (
            be
            if gemm_lim is not None
            else (amd_backend if accel.is_amd_hip else nvidia_backend).make_backend(
                replace(arch_tbl, gemm_max_rows=DispatchThreshold(256))
            )
        ).plan_multi(
            _plan_inp(
                accel,
                257 if gemm_lim is None else gemm_lim + 1,
                5120,
                2048,
                block_size=256,
                num_sms=sms,
                num_projs=3,
            )
        ) is None
        assert (
            be.plan_multi(
                _plan_inp(
                    accel,
                    rows_ok,
                    5120,
                    2048,
                    block_size=256,
                    num_sms=sms,
                    num_projs=3,
                    x_ptr_align=8,
                )
            )
            is None
        )

    # Odd-N mid-width (N=517, M=4) stays on LDS rpw=1 without wave-tail flip-flops.
    odd_mid = amd_backend.BACKEND.plan_prepared(_plan_inp(gfx1201, 4, 517, 6656, num_sms=32))
    assert odd_mid is not None
    assert odd_mid.name == "gemv_multiwarp"
    assert type(odd_mid.config).__name__ == "AmdGemvLdsLaunch"
    assert odd_mid.config.rows_per_warp == 1

    # Narrow-N Split-K scales intra-CTA warps_k analytically with out_features / WGPs.
    for out_f, in_f, exp_wk in ((64, 14336, 16), (128, 6656, 8), (256, 6656, 4)):
        sk_plan = amd_backend.BACKEND.plan_prepared(_plan_inp(gfx1201, 1, out_f, in_f, num_sms=32))
        assert sk_plan is not None
        assert sk_plan.name == "gemv_multiwarp"
        assert sk_plan.config.num_warps == exp_wk


def test_nvidia_tuning_invariants_and_effective_maxnreg() -> None:
    """Verify NVIDIA maxnreg parity, alignment fallback, pinning, LLC scratch, and V2 invariants."""
    nt, be = nvidia_tuning, nvidia_backend.BACKEND
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm120_arch = nt.ARCH_TUNINGS["sm120"]

    biased = plan_nvidia_gemv(
        sm120, 170, 1, out_features=4096, in_features=4096, block_size=128, has_bias=True
    )
    assert biased is not None
    assert (biased.split_k, biased.maxnreg) == (1, None)

    b_sk = plan_nvidia_gemv(
        sm120, 170, 8, out_features=64, in_features=65536, block_size=256, has_bias=True
    )
    nb_sk = plan_nvidia_gemv(
        sm120, 170, 8, out_features=64, in_features=65536, block_size=256, has_bias=False
    )
    assert b_sk is not None
    assert nb_sk is not None
    assert b_sk.split_k > 1
    assert (b_sk.maxnreg, nb_sk.maxnreg) == (None, None)

    multi = be.plan_multi(_plan_inp(sm120, 1, 8192, 4096, block_size=128, num_projs=2))
    assert multi is not None
    multi_cfg: Any = multi.config
    assert (type(multi_cfg).__name__, multi_cfg.maxnreg) == ("NvidiaGemvLaunch", None)

    def _with_gemm(base: Any, **kw: Any) -> Any:
        e0 = base.gemm.tiles[0]
        return replace(
            base,
            gemm=WaveSchedule(
                tiles=(
                    WaveTile(config=replace(e0.config, **kw), wave_cost=e0.wave_cost),
                    *base.gemm.tiles[1:],
                )
            ),
        )

    bad_gv_tile = WarpTileConfig(block_m=8, block_n=8, block_k=128, warps_m=1, warps_n=1)
    bad_gv_entries = dict(sm120_arch.gemv.entries)
    bad_gv_entries[(256,)] = bad_gv_tile
    invalid: list[tuple[str, Any, str]] = [
        ("sm120", replace(sm120_arch, gemv=TraitTable(("block_size",), bad_gv_entries)), "block_n"),
        ("sm120", _with_gemm(sm120_arch, block_m=16, warps_m=2, warps_n=4), "warp grid"),
        ("sm120", _with_gemm(sm120_arch, block_m=16, block_n=16, warps_m=1, warps_n=4), "block_n"),
        (
            "sm120",
            _with_gemm(sm120_arch, block_m=256, block_n=256, warps_m=4, warps_n=4),
            "block_n",
        ),
        (
            "sm120",
            replace(
                sm120_arch,
                gemm=WaveSchedule(
                    tiles=(sm120_arch.gemm.tiles[0],) * 2,
                    k_ref=sm120_arch.gemm.k_ref,
                    split_fixed=sm120_arch.gemm.split_fixed,
                ),
            ),
            "duplicate WaveSchedule tile shape",
        ),
        ("sm120", replace(sm120_arch, gemm=WaveSchedule(tiles=())), "non-empty"),
        (
            "sm120",
            replace(
                sm120_arch,
                gemm=WaveSchedule(
                    tiles=(WaveTile(config=sm120_arch.gemm.tiles[0].config, wave_cost=0.0),)
                ),
            ),
            "wave_cost",
        ),
        (
            "sm120",
            replace(sm120_arch, gemm_max_rows=DispatchThreshold(limit=8)),
            "gemm_max_rows",
        ),
    ]
    for arch_name, bad_table, match in invalid:
        with pytest.raises(ValueError, match=match):
            nt.validate_tuning(bad_table, arch=arch_name)

    # Hardware-derived LLC scratch budget sizes to 64 MiB on >=96 MiB LLC (sm120) and 32 MiB on
    # <=64 MiB LLC (sm121, gfx1200, gfx1201) below 1024 rows to avoid thrashing 64 MiB LLC.
    assert default_w8a8_scratch_budget(512, target=sm120) == 64 * 1024 * 1024
    assert (
        default_w8a8_scratch_budget(512, target=AcceleratorTarget("cuda", "sm121"))
        == 32 * 1024 * 1024
    )
    assert (
        default_w8a8_scratch_budget(512, target=AcceleratorTarget("hip", "gfx1201"))
        == 32 * 1024 * 1024
    )
    assert (
        default_w8a8_scratch_budget(512, target=AcceleratorTarget("hip", "gfx1200"))
        == 32 * 1024 * 1024
    )
    assert (
        default_w8a8_scratch_budget(1024, target=AcceleratorTarget("cuda", "sm121"))
        == 64 * 1024 * 1024
    )

    assert be.plan_prepared(_plan_inp(sm120, 1, 4096, 4096, bs_ptr_align=4)) is None
    pinned = nvidia_backend.make_backend(sm120_arch).plan_prepared(
        _plan_inp(AcceleratorTarget("cuda", "sm80"), 1, 4096, 4096)
    )
    assert pinned is not None


def test_uniform_8gib_stream_bounds_route_to_64bit_decode() -> None:
    """Uniform >=8 GiB linear bitstreams must skip 32-bit word-offset GEMV/GEMM planners."""
    nv, amd = AcceleratorTarget("cuda", "sm120"), AcceleratorTarget("hip", "gfx1201")
    below, at_8g, above = (1 << 27) - 1, 1 << 27, (1 << 27) + 1

    def _inp(target: AcceleratorTarget, rows_n: int, num_projs: int = 1) -> LinearPlanInputs:
        sb = rows_n * 64
        return _plan_inp(
            target,
            1,
            rows_n,
            256,
            num_sms=128,
            num_projs=num_projs,
            stream_bytes=sb,
            min_stream_bytes=sb,
            has_row_offsets=False,
        )

    assert nvidia_backend.BACKEND.plan_prepared(_inp(nv, below)) is not None
    assert amd_backend.BACKEND.plan_prepared(_inp(amd, below)) is not None
    for n in (at_8g, above):
        assert nvidia_backend.BACKEND.plan_prepared(_inp(nv, n)) is None
        assert nvidia_backend.BACKEND.plan_multi(_inp(nv, n, 2)) is None
        assert amd_backend.BACKEND.plan_prepared(_inp(amd, n)) is None
        assert amd_backend.BACKEND.plan_multi(_inp(amd, n, 2)) is None


def test_copy_and_pin_contracts() -> None:
    def _w(**kw: Any) -> ConvRotTrellisTensor:
        kw.setdefault("block_size", 128)
        kw.setdefault("group_size", 64)
        return make_weight(7, 256, **kw)

    dst = _w(dtype=_BF16, bytes_per_block=72, seed=151)
    src_fp16 = _w(dtype=_FP16, bytes_per_block=72, seed=152)
    assert dst.copy_(src_fp16) is dst
    assert dst.dtype is _BF16
    assert not torch._C._is_alias_of(dst.bitstreams, src_fp16.bitstreams)
    assert torch.equal(dst.dequantize(_FP32), src_fp16.dequantize(_FP32))

    widths = [48, 72, 96, 64, 72, 88, 72]
    dst_var = _w(row_widths=widths, seed=153)
    src_var = _w(row_widths=list(reversed(widths)), seed=154)
    dst_var.copy_(src_var)
    assert dst_var.row_offsets is not None
    assert src_var.row_offsets is not None
    assert torch.equal(dst_var.row_offsets, src_var.row_offsets)
    assert torch.equal(dst_var.dequantize(_FP32), src_var.dequantize(_FP32))
    assert (dst.is_pinned(), dst_var.is_pinned()) == (False, False)

    dense = torch.zeros(7, 256, dtype=_BF16)
    tracked = (
        dst.bitstreams,
        dst.block_scales.view(torch.uint8),
        dst.scale,
        dst_var.row_offsets,
        dst_var.scale,
    )
    snap = tuple(t.clone() for t in tracked)
    for call, err in (
        (lambda: dst.copy_(dense), NotImplementedError),
        (lambda: dense.copy_(dst), NotImplementedError),
        (lambda: dst.copy_(_w(group_size=16, bytes_per_block=72)), NotImplementedError),
        (lambda: dst.copy_(_w(block_size=64, bytes_per_block=36)), NotImplementedError),
        (lambda: dst.copy_(src_fp16.t()), NotImplementedError),
        (lambda: dst.copy_(_w(bytes_per_block=56)), ValueError),
    ):
        with pytest.raises(err):
            call()
    with pytest.raises(ValueError, match="storage tensor"):
        dst_var.copy_(_w(row_widths=[48] * 7, seed=155))
    for cur, saved in zip(tracked, snap, strict=True):
        assert torch.equal(cur, saved)


def _pair_u2d(
    out_f: int, in_f: int, bs: int, bpb: int, seed: int, *, gs: int = 64
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor]:
    w_u = make_weight(
        out_f,
        in_f,
        block_size=bs,
        group_size=gs,
        dtype=_BF16,
        device="cuda",
        bytes_per_block=bpb,
        uniform_2d=True,
        seed=seed,
    )
    return w_u, uniform_to_variable(w_u)


@pytest.mark.gpu
@gpu_mark
@pytest.mark.parametrize("block_size", [64, 128, 256])
def test_gpu_uniform_2d_linear_multiproj_and_compile(block_size: int) -> None:
    """Verify native row_offsets=None 2-D linear, prepared linear, multi-proj, and compile."""
    in_f, out_f = 512, 128
    bpb = {64: 28, 128: 56, 256: 112}[block_size]
    w_u, w_v = _pair_u2d(out_f, in_f, block_size, bpb, 76610 + block_size)
    assert (w_u.row_offsets is None, w_u.bitstreams.ndim) == (True, 2)
    assert (w_v.row_offsets is not None, w_v.bitstreams.ndim) == (True, 1)
    bias = torch.randn(out_f, device="cuda", dtype=_BF16) * 0.1

    with torch.inference_mode():
        for rows in (1, 4, 32, 128):
            x = torch.randn(rows, in_f, device="cuda", dtype=_BF16) * 0.1
            out_u, launches = record_triton_launches(lambda x=x: F.linear(x, w_u, bias))
            torch.testing.assert_close(out_u, F.linear(x, w_v, bias), rtol=0, atol=0)
            assert any(("gemv" in n or "gemm" in n) and "trellis" in n for n in launches), launches

        x4 = torch.randn(4, in_f, device="cuda", dtype=_BF16) * 0.1
        extras = [
            _pair_u2d(n, in_f, block_size, bpb, 76620 + i + block_size)
            for i, n in enumerate((96, 64, 32))
        ]
        w_v3 = make_weight(
            64,
            in_f,
            block_size=block_size,
            group_size=64,
            dtype=_BF16,
            device="cuda",
            row_widths=variable_row_widths(64, block_size),
            seed=76630 + block_size,
        )
        w_u2, w_v2 = extras[0]
        mixed_ps = [(w_u, bias), (w_v3, None), (w_u2, None)]
        proj_pairs = [
            *([(w_u, bias), *((u, None) for u, _ in extras[:k])] for k in (1, 2, 3)),
            mixed_ps,
        ]
        ref_pairs = [
            *([(w_v, bias), *((v, None) for _, v in extras[:k])] for k in (1, 2, 3)),
            [(w_v, bias), (w_v3, None), (w_v2, None)],
        ]
        for u_ps, v_ps in zip(proj_pairs, ref_pairs, strict=True):
            out_p, launches_p = record_triton_launches(lambda ps=u_ps: linear_projections(x4, ps))
            _assert_exact_seq(out_p, linear_projections(x4, v_ps))
            assert any("trellis" in n and "multi" in n for n in launches_p), launches_p

        ref_mix = linear_projections(x4, ref_pairs[-1])
        torch.compiler.reset()
        try:
            comp_lin = torch.compile(
                lambda inp: linear(prepare_input(inp, w_u), w_u, bias), fullgraph=True, dynamic=True
            )
            torch.testing.assert_close(comp_lin(x4), F.linear(x4, w_v, bias), rtol=0, atol=0)
            comp_mix = torch.compile(
                lambda inp: linear_projections(inp, mixed_ps), fullgraph=True, dynamic=True
            )
            _assert_exact_seq(comp_mix(x4), ref_mix)
        finally:
            torch.compiler.reset()


@pytest.mark.gpu
@gpu_mark
def test_gpu_uniform_2d_ffn_splitk_and_cudagraph() -> None:
    """Verify uniform 2-D FFN, deep-K Split-K GEMV, and CUDA Graph capture/replay."""
    with torch.inference_mode():
        gu_u, gu_v = _pair_u2d(512, 256, 256, 112, 76640)
        dn_u, dn_v = _pair_u2d(256, 256, 256, 112, 76641)
        x_ffn = torch.randn(3, 256, device="cuda", dtype=_BF16) * 0.1
        torch.testing.assert_close(ffn(x_ffn, gu_u, dn_u), ffn(x_ffn, gu_v, dn_v), rtol=0, atol=0)

        w_sk_u, w_sk_v = _pair_u2d(64, 32768, 256, 112, 76642, gs=256)
        x_sk = torch.randn(1, 32768, device="cuda", dtype=_BF16) * 0.05
        torch.testing.assert_close(F.linear(x_sk, w_sk_u), F.linear(x_sk, w_sk_v), rtol=0, atol=0)

        w_cg_u, w_cg_v = _pair_u2d(128, 512, 256, 112, 76643)
        bias = torch.randn(128, device="cuda", dtype=_BF16) * 0.1
        prep_cg = prepare_input(torch.randn(4, 512, device="cuda", dtype=_BF16) * 0.1, w_cg_u)
        expected_cg = linear(prep_cg, w_cg_v, bias)
        out_cg = torch.full_like(expected_cg, float("nan"))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            out_cg.copy_(linear(prep_cg, w_cg_u, bias))
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_cg.copy_(linear(prep_cg, w_cg_u, bias))
        out_cg.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_cg, expected_cg, rtol=0, atol=0)


def test_gemm_max_split_k_shared_budget_and_depth_caps() -> None:
    """Verify shared GEMM Split-K ceiling honors partial-buffer budget and K-depth guards."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    inp = _plan_inp(sm120, rows=16, out_f=1024, in_f=8192, block_size=256)
    # Calibrated schedule is capped by TRELLIS_GEMM_SPLITK_MAX and blocks_per_row.
    assert (
        gemm_max_split_k(
            inp,
            blocks_per_row=32,
            weight_bytes=64 * 1024,
            calibrated=True,
            min_weight_bytes=256 * 1024,
            min_k_per_split=1024,
        )
        == TRELLIS_GEMM_SPLITK_MAX
    )
    assert (
        gemm_max_split_k(
            inp,
            blocks_per_row=1,
            weight_bytes=8 * 1024 * 1024,
            calibrated=True,
            min_weight_bytes=256 * 1024,
            min_k_per_split=1024,
        )
        == 1
    )
    # Large output matrix caps split_k by TRELLIS_GEMM_SPLITK_MAX_PART_BYTES.
    wide = _plan_inp(sm120, rows=256, out_f=8192, in_f=8192, block_size=256)
    expected_part_cap = TRELLIS_GEMM_SPLITK_MAX_PART_BYTES // (256 * 8192 * 4)
    assert expected_part_cap == 2
    assert (
        gemm_max_split_k(
            wide,
            blocks_per_row=32,
            weight_bytes=8 * 1024 * 1024,
            calibrated=True,
            min_weight_bytes=256 * 1024,
            min_k_per_split=1024,
        )
        == expected_part_cap
    )
    # Uncalibrated schedule enforces min_weight_bytes and min_k_per_split guards.
    assert (
        gemm_max_split_k(
            inp,
            blocks_per_row=32,
            weight_bytes=128 * 1024,
            calibrated=False,
            min_weight_bytes=256 * 1024,
            min_k_per_split=1024,
        )
        == 1
    )
    assert (
        gemm_max_split_k(
            inp,
            blocks_per_row=16,
            weight_bytes=4 * 1024 * 1024,
            calibrated=False,
            min_weight_bytes=256 * 1024,
            min_k_per_split=1024,
        )
        == 4
    )
    assert (
        gemm_max_split_k(
            inp,
            blocks_per_row=7,
            weight_bytes=4 * 1024 * 1024,
            calibrated=False,
            min_weight_bytes=256 * 1024,
            min_k_per_split=1024,
        )
        == 1
    )
