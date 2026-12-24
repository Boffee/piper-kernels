"""Shared custom-op tests and NVIDIA low-level utility tests."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch
from _accelerators import ensure_convrot_int8_linear_ops, exact_sm120_available
from _oracles import apply_activation, dynamic_quantize_rows, rotate_groups
from _triton_inspection import capture_triton_launch_metadata, capture_triton_launches
from torch import nn
from torch.nn import functional as F  # noqa: N812

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import Activation, linear_projections
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_dispatch
from piper_kernels.ops._linear.convrot.int8._nvidia import backend as nvidia_backend
from piper_kernels.ops._linear.convrot.int8._nvidia import tuning as nvidia_tuning
from piper_kernels.ops._linear.convrot.int8.reference import linear, linear_prepared
from piper_kernels.weights import ConvRotInt8Tensor
from piper_kernels.weights._convrot import dispatch as convrot_backend

int8_nvidia = int8_dispatch.select_linear_backend_for_target(AcceleratorTarget("cuda", "sm120"))
assert int8_nvidia is not None
_exec = int8_nvidia.execute_prepared_linear
_prep = int8_nvidia.prepare_input_with_plan
_default_plan = int8_nvidia.default_execution_plan
_select_plan = nvidia_backend.BACKEND.select_execution_plan
_swiglu = int8_nvidia.linear_prepared_swiglu
_supports_swiglu = int8_nvidia.supports_prepared_swiglu
_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_SM89, _SM120 = AcceleratorTarget("cuda", "sm89"), AcceleratorTarget("cuda", "sm120")

type _SecondProj = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
type _Prepared = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, _SecondProj | None
]


def _mma_v2_available() -> bool:
    if not torch.cuda.is_available():
        return False
    t = AcceleratorTarget.from_device(torch.device("cuda"))
    return t.is_nvidia_cuda and t.is_supported


def _gpu_mark[T](fn: T, *, extra: pytest.MarkDecorator | None = None) -> T:
    wrapped = pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available"
    )(fn)
    return pytest.mark.gpu(wrapped if extra is None else extra(wrapped))


def _gpu[T](fn: T) -> T:
    return _gpu_mark(fn)


def _nvidia[T](fn: T) -> T:
    return _gpu_mark(
        fn,
        extra=pytest.mark.skipif(
            torch.version.hip is not None, reason="NVIDIA-only low-level utility"
        ),
    )


def _sm120[T](fn: T) -> T:
    return pytest.mark.gpu(
        pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")(fn)
    )


def _mma_v2[T](fn: T) -> T:
    return pytest.mark.gpu(
        pytest.mark.skipif(not _mma_v2_available(), reason="requires NVIDIA SM80 or newer")(fn)
    )


def _rand_scales(shape: tuple[int, ...] | int, mult: float = 0.01) -> torch.Tensor:
    return torch.rand(shape, dtype=_FP32, device="cuda") * mult


def _rand_i8(shape: tuple[int, ...], *, offset: int = 0) -> torch.Tensor:
    if offset == 0:
        return torch.randint(-127, 128, shape, dtype=torch.int8, device="cuda")
    return torch.randint(-127, 128, (math.prod(shape) + offset,), dtype=torch.int8, device="cuda")[
        offset:
    ].view(shape)


def _rand_int8_weight(
    n: int, k: int, *, scale_mult: float = 0.01, scale_2d: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    return _rand_i8((n, k)), _rand_scales((n, 1) if scale_2d else (n,), scale_mult)


def _make_convrot_int8(
    n: int, k: int, gs: int, *, dtype: torch.dtype = _BF16
) -> tuple[ConvRotInt8Tensor, torch.Tensor, torch.Tensor]:
    q, s = _rand_int8_weight(n, k)
    return ConvRotInt8Tensor.from_quantized(q, s, group_size=gs, logical_dtype=dtype), q, s


def _rand_bias(n: int, dtype: torch.dtype | None) -> torch.Tensor | None:
    return None if dtype is None else torch.randn(n, dtype=dtype, device="cuda")


def _rand_prepared(
    leading: tuple[int, ...],
    k: int,
    n: int,
    *,
    paired: bool = False,
    bias_dtypes: tuple[torch.dtype | None, torch.dtype | None] = (None, None),
    scale_mult: float = 0.01,
    weight_scale_mult: float | None = None,
    scale_2d: bool = True,
) -> _Prepared:
    wm = scale_mult if weight_scale_mult is None else weight_scale_mult
    w, s = _rand_int8_weight(n, k, scale_mult=wm, scale_2d=scale_2d)
    sec = (
        (*_rand_int8_weight(n, k, scale_mult=wm, scale_2d=scale_2d), _rand_bias(n, bias_dtypes[1]))
        if paired
        else None
    )
    return (
        _rand_i8((*leading, k)),
        _rand_scales(leading, scale_mult),
        w,
        s,
        _rand_bias(n, bias_dtypes[0]),
        sec,
    )


def _baseline_plan(k: int, *, grouped: bool = False) -> Any:
    plan = replace(
        _select_plan(_SM120, in_features=k),
        gemm_kernel="triton",
        gemm_block_m=128,
        gemm_block_n=64 if grouped else 256,
        gemm_block_k=128,
        gemm_num_warps=4 if grouped else 8,
        gemm_num_stages=3,
        gemm_group_m=16,
        triton_specialize_m=not grouped,
        triton_explicit_bias_fma=grouped,
        allow_dp4a_gemv=False,
    )
    return plan


def _assert_strided_out(
    call: Callable[[torch.Tensor], torch.Tensor],
    leading: tuple[int, ...],
    width: int,
    dtype: torch.dtype,
    expected: torch.Tensor,
    *,
    pad: int = 13,
    exact: bool = True,
) -> None:
    storage = torch.full((*leading, width + pad), 42, device="cuda", dtype=dtype)
    out = storage[..., :width]
    actual = call(out)
    assert actual is out
    if exact:
        assert torch.equal(actual, expected)
    else:
        torch.testing.assert_close(actual, expected)
    assert torch.all(storage[..., width:] == 42)


def _paired_swiglu_expected(
    q: torch.Tensor,
    s: torch.Tensor,
    w0: torch.Tensor,
    s0: torch.Tensor,
    b0: torch.Tensor | None,
    sec: _SecondProj,
    dtype: torch.dtype,
    plan: Any,
    target: AcceleratorTarget,
) -> torch.Tensor:
    up_p, gate_p = _exec(q, s, w0, s0, b0, dtype, plan, second_projection=sec, target=target).chunk(
        2, dim=-1
    )
    return (up_p.float() * F.silu(gate_p.float())).to(dtype)


def _oracle_requantize_update(
    q: torch.Tensor,
    s: torch.Tensor,
    upd: torch.Tensor,
    *,
    group_size: int,
    beta: float,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return dynamic_quantize_rows(
        beta * (q.float() * s) + alpha * rotate_groups(upd.float(), group_size)
    )


@_gpu
@pytest.mark.parametrize("group_size", [16, 64, 256])
def test_triton_linear_matches_gpu_reference(group_size: int) -> None:
    torch.manual_seed(9)
    wrapped, qdata, scale = _make_convrot_int8(96, 2 * group_size, group_size)
    x, bias = (
        torch.randn(37, 2 * group_size, dtype=_BF16, device="cuda"),
        torch.randn(96, dtype=_BF16, device="cuda"),
    )
    assert torch.equal(F.linear(x, wrapped, bias), linear(x, qdata, scale, group_size, bias))


@_gpu
@pytest.mark.parametrize("bias_dtype", [_FP16, _FP32])
@pytest.mark.parametrize("compiled", [False, True])
def test_triton_linear_supports_mixed_precision_bias(
    bias_dtype: torch.dtype, compiled: bool
) -> None:
    torch.manual_seed(154)
    weight, qdata, scale = _make_convrot_int8(96, 256, 256)
    x, bias = (
        torch.randn(37, 256, dtype=_BF16, device="cuda"),
        torch.randn(96, dtype=bias_dtype, device="cuda"),
    )
    actual = (
        torch.compile(lambda v, b: F.linear(v, weight, b), fullgraph=True)(x, bias)
        if compiled
        else F.linear(x, weight, bias)
    )
    assert actual.dtype is _BF16
    assert torch.equal(actual, linear(x, qdata, scale, 256, bias))


_FUSED_PREP_CASES = (
    (512, _FP16, None, False),
    (5_376, _BF16, None, False),
    (7_168, _FP16, None, False),
    (8_192, _BF16, None, False),
    (9_728, _FP16, None, False),
    (14_336, _BF16, None, False),
    (16_640, _FP16, None, False),
    (28_672, _BF16, None, False),
    (32_768, _FP16, None, False),
    (512, _BF16, "swiglu", False),
    (5_376, _FP16, "swiglu", True),
    (8_192, _BF16, "swiglu", True),
    (9_728, _FP16, "swiglu", False),
    (14_336, _BF16, "swiglu", False),
    (16_640, _FP16, "swiglu", True),
    (28_672, _BF16, "swiglu", True),
    (32_768, _FP16, "swiglu", False),
    (512, _FP16, "gelu_tanh", False),
    (5_376, _BF16, "gelu_tanh", False),
    (8_192, _FP32, "gelu_tanh", False),
    (14_336, _FP16, "gelu_tanh", False),
    (16_640, _BF16, "gelu_tanh", False),
    (28_672, _FP32, "gelu_tanh", False),
    (32_768, _BF16, "gelu_tanh", False),
)


@_nvidia
@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            c, id=f"{c[2] or 'plain'}{'-uf' if c[3] else ''}-{c[0]}-{str(c[1]).split('.')[1]}"
        )
        for c in _FUSED_PREP_CASES
    ],
)
def test_fused_preparation_matches_materialized_path(
    spec: tuple[int, torch.dtype, str | None, bool],
) -> None:
    in_f, dtype, act_name, up_first = spec
    torch.manual_seed({None: 63, "swiglu": 75, "gelu_tanh": 76}[act_name])
    rows = 7
    raw = torch.randn(rows, (2 if act_name == "swiglu" else 1) * in_f, dtype=dtype, device="cuda")
    activated = raw if act_name is None else apply_activation(raw, act_name, up_first=up_first)
    rotated = torch.zeros_like(activated, dtype=_FP32)
    exp_q = torch.full((rows, in_f), -128, dtype=torch.int8, device="cuda")
    exp_s = torch.full((rows,), -1.0, dtype=_FP32, device="cuda")
    convrot_backend.rotate_input(activated, rotated, 256, num_warps=4)
    int8_nvidia._prep_kernels.quantize_input(rotated, exp_q, exp_s, num_warps=8)

    act_q, act_s = torch.full_like(exp_q, -128), torch.full_like(exp_s, -1.0)
    act = (
        None
        if act_name is None
        else (
            Activation.swiglu(up_first=up_first) if act_name == "swiglu" else Activation.gelu_tanh()
        )
    )
    warps = _select_plan(
        AcceleratorTarget.from_device(raw.device), in_features=in_f
    ).fused_num_warps
    int8_nvidia._prep_kernels.fused_rotate_quantize_input(
        raw, act_q, act_s, 256, activation=act, num_warps=warps
    )
    if act_name is None:
        assert torch.equal(act_q, exp_q)
        assert torch.equal(act_s, exp_s)
    else:
        assert (act_q.to(torch.int16) - exp_q.to(torch.int16)).abs().max().item() <= 1
        rtol = 2 * torch.finfo(dtype).eps
        torch.testing.assert_close(
            act_s, exp_s, rtol=max(rtol, 2e-6) if act_name == "gelu_tanh" else rtol, atol=0
        )


def test_default_linear_execution_plan_accepts_explicit_target_for_meta_weight() -> None:
    plan = _default_plan(torch.empty((96, 512), dtype=torch.int8, device="meta"), target=_SM120)
    assert plan.fuse_rotation_quantization
    assert (plan.gemm_block_m, plan.gemm_block_n) == (128, 256)


@_nvidia
@pytest.mark.parametrize(
    "spec",
    [
        (1, 272, 73, _BF16),
        (127, 272, 73, _FP16),
        (128, 272, 73, _FP32),
        (129, 272, 73, _BF16),
        (384, 272, 73, _FP16),
        (511, 272, 73, _FP32),
        (512, 272, 73, _BF16),
        (513, 272, 73, _FP16),
        (1025, 272, 73, _FP32),
        (2177, 272, 73, _BF16),
        (128, 256, 1024, _FP16),
        (512, 256, 1024, _FP32),
        (2304, 256, 1024, _BF16),
        (2305, 256, 1024, _FP16),
    ],
)
def test_shape_aware_paired_projection_matches_previous_schedule_with_tails(
    spec: tuple[int, int, int, torch.dtype],
) -> None:
    rows, k, n, dtype = spec
    torch.manual_seed(512)
    val, rs, w, s, b, sec = _rand_prepared((1, rows), k, n, paired=True, bias_dtypes=(_FP32, _FP16))
    expected = _exec(val, rs, w, s, b, dtype, _default_plan(w), second_projection=sec)
    _assert_strided_out(
        lambda out: int8_nvidia.linear_prepared(
            val, rs, w, s, b, dtype, out=out, second_projection=sec
        ),
        (1, rows),
        2 * n,
        dtype,
        expected,
    )


@_nvidia
@pytest.mark.parametrize("activation_fn", [None, "gelu_tanh", "swiglu"])
def test_injected_linear_execution_plan_matches_reference(activation_fn: str | None) -> None:
    torch.manual_seed(129)
    x = torch.randn(17, 512 if activation_fn == "swiglu" else 256, dtype=_BF16, device="cuda")
    qdata, scale = _rand_int8_weight(96, 256)
    bias = torch.randn(96, dtype=_BF16, device="cuda")
    cand = replace(
        _default_plan(qdata),
        fuse_rotation_quantization=False,
        gemm_kernel="triton",
        gemm_group_m=0,
        gemm_block_m=16,
        gemm_block_n=32,
        gemm_block_k=64,
        gemm_num_stages=2,
    )
    target = AcceleratorTarget.from_device(x.device)
    act = None if activation_fn is None else getattr(Activation, activation_fn)()
    prepared = _prep(x, 256, 256, activation=act, execution_plan=cand, target=target)
    actual = (
        int8_nvidia.linear(x, qdata, scale, bias, 256, execution_plan=cand)
        if act is None
        else _exec(*prepared, qdata, scale, bias, x.dtype, cand, target=target)
    )
    assert torch.equal(actual, linear_prepared(*prepared, qdata, scale, x.dtype, bias))


@_nvidia
@pytest.mark.parametrize("activation_fn", [None, "swiglu"])
@pytest.mark.parametrize("fused", [False, True], ids=["split", "fused"])
def test_input_preparation_populates_caller_owned_storage(
    activation_fn: str | None, fused: bool
) -> None:
    torch.manual_seed(131)
    rows, in_f = 17, 256
    x = torch.randn(rows, 512 if activation_fn == "swiglu" else 256, dtype=_BF16, device="cuda")
    plan = replace(
        _default_plan(torch.zeros((96, in_f), dtype=torch.int8, device="cuda")),
        fuse_rotation_quantization=fused,
    )
    target = AcceleratorTarget.from_device(x.device)
    act = Activation.swiglu() if activation_fn == "swiglu" else None
    exp_q, exp_s = _prep(x, in_f, 256, activation=act, execution_plan=plan, target=target)
    q_buf = torch.full((rows + 2, in_f), -128, dtype=torch.int8, device="cuda")
    s_buf = torch.full((rows + 2,), -1.0, dtype=_FP32, device="cuda")
    q_out, s_out = q_buf[1:-1], s_buf[1:-1]
    actual = _prep(
        x, in_f, 256, activation=act, execution_plan=plan, target=target, out=(q_out, s_out)
    )
    assert actual[0] is q_out
    assert actual[1] is s_out
    assert torch.equal(q_out, exp_q)
    assert torch.equal(s_out, exp_s)
    assert torch.all(q_buf[[0, -1]] == -128)
    assert torch.all(s_buf[[0, -1]] == -1.0)


@_nvidia
@pytest.mark.parametrize("with_bias", [False, True], ids=["no-bias", "bias"])
def test_prepared_linear_populates_caller_owned_output(with_bias: bool) -> None:
    torch.manual_seed(132)
    rows, in_f, out_f = 129, 256, 257
    in_q, in_s, w_q, w_s, bias, _ = _rand_prepared(
        (rows,), in_f, out_f, bias_dtypes=(_BF16 if with_bias else None, None)
    )
    plan = _default_plan(w_q)
    expected = _exec(in_q, in_s, w_q, w_s, bias, _BF16, plan)
    out_buf = torch.full((rows + 2, out_f), torch.nan, dtype=_BF16, device="cuda")
    out = out_buf[1:-1]
    assert _exec(in_q, in_s, w_q, w_s, bias, _BF16, plan, out=out) is out
    assert torch.equal(out, expected)
    assert torch.isnan(out_buf[[0, -1]]).all()


@_sm120
@pytest.mark.parametrize("activation_fn", [None, "swiglu"])
def test_fused_preparation_keeps_rotation_beyond_fp16_range(activation_fn: str | None) -> None:
    signs = rotate_groups(torch.eye(256, device="cuda")[:1], 256).sign().to(_FP16)
    x, maximum = (
        (torch.cat((torch.full_like(signs, 128), signs * 128), dim=-1), 262144.0)
        if activation_fn == "swiglu"
        else (signs * 8192, 131072.0)
    )
    output, scale = (
        torch.full((1, 256), -128, device="cuda", dtype=torch.int8),
        torch.full((1,), -1.0, device="cuda"),
    )
    int8_nvidia._prep_kernels.fused_rotate_quantize_input(
        x,
        output,
        scale,
        256,
        activation=Activation.swiglu() if activation_fn == "swiglu" else None,
        num_warps=4,
    )
    expected = torch.zeros_like(output)
    expected[0, 0] = 127
    assert torch.equal(output, expected)
    torch.testing.assert_close(scale, torch.full_like(scale, maximum / 127), rtol=1e-7, atol=0)


@_sm120
@pytest.mark.parametrize(
    "spec",
    [
        pytest.param((512, 256, 256, 256, _BF16), id="aligned"),
        pytest.param((513, 256, 256, 256, _BF16), id="ragged-m"),
        pytest.param((513, 257, 256, 256, _BF16), id="ragged-mn"),
        pytest.param((513, 257, 272, 16, _BF16), id="ragged-mnk"),
        pytest.param((2177, 257, 272, 16, _BF16), id="second-m-group"),
        pytest.param((513, 257, 64, 64, _BF16), id="short-k"),
        pytest.param((512, 256, 256, 256, _FP32), id="float32"),
    ],
)
@pytest.mark.parametrize("with_bias", [False, True], ids=["no-bias", "bias"])
def test_sm120_large_matmul_matches_reference(
    spec: tuple[int, int, int, int, torch.dtype], with_bias: bool
) -> None:
    rows, out_f, in_f, gs, dtype = spec
    torch.manual_seed(139)
    x = torch.randn(rows, in_f, dtype=dtype, device="cuda")
    qdata, scale = _rand_int8_weight(out_f, in_f)
    bias = _rand_bias(out_f, dtype if with_bias else None)
    plan = _default_plan(qdata)
    assert (
        plan.gemm_kernel,
        plan.gemm_block_m,
        plan.gemm_block_n,
        plan.gemm_block_k,
        plan.gemm_num_warps,
    ) == ("gluon_tma", 128, 256, 64, 8)
    actual = int8_nvidia.linear(x, qdata, scale, bias, gs, execution_plan=plan)
    prepared = _prep(
        x,
        in_f,
        gs,
        activation=None,
        execution_plan=plan,
        target=AcceleratorTarget.from_device(x.device),
    )
    expected = linear_prepared(*prepared, qdata, scale, dtype, bias)
    if dtype is _BF16 and bias is None:
        assert torch.equal(actual, expected)
    elif dtype is _BF16:
        torch.testing.assert_close(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.04)


@_sm120
@pytest.mark.parametrize(
    "spec",
    [
        (1, 64, 96, _BF16, False),
        (512, 512, 256, _BF16, True),
        (513, 512, 256, _FP16, False),
        (2177, 512, 256, _FP32, True),
        (512, 512, 257, _BF16, False),
        (513, 512, 257, _FP16, True),
        (512, 272, 256, _FP32, False),
        (513, 272, 257, _BF16, True),
        (2177, 272, 257, _FP16, False),
        (513, 64, 96, _FP32, True),
    ],
)
def test_per_tile_tail_matches_split_with_bias_and_strided_output(
    spec: tuple[int, int, int, torch.dtype, bool],
) -> None:
    rows, k, n, dtype, paired = spec
    torch.manual_seed(927)
    val, rs, w, s, b, sec = _rand_prepared(
        (1, rows), k, n, paired=paired, bias_dtypes=(_FP32, _FP16)
    )
    plan = _baseline_plan(k)
    first = linear_prepared(val, rs, w, s, dtype, b)
    expected = (
        first
        if sec is None
        else torch.cat((first, linear_prepared(val, rs, sec[0], sec[1], dtype, sec[2])), dim=-1)
    )
    _assert_strided_out(
        lambda out: _exec(val, rs, w, s, b, dtype, plan, second_projection=sec, out=out),
        (1, rows),
        n * (2 if paired else 1),
        dtype,
        expected,
        exact=False,
    )


@_sm120
@pytest.mark.parametrize(
    "spec",
    [
        (16, _BF16, False, (None, None)),
        (48, _FP16, False, (_FP32, None)),
        (64, _FP32, True, (None, None)),
        (80, _BF16, True, (_FP16, _FP32)),
        (144, _FP16, True, (None, _BF16)),
        (192, _FP32, False, (_FP32, None)),
        (208, _BF16, True, (_FP16, _FP32)),
        (208, _FP16, False, (None, None)),
        (528, _BF16, True, (None, _BF16)),
        (528, _FP32, True, (None, None)),
    ],
)
def test_sm120_tma_gemm_matches_baseline_across_tails_dtypes_and_paired(
    spec: tuple[int, torch.dtype, bool, tuple[torch.dtype | None, torch.dtype | None]],
) -> None:
    k, dtype, paired, bias_dtypes = spec
    torch.manual_seed(600 + k)
    rows, n = 259, 515
    val, rs, w, s, b, sec = _rand_prepared(
        (rows,),
        k,
        n,
        paired=paired,
        bias_dtypes=bias_dtypes,
        scale_mult=0.02,
        weight_scale_mult=0.03,
    )
    expected = _exec(
        val, rs, w, s, b, dtype, _baseline_plan(k, grouped=True), second_projection=sec
    )
    tma_plan = _select_plan(_SM120, in_features=k)
    assert tma_plan.gemm_kernel == "gluon_tma"
    group_ms = (0, 8, 16) if k == 208 and paired and bias_dtypes[0] is not None else (16,)
    with capture_triton_launches() as launched:
        for gm in group_ms:
            plan = replace(tma_plan, gemm_group_m=gm)
            _assert_strided_out(
                lambda out, p=plan: _exec(
                    val, rs, w, s, b, dtype, p, out=out, second_projection=sec
                ),
                (rows,),
                n * (2 if paired else 1),
                dtype,
                expected,
                pad=16,
            )
    assert launched.count("int8_tma_gemm_nvidia_kernel") == len(group_ms)


@_sm120
def test_sm120_tma_gemm_compiles_once_across_row_counts() -> None:
    torch.manual_seed(701)
    w, s = _rand_int8_weight(2048, 512)
    with capture_triton_launch_metadata() as records:
        for rows in (2048, 4096, 4097, 5120, 7937):
            plan = _default_plan(w, target=_SM120, rows=rows)
            assert plan.gemm_kernel == "gluon_tma"
            _exec(_rand_i8((rows, 512)), _rand_scales(rows), w, s, None, _BF16, plan)
    tma = [m for m in records if m.get("name") == "int8_tma_gemm_nvidia_kernel"]
    assert len(tma) == 5
    assert len({m["function"] for m in tma}) == 1


@_sm120
@pytest.mark.parametrize("case", ["aligned", "offset", "k_tail", "non_contiguous", "second_weight"])
def test_sm120_tma_gemm_falls_back_for_unaligned_operands(case: str) -> None:
    torch.manual_seed(702)
    rows, n, k = 4096, 1024, 520 if case == "k_tail" else 512
    val = _rand_i8((rows, k), offset=8 if case == "offset" else 0)
    w = _rand_i8((n, k + 16))[:, :k] if case == "non_contiguous" else _rand_i8((n, k))
    sec = (
        (_rand_i8((n, k), offset=8), _rand_scales((n, 1), 0.02), _rand_bias(n, _FP16))
        if case == "second_weight"
        else None
    )
    args = (
        val,
        _rand_scales(rows, 0.02),
        w,
        _rand_scales((n, 1), 0.02),
        _rand_bias(n, _BF16),
        _BF16,
    )
    plan = _default_plan(w, target=_SM120, rows=rows)
    assert plan.gemm_kernel == "gluon_tma"
    expected = _exec(*args, _baseline_plan(k, grouped=True), second_projection=sec)
    with capture_triton_launches() as launched:
        actual = _exec(*args, plan, second_projection=sec)
    assert [m for m in launched if m == "int8_tma_gemm_nvidia_kernel"] == (
        ["int8_tma_gemm_nvidia_kernel"] if case == "aligned" else []
    )
    assert torch.equal(actual, expected)


@_sm120
def test_sm120_tma_gemm_supports_cuda_graph_capture_and_replay() -> None:
    torch.manual_seed(703)
    rows, k, n = 4096, 512, 1024
    val, rs, w, s, b, sec = _rand_prepared(
        (rows,), k, n, paired=True, bias_dtypes=(_BF16, None), scale_mult=0.02
    )
    plan = _default_plan(w, target=_SM120, rows=rows)
    assert plan.gemm_kernel == "gluon_tma"
    out_p, out_2 = (
        torch.zeros((rows, n), device="cuda", dtype=_BF16),
        torch.zeros((rows, 2 * n), device="cuda", dtype=_BF16),
    )

    def run_both() -> None:
        _exec(val, rs, w, s, b, _BF16, plan, out=out_p)
        _exec(val, rs, w, s, b, _BF16, plan, out=out_2, second_projection=sec)

    with capture_triton_launches() as launched:
        run_both()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_both()
    assert launched.count("int8_tma_gemm_nvidia_kernel") == 4
    out_p.zero_()
    out_2.zero_()
    val.random_(-127, 128)
    graph.replay()
    torch.cuda.synchronize()
    ref = _baseline_plan(k, grouped=True)
    assert torch.equal(out_p, _exec(val, rs, w, s, b, _BF16, ref))
    assert torch.equal(out_2, _exec(val, rs, w, s, b, _BF16, ref, second_projection=sec))


@_mma_v2
@pytest.mark.parametrize(
    "spec",
    [
        (1, 64, 96, _BF16, False, (None, None)),
        (16, 272, 257, _FP16, False, (_BF16, None)),
        (97, 512, 256, _FP32, True, (None, None)),
        (513, 512, 256, _BF16, True, (_FP32, None)),
        (513, 272, 257, _FP16, True, (None, _FP16)),
        (2177, 512, 1024, _BF16, True, (_FP32, _FP16)),
        (2177, 272, 257, _FP32, False, (_BF16, None)),
        (8193, 256, 64, _FP16, True, (None, None)),
        (513, 512, 256, _FP32, True, (_FP32, _FP16)),
        (2177, 512, 1024, _FP16, False, (None, None)),
    ],
)
def test_sm8x_schedules_match_base_schedule_with_tails(
    spec: tuple[int, int, int, torch.dtype, bool, tuple[torch.dtype | None, torch.dtype | None]],
) -> None:
    rows, k, n, dtype, paired, bias_dtypes = spec
    torch.manual_seed(889)
    val, rs, w, s, b, sec = _rand_prepared((1, rows), k, n, paired=paired, bias_dtypes=bias_dtypes)
    args = (val, rs, w, s, b, dtype)
    expected = _exec(*args, _baseline_plan(k), second_projection=sec)
    selected = _select_plan(_SM89, in_features=k, rows=rows, out_features=n)
    _assert_strided_out(
        lambda out: _exec(*args, selected, out=out, second_projection=sec),
        (1, rows),
        n * (2 if paired else 1),
        dtype,
        expected,
    )
    for class_rows, class_n in ((1, 64), (256, 1024), (8192, 128), (2048, 1024), (8192, 4096)):
        plan = _select_plan(_SM89, in_features=k, rows=class_rows, out_features=class_n)
        if plan != selected:
            assert torch.equal(_exec(*args, plan, second_projection=sec), expected), plan


@_mma_v2
@pytest.mark.parametrize(("k", "n"), [(256, 1024), (256, 2048), (512, 96), (8192, 1024)])
def test_sm8x_layer_compiles_within_palette_across_row_counts(k: int, n: int) -> None:
    torch.manual_seed(k + n)
    w, s = _rand_int8_weight(n, k)
    tiles = set()
    with capture_triton_launch_metadata() as records:
        for rows in (1, 2, 15, 16, 17, 64, 97, 128, 255, 256, 769, 1535, 1536, 2048, 4097, 8192):
            plan = _default_plan(w, target=_SM89, rows=rows)
            _exec(_rand_i8((rows, k)), _rand_scales(rows), w, s, None, _BF16, plan)
            tiles.add((plan.gemm_block_m, plan.gemm_block_n))
    launched: dict[str, set[object]] = {}
    for meta in records:
        launched.setdefault(meta["name"], set()).add(meta["function"])
    unsplit = len(launched.get("int8_gemm_kernel", ())) + len(
        launched.get("int8_async_copy_gemm_nvidia_kernel", ())
    )
    splitk = len(launched.get("int8_gemm_splitk_kernel", ()))
    assert len(tiles) <= len(nvidia_tuning.ARCH_TUNINGS["sm89"].gemm.tiles)
    assert unsplit <= len(tiles)
    assert len(launched.get("int8_splitk_reduce_kernel", ())) == 0
    if k < 8192:
        assert unsplit == len(tiles)
        assert splitk == 0
    else:
        assert splitk <= 1
        assert unsplit + splitk <= len(tiles) + 1


@_mma_v2
@pytest.mark.parametrize(("n", "group_m"), [(1000, 0), (1000, 16), (2000, 0)])
def test_sm8x_gluon_gemm_matches_base_schedule_with_any_grouping(n: int, group_m: int) -> None:
    torch.manual_seed(n + group_m)
    val, rs, w, s, b, _ = _rand_prepared((3969,), 512, n, bias_dtypes=(_BF16, None))
    plan = replace(_default_plan(w, target=_SM89, rows=3969), gemm_group_m=group_m)
    assert plan.gemm_kernel == "gluon_async_copy"
    assert torch.equal(
        _exec(val, rs, w, s, b, _BF16, plan), _exec(val, rs, w, s, b, _BF16, _baseline_plan(512))
    )


@_mma_v2
@pytest.mark.parametrize(("offset", "k"), [(0, 512), (8, 512), (0, 520)])
def test_sm8x_gluon_gemm_falls_back_for_unaligned_operands(offset: int, k: int) -> None:
    torch.manual_seed(417)
    w, s = _rand_int8_weight(1000, k)
    args = (
        _rand_i8((2304, k), offset=offset),
        _rand_scales(2304),
        w,
        s,
        _rand_bias(1000, _BF16),
        _BF16,
    )
    plan = _default_plan(w, target=_SM89, rows=2304)
    with capture_triton_launches() as launched:
        actual = _exec(*args, plan)
    assert plan.gemm_kernel == "gluon_async_copy"
    assert ("int8_async_copy_gemm_nvidia_kernel" in launched) is (offset == 0 and k % 16 == 0)
    assert torch.equal(actual, _exec(*args, _baseline_plan(k)))


@_mma_v2
@pytest.mark.parametrize("unaligned_operand", ["input", "second_weight"])
def test_explicit_async_copy_plan_preserves_paired_fma_on_unaligned_operand(
    unaligned_operand: str,
) -> None:
    torch.manual_seed(889)
    rows, k, n = 513, 512, 1024
    w, s = _rand_int8_weight(n, k)
    sec = (
        _rand_i8((n, k), offset=8 if unaligned_operand == "second_weight" else 0),
        _rand_scales((n, 1)),
        _rand_bias(n, _FP16),
    )
    base = _baseline_plan(k)
    plan = replace(
        base,
        gemm_kernel="gluon_async_copy",
        gemm_block_m=128,
        gemm_block_n=128,
        gemm_block_k=64,
        gemm_num_warps=4,
        gemm_num_stages=3,
    )
    args = (
        _rand_i8((rows, k), offset=8 if unaligned_operand == "input" else 0),
        _rand_scales(rows),
        w,
        s,
        _rand_bias(n, _FP32),
        _FP32,
    )
    assert torch.equal(
        _exec(*args, plan, second_projection=sec), _exec(*args, base, second_projection=sec)
    )


@_mma_v2
@pytest.mark.parametrize(
    "spec",
    [
        ((1537, 256, 1000), _BF16, (None, None), 0),
        ((1537, 256, 1000), _FP16, (_FP16, _FP32), 8),
        ((1024, 256, 2560), _BF16, (None, _FP32), 8),
        ((1024, 256, 2560), _FP16, (_FP32, None), 0),
        ((1041, 272, 2577), _BF16, (_FP16, _FP32), 0),
        ((1041, 272, 2577), _FP16, (None, None), 8),
    ],
)
def test_sm8x_async_copy_swiglu_matches_paired_reference(
    spec: tuple[
        tuple[int, int, int], torch.dtype, tuple[torch.dtype | None, torch.dtype | None], int
    ],
) -> None:
    (rows, features, width), dtype, bias_dtypes, group_m = spec
    torch.manual_seed(901)
    q, s, w0, s0, b0, sec = _rand_prepared(
        (rows,), features, width, paired=True, bias_dtypes=bias_dtypes, scale_2d=False
    )
    assert sec is not None
    plan = replace(
        _default_plan(w0, target=_SM89, rows=rows, paired=True, swiglu=True), gemm_group_m=group_m
    )
    assert plan.gemm_kernel == "gluon_async_copy"
    assert _supports_swiglu(w0, sec[0], dtype, execution_plan=plan, target=_SM89)
    expected = _paired_swiglu_expected(q, s, w0, s0, b0, sec, dtype, plan, _SM89)
    actual = _swiglu(q, s, w0, s0, b0, sec, dtype, execution_plan=plan, target=_SM89)
    torch.testing.assert_close(
        actual, expected, rtol=2 * torch.finfo(dtype).eps, atol=torch.finfo(dtype).smallest_normal
    )
    storage = torch.full((rows, width + 32), torch.nan, device="cuda", dtype=dtype)
    out = storage[:, 16:-16]
    assert _swiglu(q, s, w0, s0, b0, sec, dtype, out=out, execution_plan=plan, target=_SM89) is out
    torch.testing.assert_close(out, actual, rtol=0, atol=0)
    assert storage[:, :16].isnan().all()
    assert storage[:, -16:].isnan().all()


@_mma_v2
def test_sm8x_async_copy_swiglu_dispatches_and_falls_back() -> None:
    k_name = "int8_async_copy_swiglu_gemm_nvidia_kernel"
    torch.manual_seed(903)
    for rows, features, width in ((1537, 256, 1000), (1024, 256, 2560)):
        q, s, w0, s0, _, sec = _rand_prepared((rows,), features, width, paired=True, scale_2d=False)
        assert sec is not None
        plan = _default_plan(w0, target=_SM89, rows=rows, paired=True, swiglu=True)
        assert plan.gemm_kernel == "gluon_async_copy"
        with capture_triton_launches() as launched:
            actual = _swiglu(q, s, w0, s0, None, sec, _BF16, execution_plan=plan, target=_SM89)
        assert k_name in launched
        expected = _paired_swiglu_expected(q, s, w0, s0, None, sec, _BF16, plan, _SM89)
        torch.testing.assert_close(
            actual,
            expected,
            rtol=2 * torch.finfo(_BF16).eps,
            atol=torch.finfo(_BF16).smallest_normal,
        )
    dev_t = AcceleratorTarget.from_device(torch.device("cuda"))
    if dev_t.is_nvidia_cuda and dev_t.is_supported:
        assert _supports_swiglu(w0, sec[0], _BF16, execution_plan=plan)
        with capture_triton_launches() as launched:
            auto_actual = _swiglu(q, s, w0, s0, None, sec, _BF16, execution_plan=plan)
        assert k_name in launched
        torch.testing.assert_close(auto_actual, actual, rtol=0, atol=0)

    torch.manual_seed(902)
    rows, features, width = 1024, 256, 2560
    q, s, w0, s0, b0, sec = _rand_prepared(
        (rows,), features, width, paired=True, bias_dtypes=(_FP16, _FP32), scale_2d=False
    )
    assert sec is not None
    w1, s1, b1 = sec
    plan = _default_plan(w0, target=_SM89, rows=rows, paired=True, swiglu=True)

    def assert_fallback(
        in_t: torch.Tensor, wa: torch.Tensor, wb: torch.Tensor, out_dt: torch.dtype
    ) -> None:
        s_pair = (wb, s1, b1)
        expected_fb = _paired_swiglu_expected(in_t, s, wa, s0, b0, s_pair, out_dt, plan, _SM89)
        with capture_triton_launches() as launched_fb:
            actual_fb = _swiglu(
                in_t, s, wa, s0, b0, s_pair, out_dt, execution_plan=plan, target=_SM89
            )
        assert k_name not in launched_fb
        torch.testing.assert_close(actual_fb, expected_fb, rtol=0, atol=0)

    assert_fallback(q, w0, w1, _FP32)
    assert_fallback(_rand_i8((rows, features), offset=8), w0, w1, _BF16)
    in_u, wu0, wu1 = (
        _rand_i8((rows, features + 8)),
        _rand_i8((width, features + 8)),
        _rand_i8((width, features + 8)),
    )
    assert not _supports_swiglu(wu0, wu1, _BF16, execution_plan=plan, target=_SM89)
    assert_fallback(in_u, wu0, wu1, _BF16)
    w_strided = _rand_i8((width, 2 * features))[:, :features]
    assert not _supports_swiglu(w_strided, w1, _BF16, execution_plan=plan, target=_SM89)
    assert_fallback(q, w_strided, w1, _BF16)


@_mma_v2
@pytest.mark.parametrize(
    "spec",
    [
        (1, 16, 16, None, _BF16, False),
        (7, 96, 16, "gelu_tanh", _FP16, True),
        (129, 256, 256, "swiglu", _BF16, False),
        (1000, 768, 64, None, _FP32, True),
        (1000, 1024, 256, "gelu_tanh", _BF16, False),
        (129, 256, 256, "swiglu", _FP16, True),
        (1000, 768, 64, "swiglu", _FP32, False),
        (7, 96, 16, None, _FP16, False),
        (1000, 1024, 256, "gelu_tanh", _FP32, True),
    ],
)
def test_sm8x_one_warp_preparation_stays_within_one_code(
    spec: tuple[int, int, int, str | None, torch.dtype, bool],
) -> None:
    rows, in_f, gs, act_fn, dtype, static = spec
    torch.manual_seed(rows + in_f)
    value = (torch.randn(rows, in_f * (2 if act_fn == "swiglu" else 1), device="cuda") * 4).to(
        dtype
    )
    in_scale = torch.tensor(0.05, device="cuda") if static else None
    base = _select_plan(_SM120, in_features=in_f)
    act = None if act_fn is None else getattr(Activation, act_fn)()
    dev_t = AcceleratorTarget.from_device(value.device)
    exp_q, exp_s = _prep(
        value, in_f, gs, activation=act, input_scale=in_scale, execution_plan=base, target=dev_t
    )
    q, s = _prep(
        value,
        in_f,
        gs,
        activation=act,
        input_scale=in_scale,
        execution_plan=replace(base, fused_num_warps=1),
        target=dev_t,
    )
    if act_fn is None:
        assert torch.equal(q, exp_q)
        assert torch.equal(s, exp_s)
    else:
        assert (q.to(torch.int16) - exp_q.to(torch.int16)).abs().max().item() <= 1
        torch.testing.assert_close(s, exp_s, rtol=2e-6, atol=0)


@pytest.mark.parametrize(
    ("x_cols", "q_cols", "gs", "act", "target", "pattern"),
    [
        (17, 16, 16, None, None, r"must have shape \(2, 16\)"),
        (17, 16, 16, Activation.gelu_tanh(), None, r"must have shape \(2, 16\)"),
        (33, 16, 16, Activation.swiglu(), None, r"must have shape \(2, 32\)"),
        (49_408, 49_408, 256, None, _SM120, "does not support row width 49408"),
    ],
)
def test_fused_preparation_validation(
    x_cols: int,
    q_cols: int,
    gs: int,
    act: Activation | None,
    target: AcceleratorTarget | None,
    pattern: str,
) -> None:
    with pytest.raises(ValueError, match=pattern):
        int8_nvidia._prep_kernels.fused_rotate_quantize_input(
            torch.zeros(2, x_cols),
            torch.zeros(2, q_cols, dtype=torch.int8),
            torch.zeros(2, dtype=_FP32),
            gs,
            activation=act,
            num_warps=4,
            target=target,
        )


@_gpu
@pytest.mark.parametrize("dtype", [_FP16, _BF16])
@pytest.mark.parametrize("with_bias", [False, True], ids=["no-bias", "bias"])
def test_fused_swiglu_linear_matches_materialized_path(dtype: torch.dtype, with_bias: bool) -> None:
    torch.manual_seed(82)
    weight, qdata, scale = _make_convrot_int8(96, 512, 256, dtype=dtype)
    raw = torch.randn(512, 1024, dtype=dtype, device="cuda")
    bias = _rand_bias(96, dtype if with_bias else None)
    up, gate = raw.chunk(2, dim=-1)
    expected = linear(up.float() * F.silu(gate.float()), qdata, scale, 256, bias).to(dtype)
    (actual_default,) = linear_projections(
        torch.cat((gate, up), dim=-1), [(weight, bias)], activation=Activation.swiglu()
    )
    (actual_up_first,) = linear_projections(
        raw, [(weight, bias)], activation=Activation.swiglu(up_first=True)
    )
    assert torch.equal(actual_default, actual_up_first)
    torch.testing.assert_close(actual_default, expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize(
    ("activation_fn", "input_factor", "with_bias"),
    [(None, 1, False), ("gelu_tanh", 1, True), ("relu2", 1, True), ("swiglu", 2, True)],
)
def test_semantic_linear_fake_kernel_traces_large_shapes_under_fullgraph_compile(
    activation_fn: str | None, input_factor: int, with_bias: bool
) -> None:
    rows, in_f, out_f = 131_072, 14_336, 28_672
    x = torch.empty(rows, input_factor * in_f, dtype=_BF16, device="meta")
    qdata, scale = (
        torch.empty(out_f, in_f, dtype=torch.int8, device="meta"),
        torch.empty(out_f, 1, dtype=_FP32, device="meta"),
    )
    bias = torch.empty(out_f, dtype=_BF16, device="meta") if with_bias else None
    ensure_convrot_int8_linear_ops()

    def call(
        v: torch.Tensor, p: torch.Tensor, ws: torch.Tensor, b: torch.Tensor | None
    ) -> torch.Tensor:
        if activation_fn is None:
            return torch.ops.piper_kernels.convrot_int8_linear(v, p, ws, b, 256)
        pq, ps = torch.ops.piper_kernels.convrot_int8_prepare_input(v, 256, activation_fn)
        return torch.ops.piper_kernels.convrot_int8_linear_prepared(pq, ps, p, ws, b, v.dtype)

    actual = torch.compile(call, backend="eager", fullgraph=True)(x, qdata, scale, bias)
    assert actual.shape == (rows, out_f)
    assert actual.numel() > 2**31
    assert actual.dtype is x.dtype
    assert actual.device.type == "meta"


@_gpu
@pytest.mark.parametrize(
    "spec",
    [
        (None, 17, 64, 64, 1),
        ("gelu_tanh", 512, 512, 256, 1),
        ("relu2", 512, 512, 256, 1),
        ("swiglu", 512, 512, 256, 2),
    ],
)
def test_cuda_semantic_linear_custom_ops_pass_opcheck(
    spec: tuple[str | None, int, int, int, int],
) -> None:
    act_fn, rows, in_f, gs, factor = spec
    torch.manual_seed(124)
    x = torch.randn(rows, factor * in_f, dtype=_BF16, device="cuda")
    qdata, scale = _rand_int8_weight(32, in_f)
    bias = torch.randn(32, dtype=_BF16, device="cuda")
    ensure_convrot_int8_linear_ops()
    op, args = (
        (torch.ops.piper_kernels.convrot_int8_linear.default, (x, qdata, scale, bias, gs))
        if act_fn is None
        else (torch.ops.piper_kernels.convrot_int8_prepare_input.default, (x, gs, act_fn))
    )
    assert set(torch.library.opcheck(op, args).values()) == {"SUCCESS"}


@_gpu
@pytest.mark.parametrize("op", ["addmm", "add"])
def test_cuda_semantic_update_custom_ops_pass_opcheck(op: str) -> None:
    torch.manual_seed(126 if op == "addmm" else 127)
    weight, qdata, scale = _make_convrot_int8(32, 64, 64)
    if op == "addmm":
        m1, m2 = (
            torch.randn(32, 4, dtype=_BF16, device="cuda"),
            torch.randn(4, 64, dtype=_BF16, device="cuda"),
        )
        weight.addmm_(m1, m2, alpha=0)
        res = torch.library.opcheck(
            torch.ops.piper_kernels.convrot_int8_addmm_.default,
            (qdata, scale, m1, m2, 64, 0.5, 1.25, 123),
        )
    else:
        upd = torch.randn(32, 64, dtype=_BF16, device="cuda")
        weight.add_(upd, alpha=0)
        res = torch.library.opcheck(
            torch.ops.piper_kernels.convrot_int8_add_.default,
            (qdata, scale, upd, 64, 1.25, 123),
            kwargs={"beta": 0.25},
        )
    assert set(res.values()) == {"SUCCESS"}


@_gpu
@pytest.mark.parametrize("input_activation", [None, "gelu_tanh", "swiglu"])
def test_cuda_linear_accepts_noncontiguous_vector_bias(input_activation: str | None) -> None:
    torch.manual_seed(125)
    weight = _make_convrot_int8(96, 512, 256)[0]
    x = torch.randn(512, 1024 if input_activation == "swiglu" else 512, dtype=_BF16, device="cuda")
    bias = torch.randn(192, dtype=_BF16, device="cuda")[::2]
    assert not bias.is_contiguous()
    if input_activation is None:
        assert torch.equal(F.linear(x, weight, bias), F.linear(x, weight, bias.contiguous()))
    else:
        act = getattr(Activation, input_activation)()
        assert torch.equal(
            linear_projections(x, [(weight, bias)], activation=act)[0],
            linear_projections(x, [(weight, bias.contiguous())], activation=act)[0],
        )


@_gpu
def test_triton_linear_runs_under_fullgraph_compile_with_noncontiguous_input() -> None:
    module = nn.Linear(64, 96, bias=True, device="meta", dtype=_BF16)
    module.weight = nn.Parameter(_make_convrot_int8(96, 64, 64)[0], requires_grad=False)
    module.bias = nn.Parameter(torch.randn(96, dtype=_BF16, device="cuda"), requires_grad=False)
    x = torch.randn(2, 17, 64, dtype=_BF16, device="cuda").transpose(0, 1)
    assert not x.is_contiguous()
    assert torch.equal(torch.compile(module, fullgraph=True)(x), module(x))


@_gpu
@pytest.mark.parametrize(
    ("grad_mode", "autocast_dtype", "compiled"),
    [
        (torch.no_grad, _BF16, False),
        (torch.inference_mode, _FP16, False),
        (torch.no_grad, _FP16, True),
        (torch.inference_mode, _BF16, True),
    ],
)
def test_cuda_autocast_normalizes_semantic_linear(
    compiled: bool,
    grad_mode: type[torch.no_grad | torch.inference_mode],
    autocast_dtype: torch.dtype,
) -> None:
    torch.manual_seed(126)
    inp = torch.randn(17, 256, device="cuda", dtype=_FP32) * 0.01
    weight = ConvRotInt8Tensor.from_hp(
        torch.randn(128, 256, device="cuda", dtype=_BF16) * 0.01, group_size=16
    )
    bias = torch.randn(128, device="cuda", dtype=_FP32) * 0.01
    with grad_mode(), torch.autocast("cuda", dtype=autocast_dtype):
        actual = (
            torch.compile(lambda v, b: F.linear(v, weight, b), fullgraph=True)(inp, bias)
            if compiled
            else F.linear(inp, weight, bias)
        )
    with torch.no_grad():
        expected = F.linear(
            inp.to(autocast_dtype), weight.to(dtype=autocast_dtype), bias.to(autocast_dtype)
        )
    assert actual.dtype is autocast_dtype
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, expected)


@_gpu
@pytest.mark.parametrize("rows", [17, 512], ids=["split", "fused"])
def test_swiglu_linear_runs_under_fullgraph_compile_with_noncontiguous_input(rows: int) -> None:
    torch.manual_seed(97)
    weight = _make_convrot_int8(96, 512, 256)[0]
    raw = torch.randn(rows, 2, 1024, dtype=_BF16, device="cuda")[:, 0, :]
    assert not raw.is_contiguous()

    def call(v: torch.Tensor) -> torch.Tensor:
        return linear_projections(v, [weight], activation=Activation.swiglu())[0]

    assert torch.equal(torch.compile(call, fullgraph=True)(raw), call(raw))


@_gpu
@pytest.mark.parametrize("dtype", [_FP16, _BF16, _FP32])
@pytest.mark.parametrize(
    ("op", "beta", "alpha"),
    [
        ("addmm", 0.25, 1.5),
        ("addmm", 0, 1.5),
        ("addmm", 0.25, 0),
        ("add", 1, 1.5),
        ("add", 0.25, -0.25),
        ("add", -0.5, 1.5),
        ("add", 0, -0.25),
    ],
)
def test_triton_update_matches_gpu_reference(
    dtype: torch.dtype, op: str, beta: float, alpha: float
) -> None:
    torch.manual_seed(18 if op == "addmm" else 19)
    weight = torch.randn(96, 64, dtype=dtype, device="cuda")
    actual = ConvRotInt8Tensor.from_hp(weight, group_size=64)
    if op == "addmm":
        m1, m2 = (
            torch.randn(96, 8, dtype=dtype, device="cuda"),
            torch.randn(8, 64, dtype=dtype, device="cuda"),
        )
        exp_q, exp_s = _oracle_requantize_update(
            actual.qdata.cpu(),
            actual.scale.cpu(),
            m1.cpu().float() @ m2.cpu().float(),
            group_size=64,
            beta=beta,
            alpha=alpha,
        )
        result = actual.addmm_(m1, m2, beta=beta, alpha=alpha)
    else:
        upd = torch.randn_like(weight)
        exp_q, exp_s = _oracle_requantize_update(
            actual.qdata.cpu(), actual.scale.cpu(), upd.cpu(), group_size=64, beta=beta, alpha=alpha
        )
        result = actual.add_(upd, beta=beta, alpha=alpha)
    assert result is actual
    assert (
        actual.qdata.to(torch.int16) - exp_q.to(actual.qdata.device, torch.int16)
    ).abs().max().item() <= 2
    assert torch.allclose(
        actual.scale, exp_s.to(actual.scale.device), rtol=2 * torch.finfo(dtype).eps, atol=1e-7
    )


@_gpu
@pytest.mark.parametrize("op", ["addmm", "add"])
def test_triton_update_runs_under_torch_compile(op: str) -> None:
    torch.manual_seed(30 if op == "addmm" else 31)
    expected = ConvRotInt8Tensor.from_hp(
        torch.randn(32, 64, dtype=_BF16, device="cuda"), group_size=64
    )
    actual = expected.clone()
    if op == "addmm":
        m1, m2 = (
            torch.randn(32, 4, dtype=_BF16, device="cuda"),
            torch.randn(4, 64, dtype=_BF16, device="cuda"),
        )
        expected.addmm_(m1, m2, beta=0.5, alpha=1.25, rounding_seed=123)
        result = torch.compile(
            lambda t, a, b: t.addmm_(a, b, beta=0.5, alpha=1.25, rounding_seed=123), fullgraph=True
        )(actual, m1, m2)
    else:
        upd = torch.randn(32, 64, dtype=_BF16, device="cuda")
        expected.add_(upd, alpha=1.25)
        result = torch.compile(lambda t, u: t.add_(u, alpha=1.25), fullgraph=True)(actual, upd)
    assert result is actual
    assert torch.equal(actual.qdata, expected.qdata)
    assert torch.equal(actual.scale, expected.scale)


@_gpu
def test_triton_addmm_stochastic_rounding_replays_and_is_unbiased() -> None:
    rows, cols = 32, 8192
    rotated = torch.ones(rows, cols, dtype=_BF16, device="cuda")
    rotated[:, -1] = 2.0
    m1, m2 = torch.eye(rows, dtype=_BF16, device="cuda"), rotate_groups(rotated, 256)
    first, replay, other = (
        ConvRotInt8Tensor.from_quantized(
            torch.zeros(rows, cols, dtype=torch.int8, device="cuda"),
            torch.ones(rows, 1, dtype=_FP32, device="cuda"),
            group_size=256,
            logical_dtype=_BF16,
        )
        for _ in range(3)
    )
    first.addmm_(m1, m2, beta=0, rounding_seed=(1 << 64) - 1)
    replay.addmm_(m1, m2, beta=0, rounding_seed=(1 << 64) - 1)
    other.addmm_(m1, m2, beta=0, rounding_seed=(1 << 64) - 2)
    assert torch.equal(first.qdata, replay.qdata)
    assert torch.equal(first.scale, replay.scale)
    assert not torch.equal(first.qdata, other.qdata)
    assert torch.equal(first.scale, other.scale)
    samples = first.qdata[:, :-1]
    assert bool(((samples == 63) | (samples == 64)).all())
    assert samples.to(_FP32).mean().item() == pytest.approx(63.5, abs=0.01)
    assert bool((first.qdata[:, -1] == 127).all())


@_gpu
def test_triton_underflowing_float16_scales_in_addmm_and_linear() -> None:
    rotated = torch.zeros(1, 16, dtype=_FP16, device="cuda")
    rotated[0, 0] = 1e-6
    m1, m2 = torch.ones(1, 1, dtype=_FP16, device="cuda"), rotate_groups(rotated, 16)
    actual = ConvRotInt8Tensor.from_quantized(
        torch.zeros(1, 16, dtype=torch.int8, device="cuda"),
        torch.ones(1, 1, dtype=_FP32, device="cuda"),
        group_size=16,
        logical_dtype=_FP16,
    )
    exp_q, exp_s = _oracle_requantize_update(
        actual.qdata.cpu(),
        actual.scale.cpu(),
        m1.cpu().float() @ m2.cpu().float(),
        group_size=16,
        beta=0,
        alpha=1.0,
    )
    actual.addmm_(m1, m2, beta=0)
    assert torch.equal(actual.qdata, exp_q.to(actual.qdata.device))
    assert torch.equal(actual.scale, exp_s.to(actual.scale.device))
    assert actual.qdata[0, 0] == 127
    assert torch.count_nonzero(actual.qdata[0, 1:]) == 0

    qdata = torch.arange(-8, 8, dtype=torch.int8, device="cuda").reshape(1, 16)
    scale = torch.ones(1, 1, dtype=_FP32, device="cuda")
    weight = ConvRotInt8Tensor.from_quantized(qdata, scale, group_size=16, logical_dtype=_FP16)
    assert torch.equal(F.linear(m2, weight), linear(m2, qdata, scale, 16))


@_nvidia
def test_nvidia_dp4a_gemv_unit_stride_and_min_k_compile_once() -> None:
    """``N=1`` (stride 1) and ``K=16`` (``k_vec=1``) run on dp4a without recompiling."""
    torch.manual_seed(777)
    target = AcceleratorTarget.from_device(torch.device("cuda"))
    with capture_triton_launch_metadata() as records:
        for m, n, k in ((1, 1, 16), (2, 1, 48), (1, 7, 16), (2, 15, 80)):
            val, rs, w, s, b, _ = _rand_prepared((m,), k, n, bias_dtypes=(_BF16, None))
            plan = _default_plan(w, target=target, rows=m)
            actual = _exec(val, rs, w, s, b, _BF16, plan, target=target)
            expected = linear_prepared(val, rs, w, s, _BF16, b)
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    gemv = [r for r in records if r.get("name") == "int8_dp4a_gemv_nvidia_kernel"]
    assert len(gemv) == 4
    assert len({r["function"] for r in gemv}) == 1

    # Multi-GEMV also handles N=1 and K=16 cleanly on the dp4a kernel.
    x = torch.randn(1, 16, dtype=_BF16, device="cuda")
    w0, q0, s0 = _make_convrot_int8(1, 16, 16)
    w1, q1, s1 = _make_convrot_int8(1, 16, 16)
    with capture_triton_launches() as launched:
        y0, y1 = linear_projections(x, (w0, w1))
    assert launched.count("int8_dp4a_multi_gemv_nvidia_kernel") == 1
    assert torch.equal(y0, linear(x, q0, s0, 16))
    assert torch.equal(y1, linear(x, q1, s1, 16))
