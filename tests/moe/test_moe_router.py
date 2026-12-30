"""Contract, parity, compile, opcheck, and graph-capture tests for ``moe_router``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch
from _trellis_fixtures import make_trellis_3d
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import DispatchThreshold
from piper_kernels.ops import (
    GraphWorkspace,
    MoERouterScoring,
    Norm,
    PreparedActivation,
    ffn,
    linear,
    moe_ffn,
    moe_router,
    norm,
    prepare_input,
)
from piper_kernels.ops._moe_router._amd import backend as amd_backend
from piper_kernels.ops._moe_router._amd import tuning as amd_tuning
from piper_kernels.ops._moe_router._nvidia import backend as nv_backend
from piper_kernels.ops._moe_router._nvidia import tuning as nv_tuning
from piper_kernels.ops._moe_router.contracts import MoERouterBackend, MoERouterInputs
from piper_kernels.ops._moe_router.dispatch import moe_router_dispatch, select_moe_router_plan
from piper_kernels.ops._moe_router.reference import (
    moe_router_reference,
    moe_router_topk_reference,
)
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor, QuantizedWeight

_BF16 = torch.bfloat16
_FP16 = torch.float16
_FP32 = torch.float32
_SIMT_KERNEL = "moe_router_splitk_simt_kernel"
_TC_KERNEL = "moe_router_splitk_tc_kernel"
_REDUCE_KERNEL = "moe_router_reduce_topk_kernel"
_REQUIRE_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")


def _gpu_test[T](fn: T) -> T:
    return pytest.mark.gpu(_REQUIRE_GPU(fn))


def _meta(shape: tuple[int, ...], dtype: torch.dtype = _BF16, **kw: Any) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device="meta", **kw)


def _cuda_randn(*shape: int, dtype: torch.dtype = _BF16, scale: float = 1.0) -> torch.Tensor:
    t = torch.randn(shape, device="cuda", dtype=dtype)
    return t if scale == 1.0 else t * scale


def _assert_router_matches(
    ids: torch.Tensor,
    wts: torch.Tensor,
    ref_ids: torch.Tensor,
    ref_wts: torch.Tensor,
    *,
    tol: float = 2e-4,
) -> None:
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(wts, ref_wts, atol=tol, rtol=tol)


def _assert_prepared_bit_exact(
    actual_data: torch.Tensor, actual_scale: torch.Tensor | None, expected: PreparedActivation
) -> None:
    assert torch.equal(actual_data, expected.data)
    assert actual_scale is not None
    assert expected.scale is not None
    torch.testing.assert_close(actual_scale, expected.scale, atol=0.0, rtol=0.0)


def _check_router(
    x: torch.Tensor, w: torch.Tensor, *, tol: float = 2e-4, **kw: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    ids, wts = moe_router(x, w, **kw)
    _assert_router_matches(ids, wts, *moe_router_reference(x, w, **kw), tol=tol)
    return ids, wts


def _check_router_prepared(
    x: torch.Tensor, w: torch.Tensor, target_weight: torch.Tensor, *, tol: float = 2e-4, **kw: Any
) -> tuple[torch.Tensor, torch.Tensor, PreparedActivation]:
    ids, wts, prep = moe_router(x, w, prepare_for=target_weight, **kw)
    _assert_router_matches(ids, wts, *moe_router_reference(x, w, **kw), tol=tol)
    _assert_prepared_bit_exact(prep.data, prep.scale, prepare_input(x, target_weight))
    return ids, wts, prep


def _run_and_capture_launches[T](fn: Callable[[], T]) -> tuple[T, list[str]]:
    fn()
    torch.cuda.synchronize()
    with capture_triton_launches() as launched:
        out = fn()
        torch.cuda.synchronize()
    return out, launched


def _capture_graph[T](fn: Callable[[], T]) -> tuple[torch.cuda.CUDAGraph, T]:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    torch.cuda.synchronize()
    return graph, out


def _make_inputs(
    m: int,
    experts: int,
    hidden: int,
    *,
    seed: int,
    in_dtype: torch.dtype = _BF16,
    w_dtype: torch.dtype = _BF16,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(m, hidden, generator=g, dtype=_FP32).to(device="cuda", dtype=in_dtype)
    w = (torch.randn(experts, hidden, generator=g, dtype=_FP32) * (hidden**-0.5)).to(
        device="cuda", dtype=w_dtype
    )
    return x, w


def _scaled_tensor(
    shape: tuple[int, ...],
    scale: float,
    g: torch.Generator,
    dtype: torch.dtype = _BF16,
    offset: float = 0.0,
) -> torch.Tensor:
    return (torch.randn(shape, generator=g) * scale + offset).to(device="cuda", dtype=dtype)


def _make_qwen4_m1(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x, w = _make_inputs(1, 256, 2048, seed=seed)
    return x, w, _cuda_randn(1, 2048, scale=2048**-0.5)


def _replay_router_graph(
    x_buf: torch.Tensor,
    capture_fn: Callable[[], tuple[Any, ...]],
    verify_fn: Callable[[torch.Tensor, tuple[Any, ...]], None],
    *,
    steps: int,
    seed_base: int,
    seed_step: int = 1,
    workspace: GraphWorkspace | None = None,
) -> list[str]:
    _ = capture_fn()
    torch.cuda.synchronize()
    launched: list[str] = []
    if workspace is None:
        graph, captured = _capture_graph(capture_fn)
    else:
        graph = torch.cuda.CUDAGraph()
        with workspace, torch.cuda.graph(graph), capture_triton_launches() as launched:
            captured = capture_fn()
        torch.cuda.synchronize()

    m, hidden = x_buf.shape
    for step in range(steps):
        x_step, _ = _make_inputs(
            m,
            1,
            hidden,
            seed=seed_base + step * seed_step,
            in_dtype=x_buf.dtype,
            w_dtype=x_buf.dtype,
        )
        x_buf.copy_(x_step)
        graph.replay()
        torch.cuda.synchronize()
        verify_fn(x_step, captured)
    return launched


# ---------------------------------------------------------------------------
# Portable CPU / meta / FakeTensor reference and contract tests
# ---------------------------------------------------------------------------


def test_reference_scoring_ties_and_edge_shapes() -> None:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(6, 32, generator=g, dtype=_BF16)
    w = torch.randn(16, 32, generator=g, dtype=_FP32)
    bias = torch.randn(16, generator=g, dtype=_FP32)
    corr = torch.randn(16, generator=g, dtype=_FP32) * 0.25

    ids_sm, w_sm = moe_router_reference(
        x, w, top_k=4, bias=bias, scoring="softmax", renormalize=True, scaling_factor=2.5
    )
    assert (ids_sm.shape, ids_sm.dtype, w_sm.shape, w_sm.dtype) == (
        (6, 4),
        torch.int32,
        (6, 4),
        _FP32,
    )
    torch.testing.assert_close(w_sm.sum(dim=-1), torch.full((6,), 2.5))

    _, w_no_renorm = moe_router_reference(
        x, w, top_k=4, bias=bias, scoring="softmax", renormalize=False
    )
    assert bool((w_no_renorm.sum(dim=-1) < 1.0).all())

    scores = torch.sigmoid(x.float() @ w.float().T + bias)
    _, exp_ids = torch.topk(scores + corr, 4, dim=-1, sorted=True)
    exp_w = torch.gather(scores, -1, exp_ids)
    exp_w = exp_w / exp_w.sum(dim=-1, keepdim=True) * 1.75
    ids_sig, w_sig = moe_router_reference(
        x,
        w,
        top_k=4,
        bias=bias,
        scoring="sigmoid",
        renormalize=True,
        correction_bias=corr,
        scaling_factor=1.75,
    )
    assert torch.equal(ids_sig, exp_ids.to(torch.int32))
    torch.testing.assert_close(w_sig, exp_w)

    ids_hi, w_hi = moe_router_topk_reference(
        torch.tensor([[20.0, 35.0, 25.0, 30.0]], dtype=_FP32),
        top_k=2,
        scoring="sigmoid",
        renormalize=False,
    )
    assert ids_hi.tolist() == [[1, 3]]
    torch.testing.assert_close(w_hi, torch.ones((1, 2), dtype=_FP32))

    ids_neg, w_neg = moe_router_topk_reference(
        torch.full((2, 8), -1000.0, dtype=_FP32), top_k=3, scoring="sigmoid", renormalize=True
    )
    assert ids_neg.tolist() == [[0, 1, 2], [0, 1, 2]]
    assert bool(torch.isfinite(w_neg).all())

    ids_z, w_z = moe_router_topk_reference(
        torch.zeros(3, 12, dtype=_FP32), top_k=4, scoring="softmax", renormalize=True
    )
    assert ids_z.tolist() == [[0, 1, 2, 3]] * 3
    torch.testing.assert_close(w_z, torch.full((3, 4), 0.25))

    w16 = torch.randn(8, 16, dtype=_FP32)
    ids_empty, w_empty = moe_router_reference(torch.empty(2, 0, 16), w16, top_k=2)
    assert (ids_empty.shape, w_empty.shape) == ((2, 0, 2), (2, 0, 2))
    ids_1d, w_1d = moe_router_reference(torch.randn(16), w16, top_k=3)
    assert (ids_1d.shape, w_1d.shape) == ((3,), (3,))


def test_reference_shared_experts() -> None:
    g = torch.Generator().manual_seed(7)
    x = torch.randn(5, 32, generator=g, dtype=_BF16)
    w = torch.randn(16, 32, generator=g, dtype=_FP32) * 0.2
    sw1 = torch.randn(1, 32, generator=g, dtype=_BF16) * 0.2
    sw3 = torch.randn(3, 32, generator=g, dtype=_FP32) * 0.2
    exp_g1 = torch.sigmoid(x.float() @ sw1.float().T)
    exp_g3 = torch.sigmoid(x.float() @ sw3.float().T)

    shared_cases: tuple[tuple[dict[str, Any], list[list[int]], torch.Tensor, float | None], ...] = (
        ({"scaling_factor": 2.5, "num_shared_experts": 2}, [[16, 17]] * 5, torch.ones((5, 2)), 2.5),
        ({"shared_gate_weight": sw1}, [[16]] * 5, exp_g1, None),
        (
            {"num_shared_experts": 4, "shared_gate_weight": sw1},
            [[16, 17, 18, 19]] * 5,
            exp_g1.expand(5, 4),
            None,
        ),
        ({"shared_gate_weight": sw3}, [[16, 17, 18]] * 5, exp_g3, None),
    )
    for kw, exp_ids_tail, exp_wts_tail, routed_sum in shared_cases:
        ids, wts = moe_router_reference(x, w, top_k=4, **kw)
        exp_k = 4 + exp_wts_tail.shape[1]
        assert (ids.shape, wts.shape, ids[:, 4:].tolist()) == ((5, exp_k), (5, exp_k), exp_ids_tail)
        torch.testing.assert_close(wts[:, 4:], exp_wts_tail)
        if routed_sum is not None:
            torch.testing.assert_close(wts[:, :4].sum(dim=-1), torch.full((5,), routed_sum))

    ids_e, wts_e = moe_router_reference(
        torch.empty(2, 0, 32, dtype=_BF16), w, top_k=4, shared_gate_weight=sw1
    )
    assert (ids_e.shape, wts_e.shape) == ((2, 0, 5), (2, 0, 5))
    ids_1d, wts_1d = moe_router_reference(x[0], w, top_k=4, num_shared_experts=2)
    assert (ids_1d.shape, wts_1d.shape, ids_1d[4:].tolist()) == ((6,), (6,), [16, 17])


def test_meta_and_faketensor_contracts() -> None:
    x_m, w_m, b_m, c_m, sw_m = (
        _meta((2, 5, 64)),
        _meta((32, 64), _FP32),
        _meta((32,), _FP32),
        _meta((32,)),
        _meta((1, 64)),
    )
    op = torch.ops.piper_kernels.moe_router.default

    ids_m, wts_m = moe_router(
        x_m,
        w_m,
        top_k=4,
        bias=b_m,
        scoring="sigmoid",
        renormalize=True,
        correction_bias=c_m,
        scaling_factor=2.0,
    )
    assert (ids_m.device.type, ids_m.dtype, ids_m.shape) == ("meta", torch.int32, (2, 5, 4))
    assert (wts_m.device.type, wts_m.dtype, wts_m.shape) == ("meta", _FP32, (2, 5, 4))
    ids_ms, wts_ms = moe_router(x_m, w_m, top_k=4, num_shared_experts=3, shared_gate_weight=sw_m)
    assert (ids_ms.shape, wts_ms.shape) == ((2, 5, 7), (2, 5, 7))

    for args_op, exp_k, exp_q, exp_sc in (
        ((x_m, w_m, 4, b_m, "sigmoid", True, c_m, 2.0), 4, (0,), (0,)),
        ((x_m, w_m, 4, None, "softmax", True, None, 1.0, None, sw_m), 5, (0,), (0,)),
        (
            (x_m, w_m, 4, None, "softmax", True, None, 1.0, None, sw_m, 64, None),
            5,
            (2, 5, 64),
            (2, 5),
        ),
    ):
        ids_op, wts_op, q_op, sc_op = op(*args_op)
        assert (ids_op.shape, ids_op.dtype, wts_op.shape, wts_op.dtype) == (
            (2, 5, exp_k),
            torch.int32,
            (2, 5, exp_k),
            _FP32,
        )
        assert (q_op.shape, sc_op.shape) == (exp_q, exp_sc)
        if exp_q != (0,):
            assert (q_op.dtype, sc_op.dtype) == (torch.int8, _FP32)

    ids_md, wts_md, prep_md = moe_router(x_m, w_m, top_k=4, prepare_for=_meta((4, 16, 64)))
    assert isinstance(prep_md, PreparedActivation)
    assert (ids_md.shape, wts_md.shape, prep_md.format, prep_md.data.shape) == (
        (2, 5, 4),
        (2, 5, 4),
        "unquantized",
        (2, 5, 64),
    )

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_m = shape_env.create_unbacked_symint()
        torch._check(sym_m >= 1)
        x_f = torch.empty((sym_m, 64), dtype=_BF16, device="cuda")
        w_f = torch.empty((16, 64), dtype=_FP32, device="cuda")
        sw_f = torch.empty((1, 64), dtype=_BF16, device="cuda")
        ids_f, wts_f = moe_router(x_f, w_f, top_k=4, scoring="softmax")
        assert (ids_f.device.type, ids_f.dtype, ids_f.shape) == ("cuda", torch.int32, (sym_m, 4))
        assert (wts_f.dtype, wts_f.shape) == (_FP32, (sym_m, 4))
        ids_fs, wts_fs = moe_router(
            x_f, w_f, top_k=4, num_shared_experts=2, shared_gate_weight=sw_f
        )
        assert (ids_fs.shape, wts_fs.shape) == ((sym_m, 6), (sym_m, 6))
        ids_fp, wts_fp, q_fp, sc_fp = op(
            x_f, w_f, 4, None, "softmax", True, None, 1.0, None, sw_f, 64, None
        )
        assert (ids_fp.shape, wts_fp.shape) == ((sym_m, 5), (sym_m, 5))
        assert (q_fp.shape, q_fp.dtype, sc_fp.shape, sc_fp.dtype) == (
            (sym_m, 64),
            torch.int8,
            (sym_m,),
            _FP32,
        )


def test_validation_contracts_and_prepare_for_reference() -> None:
    x_cpu, w_cpu = torch.randn(4, 16, dtype=_BF16), torch.randn(8, 16, dtype=_BF16)
    op = torch.ops.piper_kernels.moe_router.default
    for fn in (lambda: moe_router(x_cpu, w_cpu, top_k=2), lambda: op(x_cpu, w_cpu, 2)):
        with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
            fn()
    with FakeTensorMode(), pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        moe_router(torch.empty((4, 16), dtype=_BF16), torch.empty((8, 16), dtype=_BF16), top_k=2)

    x_grad = _meta((4, 16), _FP32, requires_grad=True)
    w_grad = _meta((8, 16), _FP32)
    sw_grad = _meta((1, 16), _FP32, requires_grad=True)
    with pytest.raises(RuntimeError, match="autograd"):
        moe_router(x_grad, w_grad, top_k=2)
    with pytest.raises(RuntimeError, match="autograd"):
        moe_router(_meta((4, 16), _FP32), w_grad, top_k=2, shared_gate_weight=sw_grad)
    with torch.inference_mode():
        ids_ok, wts_ok = moe_router(x_grad, w_grad, top_k=2, shared_gate_weight=sw_grad)
        assert (ids_ok.shape, wts_ok.shape) == ((4, 3), (4, 3))

    x_m, w_m, x64, w64 = _meta((4, 16)), _meta((8, 16)), _meta((4, 64)), _meta((8, 64))
    for match, bad_x, bad_w in (
        ("input must have shape", _meta(()), w_m),
        ("input must be float16", _meta((4, 16), torch.float64), w_m),
        ("weight must be 2-D", x_m, _meta((1, 8, 16))),
        ("weight hidden_size", x_m, _meta((8, 32))),
        ("weight dtype", x_m, _meta((8, 16), _FP16)),
        ("weight dtype", _meta((4, 16), _FP32), w_m),
    ):
        with pytest.raises(ValueError, match=match):
            moe_router(bad_x, bad_w, top_k=2)

    router_kw_errors: list[tuple[type[BaseException], str, dict[str, Any]]] = [
        (ValueError, "top_k must be in", {"top_k": 0}),
        (ValueError, "top_k must be in", {"top_k": 9}),
        (TypeError, "top_k must be an integer", {"top_k": True}),
        (ValueError, "scoring must be one of", {"scoring": "relu"}),
        (TypeError, "scoring must be a str", {"scoring": 123}),
        (TypeError, "renormalize must be a bool", {"renormalize": 1}),
        (ValueError, "scaling_factor must be a finite float", {"scaling_factor": float("nan")}),
        (ValueError, "scaling_factor must be a finite float", {"scaling_factor": float("inf")}),
        (ValueError, "bias length", {"bias": _meta((7,))}),
        (ValueError, "correction_bias dtype", {"correction_bias": _meta((8,), _FP16)}),
        (TypeError, "num_shared_experts must be an integer", {"num_shared_experts": True}),
        (ValueError, "num_shared_experts must be >= 0", {"num_shared_experts": -1}),
        (ValueError, "shared_gate_weight must be 2-D", {"shared_gate_weight": _meta((16,))}),
        (ValueError, "shared_gate_weight hidden_size", {"shared_gate_weight": _meta((1, 32))}),
        (ValueError, "shared_gate_weight dtype", {"shared_gate_weight": _meta((1, 16), _FP16)}),
        (
            ValueError,
            "num_shared_experts must be >= 1",
            {"num_shared_experts": 0, "shared_gate_weight": _meta((1, 16))},
        ),
        (
            ValueError,
            "must match shared_gate_weight rows",
            {"num_shared_experts": 3, "shared_gate_weight": _meta((2, 16))},
        ),
    ]
    for exc_type, match, kw in router_kw_errors:
        with pytest.raises(exc_type, match=match):
            moe_router(x_m, w_m, **{"top_k": 2, **kw})

    class _BadWeight(QuantizedWeight):
        def __new__(cls) -> _BadWeight:
            return torch.Tensor._make_wrapper_subclass(
                cls, (16, 64), device="meta", dtype=_BF16, requires_grad=False
            )

    q_grad_scale = ConvRotInt8Tensor(
        torch.empty((16, 64), dtype=torch.int8, device="meta"),
        torch.empty((16, 1), dtype=_FP32, device="meta", requires_grad=True),
        group_size=64,
        dtype=_BF16,
    )
    t_grad_scale = ConvRotTrellisTensor(
        torch.empty((16, 16), dtype=torch.uint8, device="meta"),
        torch.empty((16, 1), dtype=torch.uint8, device="meta"),
        torch.empty((16, 1), dtype=_FP32, device="meta", requires_grad=True),
        block_size=64,
        group_size=64,
        dtype=_BF16,
    )
    prep_errors: list[tuple[type[BaseException], str, torch.Tensor, Any]] = [
        (TypeError, r"prepare_for must be a torch\.Tensor", x64, "bad"),
        (
            TypeError,
            "prepare_for does not support quantized weight type _BadWeight",
            x64,
            _BadWeight(),
        ),
        (ValueError, r"2-D .* or 3-D", x64, _meta((64,))),
        (ValueError, "3-D prepare_for weight requires input", _meta((64,)), _meta((4, 32, 64))),
        (ValueError, "prepare_for weight must be on", x64, torch.empty((4, 32, 64), dtype=_BF16)),
        (ValueError, "prepare_for weight dtype", x64, _meta((4, 32, 64), _FP16)),
        (ValueError, "prepare_for weight hidden_size", x64, _meta((4, 32, 32))),
        (ValueError, "contiguous per expert slot", x64, _meta((4, 64, 32)).transpose(1, 2)),
        (RuntimeError, "autograd", x64, _meta((16, 64), requires_grad=True)),
        (RuntimeError, "autograd", x64, q_grad_scale),
        (RuntimeError, "autograd", x64, t_grad_scale),
    ]
    for exc_type, match, inp, bad_pf in prep_errors:
        with pytest.raises(exc_type, match=match):
            moe_router(inp, w64, top_k=2, prepare_for=bad_pf)

    for match, inp, wt, gs, sc in (
        ("convrot_input_scale requires convrot_group_size", x64, w64, 0, _meta((), _FP32)),
        ("divisible by convrot_group_size", _meta((4, 48)), _meta((8, 48)), 64, None),
    ):
        with pytest.raises(ValueError, match=match):
            op(inp, wt, 2, None, "softmax", True, None, 1.0, None, None, gs, sc)

    g = torch.Generator().manual_seed(17)
    x_c = torch.randn(3, 64, generator=g, dtype=_BF16)
    w_c = torch.randn(8, 64, generator=g, dtype=_BF16) * 0.1
    q3_c = ConvRotInt8Tensor.from_hp(
        torch.randn(4, 32, 64, generator=g, dtype=_BF16) * 0.1, group_size=64
    )
    ids_r, wts_r, prep_r = moe_router_reference(x_c, w_c, top_k=2, prepare_for=q3_c)
    assert (ids_r.shape, wts_r.shape, prep_r.format) == ((3, 2), (3, 2), "convrot_int8")
    assert (prep_r.data.shape, prep_r.data.dtype) == ((3, 64), torch.int8)
    assert prep_r.scale is not None
    assert prep_r.scale.shape == (3,)

    ids_e, wts_e, prep_e = moe_router_reference(
        torch.empty(0, 64, dtype=_BF16), w_c, top_k=2, prepare_for=q3_c
    )
    assert (ids_e.shape, wts_e.shape, prep_e.data.shape) == ((0, 2), (0, 2), (0, 64))
    assert prep_e.scale is not None
    assert prep_e.scale.shape == (0,)

    x_mut = x_c.clone()
    dense_3d = torch.randn(4, 32, 64, generator=g, dtype=_BF16) * 0.1
    _, _, prep_d = moe_router_reference(x_mut, w_c, top_k=2, prepare_for=dense_3d)
    assert (prep_d.format, prep_d.scale, prep_d.data.is_contiguous()) == ("unquantized", None, True)
    assert prep_d.data.data_ptr() != x_mut.data_ptr()
    x_mut.zero_()
    assert torch.equal(prep_d.data, x_c)


def test_select_moe_router_plan_fused_simt_policy() -> None:
    """Verify pure-CPU single-launch fused SIMT planning across NVIDIA and AMD targets."""
    q1 = MoERouterInputs(
        rows=1, num_experts=256, hidden_size=2048, top_k=8, num_shared_experts=1, num_shared_gates=1
    )
    q4 = MoERouterInputs(
        rows=4, num_experts=256, hidden_size=2048, top_k=8, num_shared_experts=1, num_shared_gates=1
    )
    q8 = MoERouterInputs(
        rows=8, num_experts=256, hidden_size=2048, top_k=8, num_shared_experts=1, num_shared_gates=1
    )
    e1024 = MoERouterInputs(rows=1, num_experts=1024, hidden_size=2048, top_k=32)
    big_m1 = MoERouterInputs(rows=1, num_experts=2048, hidden_size=2048, top_k=64)
    big_m4 = MoERouterInputs(rows=4, num_experts=2048, hidden_size=256, top_k=64)

    for backend, archs, fused_inputs, non_fused in (
        ("cuda", ("sm80", "sm86", "sm89", "sm120", "sm121"), (q1, e1024), ((q4, "tc"),)),
        (
            "hip",
            ("gfx1200", "gfx1201"),
            (q1, q4, e1024),
            ((q8, "tc"), (big_m4, "tc")),
        ),
    ):
        for arch in archs:
            tgt = AcceleratorTarget(backend, arch)
            for inp in fused_inputs:
                p = select_moe_router_plan(tgt, inp)
                assert p.splitk is not None
                assert (p.splitk.mode, p.splitk.block_m, p.splitk.num_warps, p.fuse_topk) == (
                    "simt",
                    1,
                    4,
                    True,
                )
            for inp, exp_mode in non_fused:
                p = select_moe_router_plan(tgt, inp)
                assert p.splitk is not None
                assert p.fuse_topk is False
                if exp_mode is not None:
                    assert p.splitk.mode == exp_mode
            p_big = select_moe_router_plan(tgt, big_m1)
            assert p_big.splitk is not None
            assert p_big.topk is not None
            exp_topk_warps = 4 if backend == "hip" else 8
            assert (p_big.fuse_topk, p_big.splitk.num_warps, p_big.topk.num_warps) == (
                False,
                4,
                exp_topk_warps,
            )


# ---------------------------------------------------------------------------
# GPU parity, layout, autocast, opcheck, torch.compile, and CUDA Graph tests
# ---------------------------------------------------------------------------


@_gpu_test
@pytest.mark.parametrize(
    ("m", "num_experts", "hidden_size", "top_k"),
    [
        pytest.param(0, 16, 64, 4, id="empty-m0"),
        pytest.param(1, 256, 2048, 8, id="decode-m1-qwen4"),
        pytest.param(2, 160, 512, 6, id="mtp-m2-nonpow2-e160"),
        pytest.param(4, 256, 2048, 8, id="mtp-m4-qwen4"),
        pytest.param(4, 384, 1024, 8, id="mtp-m4-nonpow2-e384"),
        pytest.param(7, 17, 13, 3, id="gemv-m7-odd-dims"),
        pytest.param(8, 512, 2048, 8, id="gemv-m8-e512"),
        pytest.param(9, 64, 127, 4, id="blas-m9-odd-h"),
        pytest.param(33, 256, 2048, 8, id="blas-m33-qwen4"),
        pytest.param(260, 128, 256, 1, id="blas-m260-topk1"),
        pytest.param(4, 8, 64, 8, id="gemv-topk-eq-e"),
        pytest.param(16, 1024, 128, 16, id="blas-e1024-k16"),
        pytest.param(4, 2048, 64, 32, id="gemv-e2048-k32"),
        pytest.param(4, 2500, 64, 8, id="large-e2500-overflow"),
        pytest.param(4, 128, 64, 70, id="large-k70-overflow"),
    ],
)
def test_gpu_parity_shapes(m: int, num_experts: int, hidden_size: int, top_k: int) -> None:
    x, w = _make_inputs(m, num_experts, hidden_size, seed=100 + m + num_experts)
    ids, weights = moe_router(x, w, top_k=top_k, scoring="softmax", renormalize=True)
    ref_ids, ref_weights = moe_router_reference(
        x, w, top_k=top_k, scoring="softmax", renormalize=True
    )
    assert (ids.dtype, weights.dtype, ids.shape, weights.shape) == (
        torch.int32,
        _FP32,
        (m, top_k),
        (m, top_k),
    )
    if m > 0:
        _assert_router_matches(ids, weights, ref_ids, ref_weights, tol=1e-4)


@_gpu_test
@pytest.mark.parametrize(
    ("m", "input_dtype", "weight_dtype", "scoring", "renormalize", "use_bias", "use_corr"),
    [
        pytest.param(1, _BF16, _BF16, "softmax", True, False, False, id="m1-bf16-sm-renorm"),
        pytest.param(1, _FP16, _FP16, "sigmoid", False, True, True, id="m1-fp16-sig-bias-corr"),
        pytest.param(1, _FP32, _FP32, "softmax", False, True, False, id="m1-fp32-sm-bias"),
        pytest.param(1, _BF16, _FP32, "sigmoid", True, False, True, id="m1-bf16fp32-sig-corr"),
        pytest.param(1, _FP16, _FP32, "softmax", True, True, True, id="m1-fp16fp32-sm-all"),
        pytest.param(4, _BF16, _BF16, "sigmoid", True, True, True, id="m4-bf16-sig-all"),
        pytest.param(4, _FP16, _FP16, "softmax", True, False, True, id="m4-fp16-sm-corr"),
        pytest.param(4, _FP32, _FP32, "sigmoid", False, False, False, id="m4-fp32-sig-plain"),
        pytest.param(4, _BF16, _FP32, "softmax", False, True, False, id="m4-bf16fp32-sm-bias"),
        pytest.param(4, _FP16, _FP32, "sigmoid", True, False, False, id="m4-fp16fp32-sig-renorm"),
        pytest.param(72, _BF16, _BF16, "softmax", False, True, True, id="m72-bf16-sm-bias-corr"),
        pytest.param(72, _FP16, _FP16, "sigmoid", True, False, False, id="m72-fp16-sig-renorm"),
        pytest.param(72, _FP32, _FP32, "softmax", True, False, True, id="m72-fp32-sm-corr"),
        pytest.param(
            72, _BF16, _FP32, "sigmoid", False, True, True, id="m72-bf16fp32-sig-bias-corr"
        ),
    ],
)
def test_gpu_parity_modes_and_dtypes(
    m: int,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    scoring: MoERouterScoring,
    renormalize: bool,
    use_bias: bool,
    use_corr: bool,
) -> None:
    x, w = _make_inputs(m, 64, 256, seed=42 + m, in_dtype=input_dtype, w_dtype=weight_dtype)
    g = torch.Generator(device="cpu").manual_seed(77)
    bias = _scaled_tensor((64,), 0.2, g, weight_dtype) if use_bias else None
    corr = _scaled_tensor((64,), 0.1, g, _FP32) if use_corr else None
    scale = 2.5 if scoring == "sigmoid" else 1.0
    _check_router(
        x,
        w,
        top_k=6,
        bias=bias,
        scoring=scoring,
        renormalize=renormalize,
        correction_bias=corr,
        scaling_factor=scale,
    )


@_gpu_test
def test_gpu_ranks_strided_views_ties_and_autocast() -> None:
    w = _cuda_randn(32, 128, dtype=_FP32, scale=0.1)
    ids_1d, _ = _check_router(_cuda_randn(128), w, top_k=4, tol=1e-4)
    assert ids_1d.shape == (4,)

    ids_3d, wts_3d = moe_router(_cuda_randn(2, 3, 128), w, top_k=4, scaling_factor=0.0)
    assert ids_3d.shape == (2, 3, 4)
    assert bool((wts_3d == 0.0).all())

    for m in (4, 24, 72):
        x_v = _cuda_randn(m * 2, 160)[::2, 10:138]
        w_v = _cuda_randn(64, 160, scale=0.1)[1::2, 10:138]
        assert not x_v.is_contiguous()
        assert not w_v.is_contiguous()
        _check_router(
            x_v,
            w_v,
            top_k=4,
            scoring="sigmoid",
            bias=_cuda_randn(64, dtype=_FP32, scale=0.1)[1::2],
            correction_bias=_cuda_randn(64, dtype=_FP32, scale=0.1)[::2],
            shared_gate_weight=_cuda_randn(4, 160, dtype=_FP32, scale=0.1)[::2, 10:138],
        )

    ids_z, wts_z = moe_router(
        torch.zeros(3, 64, device="cuda", dtype=_BF16),
        torch.zeros(16, 64, device="cuda", dtype=_BF16),
        top_k=5,
    )
    assert ids_z.tolist() == [[0, 1, 2, 3, 4]] * 3
    torch.testing.assert_close(wts_z, torch.full((3, 5), 0.2, device="cuda"))

    for m_ac in (20, 40):
        x_ac, w_ac = _cuda_randn(m_ac, 128), _cuda_randn(32, 128, dtype=_FP32, scale=0.1)
        with torch.amp.autocast("cuda", dtype=_BF16):
            ids_ac, wts_ac = moe_router(x_ac, w_ac, top_k=4)
        _assert_router_matches(ids_ac, wts_ac, *moe_router_reference(x_ac, w_ac, top_k=4), tol=1e-5)


@_gpu_test
def test_gpu_opcheck() -> None:
    op = torch.ops.piper_kernels.moe_router.default
    static_sc = torch.tensor(0.05, device="cuda", dtype=_FP32)
    for m in (1, 4, 40):
        x, w = _make_inputs(m, 32, 64, seed=9 + m, w_dtype=_FP32)
        bias, corr = (
            _cuda_randn(32, dtype=_FP32, scale=0.1),
            _cuda_randn(32, dtype=_FP32, scale=0.1),
        )
        sw, w_bf16 = _cuda_randn(1, 64, scale=0.1), w.to(_BF16)
        for sample_args in (
            (x, w, 4, None, "softmax", True, None, 1.0),
            (x, w, 4, bias, "sigmoid", True, corr, 2.0),
            (x, w, 4, None, "softmax", True, None, 1.0, 2, None),
            (x, w, 4, bias, "sigmoid", True, corr, 2.0, 2, sw),
            (x, w_bf16, 4, None, "softmax", True, None, 1.0, 1, sw, 64, None),
            (x, w_bf16, 4, bias, "sigmoid", True, corr, 2.0, 1, sw, 16, static_sc),
        ):
            torch.library.opcheck(op, sample_args)


@_gpu_test
@pytest.mark.parametrize(
    ("m", "weight_dtype", "shared_dtype"),
    [
        pytest.param(0, _BF16, _BF16, id="m0-bf16-bf16"),
        pytest.param(1, _BF16, _BF16, id="m1-bf16-bf16"),
        pytest.param(1, _FP32, _BF16, id="m1-fp32-bf16"),
        pytest.param(4, _BF16, _BF16, id="m4-bf16-bf16-overflow"),
        pytest.param(4, _BF16, _FP32, id="m4-bf16-fp32"),
        pytest.param(12, _FP32, _BF16, id="m12-fp32-bf16"),
        pytest.param(24, _BF16, _FP32, id="m24-bf16-fp32"),
        pytest.param(72, _BF16, _BF16, id="m72-bf16-bf16"),
        pytest.param(72, _FP32, _FP32, id="m72-fp32-fp32-blas"),
    ],
)
def test_gpu_parity_shared_experts(
    m: int, weight_dtype: torch.dtype, shared_dtype: torch.dtype
) -> None:
    x, w = _make_inputs(m, 256, 256, seed=201 + m, w_dtype=weight_dtype)
    g, scale = torch.Generator(device="cpu").manual_seed(301 + m), 256**-0.5
    sw1 = _scaled_tensor((1, 256), scale, g, shared_dtype)
    sw3 = _scaled_tensor((6, 272), scale, g, shared_dtype)[::2, 8:264]
    cases: list[dict[str, Any]] = [
        {"num_shared_experts": 1, "scaling_factor": 2.5},
        {"num_shared_experts": 2, "scoring": "sigmoid", "scaling_factor": 1.5},
        {"shared_gate_weight": sw1},
        {"num_shared_experts": 4, "shared_gate_weight": sw1},
        {"shared_gate_weight": sw3},
    ]
    if m == 4 and weight_dtype is _BF16 and shared_dtype is _BF16:
        cases.append({"num_shared_experts": 70, "shared_gate_weight": sw1})
    if m == 72 and weight_dtype is _FP32 and shared_dtype is _FP32:
        cases.append({"shared_gate_weight": _scaled_tensor((10, 256), scale, g, shared_dtype)})

    for kwargs in cases:
        with torch.amp.autocast("cuda", dtype=_BF16, enabled=(m == 72)):
            ids, wts = moe_router(x, w, top_k=8, **kwargs)
        ref_ids, ref_wts = moe_router_reference(x, w, top_k=8, **kwargs)
        assert (ids.shape, wts.shape) == (ref_ids.shape, ref_wts.shape)
        if m > 0:
            _assert_router_matches(ids, wts, ref_ids, ref_wts)


@_gpu_test
def test_gpu_torch_compile_fullgraph_dynamic() -> None:
    captured_ops: list[object] = []

    def inspect_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
        captured_ops.extend(node.target for node in gm.graph.nodes if node.op == "call_function")
        return gm.forward

    def fn(
        x: torch.Tensor, w: torch.Tensor, corr: torch.Tensor, sw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return moe_router(
            x,
            w,
            top_k=4,
            scoring="sigmoid",
            renormalize=True,
            correction_bias=corr,
            scaling_factor=1.5,
            shared_gate_weight=sw,
        )

    w = _cuda_randn(64, 128, dtype=_FP32, scale=0.1)
    corr = _cuda_randn(64, dtype=_FP32, scale=0.05)
    sw = _cuda_randn(1, 128, scale=0.1)
    ref_kw: dict[str, Any] = {
        "top_k": 4,
        "scoring": "sigmoid",
        "renormalize": True,
        "correction_bias": corr,
        "scaling_factor": 1.5,
        "shared_gate_weight": sw,
    }

    compiled_inspect = torch.compile(fn, fullgraph=True, dynamic=True, backend=inspect_backend)
    x_init = _cuda_randn(4, 128)
    _assert_router_matches(
        *compiled_inspect(x_init, w, corr, sw), *moe_router_reference(x_init, w, **ref_kw), tol=1e-4
    )
    assert torch.ops.piper_kernels.moe_router.default in captured_ops

    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
    for m in (1, 4, 16, 48):
        x = _cuda_randn(m, 128)
        _assert_router_matches(
            *compiled(x, w, corr, sw), *moe_router_reference(x, w, **ref_kw), tol=1e-4
        )


@_gpu_test
@pytest.mark.parametrize("m", [1, 4, 72], ids=["graph-m1", "graph-m4", "graph-m72"])
def test_gpu_cuda_graph_capture_and_replay(m: int) -> None:
    x_buf, w = _make_inputs(m, 64, 256, seed=31 + m)
    kw: dict[str, Any] = {
        "top_k": 4,
        "scoring": "softmax",
        "renormalize": True,
        "shared_gate_weight": _cuda_randn(1, 256, scale=0.1),
    }
    _replay_router_graph(
        x_buf,
        lambda: moe_router(x_buf, w, **kw),
        lambda x_s, out: _assert_router_matches(
            out[0], out[1], *moe_router_reference(x_s, w, **kw)
        ),
        steps=1,
        seed_base=99 + m,
    )


@_gpu_test
def test_gpu_composes_and_folded_shared_expert_matches_unfolded_ffn() -> None:
    """Router composes with moe_ffn, matches separate routed+shared ffn, and 2-wave offloads."""
    torch.manual_seed(515)
    x = _cuda_randn(4, 64)
    routed_gu, routed_dn = _cuda_randn(8, 64, 64, scale=0.05), _cuda_randn(8, 64, 32, scale=0.05)

    direct_out = moe_ffn(
        x, routed_gu, routed_dn, *moe_router(x, _cuda_randn(8, 64, scale=0.1), top_k=2)
    )
    assert (direct_out.shape, direct_out.dtype) == ((4, 64), _BF16)
    assert bool(torch.isfinite(direct_out).all())

    w_router, w_sg = _cuda_randn(8, 64, dtype=_FP32, scale=0.15), _cuda_randn(1, 64, scale=0.15)
    shared_gu, shared_dn = _cuda_randn(64, 64, scale=0.05), _cuda_randn(64, 32, scale=0.05)

    routed_out = moe_ffn(x, routed_gu, routed_dn, *moe_router(x, w_router, top_k=2))
    gate_val = torch.sigmoid(torch.nn.functional.linear(x.float(), w_sg.float()))
    expected = (routed_out.float() + ffn(x, shared_gu, shared_dn).float() * gate_val).to(_BF16)

    folded_ids, folded_wts = moe_router(x, w_router, top_k=2, shared_gate_weight=w_sg)
    cat_gu = torch.cat((routed_gu, shared_gu.unsqueeze(0)), dim=0)
    cat_dn = torch.cat((routed_dn, shared_dn.unsqueeze(0)), dim=0)
    torch.testing.assert_close(
        moe_ffn(x, cat_gu, cat_dn, folded_ids, folded_wts), expected, atol=2e-2, rtol=2e-2
    )

    wave_out = torch.full_like(x, 7.0)
    w1_map = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1, 4], device="cuda", dtype=torch.int32)
    w2_map = torch.tensor([-1, -1, -1, -1, 0, 1, 2, 3, -1], device="cuda", dtype=torch.int32)
    w1_gu = torch.cat((routed_gu[:4], shared_gu.unsqueeze(0)), dim=0)
    w1_dn = torch.cat((routed_dn[:4], shared_dn.unsqueeze(0)), dim=0)
    moe_ffn(
        x,
        w1_gu,
        w1_dn,
        folded_ids,
        folded_wts,
        out=wave_out,
        expert_to_slot=w1_map,
        accumulate=False,
    )
    moe_ffn(
        x,
        routed_gu[4:],
        routed_dn[4:],
        folded_ids,
        folded_wts,
        out=wave_out,
        expert_to_slot=w2_map,
        accumulate=True,
    )
    torch.testing.assert_close(wave_out, expected, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# M=1 single-kernel Split-K launch, edge-case, graph replay, and stream tests
# ---------------------------------------------------------------------------


def _expected_router_launches(
    tgt: AcceleratorTarget,
    *,
    rows: int,
    num_experts: int,
    hidden_size: int,
    top_k: int,
    sw: torch.Tensor | None = None,
    is_same_16bit: bool = True,
    has_fp32_routed_weight: bool = False,
) -> list[str]:
    plan = select_moe_router_plan(
        tgt,
        MoERouterInputs(
            rows=rows,
            num_experts=num_experts,
            hidden_size=hidden_size,
            top_k=top_k,
            num_shared_experts=0 if sw is None else int(sw.shape[0]),
            num_shared_gates=0 if sw is None else int(sw.shape[0]),
            is_same_16bit=is_same_16bit,
            has_fp32_routed_weight=has_fp32_routed_weight,
            has_fp32_shared_gate=(sw is not None and sw.dtype is _FP32),
        ),
    )
    if plan.splitk is None:
        return [_REDUCE_KERNEL]
    if plan.fuse_topk:
        return [_SIMT_KERNEL]
    stage1 = _TC_KERNEL if plan.splitk.mode == "tc" else _SIMT_KERNEL
    return [stage1, _REDUCE_KERNEL]


@_gpu_test
def test_gpu_m1_launches_single_splitk_kernel() -> None:
    tgt = AcceleratorTarget.from_device(torch.device("cuda"))
    scale = 2048**-0.5
    w = _cuda_randn(256, 2048, scale=scale)
    sw1, sw3 = _cuda_randn(1, 2048, scale=scale), _cuda_randn(3, 2048, dtype=_FP32, scale=scale)
    corr, x1 = _cuda_randn(256, dtype=_FP32, scale=0.1), _cuda_randn(1, 2048)

    for call in (
        lambda: moe_router(x1, w, top_k=8),
        lambda: moe_router(x1, w, top_k=8, shared_gate_weight=sw1),
        lambda: moe_router(x1, w, top_k=8, shared_gate_weight=sw3),
        lambda: moe_router(x1, w, top_k=8, scoring="sigmoid", correction_bias=corr),
    ):
        assert _run_and_capture_launches(call)[1] == [_SIMT_KERNEL]

    xs = {rows: _cuda_randn(rows, 2048) for rows in (2, 4, 8, 12, 32, 256, 512)}
    for rows, xm in xs.items():
        for sw in (None, sw1, sw3):
            (ids_mt, wts_mt), launched = _run_and_capture_launches(
                lambda xm=xm, sw=sw: moe_router(xm, w, top_k=8, shared_gate_weight=sw)
            )
            assert launched == _expected_router_launches(
                tgt, rows=rows, num_experts=256, hidden_size=2048, top_k=8, sw=sw
            )
            _assert_router_matches(
                ids_mt, wts_mt, *moe_router_reference(xm, w, top_k=8, shared_gate_weight=sw)
            )

    _, fp32_launches = _run_and_capture_launches(
        lambda: moe_router(xs[8], w.float(), top_k=8, shared_gate_weight=sw1)
    )
    assert fp32_launches == [_SIMT_KERNEL, _REDUCE_KERNEL]
    # Exercise the exact BLAS + reduce crossover past tc_max_rows (or explicit cap if unbounded).
    arch_cfg = (
        amd_tuning.resolve_arch_tuning(tgt)
        if tgt.is_amd_hip
        else nv_tuning.resolve_arch_tuning(tgt)
    )
    assert arch_cfg is not None
    tc_limit = arch_cfg.tc_max_rows.limit
    if tc_limit is not None:
        x_blas = _cuda_randn(tc_limit + 1, 2048)
        (ids_blas, wts_blas), blas_launches = _run_and_capture_launches(
            lambda: moe_router(x_blas, w, top_k=8, shared_gate_weight=sw1)
        )
    else:
        x_blas = xs[32]
        if tgt.is_amd_hip:
            amd_cfg = amd_tuning.resolve_arch_tuning(tgt)
            assert amd_cfg is not None
            capped_be: MoERouterBackend = amd_backend.make_backend(
                replace(
                    amd_cfg,
                    tc_max_rows=DispatchThreshold(0),
                    fused_simt_max_rows=DispatchThreshold(1),
                )
            )
        else:
            nv_cfg = nv_tuning.resolve_arch_tuning(tgt)
            assert nv_cfg is not None
            capped_be = nv_backend.make_backend(
                replace(
                    nv_cfg,
                    tc_max_rows=DispatchThreshold(0),
                    fused_simt_max_rows=DispatchThreshold(1),
                )
            )
        (ids_blas, wts_blas, _, _), blas_launches = _run_and_capture_launches(
            lambda: moe_router_dispatch(
                x_blas, w, top_k=8, num_shared_experts=1, shared_gate_weight=sw1, backend=capped_be
            )
        )
    assert blas_launches == [_REDUCE_KERNEL]
    _assert_router_matches(
        ids_blas, wts_blas, *moe_router_reference(x_blas, w, top_k=8, shared_gate_weight=sw1)
    )

    for m in (4, 12, 72):
        x_k = _cuda_randn(m, 140)[:, 1:129:2]
        w_k = _cuda_randn(32, 140, scale=0.1)[:, 1:129:2]
        sw_k = _cuda_randn(2, 140, scale=0.1)[:, 1:129:2]
        assert (x_k.stride(1), sw_k.stride(1)) == (2, 2)
        _check_router(x_k, w_k, top_k=4, shared_gate_weight=sw_k)


@_gpu_test
def test_gpu_m1_edge_cases_ties_and_strided_k() -> None:
    w_e1 = _cuda_randn(1, 64, scale=0.1)
    for m_e1 in (1, 4, 128):
        ids_e1, wts_e1 = moe_router(_cuda_randn(m_e1, 64), w_e1, top_k=1)
        assert ids_e1.tolist() == [[0]] * m_e1
        torch.testing.assert_close(wts_e1, torch.ones((m_e1, 1), device="cuda"))

    x_s = _cuda_randn(2, 50)[0:1, 1:27:2]
    w_s = _cuda_randn(34, 50, dtype=_FP32, scale=0.1)[::2, 1:27:2]
    sw_s = _cuda_randn(6, 50, scale=0.1)[::2, 1:27:2]
    b_odd, c_odd = _cuda_randn(17, dtype=_FP32, scale=0.1), _cuda_randn(17, dtype=_FP32, scale=0.1)
    assert (x_s.stride(1), w_s.stride(1)) == (2, 2)
    for scoring in ("softmax", "sigmoid"):
        _check_router(
            x_s,
            w_s,
            top_k=3,
            bias=b_odd,
            scoring=scoring,
            renormalize=True,
            correction_bias=c_odd,
            scaling_factor=1.75,
            shared_gate_weight=sw_s,
        )

    for num_experts, hidden_size, top_k in ((1, 128, 1), (64, 4096, 8), (2048, 256, 32)):
        _check_router(
            *_make_inputs(1, num_experts, hidden_size, seed=700 + num_experts), top_k=top_k
        )

    w_sz = torch.full((32, 128), -0.0, device="cuda", dtype=_FP32)
    w_sz[5:] = 0.0
    ids_sz, wts_sz = moe_router(torch.zeros(1, 128, device="cuda", dtype=_FP32), w_sz, top_k=6)
    assert ids_sz.tolist() == [[0, 1, 2, 3, 4, 5]]
    torch.testing.assert_close(wts_sz, torch.full((1, 6), 1.0 / 6.0, device="cuda"))

    ids_neg, wts_neg = moe_router(
        torch.ones(1, 64, device="cuda", dtype=_FP32),
        torch.full((16, 64), -20.0, device="cuda", dtype=_FP32),
        top_k=4,
        scoring="sigmoid",
        renormalize=True,
    )
    assert ids_neg.tolist() == [[0, 1, 2, 3]]
    assert bool(torch.isfinite(wts_neg).all())


@_gpu_test
def test_gpu_m1_repeated_graph_replays_and_concurrent_streams() -> None:
    x_buf, w, sw = _make_qwen4_m1(811)
    _replay_router_graph(
        x_buf,
        lambda: moe_router(x_buf, w, top_k=8, shared_gate_weight=sw),
        lambda x_s, out: _assert_router_matches(
            out[0], out[1], *moe_router_reference(x_s, w, top_k=8, shared_gate_weight=sw)
        ),
        steps=20,
        seed_base=900,
    )

    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    x_a, w_a = _make_inputs(1, 64, 4096, seed=1001)
    x_b, w_b = _make_inputs(1, 64, 4096, seed=1002)
    ref_a, ref_b = moe_router_reference(x_a, w_a, top_k=8), moe_router_reference(x_b, w_b, top_k=8)
    moe_router(x_a, w_a, top_k=8)
    torch.cuda.synchronize()
    results_a, results_b = [], []
    for _ in range(20):
        with torch.cuda.stream(s1):
            results_a.append(moe_router(x_a, w_a, top_k=8))
        with torch.cuda.stream(s2):
            results_b.append(moe_router(x_b, w_b, top_k=8))
    torch.cuda.synchronize()
    for pair in results_a:
        _assert_router_matches(*pair, *ref_a)
    for pair in results_b:
        _assert_router_matches(*pair, *ref_b)


@_gpu_test
def test_gpu_m1_graph_counter_isolation_across_many_calls() -> None:
    """Captured graphs keep exclusive counters across >256 later calls and concurrent replay."""
    x1, w1, sw1 = _make_qwen4_m1(1101)
    x2, w2, sw2 = _make_qwen4_m1(1102)
    for _ in range(2):
        moe_router(x1, w1, top_k=8, shared_gate_weight=sw1)
        torch.cuda.synchronize()

    graph1, out1 = _capture_graph(lambda: moe_router(x1, w1, top_k=8, shared_gate_weight=sw1))
    for _ in range(300):
        moe_router(x2, w2, top_k=8, shared_gate_weight=sw2)
    torch.cuda.synchronize()
    graph2, out2 = _capture_graph(lambda: moe_router(x2, w2, top_k=8, shared_gate_weight=sw2))

    s1, s2, s3 = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
    ref1 = moe_router_reference(x1, w1, top_k=8, shared_gate_weight=sw1)
    ref2 = moe_router_reference(x2, w2, top_k=8, shared_gate_weight=sw2)
    eager_results = []
    for _ in range(20):
        with torch.cuda.stream(s1):
            graph1.replay()
        with torch.cuda.stream(s2):
            graph2.replay()
        with torch.cuda.stream(s3):
            eager_results.append(moe_router(x1, w1, top_k=8, shared_gate_weight=sw1))
    torch.cuda.synchronize()
    _assert_router_matches(*out1, *ref1)
    _assert_router_matches(*out2, *ref2)
    for pair in eager_results:
        _assert_router_matches(*pair, *ref1)


@_gpu_test
def test_gpu_m1_busy_stream_init_and_inference_mode_graph() -> None:
    """Eager streams stay independent under busy-stream init and inference_mode graph capture."""
    x, w, sw = _make_qwen4_m1(1201)
    busy_a, busy_b = _cuda_randn(1024, 1024), _cuda_randn(1024, 1024)
    ref = moe_router_reference(x, w, top_k=8, shared_gate_weight=sw)
    moe_router(x, w, top_k=8, shared_gate_weight=sw)
    torch.cuda.synchronize()

    s_busy, s_peer, s_cap = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(s_busy):
        _ = busy_a @ busy_b
        out_busy = moe_router(x, w, top_k=8, shared_gate_weight=sw)
    with torch.cuda.stream(s_peer):
        out_peer = moe_router(x, w, top_k=8, shared_gate_weight=sw)
    raw_graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s_cap):
        raw_graph.capture_begin(capture_error_mode="thread_local")
        out_raw = moe_router(x, w, top_k=8, shared_gate_weight=sw)
        raw_graph.capture_end()
        raw_graph.replay()
    torch.cuda.synchronize()
    for pair in (out_busy, out_peer, out_raw):
        _assert_router_matches(*pair, *ref)

    with torch.inference_mode():
        moe_router(x, w, top_k=8, shared_gate_weight=sw)
        inf_graph, out_inf = _capture_graph(
            lambda: moe_router(x, w, top_k=8, shared_gate_weight=sw)
        )
        inf_graph.replay()
    torch.cuda.synchronize()
    _assert_router_matches(*out_inf, *ref)


@_gpu_test
@pytest.mark.parametrize(
    ("num_experts", "hidden_size", "top_k", "weight_dtype", "scoring", "has_corr", "has_sg1"),
    [
        pytest.param(64, 2048, 8, _BF16, "softmax", False, True, id="e64-h2048-sg1"),
        pytest.param(256, 2048, 8, _BF16, "softmax", False, True, id="e256-h2048-sg1"),
        pytest.param(256, 2048, 8, _FP32, "softmax", False, True, id="e256-h2048-fp32-sg1"),
        pytest.param(256, 4096, 8, _BF16, "softmax", False, True, id="e256-h4096-sg1"),
        pytest.param(255, 3072, 8, _BF16, "softmax", False, True, id="odd-e255-h3072-sg1"),
        pytest.param(175, 2050, 6, _FP32, "softmax", False, True, id="odd-e175-h2050-fp32"),
        pytest.param(512, 2048, 10, _BF16, "softmax", False, True, id="e512-h2048-sg1"),
        pytest.param(1024, 2048, 8, _BF16, "softmax", False, True, id="e1024-h2048-sg1"),
        pytest.param(2048, 2048, 16, _BF16, "softmax", False, True, id="e2048-h2048-sg1"),
        pytest.param(256, 7168, 8, _BF16, "sigmoid", True, False, id="e256-h7168-sig"),
    ],
)
def test_gpu_m1_wide_k_and_paired_shared_gate_regimes(
    num_experts: int,
    hidden_size: int,
    top_k: int,
    weight_dtype: torch.dtype,
    scoring: MoERouterScoring,
    has_corr: bool,
    has_sg1: bool,
) -> None:
    """Verify M=1 Split-K parity and single-kernel launch across wide-K and paired-N regimes."""
    x, w = _make_inputs(
        1, num_experts, hidden_size, seed=1300 + num_experts + hidden_size, w_dtype=weight_dtype
    )
    g = torch.Generator(device="cpu").manual_seed(1400 + num_experts)
    corr = _scaled_tensor((num_experts,), 0.1, g, _FP32) if has_corr else None
    sw = _scaled_tensor((1, hidden_size), hidden_size**-0.5, g) if has_sg1 else None
    kw: dict[str, Any] = {
        "top_k": top_k,
        "scoring": scoring,
        "correction_bias": corr,
        "shared_gate_weight": sw,
    }
    (ids, wts), launched = _run_and_capture_launches(lambda: moe_router(x, w, **kw))
    assert launched == ([_SIMT_KERNEL] if num_experts <= 1024 else [_SIMT_KERNEL, _REDUCE_KERNEL])
    _assert_router_matches(ids, wts, *moe_router_reference(x, w, **kw))


@_gpu_test
def test_gpu_m1_paired_shared_gate_torch_compile_dynamic() -> None:
    """Verify fullgraph dynamic torch.compile across odd-E paired M=1 and multi-token decode."""
    _, w = _make_inputs(1, 255, 2048, seed=1501)
    sw = _scaled_tensor((1, 2048), 2048**-0.5, torch.Generator(device="cpu").manual_seed(1502))
    compiled = torch.compile(
        lambda x: moe_router(x, w, top_k=8, shared_gate_weight=sw), fullgraph=True, dynamic=True
    )
    for m in (1, 2, 3, 4, 6, 8, 9, 12, 16, 32, 64, 128):
        x, _ = _make_inputs(m, 255, 2048, seed=1510 + m)
        _assert_router_matches(
            *compiled(x), *moe_router_reference(x, w, top_k=8, shared_gate_weight=sw)
        )


@_gpu_test
@pytest.mark.parametrize(
    ("weight_dtype", "m"),
    [
        pytest.param(_BF16, 3, id="bf16-tc-m3"),
        pytest.param(_BF16, 16, id="bf16-tc-m16"),
        pytest.param(_FP32, 6, id="fp32-simt-m6"),
        pytest.param(_FP32, 16, id="fp32-simt-m16"),
    ],
)
def test_gpu_small_batch_pdl_chained_graph_replay(weight_dtype: torch.dtype, m: int) -> None:
    """Verify PDL producer (norm) -> Split-K moe_router CUDA Graph chaining has zero races."""
    x_buf, w = _make_inputs(m, 256, 2048, seed=1600 + m, w_dtype=weight_dtype)
    g = torch.Generator(device="cpu").manual_seed(1650 + m)
    norm_w = _scaled_tensor((2048,), 0.2, g, offset=1.0)
    router_kw: dict[str, Any] = {
        "top_k": 8,
        "scoring": "sigmoid",
        "renormalize": True,
        "bias": _scaled_tensor((256,), 0.1, g, _FP32),
        "correction_bias": _scaled_tensor((256,), 0.1, g, _FP32),
        "shared_gate_weight": _scaled_tensor((1, 2048), 2048**-0.5, g, weight_dtype),
    }
    _replay_router_graph(
        x_buf,
        lambda: moe_router(norm(x_buf, Norm.rms(norm_w, eps=1e-6)), w, **router_kw),
        lambda x_s, out: _assert_router_matches(
            out[0],
            out[1],
            *moe_router_reference(norm(x_s, Norm.rms(norm_w, eps=1e-6)), w, **router_kw),
        ),
        steps=8,
        seed_base=1700 + m,
        seed_step=17,
    )


# ---------------------------------------------------------------------------
# Piggybacked ConvRot INT8 activation preparation (prepare_for=) tests
# ---------------------------------------------------------------------------


@_gpu_test
@pytest.mark.parametrize(
    ("m", "hidden_size", "group_size"),
    [
        pytest.param(0, 256, 16, id="m0-h256-g16"),
        pytest.param(1, 256, 16, id="m1-h256-g16"),
        pytest.param(1, 2048, 256, id="m1-h2048-g256"),
        pytest.param(1, 7168, 256, id="m1-h7168-g256"),
        pytest.param(4, 3072, 256, id="m4-h3072-g256"),
        pytest.param(4, 4096, 256, id="m4-h4096-g256"),
        pytest.param(8, 2048, 256, id="m8-h2048-g256"),
        pytest.param(32, 3072, 256, id="m32-h3072-g256"),
        pytest.param(32, 7168, 256, id="m32-h7168-g256"),
        pytest.param(128, 4096, 256, id="m128-h4096-g256"),
        pytest.param(260, 4096, 256, id="m260-h4096-g256"),
    ],
)
def test_gpu_prepare_for_parity_and_launches(m: int, hidden_size: int, group_size: int) -> None:
    """Verify bit-exact prepare_for parity vs prepare_input and zero extra Triton launches."""
    tgt = AcceleratorTarget.from_device(torch.device("cuda"))
    x, w = _make_inputs(m, 64, hidden_size, seed=1800 + m + hidden_size)
    g = torch.Generator(device="cpu").manual_seed(1850 + hidden_size)
    sw = _scaled_tensor((1, hidden_size), hidden_size**-0.5, g)
    hp_gu = _scaled_tensor((4, 32, hidden_size), 0.05, g)
    q_gu = ConvRotInt8Tensor.from_hp(hp_gu, group_size=group_size)

    (ids, wts, prep), launched = _run_and_capture_launches(
        lambda: moe_router(x, w, top_k=4, shared_gate_weight=sw, prepare_for=q_gu)
    )
    ref_ids, ref_wts, ref_prep = moe_router_reference(
        x, w, top_k=4, shared_gate_weight=sw, prepare_for=q_gu
    )
    assert (ids.shape, wts.shape, prep.format, prep.group_size, prep.data.shape) == (
        ref_ids.shape,
        ref_wts.shape,
        "convrot_int8",
        group_size,
        (m, hidden_size),
    )
    assert prep.scale is not None
    assert prep.scale.shape == (m,)
    if m > 0:
        _assert_router_matches(ids, wts, ref_ids, ref_wts)
        _assert_prepared_bit_exact(prep.data, prep.scale, prepare_input(x, q_gu))
        assert ref_prep.scale is not None
        torch.testing.assert_close(prep.scale, ref_prep.scale, atol=1e-5, rtol=1e-5)
        assert launched == _expected_router_launches(
            tgt, rows=m, num_experts=64, hidden_size=hidden_size, top_k=4, sw=sw
        )

    ids_d, wts_d, prep_d = moe_router(x, w, top_k=4, shared_gate_weight=sw, prepare_for=hp_gu)
    assert (prep_d.format, prep_d.scale, prep_d.group_size) == ("unquantized", None, 0)
    if m > 0:
        assert torch.equal(ids_d, ids)
        assert torch.equal(wts_d, wts)
        assert torch.equal(prep_d.data, x.contiguous())


@_gpu_test
def test_gpu_prepare_for_edge_cases_range_and_wide_hidden() -> None:
    """Verify static scale, strided-K, E>=2048, near-FLT_MAX fp32 range, and H>8192 fallback."""
    torch.manual_seed(1901)
    w_router = _cuda_randn(32, 256, dtype=_FP32, scale=0.1)
    static_scale = torch.tensor(0.08, device="cuda", dtype=_FP32)
    w_2d_static = ConvRotInt8Tensor.from_hp(
        _cuda_randn(64, 256, scale=0.05), group_size=64, act_per_tensor_scale=static_scale
    )
    for shape in ((256,), (2, 3, 256), (72, 256)):
        _, _, prep_t = _check_router_prepared(_cuda_randn(*shape), w_router, w_2d_static, top_k=4)
        assert prep_t.input_scale_source is static_scale

    w_bf16 = _cuda_randn(32, 128, scale=0.1)
    q_3d = ConvRotInt8Tensor.from_hp(_cuda_randn(4, 32, 128, scale=0.05), group_size=64)
    for m in (1, 4, 72):
        x_s = _cuda_randn(m, 260)[:, 1:257:2]
        assert x_s.stride(1) == 2
        _check_router_prepared(x_s, w_bf16, q_3d, top_k=4)

    q_lg = ConvRotInt8Tensor.from_hp(_cuda_randn(2, 32, 256, scale=0.05), group_size=256)
    for e_cnt, m_cnt in ((2048, 72), (2500, 4)):
        _check_router_prepared(*_make_inputs(m_cnt, e_cnt, 256, seed=1950 + e_cnt), q_lg, top_k=8)

    torch.manual_seed(1960)
    for hi_dtype in (_BF16, _FP32):
        w_zero = torch.zeros(32, 256, device="cuda", dtype=hi_dtype)
        for gs in (16, 64, 256):
            q_hi = ConvRotInt8Tensor.from_hp(
                _cuda_randn(2, 16, 256, dtype=hi_dtype, scale=0.05), group_size=gs
            )
            for m_hi in (1, 4, 72):
                x_hi = torch.full((m_hi, 256), 1e38, device="cuda", dtype=hi_dtype)
                ids_hi, wts_hi, prep_hi = moe_router(x_hi, w_zero, top_k=4, prepare_for=q_hi)
                ref_ids_hi, ref_wts_hi, ref_prep_hi = moe_router_reference(
                    x_hi, w_zero, top_k=4, prepare_for=q_hi
                )
                _assert_router_matches(ids_hi, wts_hi, ref_ids_hi, ref_wts_hi, tol=1e-5)
                assert prep_hi.scale is not None
                assert ref_prep_hi.scale is not None
                assert bool(torch.isfinite(prep_hi.scale).all())
                assert torch.equal(prep_hi.data, ref_prep_hi.data)
                torch.testing.assert_close(prep_hi.scale, ref_prep_hi.scale, atol=0.0, rtol=1e-6)

    torch.manual_seed(1975)
    w_wide = _cuda_randn(32, 9216, scale=0.05)
    q_dyn = ConvRotInt8Tensor.from_hp(_cuda_randn(2, 32, 9216, scale=0.05), group_size=256)
    q_stat = ConvRotInt8Tensor.from_hp(
        _cuda_randn(32, 9216, scale=0.05), group_size=256, act_per_tensor_scale=static_scale
    )
    for m_wide, q_wide in ((4, q_dyn), (72, q_stat)):
        _check_router_prepared(_cuda_randn(m_wide, 9216), w_wide, q_wide, top_k=4)


@_gpu_test
def test_gpu_prepare_for_composes_with_moe_ffn_and_linear() -> None:
    """Verify moe_router(..., prepare_for=) feeds ConvRotInt8/Trellis moe_ffn & linear directly."""
    torch.manual_seed(2001)
    x = _cuda_randn(4, 256)
    w_router, sw = _cuda_randn(8, 256, scale=0.1), _cuda_randn(1, 256, scale=0.1)
    hp_gu, hp_dn = _cuda_randn(9, 512, 256, scale=0.05), _cuda_randn(9, 256, 256, scale=0.05)

    def _trellis_3d(out_f: int) -> ConvRotTrellisTensor:
        return make_trellis_3d(
            9,
            out_f,
            256,
            block_size=256,
            group_size=256,
            dtype=_BF16,
            device="cuda",
            block_scale_range=(1, 120),
            seed=2001 + out_f,
        )

    for gu_q, dn_q in (
        (
            ConvRotInt8Tensor.from_hp(hp_gu, group_size=256),
            ConvRotInt8Tensor.from_hp(hp_dn, group_size=256),
        ),
        (_trellis_3d(512), _trellis_3d(256)),
    ):
        ids_f, wts_f, prep_f = moe_router(
            x, w_router, top_k=2, shared_gate_weight=sw, prepare_for=gu_q
        )
        ids_s, wts_s = moe_router(x, w_router, top_k=2, shared_gate_weight=sw)
        assert torch.equal(
            moe_ffn(prep_f, gu_q, dn_q, ids_f, wts_f),
            moe_ffn(prepare_input(x, gu_q), gu_q, dn_q, ids_s, wts_s),
        )

    w_2d = ConvRotInt8Tensor.from_hp(_cuda_randn(128, 256, scale=0.05), group_size=256)
    _, _, prep_2d = moe_router(x, w_router, top_k=2, prepare_for=w_2d)
    assert torch.equal(linear(prep_2d, w_2d), linear(prepare_input(x, w_2d), w_2d))

    _, _, prep_u = moe_router(x, w_router, top_k=2, prepare_for=hp_gu)
    assert (prep_u.format, prep_u.scale, prep_u.data.is_contiguous()) == ("unquantized", None, True)
    assert prep_u.data.data_ptr() != x.data_ptr()
    assert torch.equal(prep_u.data, x)


@_gpu_test
def test_gpu_prepare_for_compile_and_pdl_graph_replay() -> None:
    """Verify dynamic fullgraph compile and norm -> moe_router(prepare_for=) graph replay."""
    _, w = _make_inputs(1, 64, 2048, seed=2101)
    g = torch.Generator(device="cpu").manual_seed(2102)
    sw = _scaled_tensor((1, 2048), 2048**-0.5, g)
    norm_w = _scaled_tensor((2048,), 0.2, g, offset=1.0)
    q_gu = ConvRotInt8Tensor.from_hp(_scaled_tensor((2, 32, 2048), 0.05, g), group_size=256)

    def compiled_fn(
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ids, wts, prep = moe_router(x, w, top_k=4, shared_gate_weight=sw, prepare_for=q_gu)
        assert prep.scale is not None
        return ids, wts, prep.data, prep.scale

    compiled = torch.compile(compiled_fn, fullgraph=True, dynamic=True)
    for m in (1, 4, 6, 16, 64, 128):
        xm, _ = _make_inputs(m, 64, 2048, seed=2110 + m)
        ids_c, wts_c, q_c, sc_c = compiled(xm)
        _assert_router_matches(
            ids_c, wts_c, *moe_router_reference(xm, w, top_k=4, shared_gate_weight=sw)
        )
        _assert_prepared_bit_exact(q_c, sc_c, prepare_input(xm, q_gu))

    for m in (1, 6):
        x_buf = _cuda_randn(m, 2048)

        def _verify(x_s: torch.Tensor, out: tuple[Any, ...]) -> None:
            normed = norm(x_s, Norm.rms(norm_w, eps=1e-6))
            _assert_router_matches(
                out[0], out[1], *moe_router_reference(normed, w, top_k=4, shared_gate_weight=sw)
            )
            _assert_prepared_bit_exact(out[2].data, out[2].scale, prepare_input(normed, q_gu))

        _replay_router_graph(
            x_buf,
            lambda x_buf=x_buf: moe_router(
                norm(x_buf, Norm.rms(norm_w, eps=1e-6)),
                w,
                top_k=4,
                shared_gate_weight=sw,
                prepare_for=q_gu,
            ),
            _verify,
            steps=6,
            seed_base=2200 + m,
            seed_step=13,
        )


@_gpu_test
@pytest.mark.parametrize("m", [1, 4], ids=["m1", "m4"])
def test_gpu_fused_simt_graph_workspace_replays(m: int) -> None:
    """Verify GraphWorkspace-pooled 1-launch fused SIMT across 20 replays and multi-row decode."""
    x_buf, w = _make_inputs(m, 256, 2048, seed=2300 + m)
    g = torch.Generator(device="cpu").manual_seed(2310 + m)
    q_gu = ConvRotInt8Tensor.from_hp(_scaled_tensor((4, 32, 2048), 0.05, g), group_size=64)
    router_kw: dict[str, Any] = {
        "top_k": 8,
        "scoring": "sigmoid",
        "correction_bias": _scaled_tensor((256,), 0.1, g, _FP32),
        "shared_gate_weight": _scaled_tensor((1, 2048), 2048**-0.5, g),
    }

    def _verify(x_s: torch.Tensor, out: tuple[Any, ...]) -> None:
        _assert_router_matches(out[0], out[1], *moe_router_reference(x_s, w, **router_kw))
        _assert_prepared_bit_exact(out[2].data, out[2].scale, prepare_input(x_s, q_gu))

    launched = _replay_router_graph(
        x_buf,
        lambda: moe_router(x_buf, w, prepare_for=q_gu, **router_kw),
        _verify,
        steps=20,
        seed_base=2400 + m,
        seed_step=7,
        workspace=GraphWorkspace(torch.device("cuda")),
    )
    tgt = AcceleratorTarget.from_device(torch.device("cuda"))
    assert launched == _expected_router_launches(
        tgt,
        rows=m,
        num_experts=256,
        hidden_size=2048,
        top_k=8,
        sw=router_kw["shared_gate_weight"],
    )
