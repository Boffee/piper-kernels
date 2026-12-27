"""GPU decode, small-batch, and NVIDIA dp4a GEMV tests for ConvRot INT8 MoE."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import triton
from _accelerators import (
    forbid_triton_driver,
    mock_cuda_target,
    rdna4_available,
    sm80_plus_available,
)
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounter, CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe._amd import tuning as amd_tuning
from piper_kernels.ops._moe._nvidia import tuning as nv_tuning

from ._helpers import (
    MOE_GPU_AVAILABLE,
    REQUIRE_CUDA_GPU,
    REQUIRE_MOE_GPU,
    REQUIRE_MULTI_MOE_GPU,
    REQUIRE_SM80_GPU,
    ActivationKind,
    MoEFixture,
    MoEFormat,
    assert_matches_reference,
    assert_trellis_decode_matches_oracle,
    call_moe,
    decode_trellis_moe_weights_to_int8,
    independent_moe_oracle,
    make_dense_weights,
    make_moe_weights,
    make_trellis_moe_weights,
    prep_moe,
    reference_for_weights,
)

pytestmark = pytest.mark.gpu

_BF16 = torch.bfloat16
_FP16 = torch.float16
_FP32 = torch.float32
_INT64 = torch.int64
_GEMV_KERNEL = "moe_int8_gemv_kernel"
_DOWN_FUSED_KERNEL = "moe_int8_down_fused_kernel"
_GROUPED_GEMM_KERNEL = "moe_int8_grouped_gemm_kernel"
_ACT_QUANT_KERNEL = "moe_int8_activate_quant_kernel"
_SPLIT_QUANT_KERNEL = "moe_int8_quantize_split_kernel"
_WEIGHTED_REDUCE_KERNEL = "moe_m1_weighted_reduce_kernel"
_SPLITK_REDUCE_KERNEL = "moe_splitk_reduce_kernel"


def _cuda_ids(data: Any, dtype: torch.dtype = _INT64) -> torch.Tensor:
    return torch.tensor(data, device="cuda", dtype=dtype)


def _cuda_wts(data: Any, dtype: torch.dtype = _BF16) -> torch.Tensor:
    return torch.tensor(data, device="cuda", dtype=dtype)


def _cuda_randn(*shape: int, dtype: torch.dtype = _BF16, scale: float = 1.0) -> torch.Tensor:
    t = torch.randn(shape, device="cuda", dtype=dtype)
    return t if scale == 1.0 else t * scale


def _int8_weights(
    slots: int,
    hidden: int,
    inter: int,
    *,
    gs: int = 64,
    dtype: torch.dtype = _BF16,
    device: str | torch.device = "cuda",
    seed: int = 101,
    **kw: Any,
) -> MoEFixture:
    return make_moe_weights(
        slots,
        hidden,
        inter,
        weight_format="convrot_int8",
        group_size=gs,
        dtype=dtype,
        device=device,
        seed=seed,
        **kw,
    )


def _rand_batch(
    rows: int,
    hidden: int,
    experts: int,
    top_k: int = 2,
    *,
    dtype: torch.dtype = _BF16,
    device: str | torch.device = "cuda",
    scale: float = 1.0,
    uniform_w: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.randn((rows, hidden), device=device, dtype=dtype) * scale
    ids = torch.randint(0, experts, (rows, top_k), device=device, dtype=_INT64)
    wts = (
        torch.full((rows, top_k), uniform_w, device=device, dtype=dtype)
        if uniform_w is not None
        else (torch.rand((rows, top_k), device=device, dtype=dtype) + 0.1).to(dtype)
    )
    return x, ids, wts


def _check_moe(
    x: torch.Tensor,
    weights: MoEFixture,
    ids: torch.Tensor,
    wts: torch.Tensor,
    *,
    expert_to_slot: torch.Tensor | None = None,
    active_slots_hint: int | None = None,
    use_oracle: bool = False,
    capture_launches: bool = False,
    ref_weights: MoEFixture | None = None,
) -> tuple[torch.Tensor, list[str]]:
    kw: dict[str, Any] = {}
    if expert_to_slot is not None:
        kw["expert_to_slot"] = expert_to_slot
    if active_slots_hint is not None:
        kw["active_slots_hint"] = active_slots_hint
    actual, launches = (
        record_triton_launches(lambda: call_moe(x, weights, ids, wts, **kw))
        if capture_launches
        else (call_moe(x, weights, ids, wts, **kw), [])
    )
    w_ref = weights if ref_weights is None else ref_weights
    expected = (
        independent_moe_oracle(x, w_ref, ids, wts, expert_to_slot=expert_to_slot)
        if use_oracle
        else reference_for_weights(x, w_ref, ids, wts, expert_to_slot=expert_to_slot)
    )
    fmt: MoEFormat = (
        "convrot_trellis" if w_ref.weight_format == "convrot_trellis" else "convrot_int8"
    )
    assert_matches_reference(actual, expected, weight_format=fmt, dtype=x.dtype)
    return actual, launches


def _check_rand_moe(
    weights: MoEFixture,
    rows: int,
    *,
    experts: int | None = None,
    top_k: int = 2,
    scale: float = 1.0,
    uniform_w: float | None = None,
    **kw: Any,
) -> tuple[torch.Tensor, list[str]]:
    n_exp = weights.num_slots if experts is None else experts
    x, ids, wts = _rand_batch(
        rows,
        weights.hidden_size,
        n_exp,
        top_k,
        dtype=weights.logical_dtype,
        device=weights.device,
        scale=scale,
        uniform_w=uniform_w,
    )
    return _check_moe(x, weights, ids, wts, **kw)


def _assert_two_wave_prepared_accumulation(
    x: torch.Tensor,
    weights: MoEFixture,
    ids: torch.Tensor,
    wts: torch.Tensor,
    full_map: torch.Tensor,
    wave1_map: torch.Tensor,
    wave2_map: torch.Tensor,
    *,
    tol: float = 1e-2,
    check_separate_out: bool = True,
) -> None:
    prepared = prep_moe(x, weights)
    expected = call_moe(prepared, weights, ids, wts, expert_to_slot=full_map)
    if check_separate_out:
        acc = torch.full_like(x, 7.0)
        call_moe(prepared, weights, ids, wts, expert_to_slot=wave1_map, out=acc, accumulate=False)
        call_moe(prepared, weights, ids, wts, expert_to_slot=wave2_map, out=acc, accumulate=True)
        torch.testing.assert_close(acc, expected, rtol=tol, atol=tol)

    x_inout = x.clone()
    prep_inout = prep_moe(x_inout, weights)
    call_moe(prep_inout, weights, ids, wts, expert_to_slot=wave1_map, out=x_inout, accumulate=False)
    call_moe(prep_inout, weights, ids, wts, expert_to_slot=wave2_map, out=x_inout, accumulate=True)
    torch.testing.assert_close(x_inout, expected, rtol=tol, atol=tol)


def _assert_miss_and_accumulate_parity(
    weights: MoEFixture,
    rows_list: tuple[int, ...],
    *,
    slot_map: torch.Tensor,
    init_fill: float,
    require_split_quant: bool = False,
) -> None:
    for rows in rows_list:
        x = _cuda_randn(rows, weights.hidden_size, scale=2.5)
        ids_miss = _cuda_ids([[1, 2]] * rows)
        ids_all_miss = torch.full((rows, 2), 1, device="cuda", dtype=_INT64)
        wts = _cuda_wts([[0.7, 0.3]] * rows)
        _, launches = _check_moe(
            x, weights, ids_miss, wts, expert_to_slot=slot_map, capture_launches=require_split_quant
        )
        if require_split_quant:
            assert _SPLIT_QUANT_KERNEL in launches
        out_acc = torch.full((rows, weights.hidden_size), init_fill, device="cuda", dtype=_BF16)
        ref_acc = reference_for_weights(
            x, weights, ids_all_miss, wts, expert_to_slot=slot_map, out=out_acc, accumulate=True
        )
        call_moe(
            x, weights, ids_all_miss, wts, expert_to_slot=slot_map, out=out_acc, accumulate=True
        )
        torch.testing.assert_close(out_acc, ref_acc.to("cuda"), rtol=1e-4, atol=1e-4)


def _assert_simple_cuda_graph_parity(weights: MoEFixture, rows_list: tuple[int, ...]) -> None:
    for rows in rows_list:
        x_buf, ids_buf, wts_buf = _rand_batch(
            rows, weights.hidden_size, weights.num_slots, scale=3.0, uniform_w=0.5
        )
        out_buf = torch.zeros_like(x_buf)
        call_moe(x_buf, weights, ids_buf, wts_buf, out=out_buf)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call_moe(x_buf, weights, ids_buf, wts_buf, out=out_buf)
        x_buf.copy_(torch.randn_like(x_buf) * 3.0)
        graph.replay()
        torch.cuda.synchronize()
        assert_matches_reference(
            out_buf,
            reference_for_weights(x_buf, weights, ids_buf, wts_buf),
            weight_format="convrot_int8",
            dtype=_BF16,
        )


def _make_padded_slot_slab(raw: torch.Tensor, pad_elems: int) -> torch.Tensor:
    slot_elems = raw.shape[1] * raw.shape[2]
    slab = torch.empty((raw.shape[0], slot_elems + pad_elems), device=raw.device, dtype=raw.dtype)[
        :, :slot_elems
    ].view_as(raw)
    slab.copy_(raw)
    return slab


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    ("weight_format", "dim"),
    [("convrot_int8", 128), ("convrot_trellis", 128), ("convrot_int8", 256)],
)
def test_gpu_two_wave_prepared_input_accumulation(weight_format: MoEFormat, dim: int) -> None:
    torch.manual_seed(92 + dim)
    w = make_moe_weights(
        4,
        dim,
        dim,
        weight_format=weight_format,
        group_size=64,
        dtype=_FP16,
        device="cuda",
        seed=93 + dim,
    )
    _assert_two_wave_prepared_accumulation(
        _cuda_randn(1, dim, dtype=_FP16),
        w,
        _cuda_ids([[0, 2, 3, 5]]),
        _cuda_wts([[0.4, 0.3, 0.2, 0.1]], _FP16),
        _cuda_ids([0, -1, 1, 2, -1, 3]),
        _cuda_ids([0, -1, 1, -1, -1, -1]),
        _cuda_ids([-1, -1, -1, 2, -1, 3]),
    )


@REQUIRE_MOE_GPU
def test_gpu_empty_and_multi_row() -> None:
    w = _int8_weights(2, 128, 128, seed=105)
    out_empty = torch.empty((0, 128), device="cuda", dtype=_BF16)
    x0, ids0, wts0 = (
        torch.empty((0, 128), device="cuda", dtype=_BF16),
        torch.empty((0, 2), device="cuda", dtype=_INT64),
        torch.empty((0, 2), device="cuda", dtype=_BF16),
    )
    assert call_moe(x0, w, ids0, wts0, out=out_empty, accumulate=True) is out_empty

    x_one = _cuda_randn(1, 128)
    neg_zero = torch.full((1, 128), -0.0, device="cuda", dtype=_BF16)
    call_moe(
        x_one,
        w,
        torch.empty((1, 0), device="cuda", dtype=_INT64),
        torch.empty((1, 0), device="cuda", dtype=_BF16),
        out=neg_zero,
        accumulate=True,
    )
    assert torch.signbit(neg_zero).all()

    up_e0, dn_e0 = make_dense_weights(0, 128, 128, dtype=_BF16, device="cuda", seed=106)
    w_s0 = MoEFixture.from_hp(up_e0, dn_e0, weight_format="convrot_int8", group_size=64)
    empty_slot_out = torch.full((1, 128), 7.0, device="cuda", dtype=_BF16)
    call_moe(
        x_one, w_s0, _cuda_ids([[0]]), _cuda_wts([[1.0]]), out=empty_slot_out, accumulate=False
    )
    assert torch.equal(empty_slot_out, torch.zeros_like(empty_slot_out))

    x_2d, ids_2d, wts_2d = (
        _cuda_randn(2, 128),
        _cuda_ids([[0, 1], [1, 0]]),
        _cuda_wts([[0.6, 0.4], [0.25, 0.75]]),
    )
    expected_2d = reference_for_weights(x_2d, w, ids_2d, wts_2d)
    assert_matches_reference(
        call_moe(x_2d, w, ids_2d, wts_2d), expected_2d, weight_format="convrot_int8", dtype=_BF16
    )
    actual_3d = call_moe(x_2d.unsqueeze(0), w, ids_2d.unsqueeze(0), wts_2d.unsqueeze(0))
    assert actual_3d.shape == (1, 2, 128)
    assert_matches_reference(
        actual_3d, expected_2d.unsqueeze(0), weight_format="convrot_int8", dtype=_BF16
    )


@REQUIRE_MOE_GPU
def test_gpu_noncontiguous_inputs_and_aliasing_guards() -> None:
    ids_2d = _cuda_ids([[0, 2], [1, 0], [2, 1]])
    wts_2d = _cuda_wts([[0.6, 0.4], [0.5, 0.5], [0.3, 0.7]])
    ids_3d = _cuda_ids([[[0, 1], [1, 2]], [[2, 0], [0, 2]], [[1, 0], [2, 1]]])
    wts_3d = torch.full((3, 2, 2), 0.5, device="cuda", dtype=_BF16)

    for fmt in ("convrot_int8", "convrot_trellis"):
        torch.manual_seed(179)
        w = make_moe_weights(
            3, 64, 64, weight_format=fmt, group_size=64, dtype=_BF16, device="cuda", seed=180
        )
        out_2d, _ = _check_moe(_cuda_randn(64, 3).t(), w, ids_2d, wts_2d)
        assert out_2d.is_contiguous()
        out_3d, _ = _check_moe(_cuda_randn(2, 3, 64).transpose(0, 1), w, ids_3d, wts_3d)
        assert (out_3d.shape, out_3d.is_contiguous()) == ((3, 2, 64), True)

    w_tr = make_trellis_moe_weights(2, 64, 64, group_size=64, dtype=_FP32, device="cuda", seed=122)
    ids3, wts3 = (
        _cuda_ids([[0, 1], [1, 0], [0, 0]]),
        _cuda_wts([[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]], _FP32),
    )
    buf = _cuda_randn(4, 64, dtype=_FP32)
    exp_shift = reference_for_weights(buf[:-1], w_tr, ids3, wts3)
    call_moe(buf[:-1], w_tr, ids3, wts3, out=buf[1:], accumulate=False)
    assert_matches_reference(buf[1:], exp_shift, weight_format="convrot_trellis", dtype=_FP32)

    buf_p = _cuda_randn(4, 64, dtype=_FP32)
    prep_s = prep_moe(buf_p[:-1], w_tr)
    exp_p = reference_for_weights(buf_p[:-1], w_tr, ids3, wts3, prepared=prep_s)
    call_moe(prep_s, w_tr, ids3, wts3, out=buf_p[1:])
    assert_matches_reference(buf_p[1:], exp_p, weight_format="convrot_trellis", dtype=_FP32)

    wts_alias = _cuda_wts([[0.6, 0.4] + [0.0] * 62], _FP32)
    x1, ids1 = _cuda_randn(1, 64, dtype=_FP32), _cuda_ids([[0, 1]])
    exp_alias = reference_for_weights(x1, w_tr, ids1, wts_alias[:, :2].clone())
    call_moe(x1, w_tr, ids1, wts_alias[:, :2], out=wts_alias, accumulate=False)
    assert_matches_reference(wts_alias, exp_alias, weight_format="convrot_trellis", dtype=_FP32)

    exp_m1 = reference_for_weights(x1, w_tr, ids1, wts3[:1])
    for use_prep in (False, True):
        x_in = x1.clone()
        assert (
            call_moe(prep_moe(x_in, w_tr) if use_prep else x_in, w_tr, ids1, wts3[:1], out=x_in)
            is x_in
        )
        assert_matches_reference(x_in, exp_m1, weight_format="convrot_trellis", dtype=_FP32)


@REQUIRE_MOE_GPU
def test_gpu_int8_shift_inference_mode_and_aot_alias_guards() -> None:
    torch.manual_seed(435)
    w = _int8_weights(3, 64, 64, seed=500)
    ids, wts = _cuda_ids([[0, 2], [1, 0], [2, 1]]), _cuda_wts([[0.6, 0.4], [0.5, 0.5], [0.3, 0.7]])
    buf = _cuda_randn(4, 64)
    exp_shift = reference_for_weights(buf[:-1], w, ids, wts)
    call_moe(buf[:-1], w, ids, wts, out=buf[1:])
    assert_matches_reference(buf[1:], exp_shift, weight_format="convrot_int8", dtype=_BF16)

    with torch.inference_mode():
        inf_out = torch.full((2, 64), 5.0, device="cuda", dtype=_BF16)
    exp_inf = torch.full((2, 64), 5.0, device="cuda", dtype=_BF16)
    for empty_k in (False, True):
        r_ids, r_wts = (ids[:2, :0], wts[:2, :0]) if empty_k else (ids[:2], wts[:2])
        with pytest.raises(RuntimeError, match="InferenceMode"):
            call_moe(buf[:2], w, r_ids, r_wts, out=inf_out, accumulate=False)
        assert torch.equal(inf_out, exp_inf)

    bad_out = torch.full((1, 5), 8.0, device="cuda", dtype=_BF16)
    with pytest.raises(ValueError, match="out tensor"):
        torch.ops.piper_kernels.moe_ffn_(
            buf[:1],
            ids[:1, :0],
            wts[:1, :0],
            w.gate_up_qdata,
            w.gate_up_scale,
            w.down_qdata,
            w.down_scale,
            bad_out,
            group_size=w.group_size,
        )
    assert torch.equal(bad_out, torch.full((1, 5), 8.0, device="cuda", dtype=_BF16))

    neg_buf = torch.full((1, 64), 3.0, device="cuda", dtype=_BF16)
    with pytest.raises(ValueError, match="negated or conjugated"):
        call_moe(buf[:1], w, ids[:1], wts[:1], out=torch._neg_view(neg_buf))
    assert torch.equal(neg_buf, torch.full((1, 64), 3.0, device="cuda", dtype=_BF16))

    assert w.gate_up_scale is not None
    assert w.down_scale is not None
    orig_scale = w.down_scale.clone()
    f32_w = MoEFixture.from_quantized(
        w.gate_up_qdata,
        w.gate_up_scale,
        w.down_qdata,
        w.down_scale,
        logical_dtype=_FP32,
        group_size=w.group_size,
    )
    f32_x = _cuda_randn(2, 64, dtype=_FP32)
    f32_wts = _cuda_wts([[0.6, 0.4], [0.5, 0.5]], _FP32)

    assert f32_w.down_scale is not None
    alias_out = f32_w.down_scale[1:]

    @torch.compile(fullgraph=True, backend="aot_eager")
    def gpu_alias_out(inp: torch.Tensor) -> torch.Tensor:
        return call_moe(inp, f32_w, ids[:2], f32_wts, out=alias_out)

    try:
        with pytest.raises(Exception, match="alias weight storage"):
            gpu_alias_out(f32_x)
    finally:
        torch._dynamo.reset()
    assert torch.equal(w.down_scale, orig_scale)


@REQUIRE_MOE_GPU
def test_gpu_autocast_overflow_and_bf16_rounding_parity() -> None:
    tr_w = make_trellis_moe_weights(2, 64, 64, group_size=16, dtype=_FP16, device="cuda", seed=132)
    x, ids, wts = (
        _cuda_randn(1, 64, dtype=_FP16),
        _cuda_ids([[0, 1]]),
        _cuda_wts([[0.6, 0.4]], _FP16),
    )
    w_i8 = _int8_weights(1, 16, 16, gs=16, dtype=_FP32, seed=134)
    x_ac = torch.full((1, 16), 1.001, device="cuda", dtype=_FP32)
    ids_ac, wts_ac = (
        torch.zeros((1, 1), device="cuda", dtype=_INT64),
        torch.ones((1, 1), device="cuda", dtype=_FP32),
    )
    with torch.autocast(device_type="cuda", dtype=_BF16):
        prep_ac = prep_moe(x, tr_w)
        assert prep_ac.data.dtype is (torch.int8 if prep_ac.format == "convrot_int8" else _FP32)
        out_ac = call_moe(prep_ac, tr_w, ids, wts)
        assert out_ac.dtype is _FP16
        assert torch.equal(out_ac, call_moe(x, tr_w, ids, wts))
        assert torch.equal(
            call_moe(prep_moe(x_ac, w_i8), w_i8, ids_ac, wts_ac),
            call_moe(x_ac, w_i8, ids_ac, wts_ac),
        )

    w_bf16 = make_trellis_moe_weights(
        2, 16, 16, group_size=16, dtype=_BF16, device="cuda", seed=133
    )
    x_round = torch.zeros((1, 16), device="cuda", dtype=_BF16)
    x_round[0, :4] = _cuda_wts([-515.0, -517.0, 257.0, -259.0])
    prep_bf16 = prep_moe(x_round, w_bf16)
    assert prep_bf16.data.dtype is (torch.int8 if prep_bf16.format == "convrot_int8" else _FP32)
    assert torch.equal(
        call_moe(prep_bf16, w_bf16, ids, wts.to(_BF16)),
        call_moe(x_round, w_bf16, ids, wts.to(_BF16)),
    )

    torch.manual_seed(439)
    sign16 = _cuda_wts([1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, -1, -1, -1, 1], _FP16)
    x_wide = (sign16.repeat(16400 // 16) * 24000.0).unsqueeze(0)
    up_w, dn_w = make_dense_weights(1, 16400, 16, dtype=_FP16, device="cuda", seed=440)
    w_wide = MoEFixture.from_hp(up_w * 1e-3, dn_w, weight_format="convrot_int8", group_size=16)
    wide_ids, wide_wts = (
        torch.zeros((1, 1), device="cuda", dtype=_INT64),
        torch.ones((1, 1), device="cuda", dtype=_FP16),
    )
    prep_wide = prep_moe(x_wide, w_wide)
    assert prep_wide.scale is not None
    assert torch.isfinite(prep_wide.scale).all()
    actual_wide = call_moe(prep_wide, w_wide, wide_ids, wide_wts)
    assert torch.isfinite(actual_wide).all()
    assert float(actual_wide.abs().max()) > 0.0
    assert_matches_reference(
        actual_wide,
        reference_for_weights(x_wide, w_wide, wide_ids, wide_wts),
        weight_format="convrot_int8",
        dtype=_FP16,
    )


@REQUIRE_MOE_GPU
@pytest.mark.parametrize("dtype", [_FP16, _BF16, _FP32])
@pytest.mark.parametrize(
    ("activation_fn", "up_first"), [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)]
)
def test_gpu_moe_matches_reference_int8(
    dtype: torch.dtype, activation_fn: ActivationKind, up_first: bool
) -> None:
    torch.manual_seed(240 + int(up_first))
    w = _int8_weights(
        4,
        256,
        256,
        activation_fn=activation_fn,
        up_first=up_first,
        dtype=dtype,
        seed=250 + int(up_first),
    )
    _check_moe(
        _cuda_randn(1, 256, dtype=dtype),
        w,
        _cuda_ids([[2, 1, 0]]),
        _cuda_wts([[0.45, 0.35, 0.2]], dtype),
    )


@REQUIRE_MOE_GPU
def test_gpu_moe_tails_splitk_multirow_and_deepseek_anchor() -> None:
    for rows, hidden, inter, gs, seed in (
        (1, 128, 80, 16, 380),
        (1, 256, 192, 64, 492),
        (2, 4096, 256, 256, 576),
    ):
        w = _int8_weights(2, hidden, inter, gs=gs, up_first=False, seed=seed)
        _check_moe(
            _cuda_randn(rows, hidden),
            w,
            _cuda_ids([[1, 0], [0, 1]][:rows]),
            _cuda_wts([[0.6, 0.4], [0.2, 0.8]][:rows]),
        )

    torch.manual_seed(330)
    up_hp = _cuda_randn(6, 4608, 5120, scale=5120**-0.5)
    dn_hp = _cuda_randn(6, 5120, 2304, scale=2304**-0.5)
    w_ds = MoEFixture.from_hp(up_hp, dn_hp, weight_format="convrot_int8", group_size=256)
    del up_hp, dn_hp
    _check_moe(
        _cuda_randn(1, 5120),
        w_ds,
        _cuda_ids([[0, 1, 2, 3, 4, 5]]),
        _cuda_wts([[0.25, 0.2, 0.18, 0.15, 0.12, 0.10]]),
    )


@REQUIRE_MOE_GPU
def test_gpu_slot_indirection_misses_accumulate_and_strided_out() -> None:
    torch.manual_seed(424)
    w = _int8_weights(4, 256, 256, seed=425)
    x = _cuda_randn(1, 256)
    slot_map = _cuda_ids([3, -1, 1, -1, 0, -1], torch.int32)
    ids, wts = _cuda_ids([[1, 2, 99, 0]], torch.int32), _cuda_wts([[0.25, 0.35, 0.2, 0.2]])

    backing = torch.full((1, 272), float("nan"), device="cuda", dtype=_BF16)
    out_view = backing[:, :256]
    out_view.fill_(1.25)
    exp = reference_for_weights(
        x, w, ids, wts, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    assert (
        call_moe(x, w, ids, wts, expert_to_slot=slot_map, out=out_view, accumulate=True) is out_view
    )
    assert torch.isnan(backing[:, 256:]).all()
    assert_matches_reference(out_view, exp, weight_format="convrot_int8", dtype=_BF16)

    out_view.fill_(-0.0)
    call_moe(
        x,
        w,
        _cuda_ids([[1, 3, -5, 100]], torch.int32),
        wts,
        expert_to_slot=slot_map,
        out=out_view,
        accumulate=True,
    )
    assert torch.signbit(out_view).all()
    assert torch.isnan(backing[:, 256:]).all()


@REQUIRE_MOE_GPU
def test_gpu_launch_canary_int8() -> None:
    torch.manual_seed(400)
    ids, wts = _cuda_ids([[0, 1]]), _cuda_wts([[0.6, 0.4]])
    x_up = _cuda_randn(1, 16384)

    w_up = _int8_weights(2, 16384, 512, gs=256, seed=402)
    out_1, launches = _check_moe(x_up, w_up, ids, wts, active_slots_hint=1, capture_launches=True)
    assert torch.equal(out_1, call_moe(x_up, w_up, ids, wts, active_slots_hint=1))
    assert _GEMV_KERNEL in launches
    assert _DOWN_FUSED_KERNEL in launches

    w_narrow = _int8_weights(2, 16384, 128, gs=64, seed=403)
    _, sk_launches = _check_moe(
        x_up, w_narrow, ids, wts, active_slots_hint=1, capture_launches=True
    )
    assert _GEMV_KERNEL in sk_launches
    assert _DOWN_FUSED_KERNEL in sk_launches
    assert _SPLITK_REDUCE_KERNEL not in sk_launches

    x_dn, w_dn = _cuda_randn(1, 512), _int8_weights(2, 512, 16384, gs=256, seed=661)
    res_1, _ = _check_moe(x_dn, w_dn, ids, wts, active_slots_hint=1)
    assert torch.equal(res_1, call_moe(x_dn, w_dn, ids, wts, active_slots_hint=1))


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    ("weight_format", "group_size"), [("convrot_trellis", 64), ("convrot_int8", 64)]
)
def test_gpu_faketensor_prepare_and_ffn(weight_format: MoEFormat, group_size: int) -> None:
    w = make_moe_weights(
        2,
        128,
        128,
        weight_format=weight_format,
        group_size=group_size,
        dtype=_BF16,
        device="cuda",
        seed=415 + group_size,
    )
    with forbid_triton_driver() as guard, FakeTensorMode(allow_non_fake_inputs=True):
        fx = torch.empty((1, 128), device="cuda", dtype=_BF16)
        fids = torch.empty((1, 2), device="cuda", dtype=_INT64)
        fwts = torch.empty((1, 2), device="cuda", dtype=_BF16)
        fout = call_moe(prep_moe(fx, w), w, fids, fwts)
        assert (fout.shape, fout.dtype, fout.device.type, guard.call_count) == (
            (1, 128),
            _BF16,
            "cuda",
            0,
        )


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    ("weight_format", "group_size"), [("convrot_trellis", 64), ("convrot_int8", 64)]
)
def test_gpu_torch_compile_fullgraph(weight_format: MoEFormat, group_size: int) -> None:
    torch.manual_seed(420 + group_size)
    w = make_moe_weights(
        3,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=_BF16,
        device="cuda",
        seed=421 + group_size,
    )
    x, ids, wts = _cuda_randn(1, 256), _cuda_ids([[0, 2]]), _cuda_wts([[0.6, 0.4]])
    slot_map = _cuda_ids([2, -1, 0])

    def run_fn(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        return call_moe(inp, w, r_ids, r_wts, expert_to_slot=slot_map)

    def run_prep(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        return call_moe(prep_moe(inp, w), w, r_ids, r_wts, expert_to_slot=slot_map)

    def run_inplace(
        inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor, out_buf: torch.Tensor
    ) -> torch.Tensor:
        return call_moe(inp, w, r_ids, r_wts, expert_to_slot=slot_map, out=out_buf, accumulate=True)

    torch._dynamo.reset()
    try:
        with torch.inference_mode():
            assert torch.equal(
                torch.compile(run_fn, fullgraph=True)(x, ids, wts), run_fn(x, ids, wts)
            )
            torch.testing.assert_close(
                torch.compile(run_prep, fullgraph=True)(x, ids, wts),
                run_prep(x, ids, wts),
                rtol=1e-4,
                atol=1e-4,
            )
            eager_out = torch.ones_like(x)
            comp_out = eager_out.clone()
            run_inplace(x, ids, wts, eager_out)
            torch.compile(run_inplace, fullgraph=True)(x, ids, wts, comp_out)
            assert torch.equal(comp_out, eager_out)
    finally:
        torch._dynamo.reset()


@REQUIRE_CUDA_GPU
@pytest.mark.parametrize("weight_format", ["unquantized", "convrot_int8", "convrot_trellis"])
def test_gpu_sm75_rejects_without_mutating_out(
    monkeypatch: pytest.MonkeyPatch, weight_format: MoEFormat
) -> None:
    torch.manual_seed(446)
    gs = 0 if weight_format == "unquantized" else 64
    w = make_moe_weights(
        3, 128, 128, weight_format=weight_format, group_size=gs, dtype=_FP16, device="cuda"
    )
    x, ids, wts = (
        _cuda_randn(1, 128, dtype=_FP16),
        _cuda_ids([[0, 2]]),
        _cuda_wts([[0.6, 0.4]], _FP16),
    )
    slot_map = _cuda_ids([2, -1, 0])
    out = torch.full_like(x, 7.0)
    out_ver = out._version
    assert triton.runtime.driver.active is not None
    mock_cuda_target(monkeypatch, (7, 5))

    def _call() -> None:
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            call_moe(x, w, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)

    _, launches = record_triton_launches(_call)
    assert launches == []
    assert torch.all(out == 7.0)
    assert out._version == out_ver


@REQUIRE_MOE_GPU
@pytest.mark.parametrize("rows", [1, 4, 8])
def test_gpu_cuda_graph_replay_slot_updates(rows: int) -> None:
    torch.manual_seed(764 + rows)
    w = _int8_weights(4, 256, 256, seed=774)
    x = _cuda_randn(rows, 256)
    ids = _cuda_ids([[0, 2]]).repeat(rows, 1)
    wts = _cuda_wts([[0.6, 0.4]]).repeat(rows, 1)
    slot_map = _cuda_ids([1, -1, 3, -1])
    out = torch.zeros_like(x)
    call_moe(x, w, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call_moe(x, w, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)

    init_1 = torch.full((rows, 256), 0.5, device="cuda", dtype=_BF16)
    out.copy_(init_1)
    graph.replay()
    assert torch.equal(
        out, call_moe(x, w, ids, wts, expert_to_slot=slot_map, out=init_1.clone(), accumulate=True)
    )

    slot_map.fill_(-1)
    out.fill_(-0.0)
    graph.replay()
    assert torch.signbit(out).all()

    slot_map.copy_(_cuda_ids([2, 0, -1, 1]))
    ids.copy_(_cuda_ids([[3, 1]]).repeat(rows, 1))
    wts.copy_(_cuda_wts([[0.3, 0.7]]).repeat(rows, 1))
    init_3 = torch.full((rows, 256), -1.0, device="cuda", dtype=_BF16)
    out.copy_(init_3)
    graph.replay()
    assert torch.equal(
        out, call_moe(x, w, ids, wts, expert_to_slot=slot_map, out=init_3.clone(), accumulate=True)
    )


@REQUIRE_MULTI_MOE_GPU
def test_gpu_noncurrent_device_preserves_caller_device() -> None:
    torch.manual_seed(470)
    with torch.cuda.device(0):
        target_device = torch.device("cuda", 1)
        w = _int8_weights(2, 256, 256, device=target_device, seed=535)
        for rows in (1, 8):
            x, ids, wts = _rand_batch(rows, 256, 2, device=target_device)
            prepared = prep_moe(x, w)
            assert (torch.cuda.current_device(), prepared.data.device) == (0, target_device)
            actual = call_moe(prepared, w, ids, wts)
            assert (torch.cuda.current_device(), actual.device) == (0, target_device)
            assert_matches_reference(
                actual,
                reference_for_weights(x, w, ids, wts),
                weight_format="convrot_int8",
                dtype=_BF16,
            )


@REQUIRE_MOE_GPU
def test_gpu_small_batch_matches_reference() -> None:
    torch.manual_seed(564)
    w = _int8_weights(4, 256, 256, seed=565)
    slot_map = _cuda_ids([3, -1, 1, -1, 0, 2])
    for rows in (2, 4, 8, 16, 20):
        _check_rand_moe(w, rows, experts=6, top_k=3, expert_to_slot=slot_map)

    wave_ids = _cuda_ids(
        [[0, 2, 4, 5], [1, 3, 2, 0], [4, 5, 1, 2], [0, 3, 4, 1], [5, 2, 0, 3], [2, 4, 5, 0]]
    )
    _assert_two_wave_prepared_accumulation(
        _cuda_randn(6, 256),
        w,
        wave_ids,
        torch.full((6, 4), 0.25, device="cuda", dtype=_BF16),
        slot_map,
        _cuda_ids([3, -1, 1, -1, -1, -1]),
        _cuda_ids([-1, -1, -1, -1, 0, 2]),
        tol=2e-2,
        check_separate_out=False,
    )

    for dtype in (_FP16, _FP32):
        w_dt = _int8_weights(4, 256, 256, dtype=dtype, seed=584)
        for rows in (4, 8):
            _check_rand_moe(w_dt, rows, top_k=3)

    for act_fn, up_first in (("swiglu", True), ("gelu_tanh", False)):
        _check_rand_moe(
            _int8_weights(
                4, 256, 256, activation_fn=act_fn, up_first=up_first, seed=540 + int(up_first)
            ),
            8,
            top_k=3,
        )


@REQUIRE_MOE_GPU
def test_gpu_small_batch_edge_cases_big_k_and_launch_counts() -> None:
    torch.manual_seed(664)
    w = _int8_weights(3, 256, 256, seed=674)

    dup_ids = _cuda_ids([[1, 1, 0, 1], [2, 2, 2, 2], [0, 1, 0, 2], [1, 0, 1, 0]])
    dup_wts = _cuda_wts(
        [[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25], [0.5, 0.2, 0.2, 0.1]]
    )
    _check_moe(_cuda_randn(4, 256), w, dup_ids, dup_wts)
    _check_moe(
        _cuda_randn(16, 256),
        w,
        torch.zeros((16, 2), device="cuda", dtype=_INT64),
        torch.full((16, 2), 0.5, device="cuda", dtype=_BF16),
    )
    _check_rand_moe(w, 17)

    backing = torch.full((8, 272), float("nan"), device="cuda", dtype=_BF16)
    out_view = backing[:, :256]
    out_view.fill_(-0.0)
    slot_map = _cuda_ids([2, -1, 0, -1])
    ids_mix = _cuda_ids(
        [[0, 2, 1], [1, 3, 99], [2, 1, 0], [-1, 1, 3], [3, 3, 1], [0, 1, 2], [10, -2, 1], [2, 2, 0]]
    )
    x_mix = _cuda_randn(8, 256)
    wts_mix = torch.rand((8, 3), device="cuda", dtype=_BF16) + 0.1
    exp_mix = reference_for_weights(
        x_mix, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    assert (
        call_moe(x_mix, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=out_view, accumulate=True)
        is out_view
    )
    assert torch.signbit(out_view[[1, 3, 4, 6]]).all()
    assert torch.isnan(backing[:, 256:]).all()
    assert_matches_reference(
        out_view[[0, 2, 5, 7]], exp_mix[[0, 2, 5, 7]], weight_format="convrot_int8", dtype=_BF16
    )

    ids_cnt = _cuda_ids([[0, 1], [1, 2], [2, 0], [0, 2]])
    wts_cnt, x_cnt = torch.full((4, 2), 0.5, device="cuda", dtype=_BF16), _cuda_randn(4, 256)
    target = AcceleratorTarget.from_device(torch.device("cuda"))
    arch_cfg = (
        amd_tuning.resolve_arch_tuning(target)
        if rdna4_available()
        else nv_tuning.resolve_arch_tuning(target)
    )
    max_avg_m = 0 if arch_cfg is None else arch_cfg.int8_gemv_max_avg_m.limit
    for rows_cnt in (3, 4, 8, 16):
        rep = (rows_cnt + 3) // 4
        _, launches = record_triton_launches(
            lambda rep=rep, rc=rows_cnt: call_moe(
                x_cnt.repeat(rep, 1)[:rc],
                w,
                ids_cnt.repeat(rep, 1)[:rc],
                wts_cnt.repeat(rep, 1)[:rc],
            )
        )
        if (rdna4_available() or sm80_plus_available()) and ((rows_cnt * 2 + 2) // 3) <= max_avg_m:
            assert (launches.count("moe_bucket_tokens_kernel"), launches.count(_GEMV_KERNEL)) == (
                1,
                2,
            )
        else:
            assert (
                launches.count("moe_prefill_bucket_count_kernel"),
                launches.count(_GROUPED_GEMM_KERNEL),
            ) == (1, 2)
        assert launches.count(_WEIGHTED_REDUCE_KERNEL) == 1

    w_tiny = _int8_weights(2, 16, 16, gs=16, seed=640)
    ids_bigk = torch.arange(513, device="cuda", dtype=_INT64).remainder(2).unsqueeze(0).repeat(2, 1)
    _check_moe(
        _cuda_randn(2, 16),
        w_tiny,
        ids_bigk,
        torch.full((2, 513), 1.0 / 513.0, device="cuda", dtype=_BF16),
    )


@REQUIRE_MOE_GPU
def test_gpu_small_batch_splitk_with_misses() -> None:
    torch.manual_seed(1026)
    # 3 slots, rows=3, top_k=2 -> avg_m=2 <= max_avg_m and duplicate hits 24 >= 24 (batched=True).
    w = _int8_weights(3, 16384, 512, gs=256, seed=1027)
    slot_map = _cuda_ids([1, -1, 0, 2])
    ids_base = _cuda_ids([[0, 1], [1, 2], [3, 0], [1, 1]])
    wts_base = _cuda_wts([[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.5, 0.5]])
    for rows in (3, 16):
        rep = (rows + 3) // 4
        _, launches = _check_moe(
            _cuda_randn(rows, 16384),
            w,
            ids_base.repeat(rep, 1)[:rows],
            wts_base.repeat(rep, 1)[:rows],
            expert_to_slot=slot_map,
            active_slots_hint=3,
            capture_launches=True,
        )
        if (rdna4_available() or sm80_plus_available()) and rows <= 3:
            assert _GEMV_KERNEL in launches
            assert "moe_bucket_tokens_kernel" in launches
        else:
            assert _GROUPED_GEMM_KERNEL in launches

    if rdna4_available() or sm80_plus_available():
        w_narrow = _int8_weights(3, 16384, 64, gs=64, activation_fn="gelu_tanh", seed=1028)
        _, launches2 = _check_moe(
            _cuda_randn(3, 16384),
            w_narrow,
            ids_base[:3],
            wts_base[:3],
            expert_to_slot=slot_map,
            active_slots_hint=3,
            capture_launches=True,
        )
        assert _GEMV_KERNEL in launches2
        assert "moe_bucket_tokens_kernel" in launches2
        assert _SPLITK_REDUCE_KERNEL not in launches2


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    ("hidden_size", "intermediate_size", "group_size"), [(128, 80, 16), (256, 192, 64)]
)
@pytest.mark.parametrize(
    ("activation_fn", "up_first"), [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)]
)
def test_gpu_small_batch_int8_unaligned_tails(
    hidden_size: int,
    intermediate_size: int,
    group_size: int,
    activation_fn: ActivationKind,
    up_first: bool,
) -> None:
    torch.manual_seed(780 + intermediate_size + int(up_first))
    w = _int8_weights(
        3,
        hidden_size,
        intermediate_size,
        gs=group_size,
        activation_fn=activation_fn,
        up_first=up_first,
        seed=781 + intermediate_size,
    )
    for rows in (4, 8):
        _check_rand_moe(w, rows)


@REQUIRE_MOE_GPU
def test_gpu_small_batch_compile_dynamic() -> None:
    torch.manual_seed(784)
    w = _int8_weights(4, 256, 256, seed=794)
    slot_map = _cuda_ids([2, -1, 0, 3])

    def run_closure(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        return call_moe(inp, w, r_ids, r_wts, expert_to_slot=slot_map)

    def run_arg(
        inp: torch.Tensor,
        w_in: MoEFixture,
        r_ids: torch.Tensor,
        r_wts: torch.Tensor,
        s: torch.Tensor,
    ) -> torch.Tensor:
        return call_moe(inp, w_in, r_ids, r_wts, expert_to_slot=s)

    def run_extras(
        inp: torch.Tensor,
        r_ids: torch.Tensor,
        r_wts: torch.Tensor,
        out_buf: torch.Tensor,
        hint: int,
    ) -> torch.Tensor:
        return call_moe(
            prep_moe(inp, w),
            w,
            r_ids,
            r_wts,
            expert_to_slot=slot_map,
            out=out_buf,
            accumulate=True,
            active_slots_hint=hint,
        )

    torch._dynamo.reset()
    try:
        ctr_closure, ctr_arg = (
            CompileCounterWithBackend("inductor"),
            CompileCounterWithBackend("inductor"),
        )
        comp_closure = torch.compile(run_closure, fullgraph=True, dynamic=True, backend=ctr_closure)
        comp_arg = torch.compile(run_arg, fullgraph=True, dynamic=True, backend=ctr_arg)
        comp_extras = torch.compile(run_extras, fullgraph=True, dynamic=True)
        with torch.inference_mode():
            for rows in (3, 7, 13, 16, 1):
                x_d, ids_d, wts_d = _rand_batch(rows, 256, 4)
                eager = run_closure(x_d, ids_d, wts_d)
                torch.testing.assert_close(
                    comp_closure(x_d, ids_d, wts_d), eager, rtol=1e-2, atol=1e-2
                )
                torch.testing.assert_close(
                    comp_arg(x_d, w, ids_d, wts_d, slot_map), eager, rtol=1e-2, atol=1e-2
                )
                if rows == 16:
                    assert (ctr_closure.frame_count, ctr_arg.frame_count) == (1, 1)
                if rows != 13:
                    out_e = torch.ones_like(x_d)
                    out_c = out_e.clone()
                    run_extras(x_d, ids_d, wts_d, out_e, 2)
                    comp_extras(x_d, ids_d, wts_d, out_c, 2)
                    torch.testing.assert_close(out_c, out_e, rtol=1e-2, atol=1e-2)

            x_bad, ids_bad, wts_bad = _rand_batch(3, 256, 4)
            out_bad = torch.ones_like(x_bad)
            for bad_hint in (0, -1, True):
                with pytest.raises((TypeError, ValueError, torch._dynamo.exc.TorchDynamoException)):
                    comp_extras(x_bad, ids_bad, wts_bad, out_bad, bad_hint)
    finally:
        torch._dynamo.reset()


def _select_m1_grid_y_splitk_shape(num_sms: int) -> tuple[int, int, int, int, int]:
    if rdna4_available() or sm80_plus_available():
        return 2, 4096, 64, 64, min((4 * num_sms) // (2 * (128 // 4)), 8)
    slots, hidden, inter, gs = (
        (4, 2048, 512, 256)
        if num_sms >= 128
        else ((4, 4096, 256, 256) if num_sms >= 64 else (4, 8192, 128, 128))
    )
    return slots, hidden, inter, gs, min(num_sms // (slots * ((2 * inter) // 64)), 16)


def _assert_m1_grid_y_splitk(ids: torch.Tensor, wts: torch.Tensor, top_k: int) -> None:
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    if num_sms < 32:
        return
    sk_slots, sk_h, sk_i, sk_g, est_sk = _select_m1_grid_y_splitk_shape(num_sms)
    w_sk, x_sk = _int8_weights(sk_slots, sk_h, sk_i, gs=sk_g, seed=1006), _cuda_randn(1, sk_h)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    actual_sk, launches_sk = record_triton_launches(
        lambda: call_moe(x_sk, w_sk, ids, wts, active_slots_hint=sk_slots)
    )
    torch.cuda.synchronize()
    assert _GEMV_KERNEL in launches_sk
    assert _SPLITK_REDUCE_KERNEL not in launches_sk
    assert _ACT_QUANT_KERNEL in launches_sk
    assert (
        torch.cuda.max_memory_allocated() - baseline
        < max(2, est_sk) * top_k * (2 * sk_i) * 4 + top_k * sk_h * 4
    )
    assert_matches_reference(
        actual_sk,
        independent_moe_oracle(x_sk, w_sk, ids, wts),
        weight_format="convrot_int8",
        dtype=_BF16,
    )


@REQUIRE_MOE_GPU
def test_gpu_m1_top_k_exceeds_cuda_grid_y_limit() -> None:
    torch.manual_seed(1001)
    exp_tr_gemv = (
        "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel"
        if sm80_plus_available()
        else (
            "moe_trellis_int8_dot4_gemv_amd_kernel" if rdna4_available() else _GROUPED_GEMM_KERNEL
        )
    )
    exp_tr_wide = (
        "moe_trellis_int8_dot4_up_lds_amd_kernel"
        if rdna4_available() and not sm80_plus_available()
        else exp_tr_gemv
    )
    formats: list[tuple[MoEFormat, int, int, int, str]] = [
        ("convrot_trellis", 64, 256, 256, exp_tr_gemv),
        ("convrot_trellis", 64, 2048, 256, exp_tr_wide),
    ]
    if MOE_GPU_AVAILABLE:
        formats.append(("convrot_int8", 64, 64, 64, _GEMV_KERNEL))

    top_k = 70_000
    hit_cols = _cuda_ids([0, 35_000, 69_999])
    ids = torch.full((1, top_k), -1, device="cuda", dtype=_INT64)
    ids[0, hit_cols] = _cuda_ids([0, 1, 0])
    wts = torch.zeros((1, top_k), device="cuda", dtype=_BF16)
    wts[0, hit_cols] = _cuda_wts([0.3, 0.5, 0.2])

    for fmt, gs, hidden, inter, exp_kernel in formats:
        w = make_moe_weights(
            2,
            hidden,
            inter,
            weight_format=fmt,
            group_size=gs,
            dtype=_BF16,
            device="cuda",
            seed=1002 + hidden + inter + gs,
        )
        x = _cuda_randn(1, hidden)
        actual, launches = record_triton_launches(
            lambda x=x, w=w: call_moe(x, w, ids, wts, active_slots_hint=2)
        )
        assert exp_kernel in launches
        assert _ACT_QUANT_KERNEL in launches
        if rdna4_available() and fmt == "convrot_trellis":
            assert "moe_trellis_int8_dot4_down_fused_coop_amd_kernel" in launches
        elif sm80_plus_available() and fmt == "convrot_trellis":
            assert "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel" in launches
        elif (rdna4_available() or sm80_plus_available()) and fmt == "convrot_int8":
            assert _DOWN_FUSED_KERNEL in launches
        else:
            assert _WEIGHTED_REDUCE_KERNEL in launches
        if fmt == "convrot_trellis":
            assert_trellis_decode_matches_oracle(actual, x, w, ids, wts)
        else:
            assert_matches_reference(
                actual, independent_moe_oracle(x, w, ids, wts), weight_format=fmt, dtype=_BF16
            )
        del w, x, actual

    if MOE_GPU_AVAILABLE:
        w_i8, x_two = _int8_weights(2, 2048, 512, seed=1005), _cuda_randn(2, 2048)
        _, launches_two = _check_moe(
            x_two,
            w_i8,
            ids.repeat(2, 1),
            wts.repeat(2, 1),
            active_slots_hint=2,
            use_oracle=True,
            capture_launches=True,
        )
        assert _GEMV_KERNEL in launches_two
        assert _DOWN_FUSED_KERNEL in launches_two
        del w_i8, x_two
        _assert_m1_grid_y_splitk(ids, wts, top_k)


@REQUIRE_MOE_GPU
def test_gpu_int8_wide_split_i_misses_trellis_compile_and_cuda_graph() -> None:
    torch.manual_seed(1300)
    # 1) Wide I=6144 exercises split-I (num_pairs <= 128) and 2-pass fallback (> 128).
    for up_first in (False, True):
        w_wide = _int8_weights(
            2,
            256,
            6144,
            activation_fn="swiglu",
            up_first=up_first,
            gate_bound=1.5,
            up_bound=2.0,
            seed=1301 + int(up_first),
        )
        for rows in (1, 4, 32, 65):
            _, launches_w = _check_rand_moe(
                w_wide, rows, scale=3.5, uniform_w=0.5, capture_launches=True
            )
            assert _ACT_QUANT_KERNEL in launches_w
            assert (_SPLIT_QUANT_KERNEL in launches_w) == (rows * 2 <= 128)
            assert "convrot_int8_rotate_quantize_rows_kernel" not in launches_w[1:]

    # 2) Missed slots + accumulate safety on split-K (H=4096) and partial-tail split-I (I=4608).
    slot_map = _cuda_ids([0, -1, 1])
    w_sk = _int8_weights(
        2,
        4096,
        512,
        activation_fn="swiglu",
        up_first=False,
        gate_bound=2.0,
        up_bound=2.0,
        seed=1310,
    )
    _assert_miss_and_accumulate_parity(w_sk, (1, 4, 24), slot_map=slot_map, init_fill=1.5)
    w_tail = _int8_weights(2, 256, 4608, activation_fn="swiglu", up_first=False, seed=1305)
    _assert_miss_and_accumulate_parity(
        w_tail, (1, 4, 24), slot_map=slot_map, init_fill=1.25, require_split_quant=True
    )

    # 3) Dynamic single-frame compile & CUDA graph replay on clamped SwiGLU & partial-tail split-I.
    w_cg = _int8_weights(
        3, 256, 256, activation_fn="swiglu", up_first=False, gate_bound=1.5, up_bound=2.5, seed=1320
    )
    torch._dynamo.reset()
    try:
        counter = CompileCounter()
        compiled_gpu = torch.compile(
            lambda inp, inp_ids, inp_wts: call_moe(inp, w_cg, inp_ids, inp_wts),
            backend=counter,
            fullgraph=True,
            dynamic=True,
        )
        for rows in (5, 7, 24):
            xg, ig, wg = _rand_batch(rows, 256, 3, scale=2.5, uniform_w=0.5)
            assert_matches_reference(
                compiled_gpu(xg, ig, wg),
                reference_for_weights(xg, w_cg, ig, wg),
                weight_format="convrot_int8",
                dtype=_BF16,
            )
        assert counter.frame_count == 1
    finally:
        torch._dynamo.reset()

    _assert_simple_cuda_graph_parity(w_cg, (1, 24))
    _assert_simple_cuda_graph_parity(w_tail, (1, 24))

    if rdna4_available() or sm80_plus_available():
        w_tr = make_trellis_moe_weights(
            2,
            576,
            4608,
            group_size=64,
            activation_fn="swiglu",
            up_first=False,
            dtype=_BF16,
            device="cuda",
            seed=1306,
        )
        int8_equiv = decode_trellis_moe_weights_to_int8(w_tr)
        for rows in (1, 24):
            _, launches_tr = _check_rand_moe(
                w_tr, rows, scale=2.0, uniform_w=0.5, capture_launches=True, ref_weights=int8_equiv
            )
            assert _SPLIT_QUANT_KERNEL in launches_tr


@REQUIRE_SM80_GPU
def test_gpu_nvidia_int8_dp4a_gemv_tails_misses_and_slabs() -> None:
    """Exercise NVIDIA SM80+ INT8 dp4a GEMV tails, dtypes, misses, and outer-strided slabs."""
    torch.manual_seed(1501)
    for idx, (hidden, inter, gs, dtype) in enumerate(
        (
            (2048, 768, 64, _BF16),
            (512, 512, 64, _FP16),
            (256, 256, 64, _FP32),
            (272, 272, 16, _BF16),
            (144, 112, 16, _BF16),
        )
    ):
        w = _int8_weights(4, hidden, inter, gs=gs, dtype=dtype, seed=1510 + idx)
        for rows in (1, 4, 8):
            _, launches = _check_rand_moe(w, rows, scale=0.25, capture_launches=True)
            assert _GEMV_KERNEL in launches
            if rows == 1:
                assert _DOWN_FUSED_KERNEL in launches
            else:
                assert launches.count(_GEMV_KERNEL) == 2

    w_miss, x_m1 = _int8_weights(4, 256, 768, seed=1530), _cuda_randn(1, 256, scale=0.25)
    slot_map = _cuda_ids([2, -1, 0, -1])
    backing = torch.full((1, 272), float("nan"), device="cuda", dtype=_BF16)
    out_view = backing[:, :256]
    out_view.fill_(-0.0)
    miss_ids = _cuda_ids([[1, 3, -1, 99]])
    miss_wts = torch.full((1, 4), float("nan"), device="cuda", dtype=_BF16)
    _, miss_launches = record_triton_launches(
        lambda: call_moe(
            x_m1, w_miss, miss_ids, miss_wts, expert_to_slot=slot_map, out=out_view, accumulate=True
        )
    )
    assert _DOWN_FUSED_KERNEL in miss_launches
    assert torch.signbit(out_view).all()
    assert (out_view == 0).all()
    assert torch.isnan(backing[:, 256:]).all()

    ids_part, wts_part = (
        _cuda_ids([[0, 1, 2, 3]]),
        _cuda_wts([[0.6, float("nan"), 0.4, float("nan")]]),
    )
    out_view.fill_(0.5)
    exp_part = reference_for_weights(
        x_m1,
        w_miss,
        ids_part,
        wts_part,
        expert_to_slot=slot_map,
        out=out_view.clone(),
        accumulate=True,
    )
    call_moe(
        x_m1, w_miss, ids_part, wts_part, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    assert torch.isnan(backing[:, 256:]).all()
    assert_matches_reference(out_view, exp_part, weight_format="convrot_int8", dtype=_BF16)

    assert w_miss.gate_up_scale is not None
    assert w_miss.down_scale is not None
    ids_hit, wts_hit = _cuda_ids([[0, 2]]), _cuda_wts([[0.6, 0.4]])
    expected = call_moe(x_m1, w_miss, ids_hit, wts_hit)
    for pad_elems in (16, 8, 4):
        w_strided = MoEFixture.from_quantized(
            _make_padded_slot_slab(w_miss.gate_up_qdata, pad_elems),
            w_miss.gate_up_scale,
            _make_padded_slot_slab(w_miss.down_qdata, pad_elems),
            w_miss.down_scale,
            logical_dtype=_BF16,
            group_size=64,
            activation_fn="swiglu",
        )
        out_s, s_launches = record_triton_launches(
            lambda w_s=w_strided: call_moe(x_m1, w_s, ids_hit, wts_hit)
        )
        assert _GEMV_KERNEL in s_launches
        assert _DOWN_FUSED_KERNEL in s_launches
        assert torch.equal(out_s, expected)

    w_unaligned = MoEFixture.from_quantized(
        _make_padded_slot_slab(w_miss.gate_up_qdata, 1),
        w_miss.gate_up_scale,
        w_miss.down_qdata,
        w_miss.down_scale,
        logical_dtype=_BF16,
        group_size=64,
        activation_fn="swiglu",
    )
    _, u_launches = _check_moe(x_m1, w_unaligned, ids_hit, wts_hit, capture_launches=True)
    assert u_launches.count(_GROUPED_GEMM_KERNEL) == 2
    assert _GEMV_KERNEL not in u_launches


@REQUIRE_SM80_GPU
def test_gpu_nvidia_int8_dp4a_gemv_regimes_splitk_and_compile() -> None:
    """Verify down Split-K, sparse prefill vs Tensor-Core cutoff, and dynamic torch.compile."""
    torch.manual_seed(1535)
    if torch.cuda.get_device_properties(0).multi_processor_count >= 16:
        w_dn_sk = _int8_weights(2, 64, 16384, seed=1535)
        _, dn_launches = _check_moe(
            _cuda_randn(1, 64, scale=0.25),
            w_dn_sk,
            _cuda_ids([[0, 1]]),
            _cuda_wts([[0.6, 0.4]]),
            active_slots_hint=1,
            capture_launches=True,
        )
        assert dn_launches.count(_GEMV_KERNEL) == 2
        assert _DOWN_FUSED_KERNEL not in dn_launches
        assert _WEIGHTED_REDUCE_KERNEL in dn_launches

    w_reg = _int8_weights(16, 512, 768, seed=1540)
    batches = {
        rows: (
            _cuda_randn(rows, 512, scale=0.25),
            (torch.arange(rows * 2, device="cuda", dtype=_INT64) % 16).view(rows, 2),
            torch.full((rows, 2), 0.5, device="cuda", dtype=_BF16),
        )
        for rows in (1, 4, 16, 32, 64, 128, 256, 512)
    }
    eager_outs: dict[int, torch.Tensor] = {}
    for rows, (xb, idsb, wtsb) in batches.items():
        out_b, launches_b = _check_moe(xb, w_reg, idsb, wtsb, capture_launches=True)
        eager_outs[rows] = out_b
        if rows <= 4:
            assert _GEMV_KERNEL in launches_b
            assert _DOWN_FUSED_KERNEL in launches_b
        elif rows <= 32:
            assert launches_b.count(_GEMV_KERNEL) == 2
            assert _GROUPED_GEMM_KERNEL not in launches_b
        else:
            assert launches_b.count(_GROUPED_GEMM_KERNEL) == 2
            assert _GEMV_KERNEL not in launches_b

    for extra_dtype in (_FP16, _FP32):
        w_e = _int8_weights(4, 256, 256, dtype=extra_dtype, seed=1550 + extra_dtype.itemsize)
        _, extra_launches = _check_moe(
            _cuda_randn(128, 256, dtype=extra_dtype, scale=0.25),
            w_e,
            (torch.arange(256, device="cuda", dtype=_INT64) % 4).view(128, 2),
            torch.full((128, 2), 0.5, device="cuda", dtype=extra_dtype),
            capture_launches=True,
        )
        assert extra_launches.count(_GROUPED_GEMM_KERNEL) == 2

    torch._dynamo.reset()
    try:
        counter = CompileCounterWithBackend("inductor")
        compiled_fn = torch.compile(
            lambda inp, r_ids, r_wts: call_moe(inp, w_reg, r_ids, r_wts),
            fullgraph=True,
            dynamic=True,
            backend=counter,
        )
        with torch.inference_mode():
            for rows in (4, 16, 32, 64, 128, 256, 512):
                assert torch.equal(compiled_fn(*batches[rows]), eager_outs[rows])
            assert counter.frame_count == 1
            assert torch.equal(compiled_fn(*batches[1]), eager_outs[1])
    finally:
        torch._dynamo.reset()
