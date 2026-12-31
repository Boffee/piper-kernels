"""GPU prefill and multi-format feature tests (SwiGLU, opcheck, strided slabs, reduce) for MoE."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch
from _accelerators import rdna4_available, sm80_plus_available
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounter
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels.ops import Activation, GraphWorkspace, moe_ffn

from ._helpers import (
    MOE_GPU_AVAILABLE,
    REQUIRE_CUDA_GPU,
    REQUIRE_MOE_GPU,
    REQUIRE_MULTI_MOE_GPU,
    ActivationKind,
    AllMoEFormat,
    MoEFixture,
    MoEFormat,
    assert_compile_dynamic,
    assert_graph_replay,
    assert_matches_reference,
    assert_moe_cuda_graph_patterns,
    call_moe,
    const_wts,
    cuda_i64,
    decode_trellis_moe_weights_to_int8,
    make_dense_weights,
    make_moe_weights,
    make_trellis_weights,
    prep_moe,
    rand_wts,
    rand_x,
    randint_ids,
    reference_for_weights,
    run_moe_and_record,
    softmax_wts,
    wrap_in_interleaved_slab,
)

pytestmark = pytest.mark.gpu

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32


def _make_int8(
    slots: int,
    hidden: int,
    inter: int,
    *,
    gs: int = 64,
    device: str | torch.device = "cuda",
    **kw: Any,
) -> MoEFixture:
    return make_moe_weights(
        slots, hidden, inter, weight_format="convrot_int8", group_size=gs, device=device, **kw
    )


def _batch(
    rows: int,
    hidden: int,
    experts: int,
    top_k: int = 2,
    *,
    dtype: torch.dtype = _BF16,
    scale: float = 1.0,
    softmax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    wts = softmax_wts(rows, top_k, dtype) if softmax else rand_wts(rows, top_k, dtype)
    return rand_x(rows, hidden, dtype, scale=scale), randint_ids(rows, top_k, experts), wts


def _check_ref(
    actual: torch.Tensor,
    x: torch.Tensor,
    w: MoEFixture,
    ids: torch.Tensor,
    wts: torch.Tensor,
    *,
    fmt: AllMoEFormat = "convrot_int8",
    **ref_kw: Any,
) -> None:
    expected = reference_for_weights(x, w, ids, wts, **ref_kw)
    assert_matches_reference(actual, expected, weight_format=fmt, dtype=x.dtype)


def _opcheck_moe(
    base_args: tuple[Any, ...], kwargs: dict[str, Any], *, out_like: torch.Tensor | None = None
) -> None:
    res = torch.library.opcheck(torch.ops.piper_kernels.moe_ffn.default, base_args, kwargs)
    assert set(res.values()) == {"SUCCESS"}
    if out_like is not None:
        res_in = torch.library.opcheck(
            torch.ops.piper_kernels.moe_ffn_.default,
            (*base_args, torch.zeros_like(out_like)),
            {**kwargs, "accumulate": True},
        )
        assert set(res_in.values()) == {"SUCCESS"}


def _assert_prefill_launch_counts(launches: list[str]) -> None:
    for k_name in (
        "moe_prefill_bucket_count_kernel",
        "moe_prefill_bucket_scatter_kernel",
        "moe_m1_weighted_reduce_kernel",
    ):
        assert launches.count(k_name) == 1
    assert launches.count("moe_int8_grouped_gemm_kernel") == 2
    assert "moe_int8_gemv_kernel" not in launches


@REQUIRE_MOE_GPU
def test_gpu_prefill_matches_reference() -> None:
    torch.manual_seed(864)
    # 1. Dense regime (avg_m >= 20 > 16) across activations/dtypes, plus FP32.
    dense_cases: tuple[tuple[int, int, ActivationKind, bool, torch.dtype, int], ...] = (
        *(
            (2, 24, act, uf, dt, 874 + int(uf))
            for act, uf in (("swiglu", False), ("swiglu", True), ("gelu_tanh", False))
            for dt in (_FP16, _BF16)
        ),
        (2, 20, "swiglu", False, _FP32, 894),
    )
    for slots, rows, act_fn, up_first, dtype, seed in dense_cases:
        w = _make_int8(
            slots, 256, 256, activation_fn=act_fn, up_first=up_first, dtype=dtype, seed=seed
        )
        x, ids, wts = _batch(rows, 256, slots, dtype=dtype)
        _check_ref(call_moe(x, w, ids, wts), x, w, ids, wts)

    # 2. Sparse regime (avg_m = 9 <= 16) + 3-D [B, T, H] int32 routing + active_slots_hint.
    w_sp = _make_int8(8, 256, 256, seed=884)
    x_sp, ids_sp, wts_sp = _batch(36, 256, 8)
    _check_ref(call_moe(x_sp, w_sp, ids_sp, wts_sp), x_sp, w_sp, ids_sp, wts_sp)

    x_3d, wts_3d = x_sp.view(3, 12, 256), wts_sp.view(3, 12, 2)
    ids_32 = torch.randint(0, 10, (3, 12, 2), device="cuda", dtype=torch.int32)
    slot_map_32 = torch.tensor([3, -1, 0, 5, -1, 2, 7, 1, 4, 6], device="cuda", dtype=torch.int32)
    res_3d = call_moe(x_3d, w_sp, ids_32, wts_3d, expert_to_slot=slot_map_32, active_slots_hint=4)
    assert res_3d.shape == (3, 12, 256)
    _check_ref(res_3d, x_3d, w_sp, ids_32, wts_3d, expert_to_slot=slot_map_32)


@REQUIRE_MOE_GPU
def test_gpu_prefill_skew_tails_waves_and_launches() -> None:
    torch.manual_seed(914)
    w = _make_int8(3, 256, 256, seed=919)

    # 1. Single-slot heavy skew (> block_m hits on one slot) + duplicate topk_ids + launches.
    x_skew = rand_x(72, 256, scale=1.0)
    ids_skew = torch.ones((72, 2), device="cuda", dtype=torch.int64)
    wts_skew, skew_map = rand_wts(72, 2), cuda_i64([1, 2, 0])
    actual_skew, launches = run_moe_and_record(
        x_skew, w, ids_skew, wts_skew, expert_to_slot=skew_map
    )
    _assert_prefill_launch_counts(launches)
    _check_ref(actual_skew, x_skew, w, ids_skew, wts_skew, expert_to_slot=skew_map)

    # 2. Mixed hit / all-miss rows preserving -0.0 and padded NaN guard columns + two-wave out=x.
    backing = torch.full((24, 272), float("nan"), device="cuda", dtype=_BF16)
    out_view = backing[:, :256]
    out_view.fill_(-0.0)
    slot_map = cuda_i64([2, -1, 0, -1])
    x_mix, ids_mix, wts_mix = _batch(24, 256, 4, top_k=3)
    ids_mix[1::3] = cuda_i64([1, 3, 99])
    ids_mix[2::6] = cuda_i64([-1, 1, -2])
    expected_mix = reference_for_weights(
        x_mix, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    actual_mix = call_moe(
        x_mix, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    assert actual_mix is out_view
    assert torch.isnan(backing[:, 256:]).all()
    all_miss = [r for r in range(24) if r % 3 == 1 or r % 6 == 2]
    hit_rows = [r for r in range(24) if r not in all_miss]
    assert torch.signbit(actual_mix[all_miss]).all()
    assert_matches_reference(
        actual_mix[hit_rows], expected_mix[hit_rows], weight_format="convrot_int8", dtype=_BF16
    )

    x_wave = x_mix.clone()
    prep = prep_moe(x_wave, w)
    slot_w0, slot_w1 = cuda_i64([0, -1, 1, -1]), cuda_i64([-1, 0, -1, 2])
    exp_w0 = reference_for_weights(
        x_wave, w, ids_mix, wts_mix, expert_to_slot=slot_w0, out=x_wave, accumulate=True
    )
    exp_w1 = reference_for_weights(
        x_wave,
        w,
        ids_mix,
        wts_mix,
        expert_to_slot=slot_w1,
        prepared=prep,
        out=exp_w0,
        accumulate=True,
    )
    call_moe(prep, w, ids_mix, wts_mix, expert_to_slot=slot_w0, out=x_wave, accumulate=True)
    assert (
        call_moe(prep, w, ids_mix, wts_mix, expert_to_slot=slot_w1, out=x_wave, accumulate=True)
        is x_wave
    )
    assert_matches_reference(x_wave, exp_w1, weight_format="convrot_int8", dtype=_BF16)

    x_alias = x_mix.clone()
    exp_alias = reference_for_weights(
        x_alias, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=x_alias, accumulate=True
    )
    assert (
        call_moe(
            x_alias, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=x_alias, accumulate=True
        )
        is x_alias
    )
    assert_matches_reference(x_alias, exp_alias, weight_format="convrot_int8", dtype=_BF16)

    # 3. Unaligned N/K tails at M=32 (group_size=16).
    for h_tail, i_tail in ((80, 80), (144, 112)):
        w_tail = _make_int8(2, h_tail, i_tail, gs=16, seed=870 + h_tail)
        x_t, ids_t, wts_t = _batch(32, h_tail, 2)
        _check_ref(call_moe(x_t, w_tail, ids_t, wts_t), x_t, w_tail, ids_t, wts_t)


@REQUIRE_MOE_GPU
def test_gpu_prefill_multichunk() -> None:
    # Natural multi-chunk prefill (M=600, top_k=64, H=4096, I=1024 exceeds 512 MiB workspace).
    torch.manual_seed(1146)
    w_mc = _make_int8(2, 4096, 1024, gs=256, seed=1146)
    x_mc, ids_mc = rand_x(600, 4096, scale=1.0), randint_ids(600, 64, 2)
    ids_mc[186] = -1
    ids_mc[550] = -1
    wts_mc = const_wts(600, 64, 1.0 / 64.0)
    backing = torch.full((600, 4112), float("nan"), device="cuda", dtype=_BF16)
    out_mc = backing[:, :4096]
    out_mc.fill_(0.25)
    res_mc, launches = run_moe_and_record(x_mc, w_mc, ids_mc, wts_mc, out=out_mc, accumulate=True)
    assert res_mc is out_mc
    assert torch.isnan(backing[:, 4096:]).all()
    assert torch.all(res_mc[186] == 0.25)
    assert torch.all(res_mc[550] == 0.25)
    assert launches.count("moe_prefill_bucket_count_kernel") >= 2
    assert launches.count("moe_m1_weighted_reduce_kernel") >= 2

    sample = [0, 185, 480, 549, 599]
    _check_ref(
        res_mc[sample],
        x_mc[sample],
        w_mc,
        ids_mc[sample],
        wts_mc[sample],
        out=torch.full((len(sample), 4096), 0.25, dtype=_BF16),
        accumulate=True,
    )


@REQUIRE_MOE_GPU
def test_gpu_prefill_cuda_graph_replay() -> None:
    torch.manual_seed(964)
    w = _make_int8(4, 256, 256, seed=969)
    assert_moe_cuda_graph_patterns(
        64,
        256,
        lambda xb, ib, wb, sm, ob: call_moe(
            xb, w, ib, wb, expert_to_slot=sm, out=ob, accumulate=True
        ),
        lambda act, exp: assert_matches_reference(
            act, exp, weight_format="convrot_int8", dtype=_BF16
        ),
        expected_fn=lambda xb, ib, wb, sm, ob: reference_for_weights(
            xb, w, ib, wb, expert_to_slot=sm, out=ob, accumulate=True
        ),
    )


@REQUIRE_MOE_GPU
def test_gpu_prefill_compile_dynamic_all_regimes() -> None:
    torch.manual_seed(984)
    weights = _make_int8(4, 256, 256, seed=989)
    slot_map = cuda_i64([2, -1, 0, 3])

    def run_fn(inp, r_ids, r_wts, out_buf, hint: int) -> torch.Tensor:
        return call_moe(
            prep_moe(inp, weights),
            weights,
            r_ids,
            r_wts,
            expert_to_slot=slot_map,
            out=out_buf,
            accumulate=True,
            active_slots_hint=hint,
        )

    def _make_inputs(rows: int):
        x, ids, wts = _batch(rows, 256, 4)
        return x, ids, wts, torch.ones_like(x), 2

    # Exclude rows=1 from frame_count == 1 (PyTorch Dynamo's 0/1 static specialization).
    assert_compile_dynamic(
        run_fn,
        frame_rows=(3, 8, 32, 128),
        extra_rows=(1,),
        make_inputs=_make_inputs,
        exact=False,
        rtol=1e-2,
        atol=1e-2,
        inplace_arg=3,
    )


@REQUIRE_MULTI_MOE_GPU
def test_gpu_prefill_noncurrent_device() -> None:
    torch.manual_seed(950)
    with torch.cuda.device(0):
        dev1 = torch.device("cuda", 1)
        x_d1 = torch.randn((32, 256), device=dev1, dtype=_BF16)
        ids_d1 = torch.randint(0, 2, (32, 2), device=dev1, dtype=torch.int64)
        wts_d1 = (torch.rand((32, 2), device=dev1, dtype=_BF16) + 0.1).to(_BF16)
        w_d1 = _make_int8(2, 256, 256, device=dev1, seed=1014)
        prepared = prep_moe(x_d1, w_d1)
        assert torch.cuda.current_device() == 0
        assert prepared.data.device == dev1
        actual = call_moe(prepared, w_d1, ids_d1, wts_d1)
        assert torch.cuda.current_device() == 0
        assert actual.device == dev1
        _check_ref(actual, x_d1, w_d1, ids_d1, wts_d1)


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [("unquantized", 0), ("convrot_int8", 64), ("convrot_trellis", 64)],
)
@pytest.mark.parametrize("rows", [1, 4, 64])
@pytest.mark.parametrize("up_first", [False, True])
def test_gpu_parameterized_swiglu_moe_parity_all_formats_and_regimes(
    weight_format: AllMoEFormat, group_size: int, rows: int, up_first: bool
) -> None:
    torch.manual_seed(1750 + rows + group_size + int(up_first))
    base_weights = make_moe_weights(
        3,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        up_first=up_first,
        device="cuda",
        seed=1760 + rows + int(up_first),
    )
    x, ids, wts = _batch(rows, 256, 3, scale=3.0, softmax=True)
    trellis_as_int8 = weight_format == "convrot_trellis" and (
        rows >= 17 or rdna4_available() or sm80_plus_available()
    )

    def _check(w: MoEFixture) -> torch.Tensor:
        actual = call_moe(x, w, ids, wts)
        ref_w = decode_trellis_moe_weights_to_int8(w) if trellis_as_int8 else w
        _check_ref(
            actual, x, ref_w, ids, wts, fmt="convrot_int8" if trellis_as_int8 else weight_format
        )
        return actual

    # Cover tight asymmetric clamp, GPT-OSS full, gate-only bound, and affine-only variants.
    w_clamped = replace(base_weights, gate_bound=0.75, up_bound=1.25)
    w_gpt_oss = replace(base_weights, gate_bound=7.0, up_bound=7.0, gate_alpha=1.702, up_bias=1.0)
    actual_clamped = _check(w_clamped)
    actual_gpt_oss = _check(w_gpt_oss)
    _check(replace(base_weights, gate_bound=7.0))
    _check(replace(base_weights, gate_alpha=1.5, up_bias=0.5))

    out_plain = call_moe(x, base_weights, ids, wts)
    for actual_var, w_var in ((actual_clamped, w_clamped), (actual_gpt_oss, w_gpt_oss)):
        assert float((actual_var.float() - out_plain.float()).abs().max()) > 0.5
        torch.testing.assert_close(
            call_moe(prep_moe(x, w_var), w_var, ids, wts), actual_var, rtol=1e-3, atol=1e-3
        )


@REQUIRE_MOE_GPU
def test_gpu_moe_custom_ops_pass_opcheck() -> None:
    w = _make_int8(3, 64, 64, gs=16, gate_bound=3.0, up_bound=4.0, seed=1330)
    x = rand_x(3, 64, scale=1.0)
    ids = torch.tensor([[0, 1], [1, 2], [2, 0]], device="cuda", dtype=torch.int32)
    wts = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]], device="cuda", dtype=_FP32)
    w_args = (w.gate_up_qdata, w.gate_up_scale, w.down_qdata, w.down_scale)
    full_kw: dict[str, Any] = {
        "group_size": w.group_size,
        "activation": "swiglu",
        "up_first": False,
        "active_slots_hint": 2,
        "act_params": [3.0, 4.0, 1.0, 0.0],
    }
    for kwargs in ({"group_size": w.group_size}, full_kw):
        _opcheck_moe((x, ids, wts, *w_args), kwargs, out_like=x)

    prep_int8 = prep_moe(x, w)
    assert prep_int8.scale is not None
    _opcheck_moe(
        (prep_int8.data, ids, wts, *w_args),
        {**full_kw, "prepared_scale": prep_int8.scale, "logical_dtype": x.dtype},
        out_like=x,
    )


@REQUIRE_MOE_GPU
def test_gpu_stride0_slab_parity_all_formats_and_cudagraph() -> None:
    torch.manual_seed(1420)
    slot_map = cuda_i64([0, -1, 1, 2, -1, 3, 4, 5])
    gu_hp, dn_hp = make_dense_weights(6, 128, 64, dtype=_BF16, device="cuda", seed=1421)
    cases: tuple[tuple[str, MoEFixture], ...] = (
        ("int8", MoEFixture.from_hp(gu_hp, dn_hp, weight_format="convrot_int8", group_size=64)),
        ("trellis_var1d_slab", make_trellis_weights(6, 128, 64, up_bs=64, seed=1423)),
        (
            "trellis_fallback_bs32",
            make_trellis_weights(6, 96, 96, group_size=16, up_bs=32, seed=1425),
        ),
    )

    for label, w_contig in cases:
        _slab, w_slab = wrap_in_interleaved_slab(w_contig)
        h_dim = w_contig.hidden_size
        for rows in (1, 4, 40):
            x, ids, wts = _batch(rows, h_dim, slot_map.shape[0], softmax=True)
            assert torch.equal(
                call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map),
                call_moe(x, w_slab, ids, wts, expert_to_slot=slot_map),
            ), f"slab parity mismatch for {label} rows={rows}"
            out_c = rand_x(rows, h_dim, scale=1.0)
            out_s = out_c.clone()
            call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map, out=out_c, accumulate=True)
            call_moe(x, w_slab, ids, wts, expert_to_slot=slot_map, out=out_s, accumulate=True)
            assert torch.equal(out_c, out_s), f"slab accumulate mismatch for {label} rows={rows}"

        if label in ("int8", "trellis_var1d_slab"):
            for rows in (1, 24):
                x_buf = rand_x(rows, h_dim, scale=1.0)
                ids_buf, wts_buf = randint_ids(rows, 2, slot_map.shape[0]), const_wts(rows, 2, 0.5)
                out_buf = torch.full_like(x_buf, 1.0)
                call_moe(x_buf, w_slab, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)
                assert_graph_replay(
                    lambda xb=x_buf, ib=ids_buf, wb=wts_buf, ob=out_buf, ws=w_slab: call_moe(
                        xb, ws, ib, wb, expert_to_slot=slot_map, out=ob
                    ),
                    before_replay=lambda xb=x_buf, ob=out_buf: (
                        xb.copy_(torch.randn_like(xb)),
                        ob.fill_(1.0),
                    ),
                )
                assert torch.equal(
                    out_buf, call_moe(x_buf, w_contig, ids_buf, wts_buf, expert_to_slot=slot_map)
                )


@REQUIRE_MOE_GPU
@pytest.mark.parametrize("weight_format", ["convrot_int8", "convrot_trellis"])
def test_gpu_vectorized_weighted_reduce_topk_edge_cases(weight_format: MoEFormat) -> None:
    torch.manual_seed(1440)
    num_slots = 18
    weights = make_moe_weights(
        num_slots, 256, 256, weight_format=weight_format, device="cuda", seed=1441
    )
    slot_map = cuda_i64([i if i % 3 != 1 else -1 for i in range(num_slots + 4)])

    for rows in (1, 4):
        x = rand_x(rows, 256, scale=1.0)
        prepared = prep_moe(x, weights)
        for top_k in (1, 3, 8, 17):
            ids = torch.stack(
                [torch.randperm(slot_map.shape[0], device="cuda")[:top_k] for _ in range(rows)]
            ).to(torch.int64)
            wts = softmax_wts(rows, top_k)
            is_miss = slot_map[ids] < 0
            wts_nan = torch.where(is_miss, torch.full_like(wts, float("nan")), wts)
            wts_ref = torch.where(is_miss, torch.zeros_like(wts), wts)

            init = rand_x(rows, 256, scale=1.0)
            out = init.clone()
            call_moe(
                prepared, weights, ids, wts_nan, expert_to_slot=slot_map, out=out, accumulate=True
            )
            _check_ref(
                out,
                x,
                weights,
                ids,
                wts_ref,
                fmt=weight_format,
                expert_to_slot=slot_map,
                out=init.clone(),
                accumulate=True,
            )

            # All-miss with accumulate=True preserves -0.0 bit-for-bit.
            sentinel = torch.full((rows, 256), -0.0, device="cuda", dtype=_BF16)
            call_moe(
                prepared,
                weights,
                torch.ones((rows, top_k), device="cuda", dtype=torch.int64),
                const_wts(rows, top_k, float("nan")),
                expert_to_slot=slot_map,
                out=sentinel,
                accumulate=True,
            )
            assert torch.signbit(sentinel).all()


@REQUIRE_MOE_GPU
def test_gpu_parameterized_swiglu_moe_magi2_shape_compile_opcheck_and_graph() -> None:
    torch.manual_seed(1780)
    # MAGI-2 Preview Multi-Head MoE per-head shape: H=256, I=1280, top_k=6, strided head output.
    w_m2 = _make_int8(
        8, 256, 1280, gate_bound=7.0, up_bound=7.0, gate_alpha=1.702, up_bias=1.0, seed=1781
    )
    w_plain = replace(w_m2, gate_bound=None, up_bound=None, gate_alpha=None, up_bias=None)

    def _m2_batch(num_rows: int, scale: float = 2.5):
        return _batch(num_rows, 256, 8, top_k=6, scale=scale, softmax=True)

    x, ids, wts = _m2_batch(48)
    multihead_out = torch.full((48, 4, 256), 9.0, device="cuda", dtype=_BF16)
    head_view = multihead_out[:, 1, :]
    call_moe(x, w_m2, ids, wts, out=head_view)
    _check_ref(head_view, x, w_m2, ids, wts)
    assert torch.equal(multihead_out[:, 0, :], torch.full_like(head_view, 9.0))
    assert torch.equal(multihead_out[:, 2:, :], torch.full_like(multihead_out[:, 2:, :], 9.0))

    # Plain MoEFixture stays at 1 Inductor frame; parameterized SwiGLU stays at 1 Dynamo frame.
    assert_compile_dynamic(
        lambda inp, r_ids, r_wts: call_moe(inp, w_plain, r_ids, r_wts),
        frame_rows=(5, 17),
        extra_rows=(),
        make_inputs=_m2_batch,
        exact=True,
    )

    torch.compiler.reset()
    try:
        counter = CompileCounter()
        compiled_gpu = torch.compile(
            lambda inp, r_ids, r_wts: call_moe(inp, w_m2, r_ids, r_wts),
            backend=counter,
            fullgraph=True,
            dynamic=True,
        )
        for r in (5, 17, 48):
            xr, ir, wr = _m2_batch(r)
            _check_ref(compiled_gpu(xr, ir, wr), xr, w_m2, ir, wr)
        assert counter.frame_count == 1
    finally:
        torch.compiler.reset()

    w_args = (w_m2.gate_up_qdata, w_m2.gate_up_scale, w_m2.down_qdata, w_m2.down_scale)
    torch.compiler.reset()
    try:
        compiled_params = torch.compile(
            lambda inp, r_ids, r_wts, g_b, u_b, alpha, bias: torch.ops.piper_kernels.moe_ffn(
                inp,
                r_ids,
                r_wts,
                *w_args,
                group_size=64,
                activation="swiglu",
                act_params=[g_b, u_b, alpha, bias],
            ),
            backend="eager",
            fullgraph=True,
            dynamic=True,
        )
        for r, g_b, u_b, alpha, bias in (
            (5, 7.0, 7.0, 1.702, 1.0),
            (17, 8.0, 6.0, 1.5, 0.5),
            (48, 5.5, 9.0, 2.0, -0.25),
        ):
            xr, ir, wr = _m2_batch(r)
            w_cur = replace(w_m2, gate_bound=g_b, up_bound=u_b, gate_alpha=alpha, up_bias=bias)
            _check_ref(compiled_params(xr, ir, wr, g_b, u_b, alpha, bias), xr, w_cur, ir, wr)
    finally:
        torch.compiler.reset()

    # opcheck & CUDA / HIP graph capture and replay.
    x_op, ids_op, wts_op = _m2_batch(4, scale=2.0)
    _opcheck_moe(
        (x_op, ids_op, wts_op, *w_args),
        {"group_size": 64, "activation": "swiglu", "act_params": [7.0, 7.0, 1.702, 1.0]},
    )

    x_buf, ids_buf, wts_buf = _m2_batch(24)
    out_buf = torch.full_like(x_buf, 1.0)
    call_moe(x_buf, w_m2, ids_buf, wts_buf, out=out_buf)
    assert_graph_replay(
        lambda: call_moe(x_buf, w_m2, ids_buf, wts_buf, out=out_buf),
        before_replay=lambda: (x_buf.copy_(torch.randn_like(x_buf) * 2.5), out_buf.fill_(1.0)),
    )
    _check_ref(out_buf, x_buf, w_m2, ids_buf, wts_buf)


@REQUIRE_MOE_GPU
def test_gpu_prefill_bucket_scan_large_slots_and_misses() -> None:
    # Multi-iteration bucket scan (> 1024 slots), mixed hits/misses, and all-miss -0.0 preservation.
    torch.manual_seed(9880)
    num_slots, rows, top_k = 1152, 300, 4
    w = _make_int8(num_slots, 128, 128, seed=9881)
    x, wts = rand_x(rows, 128), rand_wts(rows, top_k)
    ids = torch.randint(-32, num_slots + 32, (rows, top_k), device="cuda", dtype=torch.int64)
    ids[:8, 0] = torch.arange(1100, 1108, device="cuda", dtype=torch.int64)
    ids[8:16, 0] = torch.arange(0, 8, device="cuda", dtype=torch.int64)

    actual, launches = run_moe_and_record(x, w, ids, wts)
    assert "moe_prefill_bucket_scan_kernel" in launches
    _check_ref(actual, x, w, ids, wts)

    neg_zero = torch.full_like(x, -0.0)
    call_moe(
        x,
        w,
        torch.full((rows, top_k), -1, device="cuda", dtype=torch.int64),
        wts,
        out=neg_zero,
        accumulate=True,
    )
    assert torch.signbit(neg_zero).all()


@REQUIRE_CUDA_GPU
def test_gpu_prefill_exceeds_65535_rows_and_pairs() -> None:
    """Verify single-chunk prefill executes cleanly above 65,535 rows and 65,535 routed pairs."""
    torch.manual_seed(9920)
    rows_hi = 70_000
    sample_hi = [0, 1, 32_767, 65_534, 65_535, 65_536, 69_998, 69_999]
    ids_hi, wts_hi = randint_ids(rows_hi, 1, 2), rand_wts(rows_hi, 1)
    ids_hi[65_536, 0] = -1

    formats_hi: list[tuple[AllMoEFormat, int, str]] = [
        ("unquantized", 0, "moe_unquantized_grouped_gemm_kernel")
    ]
    if MOE_GPU_AVAILABLE:
        formats_hi.append(("convrot_int8", 64, "moe_int8_grouped_gemm_kernel"))

    for fmt, gs, expected_gemm in formats_hi:
        w = make_moe_weights(
            2, 64, 64, weight_format=fmt, group_size=gs, device="cuda", seed=9925 + gs
        )
        x = rand_x(rows_hi, 64)
        actual, launches = run_moe_and_record(x, w, ids_hi, wts_hi, active_slots_hint=2)
        assert launches.count("moe_prefill_bucket_count_kernel") == 1
        assert launches.count("moe_m1_weighted_reduce_kernel") == 1
        assert expected_gemm in launches
        assert torch.all(actual[65_536] == 0)
        _check_ref(
            actual[sample_hi], x[sample_hi], w, ids_hi[sample_hi], wts_hi[sample_hi], fmt=fmt
        )
        del w, x, actual

    # 35,000 x 2 = 70,000 pairs across 280 slots (avg_m=250) exercises single-chunk Trellis GEMM.
    if MOE_GPU_AVAILABLE:
        rows_tr, num_slots_tr = 35_000, 280
        sample_tr = [0, 1, 16_384, 32_767, 32_768, 34_998, 34_999]
        w_tr = make_trellis_weights(num_slots_tr, 64, 64, up_bs=64, seed=9930)
        w_tr_i8 = decode_trellis_moe_weights_to_int8(w_tr)
        x_tr, ids_tr, wts_tr = (
            rand_x(rows_tr, 64),
            randint_ids(rows_tr, 2, num_slots_tr),
            rand_wts(rows_tr, 2),
        )
        ids_tr[32_768] = -1
        actual_tr, launches_tr = run_moe_and_record(
            x_tr, w_tr, ids_tr, wts_tr, active_slots_hint=num_slots_tr
        )
        assert launches_tr.count("moe_prefill_bucket_count_kernel") == 1
        assert launches_tr.count("moe_m1_weighted_reduce_kernel") == 1
        if rdna4_available() or sm80_plus_available():
            assert sum("moe_trellis_w8a8_gemm_" in n for n in launches_tr) == 2
        assert torch.all(actual_tr[32_768] == 0)
        assert torch.equal(
            actual_tr, call_moe(x_tr, w_tr_i8, ids_tr, wts_tr, active_slots_hint=num_slots_tr)
        )
        _check_ref(
            actual_tr[sample_tr], x_tr[sample_tr], w_tr_i8, ids_tr[sample_tr], wts_tr[sample_tr]
        )


@REQUIRE_MOE_GPU
def test_gpu_moe_fused_splitk_graph_workspace_replay() -> None:
    """Verify fused MoE up-proj Split-K replays deterministically inside CUDA/HIP Graphs."""
    torch.manual_seed(12501)
    device = torch.device("cuda")
    w_i8 = _make_int8(4, 16384, 128, seed=12502)
    # 3 slots, rows=6, top_k=1 -> avg_m=2 <= max_avg_m, duplicate hits 30 >= 24 (batched=True),
    # and gate_up_out=64 keeps active tiles small enough for up-proj Split-K on 32-WGP & SM80+.
    w_i8_batched = _make_int8(3, 16384, 64, activation_fn="gelu_tanh", seed=12505)
    w_tr_m1 = make_trellis_weights(2, 36864, 64, up_bs=64, act="gelu_tanh", seed=12503)
    w_tr_batched = make_trellis_weights(4, 36864, 64, up_bs=64, seed=12504)

    for label, weights, rows, hidden, hint in (
        ("int8_m1", w_i8, 1, 16384, 1),
        ("int8_batched", w_i8_batched, 6, 16384, 3),
        ("trellis_m1", w_tr_m1, 1, 36864, 1),
        ("trellis_batched", w_tr_batched, 4, 36864, 4),
    ):
        x_a, x_b = rand_x(rows, hidden, scale=0.05), rand_x(rows, hidden, scale=0.05)
        ids = torch.zeros((rows, 1), device=device, dtype=torch.int64)
        wts = const_wts(rows, 1, 0.75)

        ref_a, launches = run_moe_and_record(x_a, weights, ids, wts, active_slots_hint=hint)
        assert "moe_splitk_reduce_kernel" not in launches, label
        if label.startswith("int8"):
            assert "moe_int8_gemv_kernel" in launches, (label, launches)
            if label == "int8_batched":
                assert "moe_bucket_tokens_kernel" in launches, (label, launches)
        elif sm80_plus_available():
            assert "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel" in launches, (label, launches)
        elif rdna4_available():
            exp_tr = (
                "moe_trellis_int8_dot4_gemv_amd_kernel"
                if rows == 1
                else "moe_trellis_int8_batched_amd_kernel"
            )
            assert exp_tr in launches, (label, launches)
        ref_b = call_moe(x_b, weights, ids, wts, active_slots_hint=hint)

        for pooled in (True, False):
            x_buf = x_a.clone()
            ws = GraphWorkspace(device) if pooled else None
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            if ws is not None:
                with ws, torch.cuda.graph(graph):
                    out_g = call_moe(x_buf, weights, ids, wts, active_slots_hint=hint)
                seq = ((x_a, ref_a, "a"), (x_b, ref_b, "b")) * 2
            else:
                with torch.cuda.graph(graph):
                    out_g = call_moe(x_buf, weights, ids, wts, active_slots_hint=hint)
                seq = ((x_b, ref_b, "b"), (x_a, ref_a, "a"))
            for src, expected, tag in seq:
                x_buf.copy_(src)
                graph.replay()
                assert torch.equal(out_g, expected), (
                    f"{label} {'pooled' if pooled else 'unpooled'} {tag}"
                )
    torch.cuda.synchronize()


def _assert_relu2_parity(
    actual: torch.Tensor, expected: torch.Tensor, ref_fmt: AllMoEFormat
) -> None:
    expected_dev = expected.to(actual.device)
    assert actual.dtype is _BF16
    assert torch.isfinite(actual).all()
    # scale=8.0 drives relu2 outputs to ~150-390 in BF16 (1 ULP >= 1.0), so scale atol to peak.
    denom = expected_dev.float().norm().clamp_min(1e-6)
    assert float((actual.float() - expected_dev.float()).norm() / denom) < 5e-3
    base_rtol = 3.5e-2 if ref_fmt == "unquantized" else 4e-2
    base_atol = 2e-2 if ref_fmt == "unquantized" else 4e-2
    peak = float(expected_dev.float().abs().max().item())
    torch.testing.assert_close(
        actual, expected_dev, rtol=base_rtol, atol=max(base_atol, 2e-3 * peak)
    )


@REQUIRE_MOE_GPU
def test_gpu_moe_relu2_and_input_softcap_all_formats() -> None:
    """Verify MoE relu2 and input_softcap across formats, regimes, compile, opcheck, and graphs."""
    torch.manual_seed(12600)

    def _r2_batch(rows: int, scale: float = 8.0):
        return _batch(rows, 256, 4, scale=scale, softmax=True)

    # 1) All 3 formats x (relu2, relu2+softcap, gelu_tanh+softcap) x decode/batched/prefill.
    formats: tuple[AllMoEFormat, ...] = ("unquantized", "convrot_int8", "convrot_trellis")
    act_cases: tuple[tuple[ActivationKind, float | None], ...] = (
        ("relu2", None),
        ("relu2", 16.0),
        ("gelu_tanh", 16.0),
    )
    for fmt in formats:
        for act_fn, softcap in act_cases:
            weights = make_moe_weights(
                4,
                256,
                256,
                weight_format=fmt,
                group_size=0 if fmt == "unquantized" else 64,
                activation_fn=act_fn,
                input_softcap=softcap,
                device="cuda",
                seed=12610,
            )
            trellis_as_int8 = fmt == "convrot_trellis" and (
                rdna4_available() or sm80_plus_available()
            )
            ref_w = decode_trellis_moe_weights_to_int8(weights) if trellis_as_int8 else weights
            ref_fmt: AllMoEFormat = "convrot_int8" if trellis_as_int8 else fmt
            for rows in (1, 4, 32):
                x, ids, wts = _r2_batch(rows)
                _assert_relu2_parity(
                    call_moe(x, weights, ids, wts),
                    reference_for_weights(x, ref_w, ids, wts),
                    ref_fmt,
                )

    # 2) Softcap clamps large inputs vs uncapped, and huge softcap (1e8) matches uncapped.
    w_i8_uncapped = _make_int8(4, 256, 256, activation_fn="relu2", seed=12620)
    w_i8_capped = replace(w_i8_uncapped, input_softcap=16.0)
    x_big, ids_big, wts_big = _r2_batch(16, scale=10.0)
    diff = (
        call_moe(x_big, w_i8_uncapped, ids_big, wts_big).float()
        - call_moe(x_big, w_i8_capped, ids_big, wts_big).float()
    )
    assert float(diff.abs().max()) > 1.0

    x_unit, ids_unit, wts_unit = _r2_batch(8, scale=1.0)
    w_unq = make_moe_weights(
        4,
        256,
        256,
        weight_format="unquantized",
        group_size=0,
        activation_fn="relu2",
        device="cuda",
        seed=12621,
    )
    cap_bases: tuple[tuple[AllMoEFormat, MoEFixture], ...] = (
        ("convrot_int8", w_i8_uncapped),
        ("unquantized", w_unq),
    )
    for fmt, base_w in cap_bases:
        for act_fn in ("relu2", "gelu_tanh"):
            assert_matches_reference(
                call_moe(
                    x_unit,
                    replace(base_w, activation_fn=act_fn, input_softcap=1e8),
                    ids_unit,
                    wts_unit,
                ),
                call_moe(
                    x_unit,
                    replace(base_w, activation_fn=act_fn, input_softcap=None),
                    ids_unit,
                    wts_unit,
                ),
                weight_format=fmt,
                dtype=_BF16,
            )

    # 3) torch.compile(fullgraph=True, dynamic=True): 1 frame across rows + dynamic input_softcap.
    fixed_act = Activation.relu2(input_softcap=16.0)
    assert_compile_dynamic(
        lambda inp, r_ids, r_wts: moe_ffn(
            inp, w_i8_capped.gate_up, w_i8_capped.down, r_ids, r_wts, activation=fixed_act
        ),
        frame_rows=(5, 17, 24),
        extra_rows=(),
        make_inputs=_r2_batch,
        exact=True,
    )

    torch.compiler.reset()
    try:

        @torch.compile(backend="eager", fullgraph=True, dynamic=True)
        def compiled_moe_cap(inp, inp_ids, inp_wts, cap: float) -> torch.Tensor:
            return moe_ffn(
                inp,
                w_i8_capped.gate_up,
                w_i8_capped.down,
                inp_ids,
                inp_wts,
                activation=Activation.relu2(input_softcap=cap),
            )

        for rows, cap in ((5, 8.0), (17, 16.0), (24, 30.0)):
            xr, ir, wr = _r2_batch(rows)
            torch.testing.assert_close(
                compiled_moe_cap(xr, ir, wr, cap),
                call_moe(xr, replace(w_i8_capped, input_softcap=cap), ir, wr),
                rtol=0,
                atol=0,
            )
    finally:
        torch.compiler.reset()

    # 4) opcheck & CUDA / HIP Graph capture and replay for relu2 + input_softcap.
    x_op, ids_op, wts_op = _r2_batch(4)
    _opcheck_moe(
        (
            x_op,
            ids_op,
            wts_op,
            w_i8_capped.gate_up_qdata,
            w_i8_capped.gate_up_scale,
            w_i8_capped.down_qdata,
            w_i8_capped.down_scale,
        ),
        {"group_size": 64, "activation": "relu2", "act_params": [16.0]},
    )

    x_buf, ids_buf, wts_buf = _r2_batch(16)
    expected_graph = call_moe(x_buf, w_i8_capped, ids_buf, wts_buf)
    x_fresh, ids_fresh, wts_fresh = _r2_batch(16)
    expected_fresh = call_moe(x_fresh, w_i8_capped, ids_fresh, wts_fresh)
    out_graph: torch.Tensor | None = None

    def _capture() -> None:
        nonlocal out_graph
        out_graph = call_moe(x_buf, w_i8_capped, ids_buf, wts_buf)

    assert_graph_replay(
        _capture,
        before_replay=lambda: (
            x_buf.copy_(x_fresh),
            ids_buf.copy_(ids_fresh),
            wts_buf.copy_(wts_fresh),
        ),
    )
    assert out_graph is not None
    assert torch.equal(out_graph, expected_fresh)
    assert not torch.equal(expected_graph, expected_fresh)


@REQUIRE_MOE_GPU
def test_gpu_moe_workspace_bytes_validation_parity_compile_and_opcheck() -> None:
    """Verify moe_ffn workspace_bytes validation, chunked parity, compile, and opcheck."""
    torch.manual_seed(12700)
    x, ids, wts = _batch(16, 256, 4, scale=0.5, softmax=True)
    for fmt in ("unquantized", "convrot_int8", "convrot_trellis"):
        weights = make_moe_weights(
            4,
            256,
            256,
            weight_format=fmt,
            group_size=0 if fmt == "unquantized" else 64,
            device="cuda",
            seed=12710,
        )
        with torch.inference_mode():
            default_out = moe_ffn(x, weights.gate_up, weights.down, ids, wts)
            bounded_out = moe_ffn(x, weights.gate_up, weights.down, ids, wts, workspace_bytes=1)
            mid_out = moe_ffn(x, weights.gate_up, weights.down, ids, wts, workspace_bytes=64 * 1024)
        assert_matches_reference(bounded_out, default_out, weight_format=fmt, dtype=_BF16)
        assert_matches_reference(mid_out, default_out, weight_format=fmt, dtype=_BF16)

    w_i8 = _make_int8(4, 256, 256, seed=12720)
    out_guard = torch.full_like(x, -9.0)
    for bad in (0, -64):
        with pytest.raises(ValueError, match="workspace_bytes"):
            moe_ffn(x, w_i8.gate_up, w_i8.down, ids, wts, out=out_guard, workspace_bytes=bad)
    with pytest.raises(TypeError, match="workspace_bytes"):
        moe_ffn(x, w_i8.gate_up, w_i8.down, ids, wts, out=out_guard, workspace_bytes=True)  # type: ignore[arg-type]
    assert torch.all(out_guard == -9.0)

    assert_compile_dynamic(
        lambda inp, r_ids, r_wts: moe_ffn(
            inp, w_i8.gate_up, w_i8.down, r_ids, r_wts, workspace_bytes=64 * 1024
        ),
        frame_rows=(5, 17, 24),
        extra_rows=(),
        make_inputs=lambda rows: _batch(rows, 256, 4, scale=0.5, softmax=True),
        exact=True,
    )
    _opcheck_moe(
        (
            x[:4],
            ids[:4],
            wts[:4],
            w_i8.gate_up_qdata,
            w_i8.gate_up_scale,
            w_i8.down_qdata,
            w_i8.down_scale,
        ),
        {"group_size": 64, "workspace_bytes": 64 * 1024},
    )

    x_buf, ids_buf, wts_buf = _batch(16, 256, 4, scale=0.5, softmax=True)
    expected_graph = moe_ffn(
        x_buf, w_i8.gate_up, w_i8.down, ids_buf, wts_buf, workspace_bytes=64 * 1024
    )
    x_fresh, ids_fresh, wts_fresh = _batch(16, 256, 4, scale=0.5, softmax=True)
    expected_fresh = moe_ffn(
        x_fresh, w_i8.gate_up, w_i8.down, ids_fresh, wts_fresh, workspace_bytes=64 * 1024
    )
    out_graph: torch.Tensor | None = None

    def _capture() -> None:
        nonlocal out_graph
        out_graph = moe_ffn(
            x_buf, w_i8.gate_up, w_i8.down, ids_buf, wts_buf, workspace_bytes=64 * 1024
        )

    assert_graph_replay(
        _capture,
        before_replay=lambda: (
            x_buf.copy_(x_fresh),
            ids_buf.copy_(ids_fresh),
            wts_buf.copy_(wts_fresh),
        ),
    )
    assert out_graph is not None
    assert torch.equal(out_graph, expected_fresh)
    assert not torch.equal(expected_graph, expected_fresh)


@REQUIRE_MOE_GPU
def test_gpu_moe_workspace_bytes_m1_bounds_input_prep_scratch() -> None:
    """Tight workspace_bytes forcing m1 regime prepares inputs per chunk instead of full batch."""
    torch.manual_seed(12730)
    rows, hidden, inter = 4096, 1024, 2048
    x, ids, wts = _batch(rows, hidden, 4, scale=0.5, softmax=True)
    w_i8 = _make_int8(4, hidden, inter, seed=12731)
    with torch.inference_mode():
        _ = moe_ffn(x, w_i8.gate_up, w_i8.down, ids, wts, workspace_bytes=1)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = moe_ffn(x, w_i8.gate_up, w_i8.down, ids, wts, workspace_bytes=1)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
    out_bytes = out.numel() * out.element_size()
    # Full-batch INT8 input prep alone would add 4 MiB; per-chunk m1 keeps scratch tiny.
    assert (peak - out_bytes) < 2 * 1024 * 1024


def test_moe_symint_workspace_bytes_in_fake_tensor_mode() -> None:
    """FakeTensorMode accepts symbolic workspace_bytes on moe_ffn."""
    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        wb = env.create_unbacked_symint()
        x = torch.empty((8, 64), device="cuda", dtype=_BF16)
        gu = torch.empty((4, 128, 64), device="cuda", dtype=_BF16)
        dn = torch.empty((4, 64, 64), device="cuda", dtype=_BF16)
        ids = torch.empty((8, 2), device="cuda", dtype=torch.int64)
        wts = torch.empty((8, 2), device="cuda", dtype=torch.float32)
        with torch.inference_mode():
            out = moe_ffn(x, gu, dn, ids, wts, workspace_bytes=wb)
        assert tuple(out.shape) == (8, 64)


@REQUIRE_MOE_GPU
def test_gpu_moe_trellis_dequant_fallback_clamps_to_aligned_tile_under_tight_workspace() -> None:
    """Trellis prefill dequant fallback clamps to an aligned N-tile under tight workspace_bytes."""
    torch.manual_seed(12740)
    # block_size=32 forces the slot-windowed INT8 dequant fallback in prefill.
    w_t32 = make_trellis_weights(4, 256, 256, up_bs=32, dn_bs=32, seed=12741)
    x, ids, wts = _batch(8, 256, 4, scale=0.5, softmax=True)
    # Tight prefill budget: >= 1 token's pairs so prefill runs, < block_n * in_features (32 KiB).
    tight_budget = 16 * 1024
    with torch.inference_mode():
        ref = moe_ffn(x, w_t32.gate_up, w_t32.down, ids, wts)
        with capture_triton_launches() as launched:
            bounded = moe_ffn(x, w_t32.gate_up, w_t32.down, ids, wts, workspace_bytes=tight_budget)
    assert_matches_reference(bounded, ref, weight_format="convrot_trellis", dtype=_BF16)
    decode_launches = [name for name in launched if "decode_slots" in name]
    assert decode_launches
    # 1-row chunking would launch (512+256)*4 = 3072 decodes/chunk; aligned N-tile stays small.
    assert len(decode_launches) < 256
