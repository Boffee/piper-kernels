"""Vendor-neutral GPU tests for ConvRot Trellis W8A8 MoE."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch
import triton
from _accelerators import (
    mock_cuda_target,
    rdna4_available,
    sm80_plus_available,
)
from _trellis_fixtures import make_trellis_3d, uniform_to_variable
from _triton_inspection import record_triton_launches

from piper_kernels._triton.targets import AcceleratorTarget, device_last_level_cache_bytes
from piper_kernels._tuning import DispatchThreshold
from piper_kernels.ops import moe_ffn
from piper_kernels.ops._linear.convrot.trellis.contracts import default_w8a8_scratch_budget
from piper_kernels.ops._moe import contracts as moe_contracts
from piper_kernels.ops._moe._amd import backend as amd_backend
from piper_kernels.ops._moe._amd import tuning as amd_tuning
from piper_kernels.ops._moe._nvidia import backend as nv_backend
from piper_kernels.ops._moe._nvidia import tuning as nv_tuning
from piper_kernels.weights import ConvRotTrellisTensor

from ._helpers import (
    MOE_GPU_AVAILABLE,
    REQUIRE_CUDA_GPU,
    REQUIRE_MOE_GPU,
    REQUIRE_MULTI_MOE_GPU,
    ActivationKind,
    MoEFixture,
    assert_compile_dynamic,
    assert_compiled_once,
    assert_graph_replay,
    assert_matches_reference,
    assert_moe_cuda_graph_patterns,
    assert_trellis_decode_matches_oracle,
    assert_trellis_prefill_matches_oracle,
    call_moe,
    const_wts,
    cuda_i64,
    decode_trellis_moe_weights_to_int8,
    make_moe_weights,
    make_trellis_pair,
    make_trellis_weights,
    pack_interleaved_slot_slab,
    prep_moe,
    rand_wts,
    rand_x,
    randint_ids,
    reference_for_weights,
    run_moe_and_record,
    softmax_wts,
)

pytestmark = pytest.mark.gpu

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_DECODE_I8 = "trellis_decode_slots_int8_kernel"
_I8_GROUPED = "moe_int8_grouped_gemm_kernel"


def _trellis(slots: int, hidden: int, inter: int, **kw: Any) -> MoEFixture:
    kw.setdefault("up_bs", None)
    return make_trellis_weights(slots, hidden, inter, **kw)


def _prefill_launch_counts(launches: list[str]) -> tuple[int, int, int]:
    return (
        sum(_DECODE_I8 in n for n in launches),
        sum(_I8_GROUPED in n for n in launches),
        sum("moe_trellis_w8a8_gemm_" in n for n in launches),
    )


def _expected_decode_gemv(rows: int) -> str:
    if sm80_plus_available():
        return (
            "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel"
            if rows == 1
            else "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel"
        )
    if rdna4_available():
        return (
            "moe_trellis_int8_dot4_gemv_amd_kernel"
            if rows == 1
            else "moe_trellis_int8_batched_amd_kernel"
        )
    return _I8_GROUPED


def _assert_all_miss_strided_out_preserved(
    x: torch.Tensor,
    weights: MoEFixture,
    top_k: int,
    wts: torch.Tensor,
    *,
    fill_val: float,
    ids_dtype: torch.dtype = torch.int64,
) -> None:
    rows, hidden = x.shape
    all_miss = torch.full((rows, top_k), -1, device="cuda", dtype=ids_dtype)
    backing = torch.full((rows, hidden + 32), float("nan"), device="cuda", dtype=x.dtype)
    out_view = backing[:, :hidden]
    out_view.fill_(fill_val)
    call_moe(x, weights, all_miss, wts, out=out_view, accumulate=True)
    assert torch.equal(out_view, torch.full_like(out_view, fill_val))
    assert torch.isnan(backing[:, hidden:]).all()


@REQUIRE_MOE_GPU
def test_gpu_trellis_prepared_waves_and_misses() -> None:
    torch.manual_seed(156)
    w = _trellis(4, 128, 128, seed=157)
    x = rand_x(3, 128, scale=1.0)
    ids, slot_map = cuda_i64([[0, 2], [1, 3], [-1, 5]]), cuda_i64([2, 0, -1, 3])
    wts = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.2, 0.8]], device="cuda", dtype=_BF16)
    prep = prep_moe(x, w)
    if prep.format == "convrot_int8":
        assert prep.data.dtype is torch.int8
        assert prep.scale is not None
    else:
        assert prep.data.dtype is _FP32
        assert prep.scale is None
    out = torch.full((3, 128), 1.0, device="cuda", dtype=_BF16)
    expected = reference_for_weights(
        x, w, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True
    )
    call_moe(prep, w, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)
    assert_matches_reference(out, expected, weight_format="convrot_trellis", dtype=_BF16)


@REQUIRE_MOE_GPU
@pytest.mark.parametrize("rows", [1, 4, 8])
def test_gpu_trellis_m1_and_batched_parity(rows: int) -> None:
    torch.manual_seed(960 + rows)
    # 24 slots keeps rows=4 and rows=8 at avg_m=1 across any trellis_gemv_max_avg_m >= 1.
    weights = _trellis(24, 256, 128, up_first=(rows == 4), seed=961 + rows)
    x, ids, wts = rand_x(rows, 256, scale=1.0), randint_ids(rows, 3, 26), rand_wts(rows, 3)
    ids[0, 0] = ids[0, 1] = 2  # duplicate slot hit within row
    slot_map = cuda_i64([1, -1, 0, 3, -1, 2, *(i ^ 1 for i in range(4, 24))])

    out, launches = run_moe_and_record(x, weights, ids, wts, expert_to_slot=slot_map)
    assert any(_expected_decode_gemv(rows) in n for n in launches)
    assert_trellis_decode_matches_oracle(out, x, weights, ids, wts, expert_to_slot=slot_map)

    # Preserve caller-owned strided out on all-miss accumulate and verify two-wave prepared reuse.
    _assert_all_miss_strided_out_preserved(x, weights, 3, wts, fill_val=2.5)
    prep = prep_moe(x, weights)
    waves = (
        cuda_i64([1, -1, 0, -1, -1, -1, *(i ^ 1 if i % 2 == 0 else -1 for i in range(4, 24))]),
        cuda_i64([-1, -1, -1, 3, -1, 2, *(i ^ 1 if i % 2 == 1 else -1 for i in range(4, 24))]),
    )
    acc = torch.full_like(x, 0.5)
    acc_before = acc.clone()
    for wave in waves:
        call_moe(prep, weights, ids, wts, expert_to_slot=wave, out=acc, accumulate=True)
    assert_trellis_decode_matches_oracle(
        acc, x, weights, ids, wts, expert_to_slot=slot_map, out_before=acc_before, accumulate=True
    )

    if rows == 1:
        # Non-pow2 T=224 across GeLU/FP16 and SwiGLU/FP32.
        for dtype, act in ((_FP16, "gelu_tanh"), (_FP32, "swiglu")):
            w_224 = _trellis(3, 448, 224, group_size=16, act=act, dtype=dtype, seed=965)
            x_224, ids_224 = rand_x(1, 448, dtype, scale=1.0), cuda_i64([[0, 2]])
            wts_224 = torch.tensor([[0.6, 0.4]], device="cuda", dtype=dtype)
            assert_trellis_decode_matches_oracle(
                call_moe(x_224, w_224, ids_224, wts_224), x_224, w_224, ids_224, wts_224
            )
    if rows == 4:
        # Narrow out_features + deep K triggers fused Split-K up-proj without a reduce launch.
        w_sk = _trellis(2, 36864, 64, act="gelu_tanh", seed=966)
        for sk_rows in (1, 2):
            x_sk = rand_x(sk_rows, 36864, scale=1.0)
            ids_sk = torch.zeros((sk_rows, 1), device="cuda", dtype=torch.int64)
            wts_sk = const_wts(sk_rows, 1, 0.75)
            out_sk, launches_sk = run_moe_and_record(
                x_sk, w_sk, ids_sk, wts_sk, active_slots_hint=sk_rows
            )
            exp_sk = (
                _expected_decode_gemv(sk_rows)
                if rdna4_available() and not sm80_plus_available()
                else _expected_decode_gemv(rows)
            )
            assert any(exp_sk in n for n in launches_sk)
            assert not any("moe_splitk_reduce_kernel" in n for n in launches_sk)
            assert_trellis_decode_matches_oracle(out_sk, x_sk, w_sk, ids_sk, wts_sk)

        # Sparse-batched parity (covers low-avg_m RDNA4 schedule as well as denser batched).
        w_sp = _trellis(16, 256, 128, seed=967)
        x_sp, ids_sp = rand_x(2, 256, scale=1.0), cuda_i64([[0, 3], [5, 9]])
        wts_sp = torch.tensor([[0.6, 0.4], [0.3, 0.7]], device="cuda", dtype=_BF16)
        assert_trellis_decode_matches_oracle(
            call_moe(x_sp, w_sp, ids_sp, wts_sp), x_sp, w_sp, ids_sp, wts_sp
        )


@REQUIRE_MOE_GPU
def test_gpu_trellis_single_slot_high_tile_batched_parity() -> None:
    torch.manual_seed(968)
    w_hi = _trellis(1, 32768, 128, act="gelu_tanh", seed=968)
    x_hi, wts_hi = rand_x(16, 32768, scale=0.05), const_wts(16, 1, 1.0)
    ids_hi = torch.zeros((16, 1), device="cuda", dtype=torch.int64)
    expected_kernel = (
        (
            "moe_trellis_w8a8_gemm_amd_kernel"
            if rdna4_available()
            else "moe_trellis_w8a8_gemm_nvidia_kernel"
        )
        if (sm80_plus_available() or rdna4_available())
        else _I8_GROUPED
    )
    out_hi, launches_hi = run_moe_and_record(x_hi, w_hi, ids_hi, wts_hi)
    assert any(expected_kernel in n for n in launches_hi)
    assert_trellis_decode_matches_oracle(out_hi, x_hi, w_hi, ids_hi, wts_hi)


def _assert_trellis_prefill_multiwindow_dispatch() -> None:
    # 6 slots x 5632 x 2048 = 66 MiB (> 64 MiB scratch) exercises Gluon vs multi-window scratch.
    w_multi = _trellis(6, 2048, 2816, seed=975)
    x_m, ids_m, wts_m = rand_x(24, 2048, scale=1.0), randint_ids(24, 2, 6), rand_wts(24, 2)
    out_m, launches_m = run_moe_and_record(x_m, w_multi, ids_m, wts_m)
    n_dec, n_grp, n_gluon = _prefill_launch_counts(launches_m)
    if sm80_plus_available() or rdna4_available():
        assert (n_dec, n_grp, n_gluon) == (0, 0, 2)
    else:
        assert n_dec >= 3
        assert n_grp >= 3
    assert_trellis_prefill_matches_oracle(out_m, x_m, w_multi, ids_m, wts_m)

    if sm80_plus_available() or rdna4_available():
        # Non-Gluon bs=224 (6 * 5824 * 2016 = 67 MiB) still exercises multi-window scratch.
        w_sc = _trellis(6, 2016, 2912, group_size=16, seed=976)
        x_s = rand_x(24, 2016, scale=1.0)
        out_s, launches_s = run_moe_and_record(x_s, w_sc, ids_m, wts_m)
        s_dec, s_grp, _ = _prefill_launch_counts(launches_s)
        assert s_dec >= 3
        assert s_grp >= 3
        assert_trellis_prefill_matches_oracle(out_s, x_s, w_sc, ids_m, wts_m)


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    ("activation_fn", "up_first", "dtype", "rows"),
    [
        pytest.param("gelu_tanh", False, _FP16, 32, id="gelu-fp16-r32"),
        pytest.param("swiglu", True, _BF16, 32, id="swiglu-upfirst-bf16-r32"),
        pytest.param("swiglu", False, _BF16, 64, id="swiglu-bf16-r64"),
    ],
)
def test_gpu_trellis_prefill_parity_and_multichunk(
    activation_fn: ActivationKind, up_first: bool, dtype: torch.dtype, rows: int
) -> None:
    torch.manual_seed(970 + rows + int(up_first))
    weights = _trellis(6, 256, 128, act=activation_fn, up_first=up_first, dtype=dtype, seed=971)
    x, ids, wts = (
        rand_x(rows, 256, dtype, scale=1.0),
        randint_ids(rows, 2, 8),
        rand_wts(rows, 2, dtype),
    )
    # Slots 4 and 5 stay inactive and get skipped.
    slot_map = cuda_i64([1, -1, 0, 3, -1, 2, -1, -1])

    actual = call_moe(x, weights, ids, wts, expert_to_slot=slot_map)
    assert_trellis_prefill_matches_oracle(actual, x, weights, ids, wts, expert_to_slot=slot_map)

    # Prepared input reuse across prefill waves with accumulate=True.
    prep = prep_moe(x, weights)
    waves = (cuda_i64([1, -1, 0, -1, -1, -1, -1, -1]), cuda_i64([-1, -1, -1, 3, -1, 2, -1, -1]))
    out_acc = torch.full_like(x, 0.75)
    oracle_acc = out_acc.clone()
    for wave in waves:
        call_moe(prep, weights, ids, wts, expert_to_slot=wave, out=out_acc, accumulate=True)
    if MOE_GPU_AVAILABLE:
        int8_oracle = decode_trellis_moe_weights_to_int8(weights)
        prep_i8 = prep_moe(x, int8_oracle)
        for wave in waves:
            call_moe(
                prep_i8, int8_oracle, ids, wts, expert_to_slot=wave, out=oracle_acc, accumulate=True
            )
        torch.testing.assert_close(out_acc, oracle_acc, rtol=1e-4, atol=1e-4)
    else:
        expected = reference_for_weights(
            x, weights, ids, wts, expert_to_slot=slot_map, out=oracle_acc, accumulate=True
        )
        assert_matches_reference(out_acc, expected, weight_format="convrot_trellis", dtype=dtype)

    if rows == 64:
        w_224 = _trellis(4, 448, 224, group_size=16, seed=974)
        x_224, ids_224, wts_224 = rand_x(32, 448, scale=1.0), randint_ids(32, 2, 4), rand_wts(32, 2)
        assert_trellis_prefill_matches_oracle(
            call_moe(x_224, w_224, ids_224, wts_224), x_224, w_224, ids_224, wts_224
        )
    if up_first and MOE_GPU_AVAILABLE:
        _assert_trellis_prefill_multiwindow_dispatch()


@REQUIRE_MOE_GPU
def test_gpu_trellis_prefill_edge_cases() -> None:
    torch.manual_seed(973)
    weights = _trellis(3, 256, 128, dtype=_FP32, seed=973)
    x = rand_x(24, 256, _FP32, scale=1.0)
    ids_i32, wts = randint_ids(24, 2, 4, dtype=torch.int32), rand_wts(24, 2, _FP32)
    map_i32 = torch.tensor([1, -1, 0, 2], device="cuda", dtype=torch.int32)

    direct = call_moe(x, weights, ids_i32, wts, expert_to_slot=map_i32)
    assert_trellis_prefill_matches_oracle(direct, x, weights, ids_i32, wts, expert_to_slot=map_i32)
    alias_out = x.clone()
    call_moe(prep_moe(x, weights), weights, ids_i32, wts, expert_to_slot=map_i32, out=alias_out)
    torch.testing.assert_close(alias_out, direct, rtol=1e-5, atol=1e-5)

    _assert_all_miss_strided_out_preserved(x, weights, 2, wts, fill_val=1.75, ids_dtype=torch.int32)


@REQUIRE_MOE_GPU
def test_gpu_trellis_prefill_intra_expert_row_windowing() -> None:
    torch.manual_seed(976)
    # Single expert where gate_up=72 MiB (>64 MiB) and down=36 MiB (>32 MiB) trigger row windowing.
    device = torch.device("cuda")
    target = AcceleratorTarget.from_device(device)
    weights = _trellis(1, 4608, 8192, seed=977)
    scratch_cap = default_w8a8_scratch_budget(
        target=target, last_level_cache_bytes=device_last_level_cache_bytes(device)
    )

    # Target scratch cap (32 MiB / 64 MiB) + ~56 KiB/row prefill activation buffers, well below
    # the >108 MiB + activations peak of unwindowed weight decoding.
    def _scratch_budget(rows: int) -> int:
        return scratch_cap + rows * 56 * 1024

    def _run_windowed(rows: int, *, backend: moe_contracts.MoEBackend | None = None):
        x = rand_x(rows, 4608, scale=1.0)
        ids = torch.zeros((rows, 1), device=device, dtype=torch.int64)
        wts = const_wts(rows, 1, 0.75)
        _ = call_moe(x, weights, ids, wts, backend=backend)  # warm JIT/caches first
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        actual, launches = run_moe_and_record(x, weights, ids, wts, backend=backend)
        torch.cuda.synchronize()
        return actual, x, ids, wts, launches, torch.cuda.max_memory_allocated() - baseline

    actual, x, ids, wts, launches, peak_delta = _run_windowed(24)
    n_dec, n_grp, n_gluon = _prefill_launch_counts(launches)
    if MOE_GPU_AVAILABLE and (sm80_plus_available() or rdna4_available()):
        assert (n_gluon, n_dec, n_grp) == (2, 0, 0)
        assert peak_delta < 16 * 1024 * 1024
        assert_trellis_prefill_matches_oracle(actual, x, weights, ids, wts)

        # avg_m > trellis_gemm_max_avg_m falls back cleanly to intra-expert row windowing.
        arch_cfg = (
            amd_tuning.resolve_arch_tuning(target)
            if rdna4_available()
            else nv_tuning.resolve_arch_tuning(target)
        )
        assert arch_cfg is not None
        if arch_cfg.trellis_gemm_max_avg_m.limit is not None:
            over_rows = arch_cfg.trellis_gemm_max_avg_m.limit + 8
            fb_backend: moe_contracts.MoEBackend | None = None
        else:
            over_rows = 24
            fb_backend = (amd_backend if rdna4_available() else nv_backend).make_backend(
                replace(arch_cfg, trellis_gemm_max_avg_m=DispatchThreshold(16))
            )
        actual_hi, x_hi, ids_hi, wts_hi, launches_hi, peak_hi = _run_windowed(
            over_rows, backend=fb_backend
        )
        dec_hi, grp_hi, gluon_hi = _prefill_launch_counts(launches_hi)
        assert gluon_hi == 0
        assert dec_hi > 2
        assert grp_hi == dec_hi
        assert peak_hi < _scratch_budget(over_rows)
        assert_trellis_prefill_matches_oracle(actual_hi, x_hi, weights, ids_hi, wts_hi)
        return
    assert n_dec > 2
    assert n_grp == n_dec
    assert peak_delta < _scratch_budget(24)
    assert_trellis_prefill_matches_oracle(actual, x, weights, ids, wts)


@REQUIRE_MOE_GPU
def test_gpu_convrot_int8_gather_free_prefill_tiers_and_trellis_parity() -> None:
    torch.manual_seed(9865)
    # RDNA4 INT8 prefill avg_m tiers (20, 100, 160) + unaligned (N, K) tails across dtypes.
    slot_map = cuda_i64([2, -1, 0, 3, -1, 1])
    for dtype in (_BF16, _FP16):
        w_i8 = make_moe_weights(
            4,
            208,
            144,
            weight_format="convrot_int8",
            group_size=16,
            dtype=dtype,
            device="cuda",
            seed=9866 + int(dtype is _FP16),
        )
        for rows in (40, 200, 320):
            x, wts = rand_x(rows, 208, dtype), rand_wts(rows, 2, dtype)
            ids = torch.randint(-1, 6, (rows, 2), device="cuda", dtype=torch.int64)
            out_act = torch.full_like(x, 0.5)
            out_exp = out_act.clone()
            res, launches = run_moe_and_record(
                x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_act, accumulate=True
            )
            assert res is out_act
            assert launches.count(_I8_GROUPED) == 2
            expected = reference_for_weights(
                x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_exp, accumulate=True
            )
            assert_matches_reference(res, expected, weight_format="convrot_int8", dtype=dtype)

    if MOE_GPU_AVAILABLE:
        w_t, w_i8 = make_trellis_pair(4, 192, 192, up_bs=None, seed=9870)
        for rows in (40, 200, 320, 400):
            x, ids, wts = rand_x(rows, 192), randint_ids(rows, 2, 4), rand_wts(rows, 2)
            assert torch.equal(call_moe(x, w_t, ids, wts), call_moe(x, w_i8, ids, wts))


@REQUIRE_MULTI_MOE_GPU
def test_gpu_trellis_executes_cleanly_on_non_current_device() -> None:
    torch.cuda.set_device(0)
    torch.manual_seed(9880)
    dev1 = torch.device("cuda:1")
    dev1_arch = getattr(torch.cuda.get_device_properties(1), "gcnArchName", "").split(":", 1)[0]
    dev1_rdna4 = torch.version.hip is not None and dev1_arch in ("gfx1200", "gfx1201")
    dev1_sm80_plus = sm80_plus_available(dev1)

    w = _trellis(4, 256, 128, device=dev1, seed=9881)
    for rows in (1, 4, 24):
        x = torch.randn((rows, 256), device=dev1, dtype=_BF16) * 0.25
        ids = torch.randint(0, 4, (rows, 2), device=dev1, dtype=torch.int64)
        wts = (torch.rand((rows, 2), device=dev1, dtype=_BF16) + 0.1).to(_BF16)
        out = call_moe(x, w, ids, wts)
        assert out.device == dev1
        assert torch.cuda.current_device() == 0
        if rows >= 24 or dev1_sm80_plus:
            assert_trellis_prefill_matches_oracle(out, x, w, ids, wts)
            if (dev1_sm80_plus or dev1_rdna4) and MOE_GPU_AVAILABLE:
                assert torch.equal(
                    out, call_moe(x, decode_trellis_moe_weights_to_int8(w), ids, wts)
                )
        else:
            assert_trellis_decode_matches_oracle(out, x, w, ids, wts, rdna4_device=dev1_rdna4)


@REQUIRE_MOE_GPU
def test_gpu_trellis_compile_dynamic_all_regimes() -> None:
    torch.manual_seed(980)
    weights = _trellis(4, 256, 256, seed=981)
    slot_map = cuda_i64([2, -1, 0, 3])

    def run_fn(inp, r_ids, r_wts, out_buf) -> torch.Tensor:
        return call_moe(
            prep_moe(inp, weights),
            weights,
            r_ids,
            r_wts,
            expert_to_slot=slot_map,
            out=out_buf,
            accumulate=True,
        )

    def _make_inputs(rows: int):
        x = rand_x(rows, 256, scale=1.0)
        return x, randint_ids(rows, 2, 4), rand_wts(rows, 2), torch.ones_like(x)

    # Start above top_k=2 so Dynamo duck-sizing does not specialize rows == top_k.
    assert_compile_dynamic(
        run_fn,
        frame_rows=(3, 8, 12, 32),
        extra_rows=(1,),
        make_inputs=_make_inputs,
        exact=False,
        rtol=1e-4,
        atol=1e-4,
        inplace_arg=3,
    )


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    "rows",
    [pytest.param(1, id="m1"), pytest.param(4, id="batched"), pytest.param(32, id="prefill")],
)
def test_gpu_trellis_cuda_graph_replay(rows: int) -> None:
    torch.manual_seed(990 + rows)
    w = _trellis(4, 256, 256, seed=991 + rows)
    assert_moe_cuda_graph_patterns(
        rows,
        256,
        lambda xb, ib, wb, sm, ob: call_moe(
            xb, w, ib, wb, expert_to_slot=sm, out=ob, accumulate=True
        ),
        lambda act, exp: torch.testing.assert_close(act, exp, rtol=1e-4, atol=1e-4),
    )


@REQUIRE_MOE_GPU
def test_gpu_trellis_reference_cuda_graph_replay() -> None:
    torch.manual_seed(995)
    w = _trellis(4, 256, 256, seed=996)
    assert_moe_cuda_graph_patterns(
        2,
        256,
        lambda xb, ib, wb, sm, ob: reference_for_weights(
            xb, w, ib, wb, expert_to_slot=sm, out=ob, accumulate=True, on_cpu=False
        ),
        lambda act, exp: torch.testing.assert_close(act, exp, rtol=1e-4, atol=1e-4),
    )


@REQUIRE_CUDA_GPU
def test_gpu_sm70_trellis_gelu_tanh_rejects_without_mutating_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(1009)
    weights = _trellis(3, 256, 256, act="gelu_tanh", dtype=_FP16, seed=1010)
    x = rand_x(2, 256, _FP16, scale=1.0)
    ids, slot_map = cuda_i64([[0, 2], [1, 0]]), cuda_i64([2, -1, 0])
    wts = torch.tensor([[0.6, 0.4], [0.25, 0.75]], device="cuda", dtype=_FP16)
    out = torch.full_like(x, -5.0)
    out_ver = out._version

    # Initialize Triton driver before stubbing torch.version.hip so isolated ROCm runs keep HIP.
    assert triton.runtime.driver.active is not None
    mock_cuda_target(monkeypatch, (7, 0))

    def _call() -> None:
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out)

    _, launches = record_triton_launches(_call)
    assert launches == []
    assert torch.all(out == -5.0)
    assert out._version == out_ver


def _pack_trellis_split_arena_moe(
    w_contig: MoEFixture,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, MoEFixture]:
    """Pack Trellis MoE fixed metadata into one meta_slab and bitstreams into one shared arena."""
    gu_src, dn_src = w_contig.gate_up, w_contig.down
    assert isinstance(gu_src, ConvRotTrellisTensor)
    assert isinstance(dn_src, ConvRotTrellisTensor)
    assert gu_src.row_offsets is not None
    assert dn_src.row_offsets is not None
    assert gu_src.slot_offsets is not None
    assert dn_src.slot_offsets is not None

    device, num_slots = gu_src.bitstreams.device, w_contig.num_slots
    meta_slab, views = pack_interleaved_slot_slab(
        [
            gu_src.scale,
            gu_src.block_scales,
            dn_src.scale,
            dn_src.block_scales,
            gu_src.row_offsets,
            dn_src.row_offsets,
        ]
    )
    chunks: list[torch.Tensor] = []
    up_offs, dn_offs = [0] * num_slots, [0] * num_slots
    cursor, gap = 0, 16
    for s in reversed(range(num_slots)):
        for proj, dst, pad_byte in ((gu_src, up_offs, 0x5A), (dn_src, dn_offs, 0xA5)):
            assert proj.slot_offsets is not None
            assert proj.row_offsets is not None
            start = int(proj.slot_offsets[s].item())
            length = int(proj.row_offsets[s, -1].item()) * proj.block_scales.shape[2]
            dst[s] = cursor
            chunks.append(proj.bitstreams[start : start + length].clone())
            chunks.append(torch.full((gap,), pad_byte, dtype=torch.uint8, device=device))
            cursor += length + gap
    arena = torch.cat(chunks)
    up_so = torch.tensor(up_offs, dtype=torch.int64, device=device)
    dn_so = torch.tensor(dn_offs, dtype=torch.int64, device=device)

    def _wrap(v_sc, v_bs, v_ro, so, bsz: int) -> ConvRotTrellisTensor:
        return ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": arena,
                "scale": v_sc,
                "block_scales": v_bs,
                "row_offsets": v_ro,
                "slot_offsets": so,
            },
            {"block_size": bsz, "group_size": w_contig.group_size, "dtype": w_contig.logical_dtype},
        )

    gu = _wrap(views[0], views[1], views[4], up_so, gu_src.block_size)
    dn = _wrap(views[2], views[3], views[5], dn_so, dn_src.block_size)
    assert gu.bitstreams is arena
    assert dn.bitstreams is arena
    assert gu.slot_offsets is up_so
    assert dn.slot_offsets is dn_so
    return meta_slab, arena, up_so, dn_so, replace(w_contig, gate_up=gu, down=dn)


@REQUIRE_MOE_GPU
def test_gpu_trellis_split_arena_mixed_bpw_in_place_rebind_compile_and_cudagraph() -> None:
    """Shared 1-D Trellis payload arena + in-place slot_offsets swap under compile & CUDAGraph."""
    torch.manual_seed(1430)
    slot_map = cuda_i64([0, -1, 1, 2, -1, 3, 4, 5])
    w_contig = make_trellis_weights(6, 128, 64, up_bs=64, seed=1431)
    meta_slab, _arena, up_so, dn_so, w_arena = _pack_trellis_split_arena_moe(w_contig)
    gu, dn = w_arena.gate_up, w_arena.down
    assert isinstance(gu, ConvRotTrellisTensor)
    assert isinstance(dn, ConvRotTrellisTensor)

    # Eager parity across decode (rows=1), batched (rows=4), and prefill (rows=40) + accumulate.
    for rows in (1, 4, 40):
        x, ids, wts = (
            rand_x(rows, 128, scale=1.0),
            randint_ids(rows, 2, slot_map.shape[0]),
            softmax_wts(rows, 2),
        )
        assert torch.equal(
            call_moe(x, w_arena, ids, wts, expert_to_slot=slot_map),
            call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map),
        )
        out_c = rand_x(rows, 128, scale=1.0)
        out_a = out_c.clone()
        call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map, out=out_c, accumulate=True)
        call_moe(x, w_arena, ids, wts, expert_to_slot=slot_map, out=out_a, accumulate=True)
        assert torch.equal(out_a, out_c)

    # torch.compile(fullgraph=True, dynamic=True) + CUDAGraph capture & in-place slot swap.
    torch.compiler.reset()
    try:
        compiled_moe = torch.compile(
            lambda x_in, ids_in, wts_in: moe_ffn(
                x_in, gu, dn, ids_in, wts_in, expert_to_slot=slot_map
            ),
            fullgraph=True,
            dynamic=True,
        )
        for rows in (1, 16):
            x, ids, wts = (
                rand_x(rows, 128, scale=1.0),
                randint_ids(rows, 2, slot_map.shape[0]),
                const_wts(rows, 2, 0.5),
            )
            assert torch.equal(
                compiled_moe(x, ids, wts), call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map)
            )

        x_buf, ids_buf = rand_x(1, 128, scale=1.0), cuda_i64([[0, 7]])
        wts_buf = torch.tensor([[0.75, 0.25]], device="cuda", dtype=_BF16)
        out_buf = torch.full_like(x_buf, 1.0)
        call_moe(x_buf, w_arena, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)

        def _swap_slots_and_refresh() -> None:
            for buf in (meta_slab, up_so, dn_so):
                tmp = buf[0].clone()
                buf[0].copy_(buf[5])
                buf[5].copy_(tmp)
            x_buf.copy_(torch.randn_like(x_buf))
            out_buf.fill_(1.0)

        assert_graph_replay(
            lambda: call_moe(
                x_buf, w_arena, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf
            ),
            before_replay=_swap_slots_and_refresh,
        )
        swapped_map = slot_map.clone()
        swapped_map[0], swapped_map[7] = 5, 0
        expected = call_moe(x_buf, w_contig, ids_buf, wts_buf, expert_to_slot=swapped_map)
        assert torch.equal(out_buf, expected)
        assert torch.equal(compiled_moe(x_buf, ids_buf, wts_buf), expected)
    finally:
        torch.compiler.reset()


@REQUIRE_MOE_GPU
def test_gpu_trellis_var1d_aligned_and_batched_single_warp() -> None:
    torch.manual_seed(1450)
    # 4B-aligned 1-D slots across <=4 bpw, mixed <=6 bpw, and odd slot counts.
    for num_slots, bpw in ((32, 4.0), (32, 5.0), (19, 5.0)):
        w = make_trellis_weights(
            num_slots, 512, 512, bpw=bpw, seed=1451 + num_slots + int(bpw * 10)
        )
        for rows in (1, 4):
            x = rand_x(rows, 512, scale=1.0)
            ids = cuda_i64([[(r * 3 + k) % num_slots for k in range(4)] for r in range(rows)])
            wts = softmax_wts(rows, 4)
            assert_matches_reference(
                call_moe(prep_moe(x, w), w, ids, wts),
                reference_for_weights(x, w, ids, wts),
                weight_format="convrot_trellis",
                dtype=_BF16,
            )

    # Dynamic compile, non-default stream warmup + CUDAGraph replay, and SM80+ exact launches.
    w_g = make_trellis_weights(32, 512, 512, bpw=4.0, seed=1460)
    x4 = rand_x(4, 512, scale=1.0)
    ids4 = torch.stack([torch.randperm(32, device="cuda")[:4] for _ in range(4)]).to(torch.int64)
    wts4 = const_wts(4, 4, 0.25)
    prep4 = prep_moe(x4, w_g)
    ref4 = reference_for_weights(x4, w_g, ids4, wts4)
    assert_compiled_once(w_g, x4, ids4, wts4, ref4, exact=False)

    out_graph = torch.full_like(x4, 1.0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call_moe(prep4, w_g, ids4, wts4, out=out_graph)
    torch.cuda.current_stream().wait_stream(stream)
    assert_graph_replay(
        lambda: call_moe(prep4, w_g, ids4, wts4, out=out_graph),
        before_replay=lambda: out_graph.fill_(1.0),
    )
    assert_matches_reference(out_graph, ref4, weight_format="convrot_trellis", dtype=_BF16)

    if sm80_plus_available():
        _, launches = run_moe_and_record(prep4, w_g, ids4, wts4, out=out_graph)
        assert launches == [
            "moe_bucket_tokens_kernel",
            "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel",
            "moe_int8_activate_quant_kernel",
            "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel",
            "moe_m1_weighted_reduce_kernel",
        ]


def _make_uniform_3d_trellis_pair(
    num_slots: int,
    hidden: int,
    inter: int,
    *,
    block_size: int,
    bpb: int,
    strided_slab: bool,
    seed: int,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, ConvRotTrellisTensor, ConvRotTrellisTensor]:
    """Return ``(gu_u, dn_u, gu_v, dn_v)`` with identical bytes in uniform vs variable storage."""
    gen = torch.Generator().manual_seed(seed)

    def _build(out_f: int, in_f: int) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor]:
        u_w = make_trellis_3d(
            num_slots,
            out_f,
            in_f,
            block_size=block_size,
            group_size=64,
            dtype=_BF16,
            device="cuda",
            bytes_per_block=bpb,
            uniform_3d=True,
            generator=gen,
        )
        v_w = uniform_to_variable(u_w)
        if strided_slab:
            tensors, meta = u_w.as_storage()
            row_bytes = int(tensors["bitstreams"].shape[2])
            pad = (8 if block_size == 256 else 4) * 3
            slab = torch.randint(
                0, 256, (num_slots, out_f * row_bytes + pad), dtype=torch.uint8, device="cuda"
            )
            bs_view = slab[:, : out_f * row_bytes].view(num_slots, out_f, row_bytes)
            bs_view.copy_(tensors["bitstreams"])
            u_w = ConvRotTrellisTensor.from_storage({**tensors, "bitstreams": bs_view}, meta)
        return u_w, v_w

    gu_u, gu_v = _build(2 * inter, hidden)
    dn_u, dn_v = _build(hidden, inter)
    return gu_u, dn_u, gu_v, dn_v


@REQUIRE_MOE_GPU
@pytest.mark.parametrize("strided_slab", [False, True], ids=["contiguous", "strided-1dma-slab"])
@pytest.mark.parametrize(
    ("block_size", "bpb", "rows", "top_k"),
    [
        (256, 112, 1, 4),
        (256, 112, 4, 2),
        (256, 112, 64, 2),
        (128, 56, 4, 2),
        (32, 16, 32, 2),
    ],
    ids=["m1-bs256", "m4-batched-bs256", "m64-prefill-bs256", "m4-bs128", "m32-bs32-scratch"],
)
def test_gpu_uniform_3d_moe_contiguous_strided_mixed_and_compile(
    strided_slab: bool, block_size: int, bpb: int, rows: int, top_k: int
) -> None:
    """Verify native 3-D uniform MoE (contiguous, outer-strided slab, mixed) across all regimes."""
    torch.manual_seed(76660 + rows + block_size)
    gu_u, dn_u, gu_v, dn_v = _make_uniform_3d_trellis_pair(
        6,
        256,
        256,
        block_size=block_size,
        bpb=bpb,
        strided_slab=strided_slab,
        seed=76661 + rows + block_size + int(strided_slab),
    )
    for t in (gu_u, dn_u):
        assert t.row_offsets is None
        assert t.slot_offsets is None
        if strided_slab:
            assert not t.bitstreams.is_contiguous()

    x, ids, wts = (
        rand_x(rows, 256, scale=0.1),
        randint_ids(rows, top_k, 6),
        softmax_wts(rows, top_k),
    )
    with torch.inference_mode():
        ref = moe_ffn(x, gu_v, dn_v, ids, wts)
        out_u, launches = record_triton_launches(lambda: moe_ffn(x, gu_u, dn_u, ids, wts))
        torch.testing.assert_close(out_u, ref, rtol=0, atol=0)
        if block_size >= 128 and (sm80_plus_available() or rdna4_available()):
            assert any("trellis" in n for n in launches), launches

        # Mixed projections: gate_up uniform + down variable-row, and vice versa.
        torch.testing.assert_close(moe_ffn(x, gu_u, dn_v, ids, wts), ref, rtol=0, atol=0)
        torch.testing.assert_close(moe_ffn(x, gu_v, dn_u, ids, wts), ref, rtol=0, atol=0)

        # In-place accumulate (moe_ffn_).
        acc_u = torch.full_like(x, 0.25)
        acc_v = acc_u.clone()
        moe_ffn(x, gu_u, dn_u, ids, wts, out=acc_u, accumulate=True)
        moe_ffn(x, gu_v, dn_v, ids, wts, out=acc_v, accumulate=True)
        torch.testing.assert_close(acc_u, acc_v, rtol=0, atol=0)

        # torch.compile(fullgraph=True, dynamic=True) on uniform 3-D MoE.
        if rows in (1, 4, 64) and block_size == 256:
            assert_compiled_once(MoEFixture(gate_up=gu_u, down=dn_u), x, ids, wts, ref)
