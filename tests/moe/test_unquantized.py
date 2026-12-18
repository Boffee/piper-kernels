"""Contract, reference, and GPU tests for unquantized MoE."""

from __future__ import annotations

import pytest
import torch
import triton
from torch._dynamo.testing import CompileCounter
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.ops import Norm, moe_ffn
from piper_kernels.weights import ConvRotInt8Tensor

from ._helpers import (
    REQUIRE_MOE_GPU,
    MoEFixture,
    call_moe,
    make_dense_weights,
    prep_moe,
    reference_for_weights,
    wrap_in_interleaved_slab,
)


def test_unquantized_moe_weights_constructors_and_validation() -> None:
    gu = torch.randn((3, 48, 32), dtype=torch.bfloat16)
    dn = torch.randn((3, 32, 24), dtype=torch.bfloat16)
    w = MoEFixture.from_unquantized(gu, dn)
    assert w.weight_format == "unquantized"
    assert w.group_size == 0
    assert w.gate_up_scale is None
    assert w.down_scale is None
    assert w.num_slots == 3
    assert w.hidden_size == 32
    assert w.intermediate_size == 24
    assert w.gate_up_qdata.data_ptr() == gu.data_ptr()
    assert w.down_qdata.data_ptr() == dn.data_ptr()

    # Interleaved slab views remain zero-copy plain 3-D tensors.
    slab, w_slab = wrap_in_interleaved_slab(w)
    slab_ptr = slab.untyped_storage().data_ptr()
    assert w_slab.gate_up_qdata.untyped_storage().data_ptr() == slab_ptr
    assert w_slab.down_qdata.untyped_storage().data_ptr() == slab_ptr

    x = torch.randn((2, 32), dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
    wts = torch.full((2, 2), 0.5, dtype=torch.bfloat16)

    # Validation errors on moe_ffn: bad dtypes, mismatched formats, non-3D weights, non-slot-contig.
    with pytest.raises(ValueError, match="dtype"):
        moe_ffn(x, gu.to(torch.int8), dn.to(torch.int8), ids, wts)
    with pytest.raises(ValueError, match="share dtype"):
        moe_ffn(x, gu, dn.to(torch.float16), ids, wts)
    with pytest.raises(ValueError, match="3-D"):
        moe_ffn(x, gu[0], dn, ids, wts)
    gu_t = torch.randn((3, 32, 48), dtype=torch.bfloat16).transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous per expert slot"):
        moe_ffn(x, gu_t, dn, ids, wts)
    gu_i8 = ConvRotInt8Tensor.from_hp(
        torch.randn((3, 128, 64), dtype=torch.bfloat16), group_size=64
    )
    dn_fp = torch.randn((3, 64, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="same weight format"):
        moe_ffn(torch.randn((2, 64), dtype=torch.bfloat16), gu_i8, dn_fp, ids, wts)
    dn_i8_gs16 = ConvRotInt8Tensor.from_hp(
        torch.randn((3, 64, 64), dtype=torch.bfloat16), group_size=16
    )
    with pytest.raises(ValueError, match="share group_size"):
        moe_ffn(torch.randn((2, 64), dtype=torch.bfloat16), gu_i8, dn_i8_gs16, ids, wts)

    # Zero-slot unquantized storage works on meta without error.
    meta_y = moe_ffn(
        torch.empty((2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((0, 48, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((0, 32, 24), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 2), dtype=torch.int64, device="meta"),
        torch.empty((2, 2), dtype=torch.bfloat16, device="meta"),
    )
    assert meta_y.shape == (2, 32)


def test_unquantized_moe_cpu_and_autograd_rejection() -> None:
    gu = torch.randn((3, 48, 32), dtype=torch.bfloat16)
    dn = torch.randn((3, 32, 24), dtype=torch.bfloat16)
    w = MoEFixture.from_unquantized(gu, dn)
    gu_grad = gu.clone().requires_grad_(True)
    w_grad = MoEFixture.from_unquantized(gu_grad, dn)
    x = torch.randn((2, 32), dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
    wts = torch.full((2, 2), 0.5, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="autograd"):
        call_moe(x, w_grad, ids, wts)

    # out aliasing weight storage is rejected cleanly.
    alias_out = gu[0, :2, :]
    with pytest.raises(ValueError, match="alias"):
        call_moe(x, w, ids, wts, out=alias_out)

    # CPU execution and prepare_input reject cleanly without mutating out.
    out_buf = torch.full_like(x, 3.0)
    out_version = out_buf._version
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        call_moe(x, w, ids, wts)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        call_moe(x, w, ids, wts, out=out_buf)
    assert torch.equal(out_buf, torch.full_like(x, 3.0))
    assert out_buf._version == out_version
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        prep_moe(x, w)


def test_unquantized_moe_meta_and_fake_tensor_tracing() -> None:
    meta_w = MoEFixture.from_unquantized(
        torch.empty((3, 48, 32), device="meta", dtype=torch.bfloat16),
        torch.empty((3, 32, 24), device="meta", dtype=torch.bfloat16),
    )
    _, meta_slab = wrap_in_interleaved_slab(meta_w)
    meta_x = torch.empty((3, 32), device="meta", dtype=torch.bfloat16)
    meta_prep = prep_moe(meta_x, meta_slab)
    assert meta_prep.format == "unquantized"
    assert meta_prep.scale is None
    assert meta_prep.data.device.type == "meta"
    meta_out = call_moe(
        meta_prep,
        meta_slab,
        torch.empty((3, 2), device="meta", dtype=torch.int64),
        torch.empty((3, 2), device="meta", dtype=torch.bfloat16),
    )
    assert meta_out.shape == meta_x.shape
    assert meta_out.device.type == "meta"

    with FakeTensorMode():
        fake_slab = torch.empty((3, 48 * 32 + 32 * 24 + 64), device="meta", dtype=torch.bfloat16)
        fake_gu = fake_slab.as_strided((3, 48, 32), (fake_slab.stride(0), 32, 1), storage_offset=0)
        fake_dn = fake_slab.as_strided(
            (3, 32, 24), (fake_slab.stride(0), 24, 1), storage_offset=48 * 32
        )
        fake_w = MoEFixture.from_unquantized(fake_gu, fake_dn)
        fake_x = torch.empty((4, 32), device="meta", dtype=torch.bfloat16)
        fake_y = call_moe(
            fake_x,
            fake_w,
            torch.empty((4, 2), device="meta", dtype=torch.int64),
            torch.empty((4, 2), device="meta", dtype=torch.bfloat16),
        )
        assert fake_y.shape == fake_x.shape
        assert fake_y.dtype is torch.bfloat16


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_unquantized_moe_reference_matches_oracle(dtype: torch.dtype) -> None:
    torch.manual_seed(1410)
    num_slots, hidden, inter = 4, 77, 35
    slot_map = torch.tensor([0, -1, 1, 2, -1, 3], dtype=torch.int64)
    for act_fn, up_first, g_bound, u_bound in (
        ("swiglu", False, None, None),
        ("swiglu", True, None, None),
        ("swiglu", False, 2.5, 3.0),
        ("gelu_tanh", False, None, None),
    ):
        gu_hp, dn_hp = make_dense_weights(
            num_slots, hidden, inter, activation_fn=act_fn, dtype=dtype, seed=1411
        )
        w = MoEFixture.from_unquantized(
            gu_hp,
            dn_hp,
            activation_fn=act_fn,
            up_first=up_first,
            gate_bound=g_bound,
            up_bound=u_bound,
        )
        _, w_slab = wrap_in_interleaved_slab(w)
        x = torch.randn((3, hidden), dtype=dtype)
        ids = torch.randint(0, slot_map.shape[0], (3, 2), dtype=torch.int64)
        wts = torch.softmax(torch.randn((3, 2), dtype=torch.float32), dim=-1).to(dtype)
        ref_c = reference_for_weights(x, w, ids, wts, expert_to_slot=slot_map)
        ref_s = reference_for_weights(x, w_slab, ids, wts, expert_to_slot=slot_map)
        assert torch.equal(ref_c, ref_s)
        assert ref_c.dtype is dtype
        assert ref_c.shape == x.shape


@pytest.mark.gpu
@REQUIRE_MOE_GPU
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gpu_unquantized_moe_correctness_and_features(dtype: torch.dtype) -> None:
    torch.manual_seed(1430)
    device = torch.device("cuda")
    num_slots = 6
    slot_map = torch.tensor([0, -1, 1, 2, -1, 3, 4, 5], device=device, dtype=torch.int64)
    rtol, atol = (
        (2e-2, 2e-2)
        if dtype is torch.bfloat16
        else ((5e-3, 5e-3) if dtype is torch.float16 else (1e-4, 1e-4))
    )

    for hidden, inter, act_fn, up_first, g_bound, u_bound in (
        (128, 64, "swiglu", False, None, None),
        (77, 35, "swiglu", True, None, None),
        (96, 48, "swiglu", False, 2.0, 2.5),
        (80, 40, "gelu_tanh", False, None, None),
    ):
        gu_hp, dn_hp = make_dense_weights(
            num_slots,
            hidden,
            inter,
            activation_fn=act_fn,
            dtype=dtype,
            device=device,
            seed=1431,
        )
        w = MoEFixture.from_unquantized(
            gu_hp,
            dn_hp,
            activation_fn=act_fn,
            up_first=up_first,
            gate_bound=g_bound,
            up_bound=u_bound,
        )
        _slab, w_slab = wrap_in_interleaved_slab(w)
        for rows in (1, 4, 24, 96):
            x = torch.randn((rows, hidden), device=device, dtype=dtype)
            ids = torch.randint(0, slot_map.shape[0], (rows, 3), device=device, dtype=torch.int64)
            wts = torch.softmax(
                torch.randn((rows, 3), device=device, dtype=torch.float32), dim=-1
            ).to(dtype)
            y_c = call_moe(x, w, ids, wts, expert_to_slot=slot_map)
            y_s = call_moe(x, w_slab, ids, wts, expert_to_slot=slot_map)
            assert torch.equal(y_c, y_s)
            ref = reference_for_weights(x, w, ids, wts, expert_to_slot=slot_map).to(device)
            torch.testing.assert_close(y_s, ref, rtol=rtol, atol=atol)

    # prepare_input (residual + norm_weight + norm_out), accumulate, all-miss, and out is x.
    gu_hp, dn_hp = make_dense_weights(num_slots, 128, 64, dtype=dtype, device=device, seed=1432)
    _slab, w_slab = wrap_in_interleaved_slab(MoEFixture.from_unquantized(gu_hp, dn_hp))
    x1 = torch.randn((1, 128), device=device, dtype=dtype)
    residual = torch.randn((1, 128), device=device, dtype=dtype)
    norm_weight = torch.randn((128,), device=device, dtype=dtype)
    norm_out = torch.empty_like(x1)
    prepared = prep_moe(
        x1, w_slab, residual=residual, norm=Norm.rms(norm_weight), norm_out=norm_out
    )
    assert prepared.format == "unquantized"
    assert prepared.scale is None
    assert prepared.data.untyped_storage().data_ptr() != norm_out.untyped_storage().data_ptr()
    assert prepared.data.untyped_storage().data_ptr() != x1.untyped_storage().data_ptr()
    # Two-wave reuse of prepared_input while accumulating into caller-owned norm_out in-place.
    norm_snapshot = norm_out.clone()
    ids1 = torch.tensor([[0, 2]], device=device, dtype=torch.int64)
    wts1 = torch.tensor([[0.6, 0.4]], device=device, dtype=dtype)
    ids2 = torch.tensor([[3, 5]], device=device, dtype=torch.int64)
    wts2 = torch.tensor([[0.7, 0.3]], device=device, dtype=dtype)
    call_moe(
        prepared,
        w_slab,
        ids1,
        wts1,
        expert_to_slot=slot_map,
        out=norm_out,
        accumulate=True,
    )
    call_moe(
        prepared,
        w_slab,
        ids2,
        wts2,
        expert_to_slot=slot_map,
        out=norm_out,
        accumulate=True,
    )
    ref_waves = reference_for_weights(
        norm_snapshot,
        w_slab,
        ids1,
        wts1,
        expert_to_slot=slot_map,
        out=norm_snapshot.clone(),
        accumulate=True,
    )
    ref_waves = reference_for_weights(
        norm_snapshot,
        w_slab,
        ids2,
        wts2,
        expert_to_slot=slot_map,
        out=ref_waves,
        accumulate=True,
    ).to(device)
    torch.testing.assert_close(norm_out, ref_waves, rtol=rtol, atol=atol)

    # All-miss leaves caller-owned out untouched.
    out_miss = torch.randn((4, 128), device=device, dtype=dtype)
    out_miss_orig = out_miss.clone()
    call_moe(
        torch.randn((4, 128), device=device, dtype=dtype),
        w_slab,
        torch.full((4, 2), 1, device=device, dtype=torch.int64),
        torch.full((4, 2), 0.5, device=device, dtype=dtype),
        expert_to_slot=slot_map,
        out=out_miss,
        accumulate=True,
    )
    assert torch.equal(out_miss, out_miss_orig)


@pytest.mark.gpu
@REQUIRE_MOE_GPU
def test_gpu_unquantized_moe_compile_cudagraph_and_opcheck() -> None:
    torch.manual_seed(1435)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    slot_map = torch.tensor([0, -1, 1, 2, -1, 3, 4, 5], device=device, dtype=torch.int64)
    gu_hp, dn_hp = make_dense_weights(6, 128, 64, dtype=dtype, device=device, seed=1436)
    w_contig = MoEFixture.from_unquantized(gu_hp, dn_hp)
    _slab, w_slab = wrap_in_interleaved_slab(w_contig)

    # CUDA Graph capture & replay on strided unquantized slab across decode and prefill.
    for rows in (1, 24):
        x_buf = torch.randn((rows, 128), device=device, dtype=dtype)
        ids_buf = torch.randint(0, slot_map.shape[0], (rows, 2), device=device, dtype=torch.int64)
        wts_buf = torch.full((rows, 2), 0.5, device=device, dtype=dtype)
        out_buf = torch.empty_like(x_buf)
        call_moe(x_buf, w_slab, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call_moe(x_buf, w_slab, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)
        x_buf.copy_(torch.randn_like(x_buf))
        graph.replay()
        torch.cuda.synchronize()
        expected = call_moe(x_buf, w_contig, ids_buf, wts_buf, expert_to_slot=slot_map)
        assert torch.equal(out_buf, expected)

    # torch.compile(fullgraph=True, dynamic=True) on CUDA (dynamic rows > top_k).
    counter = CompileCounter()

    def _fn(inp: torch.Tensor, t_ids: torch.Tensor, t_wts: torch.Tensor) -> torch.Tensor:
        return call_moe(inp, w_slab, t_ids, t_wts, expert_to_slot=slot_map)

    compiled_fn = torch.compile(_fn, backend=counter, fullgraph=True, dynamic=True)
    for rows in (3, 5, 24):
        xc = torch.randn((rows, 128), device=device, dtype=dtype)
        idsc = torch.randint(0, slot_map.shape[0], (rows, 2), device=device, dtype=torch.int64)
        wtsc = torch.full((rows, 2), 0.5, device=device, dtype=dtype)
        yc = compiled_fn(xc, idsc, wtsc)
        refc = reference_for_weights(xc, w_slab, idsc, wtsc, expert_to_slot=slot_map).to(device)
        torch.testing.assert_close(yc, refc, rtol=2e-2, atol=2e-2)
    assert counter.frame_count == 1

    # opcheck on CUDA with None scales and stride(0) slab.
    xc = torch.randn((3, 128), device=device, dtype=dtype)
    idsc = torch.tensor([[0, 1], [1, 2], [2, 0]], device=device, dtype=torch.int32)
    wtsc = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]], device=device, dtype=torch.float32)
    base_args = (xc, idsc, wtsc, w_slab.gate_up_qdata, None, w_slab.down_qdata, None)
    res = torch.library.opcheck(
        torch.ops.piper_kernels.moe_ffn.default, base_args, {"group_size": 0}
    )
    assert set(res.values()) == {"SUCCESS"}
    out_op = torch.zeros_like(xc)
    res_in = torch.library.opcheck(
        torch.ops.piper_kernels.moe_ffn_.default,
        (*base_args, out_op),
        {"group_size": 0, "accumulate": True},
    )
    assert set(res_in.values()) == {"SUCCESS"}


@pytest.mark.gpu
@REQUIRE_MOE_GPU
def test_gpu_unquantized_moe_prepare_input_rejects_unsupported_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda")
    gu_hp, dn_hp = make_dense_weights(2, 128, 64, dtype=torch.bfloat16, device=device, seed=1437)
    w = MoEFixture.from_unquantized(gu_hp, dn_hp)
    x = torch.randn((2, 128), device=device, dtype=torch.bfloat16)
    residual = torch.randn((2, 128), device=device, dtype=torch.bfloat16)
    residual_orig = residual.clone()
    residual_ver = residual._version
    norm_weight = torch.randn((128,), device=device, dtype=torch.bfloat16)
    norm_out = torch.randn((2, 128), device=device, dtype=torch.bfloat16)
    norm_out_orig = norm_out.clone()
    norm_out_ver = norm_out._version

    monkeypatch.setattr(triton.runtime, "driver", None)
    with pytest.raises(ValueError, match="supported CUDA or ROCm GPU"):
        prep_moe(x, w, residual=residual)
    assert torch.equal(residual, residual_orig)
    assert residual._version == residual_ver

    with pytest.raises(ValueError, match="supported CUDA or ROCm GPU"):
        prep_moe(x, w, residual=residual, norm=Norm.rms(norm_weight), norm_out=norm_out)
    assert torch.equal(residual, residual_orig)
    assert residual._version == residual_ver
    assert torch.equal(norm_out, norm_out_orig)
    assert norm_out._version == norm_out_ver

    with pytest.raises(ValueError, match="supported CUDA or ROCm GPU"):
        prep_moe(x, w)
