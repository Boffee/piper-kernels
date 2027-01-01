"""Decode fused gate, prepare_for ConvRot epilogue, and lockfree quant tests."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import pytest
import torch
from _accelerators import rdna4_available
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend

from piper_kernels.attention import TrellisKVPagePool, freeze_trellis_kv_pages_, trellis_attention
from piper_kernels.attention._trellis_kv.reference import trellis_kv_attention_reference
from piper_kernels.ops import GraphWorkspace, PreparedActivation, linear, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

from ._helpers import (
    OPCHECK_UTILS,
    REQUIRE_TRELLIS_KV_GPU,
    cosine_sim,
    make_peaky_query,
    make_structured_kv,
)

_BF16, _FP32, _I32 = torch.bfloat16, torch.float32, torch.int32


def _i32(vals: Any, dev: torch.device) -> torch.Tensor:
    return torch.tensor(vals, dtype=_I32, device=dev)


def _bf16(shape: tuple[int, ...], dev: torch.device, scale: float = 1.0) -> torch.Tensor:
    out = torch.randn(shape, dtype=_BF16, device=dev)
    return out if scale == 1.0 else out * scale


def _make_pool_pt(
    num_pages: int,
    kv_heads: int,
    head_dim: int,
    dev: torch.device,
    *,
    batch: int = 2,
    pt_tok: int = 16,
    seed: int = 0,
) -> tuple[TrellisKVPagePool, torch.Tensor | None, torch.Tensor | None]:
    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, head_dim, page_tokens=pt_tok, key_bpw=4, value_bpw=4, device=dev
    )
    if num_pages == 0:
        return pool, None, None
    rk, rv = make_structured_kv(
        num_pages, kv_heads, pt_tok, head_dim, device=dev, dtype=_BF16, seed=seed
    )
    pids = torch.arange(num_pages, dtype=_I32, device=dev)
    freeze_trellis_kv_pages_(rk, rv, pool, pids)
    return pool, rk, pids.unsqueeze(0).expand(batch, -1).contiguous()


def _make_convrot_w(
    out_f: int,
    in_f: int,
    gs: int,
    dev: torch.device,
    *,
    scale: float = 0.05,
    static_scale: torch.Tensor | None = None,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, ConvRotInt8Tensor]:
    w_hp = torch.randn((out_f, in_f), dtype=_BF16, device=dev, generator=gen) * scale
    return w_hp, ConvRotInt8Tensor.from_hp(w_hp, group_size=gs, act_per_tensor_scale=static_scale)


def _make_sparse_inputs(
    rk: torch.Tensor, batch: int, seq_q: int, dev: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q = make_peaky_query(rk, batch, 16, seq_q, seed=seed)
    pt = torch.arange(8, dtype=_I32, device=dev).expand(batch, -1).contiguous()
    bi = torch.randint(0, 32, (batch, seq_q, 12), dtype=_I32, device=dev)
    nb = torch.full((batch, seq_q), 12, dtype=_I32, device=dev)
    return q, pt, bi, nb, _bf16((batch, seq_q, 16, 256), dev)


def _assert_convrot_parity(
    prep_fused: PreparedActivation,
    prep_ref: PreparedActivation,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    check_scale_rel: bool = False,
) -> None:
    assert prep_fused.scale is not None
    assert prep_ref.scale is not None
    # Fused path skips intermediate BF16 truncation, so INT8 codes match within <= 1 LSB.
    assert (prep_fused.data.int() - prep_ref.data.int()).abs().max().item() <= 1
    if check_scale_rel:
        rel = (prep_fused.scale - prep_ref.scale).abs() / prep_ref.scale.abs().clamp(min=1e-6)
        assert rel.max().item() <= 1e-2
    assert cosine_sim(linear(prep_fused, weight, bias), linear(prep_ref, weight, bias)) >= 0.9998


def _assert_fused_decode_parity(
    q: torch.Tensor,
    pool: TrellisKVPagePool,
    pt: torch.Tensor,
    npages: torch.Tensor,
    o_w: ConvRotInt8Tensor,
    *,
    bias: torch.Tensor | None = None,
    check_ref: bool = True,
    check_scale_rel: bool = True,
    **kwargs: Any,
) -> None:
    batch, seq_q, q_heads, head_dim = q.shape
    in_f = q_heads * head_dim
    out_fp, lse_fp = trellis_attention(q, pool, pt, npages, **kwargs, return_lse=True)
    if check_ref:
        ref_fp, ref_lse = trellis_kv_attention_reference(q, pool, pt, npages, **kwargs)
        assert cosine_sim(out_fp, ref_fp) >= 0.9998
        assert (lse_fp - ref_lse).abs().max().item() <= 0.05
    prep_f, lse_f = trellis_attention(
        q, pool, pt, npages, **kwargs, prepare_for=o_w, return_lse=True
    )
    assert isinstance(prep_f, PreparedActivation)
    assert (prep_f.format, prep_f.data.shape) == ("convrot_int8", (batch, seq_q, in_f))
    assert prep_f.scale is not None
    assert prep_f.scale.shape == (batch, seq_q)
    torch.testing.assert_close(lse_f, lse_fp, atol=1e-4, rtol=1e-4)
    _assert_convrot_parity(
        prep_f,
        prepare_input(out_fp.reshape(batch, seq_q, in_f), o_w),
        o_w,
        bias,
        check_scale_rel=check_scale_rel,
    )


# ---------------------------------------------------------------------------
# Meta Tracing and Validation (CPU-Only)
# ---------------------------------------------------------------------------


def test_trellis_decode_gate_and_prepare_for_meta_and_validation() -> None:
    """Validate attn_gate and prepare_for meta tracing and error contracts on meta/CPU."""
    meta = torch.device("meta")
    mpool = TrellisKVPagePool.empty(2, 2, 256, device=meta)
    w_sz = (512, 8 * 256)

    def _me(shape: tuple[int, ...], dtype: torch.dtype = _BF16) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device=meta)

    mq, mnp = _me((2, 3, 8, 256)), _me((2,), _I32)
    mg_full, mg_sc, m_sc = _me((2, 3, 8, 256)), _me((2, 3, 8, 1), _FP32), _me((), _FP32)
    mint8_w = ConvRotInt8Tensor.from_quantized(
        _me(w_sz, torch.int8), _me((512,), _FP32), group_size=256, logical_dtype=_BF16
    )
    mint8_st = ConvRotInt8Tensor.from_quantized(
        mint8_w.qdata, mint8_w.scale, group_size=64, logical_dtype=_BF16, act_per_tensor_scale=m_sc
    )

    out_g = trellis_attention(mq, mpool, None, mnp, attn_gate=mg_full)
    assert (out_g.shape, out_g.dtype) == ((2, 3, 8, 256), _BF16)

    prep_d, lse_d = trellis_attention(
        mq, mpool, None, mnp, attn_gate=mg_sc, prepare_for=_me(w_sz), return_lse=True
    )
    assert isinstance(prep_d, PreparedActivation)
    assert (prep_d.format, prep_d.data.shape, prep_d.data.dtype, prep_d.scale) == (
        "unquantized",
        (2, 3, 8 * 256),
        _BF16,
        None,
    )
    assert (lse_d.shape, lse_d.dtype) == ((2, 3, 8), _FP32)

    prep_q = trellis_attention(mq, mpool, None, mnp, attn_gate=mg_full, prepare_for=mint8_w)
    assert isinstance(prep_q, PreparedActivation)
    assert (prep_q.format, prep_q.data.shape, prep_q.data.dtype, prep_q.group_size) == (
        "convrot_int8",
        (2, 3, 8 * 256),
        torch.int8,
        256,
    )
    assert prep_q.scale is not None
    assert (prep_q.scale.shape, prep_q.input_scale_source) == ((2, 3), None)

    prep_s, lse_s = trellis_attention(mq, mpool, None, mnp, prepare_for=mint8_st, return_lse=True)
    assert isinstance(prep_s, PreparedActivation)
    assert (prep_s.format, prep_s.group_size, lse_s.shape) == ("convrot_int8", 64, (2, 3, 8))
    assert prep_s.input_scale_source is m_sc

    for exc, msg, kw in (
        (ValueError, "attn_gate must have shape", {"attn_gate": _me((2, 3, 8, 4))}),
        (
            ValueError,
            "attn_gate must use float16, bfloat16, float32",
            {"attn_gate": _me((2, 3, 8, 1), _I32)},
        ),
        (TypeError, r"prepare_for must be a torch\.Tensor or None", {"prepare_for": "bad"}),
        (ValueError, "prepare_for weight must be 2-D", {"prepare_for": _me((2, *w_sz))}),
        (ValueError, "prepare_for weight in_features", {"prepare_for": _me((512, 1024))}),
        (ValueError, "prepare_for weight dtype", {"prepare_for": _me(w_sz, torch.float16)}),
        (
            ValueError,
            "prepare_for weight must be on",
            {"prepare_for": torch.empty(w_sz, dtype=_BF16)},
        ),
        (ValueError, "negated or conjugated", {"prepare_for": torch._neg_view(_me(w_sz))}),
    ):
        with pytest.raises(exc, match=msg):
            trellis_attention(mq, mpool, None, mnp, **kw)  # type: ignore[arg-type]

    cpool = TrellisKVPagePool.empty(2, 2, 128, device=torch.device("cpu"))
    cq, cnp = torch.randn((1, 1, 4, 128), dtype=_BF16), torch.tensor([1], dtype=_I32)
    cw = ConvRotInt8Tensor.from_hp(torch.randn((256, 4 * 128), dtype=_BF16), group_size=256)
    cw_grad = torch.randn((256, 4 * 128), dtype=_BF16, requires_grad=True)
    for exc, msg, kw in (
        (
            ValueError,
            "requires a supported CUDA or ROCm GPU",
            {"attn_gate": torch.randn_like(cq), "prepare_for": cw},
        ),
        (
            RuntimeError,
            "does not support autograd",
            {"attn_gate": torch.randn_like(cq).requires_grad_()},
        ),
        (RuntimeError, "does not support autograd", {"prepare_for": cw_grad}),
    ):
        with pytest.raises(exc, match=msg):
            trellis_attention(cq, cpool, None, cnp, **kw)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Fused Gate, prepare_for Parity, Edge Cases, opcheck, Compile, and Graphs
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("group_size", [16, 64, 256])
@pytest.mark.parametrize("gate_mode", ["none", "scalar", "full", "strided_full"])
def test_trellis_decode_fused_gate_and_prepare_for_parity(
    head_dim: int, group_size: int, gate_mode: str
) -> None:
    """Verify fused attn_gate + prepare_for parity against unfused decode + prepare_input."""
    dev = torch.device("cuda")
    kv_heads, q_heads = 2, (16 if head_dim == 256 else 12)  # D=128 exercises non-pow2 Hq=12
    batch, seq_q, num_pages = 2, 3, 12
    pool, rk, pt = _make_pool_pt(
        num_pages, kv_heads, head_dim, dev, batch=batch, seed=9600 + head_dim
    )
    assert rk is not None
    assert pt is not None
    q = make_peaky_query(rk, batch, q_heads, seq_q, seed=9610 + group_size)
    gen = torch.Generator(device=dev).manual_seed(9620 + head_dim + group_size)
    shape = (batch, seq_q, q_heads, head_dim)
    if gate_mode == "none":
        gate = None
    elif gate_mode == "scalar":
        gate = torch.randn((batch, seq_q, q_heads, 1), dtype=_FP32, device=dev, generator=gen)
    elif gate_mode == "full":
        gate = torch.randn(shape, dtype=_BF16, device=dev, generator=gen)
    else:
        gate = torch.randn((*shape, 2), dtype=_BF16, device=dev, generator=gen)[..., 1]
        assert gate.stride(-1) == 2

    tk = _bf16((batch, 12, kv_heads, head_dim), dev)
    w_gen = torch.Generator(device=dev).manual_seed(9630 + head_dim + group_size)
    _, o_w = _make_convrot_w(512, q_heads * head_dim, group_size, dev, scale=0.02, gen=w_gen)
    bias = torch.randn((512,), dtype=_BF16, device=dev, generator=w_gen) * 0.01
    with torch.inference_mode():
        _assert_fused_decode_parity(
            q,
            pool,
            pt,
            _i32([num_pages, num_pages - 2], dev),
            o_w,
            bias=bias,
            tail_key=tk,
            tail_value=torch.randn_like(tk),
            tail_len=_i32([7, 11], dev),
            sinks=torch.randn((q_heads,), dtype=_FP32, device=dev),
            attn_gate=gate,
        )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_decode_prepare_for_weight_and_kv_edge_cases() -> None:
    """Cover static scale, dense weight, empty KV, >4096 fallback, and ConvRotTrellisTensor."""
    dev = torch.device("cuda")
    pool, rk, _ = _make_pool_pt(8, 2, 256, dev, seed=9701)
    assert rk is not None
    q, pt, bi, nb, gate = _make_sparse_inputs(rk, 2, 4, dev, seed=9702)
    in_f, out_f = 16 * 256, 512
    static_sc = torch.tensor(0.05, dtype=_FP32, device=dev)
    w_hp, o_w_dyn = _make_convrot_w(out_f, in_f, 256, dev, scale=0.02)
    o_w_st = ConvRotInt8Tensor.from_quantized(
        o_w_dyn.qdata,
        o_w_dyn.scale,
        group_size=256,
        logical_dtype=_BF16,
        act_per_tensor_scale=static_sc,
    )
    sp_kw = {"block_indices": bi, "num_blocks": nb, "block_tokens": 4, "attn_gate": gate}

    with torch.inference_mode():
        flat_fp = trellis_attention(q, pool, pt, **sp_kw).reshape(2, 4, in_f)

        # 1. Static act_per_tensor_scale + per-query sparse routes.
        prep_st = trellis_attention(q, pool, pt, **sp_kw, prepare_for=o_w_st)
        prep_st_ref = prepare_input(flat_fp, o_w_st)
        assert prep_st.input_scale_source is static_sc
        assert prep_st.scale is not None
        assert prep_st_ref.scale is not None
        torch.testing.assert_close(prep_st.scale, prep_st_ref.scale, atol=0, rtol=0)
        _assert_convrot_parity(prep_st, prep_st_ref, o_w_st)

        # 2. Unquantized 2-D prepare_for (zero-copy flatten).
        prep_unq = trellis_attention(q, pool, pt, **sp_kw, prepare_for=w_hp)
        assert prep_unq.format == "unquantized"
        torch.testing.assert_close(prep_unq.data, flat_fp, atol=0, rtol=0)
        torch.testing.assert_close(
            linear(prep_unq, w_hp), torch.nn.functional.linear(flat_fp, w_hp), atol=0, rtol=0
        )

        # 3. Empty KV pool (has_frozen=False, has_tail=False) with dynamic & static scale.
        empty_pool, _, _ = _make_pool_pt(0, 2, 256, dev)
        np0 = torch.zeros((2,), dtype=_I32, device=dev)
        prep_e_dyn = trellis_attention(q, empty_pool, None, np0, prepare_for=o_w_dyn)
        assert (prep_e_dyn.data == 0).all()
        assert prep_e_dyn.scale is not None
        assert (prep_e_dyn.scale == 0).all()
        prep_e_st = trellis_attention(q, empty_pool, None, np0, prepare_for=o_w_st)
        assert (prep_e_st.data == 0).all()
        assert prep_e_st.scale is not None
        torch.testing.assert_close(prep_e_st.scale, torch.full((2, 4), 0.05, device=dev))

        # 4. Wide Hq * D > 4096 paths (D=256 Hq=24; D=128 gs=256 Hq=12 static/dyn & Hq=48).
        np1 = _i32([8], dev)
        pool128, rk128, _ = _make_pool_pt(8, 2, 128, dev, pt_tok=16, seed=9704)
        assert rk128 is not None
        for cur_pool, cur_rk, d, hq, sq, wf, scalar_g, use_st, seed in (
            (pool, rk, 256, 24, 2, 256, True, False, 9703),
            (pool128, rk128, 128, 12, 1, 128, False, False, 9717),
            (pool128, rk128, 128, 12, 1, 128, False, True, 9717),
            (pool128, rk128, 128, 48, 1, 128, False, False, 9753),
        ):
            qw = make_peaky_query(cur_rk, 1, hq, sq, seed=seed)
            gw = (
                torch.randn((1, sq, hq, 1), dtype=_FP32, device=dev)
                if scalar_g
                else _bf16((1, sq, hq, d), dev)
            )
            _, ww = _make_convrot_w(
                wf, hq * d, 256, dev, scale=0.02, static_scale=(static_sc if use_st else None)
            )
            out_w = trellis_attention(qw, cur_pool, pt[:1], np1, attn_gate=gw)
            prep_w = trellis_attention(qw, cur_pool, pt[:1], np1, attn_gate=gw, prepare_for=ww)
            _assert_convrot_parity(prep_w, prepare_input(out_w.reshape(1, sq, hq * d), ww), ww)

        # 5. ConvRotTrellisTensor prepare_for.
        bpr = in_f // 256
        o_w_tr = ConvRotTrellisTensor.from_quantized(
            torch.randint(0, 256, (out_f * bpr * 128,), dtype=torch.uint8, device=dev),
            torch.randint(8, 120, (out_f, bpr), dtype=torch.uint8, device=dev),
            torch.full((out_f, 1), 0.001, dtype=_FP32, device=dev),
            torch.arange(out_f + 1, dtype=_I32, device=dev) * 128,
            block_size=256,
            group_size=256,
            logical_dtype=_BF16,
        )
        prep_tr = trellis_attention(q, pool, pt, **sp_kw, prepare_for=o_w_tr)
        _assert_convrot_parity(prep_tr, prepare_input(flat_fp, o_w_tr), o_w_tr)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_decode_prepare_for_stage1_and_opcheck() -> None:
    """Cover stage-1 FROZEN_FLAT fused ConvRot reduction and dynamic/static opcheck."""
    dev = torch.device("cuda")
    pool, rk, _ = _make_pool_pt(8, 2, 256, dev, seed=9701)
    assert rk is not None
    q, pt, bi, nb, gate = _make_sparse_inputs(rk, 2, 4, dev, seed=9702)
    _, o_w_dyn = _make_convrot_w(512, 16 * 256, 256, dev, scale=0.02)
    static_sc = torch.tensor(0.05, dtype=_FP32, device=dev)

    with torch.inference_mode():
        hi_pool, rk_hi, pt_hi = _make_pool_pt(64, 2, 256, dev, batch=1, pt_tok=64, seed=9705)
        assert rk_hi is not None
        assert pt_hi is not None
        _assert_fused_decode_parity(
            make_peaky_query(rk_hi, 1, 16, 1, seed=9706),
            hi_pool,
            pt_hi,
            _i32([64], dev),
            o_w_dyn,
            check_ref=False,
            check_scale_rel=False,
            attn_gate=_bf16((1, 1, 16, 256), dev),
        )
        base_args = (
            q,
            *pool.buffers(),
            pt,
            None,
            bi,
            nb,
            4,
            *([None] * 5),
            True,
            -1,
            -1,
            None,
            -1,
            gate,
            256,
        )
        for sc_arg in (None, static_sc):
            res = torch.library.opcheck(
                torch.ops.piper_kernels.trellis_attention.default,
                (*base_args, sc_arg),
                test_utils=OPCHECK_UTILS,
            )
            assert set(res.values()) == {"SUCCESS"}


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_decode_prepare_for_compile_and_graph() -> None:
    """Cover fullgraph dynamic torch.compile and CUDA/HIP graph replay with prepare_for."""
    dev = torch.device("cuda")
    pool, rk, pt = _make_pool_pt(8, 2, 256, dev, seed=9701)
    assert rk is not None
    assert pt is not None
    _, o_w_dyn = _make_convrot_w(512, 16 * 256, 256, dev, scale=0.02)

    with torch.inference_mode():
        counter = CompileCounterWithBackend("eager")

        def _decode_and_proj(
            q_in: torch.Tensor,
            pt_in: torch.Tensor,
            bi_in: torch.Tensor,
            nb_in: torch.Tensor,
            g_in: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            prep, lse_out = trellis_attention(
                q_in,
                pool,
                pt_in,
                block_indices=bi_in,
                num_blocks=nb_in,
                block_tokens=4,
                attn_gate=g_in,
                prepare_for=o_w_dyn,
                return_lse=True,
            )
            return linear(prep, o_w_dyn), lse_out

        compiled = torch.compile(_decode_and_proj, fullgraph=True, dynamic=True, backend=counter)
        c1, c2 = _make_sparse_inputs(rk, 3, 5, dev, 9710), _make_sparse_inputs(rk, 4, 7, dev, 9711)
        try:
            y_c1, l_c1 = compiled(*c1)
            y_c2, l_c2 = compiled(*c2)
        finally:
            torch.compiler.reset()
        assert counter.frame_count == 1
        assert (y_c1.shape, l_c1.shape, y_c2.shape, l_c2.shape) == (
            (3, 5, 512),
            (3, 5, 16),
            (4, 7, 512),
            (4, 7, 16),
        )
        y_ref2, l_ref2 = _decode_and_proj(*c2)
        torch.testing.assert_close(y_c2, y_ref2, atol=0, rtol=0)
        torch.testing.assert_close(l_c2, l_ref2, atol=0, rtol=0)

        # CUDA/HIP Graph capture & replay with mutated num_blocks + live tail (exercises PDL).
        q_gr = make_peaky_query(rk, 1, 16, 1, seed=9720)
        nb_gr, tl_gr, np_gr = _i32([[12]], dev), _i32([8], dev), _i32([pt.shape[1]], dev)
        tail_kw = {
            "block_indices": torch.randint(0, 32, (1, 1, 12), dtype=_I32, device=dev),
            "num_blocks": nb_gr,
            "block_tokens": 4,
            "tail_key": _bf16((1, 16, 2, 256), dev),
            "tail_value": _bf16((1, 16, 2, 256), dev),
            "tail_len": tl_gr,
            "sinks": torch.randn((16,), dtype=_FP32, device=dev) * 0.5,
            "attn_gate": _bf16((1, 1, 16, 256), dev),
        }

        def _decode_tail() -> tuple[torch.Tensor, torch.Tensor]:
            prep_t, lse_t = trellis_attention(
                q_gr, pool, pt[:1], np_gr, **tail_kw, prepare_for=o_w_dyn, return_lse=True
            )
            return linear(prep_t, o_w_dyn), lse_t

        _ = _decode_tail()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_gr, lse_gr = _decode_tail()
        nb_gr.fill_(6)
        tl_gr.fill_(5)
        graph.replay()
        torch.cuda.synchronize()
        y_gr_ref, lse_gr_ref = _decode_tail()
        assert torch.equal(y_gr, y_gr_ref)
        assert torch.equal(lse_gr, lse_gr_ref)


# ---------------------------------------------------------------------------
# Unified Lock-Free ConvRot Launch Audits, Chunk Boundaries, and Graph Stress
# ---------------------------------------------------------------------------

# Columns: head_dim, kv_heads, q_heads, group_size, use_static, has_frozen, sparse_tail, B, S.
_LOCKFREE_LAUNCH_CASES = [
    (256, 2, 16, 256, False, True, False, 2, 1),
    (256, 2, 16, 256, True, True, False, 2, 1),
    (256, 1, 1, 256, False, True, False, 2, 1),
    (256, 1, 1, 256, True, True, False, 2, 1),
    (128, 2, 16, 256, False, True, False, 2, 1),
    (128, 2, 16, 256, True, True, False, 2, 1),
    (128, 2, 16, 64, False, True, False, 2, 1),
    (128, 4, 32, 256, False, True, False, 2, 1),
    (128, 2, 16, 256, False, False, False, 2, 1),
    (256, 2, 16, 256, False, False, True, 2, 1),
    # Large-batch (>64 tokens, above max last_cta_quant_max_tokens) parallel quantizer parity:
    (128, 2, 16, 256, False, True, False, 9, 8),
    (256, 2, 16, 256, False, True, False, 9, 8),
]


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("spec", _LOCKFREE_LAUNCH_CASES)
def test_trellis_unified_convrot_launch_paths_and_parity(spec: tuple[Any, ...]) -> None:
    """Verify ConvRot reduce/quant launch paths and parity across edge shapes & large batches."""
    head_dim, kv_heads, q_heads, gs, use_static, has_frozen, sparse_tail, batch, seq_q = spec
    large = batch * seq_q > 64
    dev = torch.device("cuda:0")
    torch.manual_seed(9970 + head_dim if large else 9940 + head_dim + q_heads + gs)
    in_f = q_heads * head_dim

    with torch.inference_mode():
        pool, _, pt = _make_pool_pt(
            4 if has_frozen else 0,
            kv_heads,
            head_dim,
            dev,
            batch=batch,
            pt_tok=64,
            seed=(9971 + head_dim) if large else (9941 + head_dim + q_heads + gs),
        )
        np_t = _i32(
            [4 - (i % 3) for i in range(batch)] if large else ([3, 2] if has_frozen else [0, 0]),
            dev,
        )
        tl_t = _i32([8 + (i % 8) for i in range(batch)] if large else [9, 5], dev)
        q = _bf16((batch, seq_q, q_heads, head_dim), dev, 0.4 if large else 1.0)
        st_sc = torch.tensor(0.05, dtype=_FP32, device=dev) if use_static else None
        _, o_w = _make_convrot_w(256, in_f, gs, dev, static_scale=st_sc)
        kw: dict[str, Any] = {
            "tail_key": _bf16((batch, 16, kv_heads, head_dim), dev, 0.3 if large else 1.0),
            "tail_value": _bf16((batch, 16, kv_heads, head_dim), dev, 0.3 if large else 1.0),
            "tail_len": tl_t,
            "is_causal": True,
        }
        if not large:
            kw["attn_gate"] = _bf16((batch, seq_q, q_heads, head_dim), dev)
        if sparse_tail:
            kw.update(
                block_indices=_i32([[[0, 2]], [[1, 3]]], dev),
                num_blocks=_i32([[2], [2]], dev),
                block_tokens=4,
            )

        def _run() -> Any:
            return trellis_attention(q, pool, pt, np_t, **kw, return_lse=True, prepare_for=o_w)

        (prep, lse_out), launches = record_triton_launches(_run)
        assert isinstance(prep, PreparedActivation)
        needs_s64 = (gs == 256) and (head_dim == 128)
        q_kern = (
            "convrot_int8_quantize_head_stride64_kernel"
            if needs_s64
            else "convrot_int8_quantize_head_groups_kernel"
        )
        epilogue = ["trellis_kv_split_reduce_unrotate_kernel"]
        if large or not (rdna4_available() or (use_static and not needs_s64)):
            epilogue.append(q_kern)
        assert launches[-len(epilogue) :] == epilogue
        if not large:
            assert "trellis_kv_live_tail_attn_kernel" not in launches
            if has_frozen:
                assert (len(launches), launches[0]) == (
                    2 + len(epilogue),
                    "trellis_kv_prep_query_int8_kernel",
                )
            else:
                prefix = ["trellis_kv_prep_query_int8_kernel"] if sparse_tail else []
                assert launches == prefix + epilogue

        ref, rlse = trellis_kv_attention_reference(q, pool, pt, np_t, **kw)
        ref_prep = prepare_input(ref.reshape(batch, seq_q, in_f), o_w)
        torch.testing.assert_close(lse_out, rlse, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(
            linear(prep, o_w).float(), linear(ref_prep, o_w).float(), atol=1.5e-1, rtol=1.5e-1
        )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_d256_warp32_h4_last_cta_4096_parity() -> None:
    """Verify D=256 wave32/warp32 WHT+H4 and 4096-wide last-CTA quant chunk boundaries."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9980)
    pool, rk, pt = _make_pool_pt(8, 2, 256, dev, batch=2, pt_tok=64, seed=9981)
    assert rk is not None
    assert pt is not None
    np_t = _i32([8, 5], dev)
    with torch.inference_mode():
        # Chunk boundaries at D=256: Hq=8 (2048<4096), Hq=16 (4096 exact), Hq=24 (6144>4096).
        for q_heads, gs in ((8, 16), (16, 64), (16, 256), (24, 256)):
            q = make_peaky_query(rk, 2, q_heads, 2, seed=9982 + q_heads + gs)
            _, o_w = _make_convrot_w(256, q_heads * 256, gs, dev, scale=0.03)
            _assert_fused_decode_parity(
                q, pool, pt, np_t, o_w, attn_gate=_bf16((2, 2, q_heads, 256), dev)
            )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("mode", "head_dim"),
    [("frozen_100", 256), ("frozen_100", 128), ("tail_only_workspace", 256)],
)
def test_trellis_convrot_lockfree_graph_replay_stress(mode: str, head_dim: int) -> None:
    """Verify lock-free ConvRot graph replay invariance (100x frozen + 20x tail-only workspace)."""
    dev = torch.device("cuda:0")
    tail_only = mode == "tail_only_workspace"
    torch.manual_seed(9989 if tail_only else 9940 + head_dim)
    batch, replays, tail_cap = (2, 20, 64) if tail_only else (4, 100, 16)
    in_f = 16 * head_dim

    with torch.inference_mode():
        pool, _, pt = _make_pool_pt(
            0 if tail_only else 8, 2, head_dim, dev, batch=batch, pt_tok=64, seed=9960 + head_dim
        )
        np_t = _i32([0, 0] if tail_only else [8, 6, 4, 7], dev)
        tl = _i32([23, 41] if tail_only else [8, 12, 3, 15], dev)
        q = _bf16((batch, 1, 16, head_dim), dev, 0.4)
        _, o_w = _make_convrot_w(256, in_f, 256, dev)
        kw: dict[str, Any] = {
            "tail_key": _bf16((batch, tail_cap, 2, head_dim), dev, 0.3),
            "tail_value": _bf16((batch, tail_cap, 2, head_dim), dev, 0.3),
            "tail_len": tl,
            "is_causal": True,
            **({} if tail_only else {"attn_gate": _bf16((batch, 1, 16, head_dim), dev)}),
        }

        def _run_attn() -> PreparedActivation:
            res = trellis_attention(q, pool, pt, np_t, **kw, prepare_for=o_w)
            assert isinstance(res, PreparedActivation)
            return res

        _run_attn()
        p_warm = _run_attn()
        assert p_warm.scale is not None
        qd_buf, qs_buf = torch.zeros_like(p_warm.data), torch.zeros_like(p_warm.scale)
        out_buf = None if tail_only else torch.zeros_like(linear(p_warm, o_w))
        torch.cuda.synchronize(dev)

        workspace = GraphWorkspace(dev, counter_capacity=64) if tail_only else nullcontext()
        graph = torch.cuda.CUDAGraph()
        with workspace, torch.cuda.graph(graph):
            p_cap = _run_attn()
            assert p_cap.scale is not None
            qd_buf.copy_(p_cap.data)
            qs_buf.copy_(p_cap.scale)
            if out_buf is not None:
                out_buf.copy_(linear(p_cap, o_w))

        graph.replay()
        torch.cuda.synchronize(dev)
        base_qd, base_qs = qd_buf.clone(), qs_buf.clone()
        for step in range(1, replays):
            graph.replay()
            if step % 10 == 9 or step == replays - 1:
                torch.cuda.synchronize(dev)
                assert torch.equal(qd_buf, base_qd)
                assert torch.equal(qs_buf, base_qs)

        tl.copy_(_i32([7, 59] if tail_only else [0, 7, 16, 4], dev))
        graph.replay()
        torch.cuda.synchronize(dev)
        ref_out, _ = trellis_kv_attention_reference(q, pool, pt, np_t, **kw)
        ref_prep = prepare_input(ref_out.reshape(batch, 1, in_f), o_w)
        if tail_only:
            _assert_convrot_parity(
                PreparedActivation(
                    data=qd_buf,
                    scale=qs_buf,
                    format="convrot_int8",
                    logical_dtype=_BF16,
                    leading_shape=(batch, 1),
                    in_features=in_f,
                    group_size=256,
                ),
                ref_prep,
                o_w,
                check_scale_rel=True,
            )
        else:
            assert out_buf is not None
            torch.testing.assert_close(
                out_buf.float(),
                linear(ref_prep, o_w).float().reshape_as(out_buf),
                atol=1.5e-1,
                rtol=1.5e-1,
            )
