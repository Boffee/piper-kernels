"""Decode fused gate, prepare_for ConvRot epilogue, and lockfree quant tests."""

from __future__ import annotations

import pytest
import torch
from _accelerators import rdna4_available
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend

from piper_kernels.attention import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    trellis_attention,
)
from piper_kernels.attention._trellis_kv.reference import (
    trellis_kv_attention_reference,
)
from piper_kernels.ops import GraphWorkspace, PreparedActivation, linear, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

from ._helpers import (
    OPCHECK_UTILS,
    REQUIRE_TRELLIS_KV_GPU,
    cosine_sim,
    make_peaky_query,
    make_structured_kv,
)


def _make_frozen_pool(
    num_pages: int,
    kv_heads: int,
    head_dim: int,
    *,
    page_tokens: int = 16,
    device: torch.device,
    seed: int,
) -> tuple[TrellisKVPagePool, torch.Tensor]:
    pool = TrellisKVPagePool.empty(
        num_pages,
        kv_heads,
        head_dim,
        page_tokens=page_tokens,
        key_bpw=4,
        value_bpw=4,
        device=device,
    )
    rk, rv = make_structured_kv(
        num_pages, kv_heads, page_tokens, head_dim, device=device, dtype=torch.bfloat16, seed=seed
    )
    freeze_trellis_kv_pages_(
        rk, rv, pool, torch.arange(num_pages, dtype=torch.int32, device=device)
    )
    return pool, rk


def _make_sparse_inputs(
    rk: torch.Tensor,
    num_pages: int,
    batch: int,
    seq_q: int,
    q_heads: int,
    head_dim: int,
    *,
    page_tokens: int = 16,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q = make_peaky_query(rk, batch, q_heads, seq_q, seed=seed)
    pt = torch.arange(num_pages, dtype=torch.int32, device=device).expand(batch, -1).contiguous()
    bi = torch.randint(
        0, num_pages * (page_tokens // 4), (batch, seq_q, 12), dtype=torch.int32, device=device
    )
    nb = torch.full((batch, seq_q), 12, dtype=torch.int32, device=device)
    gate = torch.randn((batch, seq_q, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    return q, pt, bi, nb, gate


def _assert_convrot_prep_parity(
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
        max_s_rel = (
            ((prep_fused.scale - prep_ref.scale).abs() / prep_ref.scale.abs().clamp(min=1e-6))
            .max()
            .item()
        )
        assert max_s_rel <= 1e-2
    assert cosine_sim(linear(prep_fused, weight, bias), linear(prep_ref, weight, bias)) >= 0.9998


def _make_gate_for_mode(
    gate_mode: str,
    shape: tuple[int, int, int, int],
    *,
    device: torch.device,
    seed: int,
) -> torch.Tensor | None:
    batch, seq_q, q_heads, _ = shape
    gen = torch.Generator(device=device).manual_seed(seed)
    if gate_mode == "none":
        return None
    if gate_mode == "scalar":
        return torch.randn(
            (batch, seq_q, q_heads, 1), dtype=torch.float32, device=device, generator=gen
        )
    if gate_mode == "full":
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=gen)
    gate = torch.randn((*shape, 2), dtype=torch.bfloat16, device=device, generator=gen)[..., 1]
    assert gate.stride(-1) == 2
    return gate


def _make_prepare_for_fixture(
    dev: torch.device,
) -> tuple[
    TrellisKVPagePool,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    ConvRotInt8Tensor,
    torch.Tensor,
    ConvRotInt8Tensor,
]:
    pool, rk = _make_frozen_pool(8, 2, 256, device=dev, seed=9701)
    q, pt, bi, nb, gate = _make_sparse_inputs(rk, 8, 2, 4, 16, 256, device=dev, seed=9702)
    w_hp = torch.randn((512, 16 * 256), dtype=torch.bfloat16, device=dev) * 0.02
    o_w_dyn = ConvRotInt8Tensor.from_hp(w_hp, group_size=256)
    static_scale = torch.tensor(0.05, dtype=torch.float32, device=dev)
    o_w_static = ConvRotInt8Tensor.from_quantized(
        o_w_dyn.qdata,
        o_w_dyn.scale,
        group_size=256,
        logical_dtype=torch.bfloat16,
        act_per_tensor_scale=static_scale,
    )
    return pool, rk, pt, q, bi, nb, gate, w_hp, o_w_dyn, static_scale, o_w_static


def test_trellis_decode_gate_and_prepare_for_meta() -> None:
    """Validate attn_gate and prepare_for meta tracing without GPU."""
    meta = torch.device("meta")
    mpool = TrellisKVPagePool.empty(2, 2, 256, device=meta)
    mq = torch.empty((2, 3, 8, 256), dtype=torch.bfloat16, device=meta)
    mnp = torch.empty((2,), dtype=torch.int32, device=meta)
    mgate_full = torch.empty((2, 3, 8, 256), dtype=torch.bfloat16, device=meta)
    mgate_scalar = torch.empty((2, 3, 8, 1), dtype=torch.float32, device=meta)
    mdense_w = torch.empty((512, 8 * 256), dtype=torch.bfloat16, device=meta)
    mstatic_scale = torch.empty((), dtype=torch.float32, device=meta)
    mint8_w = ConvRotInt8Tensor.from_quantized(
        torch.empty((512, 8 * 256), dtype=torch.int8, device=meta),
        torch.empty((512,), dtype=torch.float32, device=meta),
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    mint8_static_w = ConvRotInt8Tensor.from_quantized(
        mint8_w.qdata,
        mint8_w.scale,
        group_size=64,
        logical_dtype=torch.bfloat16,
        act_per_tensor_scale=mstatic_scale,
    )

    out_g = trellis_attention(mq, mpool, None, mnp, attn_gate=mgate_full)
    assert out_g.shape == (2, 3, 8, 256)
    assert out_g.dtype is torch.bfloat16

    prep_d, lse_d = trellis_attention(
        mq, mpool, None, mnp, attn_gate=mgate_scalar, prepare_for=mdense_w, return_lse=True
    )
    assert isinstance(prep_d, PreparedActivation)
    assert prep_d.format == "unquantized"
    assert prep_d.data.shape == (2, 3, 8 * 256)
    assert prep_d.data.dtype is torch.bfloat16
    assert prep_d.scale is None
    assert lse_d.shape == (2, 3, 8)
    assert lse_d.dtype is torch.float32

    prep_q = trellis_attention(mq, mpool, None, mnp, attn_gate=mgate_full, prepare_for=mint8_w)
    assert isinstance(prep_q, PreparedActivation)
    assert prep_q.format == "convrot_int8"
    assert prep_q.data.shape == (2, 3, 8 * 256)
    assert prep_q.data.dtype is torch.int8
    assert prep_q.scale is not None
    assert prep_q.scale.shape == (2, 3)
    assert prep_q.group_size == 256
    assert prep_q.input_scale_source is None

    prep_s, lse_s = trellis_attention(
        mq, mpool, None, mnp, prepare_for=mint8_static_w, return_lse=True
    )
    assert isinstance(prep_s, PreparedActivation)
    assert prep_s.format == "convrot_int8"
    assert prep_s.group_size == 64
    assert prep_s.input_scale_source is mstatic_scale
    assert lse_s.shape == (2, 3, 8)


def test_trellis_decode_gate_and_prepare_for_validation() -> None:
    """Validate attn_gate and prepare_for error contracts on meta and CPU."""
    meta = torch.device("meta")
    mpool = TrellisKVPagePool.empty(2, 2, 256, device=meta)
    mq = torch.empty((2, 3, 8, 256), dtype=torch.bfloat16, device=meta)
    mnp = torch.empty((2,), dtype=torch.int32, device=meta)

    bad_meta_cases: tuple[tuple[type[Exception], str, dict[str, object]], ...] = (
        (
            ValueError,
            "attn_gate must have shape",
            {"attn_gate": torch.empty((2, 3, 8, 4), dtype=torch.bfloat16, device=meta)},
        ),
        (
            ValueError,
            "attn_gate must use float16, bfloat16, float32",
            {"attn_gate": torch.empty((2, 3, 8, 1), dtype=torch.int32, device=meta)},
        ),
        (TypeError, r"prepare_for must be a torch\.Tensor or None", {"prepare_for": "bad"}),
        (
            ValueError,
            "prepare_for weight must be 2-D",
            {"prepare_for": torch.empty((2, 512, 8 * 256), dtype=torch.bfloat16, device=meta)},
        ),
        (
            ValueError,
            "prepare_for weight in_features",
            {"prepare_for": torch.empty((512, 1024), dtype=torch.bfloat16, device=meta)},
        ),
        (
            ValueError,
            "prepare_for weight dtype",
            {"prepare_for": torch.empty((512, 8 * 256), dtype=torch.float16, device=meta)},
        ),
        (
            ValueError,
            "prepare_for weight must be on",
            {"prepare_for": torch.empty((512, 8 * 256), dtype=torch.bfloat16)},
        ),
        (
            ValueError,
            "negated or conjugated",
            {
                "prepare_for": torch._neg_view(
                    torch.empty((512, 8 * 256), dtype=torch.bfloat16, device=meta)
                )
            },
        ),
    )
    for exc_type, match, kw in bad_meta_cases:
        with pytest.raises(exc_type, match=match):
            trellis_attention(mq, mpool, None, mnp, **kw)  # type: ignore[arg-type]

    cpool = TrellisKVPagePool.empty(2, 2, 128, device=torch.device("cpu"))
    cq = torch.randn((1, 1, 4, 128), dtype=torch.bfloat16)
    cnp = torch.tensor([1], dtype=torch.int32)
    cw = ConvRotInt8Tensor.from_hp(
        torch.randn((256, 4 * 128), dtype=torch.bfloat16), group_size=256
    )
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        trellis_attention(cq, cpool, None, cnp, attn_gate=torch.randn_like(cq), prepare_for=cw)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        trellis_attention(cq, cpool, None, cnp, attn_gate=torch.randn_like(cq).requires_grad_())
    with pytest.raises(RuntimeError, match="does not support autograd"):
        trellis_attention(
            cq,
            cpool,
            None,
            cnp,
            prepare_for=torch.randn((256, 4 * 128), dtype=torch.bfloat16, requires_grad=True),
        )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("group_size", [16, 64, 256])
@pytest.mark.parametrize("gate_mode", ["none", "scalar", "full", "strided_full"])
def test_trellis_decode_fused_gate_and_prepare_for_parity(
    head_dim: int,
    group_size: int,
    gate_mode: str,
) -> None:
    """Verify fused attn_gate + prepare_for parity against unfused decode + prepare_input."""
    dev = torch.device("cuda")
    kv_heads, q_heads = 2, (16 if head_dim == 256 else 12)  # D=128 exercises non-pow2 Hq=12
    in_features, out_features, batch, seq_q, num_pages = q_heads * head_dim, 512, 2, 3, 12

    pool, rk = _make_frozen_pool(num_pages, kv_heads, head_dim, device=dev, seed=9600 + head_dim)
    q = make_peaky_query(rk, batch, q_heads, seq_q, seed=9610 + group_size)
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).expand(batch, -1).contiguous()
    npages = torch.tensor([num_pages, num_pages - 2], dtype=torch.int32, device=dev)
    tk = torch.randn((batch, 12, kv_heads, head_dim), dtype=torch.bfloat16, device=dev)
    tail_kw = {
        "tail_key": tk,
        "tail_value": torch.randn_like(tk),
        "tail_len": torch.tensor([7, 11], dtype=torch.int32, device=dev),
        "sinks": torch.randn((q_heads,), dtype=torch.float32, device=dev),
        "attn_gate": _make_gate_for_mode(
            gate_mode,
            (batch, seq_q, q_heads, head_dim),
            device=dev,
            seed=9620 + head_dim + group_size,
        ),
    }

    w_gen = torch.Generator(device=dev).manual_seed(9630 + head_dim + group_size)
    o_w = ConvRotInt8Tensor.from_hp(
        torch.randn((out_features, in_features), dtype=torch.bfloat16, device=dev, generator=w_gen)
        * 0.02,
        group_size=group_size,
    )
    bias = torch.randn((out_features,), dtype=torch.bfloat16, device=dev, generator=w_gen) * 0.01

    with torch.inference_mode():
        out_fp, lse_fp = trellis_attention(q, pool, pt, npages, **tail_kw, return_lse=True)
        ref_fp, ref_lse = trellis_kv_attention_reference(q, pool, pt, npages, **tail_kw)
        assert cosine_sim(out_fp, ref_fp) >= 0.9998
        assert (lse_fp - ref_lse).abs().max().item() <= 0.05

        prep_fused, lse_fused = trellis_attention(
            q, pool, pt, npages, **tail_kw, prepare_for=o_w, return_lse=True
        )
        assert isinstance(prep_fused, PreparedActivation)
        assert prep_fused.format == "convrot_int8"
        assert prep_fused.data.shape == (batch, seq_q, in_features)
        assert prep_fused.scale is not None
        assert prep_fused.scale.shape == (batch, seq_q)
        torch.testing.assert_close(lse_fused, lse_fp, atol=1e-4, rtol=1e-4)
        _assert_convrot_prep_parity(
            prep_fused,
            prepare_input(out_fp.reshape(batch, seq_q, in_features), o_w),
            o_w,
            bias,
            check_scale_rel=True,
        )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_decode_prepare_for_weight_and_kv_edge_cases() -> None:
    """Cover static scale, dense weight, empty KV, >4096 fallback, and ConvRotTrellisTensor."""
    dev = torch.device("cuda")
    pool, rk, pt, q, bi, nb, gate, w_hp, o_w_dyn, static_scale, o_w_static = (
        _make_prepare_for_fixture(dev)
    )
    in_features, out_features = 16 * 256, 512

    with torch.inference_mode():
        out_fp = trellis_attention(
            q, pool, pt, block_indices=bi, num_blocks=nb, block_tokens=4, attn_gate=gate
        )
        # 1. Static act_per_tensor_scale + per-query sparse routes.
        prep_st = trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=4,
            attn_gate=gate,
            prepare_for=o_w_static,
        )
        prep_st_ref = prepare_input(out_fp.reshape(2, 4, in_features), o_w_static)
        assert prep_st.input_scale_source is static_scale
        assert prep_st.scale is not None
        assert prep_st_ref.scale is not None
        torch.testing.assert_close(prep_st.scale, prep_st_ref.scale, atol=0, rtol=0)
        _assert_convrot_prep_parity(prep_st, prep_st_ref, o_w_static)

        # 2. Unquantized 2-D prepare_for (zero-copy flatten).
        prep_unquantized = trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=4,
            attn_gate=gate,
            prepare_for=w_hp,
        )
        assert prep_unquantized.format == "unquantized"
        torch.testing.assert_close(
            prep_unquantized.data, out_fp.reshape(2, 4, in_features), atol=0, rtol=0
        )
        torch.testing.assert_close(
            linear(prep_unquantized, w_hp),
            torch.nn.functional.linear(out_fp.reshape(2, 4, in_features), w_hp),
            atol=0,
            rtol=0,
        )

        # 3. Empty KV pool (has_frozen=False, has_tail=False) with ConvRot dynamic & static scale.
        empty_pool = TrellisKVPagePool.empty(0, 2, 256, device=dev)
        np0 = torch.zeros((2,), dtype=torch.int32, device=dev)
        prep_e_dyn = trellis_attention(q, empty_pool, None, np0, prepare_for=o_w_dyn)
        assert (prep_e_dyn.data == 0).all()
        assert prep_e_dyn.scale is not None
        assert (prep_e_dyn.scale == 0).all()
        prep_e_st = trellis_attention(q, empty_pool, None, np0, prepare_for=o_w_static)
        assert (prep_e_st.data == 0).all()
        assert prep_e_st.scale is not None
        torch.testing.assert_close(prep_e_st.scale, torch.full((2, 4), 0.05, device=dev))

        # 4. Wide Hq * D > 4096 paths:
        #    - D=256 (Hq=24, 6144 > 4096): parallel per-head ConvRot H4 on NVIDIA, fallback on AMD.
        q_wide = make_peaky_query(rk, 1, 24, 2, seed=9703)
        gate_wide = torch.randn((1, 2, 24, 1), dtype=torch.float32, device=dev)
        w_wide = ConvRotInt8Tensor.from_hp(
            torch.randn((256, 24 * 256), dtype=torch.bfloat16, device=dev) * 0.02, group_size=256
        )
        np1 = torch.tensor([8], dtype=torch.int32, device=dev)
        out_w = trellis_attention(q_wide, pool, pt[:1], np1, attn_gate=gate_wide)
        prep_w = trellis_attention(
            q_wide, pool, pt[:1], np1, attn_gate=gate_wide, prepare_for=w_wide
        )
        prep_w_ref = prepare_input(out_w.reshape(1, 2, 24 * 256), w_wide)
        _assert_convrot_prep_parity(prep_w, prep_w_ref, w_wide)

        #    - D=128, group_size=256: non-power-of-2 Hq=12 (stride-64 static + dynamic) and
        #      wide Hq=48 (6144 > 4096) fallback path.
        pool128, rk128 = _make_frozen_pool(8, 2, 128, page_tokens=16, device=dev, seed=9704)
        for hq128, use_static in ((12, False), (12, True), (48, False)):
            q128 = make_peaky_query(rk128, 1, hq128, 1, seed=9705 + hq128)
            g128 = torch.randn((1, 1, hq128, 128), dtype=torch.bfloat16, device=dev)
            w128 = ConvRotInt8Tensor.from_hp(
                torch.randn((128, hq128 * 128), dtype=torch.bfloat16, device=dev) * 0.02,
                group_size=256,
                act_per_tensor_scale=(static_scale if use_static else None),
            )
            out128 = trellis_attention(q128, pool128, pt[:1], np1, attn_gate=g128)
            prep128 = trellis_attention(
                q128, pool128, pt[:1], np1, attn_gate=g128, prepare_for=w128
            )
            prep128_ref = prepare_input(out128.reshape(1, 1, hq128 * 128), w128)
            _assert_convrot_prep_parity(prep128, prep128_ref, w128)

        # 5. ConvRotTrellisTensor prepare_for.
        bpr = in_features // 256
        o_w_trellis = ConvRotTrellisTensor.from_quantized(
            torch.randint(0, 256, (out_features * bpr * 128,), dtype=torch.uint8, device=dev),
            torch.randint(8, 120, (out_features, bpr), dtype=torch.uint8, device=dev),
            torch.full((out_features, 1), 0.001, dtype=torch.float32, device=dev),
            torch.arange(out_features + 1, dtype=torch.int32, device=dev) * 128,
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        prep_tr = trellis_attention(
            q,
            pool,
            pt,
            block_indices=bi,
            num_blocks=nb,
            block_tokens=4,
            attn_gate=gate,
            prepare_for=o_w_trellis,
        )
        _assert_convrot_prep_parity(
            prep_tr, prepare_input(out_fp.reshape(2, 4, in_features), o_w_trellis), o_w_trellis
        )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_decode_prepare_for_stage1_and_opcheck() -> None:
    """Cover stage-1 FROZEN_FLAT fused ConvRot reduction and dynamic/static opcheck."""
    dev = torch.device("cuda")
    pool, _rk, pt, q, bi, nb, gate, _w_hp, o_w_dyn, static_scale, _o_w_static = (
        _make_prepare_for_fixture(dev)
    )

    with torch.inference_mode():
        hi_pool, rk_hi = _make_frozen_pool(64, 2, 256, page_tokens=64, device=dev, seed=9705)
        q_hi = make_peaky_query(rk_hi, 1, 16, 1, seed=9706)
        pt_hi = torch.arange(64, dtype=torch.int32, device=dev).unsqueeze(0)
        np_hi = torch.tensor([64], dtype=torch.int32, device=dev)
        gate_hi = torch.randn((1, 1, 16, 256), dtype=torch.bfloat16, device=dev)
        out_hi, lse_hi = trellis_attention(
            q_hi, hi_pool, pt_hi, np_hi, attn_gate=gate_hi, return_lse=True
        )
        prep_hi, lse_hi_f = trellis_attention(
            q_hi, hi_pool, pt_hi, np_hi, attn_gate=gate_hi, prepare_for=o_w_dyn, return_lse=True
        )
        torch.testing.assert_close(lse_hi_f, lse_hi, atol=1e-4, rtol=1e-4)
        _assert_convrot_prep_parity(
            prep_hi, prepare_input(out_hi.reshape(1, 1, 16 * 256), o_w_dyn), o_w_dyn
        )

        for sc_arg in (None, static_scale):
            res_op = torch.library.opcheck(
                torch.ops.piper_kernels.trellis_attention.default,
                (
                    q,
                    *pool.buffers(),
                    pt,
                    None,
                    bi,
                    nb,
                    4,
                    None,
                    None,
                    None,
                    None,
                    None,
                    True,
                    -1,
                    -1,
                    None,
                    -1,
                    gate,
                    256,
                    sc_arg,
                ),
                test_utils=OPCHECK_UTILS,
            )
            assert set(res_op.values()) == {"SUCCESS"}


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_decode_prepare_for_compile_and_graph() -> None:
    """Cover fullgraph dynamic torch.compile and CUDA/HIP graph replay with prepare_for."""
    dev = torch.device("cuda")
    pool, rk, pt, _q, bi, _nb, _gate, _w_hp, o_w_dyn, _static_scale, _o_w_static = (
        _make_prepare_for_fixture(dev)
    )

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
        c1 = _make_sparse_inputs(rk, 8, 3, 5, 16, 256, device=dev, seed=9710)
        c2 = _make_sparse_inputs(rk, 8, 4, 7, 16, 256, device=dev, seed=9711)
        y_c1, l_c1 = compiled(*c1)
        y_c2, l_c2 = compiled(*c2)
        assert counter.frame_count == 1
        assert y_c1.shape == (3, 5, 512)
        assert l_c1.shape == (3, 5, 16)
        assert y_c2.shape == (4, 7, 512)
        assert l_c2.shape == (4, 7, 16)
        y_ref2, l_ref2 = _decode_and_proj(*c2)
        torch.testing.assert_close(y_c2, y_ref2, atol=0, rtol=0)
        torch.testing.assert_close(l_c2, l_ref2, atol=0, rtol=0)

        # CUDA/HIP Graph capture & replay with mutated num_blocks + live tail (exercises PDL).
        q_gr = make_peaky_query(rk, 1, 16, 1, seed=9720)
        bi_gr = bi[:1, :1].contiguous()
        nb_gr = torch.tensor([[12]], dtype=torch.int32, device=dev)
        g_gr = torch.randn((1, 1, 16, 256), dtype=torch.bfloat16, device=dev)
        tk_gr = torch.randn((1, 16, 2, 256), dtype=torch.bfloat16, device=dev)
        tv_gr = torch.randn((1, 16, 2, 256), dtype=torch.bfloat16, device=dev)
        tl_gr = torch.tensor([8], dtype=torch.int32, device=dev)
        sinks_gr = torch.randn((16,), dtype=torch.float32, device=dev) * 0.5

        np_gr = torch.tensor([pt.shape[1]], dtype=torch.int32, device=dev)

        def _decode_tail_and_proj() -> tuple[torch.Tensor, torch.Tensor]:
            prep_t, lse_t = trellis_attention(
                q_gr,
                pool,
                pt[:1],
                np_gr,
                block_indices=bi_gr,
                num_blocks=nb_gr,
                block_tokens=4,
                tail_key=tk_gr,
                tail_value=tv_gr,
                tail_len=tl_gr,
                sinks=sinks_gr,
                attn_gate=g_gr,
                prepare_for=o_w_dyn,
                return_lse=True,
            )
            return linear(prep_t, o_w_dyn), lse_t

        _ = _decode_tail_and_proj()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_gr, lse_gr = _decode_tail_and_proj()
        nb_gr.fill_(6)
        tl_gr.fill_(5)
        graph.replay()
        torch.cuda.synchronize()
        y_gr_ref, lse_gr_ref = _decode_tail_and_proj()
        assert torch.equal(y_gr, y_gr_ref)
        assert torch.equal(lse_gr, lse_gr_ref)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_unified_convrot_lockfree_edges_and_graph_stress() -> None:  # noqa: PLR0915
    """Verify unified single-kernel ConvRot reduce across edge shapes and 100 graph replays."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9940)

    with torch.inference_mode():
        # 1. Edge cases: Hq=1, Hq=32 D=128 stride-64 (4096 feats), D=128 gs=64, static scale
        #    (zero-atomic fast path for D=256 & static stride-64 for D=128), and tail-only pools.
        for head_dim, kv_heads, q_heads, group_size, use_static, has_frozen, sparse_tail in (
            (256, 2, 16, 256, False, True, False),
            (256, 2, 16, 256, True, True, False),
            (256, 1, 1, 256, False, True, False),
            (256, 1, 1, 256, True, True, False),
            (128, 2, 16, 256, False, True, False),
            (128, 2, 16, 256, True, True, False),
            (128, 2, 16, 64, False, True, False),
            (128, 4, 32, 256, False, True, False),
            (128, 2, 16, 256, False, False, False),
            (256, 2, 16, 256, False, False, True),
        ):
            batch, seq_q = 2, 1
            in_feats = q_heads * head_dim
            num_pages = 4 if has_frozen else 0
            pool = TrellisKVPagePool.empty(
                num_pages, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
            )
            if has_frozen:
                k_raw, v_raw = make_structured_kv(
                    num_pages,
                    kv_heads,
                    64,
                    head_dim,
                    device=dev,
                    dtype=torch.bfloat16,
                    seed=9941 + head_dim + q_heads + group_size,
                )
                freeze_trellis_kv_pages_(
                    k_raw, v_raw, pool, torch.arange(num_pages, dtype=torch.int32, device=dev)
                )
                pt: torch.Tensor | None = (
                    torch.arange(num_pages, dtype=torch.int32, device=dev)
                    .unsqueeze(0)
                    .expand(batch, -1)
                    .contiguous()
                )
                np_t = torch.tensor([3, 2], dtype=torch.int32, device=dev)
            else:
                pt = None
                np_t = torch.zeros((batch,), dtype=torch.int32, device=dev)

            q = torch.randn((batch, seq_q, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
            tk = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev)
            tv = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev)
            tl_t = torch.tensor([9, 5], dtype=torch.int32, device=dev)
            gate = torch.randn((batch, seq_q, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
            bi = (
                torch.tensor([[[0, 2]], [[1, 3]]], dtype=torch.int32, device=dev)
                if sparse_tail
                else None
            )
            nb = torch.tensor([[2], [2]], dtype=torch.int32, device=dev) if sparse_tail else None

            w_hp = torch.randn((256, in_feats), dtype=torch.bfloat16, device=dev) * 0.05
            o_w_dyn = ConvRotInt8Tensor.from_hp(w_hp, group_size=group_size)
            if use_static:
                static_scale = torch.tensor(0.05, dtype=torch.float32, device=dev)
                o_w = ConvRotInt8Tensor.from_quantized(
                    o_w_dyn.qdata,
                    o_w_dyn.scale,
                    group_size=group_size,
                    logical_dtype=torch.bfloat16,
                    act_per_tensor_scale=static_scale,
                )
            else:
                o_w = o_w_dyn

            (prep, lse_out), launches = record_triton_launches(  # type: ignore[misc]
                lambda: trellis_attention(
                    q,  # noqa: B023
                    pool,  # noqa: B023
                    pt,  # noqa: B023
                    np_t,  # noqa: B023
                    block_indices=bi,  # noqa: B023
                    num_blocks=nb,  # noqa: B023
                    block_tokens=4,
                    tail_key=tk,  # noqa: B023
                    tail_value=tv,  # noqa: B023
                    tail_len=tl_t,  # noqa: B023
                    attn_gate=gate,  # noqa: B023
                    is_causal=True,
                    return_lse=True,
                    prepare_for=o_w,  # noqa: B023
                )
            )
            assert isinstance(prep, PreparedActivation)
            assert "trellis_kv_live_tail_attn_kernel" not in launches
            needs_s64 = (group_size == 256) and (head_dim == 128)
            expected_epilogue = ["trellis_kv_split_reduce_unrotate_kernel"]
            if not (rdna4_available() or (use_static and (not needs_s64))):
                expected_epilogue.append(
                    "trellis_kv_quantize_convrot_stride64_kernel"
                    if needs_s64
                    else "trellis_kv_quantize_convrot_groups_kernel"
                )
            assert launches[-len(expected_epilogue) :] == expected_epilogue
            if has_frozen:
                assert len(launches) == 2 + len(expected_epilogue)
                assert launches[0] == "trellis_kv_prep_query_int8_kernel"
            else:
                prefix = ["trellis_kv_prep_query_int8_kernel"] if sparse_tail else []
                assert launches == prefix + expected_epilogue

            ref, rlse = trellis_kv_attention_reference(
                q,
                pool,
                pt,
                np_t,
                block_indices=bi,
                num_blocks=nb,
                block_tokens=4,
                tail_key=tk,
                tail_value=tv,
                tail_len=tl_t,
                attn_gate=gate,
                is_causal=True,
            )
            ref_prep = prepare_input(ref.reshape(batch, seq_q, in_feats), o_w)
            torch.testing.assert_close(lse_out, rlse, atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(
                linear(prep, o_w).float(),
                linear(ref_prep, o_w).float(),
                atol=1.5e-1,
                rtol=1.5e-1,
            )

        # 2. Lock-free multi-replay HIP/CUDA Graph stress test (100 replays, D=256 & D=128 s64).
        for head_dim in (256, 128):
            batch, kv_heads, q_heads = 4, 2, 16
            in_feats = q_heads * head_dim
            pool = TrellisKVPagePool.empty(
                8, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
            )
            k_raw, v_raw = make_structured_kv(
                8, kv_heads, 64, head_dim, device=dev, dtype=torch.bfloat16, seed=9960 + head_dim
            )
            freeze_trellis_kv_pages_(
                k_raw, v_raw, pool, torch.arange(8, dtype=torch.int32, device=dev)
            )
            pt_g = (
                torch.arange(8, dtype=torch.int32, device=dev)
                .unsqueeze(0)
                .expand(batch, -1)
                .contiguous()
            )
            np_g = torch.tensor([8, 6, 4, 7], dtype=torch.int32, device=dev)
            q_g = torch.randn((batch, 1, q_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
            tk_g = (
                torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
            )
            tv_g = (
                torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
            )
            tl_g = torch.tensor([8, 12, 3, 15], dtype=torch.int32, device=dev)
            gate_g = torch.randn((batch, 1, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
            o_w_g = ConvRotInt8Tensor.from_hp(
                torch.randn((256, in_feats), dtype=torch.bfloat16, device=dev) * 0.05,
                group_size=256,
            )
            # Warmup before capture
            p_warm: PreparedActivation | None = None
            for _ in range(2):
                p_warm = trellis_attention(
                    q_g,
                    pool,
                    pt_g,
                    np_g,
                    tail_key=tk_g,
                    tail_value=tv_g,
                    tail_len=tl_g,
                    attn_gate=gate_g,
                    is_causal=True,
                    prepare_for=o_w_g,
                )
            assert isinstance(p_warm, PreparedActivation)
            assert p_warm.scale is not None
            qdata_buf = torch.empty_like(p_warm.data)
            qscale_buf = torch.empty_like(p_warm.scale)
            out_buf = torch.empty_like(linear(p_warm, o_w_g))
            torch.cuda.synchronize(dev)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                p_cap = trellis_attention(
                    q_g,
                    pool,
                    pt_g,
                    np_g,
                    tail_key=tk_g,
                    tail_value=tv_g,
                    tail_len=tl_g,
                    attn_gate=gate_g,
                    is_causal=True,
                    prepare_for=o_w_g,
                )
                assert isinstance(p_cap, PreparedActivation)
                assert p_cap.scale is not None
                qdata_buf.copy_(p_cap.data)
                qscale_buf.copy_(p_cap.scale)
                out_buf.copy_(linear(p_cap, o_w_g))

            # First replay establishes baseline; 99 rapid replays must match bitwise (no races).
            graph.replay()
            torch.cuda.synchronize(dev)
            base_qdata = qdata_buf.clone()
            base_qscale = qscale_buf.clone()
            for step in range(1, 100):
                graph.replay()
                if step % 10 == 9:
                    torch.cuda.synchronize(dev)
                    assert torch.equal(qdata_buf, base_qdata)
                    assert torch.equal(qscale_buf, base_qscale)

            # Verify mutated input after 100 replays still matches reference.
            tl_g.copy_(torch.tensor([0, 7, 16, 4], dtype=torch.int32, device=dev))
            graph.replay()
            torch.cuda.synchronize(dev)
            ref_s, _ = trellis_kv_attention_reference(
                q_g,
                pool,
                pt_g,
                np_g,
                tail_key=tk_g,
                tail_value=tv_g,
                tail_len=tl_g,
                attn_gate=gate_g,
                is_causal=True,
            )
            ref_s_out = linear(prepare_input(ref_s.reshape(batch, 1, in_feats), o_w_g), o_w_g)
            torch.testing.assert_close(
                out_buf.float(),
                ref_s_out.float().reshape_as(out_buf),
                atol=1.5e-1,
                rtol=1.5e-1,
            )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_convrot_large_batch_parallel_quant_parity(head_dim: int) -> None:
    """Verify large-batch ConvRot (>16 tokens) uses parallel quantizer on both AMD and NVIDIA."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9970 + head_dim)
    batch, seq_q, kv_heads, q_heads = 4, 8, 2, 16
    in_feats = q_heads * head_dim

    with torch.inference_mode():
        pool = TrellisKVPagePool.empty(
            4, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
        )
        k_raw, v_raw = make_structured_kv(
            4, kv_heads, 64, head_dim, device=dev, dtype=torch.bfloat16, seed=9971 + head_dim
        )
        freeze_trellis_kv_pages_(k_raw, v_raw, pool, torch.arange(4, dtype=torch.int32, device=dev))
        pt_lb = (
            torch.arange(4, dtype=torch.int32, device=dev)
            .unsqueeze(0)
            .expand(batch, -1)
            .contiguous()
        )
        np_lb = torch.tensor([4, 3, 2, 4], dtype=torch.int32, device=dev)
        q_lb = (
            torch.randn((batch, seq_q, q_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
        )
        tk_lb = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
        tv_lb = torch.randn((batch, 16, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
        tl_lb = torch.tensor([8, 12, 9, 15], dtype=torch.int32, device=dev)
        o_w_lb = ConvRotInt8Tensor.from_hp(
            torch.randn((256, in_feats), dtype=torch.bfloat16, device=dev) * 0.05,
            group_size=256,
        )
        (prep_lb, lse_lb), launches_lb = record_triton_launches(  # type: ignore[misc]
            lambda: trellis_attention(
                q_lb,
                pool,
                pt_lb,
                np_lb,
                tail_key=tk_lb,
                tail_value=tv_lb,
                tail_len=tl_lb,
                is_causal=True,
                return_lse=True,
                prepare_for=o_w_lb,
            )
        )
        assert isinstance(prep_lb, PreparedActivation)
        assert "trellis_kv_live_tail_attn_kernel" not in launches_lb
        expected_q_kern = (
            "trellis_kv_quantize_convrot_stride64_kernel"
            if head_dim == 128
            else "trellis_kv_quantize_convrot_groups_kernel"
        )
        assert launches_lb[-2:] == ["trellis_kv_split_reduce_unrotate_kernel", expected_q_kern]
        ref_lb, rlse_lb = trellis_kv_attention_reference(
            q_lb,
            pool,
            pt_lb,
            np_lb,
            tail_key=tk_lb,
            tail_value=tv_lb,
            tail_len=tl_lb,
            is_causal=True,
        )
        ref_lb_prep = prepare_input(ref_lb.reshape(batch, seq_q, in_feats), o_w_lb)
        torch.testing.assert_close(lse_lb, rlse_lb, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(
            linear(prep_lb, o_w_lb).float(),
            linear(ref_lb_prep, o_w_lb).float(),
            atol=1.5e-1,
            rtol=1.5e-1,
        )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_d256_warp32_h4_last_cta_4096_parity() -> None:
    """Verify D=256 wave32/warp32 WHT+H4 and 4096-wide last-CTA quant chunk boundaries."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9980)
    kv_heads, head_dim = 2, 256
    pool, rk = _make_frozen_pool(8, kv_heads, head_dim, page_tokens=64, device=dev, seed=9981)
    pt = torch.arange(8, dtype=torch.int32, device=dev).unsqueeze(0).expand(2, -1).contiguous()
    np_t = torch.tensor([8, 5], dtype=torch.int32, device=dev)

    with torch.inference_mode():
        # Exercise 4096-wide last-CTA quant chunk boundaries at D=256:
        # - Hq=8  (2048 < 4096, partial chunk masking)
        # - Hq=16 (4096 == q_blk, exact 1-chunk fast path)
        # - Hq=24 (6144 > 4096, 2-chunk loop + non-pow2 num_heads_pad=32)
        for q_heads, group_size in ((8, 16), (16, 64), (16, 256), (24, 256)):
            in_feats = q_heads * head_dim
            q = make_peaky_query(rk, 2, q_heads, 2, seed=9982 + q_heads + group_size)
            gate = torch.randn((2, 2, q_heads, head_dim), dtype=torch.bfloat16, device=dev)
            o_w = ConvRotInt8Tensor.from_hp(
                torch.randn((256, in_feats), dtype=torch.bfloat16, device=dev) * 0.03,
                group_size=group_size,
            )
            out_fp, lse_fp = trellis_attention(q, pool, pt, np_t, attn_gate=gate, return_lse=True)
            ref_fp, rlse_fp = trellis_kv_attention_reference(q, pool, pt, np_t, attn_gate=gate)
            assert cosine_sim(out_fp, ref_fp) >= 0.9998
            assert (lse_fp - rlse_fp).abs().max().item() <= 0.05

            prep_fused, lse_fused = trellis_attention(
                q, pool, pt, np_t, attn_gate=gate, prepare_for=o_w, return_lse=True
            )
            assert isinstance(prep_fused, PreparedActivation)
            torch.testing.assert_close(lse_fused, lse_fp, atol=1e-4, rtol=1e-4)
            _assert_convrot_prep_parity(
                prep_fused,
                prepare_input(out_fp.reshape(2, 2, in_feats), o_w),
                o_w,
                check_scale_rel=True,
            )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_tail_only_convrot_graph_workspace() -> None:
    """Verify tail-only dense ConvRot with GraphWorkspace self-resetting last-CTA counters."""
    dev = torch.device("cuda:0")
    torch.manual_seed(9989)
    kv_heads, q_heads, head_dim = 2, 16, 256
    empty_pool = TrellisKVPagePool.empty(
        0, kv_heads, head_dim, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
    )
    q_to = torch.randn((2, 1, q_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.4
    tk_to = torch.randn((2, 64, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
    tv_to = torch.randn((2, 64, kv_heads, head_dim), dtype=torch.bfloat16, device=dev) * 0.3
    tl_to = torch.tensor([23, 41], dtype=torch.int32, device=dev)
    np_to = torch.zeros((2,), dtype=torch.int32, device=dev)
    o_w_to = ConvRotInt8Tensor.from_hp(
        torch.randn((256, q_heads * head_dim), dtype=torch.bfloat16, device=dev) * 0.05,
        group_size=256,
    )

    with torch.inference_mode():
        workspace = GraphWorkspace(dev, counter_capacity=64)
        p_warm: PreparedActivation | None = None
        for _ in range(2):
            p_warm = trellis_attention(
                q_to,
                empty_pool,
                num_pages=np_to,
                tail_key=tk_to,
                tail_value=tv_to,
                tail_len=tl_to,
                is_causal=True,
                prepare_for=o_w_to,
            )
        assert isinstance(p_warm, PreparedActivation)
        assert p_warm.scale is not None
        qdata_buf = torch.empty_like(p_warm.data)
        qscale_buf = torch.empty_like(p_warm.scale)
        torch.cuda.synchronize(dev)

        graph = torch.cuda.CUDAGraph()
        with workspace, torch.cuda.graph(graph):
            p_cap = trellis_attention(
                q_to,
                empty_pool,
                num_pages=np_to,
                tail_key=tk_to,
                tail_value=tv_to,
                tail_len=tl_to,
                is_causal=True,
                prepare_for=o_w_to,
            )
            assert isinstance(p_cap, PreparedActivation)
            assert p_cap.scale is not None
            qdata_buf.copy_(p_cap.data)
            qscale_buf.copy_(p_cap.scale)

        graph.replay()
        torch.cuda.synchronize(dev)
        base_qd = qdata_buf.clone()
        base_qs = qscale_buf.clone()
        for _ in range(19):
            graph.replay()
        torch.cuda.synchronize(dev)
        assert torch.equal(qdata_buf, base_qd)
        assert torch.equal(qscale_buf, base_qs)

        tl_to.copy_(torch.tensor([7, 59], dtype=torch.int32, device=dev))
        graph.replay()
        torch.cuda.synchronize(dev)
        ref_to, _ = trellis_kv_attention_reference(
            q_to,
            empty_pool,
            num_pages=np_to,
            tail_key=tk_to,
            tail_value=tv_to,
            tail_len=tl_to,
            is_causal=True,
        )
        _assert_convrot_prep_parity(
            PreparedActivation(
                data=qdata_buf,
                scale=qscale_buf,
                format="convrot_int8",
                logical_dtype=torch.bfloat16,
                leading_shape=(2, 1),
                in_features=q_heads * head_dim,
                group_size=256,
            ),
            prepare_input(ref_to.reshape(2, 1, q_heads * head_dim), o_w_to),
            o_w_to,
            check_scale_rel=True,
        )
