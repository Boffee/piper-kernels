"""Validation, reference, GPU parity, compile, and graph tests for ``candidate_selector``."""

from __future__ import annotations

import math

import pytest
import torch
import torch._dynamo.testing
from _accelerators import rdna4_available, sm80_plus_available
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad

from piper_kernels.ops import candidate_selector
from piper_kernels.ops._candidate_selector.reference import candidate_selector_reference

_GPU_REQUIRED = pytest.mark.skipif(
    not (sm80_plus_available() or rdna4_available()),
    reason="requires supported CUDA/ROCm GPU",
)


def _make_inputs(
    *,
    batch: int = 4,
    seq_len: int = 15,
    top_k: int = 16,
    rank: int = 256,
    vocab_size: int = 1024,
    float_dtype: torch.dtype = torch.bfloat16,
    unary_dtype: torch.dtype | None = None,
    id_dtype: torch.dtype = torch.int64,
    device: torch.device | str = "cpu",
    seed: int = 1234,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    u_dtype = float_dtype if unary_dtype is None else unary_dtype
    cand_ids = torch.randint(0, vocab_size, (batch, seq_len, top_k), generator=g, dtype=id_dtype)
    unary = torch.randn((batch, seq_len, top_k), generator=g, dtype=torch.float32).to(u_dtype)
    gate = (torch.randn((batch, seq_len, rank), generator=g, dtype=torch.float32) * 0.25).to(
        float_dtype
    )
    anchor = torch.randint(0, vocab_size, (batch,), generator=g, dtype=id_dtype)
    pred_cb = (torch.randn((vocab_size, rank), generator=g, dtype=torch.float32) * 0.25).to(
        float_dtype
    )
    succ_cb = (torch.randn((vocab_size, rank), generator=g, dtype=torch.float32) * 0.25).to(
        float_dtype
    )
    dev = torch.device(device)
    if dev.type == "meta":
        return (
            torch.empty((batch, seq_len, top_k), device=dev, dtype=id_dtype),
            torch.empty((batch, seq_len, top_k), device=dev, dtype=u_dtype),
            torch.empty((batch, seq_len, rank), device=dev, dtype=float_dtype),
            torch.empty((batch,), device=dev, dtype=id_dtype),
            torch.empty((vocab_size, rank), device=dev, dtype=float_dtype),
            torch.empty((vocab_size, rank), device=dev, dtype=float_dtype),
        )
    return (
        cand_ids.to(dev),
        unary.to(dev),
        gate.to(dev),
        anchor.to(dev),
        pred_cb.to(dev),
        succ_cb.to(dev),
    )


def _sglang_score_edges_and_follow_maps_fp32(
    cand_ids: torch.Tensor,
    unary: torch.Tensor,
    gate: torch.Tensor,
    anchor: torch.Tensor,
    pred_cb: torch.Tensor,
    succ_cb: torch.Tensor,
) -> torch.Tensor:
    """SGLang-style parallel KxK edge scoring + _follow_maps greedy oracle in FP32."""
    bsz, slots, top_k = cand_ids.shape
    cids = cand_ids.to(torch.int64)
    anc = anchor.to(torch.int64)
    keys = succ_cb[cids].float()
    pred_ids = torch.cat([anc[:, None, None].expand(-1, 1, top_k), cids[:, :-1]], dim=1)
    preds = pred_cb[pred_ids].float()
    edge_scores = unary[:, :, None].float() + torch.einsum(
        "blpr,blcr->blpc", preds * gate[:, :, None].float(), keys
    )
    maps = edge_scores.argmax(dim=-1)
    idx = torch.zeros(bsz, dtype=torch.int64, device=cand_ids.device)
    path: list[torch.Tensor] = []
    for t in range(slots):
        idx = maps[:, t].gather(-1, idx[:, None])[:, 0]
        path.append(idx)
    path_idx = torch.stack(path, dim=1)
    return cids.gather(-1, path_idx.unsqueeze(-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# CPU / meta / FakeTensor / contract tests (always run)
# ---------------------------------------------------------------------------


def test_reference_matches_sglang_parallel_lattice_greedy() -> None:
    inputs = _make_inputs(batch=6, seq_len=15, top_k=16, rank=64, vocab_size=512)
    ref_ids = candidate_selector_reference(*inputs)
    sglang_ids = _sglang_score_edges_and_follow_maps_fp32(*inputs)
    assert torch.equal(ref_ids, sglang_ids)


def test_cpu_device_raises_value_error() -> None:
    inputs = _make_inputs(batch=2, seq_len=4, top_k=8, rank=32, vocab_size=128)
    with pytest.raises(ValueError, match="CUDA/ROCm GPU"):
        candidate_selector(*inputs)


def test_validation_errors() -> None:
    cand_ids, unary, gate, anchor, pred_cb, succ_cb = _make_inputs(
        batch=2, seq_len=4, top_k=8, rank=32, vocab_size=128, device="meta"
    )

    with pytest.raises(TypeError, match="return_probs"):
        candidate_selector(
            cand_ids,
            unary,
            gate,
            anchor,
            pred_cb,
            succ_cb,
            return_probs=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="candidate_ids"):
        candidate_selector(cand_ids.float(), unary, gate, anchor, pred_cb, succ_cb)
    with pytest.raises(ValueError, match="3-D"):
        candidate_selector(cand_ids[0], unary, gate, anchor, pred_cb, succ_cb)
    with pytest.raises(ValueError, match="top_k"):
        candidate_selector(
            torch.empty((2, 4, 0), device="meta", dtype=torch.int64),
            torch.empty((2, 4, 0), device="meta", dtype=torch.bfloat16),
            gate,
            anchor,
            pred_cb,
            succ_cb,
        )
    with pytest.raises(ValueError, match="top_k"):
        candidate_selector(
            torch.empty((2, 4, 65), device="meta", dtype=torch.int64),
            torch.empty((2, 4, 65), device="meta", dtype=torch.bfloat16),
            gate,
            anchor,
            pred_cb,
            succ_cb,
        )
    with pytest.raises(ValueError, match="unary_logits"):
        candidate_selector(cand_ids, unary[:, :, :4], gate, anchor, pred_cb, succ_cb)
    with pytest.raises(ValueError, match="hidden_gate"):
        candidate_selector(cand_ids, unary, gate[:, :3, :], anchor, pred_cb, succ_cb)
    with pytest.raises(ValueError, match="anchor_ids"):
        candidate_selector(cand_ids, unary, gate, anchor[:1], pred_cb, succ_cb)
    with pytest.raises(ValueError, match="predecessor_codebook"):
        candidate_selector(cand_ids, unary, gate, anchor, pred_cb[:, :16], succ_cb)
    with pytest.raises(ValueError, match="successor_codebook"):
        candidate_selector(cand_ids, unary, gate, anchor, pred_cb, succ_cb[:64])
    with pytest.raises(ValueError, match="temperature"):
        candidate_selector(cand_ids, unary, gate, anchor, pred_cb, succ_cb, temperature=-0.5)
    with pytest.raises(ValueError, match="temperature"):
        candidate_selector(cand_ids, unary, gate, anchor, pred_cb, succ_cb, temperature=math.nan)
    with pytest.raises(ValueError, match="temperature"):
        candidate_selector(
            cand_ids,
            unary,
            gate,
            anchor,
            pred_cb,
            succ_cb,
            temperature=torch.empty((3,), device="meta", dtype=torch.float32),
        )
    with pytest.raises(TypeError, match="seed"):
        candidate_selector(
            cand_ids,
            unary,
            gate,
            anchor,
            pred_cb,
            succ_cb,
            seed=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="seed"):
        candidate_selector(cand_ids, unary, gate, anchor, pred_cb, succ_cb, seed=1 << 64)
    with pytest.raises(ValueError, match="pos"):
        candidate_selector(cand_ids, unary, gate, anchor, pred_cb, succ_cb, pos=-1)


def test_reject_autograd_reverse_and_forward() -> None:
    inputs = _make_inputs(batch=2, seq_len=4, top_k=8, rank=32, vocab_size=128, device="meta")
    cand_ids, unary, gate, anchor, pred_cb, succ_cb = inputs

    for idx in (1, 2, 4, 5):
        mut = list(inputs)
        mut[idx] = mut[idx].clone().requires_grad_(True)
        with pytest.raises(RuntimeError, match="autograd"):
            candidate_selector(*mut)

    temp = torch.empty((2,), device="meta", dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="autograd"):
        candidate_selector(*inputs, temperature=temp)

    with forward_ad.dual_level():
        dual_gate = forward_ad.make_dual(gate, torch.empty_like(gate))
        with pytest.raises(RuntimeError, match="autograd"):
            candidate_selector(cand_ids, unary, dual_gate, anchor, pred_cb, succ_cb)


@pytest.mark.parametrize(("batch", "seq_len"), [(4, 15), (0, 15), (4, 0)])
def test_meta_and_fake_tensor_shapes(batch: int, seq_len: int) -> None:
    inputs = _make_inputs(
        batch=batch, seq_len=seq_len, top_k=16, rank=128, vocab_size=512, device="meta"
    )
    out = candidate_selector(*inputs)
    assert out.device.type == "meta"
    assert out.dtype == torch.int64
    assert tuple(out.shape) == (batch, seq_len)

    out2, probs = candidate_selector(*inputs, temperature=0.8, seed=42, pos=3, return_probs=True)
    assert out2.dtype == torch.int64
    assert tuple(out2.shape) == (batch, seq_len)
    assert probs.dtype == torch.float32
    assert tuple(probs.shape) == (batch, seq_len, 16)

    with FakeTensorMode():
        fake_inputs = tuple(torch.empty(t.shape, device="cuda", dtype=t.dtype) for t in inputs)
        f_ids, f_probs = candidate_selector(*fake_inputs, return_probs=True)
        assert f_ids.device.type == "cuda"
        assert tuple(f_ids.shape) == (batch, seq_len)
        assert tuple(f_probs.shape) == (batch, seq_len, 16)


# ---------------------------------------------------------------------------
# GPU parity, edge cases, opcheck, torch.compile, and CUDA/HIP Graph tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU_REQUIRED
@pytest.mark.parametrize(
    ("batch", "seq_len", "top_k", "rank", "vocab_size", "float_dtype", "id_dtype"),
    [
        # Muse Glimmer 1.5 target shape (V=152064, R=256, K=16, S=15)
        (1, 15, 16, 256, 152064, torch.bfloat16, torch.int64),
        (16, 15, 16, 256, 152064, torch.bfloat16, torch.int64),
        # Minimal Triton == 1 auto-specialization edge (B=1, S=1, K=1, R=1)
        (1, 1, 1, 1, 16, torch.float16, torch.int32),
        # Diverse K, R (multi-R-tile, non-pow2, minimal K=1, max K=64) and dtypes
        (4, 7, 1, 64, 512, torch.float16, torch.int32),
        (5, 11, 12, 192, 2048, torch.float32, torch.int32),
        (8, 15, 32, 256, 4096, torch.bfloat16, torch.int64),
        (6, 9, 64, 512, 4096, torch.float16, torch.int64),
        (3, 15, 16, 384, 2048, torch.bfloat16, torch.int32),
    ],
)
def test_gpu_greedy_parity(
    batch: int,
    seq_len: int,
    top_k: int,
    rank: int,
    vocab_size: int,
    float_dtype: torch.dtype,
    id_dtype: torch.dtype,
) -> None:
    inputs = _make_inputs(
        batch=batch,
        seq_len=seq_len,
        top_k=top_k,
        rank=rank,
        vocab_size=vocab_size,
        float_dtype=float_dtype,
        id_dtype=id_dtype,
        device="cuda",
    )
    out = candidate_selector(*inputs)
    out_with_probs, probs = candidate_selector(*inputs, return_probs=True)
    ref, ref_probs = candidate_selector_reference(*inputs, return_probs=True)

    assert out.dtype == torch.int64
    assert torch.equal(out, ref)
    assert torch.equal(out_with_probs, ref)
    torch.testing.assert_close(probs, ref_probs, atol=1e-5, rtol=1e-5)

    # Cross-check against SGLang's parallel KxK lattice implementation on smaller vocab cases.
    if vocab_size <= 4096:
        sglang_ref = _sglang_score_edges_and_follow_maps_fp32(*inputs)
        assert torch.equal(out, sglang_ref)


@pytest.mark.gpu
@_GPU_REQUIRED
def test_gpu_mixed_float_dtypes_and_strided_views() -> None:
    # Mixed unary_logits (fp32) + codebooks/gate (bf16)
    inputs = _make_inputs(
        batch=6,
        seq_len=15,
        top_k=16,
        rank=256,
        vocab_size=2048,
        float_dtype=torch.bfloat16,
        unary_dtype=torch.float32,
        device="cuda",
    )
    out, probs = candidate_selector(*inputs, return_probs=True)
    ref, ref_probs = candidate_selector_reference(*inputs, return_probs=True)
    assert torch.equal(out, ref)
    torch.testing.assert_close(probs, ref_probs, atol=1e-5, rtol=1e-5)

    # Outer-strided slices (zero-copy) + inner-strided transposed gate (auto-contiguous)
    cand_ids, unary, gate, anchor, pred_cb, succ_cb = inputs
    cand_s = cand_ids[::2, ::2, :]
    unary_s = unary[::2, ::2, :]
    gate_s = gate[::2, ::2, :].transpose(1, 2).contiguous().transpose(1, 2)
    anchor_s = anchor[::2]
    assert gate_s.stride(-1) != 1
    out_s = candidate_selector(cand_s, unary_s, gate_s, anchor_s, pred_cb, succ_cb)
    ref_s = candidate_selector_reference(cand_s, unary_s, gate_s, anchor_s, pred_cb, succ_cb)
    assert torch.equal(out_s, ref_s)


@pytest.mark.gpu
@_GPU_REQUIRED
@pytest.mark.parametrize("seed", [0, 123456789, (1 << 63) + 77])
def test_gpu_stochastic_and_mixed_batch_controls(seed: int) -> None:
    inputs = _make_inputs(
        batch=8,
        seq_len=15,
        top_k=16,
        rank=256,
        vocab_size=2048,
        float_dtype=torch.bfloat16,
        device="cuda",
        seed=99,
    )

    # Scalar stochastic controls
    out_id, out_p = candidate_selector(
        *inputs, temperature=0.8, seed=seed, pos=5, return_probs=True
    )
    out_id_noprobs = candidate_selector(*inputs, temperature=0.8, seed=seed, pos=5)
    ref_id, ref_p = candidate_selector_reference(
        *inputs, temperature=0.8, seed=seed, pos=5, return_probs=True
    )
    assert torch.equal(out_id, out_id_noprobs)
    assert torch.equal(out_id, ref_id)
    torch.testing.assert_close(out_p, ref_p, atol=1e-5, rtol=1e-5)

    # Mixed greedy (0.0) and stochastic (> 0.0) per-row GPU tensors
    temps = torch.tensor(
        [0.0, 0.5, 1.0, 0.0, 1.5, 0.2, 0.0, 0.9], device="cuda", dtype=torch.float32
    )
    seeds = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], device="cuda", dtype=torch.int64)
    positions = torch.tensor([0, 10, 20, 30, 40, 50, 60, 70], device="cuda", dtype=torch.int32)
    m_id, m_p = candidate_selector(
        *inputs, temperature=temps, seed=seeds, pos=positions, return_probs=True
    )
    m_ref_id, m_ref_p = candidate_selector_reference(
        *inputs, temperature=temps, seed=seeds, pos=positions, return_probs=True
    )
    assert torch.equal(m_id, m_ref_id)
    torch.testing.assert_close(m_p, m_ref_p, atol=1e-5, rtol=1e-5)

    # 0-D and 1-element control tensors
    t0 = torch.tensor(0.7, device="cuda", dtype=torch.bfloat16)
    s1 = torch.tensor([42], device="cuda", dtype=torch.int64)
    p0 = torch.tensor(3, device="cuda", dtype=torch.int64)
    o0 = candidate_selector(*inputs, temperature=t0, seed=s1, pos=p0)
    r0 = candidate_selector_reference(*inputs, temperature=t0, seed=s1, pos=p0)
    assert torch.equal(o0, r0)


@pytest.mark.gpu
@_GPU_REQUIRED
def test_gpu_edge_cases_ties_oob_inf_empty_nan_isolation() -> None:
    # Empty batch / seq_len
    empty_b = _make_inputs(batch=0, seq_len=15, top_k=16, rank=64, vocab_size=128, device="cuda")
    out_eb, probs_eb = candidate_selector(*empty_b, return_probs=True)
    assert tuple(out_eb.shape) == (0, 15)
    assert tuple(probs_eb.shape) == (0, 15, 16)

    empty_s = _make_inputs(batch=4, seq_len=0, top_k=16, rank=64, vocab_size=128, device="cuda")
    out_es, probs_es = candidate_selector(*empty_s, return_probs=True)
    assert tuple(out_es.shape) == (4, 0)
    assert tuple(probs_es.shape) == (4, 0, 16)

    # Exact ties, OOB IDs (-1 and vocab_size), all -inf, +inf
    batch, seq_len, top_k, rank, vocab_size = 5, 4, 8, 64, 128
    cand_ids, unary, gate, anchor, pred_cb, succ_cb = _make_inputs(
        batch=batch,
        seq_len=seq_len,
        top_k=top_k,
        rank=rank,
        vocab_size=vocab_size,
        float_dtype=torch.float32,
        device="cuda",
    )
    # Row 0: exact ties (zero codebooks, identical unary) -> lowest slot 0 wins
    pred_cb_zero = torch.zeros_like(pred_cb)
    unary_ties = torch.full_like(unary, 1.5)
    out_ties = candidate_selector(cand_ids, unary_ties, gate, anchor, pred_cb_zero, succ_cb)
    assert torch.equal(out_ties, cand_ids[:, :, 0])

    # Row 1: OOB anchor (-1) and OOB candidate IDs (-1 and vocab_size) -> zero codebook contrib
    anchor[1] = -1
    cand_ids[1, 0, 0] = -1
    cand_ids[1, 1, 2] = vocab_size
    # Row 2: all -inf unary logits -> slot 0, probs all 0
    unary[2, 1, :] = -math.inf
    # Row 3: +inf scores at slots 2 and 5 -> uniform 0.5/0.5 probs, lowest slot 2 greedy
    unary[3, 0, 2] = math.inf
    unary[3, 0, 5] = math.inf

    out_edge, probs_edge = candidate_selector(
        cand_ids, unary, gate, anchor, pred_cb, succ_cb, return_probs=True
    )
    ref_edge, ref_probs_edge = candidate_selector_reference(
        cand_ids, unary, gate, anchor, pred_cb, succ_cb, return_probs=True
    )
    assert torch.equal(out_edge, ref_edge)
    torch.testing.assert_close(probs_edge, ref_probs_edge, atol=1e-5, rtol=1e-5)

    # Stochastic path with all -inf and +inf
    out_es2, probs_es2 = candidate_selector(
        cand_ids, unary, gate, anchor, pred_cb, succ_cb, temperature=0.8, seed=7, return_probs=True
    )
    ref_es2, ref_probs_es2 = candidate_selector_reference(
        cand_ids, unary, gate, anchor, pred_cb, succ_cb, temperature=0.8, seed=7, return_probs=True
    )
    assert torch.equal(out_es2, ref_es2)
    torch.testing.assert_close(probs_es2, ref_probs_es2, atol=1e-5, rtol=1e-5)

    # NaN isolation across batch rows AND in-bounds clamp when all valid K < block_k lanes are NaN
    unary_nan = unary.clone()
    unary_nan[0, :, :] = math.nan
    unary_nan[-1, :, :] = math.nan
    out_nan = candidate_selector(cand_ids, unary_nan, gate, anchor, pred_cb, succ_cb)
    assert torch.equal(out_nan[1:-1], out_edge[1:-1])
    assert torch.equal(out_nan[0], cand_ids[0, :, 0])
    assert torch.equal(out_nan[-1], cand_ids[-1, :, 0])

    # Subnormal positive temperature (1/T overflows FP32 to +inf) must not produce 0 * inf = NaN
    out_sub, probs_sub = candidate_selector(
        cand_ids,
        unary,
        gate,
        anchor,
        pred_cb,
        succ_cb,
        temperature=1e-40,
        seed=7,
        return_probs=True,
    )
    ref_sub, ref_probs_sub = candidate_selector_reference(
        cand_ids,
        unary,
        gate,
        anchor,
        pred_cb,
        succ_cb,
        temperature=1e-40,
        seed=7,
        return_probs=True,
    )
    assert not bool(probs_sub.isnan().any())
    assert torch.equal(out_sub, ref_sub)
    torch.testing.assert_close(probs_sub, ref_probs_sub, atol=1e-5, rtol=1e-5)

    # Per-row all-greedy control tensor without return_probs hits the fast greedy branch cleanly
    temps_zero = torch.zeros((batch,), device="cuda", dtype=torch.float32)
    out_zero_t = candidate_selector(
        cand_ids, unary, gate, anchor, pred_cb, succ_cb, temperature=temps_zero
    )
    assert torch.equal(out_zero_t, ref_edge)


@pytest.mark.gpu
@_GPU_REQUIRED
def test_gpu_opcheck_and_torch_compile_dynamic() -> None:
    inputs = _make_inputs(
        batch=4,
        seq_len=15,
        top_k=16,
        rank=256,
        vocab_size=2048,
        float_dtype=torch.bfloat16,
        device="cuda",
    )
    with capture_triton_launches() as greedy_launches:
        _ = candidate_selector(*inputs)
    assert greedy_launches == ["candidate_selector_kernel"]

    with capture_triton_launches() as stoch_launches:
        _ = candidate_selector(*inputs, temperature=0.7, seed=11, pos=2, return_probs=True)
    assert stoch_launches == ["candidate_selector_kernel"]
    torch.library.opcheck(
        torch.ops.piper_kernels.candidate_selector.default,
        inputs,
        kwargs={"temperature": 0.7, "seed": 11, "pos": 2, "return_probs": True},
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )

    counter = torch._dynamo.testing.CompileCounter()

    @torch.compile(fullgraph=True, dynamic=True, backend=counter)
    def compiled_fn(
        cids: torch.Tensor,
        u: torch.Tensor,
        g: torch.Tensor,
        anc: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return candidate_selector(cids, u, g, anc, a, b, temperature=t, seed=3, return_probs=True)

    torch._dynamo.reset()
    for batch, seq_len in [(2, 7), (4, 15), (8, 12)]:
        step_in = _make_inputs(
            batch=batch,
            seq_len=seq_len,
            top_k=16,
            rank=256,
            vocab_size=2048,
            float_dtype=torch.bfloat16,
            device="cuda",
            seed=batch * 10 + seq_len,
        )
        t_vec = torch.linspace(0.0, 1.0, batch, device="cuda", dtype=torch.float32)
        out_c, probs_c = compiled_fn(*step_in, t_vec)
        ref_c, ref_pc = candidate_selector_reference(
            *step_in, temperature=t_vec, seed=3, return_probs=True
        )
        assert torch.equal(out_c, ref_c)
        torch.testing.assert_close(probs_c, ref_pc, atol=1e-5, rtol=1e-5)
    assert counter.frame_count == 1

    # End-to-end Inductor fullgraph execution
    @torch.compile(fullgraph=True, dynamic=True)
    def inductor_fn(
        cids: torch.Tensor,
        u: torch.Tensor,
        g: torch.Tensor,
        anc: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        return candidate_selector(cids, u, g, anc, a, b)

    out_ind = inductor_fn(*inputs)
    assert torch.equal(out_ind, candidate_selector_reference(*inputs))


@pytest.mark.gpu
@_GPU_REQUIRED
def test_gpu_cuda_hip_graph_capture_and_replay() -> None:
    cand_ids, unary, gate, anchor, pred_cb, succ_cb = _make_inputs(
        batch=8,
        seq_len=15,
        top_k=16,
        rank=256,
        vocab_size=4096,
        float_dtype=torch.bfloat16,
        device="cuda",
        seed=1,
    )
    temps = torch.zeros((8,), device="cuda", dtype=torch.float32)
    seeds = torch.arange(8, device="cuda", dtype=torch.int64)
    positions = torch.zeros((8,), device="cuda", dtype=torch.int64)

    # Warmup before capture (match return_probs=True specialization)
    _ = candidate_selector(
        cand_ids,
        unary,
        gate,
        anchor,
        pred_cb,
        succ_cb,
        temperature=temps,
        seed=seeds,
        pos=positions,
        return_probs=True,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf, probs_buf = candidate_selector(
            cand_ids,
            unary,
            gate,
            anchor,
            pred_cb,
            succ_cb,
            temperature=temps,
            seed=seeds,
            pos=positions,
            return_probs=True,
        )

    # Replay 1: greedy
    graph.replay()
    torch.cuda.synchronize()
    ref1, ref_p1 = candidate_selector_reference(
        cand_ids,
        unary,
        gate,
        anchor,
        pred_cb,
        succ_cb,
        temperature=temps,
        seed=seeds,
        pos=positions,
        return_probs=True,
    )
    assert torch.equal(out_buf, ref1)
    torch.testing.assert_close(probs_buf, ref_p1, atol=1e-5, rtol=1e-5)

    # Replay 2: mutate inputs and switch half the batch to stochastic in-place
    cand2, unary2, gate2, anchor2, _, _ = _make_inputs(
        batch=8,
        seq_len=15,
        top_k=16,
        rank=256,
        vocab_size=4096,
        float_dtype=torch.bfloat16,
        device="cuda",
        seed=2,
    )
    cand_ids.copy_(cand2)
    unary.copy_(unary2)
    gate.copy_(gate2)
    anchor.copy_(anchor2)
    temps.copy_(
        torch.tensor([0.0, 0.7, 0.0, 1.2, 0.5, 0.0, 0.9, 1.0], device="cuda", dtype=torch.float32)
    )
    positions.fill_(15)

    graph.replay()
    torch.cuda.synchronize()
    ref2, ref_p2 = candidate_selector_reference(
        cand_ids,
        unary,
        gate,
        anchor,
        pred_cb,
        succ_cb,
        temperature=temps,
        seed=seeds,
        pos=positions,
        return_probs=True,
    )
    assert torch.equal(out_buf, ref2)
    torch.testing.assert_close(probs_buf, ref_p2, atol=1e-5, rtol=1e-5)
