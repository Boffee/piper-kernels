"""Mean/minmax pooling, FP32 routing scores, and stable GPU route selection tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import Mock

import pytest
import torch
from _accelerators import (
    exact_sm120_available,
    rdna4_available,
    sm8x_available,
    sparse_piper_native_available,
)
from _triton_inspection import capture_triton_launches
from torch.testing import assert_close

from piper_kernels.attention import (
    SparsePiperConfig,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels.attention._piper import contracts, dispatch
from piper_kernels.attention._piper._nvidia import backend as nv_backend
from piper_kernels.attention._piper.reference import (
    PackedRoutes,
    coarse_attention_residual,
    mean_pool_block_values,
    reference_sparse_piper_attention,
)

type _T = torch.Tensor


def _block_vals(total_blocks: int, heads: int, hd: int) -> _T:
    return (
        torch.arange(total_blocks, dtype=torch.bfloat16, device="cuda")
        .repeat_interleave(64)[None, :, None, None]
        .expand(1, total_blocks * 64, heads, hd)
        .contiguous()
    )


def _qkvg(
    shape: tuple[int, int, int, int],
    seed: int,
    dtype: torch.dtype = torch.float32,
    *,
    hm: bool = False,
    grad: bool = False,
) -> list[_T]:
    gen = torch.Generator().manual_seed(seed)
    gs = (shape[0], shape[2], shape[1], shape[3]) if hm else shape
    ts = [torch.randn(gs, dtype=dtype, generator=gen, requires_grad=grad) for _ in range(4)]
    return [t.transpose(1, 2) for t in ts] if hm else ts


def _coarse(
    q: _T,
    k: _T,
    v: _T,
    g: _T,
    routing: Literal["mean", "minmax"] = "minmax",
    scale: float | None = None,
    **kw: Any,
) -> _T:
    s = q.shape[-1] ** -0.5 if scale is None else scale
    return sparse_piper_coarse_residual(q, k, v, g, routing=routing, coarse_scale=s, **kw)


def _block_extrema(x_bhsd: _T, bl: _T | None = None) -> tuple[_T, _T]:
    x = x_bhsd.float()
    if bl is not None:
        blks = x.unflatten(2, (bl.numel(), 64)).unbind(2)
        sl = [b[:, :, : int(ln)] for b, ln in zip(blks, bl, strict=True)]
    else:
        sl = [x[:, :, s : s + 64] for s in range(0, x.shape[2], 64)]
    return torch.stack([s.amax(dim=2) for s in sl], dim=2), torch.stack(
        [s.amin(dim=2) for s in sl], dim=2
    )


def _ref_minmax_coarse(
    q: _T, k: _T, v: _T, gate: _T, *, bl: _T | None = None, kb: int | None = None
) -> tuple[_T, _T, _T, _T]:
    qm, qn = _block_extrema(q.transpose(1, 2), bl)
    qs = qm + qn
    kt = k.transpose(1, 2)[:, :, : None if kb is None else kb * 64]
    km, kn = _block_extrema(kt, None if bl is None else bl[:kb])
    pv = mean_pool_block_values(v.transpose(1, 2), bl)[:, :, :kb]
    sc = torch.maximum(qs @ km.mT, qs @ kn.mT) * (q.shape[-1] ** -0.5)
    return coarse_attention_residual(sc, pv, gate.transpose(1, 2)).transpose(1, 2), qs, km, kn


def _layout(counts: Sequence[int], dev: str | torch.device) -> SimpleNamespace:
    offs = [0]
    for c in counts:
        offs.append(offs[-1] + c)
    return SimpleNamespace(
        head_keep_blocks=torch.tensor(counts, device=dev, dtype=torch.int32),
        route_head_offsets=torch.tensor(offs, device=dev, dtype=torch.int32),
        routes_per_query=offs[-1],
    )


def _expected_routes(
    scores: _T, counts: Sequence[int], *, q_off: int = 0, mask: _T | None = None, guard: int = 0
) -> _T:
    lay, cs = _layout(counts, "cpu"), scores.cpu()
    batch, _, qb, kb = cs.shape
    q_stop = q_off + qb
    routes = torch.full((batch, q_stop + guard, lay.routes_per_query), 0xA5A5, dtype=torch.uint16)
    forced = None
    if mask is not None:
        k_ids = torch.arange(kb)
        forced = ((mask.cpu()[q_off:q_stop, k_ids // 32] >> (k_ids % 32)) & 1).bool()
    offs = lay.route_head_offsets.tolist()
    for h, count in enumerate(counts):
        sel = torch.argsort(cs[:, h], dim=-1, descending=True, stable=True)
        if forced is not None:
            pri = forced[None].expand(batch, -1, -1).gather(-1, sel)
            sel = sel.gather(-1, torch.argsort(pri.int(), dim=-1, descending=True, stable=True))
        routes[:, q_off:q_stop, offs[h] : offs[h + 1]] = (
            sel[..., :count].sort(dim=-1).values.to(torch.uint16)
        )
    return routes


def _assert_routes(
    sel: Any,
    scores: _T,
    counts: Sequence[int],
    *,
    q_off: int = 0,
    mask: _T | None = None,
    guard: int = 0,
    gpu_s: _T | None = None,
) -> None:
    exp = _expected_routes(scores, counts, q_off=q_off, mask=mask, guard=guard)
    lay, act = _layout(counts, "cuda"), torch.full_like(exp, 0xA5A5, device="cuda")
    kw: dict[str, Any] = {"query_block_offset": q_off}
    if mask is not None:
        kw["force_block_mask"] = mask
    sel(
        scores.cuda() if gpu_s is None else gpu_s,
        act,
        lay.head_keep_blocks,
        lay.route_head_offsets,
        **kw,
    )
    assert_close(act.cpu(), exp, atol=0, rtol=0)


def _minmax_score(q: _T, p: _T, a: _T, scale: float | None = None) -> _T:
    scorer = dispatch.select_minmax_scores(q, p, a)
    assert scorer is not None
    return scorer(q, p, a, score_scale=scale)


def _fp64_scores(q: _T, p: _T, a: _T, scale: float | None = None) -> _T:
    gqa = q.shape[1] // p.shape[1]
    left = q.double() @ p.repeat_interleave(gqa, dim=1).double().transpose(-1, -2)
    right = q.double() @ a.repeat_interleave(gqa, dim=1).double().transpose(-1, -2)
    return (
        torch.maximum(left, right) if scale is None else torch.maximum(left * scale, right * scale)
    )


def _assert_fp64(
    act: _T,
    ts: Sequence[_T],
    scale: float | None = None,
    *,
    atol: float = 2e-5,
    equal_nan: bool = False,
) -> None:
    assert_close(
        act.double(),
        _fp64_scores(ts[0], ts[1], ts[2], scale),
        atol=atol,
        rtol=2e-5,
        equal_nan=equal_nan,
    )


def _summary_runner(
    q_s: _T, k_p: _T, k_a: _T, ratios: Sequence[float], mode: int, *, backend: Any = None
) -> Callable[[], Any]:
    b, h, qb, d = q_s.shape
    kvh, kb, dev = k_p.shape[1], k_p.shape[2], q_s.device
    tb = max(qb, kb)
    seq = tb * 64
    specs = (
        ((b, kvh, seq, d), torch.int8),
        ((b, kvh, seq), torch.float32),
        ((b, kvh, tb, 2, d), torch.int8),
        ((b, kvh, tb, 2), torch.float32),
        ((b, kvh, tb, d, 64), torch.int8),
        ((b, kvh, seq), torch.float32),
        ((b, kvh, tb, d), torch.bfloat16),
    )
    dum = [torch.empty(sh, device=dev, dtype=dt) for sh, dt in specs]
    prof = SparsePiperConfig(ratios)._ratio_profile
    ctx = dispatch.prepare_quantized_sparse_piper_context(
        *dum[:4], k_p, k_a, *dum[4:], prof, kb, seq, mode, backend=backend
    )
    q_i8, q_sc = (
        torch.empty((b, h, qb * 64, d), device=dev, dtype=torch.int8),
        torch.empty((b, h, qb * 64), device=dev),
    )
    return lambda: dispatch.prepare_quantized_sparse_piper_query(
        ctx, q_i8, q_sc, q_s, global_block_offset=0
    )[0]


def _capture_graph[R](fn: Callable[[], R]) -> tuple[torch.cuda.CUDAGraph, R]:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        res = fn()
    return graph, res


@pytest.fixture
def route_selector() -> Any:
    if not (exact_sm120_available() or sm8x_available() or rdna4_available()):
        pytest.skip("requires SM8x, SM120, or RDNA4 route selection")
    sel = dispatch.select_route_selector(torch.empty(0, device="cuda", dtype=torch.uint16))
    assert sel is not None
    return sel


@pytest.fixture
def generator() -> torch.Generator:
    if not (exact_sm120_available() or rdna4_available()):
        pytest.skip("requires RDNA4 or SM120 scoring")
    return torch.Generator(device="cuda").manual_seed(671)


@pytest.fixture
def summaries(generator: torch.Generator) -> Any:
    def make(
        rows: int, keys: int, *, heads: int = 3, kv_heads: int | None = None
    ) -> tuple[_T, ...]:
        q = torch.randn((2, heads, rows * 2, 136), device="cuda", generator=generator)
        kvh = heads if kv_heads is None else kv_heads
        p = torch.randn((2, kvh, keys + 3, 144), device="cuda", generator=generator)
        a = torch.empty_like(p).normal_(generator=generator)
        return q[:, :, ::2, :128], p[:, :, :keys, :128], a[:, :, :keys, :128]

    return make


# --- Mean & minmax pooling and summary tests ---


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(64), reason="requires native sparse-attention"
)
def test_mean_routing_and_exact_ties_prefer_lower_key_index() -> None:
    q = torch.zeros((1, 256, 2, 64), dtype=torch.bfloat16, device="cuda")
    k = torch.zeros_like(q)
    for h, qv, kv in (
        (0, ([1.0, 0.0], [0.0, 1.0]), ([1.0, 0.0], [0.0, 1.0], [2.0, 2.0])),
        (1, ([-1.0, 0.0], [0.0, -1.0]), ([1.0, 0.0], [0.0, 1.0], [-2.0, -2.0])),
    ):
        for i, v in enumerate(qv):
            q[:, i * 64 : (i + 1) * 64, h, :2] = torch.tensor(v, device="cuda")
        for i, v in enumerate(kv):
            k[:, i * 64 : (i + 1) * 64, h, :2] = torch.tensor(v, device="cuda")
    cfg = SparsePiperConfig((1 / 3, 2 / 3), routing="mean")
    out = sparse_piper_attention(
        q, k, _block_vals(4, 2, 64), cfg, sparse_key_blocks=3, sparse_query_blocks=2, scale=1e-4
    )
    assert_close(
        out[0, :64, :, 0].float().mean(0).cpu(), torch.tensor([2.5, 2.0]), atol=0.05, rtol=0
    )
    assert_close(
        out[0, 64:128, :, 0].float().mean(0).cpu(),
        torch.tensor([2.5, 5.0 / 3.0]),
        atol=0.05,
        rtol=0,
    )

    zq, v5 = (
        torch.zeros((1, 320, 1, 64), dtype=torch.bfloat16, device="cuda"),
        _block_vals(5, 1, 64),
    )
    for routing in ("mean", "minmax"):
        tcfg = SparsePiperConfig((0.5,), routing=routing)
        tie = sparse_piper_attention(
            zq,
            torch.zeros_like(zq),
            v5,
            tcfg,
            sparse_key_blocks=4,
            sparse_query_blocks=2,
            scale=1e-4,
        )
        assert_close(
            tie[0, :128, 0, 0].float().cpu(), torch.full((128,), 5.0 / 3.0), atol=0.05, rtol=0
        )


def test_ragged_query_mean_and_chunked_mean_coarse_residual() -> None:
    q = torch.zeros((1, 1, 65, 128), dtype=torch.bfloat16)
    q[:, :, :64], q[:, :, 64] = 2, 7
    pooled = mean_pool_block_values(q)
    assert_close(pooled[:, :, 0], torch.full_like(pooled[:, :, 0], 2))
    assert_close(pooled[:, :, 1], torch.full_like(pooled[:, :, 1], 7))

    q4, k4, v4, g4 = _qkvg((1, 385 * 64, 2, 8), 72)
    qm, km, vm = (mean_pool_block_values(t.transpose(1, 2)) for t in (q4, k4, v4))
    exp = (torch.softmax((qm @ km.mT) * (8**-0.5), dim=-1) @ vm).repeat_interleave(
        64, dim=2
    ).transpose(1, 2) * g4
    assert_close(_coarse(q4, k4, v4, g4, "mean"), exp)


@pytest.mark.parametrize("padded", [False, True])
def test_minmax_routing_matches_explicit_extrema_and_ignores_invalid_tails(padded: bool) -> None:
    bl = torch.tensor([64, 17, 51], dtype=torch.int32) if padded else None
    q, k, v, gate = _qkvg((1, 192 if padded else 145, 2, 64), 641 if padded else 55, torch.bfloat16)
    if padded:
        assert bl is not None
        valid = (torch.arange(64)[None, :] < bl[:, None]).reshape(1, -1, 1, 1)
        exp = _coarse(
            *(torch.where(valid, t, torch.zeros_like(t)) for t in (q, k, v)), gate, block_lengths=bl
        )
        for fill in (-10_000.0, 10_000.0):
            act = _coarse(
                *(torch.where(valid, t, torch.tensor(fill, dtype=t.dtype)) for t in (q, k, v)),
                gate,
                block_lengths=bl,
            )
            assert_close(act[valid.expand_as(act)], exp[valid.expand_as(exp)])
        return

    exp, qs, km, kn = _ref_minmax_coarse(q, k, v, gate)
    prep = _summary_runner(
        qs,
        km[:, :, :2].contiguous(),
        kn[:, :, :2].contiguous(),
        (0.5, 1.0),
        contracts.MINMAX_ROUTING,
        backend=nv_backend.BACKEND,
    )()
    assert prep.query.routes is not None
    assert prep.context.route_head_offsets is not None
    assert prep.context.head_keep_blocks is not None
    routes = PackedRoutes(
        prep.query.routes, prep.context.route_head_offsets, prep.context.head_keep_blocks
    )
    ref_seq = reference_sparse_piper_attention(
        q, k, v, head_keep_ratios=(0.5, 1.0), sparse_key_blocks=2, scale=0.125, routing="minmax"
    )
    ref_sum = reference_sparse_piper_attention(q, k, v, routes, sparse_key_blocks=2, scale=0.125)
    assert_close(ref_seq, ref_sum, atol=0, rtol=0)
    assert_close(_coarse(q, k, v, gate), exp, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    ("seed", "seq", "kb", "bl"),
    [
        (642, 385 * 64, 3, torch.tensor([64, 17, 51] + [64] * 381 + [37], dtype=torch.int32)),
        (643, 64 + 17, None, None),
    ],
    ids=["padded_385_blocks", "partial_block"],
)
def test_sparse_piper_coarse_residual_minmax_composition(
    seed: int, seq: int, kb: int | None, bl: _T | None
) -> None:
    q, k, v, gate = _qkvg((1, seq, 2, 8), seed)
    exp, _, _, _ = _ref_minmax_coarse(q, k, v, gate, bl=bl, kb=kb)
    assert_close(_coarse(q, k, v, gate, coarse_key_blocks=kb, block_lengths=bl), exp)


def test_sparse_piper_coarse_residual_minmax_gradients_and_dynamic_compile() -> None:
    bl = torch.tensor([64, 17], dtype=torch.int32)
    for use_compile in (False, True):
        ts = _qkvg((1, 128, 2, 4), 644, grad=True)
        try:
            fn = (
                torch.compile(sparse_piper_coarse_residual, backend="eager", fullgraph=True)
                if use_compile
                else sparse_piper_coarse_residual
            )
            fn(*ts, routing="minmax", coarse_scale=0.5, block_lengths=bl).square().sum().backward()
        finally:
            if use_compile:
                torch.compiler.reset()
        for t in ts:
            assert t.grad is not None
            assert bool(torch.all(torch.isfinite(t.grad)))

    q, k, v, gate = _qkvg((1, 128, 1, 4), 645)
    graphs: list[Any] = []

    def _capture(graph: Any, _inputs: Any) -> Any:
        graphs.append(graph)
        return graph.forward

    def _run(cand_bl: _T) -> _T:
        return _coarse(q, k, v, gate, scale=0.5, block_lengths=cand_bl)

    bl1, bl2 = torch.tensor([64, 17], dtype=torch.int32), torch.tensor([63, 18], dtype=torch.int32)
    try:
        compiled = torch.compile(_run, backend=_capture, fullgraph=True)
        first, second = compiled(bl1), compiled(bl2)
    finally:
        torch.compiler.reset()
    assert len(graphs) == 1
    assert not torch.equal(first, second)
    assert_close(first, _run(bl1))
    assert_close(second, _run(bl2))


@pytest.mark.gpu
def test_native_packed_and_ragged_routes_match_policy(require_native_routing: None) -> None:
    gen = torch.Generator().manual_seed(54)
    q = torch.randn((1, 320, 3, 128), dtype=torch.bfloat16, generator=gen)
    k = torch.randn((1, 320, 3, 128), dtype=torch.bfloat16, generator=gen)
    v = torch.randn_like(k)
    exp = reference_sparse_piper_attention(
        q, k, v, head_keep_ratios=(0.25, 0.75, 1.0), sparse_key_blocks=4, routing="minmax"
    )
    cfg = SparsePiperConfig((0.25, 0.75, 1.0), routing="minmax")
    act = sparse_piper_attention(q.cuda(), k.cuda(), v.cuda(), cfg, sparse_key_blocks=4)
    assert_close(act.cpu().float(), exp.float(), atol=0.05, rtol=0.02)

    g_dev, seq = torch.Generator(device="cuda").manual_seed(65), 255
    qs = torch.randn((1, 319, 2, 128), dtype=torch.bfloat16, generator=g_dev, device="cuda")
    kr = torch.randn((1, seq, 2, 128), dtype=torch.bfloat16, generator=g_dev, device="cuda")
    vr, rcfg = torch.randn_like(kr), SparsePiperConfig((0.25, 0.75), routing="minmax")
    qs[:, seq:] = 10_000
    pos = sparse_piper_attention(qs[:, :seq], kr, vr, rcfg, sparse_key_blocks=3)
    qs[:, seq:] = -10_000
    assert torch.equal(pos, sparse_piper_attention(qs[:, :seq], kr, vr, rcfg, sparse_key_blocks=3))


@pytest.mark.gpu
@pytest.mark.parametrize(("routing", "seed"), [("mean", 73), ("minmax", 545)])
@pytest.mark.parametrize("hm", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_native_padded_summaries_match_portable_valid_prefix(
    require_native_routing: None,
    routing: Literal["mean", "minmax"],
    seed: int,
    hm: bool,
    dtype: torch.dtype,
) -> None:
    bl = torch.tensor([64, 17, 51], dtype=torch.int32)
    q, k, v, gate = _qkvg((1, 192, 2, 128), seed, dtype, hm=hm)
    vr = (torch.arange(64)[None, :] < bl[:, None]).reshape(1, -1, 1, 1)
    bad = [
        torch.where(vr, t, torch.tensor(f, dtype=dtype))
        for t, f in ((q, 10_000), (k, -10_000), (v, 10_000))
    ]
    if hm:
        bad = [t.transpose(1, 2).contiguous().transpose(1, 2) for t in bad]
    clean = [torch.where(vr, t, torch.zeros_like(t)) for t in (q, k, v)]
    exp = _coarse(*clean, gate, routing, block_lengths=bl)
    act = _coarse(*(t.cuda() for t in bad), gate.cuda(), routing, block_lengths=bl.cuda())
    valid, tol = vr.expand_as(act), (2e-2 if dtype is torch.bfloat16 else 5e-3)
    assert_close(act.cpu()[valid], exp[valid], atol=tol, rtol=tol)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("routing", "seq", "hd", "hm", "seed", "tol"),
    [
        ("minmax", 193, 128, True, 546, 2e-2),
        ("minmax", 193, 128, False, 546, 2e-2),
        *(
            (r, s, hd, False, b + s + hd, 1e-2)
            for r, b in (("mean", 74), ("minmax", 547))
            for s in (1, 32)
            for hd in (64, 128)
        ),
    ],
)
def test_native_unpadded_summaries_match_portable(
    require_native_routing: None,
    routing: Literal["mean", "minmax"],
    seq: int,
    hd: int,
    hm: bool,
    seed: int,
    tol: float,
) -> None:
    q, k, v, gate = _qkvg((1, seq, 2, hd), seed, torch.bfloat16, hm=hm)
    act = _coarse(q.cuda(), k.cuda(), v.cuda(), gate.cuda(), routing)
    assert_close(act.cpu(), _coarse(q, k, v, gate, routing), atol=tol, rtol=tol)


# --- Shared GPU route selection tests ---


@pytest.mark.gpu
@pytest.mark.parametrize("kb", [1, 7, 511, 512, 513, 1024, 1025, 1562, 2048, 2049, 4097, 65_536])
@pytest.mark.parametrize("strided", [False, True])
def test_stable_routes_match_portable_policy(route_selector: Any, kb: int, strided: bool) -> None:
    st = torch.randint(
        -16, 17, (2, 4, 8, kb + 9), generator=torch.Generator().manual_seed(546)
    ).float()
    scores = st[:, :, 1:7:2, :kb] if strided else st[:, :, 1:7:2, :kb].contiguous()
    counts = [1, max(1, kb // 4), max(1, kb - 1), kb]
    gpu_s = st.cuda()[:, :, 1:7:2, :kb] if strided else scores.cuda()
    _assert_routes(route_selector, scores, counts, q_off=2, guard=2, gpu_s=gpu_s)


@pytest.mark.gpu
@pytest.mark.parametrize("pattern", ["ties", "signed_zero", "adjacent", "extremes"])
def test_fp32_ordering_and_ties_across_selector_tiles(route_selector: Any, pattern: str) -> None:
    one, lim = torch.tensor(1.0), torch.finfo(torch.float32)
    nxt = torch.nextafter(one, one + 1)
    vals = {
        "ties": torch.tensor([-1.0, 2.0, 2.0, -1.0]),
        "signed_zero": torch.tensor([-0.0, 0.0]),
        "adjacent": torch.stack((one, nxt, -one, -nxt)),
        "extremes": torch.tensor([-lim.max, -lim.tiny, lim.tiny, lim.max]),
    }[pattern]
    scores = vals.repeat(513)[:1025].expand(2, 4, 3, -1).contiguous()
    _assert_routes(route_selector, scores, [1, 511, 512, 1025], q_off=1, guard=2)


@pytest.mark.gpu
@pytest.mark.parametrize("qb", [64, 27])
def test_h3_chunk_routes_avoid_host_readback(
    route_selector: Any, monkeypatch: pytest.MonkeyPatch, qb: int
) -> None:
    gen = torch.Generator(device="cuda").manual_seed(547)
    qs = torch.randint(-4, 5, (1, 56, qb, 128), device="cuda", generator=gen).float()
    ks = torch.randint(-4, 5, (1, 1, 1562, 128), device="cuda", generator=gen).float()
    ratios = (391 / 1562,) * 56
    assert SparsePiperConfig(ratios).resolve_head_keep_blocks(1562) == (391,) * 56
    exp = _expected_routes(_fp64_scores(qs, ks, ks).float(), [391] * 56)
    run_q = _summary_runner(qs, ks, ks[:, :, :0], ratios, contracts.MEAN_ROUTING)
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", Mock(side_effect=AssertionError("host readback")))
        patch.setattr(torch.Tensor, "tolist", Mock(side_effect=AssertionError("host readback")))
        patch.setattr(torch, "argsort", Mock(side_effect=AssertionError("portable sort")))
        prepared = run_q()
    assert prepared.query.routes is not None
    assert_close(prepared.query.routes.cpu(), exp, atol=0, rtol=0)


@pytest.mark.gpu
def test_route_selector_nondefault_stream_and_graph_replay(route_selector: Any) -> None:
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        scores, lay = torch.randn((2, 3, 5, 1562), device="cuda"), _layout([1, 390, 1562], "cuda")
        act = torch.full((2, 5, lay.routes_per_query), 0xA5A5, device="cuda", dtype=torch.uint16)
        route_selector(
            scores, act, lay.head_keep_blocks, lay.route_head_offsets, query_block_offset=0
        )
    torch.cuda.current_stream().wait_stream(stream)
    assert_close(act.cpu(), _expected_routes(scores, [1, 390, 1562]), atol=0, rtol=0)

    gs, gl = torch.randn((1, 3, 5, 513), device="cuda"), _layout([1, 129, 513], "cuda")
    ga = torch.full((1, 5, gl.routes_per_query), 0xA5A5, device="cuda", dtype=torch.uint16)
    graph, _ = _capture_graph(
        lambda: route_selector(
            gs, ga, gl.head_keep_blocks, gl.route_head_offsets, query_block_offset=0
        )
    )
    for _ in range(3):
        gs.normal_()
        graph.replay()
        assert_close(ga.cpu(), _expected_routes(gs, [1, 129, 513]), atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("kb", [1029, 2053])
@pytest.mark.parametrize("branch", ["shift24", "shift16", "shift8", "shift0_ties", "full_keep"])
def test_radix_early_exit_branches_match_portable_policy(
    route_selector: Any, kb: int, branch: str
) -> None:
    raw, base, idx = (
        torch.zeros((1, 2, 2, kb), dtype=torch.int32),
        0x3F800000,
        torch.arange(kb, dtype=torch.int32),
    )
    if branch == "shift24":
        raw[:, :, :, :16], raw[:, :, :, 16:], counts = 0x42000000, base, [16, 16]
    elif branch == "shift16":
        raw[:], counts = base | (((kb - 1 - idx) & 0x7F) << 16), [1, kb // 128]
    elif branch == "shift8":
        raw[:], counts = base | (((kb - 1 - idx) & 0xFF) << 8), [kb // 256] * 2
    elif branch == "shift0_ties":
        raw[:], counts = base | ((kb - 1 - (idx % 32)) & 0xFF), [7, 257]
    else:
        raw[:], counts = base, [kb, kb]
    scores = raw.view(torch.float32)
    scores[0, 1, 1] = scores[0, 1, 1].flip(dims=(-1,))
    _assert_routes(route_selector, scores, counts)


@pytest.mark.gpu
@pytest.mark.parametrize("kb", [515, 2055])
@pytest.mark.parametrize(
    ("counts", "ext"), [([3, 3], False), ([3, 4], True), ([3, 17], False), ([3, 17], True)]
)
def test_radix_early_exit_with_forced_tiles_and_extremes(
    route_selector: Any, kb: int, counts: list[int], ext: bool
) -> None:
    forced = [2, 100, kb - 1]
    scores = torch.randn((1, 2, 2, kb), generator=torch.Generator().manual_seed(548))
    if ext:
        fmax = torch.finfo(torch.float32).max
        scores[:, :, :, 0], scores[:, :, :, 1] = float("inf"), fmax
        scores[:, :, :, 3], scores[:, :, :, 4] = -fmax, float("-inf")
    f_ids = torch.tensor(forced, device="cuda", dtype=torch.int32).expand(2, -1).contiguous()
    f_cnt = torch.full((2,), len(forced), device="cuda", dtype=torch.int32)
    _assert_routes(
        route_selector, scores, counts, mask=dispatch.build_force_block_bitmask(f_ids, f_cnt, kb)
    )


# --- FP32 minmax scoring tests ---


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("rows", "keys", "kv_heads"),
    [
        *((r, k, None) for r in (1, 27, 64) for k in (7, 513, 1562)),
        *((r, 513, 1) for r in (65, 128, 384, 385)),
    ],
)
@pytest.mark.parametrize("scale", [None, 0.125, -0.5])
def test_scores_match_fp64_across_shapes_strides_shared_kv_and_scaling(
    summaries: Any, rows: int, keys: int, kv_heads: int | None, scale: float | None
) -> None:
    ts = summaries(rows, keys, kv_heads=kv_heads)
    act = _minmax_score(*ts, scale)
    assert act.is_contiguous()
    assert act.dtype is torch.float32
    _assert_fp64(act, ts, scale)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [384, 40], ids=["full_chunk", "final_chunk"])
def test_h56_150k_routing_chunks_match_fp64(generator: torch.Generator, rows: int) -> None:
    ts = [
        torch.randn((1, 56, b, 128), device="cuda", generator=generator) for b in (rows, 2343, 2343)
    ]
    act = _minmax_score(*ts)
    for h in range(56):
        _assert_fp64(act[:, h : h + 1], [t[:, h : h + 1] for t in ts])


@pytest.mark.gpu
def test_large_query_routes_preserve_exact_ties_across_chunks(summaries: Any) -> None:
    q, p, a = [t.round().contiguous() for t in summaries(385, 1537, heads=16, kv_heads=1)]
    p[:, :, 1::2], a[:, :, 1::2] = p[:, :, :-1:2], a[:, :, :-1:2]
    p[:, :, 64], a[:, :, 64] = p[:, :, 63], a[:, :, 63]
    q[:, :, [0, 255, 256]] = 0
    counts = tuple((1, 257, 1537)[h % 3] for h in range(16))
    ratios = tuple(c / 1537 for c in counts)
    assert SparsePiperConfig(ratios).resolve_head_keep_blocks(1537) == counts
    run_q = _summary_runner(q, p, a, ratios, contracts.MINMAX_ROUTING)
    exp = _expected_routes(_fp64_scores(q, p, a), counts).long()
    with capture_triton_launches() as launched:
        act = run_q()
    assert act.query.routes is not None
    assert sum("minmax_scores" in name for name in launched) == 2
    assert_close(act.query.routes.cpu().long(), exp, atol=0, rtol=0)
    assert_close(exp[0, [0, 255, 256]], torch.cat([torch.arange(c) for c in counts]).expand(3, -1))


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [None, 0.125])
@pytest.mark.parametrize(("rows", "heads"), [(64, 56), (384, 3)])
def test_scores_bypass_torch_gemms_and_match_exact_integer_products(
    summaries: Any, monkeypatch: pytest.MonkeyPatch, scale: float | None, rows: int, heads: int
) -> None:
    ts = [t.round() for t in summaries(rows, 1562, heads=heads)]
    exp = _fp64_scores(*ts, scale).float()
    with monkeypatch.context() as patch:
        patch.setattr(torch, "bmm", Mock(side_effect=AssertionError("unfused scoring")))
        patch.setattr(torch, "baddbmm", Mock(side_effect=AssertionError("unfused scoring")))
        act = _minmax_score(*ts, scale)
    assert_close(act, exp, atol=0, rtol=0)


@pytest.mark.gpu
def test_scores_unaligned_views_extreme_fp32_range_and_nan(
    summaries: Any, generator: torch.Generator
) -> None:
    unaligned = [
        torch.randn((2, 3, r, w), device="cuda", generator=generator)[..., 1:129]
        for r, w in ((27, 137), (513, 139), (513, 141))
    ]
    assert all(t.data_ptr() % 16 != 0 for t in unaligned)
    _assert_fp64(_minmax_score(*unaligned), unaligned)

    for qs, ks in ((1e20, 1e-20), (1e-20, 1e20), (torch.finfo(torch.float32).max, 1e-37)):
        q, p, a = summaries(27, 513)
        q.uniform_(-1, 1, generator=generator).mul_(qs)
        p.uniform_(-1, 1, generator=generator).mul_(ks)
        a.uniform_(-1, 1, generator=generator).mul_(ks)
        act = _minmax_score(q, p, a)
        assert torch.isfinite(act).all()
        _assert_fp64(act, (q, p, a), atol=1e-4)

    qn, pn, an = summaries(1, 7)
    an[:, :, 0, 0] = float("nan")
    _assert_fp64(_minmax_score(qn, pn, an), (qn, pn, an), equal_nan=True)


@pytest.mark.gpu
def test_scores_nondefault_stream_storage_and_graph_replay(
    summaries: Any, generator: torch.Generator
) -> None:
    for rows in (64, 384):
        ts = summaries(rows, 1562)
        scorer = dispatch.select_minmax_scores(*ts)
        assert scorer is not None
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            act = scorer(*ts)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        ob, qb = act.numel() * act.element_size(), 2 * 1024**2
        limit = (ob + qb - 1) // qb * qb if ob >= 10 * 1024**2 else ob + 512
        assert torch.cuda.max_memory_allocated() - allocated <= limit
        _assert_fp64(act, ts)

    for rows in (27, 384):
        gts = summaries(rows, 513)
        gs = dispatch.select_minmax_scores(*gts)
        assert gs is not None
        graph, gact = _capture_graph(lambda s=gs, ts=gts: s(*ts))
        for _ in range(3):
            gts[0].normal_(generator=generator)
            graph.replay()
            _assert_fp64(gact, gts)


@pytest.mark.gpu
def test_workspace_chunking_collapses_small_shapes_and_bounds_long_context_vram(
    summaries: Any, generator: torch.Generator
) -> None:
    sq, sp, sa = (t.contiguous() for t in summaries(385, 513, heads=3, kv_heads=1))
    with capture_triton_launches() as small_l:
        _summary_runner(sq, sp, sa, [0.25] * 3, contracts.MINMAX_ROUTING)()
    assert sum("minmax_scores" in name for name in small_l) == 1

    lq = torch.randn((1, 32, 256, 128), device="cuda", generator=generator)
    lp = torch.randn((1, 8, 8048, 128), device="cuda", generator=generator)
    la = torch.randn((1, 8, 8048, 128), device="cuda", generator=generator)
    run_long = _summary_runner(lq, lp, la, [0.125] * 32, contracts.MINMAX_ROUTING)
    run_long()
    torch.cuda.synchronize()
    base_b = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with capture_triton_launches() as long_l:
        prep = run_long()
    torch.cuda.synchronize()
    assert prep.query.routes is not None
    routes_b = prep.query.routes.numel() * prep.query.routes.element_size()
    assert sum("minmax_scores" in name for name in long_l) == 4
    assert torch.cuda.max_memory_allocated() - base_b <= routes_b + 72 * 1024 * 1024
