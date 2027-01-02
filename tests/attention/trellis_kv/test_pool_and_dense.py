"""Pool storage, validation, meta/FakeTensor, dense freeze, and dense/microblock decode tests."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from _accelerators import mock_cuda_target
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels._triton.runtime import device_multiprocessor_count
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    merge_attention_lse,
    trellis_attention,
    trellis_kv_storage_specs,
)
from piper_kernels.attention._trellis_kv.contracts import AttentionInputs
from piper_kernels.attention._trellis_kv.reference import (
    decode_trellis_kv_pool,
    trellis_kv_attention_reference,
)
from piper_kernels.ops import linear, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor

from . import _compile_specs as _cs
from ._helpers import (
    OPCHECK_UTILS,
    REQUIRE_TRELLIS_KV_GPU,
    SPARSE_BLOCK_TOKENS,
    assert_sparse_parity,
    cosine_sim,
    make_peaky_query,
    make_structured_kv,
)

_BF16, _FP16, _FP32, _I32 = torch.bfloat16, torch.float16, torch.float32, torch.int32
_SIGNED_HADAMARD_MASK_256 = (
    0xF62B39F3,
    0x802576E6,
    0x910D4CFD,
    0x4F877B5A,
    0x259AFA6F,
    0xA414A619,
    0xA645CCC0,
    0x60F53CF1,
)


def _i32(data: Any, dev: torch.device | str) -> torch.Tensor:
    return torch.tensor(data, dtype=_I32, device=dev)


def _rand_tail(
    batch: int,
    cap: int,
    kv_heads: int,
    head_dim: int,
    dev: torch.device,
    *,
    gen: torch.Generator | None = None,
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (batch, cap, kv_heads, head_dim)
    tk = torch.randn(shape, generator=gen, device=dev, dtype=_BF16) * scale
    tv = torch.randn(shape, generator=gen, device=dev, dtype=_BF16) * scale
    return tk, tv


def _signed_hadamard_signs(head_dim: int, dev: torch.device) -> torch.Tensor:
    offs = torch.arange(head_dim, device=dev, dtype=torch.int64)
    words = torch.tensor(_SIGNED_HADAMARD_MASK_256[: head_dim // 32], device=dev, dtype=torch.int64)
    return (2 * ((words[offs >> 5] >> (offs & 31)) & 1) - 1).to(_FP32)


def _signed_hadamard_forward(values: torch.Tensor) -> torch.Tensor:
    head_dim = values.shape[-1]
    out = values.to(_FP32) * _signed_hadamard_signs(head_dim, values.device)
    step = 1
    while step < head_dim:
        lo, hi = out.reshape(*out.shape[:-1], -1, 2, step).unbind(dim=-2)
        out = torch.stack((lo + hi, lo - hi), dim=-2).flatten(-3)
        step *= 2
    return out * (1.0 / math.sqrt(head_dim))


def _sqnr_db(approx: torch.Tensor, ref: torch.Tensor) -> float:
    a, r = approx.to(_FP32), ref.to(_FP32)
    err = ((a - r) * (a - r)).sum().item()
    return 100.0 if err == 0.0 else 10.0 * math.log10(max((r * r).sum().item(), 1e-30) / err)


def _fill_poison(pool: TrellisKVPagePool) -> None:
    for buf in pool.buffers():
        buf.fill_(float("nan") if buf.is_floating_point() else 0x5A)


def _fill_sentinels(pool: TrellisKVPagePool, k_sc: float = 9.5, v_sc: float = -4.5) -> None:
    pool.key_bitstreams.fill_(0xDEADBEEF)
    pool.value_bitstreams.fill_(0xCAFEBABE)
    pool.key_scale.fill_(k_sc)
    pool.value_scale.fill_(v_sc)


def _assert_pools_equal(
    actual: TrellisKVPagePool,
    expected: TrellisKVPagePool,
    *,
    dst: int | None = None,
    src: int | None = None,
) -> None:
    for a_buf, e_buf in zip(actual.buffers(), expected.buffers(), strict=True):
        assert torch.equal(
            a_buf if dst is None else a_buf[dst], e_buf if src is None else e_buf[src]
        )


def _make_strided_pool(
    num_pages: int,
    kv_heads: int,
    head_dim: int,
    *,
    page_tokens: int = 64,
    key_bpw: int = 4,
    value_bpw: int = 4,
    device: torch.device | str,
) -> tuple[TrellisKVPagePool, dict[str, torch.Tensor]]:
    specs = trellis_kv_storage_specs(
        num_pages, kv_heads, head_dim, page_tokens=page_tokens, key_bpw=key_bpw, value_bpw=value_bpw
    )
    slabs: dict[str, torch.Tensor] = {}
    views: dict[str, torch.Tensor] = {}
    for name, (shape, dtype) in specs.items():
        # Interleave 2 arenas along dim 1 so stride(0) = 2 * page_elements (16B aligned).
        slab = torch.empty((shape[0], 2, *shape[1:]), device=device, dtype=dtype)
        slab[:, 0].fill_(float("nan") if slab.is_floating_point() else 0x5A)
        slab[:, 1].fill_(7.25 if slab.is_floating_point() else 0xA5)
        slabs[name], views[name] = slab, slab[:, 0]
    return TrellisKVPagePool.from_tensors(**views, head_dim=head_dim), slabs


def _make_frozen_pool(
    num_pages: int,
    kv_heads: int,
    head_dim: int,
    *,
    device: torch.device,
    page_tokens: int = 64,
    bpw: int | tuple[int, int] = 4,
    page_ids: int | torch.Tensor | None = None,
    dtype: torch.dtype = _BF16,
    seed: int = 0,
    poison: bool = True,
) -> tuple[TrellisKVPagePool, torch.Tensor, torch.Tensor]:
    key_bpw, value_bpw = bpw if isinstance(bpw, tuple) else (bpw, bpw)
    pool = TrellisKVPagePool.empty(
        num_pages,
        kv_heads,
        head_dim,
        page_tokens=page_tokens,
        key_bpw=key_bpw,
        value_bpw=value_bpw,
        device=device,
    )
    if poison:
        _fill_poison(pool)
    if isinstance(page_ids, torch.Tensor):
        pids, count = page_ids, int(page_ids.numel())
    else:
        count = num_pages if page_ids is None else page_ids
        pids = torch.arange(count, dtype=_I32, device=device)
    raw_k, raw_v = make_structured_kv(
        count, kv_heads, page_tokens, head_dim, device=device, dtype=dtype, seed=seed
    )
    freeze_trellis_kv_pages_(raw_k, raw_v, pool, pids)
    return pool, raw_k, raw_v


def _active_trellis_backend(device: torch.device) -> Any:
    if AcceleratorTarget.from_device(device).is_amd_hip:
        from piper_kernels.attention._trellis_kv._amd.backend import BACKEND  # noqa: PLC0415

        return BACKEND
    from piper_kernels.attention._trellis_kv._nvidia.backend import BACKEND  # noqa: PLC0415

    return BACKEND


def _assert_parity(
    q: torch.Tensor,
    pool: TrellisKVPagePool,
    pt: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    min_cos: float = 0.9999,
    max_lse_err: float = 0.05,
    min_sqnr: float | None = None,
    min_head_cos: float | None = None,
    check_lse_finite: bool = False,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    out, lse = trellis_attention(q, pool, pt, num_pages, return_lse=True, **kwargs)
    ref, rlse = trellis_kv_attention_reference(q, pool, pt, num_pages, **kwargs)
    assert torch.isfinite(out).all()
    if check_lse_finite:
        assert torch.isfinite(lse).all()
    assert cosine_sim(out, ref) >= min_cos
    if min_head_cos is not None:
        assert (
            torch.nn.functional.cosine_similarity(out.float(), ref.float(), dim=-1).min().item()
            >= min_head_cos
        )
    if min_sqnr is not None:
        assert _sqnr_db(out, ref) >= min_sqnr
    assert (lse - rlse).abs().max().item() <= max_lse_err
    return out, lse


def _capture_and_replay_graph(
    call_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    mutate_fn: Callable[[], None],
    *,
    warmup: int = 2,
) -> None:
    for _ in range(warmup):
        call_fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g, lse_g = call_fn()
    mutate_fn()
    graph.replay()
    torch.cuda.synchronize()
    ref_g, ref_lse_g = call_fn()
    assert torch.equal(out_g, ref_g)
    assert torch.equal(lse_g, ref_lse_g)


def _assert_opcheck(op: Any, args: tuple[Any, ...]) -> None:
    assert set(torch.library.opcheck(op, args, test_utils=OPCHECK_UTILS).values()) == {"SUCCESS"}


# ---------------------------------------------------------------------------
# CPU / Meta / FakeTensor / Validation Contract Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("head_dim", "page_tokens", "key_bpw", "value_bpw"),
    [
        (128, 4, 2, 2),
        (128, 16, 3, 4),
        (128, 32, 4, 6),
        (128, 64, 5, 2),
        (128, 64, 6, 4),
        (256, 4, 6, 6),
        (256, 16, 5, 2),
        (256, 32, 2, 4),
        (256, 64, 3, 6),
        (256, 64, 4, 4),
    ],
)
def test_trellis_pool_storage_specs_and_construction(
    head_dim: int, page_tokens: int, key_bpw: int, value_bpw: int
) -> None:
    kw = {"page_tokens": page_tokens, "key_bpw": key_bpw, "value_bpw": value_bpw}
    specs = trellis_kv_storage_specs(3, 2, head_dim, **kw)
    assert specs == TrellisKVPagePool.storage_specs(3, 2, head_dim, **kw)
    assert tuple(specs.items()) == (
        ("key_bitstreams", ((3, 2, page_tokens, (key_bpw * head_dim) // 32), torch.uint32)),
        ("key_scale", ((3, 2, page_tokens), _FP32)),
        ("value_bitstreams", ((3, 2, page_tokens, (value_bpw * head_dim) // 32), torch.uint32)),
        ("value_scale", ((3, 2, page_tokens), _FP32)),
    )
    pool = TrellisKVPagePool.empty(3, 2, head_dim, device="cpu", **kw)
    assert (len(pool.buffers()), pool.num_pages, pool.kv_heads, pool.page_tokens) == (
        4,
        3,
        2,
        page_tokens,
    )
    assert (pool.head_dim, pool.key_bpw, pool.value_bpw, pool.device) == (
        head_dim,
        key_bpw,
        value_bpw,
        torch.device("cpu"),
    )


def test_trellis_pool_strided_and_validation_errors() -> None:
    pool, _ = _make_strided_pool(3, 2, 128, page_tokens=32, key_bpw=4, value_bpw=3, device="cpu")
    assert pool.key_bitstreams.stride(0) > pool.key_bitstreams[0].numel()
    assert (pool.page_tokens, pool.key_bpw, pool.value_bpw) == (32, 4, 3)

    # page_tokens=4 with kv_heads=1 remains naturally 16-byte aligned across all 4 buffers.
    pool4, _ = _make_strided_pool(3, 1, 128, page_tokens=4, key_bpw=4, value_bpw=3, device="cpu")
    assert (pool4.page_tokens, pool4.kv_heads) == (4, 1)

    for exc, match, args, kw in (
        (ValueError, "head_dim must be one of 128, 256", (2, 2, 64), {}),
        (ValueError, "page_tokens must be one of 4, 16, 32, 64", (2, 2, 128), {"page_tokens": 128}),
        (ValueError, "key_bpw", (2, 2, 128), {"key_bpw": 1}),
        (ValueError, "value_bpw", (2, 2, 128), {"value_bpw": 7}),
        (TypeError, "key_bpw", (2, 2, 128), {"key_bpw": True}),
        (ValueError, "num_pages", (-1, 2, 128), {}),
        (ValueError, "kv_heads", (1, 0, 128), {}),
    ):
        with pytest.raises(exc, match=match):
            trellis_kv_storage_specs(*args, **kw)

    base = TrellisKVPagePool.empty(2, 2, 128, device="cpu")
    raw_u32 = torch.zeros(base.key_bitstreams.numel() + 1, dtype=torch.uint32)
    for match, idx, bad in (
        (r"key_bitstreams must use torch\.uint32", 0, base.key_bitstreams.view(_I32)),
        ("must not overlap", 2, base.key_bitstreams),
        ("16-byte", 0, raw_u32[1:].view_as(base.key_bitstreams)),
    ):
        bufs = list(base.buffers())
        bufs[idx] = bad
        with pytest.raises(ValueError, match=match):
            TrellisKVPagePool.from_tensors(*bufs, head_dim=128)

    # Disambiguate colliding wpb=16 (D=128 4bpw vs D=256 2bpw) on freeze and decode.
    pool_d128 = TrellisKVPagePool.empty(2, 2, 128, device="meta")
    k_d256 = torch.empty(1, 64, 2, 256, device="meta", dtype=_BF16)
    p1 = torch.empty(1, device="meta", dtype=_I32)
    with pytest.raises(ValueError, match="head_dim"):
        freeze_trellis_kv_pages_(k_d256, k_d256, pool_d128, p1)
    q_d256 = torch.empty(1, 1, 4, 256, device="meta", dtype=_BF16)
    with pytest.raises(ValueError, match="head_dim"):
        trellis_attention(q_d256, pool_d128, None, p1)


def test_trellis_cpu_rejection_autograd_views_and_inference_mode() -> None:
    pool = TrellisKVPagePool.empty(2, 2, 128, device="cpu")
    for buf in pool.buffers():
        buf.fill_(7)
    versions_before = [buf._version for buf in pool.buffers()]
    snapshots = [buf.clone() for buf in pool.buffers()]

    k = torch.randn(1, 64, 2, 128, dtype=_BF16)
    v = torch.randn(1, 64, 2, 128, dtype=_BF16)
    pids, npages = _i32([0], "cpu"), _i32([1], "cpu")
    q = torch.randn(1, 2, 4, 128, dtype=_BF16)

    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        freeze_trellis_kv_pages_(k, v, pool, pids)
    assert [buf._version for buf in pool.buffers()] == versions_before
    for buf, snap in zip(pool.buffers(), snapshots, strict=True):
        assert torch.equal(buf, snap)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        trellis_attention(q, pool, None, npages)

    with pytest.raises(RuntimeError, match="inference-only"):
        freeze_trellis_kv_pages_(k.clone().requires_grad_(True), v, pool, pids)
    with pytest.raises(RuntimeError, match="inference-only"):
        trellis_attention(q.clone().requires_grad_(True), pool, None, npages)
    with forward_ad.dual_level(), pytest.raises(RuntimeError, match="inference-only"):
        trellis_attention(forward_ad.make_dual(q, torch.ones_like(q)), pool, None, npages)

    with pytest.raises(ValueError, match="negated or conjugated"):
        trellis_attention(torch._neg_view(q), pool, None, npages)
    with pytest.raises(ValueError, match="negated or conjugated"):
        freeze_trellis_kv_pages_(torch._neg_view(k), v, pool, pids)

    with torch.inference_mode():
        inf_pool = TrellisKVPagePool.empty(1, 2, 128, device="meta")
        k_m = torch.empty(1, 64, 2, 128, device="meta", dtype=_BF16)
        v_m, p_m = torch.empty_like(k_m), torch.empty(1, device="meta", dtype=_I32)
    with pytest.raises(RuntimeError, match="InferenceMode"):
        freeze_trellis_kv_pages_(k_m, v_m, inf_pool, p_m)

    pool_big = TrellisKVPagePool.empty(8, 2, 128, device="cpu")
    k_alias = pool_big.key_bitstreams.view(torch.uint8).reshape(-1)[: 2 * 64 * 128 * 2].view(_BF16)
    with pytest.raises(ValueError, match="must not overlap"):
        freeze_trellis_kv_pages_(k_alias.view(1, 64, 2, 128), v, pool_big, pids)


def test_trellis_sparse_and_sinks_validation() -> None:
    def _m(*shape: int, dtype: torch.dtype = _I32) -> torch.Tensor:
        return torch.empty(shape, device="meta", dtype=dtype)

    mpool = TrellisKVPagePool.empty(4, 2, 128, device="meta")
    mpool4 = TrellisKVPagePool.empty(4, 2, 128, page_tokens=4, device="meta")
    mq, mbi, mnb, mnp = _m(2, 1, 6, 128, dtype=_BF16), _m(2, 1, 8), _m(2, 1), _m(2)
    assert trellis_attention(mq, mpool, None, mnp, block_indices=mbi).shape == mq.shape

    def _bad(
        match: str,
        *,
        exc: type[Exception] = ValueError,
        pool: TrellisKVPagePool = mpool,
        np_arg: Any = None,
        **kw: Any,
    ) -> None:
        with pytest.raises(exc, match=match):
            trellis_attention(mq, pool, None, np_arg, **kw)

    _bad("num_pages is required")
    _bad("num_blocks requires block_indices", np_arg=mnp, num_blocks=mnb)
    _bad("block_indices must have 3 dims", block_indices=_m(2, 8), num_blocks=mnb)
    _bad("num_blocks must have 2 dims", block_indices=mbi, num_blocks=_m(2))
    _bad("3-D block_indices must have shape", block_indices=_m(2, 3, 8), num_blocks=_m(2, 3))
    _bad("4-D block_indices must have shape", block_indices=_m(2, 1, 3, 8), num_blocks=mnb)
    _bad("contiguous", block_indices=_m(2, 1, 16)[:, :, ::2], num_blocks=mnb)
    _bad("block_tokens must be an integer", exc=TypeError, block_indices=mbi, block_tokens=True)
    _bad("block_tokens must be >= 1", block_indices=mbi, block_tokens=0)
    _bad("block_tokens must be <= 32", block_indices=mbi, block_tokens=64)
    _bad("block_tokens must be one of", block_indices=mbi, block_tokens=3)
    _bad(r"block_tokens .* must divide page_tokens", pool=mpool4, block_indices=mbi, block_tokens=8)
    _bad("sinks must have shape", np_arg=mnp, sinks=_m(4, dtype=_FP32))
    _bad("sinks must use", np_arg=mnp, sinks=_m(6))


def test_trellis_meta_and_fake_tensor_tracing() -> None:
    def _e(shape: tuple[Any, ...], dev: str, dtype: torch.dtype = _I32) -> torch.Tensor:
        return torch.empty(shape, device=dev, dtype=dtype)

    def _check(
        q: torch.Tensor, pool: TrellisKVPagePool, pt: Any = None, np_t: Any = None, **kw: Any
    ) -> None:
        out, lse = trellis_attention(q, pool, pt, np_t, return_lse=True, **kw)
        assert (out.shape, out.dtype, lse.shape, lse.dtype) == (
            q.shape,
            q.dtype,
            q.shape[:3],
            _FP32,
        )

    pool_m = TrellisKVPagePool.empty(
        4, 2, 256, page_tokens=32, key_bpw=5, value_bpw=3, device="meta"
    )
    k_m = _e((2, 32, 2, 256), "meta", _BF16)
    freeze_trellis_kv_pages_(k_m, torch.empty_like(k_m), pool_m, _e((2,), "meta"))

    q_m = _e((2, 7, 8, 256), "meta", _BF16)
    pt_m, np_m = _e((2, 4), "meta"), _e((2,), "meta")
    tk_m = _e((2, 32, 2, 256), "meta", _BF16)
    tl_m, sinks_m = _e((2,), "meta"), _e((8,), "meta", _FP32)
    _check(
        q_m,
        pool_m,
        pt_m,
        np_m,
        tail_key=tk_m,
        tail_value=torch.empty_like(tk_m),
        tail_len=tl_m,
        sinks=sinks_m,
        window_left=64,
    )
    _check(
        q_m,
        pool_m,
        pt_m,
        block_indices=_e((2, 1, 2, 16), "meta"),
        num_blocks=_e((2, 1), "meta"),
        block_tokens=4,
        sinks=sinks_m,
    )
    _check(q_m, pool_m, pt_m, block_indices=_e((2, 7, 16), "meta"), block_tokens=1)

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_b = shape_env.create_unbacked_symint()
        sym_sq = shape_env.create_unbacked_symint()
        torch._check(sym_b >= 1)
        torch._check(sym_sq >= 1)
        pool_f = TrellisKVPagePool.empty(4, 2, 128, device="cuda")
        k_f = _e((2, 64, 2, 128), "cuda", _FP16)
        freeze_trellis_kv_pages_(k_f, torch.empty_like(k_f), pool_f, _e((2,), "cuda"))
        q_f = _e((sym_b, sym_sq, 8, 128), "cuda", _FP16)
        bi_f, nb_f = _e((sym_b, 1, 16), "cuda"), _e((sym_b, 1), "cuda")
        _check(q_f, pool_f, None, _e((sym_b,), "cuda"))
        _check(q_f, pool_f, block_indices=bi_f, num_blocks=nb_f, block_tokens=4)
        _check(q_f, pool_f, block_indices=_e((sym_b, sym_sq, 16), "cuda"), block_tokens=1)

        pool4_f = TrellisKVPagePool.empty(8, 2, 128, page_tokens=4, device="cuda")
        k4_f = _e((1, 4, 2, 128), "cuda", _BF16)
        freeze_trellis_kv_pages_(k4_f, torch.empty_like(k4_f), pool4_f, _e((1,), "cuda"))
        _check(q_f, pool4_f, block_indices=bi_f, num_blocks=nb_f, block_tokens=4)


# ---------------------------------------------------------------------------
# GPU Hardware Tests (Supported NVIDIA CUDA and AMD ROCm GPUs)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "key_bpw", "value_bpw", "dtype"),
    [
        (128, 2, 2, _BF16),
        (128, 3, 2, _BF16),
        (128, 4, 3, _BF16),
        (128, 4, 4, _BF16),
        (128, 5, 5, _BF16),
        (128, 6, 6, _BF16),
        (128, 4, 4, _FP16),
        (256, 2, 2, _BF16),
        (256, 4, 3, _FP16),
        (256, 6, 6, _BF16),
    ],
)
def test_trellis_freeze_and_decode_accuracy_all_rates(
    head_dim: int, key_bpw: int, value_bpw: int, dtype: torch.dtype
) -> None:
    dev = torch.device("cuda")
    page_ids = _i32([14, 2, 9, 0, 11, 5, 7, 1, 15, 3], dev)
    pool, raw_k, raw_v = _make_frozen_pool(
        16,
        2,
        head_dim,
        device=dev,
        bpw=(key_bpw, value_bpw),
        page_ids=page_ids,
        dtype=dtype,
        seed=11,
    )
    k_dec, v_dec = decode_trellis_kv_pool(pool)
    min_sqnr = {2: 11.0, 3: 16.5, 4: 22.0, 5: 27.5, 6: 33.0}
    k_sqnr = _sqnr_db(k_dec[page_ids.long()].transpose(1, 2), raw_k)
    v_sqnr = _sqnr_db(v_dec[page_ids.long()].transpose(1, 2), raw_v)
    assert k_sqnr >= min_sqnr[key_bpw], f"K SQNR {k_sqnr:.2f} < {min_sqnr[key_bpw]}"
    assert v_sqnr >= min_sqnr[value_bpw], f"V SQNR {v_sqnr:.2f} < {min_sqnr[value_bpw]}"

    pt, num_active = page_ids.unsqueeze(0), _i32([10], dev)
    for seq_q in (1, 8, 64):
        q = make_peaky_query(raw_k, 1, 8, seq_q, seed=20 + seq_q)
        _assert_parity(q, pool, pt, num_active, min_sqnr=42.0, check_lse_finite=True)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("page_tokens", [4, 16, 32, 64])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_page_sizes_and_sub_64_token_batches(page_tokens: int, head_dim: int) -> None:
    """Verify page_tokens={4, 16, 32, 64}, sub-group freeze batches, and partial tiles."""
    dev = torch.device("cuda")
    pool1, rk1, _ = _make_frozen_pool(
        3, 1, head_dim, device=dev, page_tokens=page_tokens, page_ids=_i32([2], dev), seed=101
    )
    assert torch.isnan(pool1.key_scale[:2]).all()
    assert torch.isnan(pool1.value_scale[:2]).all()
    q1 = make_peaky_query(rk1, 1, 3, 1, seed=102)
    _assert_parity(q1, pool1, _i32([[2]], dev), _i32([1], dev), min_cos=0.9998)

    pids = _i32([10, 4, 8, 1, 6, 3, 9], dev)
    pool, rk, _ = _make_frozen_pool(
        12, 2, head_dim, device=dev, page_tokens=page_tokens, page_ids=pids, seed=103
    )
    pt = _i32([[10, 4, 8, 1, 6], [3, 9, 10, -1, -1]], dev)
    npages = _i32([5, 3], dev)
    for seq_q in (1, 8):
        _assert_parity(make_peaky_query(rk, 2, 6, seq_q, seed=104 + seq_q), pool, pt, npages)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    (
        "head_dim",
        "kv_heads",
        "q_heads",
        "page_tokens",
        "use_page_table",
        "per_head_blocks",
        "seq_q",
    ),
    [
        (256, 2, 24, 64, True, False, 1),  # Qwen 3.8/4 QSA (G=12, D=256)
        (256, 2, 24, 64, False, True, 8),
        (256, 2, 24, 64, True, True, 64),
        (256, 2, 24, 4, False, False, 1),  # 4-token micro-page (D=256)
        (256, 2, 24, 4, True, True, 8),
        (128, 8, 24, 32, True, False, 1),  # Inkling 2 Mini (G=3, D=128)
        (128, 8, 24, 32, False, True, 64),
        (128, 2, 8, 16, True, True, 8),  # Small pages (16 tok = 4 blocks/page)
        (128, 2, 8, 16, False, False, 64),
        (128, 2, 8, 4, False, False, 1),  # 4-token micro-page (D=128)
        (128, 2, 8, 4, True, False, 8),
        (128, 2, 8, 4, False, True, 64),
    ],
)
def test_trellis_4tok_sparse_microblock_decode(
    head_dim: int,
    kv_heads: int,
    q_heads: int,
    page_tokens: int,
    use_page_table: bool,
    per_head_blocks: bool,
    seq_q: int,
) -> None:
    """Verify physical & logical 4-token sparse decode (3-D & 4-D block_indices) + tail + sinks."""
    dev = torch.device("cuda")
    phys_perm = _i32([18, 2, 15, 7, 0, 11, 4, 19, 9, 13, 6, 1, 16, 10], dev)
    pool, rk, _ = _make_frozen_pool(
        20, kv_heads, head_dim, device=dev, page_tokens=page_tokens, page_ids=phys_perm, seed=201
    )
    blks_per_page = page_tokens // SPARSE_BLOCK_TOKENS
    gen = torch.Generator(device=dev).manual_seed(202)
    bi_shape = (2, 1, kv_heads, 37) if per_head_blocks else (2, 1, 37)
    if use_page_table:
        pt = torch.stack([phys_perm[:10], phys_perm[4:14]], dim=0)
        bi = torch.randint(0, 10 * blks_per_page, bi_shape, generator=gen, device=dev, dtype=_I32)
    else:
        pt = None
        sub = torch.arange(blks_per_page, dtype=_I32, device=dev)
        valid_blks = (phys_perm[:10, None] * blks_per_page + sub).reshape(-1)
        bi = valid_blks[torch.randint(0, valid_blks.numel(), bi_shape, generator=gen, device=dev)]

    np_sp = torch.full((2,), 10 if use_page_table else 20, dtype=_I32, device=dev)
    fb = int(np_sp[0].item()) * blks_per_page
    bi[..., 0], bi[..., 1], bi[..., 2], bi[..., -1] = -1, fb + 1, fb + 4, 999999
    tk, tv = _rand_tail(2, 48, kv_heads, head_dim, dev, gen=gen)
    sinks = torch.randn((q_heads,), generator=gen, device=dev, dtype=_FP32) * 0.5
    q = make_peaky_query(rk, 2, q_heads, seq_q, seed=203)
    _assert_parity(
        q,
        pool,
        pt,
        np_sp,
        block_indices=bi,
        num_blocks=_i32([[37], [13]], dev),
        block_tokens=SPARSE_BLOCK_TOKENS,
        tail_key=tk,
        tail_value=tv,
        tail_len=_i32([29, 0], dev),
        sinks=sinks,
        is_causal=True,
        min_cos=0.9998,
        max_lse_err=0.06,
        check_lse_finite=True,
    )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("sink_dtype", "head_dim"),
    [(_FP32, 128), (_BF16, 128), (_FP16, 128), (_FP32, 256), (_BF16, 256)],
)
def test_trellis_learned_attention_sinks_and_empty_visible(
    sink_dtype: torch.dtype, head_dim: int
) -> None:
    """Verify Inkling-style learned attention sinks across frozen, tail, empty, and -inf cases."""
    dev = torch.device("cuda")
    pool, rk, _ = _make_frozen_pool(6, 4, head_dim, device=dev, page_ids=4, seed=301)
    q = make_peaky_query(rk, 2, 12, 4, seed=302)
    pt, npages = _i32([[0, 1, 2, 3], [0, 1, -1, -1]], dev), _i32([4, 0], dev)
    gen = torch.Generator(device=dev).manual_seed(303)
    sinks = (torch.randn((12,), generator=gen, device=dev, dtype=_FP32) * 3.0).to(sink_dtype)
    sinks[0], sinks[-1] = 20.0, -float("inf")

    out, lse = trellis_attention(q, pool, pt, npages, sinks=sinks, return_lse=True)
    ref_out, ref_lse = trellis_kv_attention_reference(q, pool, pt, npages, sinks=sinks)
    assert cosine_sim(out[0], ref_out[0]) >= 0.9998
    assert (lse[0] - ref_lse[0]).abs().max().item() <= 0.06

    exp_sink = sinks[:-1].to(_FP32)[None, :].expand(4, 11)
    empty_pool = TrellisKVPagePool.empty(0, 4, head_dim, device=dev)
    out_e, lse_e = trellis_attention(
        q[:1], empty_pool, None, _i32([0], dev), sinks=sinks, return_lse=True
    )
    for o_row, l_row in ((out[1], lse[1]), (out_e[0], lse_e[0])):
        assert (o_row == 0.0).all()
        assert torch.allclose(l_row[:, :-1], exp_sink, atol=1e-4)
        assert torch.isneginf(l_row[:, -1]).all()


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "seq_q", "is_causal"),
    [
        (128, 1, True),
        (128, 2, False),
        (128, 8, True),
        (128, 63, False),
        (128, 64, True),
        (128, 128, False),
        (256, 1, False),
        (256, 8, True),
        (256, 63, True),
        (256, 128, True),
    ],
)
def test_trellis_live_tail_and_lse_merge_equivalence(
    head_dim: int, seq_q: int, is_causal: bool
) -> None:
    dev = torch.device("cuda")
    pids = _i32([15, 12, 9, 6, 3, 0, 14, 11, 8, 5, 2, 1], dev)
    pool, raw_k, _ = _make_frozen_pool(16, 2, head_dim, device=dev, page_ids=pids, seed=31)
    pt = _i32([[15, 12, 9, 6, 3, 0], [14, 11, 8, -1, -1, -1]], dev)
    npages = _i32([6, 3], dev)

    def _nc(t: torch.Tensor) -> torch.Tensor:
        return t.transpose(1, 2).contiguous().transpose(1, 2)

    q = _nc(make_peaky_query(raw_k, 2, 8, seq_q, seed=32))
    gen = torch.Generator(device=dev).manual_seed(33)
    tk_b, tv_b = _rand_tail(2, 160, 2, head_dim, dev, gen=gen)
    tk, tv, tail_len = _nc(tk_b), _nc(tv_b), _i32([137, 37], dev)
    tail_kw = {"tail_key": tk, "tail_value": tv, "tail_len": tail_len, "is_causal": is_causal}
    out, lse = _assert_parity(q, pool, pt, npages, max_lse_err=0.08, **tail_kw)

    out_f, lse_f = trellis_attention(q, pool, pt, npages, return_lse=True)
    empty_pt, zero_np = torch.empty((2, 0), dtype=_I32, device=dev), torch.zeros_like(npages)
    out_t, lse_t = trellis_attention(q, pool, empty_pt, zero_np, return_lse=True, **tail_kw)
    merged_out, merged_lse = merge_attention_lse([out_f, out_t], [lse_f, lse_t])
    assert cosine_sim(out, merged_out) >= 0.99995
    assert (lse - merged_lse).abs().max().item() <= 1e-3


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize(
    ("head_dim", "seq_q", "window_left", "window_right", "is_causal", "tail_n"),
    [
        (128, 1, 256, None, True, 0),
        (128, 8, 300, None, True, 137),
        (128, 64, 420, None, True, 95),
        (128, 8, 200, 90, False, 111),
        (128, 16, None, 120, False, 0),
        (128, 8, 2**62, None, True, 50),
        (128, 64, 0, None, True, 0),
        (256, 8, 300, None, True, 137),
        (256, 64, 0, None, True, 0),
    ],
)
def test_trellis_sliding_windows(
    head_dim: int,
    seq_q: int,
    window_left: int | None,
    window_right: int | None,
    is_causal: bool,
    tail_n: int,
) -> None:
    dev = torch.device("cuda")
    pool, raw_k, _ = _make_frozen_pool(16, 2, head_dim, device=dev, page_ids=12, seed=41)
    pt = _i32([[0, 1, 2, 3, 4, 5, 6, 7], [11, 10, 9, 8, 7, 6, 0, 0]], dev)
    tail_kw: dict[str, Any] = {}
    if tail_n > 0:
        tk, tv = _rand_tail(
            2, 160, 2, head_dim, dev, gen=torch.Generator(device=dev).manual_seed(43)
        )
        tail_kw = {
            "tail_key": tk,
            "tail_value": tv,
            "tail_len": _i32([tail_n, max(0, tail_n - 45)], dev),
        }
    q = make_peaky_query(raw_k, 2, 8, seq_q, seed=42)
    _assert_parity(
        q,
        pool,
        pt,
        _i32([8, 6], dev),
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        min_cos=0.999,
        max_lse_err=0.08,
        **tail_kw,
    )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_invalid_pages_empty_rows_and_strided_arena() -> None:
    dev = torch.device("cuda")
    pool, slabs = _make_strided_pool(6, 2, 128, page_tokens=32, key_bpw=4, value_bpw=3, device=dev)
    sibling_before = {name: slab[:, 1].clone() for name, slab in slabs.items()}

    raw_k, raw_v = make_structured_kv(4, 2, 32, 128, device=dev, dtype=_BF16, seed=51)
    freeze_trellis_kv_pages_(raw_k, raw_v, pool, _i32([-1, 4, 99, 0], dev))
    for name, slab in slabs.items():
        assert torch.equal(slab[:, 1], sibling_before[name])
        for untouched in (1, 2, 3, 5):
            buf = getattr(pool, name)[untouched]
            assert torch.isnan(buf).all() if slab.is_floating_point() else (buf == 0x5A).all()

    q = make_peaky_query(raw_k, 3, 8, 8, seed=52)
    pt = _i32([[4, -1, 0, 99], [-1, 55, -2, 10], [0, 4, -1, -1]], dev)
    npages = _i32([4, 4, 0], dev)
    out, lse = trellis_attention(q, pool, pt, npages, return_lse=True)
    ref_out, ref_lse = trellis_kv_attention_reference(q, pool, pt, npages)
    assert cosine_sim(out[0], ref_out[0]) >= 0.9999
    assert (lse[0] - ref_lse[0]).abs().max().item() <= 0.05
    assert (out[1:] == 0.0).all()
    assert torch.isneginf(lse[1:]).all()

    empty_pool = TrellisKVPagePool.empty(0, 2, 128, page_tokens=32, device=dev)
    out_e, lse_e = trellis_attention(q[:1], empty_pool, None, _i32([0], dev), return_lse=True)
    assert (out_e == 0.0).all()
    assert torch.isneginf(lse_e).all()

    z0 = torch.empty((0,), dtype=_I32, device=dev)
    out_b0, lse_b0 = trellis_attention(q[:0], pool, None, z0, return_lse=True)
    assert (out_b0.shape, lse_b0.shape) == ((0, 8, 8, 128), (0, 8, 8))


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_compile_and_inference_mode() -> None:
    dev = torch.device("cuda")
    pids = _i32([0, 2, 5, 7], dev)
    pt, npages = pids.unsqueeze(0), _i32([4], dev)

    with torch.inference_mode():
        pool, raw_k, _ = _make_frozen_pool(
            8, 2, 128, device=dev, page_ids=pids, seed=61, poison=False
        )
        tk, tv = _rand_tail(1, 32, 2, 128, dev)
        sinks = torch.randn((8,), device=dev, dtype=_FP32)
        q_e = make_peaky_query(raw_k, 1, 8, 4, seed=62)
        eager_out, eager_lse = trellis_attention(
            q_e,
            pool,
            pt,
            npages,
            tail_key=tk,
            tail_value=tv,
            tail_len=_i32([19], dev),
            sinks=sinks,
            return_lse=True,
        )
    assert torch.isfinite(eager_out).all()
    assert torch.isfinite(eager_lse).all()

    pool_c = TrellisKVPagePool.empty(8, 2, 128, device=dev)
    raw_k2, raw_v2 = make_structured_kv(4, 2, 64, 128, device=dev, dtype=_BF16, seed=63)
    tk_c, tv_c = _rand_tail(1, 32, 2, 128, dev)
    bi_c = torch.arange(0, 32, 2, dtype=_I32, device=dev).view(1, 1, -1)
    nb_c = _i32([[16]], dev)
    tl_c = _i32([17], dev)
    sinks_c = torch.randn((8,), device=dev, dtype=_FP32)

    counter = CompileCounterWithBackend("eager")

    @torch.compile(fullgraph=True, dynamic=True, backend=counter)
    def _compiled_step(
        k_i: torch.Tensor,
        v_i: torch.Tensor,
        p_i: torch.Tensor,
        q_i: torch.Tensor,
        pt_i: torch.Tensor,
        np_i: torch.Tensor,
        sparse: tuple[torch.Tensor, torch.Tensor],
        tail: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        sinks_i: torch.Tensor,
    ):
        bi_i, nb_i = sparse
        tk_i, tv_i, tl_i = tail
        freeze_trellis_kv_pages_(k_i, v_i, pool_c, p_i)
        return trellis_attention(
            q_i,
            pool_c,
            pt_i,
            np_i,
            block_indices=bi_i,
            num_blocks=nb_i,
            block_tokens=4,
            tail_key=tk_i,
            tail_value=tv_i,
            tail_len=tl_i,
            sinks=sinks_i,
            return_lse=True,
        )

    q_c1 = make_peaky_query(raw_k2, 1, 8, 5, seed=64)
    q_c2 = make_peaky_query(raw_k2, 1, 8, 9, seed=65)
    step_tail = (pt, npages, (bi_c, nb_c), (tk_c, tv_c, tl_c), sinks_c)
    out_c1, lse_c1 = _compiled_step(raw_k2, raw_v2, pids, q_c1, *step_tail)
    out_c2, lse_c2 = _compiled_step(raw_k2, raw_v2, pids, q_c2, *step_tail)
    assert counter.frame_count == 1
    ref_c2, ref_lse_c2 = trellis_attention(
        q_c2,
        pool_c,
        pt,
        npages,
        block_indices=bi_c,
        num_blocks=nb_c,
        block_tokens=4,
        tail_key=tk_c,
        tail_value=tv_c,
        tail_len=tl_c,
        sinks=sinks_c,
        return_lse=True,
    )
    assert torch.equal(out_c2, ref_c2)
    assert torch.equal(lse_c2, ref_lse_c2)
    assert torch.isfinite(out_c1).all()
    assert torch.isfinite(lse_c1).all()


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_cuda_graph_and_opcheck() -> None:
    dev = torch.device("cuda")
    pids = _i32([0, 2, 5, 7], dev)
    pool, raw_k, raw_v = _make_frozen_pool(
        8, 2, 128, device=dev, page_ids=pids, seed=63, poison=False
    )

    q_g, pt = make_peaky_query(raw_k, 1, 8, 4, seed=64), pids.unsqueeze(0)
    np_g, tl_g = _i32([2], dev), _i32([10], dev)
    bi_g = torch.arange(0, 32, dtype=_I32, device=dev).view(1, 1, -1)
    nb_g = _i32([[12]], dev)
    tk, tv = _rand_tail(1, 32, 2, 128, dev)
    sinks = torch.randn((8,), device=dev, dtype=_FP32)

    def _mutate_dense() -> None:
        q_g.copy_(make_peaky_query(raw_k, 1, 8, 4, seed=66))
        np_g.fill_(4)
        tl_g.fill_(25)

    dense_kw = {"tail_key": tk, "tail_value": tv, "tail_len": tl_g, "sinks": sinks}
    _capture_and_replay_graph(
        lambda: trellis_attention(q_g, pool, pt, np_g, return_lse=True, **dense_kw), _mutate_dense
    )
    sp_kw = {"block_indices": bi_g, "num_blocks": nb_g, "block_tokens": 4, "sinks": sinks}
    _capture_and_replay_graph(
        lambda: trellis_attention(q_g, pool, pt, return_lse=True, **sp_kw), lambda: nb_g.fill_(28)
    )

    _assert_opcheck(
        torch.ops.piper_kernels.trellis_kv_freeze_pages_.default,
        (raw_k, raw_v, *pool.buffers(), pids),
    )
    tail_tail = (tk, tv, tl_g, sinks, None, True, -1, -1)
    for bi_a, nb_a, bt in ((None, None, 1), (bi_g, nb_g, 4), (bi_g, None, 1)):
        args = (q_g, *pool.buffers(), pt, np_g, bi_a, nb_a, bt, *tail_tail)
        _assert_opcheck(torch.ops.piper_kernels.trellis_attention.default, args)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_strided_inputs_all_zero_kv_and_sinks_guards() -> None:
    dev = torch.device("cuda")
    pool = TrellisKVPagePool.empty(4, 2, 128, device=dev)

    kz = torch.zeros((2, 64, 2, 128), device=dev, dtype=_BF16)
    freeze_trellis_kv_pages_(kz, torch.zeros_like(kz), pool, _i32([0, 1], dev))
    q = torch.randn((1, 4, 8, 128), device=dev, dtype=_BF16)
    pt, np_t = _i32([[0, 99, 1, 99]], dev)[:, ::2], _i32([2], dev)
    sinks = torch.randn((16,), device=dev, dtype=_FP32)[::2]
    out, lse = trellis_attention(q, pool, pt, np_t, sinks=sinks, return_lse=True)
    ref, rlse = trellis_kv_attention_reference(q, pool, pt, np_t, sinks=sinks)
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    assert torch.allclose(out.float(), ref.float(), atol=1e-4)
    assert torch.allclose(lse, rlse, atol=1e-4)

    with pytest.raises(RuntimeError, match="inference-only"):
        trellis_attention(q, pool, pt, np_t, sinks=sinks.clone().requires_grad_(True))
    with pytest.raises(ValueError, match="negated or conjugated"):
        trellis_attention(q, pool, pt, np_t, sinks=torch._neg_view(sinks))

    # Strided outer-dim freeze inputs and interleaved q_and_gate[..., 0, :] query view.
    ks = torch.randn((2, 2, 64, 128), device=dev, dtype=_BF16).transpose(1, 2)
    vs = torch.randn((2, 2, 64, 128), device=dev, dtype=_BF16).transpose(1, 2)
    freeze_trellis_kv_pages_(ks, vs, pool, _i32([2, 3], dev))
    q_int = torch.randn((1, 4, 8, 2, 128), device=dev, dtype=_BF16)[..., 0, :]
    _assert_parity(q_int, pool, _i32([[2, 3]], dev), np_t)

    # Sparse decode with empty page_table [B, 0] and positive num_blocks (sinks-only & tail-only).
    empty_pt = torch.empty((1, 0), dtype=_I32, device=dev)
    sp_kw = {
        "block_indices": _i32([[[0, 1, 2, 3]]], dev),
        "num_blocks": _i32([[4]], dev),
        "block_tokens": 4,
        "sinks": sinks,
    }
    out_ep, lse_ep = trellis_attention(q, pool, empty_pt, return_lse=True, **sp_kw)
    ref_ep, rlse_ep = trellis_kv_attention_reference(q, pool, empty_pt, **sp_kw)
    assert (out_ep == 0.0).all()
    assert torch.allclose(lse_ep, rlse_ep, atol=1e-4)
    assert torch.equal(out_ep, ref_ep)

    tk, tv = _rand_tail(1, 16, 2, 128, dev)
    tail_kw = {"tail_key": tk, "tail_value": tv, "tail_len": _i32([11], dev), **sp_kw}
    _assert_parity(q, pool, empty_pt, _i32([0], dev), max_lse_err=1e-3, **tail_kw)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_high_dynamic_range_fp16_and_bf16_freeze_decode() -> None:
    """High-dynamic-range FP16/BF16 inputs whose RHT exceeds FP16 range must stay finite."""
    dev = torch.device("cuda")
    pool_hi = TrellisKVPagePool.empty(2, 1, 256, page_tokens=16, device=dev)
    signs_256 = _signed_hadamard_signs(256, dev)

    def _const(scale: float, dtype: torch.dtype) -> torch.Tensor:
        return (scale * signs_256).view(1, 1, 1, 256).expand(1, 16, 1, 256).to(dtype).contiguous()

    k_fp16 = _const(8192.0, _FP16)
    freeze_trellis_kv_pages_(k_fp16, k_fp16.clone(), pool_hi, _i32([0], dev))
    freeze_trellis_kv_pages_(_const(1e10, _BF16), _const(1e-10, _BF16), pool_hi, _i32([1], dev))
    for p_idx in (0, 1):
        for sc in (pool_hi.key_scale[p_idx], pool_hi.value_scale[p_idx]):
            assert torch.isfinite(sc).all()
            assert (sc > 0.0).all()

    q_hi = (1e-4 * signs_256).view(1, 1, 1, 256).to(_FP16).contiguous()
    _assert_parity(
        q_hi, pool_hi, _i32([[0]], dev), _i32([1], dev), min_cos=0.999, check_lse_finite=True
    )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_multi_gpu_non_current_device_preserves_device_state() -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("Multi-GPU non-current device check requires >= 2 GPUs")
    torch.cuda.set_device(0)
    dev1 = torch.device("cuda:1")
    pids = _i32([0, 2, 5, 7], dev1)
    pool, k, v = _make_frozen_pool(8, 2, 128, device=dev1, page_ids=pids, seed=71, poison=False)
    assert torch.cuda.current_device() == 0

    tk, tv = _rand_tail(1, 32, 2, 128, dev1)
    q = make_peaky_query(k, 1, 8, 4, seed=72)
    sinks = torch.randn((8,), device=dev1, dtype=_FP32)
    _assert_parity(
        q,
        pool,
        pids.unsqueeze(0),
        _i32([4], dev1),
        tail_key=tk,
        tail_value=tv,
        tail_len=_i32([17], dev1),
        sinks=sinks,
    )
    assert torch.cuda.current_device() == 0
    with pytest.raises(ValueError, match="must have shape"):
        freeze_trellis_kv_pages_(k[:, :1], v, pool, pids)
    assert torch.cuda.current_device() == 0


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_invalid_ids_ignore_poisoned_page_zero() -> None:
    """Invalid page/block IDs must not propagate NaNs from uninitialized page 0."""
    dev = torch.device("cuda")
    pool, k, _ = _make_frozen_pool(
        2, 2, 128, device=dev, page_tokens=16, page_ids=_i32([1], dev), seed=81
    )
    q = make_peaky_query(k, 1, 8, 2, seed=82)
    tk, tv = _rand_tail(1, 16, 2, 128, dev)
    tail_kw = {"tail_key": tk, "tail_value": tv, "tail_len": _i32([7], dev)}

    for pt, np_t, bi, nb, with_tail, tol in (
        (_i32([[-1, 1, 99]], dev), _i32([3], dev), None, None, True, 0.05),
        (_i32([[-1]], dev), _i32([1], dev), None, None, True, 1e-3),
        (None, None, _i32([[[-1, 4, 5, 99]]], dev), _i32([[4]], dev), False, 0.05),
        (
            _i32([[-1, 1]], dev),
            _i32([2], dev),
            _i32([[[0, 4, 5, -1, 99]]], dev),
            _i32([[5]], dev),
            True,
            0.05,
        ),
    ):
        kw = {
            **(tail_kw if with_tail else {}),
            "block_indices": bi,
            "num_blocks": nb,
            "block_tokens": 4,
        }
        _assert_parity(q, pool, pt, np_t, max_lse_err=tol, check_lse_finite=True, **kw)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_m0_compact_high_split_k_two_stage_reduce_and_compile(head_dim: int) -> None:
    """Verify MODE 0 compact M_out, 2-stage Split-KV reduce, tail+sinks, and dynamic compile."""
    dev = torch.device("cuda")
    torch.manual_seed(9400 + head_dim)
    phys_pages, logical_pages = 16, 256
    pool, k_raw, _ = _make_frozen_pool(
        phys_pages, 2, head_dim, device=dev, seed=9401 + head_dim, poison=False
    )
    pt = (torch.arange(logical_pages, dtype=_I32, device=dev) % phys_pages).unsqueeze(0)
    np_t = _i32([logical_pages], dev)
    tk, tv = _rand_tail(1, 64, 2, head_dim, dev, scale=0.5)
    tlen = _i32([48], dev)
    base_tail = {"tail_key": tk, "tail_value": tv, "tail_len": tlen, "is_causal": True}

    with torch.inference_mode():
        # 1. Dense MODE 0 compact M_out (<=8, 12, 16 rows; 2-stage reduce + FROZEN_FLAT).
        for gqa, seq_q, with_ts in ((8, 1, False), (8, 1, True), (12, 1, True), (8, 2, False)):
            q_heads = 2 * gqa
            q = make_peaky_query(k_raw, 1, q_heads, seq_q, seed=9410 + gqa * 10 + seq_q)
            sinks = torch.linspace(-1.0, 1.0, q_heads, dtype=_FP32, device=dev)
            kw: dict[str, Any] = {**base_tail, "sinks": sinks} if with_ts else {"is_causal": True}
            out, lse = trellis_attention(q, pool, pt, np_t, return_lse=True, **kw)
            ref, rlse = trellis_kv_attention_reference(q, pool, pt, np_t, **kw)
            assert_sparse_parity(out, lse, ref, rlse)

        # 2. Per-query sparse MTP decode (Q=4, GQA=8, tail=48): compact M_out + tail BM=16.
        q_mtp = make_peaky_query(k_raw, 1, 16, 4, seed=9450 + head_dim)
        bi_mtp = torch.randint(0, logical_pages * 16, (1, 4, 2, 512), dtype=_I32, device=dev)
        nb_mtp = torch.full((1, 4), 512, dtype=_I32, device=dev)
        mtp_kw = {
            "block_indices": bi_mtp,
            "num_blocks": nb_mtp,
            "block_tokens": SPARSE_BLOCK_TOKENS,
            **base_tail,
        }
        out_m, lse_m = trellis_attention(q_mtp, pool, pt, np_t, return_lse=True, **mtp_kw)
        ref_m, rlse_m = trellis_kv_attention_reference(q_mtp, pool, pt, np_t, **mtp_kw)
        assert_sparse_parity(out_m, lse_m, ref_m, rlse_m)

        # 3. torch.compile(fullgraph=True, dynamic=True) over 2-stage reduce + tail + sinks.
        sinks_c = torch.linspace(-0.5, 0.5, 4, dtype=_FP32, device=dev)
        counter = CompileCounterWithBackend("inductor")

        def _run(q_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return trellis_attention(
                q_in, pool, pt, np_t, sinks=sinks_c, return_lse=True, **base_tail
            )

        compiled_fn = torch.compile(_run, fullgraph=True, dynamic=True, backend=counter)
        for seq_c, seed_c in ((3, 9460), (5, 9461)):
            q_in = make_peaky_query(k_raw, 1, 4, seq_c, seed=seed_c + head_dim)
            out_e, lse_e = _run(q_in)
            out_c, lse_c = compiled_fn(q_in)
            torch.testing.assert_close(out_c, out_e, atol=0.0, rtol=0.0)
            torch.testing.assert_close(lse_c, lse_e, atol=0.0, rtol=0.0)
    assert counter.frame_count == 1
    assert counter.op_count >= 1


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_circular_seam_flatness(head_dim: int) -> None:
    """Verify circular tail-biting seam flatness across 2..6 bpw on page_tokens=4."""
    dev = torch.device("cuda")
    seam_idx = torch.tensor(
        [0, 1, 2, 3, head_dim - 4, head_dim - 3, head_dim - 2, head_dim - 1],
        device=dev,
        dtype=torch.long,
    )
    raw_k, raw_v = make_structured_kv(
        16, 1, 4, head_dim, device=dev, dtype=_BF16, seed=9501 + head_dim
    )
    raw_k_rot = _signed_hadamard_forward(raw_k)
    pids = torch.arange(16, dtype=_I32, device=dev)
    for bpw in (2, 3, 4, 5, 6):
        pool_b = TrellisKVPagePool.empty(
            16, 1, head_dim, page_tokens=4, key_bpw=bpw, value_bpw=bpw, device=dev
        )
        freeze_trellis_kv_pages_(raw_k, raw_v, pool_b, pids)
        k_dec, _ = decode_trellis_kv_pool(pool_b)
        err_sq = (_signed_hadamard_forward(k_dec.transpose(1, 2)) - raw_k_rot).square()
        seam_mse = err_sq[..., seam_idx].mean().item()
        interior_mse = err_sq[..., 16 : head_dim - 16].mean().item()
        assert seam_mse <= 1.35 * interior_mse, (
            f"D={head_dim} bpw={bpw} seam MSE spike: {seam_mse:.6f} vs {interior_mse:.6f}"
        )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_page_tokens_4_oob_compile_and_graph(head_dim: int) -> None:
    """Verify page_tokens=4 OOB page_id masking, fullgraph dynamic compile, and graph capture."""
    dev = torch.device("cuda")
    pool, _, _ = _make_frozen_pool(
        6,
        1,
        head_dim,
        device=dev,
        page_tokens=4,
        page_ids=_i32([-1, 4, 99], dev),
        seed=9510 + head_dim,
    )
    for untouched in (0, 1, 2, 3, 5):
        assert torch.isnan(pool.key_scale[untouched]).all()
        assert torch.isnan(pool.value_scale[untouched]).all()
    assert torch.isfinite(pool.key_scale[4]).all()
    assert torch.isfinite(pool.value_scale[4]).all()

    rk_g, rv_g = make_structured_kv(
        5, 1, 4, head_dim, device=dev, dtype=_BF16, seed=9520 + head_dim
    )
    pids_g = _i32([0, 2, 3, 4, 5], dev)
    bi_g, nb_g = _i32([[[5, 2, 0, 4, 3]]], dev), _i32([[5]], dev)
    sp_kw = {"block_indices": bi_g, "num_blocks": nb_g, "block_tokens": 4}
    q1 = make_peaky_query(rk_g, 1, 4, 3, seed=9530 + head_dim)
    q2 = make_peaky_query(rk_g, 1, 4, 7, seed=9531 + head_dim)

    counter_p4 = CompileCounterWithBackend("eager")

    @torch.compile(fullgraph=True, dynamic=True, backend=counter_p4)
    def _compiled_p4(
        k_i: torch.Tensor,
        v_i: torch.Tensor,
        p_i: torch.Tensor,
        q_i: torch.Tensor,
        bi_i: torch.Tensor,
        nb_i: torch.Tensor,
    ):
        freeze_trellis_kv_pages_(k_i, v_i, pool, p_i)
        return trellis_attention(
            q_i, pool, None, block_indices=bi_i, num_blocks=nb_i, block_tokens=4, return_lse=True
        )

    out_c1, lse_c1 = _compiled_p4(rk_g, rv_g, pids_g, q1, bi_g, nb_g)
    out_c2, lse_c2 = _compiled_p4(rk_g, rv_g, pids_g, q2, bi_g, nb_g)
    assert counter_p4.frame_count == 1
    ref_c2, rlse_c2 = trellis_kv_attention_reference(q2, pool, None, **sp_kw)
    assert cosine_sim(out_c2, ref_c2) >= 0.9998
    assert (lse_c2 - rlse_c2).abs().max().item() <= 0.05
    assert torch.isfinite(out_c1).all()
    assert torch.isfinite(lse_c1).all()

    q_graph = make_peaky_query(rk_g, 1, 4, 1, seed=9540 + head_dim)
    _capture_and_replay_graph(
        lambda: trellis_attention(q_graph, pool, None, return_lse=True, **sp_kw),
        lambda: nb_g.fill_(3),
        warmup=1,
    )


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("bpw", [2, 3, 4, 5, 6])
def test_trellis_freeze_small_to_large_n_bit_exact_and_fused_launches(
    head_dim: int, bpw: int
) -> None:
    """Verify small/medium/large-N tiers produce bit-exact results and fuse K+V launches."""
    dev = torch.device("cuda:0")
    n_large = 128 if (head_dim == 256 and bpw == 4) else 64
    k_all, v_all = make_structured_kv(
        n_large, 2, 64, head_dim, device=dev, dtype=_BF16, seed=7700 + bpw
    )

    with torch.inference_mode():
        p_large = TrellisKVPagePool.empty(
            n_large, 2, head_dim, key_bpw=bpw, value_bpw=bpw, device=dev
        )
        all_pids = torch.arange(n_large, dtype=_I32, device=dev)
        _, launches_large = record_triton_launches(
            lambda: freeze_trellis_kv_pages_(k_all, v_all, p_large, all_pids)
        )
        assert len(launches_large) == 2
        assert launches_large[0] == "trellis_kv_rht_uncentered_pack_kernel"

        for n_sub in (1, 4):
            p_sub = TrellisKVPagePool.empty(
                n_sub + 2, 2, head_dim, key_bpw=bpw, value_bpw=bpw, device=dev
            )
            _fill_sentinels(p_sub)
            pids_list = [1, -1, 3, 999] if n_sub == 4 else [1]
            pids = _i32(pids_list, dev)
            _, launches_sub = record_triton_launches(
                lambda _n=n_sub, _p=p_sub, _ids=pids: freeze_trellis_kv_pages_(
                    k_all[:_n], v_all[:_n], _p, _ids
                )
            )
            assert len(launches_sub) == 2
            assert launches_sub[0] == "trellis_kv_rht_uncentered_pack_kernel"
            assert torch.all(p_sub.key_bitstreams[0] == 0xDEADBEEF)
            assert torch.all(p_sub.value_bitstreams[0] == 0xCAFEBABE)
            assert torch.all(p_sub.key_scale[0] == 9.5)
            assert torch.all(p_sub.value_scale[0] == -4.5)
            for src_idx, dst_idx in enumerate(pids_list):
                if 0 <= dst_idx < p_sub.num_pages:
                    _assert_pools_equal(p_sub, p_large, dst=dst_idx, src=src_idx)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("page_tokens", [4, 16, 32, 64])
def test_trellis_freeze_small_n_mixed_bpw_and_page_tokens(page_tokens: int) -> None:
    """Verify small-N freeze under mixed K/V rates and all supported page_tokens."""
    dev = torch.device("cuda:0")
    k_raw, v_raw = make_structured_kv(
        4, 2, page_tokens, 256, device=dev, dtype=_BF16, seed=8800 + page_tokens
    )
    pids = _i32([2, -1, 0, 5], dev)

    with torch.inference_mode():
        p_mixed, p_k4, p_v2 = (
            TrellisKVPagePool.empty(
                6, 2, 256, page_tokens=page_tokens, key_bpw=kb, value_bpw=vb, device=dev
            )
            for kb, vb in ((4, 2), (4, 4), (2, 2))
        )
        for pool in (p_mixed, p_k4, p_v2):
            _fill_sentinels(pool, k_sc=3.25, v_sc=-2.5)
        _, launches = record_triton_launches(
            lambda: freeze_trellis_kv_pages_(k_raw, v_raw, p_mixed, pids)
        )
        assert len(launches) == 4
        freeze_trellis_kv_pages_(k_raw, v_raw, p_k4, pids)
        freeze_trellis_kv_pages_(k_raw, v_raw, p_v2, pids)
        assert torch.equal(p_mixed.key_bitstreams, p_k4.key_bitstreams)
        assert torch.equal(p_mixed.key_scale, p_k4.key_scale)
        assert torch.equal(p_mixed.value_bitstreams, p_v2.value_bitstreams)
        assert torch.equal(p_mixed.value_scale, p_v2.value_scale)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("bpw", [2, 3, 5])
def test_trellis_freeze_concurrent_streams_deterministic(bpw: int) -> None:
    """Verify multi-wave Viterbi encode has no intra-CTA LDS race under concurrent streams."""
    dev = torch.device("cuda:0")
    k_raw, v_raw = make_structured_kv(64, 2, 64, 256, device=dev, dtype=_BF16, seed=8900 + bpw)
    pids = torch.arange(64, dtype=_I32, device=dev)

    with torch.inference_mode():
        p_ref = TrellisKVPagePool.empty(64, 2, 256, key_bpw=bpw, value_bpw=bpw, device=dev)
        freeze_trellis_kv_pages_(k_raw, v_raw, p_ref, pids)
        torch.cuda.synchronize(dev)

        streams = [torch.cuda.Stream(dev) for _ in range(4)]
        pools = [
            TrellisKVPagePool.empty(64, 2, 256, key_bpw=bpw, value_bpw=bpw, device=dev)
            for _ in range(4)
        ]
        for _ in range(8):
            for stream, pool in zip(streams, pools, strict=True):
                with torch.cuda.stream(stream):
                    freeze_trellis_kv_pages_(k_raw, v_raw, pool, pids)
            torch.cuda.synchronize(dev)
            for pool in pools:
                _assert_pools_equal(pool, p_ref)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_freeze_small_n_cuda_graph_and_compile() -> None:
    """Verify small-N freeze under CUDA graph capture/replay and dynamic torch.compile."""
    dev = torch.device("cuda:0")
    k_raw, v_raw = make_structured_kv(4, 2, 64, 256, device=dev, dtype=_BF16, seed=8864)
    pids = _i32([2, -1, 0, 5], dev)

    with torch.inference_mode():
        p_ref = TrellisKVPagePool.empty(6, 2, 256, device=dev)
        _fill_sentinels(p_ref, k_sc=3.25, v_sc=-2.5)
        freeze_trellis_kv_pages_(k_raw, v_raw, p_ref, pids)

        p_graph = TrellisKVPagePool.empty(2, 2, 256, device=dev)
        k1, v1, pid1 = k_raw[:1].clone(), v_raw[:1].clone(), _i32([1], dev)
        freeze_trellis_kv_pages_(k1, v1, p_graph, pid1)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            freeze_trellis_kv_pages_(k1, v1, p_graph, pid1)
        for buf in p_graph.buffers():
            buf.zero_()
        g.replay()
        torch.cuda.synchronize(dev)
        _assert_pools_equal(p_graph, p_ref, dst=1, src=2)
        for buf in p_graph.buffers():
            assert (buf[0] == 0).all()

        p_comp = TrellisKVPagePool.empty(6, 2, 256, device=dev)
        _fill_sentinels(p_comp, k_sc=3.25, v_sc=-2.5)
        counter = CompileCounterWithBackend("eager")

        @torch.compile(backend=counter, fullgraph=True, dynamic=True)
        def _compiled_freeze(k_in: torch.Tensor, v_in: torch.Tensor, ids_in: torch.Tensor):
            freeze_trellis_kv_pages_(k_in, v_in, p_comp, ids_in)
            return p_comp.key_scale

        _compiled_freeze(k_raw[:3].clone(), v_raw[:3].clone(), pids[:3].clone())
        _compiled_freeze(k_raw.clone(), v_raw.clone(), pids.clone())
        assert counter.frame_count == 1
        _assert_pools_equal(p_comp, p_ref)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_long_context_high_split_k_parity_and_compile(head_dim: int) -> None:
    """Verify high Split-KV (>32, non-mult-64) parity, fused tail, ConvRot, and dynamic compile."""
    dev = torch.device("cuda")
    # Prime page count (256+1 -> 514 decode_m0 tiles) with kv_heads=1 (16:1 GQA) keeps
    # eff_split_k > 32 and eff_split_k % 64 != 0 across all AMD WGP (16..32) and NVIDIA SM
    # (10..170) counts.
    num_pages = 257
    # Allocate 1 extra pool slot so pt.shape[1] (257) != pool.num_pages (258) under dynamic compile.
    pool, raw_k, _ = _make_frozen_pool(
        num_pages + 1, 1, head_dim, device=dev, page_ids=num_pages, seed=910 + head_dim
    )
    pt = torch.arange(num_pages, dtype=_I32, device=dev).unsqueeze(0)
    npages = _i32([num_pages], dev)
    # Sample across all 257 pages so peaks span every block_s=64 reduction chunk.
    q = make_peaky_query(raw_k[::16], 1, 16, 1, seed=920 + head_dim)
    gate = torch.randn_like(q)
    gen = torch.Generator(device=dev).manual_seed(930 + head_dim)
    tk, tv = _rand_tail(1, 32, 1, head_dim, dev, gen=gen)
    tlen = _i32([19], dev)

    plan_inp = _cs.make_attention_inputs(
        AttentionInputs,
        q_heads=16,
        kv_heads=1,
        head_dim=head_dim,
        max_pages=num_pages,
        tail_cap=32,
        has_tail=True,
    )
    plan = _active_trellis_backend(dev).plan_attention(dev, plan_inp)
    assert plan.eff_split_k > 32
    assert plan.eff_split_k % 64 != 0
    assert plan.frozen_pass is not None
    if plan.accel_backend == "hip":
        assert plan.eff_split_k >= 128
        if device_multiprocessor_count(dev) >= 32:
            assert plan.stage1_chunks > 0
            assert plan.reduce_block_s <= 16
        else:
            assert (plan.reduce_block_s, plan.reduce_num_warps, plan.stage1_chunks) == (64, 16, 0)
        assert plan.frozen_pass.kernel.__name__ == "trellis_kv_decode_m0_amd_kernel"

    out, lse = _assert_parity(
        q,
        pool,
        pt,
        npages,
        tail_key=tk,
        tail_value=tv,
        tail_len=tlen,
        attn_gate=gate,
        check_lse_finite=True,
    )

    # Verify ConvRot INT8 epilogue at wide Split-KV (AMD last-CTA + fused tail; NVIDIA 2-stage).
    w_hp = torch.randn((128, 16 * head_dim), dtype=_BF16, device=dev, generator=gen) * 0.05
    w_cr = ConvRotInt8Tensor.from_hp(w_hp, group_size=256)
    prep_fused = trellis_attention(
        q,
        pool,
        pt,
        npages,
        tail_key=tk,
        tail_value=tv,
        tail_len=tlen,
        attn_gate=gate,
        prepare_for=w_cr,
    )
    prep_ref = prepare_input(out.flatten(-2), w_cr)
    assert cosine_sim(linear(prep_fused, w_cr), linear(prep_ref, w_cr)) >= 0.999

    # Confirm wide Split-KV runs cleanly under fullgraph dynamic torch.compile across shapes.
    counter = CompileCounterWithBackend("eager")

    @torch.compile(backend=counter, fullgraph=True, dynamic=True)
    def _compiled_attn(
        q_in: torch.Tensor, pt_in: torch.Tensor, np_in: torch.Tensor, g_in: torch.Tensor
    ):
        return trellis_attention(
            q_in,
            pool,
            pt_in,
            np_in,
            tail_key=tk,
            tail_value=tv,
            tail_len=tlen,
            attn_gate=g_in,
            return_lse=True,
        )

    (out_c, lse_c), launches = record_triton_launches(lambda: _compiled_attn(q, pt, npages, gate))
    assert plan.frozen_pass.kernel.__name__ in launches
    assert "trellis_kv_split_reduce_unrotate_kernel" in launches
    assert ("trellis_kv_split_reduce_stage1_kernel" in launches) == (plan.stage1_chunks > 0)
    assert torch.equal(out_c, out)
    assert torch.equal(lse_c, lse)

    # Dynamic calls varying both npages value (empty upper chunks) and pt width reuse one graph.
    npages_half = _i32([128], dev)
    pt_half = torch.arange(128, dtype=_I32, device=dev).unsqueeze(0)
    for pt_arg in (pt, pt_half):
        out_c2, lse_c2 = _compiled_attn(q, pt_arg, npages_half, gate)
        out_e2, lse_e2 = _assert_parity(
            q,
            pool,
            pt_arg,
            npages_half,
            tail_key=tk,
            tail_value=tv,
            tail_len=tlen,
            attn_gate=gate,
            check_lse_finite=True,
        )
        assert torch.equal(out_c2, out_e2)
        assert torch.equal(lse_c2, lse_e2)
    assert counter.frame_count == 1


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_freeze_unsupported_gpu_preserves_pool_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = torch.device("cuda")
    pool = TrellisKVPagePool.empty(2, 2, 128, device=dev)
    _fill_sentinels(pool)
    versions = [buf._version for buf in pool.buffers()]
    snaps = [buf.clone() for buf in pool.buffers()]
    cases = (
        (
            torch.randn(1, 64, 2, 128, device=dev, dtype=_BF16),
            torch.randn(1, 64, 2, 128, device=dev, dtype=_BF16),
            _i32([0], dev),
        ),
        (
            torch.zeros((0, 64, 2, 128), device=dev, dtype=_BF16),
            torch.zeros((0, 64, 2, 128), device=dev, dtype=_BF16),
            torch.zeros((0,), dtype=_I32, device=dev),
        ),
    )

    mock_cuda_target(monkeypatch, (7, 5))
    for k_in, v_in, pids in cases:
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            freeze_trellis_kv_pages_(k_in, v_in, pool, pids)
        assert [buf._version for buf in pool.buffers()] == versions
        for buf, snap in zip(pool.buffers(), snaps, strict=True):
            assert torch.equal(buf, snap)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_decode_pdl_separate_tail_no_temp_aliasing() -> None:
    """Regression: decode_m0 + separate live_tail under SM12x PDL must not alias q_int8/q_scale."""
    dev = torch.device("cuda")
    target = AcceleratorTarget.from_device(dev)
    num_pages, kv_heads, q_heads, head_dim = 512, 2, 16, 256
    # Exceed each vendor's fused small-tail cap (16 on NVIDIA, 192 on AMD RDNA4).
    tail_cap = 256 if target.is_amd_hip else 64
    pool, raw_k, _ = _make_frozen_pool(num_pages, kv_heads, head_dim, device=dev, seed=940)
    base_pt = torch.arange(num_pages, dtype=_I32, device=dev)
    backend, num_sms = _active_trellis_backend(dev), device_multiprocessor_count(dev)
    seen_two_stage: set[bool] = set()

    # Cover both 2-stage (batch=1) and 1-stage (total_rows > SMs // 2) Split-KV reduce on SM12x.
    for batch in (1, max(3, num_sms // (2 * q_heads) + 1)):
        pt = base_pt.unsqueeze(0).expand(batch, num_pages).contiguous()
        npages = _i32([num_pages] * batch, dev)
        queries = (
            make_peaky_query(raw_k[::16], batch, q_heads, 1, seed=950 + batch),
            make_peaky_query(raw_k[8::16], batch, q_heads, 1, seed=960 + batch),
        )
        gen = torch.Generator(device=dev).manual_seed(970 + batch)
        tk, tv = _rand_tail(batch, tail_cap, kv_heads, head_dim, dev, gen=gen)
        tail_kw: dict[str, Any] = {
            "tail_key": tk,
            "tail_value": tv,
            "tail_len": _i32([19] * batch, dev),
        }

        plan = backend.plan_attention(
            dev,
            _cs.make_attention_inputs(
                AttentionInputs,
                batch=batch,
                q_heads=q_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                max_pages=num_pages,
                tail_cap=tail_cap,
                has_tail=True,
            ),
        )
        assert plan.frozen_pass is not None
        assert not plan.use_fused_small_tail
        seen_two_stage.add(plan.stage1_chunks > 0)
        if target.supports_pdl:
            assert plan.tail_kwargs == {"launch_pdl": True}
            assert plan.frozen_pass.kwargs["pdl_launch_dependents"] is True

        (out0, lse0), launches = record_triton_launches(
            lambda q_arg=queries[0], pt_arg=pt, np_arg=npages, kw=tail_kw: _assert_parity(
                q_arg, pool, pt_arg, np_arg, min_head_cos=0.999, check_lse_finite=True, **kw
            )
        )
        assert {
            plan.frozen_pass.kernel.__name__,
            "trellis_kv_live_tail_attn_kernel",
            "trellis_kv_split_reduce_unrotate_kernel",
        } <= set(launches)
        assert ("trellis_kv_split_reduce_stage1_kernel" in launches) == (plan.stage1_chunks > 0)
        out1, lse1 = _assert_parity(
            queries[1], pool, pt, npages, min_head_cos=0.999, check_lse_finite=True, **tail_kw
        )
        expected = ((out0.clone(), lse0.clone()), (out1.clone(), lse1.clone()))

        # Alternate queries in eager mode to exercise caching-allocator reuse across PDL.
        for step in range(24):
            idx = step & 1
            out, lse = trellis_attention(queries[idx], pool, pt, npages, return_lse=True, **tail_kw)
            assert torch.equal(out, expected[idx][0])
            assert torch.equal(lse, expected[idx][1])

        # Capture and replay under CUDA Graph (graph memory pool bakes temporary addresses).
        q_buf = queries[0].clone()
        for _ in range(2):
            trellis_attention(q_buf, pool, pt, npages, return_lse=True, **tail_kw)
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_g, lse_g = trellis_attention(q_buf, pool, pt, npages, return_lse=True, **tail_kw)
        for step in range(16):
            idx = step & 1
            q_buf.copy_(queries[idx])
            graph.replay()
            torch.cuda.synchronize(dev)
            assert torch.equal(out_g, expected[idx][0])
            assert torch.equal(lse_g, expected[idx][1])

    if target.supports_pdl and num_sms >= 2 * q_heads:
        assert seen_two_stage == {True, False}


def _poison_trellis_pool(pool: TrellisKVPagePool) -> None:
    pool.key_bitstreams.fill_(0xA5A5A5A5)
    pool.value_bitstreams.fill_(0x5A5A5A5A)
    pool.key_scale.fill_(float("nan"))
    pool.value_scale.fill_(float("nan"))


def _assert_poisoned_pool_slots(
    pool: TrellisKVPagePool,
    ref: TrellisKVPagePool,
    valid_dsts: tuple[int, ...],
) -> None:
    valid_set = set(valid_dsts)
    for slot in range(pool.num_pages):
        if slot in valid_set:
            assert torch.equal(pool.key_bitstreams[slot], ref.key_bitstreams[slot])
            assert torch.equal(pool.value_bitstreams[slot], ref.value_bitstreams[slot])
            assert torch.equal(pool.key_scale[slot], ref.key_scale[slot])
            assert torch.equal(pool.value_scale[slot], ref.value_scale[slot])
        else:
            assert (pool.key_bitstreams[slot] == 0xA5A5A5A5).all()
            assert (pool.value_bitstreams[slot] == 0x5A5A5A5A).all()
            assert torch.isnan(pool.key_scale[slot]).all()
            assert torch.isnan(pool.value_scale[slot]).all()


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_freeze_sentinel_and_oob_skip_all_tiers() -> None:
    """Verify sentinel ``-1`` and OOB ``>= num_pool_pages`` early-exit across all encoder tiers."""
    dev = torch.device("cuda")
    backend = _active_trellis_backend(dev)
    # n % 8 == 1 guarantees v_grps == 3 on any SM count (including hypothetical odd-SM GPUs)
    # so ((2, 3),) always exercises the max_v_extra > 0 K->V seam fallback branch.
    sms = device_multiprocessor_count(dev)
    n_4tok_straddle = ((max(129, 4 * sms + 17) + 7) & ~7) | 1
    n_16tok_t3 = max(65, (sms * 2) + 3) | 1
    n_t3_multiwave = max(64, sms)  # forces >1 persistent wave on grps=4
    cases = [
        (64, 16, 2, 256, 4, 4, 8, ((0, 0), (31, 3), (63, 5)), True),  # Tier 2 (pairs=1, grps=4)
        (
            n_t3_multiwave,
            64,
            2,
            256,
            4,
            4,
            8,
            ((0, 1), (n_t3_multiwave // 2, 4), (n_t3_multiwave - 1, 7)),
            True,
        ),  # Tier 3 multi-wave (pairs=4, grps=4)
        (64, 16, 2, 256, 5, 5, 8, ((1, 0), (62, 6)), True),  # Tier 3 (pairs=4, grps=2)
        (64, 16, 2, 256, 6, 6, 8, ((0, 2), (63, 5)), True),  # Tier 2 (pairs=1, grps=4)
        (64, 16, 2, 128, 4, 5, 8, ((0, 0), (33, 3), (63, 6)), True),  # Unfused K!=V
        (64, 64, 2, 128, 2, 2, 8, ((0, 0), (63, 5)), False),  # w_grp=4 persistent barrier
        (64, 64, 2, 128, 3, 3, 8, ((1, 2), (62, 7)), False),  # w_grp=2 persistent barrier
        (4, 4, 1, 128, 4, 4, 1, ((2, 0),), False),  # Tier 1 smem_bp=True, kv_heads=1, pool=1
        (n_16tok_t3, 16, 1, 128, 4, 4, 8, ((0, 1), (n_16tok_t3 - 1, 6)), True),  # pt=16 odd Tier 3
        (63, 4, 3, 128, 4, 4, 8, ((0, 0), (19, 3), (62, 7)), True),  # Non-pow2 kv_heads=3, pt=4
        (63, 16, 3, 128, 4, 4, 8, ((0, 1), (31, 4), (62, 6)), True),  # Non-pow2 kv_heads=3, pt=16
        # page_tokens=4, kv_heads=1 -> 8-token 4-pair group straddles 2 consecutive pages:
        # [0]=valid/[1]=-1, [2]=-1/[3]=valid, [4]=valid/[5]=OOB, [last]=valid (partial 4-tok group).
        (
            n_4tok_straddle,
            4,
            1,
            128,
            4,
            4,
            8,
            ((0, 0), (3, 1), (4, 2), (n_4tok_straddle - 1, 7)),
            True,
        ),
        # K->V seam straddle where K-side end pages are -1 and ONLY V-side page 2 (max_v_extra > 0)
        # or page 0 is valid — directly tests the ~ok seam fallback branch.
        (n_4tok_straddle, 4, 1, 128, 4, 4, 8, ((2, 3),), True),
        (n_4tok_straddle, 4, 1, 128, 4, 4, 8, ((0, 0),), True),
    ]
    for idx, (
        n_pages,
        pt,
        h_kv,
        head_dim,
        k_bpw,
        v_bpw,
        pool_pages,
        valid_map,
        expect_grps_gt1,
    ) in enumerate(cases):
        raw_k, raw_v = make_structured_kv(
            n_pages, h_kv, pt, head_dim, device=dev, dtype=_BF16, seed=980 + idx
        )
        plan = backend.plan_encoder(
            dev,
            bpw=k_bpw,
            head_dim=head_dim,
            total_tokens=n_pages * h_kv * pt,
            fuse_kv=(k_bpw == v_bpw),
        )
        if expect_grps_gt1 and hasattr(plan.launch, "grps"):
            assert plan.launch.grps > 1
        if pt == 4 and h_kv == 1 and n_pages == n_4tok_straddle and hasattr(plan.launch, "pairs"):
            assert plan.launch.pairs == 4

        pool = TrellisKVPagePool.empty(
            pool_pages, h_kv, head_dim, page_tokens=pt, key_bpw=k_bpw, value_bpw=v_bpw, device=dev
        )
        ref = TrellisKVPagePool.empty(
            pool_pages, h_kv, head_dim, page_tokens=pt, key_bpw=k_bpw, value_bpw=v_bpw, device=dev
        )
        _poison_trellis_pool(pool)
        _poison_trellis_pool(ref)

        all_bad = torch.full((n_pages,), -1, dtype=_I32, device=dev)
        all_bad[0], all_bad[-1] = pool_pages, pool_pages + 77
        freeze_trellis_kv_pages_(raw_k, raw_v, pool, all_bad)
        _assert_poisoned_pool_slots(pool, ref, ())

        pids = torch.full((n_pages,), -1, dtype=_I32, device=dev)
        if n_pages > 6:
            pids[5] = pool_pages
            pids[n_pages - 2] = pool_pages + 13
        src_idxs = [src for src, _ in valid_map]
        dst_idxs = tuple(dst for _, dst in valid_map)
        for src, dst in valid_map:
            pids[src] = dst

        freeze_trellis_kv_pages_(raw_k, raw_v, pool, pids)
        freeze_trellis_kv_pages_(
            raw_k[src_idxs].contiguous(),
            raw_v[src_idxs].contiguous(),
            ref,
            _i32(list(dst_idxs), dev),
        )
        _assert_poisoned_pool_slots(pool, ref, dst_idxs)


@pytest.mark.gpu
@REQUIRE_TRELLIS_KV_GPU
def test_trellis_freeze_sentinel_cuda_graph_and_compile() -> None:
    """Verify live ``page_ids`` sentinel mutations under CUDA Graph and ``torch.compile``."""
    dev = torch.device("cuda")
    pool_pages, n_g, pt_g, h_g, d_g = 8, 64, 16, 2, 256
    rk_g, rv_g = make_structured_kv(n_g, h_g, pt_g, d_g, device=dev, dtype=_BF16, seed=995)
    pool_g = TrellisKVPagePool.empty(
        pool_pages, h_g, d_g, page_tokens=pt_g, key_bpw=4, value_bpw=4, device=dev
    )
    ref_g = TrellisKVPagePool.empty(
        pool_pages, h_g, d_g, page_tokens=pt_g, key_bpw=4, value_bpw=4, device=dev
    )
    pids_g = torch.full((n_g,), -1, dtype=_I32, device=dev)
    pids_g[0] = 0
    for _ in range(2):
        freeze_trellis_kv_pages_(rk_g, rv_g, pool_g, pids_g)
    torch.cuda.synchronize(dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        freeze_trellis_kv_pages_(rk_g, rv_g, pool_g, pids_g)

    _poison_trellis_pool(pool_g)
    _poison_trellis_pool(ref_g)
    pids_g.fill_(-1)
    graph.replay()
    torch.cuda.synchronize(dev)
    _assert_poisoned_pool_slots(pool_g, ref_g, ())

    pids_g[n_g - 1] = 6
    graph.replay()
    torch.cuda.synchronize(dev)
    freeze_trellis_kv_pages_(
        rk_g[n_g - 1 : n_g].contiguous(),
        rv_g[n_g - 1 : n_g].contiguous(),
        ref_g,
        _i32([6], dev),
    )
    _assert_poisoned_pool_slots(pool_g, ref_g, (6,))

    counter = CompileCounterWithBackend("eager")

    @torch.compile(fullgraph=True, dynamic=True, backend=counter)
    def _compiled_freeze(k_t: torch.Tensor, v_t: torch.Tensor, p_t: torch.Tensor) -> None:
        freeze_trellis_kv_pages_(k_t, v_t, pool_g, p_t)

    _poison_trellis_pool(pool_g)
    _poison_trellis_pool(ref_g)
    pids_c = torch.full((n_g,), -1, dtype=_I32, device=dev)
    pids_c[17] = 4
    _compiled_freeze(rk_g, rv_g, pids_c)
    freeze_trellis_kv_pages_(
        rk_g[17:18].contiguous(),
        rv_g[17:18].contiguous(),
        ref_g,
        _i32([4], dev),
    )
    assert counter.frame_count == 1
    _assert_poisoned_pool_slots(pool_g, ref_g, (4,))
