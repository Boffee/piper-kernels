"""Contract, numerical, StoragePlan, GPU, VRAM, and compile tests for Fp8Tensor."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import triton
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.nn import functional as F  # noqa: N812

from piper_kernels.weights import (
    ConcatSlotSpan,
    Fp8Tensor,
    GatherSlotSpan,
    QuantizedWeight,
    SlotSpan,
    StoragePlan,
    StridedSlotSpan,
    WeightCapabilities,
    encode_weight_metadata,
    shard_quantized_weight,
)

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_E4M3, _E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")


def _err(
    match: str | None,
    fn: Callable[[], object],
    exc: type[BaseException] | tuple[type[BaseException], ...] = ValueError,
) -> None:
    with pytest.raises(exc, match=match):
        fn()


def _pack_blockwise(
    shape: tuple[int, ...],
    block_shape: tuple[int, int],
    *,
    fp8_dtype: torch.dtype = _E4M3,
    scale_dtype: torch.dtype = _FP32,
    logical_dtype: torch.dtype = _BF16,
    device: str = "cpu",
    seed: int = 1,
    explicit_block_shape: bool = True,
) -> tuple[Fp8Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    wf = torch.randn(shape, generator=gen, dtype=_FP32) * 0.5
    max_val = 448.0 if fp8_dtype is _E4M3 else 57344.0
    batch, (rows, cols), (bm, bk) = wf.shape[:-2], (wf.shape[-2], wf.shape[-1]), block_shape
    sm, sk = math.ceil(rows / bm), math.ceil(cols / bk)
    padded = F.pad(wf, (0, sk * bk - cols, 0, sm * bm - rows))
    tiles = padded.reshape(*batch, sm, bm, sk, bk)
    scales = (tiles.abs().amax(dim=(-3, -1)).clamp_min(1e-6) / max_val).to(scale_dtype).contiguous()
    q = (
        (tiles / scales.float().unsqueeze(-2).unsqueeze(-1))
        .clamp(-max_val, max_val)
        .to(fp8_dtype)
        .reshape(*batch, sm * bm, sk * bk)[..., :rows, :cols]
        .contiguous()
    )
    expanded_s = scales.float().repeat_interleave(bm, dim=-2)[..., :rows, :]
    expanded_s = expanded_s.repeat_interleave(bk, dim=-1)[..., :, :cols]
    ref = (q.float() * expanded_s).to(logical_dtype)
    w = Fp8Tensor(
        q.to(device),
        scales.to(device),
        logical_dtype,
        block_shape=block_shape if explicit_block_shape else None,
    )
    return w, ref


def _extract_span(
    src: torch.Tensor, span: SlotSpan | StridedSlotSpan | GatherSlotSpan
) -> torch.Tensor:
    flat = src.reshape(-1)
    if isinstance(span, SlotSpan):
        return flat.narrow(0, span.offset, math.prod(span.shape)).view(span.shape)
    if isinstance(span, StridedSlotSpan):
        chunks = [
            flat.narrow(0, span.offset + i * span.stride, span.chunk)
            for i in range(span.num_chunks)
        ]
        return (torch.cat(chunks, dim=0) if chunks else flat.new_empty((0,))).view(span.shape)
    chunks = [
        flat.narrow(0, int(o), int(n))
        for o, n in zip(span.offsets.tolist(), span.lengths.tolist(), strict=True)
    ]
    return (torch.cat(chunks, dim=0) if chunks else flat.new_empty((0,))).view(span.shape)


def _apply_plan(
    weights: Fp8Tensor | Sequence[Fp8Tensor],
    plan: StoragePlan,
) -> Fp8Tensor:
    w_list = [weights] if isinstance(weights, Fp8Tensor) else list(weights)
    exported = [w.as_storage()[0] for w in w_list]
    out: dict[str, torch.Tensor] = {}
    for k, spec in plan.slots.items():
        if isinstance(spec, torch.Tensor):
            out[k] = spec.to(device=w_list[0].device)
        elif isinstance(spec, ConcatSlotSpan):
            parts = [
                exported[i][k] if s is None else _extract_span(exported[i][k], s)
                for i, s in spec.parts
            ]
            out[k] = torch.cat(parts, dim=0).reshape(spec.shape)
        elif spec is None:
            out[k] = exported[0][k]
        else:
            out[k] = _extract_span(exported[0][k], spec)
    return Fp8Tensor.from_storage(out, dict(plan.metadata))


def _strided_3d(w: Fp8Tensor, *, pad_q: int = 32, pad_s: int = 8) -> Fp8Tensor:
    slots = int(w.shape[0])
    q_inner = w.qdata[0].numel()
    q_stride = q_inner + pad_q
    q_slab = torch.full((slots, q_stride), 0x7F, dtype=torch.uint8, device=w.device).view(
        w.qdata.dtype
    )
    for i in range(slots):
        q_slab[i, :q_inner].copy_(w.qdata[i].reshape(-1))
    q_view = q_slab.as_strided(w.qdata.shape, (q_stride, *w.qdata.stride()[1:]))

    if w.scale.ndim >= 2 and w.scale.shape[0] == slots:
        s_inner = w.scale[0].numel()
        s_stride = s_inner + pad_s
        s_slab = torch.full((slots, s_stride), float("nan"), dtype=w.scale.dtype, device=w.device)
        for i in range(slots):
            s_slab[i, :s_inner].copy_(w.scale[i].reshape(-1))
        s_view = s_slab.as_strided(w.scale.shape, (s_stride, *w.scale.stride()[1:]))
    else:
        s_view = w.scale
    return Fp8Tensor(q_view, s_view, w.dtype, block_shape=w.block_shape)


# ---------------------------------------------------------------------------
# Numerical parity across all scale layouts, dtypes, and empty shapes (CPU)
# ---------------------------------------------------------------------------


def _build_layout_case(case: str, out_dtype: torch.dtype) -> tuple[Fp8Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(29)
    q2 = (torch.randn((16, 64), generator=gen) * 2.0).to(_E4M3)
    q3 = (torch.randn((3, 12, 32), generator=gen) * 1.5).to(_E5M2)
    packed_cases: dict[
        str, tuple[tuple[int, ...], tuple[int, int], torch.dtype, torch.dtype, bool, int]
    ] = {
        "inner_1d_block_inferred": ((16, 64), (1, 32), _E4M3, _FP32, False, 31),
        "col_group_non_div": ((20, 50), (20, 32), _E4M3, _FP32, True, 32),
        "tiled_2d_div_inferred": ((384, 384), (128, 128), _E4M3, _FP32, False, 33),
        "tiled_2d_non_div": ((200, 192), (128, 128), _E4M3, _BF16, True, 34),
        "tiled_3d_non_div": ((2, 150, 160), (64, 64), _E5M2, _FP32, True, 35),
    }
    if case in packed_cases:
        shape, bs, fp8_dt, s_dt, explicit, seed = packed_cases[case]
        return _pack_blockwise(
            shape,
            bs,
            fp8_dtype=fp8_dt,
            scale_dtype=s_dt,
            logical_dtype=out_dtype,
            explicit_block_shape=explicit,
            seed=seed,
        )

    if case in ("scalar_0d", "scalar_1d", "scalar_2d"):
        q = q2
        s = {
            "scalar_0d": torch.tensor(0.125, dtype=_FP32),
            "scalar_1d": torch.tensor([0.125], dtype=_FP32),
            "scalar_2d": torch.tensor([[0.125]], dtype=_FP32),
        }[case]
        expected = (q.float() * 0.125).to(out_dtype)
    elif case in ("scalar_3d_0d", "scalar_3d_111"):
        q = q3
        s = torch.tensor(0.25, dtype=_FP32) if case == "scalar_3d_0d" else torch.tensor([[[0.25]]])
        expected = (q.float() * 0.25).to(out_dtype)
    elif case in ("per_slot_1d", "per_slot_2d", "per_slot_3d"):
        q = q3
        s_vec = torch.tensor([0.25, 0.5, 1.25], dtype=_FP32)
        s = {
            "per_slot_1d": s_vec,
            "per_slot_2d": s_vec[:, None],
            "per_slot_3d": s_vec[:, None, None],
        }[case]
        expected = (q.float() * s_vec[:, None, None]).to(out_dtype)
    elif case == "per_row_2d_1d_bf16":
        q, s = q2, torch.linspace(0.1, 1.0, 16, dtype=_BF16)
        expected = (q.float() * s.float()[:, None]).to(out_dtype)
    elif case == "per_row_2d_2d_fp16":
        q, s = q2, torch.linspace(0.1, 1.0, 16, dtype=_FP16).unsqueeze(1)
        expected = (q.float() * s.float()).to(out_dtype)
    elif case in ("per_row_3d_2d", "per_row_3d_3d"):
        q = q3
        s_2d = torch.linspace(0.1, 1.0, 3 * 12, dtype=_FP32).reshape(3, 12)
        s = s_2d if case == "per_row_3d_2d" else s_2d.unsqueeze(-1)
        expected = (q.float() * s_2d.unsqueeze(-1)).to(out_dtype)
    else:  # col_scalar_300x64
        q = (torch.randn((300, 64), generator=gen) * 0.5).to(_E4M3)
        s = torch.linspace(0.2, 0.8, 64, dtype=_FP32).reshape(1, 64)
        expected = (q.float() * s).to(out_dtype)
    return Fp8Tensor(q, s, out_dtype), expected


@pytest.mark.parametrize(
    "case",
    [
        "scalar_0d",
        "scalar_1d",
        "scalar_2d",
        "scalar_3d_0d",
        "scalar_3d_111",
        "per_slot_1d",
        "per_slot_2d",
        "per_slot_3d",
        "per_row_2d_1d_bf16",
        "per_row_2d_2d_fp16",
        "per_row_3d_2d",
        "per_row_3d_3d",
        "inner_1d_block_inferred",
        "col_scalar_300x64",
        "col_group_non_div",
        "tiled_2d_div_inferred",
        "tiled_2d_non_div",
        "tiled_3d_non_div",
    ],
)
@pytest.mark.parametrize("out_dtype", [_BF16, _FP16, _FP32])
def test_fp8_all_scale_layouts_cpu_parity(case: str, out_dtype: torch.dtype) -> None:
    w, expected = _build_layout_case(case, out_dtype)
    torch.testing.assert_close(w.dequantize(), expected, rtol=0, atol=0)
    torch.testing.assert_close(w.transcode(torch.Tensor), expected, rtol=0, atol=0)
    out = w.empty_active(torch.Tensor, device="cpu")
    assert w.transcode(out=out) is out
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_fp8_empty_shapes_meta_and_fake_mode() -> None:
    cases = (
        (torch.empty((0, 64), dtype=_E4M3), torch.ones((), dtype=_FP32), None),
        (torch.empty((0, 64), dtype=_E4M3), torch.empty((0, 1), dtype=_FP32), None),
        (torch.empty((0, 64), dtype=_E4M3), torch.empty((0, 2), dtype=_FP32), (128, 32)),
        (torch.empty((8, 0), dtype=_E5M2), torch.empty((8, 1), dtype=_FP32), None),
        (torch.empty((8, 0), dtype=_E5M2), torch.empty((1, 0), dtype=_FP32), (128, 32)),
        (torch.empty((0, 8, 64), dtype=_E4M3), torch.empty((0, 1, 1), dtype=_FP32), None),
    )
    for q, s, bs in cases:
        w = Fp8Tensor(q, s, _BF16, block_shape=bs)
        assert w.dequantize().shape == q.shape
        assert w.transcode(torch.Tensor).shape == q.shape
        wm = w.to("meta")
        assert wm.dequantize().device.type == "meta"
        assert wm.transcode(torch.Tensor).device.type == "meta"

    with FakeTensorMode():
        fq = torch.empty((200, 192), dtype=_E4M3)
        fs = torch.empty((2, 2), dtype=_FP32)
        fw = Fp8Tensor(fq, fs, _BF16, block_shape=(128, 128))
        assert fw.dequantize().shape == (200, 192)
        assert fw.transcode(torch.Tensor).shape == (200, 192)


def test_fp8_finiteness_and_ambiguous_block_rejections() -> None:
    q = torch.full((4, 32), 400.0).to(_E4M3)
    # Non-finite scale & FP16 overflow fail closed on eager dequantize(), materialize on transcode.
    w_nan_s = Fp8Tensor(q, torch.tensor(float("nan"), dtype=_FP32), _FP32)
    _err("scale contains non-finite", w_nan_s.dequantize)
    assert torch.isnan(w_nan_s.transcode(torch.Tensor)).all()

    w_ovf = Fp8Tensor(q, torch.tensor(1000.0, dtype=_FP32), _FP16)
    _err("non-finite values", w_ovf.dequantize)
    assert torch.isinf(w_ovf.transcode(torch.Tensor)).all()

    # Non-finite FP8 payload (E4M3 NaN, E5M2 Inf) multiplied by 0.0 scale still produces NaN.
    q_nan = q.clone()
    q_nan[1, 3] = float("nan")
    q_inf = torch.zeros((4, 32), dtype=_E5M2)
    q_inf[0, 5] = float("inf")
    for bad_q in (q_nan, q_inf):
        for sc_val in (1.0, 0.0):
            _err(
                "non-finite", Fp8Tensor(bad_q, torch.tensor(sc_val, dtype=_FP32), _FP32).dequantize
            )

    # Ambiguous non-power-of-two block shapes are rejected when block_shape=None.
    for bad_shape in ((192, 192), (960, 512), (100, 192), (192, 100)):
        w_ok, _ = _pack_blockwise(bad_shape, (128, 128), seed=41)
        _err("incompatible FP8", partial(Fp8Tensor, w_ok.qdata, w_ok.scale, _BF16))


def test_fp8_views_storage_serialization_and_contract_rejections(tmp_path: Path) -> None:
    q = torch.full((4, 32), 400.0).to(_E4M3)
    w_ok, ref_ok = _pack_blockwise((16, 64), (8, 32), seed=42)
    assert w_ok.format_id == ""
    _err("not a registered", partial(encode_weight_metadata, w_ok))
    assert w_ok.capabilities == WeightCapabilities(direct_execution=False, column_sharding=True)
    assert w_ok.t().capabilities == WeightCapabilities(direct_execution=False)
    assert w_ok.unsqueeze(0).capabilities == WeightCapabilities(direct_execution=False)

    # Transpose, views, storage round-trip (omitting optional block_shape), weights_only=True.
    torch.testing.assert_close(w_ok.t().dequantize(), ref_ok.t(), rtol=0, atol=0)
    ts, meta = w_ok.as_storage()
    rebuilt = Fp8Tensor.from_storage(ts, meta)
    assert rebuilt.qdata is w_ok.qdata
    assert rebuilt.scale is w_ok.scale
    assert rebuilt.block_shape == (8, 32)
    w_sc = Fp8Tensor(q, torch.tensor(0.5, dtype=_FP32), _BF16)
    sc_ts, _ = w_sc.as_storage()
    assert Fp8Tensor.from_storage(sc_ts, {"dtype": _BF16}).block_shape is None

    pt_path = tmp_path / "fp8.pt"
    torch.save({"tiled": w_ok, "scalar": w_sc}, pt_path)
    with torch.serialization.safe_globals([Fp8Tensor]):
        loaded = torch.load(pt_path, weights_only=True)
    torch.testing.assert_close(loaded["tiled"].dequantize(), ref_ok, rtol=0, atol=0)
    torch.testing.assert_close(loaded["scalar"].dequantize(), w_sc.dequantize(), rtol=0, atol=0)

    # Canonicalization via from_quantized & strict rejection before canonicalizing.
    q_nc = w_ok.qdata.t().contiguous().t()
    s_nc = w_ok.scale.t().contiguous().t()
    assert not q_nc.is_contiguous()
    assert not s_nc.is_contiguous()
    canon = Fp8Tensor.from_quantized(q_nc, s_nc, block_shape=(8, 32), logical_dtype=_BF16)
    torch.testing.assert_close(canon.dequantize(), ref_ok, rtol=0, atol=0)

    for match, fn, exc in (
        ("block_shape", partial(Fp8Tensor, w_ok.qdata, w_ok.scale, _BF16, [8, 32]), ValueError),  # type: ignore[arg-type]
        ("block_shape", partial(Fp8Tensor, w_ok.qdata, w_ok.scale, _BF16, (0, 32)), ValueError),
        ("block_shape", partial(Fp8Tensor, w_ok.qdata, w_ok.scale, _BF16, (True, 32)), ValueError),
        (
            "float8",
            partial(Fp8Tensor, torch.zeros((4, 32), dtype=torch.uint8), torch.ones(())),
            ValueError,
        ),
        ("scale must be", partial(Fp8Tensor, q, torch.ones((), dtype=torch.uint8)), ValueError),
        ("contiguous", partial(Fp8Tensor, q_nc, w_ok.scale, _BF16, (8, 32)), ValueError),
        (
            "negated",
            partial(
                Fp8Tensor.from_quantized, w_ok.qdata, torch._neg_view(s_nc), block_shape=(8, 32)
            ),
            ValueError,
        ),
        (
            "strided",
            partial(
                Fp8Tensor.from_quantized,
                torch.sparse_coo_tensor(
                    torch.zeros((2, 0), dtype=torch.long),
                    torch.empty(0, dtype=_E4M3),
                    (4, 32),
                    check_invariants=False,
                ),
                torch.ones(()),
            ),
            ValueError,
        ),
        (
            "strided",
            partial(Fp8Tensor.from_quantized, q, torch.ones((4, 1)).to_sparse()),
            ValueError,
        ),
        (
            "plain strided",
            partial(
                Fp8Tensor,
                q,
                Fp8Tensor(torch.zeros((4, 1), dtype=_E4M3), torch.ones(()), _BF16),
                _BF16,
            ),
            ValueError,
        ),
        (
            "plain strided",
            partial(
                Fp8Tensor.from_quantized,
                q,
                Fp8Tensor(torch.zeros((4, 1), dtype=_E4M3), torch.ones(()), _BF16),
            ),
            ValueError,
        ),
        ("torch.Tensor", partial(Fp8Tensor.from_quantized, "bad", torch.ones(())), TypeError),  # type: ignore[arg-type]
        (
            "linear|unimplemented",
            partial(F.linear, torch.randn(2, 64, dtype=_BF16), w_ok),
            NotImplementedError,
        ),
    ):
        _err(match, fn, exc)

    # Aliasing and autograd (reverse + forward-mode AD).
    alias_buf = torch.empty((16, 64), dtype=_BF16)
    alias_q = alias_buf.view(_E4M3).reshape(-1)[: 16 * 64].view(16, 64)
    w_q_alias = Fp8Tensor(alias_q, w_ok.scale, _BF16, block_shape=(8, 32))
    _err("alias", partial(w_q_alias.transcode, out=alias_buf), ValueError)
    w_s_alias = Fp8Tensor(q, torch.ones((4, 32), dtype=_BF16), _BF16, block_shape=(1, 1))
    _err("alias", partial(w_s_alias.transcode, out=w_s_alias.scale), ValueError)
    grad_s = w_ok.scale.clone().requires_grad_(True)
    w_grad = Fp8Tensor(w_ok.qdata, grad_s, _BF16, block_shape=(8, 32))
    _err("autograd", w_grad.dequantize, RuntimeError)
    with forward_ad.dual_level():
        dual_out = forward_ad.make_dual(torch.empty_like(ref_ok), torch.ones_like(ref_ok))
        _err("autograd", partial(w_ok.transcode, out=dual_out), RuntimeError)


# ---------------------------------------------------------------------------
# Zero-I/O StoragePlans, sharding, Qwen 4 / Mistral 5 Nano / sampling workflows
# ---------------------------------------------------------------------------


def test_fp8_row_col_slot_slice_plans_and_sharding() -> None:
    # 1. Tiled 2-D: aligned + misaligned (GatherSlotSpan) + nested second slice (contiguous).
    w_t, ref_t = _pack_blockwise((400, 192), (128, 128), seed=51)
    aligned_plan = w_t.to("meta").row_slice_plan(128, 400)
    assert isinstance(aligned_plan.slots["scale"], SlotSpan)
    torch.testing.assert_close(
        _apply_plan(w_t, aligned_plan).dequantize(), ref_t[128:400], rtol=0, atol=0
    )

    mis_plan = w_t.to("meta").row_slice_plan(64, 300)
    assert isinstance(mis_plan.slots["scale"], GatherSlotSpan)
    mis = _apply_plan(w_t, mis_plan)
    assert mis.block_shape == (1, 128)
    torch.testing.assert_close(mis.dequantize(), ref_t[64:300], rtol=0, atol=0)
    torch.testing.assert_close(
        shard_quantized_weight(w_t, dim=0, start=64, length=236).dequantize(),
        ref_t[64:300],
        rtol=0,
        atol=0,
    )
    # Second slice on the misaligned result is contiguous SlotSpan!
    nested_plan = mis.to("meta").row_slice_plan(10, 85)
    assert isinstance(nested_plan.slots["scale"], SlotSpan)
    torch.testing.assert_close(
        _apply_plan(mis, nested_plan).dequantize(), ref_t[74:149], rtol=0, atol=0
    )

    # 2. Column slicing: aligned + non-divisible tail on tiled; arbitrary cols on per-row/scalar.
    w_cg, ref_cg = _pack_blockwise((20, 50), (20, 32), seed=52)
    for start, end in ((0, 32), (32, 50), (0, 50)):
        cplan = w_cg.to("meta").col_slice_plan(start, end)
        torch.testing.assert_close(
            _apply_plan(w_cg, cplan).dequantize(), ref_cg[:, start:end], rtol=0, atol=0
        )
        torch.testing.assert_close(
            shard_quantized_weight(w_cg, dim=1, start=start, length=end - start).dequantize(),
            ref_cg[:, start:end],
            rtol=0,
            atol=0,
        )
    _err("block_k=32", partial(w_cg.col_slice_plan, 16, 32))
    _err("block_k=32", partial(shard_quantized_weight, w_cg, dim=1, start=16, length=16))

    gen = torch.Generator().manual_seed(53)
    w_pr = Fp8Tensor(
        (torch.randn((16, 50), generator=gen) * 1.5).to(_E4M3),
        torch.linspace(0.2, 0.9, 16, dtype=_FP32).unsqueeze(1),
        _BF16,
    )
    torch.testing.assert_close(
        _apply_plan(w_pr, w_pr.to("meta").col_slice_plan(7, 31)).dequantize(),
        w_pr.dequantize()[:, 7:31],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        shard_quantized_weight(w_pr, dim=1, start=7, length=24).dequantize(),
        w_pr.dequantize()[:, 7:31],
        rtol=0,
        atol=0,
    )

    # 3. 3-D slot_slice_plans: per-slot tiled, per-slot scalar, AND global (1, 1, 1) scalar.
    w3_t, ref3_t = _pack_blockwise((3, 150, 160), (64, 64), seed=54)
    plans_t = w3_t.to("meta").slot_slice_plans()
    for i, plan in enumerate(plans_t):
        torch.testing.assert_close(_apply_plan(w3_t, plan).dequantize(), ref3_t[i], rtol=0, atol=0)

    w3_gs = Fp8Tensor(
        (torch.randn((3, 12, 32), generator=gen) * 1.5).to(_E5M2),
        torch.tensor([[[0.25]]], dtype=_FP32),
        _BF16,
    )
    for i, plan in enumerate(w3_gs.to("meta").slot_slice_plans()):
        slot_w = _apply_plan(w3_gs, plan)
        assert slot_w.scale.shape == ()
        torch.testing.assert_close(slot_w.dequantize(), w3_gs.dequantize()[i], rtol=0, atol=0)


@pytest.mark.parametrize(
    "mode", ["tiled_div", "tiled_non_div", "per_row", "scalar_non_pow2", "scalar_global_routed"]
)
def test_fp8_qwen4_shared_expert_fusion_and_sampling_workflows(mode: str) -> None:
    gen = torch.Generator().manual_seed(61)
    num_routed, hidden = 4, 192
    inter = 200 if mode == "tiled_non_div" else (96 if mode == "scalar_non_pow2" else 128)

    if mode in ("tiled_div", "tiled_non_div"):
        routed, ref_r = _pack_blockwise((num_routed, 2 * inter, hidden), (128, 128), seed=62)
        sh_gate, ref_g = _pack_blockwise((inter, hidden), (128, 128), seed=63)
        sh_up, ref_u = _pack_blockwise((inter, hidden), (128, 128), seed=64)
    elif mode == "per_row":
        routed = Fp8Tensor(
            (torch.randn((num_routed, 2 * inter, hidden), generator=gen) * 1.5).to(_E4M3),
            torch.linspace(0.1, 0.9, num_routed * 2 * inter, dtype=_FP32).reshape(
                num_routed, 2 * inter, 1
            ),
            _BF16,
        )
        sh_gate = Fp8Tensor(
            (torch.randn((inter, hidden), generator=gen) * 1.5).to(_E4M3),
            torch.linspace(0.2, 0.8, inter, dtype=_FP32),
            _BF16,
        )
        sh_up = Fp8Tensor(
            (torch.randn((inter, hidden), generator=gen) * 1.5).to(_E4M3),
            torch.linspace(0.3, 0.7, inter, dtype=_FP32).unsqueeze(1),
            _BF16,
        )
        ref_r, ref_g, ref_u = routed.dequantize(), sh_gate.dequantize(), sh_up.dequantize()
    else:
        r_scale = (
            torch.tensor([[[0.2]]], dtype=_FP32)
            if mode == "scalar_global_routed"
            else torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=_FP32)
        )
        routed = Fp8Tensor(
            (torch.randn((num_routed, 2 * inter, hidden), generator=gen) * 1.5).to(_E4M3),
            r_scale,
            _BF16,
        )
        sh_gate = Fp8Tensor(
            (torch.randn((inter, hidden), generator=gen) * 1.5).to(_E4M3),
            torch.tensor(0.25, dtype=_FP32),
            _BF16,
        )
        sh_up = Fp8Tensor(
            (torch.randn((inter, hidden), generator=gen) * 1.5).to(_E4M3),
            torch.tensor([[0.75]], dtype=_FP32),
            _BF16,
        )
        ref_r, ref_g, ref_u = routed.dequantize(), sh_gate.dequantize(), sh_up.dequantize()

    expected = torch.cat([ref_r, torch.cat([ref_g, ref_u], dim=0).unsqueeze(0)], dim=0)

    # 1. Runtime torch.cat / torch.stack path.
    sh_gu_rt = torch.cat([sh_gate, sh_up], dim=0)
    fused_rt = torch.cat([routed, torch.stack([sh_gu_rt], dim=0)], dim=0)
    assert isinstance(fused_rt, Fp8Tensor)
    torch.testing.assert_close(fused_rt.dequantize(), expected, rtol=0, atol=0)

    # 2. Zero-I/O meta StoragePlan path (cat_plan -> stack_plan -> cat_plan).
    sh_gu_plan = Fp8Tensor.cat_plan((sh_gate.to("meta"), sh_up.to("meta")))
    sh_gu_pl = _apply_plan((sh_gate, sh_up), sh_gu_plan)
    stk_plan = Fp8Tensor.stack_plan((sh_gu_pl.to("meta"),))
    stk_pl = _apply_plan((sh_gu_pl,), stk_plan)
    fused_plan = Fp8Tensor.cat_plan((routed.to("meta"), stk_pl.to("meta")))
    fused_pl = _apply_plan((routed, stk_pl), fused_plan)
    torch.testing.assert_close(fused_pl.dequantize(), expected, rtol=0, atol=0)

    # Scalar Qwen 4 fusion stays compact (scale has 2 rows per slot, not 2*inter rows!).
    if mode in ("scalar_non_pow2", "scalar_global_routed"):
        assert fused_pl.scale.shape == (num_routed + 1, 2, 1)
        assert fused_pl.block_shape == (inter, hidden)


def test_fp8_mixed_scalar_stack_256row_sampling_and_align() -> None:
    gen = torch.Generator().manual_seed(71)
    # 1. Mistral-style N-expert stack with mixed scalar scale shapes (), (1,), (1, 1).
    experts = [
        Fp8Tensor((torch.randn((32, 64), generator=gen) * 1.5).to(_E4M3), sc, _BF16)
        for sc in (
            torch.tensor(0.2, dtype=_FP32),
            torch.tensor([0.4], dtype=_FP32),
            torch.tensor([[0.6]], dtype=_FP32),
        )
    ]
    stk_plan = Fp8Tensor.stack_plan(tuple(e.to("meta") for e in experts))
    stk_pl = _apply_plan(experts, stk_plan)
    stk_rt = torch.stack(experts, dim=0)
    expected_stk = torch.stack([e.dequantize() for e in experts], dim=0)
    torch.testing.assert_close(stk_pl.dequantize(), expected_stk, rtol=0, atol=0)
    torch.testing.assert_close(stk_rt.dequantize(), expected_stk, rtol=0, atol=0)

    # 2. 256-row sampling across 3-D tiled experts (slot_slice_plans -> misaligned narrow -> cat).
    w3, ref3 = _pack_blockwise((4, 200, 192), (128, 128), seed=72)
    slot_ws = [_apply_plan(w3, p) for p in w3.to("meta").slot_slice_plans()]
    ranges = ((10, 74), (100, 164), (130, 194), (50, 114))
    slices = [
        _apply_plan(sw, sw.to("meta").row_slice_plan(a, b))
        for sw, (a, b) in zip(slot_ws, ranges, strict=True)
    ]
    sampled_pl = _apply_plan(slices, Fp8Tensor.cat_plan(tuple(s.to("meta") for s in slices)))
    sampled_rt = torch.cat(slices, dim=0)
    expected_sample = torch.cat([ref3[i, a:b] for i, (a, b) in enumerate(ranges)], dim=0)
    torch.testing.assert_close(sampled_pl.dequantize(), expected_sample, rtol=0, atol=0)
    torch.testing.assert_close(sampled_rt.dequantize(), expected_sample, rtol=0, atol=0)

    # 3. align_storage_layout & align_storage_layout_plan (promotion + no-op + rejections).
    w_sc = Fp8Tensor(w3.qdata[0], torch.tensor(0.5, dtype=_FP32), _BF16)
    w_pr = Fp8Tensor(w3.qdata[0], torch.ones((200, 1), dtype=_FP32), _BF16)
    assert w3.align_storage_layout(w3) is w3
    assert w3.to("meta").align_storage_layout_plan(w3.to("meta")) is None
    # Same block_shape across 2-D and 3-D (different rows) is a no-op!
    w2_same, _ = _pack_blockwise((128, 192), (128, 128), seed=73)
    assert w2_same.to("meta").align_storage_layout_plan(w3.to("meta")) is None

    # Promote scalar -> tiled [128, 128] and tiled [128, 128] -> per-row (1, 128).
    aligned_sc = w_sc.align_storage_layout(w3)
    assert aligned_sc.scale.shape == (2, 2)
    torch.testing.assert_close(aligned_sc.dequantize(), w_sc.dequantize(), rtol=0, atol=0)
    plan_sc = w_sc.to("meta").align_storage_layout_plan(w3.to("meta"))
    assert plan_sc is not None
    torch.testing.assert_close(
        _apply_plan(w_sc, plan_sc).dequantize(), w_sc.dequantize(), rtol=0, atol=0
    )

    # Reject coarsening or incompatible column block_k.
    _err("cannot coarsen", partial(w_pr.align_storage_layout, w_sc))
    w_bk64, _ = _pack_blockwise((200, 192), (128, 64), seed=74)
    _err("block_k", partial(w_bk64.align_storage_layout, w3))
    _err(
        "column block_shape",
        partial(torch.cat, [w_bk64, w_sc.align_storage_layout(w3)]),
    )


def test_fp8_empty_shapes_plans_merges_and_alignment() -> None:
    # 1. Empty cols (scale_k == 0) across cat, stack, align (runtime + zero-I/O plan).
    w_c0 = Fp8Tensor(torch.empty((8, 0), dtype=_E4M3), torch.empty((1, 0)), _BF16, (128, 32))
    assert torch.cat([w_c0, w_c0], dim=0).shape == (16, 0)
    assert _apply_plan(
        (w_c0, w_c0), Fp8Tensor.cat_plan((w_c0.to("meta"), w_c0.to("meta")))
    ).shape == (
        16,
        0,
    )
    assert torch.stack([w_c0, w_c0], dim=0).shape == (2, 8, 0)
    assert _apply_plan(
        (w_c0, w_c0), Fp8Tensor.stack_plan((w_c0.to("meta"), w_c0.to("meta")))
    ).shape == (2, 8, 0)
    assert w_c0.align_storage_layout(w_c0) is w_c0
    assert w_c0.to("meta").align_storage_layout_plan(w_c0.to("meta")) is None

    # 2. Empty rows (scale_m == 0) across 2-D/3-D cat, stack (incl. mixed scalar), and align.
    w_r0_pr = Fp8Tensor(torch.empty((0, 64), dtype=_E4M3), torch.empty((0, 1)), _BF16)
    w_r0_sc = Fp8Tensor(torch.empty((0, 64), dtype=_E4M3), torch.ones(()), _BF16)
    w_r0_tl = Fp8Tensor(torch.empty((0, 64), dtype=_E4M3), torch.empty((0, 2)), _BF16, (128, 32))
    w3_r0 = Fp8Tensor(torch.empty((2, 0, 64), dtype=_E4M3), torch.empty((2, 0, 1)), _BF16)
    for w_pair in ((w_r0_pr, w_r0_pr), (w_r0_sc, w_r0_pr), (w_r0_tl, w_r0_tl)):
        assert torch.stack(list(w_pair), dim=0).shape == (2, 0, 64)
        p_stk = Fp8Tensor.stack_plan(tuple(x.to("meta") for x in w_pair))
        assert _apply_plan(w_pair, p_stk).shape == (2, 0, 64)
        assert w_pair[0].align_storage_layout(w_pair[0]) is w_pair[0]
        assert w_pair[0].to("meta").align_storage_layout_plan(w_pair[0].to("meta")) is None
    assert torch.cat([w3_r0, w3_r0], dim=0).shape == (4, 0, 64)
    assert _apply_plan(
        (w3_r0, w3_r0), Fp8Tensor.cat_plan((w3_r0.to("meta"), w3_r0.to("meta")))
    ).shape == (
        4,
        0,
        64,
    )

    # 3. Empty rows scalar aligned to col-blocked target + idempotence.
    t_cb = Fp8Tensor(torch.zeros((16, 64), dtype=_E4M3), torch.ones((1, 2)), _BF16)
    aligned_r0 = w_r0_sc.align_storage_layout(t_cb)
    assert aligned_r0.scale.shape == (0, 2)
    assert aligned_r0.align_storage_layout(t_cb) is aligned_r0
    p_r0 = w_r0_sc.to("meta").align_storage_layout_plan(t_cb.to("meta"))
    assert p_r0 is not None
    assert _apply_plan(w_r0_sc, p_r0).scale.shape == (0, 2)

    # 4. Empty slots (num_slots == 0) + empty col_slice_plan on inferred row-blocked & tail slice.
    w3_s0 = Fp8Tensor(torch.empty((0, 16, 64), dtype=_E4M3), torch.empty((0, 1, 1)), _BF16)
    w3_gs = Fp8Tensor(torch.zeros((3, 16, 64), dtype=_E4M3), torch.ones(()), _BF16)
    assert torch.cat([w3_s0, w3_s0], dim=0).shape == (0, 16, 64)
    _err("cannot coarsen", partial(w3_s0.align_storage_layout, w3_gs))
    _err("cannot coarsen", partial(w3_s0.to("meta").align_storage_layout_plan, w3_gs.to("meta")))

    w_rb = Fp8Tensor(torch.zeros((256, 64), dtype=_E4M3), torch.ones((2, 1)), _BF16)
    assert _apply_plan(w_rb, w_rb.to("meta").col_slice_plan(0, 0)).shape == (256, 0)
    w_c0_2t = Fp8Tensor(torch.empty((200, 0), dtype=_E4M3), torch.empty((2, 0)), _BF16, (128, 32))
    assert shard_quantized_weight(w_c0_2t, dim=0, start=64, length=86).shape == (86, 0)
    assert _apply_plan(w_c0_2t, w_c0_2t.to("meta").row_slice_plan(64, 150)).shape == (86, 0)
    w_cg, _ = _pack_blockwise((20, 50), (20, 32), seed=75)
    assert _apply_plan(w_cg, w_cg.to("meta").col_slice_plan(50, 50)).shape == (20, 0)
    assert _apply_plan(w_cg, w_cg.to("meta").row_slice_plan(20, 20)).shape == (0, 50)


def test_fp8_align_self_idempotence_refinement_and_edge_cases() -> None:
    # 1. Self-alignment is a strict no-op across inferred, explicit, single-tile, and narrow grids.
    self_cases = (
        Fp8Tensor(torch.zeros((16, 64), dtype=_E4M3), torch.ones(()), _BF16),
        Fp8Tensor(torch.zeros((3, 16, 64), dtype=_E4M3), torch.ones(()), _BF16),
        Fp8Tensor(torch.zeros((3, 16, 64), dtype=_E4M3), torch.ones((3,)), _BF16),
        Fp8Tensor(torch.zeros((16, 64), dtype=_E4M3), torch.ones((16,)), _BF16),
        Fp8Tensor(torch.zeros((16, 64), dtype=_E4M3), torch.ones((2, 2)), _BF16),
        Fp8Tensor(torch.zeros((16, 64), dtype=_E4M3), torch.ones((1, 2)), _BF16),
        Fp8Tensor(torch.zeros((16, 64), dtype=_E4M3), torch.ones((2, 1)), _BF16),
        Fp8Tensor(torch.zeros((3, 16, 64), dtype=_E4M3), torch.ones((3, 2, 2)), _BF16),
        Fp8Tensor(torch.zeros((128, 128), dtype=_E4M3), torch.ones((1, 1)), _BF16, (128, 128)),
        Fp8Tensor(torch.zeros((16, 64), dtype=_E4M3), torch.ones((16, 1)), _BF16, (1, 64)),
        Fp8Tensor(torch.zeros((256, 64), dtype=_E4M3), torch.ones((2, 1)), _BF16, (128, 128)),
    )
    for w in self_cases:
        assert w.align_storage_layout(w) is w
        assert w.to("meta").align_storage_layout_plan(w.to("meta")) is None

    # 2. Idempotence when rows < target.block_m, cross-shape same block_shape, 3-D<->2-D scalar.
    w_small = Fp8Tensor(torch.zeros((64, 192), dtype=_E4M3), torch.ones((1, 1)), _BF16)
    t_big = Fp8Tensor(torch.zeros((200, 192), dtype=_E4M3), torch.ones((2, 1)), _BF16, (128, 192))
    a1 = w_small.align_storage_layout(t_big)
    assert a1.align_storage_layout(t_big) is a1
    assert a1.to("meta").align_storage_layout_plan(t_big.to("meta")) is None

    w_bk = Fp8Tensor(torch.zeros((128, 128), dtype=_E4M3), torch.ones((1, 2)), _BF16, (128, 64))
    t_bk = Fp8Tensor(torch.zeros((128, 64), dtype=_E4M3), torch.ones((1, 1)), _BF16, (128, 64))
    assert w_bk.align_storage_layout(t_bk) is w_bk
    assert w_bk.to("meta").align_storage_layout_plan(t_bk.to("meta")) is None
    assert self_cases[1].align_storage_layout(self_cases[0]) is self_cases[1]
    assert self_cases[1].to("meta").align_storage_layout_plan(self_cases[0].to("meta")) is None
    # 3-D per-slot scalar aligned to 2-D scalar is a no-op; 3-D per-slot -> 3-D global rejects.
    assert self_cases[2].align_storage_layout(self_cases[0]) is self_cases[2]
    assert self_cases[2].to("meta").align_storage_layout_plan(self_cases[0].to("meta")) is None
    _err("cannot coarsen", partial(self_cases[2].align_storage_layout, self_cases[1]))

    # 3. Refinement bm: 128 -> 64 and 128 -> 1, plus misaligned 2-D tiled cat & output_dtype.
    w_128, ref_128 = _pack_blockwise((200, 192), (128, 128), seed=76)
    for t_bm in (64, 1):
        t_ref = _pack_blockwise((256, 192), (t_bm, 128), seed=77)[0]
        ref_rt = w_128.align_storage_layout(t_ref)
        ref_pl = _apply_plan(
            w_128,
            w_128.to("meta").align_storage_layout_plan(t_ref.to("meta")),  # type: ignore[arg-type]
        )
        assert ref_rt.block_shape == (t_bm, 128)
        assert ref_rt.align_storage_layout(t_ref) is ref_rt
        torch.testing.assert_close(ref_rt.dequantize(), ref_128, rtol=0, atol=0)
        torch.testing.assert_close(ref_pl.dequantize(), ref_128, rtol=0, atol=0)

    w_128b, ref_128b = _pack_blockwise((128, 192), (128, 128), seed=78)
    cat_mis_rt = torch.cat([w_128, w_128b], dim=0)
    cat_mis_pl = _apply_plan(
        (w_128, w_128b), Fp8Tensor.cat_plan((w_128.to("meta"), w_128b.to("meta")))
    )
    assert isinstance(cat_mis_rt, Fp8Tensor)
    assert cat_mis_rt.block_shape == (1, 128)
    torch.testing.assert_close(
        cat_mis_rt.dequantize(), torch.cat([ref_128, ref_128b]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        cat_mis_pl.dequantize(), torch.cat([ref_128, ref_128b]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        w_128.dequantize(output_dtype=_FP32),
        Fp8Tensor(w_128.qdata, w_128.scale, _FP32, w_128.block_shape).dequantize(),
        rtol=0,
        atol=0,
    )

    # 4. Reject unexpected cpu_slots and outer-strided 3-D slabs on zero-I/O plans.
    bad_cpu = {"scale": torch.ones((2, 2))}
    _err(
        "unexpected CPU slots", partial(w_128.to("meta").row_slice_plan, 0, 128, cpu_slots=bad_cpu)
    )
    _err(
        "unexpected CPU slots", partial(w_128.to("meta").col_slice_plan, 0, 128, cpu_slots=bad_cpu)
    )
    _err(
        "unexpected CPU slots",
        partial(
            Fp8Tensor.cat_plan, (w_128.to("meta"), w_128b.to("meta")), cpu_slots=(bad_cpu, None)
        ),
    )
    w3_slab_base, ref_slab = _pack_blockwise((3, 64, 128), (64, 64), seed=79)
    _err(
        "unexpected CPU slots", partial(w3_slab_base.to("meta").slot_slice_plans, cpu_slots=bad_cpu)
    )
    w3_slab = _strided_3d(w3_slab_base)
    _err("contiguous", w3_slab.slot_slice_plans)
    _err("contiguous", partial(Fp8Tensor.cat_plan, (w3_slab, w3_slab)))
    _err("contiguous", partial(w3_slab.align_storage_layout_plan, w3_slab))
    torch.testing.assert_close(w3_slab.dequantize(), ref_slab, rtol=0, atol=0)
    torch.testing.assert_close(w3_slab.transcode(torch.Tensor), ref_slab, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.cat([w3_slab, w3_slab], dim=0).dequantize(),
        torch.cat([ref_slab, ref_slab], dim=0),
        rtol=0,
        atol=0,
    )


def test_fp8_offset_meta_and_ownership_contracts() -> None:
    # Non-zero storage_offset inputs on shard (dim=0 misaligned + dim=1 strided), cat, stack, align.
    pad = 19
    base, ref = _pack_blockwise((200, 192), (128, 64), seed=80)
    q_buf = torch.empty((pad + base.qdata.numel() + pad,), dtype=base.qdata.dtype)
    s_buf = torch.empty((pad + base.scale.numel() + pad,), dtype=base.scale.dtype)
    q_buf[pad : pad + base.qdata.numel()].copy_(base.qdata.reshape(-1))
    s_buf[pad : pad + base.scale.numel()].copy_(base.scale.reshape(-1))
    off_w = Fp8Tensor(
        q_buf[pad : pad + base.qdata.numel()].view(base.qdata.shape),
        s_buf[pad : pad + base.scale.numel()].view(base.scale.shape),
        base.dtype,
        block_shape=base.block_shape,
    )
    torch.testing.assert_close(
        shard_quantized_weight(off_w, dim=0, start=64, length=100).dequantize(),
        ref[64:164],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        shard_quantized_weight(off_w, dim=1, start=64, length=64).dequantize(),
        ref[:, 64:128],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        torch.cat([off_w, off_w], dim=0).dequantize(), torch.cat([ref, ref]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        torch.stack([off_w, off_w], dim=0).dequantize(), torch.stack([ref, ref]), rtol=0, atol=0
    )

    # Meta runtime shard / cat / stack / align.
    wm = base.to("meta")
    assert shard_quantized_weight(wm, dim=0, start=64, length=100).shape == (100, 192)
    assert shard_quantized_weight(wm, dim=1, start=64, length=64).shape == (200, 64)
    assert torch.cat([wm, wm], dim=0).shape == (400, 192)
    assert torch.stack([wm, wm], dim=0).shape == (2, 200, 192)
    w_sc_m = Fp8Tensor(wm.qdata, torch.ones((), device="meta"), _BF16)
    assert w_sc_m.align_storage_layout(wm).scale.shape == (2, 3)

    # Storage ownership: shard with scale=None span and single-element cat([w]) must not alias.
    w_sc = Fp8Tensor(base.qdata, torch.tensor(0.5, dtype=_FP32), _BF16)
    sh = shard_quantized_weight(w_sc, dim=1, start=0, length=64)
    assert isinstance(sh, Fp8Tensor)
    assert sh.qdata.data_ptr() != w_sc.qdata.data_ptr()
    assert sh.scale.data_ptr() != w_sc.scale.data_ptr()
    cat1 = torch.cat([w_sc], dim=0)
    assert isinstance(cat1, Fp8Tensor)
    assert cat1.qdata.data_ptr() != w_sc.qdata.data_ptr()
    assert cat1.scale.data_ptr() != w_sc.scale.data_ptr()


def test_fp8_multichunk_cpu_dequantization() -> None:
    # 1. Multi-tile chunking (> 4M elements, step = 131_072 >= bm = 128) with varying scales.
    rows_mt = 132_000
    num_t = math.ceil(rows_mt / 128)
    q_mt = torch.empty((rows_mt, 32), dtype=_E4M3)
    q_mt[:, :16] = 1.5
    q_mt[:, 16:] = -2.0
    s_mt = torch.stack(
        [torch.linspace(0.25, 1.25, num_t), torch.linspace(1.5, 0.5, num_t)], dim=1
    ).to(_FP32)
    out_mt = Fp8Tensor(q_mt, s_mt, _BF16, block_shape=(128, 16)).dequantize()
    for r in (0, 127, 128, 131_071, 131_072, rows_mt - 1):
        t = r // 128
        torch.testing.assert_close(
            out_mt[r, :16], torch.full((16,), 1.5 * float(s_mt[t, 0]), dtype=_BF16), rtol=0, atol=0
        )
        torch.testing.assert_close(
            out_mt[r, 16:], torch.full((16,), -2.0 * float(s_mt[t, 1]), dtype=_BF16), rtol=0, atol=0
        )

    # 2. True sub-tile chunking: cols=40_000 -> raw_chunk_rows=104 < bm=128 -> step == 0 branch!
    rows_st, cols_st = 200, 40_000
    q_st = torch.full((rows_st, cols_st), 2.0).to(_E4M3)
    s_st = torch.tensor([[0.25, 0.75], [1.25, 0.5]], dtype=_FP32)
    out_st = Fp8Tensor(q_st, s_st, _BF16, block_shape=(128, 20_000)).dequantize()
    for r in (0, 103, 104, 127, 128, rows_st - 1):
        t = r // 128
        assert float(out_st[r, 0]) == 2.0 * float(s_st[t, 0])
        assert float(out_st[r, 20_000]) == 2.0 * float(s_st[t, 1])

    # 3. 3-D slot-batched CPU dequant (global scalar + per-slot partial-tail tiled scales).
    q_3d = torch.randn((5, 10, 32), dtype=_FP32).to(_E4M3)
    s_global = torch.tensor(0.5, dtype=_FP32)
    torch.testing.assert_close(
        Fp8Tensor(q_3d, s_global, _BF16).dequantize(),
        (q_3d.float() * s_global).to(_BF16),
        rtol=0,
        atol=0,
    )
    s_tiled = torch.linspace(0.25, 1.5, 5 * 3 * 2, dtype=_FP32).view(5, 3, 2)
    out_3d = Fp8Tensor(q_3d, s_tiled, _BF16, block_shape=(4, 16)).dequantize()
    ref_3d = (
        q_3d.float() * s_tiled.repeat_interleave(4, dim=1)[:, :10, :].repeat_interleave(16, dim=2)
    ).to(_BF16)
    torch.testing.assert_close(out_3d, ref_3d, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# GPU parity, kernel verification, CUDA Graph, 0 B scratch, exhaustive, compile
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_gpu
def test_fp8_gpu_parity_kernels_slab_gaps_and_cuda_graph() -> None:
    gen = torch.Generator().manual_seed(81)
    w_sc = Fp8Tensor(
        (torch.randn((17, 257), generator=gen) * 1.5).to(_E4M3).cuda(),
        torch.tensor(0.25, dtype=_FP32, device="cuda"),
        _BF16,
    )
    w_pr = Fp8Tensor(
        (torch.randn((19, 513), generator=gen) * 1.5).to(_E5M2).cuda(),
        torch.linspace(0.1, 0.9, 19, dtype=_BF16, device="cuda"),
        _FP16,
    )
    w_t2, _ = _pack_blockwise(
        (200, 192), (128, 128), scale_dtype=_FP16, logical_dtype=_BF16, device="cuda", seed=82
    )
    w_t3, _ = _pack_blockwise(
        (3, 150, 160), (64, 64), fp8_dtype=_E5M2, logical_dtype=_FP32, device="cuda", seed=83
    )
    w_t3_slab = _strided_3d(w_t3)  # NaN bytes in unused stride padding!
    w_ps3 = Fp8Tensor(
        (torch.randn((3, 11, 33), generator=gen) * 1.5).to(_E4M3).cuda(),
        torch.tensor([0.2, 0.5, 0.8], dtype=_FP32, device="cuda"),
        _BF16,
    )
    w_ps3_slab = _strided_3d(Fp8Tensor(w_ps3.qdata, w_ps3.scale.reshape(3, 1, 1), _BF16))
    w_pr3_slab = _strided_3d(
        Fp8Tensor(
            (torch.randn((3, 11, 33), generator=gen) * 1.5).to(_E5M2).cuda(),
            torch.linspace(0.1, 0.9, 33, dtype=_FP32, device="cuda").reshape(3, 11, 1),
            _BF16,
        )
    )
    w_1x1 = Fp8Tensor(
        torch.tensor([[1.5]], dtype=_E4M3, device="cuda"),
        torch.tensor(2.0, dtype=_FP32, device="cuda"),
        _FP32,
    )
    w_mt_np2, _ = _pack_blockwise(
        (5, 1537), (4, 48), fp8_dtype=_E4M3, logical_dtype=_BF16, device="cuda", seed=85
    )
    w_mt_p2, _ = _pack_blockwise(
        (5, 1537), (4, 128), fp8_dtype=_E5M2, logical_dtype=_BF16, device="cuda", seed=86
    )

    for w in (
        w_sc,
        w_pr,
        w_t2,
        w_t3,
        w_t3_slab,
        w_ps3,
        w_ps3_slab,
        w_pr3_slab,
        w_1x1,
        w_mt_np2,
        w_mt_p2,
    ):
        ref = w.to("cpu").dequantize()
        with capture_triton_launches() as launches:
            deq = w.dequantize()
        assert "fp8_dequantize_kernel" in launches, f"got {launches}"
        torch.testing.assert_close(deq.cpu(), ref, rtol=0, atol=0)

        out = w.empty_active(torch.Tensor, device="cuda")
        with capture_triton_launches() as tc_launches:
            w.transcode(out=out)
        assert "fp8_dequantize_kernel" in tc_launches
        torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)

    # output_dtype override on GPU.
    torch.testing.assert_close(
        w_t2.dequantize(output_dtype=_FP32).cpu(),
        w_t2.to("cpu").dequantize(output_dtype=_FP32),
        rtol=0,
        atol=0,
    )

    # CUDA Graph capture & replay (zero host syncs).
    for w in (w_t2, w_t3_slab):
        out = w.empty_active(torch.Tensor, device="cuda")
        w.transcode(out=out)
        torch.cuda.synchronize()
        out.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            w.transcode(out=out)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.cpu(), w.to("cpu").dequantize(), rtol=0, atol=0)

    # 3-D slot counts beyond 65,535 for per-slot and global-scalar scales (1-D flattened grid).
    q_big = (torch.randn((65_536, 1, 32), generator=gen) * 1.5).to(_E4M3).cuda()
    for s_big in (
        torch.linspace(0.25, 1.75, 65_536, dtype=_FP32, device="cuda"),
        torch.tensor(0.5, dtype=_FP32, device="cuda"),
    ):
        w_big = Fp8Tensor(q_big, s_big, _BF16)
        torch.testing.assert_close(
            w_big.dequantize().cpu(), w_big.to("cpu").dequantize(), rtol=0, atol=0
        )

    # Wide row exceeding 65,535 tiles (65,536 * 1024 = 67,108,864 cols) stays on 1-D gridDim.x.
    wide_cols = 65_536 * 1024
    q_wide = torch.full((1, wide_cols), 1.5, dtype=_E4M3, device="cuda")
    q_wide[0, 0] = -2.0
    q_wide[0, 65_535 * 1024] = 3.0
    q_wide[0, -1] = -4.0
    w_wide = Fp8Tensor(q_wide, torch.tensor(0.5, dtype=_FP32, device="cuda"), _BF16)
    out_wide = w_wide.transcode(torch.Tensor)
    sample_idx = torch.tensor([0, 1, 65_535 * 1024, wide_cols - 1], device="cuda")
    torch.testing.assert_close(
        out_wide[0, sample_idx].cpu(),
        torch.tensor([-1.0, 0.75, 1.5, -2.0], dtype=_BF16),
        rtol=0,
        atol=0,
    )
    del q_wide, w_wide, out_wide

    # 64-bit block_m >= 2**32 must not narrow to 0 in row-scale indexing.
    w_big_bm = Fp8Tensor(
        torch.full((2, 32), 2.0, dtype=_E4M3, device="cuda"),
        torch.tensor([[0.5, 1.5]], dtype=_FP32, device="cuda"),
        _BF16,
        block_shape=(2**32, 16),
    )
    torch.testing.assert_close(
        w_big_bm.dequantize().cpu(), w_big_bm.to("cpu").dequantize(), rtol=0, atol=0
    )


@pytest.mark.gpu
@_gpu
def test_fp8_gpu_empty_and_finiteness() -> None:
    for q, s, bs in (
        (torch.empty((0, 64), dtype=_E4M3, device="cuda"), torch.ones((), device="cuda"), None),
        (
            torch.empty((8, 0), dtype=_E5M2, device="cuda"),
            torch.empty((1, 0), device="cuda"),
            (128, 32),
        ),
        (
            torch.empty((0, 8, 64), dtype=_E4M3, device="cuda"),
            torch.empty((0, 1, 1), device="cuda"),
            None,
        ),
    ):
        w = Fp8Tensor(q, s, _BF16, block_shape=bs)
        assert w.dequantize().shape == q.shape
        out = w.empty_active(torch.Tensor, device="cuda")
        assert w.transcode(out=out) is out

    q_gpu = torch.full((4, 32), 400.0, device="cuda").to(_E4M3)
    w_nan_s = Fp8Tensor(q_gpu, torch.tensor(float("nan"), dtype=_FP32, device="cuda"), _FP32)
    _err("scale contains non-finite", w_nan_s.dequantize)
    assert torch.isnan(w_nan_s.transcode(torch.Tensor)).all()

    w_ovf = Fp8Tensor(q_gpu, torch.tensor(1000.0, dtype=_FP32, device="cuda"), _FP16)
    _err("non-finite values", w_ovf.dequantize)
    assert torch.isinf(w_ovf.transcode(torch.Tensor)).all()

    q_nan = q_gpu.clone()
    q_nan[1, 3] = float("nan")
    q_inf = torch.zeros((4, 32), dtype=_E5M2, device="cuda")
    q_inf[0, 5] = float("inf")
    for bad_q in (q_nan, q_inf):
        _err(
            "non-finite",
            Fp8Tensor(bad_q, torch.tensor(0.0, dtype=_FP32, device="cuda"), _FP32).dequantize,
        )


@pytest.mark.gpu
@_gpu
def test_fp8_gpu_zero_scratch_exhaustive_and_guard_regions() -> None:
    # 0 B GPU scratch on large 2-D and 3-D weights.
    for weight in (
        Fp8Tensor(
            torch.zeros((8192, 4096), dtype=_E4M3, device="cuda"),
            torch.ones((64, 32), dtype=_FP32, device="cuda"),
            _BF16,
            block_shape=(128, 128),
        ),
        Fp8Tensor(
            torch.zeros((16, 1024, 1024), dtype=_E5M2, device="cuda"),
            torch.ones((16, 8, 8), dtype=_BF16, device="cuda"),
            _BF16,
            block_shape=(128, 128),
        ),
    ):
        out = weight.empty_active(torch.Tensor, device="cuda")
        weight.transcode(out=out)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        weight.transcode(out=out)
        torch.cuda.synchronize()
        assert torch.cuda.max_memory_allocated() - before == 0
        del weight, out
        torch.cuda.empty_cache()

    # Exhaustive 256 byte values for E4M3FN and E5M2 on GPU.
    for fp8_dt in (_E4M3, _E5M2):
        all_b = torch.arange(256, dtype=torch.uint8).view(fp8_dt).reshape(1, 256)
        out8 = (
            Fp8Tensor(all_b.cuda(), torch.tensor(0.5, dtype=_FP32, device="cuda"), _FP32)
            .transcode(torch.Tensor)
            .cpu()
        )
        ref8 = all_b.float() * 0.5
        assert torch.equal(torch.isnan(out8), torch.isnan(ref8))
        non_nan = ~torch.isnan(ref8)
        assert torch.equal(out8[non_nan].view(torch.int32), ref8[non_nan].view(torch.int32))

    # Non-zero storage_offset inputs + untouched guard regions.
    pad = 37
    base, ref = _pack_blockwise((13, 192), (8, 64), device="cuda", seed=84)
    q_buf = torch.empty((pad + base.qdata.numel() + pad,), dtype=base.qdata.dtype, device="cuda")
    s_buf = torch.empty((pad + base.scale.numel() + pad,), dtype=base.scale.dtype, device="cuda")
    q_buf[pad : pad + base.qdata.numel()].copy_(base.qdata.reshape(-1))
    s_buf[pad : pad + base.scale.numel()].copy_(base.scale.reshape(-1))
    off_w = Fp8Tensor(
        q_buf[pad : pad + base.qdata.numel()].view(base.qdata.shape),
        s_buf[pad : pad + base.scale.numel()].view(base.scale.shape),
        base.dtype,
        block_shape=base.block_shape,
    )
    out_guard = torch.full((pad + base.numel() + pad,), 42.5, dtype=base.dtype, device="cuda")
    out_slice = out_guard[pad : pad + base.numel()].view(base.shape)
    off_w.transcode(out=out_slice)
    torch.testing.assert_close(out_slice.cpu(), ref, rtol=0, atol=0)
    assert (out_guard[:pad] == 42.5).all()
    assert (out_guard[pad + base.numel() :] == 42.5).all()


@pytest.mark.gpu
@_gpu
def test_fp8_gpu_compile_fullgraph_dynamic() -> None:
    def _tc_fn(weight: QuantizedWeight, buf: torch.Tensor) -> None:
        weight.transcode(out=buf)

    def _dq_fn(weight: QuantizedWeight) -> torch.Tensor:
        return weight.dequantize()

    def _unsq_fn(weight: Fp8Tensor) -> torch.Tensor:
        return weight.unsqueeze(0).dequantize()

    gen = torch.Generator().manual_seed(91)
    pairs: tuple[tuple[Fp8Tensor, Fp8Tensor], ...] = (
        (
            Fp8Tensor(
                (torch.randn((16, 96), generator=gen) * 1.5).to(_E4M3).cuda(),
                torch.tensor(0.25, dtype=_FP32, device="cuda"),
                _BF16,
            ),
            Fp8Tensor(
                (torch.randn((24, 160), generator=gen) * 1.5).to(_E4M3).cuda(),
                torch.tensor(0.5, dtype=_FP32, device="cuda"),
                _BF16,
            ),
        ),
        (
            Fp8Tensor(
                (torch.randn((16, 96), generator=gen) * 1.5).to(_E5M2).cuda(),
                torch.linspace(0.1, 0.9, 16, dtype=_FP32, device="cuda"),
                _BF16,
            ),
            Fp8Tensor(
                (torch.randn((24, 160), generator=gen) * 1.5).to(_E5M2).cuda(),
                torch.linspace(0.2, 0.8, 24, dtype=_FP32, device="cuda"),
                _BF16,
            ),
        ),
        (
            Fp8Tensor(
                (torch.randn((3, 16, 96), generator=gen) * 1.5).to(_E4M3).cuda(),
                torch.tensor([0.2, 0.5, 0.8], dtype=_FP32, device="cuda"),
                _BF16,
            ),
            Fp8Tensor(
                (torch.randn((4, 24, 160), generator=gen) * 1.5).to(_E4M3).cuda(),
                torch.tensor([0.3, 0.4, 0.6, 0.9], dtype=_FP32, device="cuda"),
                _BF16,
            ),
        ),
        (
            Fp8Tensor(
                (torch.randn((3, 16, 96), generator=gen) * 1.5).to(_E5M2).cuda(),
                torch.linspace(0.1, 0.9, 48, dtype=_FP32, device="cuda").reshape(3, 16),
                _BF16,
            ),
            Fp8Tensor(
                (torch.randn((4, 24, 160), generator=gen) * 1.5).to(_E5M2).cuda(),
                torch.linspace(0.2, 0.8, 96, dtype=_FP32, device="cuda").reshape(4, 24),
                _BF16,
            ),
        ),
        (
            Fp8Tensor(
                (torch.randn((16, 64), generator=gen) * 1.5).to(_E4M3).cuda(),
                torch.linspace(0.2, 0.8, 2, dtype=_FP32, device="cuda").reshape(1, 2),
                _BF16,
            ),
            Fp8Tensor(
                (torch.randn((24, 96), generator=gen) * 1.5).to(_E4M3).cuda(),
                torch.linspace(0.2, 0.8, 3, dtype=_FP32, device="cuda").reshape(1, 3),
                _BF16,
            ),
        ),
        (
            _pack_blockwise((200, 260), (128, 128), device="cuda", seed=92)[0],
            _pack_blockwise((300, 400), (128, 128), device="cuda", seed=93)[0],
        ),
        (
            _pack_blockwise(
                (256, 256), (128, 128), device="cuda", explicit_block_shape=False, seed=96
            )[0],
            _pack_blockwise(
                (384, 384), (128, 128), device="cuda", explicit_block_shape=False, seed=97
            )[0],
        ),
        (
            _strided_3d(_pack_blockwise((5, 100, 150), (64, 64), device="cuda", seed=94)[0]),
            _strided_3d(_pack_blockwise((4, 200, 260), (64, 64), device="cuda", seed=95)[0]),
        ),
    )
    try:
        for pair in pairs:
            torch.compiler.reset()
            tc_ctr = CompileCounterWithBackend("inductor")
            tc_fn = torch.compile(_tc_fn, backend=tc_ctr, fullgraph=True, dynamic=True)
            dq_ctr = CompileCounterWithBackend("inductor")
            dq_fn = torch.compile(_dq_fn, backend=dq_ctr, fullgraph=True, dynamic=True)
            for w in pair:
                ref = w.to("cpu").dequantize()
                buf = w.empty_active(torch.Tensor, device="cuda")
                tc_fn(w, buf)
                torch.testing.assert_close(buf.cpu(), ref, rtol=0, atol=0)
                torch.testing.assert_close(dq_fn(w).cpu(), ref, rtol=0, atol=0)
            assert tc_ctr.frame_count == 1
            assert dq_ctr.frame_count == 1

        # Transposed & unsqueeze(0) dequantize compile across two shapes in 1 frame.
        for idx in (0, 1, 5, 6):
            torch.compiler.reset()
            t_ctr = CompileCounterWithBackend("inductor")
            t_fn = torch.compile(_dq_fn, backend=t_ctr, fullgraph=True, dynamic=True)
            u_ctr = CompileCounterWithBackend("inductor")
            u_fn = torch.compile(_unsq_fn, backend=u_ctr, fullgraph=True, dynamic=True)
            for w in pairs[idx]:
                torch.testing.assert_close(
                    t_fn(w.t()).cpu(), w.t().to("cpu").dequantize(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    u_fn(w).cpu(), w.unsqueeze(0).to("cpu").dequantize(), rtol=0, atol=0
                )
            assert t_ctr.frame_count == 1
            assert u_ctr.frame_count == 1
    finally:
        torch.compiler.reset()

    # Load-time GPU cat/stack/align/shard parity (executed from StoragePlan).
    a, ref_a = _pack_blockwise((200, 192), (128, 128), device="cuda", seed=101)
    b, ref_b = _pack_blockwise((200, 192), (128, 128), device="cuda", seed=102)
    sc = Fp8Tensor(a.qdata, torch.tensor(0.25, dtype=_FP32, device="cuda"), _BF16)
    torch.testing.assert_close(
        torch.cat([a, b], dim=0).dequantize().cpu(), torch.cat([ref_a, ref_b]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        torch.stack([a, b], dim=0).dequantize().cpu(), torch.stack([ref_a, ref_b]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        sc.align_storage_layout(a).dequantize().cpu(), sc.dequantize().cpu(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        shard_quantized_weight(a, dim=0, start=64, length=100).dequantize().cpu(),
        ref_a[64:164],
        rtol=0,
        atol=0,
    )


@pytest.mark.gpu
@_gpu
def test_fp8_gpu_compile_inferred_block_aot_cache_safety() -> None:
    def _tc_fn(weight: QuantizedWeight, buf: torch.Tensor) -> None:
        weight.transcode(out=buf)

    def _dq_fn(weight: QuantizedWeight) -> torch.Tensor:
        return weight.dequantize()

    # Changing inferred (bm, bk) with block_shape=None must NOT collide in AOT persistent cache.
    inferred_cache_pairs = (
        (
            _pack_blockwise(
                (16, 64), (16, 32), device="cuda", explicit_block_shape=False, seed=111
            )[0],
            _pack_blockwise(
                (24, 128), (24, 64), device="cuda", explicit_block_shape=False, seed=112
            )[0],
        ),
        (
            _pack_blockwise(
                (256, 64), (128, 64), device="cuda", explicit_block_shape=False, seed=113
            )[0],
            _pack_blockwise(
                (256, 64), (64, 64), device="cuda", explicit_block_shape=False, seed=114
            )[0],
        ),
        (
            _pack_blockwise(
                (256, 512), (128, 128), device="cuda", explicit_block_shape=False, seed=115
            )[0],
            _pack_blockwise(
                (256, 512), (64, 128), device="cuda", explicit_block_shape=False, seed=116
            )[0],
        ),
    )
    try:
        for w_a, w_b in inferred_cache_pairs:
            assert w_a._stable_hash_for_caching() != w_b._stable_hash_for_caching()
            torch.compiler.reset()
            dq_ctr = CompileCounterWithBackend("inductor")
            dq_fn = torch.compile(_dq_fn, backend=dq_ctr, fullgraph=True, dynamic=True)
            tc_ctr = CompileCounterWithBackend("inductor")
            tc_fn = torch.compile(_tc_fn, backend=tc_ctr, fullgraph=True, dynamic=True)
            for w in (w_a, w_b):
                ref = w.to("cpu").dequantize()
                buf = w.empty_active(torch.Tensor, device="cuda")
                torch.testing.assert_close(dq_fn(w).cpu(), ref, rtol=0, atol=0)
                tc_fn(w, buf)
                torch.testing.assert_close(buf.cpu(), ref, rtol=0, atol=0)
            assert dq_ctr.frame_count == 2
            assert tc_ctr.frame_count == 2
    finally:
        torch.compiler.reset()


@pytest.mark.gpu
@_gpu
def test_fp8_gpu_unsupported_arch_and_driver_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w_chk, _ = _pack_blockwise((96, 96), (128, 128), device="cuda", seed=98)
    if getattr(torch.version, "hip", None) is not None:
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev=None: SimpleNamespace(gcnArchName="gfx1100"),
        )
    else:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (9, 0))
    sentinel = torch.full(w_chk.shape, 7.5, dtype=w_chk.dtype, device="cuda")
    _err("supported CUDA/ROCm GPU", partial(w_chk.transcode, out=sentinel))
    assert (sentinel == 7.5).all()
    _err("supported CUDA/ROCm GPU", w_chk.dequantize)
    monkeypatch.undo()

    monkeypatch.setattr(triton.runtime, "driver", None)
    sentinel = torch.full(w_chk.shape, 3.25, dtype=w_chk.dtype, device="cuda")
    _err("supported Triton accelerator", partial(w_chk.transcode, out=sentinel))
    assert (sentinel == 3.25).all()
    _err("supported Triton accelerator", w_chk.dequantize)
