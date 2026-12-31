"""CPU, FakeTensor, meta dispatch, validation, reference, and schedule-policy tests for MoE."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any, Literal

import pytest
import torch
from _accelerators import forbid_triton_driver
from torch._dynamo.testing import CompileCounter
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.nn import functional as F  # noqa: N812

from piper_kernels._input_activations import (
    pack_activation_op_params,
    validate_activation_op_args,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import DispatchThreshold, WaveSchedule
from piper_kernels._validation import tensors_may_overlap
from piper_kernels.ops import Activation, PreparedActivation, moe_ffn, prepare_input
from piper_kernels.ops._moe import contracts as moe_contracts
from piper_kernels.ops._moe import reference as moe_reference
from piper_kernels.ops._moe._amd import backend as amd_backend
from piper_kernels.ops._moe._amd import tuning as amd_tuning
from piper_kernels.ops._moe._nvidia import backend as nv_backend
from piper_kernels.ops._moe._nvidia import tuning as nv_tuning
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor, QuantizedWeight

from ._helpers import (
    REQUIRE_MOE_GPU,
    ActivationKind,
    MoEFixture,
    MoEFormat,
    assert_matches_reference,
    call_moe,
    independent_moe_oracle,
    make_dense_weights,
    make_moe_weights,
    make_trellis_moe_weights,
    prep_moe,
    reference_for_weights,
    wrap_in_interleaved_slab,
)

_BF16 = torch.bfloat16
_FP16 = torch.float16
_FP32 = torch.float32
_INT64 = torch.int64


def _raises(exc: Any, match: str | None, fn: Callable[..., Any], *a: Any, **kw: Any) -> None:
    with pytest.raises(exc, match=match):
        fn(*a, **kw)


def _meta(shape: tuple[int, ...], dtype: torch.dtype = _BF16) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device="meta")


def _int8_weights(
    slots: int = 2,
    hidden: int = 64,
    inter: int = 64,
    *,
    gs: int = 64,
    dtype: torch.dtype = _BF16,
    device: str = "cpu",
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


def _trellis_weights(
    slots: int = 2,
    hidden: int = 128,
    inter: int = 128,
    *,
    gs: int = 64,
    dtype: torch.dtype = _BF16,
    seed: int = 154,
    **kw: Any,
) -> MoEFixture:
    return make_trellis_moe_weights(
        slots, hidden, inter, group_size=gs, dtype=dtype, seed=seed, **kw
    )


def _trellis_with_overrides(weights: MoEFixture, **overrides: Any) -> MoEFixture:
    assert weights.gate_up_scale is not None
    assert weights.down_scale is not None
    fields: dict[str, Any] = {
        "gate_up_block_scales": weights.gate_up_block_scales,
        "down_block_scales": weights.down_block_scales,
        "gate_up_row_offsets": weights.gate_up_row_offsets,
        "down_row_offsets": weights.down_row_offsets,
        "gate_up_slot_offsets": weights.gate_up_slot_offsets,
        "down_slot_offsets": weights.down_slot_offsets,
        **overrides,
    }
    return MoEFixture.from_quantized(
        weights.gate_up_qdata,
        weights.gate_up_scale,
        weights.down_qdata,
        weights.down_scale,
        logical_dtype=weights.logical_dtype,
        group_size=weights.group_size,
        gate_up_block_size=weights.gate_up_block_size,
        down_block_size=weights.down_block_size,
        **fields,
    )


def _to_fake_weight(fake_mode: FakeTensorMode, weight: torch.Tensor, device: str) -> torch.Tensor:
    if isinstance(weight, QuantizedWeight):
        tensors, metadata = weight.as_storage()
        return type(weight).from_storage(
            {k: fake_mode.from_tensor(v).to(device) for k, v in tensors.items()}, metadata
        )
    return fake_mode.from_tensor(weight).to(device)


def _to_fake_fixture(fake_mode: FakeTensorMode, weights: MoEFixture, device: str) -> MoEFixture:
    return replace(
        weights,
        gate_up=_to_fake_weight(fake_mode, weights.gate_up, device),
        down=_to_fake_weight(fake_mode, weights.down, device),
    )


def _meta_int8_fixture(
    slots: int, hidden: int, inter: int, dtype: torch.dtype = _BF16
) -> MoEFixture:
    return MoEFixture.from_quantized(
        _meta((slots, 2 * inter, hidden), torch.int8),
        _meta((slots, 2 * inter), _FP32),
        _meta((slots, hidden, inter), torch.int8),
        _meta((slots, hidden), _FP32),
        logical_dtype=dtype,
        group_size=64,
    )


def _moe_op(
    x: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    w: MoEFixture,
    *,
    out: torch.Tensor | None = None,
    gate_up_scale: torch.Tensor | None = None,
    **kw: Any,
) -> torch.Tensor:
    op_kw: dict[str, Any] = {
        "group_size": w.group_size,
        "activation": kw.pop("activation", w.activation_fn),
        "up_first": kw.pop("up_first", w.up_first),
    }
    if w.weight_format == "convrot_trellis":
        op_kw.update(
            gate_up_block_scales=w.gate_up_block_scales,
            down_block_scales=w.down_block_scales,
            gate_up_row_offsets=w.gate_up_row_offsets,
            down_row_offsets=w.down_row_offsets,
            gate_up_slot_offsets=w.gate_up_slot_offsets,
            down_slot_offsets=w.down_slot_offsets,
            gate_up_block_size=w.gate_up_block_size,
            down_block_size=w.down_block_size,
        )
    op_kw.update(kw)
    gu_sc = w.gate_up_scale if gate_up_scale is None else gate_up_scale
    args = (x, ids, wts, w.gate_up_qdata, gu_sc, w.down_qdata, w.down_scale)
    return (
        torch.ops.piper_kernels.moe_ffn_(*args, out, **op_kw)
        if out is not None
        else torch.ops.piper_kernels.moe_ffn(*args, **op_kw)
    )


def _make_prepared(
    *,
    fmt: Literal["unquantized", "convrot_int8"] = "convrot_int8",
    data: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    dtype: torch.dtype = _BF16,
    gs: int = 64,
    features: int = 128,
) -> PreparedActivation:
    return PreparedActivation(
        format=fmt,
        data=torch.zeros((1, features), dtype=torch.int8) if data is None else data,
        scale=scale,
        logical_dtype=dtype,
        leading_shape=(1,),
        in_features=features,
        group_size=gs,
    )


def test_zero_copy_from_quantized_and_stride0_slot_slabs() -> None:
    w = _int8_weights(4, 128, 192, seed=74)
    assert (w.weight_format, w.num_slots, w.hidden_size, w.intermediate_size) == (
        "convrot_int8",
        4,
        128,
        192,
    )
    assert w.gate_up_scale is not None
    assert w.down_scale is not None
    wrapped = MoEFixture.from_quantized(
        w.gate_up_qdata,
        w.gate_up_scale.unsqueeze(-1),
        w.down_qdata,
        w.down_scale.unsqueeze(-1),
        logical_dtype=w.logical_dtype,
        group_size=w.group_size,
        activation_fn=w.activation_fn,
        up_first=w.up_first,
    )
    assert wrapped.weight_format == "convrot_int8"
    assert wrapped.gate_up_scale is not None
    assert wrapped.down_scale is not None
    for got, orig in (
        (wrapped.gate_up_qdata, w.gate_up_qdata),
        (wrapped.gate_up_scale, w.gate_up_scale),
        (wrapped.down_qdata, w.down_qdata),
        (wrapped.down_scale, w.down_scale),
    ):
        assert got.data_ptr() == orig.data_ptr()

    num_slots, hidden, inter = 4, 128, 64
    gu_hp, dn_hp = make_dense_weights(num_slots, hidden, inter, dtype=_BF16, seed=1401)
    int8_w = MoEFixture.from_hp(gu_hp, dn_hp, weight_format="convrot_int8", group_size=64)
    tr_w = _trellis_weights(
        num_slots, hidden, inter, up_block_size=64, down_block_size=64, seed=1403
    )

    slab_i8, w_i8 = wrap_in_interleaved_slab(int8_w)
    ptr_i8 = slab_i8.untyped_storage().data_ptr()
    assert w_i8.gate_up_qdata.untyped_storage().data_ptr() == ptr_i8
    assert w_i8.down_qdata.untyped_storage().data_ptr() == ptr_i8
    assert w_i8.weight_format == "convrot_int8"
    assert w_i8.gate_up_qdata.stride(0) > int8_w.gate_up_qdata[0].numel()
    assert w_i8.down_qdata.stride(0) > int8_w.down_qdata[0].numel()
    assert not w_i8.gate_up_qdata.is_contiguous()

    slab_tr, w_tr = wrap_in_interleaved_slab(tr_w)
    ptr_tr = slab_tr.untyped_storage().data_ptr()
    assert isinstance(w_tr.gate_up, ConvRotTrellisTensor)
    assert isinstance(tr_w.gate_up, ConvRotTrellisTensor)
    assert w_tr.gate_up.row_offsets is not None
    assert w_tr.gate_up.slot_offsets is not None
    assert w_tr.down_slot_offsets is not None
    for buf in (
        w_tr.gate_up_qdata,
        w_tr.down_qdata,
        w_tr.gate_up.block_scales,
        w_tr.gate_up.row_offsets,
    ):
        assert buf.untyped_storage().data_ptr() == ptr_tr
    assert (w_tr.gate_up_qdata.ndim, w_tr.down_qdata.ndim, w_tr.weight_format) == (
        1,
        1,
        "convrot_trellis",
    )
    assert w_tr.gate_up.block_scales.stride(0) > tr_w.gate_up.block_scales[0].numel()
    assert not w_tr.gate_up.block_scales.is_contiguous()
    assert not w_tr.gate_up.row_offsets.is_contiguous()
    assert torch.equal(
        w_tr.gate_up.slot_offsets[1:] - w_tr.gate_up.slot_offsets[:-1],
        torch.full((num_slots - 1,), slab_tr.stride(0), dtype=_INT64),
    )

    assert int8_w.gate_up_scale is not None
    overlap_q = int8_w.gate_up_qdata.as_strided(
        int8_w.gate_up_qdata.shape, (int8_w.gate_up_qdata[0].numel() - 1, hidden, 1)
    )
    bad_inner = torch.randint(
        -127, 128, (num_slots, hidden, 2 * inter), dtype=torch.int8
    ).transpose(1, 2)
    for bad_q in (overlap_q, bad_inner):
        with pytest.raises(ValueError, match="contiguous per slot"):
            ConvRotInt8Tensor.from_storage(
                {"qdata": bad_q, "scale": int8_w.gate_up_scale.unsqueeze(-1)},
                {"group_size": 64, "dtype": _BF16},
            )
    assert tr_w.gate_up.slot_offsets is not None
    assert tr_w.gate_up.row_offsets is not None
    strided_so = torch.zeros((num_slots * 2,), dtype=_INT64)[::2]
    strided_so.copy_(tr_w.gate_up.slot_offsets)
    with pytest.raises(ValueError, match="contiguous"):
        ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": tr_w.gate_up_qdata,
                "block_scales": tr_w.gate_up.block_scales,
                "scale": tr_w.gate_up.scale,
                "row_offsets": tr_w.gate_up.row_offsets,
                "slot_offsets": strided_so,
            },
            {"block_size": tr_w.gate_up_block_size, "group_size": 64, "dtype": _BF16},
        )

    _, meta_w = wrap_in_interleaved_slab(_meta_int8_fixture(num_slots, hidden, inter))
    meta_out = call_moe(_meta((3, hidden)), meta_w, _meta((3, 2), _INT64), _meta((3, 2)))
    assert (meta_out.shape, meta_out.device.type) == ((3, hidden), "meta")


def test_validation_non_mutation_and_autograd_guards() -> None:
    torch.manual_seed(22)
    int8_w = _int8_weights(3, 128, 128, seed=21)
    tr_fp16 = _trellis_weights(3, 128, 128, dtype=_FP16, seed=22)
    tr_bf16 = _trellis_weights(2, 128, 128, seed=154)
    x = torch.randn((1, 128), dtype=_BF16)
    ids = torch.tensor([[0, 1]], dtype=_INT64)
    wts = torch.tensor([[0.6, 0.4]], dtype=_BF16)
    out = torch.full((1, 128), -0.0, dtype=_BF16)
    before_bits = out.view(torch.uint16).clone()

    for bad_out, acc in (
        (None, True),
        (torch.empty((1, 128), dtype=_FP32), False),
        (torch.empty((1, 256), dtype=_BF16)[:, ::2], False),
    ):
        with pytest.raises(ValueError, match="out tensor"):
            call_moe(x, int8_w, ids, wts, out=bad_out, accumulate=acc)

    sc = torch.ones((1,), dtype=_FP32)
    z_f32 = torch.zeros((1, 128), dtype=_FP32)
    noncontig_i8 = torch.zeros((1, 256), dtype=torch.int8)[:, ::2]
    unq_fp16 = _make_prepared(
        fmt="unquantized", data=torch.zeros((1, 128), dtype=_FP16), dtype=_FP16, gs=0
    )
    unq_bf16 = _make_prepared(fmt="unquantized", data=torch.zeros((1, 128), dtype=_BF16), gs=0)
    for bad_prep, target_w, w_wts, target_out in (
        (_make_prepared(data=z_f32, scale=sc), int8_w, wts, out),
        (_make_prepared(data=noncontig_i8, scale=sc), int8_w, wts, out),
        (_make_prepared(scale=None), int8_w, wts, out),
        (unq_fp16, tr_fp16, wts.to(_FP16), None),
        (_make_prepared(scale=None), tr_bf16, wts, out),
        (_make_prepared(data=z_f32, scale=sc), tr_bf16, wts, out),
        (unq_bf16, tr_bf16, wts, out),
        (_make_prepared(scale=sc, gs=16), tr_bf16, wts, out),
    ):
        with pytest.raises(ValueError, match=r"(PreparedActivation|scale must be None)"):
            call_moe(
                bad_prep, target_w, ids, w_wts, out=target_out, accumulate=target_out is not None
            )
        assert torch.equal(out.view(torch.uint16), before_bits)

    assert torch.equal(
        reference_for_weights(x, tr_bf16, ids, wts, prepared=_make_prepared(scale=sc)),
        torch.zeros_like(x),
    )

    assert tr_bf16.gate_up_scale is not None
    with torch.enable_grad():
        x_g = x.clone().requires_grad_(True)
        wts_g = wts.clone().requires_grad_(True)
        sc_g = tr_bf16.gate_up_scale.clone().requires_grad_(True)
        prep_g = _make_prepared(
            scale=torch.ones((1,), dtype=_FP32, requires_grad=True), dtype=_FP16
        )
        out_g = torch.zeros((1, 128), dtype=_BF16, requires_grad=True)
        for match, fn in (
            ("gradients", lambda: call_moe(x_g, int8_w, ids, wts, out=out, accumulate=True)),
            ("gradients", lambda: call_moe(x, int8_w, ids, wts_g, out=out, accumulate=True)),
            ("autograd", lambda: call_moe(prep_g, tr_fp16, ids, wts.to(_FP16))),
            ("gradients", lambda: call_moe(x, int8_w, ids, wts, out=out_g, accumulate=True)),
            ("autograd", lambda: _moe_op(x, ids, wts, tr_bf16, gate_up_scale=sc_g)),
            ("gradients", lambda: _moe_op(x_g, ids, wts, tr_bf16)),
        ):
            _raises(RuntimeError, match, fn)
        grad_out = torch.ones_like(x, requires_grad=True)
        with pytest.raises(RuntimeError, match="gradients"):
            _moe_op(x, ids, wts, tr_bf16, out=grad_out)
        assert torch.equal(grad_out, torch.ones_like(grad_out))
        assert grad_out._version == 0
    assert torch.equal(out.view(torch.uint16), before_bits)


def test_rejected_inplace_version_inference_mode_and_direct_ops() -> None:
    torch.manual_seed(22)
    int8_w = _int8_weights(3, 128, 128, seed=21)
    x = torch.randn((1, 128), dtype=_BF16)
    ids = torch.tensor([[0, 1]], dtype=_INT64)
    wts = torch.tensor([[0.6, 0.4]], dtype=_BF16)
    assert int8_w.gate_up_scale is not None
    alias_out = int8_w.gate_up_scale[0, :64].view(_BF16).view(1, 128)

    for ctx_factory in (torch.enable_grad, torch.no_grad, torch.inference_mode):
        tracked_out = torch.ones((1, 128), dtype=_BF16)
        grad_leaf = torch.ones((1, 128), dtype=_BF16, requires_grad=True)
        saved = (grad_leaf * tracked_out).sum()
        with ctx_factory(), pytest.raises(ValueError, match="topk_ids"):
            call_moe(x, int8_w, ids.float(), wts, out=tracked_out, accumulate=True)
        assert tracked_out._version == 0
        saved.backward()
        assert grad_leaf.grad is not None

        alias_before, alias_ver = alias_out.clone(), alias_out._version
        with ctx_factory(), pytest.raises(ValueError, match="alias"):
            call_moe(x, int8_w, ids, wts, out=alias_out)
        assert alias_out._version == alias_ver
        assert torch.equal(alias_out, alias_before)

    normal_out = torch.full_like(x, 3.0)
    normal_before, ver_before = normal_out.clone(), normal_out._version
    for ctx_factory in (torch.no_grad, torch.inference_mode):
        with (
            ctx_factory(),
            pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"),
        ):
            call_moe(x, int8_w, ids, wts, out=normal_out)
        assert normal_out._version == ver_before
        assert torch.equal(normal_out, normal_before)

    tr_w = _trellis_weights(2, 64, 64, gs=16, dtype=_FP16, seed=130)
    x_f16 = torch.randn((1, 64), dtype=_FP16)
    wts_f16 = torch.tensor([[0.6, 0.4]], dtype=_FP16)
    with torch.inference_mode():
        inf_out = torch.full((2, 64), 4.0, dtype=_FP16)
    exp_inf = torch.full((2, 64), 4.0, dtype=_FP16)
    x2 = torch.randn((2, 64), dtype=_FP16)
    ids2 = torch.tensor([[0, 1], [1, 0]], dtype=_INT64)
    wts2 = torch.full((2, 2), 0.5, dtype=_FP16)
    for r_ids, r_wts in ((ids2, wts2), (ids2[:, :0], wts2[:, :0])):
        with pytest.raises(RuntimeError, match="InferenceMode"):
            call_moe(x2, tr_w, r_ids, r_wts, out=inf_out, accumulate=False)
        assert torch.equal(inf_out, exp_inf)

    bad_out = torch.full((1, 5), 9.0, dtype=_FP16)
    with pytest.raises(ValueError, match="out tensor"):
        _moe_op(x_f16, ids[:, :0], wts_f16[:, :0], tr_w, out=bad_out)
    assert torch.equal(bad_out, torch.full((1, 5), 9.0, dtype=_FP16))

    unq_w = make_moe_weights(
        2, 64, 64, weight_format="unquantized", group_size=0, dtype=_FP16, seed=82
    )
    with torch.enable_grad():
        bad_unq = _make_prepared(
            fmt="unquantized",
            data=torch.zeros((1, 64), dtype=_FP16),
            scale=torch.ones((1,), dtype=_FP32, requires_grad=True),
            dtype=_FP16,
            gs=0,
            features=64,
        )
        with pytest.raises(ValueError, match="scale must be None"):
            call_moe(bad_unq, unq_w, ids, wts_f16)
    with pytest.raises(ValueError, match="scale must be None"):
        _moe_op(x_f16, ids, wts_f16, tr_w, prepared_scale=torch.ones((1,), dtype=_FP32))


def test_overlapping_out_and_weight_aliasing_rejected_before_mutation() -> None:
    w_ov = _int8_weights(2, 64, 64, dtype=_FP32, seed=120)
    x3 = torch.randn((3, 64), dtype=_FP32)
    ids3 = torch.tensor([[0, 1], [1, 0], [0, 0]], dtype=_INT64)
    wts3 = torch.tensor([[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]], dtype=_FP32)

    expand_buf = torch.full((1, 64), 3.25, dtype=_FP32)
    half_buf = torch.full((4, 64), 2.5, dtype=_FP32)
    for backing, bad_out, acc in (
        (expand_buf, expand_buf.expand(3, 64), False),
        (half_buf, torch.as_strided(half_buf, (3, 64), (32, 1)), True),
    ):
        snap = backing.clone()
        with pytest.raises(ValueError, match="overlap"):
            call_moe(x3, w_ov, ids3, wts3, out=bad_out, accumulate=acc)
        assert torch.equal(backing, snap)

    x1 = torch.randn((1, 64), dtype=_FP32)
    ids1 = torch.tensor([[0, 1]], dtype=_INT64)
    aliased_scale = torch.ones((2, 64), dtype=_FP32)
    w_int8 = MoEFixture.from_quantized(
        torch.zeros((2, 128, 64), dtype=torch.int8),
        torch.ones((2, 128), dtype=_FP32),
        torch.zeros((2, 64, 64), dtype=torch.int8),
        aliased_scale,
        logical_dtype=_FP32,
        group_size=64,
    )
    with pytest.raises(ValueError, match="alias weight storage"):
        call_moe(x1, w_int8, ids1[:, :0], wts3[:1, :0], out=aliased_scale[:1])
    assert torch.equal(aliased_scale, torch.ones((2, 64), dtype=_FP32))

    for dynamic in (False, True):

        @torch.compile(fullgraph=True, dynamic=dynamic, backend="aot_eager")
        def compiled_weight_alias(inp: torch.Tensor) -> torch.Tensor:
            return call_moe(inp, w_int8, ids1, wts3[:1], out=aliased_scale[1:])

        try:
            with pytest.raises(Exception, match="alias weight storage"):
                compiled_weight_alias(x1)
        finally:
            torch._dynamo.reset()
    assert torch.equal(aliased_scale, torch.ones((2, 64), dtype=_FP32))

    # Shared L0 overlap checks: symbolic empty slices never false-positive, while
    # shared-storage symbolic tensors respect conservative_under_compile.
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym = shape_env.create_unbacked_symint()
        sym_buf = torch.empty((4, sym), device="meta")
        assert not tensors_may_overlap(sym_buf[:0], sym_buf, conservative_under_compile=True)
        assert tensors_may_overlap(sym_buf, sym_buf.detach(), conservative_under_compile=True)
        assert not tensors_may_overlap(sym_buf, sym_buf.detach(), conservative_under_compile=False)
        concrete_buf = torch.empty((4, 8), device="meta")
        assert not tensors_may_overlap(
            concrete_buf[:2], concrete_buf[2:], conservative_under_compile=True
        )
        assert tensors_may_overlap(
            concrete_buf, concrete_buf.detach(), conservative_under_compile=True
        )

    tr_w = _trellis_weights(2, 128, 128, seed=154)
    buf = torch.ones((4096,), dtype=torch.uint8)
    out_alias = buf[:256].view(_BF16).view(1, 128)
    x_bf16 = torch.randn((1, 128), dtype=_BF16)
    wts_bf16 = torch.tensor([[0.6, 0.4]], dtype=_BF16)
    alias_so = buf[:16].view(_INT64).zero_()
    for field_name, view in (
        ("gate_up_block_scales", buf[:512].view(2, 256, 1)),
        ("down_block_scales", buf[:256].view(2, 128, 1)),
        ("gate_up_row_offsets", buf[: 2 * 257 * 4].view(torch.int32).view(2, 257)),
        ("down_row_offsets", buf[: 2 * 129 * 4].view(torch.int32).view(2, 129)),
        ("gate_up_slot_offsets", alias_so),
        ("down_slot_offsets", alias_so),
    ):
        w_alias = _trellis_with_overrides(tr_w, **{field_name: view})
        snapshot = buf.clone()
        with pytest.raises(ValueError, match="alias weight storage"):
            call_moe(x_bf16, w_alias, ids1[:, :0], wts_bf16[:, :0], out=out_alias)
        assert torch.equal(buf, snapshot)


def test_metadata_neg_view_overflow_and_mutated_wrappers() -> None:
    w_f16 = _int8_weights(2, 64, 64, gs=16, dtype=_FP16, seed=132)
    x_f16 = torch.randn((1, 64), dtype=_FP16)
    ids1 = torch.tensor([[0, 1]], dtype=_INT64)
    wts_f16 = torch.tensor([[0.6, 0.4]], dtype=_FP16)

    with pytest.raises(TypeError, match="bool"):
        call_moe(
            x_f16, w_f16, ids1, wts_f16, out=torch.empty_like(x_f16), accumulate=torch.tensor(True)
        )
    neg_backing = torch.full((1, 64), 2.0, dtype=_FP16)
    with pytest.raises(ValueError, match="negated or conjugated"):
        call_moe(x_f16, w_f16, ids1, wts_f16, out=torch._neg_view(neg_backing), accumulate=False)
    assert torch.equal(neg_backing, torch.full((1, 64), 2.0, dtype=_FP16))
    assert torch.equal(
        reference_for_weights(torch._neg_view(x_f16), w_f16, ids1, torch._neg_view(wts_f16)),
        reference_for_weights(-x_f16, w_f16, ids1, -wts_f16),
    )

    up_ok, down_ok = make_dense_weights(1, 64, 64, dtype=_FP16, seed=131)
    _raises(TypeError, "bool", Activation.swiglu, up_first=1)
    _raises(
        TypeError,
        "activation must be an Activation",
        moe_ffn,
        x_f16,
        up_ok,
        down_ok,
        ids1,
        wts_f16,
        activation="swiglu",
    )
    _raises(ValueError, "strided", ConvRotInt8Tensor.from_hp, up_ok.to_sparse(), group_size=64)
    sign16 = torch.tensor([1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, -1, -1, -1, 1], dtype=_FP32)
    _raises(
        ValueError,
        "non-finite",
        ConvRotInt8Tensor.from_hp,
        sign16.repeat(1, 32, 1) * 1e38,
        group_size=16,
    )

    wide_gu = ConvRotInt8Tensor.from_quantized(
        _meta((1, 32, 131_328), torch.int8),
        _meta((1, 32), _FP32),
        group_size=16,
        logical_dtype=_BF16,
    )
    wide_dn = ConvRotInt8Tensor.from_quantized(
        _meta((1, 131_328, 16), torch.int8),
        _meta((1, 131_328), _FP32),
        group_size=16,
        logical_dtype=_BF16,
    )
    with pytest.raises(ValueError, match="131071"):
        moe_ffn(_meta((1, 131_328)), wide_gu, wide_dn, _meta((1, 1), _INT64), _meta((1, 1)))

    x_bf16 = torch.randn((1, 128), dtype=_BF16)
    ids_i32 = torch.tensor([[0, 1]], dtype=torch.int32)
    wts_half = torch.tensor([[0.5, 0.5]], dtype=_BF16)
    for w in (_trellis_weights(2, 128, 128, seed=771), _int8_weights(2, 128, 128, seed=772)):
        gu, dn = w.gate_up, w.down
        assert isinstance(gu, (ConvRotTrellisTensor, ConvRotInt8Tensor))
        assert isinstance(dn, (ConvRotTrellisTensor, ConvRotInt8Tensor))
        muts: list[tuple[str, Any, type[BaseException], str]] = [
            ("transposed", True, NotImplementedError, "transpose"),
            (
                "act_per_tensor_scale",
                torch.tensor(1.0, dtype=_FP32),
                ValueError,
                "act_per_tensor_scale",
            ),
            ("scale", gu.scale.squeeze(2), ValueError, r"scale must .*shape"),
        ]
        if isinstance(gu, ConvRotTrellisTensor):
            muts.append(("bitstreams", gu.bitstreams[..., :-1], ValueError, "bitstreams"))
        for attr, bad_val, exc_type, match in muts:
            orig = getattr(gu, attr)
            setattr(gu, attr, bad_val)
            try:
                _raises(exc_type, match, moe_ffn, x_bf16, gu, dn, ids_i32, wts_half)
            finally:
                setattr(gu, attr, orig)


def test_moe_import_avoids_cuda_probes_and_rejects_cpu_compute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CPU MoE compute rejects cleanly without CUDA probes or output mutation."""
    for name in ("get_device_capability", "get_device_properties"):
        monkeypatch.setattr(
            torch.cuda, name, lambda *_a: (_ for _ in ()).throw(AssertionError("probe"))
        )
    assert PreparedActivation.__name__ == "PreparedActivation"
    torch.manual_seed(7)
    gu_int8 = ConvRotInt8Tensor.from_hp(
        torch.randn((3, 256, 128), dtype=_BF16) * 0.1, group_size=64
    )
    dn_int8 = ConvRotInt8Tensor.from_hp(
        torch.randn((3, 128, 128), dtype=_BF16) * 0.1, group_size=64
    )
    assert gu_int8.shape == (3, 256, 128)
    x = torch.randn((1, 128), dtype=_BF16)
    ids = torch.tensor([[0, 2, 1]], dtype=_INT64)
    wts = torch.tensor([[0.5, 0.5, 0.25]], dtype=_BF16)
    out = torch.full((1, 128), 0.25, dtype=_BF16)
    out_before, ver_before = out.clone(), out._version
    for call in (
        lambda: prepare_input(x, gu_int8),
        lambda: moe_ffn(x, gu_int8, dn_int8, ids, wts, out=out, accumulate=True),
    ):
        _raises(ValueError, r"CUDA|GPU|device|CPU|supported", call)
    assert torch.equal(out, out_before)
    assert out._version == ver_before


def test_trellis_storage_and_custom_op_validation() -> None:
    empty_up, empty_dn = make_dense_weights(0, 256, 256, dtype=_BF16, seed=152)
    empty_gu = ConvRotTrellisTensor.from_hp(empty_up, group_size=64, code_bits=4.5)
    empty_dn_w = ConvRotTrellisTensor.from_hp(empty_dn, group_size=64, code_bits=4.5)
    empty_var = ConvRotTrellisTensor.from_hp(
        empty_up, group_size=64, code_bits=torch.empty((0, 512), dtype=_FP32), block_size=128
    )
    for w, exp_shape, exp_bs in (
        (empty_gu, (0, 512, 256), (0, 512, 144)),
        (empty_dn_w, (0, 256, 256), (0, 256, 144)),
    ):
        assert (w.shape, w.bitstreams.shape, w.row_offsets, w.slot_offsets, w.block_size) == (
            exp_shape,
            exp_bs,
            None,
            None,
            256,
        )
    assert empty_var.row_offsets is not None
    assert empty_var.slot_offsets is not None
    assert (empty_var.block_size, empty_var.bitstreams.ndim, empty_var.block_scales.shape) == (
        128,
        1,
        (0, 512, 2),
    )
    assert (empty_var.row_offsets.shape, empty_var.slot_offsets.shape) == ((0, 513), (0,))

    for match, kw in (
        ("code_bits for block size 256", {"code_bits": 4.3}),
        (r"must have shape \(0, 512\)", {"code_bits": torch.empty((1, 512), dtype=_FP32)}),
        (
            "do not support act_per_tensor_scale",
            {"code_bits": 4.5, "act_per_tensor_scale": torch.tensor(1.0)},
        ),
    ):
        with pytest.raises(ValueError, match=match):
            ConvRotTrellisTensor.from_hp(empty_up, group_size=64, **kw)

    w = _trellis_weights(2, 128, 128, seed=154)
    assert isinstance(w.gate_up, ConvRotTrellisTensor)
    assert isinstance(w.down, ConvRotTrellisTensor)
    n_bytes = w.gate_up_qdata.shape[0]
    unaligned_1d = torch.zeros((n_bytes + 4,), dtype=torch.uint8)[1 : 1 + n_bytes]
    up_meta = (w.gate_up.block_scales, w.gate_up.scale.squeeze(2), w.gate_up.row_offsets)
    dn_meta = (w.down.block_scales, w.down.scale.squeeze(2), w.down.row_offsets)
    for match, bs, meta_args, slot_offs in (
        ("require slot_offsets", w.down_qdata, dn_meta, None),
        ("1-D uint8 tensor", w.gate_up_qdata.unsqueeze(0), up_meta, w.gate_up.slot_offsets),
        ("slot_offsets must be int64", w.down_qdata, dn_meta, torch.zeros((2,), dtype=torch.int32)),
        (
            "byte length must be a multiple of 4",
            torch.zeros((n_bytes + 2,), dtype=torch.uint8),
            up_meta,
            w.gate_up.slot_offsets,
        ),
        ("storage offset must be 4-byte aligned", unaligned_1d, up_meta, w.gate_up.slot_offsets),
    ):
        with pytest.raises(ValueError, match=match):
            ConvRotTrellisTensor.from_quantized(
                bs,
                *meta_args,
                block_size=128,
                group_size=64,
                logical_dtype=_BF16,
                slot_offsets=slot_offs,
            )

    # Negative slot_offsets violate caller preconditions; reference clamps safely.
    bad_off_w = _trellis_with_overrides(w, gate_up_slot_offsets=torch.tensor([-1, 0], dtype=_INT64))
    bad_off_out = reference_for_weights(
        torch.randn((1, 128), dtype=_BF16),
        bad_off_w,
        torch.tensor([[0, 1]], dtype=_INT64),
        torch.tensor([[0.5, 0.5]], dtype=_BF16),
    )
    assert (bad_off_out.shape, bad_off_out.dtype) == ((1, 128), _BF16)
    assert torch.isfinite(bad_off_out).all()

    gu_bs_m = _meta((2, 512, 112), torch.uint8)
    dn_bs_m = _meta((2, 256, 112), torch.uint8)
    bad_stride_gu = torch.as_strided(
        _meta((2 * (512 * 112 + 4),), torch.uint8), (2, 512, 112), (512 * 112 + 4, 112, 1)
    )
    base_kw: dict[str, Any] = {
        "group_size": 64,
        "gate_up_block_scales": _meta((2, 512, 1), torch.uint8),
        "down_block_scales": _meta((2, 256, 1), torch.uint8),
        "gate_up_block_size": 256,
        "down_block_size": 256,
    }
    args_m = (_meta((2, 256)), _meta((2, 2), _INT64), _meta((2, 2)))
    gu_sc_m, dn_sc_m = _meta((2, 512), _FP32), _meta((2, 256), _FP32)
    for match, gu_bs, extra in (
        (
            "both be provided or both be None",
            gu_bs_m,
            {"gate_up_row_offsets": _meta((2, 513), torch.int32), "gate_up_slot_offsets": None},
        ),
        ("8-byte aligned", bad_stride_gu, {}),
    ):
        with pytest.raises(ValueError, match=match):
            torch.ops.piper_kernels.moe_ffn.default(
                *args_m, gu_bs, gu_sc_m, dn_bs_m, dn_sc_m, **base_kw, **extra
            )


@pytest.mark.parametrize(
    ("weight_format", "group_size"), [("convrot_int8", 64), ("convrot_trellis", 64)]
)
@pytest.mark.parametrize(
    ("activation_fn", "up_first"), [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)]
)
def test_reference_parity_formats_activations_and_gate_order(
    weight_format: MoEFormat, group_size: int, activation_fn: ActivationKind, up_first: bool
) -> None:
    torch.manual_seed(30 + group_size + int(up_first))
    w = make_moe_weights(
        3,
        128,
        128,
        weight_format=weight_format,
        group_size=group_size,
        activation_fn=activation_fn,
        up_first=up_first,
        dtype=_BF16,
        seed=40 + group_size,
    )
    x = torch.randn((1, 128), dtype=_BF16)
    ids = torch.tensor([[2, 0]], dtype=_INT64)
    wts = torch.tensor([[0.65, 0.35]], dtype=_BF16)
    assert_matches_reference(
        reference_for_weights(x, w, ids, wts),
        independent_moe_oracle(x, w, ids, wts),
        weight_format=weight_format,
        dtype=_BF16,
    )

    if weight_format == "convrot_int8" and activation_fn == "swiglu" and not up_first:
        w_sc = MoEFixture.from_quantized(
            torch.full((1, 128, 64), 1, dtype=torch.int8),
            torch.full((1, 128), 0.125, dtype=_FP32),
            torch.full((1, 64, 64), 1, dtype=torch.int8),
            torch.full((1, 64), 1e4, dtype=_FP32),
            logical_dtype=_FP16,
            group_size=64,
        )
        x_sc = torch.ones((1, 64), dtype=_FP16)
        s_ids = torch.zeros((1, 1), dtype=_INT64)
        s_wts = torch.full((1, 1), 1e-4, dtype=_FP16)
        out_fp32 = reference_for_weights(x_sc, w_sc, s_ids, s_wts)
        oracle_fp32 = independent_moe_oracle(x_sc, w_sc, s_ids, s_wts)
        assert torch.isfinite(out_fp32).all()
        assert torch.isfinite(oracle_fp32).all()
        torch.testing.assert_close(out_fp32, oracle_fp32, rtol=1e-2, atol=1.0)


def test_reference_up_first_slot_indirection_misses_and_strided_out() -> None:
    up_hp, down_hp = make_dense_weights(2, 128, 128, dtype=_FP32, seed=55)
    gate_half, up_half = up_hp.chunk(2, dim=1)
    w_gf = MoEFixture.from_hp(
        up_hp, down_hp, weight_format="convrot_int8", group_size=64, up_first=False
    )
    w_uf = MoEFixture.from_hp(
        torch.cat([up_half, gate_half], dim=1).contiguous(),
        down_hp,
        weight_format="convrot_int8",
        group_size=64,
        up_first=True,
    )
    x_sym = torch.randn((1, 128), dtype=_FP32)
    ids_sym = torch.tensor([[0, 1]], dtype=_INT64)
    wts_sym = torch.tensor([[0.7, 0.3]], dtype=_FP32)
    torch.testing.assert_close(
        reference_for_weights(x_sym, w_gf, ids_sym, wts_sym),
        reference_for_weights(x_sym, w_uf, ids_sym, wts_sym),
        rtol=1e-5,
        atol=1e-5,
    )

    w = _int8_weights(4, 128, 128, dtype=_FP32, seed=71)
    x = torch.randn((1, 128), dtype=_FP32)
    slot_map = torch.tensor([2, -1, 0, -1, 3, -1], dtype=torch.int32)
    ids = torch.tensor([[1, 2, 99, -2]], dtype=torch.int32)
    wts = torch.tensor([[0.2, 0.5, 0.2, 0.1]], dtype=_FP32)

    def _ref(r_ids: torch.Tensor, out_buf: torch.Tensor, acc: bool) -> torch.Tensor:
        return moe_reference.moe_ffn_reference(
            x,
            r_ids,
            wts,
            w.gate_up_qdata,
            w.gate_up_scale,
            w.down_qdata,
            w.down_scale,
            slot_map,
            out=out_buf,
            accumulate=acc,
            group_size=w.group_size,
        )

    backing = torch.full((1, 144), float("nan"), dtype=_FP32)
    out_view = backing[:, :128]
    out_view.fill_(1.5)
    expected = independent_moe_oracle(
        x, w, ids, wts, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    assert _ref(ids, out_view, True) is out_view
    assert torch.isnan(backing[:, 128:]).all()
    torch.testing.assert_close(out_view, expected, rtol=1e-4, atol=1e-4)

    all_miss = torch.tensor([[1, 3, -1, 42]], dtype=torch.int32)
    neg_zero = torch.full((1, 128), -0.0, dtype=_FP32)
    _ref(all_miss, neg_zero, True)
    assert torch.signbit(neg_zero).all()

    zero_backing = torch.full((1, 144), float("nan"), dtype=_FP32)
    _ref(all_miss, zero_backing[:, :128], False)
    assert torch.equal(zero_backing[:, :128], torch.zeros((1, 128), dtype=_FP32))
    assert torch.isnan(zero_backing[:, 128:]).all()


@pytest.mark.parametrize("dtype", [_FP16, _BF16, _FP32])
def test_reference_trellis_layouts_dtypes_block_sizes(dtype: torch.dtype) -> None:
    torch.manual_seed(145 + int(dtype is _FP16))
    w = _trellis_weights(3, 256, 128, dtype=dtype, seed=150)
    assert (w.weight_format, w.num_slots, w.hidden_size, w.intermediate_size) == (
        "convrot_trellis",
        3,
        256,
        128,
    )
    assert (w.gate_up_block_size, w.down_block_size) == (256, 128)
    x = torch.randn((2, 256), dtype=dtype)
    ids = torch.tensor([[2, 0], [1, 1]], dtype=_INT64)
    wts = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=dtype)
    assert_matches_reference(
        reference_for_weights(x, w, ids, wts),
        independent_moe_oracle(x, w, ids, wts),
        weight_format="convrot_trellis",
        dtype=dtype,
    )
    if dtype is _BF16:
        w64 = _trellis_weights(2, 448, 192, gs=16, activation_fn="gelu_tanh", dtype=dtype, seed=151)
        assert (w64.gate_up_block_size, w64.down_block_size) == (64, 64)
        x64 = torch.randn((1, 448), dtype=dtype)
        ids64 = torch.tensor([[1, 0]], dtype=_INT64)
        wts64 = torch.tensor([[0.55, 0.45]], dtype=dtype)
        assert_matches_reference(
            reference_for_weights(x64, w64, ids64, wts64),
            independent_moe_oracle(x64, w64, ids64, wts64),
            weight_format="convrot_trellis",
            dtype=dtype,
        )


def test_meta_and_faketensor_dispatch_all_formats_and_activations() -> None:
    meta_int8 = _meta_int8_fixture(2, 128, 128)
    meta_x, meta_ids, meta_wts = _meta((1, 128)), _meta((1, 2), _INT64), _meta((1, 2))
    meta_out = call_moe(meta_x, meta_int8, meta_ids, meta_wts)
    assert (meta_out.device.type, meta_out.shape, meta_out.dtype) == ("meta", (1, 128), _BF16)
    meta_inplace = torch.empty_like(meta_x)
    assert (
        call_moe(meta_x, meta_int8, meta_ids, meta_wts, out=meta_inplace, accumulate=True)
        is meta_inplace
    )
    for ctx_factory in (torch.enable_grad, torch.no_grad, torch.inference_mode):
        ver = meta_inplace._version
        with ctx_factory(), pytest.raises(ValueError, match="topk_weights"):
            call_moe(meta_x, meta_int8, meta_ids, meta_wts.to(torch.int32), out=meta_inplace)
        assert meta_inplace._version == ver

    meta_trellis = MoEFixture.from_quantized(
        _meta((1024,), torch.uint8),
        _meta((2, 256), _FP32),
        _meta((512,), torch.uint8),
        _meta((2, 128), _FP32),
        logical_dtype=_BF16,
        group_size=64,
        gate_up_block_scales=_meta((2, 256, 1), torch.uint8),
        down_block_scales=_meta((2, 128, 1), torch.uint8),
        gate_up_row_offsets=_meta((2, 257), torch.int32),
        down_row_offsets=_meta((2, 129), torch.int32),
        gate_up_slot_offsets=_meta((2,), _INT64),
        down_slot_offsets=_meta((2,), _INT64),
        gate_up_block_size=128,
        down_block_size=128,
    )
    meta_tr_out = call_moe(_meta((2, 128)), meta_trellis, _meta((2, 2), _INT64), _meta((2, 2)))
    assert (meta_tr_out.device.type, meta_tr_out.shape) == ("meta", (2, 128))

    for w_real, rows, hidden in (
        (_int8_weights(2, 64, 64, seed=204), 1, 64),
        (_trellis_weights(2, 64, 64, seed=204), 1, 64),
        (_trellis_weights(2, 128, 128, seed=158), 2, 128),
    ):
        with FakeTensorMode() as fake_mode, forbid_triton_driver():
            fw = _to_fake_fixture(fake_mode, w_real, "cuda")
            fx = torch.empty((rows, hidden), device="cuda", dtype=_BF16)
            fids = torch.empty((rows, 2), device="cuda", dtype=_INT64)
            fwts = torch.empty((rows, 2), device="cuda", dtype=_BF16)
            fout = call_moe(prep_moe(fx, fw), fw, fids, fwts)
            assert (fout.shape, fout.dtype, fout.device.type) == ((rows, hidden), _BF16, "cuda")

    torch.manual_seed(1105)
    x_ft = torch.randn(2, 64, dtype=_BF16)
    ids_ft = torch.tensor([[0, 1], [1, 0]], dtype=_INT64)
    wts_ft = torch.full((2, 2), 0.5, dtype=_BF16)
    clamped = {"activation_fn": "swiglu", "gate_bound": 5.0, "up_bound": 6.0}
    param_sw = {
        "activation_fn": "swiglu",
        "gate_bound": 7.0,
        "up_bound": 7.0,
        "gate_alpha": 1.702,
        "up_bias": 1.0,
    }
    soft_r2 = {"activation_fn": "relu2", "input_softcap": 16.0}
    fake_cases: tuple[
        tuple[str, Literal["unquantized", "convrot_int8", "convrot_trellis"], int, dict[str, Any]],
        ...,
    ] = (
        ("cuda", "convrot_int8", 64, clamped),
        ("cuda", "convrot_trellis", 64, clamped),
        ("meta", "unquantized", 0, param_sw),
        ("meta", "convrot_int8", 64, param_sw),
        ("meta", "convrot_trellis", 64, param_sw),
        ("cuda", "unquantized", 0, soft_r2),
        ("cuda", "convrot_int8", 64, soft_r2),
        ("cuda", "convrot_trellis", 64, soft_r2),
    )
    for fake_dev, fmt, gs, act_kw in fake_cases:
        if fmt == "unquantized":
            gu_hp, dn_hp = make_dense_weights(
                2, 64, 64, activation_fn=act_kw["activation_fn"], dtype=_BF16, seed=1185 + gs
            )
            w_real = MoEFixture.from_hp(
                gu_hp, dn_hp, weight_format="unquantized", group_size=0, **act_kw
            )
        else:
            w_real = make_moe_weights(
                2, 64, 64, weight_format=fmt, group_size=gs, dtype=_BF16, seed=1185 + gs, **act_kw
            )
        with FakeTensorMode() as fm, forbid_triton_driver():
            fw = _to_fake_fixture(fm, w_real, fake_dev)
            fout = call_moe(
                fm.from_tensor(x_ft).to(fake_dev),
                fw,
                fm.from_tensor(ids_ft).to(fake_dev),
                fm.from_tensor(wts_ft).to(fake_dev),
            )
            assert (fout.shape, fout.dtype) == ((2, 64), _BF16)


def test_activation_contracts_validation_and_round_trip() -> None:
    torch.manual_seed(1100)
    w_sw = _int8_weights(2, 64, 64, dtype=_FP32, seed=1101)
    w_gelu = _int8_weights(2, 64, 64, activation_fn="gelu_tanh", seed=1703)
    w_r2 = _int8_weights(2, 64, 64, activation_fn="relu2", seed=1182)
    x = torch.randn((2, 64), dtype=_FP32)
    ids = torch.tensor([[0, 1], [1, 0]], dtype=_INT64)
    wts = torch.full((2, 2), 0.5, dtype=_FP32)

    for w_src, act_name, bad_kw, match in (
        (w_sw, "gelu_tanh", {"act_params": []}, "must have length 1"),
        (w_sw, "gelu_tanh", {"act_params": [1.0, 2.0]}, "must have length 1"),
        (w_sw, "gelu_tanh", {"act_params": [1.0, math.inf, 1.0, 0.0]}, "must have length 1"),
        (w_gelu, "gelu_tanh", {"act_params": [7.0, 7.0, 1.702, 1.0]}, "must have length 1"),
        (w_gelu, "gelu_tanh", {"act_params": []}, "must have length 1"),
        (w_gelu, "gelu_tanh", {"up_first": True}, "does not accept up_first"),
        (w_sw, "swiglu", {"act_params": []}, "must have length 4"),
        (w_sw, "swiglu", {"act_params": [16.0]}, "must have length 4"),
        (w_sw, "swiglu", {"act_params": [1.0, 2.0, 1.0, 0.0, 1.0]}, "must have length 4"),
        (w_r2, "relu2", {"up_first": True}, "does not accept up_first"),
        (w_r2, "relu2", {"act_params": [7.0, 7.0, 1.702, 1.0]}, "must have length 1"),
        (w_r2, "relu2", {"act_params": []}, "must have length 1"),
    ):
        with pytest.raises(ValueError, match=match):
            _moe_op(
                x.to(w_src.logical_dtype),
                ids,
                wts.to(w_src.logical_dtype),
                w_src,
                activation=act_name,
                **bad_kw,
            )

    with pytest.raises(TypeError, match="activation must be an Activation"):
        moe_ffn(x, w_sw.gate_up, w_sw.down, ids, wts, activation="swiglu_clamped")  # type: ignore[arg-type]
    meta_sw = _meta_int8_fixture(2, 64, 64, _FP32)
    for gb, ub in ((None, None), (2.0, None), (None, 2.0), (2.0, 3.0)):
        act = Activation.swiglu(gate_bound=gb, up_bound=ub)
        assert moe_ffn(
            _meta((2, 64), _FP32),
            meta_sw.gate_up,
            meta_sw.down,
            _meta((2, 2), _INT64),
            _meta((2, 2), _FP32),
            activation=act,
        ).shape == (2, 64)

    for bad_val in (0.0, -1.0, math.inf, -math.inf, math.nan):
        _raises(
            ValueError, "finite and positive", Activation.swiglu, gate_bound=bad_val, up_bound=2.0
        )
        _raises(ValueError, "finite and positive", Activation.relu2, input_softcap=bad_val)
        _raises(ValueError, "finite and positive", Activation.gelu_tanh, input_softcap=bad_val)
        with pytest.raises(ValueError, match="finite and positive"):
            reference_for_weights(x, replace(w_sw, gate_bound=2.0, up_bound=bad_val), ids, wts)
    for bad_kw, match in (
        ({"gate_alpha": 0.0}, "gate_alpha must be finite and positive"),
        ({"gate_alpha": -1.702}, "gate_alpha must be finite and positive"),
        ({"gate_alpha": float("inf")}, "gate_alpha must be finite and positive"),
        ({"up_bias": float("nan")}, "up_bias must be finite"),
        ({"up_bias": float("-inf")}, "up_bias must be finite"),
    ):
        with pytest.raises(ValueError, match=match):
            call_moe(x[:1], replace(w_sw, **bad_kw), ids[:1, :1], wts[:1, :1])

    for bad_type in (True, False, 1j, "1.0", torch.tensor(1.0)):
        _raises(TypeError, None, Activation.swiglu, gate_bound=bad_type, up_bound=2.0)
        _raises(TypeError, None, Activation.relu2, input_softcap=bad_type)

    for ctx_factory in (torch.no_grad, torch.inference_mode):
        with ctx_factory():
            out = torch.full((2, 64), 3.25, dtype=_FP32)
            expected_out = out.clone()
            prev_ver = out._version if ctx_factory is torch.no_grad else None
            with pytest.raises(ValueError, match="finite and positive"):
                _moe_op(
                    x,
                    ids,
                    wts,
                    w_sw,
                    out=out,
                    activation="swiglu",
                    act_params=[-2.0, 2.0, 1.0, 0.0],
                )
            assert torch.equal(out, expected_out)
            if prev_ver is not None:
                assert out._version == prev_ver

    out_guard = torch.full((2, 64), -11.0, dtype=_BF16)
    for bad_cap in (0.0, -4.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="input_softcap must be finite and positive"):
            _moe_op(
                x.to(_BF16),
                ids,
                wts.to(_BF16),
                w_r2,
                out=out_guard,
                activation="relu2",
                act_params=[bad_cap],
            )
    assert torch.all(out_guard == -11.0)

    lin_w = ConvRotInt8Tensor.from_hp(torch.randn(32, 64, dtype=_FP32), group_size=64)
    lin_x = torch.randn(2, 128, dtype=_FP32)
    prep_op = torch.ops.piper_kernels.convrot_int8_prepare_input
    for bad_name in ("swiglu_clamped", "swiglu_unknown"):
        with pytest.raises(TypeError, match="activation must be an Activation or None"):
            prepare_input(lin_x, lin_w, activation=bad_name)  # type: ignore[arg-type]
    for match, p_args, p_kw in (
        ("unsupported input activation", (lin_x, 64, "swiglu_clamped"), {}),
        (
            "activation=None does not accept act_params",
            (lin_x[:, :64], 64, None),
            {"act_params": [1.0]},
        ),
        (
            "finite and positive",
            (lin_x, 64, "swiglu"),
            {"act_params": [-math.inf, math.inf, 1.0, 0.0]},
        ),
    ):
        _raises(ValueError, match, prep_op, *p_args, **p_kw)

    assert pack_activation_op_params(None) is None
    assert validate_activation_op_args(None, act_params=None) is None
    for default_act in (Activation.swiglu(), Activation.gelu_tanh(), Activation.relu2()):
        assert pack_activation_op_params(default_act) is None
    assert (
        validate_activation_op_args("swiglu", act_params=[math.inf, math.inf, 1.0, 0.0])
        == Activation.swiglu()
    )
    for act in (
        Activation.swiglu(),
        Activation.swiglu(up_first=True),
        Activation.swiglu(gate_bound=7.0),
        Activation.swiglu(up_bound=7.0),
        Activation.swiglu(gate_bound=7.0, up_bound=7.0, gate_alpha=1.702, up_bias=1.0),
        Activation.swiglu(up_first=True, gate_alpha=1.5, up_bias=-0.25),
        Activation.gelu_tanh(),
        Activation.gelu_tanh(input_softcap=16.0),
        Activation.relu2(),
        Activation.relu2(input_softcap=30.0),
    ):
        packed = pack_activation_op_params(act)
        assert (
            validate_activation_op_args(
                act.name, up_first=act._up_first, act_params=packed, require_activation=True
            )
            == act
        )


def test_activation_reference_semantics_swiglu_relu2_and_softcap() -> None:
    torch.manual_seed(1110)
    hidden_size, inter_size, gate_bound, up_bound = 64, 64, 2.0, 3.5
    gu_hp = torch.zeros((1, 2 * inter_size, hidden_size), dtype=_FP32)
    dn_hp = torch.eye(hidden_size, inter_size, dtype=_FP32).unsqueeze(0)
    for idx, (g_val, u_val) in enumerate(((-10.0, 8.0), (10.0, -8.0), (-1.5, 2.0), (1.5, -2.0))):
        gu_hp[0, idx, idx] = g_val
        gu_hp[0, inter_size + idx, idx] = u_val

    sw_kw: dict[str, Any] = {
        "weight_format": "convrot_int8",
        "group_size": 64,
        "activation_fn": "swiglu",
        "gate_bound": gate_bound,
        "up_bound": up_bound,
    }
    w_gf = MoEFixture.from_hp(gu_hp, dn_hp, up_first=False, **sw_kw)
    gu_swap = torch.cat([gu_hp[:, inter_size:], gu_hp[:, :inter_size]], dim=1).contiguous()
    w_uf = MoEFixture.from_hp(gu_swap, dn_hp, up_first=True, **sw_kw)
    x_asym = torch.zeros((1, hidden_size), dtype=_FP32)
    x_asym[0, :4] = 1.0
    ids_one = torch.tensor([[0]], dtype=_INT64)
    wts_one = torch.tensor([[1.0]], dtype=_FP32)
    out_gf = reference_for_weights(x_asym, w_gf, ids_one, wts_one)
    torch.testing.assert_close(
        out_gf, independent_moe_oracle(x_asym, w_gf, ids_one, wts_one), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        out_gf, reference_for_weights(x_asym, w_uf, ids_one, wts_one), rtol=1e-5, atol=1e-5
    )
    assert abs(float(out_gf[0, 0].item()) - float(F.silu(torch.tensor(-10.0)) * up_bound)) < 0.05
    assert (
        abs(float(out_gf[0, 0].item()) - float(F.silu(torch.tensor(-gate_bound)) * up_bound)) > 0.25
    )

    x = torch.ones((1, 6), dtype=_FP32)
    gate_vals = torch.tensor([-20.0, -7.0, -1.0, 0.0, 1.5, 7.0, 12.0, 25.0], dtype=_FP32)
    up_vals = torch.tensor([10.0, -12.0, 0.0, 0.0, 2.0, -7.0, 7.0, 15.0], dtype=_FP32)
    dn_eye = torch.eye(6, 8, dtype=_FP32).unsqueeze(0)

    def _unq_ref(gu: torch.Tensor, dn: torch.Tensor, **kw: Any) -> torch.Tensor:
        return moe_reference.moe_ffn_reference(x, ids_one, wts_one, gu, None, dn, None, **kw)

    for g_b, u_b, alpha, bias in (
        (7.0, 7.0, 1.702, 1.0),
        (8.0, 5.0, 1.5, 0.5),
        (7.0, None, None, None),
        (None, 7.0, None, None),
        (None, None, 1.702, 1.0),
    ):
        g_c = gate_vals if g_b is None else gate_vals.clamp(max=g_b)
        u_c = up_vals if u_b is None else up_vals.clamp(-u_b, u_b)
        eff_a, eff_b = (1.0 if alpha is None else alpha), (0.0 if bias is None else bias)
        expected = (g_c * torch.sigmoid(eff_a * g_c) * (u_c + eff_b))[:6].unsqueeze(0)
        for up_first in (False, True):
            gu_p = torch.zeros((1, 16, 6), dtype=_FP32)
            gu_p[0, :8, 0] = up_vals if up_first else gate_vals
            gu_p[0, 8:, 0] = gate_vals if up_first else up_vals
            out = _unq_ref(
                gu_p,
                dn_eye,
                activation_fn="swiglu",
                up_first=up_first,
                gate_bound=g_b,
                up_bound=u_b,
                gate_alpha=alpha,
                up_bias=bias,
            )
            torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)

    vals = torch.tensor([-500.0, -4.0, 0.0, 2.0, 16.0, 500.0], dtype=_FP32)
    gu_u = torch.zeros((1, 6, 6), dtype=_FP32)
    gu_u[0, :, 0] = vals
    dn_u = torch.eye(6, 6, dtype=_FP32).unsqueeze(0)
    cap = 16.0
    capped = cap * torch.tanh(vals / cap)
    torch.testing.assert_close(
        _unq_ref(gu_u, dn_u, group_size=0, activation_fn="relu2")[0],
        torch.relu(vals).square(),
        rtol=1e-6,
        atol=1e-6,
    )
    ref_r2_cap = _unq_ref(gu_u, dn_u, group_size=0, activation_fn="relu2", input_softcap=cap)
    torch.testing.assert_close(ref_r2_cap[0], torch.relu(capped).square(), rtol=1e-6, atol=1e-6)
    assert ref_r2_cap[0, 0].item() == 0.0
    assert ref_r2_cap[0, -1].item() == pytest.approx(cap * cap, rel=1e-5)
    ref_gelu_cap = _unq_ref(gu_u, dn_u, group_size=0, activation_fn="gelu_tanh", input_softcap=cap)
    torch.testing.assert_close(
        ref_gelu_cap[0], F.gelu(capped, approximate="tanh"), rtol=1e-6, atol=1e-6
    )


def _expected_fused_down_plan(
    arch_tbl: nv_tuning.NvidiaArchTuning, bs: int, top_k: int
) -> tuple[bool, int, int | None]:
    rem = top_k % 4
    if bs == 64:
        return (False, 2, None) if top_k == 2 else (True, 0, None)
    fused_maxnreg = arch_tbl.trellis_down_fused.select(block_size=bs).maxnreg
    if rem in (1, 2):
        has_full = top_k >= 4
        return has_full, rem, (fused_maxnreg if has_full else None)
    return True, 0, fused_maxnreg


def _bound_spec(fn: object) -> Any:
    assert isinstance(fn, partial)
    return fn.keywords["spec"]


def test_nvidia_trellis_schedule_policies() -> None:
    """Verify NVIDIA Trellis M=1, batched, fused-up, fused-down coop, and Gluon policies."""
    nv_be = nv_backend.BACKEND
    assert nv_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", "sm90")) is None
    batched_cases = (
        (2, 4, 32, 128, 2),
        (2, 8, 32, 256, 2),
        (2, 8, 32, 64, 2),
        (2, 8, 128, 256, 2),
        (3, 8, 32, 256, 4),
        (4, 8, 32, 256, 4),
        (8, 8, 32, 128, 4),
        (4, 4, 128, 64, 4),
        (4, 4, 128, 256, 4),
    )

    def _plan_decode(
        target: AcceleratorTarget,
        rows: int,
        bs: int,
        act_fn: str = "swiglu",
        *,
        top_k: int = 8,
        num_slots: int = 16,
    ) -> moe_contracts.TrellisDecodePlan:
        plan = nv_be.plan_trellis_moe(
            moe_contracts.TrellisMoEPlanInputs(
                target=target,
                rows=rows,
                top_k=top_k,
                num_slots=num_slots,
                active_slots_hint=0,
                logical_dtype_supported=True,
                logical_elem_bytes=2,
                hidden_size=512,
                intermediate_size=256,
                gate_up_out=512 if act_fn == "swiglu" else 256,
                up_block_size=bs,
                down_block_size=bs,
                activation_fn=act_fn,
            )
        )
        assert plan.kind == "w8a8_decode"
        assert plan.decode_plan is not None
        return plan.decode_plan

    for arch in (80, 86, 89, 120, 121):
        arch_tbl = nv_tuning.ARCH_TUNINGS[f"sm{arch}"]
        target = AcceleratorTarget("cuda", f"sm{arch}")
        for bs in (64, 128, 256):
            m1_cfg = arch_tbl.trellis_gemv.select(block_size=bs)
            m1 = _bound_spec(_plan_decode(target, 1, bs, top_k=4, num_slots=32).launch_up)
            assert (m1.block_m, m1.num_warps, m1.rows_per_warp, m1.maxnreg) == (
                1,
                m1_cfg.warps_n,
                m1_cfg.block_n // m1_cfg.warps_n,
                m1_cfg.maxnreg,
            )

            for tk in (2, 3, 6, 8, 9):
                dp = _plan_decode(target, 1, bs, top_k=tk, num_slots=max(8, tk))
                fused_dn = _bound_spec(dp.launch_fused_down)
                exp_fd = _expected_fused_down_plan(arch_tbl, bs, tk)
                assert (fused_dn.has_full, fused_dn.tail_mode, fused_dn.maxnreg) == exp_fd

            for act_fn in ("swiglu", "gelu_tanh"):
                for rows in (1, 2):
                    dp = _plan_decode(target, rows, bs, act_fn)
                    expect_fused = (rows == 1) and (act_fn == "swiglu")
                    assert dp.use_fused_up_swiglu is expect_fused
                    if expect_fused:
                        assert (
                            _bound_spec(dp.launch_fused_up).maxnreg
                            == arch_tbl.trellis_up_swiglu.maxnreg
                        )

        for rows, top_k, num_slots, bs, exp_bm in batched_cases:
            if (rows * top_k + num_slots - 1) // num_slots > arch_tbl.trellis_gemv_max_avg_m.limit:
                continue
            dp = _plan_decode(target, rows, bs, top_k=top_k, num_slots=num_slots)
            assert dp.batched is True
            for launch_fn, ep in ((dp.launch_up, "scaled"), (dp.launch_down, "raw_int32")):
                b_cfg = arch_tbl.trellis_gemv_batched.select(block_size=bs, epilogue=ep)
                b = _bound_spec(launch_fn)
                assert (b.block_m, b.num_warps, b.rows_per_warp, b.maxnreg) == (
                    exp_bm,
                    b_cfg.warps_n,
                    b_cfg.block_n // b_cfg.warps_n,
                    b_cfg.maxnreg,
                )


def test_nvidia_trellis_gluon_wave_occupancy_selector() -> None:
    """Verify NVIDIA MoE Trellis Gluon wave-occupancy tile selection and fallback contracts."""
    nv_be = nv_backend.BACKEND
    sm120_t = AcceleratorTarget("cuda", "sm120")
    sm120_arch = nv_tuning.ARCH_TUNINGS["sm120"]

    def _plan(
        *, target: AcceleratorTarget = sm120_t, backend: Any = nv_be, **kw: Any
    ) -> moe_contracts.TrellisGluonPrefillPlan:
        base: dict[str, Any] = {
            "target": target,
            "chunk_rows": 128,
            "top_k": 2,
            "num_slots": 8,
            "active_slots_hint": 0,
            "fallback_block_m": 16,
            "hidden_size": 4096,
            "intermediate_size": 2048,
            "gate_up_out": 4096,
            "up_block_size": 256,
            "down_block_size": 256,
            "num_sms": 170,
        }
        plan = backend.plan_trellis_gluon_prefill(
            moe_contracts.TrellisGluonPrefillInputs(**{**base, **kw})
        )
        assert plan is not None
        return plan

    def _shapes(plan: moe_contracts.TrellisGluonPrefillPlan) -> tuple[Any, ...]:
        up = None if plan.up_plan is None else (plan.up_plan.block_m, plan.up_plan.block_n)
        dn = None if plan.down_plan is None else (plan.down_plan.block_m, plan.down_plan.block_n)
        return (plan.bucket_block_m, up, dn)

    qwen_kw: dict[str, Any] = {
        "chunk_rows": 384,
        "top_k": 9,
        "num_slots": 257,
        "hidden_size": 2048,
        "intermediate_size": 512,
        "gate_up_out": 1024,
    }
    for arch in (80, 86, 89, 120, 121):
        arch_tbl = nv_tuning.ARCH_TUNINGS[f"sm{arch}"]
        t = AcceleratorTarget("cuda", f"sm{arch}")
        max_avg_m = arch_tbl.trellis_gemm_max_avg_m.limit
        for bs in (64, 128, 256):
            # Skewed M=384 steps above bm=16; high avg_m selects (128, 64); > max_avg_m falls back.
            qwen = _plan(target=t, up_block_size=bs, down_block_size=bs, **qwen_kw)
            assert qwen.bucket_block_m >= 32
            assert qwen.up_plan is not None
            assert isinstance(qwen.up_plan.launch, partial)
            up_spec = qwen.up_plan.launch.keywords["spec"]
            expected_reg = next(
                e.config.maxnreg
                for e in arch_tbl.trellis_gemm.tiles
                if (e.config.block_m, e.config.block_n)
                == (qwen.up_plan.block_m, qwen.up_plan.block_n)
            )
            assert up_spec.maxnreg == (expected_reg if bs == 256 else None)
            high = _plan(
                target=t,
                chunk_rows=768 if max_avg_m is None else min(768, max_avg_m * 2),
                num_slots=4,
                hidden_size=1024,
                intermediate_size=1024,
                gate_up_out=2048,
                up_block_size=bs,
                down_block_size=bs,
                num_sms=0,
            )
            assert high.bucket_block_m >= max(64, qwen.bucket_block_m)
            assert _shapes(high) == (
                high.bucket_block_m,
                (high.bucket_block_m, 64),
                (high.bucket_block_m, 64),
            )
            if max_avg_m is not None:
                assert _shapes(
                    _plan(
                        target=t,
                        chunk_rows=max_avg_m + 1,
                        top_k=1,
                        num_slots=1,
                        up_block_size=bs,
                        down_block_size=bs,
                    )
                ) == (16, None, None)
            up_only = _plan(target=t, up_block_size=bs, down_block_size=32, **qwen_kw)
            assert up_only.bucket_block_m == 16
            assert up_only.down_plan is None
            assert up_only.up_plan is not None
            assert up_only.up_plan.block_m == 16
            dn_only = _plan(target=t, up_block_size=32, down_block_size=bs, **qwen_kw)
            assert dn_only.bucket_block_m == 16
            assert dn_only.up_plan is None
            assert dn_only.down_plan is not None
            assert dn_only.down_plan.block_m == 16

    # Live SM scaling, asymmetric up/down block_n, default num_sms=0, and active_slots_hint.
    assert _plan(num_sms=48).bucket_block_m > _plan(num_sms=170).bucket_block_m
    asym = _plan(
        chunk_rows=384,
        top_k=2,
        num_slots=12,
        hidden_size=4096,
        intermediate_size=256,
        gate_up_out=128,
        num_sms=170,
    )
    assert asym.up_plan is not None
    assert asym.down_plan is not None
    assert asym.up_plan.block_m == asym.down_plan.block_m == asym.bucket_block_m
    assert asym.up_plan.block_n != asym.down_plan.block_n
    assert _shapes(_plan(num_sms=0)) == _shapes(_plan(num_sms=170))
    hint_kw = {**qwen_kw, "chunk_rows": 128}
    assert (
        _plan(active_slots_hint=16, **hint_kw).bucket_block_m
        > _plan(active_slots_hint=0, **hint_kw).bucket_block_m
    )

    # Custom schedules missing fallback_block_m or empty degrade cleanly.
    no_fb_be = nv_backend.make_backend(
        replace(
            sm120_arch,
            trellis_gemm=WaveSchedule(
                tiles=tuple(e for e in sm120_arch.trellis_gemm.tiles if e.config.block_m != 16)
            ),
        )
    )
    assert _shapes(_plan(backend=no_fb_be, down_block_size=32)) == (16, None, None)
    empty_be = nv_backend.make_backend(replace(sm120_arch, trellis_gemm=WaveSchedule(tiles=())))
    assert _shapes(_plan(backend=empty_be)) == (16, None, None)


def test_prefill_chunk_balance_and_rdna4_schedules() -> None:
    sched, amd_be = moe_contracts, amd_backend.BACKEND
    gfx1200, gfx1201, sm120 = (
        AcceleratorTarget("hip", "gfx1200"),
        AcceleratorTarget("hip", "gfx1201"),
        AcceleratorTarget("cuda", "sm120"),
    )

    def _bpp(hidden: int, inter: int, gu_out: int) -> int:
        return sched.prefill_bytes_per_pair(
            is_int8=True,
            hidden_size=hidden,
            intermediate_size=inter,
            gate_up_out=gu_out,
            logical_elem_bytes=2,
        )

    assert not hasattr(sched, "PREFILL_MAX_PAIRS")
    bpp_qwen4, bpp_mc, bpp_narrow = (
        _bpp(2048, 512, 1024),
        _bpp(4096, 1024, 2048),
        _bpp(256, 256, 512),
    )
    max_pairs_qwen4 = sched.max_prefill_pairs(bpp_qwen4)
    for rows, top_k, bpp, exp_chunk in (
        (4096, 8, bpp_qwen4, 4096),
        (8192, 8, bpp_qwen4, 4096),
        (12288, 8, bpp_qwen4, 6144),
        (600, 64, bpp_mc, 300),
        (8, max_pairs_qwen4 + 1, bpp_qwen4, 1),
        (20_000, 8, 4368, 10_000),
    ):
        assert sched.select_prefill_chunk_rows(rows, top_k, bpp) == exp_chunk
    assert (
        sched.max_prefill_pairs(bpp_narrow) > 65_535,
        sched.max_prefill_pairs(bpp_qwen4, workspace_bytes=bpp_qwen4 * 16),
        sched.select_prefill_chunk_rows(32, 4, bpp_qwen4, workspace_bytes=bpp_qwen4 * 16),
        sched.select_moe_execution_regime(32, 4, bpp_qwen4, workspace_bytes=bpp_qwen4 * 16),
        sched.select_moe_execution_regime(32, 4, bpp_qwen4, workspace_bytes=1),
    ) == (True, 16, 4, ("prefill", 4), ("m1", 1))
    assert sched.select_moe_execution_regime(8, max_pairs_qwen4 + 1, bpp_qwen4) == ("m1", 1)
    assert sched.select_moe_execution_regime(70_000, 1, bpp_narrow) == ("prefill", 70_000)
    assert sched.select_moe_execution_regime(35_000, 2, bpp_narrow) == ("prefill", 35_000)
    for rows, top_k, bpp in (
        (500, 8, 8192),
        (10_000, 8, 9000),
        (20_000, 8, 4096),
        (20_000, 8, 12_000),
    ):
        max_rows = max(1, min(rows, sched.max_prefill_pairs(bpp) // top_k))
        chunk = sched.select_prefill_chunk_rows(rows, top_k, bpp)
        assert 1 <= chunk <= max_rows
        assert sched.cdiv(rows, chunk) == sched.cdiv(rows, max_rows)

    assert sched.moe_2d_tile_grid(4, 70_000, max_grid_x=amd_be.max_grid_x(8)) == (280_000, 1, 1)
    gx_hip, gy_hip, gz_hip = sched.moe_2d_tile_grid(1024, 70_000, max_grid_x=amd_be.max_grid_x(8))
    assert (gz_hip, gy_hip > 1, gx_hip * 8 * 32 <= 0xFFFF_FFFF) == (1, True, True)
    assert nv_backend.BACKEND.max_grid_x(8) == 0x7FFF_FFFF

    assert (
        amd_be.weighted_reduce_warps(gfx1200),
        amd_be.weighted_reduce_warps(gfx1201),
        nv_backend.BACKEND.weighted_reduce_warps(sm120),
    ) == (
        amd_tuning.ARCH_TUNINGS["gfx1200"].weighted_reduce.num_warps,
        amd_tuning.ARCH_TUNINGS["gfx1201"].weighted_reduce.num_warps,
        nv_tuning.ARCH_TUNINGS["sm120"].weighted_reduce.num_warps,
    )
    for inter, expected in (
        (512, (True, 512, 4)),
        (768, (True, 1024, 4)),
        (2048, (True, 2048, 4)),
        (4096, (True, 4096, 8)),
        (6144, (False, 1024, 4)),
    ):
        assert sched.select_int8_activate_schedule(inter) == expected

    def _amd_gluon(
        avg_m: int,
        *,
        fallback_block_m: int = 16,
        down_eligible: bool = True,
        num_slots: int = 1,
        hidden: int = 512,
        inter: int = 512,
        gate_up: int = 1024,
    ) -> moe_contracts.TrellisGluonPrefillPlan | None:
        return amd_be.plan_trellis_gluon_prefill(
            sched.TrellisGluonPrefillInputs(
                target=gfx1201,
                chunk_rows=avg_m * num_slots,
                top_k=1,
                num_slots=num_slots,
                active_slots_hint=0,
                fallback_block_m=fallback_block_m,
                hidden_size=hidden,
                intermediate_size=inter,
                gate_up_out=gate_up,
                up_block_size=256,
                down_block_size=256,
                down_eligible=down_eligible,
            )
        )

    bms: list[int] = []
    for avg_m in (16, 64, 128, 256, 512):
        g_plan = _amd_gluon(avg_m)
        assert g_plan is not None
        assert g_plan.up_plan is not None
        assert g_plan.bucket_block_m == g_plan.up_plan.block_m
        if bms:
            assert g_plan.bucket_block_m >= bms[-1]
        bms.append(g_plan.bucket_block_m)
    assert bms[0] < 64
    assert bms[-1] >= 128
    wide_plan = _amd_gluon(512, num_slots=4, hidden=2048, inter=1024, gate_up=2048)
    assert wide_plan is not None
    assert wide_plan.bucket_block_m == 256
    capped_amd_be = amd_backend.make_backend(
        replace(amd_tuning.ARCH_TUNINGS["gfx1201"], trellis_gemm_max_avg_m=DispatchThreshold(64))
    )
    g_over = capped_amd_be.plan_trellis_gluon_prefill(
        sched.TrellisGluonPrefillInputs(
            target=gfx1201,
            chunk_rows=65,
            top_k=1,
            num_slots=1,
            active_slots_hint=0,
            fallback_block_m=64,
            hidden_size=512,
            intermediate_size=512,
            gate_up_out=1024,
            up_block_size=256,
            down_block_size=256,
            down_eligible=True,
        )
    )
    assert g_over is not None
    assert (g_over.up_plan, g_over.down_plan) == (None, None)
    fb_plan = _amd_gluon(16, fallback_block_m=16, down_eligible=False)
    assert fb_plan is not None
    assert fb_plan.up_plan is not None
    assert (fb_plan.bucket_block_m, fb_plan.up_plan.block_m, fb_plan.down_plan) == (16, 16, None)
    no_fb_plan = _amd_gluon(32, fallback_block_m=512, down_eligible=False)
    assert no_fb_plan is not None
    assert (no_fb_plan.up_plan, no_fb_plan.down_plan) == (None, None)
    for target in (gfx1200, gfx1201):
        small_in = sched.Int8PrefillInputs(
            target=target,
            chunk_rows=8,
            top_k=2,
            num_slots=1,
            active_slots_hint=0,
            hidden_size=2048,
            intermediate_size=1024,
            gate_up_out=2048,
        )
        large_in = sched.Int8PrefillInputs(
            target=target,
            chunk_rows=256,
            top_k=2,
            num_slots=1,
            active_slots_hint=0,
            hidden_size=2048,
            intermediate_size=1024,
            gate_up_out=2048,
        )
        assert amd_be.plan_int8_prefill(small_in).block_m <= 32
        assert amd_be.plan_int8_prefill(large_in).block_m == 128


def test_vendor_backend_int8_compiler_flags_and_batch_x_loads() -> None:
    sched, amd_be, nv_be = moe_contracts, amd_backend.BACKEND, nv_backend.BACKEND
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    unknown_hip = AcceleratorTarget("hip", "gfx999")
    sm120 = AcceleratorTarget("cuda", "sm120")

    amd_prefill = amd_be.plan_int8_prefill(
        sched.Int8PrefillInputs(gfx1201, 256, 2, 1, 0, 2048, 1024, 2048)
    )
    unknown_prefill = amd_be.plan_int8_prefill(
        sched.Int8PrefillInputs(unknown_hip, 256, 2, 1, 0, 2048, 1024, 2048)
    )
    nv_prefill = nv_be.plan_int8_prefill(
        sched.Int8PrefillInputs(sm120, 256, 2, 1, 0, 2048, 1024, 2048)
    )
    assert (amd_prefill.lds_only_fences, amd_prefill.use_iterative_ilp) == (True, True)
    assert (unknown_prefill.lds_only_fences, unknown_prefill.use_iterative_ilp) == (False, False)
    assert (nv_prefill.lds_only_fences, nv_prefill.use_iterative_ilp) == (False, False)

    amd_batched = amd_be.plan_int8_moe(
        sched.Int8MoEPlanInputs(gfx1201, 16, 8, 64, 0, 2, 2048, 1024, 2048, True, True)
    )
    amd_m1 = amd_be.plan_int8_moe(
        sched.Int8MoEPlanInputs(gfx1201, 1, 8, 64, 0, 2, 2048, 1024, 2048, True, True)
    )
    nv_batched = nv_be.plan_int8_moe(
        sched.Int8MoEPlanInputs(sm120, 16, 8, 64, 0, 2, 2048, 1024, 2048, True, True)
    )
    assert amd_batched.gemv_plan is not None
    assert amd_batched.gemv_plan.up_schedule.batch_x_loads
    assert amd_m1.gemv_plan is not None
    assert not amd_m1.gemv_plan.up_schedule.batch_x_loads
    assert nv_batched.gemv_plan is not None
    assert not nv_batched.gemv_plan.up_schedule.batch_x_loads


@pytest.mark.gpu
@REQUIRE_MOE_GPU
def test_compile_dynamic_active_slots_hint_single_frame() -> None:
    torch.manual_seed(1015)
    w = _int8_weights(4, 64, 64, dtype=_FP32, device="cuda", seed=1016)
    torch._dynamo.reset()
    try:
        counter = CompileCounter()
        compiled = torch.compile(
            lambda inp, ids, wts: call_moe(inp, w, ids, wts, active_slots_hint=inp.shape[0]),
            backend=counter,
            fullgraph=True,
            dynamic=True,
        )
        for rows in (3, 5, 7):
            x = torch.randn((rows, 64), device="cuda", dtype=_FP32)
            ids = torch.randint(0, 4, (rows, 2), device="cuda", dtype=_INT64)
            wts = torch.full((rows, 2), 0.5, device="cuda", dtype=_FP32)
            assert_matches_reference(
                compiled(x, ids, wts),
                reference_for_weights(x, w, ids, wts),
                weight_format="convrot_int8",
                dtype=_FP32,
            )
        assert counter.frame_count == 1
    finally:
        torch._dynamo.reset()


@pytest.mark.gpu
@REQUIRE_MOE_GPU
def test_swiglu_clamped_symfloat_dynamic_compile() -> None:
    torch.manual_seed(1120)
    w = _int8_weights(
        3,
        64,
        64,
        activation_fn="swiglu",
        gate_bound=3.0,
        up_bound=4.0,
        dtype=_FP32,
        device="cuda",
        seed=1121,
    )
    x = torch.randn((3, 64), device="cuda", dtype=_FP32) * 3.0
    ids = torch.tensor([[0, 1], [1, 2], [2, 0]], device="cuda", dtype=_INT64)
    wts = torch.full((3, 2), 0.5, device="cuda", dtype=_FP32)
    err_types = (ValueError, RuntimeError, torch._dynamo.exc.TorchDynamoException)

    def _op_fn(inp: torch.Tensor, bound: float) -> torch.Tensor:
        return _moe_op(
            inp,
            ids,
            wts,
            w,
            activation="swiglu",
            up_first=False,
            act_params=[bound, bound, 1.0, 0.0],
        )

    def _pub_dyn(inp: torch.Tensor, bound: float) -> torch.Tensor:
        return moe_ffn(
            inp,
            w.gate_up,
            w.down,
            ids,
            wts,
            activation=Activation.swiglu(gate_bound=bound, up_bound=bound),
        )

    torch._dynamo.reset()
    try:
        comp_op = torch.compile(_op_fn, backend="eager", fullgraph=True, dynamic=True)
        for bound in (2.0, 5.5, 9.25, math.inf):
            gb = None if math.isinf(bound) else bound
            ref_y = reference_for_weights(x, replace(w, gate_bound=gb, up_bound=gb), ids, wts)
            assert_matches_reference(
                comp_op(x, bound), ref_y, weight_format="convrot_int8", dtype=_FP32
            )
        for bad_bound in (0.0, -1.0, -math.inf, math.nan):
            _raises(err_types, None, comp_op, x, bad_bound)
            torch._dynamo.reset()
            _raises(
                err_types,
                None,
                torch.compile(_op_fn, backend="eager", fullgraph=True, dynamic=True),
                x,
                bad_bound,
            )

        torch._dynamo.reset()
        comp_pub_dyn = torch.compile(_pub_dyn, backend="eager", fullgraph=True, dynamic=True)
        assert comp_pub_dyn(x, 2.0).shape == x.shape
        for bad_bound in (0.0, -1.0, math.inf, -math.inf, math.nan):
            _raises(err_types, None, comp_pub_dyn, x, bad_bound)

        torch._dynamo.reset()
        pub_counter = CompileCounter()
        comp_pub = torch.compile(
            lambda inp, r_ids, r_wts: call_moe(inp, w, r_ids, r_wts),
            backend=pub_counter,
            fullgraph=True,
            dynamic=True,
        )
        for rows in (5, 7, 11):
            xr = torch.randn((rows, 64), device="cuda", dtype=_FP32) * 2.5
            ir = torch.randint(0, 3, (rows, 2), device="cuda", dtype=_INT64)
            wr = torch.full((rows, 2), 0.5, device="cuda", dtype=_FP32)
            assert_matches_reference(
                comp_pub(xr, ir, wr),
                reference_for_weights(xr, w, ir, wr),
                weight_format="convrot_int8",
                dtype=_FP32,
            )
        assert pub_counter.frame_count == 1
    finally:
        torch._dynamo.reset()
