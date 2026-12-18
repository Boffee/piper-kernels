"""CPU, FakeTensor, meta dispatch, validation, reference, and schedule-policy tests for MoE."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import partial

import pytest
import torch
from _accelerators import forbid_triton_driver
from torch._dynamo.testing import CompileCounter
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import Activation, PreparedActivation, moe_ffn, prepare_input
from piper_kernels.ops._moe import contracts as moe_contracts
from piper_kernels.ops._moe import reference as moe_reference
from piper_kernels.ops._moe._amd import backend as amd_backend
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


def _to_fake_weight(
    fake_mode: FakeTensorMode,
    weight: torch.Tensor,
    *,
    device: str,
) -> torch.Tensor:
    if isinstance(weight, QuantizedWeight):
        tensors, metadata = weight.as_storage()
        fake_tensors = {
            name: fake_mode.from_tensor(buf).to(device) for name, buf in tensors.items()
        }
        return type(weight).from_storage(fake_tensors, metadata)
    return fake_mode.from_tensor(weight).to(device)


def test_from_hp_and_from_quantized_zero_copy_slab() -> None:
    weights = make_moe_weights(
        4,
        128,
        192,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        seed=74,
    )
    assert weights.weight_format == "convrot_int8"
    assert weights.num_slots == 4
    assert weights.hidden_size == 128
    assert weights.intermediate_size == 192

    wrapped = MoEFixture.from_quantized(
        weights.gate_up_qdata,
        weights.gate_up_scale.unsqueeze(-1),
        weights.down_qdata,
        weights.down_scale.unsqueeze(-1),
        logical_dtype=weights.logical_dtype,
        group_size=weights.group_size,
        activation_fn=weights.activation_fn,
        up_first=weights.up_first,
    )
    assert wrapped.weight_format == "convrot_int8"
    assert wrapped.gate_up_qdata.data_ptr() == weights.gate_up_qdata.data_ptr()
    assert wrapped.gate_up_scale.data_ptr() == weights.gate_up_scale.data_ptr()
    assert wrapped.down_qdata.data_ptr() == weights.down_qdata.data_ptr()
    assert wrapped.down_scale.data_ptr() == weights.down_scale.data_ptr()


def test_validation_errors_leave_caller_out_untouched() -> None:
    weights = make_moe_weights(
        3, 128, 128, weight_format="convrot_int8", group_size=64, dtype=torch.bfloat16, seed=21
    )
    trellis_weights = make_trellis_moe_weights(
        3, 128, 128, group_size=64, dtype=torch.float16, seed=22
    )
    x = torch.randn((1, 128), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.6, 0.4]], dtype=torch.bfloat16)
    sentinel = torch.full((1, 128), -0.0, dtype=torch.bfloat16)
    out = sentinel.clone()
    before_bits = out.view(torch.uint16).clone()

    with pytest.raises(ValueError, match="out tensor"):
        call_moe(x, weights, topk_ids, topk_weights, out=None, accumulate=True)
    with pytest.raises(ValueError, match="out tensor"):
        call_moe(x, weights, topk_ids, topk_weights, out=torch.empty((1, 128), dtype=torch.float32))
    with pytest.raises(ValueError, match="out tensor"):
        call_moe(
            x,
            weights,
            topk_ids,
            topk_weights,
            out=torch.empty((1, 256), dtype=torch.bfloat16)[:, ::2],
        )

    prep_data = torch.zeros((1, 128), dtype=torch.int8)
    prep_scale = torch.ones((1,), dtype=torch.float32)
    bad_dtype_prep = PreparedActivation(
        format="convrot_int8",
        data=prep_data.to(torch.float32),
        scale=prep_scale,
        logical_dtype=weights.logical_dtype,
        leading_shape=(1,),
        in_features=128,
        group_size=weights.group_size,
    )
    bad_noncontig_prep = PreparedActivation(
        format="convrot_int8",
        data=torch.zeros((1, 256), dtype=torch.int8)[:, ::2],
        scale=prep_scale,
        logical_dtype=weights.logical_dtype,
        leading_shape=(1,),
        in_features=128,
        group_size=weights.group_size,
    )
    bad_missing_scale = PreparedActivation(
        format="convrot_int8",
        data=prep_data,
        scale=None,
        logical_dtype=weights.logical_dtype,
        leading_shape=(1,),
        in_features=128,
        group_size=weights.group_size,
    )
    for bad_prep in (bad_dtype_prep, bad_noncontig_prep, bad_missing_scale):
        with pytest.raises(ValueError, match="PreparedActivation"):
            call_moe(
                bad_prep,
                weights,
                topk_ids,
                topk_weights,
                out=out,
                accumulate=True,
            )
        assert torch.equal(out.view(torch.uint16), before_bits)

    bad_fp16_prep = PreparedActivation(
        format="unquantized",
        data=torch.zeros((1, 128), dtype=torch.float16),
        scale=None,
        logical_dtype=torch.float16,
        leading_shape=(1,),
        in_features=128,
        group_size=0,
    )
    with pytest.raises(ValueError, match="PreparedActivation"):
        call_moe(
            bad_fp16_prep,
            trellis_weights,
            topk_ids,
            topk_weights.to(torch.float16),
        )

    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="gradients"):
            call_moe(
                x.clone().requires_grad_(True),
                weights,
                topk_ids,
                topk_weights,
                out=out,
                accumulate=True,
            )
        with pytest.raises(RuntimeError, match="gradients"):
            call_moe(
                x,
                weights,
                topk_ids,
                topk_weights.clone().requires_grad_(True),
                out=out,
                accumulate=True,
            )
        with pytest.raises(RuntimeError, match="autograd"):
            call_moe(
                PreparedActivation(
                    format="convrot_int8",
                    data=torch.zeros((1, 128), dtype=torch.int8),
                    scale=torch.ones((1,), dtype=torch.float32, requires_grad=True),
                    logical_dtype=torch.float16,
                    leading_shape=(1,),
                    in_features=128,
                    group_size=64,
                ),
                trellis_weights,
                topk_ids,
                topk_weights.to(torch.float16),
            )
        with pytest.raises(RuntimeError, match="gradients"):
            call_moe(
                x,
                weights,
                topk_ids,
                topk_weights,
                out=torch.zeros((1, 128), dtype=torch.bfloat16, requires_grad=True),
                accumulate=True,
            )
    assert torch.equal(out.view(torch.uint16), before_bits)


def test_rejected_inplace_calls_preserve_out_version() -> None:
    torch.manual_seed(22)
    weights = make_moe_weights(
        3, 128, 128, weight_format="convrot_int8", group_size=64, dtype=torch.bfloat16, seed=21
    )
    x = torch.randn((1, 128), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.6, 0.4]], dtype=torch.bfloat16)
    alias_out = weights.gate_up_scale[0, :64].view(torch.bfloat16).view(1, 128)

    # Rejected mutating calls never bump out._version or break saved autograd graphs.
    for ctx_factory in (torch.enable_grad, torch.no_grad, torch.inference_mode):
        tracked_out = torch.ones((1, 128), dtype=torch.bfloat16)
        grad_leaf = torch.ones((1, 128), dtype=torch.bfloat16, requires_grad=True)
        saved = (grad_leaf * tracked_out).sum()
        with ctx_factory(), pytest.raises(ValueError, match="topk_ids"):
            call_moe(x, weights, topk_ids.float(), topk_weights, out=tracked_out, accumulate=True)
        assert tracked_out._version == 0
        saved.backward()
        assert grad_leaf.grad is not None

        alias_before = alias_out.clone()
        alias_ver = alias_out._version
        with ctx_factory(), pytest.raises(ValueError, match="alias"):
            call_moe(x, weights, topk_ids, topk_weights, out=alias_out)
        assert alias_out._version == alias_ver
        assert torch.equal(alias_out, alias_before)

    normal_out = torch.full_like(x, 3.0)
    normal_before = normal_out.clone()
    v_before = normal_out._version
    for ctx_factory in (torch.no_grad, torch.inference_mode):
        with (
            ctx_factory(),
            pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"),
        ):
            call_moe(x, weights, topk_ids, topk_weights, out=normal_out)
        assert normal_out._version == v_before
        assert torch.equal(normal_out, normal_before)


@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [
        ("convrot_int8", 64),
        ("convrot_trellis", 64),
    ],
)
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)],
)
def test_reference_parity_formats_activations_and_gate_order(
    weight_format: MoEFormat,
    group_size: int,
    activation_fn: ActivationKind,
    up_first: bool,
) -> None:
    torch.manual_seed(30 + group_size + int(up_first))
    weights = make_moe_weights(
        3,
        128,
        128,
        weight_format=weight_format,
        group_size=group_size,
        activation_fn=activation_fn,
        up_first=up_first,
        dtype=torch.bfloat16,
        seed=40 + group_size,
    )
    x = torch.randn((1, 128), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[2, 0]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.65, 0.35]], dtype=torch.bfloat16)

    actual = reference_for_weights(x, weights, topk_ids, topk_weights)
    oracle = independent_moe_oracle(x, weights, topk_ids, topk_weights)
    assert_matches_reference(actual, oracle, weight_format=weight_format, dtype=torch.bfloat16)

    if weight_format == "convrot_int8" and activation_fn == "swiglu" and not up_first:
        w_scale_fp16 = MoEFixture.from_quantized(
            torch.full((1, 128, 64), 1, dtype=torch.int8),
            torch.full((1, 128), 0.125, dtype=torch.float32),
            torch.full((1, 64, 64), 1, dtype=torch.int8),
            torch.full((1, 64), 1e4, dtype=torch.float32),
            logical_dtype=torch.float16,
            group_size=64,
        )
        x_scale = torch.ones((1, 64), dtype=torch.float16)
        s_ids = torch.zeros((1, 1), dtype=torch.int64)
        s_wts = torch.full((1, 1), 1e-4, dtype=torch.float16)
        out_fp32_route = reference_for_weights(x_scale, w_scale_fp16, s_ids, s_wts)
        oracle_fp32_route = independent_moe_oracle(x_scale, w_scale_fp16, s_ids, s_wts)
        assert torch.isfinite(out_fp32_route).all()
        assert torch.isfinite(oracle_fp32_route).all()
        torch.testing.assert_close(out_fp32_route, oracle_fp32_route, rtol=1e-2, atol=1.0)


def test_reference_up_first_symmetry() -> None:
    up_hp, down_hp = make_dense_weights(2, 128, 128, dtype=torch.float32, seed=55)
    gate_half, up_half = up_hp.chunk(2, dim=1)
    swapped_hp = torch.cat([up_half, gate_half], dim=1).contiguous()
    w_gate_first = MoEFixture.from_hp(
        up_hp, down_hp, weight_format="convrot_int8", group_size=64, up_first=False
    )
    w_up_first = MoEFixture.from_hp(
        swapped_hp, down_hp, weight_format="convrot_int8", group_size=64, up_first=True
    )
    x = torch.randn((1, 128), dtype=torch.float32)
    topk_ids = torch.tensor([[0, 1]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.7, 0.3]], dtype=torch.float32)
    out_gate_first = reference_for_weights(x, w_gate_first, topk_ids, topk_weights)
    out_up_first = reference_for_weights(x, w_up_first, topk_ids, topk_weights)
    torch.testing.assert_close(out_gate_first, out_up_first, rtol=1e-5, atol=1e-5)


def test_reference_slot_indirection_misses_accumulate_and_strided_out() -> None:
    weights = make_moe_weights(
        4, 128, 128, weight_format="convrot_int8", group_size=64, dtype=torch.float32, seed=71
    )
    x = torch.randn((1, 128), dtype=torch.float32)
    expert_to_slot = torch.tensor([2, -1, 0, -1, 3, -1], dtype=torch.int32)
    topk_ids = torch.tensor([[1, 2, 99, -2]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.2, 0.5, 0.2, 0.1]], dtype=torch.float32)

    backing = torch.full((1, 144), float("nan"), dtype=torch.float32)
    out_view = backing[:, :128]
    out_view.fill_(1.5)
    expected = independent_moe_oracle(
        x,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=expert_to_slot,
        out=out_view,
        accumulate=True,
    )
    actual = moe_reference.moe_ffn_reference(
        x,
        topk_ids,
        topk_weights,
        weights.gate_up_qdata,
        weights.gate_up_scale,
        weights.down_qdata,
        weights.down_scale,
        expert_to_slot,
        out=out_view,
        accumulate=True,
        group_size=weights.group_size,
    )
    assert actual is out_view
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    assert torch.isnan(backing[:, 128:]).all()

    all_miss_ids = torch.tensor([[1, 3, -1, 42]], dtype=torch.int32)
    neg_zero = torch.full((1, 128), -0.0, dtype=torch.float32)
    moe_reference.moe_ffn_reference(
        x,
        all_miss_ids,
        topk_weights,
        weights.gate_up_qdata,
        weights.gate_up_scale,
        weights.down_qdata,
        weights.down_scale,
        expert_to_slot,
        out=neg_zero,
        accumulate=True,
        group_size=weights.group_size,
    )
    assert torch.signbit(neg_zero).all()

    zero_backing = torch.full((1, 144), float("nan"), dtype=torch.float32)
    zero_view = zero_backing[:, :128]
    moe_reference.moe_ffn_reference(
        x,
        all_miss_ids,
        topk_weights,
        weights.gate_up_qdata,
        weights.gate_up_scale,
        weights.down_qdata,
        weights.down_scale,
        expert_to_slot,
        out=zero_view,
        accumulate=False,
        group_size=weights.group_size,
    )
    assert torch.equal(zero_view, torch.zeros_like(zero_view))
    assert torch.isnan(zero_backing[:, 128:]).all()


def test_meta_dispatch_and_validation() -> None:
    # device="meta" dispatch for functional and in-place custom ops.
    meta_w = MoEFixture.from_quantized(
        torch.empty((2, 256, 128), dtype=torch.int8, device="meta"),
        torch.empty((2, 256), dtype=torch.float32, device="meta"),
        torch.empty((2, 128, 128), dtype=torch.int8, device="meta"),
        torch.empty((2, 128), dtype=torch.float32, device="meta"),
        logical_dtype=torch.bfloat16,
        group_size=64,
    )
    meta_x = torch.empty((1, 128), dtype=torch.bfloat16, device="meta")
    meta_ids = torch.empty((1, 2), dtype=torch.int64, device="meta")
    meta_wts = torch.empty((1, 2), dtype=torch.bfloat16, device="meta")
    meta_out = call_moe(meta_x, meta_w, meta_ids, meta_wts)
    assert meta_out.device.type == "meta"
    assert meta_out.shape == (1, 128)
    assert meta_out.dtype is torch.bfloat16
    meta_inplace = torch.empty_like(meta_x)
    assert (
        call_moe(meta_x, meta_w, meta_ids, meta_wts, out=meta_inplace, accumulate=True)
        is meta_inplace
    )
    for ctx_factory in (torch.enable_grad, torch.no_grad, torch.inference_mode):
        v_meta = meta_inplace._version
        with ctx_factory(), pytest.raises(ValueError, match="topk_weights"):
            call_moe(meta_x, meta_w, meta_ids, meta_wts.to(torch.int32), out=meta_inplace)
        assert meta_inplace._version == v_meta


def test_overlapping_out_and_weight_aliasing_rejected_before_mutation() -> None:
    # Reject overlapping output rows before mutation.
    w_overlap = make_moe_weights(
        2, 64, 64, weight_format="convrot_int8", group_size=64, dtype=torch.float32, seed=120
    )
    x3 = torch.randn((3, 64), dtype=torch.float32)
    ids3 = torch.tensor([[0, 1], [1, 0], [0, 0]], dtype=torch.int64)
    wts3 = torch.tensor([[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]], dtype=torch.float32)

    expand_backing = torch.full((1, 64), 3.25, dtype=torch.float32)
    with pytest.raises(ValueError, match="overlap"):
        call_moe(x3, w_overlap, ids3, wts3, out=expand_backing.expand(3, 64), accumulate=False)
    assert torch.equal(expand_backing, torch.full((1, 64), 3.25, dtype=torch.float32))

    half_stride_backing = torch.full((4, 64), 2.5, dtype=torch.float32)
    with pytest.raises(ValueError, match="overlap"):
        call_moe(
            x3,
            w_overlap,
            ids3,
            wts3,
            out=torch.as_strided(half_stride_backing, (3, 64), (32, 1)),
            accumulate=True,
        )
    assert torch.equal(half_stride_backing, torch.full((4, 64), 2.5, dtype=torch.float32))

    # out aliasing weight storage is rejected before mutation (including empty routing).
    x1 = torch.randn((1, 64), dtype=torch.float32)
    ids1 = torch.tensor([[0, 1]], dtype=torch.int64)
    aliased_scale_backing = torch.ones((2, 64), dtype=torch.float32)
    w_int8 = MoEFixture.from_quantized(
        torch.zeros((2, 128, 64), dtype=torch.int8),
        torch.ones((2, 128), dtype=torch.float32),
        torch.zeros((2, 64, 64), dtype=torch.int8),
        aliased_scale_backing,
        logical_dtype=torch.float32,
        group_size=64,
    )
    with pytest.raises(ValueError, match="alias weight storage"):
        call_moe(x1, w_int8, ids1[:, :0], wts3[:1, :0], out=aliased_scale_backing[:1])
    assert torch.equal(aliased_scale_backing, torch.ones((2, 64), dtype=torch.float32))

    # aot_eager functionalization must also reject weight-aliasing out before copying back.
    @torch.compile(fullgraph=True, backend="aot_eager")
    def compiled_weight_alias(inp: torch.Tensor) -> torch.Tensor:
        return call_moe(inp, w_int8, ids1, wts3[:1], out=aliased_scale_backing[1:])

    with pytest.raises(Exception, match="alias weight storage"):
        compiled_weight_alias(x1)
    assert torch.equal(aliased_scale_backing, torch.ones((2, 64), dtype=torch.float32))


def test_cpu_inference_mode_and_direct_custom_ops() -> None:
    weights = make_trellis_moe_weights(2, 64, 64, group_size=16, dtype=torch.float16, seed=130)
    trellis_kwargs = {
        "group_size": weights.group_size,
        "activation": weights.activation_fn,
        "up_first": weights.up_first,
        "gate_up_block_scales": weights.gate_up_block_scales,
        "down_block_scales": weights.down_block_scales,
        "gate_up_row_offsets": weights.gate_up_row_offsets,
        "down_row_offsets": weights.down_row_offsets,
        "gate_up_slot_offsets": weights.gate_up_slot_offsets,
        "down_slot_offsets": weights.down_slot_offsets,
        "gate_up_block_size": weights.gate_up_block_size,
        "down_block_size": weights.down_block_size,
    }
    x = torch.randn((1, 64), dtype=torch.float16)
    ids = torch.tensor([[0, 1]], dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], dtype=torch.float16)

    with torch.inference_mode():
        inf_out = torch.full((2, 64), 4.0, dtype=torch.float16)
    x2 = torch.randn((2, 64), dtype=torch.float16)
    ids2 = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    wts2 = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float16)
    with pytest.raises(RuntimeError, match="InferenceMode"):
        call_moe(x2, weights, ids2, wts2, out=inf_out, accumulate=False)
    assert torch.equal(inf_out, torch.full((2, 64), 4.0, dtype=torch.float16))

    with pytest.raises(RuntimeError, match="InferenceMode"):
        call_moe(x2, weights, ids2[:, :0], wts2[:, :0], out=inf_out, accumulate=False)
    assert torch.equal(inf_out, torch.full((2, 64), 4.0, dtype=torch.float16))

    # Direct custom-op validation before mutation.
    bad_out = torch.full((1, 5), 9.0, dtype=torch.float16)
    with pytest.raises(ValueError, match="out tensor"):
        torch.ops.piper_kernels.moe_ffn_(
            x,
            ids[:, :0],
            wts[:, :0],
            weights.gate_up_qdata,
            weights.gate_up_scale,
            weights.down_qdata,
            weights.down_scale,
            bad_out,
            **trellis_kwargs,
        )
    assert torch.equal(bad_out, torch.full((1, 5), 9.0, dtype=torch.float16))

    # Dangling prepared_scale and unquantized non-None scale rejection.
    unquant_w = make_moe_weights(
        2, 64, 64, weight_format="unquantized", group_size=0, dtype=torch.float16, seed=82
    )
    with torch.enable_grad(), pytest.raises(ValueError, match="scale must be None"):
        call_moe(
            PreparedActivation(
                format="unquantized",
                data=torch.zeros((1, 64), dtype=torch.float16),
                scale=torch.ones((1,), dtype=torch.float32, requires_grad=True),
                logical_dtype=torch.float16,
                leading_shape=(1,),
                in_features=64,
                group_size=0,
            ),
            unquant_w,
            ids,
            wts,
        )
    with pytest.raises(ValueError, match="scale must be None"):
        torch.ops.piper_kernels.moe_ffn(
            x,
            ids,
            wts,
            weights.gate_up_qdata,
            weights.gate_up_scale,
            weights.down_qdata,
            weights.down_scale,
            prepared_scale=torch.ones((1,), dtype=torch.float32),
            **trellis_kwargs,
        )

    # Direct custom ops also enforce inference-only autograd guards.
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="gradients"):
            torch.ops.piper_kernels.moe_ffn(
                x.clone().requires_grad_(True),
                ids,
                wts,
                weights.gate_up_qdata,
                weights.gate_up_scale,
                weights.down_qdata,
                weights.down_scale,
                **trellis_kwargs,
            )
        grad_out = torch.ones_like(x, requires_grad=True)
        with pytest.raises(RuntimeError, match="gradients"):
            torch.ops.piper_kernels.moe_ffn_(
                x,
                ids,
                wts,
                weights.gate_up_qdata,
                weights.gate_up_scale,
                weights.down_qdata,
                weights.down_scale,
                grad_out,
                **trellis_kwargs,
            )
        assert torch.equal(grad_out, torch.ones_like(grad_out))
        assert grad_out._version == 0


def test_cpu_metadata_and_autocast_edge_cases() -> None:
    weights = make_moe_weights(
        2, 64, 64, weight_format="convrot_int8", group_size=16, dtype=torch.float16, seed=132
    )
    x = torch.randn((1, 64), dtype=torch.float16)
    ids = torch.tensor([[0, 1]], dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], dtype=torch.float16)

    with pytest.raises(TypeError, match="bool"):
        call_moe(
            x,
            weights,
            ids,
            wts,
            out=torch.empty_like(x),
            accumulate=torch.tensor(True),  # type: ignore[arg-type]
        )

    neg_backing = torch.full((1, 64), 2.0, dtype=torch.float16)
    with pytest.raises(ValueError, match="negated or conjugated"):
        call_moe(x, weights, ids, wts, out=torch._neg_view(neg_backing), accumulate=False)
    assert torch.equal(neg_backing, torch.full((1, 64), 2.0, dtype=torch.float16))

    raw_x = torch.randn((1, 64), dtype=torch.float16)
    raw_wts = torch.tensor([[0.6, 0.4]], dtype=torch.float16)
    assert torch.equal(
        reference_for_weights(torch._neg_view(raw_x), weights, ids, torch._neg_view(raw_wts)),
        reference_for_weights(-raw_x, weights, ids, -raw_wts),
    )

    up_ok, down_ok = make_dense_weights(1, 64, 64, dtype=torch.float16, seed=131)
    with pytest.raises(TypeError, match="bool"):
        Activation.swiglu(up_first=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="activation must be an Activation"):
        moe_ffn(x, up_ok, down_ok, ids, wts, activation="swiglu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strided"):
        ConvRotInt8Tensor.from_hp(up_ok.to_sparse(), group_size=64)

    # Post-rotation overflow in from_hp raises ValueError.
    sign16 = torch.tensor(
        [1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, -1, -1, -1, 1], dtype=torch.float32
    )
    up_overflow = sign16.repeat(1, 32, 1) * 1e38
    with pytest.raises(ValueError, match="non-finite"):
        ConvRotInt8Tensor.from_hp(up_overflow, group_size=16)

    # INT8 reduction width limit on meta device (K > 131_071 rejected by moe_ffn).
    wide_gu = ConvRotInt8Tensor.from_quantized(
        torch.empty((1, 32, 131_328), dtype=torch.int8, device="meta"),
        torch.empty((1, 32), dtype=torch.float32, device="meta"),
        group_size=16,
        logical_dtype=torch.bfloat16,
    )
    wide_dn = ConvRotInt8Tensor.from_quantized(
        torch.empty((1, 131_328, 16), dtype=torch.int8, device="meta"),
        torch.empty((1, 131_328), dtype=torch.float32, device="meta"),
        group_size=16,
        logical_dtype=torch.bfloat16,
    )
    with pytest.raises(ValueError, match="131071"):
        moe_ffn(
            torch.empty((1, 131_328), dtype=torch.bfloat16, device="meta"),
            wide_gu,
            wide_dn,
            torch.empty((1, 1), dtype=torch.int64, device="meta"),
            torch.empty((1, 1), dtype=torch.bfloat16, device="meta"),
        )


def test_faketensor_cuda_prepare_and_moe_ffn_all_formats() -> None:
    # FakeTensorMode on cuda covers prepare_input and moe_ffn without touching GPU drivers.
    for fmt, gs in (
        ("convrot_int8", 64),
        ("convrot_trellis", 64),
    ):
        w_fmt = make_moe_weights(
            2,
            64,
            64,
            weight_format=fmt,  # type: ignore[arg-type]
            group_size=gs,
            dtype=torch.bfloat16,
            seed=140 + gs,
        )
        with FakeTensorMode() as fake_mode, forbid_triton_driver():
            fx = torch.empty((1, 64), device="cuda", dtype=torch.bfloat16)
            fids = torch.empty((1, 2), device="cuda", dtype=torch.int64)
            fwts = torch.empty((1, 2), device="cuda", dtype=torch.bfloat16)
            fake_w = MoEFixture.from_quantized(
                fake_mode.from_tensor(w_fmt.gate_up_qdata).to("cuda"),
                fake_mode.from_tensor(w_fmt.gate_up_scale).to("cuda"),
                fake_mode.from_tensor(w_fmt.down_qdata).to("cuda"),
                fake_mode.from_tensor(w_fmt.down_scale).to("cuda"),
                logical_dtype=torch.bfloat16,
                group_size=w_fmt.group_size,
                gate_up_block_scales=(
                    None
                    if w_fmt.gate_up_block_scales is None
                    else fake_mode.from_tensor(w_fmt.gate_up_block_scales).to("cuda")
                ),
                down_block_scales=(
                    None
                    if w_fmt.down_block_scales is None
                    else fake_mode.from_tensor(w_fmt.down_block_scales).to("cuda")
                ),
                gate_up_row_offsets=(
                    None
                    if w_fmt.gate_up_row_offsets is None
                    else fake_mode.from_tensor(w_fmt.gate_up_row_offsets).to("cuda")
                ),
                down_row_offsets=(
                    None
                    if w_fmt.down_row_offsets is None
                    else fake_mode.from_tensor(w_fmt.down_row_offsets).to("cuda")
                ),
                gate_up_slot_offsets=(
                    None
                    if w_fmt.gate_up_slot_offsets is None
                    else fake_mode.from_tensor(w_fmt.gate_up_slot_offsets).to("cuda")
                ),
                down_slot_offsets=(
                    None
                    if w_fmt.down_slot_offsets is None
                    else fake_mode.from_tensor(w_fmt.down_slot_offsets).to("cuda")
                ),
                gate_up_block_size=w_fmt.gate_up_block_size,
                down_block_size=w_fmt.down_block_size,
            )
            fprep = prep_moe(fx, fake_w)
            fout = call_moe(fprep, fake_w, fids, fwts)
            assert fout.shape == (1, 64)
            assert fout.dtype is torch.bfloat16
            assert fout.device.type == "cuda"


def test_moe_import_avoids_cuda_probes_and_rejects_cpu_compute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CPU MoE compute rejects cleanly without CUDA probes or output mutation.

    Cold-process import isolation (torchao-free, lazy DTensor, zero CUDA init) is
    verified in tests/triton/test_optional_dependencies.py.
    """
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda *_a: (_ for _ in ()).throw(AssertionError("probe")),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_a: (_ for _ in ()).throw(AssertionError("probe")),
    )
    assert PreparedActivation.__name__ == "PreparedActivation"
    torch.manual_seed(7)
    gate_up_hp = torch.randn((3, 256, 128), dtype=torch.bfloat16) * 0.1
    down_hp = torch.randn((3, 128, 128), dtype=torch.bfloat16) * 0.1
    gu_int8 = ConvRotInt8Tensor.from_hp(gate_up_hp, group_size=64)
    dn_int8 = ConvRotInt8Tensor.from_hp(down_hp, group_size=64)
    assert gu_int8.shape == (3, 256, 128)
    x = torch.randn((1, 128), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 2, 1]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.5, 0.5, 0.25]], dtype=torch.bfloat16)
    out = torch.full((1, 128), 0.25, dtype=torch.bfloat16)
    out_before = out.clone()
    v_before = out._version
    for call in (
        lambda: prepare_input(x, gu_int8),
        lambda: moe_ffn(x, gu_int8, dn_int8, topk_ids, topk_weights, out=out, accumulate=True),
    ):
        with pytest.raises(ValueError, match=r"CUDA|GPU|device|CPU|supported"):
            call()
    assert torch.equal(out, out_before)
    assert out._version == v_before


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_reference_trellis_layouts_dtypes_block_sizes(
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(145 + int(dtype is torch.float16))
    # Distinct up/down block sizes (256 vs 128) across asymmetric 1-D slots.
    weights = make_trellis_moe_weights(
        3,
        256,
        128,
        group_size=64,
        dtype=dtype,
        seed=150,
    )
    assert weights.weight_format == "convrot_trellis"
    assert weights.num_slots == 3
    assert weights.hidden_size == 256
    assert weights.intermediate_size == 128
    assert weights.gate_up_block_size == 256
    assert weights.down_block_size == 128

    x = torch.randn((2, 256), dtype=dtype)
    topk_ids = torch.tensor([[2, 0], [1, 1]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=dtype)
    expected = reference_for_weights(x, weights, topk_ids, topk_weights)
    oracle = independent_moe_oracle(x, weights, topk_ids, topk_weights)
    assert_matches_reference(expected, oracle, weight_format="convrot_trellis", dtype=dtype)

    if dtype is torch.bfloat16:
        # Non-power-of-two matrix widths (448, 192) resolve to power-of-two block_size = 64.
        weights_64 = make_trellis_moe_weights(
            2,
            448,
            192,
            group_size=16,
            activation_fn="gelu_tanh",
            dtype=dtype,
            seed=151,
        )
        assert weights_64.gate_up_block_size == 64
        assert weights_64.down_block_size == 64
        x_64 = torch.randn((1, 448), dtype=dtype)
        ids_64 = torch.tensor([[1, 0]], dtype=torch.int64)
        wts_64 = torch.tensor([[0.55, 0.45]], dtype=dtype)
        ref_64 = reference_for_weights(x_64, weights_64, ids_64, wts_64)
        oracle_64 = independent_moe_oracle(x_64, weights_64, ids_64, wts_64)
        assert_matches_reference(ref_64, oracle_64, weight_format="convrot_trellis", dtype=dtype)


def test_cpu_trellis_validation_and_empty_hp() -> None:
    # 3-D ConvRotTrellisTensor.from_hp validates arguments and builds num_slots=0 storage.
    empty_up, empty_dn = make_dense_weights(0, 256, 256, dtype=torch.bfloat16, seed=152)
    empty_gu = ConvRotTrellisTensor.from_hp(empty_up, group_size=64, code_bits=4.5)
    empty_dn_w = ConvRotTrellisTensor.from_hp(empty_dn, group_size=64, code_bits=4.5)
    empty_var = ConvRotTrellisTensor.from_hp(
        empty_up,
        group_size=64,
        code_bits=torch.empty((0, 512), dtype=torch.float32),
        block_size=128,
    )
    for w, exp_shape, exp_bs_shape in (
        (empty_gu, (0, 512, 256), (0, 512, 144)),
        (empty_dn_w, (0, 256, 256), (0, 256, 144)),
    ):
        assert w.shape == exp_shape
        assert w.bitstreams.shape == exp_bs_shape
        assert w.row_offsets is None
        assert w.slot_offsets is None
        assert w.block_size == 256
    assert empty_var.block_size == 128
    assert empty_var.bitstreams.ndim == 1
    assert empty_var.row_offsets is not None
    assert empty_var.row_offsets.shape == (0, 513)
    assert empty_var.slot_offsets is not None
    assert empty_var.slot_offsets.shape == (0,)
    assert empty_var.block_scales.shape == (0, 512, 2)

    with pytest.raises(ValueError, match="code_bits for block size 256"):
        ConvRotTrellisTensor.from_hp(empty_up, group_size=64, code_bits=4.3)
    with pytest.raises(ValueError, match=r"must have shape \(0, 512\)"):
        ConvRotTrellisTensor.from_hp(
            empty_up, group_size=64, code_bits=torch.empty((1, 512), dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="do not support act_per_tensor_scale"):
        ConvRotTrellisTensor.from_hp(
            empty_up,
            group_size=64,
            code_bits=4.5,
            act_per_tensor_scale=torch.tensor(1.0, dtype=torch.float32),
        )

    weights = make_trellis_moe_weights(
        2,
        128,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        seed=154,
    )
    assert weights.gate_up_block_scales is not None
    assert weights.down_block_scales is not None
    assert weights.gate_up_scale is not None
    assert weights.down_scale is not None
    assert weights.gate_up_row_offsets is not None
    assert weights.down_row_offsets is not None
    assert weights.gate_up_slot_offsets is not None
    assert weights.down_slot_offsets is not None

    # Storage, missing slot_offsets, wrong ndim, dtype, and 4-byte alignment validation errors.
    with pytest.raises(ValueError, match="require slot_offsets"):
        ConvRotTrellisTensor.from_quantized(
            weights.down_qdata,
            weights.down_block_scales,
            weights.down_scale,
            weights.down_row_offsets,
            block_size=128,
            group_size=64,
            logical_dtype=torch.bfloat16,
            slot_offsets=None,
        )
    with pytest.raises(ValueError, match="1-D uint8 tensor"):
        ConvRotTrellisTensor.from_quantized(
            weights.gate_up_qdata.unsqueeze(0),
            weights.gate_up_block_scales,
            weights.gate_up_scale,
            weights.gate_up_row_offsets,
            block_size=128,
            group_size=64,
            logical_dtype=torch.bfloat16,
            slot_offsets=weights.gate_up_slot_offsets,
        )
    with pytest.raises(ValueError, match="slot_offsets must be int64"):
        ConvRotTrellisTensor.from_quantized(
            weights.down_qdata,
            weights.down_block_scales,
            weights.down_scale,
            weights.down_row_offsets,
            block_size=128,
            group_size=64,
            logical_dtype=torch.bfloat16,
            slot_offsets=torch.zeros((2,), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="byte length must be a multiple of 4"):
        ConvRotTrellisTensor.from_quantized(
            torch.zeros((weights.gate_up_qdata.shape[0] + 2,), dtype=torch.uint8),
            weights.gate_up_block_scales,
            weights.gate_up_scale,
            weights.gate_up_row_offsets,
            block_size=128,
            group_size=64,
            logical_dtype=torch.bfloat16,
            slot_offsets=weights.gate_up_slot_offsets,
        )
    unaligned_1d = torch.zeros((weights.gate_up_qdata.shape[0] + 4,), dtype=torch.uint8)[
        1 : 1 + weights.gate_up_qdata.shape[0]
    ]
    with pytest.raises(ValueError, match="storage offset must be 4-byte aligned"):
        ConvRotTrellisTensor.from_quantized(
            unaligned_1d,
            weights.gate_up_block_scales,
            weights.gate_up_scale,
            weights.gate_up_row_offsets,
            block_size=128,
            group_size=64,
            logical_dtype=torch.bfloat16,
            slot_offsets=weights.gate_up_slot_offsets,
        )

    bad_offset_w = MoEFixture.from_quantized(
        weights.gate_up_qdata,
        weights.gate_up_scale,
        weights.down_qdata,
        weights.down_scale,
        logical_dtype=torch.bfloat16,
        group_size=64,
        gate_up_block_scales=weights.gate_up_block_scales,
        down_block_scales=weights.down_block_scales,
        gate_up_row_offsets=weights.gate_up_row_offsets,
        down_row_offsets=weights.down_row_offsets,
        gate_up_slot_offsets=torch.tensor([-1, 0], dtype=torch.int64),
        down_slot_offsets=weights.down_slot_offsets,
        gate_up_block_size=128,
        down_block_size=128,
    )
    # Negative slot_offsets violate caller preconditions (no host readback);
    # reference clamps safely.
    bad_offset_out = reference_for_weights(
        torch.randn((1, 128), dtype=torch.bfloat16),
        bad_offset_w,
        torch.tensor([[0, 1]], dtype=torch.int64),
        torch.tensor([[0.5, 0.5]], dtype=torch.bfloat16),
    )
    assert bad_offset_out.shape == (1, 128)
    assert bad_offset_out.dtype == torch.bfloat16
    assert torch.isfinite(bad_offset_out).all()


def test_moe_trellis_custom_op_uniform_offset_and_stride_validation() -> None:
    """Reject mismatched row_offsets/slot_offsets and misaligned 3-D uniform strides."""
    x_meta = torch.empty((2, 256), device="meta", dtype=torch.bfloat16)
    ids_meta = torch.empty((2, 2), device="meta", dtype=torch.int64)
    wts_meta = torch.empty((2, 2), device="meta", dtype=torch.bfloat16)
    gu_bs_meta = torch.empty((2, 512, 112), device="meta", dtype=torch.uint8)
    gu_bsc_meta = torch.empty((2, 512, 1), device="meta", dtype=torch.uint8)
    gu_sc_meta = torch.empty((2, 512), device="meta", dtype=torch.float32)
    dn_bs_meta = torch.empty((2, 256, 112), device="meta", dtype=torch.uint8)
    dn_bsc_meta = torch.empty((2, 256, 1), device="meta", dtype=torch.uint8)
    dn_sc_meta = torch.empty((2, 256), device="meta", dtype=torch.float32)
    with pytest.raises(ValueError, match="both be provided or both be None"):
        torch.ops.piper_kernels.moe_ffn.default(
            x_meta,
            ids_meta,
            wts_meta,
            gu_bs_meta,
            gu_sc_meta,
            dn_bs_meta,
            dn_sc_meta,
            group_size=64,
            gate_up_block_scales=gu_bsc_meta,
            down_block_scales=dn_bsc_meta,
            gate_up_row_offsets=torch.empty((2, 513), device="meta", dtype=torch.int32),
            gate_up_slot_offsets=None,
            gate_up_block_size=256,
            down_block_size=256,
        )
    raw_bad = torch.empty((2 * (512 * 112 + 4),), device="meta", dtype=torch.uint8)
    bad_stride_gu = torch.as_strided(raw_bad, (2, 512, 112), (512 * 112 + 4, 112, 1))
    with pytest.raises(ValueError, match="8-byte aligned"):
        torch.ops.piper_kernels.moe_ffn.default(
            x_meta,
            ids_meta,
            wts_meta,
            bad_stride_gu,
            gu_sc_meta,
            dn_bs_meta,
            dn_sc_meta,
            group_size=64,
            gate_up_block_scales=gu_bsc_meta,
            down_block_scales=dn_bsc_meta,
            gate_up_block_size=256,
            down_block_size=256,
        )


def test_cpu_trellis_aliasing_and_autograd_guards() -> None:
    weights = make_trellis_moe_weights(
        2,
        128,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        seed=154,
    )
    x = torch.randn((1, 128), dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1]], dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], dtype=torch.bfloat16)
    out = torch.full((1, 128), 3.0, dtype=torch.bfloat16)
    before = out.clone()

    # Prepared input validation & leaving caller out untouched.
    for bad_prep in (
        PreparedActivation(
            format="convrot_int8",
            data=torch.zeros((1, 128), dtype=torch.int8),
            scale=None,
            logical_dtype=torch.bfloat16,
            leading_shape=(1,),
            in_features=128,
            group_size=64,
        ),
        PreparedActivation(
            format="convrot_int8",
            data=torch.zeros((1, 128), dtype=torch.float32),
            scale=torch.ones((1,), dtype=torch.float32),
            logical_dtype=torch.bfloat16,
            leading_shape=(1,),
            in_features=128,
            group_size=64,
        ),
        PreparedActivation(
            format="unquantized",
            data=torch.zeros((1, 128), dtype=torch.bfloat16),
            scale=None,
            logical_dtype=torch.bfloat16,
            leading_shape=(1,),
            in_features=128,
            group_size=0,
        ),
        PreparedActivation(
            format="convrot_int8",
            data=torch.zeros((1, 128), dtype=torch.int8),
            scale=torch.ones((1,), dtype=torch.float32),
            logical_dtype=torch.bfloat16,
            leading_shape=(1,),
            in_features=128,
            group_size=16,
        ),
    ):
        with pytest.raises(ValueError, match=r"(PreparedActivation|scale must be None)"):
            call_moe(bad_prep, weights, ids, wts, out=out, accumulate=True)
        assert torch.equal(out, before)

    # Valid INT8 PreparedActivation is accepted by ConvRot Trellis reference execution.
    valid_int8_prep = PreparedActivation(
        format="convrot_int8",
        data=torch.zeros((1, 128), dtype=torch.int8),
        scale=torch.ones((1,), dtype=torch.float32),
        logical_dtype=torch.bfloat16,
        leading_shape=(1,),
        in_features=128,
        group_size=64,
    )
    int8_prep_out = reference_for_weights(x, weights, ids, wts, prepared=valid_int8_prep)
    assert torch.equal(int8_prep_out, torch.zeros_like(x))

    # Autograd guard on scale.
    with torch.enable_grad():
        assert weights.gate_up_block_scales is not None
        with pytest.raises(RuntimeError, match="autograd"):
            torch.ops.piper_kernels.moe_ffn(
                x,
                ids,
                wts,
                weights.gate_up_qdata,
                weights.gate_up_scale.clone().requires_grad_(True),
                weights.down_qdata,
                weights.down_scale,
                group_size=64,
                gate_up_block_scales=weights.gate_up_block_scales,
                down_block_scales=weights.down_block_scales,
                gate_up_row_offsets=weights.gate_up_row_offsets,
                down_row_offsets=weights.down_row_offsets,
                gate_up_slot_offsets=weights.gate_up_slot_offsets,
                down_slot_offsets=weights.down_slot_offsets,
                gate_up_block_size=128,
                down_block_size=128,
            )

    # Out aliasing any trellis metadata tensor is rejected before mutation.
    buf = torch.ones((4096,), dtype=torch.uint8)
    out_alias = buf[:256].view(torch.bfloat16).view(1, 128)
    assert weights.gate_up_block_scales is not None
    assert weights.down_block_scales is not None
    assert weights.gate_up_row_offsets is not None
    assert weights.down_row_offsets is not None
    assert weights.gate_up_slot_offsets is not None
    alias_bs_up = buf[:512].view(2, 256, 1)
    alias_bs_dn = buf[:256].view(2, 128, 1)
    alias_ro_up = buf[: 2 * 257 * 4].view(torch.int32).view(2, 257)
    alias_ro_dn = buf[: 2 * 129 * 4].view(torch.int32).view(2, 129)
    alias_so = buf[:16].view(torch.int64).zero_()
    alias_cases: list[dict[str, object]] = [
        {"gate_up_block_scales": alias_bs_up},
        {"down_block_scales": alias_bs_dn},
        {"gate_up_row_offsets": alias_ro_up},
        {"down_row_offsets": alias_ro_dn},
        {"gate_up_slot_offsets": alias_so},
        {"down_slot_offsets": alias_so},
    ]
    for overrides in alias_cases:
        w_alias = MoEFixture.from_quantized(
            overrides.get("gate_up_qdata", weights.gate_up_qdata),  # type: ignore[arg-type]
            weights.gate_up_scale,
            overrides.get("down_qdata", weights.down_qdata),  # type: ignore[arg-type]
            weights.down_scale,
            logical_dtype=torch.bfloat16,
            group_size=64,
            gate_up_block_scales=overrides.get(
                "gate_up_block_scales",
                weights.gate_up_block_scales,  # type: ignore[arg-type]
            ),
            down_block_scales=overrides.get(
                "down_block_scales",
                weights.down_block_scales,  # type: ignore[arg-type]
            ),
            gate_up_row_offsets=overrides.get(
                "gate_up_row_offsets",
                weights.gate_up_row_offsets,  # type: ignore[arg-type]
            ),
            down_row_offsets=overrides.get(
                "down_row_offsets",
                weights.down_row_offsets,  # type: ignore[arg-type]
            ),
            gate_up_slot_offsets=overrides.get(
                "gate_up_slot_offsets",
                weights.gate_up_slot_offsets,  # type: ignore[arg-type]
            ),
            down_slot_offsets=overrides.get(
                "down_slot_offsets",
                weights.down_slot_offsets,  # type: ignore[arg-type]
            ),
            gate_up_block_size=128,
            down_block_size=128,
        )
        snapshot = buf.clone()
        with pytest.raises(ValueError, match="alias weight storage"):
            call_moe(x, w_alias, ids[:, :0], wts[:, :0], out=out_alias)
        assert torch.equal(buf, snapshot)


def test_trellis_faketensor_and_meta_dispatch() -> None:
    # FakeTensor (cuda) and meta dispatch on 1-D trellis storage.
    w_1d = make_trellis_moe_weights(
        2,
        128,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        seed=158,
    )
    with FakeTensorMode() as fake_mode, forbid_triton_driver():
        fx = torch.empty((2, 128), device="cuda", dtype=torch.bfloat16)
        fids = torch.empty((2, 2), device="cuda", dtype=torch.int64)
        fwts = torch.empty((2, 2), device="cuda", dtype=torch.bfloat16)
        assert w_1d.gate_up_block_scales is not None
        assert w_1d.down_block_scales is not None
        assert w_1d.gate_up_row_offsets is not None
        assert w_1d.down_row_offsets is not None
        assert w_1d.gate_up_slot_offsets is not None
        assert w_1d.down_slot_offsets is not None
        fake_w = MoEFixture.from_quantized(
            fake_mode.from_tensor(w_1d.gate_up_qdata).to("cuda"),
            fake_mode.from_tensor(w_1d.gate_up_scale).to("cuda"),
            fake_mode.from_tensor(w_1d.down_qdata).to("cuda"),
            fake_mode.from_tensor(w_1d.down_scale).to("cuda"),
            logical_dtype=torch.bfloat16,
            group_size=64,
            gate_up_block_scales=fake_mode.from_tensor(w_1d.gate_up_block_scales).to("cuda"),
            down_block_scales=fake_mode.from_tensor(w_1d.down_block_scales).to("cuda"),
            gate_up_row_offsets=fake_mode.from_tensor(w_1d.gate_up_row_offsets).to("cuda"),
            down_row_offsets=fake_mode.from_tensor(w_1d.down_row_offsets).to("cuda"),
            gate_up_slot_offsets=fake_mode.from_tensor(w_1d.gate_up_slot_offsets).to("cuda"),
            down_slot_offsets=fake_mode.from_tensor(w_1d.down_slot_offsets).to("cuda"),
            gate_up_block_size=128,
            down_block_size=128,
        )
        fprep = prep_moe(fx, fake_w)
        fout = call_moe(fprep, fake_w, fids, fwts)
        assert fout.shape == (2, 128)
        assert fout.dtype is torch.bfloat16

    meta_w = MoEFixture.from_quantized(
        torch.empty((1024,), dtype=torch.uint8, device="meta"),
        torch.empty((2, 256), dtype=torch.float32, device="meta"),
        torch.empty((512,), dtype=torch.uint8, device="meta"),
        torch.empty((2, 128), dtype=torch.float32, device="meta"),
        logical_dtype=torch.bfloat16,
        group_size=64,
        gate_up_block_scales=torch.empty((2, 256, 1), dtype=torch.uint8, device="meta"),
        down_block_scales=torch.empty((2, 128, 1), dtype=torch.uint8, device="meta"),
        gate_up_row_offsets=torch.empty((2, 257), dtype=torch.int32, device="meta"),
        down_row_offsets=torch.empty((2, 129), dtype=torch.int32, device="meta"),
        gate_up_slot_offsets=torch.empty((2,), dtype=torch.int64, device="meta"),
        down_slot_offsets=torch.empty((2,), dtype=torch.int64, device="meta"),
        gate_up_block_size=128,
        down_block_size=128,
    )
    meta_x = torch.empty((2, 128), dtype=torch.bfloat16, device="meta")
    meta_ids = torch.empty((2, 2), dtype=torch.int64, device="meta")
    meta_wts = torch.empty((2, 2), dtype=torch.bfloat16, device="meta")
    meta_out = call_moe(meta_x, meta_w, meta_ids, meta_wts)
    assert meta_out.device.type == "meta"
    assert meta_out.shape == (2, 128)


@pytest.mark.gpu
@REQUIRE_MOE_GPU
def test_compile_dynamic_active_slots_hint_single_frame() -> None:
    torch.manual_seed(1015)
    weights = make_moe_weights(
        4,
        64,
        64,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.float32,
        device="cuda",
        seed=1016,
    )

    def _fn(inp: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
        return call_moe(inp, weights, ids, wts, active_slots_hint=inp.shape[0])

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(_fn, backend=counter, fullgraph=True, dynamic=True)
    for rows in (3, 5, 7):
        x = torch.randn((rows, 64), device="cuda", dtype=torch.float32)
        ids = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
        wts = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.float32)
        actual = compiled(x, ids, wts)
        expected = reference_for_weights(x, weights, ids, wts)
        assert_matches_reference(
            actual, expected, weight_format="convrot_int8", dtype=torch.float32
        )
    assert counter.frame_count == 1
    torch._dynamo.reset()


def test_swiglu_clamped_validation_bounds_out_version_and_linear_isolation() -> None:
    torch.manual_seed(1100)
    w_base = make_moe_weights(
        2, 64, 64, weight_format="convrot_int8", group_size=64, dtype=torch.float32, seed=1101
    )
    x = torch.randn((2, 64), dtype=torch.float32)
    ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    wts = torch.full((2, 2), 0.5, dtype=torch.float32)

    # Unary activations expect length-1 act_params; swiglu expects length-4 act_params.
    for bad_params in ([], [1.0, 2.0], [1.0, math.inf, 1.0, 0.0]):
        with pytest.raises(ValueError, match="must have length 1"):
            torch.ops.piper_kernels.moe_ffn(
                x,
                ids,
                wts,
                w_base.gate_up_qdata,
                w_base.gate_up_scale,
                w_base.down_qdata,
                w_base.down_scale,
                group_size=64,
                activation="gelu_tanh",
                act_params=bad_params,
            )
    for bad_params in ([], [16.0], [1.0, 2.0, 1.0, 0.0, 1.0]):
        with pytest.raises(ValueError, match="must have length 4"):
            torch.ops.piper_kernels.moe_ffn(
                x,
                ids,
                wts,
                w_base.gate_up_qdata,
                w_base.gate_up_scale,
                w_base.down_qdata,
                w_base.down_scale,
                group_size=64,
                activation="swiglu",
                act_params=bad_params,
            )

    # Activation.swiglu accepts independent positive finite bounds; raw strings are rejected.
    with pytest.raises(TypeError, match="activation must be an Activation"):
        moe_ffn(
            x,
            w_base.gate_up,
            w_base.down,
            ids,
            wts,
            activation="swiglu_clamped",  # type: ignore[arg-type]
        )
    for ok_pair in ((None, None), (2.0, None), (None, 2.0), (2.0, 3.0)):
        meta_y = moe_ffn(
            torch.empty((2, 64), dtype=torch.float32, device="meta"),
            ConvRotInt8Tensor.from_storage(
                {k: v.to("meta") for k, v in w_base.gate_up.as_storage()[0].items()},
                w_base.gate_up.as_storage()[1],
            ),
            ConvRotInt8Tensor.from_storage(
                {k: v.to("meta") for k, v in w_base.down.as_storage()[0].items()},
                w_base.down.as_storage()[1],
            ),
            torch.empty((2, 2), dtype=torch.int64, device="meta"),
            torch.empty((2, 2), dtype=torch.float32, device="meta"),
            activation=Activation.swiglu(gate_bound=ok_pair[0], up_bound=ok_pair[1]),
        )
        assert meta_y.shape == (2, 64)

    for bad_val in (0.0, -1.0, math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError, match="finite and positive"):
            Activation.swiglu(gate_bound=bad_val, up_bound=2.0)
        with pytest.raises(ValueError, match="finite and positive"):
            Activation.relu2(input_softcap=bad_val)
        with pytest.raises(ValueError, match="finite and positive"):
            Activation.gelu_tanh(input_softcap=bad_val)
        with pytest.raises(ValueError, match="finite and positive"):
            moe_reference.moe_ffn_reference(
                x,
                ids,
                wts,
                w_base.gate_up_qdata,
                w_base.gate_up_scale,
                w_base.down_qdata,
                w_base.down_scale,
                group_size=64,
                activation_fn="swiglu",
                gate_bound=2.0,
                up_bound=bad_val,
            )

    for bad_type in (True, False, 1j, "1.0", torch.tensor(1.0)):
        with pytest.raises(TypeError):
            Activation.swiglu(gate_bound=bad_type, up_bound=2.0)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Activation.relu2(input_softcap=bad_type)  # type: ignore[arg-type]

    # Rejected inplace custom_op preserves caller out bytes and out._version.
    out = torch.full((2, 64), 3.25, dtype=torch.float32)
    expected_out = out.clone()
    prev_version = out._version
    with torch.no_grad(), pytest.raises(ValueError, match="finite and positive"):
        torch.ops.piper_kernels.moe_ffn_(
            x,
            ids,
            wts,
            w_base.gate_up_qdata,
            w_base.gate_up_scale,
            w_base.down_qdata,
            w_base.down_scale,
            out,
            group_size=64,
            activation="swiglu",
            act_params=[-2.0, 2.0, 1.0, 0.0],
        )
    assert out._version == prev_version
    assert torch.equal(out, expected_out)
    with torch.inference_mode():
        inf_out = torch.full((2, 64), 3.25, dtype=torch.float32)
        expected_inf = inf_out.clone()
        with pytest.raises(ValueError, match="finite and positive"):
            torch.ops.piper_kernels.moe_ffn_(
                x,
                ids,
                wts,
                w_base.gate_up_qdata,
                w_base.gate_up_scale,
                w_base.down_qdata,
                w_base.down_scale,
                inf_out,
                group_size=64,
                activation="swiglu",
                act_params=[-2.0, 2.0, 1.0, 0.0],
            )
        assert torch.equal(inf_out, expected_inf)

    # ConvRot INT8 prepare_input rejects removed names, act_params on None, and bad bounds.
    lin_w = ConvRotInt8Tensor.from_hp(torch.randn(32, 64, dtype=torch.float32), group_size=64)
    lin_x = torch.randn(2, 128, dtype=torch.float32)
    with pytest.raises(TypeError, match="activation must be an Activation or None"):
        prepare_input(lin_x, lin_w, activation="swiglu_clamped")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported input activation"):
        torch.ops.piper_kernels.convrot_int8_prepare_input(lin_x, 64, "swiglu_clamped")
    with pytest.raises(ValueError, match="activation=None does not accept act_params"):
        torch.ops.piper_kernels.convrot_int8_prepare_input(
            lin_x[:, :64], 64, None, act_params=[1.0]
        )
    with pytest.raises(ValueError, match="finite and positive"):
        torch.ops.piper_kernels.convrot_int8_prepare_input(
            lin_x, 64, "swiglu", act_params=[-math.inf, math.inf, 1.0, 0.0]
        )
    with pytest.raises(TypeError, match="activation must be an Activation or None"):
        prepare_input(lin_x, lin_w, activation="swiglu_unknown")  # type: ignore[arg-type]


def test_swiglu_clamped_faketensor_all_formats() -> None:
    torch.manual_seed(1105)
    ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    x_bf16 = torch.randn(2, 64, dtype=torch.bfloat16)
    wts_bf16 = torch.full((2, 2), 0.5, dtype=torch.bfloat16)
    for weight_format, group_size in (
        ("convrot_int8", 64),
        ("convrot_trellis", 64),
    ):
        real_w = make_moe_weights(
            2,
            64,
            64,
            weight_format=weight_format,
            group_size=group_size,
            activation_fn="swiglu",
            gate_bound=5.0,
            up_bound=6.0,
            dtype=torch.bfloat16,
            seed=1104 + group_size,
        )
        with FakeTensorMode() as fake_mode:
            fake_x = fake_mode.from_tensor(x_bf16).to("cuda")
            fake_ids = fake_mode.from_tensor(ids).to("cuda")
            fake_wts = fake_mode.from_tensor(wts_bf16).to("cuda")
            fake_w = MoEFixture.from_quantized(
                fake_mode.from_tensor(real_w.gate_up_qdata).to("cuda"),
                fake_mode.from_tensor(real_w.gate_up_scale).to("cuda"),
                fake_mode.from_tensor(real_w.down_qdata).to("cuda"),
                fake_mode.from_tensor(real_w.down_scale).to("cuda"),
                logical_dtype=torch.bfloat16,
                group_size=real_w.group_size,
                activation_fn="swiglu",
                up_first=False,
                gate_up_block_scales=(
                    None
                    if real_w.gate_up_block_scales is None
                    else fake_mode.from_tensor(real_w.gate_up_block_scales).to("cuda")
                ),
                down_block_scales=(
                    None
                    if real_w.down_block_scales is None
                    else fake_mode.from_tensor(real_w.down_block_scales).to("cuda")
                ),
                gate_up_row_offsets=(
                    None
                    if real_w.gate_up_row_offsets is None
                    else fake_mode.from_tensor(real_w.gate_up_row_offsets).to("cuda")
                ),
                down_row_offsets=(
                    None
                    if real_w.down_row_offsets is None
                    else fake_mode.from_tensor(real_w.down_row_offsets).to("cuda")
                ),
                gate_up_slot_offsets=(
                    None
                    if real_w.gate_up_slot_offsets is None
                    else fake_mode.from_tensor(real_w.gate_up_slot_offsets).to("cuda")
                ),
                down_slot_offsets=(
                    None
                    if real_w.down_slot_offsets is None
                    else fake_mode.from_tensor(real_w.down_slot_offsets).to("cuda")
                ),
                gate_up_block_size=real_w.gate_up_block_size,
                down_block_size=real_w.down_block_size,
                gate_bound=5.0,
                up_bound=6.0,
            )
            with forbid_triton_driver():
                fake_out = call_moe(fake_x, fake_w, fake_ids, fake_wts)
            assert fake_out.shape == (2, 64)
            assert fake_out.dtype is torch.bfloat16


def test_swiglu_clamped_semantics_asymmetry_and_up_first_reference() -> None:
    # Construct exact gate/up values testing:
    # - gate < -gate_bound stays UNCLAMPED (strictly differs from silu(-gate_bound) * up)
    # - gate > gate_bound is capped at gate_bound
    # - up < -up_bound and up > up_bound are symmetrically clamped to [-up_bound, up_bound]
    torch.manual_seed(1110)
    hidden_size, inter_size = 64, 64
    gate_bound, up_bound = 2.0, 3.5

    # Drive mid = x @ W_gate_up^T directly with orthogonal-unit slice on first 4 coords.
    gate_up_hp = torch.zeros((1, 2 * inter_size, hidden_size), dtype=torch.float32)
    down_hp = torch.eye(hidden_size, inter_size, dtype=torch.float32).unsqueeze(0)

    # Row 0: gate = -10.0 (< -gate_bound -> unclamped!), up = 8.0 (> up_bound -> clamped to 3.5)
    # Row 1: gate = +10.0 (> gate_bound -> capped to 2.0), up = -8.0 (< -up_bound -> -3.5)
    # Row 2: gate = -1.5 (inside), up = 2.0 (inside)
    # Row 3: gate = +1.5 (inside), up = -2.0 (inside)
    gate_vals = torch.tensor([-10.0, 10.0, -1.5, 1.5], dtype=torch.float32)
    up_vals = torch.tensor([8.0, -8.0, 2.0, -2.0], dtype=torch.float32)
    for idx in range(4):
        gate_up_hp[0, idx, idx] = gate_vals[idx]
        gate_up_hp[0, inter_size + idx, idx] = up_vals[idx]

    w_gf_true = MoEFixture.from_hp(
        gate_up_hp,
        down_hp,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        up_first=False,
        gate_bound=gate_bound,
        up_bound=up_bound,
    )
    # Swap gate and up halves and set up_first=True -> storage and output must match identically.
    gate_up_swapped = torch.cat(
        [gate_up_hp[:, inter_size:], gate_up_hp[:, :inter_size]], dim=1
    ).contiguous()
    w_gf_false = MoEFixture.from_hp(
        gate_up_swapped,
        down_hp,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        up_first=True,
        gate_bound=gate_bound,
        up_bound=up_bound,
    )

    x = torch.zeros((1, hidden_size), dtype=torch.float32)
    x[0, :4] = 1.0
    ids = torch.tensor([[0]], dtype=torch.int64)
    wts = torch.tensor([[1.0]], dtype=torch.float32)

    out_true = reference_for_weights(x, w_gf_true, ids, wts)
    out_false = reference_for_weights(x, w_gf_false, ids, wts)
    oracle_true = independent_moe_oracle(x, w_gf_true, ids, wts)
    torch.testing.assert_close(out_true, oracle_true, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_true, out_false, rtol=1e-5, atol=1e-5)

    # Explicitly confirm gate < -gate_bound was NOT clamped to -gate_bound on coordinate 0:
    expected_unclamped_neg_gate = float(F.silu(torch.tensor(-10.0)) * up_bound)
    wrong_clamped_neg_gate = float(F.silu(torch.tensor(-gate_bound)) * up_bound)
    assert abs(float(out_true[0, 0].item()) - expected_unclamped_neg_gate) < 0.05
    assert abs(float(out_true[0, 0].item()) - wrong_clamped_neg_gate) > 0.25


@pytest.mark.gpu
@REQUIRE_MOE_GPU
def test_swiglu_clamped_symfloat_dynamic_compile() -> None:
    torch.manual_seed(1120)
    weights = make_moe_weights(
        3,
        64,
        64,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        gate_bound=3.0,
        up_bound=4.0,
        dtype=torch.float32,
        device="cuda",
        seed=1121,
    )
    x = torch.randn((3, 64), device="cuda", dtype=torch.float32) * 3.0
    ids = torch.tensor([[0, 1], [1, 2], [2, 0]], device="cuda", dtype=torch.int64)
    wts = torch.full((3, 2), 0.5, device="cuda", dtype=torch.float32)

    def _op_fn(inp: torch.Tensor, bound: float) -> torch.Tensor:
        return torch.ops.piper_kernels.moe_ffn(
            inp,
            ids,
            wts,
            weights.gate_up_qdata,
            weights.gate_up_scale,
            weights.down_qdata,
            weights.down_scale,
            group_size=64,
            activation="swiglu",
            up_first=False,
            act_params=[bound, bound, 1.0, 0.0],
        )

    torch._dynamo.reset()
    compiled_op = torch.compile(_op_fn, backend="eager", fullgraph=True, dynamic=True)
    for bound in (2.0, 5.5, 9.25):
        actual = compiled_op(x, bound)
        expected = moe_reference.moe_ffn_reference(
            x.cpu(),
            ids.cpu(),
            wts.cpu(),
            weights.gate_up_qdata.cpu(),
            weights.gate_up_scale.cpu(),
            weights.down_qdata.cpu(),
            weights.down_scale.cpu(),
            group_size=64,
            activation_fn="swiglu",
            up_first=False,
            gate_bound=bound,
            up_bound=bound,
        )
        assert_matches_reference(
            actual, expected, weight_format="convrot_int8", dtype=torch.float32
        )

    # +inf is the unbounded sentinel in custom_op act_params; 0, negative, -inf, and nan fail.
    assert_matches_reference(
        compiled_op(x, math.inf),
        moe_reference.moe_ffn_reference(
            x.cpu(),
            ids.cpu(),
            wts.cpu(),
            weights.gate_up_qdata.cpu(),
            weights.gate_up_scale.cpu(),
            weights.down_qdata.cpu(),
            weights.down_scale.cpu(),
            group_size=64,
            activation_fn="swiglu",
        ),
        weight_format="convrot_int8",
        dtype=torch.float32,
    )
    compiled_err_types = (ValueError, RuntimeError, torch._dynamo.exc.TorchDynamoException)
    for bad_bound in (0.0, -1.0, -math.inf, math.nan):
        with pytest.raises(compiled_err_types):
            compiled_op(x, bad_bound)
        torch._dynamo.reset()
        cold = torch.compile(_op_fn, backend="eager", fullgraph=True, dynamic=True)
        with pytest.raises(compiled_err_types):
            cold(x, bad_bound)

    def _public_dyn_fn(inp: torch.Tensor, bound: float) -> torch.Tensor:
        return moe_ffn(
            inp,
            weights.gate_up,
            weights.down,
            ids,
            wts,
            activation=Activation.swiglu(gate_bound=bound, up_bound=bound),
        )

    torch._dynamo.reset()
    compiled_pub_dyn = torch.compile(_public_dyn_fn, backend="eager", fullgraph=True, dynamic=True)
    assert compiled_pub_dyn(x, 2.0).shape == x.shape
    for bad_bound in (0.0, -1.0, math.inf, -math.inf, math.nan):
        with pytest.raises(compiled_err_types):
            compiled_pub_dyn(x, bad_bound)

    def _public_fn(inp: torch.Tensor, inp_ids: torch.Tensor, inp_wts: torch.Tensor) -> torch.Tensor:
        return call_moe(inp, weights, inp_ids, inp_wts)

    torch._dynamo.reset()
    pub_counter = CompileCounter()
    compiled_pub = torch.compile(_public_fn, backend=pub_counter, fullgraph=True, dynamic=True)
    for rows in (5, 7, 11):
        xr = torch.randn((rows, 64), device="cuda", dtype=torch.float32) * 2.5
        ir = torch.randint(0, 3, (rows, 2), device="cuda", dtype=torch.int64)
        wr = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.float32)
        assert_matches_reference(
            compiled_pub(xr, ir, wr),
            reference_for_weights(xr, weights, ir, wr),
            weight_format="convrot_int8",
            dtype=torch.float32,
        )
    assert pub_counter.frame_count == 1
    torch._dynamo.reset()


def _assert_invalid_slab_strides_rejected(
    int8_w: MoEFixture, trellis_w: MoEFixture, num_slots: int, hidden: int, inter: int
) -> None:
    # Overlapping outer stride (stride(0) < inner_numel) must be rejected by from_storage.
    overlap_q = int8_w.gate_up_qdata.as_strided(
        int8_w.gate_up_qdata.shape, (int8_w.gate_up_qdata[0].numel() - 1, hidden, 1)
    )
    assert int8_w.gate_up_scale is not None
    with pytest.raises(ValueError, match="contiguous per slot"):
        ConvRotInt8Tensor.from_storage(
            {"qdata": overlap_q, "scale": int8_w.gate_up_scale.unsqueeze(-1)},
            {"group_size": 64, "dtype": torch.bfloat16},
        )

    # Non-contiguous inner dims (transposed inner matrix) must be rejected by from_storage.
    bad_inner = torch.randint(
        -127, 128, (num_slots, hidden, 2 * inter), dtype=torch.int8
    ).transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous per slot"):
        ConvRotInt8Tensor.from_storage(
            {"qdata": bad_inner, "scale": int8_w.gate_up_scale.unsqueeze(-1)},
            {"group_size": 64, "dtype": torch.bfloat16},
        )

    # Non-contiguous 1-D slot_offsets must be rejected by from_storage.
    assert trellis_w.gate_up_slot_offsets is not None
    assert trellis_w.gate_up_block_scales is not None
    assert trellis_w.gate_up_scale is not None
    assert trellis_w.gate_up_row_offsets is not None
    strided_so = torch.zeros((num_slots * 2,), dtype=torch.int64)[::2]
    strided_so.copy_(trellis_w.gate_up_slot_offsets)
    with pytest.raises(ValueError, match="contiguous"):
        ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": trellis_w.gate_up_qdata,
                "block_scales": trellis_w.gate_up_block_scales,
                "scale": trellis_w.gate_up_scale.unsqueeze(-1),
                "row_offsets": trellis_w.gate_up_row_offsets,
                "slot_offsets": strided_so,
            },
            {
                "block_size": trellis_w.gate_up_block_size,
                "group_size": 64,
                "dtype": torch.bfloat16,
            },
        )


def test_stride0_slot_slab_views_wrap_zero_copy_and_reject_invalid_strides() -> None:
    num_slots, hidden, inter = 4, 128, 64
    gu_hp, dn_hp = make_dense_weights(num_slots, hidden, inter, dtype=torch.bfloat16, seed=1401)
    int8_w = MoEFixture.from_hp(gu_hp, dn_hp, weight_format="convrot_int8", group_size=64)
    trellis_w = make_trellis_moe_weights(
        num_slots,
        hidden,
        inter,
        group_size=64,
        up_block_size=64,
        down_block_size=64,
        seed=1403,
    )

    slab_i8, wrapped_i8 = wrap_in_interleaved_slab(int8_w)
    slab_i8_ptr = slab_i8.untyped_storage().data_ptr()
    assert wrapped_i8.gate_up_qdata.untyped_storage().data_ptr() == slab_i8_ptr
    assert wrapped_i8.down_qdata.untyped_storage().data_ptr() == slab_i8_ptr
    assert wrapped_i8.gate_up_qdata.stride(0) > int8_w.gate_up_qdata[0].numel()
    assert wrapped_i8.down_qdata.stride(0) > int8_w.down_qdata[0].numel()
    assert not wrapped_i8.gate_up_qdata.is_contiguous()
    assert wrapped_i8.weight_format == "convrot_int8"

    slab_tr, wrapped_tr = wrap_in_interleaved_slab(trellis_w)
    slab_tr_ptr = slab_tr.untyped_storage().data_ptr()
    assert wrapped_tr.gate_up_qdata.untyped_storage().data_ptr() == slab_tr_ptr
    assert wrapped_tr.down_qdata.untyped_storage().data_ptr() == slab_tr_ptr
    assert wrapped_tr.gate_up_qdata.ndim == 1
    assert wrapped_tr.down_qdata.ndim == 1
    assert wrapped_tr.gate_up_block_scales is not None
    assert wrapped_tr.gate_up_row_offsets is not None
    assert wrapped_tr.gate_up_slot_offsets is not None
    assert wrapped_tr.down_slot_offsets is not None
    assert trellis_w.gate_up_block_scales is not None
    assert wrapped_tr.gate_up_block_scales.untyped_storage().data_ptr() == slab_tr_ptr
    assert wrapped_tr.gate_up_row_offsets.untyped_storage().data_ptr() == slab_tr_ptr
    assert wrapped_tr.gate_up_block_scales.stride(0) > trellis_w.gate_up_block_scales[0].numel()
    assert not wrapped_tr.gate_up_block_scales.is_contiguous()
    assert not wrapped_tr.gate_up_row_offsets.is_contiguous()
    assert torch.equal(
        wrapped_tr.gate_up_slot_offsets[1:] - wrapped_tr.gate_up_slot_offsets[:-1],
        torch.full((num_slots - 1,), slab_tr.stride(0), dtype=torch.int64),
    )
    assert wrapped_tr.weight_format == "convrot_trellis"

    _assert_invalid_slab_strides_rejected(int8_w, trellis_w, num_slots, hidden, inter)

    # Meta tracing works with interleaved stride(0) quantized slabs.
    meta_int8 = MoEFixture.from_quantized(
        torch.empty((num_slots, 2 * inter, hidden), device="meta", dtype=torch.int8),
        torch.empty((num_slots, 2 * inter), device="meta", dtype=torch.float32),
        torch.empty((num_slots, hidden, inter), device="meta", dtype=torch.int8),
        torch.empty((num_slots, hidden), device="meta", dtype=torch.float32),
        logical_dtype=torch.bfloat16,
        group_size=64,
    )
    _, meta_w = wrap_in_interleaved_slab(meta_int8)
    meta_x = torch.empty((3, hidden), device="meta", dtype=torch.bfloat16)
    meta_ids = torch.empty((3, 2), device="meta", dtype=torch.int64)
    meta_wts = torch.empty((3, 2), device="meta", dtype=torch.bfloat16)
    meta_out = call_moe(meta_x, meta_w, meta_ids, meta_wts)
    assert meta_out.shape == meta_x.shape
    assert meta_out.device.type == "meta"


def test_nvidia_batched_sparse_variable_trellis_schedule_policy() -> None:
    """Verify NVIDIA Trellis M=1, batched, and Gluon schedule selection across SM80-SM121."""
    select_sched = nv_backend.BACKEND.select_trellis_w8a8_gemv_launch
    resolve_gluon = nv_backend.BACKEND.resolve_trellis_gluon_launch

    assert nv_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", "sm90")) is None
    for arch in (80, 86, 89, 120, 121):
        target = AcceleratorTarget("cuda", f"sm{arch}")
        for block_size in (64, 128, 256):
            m1_sched = select_sched(
                target,
                batched=False,
                num_pairs=4,
                expected_slots=32,
                out_features=512,
                in_features=512,
                block_size=block_size,
            )
            assert m1_sched is not None
            assert m1_sched.block_m == 1
            is_bs256 = block_size == 256
            is_sm12x = arch in (120, 121)
            exp_m1 = (
                (4 if is_bs256 else 2, 2, 128)
                if is_sm12x
                else (
                    2 if (arch == 86 or is_bs256) else 1,
                    2 if ((arch == 89 and block_size == 128) or is_bs256) else 4,
                    None,
                )
            )
            assert (m1_sched.num_warps, m1_sched.rows_per_warp, m1_sched.maxnreg) == exp_m1

        for kwargs, exp_bm in (
            ({"num_pairs": 8, "expected_slots": 32, "block_size": 128}, 2),
            ({"num_pairs": 16, "expected_slots": 32, "block_size": 256}, 2),
            ({"num_pairs": 32, "expected_slots": 32, "block_size": 64}, 2),
            ({"num_pairs": 16, "expected_slots": 128, "block_size": 256, "rows": 2}, 2),
            ({"num_pairs": 33, "expected_slots": 32, "block_size": 256}, 4),
            ({"num_pairs": 64, "expected_slots": 32, "block_size": 128}, 4),
            ({"num_pairs": 16, "expected_slots": 128, "block_size": 64, "rows": 4}, 4),
            ({"num_pairs": 16, "expected_slots": 128, "block_size": 256, "rows": 4}, 4),
        ):
            for is_down in (False, True):
                batched_sched = select_sched(
                    target,
                    batched=True,
                    out_features=512,
                    in_features=512,
                    num_pairs=kwargs["num_pairs"],
                    expected_slots=kwargs["expected_slots"],
                    block_size=kwargs["block_size"],
                    rows=kwargs.get("rows"),
                    is_down=is_down,
                )
                assert batched_sched is not None
                assert batched_sched.block_m == exp_bm
                exp_nw_rpw = (
                    {
                        (True, 256): (4, 4),
                        (True, 128): (4, 2),
                        (True, 64): (4, 2),
                        (False, 256): (4, 2),
                        (False, 128): (2, 2),
                        (False, 64): (4, 4),
                    }[(is_down, kwargs["block_size"])]
                    if arch in (120, 121)
                    else (4, 4 if is_down else 2)
                )
                assert (batched_sched.num_warps, batched_sched.rows_per_warp) == exp_nw_rpw
                assert batched_sched.maxnreg is None

        for bs in (64, 128, 256):
            m1_dn = select_sched(
                target,
                batched=False,
                num_pairs=8,
                expected_slots=8,
                out_features=512,
                in_features=512,
                block_size=bs,
                rows=1,
                is_down=True,
            )
            assert m1_dn is not None
            assert m1_dn.fused_down_maxnreg == (128 if (arch == 80 and bs == 256) else None)

        for bs in (64, 128, 256):
            for avg_m in (16, 32, 64, 128):
                g_sched = resolve_gluon(target, avg_m=avg_m, block_size=bs)
                assert g_sched is not None
                exp_gluon_mr = (
                    (128 if (bs == 256 or avg_m in (16, 64)) else None)
                    if arch in (120, 121)
                    else (128 if (arch == 89 and bs == 256) else None)
                )
                assert g_sched.maxnreg == exp_gluon_mr


def _expected_fused_down_plan(arch: int, bs: int, top_k: int) -> tuple[bool, int, int | None]:
    rem = top_k % 4
    if bs == 64:
        return (False, 2, None) if top_k == 2 else (True, 0, None)
    if rem in (1, 2):
        has_full = top_k >= 4
        if arch == 80 and bs == 256 and has_full:
            return has_full, rem, 128
        return has_full, rem, None
    return True, 0, (128 if (arch == 80 and bs == 256) else None)


def test_nvidia_m1_fused_down_tail_coop_schedule_policy() -> None:
    """Verify M=1 fused-down cooperative-tail policy across SM80-SM121."""
    select_sched = nv_backend.BACKEND.select_trellis_w8a8_gemv_launch

    for arch in (80, 86, 89, 120, 121):
        target = AcceleratorTarget("cuda", f"sm{arch}")
        for bs in (64, 128, 256):
            for tk in (2, 3, 6, 8, 9):
                sched = select_sched(
                    target,
                    batched=False,
                    num_pairs=tk,
                    expected_slots=max(8, tk),
                    out_features=512,
                    in_features=512,
                    block_size=bs,
                    rows=1,
                    is_down=True,
                )
                assert sched is not None
                exp_hf, exp_tm, exp_mr = _expected_fused_down_plan(arch, bs, tk)
                assert sched.fused_down_has_full is exp_hf
                assert sched.fused_down_tail_mode == exp_tm
                assert sched.fused_down_maxnreg == exp_mr


def test_parameterized_swiglu_moe_validation_reference_and_faketensor() -> None:
    torch.manual_seed(1702)
    # 1) Validation of gate_alpha and up_bias alongside activation_fn and bounds.
    w_base = make_moe_weights(
        2, 64, 64, weight_format="convrot_int8", group_size=64, activation_fn="swiglu", seed=1702
    )
    w_gelu = make_moe_weights(
        2, 64, 64, weight_format="convrot_int8", group_size=64, activation_fn="gelu_tanh", seed=1703
    )
    x_val = torch.randn((1, 64), dtype=torch.float32)
    ids_val = torch.tensor([[0]], dtype=torch.int64)
    wts_val = torch.tensor([[1.0]], dtype=torch.float32)
    for w_src, bad_kwargs, match in (
        (w_base, {"gate_alpha": 0.0}, "gate_alpha must be finite and positive"),
        (w_base, {"gate_alpha": -1.702}, "gate_alpha must be finite and positive"),
        (w_base, {"gate_alpha": float("inf")}, "gate_alpha must be finite and positive"),
        (w_base, {"up_bias": float("nan")}, "up_bias must be finite"),
        (w_base, {"up_bias": float("-inf")}, "up_bias must be finite"),
    ):
        with pytest.raises(ValueError, match=match):
            call_moe(x_val, replace(w_src, **bad_kwargs), ids_val, wts_val)
    for bad_kwargs, match in (
        ({"act_params": [7.0, 7.0, 1.702, 1.0]}, "must have length 1"),
        ({"act_params": []}, "must have length 1"),
        ({"up_first": True}, "does not accept up_first"),
    ):
        with pytest.raises(ValueError, match=match):
            torch.ops.piper_kernels.moe_ffn(
                x_val,
                ids_val,
                wts_val,
                w_gelu.gate_up_qdata,
                w_gelu.gate_up_scale,
                w_gelu.down_qdata,
                w_gelu.down_scale,
                group_size=64,
                activation="gelu_tanh",
                **bad_kwargs,
            )

    # 2) Reference parity across GPT-OSS, custom, one-sided bounds, and unclamped affine SwiGLU.
    hidden, inter = 6, 8
    x = torch.ones((1, hidden), dtype=torch.float32)
    ids = torch.tensor([[0]], dtype=torch.int64)
    wts = torch.tensor([[1.0]], dtype=torch.float32)
    gate_vals = torch.tensor([-20.0, -7.0, -1.0, 0.0, 1.5, 7.0, 12.0, 25.0], dtype=torch.float32)
    up_vals = torch.tensor([10.0, -12.0, 0.0, 0.0, 2.0, -7.0, 7.0, 15.0], dtype=torch.float32)
    down_hp = torch.eye(hidden, inter, dtype=torch.float32).unsqueeze(0)

    for g_b, u_b, alpha, bias in (
        (7.0, 7.0, 1.702, 1.0),
        (8.0, 5.0, 1.5, 0.5),
        (7.0, None, None, None),
        (None, 7.0, None, None),
        (None, None, 1.702, 1.0),
    ):
        g_c = gate_vals if g_b is None else gate_vals.clamp(max=g_b)
        u_c = up_vals if u_b is None else up_vals.clamp(-u_b, u_b)
        eff_alpha = 1.0 if alpha is None else alpha
        eff_bias = 0.0 if bias is None else bias
        expected_out = (g_c * torch.sigmoid(eff_alpha * g_c) * (u_c + eff_bias))[:hidden].unsqueeze(
            0
        )
        for up_first in (False, True):
            gu_hp = torch.zeros((1, 2 * inter, hidden), dtype=torch.float32)
            gu_hp[0, :inter, 0] = up_vals if up_first else gate_vals
            gu_hp[0, inter:, 0] = gate_vals if up_first else up_vals
            out = moe_reference.moe_ffn_reference(
                x,
                ids,
                wts,
                gu_hp,
                None,
                down_hp,
                None,
                activation_fn="swiglu",
                up_first=up_first,
                gate_bound=g_b,
                up_bound=u_b,
                gate_alpha=alpha,
                up_bias=bias,
            )
            torch.testing.assert_close(out, expected_out, rtol=1e-5, atol=1e-5)

    # 3) FakeTensor tracing across all three MoE formats with parameterized SwiGLU.
    ids_ft = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    x_ft = torch.randn(2, 64, dtype=torch.bfloat16)
    wts_ft = torch.full((2, 2), 0.5, dtype=torch.bfloat16)
    for fmt, gs in (("unquantized", 0), ("convrot_int8", 64), ("convrot_trellis", 64)):
        w = make_moe_weights(
            2,
            64,
            64,
            weight_format=fmt,
            group_size=gs,
            activation_fn="swiglu",
            gate_bound=7.0,
            up_bound=7.0,
            gate_alpha=1.702,
            up_bias=1.0,
            dtype=torch.bfloat16,
            seed=1705 + gs,
        )
        with FakeTensorMode() as fake_mode:
            fw = replace(
                w,
                gate_up=_to_fake_weight(fake_mode, w.gate_up, device="meta"),
                down=_to_fake_weight(fake_mode, w.down, device="meta"),
            )
            fout = call_moe(
                fake_mode.from_tensor(x_ft).to("meta"),
                fw,
                fake_mode.from_tensor(ids_ft).to("meta"),
                fake_mode.from_tensor(wts_ft).to("meta"),
            )
            assert fout.shape == (2, 64)
            assert fout.dtype is torch.bfloat16


def test_prefill_chunk_balance_and_rdna4_schedules() -> None:
    sched = moe_contracts
    amd_be = amd_backend.BACKEND
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    sm120 = AcceleratorTarget("cuda", "sm120")

    # Balanced multi-chunk sizing keeps chunk count identical while eliminating tiny tail chunks,
    # driven purely by PREFILL_WORKSPACE_BYTES (no 65,535 pair ceiling).
    assert not hasattr(sched, "PREFILL_MAX_PAIRS")
    bpp_qwen4 = sched.prefill_bytes_per_pair(
        is_int8=True,
        hidden_size=2048,
        intermediate_size=512,
        gate_up_out=1024,
        logical_elem_bytes=2,
    )
    assert sched.select_prefill_chunk_rows(4096, 8, bpp_qwen4) == 4096
    assert sched.select_prefill_chunk_rows(8192, 8, bpp_qwen4) == 4096
    assert sched.select_prefill_chunk_rows(12288, 8, bpp_qwen4) == 6144
    bpp_mc = sched.prefill_bytes_per_pair(
        is_int8=True,
        hidden_size=4096,
        intermediate_size=1024,
        gate_up_out=2048,
        logical_elem_bytes=2,
    )
    assert sched.select_prefill_chunk_rows(600, 64, bpp_mc) == 300
    max_pairs_qwen4 = sched.max_prefill_pairs(bpp_qwen4)
    assert sched.select_prefill_chunk_rows(8, max_pairs_qwen4 + 1, bpp_qwen4) == 1
    assert sched.select_moe_execution_regime(8, max_pairs_qwen4 + 1, bpp_qwen4) == ("m1", 1)

    # Narrow shapes fit >65,535 rows and >65,535 pairs in a single prefill chunk within 512 MiB.
    bpp_narrow = sched.prefill_bytes_per_pair(
        is_int8=True,
        hidden_size=256,
        intermediate_size=256,
        gate_up_out=512,
        logical_elem_bytes=2,
    )
    assert sched.max_prefill_pairs(bpp_narrow) > 65_535
    assert sched.select_moe_execution_regime(70_000, 1, bpp_narrow) == ("prefill", 70_000)
    assert sched.select_moe_execution_regime(35_000, 2, bpp_narrow) == ("prefill", 35_000)
    assert sched.select_prefill_chunk_rows(20_000, 8, 4368) == 10_000

    for rows, top_k, bpp in (
        (500, 8, 8192),
        (10_000, 8, 9000),
        (20_000, 8, 4096),
        (20_000, 8, 12_000),
    ):
        max_pairs_mem = sched.max_prefill_pairs(bpp)
        max_rows = max(1, min(rows, max_pairs_mem // top_k))
        chunk = sched.select_prefill_chunk_rows(rows, top_k, bpp)
        assert 1 <= chunk <= max_rows
        assert sched.cdiv(rows, chunk) == sched.cdiv(rows, max_rows)

    # 2-D tile-grid packing keeps grid_y==1 when workitems fit and spills cleanly above HIP limit.
    assert sched.moe_2d_tile_grid(4, 70_000, num_warps=8, is_amd_hip=True) == (280_000, 1, 1)
    gx_hip, gy_hip, gz_hip = sched.moe_2d_tile_grid(1024, 70_000, num_warps=8, is_amd_hip=True)
    assert gz_hip == 1
    assert gy_hip > 1
    assert gx_hip * 8 * 64 <= 0xFFFF_FFFF

    # RDNA4 prefill epilogue warps: gfx1201 autotuned compact weighted_reduce to 4 warps,
    # gfx1200 keeps 2 warps, and narrow activate_quant uses 2 warps.
    gfx1200 = AcceleratorTarget(backend="hip", architecture="gfx1200")
    amd_ep = amd_be.epilogue_config(gfx1201)
    nv_ep = nv_backend.BACKEND.epilogue_config(sm120)
    assert (
        sched.select_weighted_reduce_num_warps(
            use_compact_map=True,
            prefill_warps=amd_be.epilogue_config(gfx1200).weighted_reduce_prefill_warps,
        ),
        sched.select_weighted_reduce_num_warps(
            use_compact_map=True, prefill_warps=amd_ep.weighted_reduce_prefill_warps
        ),
        sched.select_weighted_reduce_num_warps(
            use_compact_map=False, prefill_warps=amd_ep.weighted_reduce_prefill_warps
        ),
        sched.select_weighted_reduce_num_warps(
            use_compact_map=True, prefill_warps=nv_ep.weighted_reduce_prefill_warps
        ),
    ) == (2, 4, 4, 4)
    assert sched.select_int8_activate_schedule(
        512,
        use_compact_map=True,
        prefill_narrow_warps=amd_ep.activate_prefill_narrow_warps,
    ) == (
        True,
        512,
        2,
    )
    assert sched.select_int8_activate_schedule(
        768,
        use_compact_map=True,
        prefill_narrow_warps=amd_ep.activate_prefill_narrow_warps,
    ) == (
        True,
        1024,
        2,
    )
    assert sched.select_int8_activate_schedule(
        2048,
        use_compact_map=True,
        prefill_narrow_warps=amd_ep.activate_prefill_narrow_warps,
    ) == (
        True,
        2048,
        4,
    )
    assert sched.select_int8_activate_schedule(
        512,
        use_compact_map=False,
        prefill_narrow_warps=amd_ep.activate_prefill_narrow_warps,
    ) == (
        True,
        512,
        4,
    )
    assert sched.select_int8_activate_schedule(
        512,
        use_compact_map=True,
        prefill_narrow_warps=nv_ep.activate_prefill_narrow_warps,
    ) == (
        True,
        512,
        4,
    )

    # RDNA4 Trellis 3 adaptive tiers (32/128/256) and 2-tier ConvRot INT8 prefill thresholds.
    tier_checks = (
        (8, 32),
        (24, 32),
        (25, 128),
        (48, 128),
        (192, 128),
        (193, 256),
        (512, 256),
    )
    for avg_m, expected_bm in tier_checks:
        g_sched = amd_be.resolve_trellis_gluon_launch(gfx1201, avg_m=avg_m, block_size=256)
        assert g_sched is not None
        assert g_sched.block_m == expected_bm
    assert amd_be.resolve_trellis_gluon_launch(gfx1201, avg_m=513, block_size=256) is None
    fb_sched = amd_be.resolve_trellis_gluon_launch(
        gfx1201, avg_m=16, block_size=256, bucket_block_m=16
    )
    assert fb_sched is not None
    assert fb_sched.block_m == 16
    assert (
        amd_be.resolve_trellis_gluon_launch(gfx1201, avg_m=32, block_size=256, bucket_block_m=64)
        is None
    )
    assert (
        amd_be.plan_int8_prefill(
            sched.Int8PrefillInputs(
                target=gfx1201, chunk_rows=24, top_k=2, num_slots=1, active_slots_hint=0
            )
        ).block_m,
        amd_be.plan_int8_prefill(
            sched.Int8PrefillInputs(
                target=gfx1201, chunk_rows=32, top_k=2, num_slots=1, active_slots_hint=0
            )
        ).block_m,
        amd_be.plan_int8_prefill(
            sched.Int8PrefillInputs(
                target=gfx1200, chunk_rows=32, top_k=2, num_slots=1, active_slots_hint=0
            )
        ).block_m,
    ) == (16, 32, 128)


def test_nvidia_m1_fused_up_swiglu_schedule_policy() -> None:
    """Verify M=1 fused SwiGLU up_proj schedule gating across SM80-SM121."""
    nv_be = nv_backend.BACKEND

    for arch in (80, 86, 89, 120, 121):
        target = AcceleratorTarget("cuda", f"sm{arch}")
        for bs in (64, 128, 256):
            for act_fn in ("swiglu", "gelu_tanh"):
                for rows in (1, 2):
                    plan = nv_be.plan_trellis_moe(
                        moe_contracts.TrellisMoEPlanInputs(
                            target=target,
                            rows=rows,
                            top_k=8,
                            num_slots=16,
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
                    expect_fused = (rows == 1) and (act_fn == "swiglu")
                    assert plan.decode_plan.use_fused_up_swiglu is expect_fused
                    nv_up = nv_be.select_trellis_w8a8_gemv_launch(
                        target,
                        batched=(rows > 1),
                        num_pairs=rows * 8,
                        expected_slots=16,
                        out_features=512 if act_fn == "swiglu" else 256,
                        in_features=512,
                        block_size=bs,
                        rows=rows,
                        is_down=False,
                    )
                    assert nv_up is not None
                    assert nv_up.fused_up_maxnreg == (64 if (rows == 1 and arch >= 120) else None)
                    if expect_fused:
                        assert isinstance(plan.decode_plan.launch_fused_up, partial)
                        assert plan.decode_plan.launch_fused_up.keywords["spec"].maxnreg == (
                            64 if arch >= 120 else None
                        )


def test_moe_ffn_rejects_mutated_quantized_wrappers() -> None:
    """``moe_ffn`` rejects mutated wrapper invariants and corrupted storage before launch."""
    x = torch.randn((1, 128), dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1]], dtype=torch.int32)
    wts = torch.tensor([[0.5, 0.5]], dtype=torch.bfloat16)

    for weights in (
        make_trellis_moe_weights(2, 128, 128, group_size=64, dtype=torch.bfloat16, seed=771),
        make_moe_weights(
            2, 128, 128, weight_format="convrot_int8", group_size=64, dtype=torch.bfloat16, seed=772
        ),
    ):
        gu = weights.gate_up
        dn = weights.down
        assert isinstance(gu, (ConvRotTrellisTensor, ConvRotInt8Tensor))
        assert isinstance(dn, (ConvRotTrellisTensor, ConvRotInt8Tensor))

        gu.transposed = True
        try:
            with pytest.raises(NotImplementedError, match="transpose"):
                moe_ffn(x, gu, dn, ids, wts)
        finally:
            gu.transposed = False

        gu.act_per_tensor_scale = torch.tensor(1.0, dtype=torch.float32)
        try:
            with pytest.raises(ValueError, match="act_per_tensor_scale"):
                moe_ffn(x, gu, dn, ids, wts)
        finally:
            gu.act_per_tensor_scale = None

        orig_scale = gu.scale
        gu.scale = orig_scale.squeeze(2)
        try:
            with pytest.raises(ValueError, match=r"scale must .*shape"):
                moe_ffn(x, gu, dn, ids, wts)
        finally:
            gu.scale = orig_scale

        if isinstance(gu, ConvRotTrellisTensor):
            orig_bs = gu.bitstreams
            gu.bitstreams = orig_bs[..., :-1]
            try:
                with pytest.raises(ValueError, match="bitstreams"):
                    moe_ffn(x, gu, dn, ids, wts)
            finally:
                gu.bitstreams = orig_bs


def test_relu2_and_input_softcap_moe_contracts_and_reference() -> None:
    """Validate MoE relu2 + input_softcap boundary checks, FakeTensor shapes, and reference math."""
    torch.manual_seed(1180)
    x_val = torch.randn((2, 64), dtype=torch.bfloat16)
    ids_val = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    wts_val = torch.full((2, 2), 0.5, dtype=torch.bfloat16)

    w_sw = make_moe_weights(
        2, 64, 64, weight_format="convrot_int8", group_size=64, activation_fn="swiglu", seed=1181
    )
    w_r2 = make_moe_weights(
        2, 64, 64, weight_format="convrot_int8", group_size=64, activation_fn="relu2", seed=1182
    )

    # 1) Custom op rejects mismatched act_params lengths, up_first on relu2, and bad softcaps.
    with pytest.raises(ValueError, match="must have length 4"):
        torch.ops.piper_kernels.moe_ffn(
            x_val,
            ids_val,
            wts_val,
            w_sw.gate_up_qdata,
            w_sw.gate_up_scale,
            w_sw.down_qdata,
            w_sw.down_scale,
            group_size=64,
            activation="swiglu",
            act_params=[16.0],
        )
    for bad_kw, match in (
        ({"up_first": True}, "does not accept up_first"),
        ({"act_params": [7.0, 7.0, 1.702, 1.0]}, "must have length 1"),
        ({"act_params": []}, "must have length 1"),
    ):
        with pytest.raises(ValueError, match=match):
            torch.ops.piper_kernels.moe_ffn(
                x_val,
                ids_val,
                wts_val,
                w_r2.gate_up_qdata,
                w_r2.gate_up_scale,
                w_r2.down_qdata,
                w_r2.down_scale,
                group_size=64,
                activation="relu2",
                **bad_kw,
            )

    out_guard = torch.full_like(x_val, -11.0)
    for bad_cap in (0.0, -4.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="input_softcap must be finite and positive"):
            torch.ops.piper_kernels.moe_ffn_(
                x_val,
                ids_val,
                wts_val,
                w_r2.gate_up_qdata,
                w_r2.gate_up_scale,
                w_r2.down_qdata,
                w_r2.down_scale,
                out_guard,
                group_size=64,
                activation="relu2",
                act_params=[bad_cap],
            )
    assert torch.all(out_guard == -11.0)

    # 2) FakeTensor & meta shape propagation for relu2 + input_softcap across all 3 formats.
    for weight_format, group_size in (
        ("unquantized", 0),
        ("convrot_int8", 64),
        ("convrot_trellis", 64),
    ):
        real_w = (
            make_trellis_moe_weights(
                2, 64, 64, group_size=64, activation_fn="relu2", input_softcap=16.0, seed=1185
            )
            if weight_format == "convrot_trellis"
            else make_moe_weights(
                2,
                64,
                64,
                weight_format=weight_format,
                group_size=group_size,
                activation_fn="relu2",
                input_softcap=16.0,
                seed=1185,
            )
        )
        with FakeTensorMode() as fake_mode:
            fx = fake_mode.from_tensor(x_val).to("cuda")
            fids = fake_mode.from_tensor(ids_val).to("cuda")
            fwts = fake_mode.from_tensor(wts_val).to("cuda")
            fgu = fake_mode.from_tensor(real_w.gate_up).to("cuda")
            fdn = fake_mode.from_tensor(real_w.down).to("cuda")
            fy = moe_ffn(fx, fgu, fdn, fids, fwts, activation=Activation.relu2(input_softcap=16.0))
            assert fy.shape == (2, 64)
            assert fy.dtype is torch.bfloat16

    # 3) Reference math checks: relu2 zeros negatives, squares positives, softcap saturates at c^2.
    hidden, inter = 6, 6
    x = torch.ones((1, hidden), dtype=torch.float32)
    ids = torch.tensor([[0]], dtype=torch.int64)
    wts = torch.tensor([[1.0]], dtype=torch.float32)
    vals = torch.tensor([-500.0, -4.0, 0.0, 2.0, 16.0, 500.0], dtype=torch.float32)
    gu_hp = torch.zeros((1, inter, hidden), dtype=torch.float32)
    gu_hp[0, :, 0] = vals
    dn_hp = torch.eye(hidden, inter, dtype=torch.float32).unsqueeze(0)

    ref_r2 = moe_reference.moe_ffn_reference(
        x, ids, wts, gu_hp, None, dn_hp, None, group_size=0, activation_fn="relu2"
    )
    torch.testing.assert_close(ref_r2[0], torch.relu(vals).square(), rtol=1e-6, atol=1e-6)

    cap = 16.0
    capped = cap * torch.tanh(vals / cap)
    ref_r2_cap = moe_reference.moe_ffn_reference(
        x,
        ids,
        wts,
        gu_hp,
        None,
        dn_hp,
        None,
        group_size=0,
        activation_fn="relu2",
        input_softcap=cap,
    )
    torch.testing.assert_close(ref_r2_cap[0], torch.relu(capped).square(), rtol=1e-6, atol=1e-6)
    assert ref_r2_cap[0, 0].item() == 0.0
    assert ref_r2_cap[0, -1].item() == pytest.approx(cap * cap, rel=1e-5)

    ref_gelu_cap = moe_reference.moe_ffn_reference(
        x,
        ids,
        wts,
        gu_hp,
        None,
        dn_hp,
        None,
        group_size=0,
        activation_fn="gelu_tanh",
        input_softcap=cap,
    )
    torch.testing.assert_close(
        ref_gelu_cap[0],
        torch.nn.functional.gelu(capped, approximate="tanh"),
        rtol=1e-6,
        atol=1e-6,
    )


def test_activation_op_params_round_trip() -> None:
    from piper_kernels._input_activations import (  # noqa: PLC0415
        pack_activation_op_params,
        validate_activation_op_args,
    )

    assert pack_activation_op_params(None) is None
    assert validate_activation_op_args(None, act_params=None) is None
    assert pack_activation_op_params(Activation.swiglu()) is None
    assert pack_activation_op_params(Activation.gelu_tanh()) is None
    assert pack_activation_op_params(Activation.relu2()) is None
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
        unpacked = validate_activation_op_args(
            act.name, up_first=act._up_first, act_params=packed, require_activation=True
        )
        assert unpacked == act
