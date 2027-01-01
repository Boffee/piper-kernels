"""Tests for bounded sparse-attention-to-ConvRot INT8 output fusion."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch
from _accelerators import convrot_int8_sparse_output_available as output_available
from _accelerators import ensure_convrot_int8_linear_ops
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels.attention import SparsePiperConfig
from piper_kernels.attention._projected.convrot.int8_piper import ops as output_fusion

from .test_attention import (
    _HEAD_DIM,
    _HEADS,
    _operands,
    _prepare,
    _run_sparse_piper_attention_from_quantized,
)

_OUTPUT_FEATURES = 320
_REQUIRE_OUTPUT = pytest.mark.skipif(
    not output_available(), reason="requires fused sparse output support"
)


def assert_fusion_output_close(
    actual: torch.Tensor, expected: torch.Tensor, *, relative_l2: float = 1e-3
) -> None:
    """Enforce a relative-L2 pipeline accuracy bound (0.1% by default)."""
    assert (actual.shape, actual.dtype, actual.device) == (
        expected.shape,
        expected.dtype,
        expected.device,
    )
    assert bool(torch.isfinite(actual).all())
    assert bool(torch.isfinite(expected).all())
    error = (actual.double() - expected.double()).norm()
    reference_norm = expected.double().norm()
    assert bool(error <= relative_l2 * reference_norm), (
        f"fusion output error norm {error.item():.6g} exceeds "
        f"{relative_l2:g} * reference norm {reference_norm.item():.6g}"
    )


def _assert_opcheck(op: Any, args: tuple[Any, ...], kwargs: dict[str, Any] | None = None) -> None:
    assert set(torch.library.opcheck(op, args, kwargs or {}).values()) == {"SUCCESS"}


def _projection(
    *,
    bias: bool,
    bias_dtype: torch.dtype = torch.bfloat16,
    out_features: int = _OUTPUT_FEATURES,
    in_features: int = _HEADS * _HEAD_DIM,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    weight = torch.randint(-127, 128, (out_features, in_features), device="cuda", dtype=torch.int8)
    scale = torch.rand((out_features, 1), device="cuda", dtype=torch.float32).mul_(0.01).add_(0.001)
    proj_bias = torch.randn(out_features, device="cuda", dtype=bias_dtype) if bias else None
    return weight, scale, proj_bias


def _projected_coarse_gate(
    seq: int,
    *,
    heads: int = _HEADS,
    gate_in: torch.Tensor | None = None,
    gate_in_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, dict[str, object]]:
    features = heads * _HEAD_DIM
    if gate_in is None:
        gate_in = torch.randint(-127, 128, (1, seq, features), device="cuda", dtype=torch.int8)
        gate_in_scale = torch.rand((1, seq), device="cuda", dtype=torch.float32).mul_(0.01)
    assert gate_in_scale is not None
    gw, gs, gb = _projection(
        bias=True, bias_dtype=torch.float32, out_features=features, in_features=gate_in.shape[-1]
    )
    assert gb is not None
    ensure_convrot_int8_linear_ops()
    ref_gate = torch.ops.piper_kernels.convrot_int8_linear_prepared(
        gate_in, gate_in_scale, gw, gs, gb, torch.bfloat16
    ).unflatten(-1, (heads, _HEAD_DIM))
    return (
        ref_gate,
        _HEAD_DIM**-0.5,
        {
            "coarse_key_blocks": (seq + 63) // 64,
            "gate_input": gate_in,
            "gate_input_scale": gate_in_scale,
            "gate_weight_qdata": gw,
            "gate_weight_scale": gs,
            "gate_bias": gb,
        },
    )


def _arguments(  # noqa: PLR0913
    *,
    batch: int,
    sequence_length: int,
    bias: bool,
    bias_dtype: torch.dtype = torch.bfloat16,
    input_scale: torch.Tensor | None = None,
    block_lengths: torch.Tensor | None = None,
    sparse_query_blocks: int | None = None,
    coarse: tuple[torch.Tensor, float, int] | None = None,
    coarse_scale: float | None = None,
    force_blocks: dict[str, torch.Tensor] | None = None,
    compute_expected: bool = True,
) -> tuple[tuple[object, ...], dict[str, object], torch.Tensor | None]:
    operands = _operands(batch=batch, sequence_length=sequence_length)
    pq, pk, pv = _prepare(operands, block_lengths=block_lengths)
    attention = SparsePiperConfig((0.5, 1.0))
    sk_blocks = max(1, sequence_length // 64)
    weight, scale, proj_bias = _projection(bias=bias, bias_dtype=bias_dtype)
    c_gate, c_scale, c_blocks = coarse if coarse is not None else (None, coarse_scale, None)
    cfg = output_fusion.AttentionOutputConfig(
        softmax_scale=_HEAD_DIM**-0.5,
        group_size=_HEADS * _HEAD_DIM,
        query_norm_epsilon=1e-5,
        routing_mode=attention._routing_mode,
        coarse_scale=c_scale,
    )
    op_args: tuple[object, ...] = (
        operands.input_qdata,
        operands.input_scale,
        operands.query_weight,
        operands.query_weight_scale,
        *pk[:4],
        *pv,
        weight,
        scale,
        cfg,
        attention._ratio_profile,
        sequence_length,
        sk_blocks,
    )
    op_kwargs: dict[str, object] = {
        "query_norm_weight": operands.query_norm,
        "cos": operands.cos,
        "sin": operands.sin,
        "key_summary": pk[4],
        "key_aux": pk[5],
        "bias": proj_bias,
    }
    if not compute_expected:
        return op_args, op_kwargs, None
    with torch.no_grad():
        mat = _run_sparse_piper_attention_from_quantized(
            pq,
            pk,
            pv,
            attention,
            logical_sequence_length=sequence_length,
            sparse_key_blocks=sk_blocks,
            block_lengths=block_lengths,
            sparse_query_blocks=sparse_query_blocks,
            coarse_gate=c_gate,
            coarse_scale=c_scale,
            coarse_key_blocks=c_blocks,
            **(force_blocks or {}),
        )
        ensure_convrot_int8_linear_ops()
        expected = torch.ops.piper_kernels.convrot_int8_linear(
            mat.flatten(2), weight, scale, proj_bias, _HEADS * _HEAD_DIM, input_scale
        )
    return op_args, op_kwargs, expected


def _gqa_setup(
    batch: int, seq: int, q_heads: int, kv_heads: int, *, seed: int
) -> tuple[Any, Any, Any, Any, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    base = _operands(batch=batch, sequence_length=seq, heads=q_heads)
    kv_rows = kv_heads * _HEAD_DIM
    gqa = type(base)(
        base.input_qdata,
        base.input_scale,
        base.query_weight,
        base.key_weight[:kv_rows].contiguous(),
        base.value_weight[:kv_rows].contiguous(),
        base.query_weight_scale,
        base.key_weight_scale[:kv_rows].contiguous(),
        base.value_weight_scale[:kv_rows].contiguous(),
        base.query_norm,
        base.key_norm,
        base.cos,
        base.sin,
    )
    pq, pk, pv = _prepare(gqa)
    w, sc, _ = _projection(bias=False, in_features=q_heads * _HEAD_DIM)
    return gqa, pq, pk, pv, w, sc


def _gqa_op_call(
    gqa: Any,
    kv_state: tuple[tuple[Any, ...], tuple[Any, ...]],
    profile: Any,
    seq: int,
    out_proj: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    *,
    q_proj: tuple[torch.Tensor, torch.Tensor] | None = None,
    coarse_scale: float | None = None,
    extra_kw: dict[str, object] | None = None,
) -> tuple[tuple[object, ...], dict[str, object]]:
    pk, pv = kv_state
    q_w, q_s = (gqa.query_weight, gqa.query_weight_scale) if q_proj is None else q_proj
    weight, scale, bias = out_proj
    cfg = output_fusion.AttentionOutputConfig(
        softmax_scale=_HEAD_DIM**-0.5,
        group_size=256,
        query_norm_epsilon=1e-5,
        routing_mode=0,
        coarse_scale=coarse_scale,
    )
    args: tuple[object, ...] = (
        gqa.input_qdata,
        gqa.input_scale,
        q_w,
        q_s,
        *pk[:4],
        *pv,
        weight,
        scale,
        cfg,
        profile,
        seq,
        seq // 64,
        64,
    )
    kwargs: dict[str, object] = {
        "query_norm_weight": gqa.query_norm,
        "cos": gqa.cos,
        "sin": gqa.sin,
        "key_summary": pk[4],
        "key_aux": pk[5],
        "bias": bias,
        **(extra_kw or {}),
    }
    return args, kwargs


def _meta_call(
    *,
    logical_seq: int = 191,
    block_lengths: torch.Tensor | None = None,
    q_heads: int = 3,
    kv_heads: int = 3,
    in_feats: int = 256,
    profile_heads: int | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
    query_norm_epsilon: float | None = 1e-5,
    head_slice_index: int = 0,
    num_head_slices: int = 1,
) -> tuple[tuple[object, ...], dict[str, object]]:
    seq = int(block_lengths.numel()) * 64 if block_lengths is not None else logical_seq
    qw = q_heads * 128

    def _me(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device="meta")

    ratio = SparsePiperConfig((0.5,) * (profile_heads or q_heads))._ratio_profile
    cfg = output_fusion.AttentionOutputConfig(
        softmax_scale=128**-0.5,
        group_size=64,
        query_norm_epsilon=query_norm_epsilon,
        routing_mode=0,
        output_dtype=output_dtype,
        head_slice_index=head_slice_index,
        num_head_slices=num_head_slices,
    )
    args: tuple[object, ...] = (
        _me((2, seq, in_feats), torch.int8),
        _me((2, seq), torch.float32),
        _me((qw, in_feats), torch.int8),
        _me((qw, 1), torch.float32),
        _me((2, kv_heads, 192, 128), torch.int8),
        _me((2, kv_heads, 192), torch.float32),
        _me((2, kv_heads, 3, 2, 128), torch.int8),
        _me((2, kv_heads, 3, 2), torch.float32),
        _me((2, kv_heads, 3, 128, 64), torch.int8),
        _me((2, kv_heads, 192), torch.float32),
        _me((2, kv_heads, 3, 128), torch.bfloat16),
        _me((_OUTPUT_FEATURES, qw), torch.int8),
        _me((_OUTPUT_FEATURES, 1), torch.float32),
        cfg,
        ratio,
        logical_seq,
        2,
        64,
    )
    kwargs: dict[str, object] = {
        "cos": _me((seq, 96), torch.float32),
        "sin": _me((seq, 96), torch.float32),
        "key_summary": _me((2, kv_heads, 3, 128), torch.float32),
        "key_aux": _me((2, kv_heads, 3, 128), torch.float32),
        "block_lengths": block_lengths,
    }
    return args, kwargs


def _meta_residual_call(
    base: torch.Tensor,
    *,
    profile_heads: int = 3,
    head_slice_index: int = 0,
    num_head_slices: int = 1,
) -> tuple[tuple[object, ...], dict[str, object]]:
    gate = torch.empty((5, _OUTPUT_FEATURES), dtype=base.dtype, device="meta")
    idx = torch.empty(base.shape[0] * base.shape[1], dtype=torch.int64, device="meta")
    tail_args, tail_kw = _meta_call(
        logical_seq=132,
        block_lengths=torch.empty(3, dtype=torch.int32, device="meta"),
        in_feats=384,
        profile_heads=profile_heads,
        head_slice_index=head_slice_index,
        num_head_slices=num_head_slices,
    )
    return (base, gate, idx, *tail_args), tail_kw


# ---------------------------------------------------------------------------
# GPU Output Fusion Parity, Streams, Bounded Features, Coarse Gate, and opcheck
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_REQUIRE_OUTPUT
@pytest.mark.parametrize(
    ("batch", "seq", "workspace_bytes", "bias", "bias_dtype", "static"),
    [
        (1, 64, 1, False, torch.bfloat16, False),
        (1, 64, 1, False, torch.bfloat16, True),
        (1, 65, 1, True, torch.bfloat16, False),
        (1, 65, 1, True, torch.bfloat16, True),
        (2, 193, 2 * 128 * _HEADS * _HEAD_DIM * 4, True, torch.bfloat16, False),
        (2, 193, 2 * 128 * _HEADS * _HEAD_DIM * 4, True, torch.bfloat16, True),
        (1, 65, 1, True, torch.float16, False),
        (1, 65, 1, True, torch.float32, False),
    ],
)
def test_projected_query_attention_output_matches_materialized_boundary(
    batch: int,
    seq: int,
    workspace_bytes: int,
    bias: bool,
    bias_dtype: torch.dtype,
    static: bool,
) -> None:
    input_scale = torch.tensor(0.04, device="cuda") if static else None
    op_args, op_kw, expected = _arguments(
        batch=batch, sequence_length=seq, bias=bias, bias_dtype=bias_dtype, input_scale=input_scale
    )
    with torch.no_grad():
        actual = output_fusion.projected_query_attention_output_op(
            *op_args, workspace_bytes, **op_kw, output_input_scale=input_scale
        )
    assert expected is not None
    assert (actual.shape, actual.dtype) == ((batch, seq, _OUTPUT_FEATURES), torch.bfloat16)
    assert actual.is_contiguous()
    assert_fusion_output_close(actual, expected)


@pytest.mark.gpu
@_REQUIRE_OUTPUT
@pytest.mark.parametrize("forced", [False, True])
def test_projected_query_attention_output_matches_multiple_materialized_q_windows(
    forced: bool,
) -> None:
    force_blocks = (
        {
            "force_block_indices": torch.tensor(
                [[2], [1], [0], [2]], device="cuda", dtype=torch.int32
            ),
            "force_block_counts": torch.ones(4, device="cuda", dtype=torch.int32),
        }
        if forced
        else {}
    )
    op_args, op_kw, expected = _arguments(
        batch=1, sequence_length=193, bias=True, force_blocks=force_blocks
    )
    with torch.no_grad():
        actual = output_fusion.projected_query_attention_output_op(
            *op_args, 1, **op_kw, **force_blocks
        )
    assert expected is not None
    assert_fusion_output_close(actual, expected)


@pytest.mark.gpu
@_REQUIRE_OUTPUT
def test_projected_query_attention_output_obeys_a_nondefault_current_stream() -> None:
    op_args, op_kw, _ = _arguments(batch=1, sequence_length=193, bias=False, compute_expected=False)
    with torch.no_grad():
        expected = output_fusion.projected_query_attention_output_op(*op_args, 1, **op_kw)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(stream):
        actual = output_fusion.projected_query_attention_output_op(*op_args, 1, **op_kw)
    stream.synchronize()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@_REQUIRE_OUTPUT
@pytest.mark.parametrize("coarse", [False, True])
@pytest.mark.parametrize("sparse_query_blocks", [None, 2])
def test_projected_query_attention_output_supports_bounded_attention_features(
    coarse: bool, sparse_query_blocks: int | None
) -> None:
    block_lengths = torch.tensor([64, 17, 51], device="cuda", dtype=torch.int32)
    coarse_spec = (
        (torch.randn((1, 192, _HEADS, _HEAD_DIM), device="cuda", dtype=torch.bfloat16), 0.125, 3)
        if coarse
        else None
    )
    op_args, op_kw, expected = _arguments(
        batch=1,
        sequence_length=192,
        bias=True,
        block_lengths=block_lengths,
        sparse_query_blocks=sparse_query_blocks,
        coarse=coarse_spec,
    )
    c_gate, _c_scale, c_blocks = coarse_spec if coarse_spec is not None else (None, None, None)
    with torch.no_grad():
        actual = output_fusion.projected_query_attention_output_op(
            *op_args,
            1,
            sparse_query_blocks=sparse_query_blocks,
            coarse_key_blocks=c_blocks,
            block_lengths=block_lengths,
            coarse_gate=c_gate,
            **op_kw,
        )
    assert expected is not None
    assert actual.shape == expected.shape == (1, 192, _OUTPUT_FEATURES)
    assert_fusion_output_close(actual, expected)


@pytest.mark.gpu
@_REQUIRE_OUTPUT
@pytest.mark.parametrize(("seq", "nondefault_stream"), [(128, False), (193, False), (512, True)])
def test_projected_query_attention_output_projects_a_bounded_coarse_gate(
    seq: int, nondefault_stream: bool
) -> None:
    ref_gate, c_scale, gate_kw = _projected_coarse_gate(seq)
    c_blocks: Any = gate_kw["coarse_key_blocks"]
    op_args, op_kw, expected = _arguments(
        batch=1, sequence_length=seq, bias=False, coarse=(ref_gate, c_scale, c_blocks)
    )
    stream = torch.cuda.Stream() if nondefault_stream else torch.cuda.current_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = output_fusion.projected_query_attention_output_op(*op_args, 1, **op_kw, **gate_kw)
    stream.synchronize()
    assert expected is not None
    assert_fusion_output_close(actual, expected)


@pytest.mark.gpu
@_REQUIRE_OUTPUT
def test_sparse_output_custom_ops_pass_opcheck_and_reject_bad_workspace_bytes() -> None:
    op_args, op_kw, _ = _arguments(batch=1, sequence_length=128, bias=True, compute_expected=False)
    with torch.no_grad():
        for static in (False, True):
            _assert_opcheck(
                output_fusion.projected_query_attention_output_op,
                (*op_args, 1),
                {
                    **op_kw,
                    "output_input_scale": torch.tensor(0.04, device="cuda") if static else None,
                },
            )
        assert isinstance(op_args[4], torch.Tensor)
        heads = op_args[4].shape[1]
        base = torch.randn(1, 128, _OUTPUT_FEATURES, device="cuda", dtype=torch.bfloat16)
        gate = torch.full((2, _OUTPUT_FEATURES), 0.5, device="cuda", dtype=torch.bfloat16)
        gate_idx = torch.zeros(128, device="cuda", dtype=torch.int64)
        for gate_last_dim in (1, 128):
            attn_gate = torch.randn(
                1, 128, heads, gate_last_dim, device="cuda", dtype=torch.bfloat16
            )
            _assert_opcheck(
                output_fusion.projected_query_attention_output_op,
                (*op_args, 1),
                {**op_kw, "attn_gate": attn_gate},
            )
            _assert_opcheck(
                output_fusion.projected_query_attention_residual_add_op,
                (base, gate, gate_idx, *op_args, 1),
                {**op_kw, "attn_gate": attn_gate},
            )
    for bad_budget in (0, -64):
        with pytest.raises(ValueError, match="workspace_bytes"):
            output_fusion.projected_query_attention_output_op(*op_args, bad_budget, **op_kw)
    with pytest.raises(RuntimeError, match="workspace_bytes"):
        output_fusion.projected_query_attention_output_op(
            *op_args,
            1.5,  # type: ignore[arg-type]
            **op_kw,
        )


# ---------------------------------------------------------------------------
# GQA Parity, Validation, Residual Add, and Meta / Fake Kernel Contracts
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_REQUIRE_OUTPUT
@pytest.mark.parametrize("projected_coarse_gate", [False, True])
def test_projected_query_attention_output_gqa_parity_and_opcheck(
    projected_coarse_gate: bool,
) -> None:
    batch, seq, q_heads, kv_heads = 1, 192, 4, 2
    gqa, pq, pk, pv, weight, scale = _gqa_setup(batch, seq, q_heads, kv_heads, seed=211)
    attention = SparsePiperConfig((0.5, 1.0, 0.5, 1.0))
    bias = torch.randn(_OUTPUT_FEATURES, device="cuda", dtype=torch.bfloat16)
    sinks = torch.randn(q_heads, device="cuda", dtype=torch.float32) * 0.2
    attn_gate = torch.randn(batch, seq, q_heads, 1, device="cuda", dtype=torch.bfloat16)
    c_scale, c_blocks = _HEAD_DIM**-0.5, seq // 64

    if projected_coarse_gate:
        ref_gate, c_scale, extra_kw = _projected_coarse_gate(
            seq, heads=q_heads, gate_in=gqa.input_qdata, gate_in_scale=gqa.input_scale
        )
    else:
        ref_gate = torch.randn(
            (batch, seq, q_heads, _HEAD_DIM), device="cuda", dtype=torch.bfloat16
        )
        extra_kw = {"coarse_gate": ref_gate, "coarse_key_blocks": c_blocks}

    op_args, op_kw = _gqa_op_call(
        gqa,
        (pk, pv),
        attention._ratio_profile,
        seq,
        (weight, scale, bias),
        coarse_scale=c_scale,
        extra_kw=extra_kw,
    )
    with torch.no_grad():
        actual = output_fusion.projected_query_attention_output_op(
            *op_args, **op_kw, sinks=sinks, attn_gate=attn_gate
        )
        actual_no_sinks = output_fusion.projected_query_attention_output_op(*op_args, **op_kw)
        mat = _run_sparse_piper_attention_from_quantized(
            pq,
            pk,
            pv,
            attention,
            logical_sequence_length=seq,
            sparse_key_blocks=c_blocks,
            coarse_gate=ref_gate,
            coarse_scale=c_scale,
            coarse_key_blocks=c_blocks,
        )
        ensure_convrot_int8_linear_ops()
        expected = torch.ops.piper_kernels.convrot_int8_linear(
            mat.flatten(2), weight, scale, bias, 256
        )
        assert_fusion_output_close(actual_no_sinks, expected)
        assert actual.shape == (batch, seq, _OUTPUT_FEATURES)
        assert torch.isfinite(actual).all()

        _assert_opcheck(
            output_fusion.projected_query_attention_output_op,
            op_args,
            {**op_kw, "sinks": sinks, "attn_gate": attn_gate},
        )
        base = torch.randn(batch, seq, _OUTPUT_FEATURES, device="cuda", dtype=torch.bfloat16)
        res_gate = torch.full((2, _OUTPUT_FEATURES), 0.5, device="cuda", dtype=torch.bfloat16)
        res_idx = torch.zeros(seq, device="cuda", dtype=torch.int64)
        _assert_opcheck(
            output_fusion.projected_query_attention_residual_add_op,
            (base, res_gate, res_idx, *op_args),
            {**op_kw, "sinks": sinks, "attn_gate": attn_gate},
        )
        if not projected_coarse_gate:
            assert isinstance(op_args[13], output_fusion.AttentionOutputConfig)
            no_transform_cfg = replace(op_args[13], query_norm_epsilon=None)
            no_transform_args = (*op_args[:13], no_transform_cfg, *op_args[14:])
            no_transform_kw = {
                k: v for k, v in op_kw.items() if k not in ("query_norm_weight", "cos", "sin")
            }
            _assert_opcheck(
                output_fusion.projected_query_attention_output_op,
                no_transform_args,
                no_transform_kw,
            )
            _assert_opcheck(
                output_fusion.projected_query_attention_residual_add_op,
                (base, res_gate, res_idx, *no_transform_args),
                no_transform_kw,
            )
            dense_cfg = replace(no_transform_cfg, is_dense=True, coarse_scale=None)
            dense_args = (
                *no_transform_args[:13],
                dense_cfg,
                output_fusion.DENSE_RATIO_PROFILE,
                seq,
                0,
                64,
            )
            dense_kw = {"bias": bias}
            _assert_opcheck(
                output_fusion.projected_query_attention_output_op,
                dense_args,
                dense_kw,
            )
            _assert_opcheck(
                output_fusion.projected_query_attention_residual_add_op,
                (base, res_gate, res_idx, *dense_args),
                dense_kw,
            )


@pytest.mark.gpu
@_REQUIRE_OUTPUT
def test_projected_query_attention_output_gqa_validation_rejects_mismatches() -> None:
    batch, seq, q_heads, kv_heads = 1, 128, 4, 2
    gqa, _, pk, pv, weight, _ = _gqa_setup(batch, seq, q_heads, kv_heads, seed=212)
    scale = torch.ones((_OUTPUT_FEATURES, 1), device="cuda", dtype=torch.float32)
    prof2 = SparsePiperConfig((0.5, 1.0))._ratio_profile
    prof4 = SparsePiperConfig((0.5, 1.0, 0.5, 1.0))._ratio_profile

    # 1) Non-divisible Q heads (3) vs KV heads (2).
    bad_q = 3 * _HEAD_DIM
    out_proj = (weight, scale, None)
    bad_q_args, bad_q_kw = _gqa_op_call(
        gqa,
        (pk, pv),
        prof2,
        seq,
        out_proj,
        q_proj=(
            gqa.query_weight[:bad_q].contiguous(),
            gqa.query_weight_scale[:bad_q].contiguous(),
        ),
    )
    with pytest.raises(ValueError, match="divisible by sparse attention key heads"):
        output_fusion.projected_query_attention_output_op(*bad_q_args, **bad_q_kw)

    # 2) Mismatched ratio profile head count (2 vs Q=4) fails before mutating base.
    bad_prof_args, bad_prof_kw = _gqa_op_call(gqa, (pk, pv), prof2, seq, out_proj)
    with pytest.raises(ValueError, match="ratio profile must cover"):
        output_fusion.projected_query_attention_output_op(*bad_prof_args, **bad_prof_kw)
    base = torch.ones((batch, seq, _OUTPUT_FEATURES), device="cuda", dtype=torch.bfloat16)
    base_before = base.clone()
    with pytest.raises(ValueError, match="ratio profile must cover"):
        output_fusion.projected_query_attention_residual_add_op(
            base,
            torch.ones((2, _OUTPUT_FEATURES), device="cuda", dtype=torch.bfloat16),
            torch.zeros(seq, device="cuda", dtype=torch.int64),
            *bad_prof_args,
            **bad_prof_kw,
        )
    assert torch.equal(base, base_before)

    # 3) Coarse gate weight sized for kv_heads instead of q_heads is rejected.
    kv_rows = kv_heads * _HEAD_DIM
    bad_gw = torch.randint(
        -127, 128, (kv_rows, gqa.input_qdata.shape[-1]), device="cuda", dtype=torch.int8
    )
    bad_gs = torch.ones((kv_rows, 1), device="cuda", dtype=torch.float32)
    bad_gate_args, bad_gate_kw = _gqa_op_call(
        gqa,
        (pk, pv),
        prof4,
        seq,
        out_proj,
        coarse_scale=0.125,
        extra_kw={
            "coarse_key_blocks": 2,
            "gate_input": gqa.input_qdata,
            "gate_input_scale": gqa.input_scale,
            "gate_weight_qdata": bad_gw,
            "gate_weight_scale": bad_gs,
        },
    )
    with pytest.raises(ValueError, match="one D64/D128 vector per head"):
        output_fusion.projected_query_attention_output_op(*bad_gate_args, **bad_gate_kw)

    # 4) Truncated key_summary fails during context preparation before mutating base.
    short_key_args, short_key_kw = _gqa_op_call(gqa, (pk, pv), prof4, seq, out_proj)
    short_key_kw["key_summary"] = pk[4][:, :, :1].contiguous()
    short_key_kw["key_aux"] = pk[5][:, :, :1].contiguous()
    with pytest.raises(ValueError, match="contain query and key blocks"):
        output_fusion.projected_query_attention_residual_add_op(
            base,
            torch.ones((2, _OUTPUT_FEATURES), device="cuda", dtype=torch.bfloat16),
            torch.zeros(seq, device="cuda", dtype=torch.int64),
            *short_key_args,
            **short_key_kw,
        )
    assert torch.equal(base, base_before)


@pytest.mark.gpu
@_REQUIRE_OUTPUT
@pytest.mark.parametrize("seq", [193, 512])
@pytest.mark.parametrize("coarse", [False, True])
def test_residual_add_matches_materialized_projected_query_output(seq: int, coarse: bool) -> None:
    if coarse:
        _ref_gate, c_scale, optional = _projected_coarse_gate(seq)
    else:
        c_scale, optional = None, {}
    op_args, op_kw, _ = _arguments(
        batch=1,
        sequence_length=seq,
        bias=True,
        coarse_scale=c_scale,
        compute_expected=False,
    )
    attn_args = (*op_args, 1)
    all_kw = {**op_kw, **optional}
    with torch.no_grad():
        projected = output_fusion.projected_query_attention_output_op(*attn_args, **all_kw)
    torch.manual_seed(911)
    base = torch.randn_like(projected)
    gate_storage = torch.randn(5, 3 * _OUTPUT_FEATURES, device="cuda", dtype=base.dtype)
    gate = gate_storage[:, _OUTPUT_FEATURES : 2 * _OUTPUT_FEATURES]
    gate_indices = torch.randint(-5, 5, (base.shape[0] * base.shape[1],), device="cuda")
    expected = (base.float() + gate[gate_indices].view(base.shape).float() * projected.float()).to(
        base.dtype
    )
    assert isinstance(op_args[13], output_fusion.AttentionOutputConfig)
    res_cfg = replace(op_args[13], python_indexing=True)
    res_args = (*op_args[:13], res_cfg, *op_args[14:], 1)
    with torch.no_grad():
        result = output_fusion.projected_query_attention_residual_add_op(
            base, gate, gate_indices, *res_args, **all_kw
        )
    assert result is None
    torch.testing.assert_close(base, expected, atol=2e-2, rtol=2**-7)
    error_norm = torch.linalg.vector_norm(base.float() - expected.float())
    assert error_norm <= 5e-4 * torch.linalg.vector_norm(expected.float())


def test_projected_query_output_and_residual_fake_kernels() -> None:
    """Validate meta shapes, DispatchMode isolation, and residual head-slice contracts."""
    out_fake = output_fusion._projected_query_attention_output_op_fake
    res_fake = output_fusion._projected_query_attention_residual_add_op_fake
    ids = torch.empty((3, 1), device="meta", dtype=torch.int32)
    counts = torch.empty(3, device="meta", dtype=torch.int32)
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        m_args, m_kw = _meta_call(output_dtype=dtype)
        out = output_fusion.projected_query_attention_output_op(
            *m_args, **m_kw, force_block_indices=ids, force_block_counts=counts
        )
        assert (out.shape, out.dtype) == ((2, 191, _OUTPUT_FEATURES), dtype)

    pad_args, pad_kw = _meta_call(
        logical_seq=132, block_lengths=torch.empty(3, device="meta", dtype=torch.int32)
    )
    padded = output_fusion.projected_query_attention_output_op(*pad_args, **pad_kw)
    assert padded.shape == (2, 192, _OUTPUT_FEATURES)

    class _OutputOnly(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func is torch.ops.aten.new_empty.default
            return func(*args, **(kwargs or {}))

    args, kw = _meta_call()
    no_tx_args, no_tx_kw = _meta_call(query_norm_epsilon=None)
    no_tx_kw = {k: v for k, v in no_tx_kw.items() if k not in ("cos", "sin")}
    gqa_args, gqa_kw = _meta_call(q_heads=6, kv_heads=2)
    gqa_sinks = torch.empty(6, device="meta", dtype=torch.float32)
    gqa_gate = torch.empty((2, 191, 6, 1), device="meta", dtype=torch.bfloat16)
    wrong_counts = torch.empty(1, device="meta", dtype=torch.int32)
    bad_gqa_args, bad_gqa_kw = _meta_call(q_heads=3, kv_heads=2)
    meta_norm = torch.empty(128, device="meta", dtype=torch.bfloat16)
    fake_kv_cases = (
        (
            (*args[:8], torch.empty((2, 3, 192, 128), device="meta", dtype=torch.int8), *args[9:]),
            kw,
            r"V must be \[batch,heads,K64,D,64\] INT8",
        ),
        ((*args[:16], 3, *args[17:]), kw, "complete K64 blocks"),
        (
            args,
            {
                **kw,
                "key_summary": torch.empty((2, 3, 1, 128), device="meta", dtype=torch.float32),
                "key_aux": torch.empty((2, 3, 1, 128), device="meta", dtype=torch.float32),
            },
            "contain query and key blocks",
        ),
    )
    with _OutputOnly():
        assert out_fake(*args, **kw, force_block_indices=ids, force_block_counts=counts).shape == (
            2,
            191,
            _OUTPUT_FEATURES,
        )
        assert out_fake(*no_tx_args, **no_tx_kw).shape == (2, 191, _OUTPUT_FEATURES)
        assert out_fake(*gqa_args, **gqa_kw, sinks=gqa_sinks, attn_gate=gqa_gate).shape == (
            2,
            191,
            _OUTPUT_FEATURES,
        )
        with pytest.raises(ValueError, match="forced blocks require"):
            out_fake(*args, **kw, force_block_indices=ids, force_block_counts=wrong_counts)
        with pytest.raises(ValueError, match="divisible by sparse attention key heads"):
            out_fake(*bad_gqa_args, **bad_gqa_kw)
        with pytest.raises(ValueError, match="RMSNorm weight requires norm_epsilon"):
            out_fake(*no_tx_args, **no_tx_kw, query_norm_weight=meta_norm)
        with pytest.raises(ValueError, match="cos and sin must both be provided or both None"):
            out_fake(*args, **{**kw, "sin": None})
        # Fake ops enforce the same K/V storage and key-summary contracts as live dispatch.
        for f_args, f_kw, msg in fake_kv_cases:
            with pytest.raises(ValueError, match=msg):
                out_fake(*f_args, **f_kw)

    # Residual-add fake contracts: padded rows, mismatched base shapes, and head-slice checks.
    good_base = torch.empty((2, 192, _OUTPUT_FEATURES), device="meta", dtype=torch.bfloat16)
    res_args, res_kw = _meta_residual_call(good_base)
    assert res_fake(*res_args, **res_kw) is None
    for bad_shape in ((2, 132, _OUTPUT_FEATURES), (1, 192, _OUTPUT_FEATURES)):
        bad_args, bad_kw = _meta_residual_call(
            torch.empty(bad_shape, device="meta", dtype=torch.bfloat16)
        )
        with pytest.raises(ValueError, match="one row per output row"):
            res_fake(*bad_args, **bad_kw)

    for idx in range(2):
        s_args, s_kw = _meta_residual_call(
            good_base, profile_heads=6, head_slice_index=idx, num_head_slices=2
        )
        assert res_fake(*s_args, **s_kw) is None
    for p_heads, s_idx, msg in ((3, 0, "cover every head slice"), (6, 2, "head slice index")):
        bad_s_args, bad_s_kw = _meta_residual_call(
            good_base, profile_heads=p_heads, head_slice_index=s_idx, num_head_slices=2
        )
        with pytest.raises(ValueError, match=msg):
            res_fake(*bad_s_args, **bad_s_kw)


def test_output_fake_kernels_handle_dense_kv_route_cap_and_unbacked_symints() -> None:
    """Fake output ops reject dense bad K/V, uint16 route overflow, and trace unbacked SymInts."""
    from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: PLC0415
    from torch.fx.experimental.symbolic_shapes import ShapeEnv  # noqa: PLC0415

    out_fake = output_fusion._projected_query_attention_output_op_fake
    args, kw = _meta_call()

    # 1. Dense fake op rejects malformed K/V storage (not just sparse mode).
    dense_cfg = replace(args[13], is_dense=True)  # type: ignore[arg-type]
    dense_args = (
        *args[:8],
        torch.empty((2, 3, 192, 128), device="meta", dtype=torch.int8),
        *args[9:13],
        dense_cfg,
        output_fusion.DENSE_RATIO_PROFILE,
        191,
        0,
        64,
    )
    with pytest.raises(ValueError, match=r"V must be \[batch,heads,K64,D,64\] INT8"):
        out_fake(*dense_args, cos=kw["cos"], sin=kw["sin"])

    # 2. Sparse fake op enforces the uint16 route capacity limit consistently with live dispatch.
    huge_blocks = 65_537
    huge_seq = huge_blocks * 64
    with FakeTensorMode():
        huge_args = (
            torch.empty((1, huge_seq, 256), device="cuda:0", dtype=torch.int8),
            torch.empty((1, huge_seq), device="cuda:0", dtype=torch.float32),
            torch.empty((128, 256), device="cuda:0", dtype=torch.int8),
            torch.empty((128, 1), device="cuda:0", dtype=torch.float32),
            torch.empty((1, 1, huge_seq, 128), device="cuda:0", dtype=torch.int8),
            torch.empty((1, 1, huge_seq), device="cuda:0", dtype=torch.float32),
            torch.empty((1, 1, huge_blocks, 2, 128), device="cuda:0", dtype=torch.int8),
            torch.empty((1, 1, huge_blocks, 2), device="cuda:0", dtype=torch.float32),
            torch.empty((1, 1, huge_blocks, 128, 64), device="cuda:0", dtype=torch.int8),
            torch.empty((1, 1, huge_seq), device="cuda:0", dtype=torch.float32),
            torch.empty((1, 1, huge_blocks, 128), device="cuda:0", dtype=torch.bfloat16),
            torch.empty((_OUTPUT_FEATURES, 128), device="cuda:0", dtype=torch.int8),
            torch.empty((_OUTPUT_FEATURES, 1), device="cuda:0", dtype=torch.float32),
            output_fusion.AttentionOutputConfig(
                softmax_scale=128**-0.5, group_size=64, output_dtype=torch.bfloat16
            ),
            SparsePiperConfig((0.5,))._ratio_profile,
            huge_seq,
            huge_blocks,
        )
        with pytest.raises(ValueError, match="65,536"):
            out_fake(
                *huge_args,
                key_summary=torch.empty((1, 1, huge_blocks, 128), device="cuda:0"),
                key_aux=torch.empty((1, 1, huge_blocks, 128), device="cuda:0"),
            )

    # 3. Unbacked SymInt sequence lengths trace cleanly under standalone FakeTensorMode(ShapeEnv).
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_seq = shape_env.create_unbacked_symint()
        torch._check(sym_seq >= 64)
        q_in = torch.empty((1, sym_seq, 256), device="cuda:0", dtype=torch.int8)
        q_s = torch.empty((1, sym_seq), device="cuda:0", dtype=torch.float32)
        w_qk = torch.empty((128, 256), device="cuda:0", dtype=torch.int8)
        w_qks = torch.empty((128, 1), device="cuda:0", dtype=torch.float32)
        w_o = torch.empty((_OUTPUT_FEATURES, 128), device="cuda:0", dtype=torch.int8)
        w_os = torch.empty((_OUTPUT_FEATURES, 1), device="cuda:0", dtype=torch.float32)
        for is_dense in (True, False):
            k_out = output_fusion._project_key_op_fake(
                q_in,
                q_s,
                w_qk,
                w_qks,
                output_fusion.KeyProjectionConfig(head_dim=128, emit_summaries=not is_dense),
            )
            v_out = output_fusion._project_value_op_fake(q_in, q_s, w_qk, w_qks, head_dim=128)
            out = out_fake(
                q_in,
                q_s,
                w_qk,
                w_qks,
                *k_out[:4],
                *v_out,
                w_o,
                w_os,
                output_fusion.AttentionOutputConfig(
                    softmax_scale=128**-0.5,
                    group_size=64,
                    output_dtype=torch.bfloat16,
                    is_dense=is_dense,
                ),
                output_fusion.DENSE_RATIO_PROFILE
                if is_dense
                else SparsePiperConfig((0.5,))._ratio_profile,
                sym_seq,
                0 if is_dense else 1,
                key_summary=None if is_dense else k_out[4],
                key_aux=None if is_dense else k_out[5],
            )
            assert out.shape == (1, sym_seq, _OUTPUT_FEATURES)
