"""Tests for bounded sparse-attention-to-ConvRot INT8 output fusion."""

from __future__ import annotations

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
) -> tuple[torch.Tensor, dict[str, object]]:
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
    return ref_gate, {
        "coarse_scale": _HEAD_DIM**-0.5,
        "coarse_key_blocks": (seq + 63) // 64,
        "gate_input": gate_in,
        "gate_input_scale": gate_in_scale,
        "gate_weight_qdata": gw,
        "gate_weight_scale": gs,
        "gate_bias": gb,
    }


def _arguments(
    *,
    batch: int,
    sequence_length: int,
    bias: bool,
    bias_dtype: torch.dtype = torch.bfloat16,
    input_scale: torch.Tensor | None = None,
    block_lengths: torch.Tensor | None = None,
    sparse_query_blocks: int | None = None,
    coarse: tuple[torch.Tensor, float, int] | None = None,
    force_blocks: dict[str, torch.Tensor] | None = None,
    compute_expected: bool = True,
) -> tuple[tuple[object, ...], torch.Tensor | None]:
    operands = _operands(batch=batch, sequence_length=sequence_length)
    pq, pk, pv = _prepare(operands, block_lengths=block_lengths)
    attention = SparsePiperConfig((0.5, 1.0))
    sk_blocks = max(1, sequence_length // 64)
    weight, scale, proj_bias = _projection(bias=bias, bias_dtype=bias_dtype)
    c_gate, c_scale, c_blocks = coarse if coarse is not None else (None, None, None)
    op_args: tuple[object, ...] = (
        operands.input_qdata,
        operands.input_scale,
        operands.query_weight,
        operands.query_weight_scale,
        operands.query_norm,
        operands.cos,
        operands.sin,
        1e-5,
        _HEAD_DIM**-0.5,
        *pk,
        *pv,
        attention._ratio_profile,
        sk_blocks,
        sequence_length,
        attention._routing_mode,
        weight,
        scale,
        proj_bias,
        _HEADS * _HEAD_DIM,
    )
    if not compute_expected:
        return op_args, None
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
    return op_args, expected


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


def _gqa_op_args(
    gqa: Any,
    kv_state: tuple[tuple[Any, ...], tuple[Any, ...]],
    profile: torch.Tensor,
    seq: int,
    out_proj: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    *,
    q_proj: tuple[torch.Tensor, torch.Tensor] | None = None,
    extra: tuple[object, ...] = (),
) -> tuple[object, ...]:
    pk, pv = kv_state
    q_w, q_s = (gqa.query_weight, gqa.query_weight_scale) if q_proj is None else q_proj
    weight, scale, bias = out_proj
    return (
        gqa.input_qdata,
        gqa.input_scale,
        q_w,
        q_s,
        gqa.query_norm,
        gqa.cos,
        gqa.sin,
        1e-5,
        _HEAD_DIM**-0.5,
        *pk,
        *pv,
        profile,
        seq // 64,
        seq,
        0,
        weight,
        scale,
        bias,
        256,
        64,
        *extra,
    )


def _meta_args(
    *,
    logical_seq: int = 191,
    block_lengths: torch.Tensor | None = None,
    q_heads: int = 3,
    kv_heads: int = 3,
    in_feats: int = 256,
    profile_heads: int | None = None,
) -> tuple[object, ...]:
    seq = int(block_lengths.numel()) * 64 if block_lengths is not None else logical_seq
    qw = q_heads * 128

    def _me(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device="meta")

    ratio = SparsePiperConfig((0.5,) * (profile_heads or q_heads))._ratio_profile
    return (
        _me((2, seq, in_feats), torch.int8),
        _me((2, seq), torch.float32),
        _me((qw, in_feats), torch.int8),
        _me((qw, 1), torch.float32),
        None,
        _me((seq, 96), torch.float32),
        _me((seq, 96), torch.float32),
        1e-5,
        128**-0.5,
        _me((2, kv_heads, 192, 128), torch.int8),
        _me((2, kv_heads, 192), torch.float32),
        _me((2, kv_heads, 3, 2, 128), torch.int8),
        _me((2, kv_heads, 3, 2), torch.float32),
        _me((2, kv_heads, 3, 128), torch.float32),
        _me((2, kv_heads, 3, 128), torch.float32),
        _me((2, kv_heads, 3, 128, 64), torch.int8),
        _me((2, kv_heads, 192), torch.float32),
        _me((2, kv_heads, 3, 128), torch.bfloat16),
        ratio,
        2,
        logical_seq,
        0,
        _me((_OUTPUT_FEATURES, qw), torch.int8),
        _me((_OUTPUT_FEATURES, 1), torch.float32),
        None,
        64,
        64,
        block_lengths,
    )


def _meta_residual_args(base: torch.Tensor, *, profile_heads: int = 3) -> tuple[object, ...]:
    gate = torch.empty((5, _OUTPUT_FEATURES), dtype=base.dtype, device="meta")
    idx = torch.empty(base.shape[0] * base.shape[1], dtype=torch.int64, device="meta")
    tail = _meta_args(
        logical_seq=132,
        block_lengths=torch.empty(3, dtype=torch.int32, device="meta"),
        in_feats=384,
        profile_heads=profile_heads,
    )
    return (base, gate, idx, False, *tail)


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
    arguments, expected = _arguments(
        batch=batch, sequence_length=seq, bias=bias, bias_dtype=bias_dtype, input_scale=input_scale
    )
    with torch.no_grad():
        actual = output_fusion.projected_query_attention_output_op(
            *arguments, workspace_bytes, output_input_scale=input_scale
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
    arguments, expected = _arguments(
        batch=1, sequence_length=193, bias=True, force_blocks=force_blocks
    )
    with torch.no_grad():
        actual = output_fusion.projected_query_attention_output_op(*arguments, 1, **force_blocks)
    assert expected is not None
    assert_fusion_output_close(actual, expected)


@pytest.mark.gpu
@_REQUIRE_OUTPUT
def test_projected_query_attention_output_obeys_a_nondefault_current_stream() -> None:
    arguments, _ = _arguments(batch=1, sequence_length=193, bias=False, compute_expected=False)
    with torch.no_grad():
        expected = output_fusion.projected_query_attention_output_op(*arguments, 1)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(stream):
        actual = output_fusion.projected_query_attention_output_op(*arguments, 1)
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
    op_args, expected = _arguments(
        batch=1,
        sequence_length=192,
        bias=True,
        block_lengths=block_lengths,
        sparse_query_blocks=sparse_query_blocks,
        coarse=coarse_spec,
    )
    c_gate, c_scale, c_blocks = coarse_spec if coarse_spec is not None else (None, None, None)
    with torch.no_grad():
        actual = output_fusion.projected_query_attention_output_op(
            *op_args, 1, block_lengths, c_gate, c_scale, c_blocks, sparse_query_blocks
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
    ref_gate, gate_kw = _projected_coarse_gate(seq)
    c_scale: Any = gate_kw["coarse_scale"]
    c_blocks: Any = gate_kw["coarse_key_blocks"]
    op_args, expected = _arguments(
        batch=1, sequence_length=seq, bias=False, coarse=(ref_gate, c_scale, c_blocks)
    )
    stream = torch.cuda.Stream() if nondefault_stream else torch.cuda.current_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = output_fusion.projected_query_attention_output_op(*op_args, 1, **gate_kw)
    stream.synchronize()
    assert expected is not None
    assert_fusion_output_close(actual, expected)


@pytest.mark.gpu
@_REQUIRE_OUTPUT
def test_sparse_output_custom_ops_pass_opcheck_and_reject_bad_workspace_bytes() -> None:
    arguments, _ = _arguments(batch=1, sequence_length=128, bias=True, compute_expected=False)
    with torch.no_grad():
        for static in (False, True):
            _assert_opcheck(
                output_fusion.projected_query_attention_output_op,
                (*arguments, 1),
                {"output_input_scale": torch.tensor(0.04, device="cuda") if static else None},
            )
        assert isinstance(arguments[9], torch.Tensor)
        heads = arguments[9].shape[1]
        base = torch.randn(1, 128, _OUTPUT_FEATURES, device="cuda", dtype=torch.bfloat16)
        gate = torch.full((2, _OUTPUT_FEATURES), 0.5, device="cuda", dtype=torch.bfloat16)
        gate_idx = torch.zeros(128, device="cuda", dtype=torch.int64)
        for gate_last_dim in (1, 128):
            attn_gate = torch.randn(
                1, 128, heads, gate_last_dim, device="cuda", dtype=torch.bfloat16
            )
            _assert_opcheck(
                output_fusion.projected_query_attention_output_op,
                (*arguments, 1),
                {"attn_gate": attn_gate},
            )
            _assert_opcheck(
                output_fusion.projected_query_attention_residual_add_op,
                (base, gate, gate_idx, False, *arguments, 1),
                {"attn_gate": attn_gate},
            )
    for bad_budget in (0, -64):
        with pytest.raises(ValueError, match="workspace_bytes"):
            output_fusion.projected_query_attention_output_op(*arguments, bad_budget)
    with pytest.raises(RuntimeError, match="workspace_bytes"):
        output_fusion.projected_query_attention_output_op(*arguments, 1.5)  # type: ignore[arg-type]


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
        ref_gate, gkw = _projected_coarse_gate(
            seq, heads=q_heads, gate_in=gqa.input_qdata, gate_in_scale=gqa.input_scale
        )
        gate_tail: tuple[object, ...] = (
            None,
            c_scale,
            c_blocks,
            None,
            gkw["gate_input"],
            gkw["gate_input_scale"],
            gkw["gate_weight_qdata"],
            gkw["gate_weight_scale"],
            gkw["gate_bias"],
        )
    else:
        ref_gate = torch.randn(
            (batch, seq, q_heads, _HEAD_DIM), device="cuda", dtype=torch.bfloat16
        )
        gate_tail = (ref_gate, c_scale, c_blocks, None, None, None, None, None, None)

    op_args = _gqa_op_args(
        gqa,
        (pk, pv),
        attention._ratio_profile,
        seq,
        (weight, scale, bias),
        extra=(None, *gate_tail),
    )
    with torch.no_grad():
        actual = output_fusion.projected_query_attention_output_op(
            *op_args, sinks=sinks, attn_gate=attn_gate
        )
        actual_no_sinks = output_fusion.projected_query_attention_output_op(*op_args)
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
            {"sinks": sinks, "attn_gate": attn_gate},
        )
        base = torch.randn(batch, seq, _OUTPUT_FEATURES, device="cuda", dtype=torch.bfloat16)
        res_gate = torch.full((2, _OUTPUT_FEATURES), 0.5, device="cuda", dtype=torch.bfloat16)
        res_idx = torch.zeros(seq, device="cuda", dtype=torch.int64)
        _assert_opcheck(
            output_fusion.projected_query_attention_residual_add_op,
            (base, res_gate, res_idx, False, *op_args),
            {"sinks": sinks, "attn_gate": attn_gate},
        )
        if not projected_coarse_gate:
            no_transform_args = (*op_args[:4], None, None, None, None, *op_args[8:])
            _assert_opcheck(output_fusion.projected_query_attention_output_op, no_transform_args)
            _assert_opcheck(
                output_fusion.projected_query_attention_residual_add_op,
                (base, res_gate, res_idx, False, *no_transform_args),
            )
            dense_args = (
                *no_transform_args[:13],
                None,
                None,
                *no_transform_args[15:18],
                output_fusion.DENSE_RATIO_PROFILE,
                0,
                *no_transform_args[20:26],
            )
            _assert_opcheck(
                output_fusion.projected_query_attention_output_op,
                dense_args,
                {"is_dense": True},
            )
            _assert_opcheck(
                output_fusion.projected_query_attention_residual_add_op,
                (base, res_gate, res_idx, False, *dense_args),
                {"is_dense": True},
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
    with pytest.raises(ValueError, match="divisible by sparse attention key heads"):
        output_fusion.projected_query_attention_output_op(
            *_gqa_op_args(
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
        )

    # 2) Mismatched ratio profile head count (2 vs Q=4) fails before mutating base.
    bad_prof_args = _gqa_op_args(gqa, (pk, pv), prof2, seq, out_proj)
    with pytest.raises(ValueError, match="ratio profile must cover"):
        output_fusion.projected_query_attention_output_op(*bad_prof_args)
    base = torch.ones((batch, seq, _OUTPUT_FEATURES), device="cuda", dtype=torch.bfloat16)
    base_before = base.clone()
    with pytest.raises(ValueError, match="ratio profile must cover"):
        output_fusion.projected_query_attention_residual_add_op(
            base,
            torch.ones((2, _OUTPUT_FEATURES), device="cuda", dtype=torch.bfloat16),
            torch.zeros(seq, device="cuda", dtype=torch.int64),
            False,
            *bad_prof_args,
        )
    assert torch.equal(base, base_before)

    # 3) Coarse gate weight sized for kv_heads instead of q_heads is rejected.
    kv_rows = kv_heads * _HEAD_DIM
    bad_gw = torch.randint(
        -127, 128, (kv_rows, gqa.input_qdata.shape[-1]), device="cuda", dtype=torch.int8
    )
    bad_gs = torch.ones((kv_rows, 1), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="one D64/D128 vector per head"):
        output_fusion.projected_query_attention_output_op(
            *_gqa_op_args(
                gqa,
                (pk, pv),
                prof4,
                seq,
                out_proj,
                extra=(
                    None,
                    None,
                    0.125,
                    2,
                    None,
                    gqa.input_qdata,
                    gqa.input_scale,
                    bad_gw,
                    bad_gs,
                    None,
                ),
            )
        )


@pytest.mark.gpu
@_REQUIRE_OUTPUT
@pytest.mark.parametrize("seq", [193, 512])
@pytest.mark.parametrize("coarse", [False, True])
def test_residual_add_matches_materialized_projected_query_output(seq: int, coarse: bool) -> None:
    op_args, _ = _arguments(batch=1, sequence_length=seq, bias=True, compute_expected=False)
    attn_operands = (*op_args, 1)
    optional = _projected_coarse_gate(seq)[1] if coarse else {}
    with torch.no_grad():
        projected = output_fusion.projected_query_attention_output_op(*attn_operands, **optional)
    torch.manual_seed(911)
    base = torch.randn_like(projected)
    gate_storage = torch.randn(5, 3 * _OUTPUT_FEATURES, device="cuda", dtype=base.dtype)
    gate = gate_storage[:, _OUTPUT_FEATURES : 2 * _OUTPUT_FEATURES]
    gate_indices = torch.randint(-5, 5, (base.shape[0] * base.shape[1],), device="cuda")
    expected = (base.float() + gate[gate_indices].view(base.shape).float() * projected.float()).to(
        base.dtype
    )
    with torch.no_grad():
        result = output_fusion.projected_query_attention_residual_add_op(
            base, gate, gate_indices, True, *attn_operands, **optional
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
        out = output_fusion.projected_query_attention_output_op(
            *_meta_args(), output_dtype=dtype, force_block_indices=ids, force_block_counts=counts
        )
        assert (out.shape, out.dtype) == ((2, 191, _OUTPUT_FEATURES), dtype)

    padded = output_fusion.projected_query_attention_output_op(
        *_meta_args(logical_seq=132, block_lengths=torch.empty(3, device="meta", dtype=torch.int32))
    )
    assert padded.shape == (2, 192, _OUTPUT_FEATURES)

    class _OutputOnly(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func is torch.ops.aten.new_empty.default
            return func(*args, **(kwargs or {}))

    args = _meta_args()
    gqa_args = _meta_args(q_heads=6, kv_heads=2)
    gqa_sinks = torch.empty(6, device="meta", dtype=torch.float32)
    gqa_gate = torch.empty((2, 191, 6, 1), device="meta", dtype=torch.bfloat16)
    wrong_counts = torch.empty(1, device="meta", dtype=torch.int32)
    bad_gqa_args = _meta_args(q_heads=3, kv_heads=2)
    meta_norm = torch.empty(128, device="meta", dtype=torch.bfloat16)
    with _OutputOnly():
        assert out_fake(*args, force_block_indices=ids, force_block_counts=counts).shape == (
            2,
            191,
            _OUTPUT_FEATURES,
        )
        assert out_fake(*args[:4], None, None, None, None, *args[8:]).shape == (
            2,
            191,
            _OUTPUT_FEATURES,
        )
        assert out_fake(*gqa_args, sinks=gqa_sinks, attn_gate=gqa_gate).shape == (
            2,
            191,
            _OUTPUT_FEATURES,
        )
        with pytest.raises(ValueError, match="forced blocks require"):
            out_fake(*args, force_block_indices=ids, force_block_counts=wrong_counts)
        with pytest.raises(ValueError, match="divisible by sparse attention key heads"):
            out_fake(*bad_gqa_args)
        with pytest.raises(ValueError, match="RMSNorm weight requires norm_epsilon"):
            out_fake(*args[:4], meta_norm, *args[5:7], None, *args[8:])
        with pytest.raises(ValueError, match="cos and sin must both be provided or both None"):
            out_fake(*args[:6], None, *args[7:])

    # Residual-add fake contracts: padded rows, mismatched base shapes, and head-slice checks.
    good_base = torch.empty((2, 192, _OUTPUT_FEATURES), device="meta", dtype=torch.bfloat16)
    assert res_fake(*_meta_residual_args(good_base)) is None
    for bad_shape in ((2, 132, _OUTPUT_FEATURES), (1, 192, _OUTPUT_FEATURES)):
        with pytest.raises(ValueError, match="one row per output row"):
            res_fake(
                *_meta_residual_args(torch.empty(bad_shape, device="meta", dtype=torch.bfloat16))
            )

    slice_args = _meta_residual_args(good_base, profile_heads=6)
    for idx in range(2):
        assert res_fake(*slice_args, head_slice_index=idx, num_head_slices=2) is None
    for p_heads, s_idx, msg in ((3, 0, "cover every head slice"), (6, 2, "head slice index")):
        with pytest.raises(ValueError, match=msg):
            res_fake(
                *_meta_residual_args(good_base, profile_heads=p_heads),
                head_slice_index=s_idx,
                num_head_slices=2,
            )
