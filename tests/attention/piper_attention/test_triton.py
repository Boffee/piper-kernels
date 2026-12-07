"""GPU tests for NVIDIA Piper preparation and the Triton/Gluon recurrences."""

import math
from dataclasses import replace
from typing import Any, Literal

import pytest
import torch
import triton
import triton.language as tl
from _accelerators import exact_sm120_available
from _triton_inspection import compiled_artifact
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.tools.tensor_descriptor import TensorDescriptor

from piper_kernels import piper_attention
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.piper.triton import conservative_value_log_scale_bound
from piper_kernels.attention._kernels.qk_quantization.int8.sage import triton as qk_quantization
from piper_kernels.attention._piper import (
    _quantization,
    _quantized_dispatch,
)
from piper_kernels.attention._piper._nvidia import gluon_async_copy as _gluon_async_copy
from piper_kernels.attention._piper._nvidia import policy as _policy
from piper_kernels.attention._piper._nvidia import triton as _backend
from piper_kernels.attention._piper.reference import reference_piper_attention

_launch_piper_attention = _backend._launch_piper_attention
_prepare_piper_attention = _backend._prepare_piper_attention
_ptx_float32_to_uint8x4 = _backend._ptx_float32_to_uint8x4
_run_piper_attention = _backend._run_piper_attention
default_execution_plan = _backend.default_execution_plan


def _piper_gpu_available() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] in (8, 12)
    )


def _qk_quantization() -> Literal["per_thread", "per_warp"]:
    return "per_warp" if torch.cuda.get_device_capability()[0] == 12 else "per_thread"


def _sqnr_db(actual: torch.Tensor, reference: torch.Tensor) -> float:
    reference_float = reference.float()
    error_float = actual.float() - reference_float
    signal_energy = torch.sum(reference_float.square())
    error_energy = torch.sum(error_float.square())
    return float(10 * torch.log10(signal_energy / error_energy))


def _on_triton(
    plan: _policy.PiperAttentionExecutionPlan,
) -> _policy.PiperAttentionExecutionPlan:
    """Return the same recurrence on the Triton kernel, dropping Gluon-only choices."""
    return replace(
        plan, attention_kernel="triton", max_registers=None, fuse_query_quantization=False
    )


def _triton_plan(query: torch.Tensor, is_causal: bool) -> _policy.PiperAttentionExecutionPlan:
    """Return the production plan for Triton-kernel controls, even where Gluon is default."""
    return _on_triton(default_execution_plan(query, is_causal))


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not _piper_gpu_available(),
        reason="requires NVIDIA SM8x or consumer Blackwell SM12x mixed-sign MMAv2",
    ),
]


@triton.jit
def _stock_uint8_conversion_kernel(input_ptr, output_ptr):
    offsets = tl.arange(0, 256)
    values = tl.load(input_ptr + offsets)
    codes = tl.minimum(255.0, values).to(tl.int32)
    tl.store(output_ptr + offsets, codes.to(tl.uint8))


@triton.jit
def _packed_uint8_conversion_kernel(input_ptr, output_ptr):
    offsets = tl.arange(0, 256)
    values = tl.load(input_ptr + offsets)
    tl.store(output_ptr + offsets, _ptx_float32_to_uint8x4(values))


@triton.jit
def _value_log_scale_bound_kernel(input_ptr, output_ptr, elements: tl.constexpr):
    offsets = tl.program_id(0) * 256 + tl.arange(0, 256)
    mask = offsets < elements
    multipliers = tl.load(input_ptr + offsets, mask=mask)
    bounds = conservative_value_log_scale_bound(multipliers)
    tl.store(output_ptr + offsets, bounds, mask=mask)


def test_derived_value_log_scale_is_conservative_for_all_fp32_mantissas() -> None:
    mantissa_count = 1 << 23
    mantissas = torch.arange(mantissa_count, device="cuda", dtype=torch.int32)
    for exponent in (1, 2, 126, 127, 128, 191, 253, 254):
        multipliers = (mantissas | (exponent << 23)).view(torch.float32)
        bounds = torch.empty_like(multipliers)

        _value_log_scale_bound_kernel[(triton.cdiv(mantissa_count, 256),)](
            multipliers,
            bounds,
            elements=mantissa_count,
            num_warps=4,
        )
        # The multiplier is the authoritative rounded FP32 metadata consumed
        # by the kernel, so this is the exact scale it can safely reconstruct.
        exact = torch.log2(multipliers) - math.log2(255.0)
        gap = bounds - exact

        assert gap.min().item() >= 0.0
        assert gap.max().item() < 0.087


@pytest.mark.parametrize("round_probability_codes", [False, True])
def test_packed_uint8_conversion_matches_stock_triton(
    round_probability_codes: bool,
) -> None:
    values = torch.linspace(0.0, 300.0, 256, device="cuda", dtype=torch.float32)
    edge_values = torch.tensor(
        [
            0.0,
            0.49999997,
            0.5,
            0.99999994,
            1.0,
            1.4999999,
            1.5,
            127.49999,
            127.5,
            254.49998,
            254.5,
            254.99998,
            255.0,
            255.49998,
            256.0,
            300.0,
            # PTX clamps finite FP32-to-S32 overflow before the saturated pack.
            2147483648.0,
            4294967296.0,
            1.0e20,
            torch.finfo(torch.float32).max,
        ],
        device="cuda",
        dtype=torch.float32,
    )
    values[: edge_values.numel()] = edge_values
    if round_probability_codes:
        values += 0.5
    stock = torch.empty(256, device="cuda", dtype=torch.uint8)
    packed = torch.empty_like(stock)

    _stock_uint8_conversion_kernel[(1,)](values, stock, num_warps=4)
    _packed_uint8_conversion_kernel[(1,)](values, packed, num_warps=4)
    torch.cuda.synchronize()

    assert torch.equal(packed, stock)
    ptx = compiled_artifact(_packed_uint8_conversion_kernel, "ptx")
    assert ptx.count("cvt.rzi.s32.f32") == 4
    assert ptx.count("cvt.pack.sat.u8.s32.b32") == 2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_triton_matches_quantized_reference(
    dtype: torch.dtype,
    head_dim: int,
    is_causal: bool,
) -> None:
    torch.manual_seed(54)
    query = torch.randn(1, 193, 2, head_dim, device="cuda", dtype=dtype)
    key = torch.randn_like(query)
    value = torch.randn_like(query)

    with torch.no_grad():
        actual = piper_attention(
            query,
            key,
            value,
            is_causal=is_causal,
        )
        expected = reference_piper_attention(
            query,
            key,
            value,
            head_dim**-0.5,
            is_causal,
            qk_quantization=_qk_quantization(),
        )
    error = (actual.float() - expected.float()).abs()

    assert actual.shape == query.shape
    assert actual.dtype is dtype
    assert torch.isfinite(actual).all()
    assert error.mean().item() < 0.003
    assert error.max().item() < 0.12


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("query_length", [128, 129])
def test_aligned_rectangular_key_tiles_do_not_require_square_attention(
    head_dim: int,
    query_length: int,
) -> None:
    torch.manual_seed(75 + head_dim + query_length)
    query = torch.randn(1, query_length, 2, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 64, 2, head_dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)

    with torch.no_grad():
        actual = piper_attention(query, key, value)
        expected = reference_piper_attention(
            query,
            key,
            value,
            head_dim**-0.5,
            False,
            qk_quantization=_qk_quantization(),
        )
    error = (actual.float() - expected.float()).abs()

    assert torch.isfinite(actual).all()
    assert error.mean().item() < 0.003
    assert error.max().item() < 0.12


@pytest.mark.parametrize("key_length", [1, 63, 65, 127, 129, 193])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("derive_value_log_bound", [False, True])
def test_noncausal_ragged_key_tail_matches_quantized_reference(
    key_length: int,
    head_dim: int,
    derive_value_log_bound: bool,
) -> None:
    torch.manual_seed(81 + key_length + head_dim)
    query = torch.randn(1, 1, 129, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 1, key_length, head_dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    plan = replace(
        _triton_plan(query, False),
        derive_value_log_bound=derive_value_log_bound,
    )

    with torch.no_grad():
        actual = _run_piper_attention(
            query,
            key,
            value,
            head_dim**-0.5,
            False,
            execution_plan=plan,
        )
        expected = reference_piper_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            head_dim**-0.5,
            False,
            qk_quantization=_qk_quantization(),
        ).transpose(1, 2)
    error = (actual.float() - expected.float()).abs()

    assert torch.isfinite(actual).all()
    assert error.mean().item() < 0.003
    assert error.max().item() < 0.12


@pytest.mark.parametrize("is_causal", [False, True])
def test_packed_probability_conversion_matches_stock_attention(
    is_causal: bool,
) -> None:
    torch.manual_seed(63 + is_causal)
    query = torch.randn(1, 1, 193, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    plan = replace(
        _triton_plan(query, is_causal),
        use_tensor_descriptors=False,
        num_stages=3,
    )
    arguments = (query, key, value, 128**-0.5, is_causal)

    with torch.no_grad():
        stock = _run_piper_attention(
            *arguments,
            execution_plan=replace(
                plan,
                use_packed_probability_conversion=False,
            ),
        )
        packed = _run_piper_attention(
            *arguments,
            execution_plan=replace(
                plan,
                use_packed_probability_conversion=True,
            ),
        )

    assert torch.equal(packed, stock)


@pytest.mark.parametrize("sequence", [63, 64, 65, 127, 128, 129, 193])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("block_m", [64, 128])
def test_optimized_causal_traversal_matches_fully_masked_loop(
    sequence: int,
    head_dim: int,
    block_m: int,
) -> None:
    torch.manual_seed(74 + sequence + head_dim)
    query = torch.randn(1, 1, sequence, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    base_plan = replace(
        _triton_plan(query, True),
        block_m=block_m,
    )
    arguments = (query, key, value, head_dim**-0.5, True)

    with torch.no_grad():
        masked = _run_piper_attention(
            *arguments,
            execution_plan=replace(base_plan, optimize_causal_traversal=False),
        )
        partitioned = _run_piper_attention(
            *arguments,
            execution_plan=replace(base_plan, optimize_causal_traversal=True),
        )

    # The two traversal orders can straddle one final BF16 rounding boundary.
    torch.testing.assert_close(partitioned, masked, atol=2**-9, rtol=0.0)


def _sm89_plans(
    query: torch.Tensor,
    is_causal: bool,
) -> tuple[_policy.PiperAttentionExecutionPlan, _policy.PiperAttentionExecutionPlan]:
    """Return the SM89 Gluon plan and the Triton plan with the same recurrence."""
    gluon_plan = default_execution_plan(
        query,
        is_causal,
        target=AcceleratorTarget(backend="cuda", architecture="sm89"),
    )
    return gluon_plan, _on_triton(gluon_plan)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize(
    ("batch", "heads", "kv_heads", "query_length", "key_length"),
    [
        (1, 2, 2, 1, 1),
        (1, 2, 2, 63, 63),
        (1, 2, 2, 64, 64),
        (1, 2, 2, 193, 193),
        (2, 6, 2, 67, 67),
        (2, 4, 1, 320, 320),
        (1, 2, 2, 129, 65),
        (1, 2, 2, 300, 1100),
    ],
)
def test_gluon_kernel_matches_triton_recurrence(
    dtype: torch.dtype,
    head_dim: int,
    is_causal: bool,
    batch: int,
    heads: int,
    kv_heads: int,
    query_length: int,
    key_length: int,
) -> None:
    if is_causal and query_length != key_length:
        pytest.skip("causal attention is square")
    torch.manual_seed(101 + query_length + key_length + head_dim)
    query = torch.randn(batch, heads, query_length, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(batch, kv_heads, key_length, head_dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    gluon_plan, triton_plan = _sm89_plans(query, is_causal)
    arguments = (query, key, value, head_dim**-0.5, is_causal)

    with torch.no_grad():
        gluon = _run_piper_attention(*arguments, execution_plan=gluon_plan)
        stock = _run_piper_attention(*arguments, execution_plan=triton_plan)

    assert gluon.shape == query.shape
    assert gluon.dtype is dtype
    assert torch.isfinite(gluon).all()
    # Both kernels share the recurrence; FP32 operation order can move a value
    # across one final output rounding boundary.
    torch.testing.assert_close(gluon, stock, atol=2**-8, rtol=torch.finfo(dtype).eps)


def test_gluon_ragged_lengths_reuse_one_specialization() -> None:
    launched: list[Any] = []

    def record_launch(metadata: Any) -> None:
        info = metadata.get()
        if info.get("name") == "_dense_piper_attention_kernel":
            launched.append(info["function"])

    triton.knobs.runtime.launch_enter_hook.add(record_launch)
    try:
        with torch.no_grad():
            for query_length, key_length in ((1, 1), (63, 63), (64, 64), (193, 193), (320, 320)):
                query = torch.randn(1, 2, query_length, 64, device="cuda", dtype=torch.bfloat16)
                key = torch.randn(1, 2, key_length, 64, device="cuda", dtype=torch.bfloat16)
                gluon_plan, _ = _sm89_plans(query, True)
                _run_piper_attention(query, key, key, 0.125, True, execution_plan=gluon_plan)
            torch.cuda.synchronize()
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(record_launch)

    assert len(launched) == 5
    assert len(set(launched)) == 1


@pytest.mark.gpu
@pytest.mark.skipif(not _piper_gpu_available(), reason="requires NVIDIA mixed-sign MMA")
def test_triton_sequence_lengths_reuse_one_specialization() -> None:
    launched: list[Any] = []

    def record_launch(metadata: Any) -> None:
        info = metadata.get()
        if info.get("name") in ("_piper_attention_kernel", "_dense_piper_attention_kernel"):
            launched.append(info["function"])

    triton.knobs.runtime.launch_enter_hook.add(record_launch)
    try:
        with torch.no_grad():
            for sequence in (65, 193, 257):
                query = torch.randn(1, sequence, 2, 128, device="cuda", dtype=torch.bfloat16)
                piper_attention(query, query, query)
            torch.cuda.synchronize()
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(record_launch)

    assert len(launched) == 3
    assert len(set(launched)) == 1


@gluon.jit
def _gluon_query_quantization_kernel(
    query_ptr,
    output_ptr,
    scale_ptr,
    softmax_scale,
    query_length,
    head_dim: gl.constexpr,
    block_q: gl.constexpr,
):
    # The same row layouts as the Gluon attention prologue.
    row_threads: gl.constexpr = 128 // block_q
    layout: gl.constexpr = gl.BlockedLayout(
        [1, head_dim // row_threads], [32 // row_threads, row_threads], [4, 1], [1, 0]
    )
    final_layout: gl.constexpr = gl.BlockedLayout(
        [1, head_dim // (2 * row_threads)], [32 // row_threads, row_threads], [4, 1], [1, 0]
    )
    start = gl.program_id(0) * block_q
    head = gl.program_id(1)
    rows = start + gl.arange(0, block_q, gl.SliceLayout(1, layout))
    features = gl.arange(0, head_dim, gl.SliceLayout(0, layout))
    offsets = (head * query_length + rows[:, None]) * head_dim + features[None, :]
    valid = (rows < query_length)[:, None]
    values = gl.load(query_ptr + offsets, mask=valid, other=0.0).to(gl.float32)
    quantized, row_scale = _gluon_async_copy._quantize_query_rows(
        values, softmax_scale, head_dim, final_layout
    )
    quantized = gl.convert_layout(quantized, layout)
    gl.store(output_ptr + offsets, quantized, mask=valid)
    scale_rows = start + gl.arange(0, block_q, row_scale.type.layout)
    gl.store(
        scale_ptr + head * query_length + scale_rows, row_scale, mask=scale_rows < query_length
    )


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("block_q", [64, 128])
@pytest.mark.parametrize("query_length", [193, 4096])
def test_gluon_query_quantization_matches_sage_per_thread_kernel(
    head_dim: int,
    block_q: int,
    query_length: int,
) -> None:
    torch.manual_seed(107 + head_dim + query_length)
    query = torch.randn(1, 4, query_length, head_dim, device="cuda", dtype=torch.bfloat16) * 3
    query[..., 5] += 20
    expected_query, expected_scale = qk_quantization.prepare_query(query, 0.1, grouped=False)
    actual_query = torch.empty_like(expected_query)
    actual_scale = torch.empty_like(expected_scale)

    _gluon_query_quantization_kernel[(triton.cdiv(query_length, block_q), 4)](
        query,
        actual_query,
        actual_scale,
        0.1,
        query_length,
        head_dim,
        block_q,
        num_warps=4,
    )

    assert torch.equal(actual_query, expected_query)
    assert torch.equal(actual_scale, expected_scale)


def test_per_thread_key_scales_match_gluon_mma_columns() -> None:
    # The Gluon kernel reads one K scale per MMA thread and tile: keys 8j + 2t
    # and 8j + 2t + 1 of every K64 tile must share one scale for each t.
    torch.manual_seed(103)
    query = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 2, 256, 64, device="cuda", dtype=torch.bfloat16)
    gluon_plan, _ = _sm89_plans(query, False)

    with torch.no_grad():
        prepared = _prepare_piper_attention(
            query,
            key,
            key,
            0.125,
            False,
            execution_plan=gluon_plan,
        )

    groups = prepared.context.key_scale.reshape(1, 2, 4, 8, 4, 2)
    assert torch.equal(groups, groups[:, :, :, :1, :, :1].expand_as(groups))
    assert groups[:, :, :, 0, :, 0].unique().numel() > 1


def test_gluon_storage_holds_whole_query_and_key_tiles() -> None:
    query = torch.randn(1, 2, 193, 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 2, 65, 64, device="cuda", dtype=torch.bfloat16)
    gluon_plan, _ = _sm89_plans(query, False)

    with torch.no_grad():
        prepared = _prepare_piper_attention(
            query,
            key,
            key,
            0.125,
            False,
            execution_plan=replace(gluon_plan, fuse_query_quantization=False),
        )

    assert prepared.query.data.shape[2] == 256
    assert prepared.query.scale.shape[2] == 256
    assert isinstance(prepared.context.key, torch.Tensor)
    assert isinstance(prepared.context.value, torch.Tensor)
    assert prepared.context.key.shape[2] == 128
    assert prepared.context.value.shape[3] == 128


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("sequence", [193, 8192, 32768])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_sm89_measured_schedule_clears_relative_quality_gate(
    sequence: int,
    head_dim: int,
    is_causal: bool,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(68)
    query = torch.randn(1, 1, sequence, head_dim, device="cuda", dtype=dtype)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    target = AcceleratorTarget(backend="cuda", architecture="sm89")
    specialized_plan = default_execution_plan(
        query,
        is_causal,
        target=target,
    )
    generic_plan = _policy._generic_execution_plan(
        target,
        head_dim=head_dim,
        is_causal=is_causal,
    )

    assert specialized_plan.derive_value_log_bound
    assert specialized_plan.use_packed_probability_conversion
    with torch.no_grad():
        specialized = _run_piper_attention(
            query,
            key,
            value,
            head_dim**-0.5,
            is_causal,
            execution_plan=specialized_plan,
        )
        generic = _run_piper_attention(
            query,
            key,
            value,
            head_dim**-0.5,
            is_causal,
            execution_plan=generic_plan,
        )
        reference = torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            is_causal=is_causal,
        )

    assert torch.isfinite(specialized).all()
    assert _sqnr_db(specialized, reference) >= _sqnr_db(generic, reference) - 0.5


def test_derived_value_log_bound_skips_log_metadata() -> None:
    torch.manual_seed(71)
    query = torch.randn(1, 1, 193, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 1, 257, 128, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    target = AcceleratorTarget(backend="cuda", architecture="sm89")
    base_plan = default_execution_plan(
        query,
        False,
        target=target,
    )
    derived_plan = replace(base_plan, derive_value_log_bound=True)

    with torch.no_grad():
        prepared = _prepare_piper_attention(
            query,
            key,
            value,
            128**-0.5,
            False,
            execution_plan=derived_plan,
        )
        output = _launch_piper_attention(prepared).clone()

    assert prepared.context.value_log_scale.numel() == 1
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_derived_value_log_bound_runs_all_common_modes(
    dtype: torch.dtype,
    head_dim: int,
    is_causal: bool,
) -> None:
    torch.manual_seed(72)
    query_length = 193
    key_length = query_length if is_causal else 257
    query = torch.randn(1, 1, query_length, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(1, 1, key_length, head_dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    base_plan = _triton_plan(query, is_causal)
    stored_plan = replace(base_plan, derive_value_log_bound=False)
    derived_plan = replace(base_plan, derive_value_log_bound=True)

    with torch.no_grad():
        stored_prepared = _prepare_piper_attention(
            query,
            key,
            value,
            head_dim**-0.5,
            is_causal,
            execution_plan=stored_plan,
        )
        derived_prepared = _prepare_piper_attention(
            query,
            key,
            value,
            head_dim**-0.5,
            is_causal,
            execution_plan=derived_plan,
        )
        stored = _launch_piper_attention(stored_prepared).clone()
        derived = _launch_piper_attention(derived_prepared).clone()
        reference = reference_piper_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            head_dim**-0.5,
            is_causal,
            qk_quantization=_qk_quantization(),
        ).transpose(1, 2)

    assert stored_prepared.context.value_log_scale.numel() == key_length
    assert derived_prepared.context.value_log_scale.numel() == 1
    assert torch.isfinite(derived).all()
    assert _sqnr_db(derived, reference) >= 40.0
    assert _sqnr_db(derived, stored) >= 35.0


@pytest.mark.parametrize("is_causal", [False, True])
def test_centered_value_fusion_restores_constant_value(is_causal: bool) -> None:
    torch.manual_seed(56)
    query = torch.randn(1, 1024, 2, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value_row = torch.randn(1, 1, 2, 128, device="cuda", dtype=torch.bfloat16)
    value = value_row.expand_as(query).contiguous()

    with torch.no_grad():
        actual = piper_attention(query, key, value, is_causal=is_causal)

    torch.testing.assert_close(actual, value, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("architecture", ["sm120", "sm89"])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("constant_value", [2.0**100, -(2.0**100)])
def test_centered_value_fusion_restores_large_constant_value(
    architecture: str,
    head_dim: int,
    is_causal: bool,
    constant_value: float,
) -> None:
    query = torch.zeros((1, 2, 2048, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.zeros_like(query)
    value = torch.full_like(query, constant_value)
    plan = default_execution_plan(
        query,
        is_causal,
        target=AcceleratorTarget("cuda", architecture),
    )

    with torch.no_grad():
        actual = _run_piper_attention(
            query,
            key,
            value,
            head_dim**-0.5,
            is_causal,
            execution_plan=plan,
        )

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, value, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("optimize_causal_traversal", [False, True])
def test_causal_triton_is_independent_of_future_value_rows(
    optimize_causal_traversal: bool,
) -> None:
    torch.manual_seed(62)
    query = torch.randn(1, 1, 1057, 64, device="cuda", dtype=torch.float16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    changed_value = value.clone()
    changed_value[:, :, 1024:] = torch.randn_like(changed_value[:, :, 1024:]) * 32
    plan = replace(
        _triton_plan(query, True),
        optimize_causal_traversal=optimize_causal_traversal,
    )

    with torch.no_grad():
        original = _run_piper_attention(
            query,
            key,
            value,
            64**-0.5,
            True,
            execution_plan=plan,
        )
        changed = _run_piper_attention(
            query,
            key,
            changed_value,
            64**-0.5,
            True,
            execution_plan=plan,
        )

    torch.testing.assert_close(
        original[:, :, :1024],
        changed[:, :, :1024],
        atol=0.0,
        rtol=0.0,
    )


def test_large_value_scale_multiplier_remains_finite() -> None:
    query = torch.ones((1, 1, 64, 64), device="cuda", dtype=torch.float16)
    key = torch.ones_like(query)
    key[:, :, 0] = -1
    value = torch.ones_like(query)
    value[:, :, 0] = 40000
    plan = default_execution_plan(query, False)

    with torch.no_grad():
        prepared = _prepare_piper_attention(
            query,
            key,
            value,
            64**-0.5,
            False,
            execution_plan=plan,
        )
        actual = _launch_piper_attention(prepared)

    assert prepared.context.value_scale_multiplier.dtype is torch.float32
    assert torch.isfinite(prepared.context.value_scale_multiplier).all()
    assert torch.isfinite(actual).all()


def test_biased_value_quality() -> None:
    torch.manual_seed(57)
    sequence = 1024
    query = torch.randn(1, sequence, 1, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    offset = torch.linspace(-8, 8, 128, device="cuda").reshape(1, 1, 1, 128)
    value = (offset + torch.randn_like(query.float()) * 0.25).to(torch.bfloat16)

    with torch.no_grad():
        actual = piper_attention(query, key, value)
        expected = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        ).transpose(1, 2)

    mse = (actual.float() - expected.float()).square().mean()
    assert mse < 1e-3


@pytest.mark.skipif(not exact_sm120_available(), reason="test requires exact SM120 policy")
@pytest.mark.parametrize("derive_value_log_bound", [False, True])
def test_long_descriptor_path_matches_pointer_path(
    derive_value_log_bound: bool,
) -> None:
    torch.manual_seed(59)
    sequence = 8192
    query = torch.randn(1, 1, sequence, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    arguments = (query, key, value, 128**-0.5, False)
    descriptor_plan = replace(
        default_execution_plan(query, False),
        derive_value_log_bound=derive_value_log_bound,
    )
    pointer_plan = replace(
        descriptor_plan,
        use_tensor_descriptors=False,
        num_stages=3,
    )

    with torch.no_grad():
        descriptor_prepared = _prepare_piper_attention(
            *arguments,
            execution_plan=descriptor_plan,
        )
        descriptor = _launch_piper_attention(descriptor_prepared)
        pointer_prepared = _prepare_piper_attention(
            *arguments,
            execution_plan=pointer_plan,
        )
        pointer = _launch_piper_attention(pointer_prepared)

    assert isinstance(descriptor_prepared.query.data, torch.Tensor)
    assert isinstance(descriptor_prepared.query.descriptor, TensorDescriptor)
    assert descriptor_prepared.query.descriptor.block_shape == [1, 128, 128]
    assert pointer_prepared.query.descriptor is None
    torch.testing.assert_close(descriptor, pointer, atol=2**-9, rtol=0.0)


@pytest.mark.skipif(not exact_sm120_available(), reason="test requires exact SM120 policy")
def test_ragged_query_tail_falls_back_to_masked_pointer_load() -> None:
    torch.manual_seed(76)
    sequence = 129
    query = torch.randn(1, 1, sequence, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    plan = default_execution_plan(query, False)

    with torch.no_grad():
        prepared = _prepare_piper_attention(
            query,
            key,
            value,
            128**-0.5,
            False,
            execution_plan=plan,
        )
        descriptor = _launch_piper_attention(prepared).clone()
        pointer = _launch_piper_attention(
            replace(prepared, query=replace(prepared.query, descriptor=None))
        )

    assert isinstance(prepared.query.descriptor, TensorDescriptor)
    assert prepared.query.descriptor.shape == [1, sequence, 128]
    assert torch.isfinite(descriptor).all()
    torch.testing.assert_close(descriptor, pointer, atol=2**-9, rtol=0.0)


@pytest.mark.parametrize("query_length", [1, 63, 64, 65, 127, 128, 129, 193])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("kernel_name", ["triton", "gluon"])
def test_one_launch_covers_all_query_rows(query_length, head_dim, is_causal, kernel_name) -> None:
    torch.manual_seed(419)
    # Projection-style strides, two batches, and grouped K/V catch tail offsets
    # that would otherwise alias the next head or batch.
    query = torch.randn(
        2, query_length, 6, head_dim, device="cuda", dtype=torch.bfloat16
    ).transpose(1, 2)
    key = torch.randn(
        2,
        query_length if is_causal else 131,
        2,
        head_dim,
        device="cuda",
        dtype=query.dtype,
    ).transpose(1, 2)
    value = torch.randn_like(key)
    # Each kernel family is checked on every GPU; SM89 selects the Gluon kernel.
    if kernel_name == "gluon":
        plan, _ = _sm89_plans(query, is_causal)
    else:
        plan = _triton_plan(query, is_causal)
    prepared = _prepare_piper_attention(
        query, key, value, head_dim**-0.5, is_causal, execution_plan=plan
    )
    guarded = torch.full((query.numel() + 32,), 7.0, device=query.device, dtype=query.dtype)
    output = guarded[16:-16].view(query.shape)
    output.fill_(float("nan"))
    prepared = replace(prepared, output=output)
    launches: list[str] = []

    def _record_launch(metadata) -> None:
        data = metadata.get()
        if isinstance(data, dict) and data.get("name") in (
            "_piper_attention_kernel",
            "_dense_piper_attention_kernel",
        ):
            launches.append(str(data["name"]))

    triton.knobs.runtime.launch_enter_hook.add(_record_launch)
    try:
        with torch.no_grad():
            actual = _launch_piper_attention(prepared)
            expected = reference_piper_attention(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                head_dim**-0.5,
                is_causal,
                qk_quantization="per_warp" if plan.grouped_qk else "per_thread",
            ).transpose(1, 2)
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_record_launch)
    assert len(launches) == 1
    assert torch.isfinite(actual).all()
    assert torch.all(guarded[:16] == 7.0)
    assert torch.all(guarded[-16:] == 7.0)
    error = (actual.float() - expected.float()).abs()
    assert error.mean().item() < 0.003
    assert error.max().item() < 0.12


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_causal", [False, True])
def test_context_reused_with_new_queries_and_caller_outputs(head_dim, dtype, is_causal) -> None:
    torch.manual_seed(421)
    key_length = 193
    key = torch.randn(2, key_length, 2, head_dim, device="cuda", dtype=dtype).transpose(1, 2)
    value = torch.randn_like(key)
    queries = [
        torch.randn(2, key_length, 4, head_dim, device="cuda", dtype=dtype).transpose(1, 2),
        torch.randn(
            2, key_length if is_causal else 65, 6, head_dim, device="cuda", dtype=dtype
        ).transpose(1, 2),
    ]
    scale = head_dim**-0.5
    plan = default_execution_plan(queries[0], is_causal)
    with torch.no_grad():
        expected = [
            _run_piper_attention(query, key, value, scale, is_causal, execution_plan=plan)
            for query in queries
        ]
        context = _backend._prepare_piper_context(
            key, value, is_causal=is_causal, execution_plan=plan
        )
        launched: list[str] = []

        def _record_launch(metadata) -> None:
            data = metadata.get()
            if isinstance(data, dict) and "name" in data:
                launched.append(str(data["name"]))

        triton.knobs.runtime.launch_enter_hook.add(_record_launch)
        try:
            for query, reference in zip(queries, expected, strict=True):
                prepared_query = _backend._prepare_piper_query(query, scale, execution_plan=plan)
                guarded = torch.full((query.numel() + 32,), 7.0, device=query.device, dtype=dtype)
                output = guarded[16:-16].view(query.shape)
                actual = _backend._launch_piper_attention_into(context, prepared_query, output)
                assert actual is output
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)
                assert torch.all(guarded[:16] == 7.0)
                assert torch.all(guarded[-16:] == 7.0)
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(_record_launch)

        assert launched
        assert all("key" not in name and "value" not in name for name in launched), (
            f"unexpected KV preparation launches: {launched}"
        )


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_ragged_single_launch_replays_with_updated_queries(head_dim, is_causal) -> None:
    torch.manual_seed(420)
    query = torch.randn(2, 4, 193, head_dim, device="cuda", dtype=torch.float16)
    key = torch.randn(2, 2, 193, head_dim, device="cuda", dtype=query.dtype)
    value = torch.randn_like(key)
    prepared = _prepare_piper_attention(
        query,
        key,
        value,
        head_dim**-0.5,
        is_causal,
        execution_plan=default_execution_plan(query, is_causal),
    )
    _launch_piper_attention(prepared)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch_piper_attention(prepared)

    prepared.query.data.zero_()
    expected = _launch_piper_attention(prepared).clone()
    prepared.output.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(prepared.output, expected, atol=0, rtol=0)


def test_explicit_execution_plan_runs_native_loop_controls() -> None:
    torch.manual_seed(61)
    query = torch.randn(1, 2, 193, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    production_plan = _triton_plan(query, True)
    alternate_plan = replace(
        production_plan,
        block_m=64,
        num_stages=2,
        use_tensor_descriptors=False,
        optimize_causal_traversal=True,
        loop_num_stages=2,
        loop_licm=True,
    )

    with torch.no_grad():
        actual = _run_piper_attention(
            query,
            key,
            value,
            128**-0.5,
            True,
            execution_plan=alternate_plan,
        )
        expected = reference_piper_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            128**-0.5,
            True,
            qk_quantization=_qk_quantization(),
        ).transpose(1, 2)
    error = (actual.float() - expected.float()).abs()

    assert torch.isfinite(actual).all()
    assert error.mean().item() < 0.003
    assert error.max().item() < 0.12


@pytest.mark.skipif(not exact_sm120_available(), reason="D64 descriptor policy requires SM120")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("contents", ["random", "zeros", "constant"])
def test_d64_public_descriptor_path_matches_pointer_preparation_and_graph_replay(
    dtype, causal, contents
) -> None:
    torch.manual_seed(763)
    key_rows = 4097
    query_bshd = torch.randn(2, key_rows if causal else 385, 4, 64, device="cuda", dtype=dtype)
    key_bshd = torch.randn(2, key_rows, 2, 64, device="cuda", dtype=dtype)
    value_bshd = torch.randn_like(key_bshd)
    query = query_bshd.transpose(1, 2)
    key = key_bshd.transpose(1, 2)
    value = value_bshd.transpose(1, 2)
    if contents != "random":
        for operand in (query, key, value):
            operand.fill_(0.0 if contents == "zeros" else 0.5)

    plan = default_execution_plan(query, causal, key_length=key_rows)
    pointer_plan = replace(plan, use_tensor_descriptors=False, num_stages=3)
    launched_functions: list[int] = []

    def record_attention_kernel(metadata: object) -> None:
        info = metadata.get()
        if info["name"] == "_piper_attention_kernel":
            launched_functions.append(info["function"])

    with torch.no_grad():
        triton.knobs.runtime.launch_enter_hook.add(record_attention_kernel)
        try:
            expected = _run_piper_attention(
                query, key, value, 64**-0.5, causal, execution_plan=pointer_plan
            )
            assert len(launched_functions) == 1
            actual = piper_attention(query_bshd, key_bshd, value_bshd, is_causal=causal)
            assert len(launched_functions) == 2
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(record_attention_kernel)
        kernel_cache = _backend._piper_attention_kernel.device_caches[torch.cuda.current_device()][
            0
        ]
        ptx_by_function = {
            compiled.function: compiled.asm["ptx"] for compiled in kernel_cache.values()
        }
        assert "cp.async.bulk.tensor" not in ptx_by_function[launched_functions[0]]
        assert "cp.async.bulk.tensor" in ptx_by_function[launched_functions[1]]
        torch.testing.assert_close(actual, expected.transpose(1, 2), atol=0, rtol=0)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = piper_attention(query_bshd, key_bshd, value_bshd, is_causal=causal)
        graph.replay()
        torch.testing.assert_close(captured, expected.transpose(1, 2), atol=0, rtol=0)

        # Replay must prepare the updated operands, including zero-scale guards.
        query.zero_()
        value.zero_()
        graph.replay()
        assert torch.count_nonzero(captured) == 0


def test_triton_runs_under_torch_compile() -> None:
    torch.manual_seed(60)
    query_storage = torch.randn(128, 2, 3, 64, device="cuda", dtype=torch.float16)
    key_storage = torch.randn_like(query_storage)
    value_storage = torch.randn_like(query_storage)
    query = query_storage.permute(1, 0, 2, 3)
    key = key_storage.permute(1, 0, 2, 3)
    value = value_storage.permute(1, 0, 2, 3)

    def consumer(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        return -piper_attention(query, key, value)

    with torch.no_grad():
        expected = consumer(query, key, value)
        actual = torch.compile(consumer, fullgraph=True)(query, key, value)

    assert torch.equal(actual, expected)


def _quantize_kv_shard(
    key_shard: torch.Tensor,
    value_shard: torch.Tensor,
    *,
    grouped: bool,
    storage_length: int,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    key_tensors = _quantization.prepare_chunk_centered_key(
        key_shard,
        grouped=grouped,
        storage_key_length=storage_length,
        scale_storage_length=storage_length,
    )
    value_tensors = _quantization.prepare_chunk_centered_value(
        value_shard,
        storage_key_length=storage_length,
        scale_storage_length=storage_length,
        store_log_scale=True,
    )
    return key_tensors, value_tensors


@pytest.mark.parametrize("is_causal", [False, True])
def test_chunk_centered_kv_token_sharding_invariance(is_causal: bool) -> None:
    generator = torch.Generator(device="cuda").manual_seed(709 + int(is_causal))
    batch, heads, kv_heads, head_dim = 2, 6, 2, 128
    shard_split = 1024
    shard1_length = 1057
    total_length = shard_split + shard1_length
    storage_total = ((total_length + 63) // 64) * 64
    shard1_storage = ((shard1_length + 63) // 64) * 64

    query = torch.randn(
        (batch, heads, total_length, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    key = torch.randn(
        (batch, kv_heads, total_length, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    value = torch.randn(
        (batch, kv_heads, total_length, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )

    granularity = _quantized_dispatch.select_qk_quantization(
        AcceleratorTarget.from_device(query.device)
    )
    grouped = granularity == "per_warp"

    full_key, full_value = _quantize_kv_shard(
        key, value, grouped=grouped, storage_length=storage_total
    )
    shard0_key, shard0_value = _quantize_kv_shard(
        key[:, :, :shard_split],
        value[:, :, :shard_split],
        grouped=grouped,
        storage_length=shard_split,
    )
    shard1_key, shard1_value = _quantize_kv_shard(
        key[:, :, shard_split:],
        value[:, :, shard_split:],
        grouped=grouped,
        storage_length=shard1_storage,
    )

    cat_key_int8 = torch.cat((shard0_key[0], shard1_key[0]), dim=2)
    cat_key_scale = torch.cat((shard0_key[1], shard1_key[1]), dim=2)
    cat_key_center = torch.cat((shard0_key[2], shard1_key[2]), dim=2)
    cat_value_int8 = torch.cat((shard0_value[0], shard1_value[0]), dim=3)
    cat_value_mul = torch.cat((shard0_value[1], shard1_value[1]), dim=2)
    cat_value_log = torch.cat((shard0_value[2], shard1_value[2]), dim=2).float()
    cat_value_mean = torch.cat((shard0_value[3], shard1_value[3]), dim=2)

    assert torch.equal(cat_key_int8[:, :, :total_length], full_key[0][:, :, :total_length])
    assert torch.equal(cat_key_scale, full_key[1])
    assert torch.equal(cat_key_center, full_key[2])
    assert torch.equal(
        cat_value_int8[:, :, :, :total_length], full_value[0][:, :, :, :total_length]
    )
    assert torch.equal(cat_value_mul[:, :, :total_length], full_value[1][:, :, :total_length])
    assert torch.equal(
        cat_value_log[:, :, :total_length], full_value[2][:, :, :total_length].float()
    )
    assert torch.equal(cat_value_mean, full_value[3])

    # Mutating the opposite shard must leave every chunk tensor (including tail) unchanged.
    mutated_key_prefix, mutated_value_prefix = key.clone(), value.clone()
    mutated_key_prefix[:, :, :shard_split].mul_(-7.0).add_(13.0)
    mutated_value_prefix[:, :, :shard_split].mul_(-5.0).sub_(9.0)
    isolated_shard1_key, isolated_shard1_value = _quantize_kv_shard(
        mutated_key_prefix[:, :, shard_split:],
        mutated_value_prefix[:, :, shard_split:],
        grouped=grouped,
        storage_length=shard1_storage,
    )
    for actual_tensor, expected_tensor in zip(
        (*isolated_shard1_key, *isolated_shard1_value),
        (*shard1_key, *shard1_value),
        strict=True,
    ):
        assert torch.equal(actual_tensor, expected_tensor)

    mutated_key_suffix, mutated_value_suffix = key.clone(), value.clone()
    mutated_key_suffix[:, :, shard_split:].mul_(9.0).sub_(11.0)
    mutated_value_suffix[:, :, shard_split:].mul_(6.0).add_(4.0)
    isolated_shard0_key, isolated_shard0_value = _quantize_kv_shard(
        mutated_key_suffix[:, :, :shard_split],
        mutated_value_suffix[:, :, :shard_split],
        grouped=grouped,
        storage_length=shard_split,
    )
    for actual_tensor, expected_tensor in zip(
        (*isolated_shard0_key, *isolated_shard0_value),
        (*shard0_key, *shard0_value),
        strict=True,
    ):
        assert torch.equal(actual_tensor, expected_tensor)

    query_int8, query_scale = qk_quantization.prepare_query(
        query,
        head_dim**-0.5,
        grouped=grouped,
        storage_query_length=storage_total,
    )
    context = _quantized_dispatch.prepare_quantized_context(
        cat_key_int8,
        cat_key_scale,
        cat_key_center,
        cat_value_int8,
        cat_value_mul,
        cat_value_log,
        cat_value_mean,
        query_length=total_length,
        key_length=total_length,
        is_causal=is_causal,
    )
    sharded_output = query.new_empty((batch, total_length, heads, head_dim), dtype=torch.bfloat16)
    _quantized_dispatch.launch_quantized_attention_into(
        context,
        query_int8,
        query_scale,
        sharded_output.transpose(1, 2),
    )
    assert torch.equal(
        sharded_output,
        piper_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            is_causal=is_causal,
        ),
    )


@pytest.mark.parametrize("architecture", ["sm120", "sm89"])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_intra_chunk_weights_survive_large_k_bias(
    architecture: str,
    head_dim: int,
    is_causal: bool,
) -> None:
    query = torch.zeros((1, 1, 128, head_dim), device="cuda", dtype=torch.bfloat16)
    query[:, :, :, :2] = 1.0
    key = torch.zeros_like(query)
    key[:, :, :, 0] = 1.0e9
    key[:, :, :64, 1] = 8.0
    key[:, :, 64:, 1] = -8.0
    value = torch.zeros_like(query)
    value[:, :, :64, 0] = 1.0
    plan = default_execution_plan(
        query,
        is_causal,
        target=AcceleratorTarget("cuda", architecture),
    )

    with torch.no_grad():
        actual = _run_piper_attention(
            query,
            key,
            value,
            1.0,
            is_causal,
            execution_plan=plan,
        )

    assert torch.isfinite(actual).all()
    assert actual[0, 0, -1, 0].item() > 0.9


@pytest.mark.parametrize("architecture", ["sm120", "sm89"])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_multi_chunk_shifted_key_means_match_reference(
    architecture: str,
    head_dim: int,
    is_causal: bool,
) -> None:
    torch.manual_seed(713 + head_dim + int(is_causal))
    query = torch.randn((1, 2, 1089, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    key[:, :, :1024, 0] -= 1.0
    key[:, :, 1024:, 0] += 3.0
    value = torch.randn_like(query)
    value[:, :, 1024:] += 2.0
    target = AcceleratorTarget("cuda", architecture)
    plan = default_execution_plan(query, is_causal, target=target)
    granularity = _quantized_dispatch.select_qk_quantization(target)

    with torch.no_grad():
        actual = _run_piper_attention(
            query,
            key,
            value,
            0.125,
            is_causal,
            execution_plan=plan,
        )
        expected = reference_piper_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            0.125,
            is_causal,
            qk_quantization=granularity,
        ).transpose(1, 2)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("architecture", ["sm120", "sm89"])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("outer_bias", [0.0, 1.0e9])
def test_three_chunk_negligible_middle_bias_preserves_weights(
    architecture: str,
    head_dim: int,
    outer_bias: float,
) -> None:
    query = torch.zeros((1, 1, 129, head_dim), device="cuda", dtype=torch.bfloat16)
    query[:, :, :, 0] = 1.0
    key = torch.zeros((1, 1, 3072, head_dim), device="cuda", dtype=torch.bfloat16)
    key[:, :, :1024, 0] = outer_bias
    key[:, :, 1024:2048, 0] = -(2.0**30)
    key[:, :, 2048:, 0] = outer_bias
    value = torch.zeros((1, 1, 3072, head_dim), device="cuda", dtype=torch.bfloat16)
    value[:, :, 2048:, :] = 1.0
    plan = default_execution_plan(
        query,
        False,
        target=AcceleratorTarget("cuda", architecture),
    )

    with torch.no_grad():
        actual = _run_piper_attention(
            query,
            key,
            value,
            1.0,
            False,
            execution_plan=plan,
        )

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual,
        torch.full_like(actual, 0.5),
        atol=0.01,
        rtol=0.01,
    )


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    ("seq_len", "is_causal", "window_left", "window_right"),
    [
        (193, True, 63, None),
        (1089, True, 127, None),
        (193, False, 16, 8),
        (129, False, 0, 0),
    ],
)
def test_sm89_gluon_dense_sliding_window_and_lse_matches_reference(
    head_dim: int,
    seq_len: int,
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
) -> None:
    torch.manual_seed(1400 + head_dim + seq_len + (window_left or 0))
    query = torch.randn((1, 4, seq_len, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.randn((1, 2, seq_len, head_dim), device="cuda", dtype=torch.bfloat16)
    value = torch.randn((1, 2, seq_len, head_dim), device="cuda", dtype=torch.bfloat16)
    target = AcceleratorTarget("cuda", "sm89")
    plan = default_execution_plan(
        query,
        is_causal,
        target=target,
        window_mode="causal" if (window_left is None and is_causal) else "windowed",
    )
    assert plan.attention_kernel == "gluon_async_copy"
    granularity = _quantized_dispatch.select_qk_quantization(target)

    with torch.no_grad():
        actual, actual_lse = _run_piper_attention(
            query,
            key,
            value,
            head_dim**-0.5,
            is_causal,
            window_left=window_left,
            window_right=window_right,
            return_lse=True,
            execution_plan=plan,
        )
        expected, expected_lse = reference_piper_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            head_dim**-0.5,
            is_causal,
            window_left=window_left,
            window_right=window_right,
            return_lse=True,
            qk_quantization=granularity,
        )
        expected = expected.transpose(1, 2)
        expected_lse = expected_lse.transpose(1, 2)

    assert torch.isfinite(actual).all()
    assert torch.isfinite(actual_lse).all()
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)
    torch.testing.assert_close(actual_lse, expected_lse, atol=0.05, rtol=0.03)


@pytest.mark.gpu
@pytest.mark.skipif(not _piper_gpu_available(), reason="requires NVIDIA mixed-sign MMA")
def test_nvidia_safe_softmax_clamps_tiny_value_scale_without_overflow() -> None:
    """Guard dense safe_softmax against exp2 overflow when V scales are tiny."""
    device = torch.device("cuda")
    q = torch.ones((1, 1, 64, 64), device=device, dtype=torch.int8)
    q_scale = torch.ones((1, 1, 2), device=device, dtype=torch.float32)
    k = torch.ones((1, 1, 64, 64), device=device, dtype=torch.int8)
    k_scale = torch.ones((1, 1, 1), device=device, dtype=torch.float32)
    k_center = torch.zeros((1, 1, 1, 64), device=device, dtype=torch.float32)
    v = torch.zeros((1, 1, 64, 64), device=device, dtype=torch.int8)
    mult = torch.full((1, 1, 64), 2.0**-120, device=device, dtype=torch.float32)
    log_s = torch.full((1, 1, 64), -128.0, device=device, dtype=torch.float32)
    v_mean = torch.zeros((1, 1, 1, 64), device=device, dtype=torch.float32)

    plan = _on_triton(
        default_execution_plan(
            torch.empty((1, 1, 64, 64), device=device, dtype=torch.bfloat16),
            False,
            key_length=64,
        )
    )
    if not plan.grouped_qk:
        q_scale = torch.ones((1, 1, 64), device=device, dtype=torch.float32)
        k_scale = torch.ones((1, 1, 64), device=device, dtype=torch.float32)
    ctx = _backend._PreparedPiperContext(
        key=k,
        value=v,
        key_scale=k_scale,
        key_center=k_center,
        value_scale_multiplier=mult,
        value_log_scale=log_s,
        value_mean=v_mean,
        key_length=64,
        is_causal=False,
        execution_plan=plan,
        padded_kv=True,
    )
    pq = _backend._PreparedPiperQuery(
        data=q, scale=q_scale, shape=(1, 1, 64, 64), dtype=torch.bfloat16
    )
    out = torch.empty((1, 1, 64, 64), device=device, dtype=torch.bfloat16)
    lse = torch.empty((1, 1, 64), device=device, dtype=torch.float32)
    with torch.no_grad():
        _backend._launch_piper_attention_into(ctx, pq, out, lse=lse)

    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    assert (out == 0.0).all()


@pytest.mark.gpu
@pytest.mark.skipif(not exact_sm120_available(), reason="requires exact SM120 policy")
@pytest.mark.parametrize(
    ("query_rows", "key_rows", "head_dim", "is_causal"),
    [
        (128, 129, 128, False),
        (4096, 4096, 64, True),
        (4097, 4097, 64, True),
    ],
)
def test_sm120_bhsd_and_bshd_outputs_share_vectorized_kernel(
    query_rows: int,
    key_rows: int,
    head_dim: int,
    is_causal: bool,
) -> None:
    torch.manual_seed(1500 + query_rows + head_dim)
    heads = 2
    query = torch.randn((1, heads, query_rows, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.randn((1, heads, key_rows, head_dim), device="cuda", dtype=torch.bfloat16)
    value = torch.randn((1, heads, key_rows, head_dim), device="cuda", dtype=torch.bfloat16)
    plan = default_execution_plan(query, is_causal, key_length=key_rows)
    out_bhsd = torch.empty((1, heads, query_rows, head_dim), device="cuda", dtype=torch.bfloat16)
    out_bshd = torch.empty((1, query_rows, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    launched_functions: list[int] = []

    def record_attention_kernel(metadata: object) -> None:
        info = metadata.get()
        if info["name"] == "_piper_attention_kernel":
            launched_functions.append(info["function"])

    with torch.no_grad():
        ctx = _backend._prepare_piper_context(key, value, is_causal=is_causal, execution_plan=plan)
        pq = _backend._prepare_piper_query(query, head_dim**-0.5, execution_plan=plan)
        triton.knobs.runtime.launch_enter_hook.add(record_attention_kernel)
        try:
            _backend._launch_piper_attention_into(ctx, pq, out_bhsd)
            _backend._launch_piper_attention_into(ctx, pq, out_bshd.transpose(1, 2))
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(record_attention_kernel)
        kernel_cache = _backend._piper_attention_kernel.device_caches[torch.cuda.current_device()][
            0
        ]
        ptx_by_function = {
            compiled.function: compiled.asm["ptx"] for compiled in kernel_cache.values()
        }

    assert len(launched_functions) == 2
    assert launched_functions[0] == launched_functions[1]
    ptx = ptx_by_function[launched_functions[0]]
    assert "st.global.v4.b32" in ptx
    assert "st.global.b16" not in ptx
    torch.testing.assert_close(out_bshd, out_bhsd.transpose(1, 2), atol=0, rtol=0)
