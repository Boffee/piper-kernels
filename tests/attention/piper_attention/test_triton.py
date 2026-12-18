"""GPU tests for NVIDIA Unified-K64 dense Piper Attention and direct-MMA Gluon kernels."""

import math

import pytest
import torch
import triton
from _accelerators import exact_sm120_available
from _triton_inspection import (
    capture_triton_launch_metadata,
    capture_triton_launches,
)
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import piper_attention
from piper_kernels.attention._kernels.piper.kernels import conservative_value_log_scale_bound
from piper_kernels.attention._piper import dispatch as _piper_dispatch
from piper_kernels.attention._piper._nvidia import backend as _nv_backend
from piper_kernels.attention._piper._nvidia import kernels as _nv_kernels
from piper_kernels.attention._piper._nvidia import tuning as _nv_tuning
from piper_kernels.attention._piper.contracts import (
    DenseLaunchInputs,
    PreparedContextOperands,
    PreparedQueryOperands,
)
from piper_kernels.attention._piper.reference import reference_piper_attention

_DENSE_NVIDIA_KERNEL_NAMES = ("sparse_piper_attention_nvidia_kernel",)


def _backend_for_arch(architecture: str):
    return _nv_backend.make_backend(_nv_tuning.ARCH_TUNINGS[architecture])


def _piper_gpu_available() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] in (8, 12)
    )


def _sqnr_db(actual: torch.Tensor, reference: torch.Tensor) -> float:
    reference_float = reference.float()
    error_float = actual.float() - reference_float
    signal_energy = torch.sum(reference_float.square())
    error_energy = torch.sum(error_float.square())
    return float(10 * torch.log10(signal_energy / error_energy))


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not _piper_gpu_available(),
        reason="requires NVIDIA SM8x or consumer Blackwell SM12x direct-MMAv2",
    ),
]


@gluon.jit
def _value_log_scale_bound_kernel(input_ptr, output_ptr, elements: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([2], [32], [4], [0])
    offsets = gl.program_id(0) * 256 + gl.arange(0, 256, layout)
    mask = offsets < elements
    multipliers = gl.load(input_ptr + offsets, mask=mask)
    bounds = conservative_value_log_scale_bound(multipliers)
    gl.store(output_ptr + offsets, bounds, mask=mask)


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
        exact = torch.log2(multipliers) - math.log2(255.0)
        gap = bounds - exact

        assert gap.min().item() >= 0.0
        assert gap.max().item() < 0.087


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_causal", [False, True])
def test_gluon_matches_quantized_reference(
    dtype: torch.dtype,
    head_dim: int,
    is_causal: bool,
) -> None:
    torch.manual_seed(54 + head_dim)
    query = torch.randn(1, 193, 2, head_dim, device="cuda", dtype=dtype)
    key = torch.randn_like(query)
    value = torch.randn_like(query)

    with torch.no_grad():
        actual = piper_attention(query, key, value, is_causal=is_causal)
        expected = reference_piper_attention(query, key, value, head_dim**-0.5, is_causal)
    error = (actual.float() - expected.float()).abs()

    assert actual.shape == query.shape
    assert actual.dtype is dtype
    assert torch.isfinite(actual).all()
    assert error.mean().item() < 0.003
    assert error.max().item() < 0.12


@pytest.mark.parametrize("head_dim", [64, 128, 256])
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
        expected = reference_piper_attention(query, key, value, head_dim**-0.5, False)
    error = (actual.float() - expected.float()).abs()

    assert torch.isfinite(actual).all()
    assert error.mean().item() < 0.003
    assert error.max().item() < 0.12


@pytest.mark.parametrize("key_length", [1, 63, 65, 127, 129, 193])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_noncausal_ragged_key_tail_matches_quantized_reference(
    key_length: int,
    head_dim: int,
) -> None:
    torch.manual_seed(81 + key_length + head_dim)
    query = torch.randn(1, 129, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, key_length, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)

    with torch.no_grad():
        actual = piper_attention(query, key, value)
        expected = reference_piper_attention(query, key, value, head_dim**-0.5, False)
    error = (actual.float() - expected.float()).abs()

    assert torch.isfinite(actual).all()
    assert error.mean().item() < 0.003
    assert error.max().item() < 0.12


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize(
    ("batch", "heads", "kv_heads", "query_length", "key_length"),
    [
        (1, 2, 2, 1, 1),
        (1, 2, 2, 63, 63),
        (1, 2, 2, 64, 64),
        (1, 2, 2, 193, 193),
        (2, 6, 2, 130, 130),
        (2, 4, 1, 320, 320),
        (1, 2, 2, 129, 65),
        (1, 2, 2, 300, 1100),
    ],
)
def test_nvidia_gluon_kernel_matches_reference(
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
    query = torch.randn(batch, query_length, heads, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(batch, key_length, kv_heads, head_dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)

    with torch.no_grad():
        actual = piper_attention(query, key, value, is_causal=is_causal)
        expected = reference_piper_attention(query, key, value, head_dim**-0.5, is_causal)

    assert actual.shape == query.shape
    assert actual.dtype is dtype
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected.float()).abs()
    assert error.mean().item() < 0.003
    assert error.max().item() < 0.12


def test_gluon_ragged_lengths_reuse_one_specialization() -> None:
    with capture_triton_launch_metadata() as records, torch.no_grad():
        for query_length, key_length in ((65, 65), (129, 129), (193, 193), (320, 320)):
            query = torch.randn(1, query_length, 2, 64, device="cuda", dtype=torch.bfloat16)
            key = torch.randn(1, key_length, 2, 64, device="cuda", dtype=torch.bfloat16)
            piper_attention(query, key, key, is_causal=True)
        torch.cuda.synchronize()

    launched = [
        info["function"] for info in records if info.get("name") in _DENSE_NVIDIA_KERNEL_NAMES
    ]
    assert len(launched) == 4
    assert len(set(launched)) == 1


def test_sequence_lengths_reuse_one_specialization() -> None:
    with capture_triton_launch_metadata() as records, torch.no_grad():
        for sequence in (65, 193, 257):
            query = torch.randn(1, sequence, 2, 128, device="cuda", dtype=torch.bfloat16)
            piper_attention(query, query, query)
        torch.cuda.synchronize()

    launched = [
        info["function"] for info in records if info.get("name") in _DENSE_NVIDIA_KERNEL_NAMES
    ]
    assert len(launched) == 3
    assert len(set(launched)) == 1


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_per_token_key_scales_and_5d_tile_packed_value_storage(head_dim: int) -> None:
    torch.manual_seed(103 + head_dim)
    query = torch.randn(1, 2, 64, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 2, 256, head_dim, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        prepared = _nv_backend.BACKEND.prepare(
            query,
            head_dim**-0.5,
            sparse_key_blocks=0,
            combined_key=key,
            combined_value=key,
            emit_summaries=False,
        )

    assert prepared.key_scale.shape == (1, 2, 256)
    assert prepared.key_scale.unique().numel() > 64
    assert prepared.value.shape == (1, 2, 4, head_dim, 64)
    assert prepared.value_scale_multiplier.shape == (1, 2, 256)


def test_gluon_storage_holds_whole_query_and_key_tiles() -> None:
    query = torch.randn(1, 2, 193, 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 2, 65, 64, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        prepared = _nv_backend.BACKEND.prepare(
            query,
            0.125,
            sparse_key_blocks=0,
            combined_key=key,
            combined_value=key,
            emit_summaries=False,
        )

    assert prepared.query.shape[2] == 256
    assert prepared.query_scale.shape[2] == 256
    assert prepared.key.shape == (1, 2, 128, 64)
    assert prepared.key_scale.shape == (1, 2, 128)
    assert prepared.value.shape == (1, 2, 2, 64, 64)
    assert prepared.value_scale_multiplier.shape == (1, 2, 128)


@pytest.mark.parametrize("architecture", ["sm89", "sm120"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("sequence", [193, 8192, 32768])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_causal", [False, True])
def test_measured_schedule_clears_quality_gate(
    architecture: str,
    sequence: int,
    head_dim: int,
    is_causal: bool,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(68)
    query = torch.randn(1, sequence, 1, head_dim, device="cuda", dtype=dtype)
    key = torch.randn_like(query)
    value = torch.randn_like(query)

    with torch.no_grad():
        actual = _piper_dispatch.run_dense_k64_attention(
            query,
            key,
            value,
            scale=head_dim**-0.5,
            is_causal=is_causal,
            backend=_backend_for_arch(architecture),
        )
        assert isinstance(actual, torch.Tensor)
        reference = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            is_causal=is_causal,
        ).transpose(1, 2)

    assert torch.isfinite(actual).all()
    assert _sqnr_db(actual, reference) >= 24.0


@pytest.mark.parametrize("is_causal", [False, True])
def test_centered_value_fusion_restores_constant_value(is_causal: bool) -> None:
    torch.manual_seed(56)
    query = torch.randn(1, 1024, 2, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value_row = torch.randn(1, 1, 2, 128, device="cuda", dtype=torch.bfloat16)
    value = value_row.expand_as(query).contiguous()

    with torch.no_grad():
        actual = piper_attention(query, key, value, is_causal=is_causal)

    # 1-term BF16 value_mean MMA trades <= 1 BF16 ULP on non-power-of-two causal denoms for speed.
    torch.testing.assert_close(actual, value, atol=0.0, rtol=2.0**-7 if is_causal else 0.0)


@pytest.mark.parametrize("architecture", ["sm120", "sm89"])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("constant_value", [2.0**100, -(2.0**100)])
def test_centered_value_fusion_restores_large_constant_value(
    architecture: str,
    head_dim: int,
    is_causal: bool,
    constant_value: float,
) -> None:
    query = torch.zeros((1, 2048, 2, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.zeros_like(query)
    value = torch.full_like(query, constant_value)

    with torch.no_grad():
        actual = _piper_dispatch.run_dense_k64_attention(
            query,
            key,
            value,
            scale=head_dim**-0.5,
            is_causal=is_causal,
            backend=_backend_for_arch(architecture),
        )
        assert isinstance(actual, torch.Tensor)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, value, atol=0.0, rtol=2.0**-7 if is_causal else 0.0)


@pytest.mark.parametrize("boundary", [64, 1024])
def test_causal_attention_is_independent_of_future_value_rows(boundary: int) -> None:
    torch.manual_seed(62)
    query = torch.randn(1, boundary + 33, 1, 64, device="cuda", dtype=torch.float16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    changed_value = value.clone()
    changed_value[:, boundary:] = torch.randn_like(changed_value[:, boundary:]) * 32

    with torch.no_grad():
        original = piper_attention(query, key, value, is_causal=True)
        changed = piper_attention(query, key, changed_value, is_causal=True)

    torch.testing.assert_close(
        original[:, :boundary],
        changed[:, :boundary],
        atol=0.0,
        rtol=0.0,
    )


def test_large_value_scale_multiplier_remains_finite() -> None:
    query = torch.ones((1, 64, 1, 64), device="cuda", dtype=torch.float16)
    key = torch.ones_like(query)
    key[:, 0] = -1
    value = torch.ones_like(query)
    value[:, 0] = 40000

    with torch.no_grad():
        prepared = _nv_backend.BACKEND.prepare(
            query.transpose(1, 2),
            64**-0.5,
            sparse_key_blocks=0,
            combined_key=key.transpose(1, 2),
            combined_value=value.transpose(1, 2),
            emit_summaries=False,
        )
        actual = piper_attention(query, key, value)

    assert prepared.value_scale_multiplier.dtype is torch.float32
    assert torch.isfinite(prepared.value_scale_multiplier).all()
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


@pytest.mark.parametrize("query_length", [1, 63, 64, 65, 127, 128, 129, 193])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_causal", [False, True])
def test_one_launch_covers_all_query_rows(query_length, head_dim, is_causal) -> None:
    torch.manual_seed(419)
    query = torch.randn(2, query_length, 6, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(
        2,
        query_length if is_causal else 131,
        2,
        head_dim,
        device="cuda",
        dtype=query.dtype,
    )
    value = torch.randn_like(key)
    guarded = torch.full((query.numel() + 32,), 7.0, device=query.device, dtype=query.dtype)
    output = guarded[16:-16].view(query.shape)
    output.fill_(float("nan"))
    with capture_triton_launches() as all_launches, torch.no_grad():
        actual = _piper_dispatch.run_dense_k64_attention(
            query,
            key,
            value,
            scale=head_dim**-0.5,
            is_causal=is_causal,
            output=output,
        )
        assert isinstance(actual, torch.Tensor)
        expected = reference_piper_attention(query, key, value, head_dim**-0.5, is_causal)
    launches = [name for name in all_launches if name in _DENSE_NVIDIA_KERNEL_NAMES]
    assert len(launches) == 1
    assert torch.isfinite(actual).all()
    assert torch.all(guarded[:16] == 7.0)
    assert torch.all(guarded[-16:] == 7.0)
    error = (actual.float() - expected.float()).abs()
    assert error.mean().item() < 0.003
    assert error.max().item() < 0.12


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("contents", ["random", "zeros", "constant"])
def test_d64_public_path_matches_backend_and_graph_replay(dtype, causal, contents) -> None:
    torch.manual_seed(763)
    key_rows = 4097
    query_bshd = torch.randn(2, key_rows if causal else 385, 4, 64, device="cuda", dtype=dtype)
    key_bshd = torch.randn(2, key_rows, 2, 64, device="cuda", dtype=dtype)
    value_bshd = torch.randn_like(key_bshd)
    if contents != "random":
        for operand in (query_bshd, key_bshd, value_bshd):
            operand.fill_(0.0 if contents == "zeros" else 0.5)

    with torch.no_grad():
        expected = piper_attention(query_bshd, key_bshd, value_bshd, is_causal=causal)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = piper_attention(query_bshd, key_bshd, value_bshd, is_causal=causal)
        graph.replay()
        torch.testing.assert_close(captured, expected, atol=0, rtol=0)

        # Replay must prepare the updated operands, including zero-scale guards.
        query_bshd.zero_()
        value_bshd.zero_()
        graph.replay()
        assert torch.count_nonzero(captured) == 0


def test_runs_under_torch_compile() -> None:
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


@pytest.mark.parametrize("architecture", ["sm120", "sm89"])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_causal", [False, True])
def test_intra_block_weights_survive_large_k_bias(
    architecture: str,
    head_dim: int,
    is_causal: bool,
) -> None:
    query = torch.zeros((1, 128, 1, head_dim), device="cuda", dtype=torch.bfloat16)
    query[:, :, :, :2] = 1.0
    key = torch.zeros_like(query)
    key[:, :, :, 0] = 1.0e9
    for start in (0, 64):
        key[:, start : start + 32, :, 1] = 128.0
        key[:, start + 32 : start + 64, :, 1] = -128.0
    value = torch.zeros_like(query)
    for start in (0, 64):
        value[:, start : start + 32, :, 0] = 1.0

    with torch.no_grad():
        actual = _piper_dispatch.run_dense_k64_attention(
            query,
            key,
            value,
            scale=0.0625,
            is_causal=is_causal,
            backend=_backend_for_arch(architecture),
        )
        assert isinstance(actual, torch.Tensor)

    assert torch.isfinite(actual).all()
    assert actual[0, -1, 0, 0].item() > 0.9


@pytest.mark.parametrize("architecture", ["sm120", "sm89"])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_causal", [False, True])
def test_multi_block_shifted_key_means_match_reference(
    architecture: str,
    head_dim: int,
    is_causal: bool,
) -> None:
    torch.manual_seed(713 + head_dim + int(is_causal))
    query = torch.randn((1, 1089, 2, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    key[:, :1024, :, 0] -= 1.0
    key[:, 1024:, :, 0] += 3.0
    value = torch.randn_like(query)
    value[:, 1024:] += 2.0

    with torch.no_grad():
        actual = _piper_dispatch.run_dense_k64_attention(
            query,
            key,
            value,
            scale=0.125,
            is_causal=is_causal,
            backend=_backend_for_arch(architecture),
        )
        assert isinstance(actual, torch.Tensor)
        expected = reference_piper_attention(query, key, value, 0.125, is_causal)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)


@pytest.mark.parametrize("architecture", ["sm120", "sm89"])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("outer_bias", [0.0, 1.0e9])
def test_three_chunk_negligible_middle_bias_preserves_weights(
    architecture: str,
    head_dim: int,
    outer_bias: float,
) -> None:
    query = torch.zeros((1, 129, 1, head_dim), device="cuda", dtype=torch.bfloat16)
    query[:, :, :, 0] = 1.0
    key = torch.zeros((1, 3072, 1, head_dim), device="cuda", dtype=torch.bfloat16)
    key[:, :1024, :, 0] = outer_bias
    key[:, 1024:2048, :, 0] = -(2.0**30)
    key[:, 2048:, :, 0] = outer_bias
    value = torch.zeros((1, 3072, 1, head_dim), device="cuda", dtype=torch.bfloat16)
    value[:, 2048:, :, :] = 1.0

    with torch.no_grad():
        actual = _piper_dispatch.run_dense_k64_attention(
            query,
            key,
            value,
            scale=1.0,
            is_causal=False,
            backend=_backend_for_arch(architecture),
        )
        assert isinstance(actual, torch.Tensor)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual,
        torch.full_like(actual, 0.5),
        atol=0.01,
        rtol=0.01,
    )


@pytest.mark.parametrize("architecture", ["sm89", "sm120"])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize(
    ("seq_len", "is_causal", "window_left", "window_right"),
    [
        (193, True, 63, None),
        (1089, True, 127, None),
        (193, False, 16, 8),
        (129, False, 0, 0),
    ],
)
def test_gluon_dense_sliding_window_and_lse_matches_reference(
    architecture: str,
    head_dim: int,
    seq_len: int,
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
) -> None:
    torch.manual_seed(1400 + head_dim + seq_len + (window_left or 0))
    query = torch.randn((1, seq_len, 4, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.randn((1, seq_len, 2, head_dim), device="cuda", dtype=torch.bfloat16)
    value = torch.randn((1, seq_len, 2, head_dim), device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        actual, actual_lse = _piper_dispatch.run_dense_k64_attention(
            query,
            key,
            value,
            scale=head_dim**-0.5,
            is_causal=is_causal,
            window_left=window_left,
            window_right=window_right,
            return_lse=True,
            backend=_backend_for_arch(architecture),
        )
        expected, expected_lse = reference_piper_attention(
            query,
            key,
            value,
            head_dim**-0.5,
            is_causal,
            window_left=window_left,
            window_right=window_right,
            return_lse=True,
        )

    assert torch.isfinite(actual).all()
    assert torch.isfinite(actual_lse).all()
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)
    torch.testing.assert_close(actual_lse, expected_lse, atol=0.05, rtol=0.03)


def test_nvidia_safe_softmax_clamps_tiny_value_scale_without_overflow() -> None:
    """Guard dense safe_softmax against exp2 overflow when V scales are tiny."""
    device = torch.device("cuda")
    q = torch.ones((1, 1, 64, 64), device=device, dtype=torch.int8)
    q_scale = torch.ones((1, 1, 64), device=device, dtype=torch.float32)
    k = torch.ones((1, 1, 64, 64), device=device, dtype=torch.int8)
    k_scale = torch.ones((1, 1, 64), device=device, dtype=torch.float32)
    k_center = torch.zeros((1, 1, 1, 2, 64), device=device, dtype=torch.int8)
    k_center_scale = torch.zeros((1, 1, 1, 2), device=device, dtype=torch.float32)
    v = torch.zeros((1, 1, 1, 64, 64), device=device, dtype=torch.int8)
    mult = torch.full((1, 1, 64), 2.0**-120, device=device, dtype=torch.float32)
    v_mean = torch.zeros((1, 1, 1, 64), device=device, dtype=torch.bfloat16)

    ctx = PreparedContextOperands(
        key=k,
        key_scale=k_scale,
        key_center=k_center,
        key_center_scale=k_center_scale,
        value=v,
        value_scale_multiplier=mult,
        value_mean=v_mean,
        head_keep_blocks=torch.zeros((1,), device=device, dtype=torch.int32),
        route_head_offsets=torch.zeros((1,), device=device, dtype=torch.int32),
        sparse_key_blocks=0,
        routes_per_query=0,
        logical_sequence_length=64,
        block_lengths=None,
        sparse_query_blocks=0,
    )
    pq = PreparedQueryOperands(
        data=q,
        scale=q_scale,
        routes=None,
        logical_sequence_length=64,
    )
    out = torch.empty((1, 1, 64, 64), device=device, dtype=torch.bfloat16)
    lse = torch.empty((1, 1, 64), device=device, dtype=torch.float32)
    with torch.no_grad():
        _nv_backend.BACKEND.launch_attention(
            ctx,
            pq,
            out,
            dense=DenseLaunchInputs(lse=lse),
            target=AcceleratorTarget.from_device(device),
        )

    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    assert (out == 0.0).all()


@pytest.mark.skipif(not exact_sm120_available(), reason="requires exact SM120 policy")
@pytest.mark.parametrize(
    ("query_rows", "key_rows", "head_dim", "is_causal"),
    [
        (128, 129, 128, False),
        (128, 129, 256, False),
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
    out_bhsd = torch.empty((1, heads, query_rows, head_dim), device="cuda", dtype=torch.bfloat16)
    out_bshd = torch.empty((1, query_rows, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    kernel_fn = _nv_kernels.sparse_piper_attention_nvidia_kernel
    dense_launch = DenseLaunchInputs(
        window_mode="causal" if is_causal else "none",
        window_right=0 if is_causal else None,
    )
    with torch.no_grad():
        prepared = _nv_backend.BACKEND.prepare(
            query,
            head_dim**-0.5,
            sparse_key_blocks=0,
            combined_key=key,
            combined_value=value,
            emit_summaries=False,
        ).as_dense(backend=_nv_backend.BACKEND)
        with capture_triton_launch_metadata() as records:
            _nv_backend.BACKEND.launch_attention(
                prepared.context, prepared.query, out_bhsd, dense=dense_launch
            )
            _nv_backend.BACKEND.launch_attention(
                prepared.context, prepared.query, out_bshd.transpose(1, 2), dense=dense_launch
            )
        kernel_cache = kernel_fn.device_caches[torch.cuda.current_device()][0]
        ptx_by_function = {
            compiled.function: compiled.asm["ptx"] for compiled in kernel_cache.values()
        }

    launched_functions = [
        info["function"] for info in records if info.get("name") in _DENSE_NVIDIA_KERNEL_NAMES
    ]
    assert len(launched_functions) == 2
    assert launched_functions[0] == launched_functions[1]
    ptx = ptx_by_function[launched_functions[0]]
    assert any(
        op in ptx
        for op in (
            "st.global.b32",
            "st.global.v2",
            "st.global.v4",
            "st.global.b64",
            "st.global.b128",
        )
    )
    assert "st.global.b16" not in ptx
    torch.testing.assert_close(out_bshd, out_bhsd.transpose(1, 2), atol=0, rtol=0)
