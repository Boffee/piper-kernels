"""NVIDIA-specific Unified-K64 dense Piper Attention kernel, PTX, and schedule tests.

Shared dense behavioral/torture GPU parity tests live in ``test_parity.py``.
"""

from __future__ import annotations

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

_DENSE_NVIDIA_KERNEL_NAMES = ("piper_attention_nvidia_kernel",)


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


@pytest.mark.parametrize(
    ("architecture", "dtype", "sequence", "head_dim", "is_causal"),
    [
        ("sm120", torch.bfloat16, 193, 64, False),
        ("sm120", torch.float16, 8192, 64, True),
        ("sm120", torch.bfloat16, 32768, 64, False),
        ("sm120", torch.bfloat16, 193, 128, True),
        ("sm120", torch.float16, 8192, 128, False),
        ("sm120", torch.bfloat16, 32768, 128, True),
        ("sm120", torch.bfloat16, 193, 256, False),
        ("sm120", torch.float16, 8192, 256, True),
        ("sm89", torch.bfloat16, 193, 64, True),
        ("sm89", torch.float16, 8192, 128, True),
        ("sm89", torch.bfloat16, 32768, 128, False),
        ("sm89", torch.bfloat16, 193, 256, True),
    ],
)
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


@pytest.mark.parametrize(
    ("query_length", "head_dim", "is_causal"),
    [
        (1, 64, False),
        (63, 64, True),
        (128, 64, False),
        (193, 64, True),
        (1, 128, True),
        (64, 128, False),
        (65, 128, True),
        (127, 128, False),
        (129, 128, True),
        (63, 256, False),
        (129, 256, True),
        (193, 256, False),
    ],
)
def test_one_launch_covers_all_query_rows(
    query_length: int,
    head_dim: int,
    is_causal: bool,
) -> None:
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


@pytest.mark.parametrize(
    ("architecture", "head_dim", "seq_len", "is_causal", "window_left", "window_right"),
    [
        ("sm120", 64, 193, True, 63, None),
        ("sm120", 64, 193, False, 16, 8),
        ("sm120", 128, 1089, True, 127, None),
        ("sm120", 128, 129, False, 0, 0),
        ("sm120", 256, 193, True, 63, None),
        ("sm120", 256, 193, False, 16, 8),
        ("sm89", 64, 129, False, 0, 0),
        ("sm89", 128, 193, True, 63, None),
        ("sm89", 256, 1089, True, 127, None),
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


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_causal", [False, True])
def test_sm89_schedule_matches_large_constant_and_shifted_bias_extremes(
    head_dim: int,
    is_causal: bool,
) -> None:
    """Exercise the non-paired SM89 schedule on large constant-V and shifted-key extremes."""
    sm89 = _backend_for_arch("sm89")
    query = torch.zeros((1, 1089, 2, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.zeros_like(query)
    value = torch.full_like(query, 2.0**100)
    with torch.no_grad():
        actual_const = _piper_dispatch.run_dense_k64_attention(
            query,
            key,
            value,
            scale=head_dim**-0.5,
            is_causal=is_causal,
            backend=sm89,
        )
        assert isinstance(actual_const, torch.Tensor)
    assert torch.isfinite(actual_const).all()
    torch.testing.assert_close(
        actual_const,
        value,
        atol=0.0,
        rtol=2.0**-7 if is_causal else 0.0,
    )

    torch.manual_seed(713 + head_dim + int(is_causal))
    query = torch.randn((1, 1089, 2, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    key[:, :1024, :, 0] -= 1.0
    key[:, 1024:, :, 0] += 3.0
    value = torch.randn_like(query)
    value[:, 1024:] += 2.0
    with torch.no_grad():
        actual_shift = _piper_dispatch.run_dense_k64_attention(
            query,
            key,
            value,
            scale=0.125,
            is_causal=is_causal,
            backend=sm89,
        )
        assert isinstance(actual_shift, torch.Tensor)
        expected_shift = reference_piper_attention(query, key, value, 0.125, is_causal)
    assert torch.isfinite(actual_shift).all()
    torch.testing.assert_close(actual_shift, expected_shift, atol=0.03, rtol=0.03)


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
    kernel_fn = _nv_kernels.piper_attention_nvidia_kernel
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
