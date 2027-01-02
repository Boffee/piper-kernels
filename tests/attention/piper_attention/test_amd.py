"""RDNA4-specific dense Piper Attention kernel specialization checks.

Shared dense behavioral/torture GPU parity tests live in ``test_parity.py``.
"""

from __future__ import annotations

import pytest
import torch
from _accelerators import rdna4_available
from _triton_inspection import capture_triton_launch_metadata

from piper_kernels.attention import piper_attention
from piper_kernels.attention._piper import reference
from piper_kernels.attention._piper._amd import backend as _amd_backend
from piper_kernels.attention._piper.contracts import DenseLaunchInputs

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not rdna4_available(),
        reason="requires Linux RDNA4 ROCm",
    ),
]


def test_dynamic_lengths_and_equivalent_gqa_shapes_reuse_kernel_specializations() -> None:
    with capture_triton_launch_metadata() as records, torch.inference_mode():
        for query_length, key_length, heads, kv_heads in (
            (65, 77, 6, 2),
            (193, 205, 6, 2),
            (257, 269, 6, 2),
            (193, 205, 3, 1),
            (1, 1, 3, 1),
        ):
            query = torch.randn(1, query_length, heads, 64, device="cuda", dtype=torch.bfloat16)
            key = torch.randn(1, key_length, kv_heads, 64, device="cuda", dtype=query.dtype)
            piper_attention(query, key, torch.randn_like(key))
        torch.cuda.synchronize()

    tracked = (
        "piper_attention_amd_kernel",
        "piper_prepare_query_amd_kernel",
        "piper_prepare_key_amd_kernel",
        "piper_prepare_value_amd_kernel",
    )
    launches = {
        name: [info["function"] for info in records if info.get("name") == name] for name in tracked
    }

    assert len(launches["piper_attention_amd_kernel"]) == 5
    assert len(set(launches["piper_attention_amd_kernel"])) == 1
    # Even heads (6 / 2) and odd heads (3 / 1) compile once per head-mask parity for D64.
    assert len(launches["piper_prepare_query_amd_kernel"]) == 5
    assert 1 <= len(set(launches["piper_prepare_query_amd_kernel"])) <= 2
    assert len(launches["piper_prepare_key_amd_kernel"]) == 5
    assert 1 <= len(set(launches["piper_prepare_key_amd_kernel"])) <= 2
    assert len(launches["piper_prepare_value_amd_kernel"]) == 5
    assert 1 <= len(set(launches["piper_prepare_value_amd_kernel"])) <= 2


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_causal", [False, True])
def test_amd_vmean_precision_and_lse_parity(
    dtype: torch.dtype, head_dim: int, is_causal: bool
) -> None:
    """Verify BF16 1-term / FP16 2-term value_mean and safe_softmax=False store_lse fast path."""
    torch.manual_seed(701 + head_dim + int(is_causal))
    # 64-aligned key length (192) keeps mask_ragged_tail=False so store_lse hits safe_softmax=False.
    seq_len = 192
    query = torch.randn(1, seq_len, 4, head_dim, device="cuda", dtype=dtype) * 0.5
    key = torch.randn(1, seq_len, 2, head_dim, device="cuda", dtype=dtype) * 0.5
    # Large value mean exercises value_mean folding on both 1-term BF16 and 2-term FP16.
    value = torch.randn(1, seq_len, 2, head_dim, device="cuda", dtype=dtype) * 0.5 + 3.0
    scale = head_dim**-0.5

    with torch.inference_mode():
        actual, lse = piper_attention(
            query, key, value, scale=scale, is_causal=is_causal, return_lse=True
        )
        expected, exp_lse = reference.reference_piper_attention(
            query, key, value, scale, is_causal, return_lse=True
        )
    tol = 2.5e-2 if dtype is torch.bfloat16 else 1.5e-2
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    torch.testing.assert_close(lse, exp_lse, rtol=1e-2, atol=2e-2)

    # Constant value on FP16 verifies 2-term BF16 value_mean preserves FP16 precision (< 1e-3,
    # whereas 1-term BF16 would drift by up to 1 BF16 ULP ~ 3.9e-3 on non-power-of-two lengths).
    if dtype is torch.float16 and not is_causal:
        q0 = torch.zeros(1, 131, 2, head_dim, device="cuda", dtype=dtype)
        k0 = torch.zeros_like(q0)
        v_const = torch.full_like(q0, 3.0)
        with torch.inference_mode():
            got_const = piper_attention(q0, k0, v_const, is_causal=True)
        torch.testing.assert_close(got_const, v_const, rtol=1e-3, atol=0.0)


def test_amd_8b_aligned_output_uses_vectorized_store_path() -> None:
    """Verify 8B-aligned (non-16B) output uses aligned uint64 stores, distinct from 4B fallback."""
    torch.manual_seed(777)
    heads, rows, head_dim = 2, 128, 64
    query = torch.randn((1, heads, rows, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.randn((1, heads, rows, head_dim), device="cuda", dtype=torch.bfloat16)
    value = torch.randn((1, heads, rows, head_dim), device="cuda", dtype=torch.bfloat16)
    out_16b = torch.empty((1, heads, rows, head_dim), device="cuda", dtype=torch.bfloat16)
    pad8_a = torch.empty((1, heads, rows, head_dim + 4), device="cuda", dtype=torch.bfloat16)
    pad8_b = torch.empty((1, heads, rows, head_dim + 12), device="cuda", dtype=torch.bfloat16)
    pad8_ptr = torch.empty((1, heads, rows, head_dim + 4), device="cuda", dtype=torch.bfloat16)
    pad4 = torch.empty((1, heads, rows, head_dim + 2), device="cuda", dtype=torch.bfloat16)
    out_8b_a = pad8_a[..., :head_dim]
    out_8b_b = pad8_b[..., :head_dim]
    out_8b_ptr = pad8_ptr[..., 4:]
    out_4b = pad4[..., :head_dim]
    assert out_8b_a.stride(2) * out_8b_a.element_size() % 8 == 0
    assert out_8b_a.stride(2) * out_8b_a.element_size() % 16 != 0
    assert out_8b_ptr.data_ptr() % 8 == 0
    assert out_8b_ptr.data_ptr() % 16 != 0
    assert out_4b.stride(2) * out_4b.element_size() % 8 != 0
    dense_launch = DenseLaunchInputs()
    with torch.inference_mode():
        prepared = _amd_backend.BACKEND.prepare(
            query,
            head_dim**-0.5,
            sparse_key_blocks=0,
            combined_key=key,
            combined_value=value,
            emit_summaries=False,
        ).as_dense(backend=_amd_backend.BACKEND)
        with capture_triton_launch_metadata() as records:
            for dst in (out_16b, out_8b_a, out_8b_b, out_4b, out_8b_ptr):
                _amd_backend.BACKEND.launch_attention(
                    prepared.context, prepared.query, dst, dense=dense_launch
                )
        torch.cuda.synchronize()

    funcs = [
        info["function"] for info in records if info.get("name") == "piper_attention_amd_kernel"
    ]
    assert len(funcs) == 5
    # Both 8B-strided non-16B views share one vectorized specialization, distinct from 4B fallback.
    assert funcs[1] == funcs[2]
    assert funcs[1] != funcs[3]
    for dst in (out_8b_a, out_8b_b, out_4b, out_8b_ptr):
        torch.testing.assert_close(dst, out_16b, atol=0, rtol=0)
