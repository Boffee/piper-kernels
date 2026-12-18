"""RDNA4-specific dense Piper Attention kernel specialization checks.

Shared dense behavioral/torture GPU parity tests live in ``test_parity.py``.
"""

from __future__ import annotations

import pytest
import torch
from _accelerators import rdna4_available
from _triton_inspection import capture_triton_launch_metadata

from piper_kernels.attention import piper_attention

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
