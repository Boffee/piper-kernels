"""Shared fixtures, guards, and parity assertions for Trellis KV attention tests."""

from __future__ import annotations

import pytest
import torch
from _accelerators import rdna4_available, sm8x_available, sm12x_available

SPARSE_BLOCK_TOKENS = 4
OPCHECK_UTILS = (
    "test_schema",
    "test_autograd_registration",
    "test_faketensor",
    "test_aot_dispatch_dynamic",
)

TRELLIS_KV_GPU_AVAILABLE = rdna4_available() or sm8x_available() or sm12x_available()
REQUIRE_TRELLIS_KV_GPU = pytest.mark.skipif(
    not TRELLIS_KV_GPU_AVAILABLE,
    reason="TrellisKVPagePool compute kernels require a supported CUDA or ROCm GPU",
)


def cosine_sim(approx: torch.Tensor, ref: torch.Tensor) -> float:
    a = approx.to(torch.float32).reshape(-1)
    r = ref.to(torch.float32).reshape(-1)
    return float(torch.nn.functional.cosine_similarity(a, r, dim=0).item())


def make_structured_kv(
    num_pages: int,
    kv_heads: int,
    page_tokens: int,
    head_dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    k = torch.randn(
        (num_pages, page_tokens, kv_heads, head_dim),
        generator=gen,
        device=device,
        dtype=torch.float32,
    )
    v = torch.randn(
        (num_pages, page_tokens, kv_heads, head_dim),
        generator=gen,
        device=device,
        dtype=torch.float32,
    )
    # Realistic LLM channel outliers + smooth DC bias (no chunk centering needed thanks to RHT)
    k[..., :4] += 2.5
    v[..., :2] -= 1.25
    return k.to(dtype), v.to(dtype)


def make_peaky_query(
    raw_k: torch.Tensor,
    batch: int,
    q_heads: int,
    seq_q: int,
    *,
    seed: int = 0,
) -> torch.Tensor:
    dev = raw_k.device
    kv_heads = raw_k.shape[2]
    head_dim = raw_k.shape[-1]
    gqa = q_heads // kv_heads
    gen = torch.Generator(device=dev).manual_seed(seed)
    q = torch.randn(
        (batch, seq_q, q_heads, head_dim),
        generator=gen,
        device=dev,
        dtype=torch.float32,
    )
    k_flat = raw_k.permute(2, 0, 1, 3).reshape(kv_heads, -1, head_dim).to(torch.float32)
    n_tok = k_flat.shape[1]
    for h_kv in range(kv_heads):
        picks = torch.randint(0, n_tok, (batch, seq_q, gqa), generator=gen, device=dev)
        q[:, :, h_kv * gqa : (h_kv + 1) * gqa] += 0.9 * k_flat[h_kv, picks]
    return q.to(raw_k.dtype)


def assert_sparse_parity(
    out: torch.Tensor, lse: torch.Tensor, ref: torch.Tensor, rlse: torch.Tensor
) -> None:
    valid = torch.isfinite(rlse)
    assert valid.any()
    assert torch.equal(torch.isfinite(lse), valid)
    assert cosine_sim(out[valid], ref[valid]) >= 0.999
    assert (lse[valid] - rlse[valid]).abs().max().item() <= 0.08
