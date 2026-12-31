"""Direct format-polymorphic projected attention for stateless DiT and encoder blocks.

Unifies dense and sparse attention projections (Q/K/V/O, optional per-head Q/K norm
and split-half RoPE, optional coarse sparse residual, optional gated/indexed in-place
residual updates, bounded query-window chunking, and head slicing) behind one direct
operator without FX graph pattern matching.
"""

from __future__ import annotations

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm.validation import Norm
from piper_kernels.attention._piper import SparsePiperConfig

from .dispatch import dispatch_projected_attention
from .validation import (
    ProjectedAttentionBackend,
    SparseSpec,
    WeightsSpec,
    validate_projected_attention,
)


def projected_attention(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear/ffn terminology
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    o_weight: torch.Tensor,
    *,
    head_dim: int,
    kv_input: torch.Tensor | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    v_bias: torch.Tensor | None = None,
    o_bias: torch.Tensor | None = None,
    q_norm: Norm | None = None,
    k_norm: Norm | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    kv_cos: torch.Tensor | None = None,
    kv_sin: torch.Tensor | None = None,
    scale: float | None = None,
    attention: ProjectedAttentionBackend = "piper",
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    sparse: SparsePiperConfig | None = None,
    sparse_key_blocks: int | None = None,
    sparse_query_blocks: int | None = None,
    block_lengths: torch.Tensor | None = None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    coarse_gate_weight: torch.Tensor | None = None,
    coarse_gate_bias: torch.Tensor | None = None,
    coarse_scale: float | None = None,
    coarse_key_blocks: int | None = None,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    python_indexing: bool = True,
    out: torch.Tensor | None = None,
    workspace_bytes: int | None = None,
    head_slices: int = 1,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run stateless projected attention (Q/K/V/O, QK-Norm, RoPE, attention, residual).

    ``input`` may be a 3-D strided floating-point tensor ``[B, S, H]`` or a
    :class:`~piper_kernels.ops.PreparedActivation` (from ``prepare_input`` or a
    ``prepare_for=`` producer) compatible with the primary projection weights.

    Supports unquantized floating-point ``torch.Tensor`` weights (with autograd when
    ``attention="sdpa"``, ``sparse=None``, and ``out=None``), ``ConvRotInt8Tensor``,
    and ``ConvRotTrellisTensor``, including mixed weight combinations.

    Selects the dense attention backend explicitly via ``attention``:

    - ``"piper"`` (default): runs quantized :func:`piper_attention` across unquantized,
      quantized, and mixed weights (FP16/BF16, ``head_dim`` 64, 128, or 256, inference-only,
      supported NVIDIA SM8x/SM12x or AMD RDNA4 GPU; ``meta`` and CUDA ``FakeTensorMode``
      tracing supported). When all weights are eligible ``ConvRotInt8Tensor`` (``head_dim``
      64 or 128) on supported NVIDIA (``sm80``/``sm86``/``sm89``/``sm120``/``sm121``) or
      AMD RDNA4 GPUs with optional per-head Q/K :meth:`Norm.rms` (zero ``weight_offset``,
      positive ``eps``) and optional split-half RoPE, dispatches directly to fused
      direct-to-INT8 Q/K/V projection, bounded ``workspace_bytes`` query-window
      attention-to-output projection (soft cap on ephemeral per-chunk query-window scratch;
      default 512 MiB; clamped to at least one aligned query tile and capped at 8192 query
      rows; excludes caller inputs, full-sequence K/V, and the returned output tensor;
      validated and otherwise ignored on non-ConvRot-INT8, general, and ``"sdpa"`` paths),
      optional ``head_slices`` K/V slicing (ignored on ``ConvRotTrellisTensor`` weights
      after head-divisibility validation), and fused in-place gated residual updates (when
      ``out is residual``). Ungated, unmodulated :meth:`Norm.layer`, non-zero
      ``weight_offset``, or zero ``eps`` run on the general path. Multi-chunk fused paths
      and ``SparsePiperConfig`` disable automatic Inductor CUDA graph capture
      (``cudagraph_unsafe``); use explicit CUDA graphs when shapes/profiles are fixed.
    - ``"sdpa"``: runs floating-point PyTorch SDPA (unquantized, quantized, or mixed weights;
      CPU/GPU, FP16/BF16/FP32/FP64, arbitrary ``head_dim``, and autograd for unquantized
      weights with ``out=None``). Bypasses the fused ConvRot INT8 attention path and
      cannot be combined with ``sparse``.

    Pass ``sparse=SparsePiperConfig(...)`` (with ``sparse_key_blocks``) for
    block-sparse DiT attention with optional coarse residual (``coarse_gate`` or
    fused ``coarse_gate_weight``); omit ``sparse`` for dense attention (self or
    cross-attention via ``kv_input``, with optional ``is_causal`` and sliding window).
    Optional ``sinks`` (strided 1-D ``[q_heads]``) folds natural-log attention
    sinks across dense, sparse, SDPA, and fused ConvRot INT8 paths (including
    bounded ``workspace_bytes`` and ``head_slices``). Optional ``attn_gate`` (strided
    4-D ``[batch, seq_q, q_heads, 1]`` or ``[batch, seq_q, q_heads, head_dim]``)
    applies ``attn_out * sigmoid(attn_gate)`` in FP32 (or FP64 under ``"sdpa"``)
    immediately before ``o_proj`` across general and chunked ConvRot INT8 paths.
    """
    plan = validate_projected_attention(
        input,
        WeightsSpec(q_weight, k_weight, v_weight, o_weight, q_bias, k_bias, v_bias, o_bias),
        SparseSpec(
            config=sparse,
            key_blocks=sparse_key_blocks,
            query_blocks=sparse_query_blocks,
            block_lengths=block_lengths,
            force_block_indices=force_block_indices,
            force_block_counts=force_block_counts,
            coarse_gate=coarse_gate,
            coarse_gate_weight=coarse_gate_weight,
            coarse_gate_bias=coarse_gate_bias,
            coarse_scale=coarse_scale,
            coarse_key_blocks=coarse_key_blocks,
        ),
        head_dim=head_dim,
        kv_input=kv_input,
        q_norm=q_norm,
        k_norm=k_norm,
        cos=cos,
        sin=sin,
        kv_cos=kv_cos,
        kv_sin=kv_sin,
        scale=scale,
        attention=attention,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        workspace_bytes=workspace_bytes,
        head_slices=head_slices,
        sinks=sinks,
        attn_gate=attn_gate,
    )
    return dispatch_projected_attention(input, plan)


__all__ = ["ProjectedAttentionBackend", "projected_attention"]
