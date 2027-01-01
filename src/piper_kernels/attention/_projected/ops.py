"""Direct format-polymorphic projected attention for stateless DiT and encoder blocks.

Unifies dense and sparse attention projections (optional pre-attention norm, Q/K/V/O,
optional projected attention gate, optional per-head Q/K norm and split-half RoPE,
optional coarse sparse residual, optional gated/indexed in-place residual updates, and
bounded query-window chunking) behind one direct operator without FX graph pattern
matching.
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
    norm: Norm | None = None,
    q_norm: Norm | None = None,
    k_norm: Norm | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    kv_cos: torch.Tensor | None = None,
    kv_sin: torch.Tensor | None = None,
    scale: float | None = None,
    attention: ProjectedAttentionBackend = "auto",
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
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    attn_gate_weight: torch.Tensor | None = None,
    attn_gate_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run stateless projected attention (pre-norm, Q/K/V/O, QK-Norm, RoPE, attention, residual).

    ``input`` may be a 3-D strided floating-point tensor ``[B, S, H]`` or a
    :class:`~piper_kernels.ops.PreparedActivation` (from ``prepare_input`` or a
    ``prepare_for=`` producer) compatible with the primary projection weights.

    Supports unquantized floating-point ``torch.Tensor`` weights (with autograd when
    ``attention`` is ``"auto"`` or ``"sdpa"``, ``sparse=None``, and ``out=None``),
    ``ConvRotInt8Tensor``, and ``ConvRotTrellisTensor``, including mixed weight combinations.

    Optional pre-attention ``norm`` (:meth:`Norm.rms` or :meth:`Norm.layer`, including
    ``weight_offset``, 2-D grouped ``[G, D]`` parameters with ``G * D == H``,
    :meth:`Norm.gated`, and :meth:`Norm.modulated` AdaLN/FiLM; mutually exclusive with
    :class:`PreparedActivation`) normalizes ``input`` before projecting Q (and K/V when
    ``kv_input is None``, plus optional ``attn_gate_weight`` and ``coarse_gate_weight``).
    In cross-attention (``kv_input is not None``), ``norm`` applies only to the query
    stream ``input``. On GPU with ConvRot weights, ``norm`` fuses directly into ConvRot
    INT8 input preparation without materializing a full-sequence normalized BF16/FP16
    activation buffer.

    Selects the dense attention backend via ``attention``:

    - ``"auto"`` (default): uses ``"piper"`` when ``sparse`` is provided or when dense
      operands are eligible (FP16/BF16, ``head_dim`` 64, 128, or 256, supported NVIDIA
      SM8x/SM12x or AMD RDNA4 GPU or ``meta``/CUDA ``FakeTensorMode``, and no active
      autograd), and falls back cleanly to ``"sdpa"`` otherwise (covering arbitrary
      ``head_dim`` such as 72, FP32/FP64, CPU, unsupported GPUs, and autograd).
    - ``"piper"``: strictly requires quantized :func:`piper_attention` eligibility
      (FP16/BF16, ``head_dim`` 64, 128, or 256, inference-only, supported NVIDIA
      SM8x/SM12x or AMD RDNA4 GPU; ``meta`` and CUDA ``FakeTensorMode`` tracing supported).
      When all weights are eligible ``ConvRotInt8Tensor`` (``head_dim`` 64 or 128) on
      supported GPUs with optional per-head Q/K :meth:`Norm.rms` (positive ``eps``,
      including non-zero ``weight_offset``; ``Norm.layer`` or ``eps=0`` run on the
      general path) and optional split-half RoPE, dispatches directly to fused
      direct-to-INT8 Q/K/V projection, bounded ``workspace_bytes`` query-window
      attention-to-output projection (clamped to at least one aligned query tile and
      capped at 8192 query rows; on eager/static shapes, dense calls with
      ``attn_gate_weight`` whose materialized gate would exceed ``workspace_bytes``
      route to the Q-chunked general path so gate scratch stays bounded, while dynamic
      ``torch.compile`` with symbolic ``seq_q`` stays on the fused path), and fused
      in-place gated residual updates (when ``out is residual``). Multi-chunk fused
      paths and ``SparsePiperConfig`` disable automatic Inductor CUDA graph capture
      (``cudagraph_unsafe``); use explicit CUDA graphs when shapes/profiles are fixed.
    - ``"sdpa"``: runs floating-point PyTorch SDPA (unquantized, quantized, or mixed
      weights; CPU/GPU, FP16/BF16/FP32/FP64, arbitrary ``head_dim``, and autograd for
      unquantized weights with ``out=None``). Bypasses the fused ConvRot INT8 attention
      path and cannot be combined with ``sparse``.

    On the general dense path (including ``head_dim=256``, ``head_dim=72``, unquantized,
    ``ConvRotTrellisTensor``, and mixed weights), eligible GPU inference runs fuse per-head
    QK-RMSNorm (including ``weight_offset``) and split-half RoPE via
    :func:`prepare_attention_qkv`, fuse ``attn_gate`` / ``attn_gate_weight`` into ConvRot
    ``o_proj`` preparation, and honor ``workspace_bytes`` (soft cap on ephemeral per-chunk
    query scratch, default 512 MiB; excludes caller inputs, shared full-sequence INT8
    self-attention input snapshots when primary ConvRot weights share preparation,
    full-sequence K/V, and returned output) via K/V-once, Q-chunked execution.

    Pass ``sparse=SparsePiperConfig(...)`` (with ``sparse_key_blocks``) for block-sparse
    DiT attention with optional coarse residual (``coarse_gate`` or fused
    ``coarse_gate_weight``); omit ``sparse`` for dense attention (self or cross-attention
    via ``kv_input``, with optional ``is_causal`` and sliding window). Optional ``sinks``
    (strided 1-D ``[q_heads]``) folds natural-log attention sinks across dense, sparse,
    SDPA, and fused ConvRot INT8 paths. Optional ``attn_gate`` (strided 4-D
    ``[batch, seq_q, q_heads, 1]`` or ``[batch, seq_q, q_heads, head_dim]``) or mutually
    exclusive projected ``attn_gate_weight`` (2-D ``[q_heads, in_features]`` or
    ``[q_heads * head_dim, in_features]``, with optional ``attn_gate_bias``) applies
    ``attn_out * sigmoid(gate)`` in FP32 (or FP64 under ``"sdpa"``) immediately before
    ``o_proj``.
    """
    plan = validate_projected_attention(
        input,
        WeightsSpec(
            q_weight,
            k_weight,
            v_weight,
            o_weight,
            q_bias,
            k_bias,
            v_bias,
            o_bias,
            attn_gate_weight,
            attn_gate_bias,
        ),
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
        norm=norm,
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
        sinks=sinks,
        attn_gate=attn_gate,
    )
    return dispatch_projected_attention(input, plan)


__all__ = ["ProjectedAttentionBackend", "projected_attention"]
