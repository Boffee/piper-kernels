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
from .validation import SparseSpec, WeightsSpec, validate_projected_attention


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
    """Run inference-only GPU projected Piper Attention (pre-norm, QKVO, QK-Norm, RoPE, residual).

    Requires FP16 or BF16 activations, ``head_dim`` 64, 128, or 256, and a supported
    NVIDIA SM8x/SM12x or AMD RDNA4 GPU (``meta`` and CUDA ``FakeTensorMode`` tracing are
    supported; CPU, unsupported GPUs, FP32/FP64, and autograd raise before mutating
    ``out``). ``input`` may be a 3-D strided tensor ``[B, S, H]`` or a compatible
    :class:`~piper_kernels.ops.PreparedActivation`. Supports unquantized weights,
    ``ConvRotInt8Tensor``, ``ConvRotTrellisTensor``, and mixed weight combinations.

    Optional pre-attention ``norm`` (:meth:`Norm.rms` or :meth:`Norm.layer`, including
    ``weight_offset``, 2-D grouped ``[G, D]`` with ``G * D == H``, :meth:`Norm.gated`,
    and :meth:`Norm.modulated` AdaLN/FiLM; mutually exclusive with
    :class:`PreparedActivation`) normalizes ``input`` before projecting Q (and K/V when
    ``kv_input is None``, plus optional ``attn_gate_weight`` and ``coarse_gate_weight``),
    fusing directly into ConvRot INT8 input preparation on quantized weights.

    When all weights are eligible ``ConvRotInt8Tensor`` (``head_dim`` 64 or 128) with
    optional per-head Q/K :meth:`Norm.rms` (positive ``eps``, including ``weight_offset``)
    and split-half RoPE, dispatches to the fused direct-to-INT8 Q/K/V + bounded
    ``workspace_bytes`` attention-to-output fast path (with fused gated residual updates,
    zero-copy in place when ``out is residual``; eager/static dense calls with
    ``attn_gate_weight`` whose full-sequence gate exceeds ``workspace_bytes`` route to the
    Q-chunked general path). Multi-chunk fused paths and ``SparsePiperConfig`` disable
    automatic Inductor CUDA graph capture (``cudagraph_unsafe``); use explicit CUDA graphs
    for fixed shapes.

    On the general path (``head_dim=256``, unquantized, ``ConvRotTrellisTensor``, mixed
    weights, or ``Norm.layer`` / ``eps=0`` Q/K norms), fuses per-head QK-RMSNorm and
    split-half RoPE directly into Piper Q/K preparation (falling back to
    :func:`prepare_attention_qkv` / FP32 ops when required), fuses ``attn_gate`` /
    ``attn_gate_weight`` into ConvRot ``o_proj`` preparation, and on eager dense and
    sparse GPU calls streams K and V once into Piper INT8 with an 8,192-row query-chunk
    cap, per-chunk projected ``coarse_gate_weight`` with fused coarse residual, and
    direct output-buffer reuse under ``workspace_bytes`` (default 512 MiB soft cap on
    ephemeral per-chunk query scratch; compiled, ``meta``, and tiny-batch dense calls
    route through :func:`piper_attention` / :func:`sparse_piper_attention`).

    Pass ``sparse=SparsePiperConfig(...)`` (with ``sparse_key_blocks``) for block-sparse
    self-attention with optional coarse residual (``coarse_gate`` or
    ``coarse_gate_weight``); omit ``sparse`` for dense self/cross-attention (with optional
    ``is_causal``, ``window_left``, ``window_right``). Optional ``sinks`` (1-D ``[q_heads]``)
    folds natural-log sinks, and mutually exclusive ``attn_gate`` (``[B, S, q_heads, 1|D]``)
    or projected ``attn_gate_weight`` (``[q_heads, H]`` or ``[q_heads * D, H]`` with
    optional ``attn_gate_bias``) applies ``attn_out * sigmoid(gate)`` in FP32 before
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


__all__ = ["projected_attention"]
