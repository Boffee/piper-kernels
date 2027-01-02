"""Direct format-polymorphic projected attention for stateless DiT and encoder blocks.

Unifies dense and sparse attention projections (optional pre-attention norm, Q/K/V/O,
optional projected attention gate, optional per-head Q/K norm and split-half RoPE,
optional coarse sparse residual, optional gated/indexed in-place residual updates, and
bounded query-window chunking) behind one direct operator without FX graph pattern
matching.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm.validation import Norm
from piper_kernels._validation import is_unfused_linear_inputs
from piper_kernels.attention._piper import SparsePiperConfig

from ._specs import AttentionStream
from .dispatch import dispatch_joint_projected_attention, dispatch_projected_attention
from .validation import SparseSpec, validate_projected_attention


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

    Executes through a single unified GPU path across all weight formats and head
    dimensions (64, 128, 256): fuses per-head QK-RMSNorm (positive ``eps``, including
    ``weight_offset``) and split-half RoPE directly into Piper Q/K preparation (falling
    back to :func:`prepare_attention_qkv` / FP32 ops for ``Norm.layer`` or ``eps=0``),
    fuses ``attn_gate`` / ``attn_gate_weight`` into ConvRot ``o_proj`` preparation, and
    on eager dense and sparse GPU calls streams K and V once into Piper INT8 with an
    8,192-row query-chunk cap, per-chunk projected ``coarse_gate_weight`` with fused
    coarse residual, and direct output-buffer reuse under ``workspace_bytes`` (default
    512 MiB soft cap on ephemeral per-chunk query scratch; compiled, ``meta``, and
    tiny-batch dense calls route through :func:`piper_attention` /
    :func:`sparse_piper_attention`).

    Pass ``sparse=SparsePiperConfig(...)`` (with ``sparse_key_blocks``) for block-sparse
    self-attention with optional coarse residual (``coarse_gate`` or
    ``coarse_gate_weight``); omit ``sparse`` for dense self/cross-attention (with optional
    ``is_causal``, ``window_left``, ``window_right``). Optional ``sinks`` (1-D ``[q_heads]``)
    folds natural-log sinks, and mutually exclusive ``attn_gate`` (``[B, S, q_heads, 1|D]``)
    or projected ``attn_gate_weight`` (``[q_heads, H]`` or ``[q_heads * D, H]`` with
    optional ``attn_gate_bias``) applies ``attn_out * sigmoid(gate)`` in FP32 before
    ``o_proj``.
    """
    is_unfused_linear_inputs()
    stream = AttentionStream(
        input,
        q_weight,
        k_weight,
        v_weight,
        o_weight,
        q_bias=q_bias,
        k_bias=k_bias,
        v_bias=v_bias,
        o_bias=o_bias,
        norm=norm,
        q_norm=q_norm,
        k_norm=k_norm,
        cos=cos,
        sin=sin,
        attn_gate=attn_gate,
        attn_gate_weight=attn_gate_weight,
        attn_gate_bias=attn_gate_bias,
        coarse_gate=coarse_gate,
        coarse_gate_weight=coarse_gate_weight,
        coarse_gate_bias=coarse_gate_bias,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
    )
    plan = validate_projected_attention(
        (stream,),
        SparseSpec(
            config=sparse,
            key_blocks=sparse_key_blocks,
            query_blocks=sparse_query_blocks,
            block_lengths=block_lengths,
            force_block_indices=force_block_indices,
            force_block_counts=force_block_counts,
            coarse_scale=coarse_scale,
            coarse_key_blocks=coarse_key_blocks,
        ),
        head_dim=head_dim,
        kv_input=kv_input,
        kv_cos=kv_cos,
        kv_sin=kv_sin,
        scale=scale,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        workspace_bytes=workspace_bytes,
        sinks=sinks,
        operator="projected_attention",
        allow_empty_streams=False,
    )
    return dispatch_projected_attention(plan)


def joint_projected_attention(  # noqa: PLR0913
    streams: Sequence[AttentionStream],
    *,
    head_dim: int,
    scale: float | None = None,
    sparse: SparsePiperConfig | None = None,
    sparse_key_blocks: int | None = None,
    sparse_query_blocks: int | None = None,
    block_lengths: torch.Tensor | None = None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    coarse_scale: float | None = None,
    coarse_key_blocks: int | None = None,
    workspace_bytes: int | None = None,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Run inference-only GPU multi-stream (MMDiT) joint projected Piper Attention.

    Each :class:`AttentionStream` contributes its own modality sequence ``[B, S_i, H_i]``
    (or :class:`~piper_kernels.ops.PreparedActivation`), Q/K/V/O weights (unquantized,
    ``ConvRotInt8Tensor``, ``ConvRotTrellisTensor``, or mixed across streams), optional
    pre-attention ``norm``, per-head ``q_norm``/``k_norm``, split-half RoPE ``cos``/``sin``,
    optional ``attn_gate`` or projected ``attn_gate_weight``/``attn_gate_bias``, optional
    sparse coarse gate (``coarse_gate`` or ``coarse_gate_weight``/``coarse_gate_bias``),
    and optional gated/indexed residual and ``out`` buffer. All streams share ``batch``,
    ``device``, ``dtype`` (FP16/BF16), ``q_heads``, ``kv_heads``, and ``head_dim``
    (64, 128, or 256), attending jointly over the concatenated stream K/V sequence in
    stream order and returning one output tensor per input stream.

    On eager dense and sparse GPU calls, executes through the same unified streaming
    engine as :func:`projected_attention`: preallocates one shared Piper INT8 K/V context
    written directly in-place per stream (with automatic K64 ``block_lengths`` masking for
    unaligned dense streams and zero ``torch.cat`` copies), then streams each active
    stream's queries through attention and output projection under ``workspace_bytes``.
    Compiled (``torch.compile(fullgraph=True, dynamic=True)``), ``meta``/``FakeTensor``,
    tiny-batch dense, and ``coarse_key_blocks < sparse_key_blocks`` calls route through
    the unchunked :func:`piper_attention` / :func:`sparse_piper_attention` path.

    Empty streams (``S_i == 0``) are permitted whenever the combined sequence satisfies the
    mode minimum (``>= 1`` dense, ``>= 64`` sparse); they skip attention compute and return
    ``out`` (if provided) or an empty ``[B, 0, out_features_i]`` tensor. In sparse mode,
    non-final nonempty streams (and all nonempty streams when ``block_lengths`` is supplied)
    must have K64-aligned sequence lengths, and ``coarse_scale`` is required iff any stream
    supplies a coarse gate (partial-stream coarse gating computes coarse outputs only for
    gated streams). Stream ``out`` buffers must not overlap each other, and cross-stream
    operand/residual aliasing is handled without clobbering sibling reads. CPU, unsupported
    GPUs, FP32/FP64, autograd, and validation errors raise before mutating any stream
    ``out``.
    """
    is_unfused_linear_inputs()
    plan = validate_projected_attention(
        streams,
        SparseSpec(
            config=sparse,
            key_blocks=sparse_key_blocks,
            query_blocks=sparse_query_blocks,
            block_lengths=block_lengths,
            force_block_indices=force_block_indices,
            force_block_counts=force_block_counts,
            coarse_scale=coarse_scale,
            coarse_key_blocks=coarse_key_blocks,
        ),
        head_dim=head_dim,
        scale=scale,
        workspace_bytes=workspace_bytes,
        sinks=sinks,
        operator="joint_projected_attention",
        allow_empty_streams=True,
    )
    return dispatch_joint_projected_attention(plan)


__all__ = ["AttentionStream", "joint_projected_attention", "projected_attention"]
