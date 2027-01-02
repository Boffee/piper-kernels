"""Public ``projected_gated_delta_net`` composite operator."""

from __future__ import annotations

from typing import Literal

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm.validation import Norm, NormGateType
from piper_kernels._validation import is_unfused_linear_inputs

from .dispatch import dispatch_projected_gated_delta_net
from .validation import validate_projected_gated_delta_net


def projected_gated_delta_net(  # noqa: PLR0913 - full projected GDN operator surface
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear/ffn terminology
    qkv_weight: torch.Tensor,
    b_weight: torch.Tensor,
    o_weight: torch.Tensor,
    *,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int | None = None,
    head_v_dim: int | None = None,
    num_steps: int = 1,
    z_weight: torch.Tensor | None = None,
    a_weight: torch.Tensor | None = None,
    qkv_bias: torch.Tensor | None = None,
    z_bias: torch.Tensor | None = None,
    a_bias: torch.Tensor | None = None,
    b_bias: torch.Tensor | None = None,
    o_bias: torch.Tensor | None = None,
    input_norm: Norm | None = None,
    input_mask: torch.Tensor | None = None,
    conv_weight: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    conv_dilation: int = 1,
    conv_activation: Literal["silu"] | None = "silu",
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    decay_lower_bound: float | None = None,
    allow_neg_eigval: bool = False,
    scale: float | None = None,
    use_qk_l2norm: bool = True,
    l2norm_eps: float | None = None,
    out_norm: Norm | None = None,
    out_gate_type: NormGateType = "silu",
    out_norm_before_gate: bool = True,
    state: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    pending_key: torch.Tensor | None = None,
    pending_value: torch.Tensor | None = None,
    pending_g: torch.Tensor | None = None,
    pending_beta: torch.Tensor | None = None,
    pending_len: torch.Tensor | None = None,
    commit: bool = True,
    update_pending: bool = False,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    python_indexing: bool = True,
    out: torch.Tensor | None = None,
    workspace_bytes: int | None = None,
) -> torch.Tensor:
    """Run inference-only GPU projected Gated DeltaNet / DeltaProduct within ``workspace_bytes``.

    Executes optional ``input_norm``, optional ``input_mask`` (zeroing padded tokens
    after ``input_norm`` and before input projections), sibling input projections
    (``qkv_weight``, optional ``z_weight``, optional ``a_weight``, ``b_weight``),
    optional causal depthwise 1-D convolution (``conv_weight``), Gated DeltaNet /
    Gated DeltaProduct recurrence, optional per-head ``out_norm`` and output gating,
    ``o_weight`` output projection, and optional gated/indexed ``residual`` update.

    Supports ``float16``, ``bfloat16``, and ``float32`` activations on NVIDIA SM8x/SM12x
    and AMD RDNA4 GPUs (plus ``meta`` and CUDA ``FakeTensorMode`` tracing and
    ``torch.compile(fullgraph=True, dynamic=True)``; CPU, unsupported GPUs, and autograd
    raise before mutating ``state``, ``conv_state``, ``pending_*``, or ``out``).
    ``input`` may be a 3-D strided tensor ``[B, S, H]`` or a compatible
    :class:`PreparedActivation` (mutually exclusive with ``input_norm`` and
    ``input_mask``). Each projection weight independently supports unquantized 2-D
    strided tensors, ``ConvRotInt8Tensor``, ``ConvRotTrellisTensor``, or mixed
    combinations (e.g., quantized ``qkv``/``z``/``o`` with unquantized ``a``/``b``);
    optional projection biases accept ``float16``, ``bfloat16``, or ``float32``
    (cast to ``weight.dtype`` for unquantized weights, kept natively for quantized
    weights).

    On eager GPU prefill (``seq_len >= 20``, ``head_k_dim <= 128``, non-indexed pending
    replay), executes in balanced 64-token-aligned time windows bounded by
    ``workspace_bytes`` (default 512 MiB soft cap on per-window projection, conv1d, WY
    recurrence, and output-prep scratch), carrying FP32 recurrent state and causal conv
    history across windows without materializing full-sequence ``qkv`` or ``z`` tensors
    and writing ``o_weight`` (with fused ConvRot INT8 residual epilogue when eligible)
    directly into the output buffer. Decode / verify calls (``seq_len < 20``),
    ``head_k_dim > 128``, indexed pending replay, ``torch.compile``, and
    ``meta``/``FakeTensor`` route through composable :func:`linear_projections` +
    :func:`gated_delta_net` + residual ops.

    Head geometry requires ``num_v_heads % num_k_heads == 0`` (defaulting
    ``num_v_heads = num_k_heads``, ``head_v_dim = head_k_dim``, ``num_steps = 1``), with
    ``qkv_weight`` producing ``(1 + num_steps) * num_k_heads * head_k_dim +
    num_steps * num_v_heads * head_v_dim`` channels ordered ``[Q, K, V]``,
    ``b_weight`` producing ``num_steps * num_v_heads``, optional ``a_weight`` producing
    ``num_v_heads`` (required iff ``a_log`` is provided; omitting both runs ungated-decay
    DeltaNet with ``beta = sigmoid(b_proj)``), optional ``z_weight`` producing
    ``num_v_heads * head_v_dim`` (fusing into ``out_norm`` when ``out_norm`` is set, or
    into ``o_weight`` ConvRot preparation as ``y * silu/sigmoid(z)`` when
    ``out_norm is None``), and ``o_weight`` having shape
    ``[out_features, num_v_heads * head_v_dim]`` to produce ``[B, S, out_features]``.

    Optional ``input_mask`` accepts shape ``[B, S]`` or ``[B, S, 1]`` with dtype
    ``bool``, ``uint8``, ``int32``, ``int64``, ``float16``, ``bfloat16``, or ``float32``
    and is applied after ``input_norm`` and before input projections (``bool`` masks zero
    false positions via ``torch.where``, clearing NaNs; numeric masks multiply in input
    dtype). Optional ``out`` (shape ``[B, S, out_features]``, non-overlapping positive
    strides) may fully alias ``input`` or ``residual`` in place (or partially alias read
    operands via a deferred copy), and must never overlap mutated ``state``,
    ``conv_state``, or ``pending_*`` storage. Mutating calls using ``state_indices``
    require distinct valid slot indices across active batch rows (out-of-range indices
    act as guard slots that skip writeback). See :func:`gated_delta_net` for full
    ``conv_state``, ``conv_state_pos``, ``pending_*``, ``commit``, and ``update_pending``
    contracts.
    """
    is_unfused_linear_inputs()
    plan = validate_projected_gated_delta_net(
        input,
        qkv_weight,
        b_weight,
        o_weight,
        num_k_heads=num_k_heads,
        head_k_dim=head_k_dim,
        num_v_heads=num_v_heads,
        head_v_dim=head_v_dim,
        num_steps=num_steps,
        z_weight=z_weight,
        a_weight=a_weight,
        qkv_bias=qkv_bias,
        z_bias=z_bias,
        a_bias=a_bias,
        b_bias=b_bias,
        o_bias=o_bias,
        input_norm=input_norm,
        input_mask=input_mask,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        conv_dilation=conv_dilation,
        conv_activation=conv_activation,
        a_log=a_log,
        dt_bias=dt_bias,
        decay_lower_bound=decay_lower_bound,
        allow_neg_eigval=allow_neg_eigval,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        l2norm_eps=l2norm_eps,
        out_norm=out_norm,
        out_gate_type=out_gate_type,
        out_norm_before_gate=out_norm_before_gate,
        state=state,
        state_indices=state_indices,
        pending_key=pending_key,
        pending_value=pending_value,
        pending_g=pending_g,
        pending_beta=pending_beta,
        pending_len=pending_len,
        commit=commit,
        update_pending=update_pending,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        workspace_bytes=workspace_bytes,
    )
    return dispatch_projected_gated_delta_net(plan)


__all__ = ["projected_gated_delta_net"]
