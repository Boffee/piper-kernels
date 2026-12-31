"""Public API, ``torch.library.custom_op`` registration, and fake impls for recurrent ops."""

from __future__ import annotations

from typing import Literal

import torch

from piper_kernels._norm.validation import Norm, NormGateType, validate_norm_instance
from piper_kernels._validation import (
    PrevalidationSlot,
    in_fake_mode,
    is_fake_or_compiling,
    reject_autograd,
)

from . import dispatch
from .reference import softplus_decay_gates_reference
from .validation import (
    GdnOpArgs,
    ValidatedGdnArgs,
    require_supported_recurrent_device,
    require_supported_recurrent_target,
    validate_causal_conv1d,
    validate_gated_delta_net,
    validate_softplus_decay_gates,
)

_PREVALIDATED_CONV1D: PrevalidationSlot[tuple[torch.Tensor, bool]] = PrevalidationSlot(
    "piper_causal_conv1d_validated_state"
)
_PREVALIDATED_GDN: PrevalidationSlot[tuple[ValidatedGdnArgs, bool]] = PrevalidationSlot(
    "piper_gated_delta_net_validated_state"
)


def _validate_conv1d_call(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    dilation: int,
    activation: str | None,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    commit: bool,
    consume_prevalidated: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor | None, ...], bool]:
    tensors = (x, weight, bias, conv_state, conv_state_pos, state_indices)
    if consume_prevalidated:
        cached = _PREVALIDATED_CONV1D.consume(tensors)
        if cached is not None:
            weight_2d, target_checked = cached
            return weight_2d, tensors, target_checked
    reject_autograd(*tensors, operator="causal_conv1d")
    weight_2d, _ = validate_causal_conv1d(
        x,
        weight,
        bias,
        dilation,
        activation,
        conv_state,
        conv_state_pos,
        state_indices,
        commit,
    )
    require_supported_recurrent_device(x.device, operator="causal_conv1d")
    return weight_2d, tensors, False


@torch.library.custom_op("piper_kernels::causal_conv1d", mutates_args=("conv_state",))
def _causal_conv1d_op(
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional input naming
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dilation: int,
    activation: str | None,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    commit: bool,
) -> torch.Tensor:
    x = input
    weight_2d, _, target_checked = _validate_conv1d_call(
        x,
        weight,
        bias,
        dilation=dilation,
        activation=activation,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        state_indices=state_indices,
        commit=commit,
        consume_prevalidated=True,
    )
    if not target_checked:
        require_supported_recurrent_target(x.device, operator="causal_conv1d")

    act: Literal["silu"] | None = "silu" if activation == "silu" else None
    return dispatch.launch_causal_conv1d(
        x,
        weight_2d,
        bias,
        dilation=dilation,
        activation=act,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        state_indices=state_indices,
        commit=commit,
    )


@_causal_conv1d_op.register_fake
def _causal_conv1d_fake(
    input: torch.Tensor,  # noqa: A002 - match custom_op schema
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dilation: int,
    activation: str | None,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    commit: bool,
) -> torch.Tensor:
    x = input
    _validate_conv1d_call(
        x,
        weight,
        bias,
        dilation=dilation,
        activation=activation,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        state_indices=state_indices,
        commit=commit,
    )
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


def causal_conv1d(
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional.conv1d
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    dilation: int = 1,
    activation: Literal["silu"] | None = None,
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    commit: bool = True,
) -> torch.Tensor:
    """Apply parameterized causal depthwise 1-D convolution with optional state caching.

    Args:
        input: Input activations of shape ``[batch, seq_len, channels]`` in ``float16``,
            ``bfloat16``, or ``float32`` (arbitrary strides supported; fastest when
            ``input.stride(-1) == 1``).
        weight: Depthwise convolution weights of shape ``[channels, kernel_size]`` or
            ``[channels, 1, kernel_size]`` (``nn.Conv1d`` layout) on ``input.device`` with
            dtype matching ``input`` or ``float32``.
        bias: Optional bias of shape ``[channels]`` on ``input.device`` with dtype matching
            ``input`` or ``float32``.
        dilation: Positive integer tap spacing (``1`` for GDN/Mamba, ``3`` for PLE).
        activation: Optional fused elementwise activation (``"silu"`` or ``None``).
        conv_state: Optional caller-owned circular ring buffer of shape
            ``[num_slots, ring_size, channels]`` in ``input.dtype`` with contiguous
            channels, non-overlapping slots, and
            ``ring_size >= (kernel_size - 1) * dilation + 1``. Requires
            ``conv_state_pos``; mutated in place when ``commit=True`` and ``state_len > 0``.
        conv_state_pos: Optional read-only 1-D ``int32`` ring cursor ``[batch]`` (token
            position modulo ``ring_size`` before this step; required iff ``conv_state`` is
            provided). History taps are read from ``(pos - state_len .. pos - 1) mod ring_size``
            and newly committed tokens are written at ``(pos + j) mod ring_size``. When
            ``ring_size >= state_len + seq_len``, every committed token is written into
            free ring slots without overwriting prior history, allowing speculative MTP
            callers to commit any accepted prefix ``0..seq_len`` simply by advancing
            ``conv_state_pos += n_acc``. Never mutated by ``causal_conv1d``.
        state_indices: Optional 1-D ``int32`` slot mapping of shape ``[batch]`` into
            ``conv_state``; indices ``< 0`` or ``>= num_slots`` are treated as zero
            initial history and skipped on writeback. For mutating calls (``commit=True``),
            valid in-range slot indices within a batch must be distinct (an unchecked caller
            precondition to avoid inference-time content scans or host readbacks; duplicate
            out-of-range guard slots are allowed). When ``None``, row ``b`` maps to
            ``conv_state[b]``.
        commit: When ``True`` (default), advance ``conv_state`` through ``input``. When
            ``False``, evaluate ``input`` read-only without mutating ``conv_state``.

    Returns:
        Convolved activations of shape ``[batch, seq_len, channels]`` in ``input.dtype``.
        Accumulates in FP32 and never issues host readbacks or synchronizations.
    """
    x = input
    weight_2d, tensors, _ = _validate_conv1d_call(
        x,
        weight,
        bias,
        dilation=dilation,
        activation=activation,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        state_indices=state_indices,
        commit=commit,
    )
    target_checked = (
        conv_state is not None and x.device.type == "cuda" and not is_fake_or_compiling(tensors)
    )
    if target_checked:
        # Validate target before ADInplaceOrView bumps conv_state._version on unsupported GPUs.
        require_supported_recurrent_target(x.device, operator="causal_conv1d")
    with _PREVALIDATED_CONV1D.bind(tensors, (weight_2d, target_checked)):
        return torch.ops.piper_kernels.causal_conv1d.default(
            x,
            weight,
            bias,
            dilation,
            activation,
            conv_state,
            conv_state_pos,
            state_indices,
            commit,
        )


def _validate_gdn_call(
    args: GdnOpArgs,
    *,
    consume_prevalidated: bool = False,
) -> tuple[ValidatedGdnArgs, tuple[torch.Tensor | None, ...], bool]:
    tensors = args.tensors
    if consume_prevalidated:
        cached = _PREVALIDATED_GDN.consume(tensors)
        if cached is not None:
            validated, target_checked = cached
            return validated, tensors, target_checked
    reject_autograd(*tensors, operator="gated_delta_net")
    validated = validate_gated_delta_net(args)
    require_supported_recurrent_device(args.query.device, operator="gated_delta_net")
    return validated, tensors, False


@torch.library.custom_op(
    "piper_kernels::gated_delta_net",
    mutates_args=(
        "state",
        "conv_state",
        "pending_key",
        "pending_value",
        "pending_g",
        "pending_beta",
    ),
)
def _gated_delta_net_op(  # noqa: PLR0913, PLR0917 - PyTorch custom_op schema requires flat positional args
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    scale: float | None,
    use_qk_l2norm: bool,
    l2norm_eps: float,
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    pending_key: torch.Tensor | None,
    pending_value: torch.Tensor | None,
    pending_g: torch.Tensor | None,
    pending_beta: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    commit: bool,
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float | None,
    norm_gate: torch.Tensor | None,
    norm_gate_type: str,
    conv_weight: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    conv_dilation: int = 1,
    conv_activation: str | None = "silu",
    update_pending: bool = False,
    norm_before_gate: bool = True,
    decay_lower_bound: float | None = None,
    allow_neg_eigval: bool = False,
    workspace_bytes: int | None = None,
) -> torch.Tensor:
    validated, _, target_checked = _validate_gdn_call(
        GdnOpArgs(
            query=query,
            key=key,
            value=value,
            g=g,
            beta=beta,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            l2norm_eps=l2norm_eps,
            state=state,
            state_indices=state_indices,
            pending_key=pending_key,
            pending_value=pending_value,
            pending_g=pending_g,
            pending_beta=pending_beta,
            pending_len=pending_len,
            commit=commit,
            a_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            norm_weight_offset=norm_weight_offset,
            norm_gate=norm_gate,
            norm_gate_type=norm_gate_type,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            conv_state=conv_state,
            conv_state_pos=conv_state_pos,
            conv_dilation=conv_dilation,
            conv_activation=conv_activation,
            update_pending=update_pending,
            norm_before_gate=norm_before_gate,
            decay_lower_bound=decay_lower_bound,
            allow_neg_eigval=allow_neg_eigval,
            workspace_bytes=workspace_bytes,
        ),
        consume_prevalidated=True,
    )
    if not target_checked:
        require_supported_recurrent_target(query.device, operator="gated_delta_net")

    d_k = query.shape[-1]
    resolved_scale = (d_k**-0.5) if validated.scale is None else validated.scale
    gate_type: NormGateType = "silu" if norm_gate_type == "silu" else "sigmoid"
    conv_act: Literal["silu"] | None = "silu" if conv_activation == "silu" else None
    out_norm: Norm | None = None
    if validated.norm_eps is not None:
        base_norm = Norm.rms(
            norm_weight,
            eps=validated.norm_eps,
            weight_offset=(
                0.0 if validated.norm_weight_offset is None else validated.norm_weight_offset
            ),
        )
        out_norm = (
            base_norm
            if norm_gate is None
            else base_norm.gated(
                norm_gate,
                gate_type=gate_type,
                norm_before_gate=norm_before_gate,
            )
        )
    return dispatch.launch_gated_delta_net(
        query,
        key,
        value,
        g,
        beta,
        a_log=a_log,
        dt_bias=dt_bias,
        decay_lower_bound=validated.decay_lower_bound,
        allow_neg_eigval=allow_neg_eigval,
        scale=resolved_scale,
        use_qk_l2norm=use_qk_l2norm,
        l2norm_eps=validated.l2norm_eps,
        norm=out_norm,
        state=state,
        state_indices=state_indices,
        pending_key=pending_key,
        pending_value=pending_value,
        pending_g=pending_g,
        pending_beta=pending_beta,
        pending_len=pending_len,
        commit=commit,
        conv_weight=validated.conv_weight_2d,
        conv_bias=conv_bias,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        conv_dilation=conv_dilation,
        conv_activation=conv_act,
        update_pending=update_pending,
        workspace_bytes=workspace_bytes,
    )


@_gated_delta_net_op.register_fake
def _gated_delta_net_fake(  # noqa: PLR0913, PLR0917 - mirrors custom_op schema
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    scale: float | None,
    use_qk_l2norm: bool,
    l2norm_eps: float,
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    pending_key: torch.Tensor | None,
    pending_value: torch.Tensor | None,
    pending_g: torch.Tensor | None,
    pending_beta: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    commit: bool,
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float | None,
    norm_gate: torch.Tensor | None,
    norm_gate_type: str,
    conv_weight: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    conv_dilation: int = 1,
    conv_activation: str | None = "silu",
    update_pending: bool = False,
    norm_before_gate: bool = True,
    decay_lower_bound: float | None = None,
    allow_neg_eigval: bool = False,
    workspace_bytes: int | None = None,
) -> torch.Tensor:
    _validate_gdn_call(
        GdnOpArgs(
            query=query,
            key=key,
            value=value,
            g=g,
            beta=beta,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            l2norm_eps=l2norm_eps,
            state=state,
            state_indices=state_indices,
            pending_key=pending_key,
            pending_value=pending_value,
            pending_g=pending_g,
            pending_beta=pending_beta,
            pending_len=pending_len,
            commit=commit,
            a_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            norm_weight_offset=norm_weight_offset,
            norm_gate=norm_gate,
            norm_gate_type=norm_gate_type,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            conv_state=conv_state,
            conv_state_pos=conv_state_pos,
            conv_dilation=conv_dilation,
            conv_activation=conv_activation,
            update_pending=update_pending,
            norm_before_gate=norm_before_gate,
            decay_lower_bound=decay_lower_bound,
            allow_neg_eigval=allow_neg_eigval,
            workspace_bytes=workspace_bytes,
        ),
    )
    return torch.empty(
        (query.shape[0], query.shape[1], value.shape[2], value.shape[-1]),
        dtype=query.dtype,
        device=query.device,
    )


def gated_delta_net(  # noqa: PLR0913 - unified decode/prefill/MTP operator signature
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    *,
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    decay_lower_bound: float | None = None,
    allow_neg_eigval: bool = False,
    scale: float | None = None,
    use_qk_l2norm: bool = True,
    l2norm_eps: float | None = None,
    norm: Norm | None = None,
    state: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    pending_key: torch.Tensor | None = None,
    pending_value: torch.Tensor | None = None,
    pending_g: torch.Tensor | None = None,
    pending_beta: torch.Tensor | None = None,
    pending_len: torch.Tensor | None = None,
    commit: bool = True,
    conv_weight: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    conv_dilation: int = 1,
    conv_activation: Literal["silu"] | None = "silu",
    update_pending: bool = False,
    workspace_bytes: int | None = None,
) -> torch.Tensor:
    """Apply Gated DeltaNet / Gated DeltaProduct recurrence across decode, MTP verify, and prefill.

    Supports both single-update Gated DeltaNet (4-D ``key``/``value``, 3-D ``beta``) and
    multi-update Gated DeltaProduct (5-D ``key``/``value`` with ``n_h >= 1`` sequential
    Householder updates per token, 4-D ``beta``).

    Args:
        query: Query tensor ``[batch, seq_len, h_k, d_k]`` in ``float16``, ``bfloat16``,
            or ``float32`` (arbitrary strides supported; zero-copy packed-QKV views work).
        key: Key tensor matching ``query`` dtype and device, with shape
            ``[batch, seq_len, h_k, d_k]`` (``n_h = 1``) or
            ``[batch, seq_len, h_k, n_h, d_k]`` (``n_h >= 1`` sequential updates per token;
            arbitrary strides supported so step-major ``[B, T, n_h, H_k, D_k]`` passes
            zero-copy via ``.transpose(2, 3)``).
        value: Value tensor matching ``query`` dtype and device, with shape
            ``[batch, seq_len, h_v, d_v]`` (when ``key`` is 4-D) or
            ``[batch, seq_len, h_v, n_h, d_v]`` (when ``key`` is 5-D), where
            ``h_v % h_k == 0`` (native GQA head sharing).
        g: Optional decay tensor ``[batch, seq_len, h_v]`` in ``query.dtype`` or
            ``float32`` (one decay per token per head, applied before the ``n_h`` updates).
            When ``a_log`` is ``None``, ``g`` is a precomputed non-positive log-decay
            (caller precondition: ``g <= 0``; pass ``None`` for plain DeltaNet / DeltaProduct).
            When ``a_log`` is provided, ``g`` is the raw decay projection ``a`` transformed
            in FP32 via ``-exp(a_log) * softplus(a + dt_bias)``.
        beta: Update gate tensor in ``query.dtype`` or ``float32`` with shape
            ``[batch, seq_len, h_v]`` (when ``key`` is 4-D) or
            ``[batch, seq_len, h_v, n_h]`` (when ``key`` is 5-D). When ``a_log`` is
            provided, ``beta`` is the raw update projection ``b`` transformed in FP32 via
            ``sigmoid(b)`` (or ``2 * sigmoid(b)`` when ``allow_neg_eigval=True``).
        a_log: Optional 1-D per-head log-decay multiplier ``[h_v]`` in ``float16``,
            ``bfloat16``, or ``float32``. Enables fused ``softplus_decay_gates`` inside
            ``gated_delta_net`` (also applied to ``pending_g``/``pending_beta``).
        dt_bias: Optional 1-D per-head softplus bias ``[h_v]`` in ``float16``,
            ``bfloat16``, or ``float32`` (requires ``a_log``).
        decay_lower_bound: Optional finite non-positive floor (``<= 0``) clamping the FP32
            log-decay via ``max(g, decay_lower_bound)`` (requires ``g``; also applied to
            ``pending_g``).
        allow_neg_eigval: When ``True``, doubles the FP32 update gate ``beta``
            (``2 * sigmoid(b)`` when ``a_log`` is provided, or ``2 * beta`` otherwise;
            also applied to ``pending_beta``) so Householder state transitions
            ``I - beta * k k^T`` span eigenvalues in ``(-1, 1)``. Defaults to ``False``.
        scale: Optional query scaling factor; defaults to ``d_k ** -0.5``.
        use_qk_l2norm: Whether to apply FP32 L2 normalization to ``query`` and ``key``
            (and ``pending_key``) prior to recurrence. When ``False``, callers must pass
            well-conditioned keys (e.g., pre-normalized with effective ``beta * ||k||_2^2 < 2``,
            where effective ``beta`` is doubled when ``allow_neg_eigval=True``) so
            the chunked WY triangular inverse remains stable.
        l2norm_eps: Non-negative epsilon for L2 normalization; defaults to ``1e-6``.
        norm: Optional output per-head :meth:`Norm.rms` specification fusing per-head
            output RMSNorm (matching :func:`~piper_kernels.ops.norm` semantics, including
            optional ``weight`` of shape ``[d_v]`` or ``[h_v, d_v]``, ``weight_offset``,
            and chained :meth:`Norm.gated` of shape ``[batch, seq_len, h_v, d_v]`` with
            arbitrary strides, ``gate_type``, and ``norm_before_gate``) before the final
            cast to ``query.dtype``.
        state: Optional caller-owned recurrent state ``[num_slots, h_v, d_k, d_v]`` in
            ``float32`` (recommended), ``bfloat16``, or ``float16`` with contiguous ``d_v``
            and non-overlapping slots. Mutated in place when ``commit=True`` or pending
            replay tensors are provided.
        state_indices: Optional 1-D ``int32`` slot mapping ``[batch]`` into ``state``
            and/or ``conv_state``; indices ``< 0`` or ``>= num_slots`` start from zero
            state and skip writeback. For mutating calls (``commit=True`` or ``pending_*``
            provided), valid in-range slot indices within a batch must be distinct (an
            unchecked caller precondition to avoid inference-time content scans or host
            readbacks; duplicate out-of-range guard slots are allowed). When ``None``,
            row ``b`` maps to slot ``b``.
        pending_key: Optional uncommitted draft keys matching ``key`` rank/tail
            (``[batch, pending_cap, h_k, d_k]`` or ``[batch, pending_cap, h_k, n_h, d_k]``).
        pending_value: Optional uncommitted draft values matching ``value`` rank/tail
            (``[batch, pending_cap, h_v, d_v]`` or ``[batch, pending_cap, h_v, n_h, d_v]``).
        pending_g: Optional uncommitted draft decay ``[batch, pending_cap, h_v]``
            (precomputed ``<= 0`` when ``a_log is None``, raw ``a`` when ``a_log`` is set;
            required iff ``g`` is not ``None`` when pending replay is provided).
        pending_beta: Optional uncommitted draft update gates matching ``beta`` rank/tail
            (``[batch, pending_cap, h_v]`` or ``[batch, pending_cap, h_v, n_h]``;
            precomputed when ``a_log is None``, raw ``b`` when ``a_log`` is set).
        pending_len: Optional 1-D ``int32`` accepted prefix token counts ``[batch]`` clamped to
            ``[0, pending_cap]``, replayed into ``state`` before evaluating ``query/key/value``.
        commit: When ``True`` (default), commit ``state`` (and ``conv_state``) through
            ``pending_*`` (if provided) and the current inputs. When ``False``, evaluate
            the current inputs read-only while committing only ``pending_*[:pending_len]``
            (leaving state untouched when ``pending_*`` is ``None``).
        conv_weight: Optional causal depthwise 1-D convolution weights of shape
            ``[channels, kernel_size]`` or ``[channels, 1, kernel_size]`` where
            ``channels = (1 + n_h) * h_k * d_k + n_h * h_v * d_v`` ordered
            ``[Q (h_k, d_k), K (h_k, n_h, d_k), V (h_v, n_h, d_v)]``. Runs ring-mode
            ``causal_conv1d`` (zero-copy when Q/K/V slice one contiguous projection buffer)
            before recurrent decode/verify or chunked prefill. Can be combined with
            ``pending_*`` (where ``pending_*`` stores already-convolved keys/values and raw
            gates).
        conv_bias: Optional 1-D bias ``[channels]`` for fused ``causal_conv1d``
            (requires ``conv_weight``).
        conv_state: Optional caller-owned circular ring buffer of shape
            ``[num_slots, ring_size, channels]`` in ``query.dtype`` with
            ``ring_size >= (kernel_size - 1) * conv_dilation + 1`` (e.g., ``ring_size=4``
            for ``kernel_size=4, conv_dilation=1``). Requires ``conv_weight`` and
            ``conv_state_pos``; mutated in place when ``commit=True`` or
            ``update_pending=True`` and ``state_len > 0``.
        conv_state_pos: Optional read-only 1-D ``int32`` ring cursor ``[batch]`` (token
            position modulo ``ring_size`` before this step; requires ``conv_state``). When
            ``commit=True`` (or ``update_pending=True``) and
            ``ring_size >= state_len + seq_len``, all ``seq_len`` raw tokens are written into
            disjoint free ring slots ``(pos .. pos + seq_len - 1)`` without overwriting prior
            history. Never mutated by ``gated_delta_net``, enabling single-graph CUDA/HIP
            Graph decode/verify replay with zero cross-CTA races.
        conv_dilation: Positive integer tap spacing for fused ``causal_conv1d``;
            defaults to ``1``.
        conv_activation: Activation applied after fused ``causal_conv1d`` (``"silu"``
            or ``None``; defaults to ``"silu"``).
        update_pending: When ``True`` (requires ``commit=False`` and ``pending_*`` with
            ``pending_cap >= seq_len``), overwrites ``pending_key[:, :seq_len]`` and
            ``pending_value[:, :seq_len]`` with post-conv keys/values (or raw keys/values if
            ``conv_weight is None``) and ``pending_g[:, :seq_len]`` /
            ``pending_beta[:, :seq_len]`` with raw ``g`` / ``beta`` after replaying the prior
            pending prefix. Also commits all ``seq_len`` raw tokens into disjoint
            ``conv_state`` ring slots when ``conv_state`` is provided (requiring
            ``ring_size >= state_len + seq_len`` when ``state_len > 0``).
        workspace_bytes: Optional positive soft byte cap on ephemeral per-window scratch
            buffers during GPU chunked prefill (``seq_len >= 20``, ``d_k <= 128``); defaults
            to 512 MiB. Sequences whose chunked WY (and optional fused conv1d / unfused
            output norm) scratch exceeds ``workspace_bytes`` execute in balanced 64-token
            aligned time windows carrying FP32 recurrent state across windows with identical
            numerics. Always allocates at least one aligned 64-token window; excludes caller
            inputs and the returned output tensor.

    Returns:
        Output activations of shape ``[batch, seq_len, h_v, d_v]`` in ``query.dtype``.
        Accumulates state transitions in FP32 and never issues host readbacks. On GPU
        chunked prefill (``seq_len >= 20``, ``d_k <= 128``), intermediate chunk states
        cast to ``query.dtype`` for tensor-core matmuls; use ``bfloat16`` or ``float32``
        inputs when FP32 state entries may exceed ``float16`` range.
    """
    resolved_norm = (
        None
        if norm is None
        else validate_norm_instance(norm, operator="gated_delta_net", allowed_names=("rms",))
    )
    norm_weight = None if resolved_norm is None else resolved_norm._weight
    norm_eps = None if resolved_norm is None else resolved_norm._eps_value
    norm_weight_offset = None if resolved_norm is None else resolved_norm._weight_offset_value
    norm_gate = None if resolved_norm is None else resolved_norm._gate
    norm_gate_type: NormGateType = "silu" if resolved_norm is None else resolved_norm._gate_type
    norm_before_gate = True if resolved_norm is None else resolved_norm._norm_before_gate
    args = GdnOpArgs(
        query=query,
        key=key,
        value=value,
        g=g,
        beta=beta,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        l2norm_eps=l2norm_eps,
        state=state,
        state_indices=state_indices,
        pending_key=pending_key,
        pending_value=pending_value,
        pending_g=pending_g,
        pending_beta=pending_beta,
        pending_len=pending_len,
        commit=commit,
        a_log=a_log,
        dt_bias=dt_bias,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
        norm_gate=norm_gate,
        norm_gate_type=norm_gate_type,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        conv_dilation=conv_dilation,
        conv_activation=conv_activation,
        update_pending=update_pending,
        norm_before_gate=norm_before_gate,
        decay_lower_bound=decay_lower_bound,
        allow_neg_eigval=allow_neg_eigval,
        workspace_bytes=workspace_bytes,
    )
    validated, tensors, _ = _validate_gdn_call(args)
    op_args = args._replace(
        scale=validated.scale,
        l2norm_eps=validated.l2norm_eps,
        norm_eps=validated.norm_eps,
        norm_weight_offset=validated.norm_weight_offset,
        decay_lower_bound=validated.decay_lower_bound,
    )
    has_mutated = any(
        t is not None
        for t in (state, conv_state, pending_key, pending_value, pending_g, pending_beta)
    )
    target_checked = (
        has_mutated and query.device.type == "cuda" and not is_fake_or_compiling(tensors)
    )
    if target_checked:
        # Validate target before ADInplaceOrView bumps mutated state ._version on unsupported GPUs.
        require_supported_recurrent_target(query.device, operator="gated_delta_net")
    with _PREVALIDATED_GDN.bind(tensors, (validated, target_checked)):
        return torch.ops.piper_kernels.gated_delta_net.default(*op_args)


def softplus_decay_gates(
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
    *,
    decay_lower_bound: float | None = None,
    allow_neg_eigval: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 Gated DeltaNet / Mamba decay and update gates in a single fused launch.

    Computes ``g = -exp(a_log) * softplus(a + dt_bias)`` (overflow-safe threshold ``20.0``,
    optionally floored via ``max(g, decay_lower_bound)``) and ``beta = sigmoid(b)`` (or
    ``2 * sigmoid(b)`` when ``allow_neg_eigval=True``) in ``float32`` across arbitrary
    ``[..., num_heads]`` shapes and strided slices (including zero-copy views of packed
    ``in_proj_ab`` projections). Runs a single Triton kernel on supported GPUs (eager, CUDA
    Graph, and ``torch.compile``), with GPU PyTorch fallback for autograd and non-Triton
    layouts.
    """
    resolved_lower_bound = validate_softplus_decay_gates(
        a,
        b,
        a_log,
        dt_bias,
        decay_lower_bound=decay_lower_bound,
        allow_neg_eigval=allow_neg_eigval,
    )
    all_tensors = tuple(t for t in (a, b, a_log, dt_bias) if t is not None)
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors)
    require_supported_recurrent_device(a.device, operator="softplus_decay_gates")
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and in_fake_mode(all_tensors)
    if a.device.type == "cuda" and not is_compiling and not is_standalone_fake and not needs_grad:
        require_supported_recurrent_target(a.device, operator="softplus_decay_gates")
    if (a.device.type == "meta" or a.numel() == 0) and not needs_grad:
        return (
            torch.empty(a.shape, dtype=torch.float32, device=a.device),
            torch.empty(b.shape, dtype=torch.float32, device=b.device),
        )

    num_heads = a.shape[-1]
    triton_ok = (
        (a.device.type == "cuda")
        and (not needs_grad)
        and (not is_standalone_fake)
        and (not isinstance(num_heads, torch.SymInt))
    )
    if triton_ok and not is_compiling:
        triton_ok = not any(t.is_neg() or t.is_conj() for t in all_tensors)
    if triton_ok:
        if is_compiling:
            a = torch.resolve_neg(torch.resolve_conj(a))
            b = torch.resolve_neg(torch.resolve_conj(b))
            a_log = torch.resolve_neg(torch.resolve_conj(a_log))
            if dt_bias is not None:
                dt_bias = torch.resolve_neg(torch.resolve_conj(dt_bias))
        if dispatch.can_launch_softplus_decay_gates(a, b):
            return dispatch.launch_softplus_decay_gates(
                a,
                b,
                a_log,
                dt_bias,
                decay_lower_bound=resolved_lower_bound,
                allow_neg_eigval=allow_neg_eigval,
            )

    return softplus_decay_gates_reference(
        a,
        b,
        a_log,
        dt_bias,
        decay_lower_bound=resolved_lower_bound,
        allow_neg_eigval=allow_neg_eigval,
    )


__all__ = [
    "causal_conv1d",
    "gated_delta_net",
    "softplus_decay_gates",
]
