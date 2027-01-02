"""Composable windowed eager and unchunked dispatch for ``projected_gated_delta_net``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from piper_kernels._input_activations import PreparedActivation, slice_prepared_seq
from piper_kernels._norm import Norm, apply_grouped_norm, collapse_2d_row_stride, slice_seq_norm
from piper_kernels._residual import (
    ResidualAdd,
    apply_optional_residual,
    build_chunk_fused_residuals,
    slice_seq_residual,
)
from piper_kernels._validation import (
    DEFAULT_WORKSPACE_BYTES,
    INT64_MAX,
    autocast_disabled,
    balance_chunk_size,
    is_aligned_inplace_pair,
    is_static_int,
    is_unfused_linear_inputs,
    resolve_neg_conj,
)
from piper_kernels.ops._linear import dispatch as linear_dispatch
from piper_kernels.ops._linear.ops import linear_projections, prepare_input
from piper_kernels.ops._recurrent.contracts import (
    GDN_CHUNK_MAX_DK,
    GDN_CHUNK_MIN_SEQ_LEN,
    GDN_CHUNK_SIZE,
)
from piper_kernels.ops._recurrent.dispatch import (
    commit_causal_conv1d_state,
    gdn_wy_bytes_per_block,
    launch_causal_conv1d,
    launch_gated_delta_net,
    transfer_gdn_state_slots,
)
from piper_kernels.ops._recurrent.ops import gated_delta_net
from piper_kernels.ops._recurrent.reference import update_gdn_pending_buffers
from piper_kernels.weights._dispatch import QuantizedWeight

from .validation import ProjectedGdnPlan


def _canonical_bias(weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor | None:
    if bias is None:
        return None
    resolved = resolve_neg_conj(bias)
    if isinstance(weight, QuantizedWeight):
        return resolved if resolved.is_contiguous() else resolved.contiguous()
    return resolved if resolved.dtype is weight.dtype else resolved.to(dtype=weight.dtype)


def _projection_spec(
    weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    resolved = _canonical_bias(weight, bias)
    return weight if resolved is None else (weight, resolved)


def _apply_input_mask(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    resolved = resolve_neg_conj(mask)
    m = resolved.unsqueeze(-1) if resolved.ndim == 2 else resolved
    if m.dtype is torch.bool:
        return torch.where(m, x, x.new_zeros(()))
    return x * m.to(dtype=x.dtype)


def _slice_out_norm_gate(out_norm: Norm, start: int, stop: int) -> Norm:
    if out_norm._gate is None or (start == 0 and stop == out_norm._gate.shape[1]):
        return out_norm
    return out_norm._with_gate(out_norm._gate[:, start:stop])


def _can_use_windowed(plan: ProjectedGdnPlan) -> bool:
    if (
        plan.is_meta_or_fake
        or torch.compiler.is_compiling()
        or not is_static_int(plan.batch)
        or not is_static_int(plan.seq_len)
        or not is_static_int(plan.in_features)
        or not is_static_int(plan.out_features)
        or (plan.workspace_bytes is not None and not is_static_int(plan.workspace_bytes))
    ):
        return False
    st = plan.state
    has_state = st.state is not None and st.state.shape[0] > 0
    has_pending = st.pending_key is not None and st.pending_key.shape[1] > 0
    return (
        plan.batch > 0
        and plan.seq_len >= GDN_CHUNK_MIN_SEQ_LEN
        and plan.head_k_dim <= GDN_CHUNK_MAX_DK
        and not (has_pending and has_state and st.state_indices is not None)
    )


def _select_window_tokens(plan: ProjectedGdnPlan, *, unfused: bool) -> int:
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_len, int)
    assert isinstance(plan.in_features, int)
    b, h = plan.batch, plan.in_features
    h_k, d_k, h_v, d_v, n_h = (
        plan.num_k_heads,
        plan.head_k_dim,
        plan.num_v_heads,
        plan.head_v_dim,
        plan.num_steps,
    )
    qkv_dim = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
    v_dim, elem = h_v * d_v, plan.dtype.itemsize
    toks = b * GDN_CHUNK_SIZE
    w = plan.weights
    has_a, has_z = w.a is not None, w.z is not None
    has_quant_in = (not unfused) and any(
        isinstance(wt, QuantizedWeight) for wt in (w.qkv, w.z, w.a, w.b) if wt is not None
    )
    proj_out = toks * (
        qkv_dim * elem
        + (v_dim * elem if has_z else 0)
        + (h_v * elem if has_a else 0)
        + n_h * h_v * (elem + (0 if has_a else 4))
    )
    in_phase = proj_out + (
        0
        if plan.prepared is not None
        else (
            (toks * (h + 4) if has_quant_in else 0)
            + (
                toks * h * elem
                if (plan.input_norm is not None or plan.input_mask is not None or b > 1)
                else 0
            )
        )
    )
    conv_phase = proj_out + (toks * qkv_dim * elem if plan.conv.weight_2d is not None else 0)
    wy_bytes = gdn_wy_bytes_per_block(
        batch=b, h_k=h_k, d_k=d_k, h_v=h_v, d_v=d_v, n_h=n_h, elem_bytes=elem, has_g=has_a
    )
    unfused_norm = toks * v_dim * 4 if (plan.out_norm is not None and d_v > 128) else 0
    gdn_phase = proj_out + toks * v_dim * elem + wy_bytes + unfused_norm
    o_is_quant = (not unfused) and isinstance(w.o, QuantizedWeight)
    o_phase = toks * (
        v_dim * elem * (2 if (plan.out_norm is None and has_z) else 1)
        + (v_dim + 4 if o_is_quant else 0)
    )
    bytes_per_block = max(in_phase, conv_phase, gdn_phase, o_phase)
    budget = DEFAULT_WORKSPACE_BYTES if plan.workspace_bytes is None else plan.workspace_bytes
    max_blocks = max(1, budget // max(1, bytes_per_block))
    return balance_chunk_size(plan.seq_len, max_blocks * GDN_CHUNK_SIZE, alignment=GDN_CHUNK_SIZE)


def _project_inputs(
    source: torch.Tensor | PreparedActivation,
    plan: ProjectedGdnPlan,
    *,
    input_norm: Norm | None,
    input_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    w = plan.weights
    specs: list[torch.Tensor | tuple[torch.Tensor, torch.Tensor]] = [
        _projection_spec(w.qkv, w.qkv_bias)
    ]
    if w.z is not None:
        specs.append(_projection_spec(w.z, w.z_bias))
    if w.a is not None:
        specs.append(_projection_spec(w.a, w.a_bias))
    specs.append(_projection_spec(w.b, w.b_bias))

    if isinstance(source, PreparedActivation):
        projs = iter(linear_projections(source, specs))
    elif input_mask is not None:
        src = resolve_neg_conj(source)
        if input_norm is not None:
            src = apply_grouped_norm(src, input_norm, grouped_in_row=plan.input_norm_grouped_in_row)
        projs = iter(linear_projections(_apply_input_mask(src, input_mask), specs))
    else:
        src = source
        if input_norm is not None and any(
            isinstance(wt, QuantizedWeight) for wt in (w.qkv, w.z, w.a, w.b) if wt is not None
        ):
            src = resolve_neg_conj(src)
            if collapse_2d_row_stride(src) is None:
                src = src.contiguous()
        projs = iter(linear_projections(src, specs, norm=input_norm))

    qkv = next(projs)
    z = next(projs) if w.z is not None else None
    a = next(projs) if w.a is not None else None
    b = next(projs)
    return qkv, z, a, b


def _split_qkv_beta(
    qkv: torch.Tensor, b_proj: torch.Tensor, plan: ProjectedGdnPlan
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq_len = qkv.shape[0], qkv.shape[1]
    h_k, d_k = plan.num_k_heads, plan.head_k_dim
    h_v, d_v, n_h = plan.num_v_heads, plan.head_v_dim, plan.num_steps
    q_dim, k_dim = h_k * d_k, h_k * n_h * d_k
    is_5d = n_h > 1
    query = qkv[:, :, :q_dim].view(batch, seq_len, h_k, d_k)
    key = (
        qkv[:, :, q_dim : q_dim + k_dim].view(batch, seq_len, h_k, n_h, d_k)
        if is_5d
        else qkv[:, :, q_dim : q_dim + k_dim].view(batch, seq_len, h_k, d_k)
    )
    value = (
        qkv[:, :, q_dim + k_dim :].view(batch, seq_len, h_v, n_h, d_v)
        if is_5d
        else qkv[:, :, q_dim + k_dim :].view(batch, seq_len, h_v, d_v)
    )
    raw_beta = b_proj if plan.weights.a is not None else torch.sigmoid(b_proj.float())
    beta = raw_beta.view(batch, seq_len, h_v, n_h) if is_5d else raw_beta
    return query, key, value, beta


@dataclass(slots=True)
class _ConvCarry:
    """Tiny ``[B, state_len + 1, qkv_dim]`` ring carry for multi-window causal conv1d."""

    state_len: int
    ring_buf: torch.Tensor | None
    ring_pos: torch.Tensor | None
    commit_user: bool
    per_window_commit: bool

    @classmethod
    def create(cls, plan: ProjectedGdnPlan) -> _ConvCarry | None:
        conv = plan.conv
        if conv.weight_2d is None:
            return None
        assert isinstance(plan.batch, int)
        assert isinstance(plan.seq_len, int)
        state_len = (conv.weight_2d.shape[1] - 1) * conv.dilation
        if state_len == 0:
            return cls(0, None, None, False, False)
        qkv_dim = conv.weight_2d.shape[0]
        batch, device = plan.batch, plan.device
        ring_buf = torch.zeros((batch, state_len + 1, qkv_dim), dtype=plan.dtype, device=device)
        ring_pos = torch.zeros((batch,), dtype=torch.int32, device=device)
        has_user_conv = conv.state is not None and conv.state.shape[0] > 0
        if has_user_conv:
            assert conv.state is not None
            assert conv.state_pos is not None
            ring_size = conv.state.shape[1]
            offsets = torch.arange(-state_len, 0, device=device, dtype=torch.int64)
            t_idx = (conv.state_pos.to(torch.int64)[:, None] + offsets[None, :]) % ring_size
            if plan.state.state_indices is None:
                slots = torch.arange(batch, device=device, dtype=torch.int64)[:, None]
                ring_buf[:, 1:].copy_(conv.state[slots, t_idx])
            else:
                idx64 = plan.state.state_indices.to(torch.int64)
                valid = (idx64 >= 0) & (idx64 < conv.state.shape[0])
                safe = idx64.clamp(0, conv.state.shape[0] - 1)[:, None]
                ring_buf[:, 1:].copy_(torch.where(valid[:, None, None], conv.state[safe, t_idx], 0))
        commit_user = has_user_conv and (plan.state.commit or plan.state.update_pending)
        per_window = (
            commit_user
            and conv.state is not None
            and plan.seq_len <= conv.state.shape[1] - state_len
        )
        return cls(state_len, ring_buf, ring_pos, commit_user, per_window)

    def step(self, qkv_raw: torch.Tensor, plan: ProjectedGdnPlan, *, start: int) -> torch.Tensor:
        conv = plan.conv
        assert conv.weight_2d is not None
        if self.state_len == 0:
            return launch_causal_conv1d(
                qkv_raw,
                conv.weight_2d,
                conv.bias,
                dilation=conv.dilation,
                activation=conv.activation,
                conv_state=None,
                conv_state_pos=None,
                state_indices=None,
                commit=False,
            )
        assert self.ring_buf is not None
        assert self.ring_pos is not None
        out = launch_causal_conv1d(
            qkv_raw,
            conv.weight_2d,
            conv.bias,
            dilation=conv.dilation,
            activation=conv.activation,
            conv_state=self.ring_buf,
            conv_state_pos=self.ring_pos,
            state_indices=None,
            commit=True,
        )
        self.ring_pos = (self.ring_pos + qkv_raw.shape[1]) % (self.state_len + 1)
        if self.per_window_commit:
            assert conv.state is not None
            assert conv.state_pos is not None
            commit_causal_conv1d_state(
                qkv_raw,
                state_len=self.state_len,
                conv_state=conv.state,
                conv_state_pos=conv.state_pos,
                state_indices=plan.state.state_indices,
                ring_offset=start,
            )
        return out

    def finish(self, plan: ProjectedGdnPlan) -> None:
        if not self.commit_user:
            return
        conv = plan.conv
        assert conv.state is not None
        assert conv.state_pos is not None
        if not self.per_window_commit:
            assert isinstance(plan.batch, int)
            assert isinstance(plan.seq_len, int)
            assert self.ring_buf is not None
            assert self.ring_pos is not None
            k_write = min(plan.seq_len, self.state_len)
            tail_off = torch.arange(-k_write, 0, device=plan.device, dtype=torch.int64)
            tail_t = (self.ring_pos.to(torch.int64)[:, None] + tail_off[None, :]) % (
                self.state_len + 1
            )
            rows_b = torch.arange(plan.batch, device=plan.device, dtype=torch.int64)[:, None]
            tail_x = self.ring_buf[rows_b, tail_t].contiguous()
            commit_causal_conv1d_state(
                tail_x,
                state_len=self.state_len,
                conv_state=conv.state,
                conv_state_pos=conv.state_pos,
                state_indices=plan.state.state_indices,
                ring_offset=plan.seq_len - k_write,
            )
        torch.autograd.graph.increment_version(conv.state)


def _init_multi_window_state(plan: ProjectedGdnPlan) -> torch.Tensor:
    assert isinstance(plan.batch, int)
    batch, h_k, d_k, h_v, d_v, n_h = (
        plan.batch,
        plan.num_k_heads,
        plan.head_k_dim,
        plan.num_v_heads,
        plan.head_v_dim,
        plan.num_steps,
    )
    device, dtype, st = plan.device, plan.dtype, plan.state
    has_user_state = st.state is not None and st.state.shape[0] > 0
    has_pending = st.pending_key is not None and st.pending_key.shape[1] > 0

    def _replay_into(target_state: torch.Tensor) -> None:
        is_5d = n_h > 1
        dq = torch.empty((batch, 0, h_k, d_k), dtype=dtype, device=device)
        dk = torch.empty(
            (batch, 0, h_k, n_h, d_k) if is_5d else (batch, 0, h_k, d_k), dtype=dtype, device=device
        )
        dv = torch.empty(
            (batch, 0, h_v, n_h, d_v) if is_5d else (batch, 0, h_v, d_v), dtype=dtype, device=device
        )
        dg = (
            torch.empty((batch, 0, h_v), dtype=dtype, device=device)
            if plan.weights.a is not None
            else None
        )
        db = torch.empty(
            (batch, 0, h_v, n_h) if is_5d else (batch, 0, h_v), dtype=dtype, device=device
        )
        launch_gated_delta_net(
            dq,
            dk,
            dv,
            dg,
            db,
            a_log=plan.a_log,
            dt_bias=plan.dt_bias,
            decay_lower_bound=plan.decay_lower_bound,
            allow_neg_eigval=plan.allow_neg_eigval,
            scale=plan.scale,
            use_qk_l2norm=plan.use_qk_l2norm,
            l2norm_eps=plan.l2norm_eps,
            norm=None,
            state=target_state,
            state_indices=None,
            pending_key=st.pending_key,
            pending_value=st.pending_value,
            pending_g=st.pending_g,
            pending_beta=st.pending_beta,
            pending_len=st.pending_len,
            commit=True,
            update_pending=False,
        )

    if has_user_state:
        assert st.state is not None
        if has_pending:
            _replay_into(st.state)
            torch.autograd.graph.increment_version(st.state)
        carry_state = torch.empty((batch, h_v, d_k, d_v), dtype=torch.float32, device=device)
        transfer_gdn_state_slots(carry_state, st.state, st.state_indices, to_carry=True)
        return carry_state
    carry_state = torch.zeros((batch, h_v, d_k, d_v), dtype=torch.float32, device=device)
    if has_pending:
        _replay_into(carry_state)
    return carry_state


def _finalize_window_output(
    gdn_out_win: torch.Tensor,
    target_slice: torch.Tensor,
    plan: ProjectedGdnPlan,
    o_bias: torch.Tensor | None,
    *,
    start: int,
    stop: int,
    win_z: torch.Tensor | None,
    unfused: bool,
) -> None:
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_len, int)
    assert isinstance(plan.out_features, int)
    batch, win_len = plan.batch, stop - start
    v_dim = plan.num_v_heads * plan.head_v_dim
    res = plan.residual
    chunk_res, chunk_res_gate, chunk_res_idx = slice_seq_residual(
        res.residual,
        res.gate,
        res.gate_indices,
        batch=batch,
        seq_len=plan.seq_len,
        start=start,
        stop=stop,
    )

    def _finalize_fallback() -> None:
        merged = gdn_out_win.reshape(batch, win_len, v_dim)
        o_spec = _projection_spec(plan.weights.o, o_bias)
        if plan.out_norm is None and win_z is not None:
            (proj,) = linear_projections(
                merged, [o_spec], input_gate=win_z, input_gate_type=plan.out_gate_type
            )
        else:
            (proj,) = linear_projections(merged, [o_spec])
        apply_optional_residual(
            proj,
            residual=chunk_res,
            residual_gate=chunk_res_gate,
            residual_gate_indices=chunk_res_idx,
            python_indexing=res.python_indexing,
            out=target_slice,
        )

    if unfused:
        _finalize_fallback()
        return

    needs_per_batch_gate = (
        res.residual is not None
        and batch > 1
        and res.gate is not None
        and res.gate_indices is None
        and (
            (res.gate.ndim == 3 and res.gate.shape[0] == 1 and res.gate.shape[1] != 1)
            or (res.gate.ndim == 2 and res.gate.shape[0] != 1)
        )
    )
    single_flat = (
        target_slice.is_contiguous() and gdn_out_win.is_contiguous() and not needs_per_batch_gate
    )
    slices: Sequence[tuple[int | None, torch.Tensor, torch.Tensor]] = (
        ((None, gdn_out_win.view(batch * win_len, v_dim), target_slice),)
        if single_flat
        else tuple((b, gdn_out_win[b].view(win_len, v_dim), target_slice[b]) for b in range(batch))
    )

    if chunk_res is None and any(not tv.is_contiguous() for _, _, tv in slices):
        _finalize_fallback()
        return

    fused_adds: Sequence[ResidualAdd | None] | None = (
        (None,) * len(slices)
        if chunk_res is None
        else build_chunk_fused_residuals(
            slices,
            batch=batch,
            seq_chunk=win_len,
            out_features=plan.out_features,
            dtype=plan.dtype,
            gate=chunk_res_gate,
            gate_indices=chunk_res_idx,
            python_indexing=res.python_indexing,
        )
    )
    if fused_adds is None:
        _finalize_fallback()
        return

    pure_z = win_z if plan.out_norm is None else None
    o_is_quantized = isinstance(plan.weights.o, QuantizedWeight)
    for (batch_idx, merged_2d, target_view), fused in zip(slices, fused_adds, strict=True):
        if fused is not None:
            assert chunk_res is not None
            res_view = chunk_res if batch_idx is None else chunk_res[batch_idx]
            if not is_aligned_inplace_pair(target_view, res_view):
                target_view.copy_(res_view)
        z_2d = (
            None
            if pure_z is None
            else (pure_z.view(batch * win_len, v_dim) if batch_idx is None else pure_z[batch_idx])
        )
        rows = merged_2d.shape[0]
        prep_o = (
            prepare_input(
                merged_2d, plan.weights.o, input_gate=z_2d, input_gate_type=plan.out_gate_type
            )
            if (o_is_quantized or z_2d is not None)
            else PreparedActivation(
                format="unquantized",
                data=merged_2d,
                logical_dtype=plan.dtype,
                leading_shape=(rows,),
                in_features=v_dim,
            )
        )
        linear_dispatch.execute_validated_linear_prepared(
            prep_o,
            plan.weights.o,
            o_bias,
            out=None if fused is not None else target_view.view(rows, plan.out_features),
            residual_add=fused,
        )


def _slice_window_source(
    plan: ProjectedGdnPlan, *, multi_window: bool, start: int, stop: int
) -> tuple[torch.Tensor | PreparedActivation, Norm | None, torch.Tensor | None]:
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_len, int)
    win_mask = None if plan.input_mask is None else plan.input_mask[:, start:stop]
    if plan.prepared is not None:
        src: torch.Tensor | PreparedActivation = (
            plan.prepared if not multi_window else slice_prepared_seq(plan.prepared, start, stop)
        )
        return src, None, win_mask
    assert isinstance(plan.source, torch.Tensor)
    win_src = plan.source if not multi_window else plan.source[:, start:stop]
    win_in_norm = (
        None
        if plan.input_norm is None
        else slice_seq_norm(
            plan.input_norm, batch=plan.batch, seq_len=plan.seq_len, start=start, stop=stop
        )
    )
    return win_src, win_in_norm, win_mask


def _finish_windowed_states(
    plan: ProjectedGdnPlan,
    *,
    multi_window: bool,
    carry_state: torch.Tensor | None,
    conv_carry: _ConvCarry | None,
) -> None:
    st, conv = plan.state, plan.conv
    has_user_state = st.state is not None and st.state.shape[0] > 0
    has_pending = st.pending_key is not None and st.pending_key.shape[1] > 0
    if multi_window:
        if has_user_state and st.commit:
            assert carry_state is not None
            assert st.state is not None
            transfer_gdn_state_slots(carry_state, st.state, st.state_indices, to_carry=False)
            torch.autograd.graph.increment_version(st.state)
        if conv_carry is not None:
            conv_carry.finish(plan)
        return
    if has_user_state and (st.commit or has_pending):
        assert st.state is not None
        torch.autograd.graph.increment_version(st.state)
    if (
        conv.weight_2d is not None
        and conv.state is not None
        and conv.state.shape[0] > 0
        and (conv.weight_2d.shape[1] - 1) * conv.dilation > 0
        and (st.commit or st.update_pending)
    ):
        torch.autograd.graph.increment_version(conv.state)


def _dispatch_windowed(plan: ProjectedGdnPlan) -> torch.Tensor:
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_len, int)
    assert isinstance(plan.out_features, int)
    batch, seq_len = plan.batch, plan.seq_len
    h_v, d_v = plan.num_v_heads, plan.head_v_dim
    st, conv, res = plan.state, plan.conv, plan.residual
    unfused = is_unfused_linear_inputs()

    window_tokens = _select_window_tokens(plan, unfused=unfused)
    multi_window = seq_len > window_tokens
    o_bias = _canonical_bias(plan.weights.o, plan.weights.o_bias)
    target = (
        res.out
        if (res.out is not None and not res.out_aliases_operand)
        else torch.empty((batch, seq_len, plan.out_features), dtype=plan.dtype, device=plan.device)
    )

    carry_state = _init_multi_window_state(plan) if multi_window else None
    conv_carry = _ConvCarry.create(plan) if multi_window else None
    has_pending = st.pending_key is not None and st.pending_key.shape[1] > 0

    for start in range(0, seq_len, window_tokens):
        stop = min(start + window_tokens, seq_len)
        win_len = stop - start
        win_src, win_in_norm, win_mask = _slice_window_source(
            plan, multi_window=multi_window, start=start, stop=stop
        )
        qkv, z_win, a_win, b_win = _project_inputs(
            win_src, plan, input_norm=win_in_norm, input_mask=win_mask
        )

        if conv_carry is not None:
            qkv_conv = conv_carry.step(qkv, plan, start=start)
            del qkv
        elif conv.weight_2d is not None:
            qkv_conv = launch_causal_conv1d(
                qkv,
                conv.weight_2d,
                conv.bias,
                dilation=conv.dilation,
                activation=conv.activation,
                conv_state=conv.state,
                conv_state_pos=conv.state_pos,
                state_indices=st.state_indices,
                commit=st.commit or st.update_pending,
            )
            del qkv
        else:
            qkv_conv = qkv

        win_q, win_k, win_v, win_beta = _split_qkv_beta(qkv_conv, b_win, plan)
        del b_win
        win_out_norm = (
            None
            if plan.out_norm is None
            else (
                plan.out_norm.gated(
                    z_win.view(batch, win_len, h_v, d_v),
                    gate_type=plan.out_gate_type,
                    norm_before_gate=plan.out_norm_before_gate,
                )
                if z_win is not None
                else _slice_out_norm_gate(plan.out_norm, start, stop)
            )
        )
        gdn_out = launch_gated_delta_net(
            win_q,
            win_k,
            win_v,
            a_win,
            win_beta,
            a_log=plan.a_log,
            dt_bias=plan.dt_bias,
            decay_lower_bound=plan.decay_lower_bound,
            allow_neg_eigval=plan.allow_neg_eigval,
            scale=plan.scale,
            use_qk_l2norm=plan.use_qk_l2norm,
            l2norm_eps=plan.l2norm_eps,
            norm=win_out_norm,
            state=carry_state if multi_window else st.state,
            state_indices=None if multi_window else st.state_indices,
            pending_key=None if multi_window else st.pending_key,
            pending_value=None if multi_window else st.pending_value,
            pending_g=None if multi_window else st.pending_g,
            pending_beta=None if multi_window else st.pending_beta,
            pending_len=None if multi_window else st.pending_len,
            commit=True if multi_window else st.commit,
            update_pending=False if multi_window else st.update_pending,
            workspace_bytes=INT64_MAX,
        )
        if multi_window and st.update_pending and has_pending:
            assert st.pending_key is not None
            assert st.pending_value is not None
            assert st.pending_beta is not None
            update_gdn_pending_buffers(
                st.pending_key[:, start:stop],
                st.pending_value[:, start:stop],
                None if st.pending_g is None else st.pending_g[:, start:stop],
                st.pending_beta[:, start:stop],
                win_k,
                win_v,
                a_win,
                win_beta,
                win_len,
            )
        del qkv_conv, win_q, win_k, win_v, a_win, win_beta
        if plan.out_norm is not None:
            z_win = None
        _finalize_window_output(
            gdn_out,
            target[:, start:stop],
            plan,
            o_bias,
            start=start,
            stop=stop,
            win_z=z_win,
            unfused=unfused,
        )
        del gdn_out, z_win

    _finish_windowed_states(
        plan, multi_window=multi_window, carry_state=carry_state, conv_carry=conv_carry
    )
    if res.out is not None:
        if res.out_aliases_operand:
            res.out.copy_(target)
        return res.out
    return target


def _bump_eager_unchunked_versions(plan: ProjectedGdnPlan) -> None:
    st, conv = plan.state, plan.conv
    if not (isinstance(plan.batch, int) and plan.batch > 0):
        return
    nonempty_seq = isinstance(plan.seq_len, int) and plan.seq_len > 0
    has_user_state = st.state is not None and st.state.shape[0] > 0
    has_pending = st.pending_key is not None and st.pending_key.shape[1] > 0
    if has_user_state and ((st.commit and nonempty_seq) or has_pending):
        assert st.state is not None
        torch.autograd.graph.increment_version(st.state)
    if (
        nonempty_seq
        and conv.weight_2d is not None
        and conv.state is not None
        and conv.state.shape[0] > 0
        and (conv.weight_2d.shape[1] - 1) * conv.dilation > 0
        and (st.commit or st.update_pending)
    ):
        torch.autograd.graph.increment_version(conv.state)
    if nonempty_seq and st.update_pending and has_pending:
        for p in (st.pending_key, st.pending_value, st.pending_g, st.pending_beta):
            if p is not None:
                torch.autograd.graph.increment_version(p)


def _dispatch_unchunked(plan: ProjectedGdnPlan) -> torch.Tensor:
    """Composable path for decode/verify, ``torch.compile``, ``meta``, and ``FakeTensor``."""
    batch, seq_len = plan.batch, plan.seq_len
    h_v, d_v = plan.num_v_heads, plan.head_v_dim
    st, conv, res = plan.state, plan.conv, plan.residual

    qkv, z_proj, a_proj, b_proj = _project_inputs(
        plan.source, plan, input_norm=plan.input_norm, input_mask=plan.input_mask
    )
    query, key, value, beta = _split_qkv_beta(qkv, b_proj, plan)
    gdn_norm = (
        plan.out_norm.gated(
            z_proj.view(batch, seq_len, h_v, d_v),
            gate_type=plan.out_gate_type,
            norm_before_gate=plan.out_norm_before_gate,
        )
        if (plan.out_norm is not None and z_proj is not None)
        else plan.out_norm
    )
    gdn_kwargs = {
        "a_log": plan.a_log,
        "dt_bias": plan.dt_bias,
        "decay_lower_bound": plan.decay_lower_bound,
        "allow_neg_eigval": plan.allow_neg_eigval,
        "scale": plan.scale,
        "use_qk_l2norm": plan.use_qk_l2norm,
        "l2norm_eps": plan.l2norm_eps,
        "norm": gdn_norm,
        "state": st.state,
        "state_indices": st.state_indices,
        "pending_key": st.pending_key,
        "pending_value": st.pending_value,
        "pending_g": st.pending_g,
        "pending_beta": st.pending_beta,
        "pending_len": st.pending_len,
        "commit": st.commit,
        "conv_weight": conv.weight_2d,
        "conv_bias": conv.bias,
        "conv_state": conv.state,
        "conv_state_pos": conv.state_pos,
        "conv_dilation": conv.dilation,
        "conv_activation": conv.activation,
        "update_pending": st.update_pending,
        "workspace_bytes": plan.workspace_bytes,
    }
    if not plan.is_meta_or_fake and not torch.compiler.is_compiling():
        gdn_out = launch_gated_delta_net(query, key, value, a_proj, beta, **gdn_kwargs)
        _bump_eager_unchunked_versions(plan)
    else:
        gdn_out = gated_delta_net(query, key, value, a_proj, beta, **gdn_kwargs)
    merged = gdn_out.reshape(batch, seq_len, h_v * d_v)
    o_spec = _projection_spec(plan.weights.o, plan.weights.o_bias)
    if plan.out_norm is None and z_proj is not None:
        (proj,) = linear_projections(
            merged, [o_spec], input_gate=z_proj, input_gate_type=plan.out_gate_type
        )
    else:
        (proj,) = linear_projections(merged, [o_spec])

    direct_out = None if res.out_aliases_operand else res.out
    result = apply_optional_residual(
        proj,
        residual=res.residual,
        residual_gate=res.gate,
        residual_gate_indices=res.gate_indices,
        python_indexing=res.python_indexing,
        out=direct_out,
    )
    if res.out is not None and res.out_aliases_operand:
        res.out.copy_(result)
        return res.out
    return result


def dispatch_projected_gated_delta_net(plan: ProjectedGdnPlan) -> torch.Tensor:
    """Execute ``projected_gated_delta_net`` via windowed eager GPU or composable unchunked path."""
    with autocast_disabled(plan.device):
        if _can_use_windowed(plan):
            return _dispatch_windowed(plan)
        return _dispatch_unchunked(plan)


__all__ = ["dispatch_projected_gated_delta_net"]
