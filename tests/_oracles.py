"""Shared portable reference and oracle helpers for tests."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TypeVar

import torch
from torch.nn import functional as F  # noqa: N812
from torch.profiler import ProfilerActivity, profile
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels._norm import apply_core_norm, apply_grouped_norm_reference
from piper_kernels.ops import Norm

_T = TypeVar("_T")


def _rotate_groups_butterfly(value: torch.Tensor, group_size: int) -> torch.Tensor:
    features = value.shape[-1]
    compute = value.float() if value.dtype in (torch.float16, torch.bfloat16) else value
    rotated = compute.reshape(math.prod(value.shape[:-1]), features // group_size, group_size)
    stride = 1
    while stride < group_size:
        stage = rotated.reshape(*rotated.shape[:-1], group_size // (4 * stride), 4, stride)
        first, second, third, fourth = (stage * 0.5).unbind(-2)
        p = first + second
        q = first - second
        r = third + fourth
        s = third - fourth
        rotated = torch.stack((p + s, p - s, q + r, r - q), dim=-2).reshape(rotated.shape)
        stride *= 4
    return rotated.to(dtype=value.dtype).reshape(value.shape)


def rotate_groups(tensor: torch.Tensor, group_size: int) -> torch.Tensor:
    """Apply normalized regular H4 Hadamard rotation along the last dimension."""
    if tensor.device.type == "cpu":
        return _rotate_groups_butterfly(tensor, group_size)
    h4 = torch.tensor(
        ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1)),
        device=tensor.device,
        dtype=tensor.dtype,
    )
    hadamard = h4
    while hadamard.shape[0] < group_size:
        hadamard = torch.kron(hadamard, h4)
    hadamard = hadamard / (group_size**0.5)
    return (
        tensor.reshape(*tensor.shape[:-1], tensor.shape[-1] // group_size, group_size) @ hadamard
    ).reshape_as(tensor)


def apply_activation(
    value: torch.Tensor,
    activation: str | None,
    *,
    dtype: torch.dtype | None = None,
    up_first: bool = False,
    input_softcap: float | None = None,
) -> torch.Tensor:
    """Apply supported input activation functions in FP32 and cast to ``dtype`` if given."""
    if activation is None:
        return value if dtype is None else value.to(dtype)
    if activation in ("gelu", "gelu_tanh", "relu2"):
        x = value.float()
        if input_softcap is not None:
            x = input_softcap * torch.tanh(x / input_softcap)
        if activation == "gelu":
            result = F.gelu(x, approximate="none")
        elif activation == "gelu_tanh":
            result = F.gelu(x, approximate="tanh")
        else:
            r = F.relu(x)
            result = r * r
    elif activation == "swiglu":
        first, second = value.float().chunk(2, dim=-1)
        up, gate = (first, second) if up_first else (second, first)
        result = up * F.silu(gate)
    else:
        raise ValueError(f"unsupported activation: {activation}")
    return result if dtype is None else result.to(dtype)


def dynamic_quantize_rows(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize final-dimension rows symmetrically to signed INT8."""
    scale = (value.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
    qdata = (value.float() / scale).round().clamp(-128, 127).to(torch.int8)
    return qdata, scale


def make_rope(
    seq_len: int,
    rotary_dim: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build contiguous ``(cos, sin)`` RoPE tables of shape ``(seq_len, rotary_dim)``."""
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)[:, None]
    inv = torch.linspace(0.01, 0.25, rotary_dim // 2, device=device, dtype=torch.float32)[None, :]
    angles = pos * inv
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype).contiguous()
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype).contiguous()
    return cos, sin


def standard_dtype_tolerance(dtype: torch.dtype) -> tuple[float, float]:
    """Return ``(rtol, atol)`` tolerances for standard BF16/FP16/FP32 kernel parity tests."""
    if dtype is torch.bfloat16:
        return 1e-2, 1e-2
    if dtype is torch.float16:
        return 2e-3, 2e-3
    return 1e-5, 1e-5


class InputCastCounter(TorchDispatchMode):
    """Count floating-point dtype conversions of a tracked dense input tensor."""

    def __init__(self, target: torch.Tensor) -> None:
        super().__init__()
        self._target_id = id(target)
        self.count = 0

    def __torch_dispatch__(
        self,
        func: Callable[..., _T],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> _T:
        if (
            func in (torch.ops.aten._to_copy.default, torch.ops.aten.to.dtype)
            and args
            and id(args[0]) == self._target_id
        ):
            self.count += 1
        return func(*args, **(kwargs or {}))


def profile_allocations(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, int, int]:
    """Return ``(result, max_single_alloc_bytes, total_alloc_bytes)`` across CPU and device."""
    with (
        torch.inference_mode(),
        profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof,
    ):
        result = fn()
    events = prof.events()
    max_alloc = max(
        (max(event.self_cpu_memory_usage, event.self_device_memory_usage) for event in events),
        default=0,
    )
    total_alloc = sum(
        max(0, event.self_cpu_memory_usage) + max(0, event.self_device_memory_usage)
        for event in events
    )
    return result, int(max_alloc), int(total_alloc)


def _oracle_qk_transform(
    tensor: torch.Tensor,
    spec: Norm | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> torch.Tensor:
    out = tensor.float()
    if spec is not None:
        out = apply_core_norm(out, spec)
    if cos is not None:
        assert sin is not None
        rd = cos.shape[1]
        rot = out[..., :rd]
        first, second = rot.chunk(2, dim=-1)
        applied = (
            rot * cos.float()[None, :, None, :]
            + torch.cat((-second, first), dim=-1) * sin.float()[None, :, None, :]
        )
        out = applied if rd == tensor.shape[-1] else torch.cat((applied, out[..., rd:]), dim=-1)
    return out


def _oracle_fold_sink(output: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    sink = sinks.float()[None, :, None].broadcast_to(lse.shape)
    is_nan = torch.isnan(lse) | torch.isposinf(lse) | torch.isnan(sink) | torch.isposinf(sink)
    kv_ok = (lse != -math.inf) & (~is_nan)
    both = kv_ok & (sink != -math.inf)
    skv, ss = torch.where(both, lse, 0.0), torch.where(both, sink, 0.0)
    m = torch.maximum(skv, ss)
    w_kv = torch.exp(skv - m)
    scale = torch.where(
        is_nan,
        float("nan"),
        torch.where(both, w_kv / (w_kv + torch.exp(ss - m)), torch.where(kv_ok, 1.0, 0.0)),
    )
    return torch.where(
        is_nan.unsqueeze(-1),
        float("nan"),
        torch.where(kv_ok.unsqueeze(-1), output * scale.unsqueeze(-1), 0.0),
    )


def _oracle_sdpa_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
    sinks: torch.Tensor | None,
) -> torch.Tensor:
    sq, sk = q.shape[1], k.shape[1]
    if q.shape[2] != k.shape[2]:
        rep = q.shape[2] // k.shape[2]
        k, v = k.repeat_interleave(rep, dim=2), v.repeat_interleave(rep, dim=2)
    scores = torch.einsum("bshd,bthd->bhst", q, k) * scale
    eff_r = 0 if is_causal else window_right
    all_masked = None
    if window_left is not None or eff_r is not None:
        qp = torch.arange(sq, device=q.device)[:, None]
        kp = torch.arange(sk, device=q.device)[None, :]
        mask = torch.ones((sq, sk), dtype=torch.bool, device=q.device)
        if window_left is not None:
            mask &= kp >= qp - window_left
        if eff_r is not None:
            mask &= kp <= qp + eff_r
        scores = scores.masked_fill(~mask[None, None], -math.inf)
        all_masked = ~mask.any(dim=-1, keepdim=True)[None, None]
        safe_scores = scores.masked_fill(all_masked, 0.0)
        probs = torch.where(all_masked, 0.0, safe_scores.softmax(dim=-1))
    else:
        safe_scores = scores
        probs = scores.softmax(dim=-1)
    attended = torch.einsum("bhst,bthd->bhsd", probs, v)
    if sinks is not None:
        lse = (
            torch.where(
                all_masked.squeeze(-1),
                torch.full(scores.shape[:-1], -math.inf, device=q.device, dtype=torch.float32),
                torch.logsumexp(safe_scores, dim=-1),
            )
            if all_masked is not None
            else torch.logsumexp(safe_scores, dim=-1)
        )
        attended = _oracle_fold_sink(attended, lse, sinks)
    return attended.transpose(1, 2)


def projected_attention_sdpa_oracle(  # noqa: PLR0913
    x: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    o_w: torch.Tensor,
    *,
    head_dim: int,
    kv_input: torch.Tensor | None = None,
    norm: Norm | None = None,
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
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    attn_gate_weight: torch.Tensor | None = None,
    attn_gate_bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    python_indexing: bool = True,
) -> torch.Tensor:
    """Independent FP32 SDPA oracle for ``projected_attention`` parity tests."""

    def _f(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else t.float()

    if norm is not None:
        grouped = norm._affine_ref is not None and norm._affine_ref.ndim == 2
        x_in = apply_grouped_norm_reference(x, norm, grouped_in_row=grouped).float()
    else:
        x_in = x.float()
    kv_src = x_in if kv_input is None else kv_input.float()
    k_cos = (cos if kv_cos is None else kv_cos) if kv_input is None else kv_cos
    k_sin = (sin if kv_sin is None else kv_sin) if kv_input is None else kv_sin
    b, sq, _ = x.shape
    sk, qh, kvh = kv_src.shape[1], q_w.shape[0] // head_dim, k_w.shape[0] // head_dim

    q = _oracle_qk_transform(
        F.linear(x_in, q_w.float(), _f(q_bias)).view(b, sq, qh, head_dim), q_norm, cos, sin
    )
    k = _oracle_qk_transform(
        F.linear(kv_src, k_w.float(), _f(k_bias)).view(b, sk, kvh, head_dim), k_norm, k_cos, k_sin
    )
    v = F.linear(kv_src, v_w.float(), _f(v_bias)).view(b, sk, kvh, head_dim)
    attended = _oracle_sdpa_core(
        q,
        k,
        v,
        scale=head_dim**-0.5 if scale is None else scale,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        sinks=sinks,
    )
    eff_gate = (
        F.linear(x_in, attn_gate_weight.float(), _f(attn_gate_bias)).view(
            b, sq, qh, attn_gate_weight.shape[0] // qh
        )
        if attn_gate_weight is not None
        else _f(attn_gate)
    )
    if eff_gate is not None:
        attended = attended * torch.sigmoid(eff_gate)

    out = F.linear(attended.reshape(b, sq, qh * head_dim), o_w.float(), _f(o_bias))
    if residual is not None:
        if residual_gate is None:
            out = residual.float() + out
        elif residual_gate_indices is not None:
            idx = residual_gate_indices.long()
            if not python_indexing:
                assert (idx >= 0).all()
            out = residual.float() + out * residual_gate.float()[idx].view_as(out)
        else:
            out = residual.float() + out * residual_gate.float()
    return out.to(dtype=x.dtype)
