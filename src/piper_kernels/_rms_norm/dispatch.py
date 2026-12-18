"""Host orchestration, stride collapsers, and Triton launches for generalized RMSNorm."""

# Triton JIT kernel launches pass constexprs and num_warps outside Python signatures.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math

import torch
import triton
from torch._guards import detect_fake_mode

from piper_kernels._triton.runtime import device_context, supports_device

from .kernels import rms_norm_kernel
from .reference import (
    NormGateType,
    ResidualScaleMode,
    apply_residual_combine_reference,
    rms_norm_reference,
)
from .validation import validate_rms_norm

_SINGLE_PASS_MAX_DIM = 8192
_TWO_PASS_BLOCK_D = 1024


def _stride_merges(
    prev_stride: int | torch.SymInt,
    curr_stride: int | torch.SymInt,
    dim: int | torch.SymInt,
) -> bool:
    return (
        not isinstance(dim, torch.SymInt)
        and not isinstance(prev_stride, torch.SymInt)
        and not isinstance(curr_stride, torch.SymInt)
        and prev_stride == dim * curr_stride
    )


def collapse_outer_dims_with_residual(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    residual: torch.Tensor | None = None,
) -> (
    tuple[
        int | torch.SymInt,
        bool,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
    ]
    | None
):
    """Collapse leading dims into <= 3 strided axes without copying or specializing SymInts."""
    hidden_dim = x.shape[-1]
    if (
        x.is_contiguous()
        and (gate is None or gate.is_contiguous())
        and (residual is None or residual.is_contiguous())
    ):
        total_rows = x.numel() // hidden_dim
        return (
            total_rows,
            True,
            1,
            1,
            0,
            0,
            hidden_dim,
            0,
            0,
            hidden_dim,
            0,
            0,
            hidden_dim,
        )

    outer_shape = list(x.shape[:-1])
    x_strides = list(x.stride()[:-1])
    r_strides = list(residual.stride()[:-1]) if residual is not None else [0] * len(outer_shape)
    g_strides = list(gate.stride()[:-1]) if gate is not None else [0] * len(outer_shape)

    merged_shape: list[int | torch.SymInt] = []
    merged_sx: list[int | torch.SymInt] = []
    merged_sr: list[int | torch.SymInt] = []
    merged_sg: list[int | torch.SymInt] = []
    for dim, sx, sr, sg in zip(outer_shape, x_strides, r_strides, g_strides, strict=True):
        if not isinstance(dim, torch.SymInt) and dim == 1:
            continue
        if (
            merged_shape
            and _stride_merges(merged_sx[-1], sx, dim)
            and (residual is None or _stride_merges(merged_sr[-1], sr, dim))
            and (gate is None or _stride_merges(merged_sg[-1], sg, dim))
        ):
            merged_shape[-1] = merged_shape[-1] * dim
            merged_sx[-1] = sx
            merged_sr[-1] = sr
            merged_sg[-1] = sg
        else:
            merged_shape.append(dim)
            merged_sx.append(sx)
            merged_sr.append(sr)
            merged_sg.append(sg)

    if len(merged_shape) > 3:
        return None
    if len(merged_shape) == 0:
        return 1, True, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0
    if len(merged_shape) == 1:
        return (
            merged_shape[0],
            True,
            1,
            1,
            0,
            0,
            merged_sx[0],
            0,
            0,
            merged_sr[0],
            0,
            0,
            merged_sg[0],
        )

    total_rows: int | torch.SymInt = 1
    for dim in merged_shape:
        total_rows = total_rows * dim
    while len(merged_shape) < 3:
        merged_shape.insert(0, 1)
        merged_sx.insert(0, 0)
        merged_sr.insert(0, 0)
        merged_sg.insert(0, 0)
    return (
        total_rows,
        False,
        merged_shape[1],
        merged_shape[2],
        merged_sx[0],
        merged_sx[1],
        merged_sx[2],
        merged_sr[0],
        merged_sr[1],
        merged_sr[2],
        merged_sg[0],
        merged_sg[1],
        merged_sg[2],
    )


def collapse_outer_dims(
    x: torch.Tensor,
    gate: torch.Tensor | None,
) -> (
    tuple[
        int | torch.SymInt,
        bool,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
    ]
    | None
):
    """Collapse leading dims of ``x`` and optional ``gate`` into <= 3 strided axes."""
    collapsed = collapse_outer_dims_with_residual(x, gate, None)
    if collapsed is None:
        return None
    total_rows, is_2d_strided, n1, n2, sx0, sx1, sx2, _sr0, _sr1, _sr2, sg0, sg1, sg2 = collapsed
    return total_rows, is_2d_strided, n1, n2, sx0, sx1, sx2, sg0, sg1, sg2


def collapse_2d_row_stride(
    tensor: torch.Tensor,
    *,
    trailing_dims: int = 1,
) -> int | torch.SymInt | None:
    """Return single row stride over leading dims when collapsible, else ``None``."""
    if tensor.ndim < trailing_dims or tensor.stride(-1) != 1:
        return None
    if tensor.is_contiguous():
        return math.prod(tensor.shape[-trailing_dims:])
    outer_shape = tensor.shape[:-trailing_dims]
    outer_strides = tensor.stride()[:-trailing_dims]
    prev_stride: int | torch.SymInt | None = None
    for dim, stride in zip(outer_shape, outer_strides, strict=True):
        if not isinstance(dim, torch.SymInt) and dim == 1:
            continue
        if prev_stride is not None and not _stride_merges(prev_stride, stride, dim):
            return None
        prev_stride = stride
    return 0 if prev_stride is None else prev_stride


def collapse_1d_elem_stride(tensor: torch.Tensor) -> int | torch.SymInt | None:
    """Return single element stride over all dims when collapsible to 1-D, else ``None``."""
    if tensor.is_contiguous():
        return 1
    prev_stride: int | torch.SymInt | None = None
    for dim, stride in zip(tensor.shape, tensor.stride(), strict=True):
        if not isinstance(dim, torch.SymInt) and dim == 1:
            continue
        if prev_stride is not None and not _stride_merges(prev_stride, stride, dim):
            return None
        prev_stride = stride
    return 0 if prev_stride is None else prev_stride


def can_launch_rms_norm(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    residual: torch.Tensor | None = None,
    *,
    residual_scale: torch.Tensor | None = None,
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
) -> bool:
    """Return whether ``rms_norm_kernel`` can launch zero-copy for the given inputs."""
    if x.shape[-1] <= 0:
        return False
    if residual_scale is not None:
        assert residual is not None
        base_ok = (
            collapse_outer_dims_with_residual(residual, gate, None) is not None
            and collapse_2d_row_stride(x) is not None
            and collapse_1d_elem_stride(residual_scale) is not None
        )
    else:
        base_ok = collapse_outer_dims_with_residual(x, gate, residual) is not None
    return (
        base_ok
        and (residual_aux is None or collapse_2d_row_stride(residual_aux) is not None)
        and (residual_aux_gate is None or collapse_1d_elem_stride(residual_aux_gate) is not None)
    )


def _select_rms_norm_schedule(hidden_dim: int) -> tuple[bool, int, int]:
    single_pass = hidden_dim <= _SINGLE_PASS_MAX_DIM
    if not single_pass:
        return False, _TWO_PASS_BLOCK_D, 4
    block_d = max(16, triton.next_power_of_2(hidden_dim))
    if block_d <= 256:
        num_warps = 2
    elif block_d <= 1024:
        num_warps = 4
    elif block_d <= 4096:
        num_warps = 8
    else:
        num_warps = 16
    return True, block_d, num_warps


def _resolve_rms_norm_strides(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    gate: torch.Tensor | None,
    residual: torch.Tensor | None,
    residual_scale: torch.Tensor | None,
    residual_aux: torch.Tensor | None,
    residual_aux_gate: torch.Tensor | None,
) -> tuple[
    tuple[int | torch.SymInt, ...],
    int | torch.SymInt,
    bool,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
]:
    if residual_scale is not None:
        assert residual is not None
        collapsed = collapse_outer_dims_with_residual(residual, gate, None)
        assert collapsed is not None
        total_rows, is_2d_strided, n1, n2, sr0, sr1, sr2, _u0, _u1, _u2, sg0, sg1, sg2 = collapsed
        sx_tok = collapse_2d_row_stride(x)
        assert sx_tok is not None
        sx0: int | torch.SymInt = 0
        sx1: int | torch.SymInt = 0
        sx2: int | torch.SymInt = sx_tok
        out_shape: tuple[int | torch.SymInt, ...] = tuple(residual.shape)
    else:
        collapsed = collapse_outer_dims_with_residual(x, gate, residual)
        assert collapsed is not None
        total_rows, is_2d_strided, n1, n2, sx0, sx1, sx2, sr0, sr1, sr2, sg0, sg1, sg2 = collapsed
        out_shape = tuple(x.shape)

    if weight is not None and weight.ndim == 2:
        num_groups: int | torch.SymInt = weight.shape[0]
        sw_group: int | torch.SymInt = weight.stride(0)
        sw: int | torch.SymInt = weight.stride(1)
    else:
        num_groups = (
            residual.shape[-2] if (residual_scale is not None and residual is not None) else 1
        )
        sw_group = 0
        sw = weight.stride(0) if weight is not None else 0

    srs_val = collapse_1d_elem_stride(residual_scale) if residual_scale is not None else 0
    saux_val = collapse_2d_row_stride(residual_aux) if residual_aux is not None else 0
    sag_val = collapse_1d_elem_stride(residual_aux_gate) if residual_aux_gate is not None else 0
    assert srs_val is not None
    assert saux_val is not None
    assert sag_val is not None
    return (
        out_shape,
        total_rows,
        is_2d_strided,
        n1,
        n2,
        sx0,
        sx1,
        sx2,
        sr0,
        sr1,
        sr2,
        srs_val,
        saux_val,
        sag_val,
        num_groups,
        sw_group,
        sw,
        sg0,
        sg1,
        sg2,
    )


def rms_norm_triton(  # noqa: PLR0913 - mirrors rms_norm_impl keyword contract
    x: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    gate: torch.Tensor | None,
    gate_type: NormGateType,
    norm_before_gate: bool = True,
    eps: float,
    weight_offset: float,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    apply_norm: bool = True,
) -> torch.Tensor:
    """Launch fused pure-Triton generalized RMSNorm (or residual-only combine) on ``x.device``."""
    (
        out_shape,
        total_rows,
        is_2d_strided,
        n1,
        n2,
        sx0,
        sx1,
        sx2,
        sr0,
        sr1,
        sr2,
        srs_row,
        saux_row,
        sag_row,
        num_groups,
        sw_group,
        sw,
        sg0,
        sg1,
        sg2,
    ) = _resolve_rms_norm_strides(
        x, weight, gate, residual, residual_scale, residual_aux, residual_aux_gate
    )
    hidden_dim = int(x.shape[-1])
    if not apply_norm:
        assert residual is not None
        output = residual
    else:
        output = out if out is not None else torch.empty(out_shape, dtype=x.dtype, device=x.device)
    single_pass, block_d, num_warps = _select_rms_norm_schedule(hidden_dim)

    # Pass output (already mutated) for unused residual and x for unused read-only tensors so
    # Dynamo's direct Triton wrapper never falsely marks read-only inputs as mutated.
    has_weight = weight is not None
    has_weight_offset = has_weight and (
        torch.compiler.is_compiling()
        or isinstance(weight_offset, torch.SymFloat)
        or weight_offset != 0.0
    )
    with device_context(x.device):
        rms_norm_kernel[(total_rows,)](
            x,
            residual if residual is not None else output,
            residual_scale if residual_scale is not None else x,
            residual_aux if residual_aux is not None else x,
            residual_aux_gate if residual_aux_gate is not None else x,
            weight if weight is not None else x,
            gate if gate is not None else x,
            output if apply_norm else x,
            hidden_dim,
            num_groups,
            n1,
            n2,
            sx0,
            sx1,
            sx2,
            sr0,
            sr1,
            sr2,
            srs_row,
            saux_row,
            sag_row,
            sw_group,
            sw,
            sg0,
            sg1,
            sg2,
            hidden_dim,
            eps,
            weight_offset,
            is_2d_strided=is_2d_strided,
            has_residual=residual is not None,
            has_residual_scale=residual_scale is not None,
            res_scale_hc_sigmoid=residual_scale_mode == "hc_sigmoid",
            has_residual_aux=residual_aux is not None,
            has_residual_aux_gate=residual_aux_gate is not None,
            has_weight=has_weight,
            is_grouped_weight=weight is not None and weight.ndim == 2,
            has_weight_offset=has_weight_offset,
            has_gate=gate is not None,
            gate_is_sigmoid=gate_type == "sigmoid",
            single_pass=single_pass,
            block_d=block_d,
            apply_norm=apply_norm,
            norm_before_gate=norm_before_gate,
            num_warps=num_warps,
        )
    return output


def _resolve_opt(tensor: torch.Tensor | None) -> torch.Tensor | None:
    return None if tensor is None else torch.resolve_neg(torch.resolve_conj(tensor))


def rms_norm_impl(  # noqa: PLR0913
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    gate: torch.Tensor | None = None,
    gate_type: NormGateType = "silu",
    norm_before_gate: bool = True,
    eps: float | None = None,
    weight_offset: float | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    apply_norm: bool = True,
) -> torch.Tensor:
    """Internal generalized RMSNorm / in-place residual-combine dispatcher."""
    if not apply_norm and (
        residual is None or weight is not None or gate is not None or out is not None
    ):
        raise ValueError("apply_norm=False requires residual and rejects weight, gate, and out")
    resolved_eps, resolved_offset = validate_rms_norm(
        x,
        weight,
        gate,
        gate_type,
        eps,
        weight_offset,
        residual,
        norm_before_gate=norm_before_gate,
        residual_scale=residual_scale,
        residual_scale_mode=residual_scale_mode,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
    )
    if x.device.type not in ("cuda", "meta"):
        raise ValueError(f"rms_norm requires a supported CUDA or ROCm GPU, got {x.device}")
    all_tensors = tuple(
        t
        for t in (x, weight, gate, residual, residual_scale, residual_aux, residual_aux_gate)
        if t is not None
    )
    out_shape = residual.shape if residual is not None else x.shape
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors)
    is_empty = x.numel() == 0 or (residual is not None and residual.numel() == 0)
    if (x.device.type == "meta" or is_empty) and not needs_grad:
        return (
            residual
            if (not apply_norm and residual is not None)
            else torch.empty(out_shape, dtype=x.dtype, device=x.device)
        )
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and (detect_fake_mode(all_tensors) is not None)
    if (
        x.device.type == "cuda"
        and not is_compiling
        and not is_standalone_fake
        and not needs_grad
        and not supports_device(x.device)
    ):
        raise ValueError(f"rms_norm requires a supported CUDA or ROCm GPU, got {x.device}")
    hidden_dim = x.shape[-1]
    triton_ok = (
        (x.device.type == "cuda")
        and (not needs_grad)
        and (not is_standalone_fake)
        and (not isinstance(hidden_dim, torch.SymInt))
        and (x.stride(-1) == 1)
        and (gate is None or gate.stride(-1) == 1)
        and (residual is None or residual.stride(-1) == 1)
        and (residual_aux is None or residual_aux.stride(-1) == 1)
    )
    if triton_ok and not is_compiling:
        triton_ok = not any(t.is_neg() or t.is_conj() for t in all_tensors)
    if triton_ok:
        if is_compiling:
            x = torch.resolve_neg(torch.resolve_conj(x))
            weight, gate = _resolve_opt(weight), _resolve_opt(gate)
            residual_scale = _resolve_opt(residual_scale)
            residual_aux = _resolve_opt(residual_aux)
            residual_aux_gate = _resolve_opt(residual_aux_gate)
        if can_launch_rms_norm(
            x,
            gate,
            residual,
            residual_scale=residual_scale,
            residual_aux=residual_aux,
            residual_aux_gate=residual_aux_gate,
        ):
            direct_out = (
                out
                if (
                    out is not None
                    and out.is_contiguous()
                    and x.is_contiguous()
                    and tuple(out.shape) == tuple(out_shape)
                    and out.dtype is x.dtype
                    and out.device == x.device
                )
                else None
            )
            return rms_norm_triton(
                x,
                weight,
                gate=gate,
                gate_type=gate_type,
                norm_before_gate=norm_before_gate,
                eps=resolved_eps,
                weight_offset=resolved_offset,
                residual=residual,
                residual_scale=residual_scale,
                residual_scale_mode=residual_scale_mode,
                residual_aux=residual_aux,
                residual_aux_gate=residual_aux_gate,
                out=direct_out,
                apply_norm=apply_norm,
            )

    if not apply_norm:
        assert residual is not None
        apply_residual_combine_reference(
            x,
            residual,
            residual_scale=residual_scale,
            residual_scale_mode=residual_scale_mode,
            residual_aux=residual_aux,
            residual_aux_gate=residual_aux_gate,
        )
        return residual

    return rms_norm_reference(
        x,
        weight,
        gate=gate,
        gate_type=gate_type,
        norm_before_gate=norm_before_gate,
        eps=resolved_eps,
        weight_offset=resolved_offset,
        residual=residual,
        residual_scale=residual_scale,
        residual_scale_mode=residual_scale_mode,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
    )


def rms_norm(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional.rms_norm
    weight: torch.Tensor | None = None,
    *,
    gate: torch.Tensor | None = None,
    gate_type: NormGateType = "silu",
    norm_before_gate: bool = True,
    eps: float | None = None,
    weight_offset: float | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply FP32-accumulated RMSNorm with optional residual combine, scale, and gate.

    Supports plain RMSNorm (``gate=None``), 1-D ``weight`` of shape ``[hidden_dim]``
    or 2-D per-group ``weight`` of shape ``[num_groups, hidden_dim]`` matching
    the normalized tensor's last two dimensions (normalizing each group independently
    over ``hidden_dim``), zero-centered ``(weight_offset + weight)`` scaling (e.g.
    ``weight_offset=1.0``; defaults to ``0.0``), gated RMSNorm (``gate_type="silu"``
    or ``"sigmoid"``, applying RMSNorm before gating when ``norm_before_gate=True``
    or multiplying by the gate before RMSNorm when ``norm_before_gate=False``; the
    in-place ``residual`` buffer always receives the ungated residual sum), and fused
    in-place residual addition (inference-only):

    - Plain residual (``residual_scale=None``): ``residual`` has shape matching ``input``
      and is updated in place to ``(residual + delta).to(residual.dtype)``, where
      ``delta = input`` (or ``input + residual_aux`` / ``input + sigmoid(residual_aux_gate) *
      residual_aux`` when ``residual_aux`` is provided).
    - Scaled multi-stream residual (``residual_scale`` of shape ``[..., num_groups]``):
      ``residual`` has shape ``[..., num_groups, hidden_dim]``, ``input`` (and optional
      ``residual_aux``) has shape ``[..., hidden_dim]`` broadcast across streams, and
      ``residual`` is updated in place to ``(residual + scale * delta).to(residual.dtype)``
      where ``scale = residual_scale`` (``residual_scale_mode="identity"``) or
      ``2 * sigmoid(residual_scale / num_groups)`` (``residual_scale_mode="hc_sigmoid"``).

    Callers supplying ``residual`` must ensure its elements do not internally alias
    and its storage is disjoint from read inputs and partially-overlapping views of
    ``input`` (an identical full alias ``residual is input`` is allowed when
    ``residual_scale=None``); these aliasing preconditions are not scanned at runtime.
    Runs a single fused Triton kernel on supported GPUs (eager, CUDA Graph, and
    ``torch.compile``), with GPU PyTorch fallback for autograd (when ``residual=None``)
    and non-Triton layouts.
    """
    return rms_norm_impl(
        input,
        weight,
        gate=gate,
        gate_type=gate_type,
        norm_before_gate=norm_before_gate,
        eps=eps,
        weight_offset=weight_offset,
        residual=residual,
        residual_scale=residual_scale,
        residual_scale_mode=residual_scale_mode,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
    )


__all__ = [
    "can_launch_rms_norm",
    "collapse_1d_elem_stride",
    "collapse_2d_row_stride",
    "collapse_outer_dims",
    "collapse_outer_dims_with_residual",
    "rms_norm",
    "rms_norm_impl",
    "rms_norm_triton",
]
