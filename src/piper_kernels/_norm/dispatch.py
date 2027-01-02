"""Host orchestration, stride collapsers, and Triton launches for generalized normalization."""

# Triton JIT kernel launches pass constexprs and num_warps outside Python signatures.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import triton
from torch._prims_common import is_contiguous_or_false
from torch.fx.experimental.symbolic_shapes import statically_known_true

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import dodge_rdna4_wave_cliff
from piper_kernels._triton.runtime import device_context, supports_device
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import row_reduction_num_warps
from piper_kernels._validation import in_fake_mode, slice_seq_broadcast, slice_seq_indices

from .kernels import norm_kernel
from .reference import apply_grouped_norm_reference, norm_reference
from .validation import (
    Norm,
    unflatten_grouped_in_row,
    unpack_input_norm_launch_args,
    validate_norm,
)

_SINGLE_PASS_MAX_DIM = 8192
_TWO_PASS_BLOCK_D = 1024


class ModLaunchPlan(NamedTuple):
    """Row-addressing launch plan for adaptive modulation tensors.

    Fields intentionally omit defaults: ``NamedTuple.__new__.__defaults__`` exposes
    global float literals that Dynamo symbolizes under ``dynamic=True``, causing a
    spurious float-specialization restart on Triton launches.
    """

    scale: torch.Tensor
    scale_row_stride: int | torch.SymInt
    shift: torch.Tensor
    shift_row_stride: int | torch.SymInt
    indices: torch.Tensor
    num_cond: int | torch.SymInt
    repeat: int | torch.SymInt
    period: int | torch.SymInt
    is_indexed: bool
    python_indexing: bool
    has_repeat: bool
    has_period: bool
    has_scale: bool
    has_shift: bool
    scale_offset: float


def _stride_merges(
    prev_stride: int | torch.SymInt,
    curr_stride: int | torch.SymInt,
    dim: int | torch.SymInt,
) -> bool:
    return bool(statically_known_true(prev_stride == dim * curr_stride))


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


def _collapse_strided_axes(
    shape: tuple[int | torch.SymInt, ...],
    strides: tuple[int | torch.SymInt, ...],
) -> int | torch.SymInt | None:
    """Merge non-singleton axes into one stride, or return ``None`` if non-collapsible."""
    prev_stride: int | torch.SymInt | None = None
    for dim, stride in zip(shape, strides, strict=True):
        if not isinstance(dim, torch.SymInt) and dim == 1:
            continue
        if prev_stride is not None and not _stride_merges(prev_stride, stride, dim):
            return None
        prev_stride = stride
    return 0 if prev_stride is None else prev_stride


def collapse_2d_row_stride(
    tensor: torch.Tensor,
    *,
    trailing_dims: int = 1,
) -> int | torch.SymInt | None:
    """Return single row stride over leading dims when collapsible, else ``None``."""
    if tensor.ndim < trailing_dims or not statically_known_true(tensor.stride(-1) == 1):
        return None
    if is_contiguous_or_false(tensor):
        return math.prod(tensor.shape[-trailing_dims:])
    return _collapse_strided_axes(
        tuple(tensor.shape[:-trailing_dims]), tuple(tensor.stride()[:-trailing_dims])
    )


def collapse_1d_elem_stride(tensor: torch.Tensor) -> int | torch.SymInt | None:
    """Return single element stride over all dims when collapsible to 1-D, else ``None``."""
    if is_contiguous_or_false(tensor):
        return 1
    return _collapse_strided_axes(tuple(tensor.shape), tuple(tensor.stride()))


def _plan_unindexed_mod_tensor(
    tensor: torch.Tensor,
    leading_shape: tuple[int | torch.SymInt, ...],
) -> tuple[int | torch.SymInt, int | torch.SymInt, bool, int | torch.SymInt, bool] | None:
    """Return ``(row_stride, repeat, has_repeat, period, has_period)`` or ``None``.

    Supports any contiguous broadcast slice: constant ``[H]``, prefix ``[B, 1, H]``,
    suffix ``[1, S, H]``, interior ``[1, T, 1, H]``, or per-row ``[*leading, H]``.
    """
    if tensor.stride(-1) != 1:
        return None
    mod_lead = tuple(tensor.shape[:-1])
    pad = len(leading_shape) - len(mod_lead)
    padded_shape = (1,) * pad + mod_lead
    padded_strides = (0,) * pad + tuple(tensor.stride()[:-1])

    def _is_one(dim: int | torch.SymInt) -> bool:
        return not isinstance(dim, torch.SymInt) and dim == 1

    start = 0
    while start < len(leading_shape) and _is_one(padded_shape[start]):
        start += 1
    end = len(leading_shape)
    while end > start and _is_one(padded_shape[end - 1]):
        end -= 1
    if start == end:
        return 0, 1, False, 1, False

    active_shape = padded_shape[start:end]
    active_strides = padded_strides[start:end]
    if any(
        m_dim != x_dim for m_dim, x_dim in zip(active_shape, leading_shape[start:end], strict=True)
    ):
        return None
    row_stride = (
        tensor.shape[-1]
        if tensor.is_contiguous()
        else _collapse_strided_axes(active_shape, active_strides)
    )
    if row_stride is None:
        return None
    repeat: int | torch.SymInt = math.prod(leading_shape[end:]) if end < len(leading_shape) else 1
    has_repeat = end < len(leading_shape) and (isinstance(repeat, torch.SymInt) or repeat != 1)
    has_leading_bcast = any(not _is_one(d) for d in leading_shape[:start])
    period: int | torch.SymInt = math.prod(active_shape) if has_leading_bcast else 1
    return row_stride, repeat, has_repeat, period, has_leading_bcast


def plan_mod_launch(
    spec: Norm | None,
    leading_shape: tuple[int | torch.SymInt, ...],
    fallback_tensor: torch.Tensor,
    *,
    resolve_views: bool = False,
) -> ModLaunchPlan | None:
    """Build a Triton launch plan for ``spec`` modulation, or ``None`` if unsupported."""
    if spec is None or not spec.is_modulated:
        return ModLaunchPlan(
            fallback_tensor,
            0,
            fallback_tensor,
            0,
            fallback_tensor,
            1,
            1,
            1,
            False,
            True,
            False,
            False,
            False,
            False,
            1.0,
        )

    scale = _resolve_opt(spec._mod_scale) if resolve_views else spec._mod_scale
    shift = _resolve_opt(spec._mod_shift) if resolve_views else spec._mod_shift
    indices = spec._mod_indices
    has_scale, has_shift = scale is not None, shift is not None
    scale_offset = spec._mod_scale_offset_value

    if indices is not None:
        if (scale is not None and scale.stride(-1) != 1) or (
            shift is not None and shift.stride(-1) != 1
        ):
            return None
        ref = scale if scale is not None else shift
        assert ref is not None
        return ModLaunchPlan(
            scale=scale if scale is not None else fallback_tensor,
            scale_row_stride=scale.stride(0) if scale is not None else 0,
            shift=shift if shift is not None else fallback_tensor,
            shift_row_stride=shift.stride(0) if shift is not None else 0,
            indices=indices.reshape(-1),
            num_cond=ref.shape[0],
            repeat=1,
            period=1,
            is_indexed=True,
            python_indexing=spec._mod_python_indexing,
            has_repeat=False,
            has_period=False,
            has_scale=has_scale,
            has_shift=has_shift,
            scale_offset=scale_offset,
        )

    ms_stride: int | torch.SymInt = 0
    mt_stride: int | torch.SymInt = 0
    shared: tuple[bool, bool, int | torch.SymInt, int | torch.SymInt] | None = None
    for is_scale, tensor in ((True, scale), (False, shift)):
        if tensor is None:
            continue
        planned = _plan_unindexed_mod_tensor(tensor, leading_shape)
        if planned is None:
            return None
        stride, rep, has_rep, per, has_per = planned
        if is_scale:
            ms_stride = stride
        else:
            mt_stride = stride
        if isinstance(stride, torch.SymInt) or stride != 0:
            axis = (has_rep, has_per, rep, per)
            if shared is not None and shared != axis:
                return None
            shared = axis
    has_repeat, has_period, repeat, period = shared if shared is not None else (False, False, 1, 1)
    return ModLaunchPlan(
        scale=scale if scale is not None else fallback_tensor,
        scale_row_stride=ms_stride,
        shift=shift if shift is not None else fallback_tensor,
        shift_row_stride=mt_stride,
        indices=fallback_tensor,
        num_cond=1,
        repeat=repeat,
        period=period,
        is_indexed=False,
        python_indexing=True,
        has_repeat=has_repeat,
        has_period=has_period,
        has_scale=has_scale,
        has_shift=has_shift,
        scale_offset=scale_offset,
    )


def can_launch_norm(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    residual: torch.Tensor | None = None,
) -> bool:
    """Return whether ``norm_kernel`` can launch zero-copy for the given inputs."""
    if x.shape[-1] <= 0:
        return False
    return collapse_outer_dims_with_residual(x, gate, residual) is not None


def _select_norm_schedule(hidden_dim: int) -> tuple[bool, int, int]:
    single_pass = hidden_dim <= _SINGLE_PASS_MAX_DIM
    if not single_pass:
        return False, _TWO_PASS_BLOCK_D, 4
    block_d = max(16, triton.next_power_of_2(hidden_dim))
    return True, block_d, row_reduction_num_warps(block_d)


def _resolve_affine_strides(
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
) -> tuple[
    bool,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
]:
    is_grouped = (weight is not None and weight.ndim == 2) or (bias is not None and bias.ndim == 2)
    if is_grouped:
        ref = weight if weight is not None else bias
        assert ref is not None
        num_groups: int | torch.SymInt = ref.shape[0]
        sw_group: int | torch.SymInt = weight.stride(0) if weight is not None else 0
        sw: int | torch.SymInt = weight.stride(1) if weight is not None else 0
        sb_group: int | torch.SymInt = bias.stride(0) if bias is not None else 0
        sb: int | torch.SymInt = bias.stride(1) if bias is not None else 0
        return True, num_groups, sw_group, sw, sb_group, sb
    return (
        False,
        1,
        0,
        weight.stride(0) if weight is not None else 0,
        0,
        bias.stride(0) if bias is not None else 0,
    )


def _launch_norm_triton(
    x: torch.Tensor,
    spec: Norm | None,
    *,
    residual: torch.Tensor | None,
    input_norm: Norm | None,
    mod_plan: ModLaunchPlan,
    out: torch.Tensor | None,
) -> torch.Tensor:
    is_compiling = torch.compiler.is_compiling()
    in_args = unpack_input_norm_launch_args(input_norm, x, resolve_views=is_compiling)
    has_norm = spec is not None
    is_layer_norm = spec is not None and spec.name == "layer"
    weight = None if spec is None else spec._weight
    bias = None if spec is None else spec._bias
    gate = None if spec is None else spec._gate
    if is_compiling:
        weight = _resolve_opt(weight)
        bias = _resolve_opt(bias)
        gate = _resolve_opt(gate)
    gate_type = "silu" if spec is None else spec._gate_type
    norm_before_gate = True if spec is None else spec._norm_before_gate
    eps = 1e-6 if spec is None else spec._eps_value
    weight_offset = 0.0 if spec is None else spec._weight_offset_value

    collapsed = collapse_outer_dims_with_residual(x, gate, residual)
    assert collapsed is not None
    total_rows, is_2d_strided, n1, n2, sx0, sx1, sx2, sr0, sr1, sr2, sg0, sg1, sg2 = collapsed
    is_grouped, num_groups, sw_group, sw, sb_group, sb = _resolve_affine_strides(weight, bias)

    hidden_dim = int(x.shape[-1])
    store_out = has_norm or (out is not residual)
    if not store_out:
        assert residual is not None
        output = residual
    else:
        output = out if out is not None else torch.empty(x.shape, dtype=x.dtype, device=x.device)
    single_pass, block_d, num_warps = _select_norm_schedule(hidden_dim)
    target = AcceleratorTarget.from_device(x.device)
    grid_x = dodge_rdna4_wave_cliff(
        total_rows, num_warps, target=target, num_wgps=device_multiprocessor_count(x.device)
    )
    reloads_residual = (not single_pass) and (residual is not None) and has_norm
    fence_opts = lds_only_fence_options(target, allow=not reloads_residual)

    has_weight = weight is not None
    has_bias = bias is not None

    # Pass output (already mutated) for unused residual and x for unused read-only tensors so
    # Dynamo's direct Triton wrapper never falsely marks read-only inputs as mutated.
    with device_context(x.device):
        norm_kernel[(grid_x,)](
            x,
            residual if residual is not None else output,
            weight if weight is not None else x,
            bias if bias is not None else x,
            gate if gate is not None else x,
            mod_plan.scale,
            mod_plan.shift,
            mod_plan.indices,
            output,
            total_rows,
            hidden_dim,
            num_groups,
            mod_plan.num_cond,
            n1,
            n2,
            sx0,
            sx1,
            sx2,
            sr0,
            sr1,
            sr2,
            sw_group,
            sw,
            sb_group,
            sb,
            sg0,
            sg1,
            sg2,
            mod_plan.scale_row_stride,
            mod_plan.shift_row_stride,
            mod_plan.repeat,
            mod_plan.period,
            hidden_dim,
            eps,
            weight_offset,
            mod_plan.scale_offset,
            in_args.weight,
            in_args.stride,
            in_args.bias,
            in_args.bias_stride,
            in_args.eps,
            in_args.weight_offset,
            is_2d_strided=is_2d_strided,
            has_residual=residual is not None,
            has_norm=has_norm,
            is_layer_norm=is_layer_norm,
            has_weight=has_weight,
            has_bias=has_bias,
            is_grouped_affine=is_grouped,
            has_gate=gate is not None,
            gate_is_sigmoid=gate_type == "sigmoid",
            has_mod_scale=mod_plan.has_scale,
            has_mod_shift=mod_plan.has_shift,
            mod_is_indexed=mod_plan.is_indexed,
            mod_python_indexing=mod_plan.python_indexing,
            mod_has_repeat=mod_plan.has_repeat,
            mod_has_period=mod_plan.has_period,
            single_pass=single_pass,
            block_d=block_d,
            norm_before_gate=norm_before_gate,
            has_input_norm=in_args.has_input_norm,
            input_norm_is_layer=in_args.is_layer_norm,
            has_input_norm_weight=in_args.has_weight,
            has_input_norm_bias=in_args.has_bias,
            store_out=store_out,
            num_warps=num_warps,
            **fence_opts,
        )
    return output


def norm_triton(
    x: torch.Tensor,
    spec: Norm,
    *,
    residual: torch.Tensor | None = None,
    input_norm: Norm | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch fused pure-Triton generalized single-stream norm directly into ``out``."""
    mod_plan = plan_mod_launch(spec, tuple(x.shape[:-1]), x, resolve_views=False)
    assert mod_plan is not None
    return _launch_norm_triton(
        x, spec, residual=residual, input_norm=input_norm, mod_plan=mod_plan, out=out
    )


def _resolve_opt(tensor: torch.Tensor | None) -> torch.Tensor | None:
    return None if tensor is None else torch.resolve_neg(torch.resolve_conj(tensor))


def require_norm_device(device: torch.device) -> None:
    """Raise ``ValueError`` if ``device`` is not a supported CUDA or ROCm GPU for norm."""
    if not supports_device(device):
        raise ValueError(f"norm requires a supported CUDA or ROCm GPU, got {device}")


def norm_impl(
    x: torch.Tensor,
    spec: Norm | None = None,
    *,
    residual: torch.Tensor | None = None,
    input_norm: Norm | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Internal single-stream norm / fused residual-input-norm dispatcher.

    Pass ``spec=None`` with ``residual`` (and optional ``input_norm``) for fused residual
    updates without post-residual normalization; pass ``out=residual`` to skip allocating
    and writing a separate output buffer.
    """
    resolved_spec, resolved_in = validate_norm(
        x, spec, residual=residual, input_norm=input_norm, operator="norm"
    )
    if x.device.type not in ("cuda", "meta"):
        raise ValueError(f"norm requires a supported CUDA or ROCm GPU, got {x.device}")

    all_tensors = (
        x,
        *(t for _, t in (resolved_spec._iter_tensors() if resolved_spec is not None else ())),
        *((residual,) if residual is not None else ()),
        *(t for _, t in (resolved_in._iter_tensors() if resolved_in is not None else ())),
    )
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors)
    in_place_only = (resolved_spec is None) and (out is not None) and (out is residual)
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and in_fake_mode(all_tensors)
    if x.device.type == "cuda" and not is_compiling and not is_standalone_fake and not needs_grad:
        require_norm_device(x.device)
    if (x.device.type == "meta" or x.numel() == 0) and not needs_grad:
        if in_place_only:
            assert residual is not None
            return residual
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)

    gate = None if resolved_spec is None else resolved_spec._gate
    triton_ok = (
        (x.device.type == "cuda")
        and (not needs_grad)
        and (not is_standalone_fake)
        and (not isinstance(x.shape[-1], torch.SymInt))
        and (x.stride(-1) == 1)
        and (gate is None or gate.stride(-1) == 1)
        and (residual is None or residual.stride(-1) == 1)
    )
    if triton_ok and not is_compiling:
        triton_ok = not any(t.is_neg() or t.is_conj() for t in all_tensors)
    if triton_ok:
        x_run = torch.resolve_neg(torch.resolve_conj(x)) if is_compiling else x
        mod_plan = plan_mod_launch(
            resolved_spec,
            tuple(x_run.shape[:-1]),
            x_run,
            resolve_views=is_compiling,
        )
        if mod_plan is not None and can_launch_norm(x_run, gate, residual):
            direct_out = (
                residual
                if in_place_only
                else (
                    out
                    if (
                        out is not None
                        and out.is_contiguous()
                        and x_run.is_contiguous()
                        and tuple(out.shape) == tuple(x_run.shape)
                        and out.dtype is x_run.dtype
                        and out.device == x_run.device
                    )
                    else None
                )
            )
            return _launch_norm_triton(
                x_run,
                resolved_spec,
                residual=residual,
                input_norm=resolved_in,
                mod_plan=mod_plan,
                out=direct_out,
            )

    result = norm_reference(x, resolved_spec, residual=residual, input_norm=resolved_in)
    if in_place_only:
        assert residual is not None
        return residual
    return result


def norm(
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional norm terminology
    spec: Norm,
    *,
    residual: torch.Tensor | None = None,
    input_norm: Norm | None = None,
) -> torch.Tensor:
    """Apply FP32-accumulated single-stream normalization described by ``spec``.

    Supports :meth:`Norm.rms` and :meth:`Norm.layer` (plain, weightless, offset
    ``weight_offset + weight``, 1-D ``[H]`` or grouped 2-D ``[G, H]`` affine
    parameters), chainable :meth:`Norm.gated` (pre- or post-norm SiLU/sigmoid
    gating; in-place ``residual`` always receives the ungated sum), chainable
    :meth:`Norm.modulated` (AdaLN / AdaLN-Zero / FiLM / AdaRMSNorm with broadcast,
    per-row, or indexed ``[N_cond, H]`` scale and shift), and fused single-stream
    in-place residual addition (inference-only): ``residual`` is updated in place to
    ``(residual + input).to(residual.dtype)``, or
    ``(residual + input_norm(input)).to(residual.dtype)`` when an ungated,
    unmodulated ``input_norm`` is provided (sandwich post-norm + residual + pre-norm
    in one GPU pass).

    For multi-stream residual updates and reads, use :func:`stream_step` and
    :func:`stream_combine`.

    Callers supplying ``residual`` must ensure its elements do not internally alias
    and its storage is disjoint from read inputs and partially-overlapping views of
    ``input`` (an identical full alias ``residual is input`` is allowed); overlap
    with norm affine/gate/modulation tensors is rejected eagerly while
    internal/partial-``input`` aliasing remains a caller precondition. Runs a single
    fused Triton kernel on supported GPUs (eager, CUDA Graph, and ``torch.compile``),
    with GPU PyTorch fallback for autograd (when ``residual=None``) and non-Triton
    layouts.
    """
    if not isinstance(spec, Norm):
        raise TypeError(f"norm spec must be a Norm, got {type(spec).__name__}")
    return norm_impl(input, spec, residual=residual, input_norm=input_norm)


def _slice_broadcast_mod_tensor(
    tensor: torch.Tensor,
    leading_shape: tuple[int, ...],
    start: int,
    stop: int,
) -> torch.Tensor:
    """Slice rows ``[start:stop]`` from an unindexed broadcast modulation tensor."""
    hidden = tensor.shape[-1]
    unexp = tensor
    for axis in range(tensor.ndim - 1):
        if unexp.shape[axis] > 1 and unexp.stride(axis) == 0:
            unexp = unexp.narrow(axis, 0, 1)
    plan = _plan_unindexed_mod_tensor(unexp, leading_shape)
    if plan is not None:
        row_stride, repeat, has_repeat, period, has_period = plan
        if row_stride == 0:
            return unexp if unexp.ndim == 1 else unexp[(0,) * (unexp.ndim - 1)]
        flat = unexp.reshape(-1, hidden)
        if not has_repeat and not has_period:
            return flat[start:stop]
        rep = int(repeat) if has_repeat else 1
        per = int(period) if has_period else flat.shape[0]
        if start // rep == (stop - 1) // rep:
            return flat[(start // rep) % per]
        flat_rows = torch.arange(start, stop, device=tensor.device, dtype=torch.int64)
        return flat.index_select(0, (flat_rows // rep) % per)

    mod_lead = tuple(unexp.shape[:-1])
    padded = (1,) * (len(leading_shape) - len(mod_lead)) + mod_lead
    flat_rows = torch.arange(start, stop, device=tensor.device, dtype=torch.int64)
    flat_src = torch.zeros_like(flat_rows)
    rem = flat_rows
    src_stride = 1
    for lead_dim, mod_dim in zip(reversed(leading_shape), reversed(padded), strict=True):
        coord = rem % lead_dim
        rem = rem // lead_dim
        if mod_dim != 1:
            flat_src = flat_src + coord * src_stride
            src_stride *= mod_dim
    return unexp.reshape(-1, hidden).index_select(0, flat_src)


def slice_norm_rows(
    spec: Norm,
    leading_shape: tuple[int, ...],
    start: int,
    stop: int,
    *,
    gate_flat: torch.Tensor | None = None,
    per_group_dim: int | None = None,
) -> Norm:
    """Slice row-dependent operands (gate or AdaLN modulation) of ``spec`` for ``[start:stop]``."""
    if spec._gate is not None:
        g_src = (
            spec._gate.reshape(math.prod(leading_shape), *spec._gate.shape[len(leading_shape) :])
            if gate_flat is None
            else gate_flat
        )
        chunk_gate = g_src[start:stop]
        if per_group_dim is not None:
            chunk_gate = chunk_gate.reshape(-1, per_group_dim, chunk_gate.shape[-1])
        return spec._with_gate(chunk_gate)
    if not spec.is_modulated:
        return spec
    if spec._mod_indices is not None:
        return spec._with_modulated(
            spec._mod_scale,
            spec._mod_shift,
            indices=spec._mod_indices.reshape(-1)[start:stop],
        )
    chunk_scale = (
        None
        if spec._mod_scale is None
        else _slice_broadcast_mod_tensor(spec._mod_scale, leading_shape, start, stop)
    )
    chunk_shift = (
        None
        if spec._mod_shift is None
        else _slice_broadcast_mod_tensor(spec._mod_shift, leading_shape, start, stop)
    )
    return spec._with_modulated(chunk_scale, chunk_shift, python_indexing=True)


def slice_seq_norm(spec: Norm, *, batch: int, seq_len: int, start: int, stop: int) -> Norm:
    """Slice sequence-dependent gate or modulation operands of ``spec`` for ``[start:stop]``."""
    if stop - start == seq_len:
        return spec
    if spec._gate is not None:
        return spec._with_gate(slice_seq_broadcast(spec._gate, start, stop, contiguous=True))
    if not spec.is_modulated:
        return spec
    if spec._mod_indices is not None:
        return spec._with_modulated(
            spec._mod_scale,
            spec._mod_shift,
            indices=slice_seq_indices(spec._mod_indices, batch, seq_len, start, stop),
        )
    chunk_scale = (
        None
        if spec._mod_scale is None
        else slice_seq_broadcast(spec._mod_scale, start, stop, contiguous=True)
    )
    chunk_shift = (
        None
        if spec._mod_shift is None
        else slice_seq_broadcast(spec._mod_shift, start, stop, contiguous=True)
    )
    return spec._with_modulated(chunk_scale, chunk_shift, python_indexing=True)


def apply_grouped_norm(
    x: torch.Tensor,
    spec: Norm | None,
    *,
    grouped_in_row: bool = False,
    flatten_groups: bool = False,
    requires_grad: bool = False,
) -> torch.Tensor:
    """Apply optional normalization via Triton ``norm_impl`` (GPU inference) or reference."""
    if spec is None:
        return x
    if x.device.type != "cuda" or requires_grad:
        return apply_grouped_norm_reference(
            x,
            spec,
            grouped_in_row=grouped_in_row,
            flatten_groups=flatten_groups,
        )
    if grouped_in_row and not flatten_groups:
        x_unflat, norm_in = unflatten_grouped_in_row(x, spec)
        return norm_impl(x_unflat, norm_in).flatten(-2)
    normed = norm_impl(x, spec)
    return normed.flatten(-2) if flatten_groups else normed


__all__ = [
    "ModLaunchPlan",
    "apply_grouped_norm",
    "can_launch_norm",
    "collapse_1d_elem_stride",
    "collapse_2d_row_stride",
    "collapse_outer_dims_with_residual",
    "norm",
    "norm_impl",
    "norm_triton",
    "plan_mod_launch",
    "require_norm_device",
    "slice_norm_rows",
    "slice_seq_norm",
]
