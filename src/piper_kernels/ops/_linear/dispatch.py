"""Host execution, preparation, and kernel dispatch for linear operators."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace

import torch
import triton
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.fake_tensor import is_fake as _is_fake_tensor
from torch.nn import functional as F  # noqa: N812

from piper_kernels._input_activations import (
    Activation,
    PreparedActivation,
    apply_activation,
    pack_activation_op_params,
)
from piper_kernels._rms_norm import Norm, NormGateType, rms_norm_impl
from piper_kernels._triton import runtime
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import can_fuse_all_reduce_rows
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    INT64_MAX,
    check_tensor_mutability,
    reject_autograd,
    require_int_in_range,
    require_strided,
)
from piper_kernels.collectives import CollectiveMailbox, all_reduce
from piper_kernels.weights._convrot.int8 import dispatch as int8_weight_dispatch
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.trellis.tensor import ConvRotTrellisTensor
from piper_kernels.weights._dispatch import QuantizedWeight

from ._common import cast_for_autocast
from ._storage import same_tensor_storage
from .convrot.int8 import dispatch as int8_backend
from .convrot.int8 import ops as int8_ops
from .convrot.trellis import ops as trellis_ops
from .kernels import linear_unquantized_multi_gemv_kernel
from .validation import (
    NormSpec,
    PreparedSpec,
    PrepDescriptor,
    ValidatedProjectionSpec,
    is_convrot_int8,
    is_convrot_trellis,
)


def _can_view_2d(tensor: torch.Tensor, *, flatten_groups: bool = False) -> bool:
    """Return whether ``tensor`` is zero-copy 2-D-viewable with unit last stride."""
    if tensor.ndim < (2 if flatten_groups else 1) or tensor.stride(-1) != 1:
        return False
    if tensor.is_contiguous():
        return True
    if flatten_groups:
        g_dim, h_dim = tensor.shape[-2], tensor.shape[-1]
        if (isinstance(g_dim, torch.SymInt) or g_dim != 1) and tensor.stride(-2) != h_dim:
            return False
        outer_shape, outer_strides = tensor.shape[:-2], tensor.stride()[:-2]
    else:
        if tensor.ndim <= 2:
            return True
        outer_shape, outer_strides = tensor.shape[:-1], tensor.stride()[:-1]
    prev_stride: int | torch.SymInt | None = None
    for dim, stride in zip(outer_shape, outer_strides, strict=True):
        if not isinstance(dim, torch.SymInt) and dim == 1:
            continue
        if prev_stride is not None and prev_stride != dim * stride:
            return False
        prev_stride = stride
    return True


@dataclass(frozen=True, slots=True)
class CollectiveSpec:
    """Validated optional all-reduce mailbox specification for input preparation."""

    mailbox: CollectiveMailbox
    timeout_ns: int


def _validate_collective_input(input: torch.Tensor, device: torch.device) -> None:  # noqa: A002
    require_strided(input, name="input", allow_neg_conj=False)
    reject_autograd(input, operator="piper_kernels.collectives")
    if input.device != device:
        raise ValueError(f"input must be on {device}, got {input.device}")
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if input.dtype not in supported_dtypes:
        raise ValueError(f"input dtype must be one of {supported_dtypes}, got {input.dtype}")
    if not input.is_contiguous():
        raise ValueError("input must be contiguous")


def parse_collective_spec(
    input: torch.Tensor,  # noqa: A002
    *,
    mailbox: CollectiveMailbox | None,
    collective_timeout_ns: int | None,
    norm_spec: NormSpec | None,
) -> CollectiveSpec | None:
    """Validate and bundle optional all-reduce mailbox parameters."""
    if mailbox is None:
        if collective_timeout_ns is not None:
            raise ValueError("collective_timeout_ns requires mailbox to be provided")
        return None
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "mailbox collectives are eager/CUDA-Graph operations and do not support torch.compile"
        )
    if not isinstance(mailbox, CollectiveMailbox):
        raise TypeError(f"mailbox must be a CollectiveMailbox, got {type(mailbox).__name__}")
    mb = mailbox
    resolved_timeout = (
        mb.timeout_ns
        if collective_timeout_ns is None
        else require_int_in_range(
            collective_timeout_ns, name="timeout_ns", minimum=0, maximum=INT64_MAX
        )
    )
    _validate_collective_input(input, mb.device)
    if norm_spec is not None:
        if norm_spec.input_norm_weight is not None and (
            norm_spec.input_norm_weight.is_neg() or norm_spec.input_norm_weight.is_conj()
        ):
            raise ValueError(
                "input_norm.weight must not use negated or conjugated views with mailbox"
            )
        if norm_spec.weight is not None and (
            norm_spec.weight.is_neg() or norm_spec.weight.is_conj()
        ):
            raise ValueError("norm.weight must not use negated or conjugated views with mailbox")
        if norm_spec.gate is not None and (norm_spec.gate.is_neg() or norm_spec.gate.is_conj()):
            gate_name = "norm.gate" if norm_spec.has_rms_norm else "input_gate"
            raise ValueError(f"{gate_name} must not use negated or conjugated views with mailbox")
        if norm_spec.residual is not None:
            check_tensor_mutability(norm_spec.residual, name="residual")
            if not _can_view_2d(norm_spec.residual, flatten_groups=norm_spec.flatten_groups):
                raise ValueError(
                    "residual must be contiguous or 2-D row-strided with unit last stride "
                    "when mailbox is provided"
                )
        if norm_spec.norm_out is not None and not _can_view_2d(
            norm_spec.norm_out, flatten_groups=norm_spec.flatten_groups
        ):
            raise ValueError(
                "norm_out must be contiguous or 2-D row-strided with unit last stride "
                "when mailbox is provided"
            )
    return CollectiveSpec(mailbox=mb, timeout_ns=resolved_timeout)


_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# Measured cold-DRAM crossover on RX 9070 XT: M <= 4 beats BLAS for all multi-projection widths
# (up to 50 MB), while narrow siblings (total_n <= 512, e.g. GDN in_proj_a + in_proj_b) win up to
# M <= 8. A single narrow projection (e.g. merged GDN in_proj_ab [64, 2048]) beats BLAS for
# K <= 4096 when (M <= 4, N <= 256) or (M <= 8, N <= 128).
# On CUDA (measured on RTX 5090 sm120), cuBLAS already wins wide multi-projections at M >= 3 and
# single projections at N > 128, while fused GEMV beats cuBLAS 1.23-1.28x for wide M <= 2 and
# 2.8-8.8x for narrow siblings (total_n <= 512, M <= 8) and single narrow (N <= 128, M <= 8).
_MAX_FUSED_ROWS = 4
_CUDA_MAX_FUSED_ROWS = 2
_MAX_NARROW_FUSED_ROWS = 8
_MAX_NARROW_TOTAL_N = 512
_MAX_SINGLE_NARROW_N = 256
_MAX_SINGLE_NARROW_M8_N = 128
_MAX_SINGLE_NARROW_K = 4096
_MAX_CHUNK_PROJS = 4

type UnquantizedProjectionsOp = Callable[
    [torch.Tensor, Sequence[torch.Tensor], Sequence[torch.Tensor | None]],
    list[torch.Tensor],
]


def _is_single_narrow_gemv_eligible(weight: torch.Tensor) -> bool:
    """Return whether a single floating-point sibling may use the narrow decode GEMV."""
    out_features, in_features = weight.shape
    return (
        isinstance(out_features, int)
        and isinstance(in_features, int)
        and 0 < out_features <= _MAX_SINGLE_NARROW_N
        and 0 < in_features <= _MAX_SINGLE_NARROW_K
    )


def _should_fuse_chunk(
    chunk_len: int,
    rows: int,
    total_n: int,
    hidden_size: int,
    *,
    is_cuda: bool = False,
) -> bool:
    wide_max_rows = _CUDA_MAX_FUSED_ROWS if is_cuda else _MAX_FUSED_ROWS
    if chunk_len >= 2:
        return rows <= wide_max_rows or (
            rows <= _MAX_NARROW_FUSED_ROWS and total_n <= _MAX_NARROW_TOTAL_N
        )
    if is_cuda:
        return (
            hidden_size <= _MAX_SINGLE_NARROW_K
            and rows <= _MAX_NARROW_FUSED_ROWS
            and total_n <= _MAX_SINGLE_NARROW_M8_N
        )
    return hidden_size <= _MAX_SINGLE_NARROW_K and (
        (rows <= _MAX_FUSED_ROWS and total_n <= _MAX_SINGLE_NARROW_N)
        or (rows <= _MAX_NARROW_FUSED_ROWS and total_n <= _MAX_SINGLE_NARROW_M8_N)
    )


def _flatten_2d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == 2:
        return tensor
    return tensor.reshape(-1, tensor.shape[-1])


def _launch_chunk_gemv(
    x_2d: torch.Tensor,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    *,
    leading: tuple[int, ...],
    fence_opts: dict[str, object],
) -> list[torch.Tensor]:
    rows, hidden_size = x_2d.shape
    num_projs = len(weights)
    device = x_2d.device
    dtype = x_2d.dtype
    outs = [torch.empty((rows, w.shape[0]), dtype=dtype, device=device) for w in weights]

    dummy_bias: torch.Tensor | None = None
    bias_mask = 0
    for idx, b in enumerate(biases):
        if b is not None:
            if dummy_bias is None:
                dummy_bias = b
            bias_mask |= 1 << idx
    fallback_bias = dummy_bias if dummy_bias is not None else outs[0]

    pad_w = list(weights)
    pad_b = [b if b is not None else fallback_bias for b in biases]
    pad_sb = [b.stride(0) if b is not None else 0 for b in biases]
    pad_o = list(outs)
    ns = [w.shape[0] for w in weights]
    while len(pad_w) < _MAX_CHUNK_PROJS:
        pad_w.append(pad_w[-1])
        pad_b.append(pad_b[-1])
        pad_sb.append(0)
        pad_o.append(pad_o[-1])
        ns.append(0)

    total_n = sum(ns[:num_projs])
    block_m = 1 if rows == 1 else (2 if rows == 2 else 4)
    max_bk = 256 if dtype is torch.float32 else 512
    block_k = min(max_bk, max(64, triton.next_power_of_2(hidden_size)))
    grid = (total_n, triton.cdiv(rows, block_m))

    p0, p1, p2, p3 = (
        (
            pad_w[i],
            pad_b[i],
            pad_o[i],
            ns[i],
            pad_w[i].stride(0),
            pad_w[i].stride(1),
            pad_sb[i],
        )
        for i in range(_MAX_CHUNK_PROJS)
    )
    with device_context(device):
        linear_unquantized_multi_gemv_kernel[grid](
            x_2d,
            *p0,
            *p1,
            *p2,
            *p3,
            rows,
            hidden_size,
            x_2d.stride(0),
            x_2d.stride(1),
            num_projs=num_projs,
            block_m=block_m,
            block_k=block_k,
            bias_mask=bias_mask,
            num_warps=2,  # pyright: ignore[reportCallIssue]
            **fence_opts,
        )
    return [o.view(*leading, w.shape[0]) for o, w in zip(outs, weights, strict=True)]


def dispatch_unquantized_linear_projections(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
) -> list[torch.Tensor]:
    """Dispatch validated floating-point sibling projections to fused GEMV or BLAS."""
    if not runtime.supports_device(input.device):
        raise ValueError(
            f"piper_kernels::linear_projections requires a supported GPU, got {input.device}"
        )

    leading = input.shape[:-1]
    rows = math.prod(leading)
    hidden_size = input.shape[-1]
    if (
        rows == 0
        or hidden_size == 0
        or input.dtype not in _SUPPORTED_DTYPES
        or rows > _MAX_NARROW_FUSED_ROWS
    ):
        with torch.amp.autocast(device_type=input.device.type, enabled=False):
            return [F.linear(input, w, b) for w, b in zip(weights, biases, strict=True)]

    resolved_x = torch.resolve_neg(torch.resolve_conj(input))
    resolved_ws = [torch.resolve_neg(torch.resolve_conj(w)) for w in weights]
    resolved_bs = [None if b is None else torch.resolve_neg(torch.resolve_conj(b)) for b in biases]
    x_2d = _flatten_2d(resolved_x)
    target = AcceleratorTarget.from_device(input.device)
    fence_opts = lds_only_fence_options(target.is_amd_hip)

    results: list[torch.Tensor | None] = [None] * len(weights)
    non_empty_indices: list[int] = []
    for idx, w in enumerate(resolved_ws):
        if w.shape[0] == 0:
            results[idx] = input.new_empty((*leading, 0))
        else:
            non_empty_indices.append(idx)

    for start in range(0, len(non_empty_indices), _MAX_CHUNK_PROJS):
        chunk = non_empty_indices[start : start + _MAX_CHUNK_PROJS]
        chunk_ws = [resolved_ws[i] for i in chunk]
        chunk_bs = [resolved_bs[i] for i in chunk]
        total_n = sum(w.shape[0] for w in chunk_ws)
        if _should_fuse_chunk(
            len(chunk), rows, total_n, hidden_size, is_cuda=target.is_nvidia_cuda
        ):
            chunk_outs = _launch_chunk_gemv(
                x_2d,
                chunk_ws,
                chunk_bs,
                leading=tuple(int(d) for d in leading),
                fence_opts=fence_opts,
            )
            for idx, out in zip(chunk, chunk_outs, strict=True):
                results[idx] = out
        else:
            with torch.amp.autocast(device_type=input.device.type, enabled=False):
                for idx, w, b in zip(chunk, chunk_ws, chunk_bs, strict=True):
                    results[idx] = F.linear(resolved_x, w, b)

    return [out for out in results if out is not None]


def _autocast_disabled(device: torch.device) -> AbstractContextManager[object]:
    if torch.amp.autocast_mode.is_autocast_available(device.type):
        return torch.amp.autocast(device.type, enabled=False)
    return nullcontext()


def _in_fake_mode() -> bool:
    return detect_fake_mode() is not None


def _as_2d_view(
    tensor: torch.Tensor,
    rows: int | torch.SymInt,
    width: int | torch.SymInt,
    *,
    flatten_groups: bool = False,
) -> torch.Tensor:
    if flatten_groups:
        return tensor.view(rows, width)
    if tensor.ndim == 2:
        return tensor
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    return tensor.view(rows, width)


def _apply_input_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    gate_type: NormGateType,
    broadcast_width: int,
) -> torch.Tensor:
    with _autocast_disabled(x.device):
        calc_dtype = (
            torch.float64
            if x.dtype is torch.float64 or gate.dtype is torch.float64
            else torch.float32
        )
        gate_f = gate.to(dtype=calc_dtype)
        if broadcast_width > 1:
            gate_f = gate_f.repeat_interleave(broadcast_width, dim=-1)
        gate_act = torch.sigmoid(gate_f) if gate_type == "sigmoid" else F.silu(gate_f)
        return (x.to(dtype=calc_dtype) * gate_act).to(dtype=x.dtype)


def _apply_norm_or_residual_fallback(
    input: torch.Tensor,  # noqa: A002
    norm_spec: NormSpec,
    *,
    residual_only: bool = False,
) -> torch.Tensor:
    if norm_spec.has_rms_norm or norm_spec.input_norm is not None:
        if (
            not residual_only
            and norm_spec.has_rms_norm
            and norm_spec.grouped_in_row
            and not norm_spec.flatten_groups
        ):
            assert norm_spec.norm is not None
            assert norm_spec.weight is not None
            g, h = norm_spec.weight.shape
            gate_in = None if norm_spec.gate is None else norm_spec.gate.unflatten(-1, (g, h))
            res_in = (
                None if norm_spec.residual is None else norm_spec.residual.unflatten(-1, (g, h))
            )
            direct_out = (
                norm_spec.norm_out.unflatten(-1, (g, h))
                if norm_spec.norm_out is not None and norm_spec.norm_out.is_contiguous()
                else None
            )
            norm_in = (
                norm_spec.norm
                if gate_in is None
                else Norm._create(
                    name="rms",
                    weight=norm_spec.weight,
                    bias=None,
                    eps=norm_spec.eps,
                    weight_offset=norm_spec.weight_offset,
                    gate=gate_in,
                    gate_type=norm_spec.gate_type,
                    norm_before_gate=norm_spec.norm_before_gate,
                )
            )
            with _autocast_disabled(input.device):
                out_unflat = rms_norm_impl(
                    input.unflatten(-1, (g, h)), norm_in, residual=res_in, out=direct_out
                )
            wrote_directly = direct_out is not None and out_unflat is direct_out
            out = out_unflat.flatten(-2)
        else:
            norm_arg = None if residual_only else norm_spec.norm
            direct_out = (
                norm_spec.residual
                if (norm_arg is None and (residual_only or norm_spec.gate is not None))
                else (
                    norm_spec.norm_out
                    if norm_spec.norm_out is not None and norm_spec.norm_out.is_contiguous()
                    else None
                )
            )
            with _autocast_disabled(input.device):
                out = rms_norm_impl(
                    input,
                    norm_arg,
                    residual=norm_spec.residual,
                    input_norm=norm_spec.input_norm,
                    out=direct_out,
                )
            wrote_directly = direct_out is not None and out is direct_out
        if not residual_only and norm_spec.norm_out is not None and input.device.type != "meta":
            if wrote_directly:
                if not torch.compiler.is_compiling():
                    torch.autograd.graph.increment_version(norm_spec.norm_out)
            else:
                norm_spec.norm_out.copy_(out)
        if residual_only:
            return out
        current = out.flatten(-2) if norm_spec.flatten_groups else out
        if not norm_spec.has_rms_norm and norm_spec.gate is not None:
            return _apply_input_gate(
                current, norm_spec.gate, norm_spec.gate_type, norm_spec.gate_broadcast_width
            )
        return current
    current = input
    if norm_spec.residual is not None:
        residual = norm_spec.residual
        if current.device.type == "meta" or (
            not isinstance(current.numel(), torch.SymInt) and current.numel() == 0
        ):
            return torch.empty(current.shape, dtype=current.dtype, device=current.device)
        with _autocast_disabled(current.device):
            updated = (residual.to(torch.float32) + current.to(torch.float32)).to(residual.dtype)
            residual.copy_(updated)
            current = updated
    if not residual_only and norm_spec.gate is not None:
        return _apply_input_gate(
            current, norm_spec.gate, norm_spec.gate_type, norm_spec.gate_broadcast_width
        )
    return current


def apply_collective_norm_or_residual(
    input: torch.Tensor,  # noqa: A002
    collective_spec: CollectiveSpec | None,
    norm_spec: NormSpec | None,
    *,
    residual_only: bool = False,
) -> torch.Tensor:
    """Apply optional collective all-reduce, sandwich norm, residual add, RMSNorm, and gate."""
    if collective_spec is None:
        return (
            input
            if norm_spec is None
            else _apply_norm_or_residual_fallback(input, norm_spec, residual_only=residual_only)
        )
    mb = collective_spec.mailbox
    if norm_spec is None:
        return all_reduce(input, mb, timeout_ns=collective_spec.timeout_ns)
    if residual_only:
        return all_reduce(
            input,
            mb,
            residual=norm_spec.residual,
            input_norm=norm_spec.input_norm,
            timeout_ns=collective_spec.timeout_ns,
        )
    if norm_spec.weight is not None and norm_spec.weight.ndim == 2:
        reduced = all_reduce(input, mb, timeout_ns=collective_spec.timeout_ns)
        return (
            (reduced.flatten(-2) if norm_spec.flatten_groups else reduced)
            if mb._is_warmup_only()
            else _apply_norm_or_residual_fallback(reduced, norm_spec)
        )
    if not norm_spec.has_rms_norm and norm_spec.gate is not None:
        reduced = all_reduce(
            input,
            mb,
            residual=norm_spec.residual,
            input_norm=norm_spec.input_norm,
            timeout_ns=collective_spec.timeout_ns,
        )
        return (
            reduced
            if mb._is_warmup_only()
            else _apply_input_gate(
                reduced, norm_spec.gate, norm_spec.gate_type, norm_spec.gate_broadcast_width
            )
        )
    norm_out = norm_spec.norm_out
    out_arg = norm_out if (norm_out is not None and norm_out.is_contiguous()) else None
    result = all_reduce(
        input,
        mb,
        out=out_arg,
        residual=norm_spec.residual,
        input_norm=norm_spec.input_norm,
        norm=norm_spec.norm,
        timeout_ns=collective_spec.timeout_ns,
    )
    if not mb._is_warmup_only() and norm_out is not None and out_arg is None and result.numel() > 0:
        norm_out.copy_(result)
    return result


def _prepare_unquantized_activation(
    input: torch.Tensor,  # noqa: A002
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    activation: Activation | None,
) -> PreparedActivation:
    activated = apply_activation(input, activation)
    if activated.dtype is not logical_dtype:
        activated = activated.to(dtype=logical_dtype)
    return PreparedActivation(
        format="unquantized",
        data=activated,
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
    )


def _try_fused_convrot_int8_collective(
    input: torch.Tensor,  # noqa: A002
    *,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    rows: int | torch.SymInt,
    group_size: int,
    input_scale_source: torch.Tensor | None,
    collective_spec: CollectiveSpec,
    norm_spec: NormSpec | None,
) -> PreparedActivation | None:
    if (
        input.device.type != "cuda"
        or _in_fake_mode()
        or isinstance(rows, torch.SymInt)
        or isinstance(in_features, torch.SymInt)
        or (norm_spec is not None and norm_spec.weight is not None and norm_spec.weight.ndim == 2)
        or (norm_spec is not None and not norm_spec.has_rms_norm and norm_spec.gate is not None)
        or not runtime.supports_device(input.device)
    ):
        return None
    if input_scale_source is not None and (
        input_scale_source.is_neg() or input_scale_source.is_conj()
    ):
        return None
    mb = collective_spec.mailbox
    warmup_only = mb._is_warmup_only()
    if warmup_only and (mb._is_fake_or_meta() or isinstance(input, FakeTensor)):
        return PreparedActivation(
            format="convrot_int8",
            data=input.new_empty((*leading_shape, in_features), dtype=torch.int8),
            logical_dtype=logical_dtype,
            leading_shape=leading_shape,
            in_features=in_features,
            scale=input.new_empty(leading_shape, dtype=torch.float32),
            group_size=group_size,
            input_scale_source=input_scale_source,
        )
    if not can_fuse_all_reduce_rows(
        rows,
        in_features,
        input.element_size(),
        slot_bytes=mb.specs.slot_bytes,
        max_blocks=mb.specs.max_blocks,
    ):
        return None

    inp_2d = _as_2d_view(input, rows, in_features)
    res_2d = (
        None
        if (norm_spec is None or norm_spec.residual is None)
        else _as_2d_view(norm_spec.residual, rows, in_features)
    )
    gate_2d: torch.Tensor | None = None
    if norm_spec is not None and norm_spec.gate is not None:
        if _can_view_2d(norm_spec.gate):
            gate_2d = _as_2d_view(norm_spec.gate, rows, in_features)
        elif warmup_only:
            gate_2d = torch.empty(
                (rows, in_features),
                dtype=norm_spec.gate.dtype,
                device=norm_spec.gate.device,
            )
        else:
            gate_2d = _as_2d_view(norm_spec.gate.contiguous(), rows, in_features)
    norm_out_2d = (
        None
        if (norm_spec is None or norm_spec.norm_out is None)
        else _as_2d_view(norm_spec.norm_out, rows, in_features)
    )
    with _autocast_disabled(input.device):
        q_2d, s_1d = int8_weight_dispatch.all_reduce_rms_norm_rotate_quantize_input(
            inp_2d,
            group_size,
            mb.data_ptrs,
            mb.flag_ptrs,
            mb.state,
            rank=mb.rank,
            world_size=mb.world_size,
            slot_bytes=mb.specs.slot_bytes,
            num_slots=mb.specs.num_slots,
            flag_row_stride=mb.specs.flag_row_stride,
            is_p2p_push=mb.transport == "p2p_push",
            timeout_ns=collective_spec.timeout_ns,
            residual_2d=res_2d,
            input_norm=None if norm_spec is None else norm_spec.input_norm,
            has_rms_norm=False if norm_spec is None else norm_spec.has_rms_norm,
            norm_weight=None if norm_spec is None else norm_spec.weight,
            norm_eps=1e-6 if norm_spec is None else norm_spec.eps,
            norm_weight_offset=0.0 if norm_spec is None else norm_spec.weight_offset,
            norm_gate_2d=gate_2d,
            norm_gate_type="silu" if norm_spec is None else norm_spec.gate_type,
            norm_before_gate=True if norm_spec is None else norm_spec.norm_before_gate,
            norm_out_2d=norm_out_2d,
            input_scale=input_scale_source,
            warmup_only=warmup_only,
        )
    if norm_spec is not None and not warmup_only:
        if norm_spec.residual is not None:
            torch.autograd.graph.increment_version(norm_spec.residual)
        if norm_spec.norm_out is not None:
            torch.autograd.graph.increment_version(norm_spec.norm_out)
    return PreparedActivation(
        format="convrot_int8",
        data=q_2d.view((*leading_shape, in_features)),
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
        scale=s_1d.view(leading_shape),
        group_size=group_size,
        input_scale_source=input_scale_source,
    )


def _try_fused_convrot_int8_norm(
    input: torch.Tensor,  # noqa: A002
    *,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    rows: int | torch.SymInt,
    group_size: int,
    input_scale_source: torch.Tensor | None,
    norm_spec: NormSpec,
) -> PreparedActivation | None:
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and _in_fake_mode()
    flatten_groups = norm_spec.flatten_groups
    grouped_ok = True
    if norm_spec.weight is not None and norm_spec.weight.ndim == 2:
        g_dim, h_dim = norm_spec.weight.shape
        if isinstance(g_dim, torch.SymInt) or isinstance(h_dim, torch.SymInt):
            grouped_ok = False
        elif norm_spec.grouped_in_row:
            grouped_ok = int8_weight_dispatch.can_fuse_grouped_in_row(g_dim, h_dim, group_size)
        else:
            grouped_ok = g_dim > 0 and h_dim > 0
    triton_ok = (
        grouped_ok
        and input.device.type == "cuda"
        and not is_standalone_fake
        and not isinstance(in_features, torch.SymInt)
        and _can_view_2d(input, flatten_groups=flatten_groups)
        and (
            norm_spec.residual is None
            or _can_view_2d(norm_spec.residual, flatten_groups=flatten_groups)
        )
        and (norm_spec.gate is None or _can_view_2d(norm_spec.gate, flatten_groups=flatten_groups))
        and (
            norm_spec.norm_out is None
            or _can_view_2d(norm_spec.norm_out, flatten_groups=flatten_groups)
        )
    )
    if triton_ok and not is_compiling:
        read_tensors = tuple(
            t
            for t in (
                input,
                norm_spec.weight,
                norm_spec.input_norm_weight,
                norm_spec.gate,
                input_scale_source,
            )
            if t is not None
        )
        if any(t.is_neg() or t.is_conj() for t in read_tensors):
            triton_ok = False
    if not (triton_ok and (is_compiling or runtime.supports_device(input.device))):
        return None
    inp = torch.resolve_neg(torch.resolve_conj(input)) if is_compiling else input
    n_weight = (
        torch.resolve_neg(torch.resolve_conj(norm_spec.weight))
        if is_compiling and norm_spec.weight is not None
        else norm_spec.weight
    )
    n_gate = (
        torch.resolve_neg(torch.resolve_conj(norm_spec.gate))
        if is_compiling and norm_spec.gate is not None
        else norm_spec.gate
    )
    static_scale = (
        torch.resolve_neg(torch.resolve_conj(input_scale_source))
        if is_compiling and input_scale_source is not None
        else input_scale_source
    )
    inp_2d = _as_2d_view(inp, rows, in_features, flatten_groups=flatten_groups)
    res_2d = (
        None
        if norm_spec.residual is None
        else _as_2d_view(norm_spec.residual, rows, in_features, flatten_groups=flatten_groups)
    )
    gate_cols = (
        in_features
        if norm_spec.gate_broadcast_width == 1
        else (in_features // norm_spec.gate_broadcast_width)
    )
    gate_2d = (
        None
        if n_gate is None
        else _as_2d_view(n_gate, rows, gate_cols, flatten_groups=flatten_groups)
    )
    norm_out_2d = (
        None
        if norm_spec.norm_out is None
        else _as_2d_view(norm_spec.norm_out, rows, in_features, flatten_groups=flatten_groups)
    )
    with _autocast_disabled(input.device):
        q_2d, s_1d = int8_weight_dispatch.rms_norm_rotate_quantize_input(
            inp_2d,
            group_size,
            residual_2d=res_2d,
            input_norm=norm_spec.input_norm,
            has_rms_norm=norm_spec.has_rms_norm,
            norm_weight=n_weight,
            norm_eps=norm_spec.eps,
            norm_weight_offset=norm_spec.weight_offset,
            norm_gate_2d=gate_2d,
            norm_gate_type=norm_spec.gate_type,
            norm_before_gate=norm_spec.norm_before_gate,
            gate_broadcast_width=norm_spec.gate_broadcast_width,
            norm_out_2d=norm_out_2d,
            input_scale=static_scale,
            grouped_in_row=norm_spec.grouped_in_row,
        )
    if not is_compiling:
        if norm_spec.residual is not None:
            torch.autograd.graph.increment_version(norm_spec.residual)
        if norm_spec.norm_out is not None:
            torch.autograd.graph.increment_version(norm_spec.norm_out)
    return PreparedActivation(
        format="convrot_int8",
        data=q_2d.view((*leading_shape, in_features)),
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
        scale=s_1d.view(leading_shape),
        group_size=group_size,
        input_scale_source=input_scale_source,
    )


def _prepare_convrot_int8(
    input: torch.Tensor,  # noqa: A002
    *,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    group_size: int,
    activation: Activation | None = None,
    input_scale_source: torch.Tensor | None = None,
    norm_spec: NormSpec | None = None,
    collective_spec: CollectiveSpec | None = None,
) -> PreparedActivation:
    require_quantized_linear_device(input, subject="ConvRot INT8 input preparation requires")
    if norm_spec is not None or collective_spec is not None:
        rows = math.prod(leading_shape)
        if (
            input.device.type == "meta"
            or (not isinstance(rows, torch.SymInt) and rows == 0)
            or (not isinstance(in_features, torch.SymInt) and in_features == 0)
        ):
            return PreparedActivation(
                format="convrot_int8",
                data=input.new_empty((*leading_shape, in_features), dtype=torch.int8),
                logical_dtype=logical_dtype,
                leading_shape=leading_shape,
                in_features=in_features,
                scale=input.new_empty(leading_shape, dtype=torch.float32),
                group_size=group_size,
                input_scale_source=input_scale_source,
            )
        source = input
        if collective_spec is not None:
            if activation is None:
                fused = _try_fused_convrot_int8_collective(
                    input,
                    logical_dtype=logical_dtype,
                    leading_shape=leading_shape,
                    in_features=in_features,
                    rows=rows,
                    group_size=group_size,
                    input_scale_source=input_scale_source,
                    collective_spec=collective_spec,
                    norm_spec=norm_spec,
                )
                if fused is not None:
                    return fused
            source = all_reduce(
                input, collective_spec.mailbox, timeout_ns=collective_spec.timeout_ns
            )
            if collective_spec.mailbox._is_warmup_only():
                return PreparedActivation(
                    format="convrot_int8",
                    data=input.new_empty((*leading_shape, in_features), dtype=torch.int8),
                    logical_dtype=logical_dtype,
                    leading_shape=leading_shape,
                    in_features=in_features,
                    scale=input.new_empty(leading_shape, dtype=torch.float32),
                    group_size=group_size,
                    input_scale_source=input_scale_source,
                )
        if norm_spec is not None:
            if activation is None:
                fused = _try_fused_convrot_int8_norm(
                    source,
                    logical_dtype=logical_dtype,
                    leading_shape=leading_shape,
                    in_features=in_features,
                    rows=rows,
                    group_size=group_size,
                    input_scale_source=input_scale_source,
                    norm_spec=norm_spec,
                )
                if fused is not None:
                    return fused
            source = _apply_norm_or_residual_fallback(source, norm_spec)
    else:
        source = input.resolve_neg().resolve_conj()

    with _autocast_disabled(source.device):
        qdata, row_scales = int8_ops.prepare_input(
            source,
            group_size,
            None if activation is None else activation.name,
            input_scale_source,
            up_first=False if activation is None else activation._up_first,
            act_params=pack_activation_op_params(activation),
        )
    return PreparedActivation(
        format="convrot_int8",
        data=qdata,
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
        scale=row_scales,
        group_size=group_size,
        input_scale_source=input_scale_source,
    )


def _prepare_stacked_unquantized_input(
    converted_input: torch.Tensor,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    norm_spec: NormSpec | None,
    collective_spec: CollectiveSpec | None,
) -> PreparedActivation:
    is_fake = (
        _in_fake_mode()
        or isinstance(converted_input, FakeTensor)
        or _is_fake_tensor(converted_input)
    )
    if converted_input.device.type not in ("cuda", "meta") or (
        converted_input.device.type == "cuda"
        and not torch.compiler.is_compiling()
        and not is_fake
        and not runtime.supports_device(converted_input.device)
    ):
        raise ValueError(
            "MoE input preparation requires a supported CUDA or ROCm GPU, "
            f"got {converted_input.device}"
        )
    rows = math.prod(leading_shape)
    if (isinstance(rows, int) and rows == 0) or converted_input.device.type == "meta":
        return PreparedActivation(
            format="unquantized",
            data=converted_input.new_empty((*leading_shape, in_features), dtype=logical_dtype),
            logical_dtype=logical_dtype,
            leading_shape=leading_shape,
            in_features=in_features,
        )
    source = apply_collective_norm_or_residual(converted_input, collective_spec, norm_spec)
    if collective_spec is not None and collective_spec.mailbox._is_warmup_only():
        return PreparedActivation(
            format="unquantized",
            data=converted_input.new_empty((*leading_shape, in_features), dtype=logical_dtype),
            logical_dtype=logical_dtype,
            leading_shape=leading_shape,
            in_features=in_features,
        )
    resolved = source.resolve_neg().resolve_conj()
    needs_clone = (
        not resolved.is_contiguous()
        or (norm_spec is None and collective_spec is None)
        or (norm_spec is not None and norm_spec.norm_out is not None)
    )
    data = resolved.clone(memory_format=torch.contiguous_format) if needs_clone else resolved
    return PreparedActivation(
        format="unquantized",
        data=data,
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
    )


def prepare_validated_input(
    converted_input: torch.Tensor,
    converted_weight: torch.Tensor,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    activation: Activation | None,
    norm_spec: NormSpec | None = None,
    collective_spec: CollectiveSpec | None = None,
) -> PreparedActivation:
    """Prepare a validated input tensor for unquantized, stacked, INT8, or Trellis weights."""
    if is_convrot_int8(converted_weight):
        return _prepare_convrot_int8(
            converted_input,
            logical_dtype=converted_weight.dtype,
            leading_shape=leading_shape,
            in_features=in_features,
            group_size=converted_weight.group_size,
            activation=activation,
            input_scale_source=converted_weight.act_per_tensor_scale,
            norm_spec=norm_spec,
            collective_spec=collective_spec,
        )

    if is_convrot_trellis(converted_weight):
        if converted_input.device.type not in ("cuda", "meta"):
            raise ValueError(
                "ConvRot Trellis input preparation requires a supported CUDA or ROCm GPU, "
                f"got {converted_input.device}"
            )
        return _prepare_convrot_int8(
            converted_input,
            logical_dtype=converted_weight.dtype,
            leading_shape=leading_shape,
            in_features=in_features,
            group_size=converted_weight.group_size,
            activation=activation,
            input_scale_source=None,
            norm_spec=norm_spec,
            collective_spec=collective_spec,
        )

    if converted_weight.ndim == 3:
        return _prepare_stacked_unquantized_input(
            converted_input,
            converted_weight.dtype,
            leading_shape,
            in_features,
            norm_spec,
            collective_spec,
        )

    converted_input = apply_collective_norm_or_residual(converted_input, collective_spec, norm_spec)
    if collective_spec is not None and collective_spec.mailbox._is_warmup_only():
        return PreparedActivation(
            format="unquantized",
            data=converted_input.new_empty(
                (*leading_shape, in_features), dtype=converted_weight.dtype
            ),
            logical_dtype=converted_weight.dtype,
            leading_shape=leading_shape,
            in_features=in_features,
        )

    return _prepare_unquantized_activation(
        converted_input,
        converted_weight.dtype,
        leading_shape,
        in_features,
        activation,
    )


def require_quantized_linear_device(
    device_tensor: torch.Tensor,
    *,
    subject: str = "Quantized linear projections require",
) -> None:
    """Validate that a quantized linear projection runs on a supported GPU or meta device."""
    if device_tensor.device.type not in ("cuda", "meta"):
        raise ValueError(f"{subject} a supported CUDA or ROCm GPU, got {device_tensor.device}")
    if device_tensor.device.type == "cuda" and (
        torch.compiler.is_compiling()
        or not (isinstance(device_tensor, FakeTensor) or _is_fake_tensor(device_tensor))
    ):
        int8_backend.require_linear_backend(device_tensor)


def _execute_convrot_int8_prepared(
    prepared: PreparedActivation,
    weight: ConvRotInt8Tensor,
    canonical_bias: torch.Tensor | None,
) -> torch.Tensor:
    assert prepared.scale is not None
    if prepared.data.device.type == "meta":
        return prepared.data.new_empty(
            (*prepared.leading_shape, weight.shape[0]), dtype=prepared.logical_dtype
        )
    if prepared.data.device.type != "cuda":
        raise ValueError(
            f"ConvRot INT8 linear requires a supported CUDA or ROCm GPU, got {prepared.data.device}"
        )
    return int8_ops.run_prepared_linear(
        prepared.data,
        prepared.scale,
        weight.qdata,
        weight.scale,
        canonical_bias,
        prepared.logical_dtype,
    )


def execute_validated_linear_prepared(
    prepared: PreparedActivation,
    weight: torch.Tensor,
    canonical_bias: torch.Tensor | None,
) -> torch.Tensor:
    """Execute one validated prepared linear projection for unquantized, INT8, or Trellis weight."""
    if is_convrot_int8(weight):
        return _execute_convrot_int8_prepared(prepared, weight, canonical_bias)

    if is_convrot_trellis(weight):
        assert prepared.scale is not None
        return trellis_ops.run_prepared_linear(
            prepared.data, prepared.scale, weight, canonical_bias
        )

    return F.linear(prepared.data, weight, canonical_bias)


def _weight_prep_descriptor(weight: torch.Tensor) -> PrepDescriptor:
    if is_convrot_int8(weight):
        return (
            "convrot_int8",
            weight.dtype,
            weight.group_size,
            weight.act_per_tensor_scale,
        )
    if is_convrot_trellis(weight):
        return ("convrot_int8", weight.dtype, weight.group_size, None)
    return ("unquantized", weight.dtype, 0, None)


def _descriptors_match(left: PrepDescriptor, right: PrepDescriptor) -> bool:
    l_fmt, l_dtype, l_gs, l_scale = left
    r_fmt, r_dtype, r_gs, r_scale = right
    return (
        l_fmt == r_fmt
        and l_dtype is r_dtype
        and l_gs == r_gs
        and same_tensor_storage(l_scale, r_scale)
    )


def _find_matching_prepared_index(
    cache: list[tuple[PrepDescriptor, PreparedActivation]],
    descriptor: PrepDescriptor,
) -> int | None:
    for idx, (cached_descriptor, _prepared) in enumerate(cache):
        if _descriptors_match(cached_descriptor, descriptor):
            return idx
    return None


def convert_projection_specs(
    validated_specs: Sequence[ValidatedProjectionSpec],
    *,
    warmup_only: bool = False,
) -> tuple[list[PreparedSpec], int]:
    """Cast validated sibling weights/biases and count distinct input-preparation formats."""
    prepared_specs: list[PreparedSpec] = []
    unique_descriptors: list[PrepDescriptor] = []
    for weight, weight_dtype, bias, bias_dtype, in_features in validated_specs:
        converted_weight = cast_for_autocast(weight, weight_dtype)
        converted_bias = (
            None
            if bias is None
            else cast_for_autocast(bias, bias_dtype if bias_dtype is not None else bias.dtype)
        )
        canonical_bias = (
            converted_bias
            if (
                converted_bias is None
                or warmup_only
                or not isinstance(converted_weight, QuantizedWeight)
            )
            else converted_bias.contiguous()
        )
        descriptor = _weight_prep_descriptor(converted_weight)
        if not any(_descriptors_match(existing, descriptor) for existing in unique_descriptors):
            unique_descriptors.append(descriptor)
        prepared_specs.append((converted_weight, canonical_bias, in_features, descriptor))
    return prepared_specs, len(unique_descriptors)


def prepare_projection_inputs(
    converted_input: torch.Tensor,
    prepared_specs: Sequence[PreparedSpec],
    num_unique_descriptors: int,
    leading_shape: tuple[int | torch.SymInt, ...],
    activation: Activation | None,
    norm_spec: NormSpec | None,
    collective_spec: CollectiveSpec | None,
    *,
    warmup_only: bool = False,
) -> list[tuple[int, PreparedActivation]]:
    """Prepare and deduplicate sibling inputs, fusing ``norm_out`` into ConvRot when eligible."""
    cache: list[tuple[PrepDescriptor, PreparedActivation]] = []
    prep_input = converted_input
    prep_norm_spec = norm_spec
    prep_collective_spec = collective_spec
    if (norm_spec is not None or collective_spec is not None) and num_unique_descriptors > 1:
        can_fuse_norm_out = norm_spec is not None and norm_spec.has_rms_norm and activation is None
        quant_spec = (
            next((s for s in prepared_specs if s[3][0] == "convrot_int8"), None)
            if can_fuse_norm_out
            else None
        )
        if quant_spec is not None:
            assert norm_spec is not None
            quant_weight, _, quant_in_features, quant_descriptor = quant_spec
            norm_buf = torch.empty(
                converted_input.shape,
                dtype=converted_input.dtype,
                device=converted_input.device,
            )
            fused_prepared = prepare_validated_input(
                converted_input,
                quant_weight,
                leading_shape,
                quant_in_features,
                activation,
                replace(norm_spec, norm_out=norm_buf),
                collective_spec,
            )
            cache.append((quant_descriptor, fused_prepared))
            prep_input = norm_buf.flatten(-2) if norm_spec.flatten_groups else norm_buf
        else:
            prep_input = apply_collective_norm_or_residual(
                converted_input, collective_spec, norm_spec
            )
        if warmup_only:
            return []
        prep_norm_spec = None
        prep_collective_spec = None

    prepared_per_spec: list[tuple[int, PreparedActivation]] = []
    for converted_weight, _canonical_bias, in_features, descriptor in prepared_specs:
        match_idx = _find_matching_prepared_index(cache, descriptor)
        if match_idx is None:
            prepared = prepare_validated_input(
                prep_input,
                converted_weight,
                leading_shape,
                in_features,
                activation,
                prep_norm_spec,
                prep_collective_spec,
            )
            if warmup_only:
                return []
            match_idx = len(cache)
            cache.append((descriptor, prepared))
        prepared_per_spec.append((match_idx, cache[match_idx][1]))
    return prepared_per_spec


def _group_batched_projections(
    prepared_specs: Sequence[PreparedSpec],
    prepared_per_spec: Sequence[tuple[int, PreparedActivation]],
) -> tuple[
    dict[tuple[int, torch.dtype], list[tuple[int, ConvRotInt8Tensor, torch.Tensor | None]]],
    dict[tuple[int, int, torch.dtype], list[tuple[int, ConvRotTrellisTensor, torch.Tensor | None]]],
    dict[tuple[int, torch.dtype], list[tuple[int, torch.Tensor, torch.Tensor | None]]],
]:
    int8_groups: dict[
        tuple[int, torch.dtype],
        list[tuple[int, ConvRotInt8Tensor, torch.Tensor | None]],
    ] = {}
    trellis_groups: dict[
        tuple[int, int, torch.dtype],
        list[tuple[int, ConvRotTrellisTensor, torch.Tensor | None]],
    ] = {}
    float_groups: dict[
        tuple[int, torch.dtype],
        list[tuple[int, torch.Tensor, torch.Tensor | None]],
    ] = {}
    grad_enabled = torch.is_grad_enabled()

    for idx, ((weight, bias, _in_f, _desc), (prep_idx, prepared)) in enumerate(
        zip(prepared_specs, prepared_per_spec, strict=True)
    ):
        if is_convrot_int8(weight):
            int8_groups.setdefault((prep_idx, weight.dtype), []).append((idx, weight, bias))
        elif is_convrot_trellis(weight):
            trellis_groups.setdefault((prep_idx, weight.block_size, weight.dtype), []).append(
                (idx, weight, bias)
            )
        elif (
            not isinstance(weight, QuantizedWeight)
            and weight.device.type in ("cuda", "meta")
            and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and not (
                grad_enabled
                and (
                    prepared.data.requires_grad
                    or weight.requires_grad
                    or (bias is not None and bias.requires_grad)
                )
            )
        ):
            float_groups.setdefault((prep_idx, weight.dtype), []).append((idx, weight, bias))
    return int8_groups, trellis_groups, float_groups


def execute_batched_projections(
    prepared_specs: Sequence[PreparedSpec],
    prepared_per_spec: Sequence[tuple[int, PreparedActivation]],
    *,
    run_unquantized_projections: UnquantizedProjectionsOp,
) -> tuple[torch.Tensor, ...]:
    """Batch compatible sibling INT8, Trellis, and float projections into fused launches."""
    outputs: list[torch.Tensor | None] = [None] * len(prepared_specs)
    int8_groups, trellis_groups, float_groups = _group_batched_projections(
        prepared_specs, prepared_per_spec
    )

    for (_prep_idx, logical_dtype), entries in int8_groups.items():
        if len(entries) < 2:
            continue
        prepared = prepared_per_spec[entries[0][0]][1]
        assert prepared.scale is not None
        batch_outs = int8_ops.run_linear_projections(
            prepared.data,
            prepared.scale,
            [w.qdata for _, w, _ in entries],
            [w.scale for _, w, _ in entries],
            [b for _, _, b in entries],
            logical_dtype,
        )
        for (idx, _, _), out in zip(entries, batch_outs, strict=True):
            outputs[idx] = out

    for (_prep_idx, block_size, logical_dtype), entries in trellis_groups.items():
        if len(entries) < 2:
            continue
        prepared = prepared_per_spec[entries[0][0]][1]
        assert prepared.scale is not None
        batch_outs = trellis_ops.run_linear_projections(
            prepared.data,
            prepared.scale,
            [w for _, w, _ in entries],
            [b for _, _, b in entries],
            block_size=block_size,
            logical_dtype=logical_dtype,
        )
        for (idx, _, _), out in zip(entries, batch_outs, strict=True):
            outputs[idx] = out

    for (_prep_idx, _dtype), entries in float_groups.items():
        if len(entries) < 2 and not _is_single_narrow_gemv_eligible(entries[0][1]):
            continue
        prepared = prepared_per_spec[entries[0][0]][1]
        batch_outs = run_unquantized_projections(
            prepared.data,
            [w for _, w, _ in entries],
            [b for _, _, b in entries],
        )
        for (idx, _, _), out in zip(entries, batch_outs, strict=True):
            outputs[idx] = out

    for idx, ((weight, bias, _in_f, _desc), (_prep_idx, prepared)) in enumerate(
        zip(prepared_specs, prepared_per_spec, strict=True)
    ):
        if outputs[idx] is None:
            outputs[idx] = execute_validated_linear_prepared(prepared, weight, bias)

    return tuple(out for out in outputs if out is not None)


__all__ = [
    "CollectiveSpec",
    "UnquantizedProjectionsOp",
    "apply_collective_norm_or_residual",
    "convert_projection_specs",
    "dispatch_unquantized_linear_projections",
    "execute_batched_projections",
    "execute_validated_linear_prepared",
    "parse_collective_spec",
    "prepare_projection_inputs",
    "prepare_validated_input",
    "require_quantized_linear_device",
]
