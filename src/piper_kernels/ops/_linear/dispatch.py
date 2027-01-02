"""Host execution, floating-point GEMV dispatch, and sibling batching for linear operators."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
import triton
from torch.nn import functional as F  # noqa: N812

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._residual import ResidualAdd, apply_residual_add, validate_residual_add
from piper_kernels._triton import runtime
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    autocast_disabled,
    is_unfused_linear_inputs,
    reject_autograd,
)
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.trellis.tensor import ConvRotTrellisTensor
from piper_kernels.weights._dispatch import QuantizedWeight

from .convrot.int8 import dispatch as int8_dispatch
from .convrot.int8 import ops as int8_ops
from .convrot.trellis import dispatch as trellis_dispatch
from .convrot.trellis import ops as trellis_ops
from .kernels import linear_unquantized_multi_gemv_kernel
from .validation import (
    PreparedSpec,
    is_convrot_int8,
    is_convrot_trellis,
)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_CHUNK_PROJS = 4

type UnquantizedProjectionsOp = Callable[
    [torch.Tensor, Sequence[torch.Tensor], Sequence[torch.Tensor | None]],
    list[torch.Tensor],
]


def _block_m_for_rows(rows: int) -> int:
    return 1 if rows == 1 else (2 if rows == 2 else 4)


def _is_single_narrow_shape(out_features: int, in_features: int) -> bool:
    return 0 < out_features <= 256 and 0 < in_features <= 4096


def _is_single_narrow_gemv_eligible(weight: torch.Tensor) -> bool:
    """Return whether a single floating-point sibling may use the narrow decode GEMV."""
    out_features, in_features = weight.shape
    return (
        isinstance(out_features, int)
        and isinstance(in_features, int)
        and _is_single_narrow_shape(out_features, in_features)
    )


def _should_fuse_chunk(
    chunk_len: int,
    rows: int,
    total_n: int,
    hidden_size: int,
    *,
    is_cuda: bool = False,
) -> bool:
    """Choose fused SIMT multi-GEMV vs. unfused BLAS via a 2-regime hardware roofline.

    1. Wide memory-bound regime (multi-proj, M <= 2 CUDA / M <= 4 ROCm): both paths are
       weight-DRAM bound and fusing eliminates duplicate input reads and extra BLAS launches.
    2. Compute/launch-crossover regime (K <= 4096 single / K <= 8192 multi for serial K-loops,
       K floored to one block_k=512 tile): SIMT cost scales with padded MACs while BLAS pays
       fixed launch/WMMA latency (~2^21 MACs single, ~2^22 MACs/sibling multi).
    """
    if chunk_len >= 2 and rows <= (2 if is_cuda else 4):
        return True
    block_m = _block_m_for_rows(rows)
    padded_rows = ((rows + block_m - 1) // block_m) * block_m
    macs = padded_rows * total_n * max(hidden_size, 512)
    if chunk_len >= 2:
        return hidden_size <= 8192 and macs <= (1 << 22) * chunk_len
    if not _is_single_narrow_shape(total_n, hidden_size):
        return False
    return macs < (1 << 21) if is_cuda else macs <= (1 << 21)


def _flatten_2d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == 2:
        return tensor
    return tensor.reshape(-1, tensor.shape[-1])


def _run_blas_projections(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
) -> list[torch.Tensor]:
    with autocast_disabled(x.device):
        return [F.linear(x, w, b) for w, b in zip(weights, biases, strict=True)]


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
    outs = [torch.empty((rows, w.shape[0]), dtype=x_2d.dtype, device=x_2d.device) for w in weights]
    fallback_bias = next((b for b in biases if b is not None), outs[0])
    bias_mask = sum((1 << idx) for idx, b in enumerate(biases) if b is not None)
    p0, p1, p2, p3 = (
        (
            w,
            fallback_bias if b is None else b,
            o,
            w.shape[0] if idx < num_projs else 0,
            w.stride(0),
            w.stride(1),
            b.stride(0) if idx < num_projs and b is not None else 0,
        )
        for idx in range(_MAX_CHUNK_PROJS)
        for i in (min(idx, num_projs - 1),)
        for w, b, o in ((weights[i], biases[i], outs[i]),)
    )

    block_m = _block_m_for_rows(rows)
    max_bk = 256 if x_2d.dtype is torch.float32 else 512
    block_k = min(max_bk, max(64, triton.next_power_of_2(hidden_size)))
    grid = (sum(w.shape[0] for w in weights), triton.cdiv(rows, block_m))
    with device_context(x_2d.device):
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
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
) -> list[torch.Tensor]:
    """Dispatch validated floating-point sibling projections to fused GEMV or BLAS."""
    if not runtime.supports_device(x.device):
        raise ValueError(
            f"piper_kernels::linear_projections requires a supported GPU, got {x.device}"
        )

    leading = x.shape[:-1]
    rows = math.prod(leading)
    hidden_size = x.shape[-1]
    if rows == 0 or hidden_size == 0 or x.dtype not in _SUPPORTED_DTYPES:
        return _run_blas_projections(x, weights, biases)

    target = AcceleratorTarget.from_device(x.device)
    non_empty = [idx for idx, w in enumerate(weights) if w.shape[0] > 0]
    plan = [
        (
            chunk,
            _should_fuse_chunk(
                len(chunk),
                rows,
                sum(weights[i].shape[0] for i in chunk),
                hidden_size,
                is_cuda=target.is_nvidia_cuda,
            ),
        )
        for start in range(0, len(non_empty), _MAX_CHUNK_PROJS)
        for chunk in (non_empty[start : start + _MAX_CHUNK_PROJS],)
    ]
    if not any(fuse for _, fuse in plan):
        return _run_blas_projections(x, weights, biases)

    resolved_x = torch.resolve_neg(torch.resolve_conj(x))
    resolved_ws = [torch.resolve_neg(torch.resolve_conj(w)) for w in weights]
    resolved_bs = [None if b is None else torch.resolve_neg(torch.resolve_conj(b)) for b in biases]
    x_2d = _flatten_2d(resolved_x)
    fence_opts = lds_only_fence_options(target)

    results: list[torch.Tensor | None] = [
        x.new_empty((*leading, 0)) if w.shape[0] == 0 else None for w in resolved_ws
    ]
    for chunk, fuse in plan:
        chunk_ws = [resolved_ws[i] for i in chunk]
        chunk_bs = [resolved_bs[i] for i in chunk]
        chunk_outs = (
            _launch_chunk_gemv(x_2d, chunk_ws, chunk_bs, leading=leading, fence_opts=fence_opts)
            if fuse
            else _run_blas_projections(resolved_x, chunk_ws, chunk_bs)
        )
        for idx, out in zip(chunk, chunk_outs, strict=True):
            results[idx] = out
    return [out for out in results if out is not None]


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


def _execute_prepared_with_residual(
    prepared: PreparedActivation,
    weight: torch.Tensor,
    canonical_bias: torch.Tensor | None,
    residual_add: ResidualAdd,
    row_offset: int,
) -> torch.Tensor:
    out_features = weight.shape[0]
    validate_residual_add(
        prepared.data,
        residual_add,
        out_features,
        dtype=prepared.logical_dtype,
        row_offset=row_offset,
    )
    reject_autograd(weight, canonical_bias, operator="linear")
    rows = math.prod(prepared.leading_shape)
    if prepared.data.device.type == "meta":
        out_2d = residual_add.output.view(math.prod(residual_add.output.shape[:-1]), out_features)
        return out_2d[row_offset : row_offset + rows].view(*prepared.leading_shape, out_features)
    if prepared.format == "unquantized":
        proj = F.linear(prepared.data, weight, canonical_bias)
        result = apply_residual_add(proj, residual_add, row_offset)
    elif is_convrot_int8(weight):
        assert prepared.scale is not None
        result = int8_dispatch.require_linear_backend(prepared.data).linear_prepared_residual(
            prepared.data,
            prepared.scale,
            weight.qdata,
            weight.scale,
            canonical_bias,
            residual_add,
            row_offset=row_offset,
        )
    else:
        assert is_convrot_trellis(weight)
        assert prepared.scale is not None
        proj = trellis_ops.run_prepared_linear(
            prepared.data, prepared.scale, weight, canonical_bias
        )
        result = apply_residual_add(proj, residual_add, row_offset)
    torch.autograd.graph.increment_version(residual_add.output)
    return result


def _execute_prepared_into_out(
    prepared: PreparedActivation,
    weight: torch.Tensor,
    canonical_bias: torch.Tensor | None,
    out: torch.Tensor,
) -> torch.Tensor:
    expected_shape = (*prepared.leading_shape, weight.shape[0])
    if (
        out.shape != expected_shape
        or out.dtype is not prepared.logical_dtype
        or out.device != prepared.data.device
        or not out.is_contiguous()
        or out.is_neg()
        or out.is_conj()
    ):
        raise ValueError(
            f"Linear output buffer must be contiguous {expected_shape} "
            f"({prepared.logical_dtype}) on {prepared.data.device}"
        )
    if prepared.format == "unquantized" and (
        isinstance(weight, QuantizedWeight) or is_unfused_linear_inputs()
    ):
        out.copy_(F.linear(prepared.data, weight, canonical_bias))
        return out
    if is_convrot_int8(weight):
        assert prepared.scale is not None
        int8_dispatch.require_linear_backend(prepared.data).linear_prepared(
            prepared.data,
            prepared.scale,
            weight.qdata,
            weight.scale,
            canonical_bias,
            prepared.logical_dtype,
            out=out,
        )
        torch.autograd.graph.increment_version(out)
        return out

    if is_convrot_trellis(weight):
        assert prepared.scale is not None
        trellis_dispatch.linear_prepared(
            prepared.data,
            prepared.scale,
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            canonical_bias,
            weight.block_size,
            prepared.logical_dtype,
            out=out,
        )
        torch.autograd.graph.increment_version(out)
        return out

    rows = math.prod(prepared.leading_shape)
    in_2d = prepared.data.reshape(rows, prepared.in_features)
    out_2d = out.view(rows, weight.shape[0])
    weight_resolved = (
        torch.resolve_neg(torch.resolve_conj(weight))
        if (weight.is_neg() or weight.is_conj())
        else weight
    )
    if canonical_bias is None:
        torch.mm(in_2d, weight_resolved.T, out=out_2d)
    else:
        bias_cast = (
            canonical_bias
            if canonical_bias.dtype is prepared.logical_dtype
            else canonical_bias.to(dtype=prepared.logical_dtype)
        )
        torch.addmm(bias_cast, in_2d, weight_resolved.T, out=out_2d)
    return out


def execute_validated_linear_prepared(
    prepared: PreparedActivation,
    weight: torch.Tensor,
    canonical_bias: torch.Tensor | None,
    *,
    out: torch.Tensor | None = None,
    residual_add: ResidualAdd | None = None,
    row_offset: int = 0,
) -> torch.Tensor:
    """Execute one validated prepared linear projection for unquantized, INT8, or Trellis weight.

    When ``out`` is supplied (contiguous eager GPU ``(*leading_shape, out_features)`` buffer),
    writes directly into caller storage and bumps autograd version counters for native Triton
    launches. When ``residual_add`` is supplied (``out`` must be ``None``), fuses the residual
    epilogue directly into the ConvRot INT8 GEMM or applies the zero-scratch Triton residual
    update for Trellis/unquantized weights and bumps autograd version on ``residual_add.output``.
    """
    if residual_add is not None:
        if out is not None:
            raise ValueError("Cannot specify both out and residual_add")
        return _execute_prepared_with_residual(
            prepared, weight, canonical_bias, residual_add, row_offset
        )
    if out is not None:
        return _execute_prepared_into_out(prepared, weight, canonical_bias, out)
    if prepared.format == "unquantized":
        return F.linear(prepared.data, weight, canonical_bias)
    if is_convrot_int8(weight):
        return _execute_convrot_int8_prepared(prepared, weight, canonical_bias)
    assert is_convrot_trellis(weight)
    assert prepared.scale is not None
    return trellis_ops.run_prepared_linear(prepared.data, prepared.scale, weight, canonical_bias)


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
    if is_unfused_linear_inputs():
        return tuple(
            execute_validated_linear_prepared(prepared, weight, bias)
            for (weight, bias, _in_f, _desc), (_prep_idx, prepared) in zip(
                prepared_specs, prepared_per_spec, strict=True
            )
        )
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
    "UnquantizedProjectionsOp",
    "dispatch_unquantized_linear_projections",
    "execute_batched_projections",
    "execute_validated_linear_prepared",
]
