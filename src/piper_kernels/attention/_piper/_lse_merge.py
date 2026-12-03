"""Fused multi-wave attention LSE merge Triton kernel and host launchers."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# ruff: noqa: ANN001, ANN202, PLR0124, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext

import torch
import triton
import triton.language as tl
from torch._guards import detect_fake_mode

from piper_kernels._triton import runtime
from piper_kernels._triton.runtime import device_context

REDUCE_NUM_WARPS = 4
_SUPPORTED_LSE_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
MAX_MERGE_WAVES = 8
MERGE_STRIDE_FIELDS: tuple[str, ...] = tuple(
    field
    for wave_idx in range(MAX_MERGE_WAVES)
    for field in (
        f"so0_{wave_idx}",
        f"so1_{wave_idx}",
        f"so2_{wave_idx}",
        f"so3_{wave_idx}",
        f"sod_{wave_idx}",
        f"sl0_{wave_idx}",
        f"sl1_{wave_idx}",
        f"sl2_{wave_idx}",
        f"sl3_{wave_idx}",
    )
)


@triton.jit
def _load_wave_lse(lse_ptr, row, idx, sl, is_contiguous: tl.constexpr):
    if is_contiguous:
        return tl.load(lse_ptr + row).to(tl.float32)
    else:
        i0, i1, i2, i3 = idx
        sl0, sl1, sl2, sl3 = sl
        return tl.load(lse_ptr + i0 * sl0 + i1 * sl1 + i2 * sl2 + i3 * sl3).to(tl.float32)


@triton.jit
def _load_wave_out(out_ptr, row, offs_d, head_dim, idx, so, d_mask, is_contiguous: tl.constexpr):
    if is_contiguous:
        return tl.load(out_ptr + row * head_dim + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    else:
        i0, i1, i2, i3 = idx
        so0, so1, so2, so3, sod = so
        off = i0 * so0 + i1 * so1 + i2 * so2 + i3 * so3 + offs_d * sod
        return tl.load(out_ptr + off, mask=d_mask, other=0.0).to(tl.float32)


@triton.jit
def _reduce_wave_lse(
    lse_ptr,
    row,
    idx,
    sl,
    has_nan,
    has_any,
    max_l,
    is_contiguous: tl.constexpr,
    allow_pos_inf: tl.constexpr,
):
    lse = _load_wave_lse(lse_ptr, row, idx, sl, is_contiguous)
    pos_inf = lse == float("inf")
    is_nan = (lse != lse) | (tl.full((), False, dtype=tl.int1) if allow_pos_inf else pos_inf)
    valid = (lse != -float("inf")) & (~is_nan)
    has_nan = has_nan | is_nan
    has_any = has_any | valid
    max_l = tl.maximum(max_l, tl.where(valid & (~pos_inf), lse, -float("inf")))
    return lse, valid, pos_inf, has_nan, has_any, max_l


@triton.jit
def _store_wave_fill(
    out_dst_ptr,
    row,
    head_dim,
    val,
    block_d: tl.constexpr,
    exact_d: tl.constexpr,
):
    for d_start in range(0, 1 if exact_d else head_dim, block_d):
        offs_d = d_start + tl.arange(0, block_d)
        d_mask = True if exact_d else (offs_d < head_dim)
        vec = tl.full((block_d,), val, dtype=tl.float32)
        tl.store(
            out_dst_ptr + row * head_dim + offs_d,
            vec.to(out_dst_ptr.dtype.element_ty),
            mask=d_mask,
        )


@triton.jit
def _store_wave_copy(
    out_dst_ptr,
    out_src_ptr,
    row,
    head_dim,
    idx,
    so,
    block_d: tl.constexpr,
    exact_d: tl.constexpr,
    is_contiguous: tl.constexpr,
):
    for d_start in range(0, 1 if exact_d else head_dim, block_d):
        offs_d = d_start + tl.arange(0, block_d)
        d_mask = True if exact_d else (offs_d < head_dim)
        vec = _load_wave_out(
            out_src_ptr,
            row,
            offs_d,
            head_dim,
            idx,
            so,
            d_mask,
            is_contiguous,
        )
        tl.store(
            out_dst_ptr + row * head_dim + offs_d,
            vec.to(out_dst_ptr.dtype.element_ty),
            mask=d_mask,
        )


@triton.jit
def _accum_wave_out(
    acc,
    weight,
    valid,
    out_ptr,
    row,
    offs_d,
    head_dim,
    idx,
    so,
    d_mask,
    is_contiguous: tl.constexpr,
):
    if valid:
        acc += weight * _load_wave_out(
            out_ptr,
            row,
            offs_d,
            head_dim,
            idx,
            so,
            d_mask,
            is_contiguous,
        )
    return acc


@triton.jit(do_not_specialize=["dim1", "dim2", "dim3", "head_dim"])
def _merge_two_attention_waves_kernel(  # noqa: PLR0912, PLR0915
    out_dst_ptr,
    lse_dst_ptr,
    out_0_ptr,
    lse_0_ptr,
    out_1_ptr,
    lse_1_ptr,
    out_2_ptr,
    lse_2_ptr,
    out_3_ptr,
    lse_3_ptr,
    out_4_ptr,
    lse_4_ptr,
    out_5_ptr,
    lse_5_ptr,
    out_6_ptr,
    lse_6_ptr,
    out_7_ptr,
    lse_7_ptr,
    dim1,
    dim2,
    dim3,
    head_dim,
    so0_0,
    so1_0,
    so2_0,
    so3_0,
    sod_0,
    sl0_0,
    sl1_0,
    sl2_0,
    sl3_0,
    so0_1,
    so1_1,
    so2_1,
    so3_1,
    sod_1,
    sl0_1,
    sl1_1,
    sl2_1,
    sl3_1,
    so0_2,
    so1_2,
    so2_2,
    so3_2,
    sod_2,
    sl0_2,
    sl1_2,
    sl2_2,
    sl3_2,
    so0_3,
    so1_3,
    so2_3,
    so3_3,
    sod_3,
    sl0_3,
    sl1_3,
    sl2_3,
    sl3_3,
    so0_4,
    so1_4,
    so2_4,
    so3_4,
    sod_4,
    sl0_4,
    sl1_4,
    sl2_4,
    sl3_4,
    so0_5,
    so1_5,
    so2_5,
    so3_5,
    sod_5,
    sl0_5,
    sl1_5,
    sl2_5,
    sl3_5,
    so0_6,
    so1_6,
    so2_6,
    so3_6,
    sod_6,
    sl0_6,
    sl1_6,
    sl2_6,
    sl3_6,
    so0_7,
    so1_7,
    so2_7,
    so3_7,
    sod_7,
    sl0_7,
    sl1_7,
    sl2_7,
    sl3_7,
    block_d: tl.constexpr,
    exact_d: tl.constexpr,
    num_waves: tl.constexpr,
    is_contiguous: tl.constexpr,
    in_place_0: tl.constexpr,
    single_pos_inf_wins: tl.constexpr = False,
):
    """Merge 1..8 attention waves and natural-log LSE values into ``(out_dst, lse_dst)``."""
    row = tl.program_id(0).to(tl.int64)
    if not is_contiguous:
        rem = row
        i3 = rem % dim3
        rem = rem // dim3
        i2 = rem % dim2
        rem = rem // dim2
        i1 = rem % dim1
        i0 = rem // dim1
    else:
        zero64 = tl.zeros((), dtype=tl.int64)
        i0, i1, i2, i3 = zero64, zero64, zero64, zero64
    idx = (i0, i1, i2, i3)

    wave_outs = (
        out_0_ptr,
        out_1_ptr,
        out_2_ptr,
        out_3_ptr,
        out_4_ptr,
        out_5_ptr,
        out_6_ptr,
        out_7_ptr,
    )
    wave_lses = (
        lse_0_ptr,
        lse_1_ptr,
        lse_2_ptr,
        lse_3_ptr,
        lse_4_ptr,
        lse_5_ptr,
        lse_6_ptr,
        lse_7_ptr,
    )
    wave_so = (
        (so0_0, so1_0, so2_0, so3_0, sod_0),
        (so0_1, so1_1, so2_1, so3_1, sod_1),
        (so0_2, so1_2, so2_2, so3_2, sod_2),
        (so0_3, so1_3, so2_3, so3_3, sod_3),
        (so0_4, so1_4, so2_4, so3_4, sod_4),
        (so0_5, so1_5, so2_5, so3_5, sod_5),
        (so0_6, so1_6, so2_6, so3_6, sod_6),
        (so0_7, so1_7, so2_7, so3_7, sod_7),
    )
    wave_sl = (
        (sl0_0, sl1_0, sl2_0, sl3_0),
        (sl0_1, sl1_1, sl2_1, sl3_1),
        (sl0_2, sl1_2, sl2_2, sl3_2),
        (sl0_3, sl1_3, sl2_3, sl3_3),
        (sl0_4, sl1_4, sl2_4, sl3_4),
        (sl0_5, sl1_5, sl2_5, sl3_5),
        (sl0_6, sl1_6, sl2_6, sl3_6),
        (sl0_7, sl1_7, sl2_7, sl3_7),
    )

    has_nan = tl.full((), False, dtype=tl.int1)
    has_any = tl.full((), False, dtype=tl.int1)
    max_l = tl.full((), -float("inf"), dtype=tl.float32)

    l_vals = ()
    v_vals = ()
    pos_inf_vals = ()
    allow_pos_inf: tl.constexpr = single_pos_inf_wins and (num_waves == 2)
    for w in tl.static_range(num_waves):
        l_w, v_w, pos_inf_w, has_nan, has_any, max_l = _reduce_wave_lse(
            wave_lses[w],
            row,
            idx,
            wave_sl[w],
            has_nan,
            has_any,
            max_l,
            is_contiguous,
            allow_pos_inf,
        )
        l_vals += (l_w,)
        v_vals += (v_w,)
        pos_inf_vals += (pos_inf_w,)

    if allow_pos_inf:
        has_nan = has_nan | (pos_inf_vals[0] & pos_inf_vals[1])
        two_a_wins = (v_vals[0] & (~v_vals[1])) | (pos_inf_vals[0] & (~pos_inf_vals[1]))
        two_b_wins = ((~v_vals[0]) & v_vals[1]) | (pos_inf_vals[1] & (~pos_inf_vals[0]))
    elif num_waves == 2:
        two_a_wins = v_vals[0] & (~v_vals[1])
        two_b_wins = (~v_vals[0]) & v_vals[1]
    else:
        two_a_wins = tl.full((), False, dtype=tl.int1)
        two_b_wins = tl.full((), False, dtype=tl.int1)

    skip_inplace = (two_a_wins & (~has_nan)) if (in_place_0 and num_waves == 2) else False
    if not skip_inplace:
        if has_nan:
            tl.store(lse_dst_ptr + row, float("nan"))
            _store_wave_fill(out_dst_ptr, row, head_dim, float("nan"), block_d, exact_d)
        elif not has_any:
            tl.store(lse_dst_ptr + row, -float("inf"))
            _store_wave_fill(out_dst_ptr, row, head_dim, 0.0, block_d, exact_d)
        elif num_waves == 1 or ((num_waves == 2) and two_a_wins):
            tl.store(lse_dst_ptr + row, l_vals[0])
            _store_wave_copy(
                out_dst_ptr,
                wave_outs[0],
                row,
                head_dim,
                idx,
                wave_so[0],
                block_d,
                exact_d,
                is_contiguous,
            )
        elif (num_waves == 2) and two_b_wins:
            tl.store(lse_dst_ptr + row, l_vals[1])
            _store_wave_copy(
                out_dst_ptr,
                wave_outs[1],
                row,
                head_dim,
                idx,
                wave_so[1],
                block_d,
                exact_d,
                is_contiguous,
            )
        else:
            w_vals = ()
            denom = tl.zeros((), dtype=tl.float32)
            for w in tl.static_range(num_waves):
                w_w = tl.where(v_vals[w], tl.math.exp(l_vals[w] - max_l), 0.0)
                w_vals += (w_w,)
                denom = w_w if w == 0 else (denom + w_w)

            merged_lse = max_l + tl.math.log(denom)
            tl.store(lse_dst_ptr + row, merged_lse)

            nw_vals = ()
            for w in tl.static_range(num_waves):
                nw_vals += (w_vals[w] / denom,)

            for d_start in range(0, 1 if exact_d else head_dim, block_d):
                offs_d = d_start + tl.arange(0, block_d)
                d_mask = True if exact_d else (offs_d < head_dim)
                acc = tl.zeros((block_d,), dtype=tl.float32)
                for w in tl.static_range(num_waves):
                    acc = _accum_wave_out(
                        acc,
                        nw_vals[w],
                        v_vals[w],
                        wave_outs[w],
                        row,
                        offs_d,
                        head_dim,
                        idx,
                        wave_so[w],
                        d_mask,
                        is_contiguous,
                    )
                tl.store(
                    out_dst_ptr + row * head_dim + offs_d,
                    acc.to(out_dst_ptr.dtype.element_ty),
                    mask=d_mask,
                )


def _coalesce_4d_strides(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    leading_dims: tuple[int, ...],
) -> tuple[tuple[int, int, int], list[tuple[int, ...]]] | None:
    """Coalesce leading dimensions to <= 4 axes across all strided waves, or return None."""
    dims = list(leading_dims)
    out_strides = [list(out.stride()[:-1]) for out in outputs]
    lse_strides = [list(lse.stride()) for lse in lses]
    idx = len(dims) - 2
    while len(dims) > 4 and idx >= 0:
        can_merge = all(
            dims[idx] == 1 or dims[idx + 1] == 1 or s[idx] == s[idx + 1] * dims[idx + 1]
            for s in (*out_strides, *lse_strides)
        )
        if can_merge:
            merged_dim = dims[idx] * dims[idx + 1]
            for s in (*out_strides, *lse_strides):
                kept = (
                    s[idx + 1] if dims[idx] == 1 else (s[idx] if dims[idx + 1] == 1 else s[idx + 1])
                )
                s[idx : idx + 2] = [kept]
            dims[idx : idx + 2] = [merged_dim]
            if idx >= len(dims) - 1:
                idx -= 1
        else:
            idx -= 1
    if len(dims) > 4:
        return None
    pad = 4 - len(dims)
    padded_dims = ([1] * pad) + dims
    per_wave_strides: list[tuple[int, ...]] = []
    for out, os, ls in zip(outputs, out_strides, lse_strides, strict=True):
        padded_os = ([0] * pad) + os
        padded_ls = ([0] * pad) + ls
        per_wave_strides.append((*padded_os, out.stride(-1), *padded_ls))
    return (padded_dims[1], padded_dims[2], padded_dims[3]), per_wave_strides


def can_launch_merge_attention_lse(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
) -> bool:
    """Return whether ``outputs`` and ``lses`` can run in the fused Triton merge kernel."""
    leading_dims = tuple(outputs[0].shape[:-1])
    if len(leading_dims) <= 4 or all(t.is_contiguous() for t in (*outputs, *lses)):
        return True
    return _coalesce_4d_strides(outputs, lses, leading_dims) is not None


def launch_merge_attention_lse_chunk(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    out_dst: torch.Tensor,
    lse_dst: torch.Tensor,
    *,
    in_place_0: bool = False,
    single_pos_inf_wins: bool = False,
) -> None:
    """Merge 1..8 waves into contiguous ``(out_dst, lse_dst)`` in one Triton launch."""
    num_waves = len(outputs)
    assert 1 <= num_waves <= MAX_MERGE_WAVES
    head_dim = out_dst.shape[-1]
    leading_dims = tuple(out_dst.shape[:-1])
    total_rows = 1
    for dim in leading_dims:
        total_rows *= dim
    if total_rows == 0 or head_dim == 0:
        return

    block_d = min(256, max(16, triton.next_power_of_2(head_dim)))
    exact_d = head_dim == block_d
    is_contiguous = all(t.is_contiguous() for t in (*outputs, *lses))
    if is_contiguous:
        dim1 = 1
        dim2 = 1
        dim3 = 1
        stride_args: list[object] = [None] * (MAX_MERGE_WAVES * 9)
    else:
        coalesced = _coalesce_4d_strides(outputs, lses, leading_dims)
        assert coalesced is not None
        (dim1, dim2, dim3), per_wave = coalesced
        stride_args = []
        for idx in range(MAX_MERGE_WAVES):
            if idx < num_waves:
                stride_args.extend(per_wave[idx])
            else:
                stride_args.extend([None] * 9)

    ptr_args: list[object] = []
    for idx in range(MAX_MERGE_WAVES):
        if idx < num_waves:
            ptr_args.extend((outputs[idx], lses[idx]))
        else:
            ptr_args.extend((None, None))

    with device_context(out_dst.device):
        _merge_two_attention_waves_kernel[(total_rows,)](
            out_dst,
            lse_dst,
            *ptr_args,
            dim1,
            dim2,
            dim3,
            head_dim,
            *stride_args,
            block_d=block_d,
            exact_d=exact_d,
            num_waves=num_waves,
            is_contiguous=is_contiguous,
            in_place_0=in_place_0,
            single_pos_inf_wins=single_pos_inf_wins,
            num_warps=REDUCE_NUM_WARPS,
        )


def _require_tensor(value: object, *, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _validate_lse_waves(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
) -> tuple[tuple[int, ...], torch.dtype, torch.device]:
    if (
        not isinstance(outputs, Sequence)
        or isinstance(outputs, (str, bytes, bytearray))
        or not isinstance(lses, Sequence)
        or isinstance(lses, (str, bytes, bytearray))
    ):
        raise TypeError("outputs and lses must be sequences of torch.Tensor")
    if len(outputs) == 0:
        raise ValueError("outputs and lses must not be empty")
    if len(outputs) != len(lses):
        raise ValueError(
            f"outputs and lses must have equal lengths, got {len(outputs)} and {len(lses)}"
        )

    ref_out = _require_tensor(outputs[0], name="outputs[0]")
    if ref_out.ndim < 1:
        raise ValueError(f"outputs[0] must have at least 1 dim, got {tuple(ref_out.shape)}")
    ref_shape = tuple(ref_out.shape)
    ref_lse_shape = ref_shape[:-1]
    ref_dtype = ref_out.dtype
    ref_device = ref_out.device

    for idx, (out, lse) in enumerate(zip(outputs, lses, strict=True)):
        checked_out = _require_tensor(out, name=f"outputs[{idx}]")
        checked_lse = _require_tensor(lse, name=f"lses[{idx}]")
        expected_out_dtype: torch.dtype | tuple[torch.dtype, ...] = (
            _SUPPORTED_LSE_DTYPES if idx == 0 else ref_dtype
        )
        for label, tensor, expected_shape, expected_dtype in (
            (f"outputs[{idx}]", checked_out, ref_shape, expected_out_dtype),
            (f"lses[{idx}]", checked_lse, ref_lse_shape, _SUPPORTED_LSE_DTYPES),
        ):
            if tensor.device != ref_device:
                raise ValueError(
                    f"outputs[{idx}] and lses[{idx}] must share device {ref_device}, "
                    f"got {checked_out.device} and {checked_lse.device}"
                )
            if tensor.layout is not torch.strided:
                raise ValueError(f"{label} must use strided layout")
            if (
                tensor.dtype not in expected_dtype
                if isinstance(expected_dtype, tuple)
                else tensor.dtype is not expected_dtype
            ):
                if isinstance(expected_dtype, tuple):
                    raise ValueError(
                        f"{label} must use a supported floating dtype "
                        f"(float16, bfloat16, float32, or float64), got {tensor.dtype}"
                    )
                raise ValueError(
                    f"{label} dtype ({tensor.dtype}) must match outputs[0] ({ref_dtype})"
                )
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(f"{label} shape {tuple(tensor.shape)} must match {expected_shape}")
    return ref_shape, ref_dtype, ref_device


def merge_attention_lse(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge multi-wave attention outputs and natural-log LSE values.

    Args:
        outputs: Non-empty sequence of strided attention outputs sharing shape
            ``[..., head_dim]`` (at least 1-D), device, and dtype in
            ``{float16, bfloat16, float32, float64}``.
        lses: Matching-length sequence of strided natural-log LSE tensors sharing
            shape ``outputs[0].shape[:-1]`` and device, each independently using a dtype
            in ``{float16, bfloat16, float32, float64}``.

    Returns:
        ``(merged_out, merged_lse)`` with ``merged_out`` cast back to
        ``outputs[0].dtype`` and ``merged_lse`` in ``float64`` if any input uses
        ``float64``, otherwise ``float32``. Accumulates under disabled autocast with
        exact ``-inf`` wave masking and ``NaN`` propagation (``+inf`` LSE yields
        ``NaN``), supporting differentiable autograd, eager execution, and
        ``torch.compile(fullgraph=True)``.
    """
    ref_shape, ref_dtype, ref_device = _validate_lse_waves(outputs, lses)
    acc_dtype = (
        torch.float64
        if ref_dtype is torch.float64 or any(lse.dtype is torch.float64 for lse in lses)
        else torch.float32
    )
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (*outputs, *lses))
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and (detect_fake_mode((*outputs, *lses)) is not None)
    triton_ok = (
        (ref_device.type == "cuda")
        and (not needs_grad)
        and (acc_dtype is torch.float32)
        and (not is_standalone_fake)
    )
    if triton_ok and not is_compiling:
        triton_ok = not any(t.is_neg() or t.is_conj() for t in (*outputs, *lses))
    if triton_ok:
        if is_compiling:
            outputs = [torch.resolve_neg(torch.resolve_conj(t)) for t in outputs]
            lses = [torch.resolve_neg(torch.resolve_conj(t)) for t in lses]
        if is_compiling or runtime.supports_device(ref_device):
            head_dim = ref_shape[-1]
            if head_dim > 0 and can_launch_merge_attention_lse(outputs, lses):
                total_rows = 1
                for dim in ref_shape[:-1]:
                    total_rows *= dim
                merged_out = torch.empty(ref_shape, device=ref_device, dtype=ref_dtype)
                merged_lse = torch.empty(ref_shape[:-1], device=ref_device, dtype=torch.float32)
                if total_rows == 0:
                    return merged_out, merged_lse
                if len(outputs) <= 8:
                    launch_merge_attention_lse_chunk(outputs, lses, merged_out, merged_lse)
                    return merged_out, merged_lse
                remaining_out = list(outputs)
                remaining_lse = list(lses)
                while len(remaining_out) > 8:
                    acc_out = torch.empty(ref_shape, device=ref_device, dtype=torch.float32)
                    acc_lse = torch.empty(ref_shape[:-1], device=ref_device, dtype=torch.float32)
                    launch_merge_attention_lse_chunk(
                        remaining_out[:7], remaining_lse[:7], acc_out, acc_lse
                    )
                    remaining_out = [acc_out, *remaining_out[7:]]
                    remaining_lse = [acc_lse, *remaining_lse[7:]]
                launch_merge_attention_lse_chunk(
                    remaining_out, remaining_lse, merged_out, merged_lse
                )
                return merged_out, merged_lse

    autocast_ctx = (
        torch.amp.autocast(device_type=ref_device.type, enabled=False)
        if torch.amp.is_autocast_available(ref_device.type)
        else nullcontext()
    )
    with autocast_ctx:
        out_stack = torch.stack([out.to(acc_dtype) for out in outputs], dim=0)
        lse_stack = torch.stack([lse.to(acc_dtype) for lse in lses], dim=0)
        valid = lse_stack != -float("inf")
        has_nan = torch.isnan(lse_stack).any(dim=0)
        max_lse = torch.where(has_nan, float("nan"), lse_stack.amax(dim=0))
        has_any = max_lse != -float("inf")
        safe_max = torch.where(has_any, max_lse, 0.0)
        weights = torch.where(
            valid,
            torch.exp(torch.where(valid, lse_stack - safe_max.unsqueeze(0), 0.0)),
            0.0,
        )
        safe_out = torch.where(valid.unsqueeze(-1), out_stack, 0.0)
        denom = weights.sum(dim=0)
        safe_denom = torch.where(has_any, denom, 1.0)
        norm_weights = torch.where(
            has_any.unsqueeze(0),
            weights / safe_denom.unsqueeze(0),
            0.0,
        )
        merged_out = torch.where(
            has_any.unsqueeze(-1),
            (norm_weights.unsqueeze(-1) * safe_out).sum(dim=0),
            0.0,
        )
        merged_lse = torch.where(
            has_any,
            safe_max + torch.log(safe_denom),
            -float("inf"),
        )
        return merged_out.to(ref_dtype), merged_lse


__all__ = [
    "MAX_MERGE_WAVES",
    "MERGE_STRIDE_FIELDS",
    "REDUCE_NUM_WARPS",
    "can_launch_merge_attention_lse",
    "launch_merge_attention_lse_chunk",
    "merge_attention_lse",
]
