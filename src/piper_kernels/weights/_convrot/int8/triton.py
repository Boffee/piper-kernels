"""ConvRot INT8 rotation, quantization, and weight update kernels and launchers."""

# Triton's constexpr annotations reject the Python literals its JIT accepts, and its
# launcher accepts compile-time options outside its Python signature.
# pyright: reportArgumentType=false, reportCallIssue=false, reportInvalidTypeForm=false
from collections.abc import Callable

import torch
import triton
import triton.language as tl
from torch.fx.experimental.symbolic_shapes import statically_known_true

from piper_kernels._input_activations import (
    ActivationSpec,
    input_activation_width,
    validate_activation_spec,
)
from piper_kernels._stochastic_quantization.triton import stochastic_round_to_int
from piper_kernels._triton.collectives import (
    _advance_step,
    _all_reduce_canonical_sum,
    _all_reduce_single_chunk_exchange,
    _tile_offs,
)
from piper_kernels._triton.primitives import (
    gdc_launch_dependents,
    int8_scale_from_max,
    normalize_for_int8,
    round_to_int8,
)
from piper_kernels._triton.runtime import cdiv as _cdiv
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.runtime import launch_serialized_kernel as _launch_kernel
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._triton.warp32 import convrot_quantize_row_warp32
from piper_kernels.weights._convrot import triton as convrot_backend
from piper_kernels.weights._convrot.int8._packing import fused_preparation_chunks
from piper_kernels.weights._convrot.triton import rotate_hadamard_groups

from . import _amd as _amd_backend
from . import _nvidia as _nvidia_backend

_SPLIT_K_BLOCK_K = 1024
_SPLIT_K_REDUCE_BLOCK = 256
_SPLIT_K_NUM_WARPS = 4
_SPLIT_K_WORKSPACE_BYTES = 32 * 1024 * 1024
_STREAMING_K_BLOCK_K = 2048
_STREAMING_K_NUM_WARPS = 8
_DEFAULT_STREAMING_MIN_ROWS = 128
# Amortize GEMM/launch overhead while bounding scratch independently of output rows.
_UPDATE_WORKSPACE_BYTES = 32 * 1024 * 1024
# Shared conservative schedule for fused addmm_; only block_n varies with group_size.
_ADDMM_BLOCK_M = 16
_ADDMM_BLOCK_K = 32
_ADDMM_NUM_WARPS = 4
_ADDMM_NUM_STAGES = 1
# PyTorch's metadata-only alias predicate is missing from its type stubs.
_shares_storage: Callable[[torch.Tensor, torch.Tensor], bool] = torch._C._is_alias_of  # pyright: ignore[reportAttributeAccessIssue]


def _supports_fused_addmm(target: AcceleratorTarget) -> bool:
    """NVIDIA SM80+ (BF16/TF32x3 dots) and AMD RDNA4 (IEEE FP32 dots) share one fused merge."""
    if target.is_nvidia_cuda:
        return _nvidia_backend.supports_fused_addmm(target)
    if target.is_amd_hip:
        return _amd_backend.supports_fused_addmm(target)
    return False


def _use_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ConvRot INT8 prep kernels should emit PDL dependent launches."""
    if target.is_nvidia_cuda:
        return _nvidia_backend.use_pdl(target)
    if target.is_amd_hip:
        return _amd_backend.use_pdl(target)
    return False


@triton.jit
def _quantize_int8(values, scale, accelerator_backend: tl.constexpr):
    """Apply terminal INT8 rounding after FP32 normalization."""
    return round_to_int8(normalize_for_int8(values, scale), accelerator_backend)


@triton.jit
def _load_activated_rot_chunk(
    x_ptr,
    input_row_offset,
    aligned_width,
    chunk_idx: tl.constexpr,
    chunk_size: tl.constexpr,
    group_size: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    up_first: tl.constexpr,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    is_clamped: tl.constexpr,
    has_affine: tl.constexpr,
):
    chunk_offsets = tl.arange(0, chunk_size)
    return convrot_backend.load_activated_rotated_chunk(
        x_ptr,
        input_row_offset,
        aligned_width,
        chunk_idx * chunk_size,
        chunk_offsets,
        chunk_size,
        group_size,
        1.0,
        activation_fn,
        accelerator_backend,
        up_first,
        True,
        gate_bound,
        up_bound,
        gate_alpha,
        up_bias,
        is_clamped,
        has_affine,
        True,
    )


@triton.jit
def _store_quantized_chunk(
    q_ptr,
    output_row_offset,
    aligned_width,
    chunk_idx: tl.constexpr,
    chunk_size: tl.constexpr,
    values,
    scale,
    accelerator_backend: tl.constexpr,
):
    offsets = chunk_idx * chunk_size + tl.arange(0, chunk_size)
    tl.store(
        q_ptr + output_row_offset + offsets,
        _quantize_int8(values, scale, accelerator_backend),
        mask=offsets < aligned_width,
    )


@triton.jit
def _quant_activated_chunks_rec(
    x_ptr,
    q_ptr,
    input_row_offset,
    output_row_offset,
    aligned_width,
    row_max,
    chunk_idx: tl.constexpr,
    num_chunks: tl.constexpr,
    chunk_size: tl.constexpr,
    group_size: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    up_first: tl.constexpr,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    is_clamped: tl.constexpr,
    has_affine: tl.constexpr,
):
    rot = _load_activated_rot_chunk(
        x_ptr,
        input_row_offset,
        aligned_width,
        chunk_idx,
        chunk_size,
        group_size,
        activation_fn,
        accelerator_backend,
        up_first,
        gate_bound,
        up_bound,
        gate_alpha,
        up_bias,
        is_clamped,
        has_affine,
    )
    row_max = tl.maximum(row_max, tl.max(tl.abs(rot), axis=0))
    if chunk_idx + 1 < num_chunks:
        scale = _quant_activated_chunks_rec(
            x_ptr,
            q_ptr,
            input_row_offset,
            output_row_offset,
            aligned_width,
            row_max,
            chunk_idx + 1,
            num_chunks,
            chunk_size,
            group_size,
            activation_fn,
            accelerator_backend,
            up_first,
            gate_bound,
            up_bound,
            gate_alpha,
            up_bias,
            is_clamped,
            has_affine,
        )
    else:
        scale = tl.maximum(
            int8_scale_from_max(row_max, accelerator_backend == "hip"),
            1e-30,
        )
    _store_quantized_chunk(
        q_ptr,
        output_row_offset,
        aligned_width,
        chunk_idx,
        chunk_size,
        rot,
        scale,
        accelerator_backend,
    )
    return scale


@triton.jit(do_not_specialize=["gate_bound", "up_bound", "gate_alpha", "up_bias", "rows"])
def rotate_quantize_rows_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    row_width,
    chunk_size: tl.constexpr,
    num_chunks: tl.constexpr,
    group_size: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    static_scale_ptr=None,
    up_first: tl.constexpr = False,
    gate_bound=0.0,
    up_bound=0.0,
    gate_alpha=1.0,
    up_bias=0.0,
    is_clamped: tl.constexpr = False,
    has_affine: tl.constexpr = False,
    rows=None,
    pdl_launch_dependents: tl.constexpr = False,
):
    """Rotate and quantize one row across ``1..8`` register chunks (0 B rotation SMEM/LDS).

    Plain rows delegate directly to :func:`convrot_quantize_row_warp32`; activated
    rows fuse ``gelu_tanh`` / ``swiglu`` with the same per-stage ``0.5`` H4
    normalization and single-pass register accumulation. Precondition: launched
    with ``num_warps == chunk_size // 256``, ``chunk_size`` a power of two in
    ``[256, 4096]``, ``1 <= num_chunks <= 8``, and ``group_size in (16, 64, 256)``
    on NVIDIA SM80+ or AMD RDNA4.
    """
    gdc_launch_dependents(pdl_launch_dependents, 8)
    row = tl.program_id(0)
    if rows is not None:  # noqa: SIM102 - keep constexpr guard outer so None emits zero branch
        if row >= rows:
            return
    aligned_width = tl.cast((tl.cast(row_width, tl.uint32) // group_size) * group_size, tl.int32)
    row_i64 = row.to(tl.int64)
    if activation_fn is None:
        convrot_quantize_row_warp32(
            x_ptr,
            q_ptr,
            scale_ptr,
            static_scale_ptr,
            row_i64,
            aligned_width,
            aligned_width.to(tl.int64),
            1,
            group_size=group_size,
            block_size=chunk_size,
            num_chunks=num_chunks,
            has_static_scale=static_scale_ptr is not None,
            k_contiguous=True,
            accelerator_backend=accelerator_backend,
        )
        return

    input_row_width = aligned_width * (2 if activation_fn == "swiglu" else 1)
    input_row_offset = row_i64 * input_row_width
    output_row_offset = row_i64 * aligned_width
    if static_scale_ptr is not None:
        scale = tl.load(static_scale_ptr).to(tl.float32)
        for chunk_idx in tl.static_range(0, num_chunks):  # pyright: ignore[reportGeneralTypeIssues]
            rot = _load_activated_rot_chunk(
                x_ptr,
                input_row_offset,
                aligned_width,
                chunk_idx,
                chunk_size,
                group_size,
                activation_fn,
                accelerator_backend,
                up_first,
                gate_bound,
                up_bound,
                gate_alpha,
                up_bias,
                is_clamped,
                has_affine,
            )
            _store_quantized_chunk(
                q_ptr,
                output_row_offset,
                aligned_width,
                chunk_idx,
                chunk_size,
                rot,
                scale,
                accelerator_backend,
            )
        tl.store(scale_ptr + row_i64, scale)
        return

    scale = _quant_activated_chunks_rec(
        x_ptr,
        q_ptr,
        input_row_offset,
        output_row_offset,
        aligned_width,
        tl.full((), 0.0, dtype=tl.float32),
        0,
        num_chunks,
        chunk_size,
        group_size,
        activation_fn,
        accelerator_backend,
        up_first,
        gate_bound,
        up_bound,
        gate_alpha,
        up_bias,
        is_clamped,
        has_affine,
    )
    tl.store(scale_ptr + row_i64, scale)


@triton.jit
def reduce_row_scales_kernel(
    maxima_ptr,
    scale_ptr,
    tiles_per_row,
    block_size: tl.constexpr,
    reciprocal_scale: tl.constexpr,
):
    """Reduce tile maxima to the weight's single scale per row."""
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, block_size)
    maxima = tl.load(maxima_ptr + row * tiles_per_row + offsets, offsets < tiles_per_row, 0.0)
    scale = tl.maximum(int8_scale_from_max(tl.max(maxima, axis=0), reciprocal_scale), 1e-30)
    tl.store(scale_ptr + row, scale)


@triton.jit
def quantize_rows_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    row_width,
    block_size: tl.constexpr,
    accelerator_backend: tl.constexpr,
    reciprocal_scale: tl.constexpr = False,
    static_scale_ptr=None,
):
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    offsets = tl.arange(0, block_size)
    mask = offsets < row_width
    row_offset = row_i64 * row_width
    values = tl.load(x_ptr + row_offset + offsets, mask=mask, other=0.0)
    if static_scale_ptr is None:
        scale = tl.maximum(
            int8_scale_from_max(tl.max(tl.abs(values).to(tl.float32), axis=0), reciprocal_scale),
            1e-30,
        )
    else:
        scale = tl.load(static_scale_ptr)
    quantized = _quantize_int8(values, scale, accelerator_backend)
    tl.store(q_ptr + row_offset + offsets, quantized, mask=mask)
    tl.store(scale_ptr + row_i64, scale)


@triton.jit(
    do_not_specialize=["rows", "num_tiles", "gate_bound", "up_bound", "gate_alpha", "up_bias"]
)
def rotate_quantize_split_k_kernel(
    x_ptr,
    rot_out_ptr,
    partial_amax_ptr,
    q_out_ptr,
    scale_out_ptr,
    static_scale_ptr,
    rows,
    row_width,
    num_tiles,
    block_k: tl.constexpr,
    group_size: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    up_first: tl.constexpr = False,
    has_static_scale: tl.constexpr = False,
    gate_bound=0.0,
    up_bound=0.0,
    gate_alpha=1.0,
    up_bias=0.0,
    is_clamped: tl.constexpr = False,
    has_affine: tl.constexpr = False,
    use_warp32: tl.constexpr = False,
):
    """Rotate one wide-K tile in parallel; quantize directly if static, else emit tile amax."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    if row >= rows or tile >= num_tiles:
        return
    aligned_width = tl.cast((tl.cast(row_width, tl.uint32) // group_size) * group_size, tl.int32)
    width_i64 = aligned_width.to(tl.int64)
    input_row_offset = row * (width_i64 * (2 if activation_fn == "swiglu" else 1))
    chunk_start = tile * block_k
    chunk_offsets = tl.arange(0, block_k)
    values = convrot_backend.load_activated_rotated_chunk(
        x_ptr,
        input_row_offset,
        aligned_width,
        chunk_start,
        chunk_offsets,
        block_k,
        group_size,
        1.0,
        activation_fn,
        accelerator_backend,
        up_first,
        normalize_per_stage=True,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
        is_clamped=is_clamped,
        has_affine=has_affine,
        use_warp32=use_warp32,
    )
    offsets = chunk_start + chunk_offsets
    valid = offsets < aligned_width
    out_offset = row * width_i64 + offsets.to(tl.int64)
    if has_static_scale:
        scale = tl.load(static_scale_ptr)
        quantized = _quantize_int8(values, scale, accelerator_backend)
        tl.store(q_out_ptr + out_offset, quantized, mask=valid)
        if tile == 0:
            tl.store(scale_out_ptr + row, scale)
    else:
        tl.store(rot_out_ptr + out_offset, values, mask=valid)
        tl.store(
            partial_amax_ptr + row * num_tiles.to(tl.int64) + tile.to(tl.int64),
            tl.max(tl.abs(values), axis=0),
        )


@triton.jit(do_not_specialize=["rows", "num_tiles"])
def quantize_split_k_rows_kernel(
    rot_ptr,
    partial_amax_ptr,
    q_out_ptr,
    scale_out_ptr,
    rows,
    row_width,
    num_tiles,
    block_k: tl.constexpr,
    reduce_block: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Reduce split-K tile amaxes to per-row scales and quantize rotated FP32 tiles."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    if row >= rows or tile >= num_tiles:
        return
    amax_base = row * num_tiles.to(tl.int64)
    row_amax = tl.full((), 0.0, dtype=tl.float32)
    for t_base in range(0, num_tiles, reduce_block):
        t_offs = t_base + tl.arange(0, reduce_block)
        t_valid = t_offs < num_tiles
        vals_max = tl.load(
            partial_amax_ptr + amax_base + t_offs.to(tl.int64), mask=t_valid, other=0.0
        )
        row_amax = tl.maximum(row_amax, tl.max(vals_max, axis=0))
    reciprocal_scale: tl.constexpr = accelerator_backend == "hip"
    row_scale = tl.maximum(
        int8_scale_from_max(row_amax, reciprocal_scale=reciprocal_scale),
        1e-30,
    )
    if tile == 0:
        tl.store(scale_out_ptr + row, row_scale)
    width_i64 = row_width.to(tl.int64)
    offsets = tile * block_k + tl.arange(0, block_k)
    valid = offsets < row_width
    elem_offset = row * width_i64 + offsets.to(tl.int64)
    values = tl.load(rot_ptr + elem_offset, mask=valid, other=0.0)
    quantized = _quantize_int8(values, row_scale, accelerator_backend)
    tl.store(q_out_ptr + elem_offset, quantized, mask=valid)


@triton.jit(do_not_specialize=["rows", "gate_bound", "up_bound", "gate_alpha", "up_bias"])
def rotate_quantize_streaming_rows_kernel(
    x_ptr,
    q_out_ptr,
    scale_out_ptr,
    rows,
    row_width,
    block_k: tl.constexpr,
    group_size: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    up_first: tl.constexpr = False,
    gate_bound=0.0,
    up_bound=0.0,
    gate_alpha=1.0,
    up_bias=0.0,
    is_clamped: tl.constexpr = False,
    has_affine: tl.constexpr = False,
    use_warp32: tl.constexpr = False,
):
    """Stream wide rows across K-tiles twice per CTA without intermediate FP32 storage."""
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    aligned_width = tl.cast((tl.cast(row_width, tl.uint32) // group_size) * group_size, tl.int32)
    width_i64 = aligned_width.to(tl.int64)
    input_row_offset = row * (width_i64 * (2 if activation_fn == "swiglu" else 1))
    out_row_offset = row * width_i64
    chunk_offsets = tl.arange(0, block_k)

    row_amax = tl.full((), 0.0, dtype=tl.float32)
    for chunk_start in range(0, aligned_width, block_k):
        values = convrot_backend.load_activated_rotated_chunk(
            x_ptr,
            input_row_offset,
            aligned_width,
            chunk_start,
            chunk_offsets,
            block_k,
            group_size,
            1.0,
            activation_fn,
            accelerator_backend,
            up_first,
            normalize_per_stage=True,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            is_clamped=is_clamped,
            has_affine=has_affine,
            use_warp32=use_warp32,
        )
        row_amax = tl.maximum(row_amax, tl.max(tl.abs(values), axis=0))

    reciprocal_scale: tl.constexpr = accelerator_backend == "hip"
    row_scale = tl.maximum(
        int8_scale_from_max(row_amax, reciprocal_scale=reciprocal_scale),
        1e-30,
    )
    tl.store(scale_out_ptr + row, row_scale)

    for chunk_start in range(0, aligned_width, block_k):
        values = convrot_backend.load_activated_rotated_chunk(
            x_ptr,
            input_row_offset,
            aligned_width,
            chunk_start,
            chunk_offsets,
            block_k,
            group_size,
            1.0,
            activation_fn,
            accelerator_backend,
            up_first,
            normalize_per_stage=True,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            is_clamped=is_clamped,
            has_affine=has_affine,
            use_warp32=use_warp32,
        )
        offsets = chunk_start + chunk_offsets
        valid = offsets < aligned_width
        quantized = _quantize_int8(values, row_scale, accelerator_backend)
        tl.store(q_out_ptr + out_row_offset + offsets.to(tl.int64), quantized, mask=valid)


_DEFAULT_ACTIVATION = ActivationSpec()


def fused_rotate_quantize_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    group_size: int,
    *,
    activation_fn: str | None = None,
    input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    num_warps: int | None = None,  # noqa: ARG001 - LinearBackend protocol compatibility
    target: AcceleratorTarget | None = None,
) -> None:
    """Rotate and quantize to ``input_qdata`` in a single in-register pass.

    Shared by NVIDIA SM80+ and AMD RDNA4 launchers. ``input_qdata`` defines the
    activated row width; SwiGLU requires a raw ``[gate | up]`` (or ``[up | gate]``
    when ``up_first=True``) input with twice that width.
    """
    spec = validate_activation_spec(
        activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    if input.ndim != 2 or input_qdata.ndim != 2:
        raise ValueError(
            "fused preparation tensors must be 2-D, "
            f"got shapes {tuple(input.shape)} and {tuple(input_qdata.shape)}"
        )
    m, k = input_qdata.shape
    expected_input_shape = (m, k * input_activation_width(spec.activation_fn))
    if tuple(input.shape) != expected_input_shape:
        raise ValueError(
            f"fused preparation input must have shape {expected_input_shape}, "
            f"got {tuple(input.shape)}"
        )
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    fused_chunks = fused_preparation_chunks(k)
    if fused_chunks is None:
        raise ValueError(f"fused preparation does not support row width {k}")
    chunk_count, chunk_size = fused_chunks
    use_warp32, launch_warps, grid_x, compiler_options = convrot_backend.warp32_launch_config(
        resolved, m, chunk_size, group_size, default_num_warps=4
    )
    if not use_warp32:
        raise ValueError(f"ConvRot INT8 preparation has no optimized policy for {resolved}")
    rows_arg: int | None = m if resolved.is_amd_hip else None
    with device_context(input.device):
        rotate_quantize_rows_kernel[(grid_x,)](
            input,
            input_qdata,
            row_scales,
            k,
            chunk_size=chunk_size,
            num_chunks=chunk_count,
            group_size=group_size,
            activation_fn=spec.activation_fn,
            accelerator_backend=resolved.backend,
            static_scale_ptr=input_scale,
            up_first=spec.up_first,
            **spec.swiglu_kernel_kwargs(),
            rows=rows_arg,
            pdl_launch_dependents=_use_pdl(resolved),
            num_warps=launch_warps,
            **compiler_options,
        )


def rotate_quantize_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    group_size: int,
    *,
    activation: ActivationSpec = _DEFAULT_ACTIVATION,
    input_scale: torch.Tensor | None = None,
    target: AcceleratorTarget | None = None,
    streaming_min_rows: int = _DEFAULT_STREAMING_MIN_ROWS,
) -> None:
    """Rotate and quantize any supported width via single-pass or split/streaming-K."""
    m, k = input_qdata.shape
    if m == 0:
        return
    if k == 0:
        if input_scale is None:
            row_scales.fill_(1e-30)
        else:
            row_scales.copy_(input_scale.reshape(()).expand_as(row_scales))
        return
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    fused_chunks = fused_preparation_chunks(k)
    if fused_chunks is not None and convrot_backend.supports_warp32_rotation(
        resolved, fused_chunks[1], group_size
    ):
        fused_rotate_quantize_input(
            input,
            input_qdata,
            row_scales,
            group_size,
            activation_fn=activation.activation_fn,
            input_scale=input_scale,
            up_first=activation.up_first,
            gate_bound=activation.gate_bound,
            up_bound=activation.up_bound,
            gate_alpha=activation.gate_alpha,
            up_bias=activation.up_bias,
            target=resolved,
        )
        return
    split_rotate_quantize_input(
        input,
        input_qdata,
        row_scales,
        group_size,
        activation=activation,
        input_scale=input_scale,
        target=resolved,
        streaming_min_rows=streaming_min_rows,
    )


def split_rotate_quantize_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    group_size: int,
    *,
    activation: ActivationSpec = _DEFAULT_ACTIVATION,
    input_scale: torch.Tensor | None = None,
    target: AcceleratorTarget | None = None,
    streaming_min_rows: int = _DEFAULT_STREAMING_MIN_ROWS,
) -> None:
    """Rotate and quantize wide rows via single-pass static, streaming-K, or split-K tiling."""
    act = activation
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    m, k = input_qdata.shape
    if m == 0:
        return
    if k == 0:
        if input_scale is None:
            row_scales.fill_(1e-30)
        else:
            row_scales.copy_(input_scale.reshape(()).expand_as(row_scales))
        return
    num_tiles = triton.cdiv(k, _SPLIT_K_BLOCK_K)
    has_static = input_scale is not None
    act_kwargs = act.swiglu_kernel_kwargs()
    split_warp32, _, _, split_opts = convrot_backend.warp32_launch_config(
        resolved, m, _SPLIT_K_BLOCK_K, group_size, default_num_warps=_SPLIT_K_NUM_WARPS
    )
    with device_context(input.device):
        if has_static:
            rotate_quantize_split_k_kernel[(m, num_tiles)](
                input,
                None,
                None,
                input_qdata,
                row_scales,
                input_scale,
                m,
                k,
                num_tiles,
                block_k=_SPLIT_K_BLOCK_K,
                group_size=group_size,
                activation_fn=act.activation_fn,
                accelerator_backend=resolved.backend,
                up_first=act.up_first,
                has_static_scale=True,
                **act_kwargs,
                use_warp32=split_warp32,
                num_warps=_SPLIT_K_NUM_WARPS,
                **split_opts,
            )
            return

        if m >= streaming_min_rows:
            stream_warp32, _, _, stream_opts = convrot_backend.warp32_launch_config(
                resolved,
                m,
                _STREAMING_K_BLOCK_K,
                group_size,
                default_num_warps=_STREAMING_K_NUM_WARPS,
            )
            rotate_quantize_streaming_rows_kernel[(m,)](
                input,
                input_qdata,
                row_scales,
                m,
                k,
                block_k=_STREAMING_K_BLOCK_K,
                group_size=group_size,
                activation_fn=act.activation_fn,
                accelerator_backend=resolved.backend,
                up_first=act.up_first,
                **act_kwargs,
                use_warp32=stream_warp32,
                num_warps=_STREAMING_K_NUM_WARPS,
                **stream_opts,
            )
            return

        chunk_rows = min(m, max(1, _SPLIT_K_WORKSPACE_BYTES // (k * 4)))
        rot_buf = torch.empty((chunk_rows, k), device=input.device, dtype=torch.float32)
        partial_amax = torch.empty(
            (chunk_rows, num_tiles), device=input.device, dtype=torch.float32
        )
        for start in range(0, m, chunk_rows):
            stop = min(start + chunk_rows, m)
            n_rows = stop - start
            rotate_quantize_split_k_kernel[(n_rows, num_tiles)](
                input[start:stop],
                rot_buf,
                partial_amax,
                None,
                None,
                None,
                n_rows,
                k,
                num_tiles,
                block_k=_SPLIT_K_BLOCK_K,
                group_size=group_size,
                activation_fn=act.activation_fn,
                accelerator_backend=resolved.backend,
                up_first=act.up_first,
                has_static_scale=False,
                **act_kwargs,
                use_warp32=split_warp32,
                num_warps=_SPLIT_K_NUM_WARPS,
                **split_opts,
            )
            quantize_split_k_rows_kernel[(n_rows, num_tiles)](
                rot_buf,
                partial_amax,
                input_qdata[start:stop],
                row_scales[start:stop],
                n_rows,
                k,
                num_tiles,
                block_k=_SPLIT_K_BLOCK_K,
                reduce_block=_SPLIT_K_REDUCE_BLOCK,
                accelerator_backend=resolved.backend,
                num_warps=_SPLIT_K_NUM_WARPS,
            )


def quantize_input(
    rotated: torch.Tensor,
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    input_scale: torch.Tensor | None = None,
    num_warps: int,
    target: AcceleratorTarget | None = None,
) -> None:
    """Apply the portable split-path rowwise quantization."""
    resolved = AcceleratorTarget.from_device(rotated.device) if target is None else target
    m, k = rotated.shape
    with device_context(rotated.device):
        quantize_rows_kernel[(m,)](
            rotated,
            input_qdata,
            row_scales,
            k,
            block_size=max(128, triton.next_power_of_2(k)),
            accelerator_backend=resolved.backend,
            reciprocal_scale=resolved.is_amd_hip,
            static_scale_ptr=input_scale,
            num_warps=num_warps,
        )


_FUSED_NORM_SINGLE_PASS_MAX_WIDTH = 8192
_FUSED_NORM_SUBGROUP_MAX_WIDTH = 4096
_FUSED_NORM_TWO_PASS_BLOCK_K = 2048


@triton.jit
def _load_and_update_residual(
    x_ptr,
    res_ptr,
    x_row_off,
    r_row_off,
    offs_i64,
    mask,
    has_residual: tl.constexpr,
):
    vals = tl.load(x_ptr + x_row_off + offs_i64, mask=mask, other=0.0).to(tl.float32)
    if has_residual:
        r_vals = tl.load(res_ptr + r_row_off + offs_i64, mask=mask, other=0.0).to(tl.float32)
        h_vals = (vals + r_vals).to(res_ptr.dtype.element_ty)
        tl.store(res_ptr + r_row_off + offs_i64, h_vals, mask=mask)
        vals = h_vals.to(tl.float32)
    return vals


@triton.jit
def _apply_norm_scale_gate(
    vals,
    w_ptr,
    w_group_off,
    gate_ptr,
    g_row_off,
    offs_i64,
    sw,
    mask,
    weight_offset,
    has_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    gate_broadcast_width: tl.constexpr = 1,
):
    if has_norm_weight:
        w_vals = tl.load(w_ptr + w_group_off + offs_i64 * sw, mask=mask, other=0.0).to(tl.float32)
        if has_norm_weight_offset:
            w_vals = w_vals + weight_offset
        vals = vals * w_vals
    if has_norm_gate:
        g_offs = offs_i64 if gate_broadcast_width == 1 else (offs_i64 // gate_broadcast_width)
        g_vals = tl.load(gate_ptr + g_row_off + g_offs, mask=mask, other=0.0).to(tl.float32)
        g_act = tl.sigmoid(g_vals) if gate_is_sigmoid else (g_vals * tl.sigmoid(g_vals))
        vals = vals * g_act
    return tl.where(mask, vals, 0.0)


@triton.jit
def _norm_rotate_quantize_tile(
    vals,
    res_ptr,
    w_ptr,
    w_group_off,
    gate_ptr,
    norm_out_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    row,
    row_width,
    r_row_off,
    g_row_off,
    n_row_off,
    out_row_off,
    offs_i64,
    sw,
    mask,
    eps,
    weight_offset,
    group_size: tl.constexpr,
    has_residual: tl.constexpr,
    has_rms_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_norm_out: tl.constexpr,
    has_static_scale: tl.constexpr,
    block_k: tl.constexpr,
    accelerator_backend: tl.constexpr,
    reciprocal_scale: tl.constexpr,
    gate_broadcast_width: tl.constexpr = 1,
    use_warp32: tl.constexpr = False,
):
    """Apply optional residual add, RMSNorm, optional gate, ConvRot, and INT8 quantize."""
    if has_residual:
        r_vals = tl.load(res_ptr + r_row_off + offs_i64, mask=mask, other=0.0).to(tl.float32)
        h_vals = (vals + r_vals).to(res_ptr.dtype.element_ty)
        tl.store(res_ptr + r_row_off + offs_i64, h_vals, mask=mask)
        vals = h_vals.to(tl.float32)
    if has_rms_norm:
        vals = tl.where(mask, vals, 0.0)
        inv_rms = tl.rsqrt(tl.sum(vals * vals, axis=0) / tl.cast(row_width, tl.float32) + eps)
        vals = vals * inv_rms
    if has_rms_norm or has_norm_gate:
        vals = _apply_norm_scale_gate(
            vals,
            w_ptr,
            w_group_off,
            gate_ptr,
            g_row_off,
            offs_i64,
            sw,
            mask,
            weight_offset,
            has_norm_weight,
            has_norm_weight_offset,
            has_norm_gate,
            gate_is_sigmoid,
            gate_broadcast_width,
        )
        if has_norm_out:
            tl.store(
                norm_out_ptr + n_row_off + offs_i64,
                vals.to(norm_out_ptr.dtype.element_ty),
                mask=mask,
            )
    else:
        vals = tl.where(mask, vals, 0.0)
    rotated = rotate_hadamard_groups(
        vals,
        block_k,
        group_size,
        normalize=True,
        use_warp32=use_warp32,
        accelerator_backend=accelerator_backend,
    )
    if has_static_scale:
        scale = tl.load(static_scale_ptr)
    else:
        row_amax = tl.max(tl.abs(rotated), axis=0)
        scale = tl.maximum(int8_scale_from_max(row_amax, reciprocal_scale), 1e-30)
    quantized = _quantize_int8(rotated, scale, accelerator_backend)
    tl.store(q_ptr + out_row_off + offs_i64, quantized, mask=mask)
    tl.store(scale_ptr + row, scale)


@triton.jit
def _rms_norm_rotate_quantize_two_pass(
    x_ptr,
    res_ptr,
    w_ptr,
    w_group_off,
    gate_ptr,
    norm_out_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    row,
    row_width,
    x_row_off,
    r_row_off,
    g_row_off,
    n_row_off,
    out_row_off,
    sw,
    eps,
    weight_offset,
    group_size: tl.constexpr,
    has_residual: tl.constexpr,
    has_rms_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_norm_out: tl.constexpr,
    has_static_scale: tl.constexpr,
    block_k: tl.constexpr,
    accelerator_backend: tl.constexpr,
    reciprocal_scale: tl.constexpr,
    gate_broadcast_width: tl.constexpr = 1,
    use_warp32: tl.constexpr = False,
):
    # Linearity of Hadamard rotation lets Pass 1 measure the unnormalized rotated row maximum
    # alongside sum_sq, then scale by inv_rms once before Pass 2 quantizes.
    sum_sq = tl.full((), 0.0, dtype=tl.float32)
    row_amax = tl.full((), 0.0, dtype=tl.float32)
    chunk_offsets = tl.arange(0, block_k)
    for chunk_start in range(0, row_width, block_k):
        offs = chunk_start + chunk_offsets
        offs_i64 = offs.to(tl.int64)
        mask = offs < row_width
        vals = _load_and_update_residual(
            x_ptr, res_ptr, x_row_off, r_row_off, offs_i64, mask, has_residual
        )
        if has_rms_norm:
            sum_sq += tl.sum(vals * vals, axis=0)
        if not has_static_scale:
            y_vals = (
                _apply_norm_scale_gate(
                    vals,
                    w_ptr,
                    w_group_off,
                    gate_ptr,
                    g_row_off,
                    offs_i64,
                    sw,
                    mask,
                    weight_offset,
                    has_norm_weight,
                    has_norm_weight_offset,
                    has_norm_gate,
                    gate_is_sigmoid,
                    gate_broadcast_width,
                )
                if (has_rms_norm or has_norm_gate)
                else tl.where(mask, vals, 0.0)
            )
            rot = rotate_hadamard_groups(
                y_vals,
                block_k,
                group_size,
                normalize=True,
                use_warp32=use_warp32,
                accelerator_backend=accelerator_backend,
            )
            row_amax = tl.maximum(row_amax, tl.max(tl.abs(rot), axis=0))

    inv_rms = (
        tl.rsqrt(sum_sq / row_width + eps) if has_rms_norm else tl.full((), 1.0, dtype=tl.float32)
    )
    if has_static_scale:
        scale = tl.load(static_scale_ptr)
    else:
        scale = tl.maximum(int8_scale_from_max(row_amax * inv_rms, reciprocal_scale), 1e-30)
    tl.store(scale_ptr + row, scale)

    src_ptr = res_ptr if has_residual else x_ptr
    src_row_off = r_row_off if has_residual else x_row_off
    for chunk_start in range(0, row_width, block_k):
        offs = chunk_start + chunk_offsets
        offs_i64 = offs.to(tl.int64)
        mask = offs < row_width
        vals = tl.load(src_ptr + src_row_off + offs_i64, mask=mask, other=0.0).to(tl.float32)
        if has_rms_norm:
            vals = vals * inv_rms
        if has_rms_norm or has_norm_gate:
            vals = _apply_norm_scale_gate(
                vals,
                w_ptr,
                w_group_off,
                gate_ptr,
                g_row_off,
                offs_i64,
                sw,
                mask,
                weight_offset,
                has_norm_weight,
                has_norm_weight_offset,
                has_norm_gate,
                gate_is_sigmoid,
                gate_broadcast_width,
            )
            if has_norm_out:
                tl.store(
                    norm_out_ptr + n_row_off + offs_i64,
                    vals.to(norm_out_ptr.dtype.element_ty),
                    mask=mask,
                )
        else:
            vals = tl.where(mask, vals, 0.0)
        rot = rotate_hadamard_groups(
            vals,
            block_k,
            group_size,
            normalize=True,
            use_warp32=use_warp32,
            accelerator_backend=accelerator_backend,
        )
        quantized = _quantize_int8(rot, scale, accelerator_backend)
        tl.store(q_ptr + out_row_off + offs_i64, quantized, mask=mask)


@triton.jit
def _grouped_in_row_single_pass(
    x_ptr,
    res_ptr,
    w_ptr,
    gate_ptr,
    norm_out_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    row,
    num_groups,
    group_dim,
    x_row_off,
    r_row_off,
    g_row_off,
    n_row_off,
    out_row_off,
    sw_group,
    sw,
    eps,
    weight_offset,
    group_size: tl.constexpr,
    has_residual: tl.constexpr,
    has_rms_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_norm_out: tl.constexpr,
    has_static_scale: tl.constexpr,
    block_g: tl.constexpr,
    block_k: tl.constexpr,
    accelerator_backend: tl.constexpr,
    reciprocal_scale: tl.constexpr,
    use_warp32: tl.constexpr = False,
):
    """Single-pass grouped RMSNorm + ConvRot + INT8 for rows with ``block_g * block_k <= 8192``."""
    offs_g = tl.arange(0, block_g)[:, None]
    offs_h = tl.arange(0, block_k)[None, :]
    mask = (offs_g < num_groups) & (offs_h < group_dim)
    elem_off = offs_g.to(tl.int64) * group_dim + offs_h.to(tl.int64)

    vals = tl.load(x_ptr + x_row_off + elem_off, mask=mask, other=0.0).to(tl.float32)
    if has_residual:
        r_vals = tl.load(res_ptr + r_row_off + elem_off, mask=mask, other=0.0).to(tl.float32)
        h_vals = (vals + r_vals).to(res_ptr.dtype.element_ty)
        tl.store(res_ptr + r_row_off + elem_off, h_vals, mask=mask)
        vals = h_vals.to(tl.float32)
    vals = tl.where(mask, vals, 0.0)
    if has_rms_norm:
        inv_rms = tl.rsqrt(tl.sum(vals * vals, axis=1) / group_dim + eps)[:, None]
        vals = vals * inv_rms
        if has_norm_weight:
            w_off = offs_g.to(tl.int64) * sw_group + offs_h.to(tl.int64) * sw
            w_vals = tl.load(w_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
            if has_norm_weight_offset:
                w_vals = w_vals + weight_offset
            vals = vals * w_vals
        if has_norm_gate:
            g_vals = tl.load(gate_ptr + g_row_off + elem_off, mask=mask, other=0.0).to(tl.float32)
            g_act = tl.sigmoid(g_vals) if gate_is_sigmoid else (g_vals * tl.sigmoid(g_vals))
            vals = vals * g_act
        vals = tl.where(mask, vals, 0.0)
        if has_norm_out:
            tl.store(
                norm_out_ptr + n_row_off + elem_off,
                vals.to(norm_out_ptr.dtype.element_ty),
                mask=mask,
            )

    # Precondition checked at launch: either group_size divides both group_dim and block_k,
    # or group_dim divides group_size with block_k == group_dim and (num_groups * group_dim)
    # divisible by group_size, so Hadamard groups never straddle valid/masked boundaries.
    flat = tl.reshape(vals, (block_g * block_k,))
    rot_flat = rotate_hadamard_groups(
        flat,
        block_g * block_k,
        group_size,
        normalize=True,
        use_warp32=use_warp32,
        accelerator_backend=accelerator_backend,
    )
    rotated = tl.reshape(rot_flat, (block_g, block_k))
    if has_static_scale:
        scale = tl.load(static_scale_ptr)
    else:
        row_amax = tl.max(tl.abs(rotated))
        scale = tl.maximum(int8_scale_from_max(row_amax, reciprocal_scale), 1e-30)
    quantized = _quantize_int8(rotated, scale, accelerator_backend)
    tl.store(q_ptr + out_row_off + elem_off, quantized, mask=mask)
    tl.store(scale_ptr + row, scale)


@triton.jit(do_not_specialize=["rows"])
def rms_norm_rotate_quantize_rows_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    gate_ptr,
    norm_out_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    rows,
    row_width,
    num_groups,
    group_dim,
    sx_row,
    sr_row,
    sw_group,
    sw,
    sg_row,
    sn_row,
    eps,
    weight_offset,
    group_size: tl.constexpr,
    has_residual: tl.constexpr,
    has_rms_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    is_grouped_weight: tl.constexpr,
    grouped_in_row: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_norm_out: tl.constexpr,
    has_static_scale: tl.constexpr,
    single_pass: tl.constexpr,
    block_g: tl.constexpr,
    block_k: tl.constexpr,
    accelerator_backend: tl.constexpr,
    reciprocal_scale: tl.constexpr = False,
    all_row_contiguous: tl.constexpr = False,
    gate_broadcast_width: tl.constexpr = 1,
    use_warp32: tl.constexpr = False,
    pdl_launch_dependents: tl.constexpr = False,
):
    """Fuse optional in-place residual add, RMSNorm, input gate, ConvRot, and INT8 quantize."""
    gdc_launch_dependents(pdl_launch_dependents, 8)
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    # ConvRot validates row_width % group_size == 0. For grouped_in_row with group_dim <
    # group_size, group_dim == block_k (a power-of-2 divisor of group_size); otherwise
    # group_dim % group_size == 0. Re-materializing that alignment preserves 128-bit vector
    # loads/stores and FP32 reduction layout under torch.compile(dynamic=True).
    aligned_width = tl.cast((tl.cast(row_width, tl.uint32) // group_size) * group_size, tl.int32)
    if grouped_in_row and block_k < group_size:
        aligned_group_dim = tl.full((), block_k, tl.int32)
    else:
        aligned_group_dim = tl.cast(
            (tl.cast(group_dim, tl.uint32) // group_size) * group_size, tl.int32
        )
    width_i64 = tl.cast(aligned_width, tl.int64)
    out_row_off = row * width_i64
    if all_row_contiguous:
        x_row_off = out_row_off
        r_row_off = out_row_off
        g_row_off = (
            out_row_off if gate_broadcast_width == 1 else row * (width_i64 // gate_broadcast_width)
        )
        n_row_off = out_row_off
        aligned_sw_group = tl.cast(aligned_group_dim, tl.int64)
    else:
        x_row_off = row * tl.cast(sx_row, tl.int64)
        r_row_off = row * tl.cast(sr_row, tl.int64)
        g_row_off = row * tl.cast(sg_row, tl.int64)
        n_row_off = row * tl.cast(sn_row, tl.int64)
        aligned_sw_group = tl.cast(sw_group, tl.int64)

    if grouped_in_row:
        _grouped_in_row_single_pass(
            x_ptr,
            res_ptr,
            w_ptr,
            gate_ptr,
            norm_out_ptr,
            q_ptr,
            scale_ptr,
            static_scale_ptr,
            row,
            num_groups,
            aligned_group_dim,
            x_row_off,
            r_row_off,
            g_row_off,
            n_row_off,
            out_row_off,
            aligned_sw_group,
            sw,
            eps,
            weight_offset,
            group_size=group_size,
            has_residual=has_residual,
            has_rms_norm=has_rms_norm,
            has_norm_weight=has_norm_weight,
            has_norm_weight_offset=has_norm_weight_offset,
            has_norm_gate=has_norm_gate,
            gate_is_sigmoid=gate_is_sigmoid,
            has_norm_out=has_norm_out,
            has_static_scale=has_static_scale,
            block_g=block_g,
            block_k=block_k,
            accelerator_backend=accelerator_backend,
            reciprocal_scale=reciprocal_scale,
            use_warp32=use_warp32,
        )
    else:
        w_group_off = (
            (row % num_groups) * aligned_sw_group if (has_norm_weight and is_grouped_weight) else 0
        )
        if single_pass:
            offs = tl.arange(0, block_k)
            offs_i64 = offs.to(tl.int64)
            mask = offs < aligned_width
            vals = tl.load(x_ptr + x_row_off + offs_i64, mask=mask, other=0.0).to(tl.float32)
            _norm_rotate_quantize_tile(
                vals,
                res_ptr,
                w_ptr,
                w_group_off,
                gate_ptr,
                norm_out_ptr,
                q_ptr,
                scale_ptr,
                static_scale_ptr,
                row,
                aligned_width,
                r_row_off,
                g_row_off,
                n_row_off,
                out_row_off,
                offs_i64,
                sw,
                mask,
                eps,
                weight_offset,
                group_size=group_size,
                has_residual=has_residual,
                has_rms_norm=has_rms_norm,
                has_norm_weight=has_norm_weight,
                has_norm_weight_offset=has_norm_weight_offset,
                has_norm_gate=has_norm_gate,
                gate_is_sigmoid=gate_is_sigmoid,
                has_norm_out=has_norm_out,
                has_static_scale=has_static_scale,
                block_k=block_k,
                accelerator_backend=accelerator_backend,
                reciprocal_scale=reciprocal_scale,
                gate_broadcast_width=gate_broadcast_width,
                use_warp32=use_warp32,
            )
        else:
            _rms_norm_rotate_quantize_two_pass(
                x_ptr,
                res_ptr,
                w_ptr,
                w_group_off,
                gate_ptr,
                norm_out_ptr,
                q_ptr,
                scale_ptr,
                static_scale_ptr,
                row,
                aligned_width,
                x_row_off,
                r_row_off,
                g_row_off,
                n_row_off,
                out_row_off,
                sw,
                eps,
                weight_offset,
                group_size=group_size,
                has_residual=has_residual,
                has_rms_norm=has_rms_norm,
                has_norm_weight=has_norm_weight,
                has_norm_weight_offset=has_norm_weight_offset,
                has_norm_gate=has_norm_gate,
                gate_is_sigmoid=gate_is_sigmoid,
                has_norm_out=has_norm_out,
                has_static_scale=has_static_scale,
                block_k=block_k,
                accelerator_backend=accelerator_backend,
                reciprocal_scale=reciprocal_scale,
                gate_broadcast_width=gate_broadcast_width,
                use_warp32=use_warp32,
            )


@triton.jit(
    do_not_specialize=(
        "x_ptr",
        "res_ptr",
        "w_ptr",
        "gate_ptr",
        "norm_out_ptr",
        "q_ptr",
        "scale_ptr",
        "static_scale_ptr",
        "data_ptrs_ptr",
        "flag_ptrs_ptr",
        "state_ptr",
        "rank",
        "rows",
        "row_units",
        "slot_units",
        "row_slot_units",
        "flag_row_stride",
        "sr_row",
        "sw",
        "sg_row",
        "sn_row",
        "timeout_ns",
    ),
)
def all_reduce_rms_norm_rotate_quantize_rows_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    gate_ptr,
    norm_out_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    data_ptrs_ptr,
    flag_ptrs_ptr,
    state_ptr,
    rank: tl.int32,
    rows: tl.int32,
    row_units: tl.int32,
    slot_units: tl.int64,
    row_slot_units: tl.int32,
    flag_row_stride: tl.int32,
    sr_row: tl.int64,
    sw: tl.int64,
    sg_row: tl.int64,
    sn_row: tl.int64,
    eps,
    weight_offset,
    timeout_ns: tl.int64,
    group_size: tl.constexpr,
    world_size: tl.constexpr,
    num_slots: tl.constexpr,
    block_k: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    has_residual: tl.constexpr,
    has_rms_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_norm_out: tl.constexpr,
    has_static_scale: tl.constexpr,
    accelerator_backend: tl.constexpr,
    reciprocal_scale: tl.constexpr = False,
):
    """Single-CTA-per-row fused ``all_reduce (+ residual) (+ rms_norm) + ConvRot + INT8``."""
    if tl.load(state_ptr + 2) != 0:
        return

    pid = tl.program_id(0)
    row = pid.to(tl.int64)
    base_step = tl.load(state_ptr) + 1
    elem_ty = x_ptr.dtype.element_ty
    elem_ptr_ty = tl.pointer_type(elem_ty)
    unit_scale = vec_elems if is_vec16 else 1
    row_width = tl.cast(row_units, tl.int64) * unit_scale
    slot_elems = tl.cast(slot_units, tl.int64) * unit_scale
    row_stride_slot = tl.cast(row_slot_units, tl.int64) * vec_elems

    offs = _tile_offs(0, block_k, vec_elems, is_vec16)
    mask = offs < row_width
    x_row_off = row * row_width
    row_slot_off = row * row_stride_slot

    ok, x, slot_base_row = _all_reduce_single_chunk_exchange(
        x_ptr + x_row_off,
        data_ptrs_ptr,
        flag_ptrs_ptr,
        pid,
        base_step,
        row_slot_off,
        offs,
        mask,
        slot_elems,
        timeout_ns,
        rank,
        flag_row_stride,
        elem_ptr_ty,
        world_size,
        num_slots,
        vec_elems,
        is_p2p_push,
        is_vec16,
    )
    if ok:
        acc = _all_reduce_canonical_sum(
            x,
            data_ptrs_ptr,
            slot_base_row,
            offs,
            mask,
            slot_elems,
            rank,
            elem_ptr_ty,
            world_size,
            vec_elems,
            is_p2p_push,
            is_vec16,
        )
        vals = acc.to(elem_ty).to(tl.float32)
        _norm_rotate_quantize_tile(
            vals,
            res_ptr,
            w_ptr,
            0,
            gate_ptr,
            norm_out_ptr,
            q_ptr,
            scale_ptr,
            static_scale_ptr,
            row,
            row_width,
            row * sr_row,
            row * sg_row,
            row * sn_row,
            x_row_off,
            offs,
            sw,
            mask,
            eps,
            weight_offset,
            group_size=group_size,
            has_residual=has_residual,
            has_rms_norm=has_rms_norm,
            has_norm_weight=has_norm_weight,
            has_norm_weight_offset=has_norm_weight_offset,
            has_norm_gate=has_norm_gate,
            gate_is_sigmoid=gate_is_sigmoid,
            has_norm_out=has_norm_out,
            has_static_scale=has_static_scale,
            block_k=block_k,
            accelerator_backend=accelerator_backend,
            reciprocal_scale=reciprocal_scale,
        )
    else:
        tl.atomic_store(state_ptr + 2, base_step, sem="release", scope="gpu")

    _advance_step(state_ptr, base_step, rows)


def can_fuse_grouped_in_row(num_groups: int, group_dim: int, group_size: int) -> bool:
    """Return whether grouped-in-row RMSNorm + ConvRot + INT8 fits the single-pass 2-D tile."""
    if num_groups <= 0 or group_dim <= 0 or group_size <= 0:
        return False
    block_g = triton.next_power_of_2(num_groups)
    block_h = triton.next_power_of_2(group_dim)
    if group_dim >= group_size:
        return (
            group_dim % group_size == 0 and block_g * block_h <= _FUSED_NORM_SINGLE_PASS_MAX_WIDTH
        )
    return (
        block_h == group_dim
        and group_size % group_dim == 0
        and (num_groups * group_dim) % group_size == 0
        and block_g * block_h <= _FUSED_NORM_SUBGROUP_MAX_WIDTH
    )


def _select_fused_norm_warps(tile_elems: int) -> int:
    if tile_elems <= 256:
        return 2
    if tile_elems <= 1024:
        return 4
    if tile_elems <= 4096:
        return 8
    return 16


def _select_fused_norm_schedule(
    row_width: int,
    num_groups: int,
    group_dim: int,
    group_size: int,
    *,
    grouped_in_row: bool,
) -> tuple[bool, int, int, int]:
    """Select ``(single_pass, block_g, block_k, num_warps)`` for fused norm+ConvRot+INT8."""
    if grouped_in_row:
        block_g = triton.next_power_of_2(num_groups)
        block_k = triton.next_power_of_2(group_dim)
        return True, block_g, block_k, _select_fused_norm_warps(block_g * block_k)
    if row_width <= _FUSED_NORM_SINGLE_PASS_MAX_WIDTH:
        block_k = max(group_size, triton.next_power_of_2(row_width))
        return True, 1, block_k, _select_fused_norm_warps(block_k)
    return False, 1, _FUSED_NORM_TWO_PASS_BLOCK_K, 8


def _all_rows_contiguous(
    row_width: int | torch.SymInt,
    group_dim: int | torch.SymInt,
    *,
    is_grouped_weight: bool,
    norm_weight: torch.Tensor | None,
    tensors: tuple[torch.Tensor | None, ...],
    norm_gate_2d: torch.Tensor | None = None,
    gate_broadcast_width: int = 1,
) -> bool:
    """Return whether every active 2-D tensor has row stride equal to its logical width."""
    if not all(t is None or bool(statically_known_true(t.stride(0) == row_width)) for t in tensors):
        return False
    if norm_gate_2d is not None:
        gate_row_width = (
            row_width if gate_broadcast_width == 1 else (row_width // gate_broadcast_width)
        )
        if not bool(statically_known_true(norm_gate_2d.stride(0) == gate_row_width)):
            return False
    return (
        not is_grouped_weight
        or norm_weight is None
        or bool(statically_known_true(norm_weight.stride(0) == group_dim))
    )


def _resolve_fused_norm_buffers(
    input_2d: torch.Tensor,
    norm_gate_2d: torch.Tensor | None,
    gate_broadcast_width: int,
    out: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate optional gate/out metadata and return contiguous ``(q_out, scale_out)``."""
    rows, row_width = input_2d.shape
    row_width_int = int(row_width)
    if gate_broadcast_width < 1 or row_width_int % gate_broadcast_width != 0:
        raise ValueError(
            f"gate_broadcast_width ({gate_broadcast_width}) must divide row_width ({row_width_int})"
        )
    if norm_gate_2d is not None:
        expected_gate_cols = row_width_int // gate_broadcast_width
        if norm_gate_2d.ndim != 2 or norm_gate_2d.shape != (rows, expected_gate_cols):
            raise ValueError(
                f"norm_gate_2d must have shape ({rows}, {expected_gate_cols}), "
                f"got {tuple(norm_gate_2d.shape)}"
            )
        if expected_gate_cols > 1 and norm_gate_2d.stride(1) != 1:
            raise ValueError("norm_gate_2d inner dimension must be contiguous")
    if out is None:
        return (
            torch.empty((rows, row_width), device=input_2d.device, dtype=torch.int8),
            torch.empty((rows,), device=input_2d.device, dtype=torch.float32),
        )
    q_out, scale_out = out
    if (
        q_out.shape != (rows, row_width)
        or q_out.dtype is not torch.int8
        or q_out.device != input_2d.device
        or not q_out.is_contiguous()
        or scale_out.shape != (rows,)
        or scale_out.dtype is not torch.float32
        or scale_out.device != input_2d.device
        or not scale_out.is_contiguous()
    ):
        raise ValueError(
            "fused preparation out buffers must be contiguous int8 [rows, row_width] "
            "and float32 [rows] on input device"
        )
    return q_out, scale_out


def rms_norm_rotate_quantize_input(
    input_2d: torch.Tensor,
    group_size: int,
    *,
    residual_2d: torch.Tensor | None = None,
    has_rms_norm: bool = True,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    norm_gate_2d: torch.Tensor | None = None,
    norm_gate_type: str = "silu",
    gate_broadcast_width: int = 1,
    norm_out_2d: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    grouped_in_row: bool = False,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    target: AcceleratorTarget | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused ``(residual_add +) (rms_norm +) (gate +) ConvRot + INT8`` on GPU."""
    resolved = AcceleratorTarget.from_device(input_2d.device) if target is None else target
    rows, row_width = input_2d.shape
    row_width_int = int(row_width)
    q_out, scale_out = _resolve_fused_norm_buffers(
        input_2d, norm_gate_2d, gate_broadcast_width, out
    )
    if isinstance(rows, int) and rows == 0:
        return q_out, scale_out

    is_grouped_weight = has_rms_norm and norm_weight is not None and norm_weight.ndim == 2
    if is_grouped_weight:
        assert norm_weight is not None
        num_groups_int = int(norm_weight.shape[0])
        group_dim_raw: int | torch.SymInt = norm_weight.shape[1]
        group_dim_int = int(group_dim_raw)
        sw_group: int | torch.SymInt = norm_weight.stride(0)
        sw: int | torch.SymInt = norm_weight.stride(1)
    else:
        num_groups_int = 1
        group_dim_raw = row_width
        group_dim_int = row_width_int
        sw_group = 0
        sw = norm_weight.stride(0) if norm_weight is not None else 0

    single_pass, block_g, block_k, num_warps = _select_fused_norm_schedule(
        row_width_int, num_groups_int, group_dim_int, group_size, grouped_in_row=grouped_in_row
    )

    has_residual = residual_2d is not None
    has_norm_weight = has_rms_norm and norm_weight is not None
    has_norm_weight_offset = has_norm_weight and (
        torch.compiler.is_compiling()
        or isinstance(norm_weight_offset, torch.SymFloat)
        or norm_weight_offset != 0.0
    )
    has_norm_gate = norm_gate_2d is not None
    has_norm_out = has_rms_norm and norm_out_2d is not None
    has_static_scale = input_scale is not None

    # Pass already-mutated q_out for unused outputs and scale_out for unused static_scale so
    # Dynamo never falsely marks read-only inputs as mutated.
    res_arg = residual_2d if residual_2d is not None else q_out
    w_arg = norm_weight if norm_weight is not None else input_2d
    g_arg = norm_gate_2d if norm_gate_2d is not None else input_2d
    n_arg = norm_out_2d if norm_out_2d is not None else q_out
    static_arg = input_scale if input_scale is not None else scale_out

    sx_row = input_2d.stride(0)
    sr_row = residual_2d.stride(0) if residual_2d is not None else row_width_int
    sg_row = norm_gate_2d.stride(0) if norm_gate_2d is not None else row_width_int
    sn_row = norm_out_2d.stride(0) if norm_out_2d is not None else row_width_int
    all_row_contiguous = _all_rows_contiguous(
        row_width,
        group_dim_raw,
        is_grouped_weight=is_grouped_weight,
        norm_weight=norm_weight,
        tensors=(input_2d, residual_2d, norm_out_2d),
        norm_gate_2d=norm_gate_2d,
        gate_broadcast_width=gate_broadcast_width,
    )

    tile_elems = block_g * block_k if grouped_in_row else block_k
    use_warp32, num_warps, grid_x, compiler_options = convrot_backend.warp32_launch_config(
        resolved, rows, tile_elems, group_size, default_num_warps=num_warps
    )
    pdl_launch_dependents = _use_pdl(resolved)

    with device_context(input_2d.device):
        rms_norm_rotate_quantize_rows_kernel[(grid_x,)](
            input_2d,
            res_arg,
            w_arg,
            g_arg,
            n_arg,
            q_out,
            scale_out,
            static_arg,
            rows,
            row_width_int,
            num_groups_int,
            group_dim_int,
            sx_row,
            sr_row,
            sw_group,
            sw,
            sg_row,
            sn_row,
            norm_eps,
            norm_weight_offset,
            group_size=group_size,
            has_residual=has_residual,
            has_rms_norm=has_rms_norm,
            has_norm_weight=has_norm_weight,
            is_grouped_weight=is_grouped_weight,
            grouped_in_row=grouped_in_row,
            has_norm_weight_offset=has_norm_weight_offset,
            has_norm_gate=has_norm_gate,
            gate_is_sigmoid=norm_gate_type == "sigmoid",
            has_norm_out=has_norm_out,
            has_static_scale=has_static_scale,
            single_pass=single_pass,
            block_g=block_g,
            block_k=block_k,
            accelerator_backend=resolved.backend,
            reciprocal_scale=resolved.is_amd_hip,
            all_row_contiguous=all_row_contiguous,
            gate_broadcast_width=gate_broadcast_width,
            use_warp32=use_warp32,
            pdl_launch_dependents=pdl_launch_dependents,
            num_warps=num_warps,
            **compiler_options,
        )
    return q_out, scale_out


def all_reduce_rms_norm_rotate_quantize_input(
    input_2d: torch.Tensor,
    group_size: int,
    data_ptrs: torch.Tensor,
    flag_ptrs: torch.Tensor,
    state: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    slot_bytes: int,
    num_slots: int,
    flag_row_stride: int,
    is_p2p_push: bool,
    timeout_ns: int,
    residual_2d: torch.Tensor | None = None,
    has_rms_norm: bool = True,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    norm_gate_2d: torch.Tensor | None = None,
    norm_gate_type: str = "silu",
    norm_out_2d: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    target: AcceleratorTarget | None = None,
    warmup_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch 1-CTA/row fused ``all_reduce (+ residual) (+ rms_norm) + ConvRot + INT8``."""
    resolved = AcceleratorTarget.from_device(input_2d.device) if target is None else target
    rows, row_width = input_2d.shape
    q_out = torch.empty((rows, row_width), device=input_2d.device, dtype=torch.int8)
    scale_out = torch.empty((rows,), device=input_2d.device, dtype=torch.float32)
    if rows == 0:
        return q_out, scale_out

    row_width_int = int(row_width)
    elem_bytes = input_2d.element_size()
    vec_elems = 16 // elem_bytes
    slot_elems = slot_bytes // elem_bytes
    row_slot_units = _cdiv(row_width_int, vec_elems)
    block_k = max(group_size, triton.next_power_of_2(row_width_int))
    if block_k <= 256:
        num_warps = 2
    elif block_k <= 1024:
        num_warps = 4
    elif block_k <= 4096:
        num_warps = 8
    else:
        num_warps = 16

    is_vec16 = (input_2d.data_ptr() % 16 == 0) and (row_width_int % vec_elems == 0)
    row_units = row_width_int // vec_elems if is_vec16 else row_width_int
    slot_units = slot_elems // vec_elems if is_vec16 else slot_elems

    has_residual = residual_2d is not None
    has_norm_weight = has_rms_norm and norm_weight is not None
    has_norm_weight_offset = has_norm_weight and norm_weight_offset != 0.0
    has_norm_gate = has_rms_norm and norm_gate_2d is not None
    has_norm_out = has_rms_norm and norm_out_2d is not None
    has_static_scale = input_scale is not None

    res_arg = residual_2d if residual_2d is not None else q_out
    w_arg = norm_weight if norm_weight is not None else input_2d
    g_arg = norm_gate_2d if norm_gate_2d is not None else input_2d
    n_arg = norm_out_2d if norm_out_2d is not None else q_out
    static_arg = input_scale if input_scale is not None else scale_out

    sr_row = residual_2d.stride(0) if residual_2d is not None else row_width_int
    sw = norm_weight.stride(0) if norm_weight is not None else 0
    sg_row = norm_gate_2d.stride(0) if norm_gate_2d is not None else row_width_int
    sn_row = norm_out_2d.stride(0) if norm_out_2d is not None else row_width_int

    _launch_kernel(
        all_reduce_rms_norm_rotate_quantize_rows_kernel,
        device=input_2d.device,
        grid=(rows,),
        args=(
            input_2d,
            res_arg,
            w_arg,
            g_arg,
            n_arg,
            q_out,
            scale_out,
            static_arg,
            data_ptrs,
            flag_ptrs,
            state,
            rank,
            rows,
            row_units,
            slot_units,
            row_slot_units,
            flag_row_stride,
            sr_row,
            sw,
            sg_row,
            sn_row,
            norm_eps,
            norm_weight_offset,
            timeout_ns,
        ),
        constexprs={
            "group_size": group_size,
            "world_size": world_size,
            "num_slots": num_slots,
            "block_k": block_k,
            "vec_elems": vec_elems,
            "is_p2p_push": is_p2p_push,
            "is_vec16": is_vec16,
            "has_residual": has_residual,
            "has_rms_norm": has_rms_norm,
            "has_norm_weight": has_norm_weight,
            "has_norm_weight_offset": has_norm_weight_offset,
            "has_norm_gate": has_norm_gate,
            "gate_is_sigmoid": norm_gate_type == "sigmoid",
            "has_norm_out": has_norm_out,
            "has_static_scale": has_static_scale,
            "accelerator_backend": resolved.backend,
            "reciprocal_scale": resolved.is_amd_hip,
        },
        num_warps=num_warps,
        warmup_only=warmup_only,
    )
    return q_out, scale_out


@triton.jit
def requantize_update_rows_kernel(
    q_ptr,
    scale_ptr,
    update_ptr,
    row_width,
    stride_q_row,
    stride_q_col,
    stride_scale_row,
    stride_update_row,
    stride_update_col,
    beta,
    alpha,
    rounding_seed,
    start_row,
    block_size: tl.constexpr,
    has_base: tl.constexpr,
    has_update: tl.constexpr,
    stochastic: tl.constexpr,
    accelerator_backend: tl.constexpr,
    reciprocal_scale: tl.constexpr = False,
):
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    offsets = tl.arange(0, block_size)
    offsets_i64 = offsets.to(tl.int64)
    mask = offsets < row_width
    if has_base:
        quantized = tl.load(
            q_ptr + row_i64 * stride_q_row + offsets_i64 * stride_q_col,
            mask=mask,
            other=0,
        )
        old_scale = tl.load(scale_ptr + row_i64 * stride_scale_row)
        values = beta * quantized.to(tl.float32) * old_scale
    else:
        values = tl.zeros((block_size,), dtype=tl.float32)
    if has_update:
        update = tl.load(
            update_ptr + row_i64 * stride_update_row + offsets_i64 * stride_update_col,
            mask=mask,
            other=0.0,
        )
        values += alpha * update.to(tl.float32)
    scale = tl.maximum(
        int8_scale_from_max(tl.max(tl.abs(values).to(tl.float32), axis=0), reciprocal_scale),
        1e-30,
    )
    quantized = _quantize_int8(values, scale, accelerator_backend)
    if stochastic:
        stochastic_scaled = values.to(tl.float32) / scale
        logical_offsets = (row_i64 + start_row) * row_width + offsets_i64
        quantized = stochastic_round_to_int(
            stochastic_scaled,
            quantized,
            rounding_seed,
            logical_offsets,
            -128,
            127,
        ).to(tl.int8)
    tl.store(
        q_ptr + row_i64 * stride_q_row + offsets_i64 * stride_q_col,
        quantized,
        mask=mask,
    )
    tl.store(scale_ptr + row_i64 * stride_scale_row, scale)


@triton.jit
def merge_lora_tiles_kernel(
    q_ptr,
    scale_ptr,
    new_scale_ptr,
    mat1_ptr,
    mat2_ptr,
    maxima_ptr,
    rows_count,
    row_width: tl.constexpr,
    rank: tl.constexpr,
    stride_a_row: tl.constexpr,
    stride_a_col: tl.constexpr,
    stride_b_row: tl.constexpr,
    stride_b_col: tl.constexpr,
    beta,
    alpha,
    rounding_seed,
    group_size: tl.constexpr,
    matmul_dtype: tl.constexpr,
    has_base: tl.constexpr,
    stochastic: tl.constexpr,
    write_maxima: tl.constexpr,
    single_tile: tl.constexpr,
    accelerator_backend: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Rotate, multiply, and merge a tile; retain only maxima between passes."""
    rows = (tl.program_id(0) * block_m + tl.arange(0, block_m)).to(tl.int64)
    tile = tl.program_id(1)
    columns = (tile * block_n + tl.arange(0, block_n)).to(tl.int64)
    valid = (rows[:, None] < rows_count) & (columns[None, :] < row_width)
    reduction = tl.arange(0, block_k)
    product = tl.full((block_m, block_n), 0.0, tl.float32)
    logical_dtype: tl.constexpr = mat2_ptr.dtype.element_ty
    for start in range(tl.cdiv(rank, block_k)):
        k = (start * block_k + reduction).to(tl.int64)
        left = tl.load(
            mat1_ptr + rows[:, None] * stride_a_row + k[None, :] * stride_a_col,
            (rows[:, None] < rows_count) & (k[None, :] < rank),
            0.0,
        ).to(matmul_dtype)
        right = tl.load(
            mat2_ptr + k[:, None] * stride_b_row + columns[None, :] * stride_b_col,
            (k[:, None] < rank) & (columns[None, :] < row_width),
            0.0,
        ).to(tl.float32)
        rotated = convrot_backend.rotate_hadamard_groups(
            tl.reshape(right, (block_k * block_n,)), block_k * block_n, group_size
        )
        right = tl.reshape(rotated * (group_size**-0.5), (block_k, block_n))
        # Match materialized rotation, autocast, and GEMM-result rounding.
        right = right.to(logical_dtype).to(matmul_dtype)
        product = tl.dot(
            left,
            right,
            product,
            input_precision="tf32x3" if accelerator_backend == "cuda" else "ieee",
        )
    update = product.to(matmul_dtype).to(tl.float32)
    values = tl.full((block_m, block_n), 0.0, tl.float32)
    if has_base:
        base = tl.load(q_ptr + rows[:, None] * row_width + columns[None, :], valid, 0)
        old_scale = tl.load(scale_ptr + rows, rows < rows_count, 0.0)
        values = beta * base.to(tl.float32) * old_scale[:, None]
    values += alpha * update
    values = tl.where(valid, values, 0.0)
    if write_maxima:
        maximum = tl.max(tl.abs(values), axis=1)
        tl.store(
            maxima_ptr + rows * tl.cdiv(row_width, block_n) + tile,
            maximum,
            rows < rows_count,
        )
    else:
        if single_tile:
            scale = tl.maximum(
                int8_scale_from_max(tl.max(tl.abs(values), axis=1), accelerator_backend == "hip"),
                1e-30,
            )
        else:
            scale = tl.load(new_scale_ptr + rows, rows < rows_count, 1.0)
        quantized = _quantize_int8(values, scale[:, None], accelerator_backend)
        if stochastic:
            quantized = stochastic_round_to_int(
                values / scale[:, None],
                quantized,
                rounding_seed,
                rows[:, None] * row_width + columns[None, :],
                -128,
                127,
            ).to(tl.int8)
        tl.store(q_ptr + rows[:, None] * row_width + columns[None, :], quantized, valid)
        if single_tile:
            tl.store(scale_ptr + rows, scale, rows < rows_count)


def _addmm_fused_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    group_size: int,
    beta: float,
    alpha: float,
    rounding_seed: int | None = None,
    *,
    target: AcceleratorTarget | None = None,
) -> None:
    """Merge contiguous INT8 rows with group-aligned tiles.

    The first pass computes maxima; the second recomputes and packs the
    product using complete-row scales. Keeping the old scales until all
    packing CTAs finish prevents a race with base-weight dequantization.
    One-column-tile rows can reduce and pack in one pass. Rotation and GEMM
    retain the batched path's dtype rounding boundaries, including autocast.
    """
    resolved = AcceleratorTarget.from_device(qdata.device) if target is None else target
    if alpha == 0 or mat1.shape[1] == 0:
        _requantize_update_(
            qdata,
            scale,
            qdata,
            beta,
            alpha,
            rounding_seed,
            has_update=False,
            target=resolved,
        )
        return
    rows, width = qdata.shape
    block_n = max(128, group_size)
    tiles = triton.cdiv(width, block_n)
    maxima = (
        torch.empty((rows, tiles), device=qdata.device, dtype=torch.float32) if tiles > 1 else None
    )
    new_scale = torch.empty_like(scale) if tiles > 1 else scale
    dtype = (
        torch.get_autocast_dtype(qdata.device.type)
        if torch.is_autocast_enabled(qdata.device.type)
        else mat1.dtype
    )
    matmul_dtype = {
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
        torch.float32: tl.float32,
    }[dtype]
    with device_context(qdata.device):
        for write_maxima in (True, False) if tiles > 1 else (False,):
            merge_lora_tiles_kernel[(triton.cdiv(rows, _ADDMM_BLOCK_M), tiles)](
                qdata,
                scale,
                new_scale,
                mat1,
                mat2,
                maxima,
                rows,
                width,
                mat1.shape[1],
                *mat1.stride(),
                *mat2.stride(),
                beta,
                alpha,
                0 if rounding_seed is None else rounding_seed,
                group_size=group_size,
                matmul_dtype=matmul_dtype,
                has_base=beta != 0,
                stochastic=rounding_seed is not None,
                write_maxima=write_maxima,
                single_tile=tiles == 1,
                accelerator_backend=resolved.backend,
                block_m=_ADDMM_BLOCK_M,
                block_n=block_n,
                block_k=_ADDMM_BLOCK_K,
                num_warps=_ADDMM_NUM_WARPS,
                num_stages=_ADDMM_NUM_STAGES,
            )
            if write_maxima:
                reduce_row_scales_kernel[(rows,)](
                    maxima,
                    new_scale,
                    tiles,
                    block_size=triton.next_power_of_2(tiles),
                    reciprocal_scale=resolved.is_amd_hip,
                    num_warps=4,
                )
        # Every packing CTA must finish reading the old scales before replacement.
        if tiles > 1:
            scale.copy_(new_scale)


def addmm_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    group_size: int,
    beta: float,
    alpha: float,
    rounding_seed: int | None = None,
) -> None:
    """Fuse supported matrix updates, with bounded GEMM batches on other targets."""
    if alpha != 0 and mat1.shape[1] != 0:
        # Tiles and row batches overwrite storage while other tiles/batches
        # may still read the factors. Snapshot only factors sharing that storage.
        if _shares_storage(mat1, qdata) or _shares_storage(mat1, scale):
            mat1 = mat1.clone()
        if _shares_storage(mat2, qdata) or _shares_storage(mat2, scale):
            mat2 = mat2.clone()
    target = AcceleratorTarget.from_device(qdata.device)
    if _supports_fused_addmm(target):
        _addmm_fused_(
            qdata, scale, mat1, mat2, group_size, beta, alpha, rounding_seed, target=target
        )
    else:
        _addmm_batched_(
            qdata, scale, mat1, mat2, group_size, beta, alpha, rounding_seed, target=target
        )


def _addmm_batched_(
    qdata, scale, mat1, mat2, group_size, beta, alpha, rounding_seed=None, *, target=None
):
    """Rotate the right factor and merge row batches with a bounded product buffer."""
    has_update = alpha != 0 and mat1.shape[1] != 0
    if not has_update:
        _requantize_update_(
            qdata, scale, qdata, beta, alpha, rounding_seed, has_update=False, target=target
        )
        return

    mat2_contiguous = mat2.contiguous()
    rotated_mat2 = torch.empty_like(mat2_contiguous)
    convrot_backend.rotate_input(mat2_contiguous, rotated_mat2, group_size, num_warps=4)
    rows, width = qdata.shape
    batch_rows = min(rows, max(1, _UPDATE_WORKSPACE_BYTES // (width * mat1.element_size())))
    if batch_rows == rows:
        update = torch.mm(mat1, rotated_mat2)
        _requantize_update_(
            qdata, scale, update, beta, alpha, rounding_seed, has_update=True, target=target
        )
        return
    for start in range(0, rows, batch_rows):
        stop = min(start + batch_rows, rows)
        batch_update = torch.mm(mat1[start:stop], rotated_mat2)
        _requantize_update_(
            qdata[start:stop],
            scale[start:stop],
            batch_update,
            beta,
            alpha,
            rounding_seed,
            has_update=True,
            start_row=start,
            target=target,
        )
        # Release before the next matmul allocates, keeping only one product live.
        del batch_update


def _requantize_update_(
    qdata, scale, update, beta, alpha, rounding_seed, *, has_update, start_row=0, target=None
):
    """Refill rowwise storage with one shared schedule on the weight's device."""
    resolved = AcceleratorTarget.from_device(qdata.device) if target is None else target
    out_features, in_features = qdata.shape
    with device_context(qdata.device):
        requantize_update_rows_kernel[(out_features,)](
            qdata,
            scale,
            update,
            in_features,
            qdata.stride(0),
            qdata.stride(1),
            scale.stride(0),
            update.stride(0),
            update.stride(1),
            beta,
            alpha,
            0 if rounding_seed is None else rounding_seed,
            start_row,
            block_size=max(128, triton.next_power_of_2(in_features)),
            has_base=beta != 0,
            has_update=has_update,
            stochastic=rounding_seed is not None,
            reciprocal_scale=resolved.is_amd_hip,
            accelerator_backend=resolved.backend,
            num_warps=8,
        )


def add_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    update: torch.Tensor,
    group_size: int,
    beta: float,
    alpha: float,
    rounding_seed: int | None = None,
) -> None:
    """Rotate a dense update and merge it into existing rowwise storage."""
    has_update = alpha != 0
    if has_update:
        update_contiguous = update.contiguous()
        rotated_update = torch.empty_like(update_contiguous)
        convrot_backend.rotate_input(update_contiguous, rotated_update, group_size, num_warps=4)
    else:
        rotated_update = qdata
    _requantize_update_(
        qdata,
        scale,
        rotated_update,
        beta,
        alpha,
        rounding_seed,
        has_update=has_update,
    )
