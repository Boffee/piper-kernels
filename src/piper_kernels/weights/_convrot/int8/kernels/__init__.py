"""Pure Triton GPU kernels for ConvRot INT8 rotation, quantization, and weight updates."""

from __future__ import annotations

from .dequantize import convrot_int8_dequantize_groups_kernel
from .head_epilogue import (
    convrot_int8_quantize_head_groups_kernel,
    convrot_int8_quantize_head_stride64_kernel,
    convrot_store_head_epilogue,
)
from .norm import (
    convrot_int8_all_reduce_norm_rotate_quantize_rows_kernel,
    convrot_int8_norm_rotate_quantize_rows_kernel,
)
from .quantize import (
    convrot_int8_quantize_rows_kernel,
    convrot_int8_quantize_split_k_rows_kernel,
    convrot_int8_reduce_row_scales_kernel,
    convrot_int8_rotate_quantize_rows_kernel,
    convrot_int8_rotate_quantize_split_k_kernel,
    convrot_int8_rotate_quantize_streaming_rows_kernel,
)
from .update import (
    ADDMM_BLOCK_K,
    ADDMM_BLOCK_M,
    ADDMM_BLOCK_N,
    ADDMM_NUM_STAGES,
    ADDMM_NUM_WARPS,
    convrot_int8_merge_lora_tiles_kernel,
    convrot_int8_requantize_update_rows_kernel,
)

__all__ = [
    "ADDMM_BLOCK_K",
    "ADDMM_BLOCK_M",
    "ADDMM_BLOCK_N",
    "ADDMM_NUM_STAGES",
    "ADDMM_NUM_WARPS",
    "convrot_int8_all_reduce_norm_rotate_quantize_rows_kernel",
    "convrot_int8_dequantize_groups_kernel",
    "convrot_int8_merge_lora_tiles_kernel",
    "convrot_int8_norm_rotate_quantize_rows_kernel",
    "convrot_int8_quantize_head_groups_kernel",
    "convrot_int8_quantize_head_stride64_kernel",
    "convrot_int8_quantize_rows_kernel",
    "convrot_int8_quantize_split_k_rows_kernel",
    "convrot_int8_reduce_row_scales_kernel",
    "convrot_int8_requantize_update_rows_kernel",
    "convrot_int8_rotate_quantize_rows_kernel",
    "convrot_int8_rotate_quantize_split_k_kernel",
    "convrot_int8_rotate_quantize_streaming_rows_kernel",
    "convrot_store_head_epilogue",
]
