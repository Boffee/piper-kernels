"""Pure shared Triton GPU kernels for dense Piper Attention (K1024/V1024 prep and LSE merge)."""

from .lse_merge import (
    MAX_MERGE_WAVES,
    MERGE_STRIDE_FIELDS,
    REDUCE_NUM_WARPS,
    piper_merge_two_waves_kernel,
)
from .quantization import (
    BLOCK_N,
    CENTER_CHUNK,
    CHUNK_MEAN_SPLITS,
    TILES_PER_CHUNK,
    VALUE_MEAN_SCALE_FLOOR,
    piper_chunk_partial_sum_k1024_kernel,
    piper_quantize_key_k1024_kernel,
    piper_quantize_value_k1024_kernel,
)

__all__ = [
    "BLOCK_N",
    "CENTER_CHUNK",
    "CHUNK_MEAN_SPLITS",
    "MAX_MERGE_WAVES",
    "MERGE_STRIDE_FIELDS",
    "REDUCE_NUM_WARPS",
    "TILES_PER_CHUNK",
    "VALUE_MEAN_SCALE_FLOOR",
    "piper_chunk_partial_sum_k1024_kernel",
    "piper_merge_two_waves_kernel",
    "piper_quantize_key_k1024_kernel",
    "piper_quantize_value_k1024_kernel",
]
