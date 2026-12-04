"""Quantized weight tensors, storage protocols, sharding, and format codecs."""

from __future__ import annotations

from . import gguf, trellis
from ._convrot._rotation import SUPPORTED_GROUP_SIZES
from ._convrot.int8.tensor import ConvRotInt8Tensor
from ._convrot.trellis.tensor import ConvRotTrellisTensor
from ._dispatch import (
    ColSlicePlan,
    GatherSlotSpan,
    QuantizedWeight,
    RowSlicePlan,
    SlotSpan,
    StridedSlotSpan,
    WeightCapabilities,
)
from ._sharding import ByteRange, shard_quantized_weight, trellis_row_shard_byte_range
from .gguf._tensor import GgufTensor

__all__ = [
    "SUPPORTED_GROUP_SIZES",
    "ByteRange",
    "ColSlicePlan",
    "ConvRotInt8Tensor",
    "ConvRotTrellisTensor",
    "GatherSlotSpan",
    "GgufTensor",
    "QuantizedWeight",
    "RowSlicePlan",
    "SlotSpan",
    "StridedSlotSpan",
    "WeightCapabilities",
    "gguf",
    "shard_quantized_weight",
    "trellis",
    "trellis_row_shard_byte_range",
]
