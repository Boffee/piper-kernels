"""Quantized weight tensors, storage protocols, sharding, and format codecs."""

from __future__ import annotations

from . import trellis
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
from ._metadata import (
    SUPPORTED_WEIGHT_FORMATS,
    WeightMetadataSpec,
    decode_weight_metadata,
    encode_weight_metadata,
    resolve_weight_format,
)
from ._sharding import ByteRange, shard_quantized_weight, trellis_row_shard_byte_range

__all__ = [
    "SUPPORTED_GROUP_SIZES",
    "SUPPORTED_WEIGHT_FORMATS",
    "ByteRange",
    "ColSlicePlan",
    "ConvRotInt8Tensor",
    "ConvRotTrellisTensor",
    "GatherSlotSpan",
    "QuantizedWeight",
    "RowSlicePlan",
    "SlotSpan",
    "StridedSlotSpan",
    "WeightCapabilities",
    "WeightMetadataSpec",
    "decode_weight_metadata",
    "encode_weight_metadata",
    "resolve_weight_format",
    "shard_quantized_weight",
    "trellis",
    "trellis_row_shard_byte_range",
]
