"""Quantized weight tensors, storage protocols, sharding, and format codecs."""

from __future__ import annotations

from . import trellis
from ._convrot.int8.tensor import ConvRotInt8Tensor
from ._convrot.trellis.tensor import ConvRotTrellisTensor
from ._convrot.validation import SUPPORTED_GROUP_SIZES
from ._dispatch import QuantizedWeight
from ._fp8.tensor import Fp8Tensor
from ._metadata import (
    SUPPORTED_WEIGHT_FORMATS,
    WeightFormatId,
    WeightMetadataSpec,
    decode_weight_metadata,
    encode_weight_metadata,
    resolve_weight_format,
)
from ._mxfp.tensor import Mxfp4Tensor, Mxfp8Tensor
from ._sharding import shard_quantized_weight
from ._storage import (
    ConcatSlotSpan,
    GatherSlotSpan,
    SliceSpan,
    SlotSpan,
    StoragePlan,
    StorageSlotSpec,
    StridedSlotSpan,
    WeightCapabilities,
)

__all__ = [
    "SUPPORTED_GROUP_SIZES",
    "SUPPORTED_WEIGHT_FORMATS",
    "ConcatSlotSpan",
    "ConvRotInt8Tensor",
    "ConvRotTrellisTensor",
    "Fp8Tensor",
    "GatherSlotSpan",
    "Mxfp4Tensor",
    "Mxfp8Tensor",
    "QuantizedWeight",
    "SliceSpan",
    "SlotSpan",
    "StoragePlan",
    "StorageSlotSpec",
    "StridedSlotSpan",
    "WeightCapabilities",
    "WeightFormatId",
    "WeightMetadataSpec",
    "decode_weight_metadata",
    "encode_weight_metadata",
    "resolve_weight_format",
    "shard_quantized_weight",
    "trellis",
]
