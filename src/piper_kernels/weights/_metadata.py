"""Single-weight JSON metadata codec and format registry for ``QuantizedWeight``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, overload

import torch

from ._convrot.int8.tensor import ConvRotInt8Tensor
from ._convrot.trellis.tensor import ConvRotTrellisTensor
from ._convrot.validation import validate_group_size
from ._dispatch import QuantizedWeight
from .trellis._layout import validate_block_size

type WeightFormatId = Literal["convrot_int8", "convrot_trellis"]

_DTYPE_TO_NAME: Mapping[torch.dtype, str] = MappingProxyType(
    {
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
        torch.float32: "float32",
    }
)
_NAME_TO_DTYPE: Mapping[str, torch.dtype] = MappingProxyType(
    {name: dtype for dtype, name in _DTYPE_TO_NAME.items()}
)
_FORMAT_REGISTRY: Mapping[str, type[QuantizedWeight]] = MappingProxyType(
    {
        "convrot_int8": ConvRotInt8Tensor,
        "convrot_trellis": ConvRotTrellisTensor,
    }
)

SUPPORTED_WEIGHT_FORMATS: tuple[WeightFormatId, ...] = ("convrot_int8", "convrot_trellis")


@overload
def resolve_weight_format(format_id: Literal["convrot_int8"]) -> type[ConvRotInt8Tensor]: ...


@overload
def resolve_weight_format(format_id: Literal["convrot_trellis"]) -> type[ConvRotTrellisTensor]: ...


@overload
def resolve_weight_format(format_id: str) -> type[QuantizedWeight]: ...


def resolve_weight_format(format_id: str) -> type[QuantizedWeight]:
    """Return the concrete ``QuantizedWeight`` subclass registered for ``format_id``."""
    if not isinstance(format_id, str):
        raise TypeError(f"weight format_id must be a str, got {type(format_id).__name__}")
    weight_type = _FORMAT_REGISTRY.get(format_id)
    if weight_type is None:
        supported = ", ".join(SUPPORTED_WEIGHT_FORMATS)
        raise ValueError(
            f"unsupported quantized weight format {format_id!r}; expected one of: {supported}"
        )
    return weight_type


def _require_registered_type(weight_type: object) -> tuple[WeightFormatId, type[QuantizedWeight]]:
    if not (isinstance(weight_type, type) and issubclass(weight_type, QuantizedWeight)):
        raise TypeError(f"expected a QuantizedWeight subclass, got {type(weight_type).__name__}")
    format_id = weight_type.format_id
    if (
        format_id not in ("convrot_int8", "convrot_trellis")
        or _FORMAT_REGISTRY.get(format_id) is not weight_type
    ):
        raise ValueError(f"{weight_type.__name__} is not a registered quantized weight format")
    return format_id, weight_type


def _validate_int_field(name: str, value: object, format_id: str) -> int:
    if type(value) is not int:
        raise ValueError(
            f"{format_id!r} metadata field {name!r} must be an int, got {type(value).__name__}"
        )
    if name == "group_size":
        validate_group_size(value)
    elif name == "block_size":
        validate_block_size(value)
    return value


def _validate_dtype_field(
    value: object,
    format_id: str,
    *,
    from_json: bool,
) -> tuple[torch.dtype, str]:
    if from_json:
        if not isinstance(value, str) or value not in _NAME_TO_DTYPE:
            supported = ", ".join(_NAME_TO_DTYPE)
            raise ValueError(
                f"{format_id!r} metadata field 'dtype' must be one of {supported}, got {value!r}"
            )
        return _NAME_TO_DTYPE[value], value
    if not isinstance(value, torch.dtype) or value not in _DTYPE_TO_NAME:
        supported = ", ".join(str(dt) for dt in _DTYPE_TO_NAME)
        raise ValueError(
            f"{format_id!r} metadata field 'dtype' must be one of {supported}, got {value!r}"
        )
    return value, _DTYPE_TO_NAME[value]


def _validate_and_normalize(
    weight_type: type[QuantizedWeight],
    raw_metadata: Mapping[str, object],
    *,
    from_json: bool,
) -> tuple[WeightFormatId, dict[str, object], dict[str, object]]:
    format_id, resolved_type = _require_registered_type(weight_type)
    if not isinstance(raw_metadata, Mapping):
        raise TypeError(
            f"{format_id!r} metadata must be a mapping, got {type(raw_metadata).__name__}"
        )
    for key in raw_metadata:
        if not isinstance(key, str):
            raise ValueError(
                f"{format_id!r} metadata keys must be strings, got {type(key).__name__}"
            )
    expected_keys = tuple(resolved_type.tensor_attribute_names)
    expected_set = set(expected_keys)
    missing = [key for key in expected_keys if key not in raw_metadata]
    if missing:
        raise ValueError(f"{format_id!r} metadata missing required fields: {missing}")
    extra = sorted(set(raw_metadata) - expected_set)
    if extra:
        raise ValueError(f"{format_id!r} metadata received unexpected fields: {extra}")

    runtime_meta: dict[str, object] = {}
    json_meta: dict[str, object] = {"format": format_id}
    for key in expected_keys:
        raw_value = raw_metadata[key]
        if key == "dtype":
            dtype_val, dtype_name = _validate_dtype_field(raw_value, format_id, from_json=from_json)
            runtime_meta[key] = dtype_val
            json_meta[key] = dtype_name
        elif key in ("group_size", "block_size"):
            int_val = _validate_int_field(key, raw_value, format_id)
            runtime_meta[key] = int_val
            json_meta[key] = int_val
        else:
            raise ValueError(f"{format_id!r} metadata has unsupported attribute {key!r}")
    return format_id, runtime_meta, json_meta


# Omit ``slots=True``: Python 3.14 frozen+slots raises TypeError on @property writes.
@dataclass(frozen=True)
class WeightMetadataSpec:
    """Validated, hashable single-weight metadata bridging JSON leaves and ``from_storage``."""

    format: WeightFormatId
    weight_type: type[QuantizedWeight]
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        format_id, runtime_meta, _ = _validate_and_normalize(
            self.weight_type, self.metadata, from_json=False
        )
        if not isinstance(self.format, str) or self.format != format_id:
            raise ValueError(
                f"WeightMetadataSpec format {self.format!r} does not match "
                f"{self.weight_type.__name__}.format_id ({format_id!r})"
            )
        object.__setattr__(self, "metadata", MappingProxyType(runtime_meta))

    def __hash__(self) -> int:
        return hash((self.format, self.weight_type, tuple(sorted(self.metadata.items()))))

    @property
    def required_slots(self) -> tuple[str, ...]:
        """Required raw tensor storage slot names for ``from_storage``."""
        return self.weight_type.tensor_data_names

    @property
    def optional_slots(self) -> tuple[str, ...]:
        """Optional raw tensor storage slot names accepted by ``from_storage``."""
        return self.weight_type.optional_tensor_data_names

    @property
    def cpu_validated_slots(self) -> tuple[str, ...]:
        """Host-resident storage slots validated via ``validate_cpu_slots``."""
        return self.weight_type.cpu_validated_slots

    @property
    def variable_storage_slots(self) -> tuple[tuple[str, str], ...]:
        """``(payload_slot, offset_slot)`` pairs for variable-byte 3-D arena storage."""
        return self.weight_type.variable_storage_slots

    def to_json_dict(self) -> dict[str, object]:
        """Return a deterministic JSON-serializable leaf dict for this weight."""
        return encode_weight_metadata(self)


def encode_weight_metadata(
    weight: QuantizedWeight | type[QuantizedWeight] | WeightMetadataSpec,
    metadata: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Encode a single quantized weight's format and attributes into a JSON-safe dict.

    Accepts a concrete or ``meta`` :class:`QuantizedWeight` instance (validating
    untransposed storage via :meth:`QuantizedWeight.as_storage`), a
    :class:`WeightMetadataSpec`, or a ``(weight_type, metadata)`` pair.
    """
    if isinstance(weight, WeightMetadataSpec):
        if metadata is not None:
            raise ValueError(
                "encode_weight_metadata does not accept metadata alongside a WeightMetadataSpec"
            )
        _, _, json_meta = _validate_and_normalize(
            weight.weight_type, weight.metadata, from_json=False
        )
        return json_meta
    if isinstance(weight, QuantizedWeight):
        if metadata is not None:
            raise ValueError(
                "encode_weight_metadata does not accept metadata alongside a QuantizedWeight"
            )
        _, raw_meta = weight.as_storage()
        _, _, json_meta = _validate_and_normalize(type(weight), raw_meta, from_json=False)
        return json_meta
    if isinstance(weight, type) and issubclass(weight, QuantizedWeight):
        if metadata is None:
            raise ValueError(
                "encode_weight_metadata requires metadata when given a QuantizedWeight class"
            )
        _, _, json_meta = _validate_and_normalize(weight, metadata, from_json=False)
        return json_meta
    raise TypeError(
        "encode_weight_metadata expects a QuantizedWeight, QuantizedWeight subclass, or "
        f"WeightMetadataSpec, got {type(weight).__name__}"
    )


def decode_weight_metadata(payload: Mapping[str, object]) -> WeightMetadataSpec:
    """Strictly validate and decode a single JSON-safe quantized weight metadata leaf."""
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"decode_weight_metadata payload must be a mapping, got {type(payload).__name__}"
        )
    if "format" not in payload:
        raise ValueError("quantized weight metadata is missing required field 'format'")
    raw_format = payload["format"]
    if not isinstance(raw_format, str):
        raise ValueError(
            "quantized weight metadata field 'format' must be a str, "
            f"got {type(raw_format).__name__}"
        )
    weight_type = resolve_weight_format(raw_format)
    field_map = {key: value for key, value in payload.items() if key != "format"}
    format_id, runtime_meta, _ = _validate_and_normalize(weight_type, field_map, from_json=True)
    return WeightMetadataSpec(
        format=format_id,
        weight_type=weight_type,
        metadata=MappingProxyType(runtime_meta),
    )


__all__ = [
    "SUPPORTED_WEIGHT_FORMATS",
    "WeightFormatId",
    "WeightMetadataSpec",
    "decode_weight_metadata",
    "encode_weight_metadata",
    "resolve_weight_format",
]
