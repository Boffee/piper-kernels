"""Packed GGUF 2-D weight storage subclass with ConvRot INT8 transcoding."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, cast

import torch

from piper_kernels._triton import runtime
from piper_kernels.gguf._types import (
    GGUFQuantizationType,
    logical_shape,
    normalize_quant_type,
)
from piper_kernels.weights._dispatch import (
    QuantizedWeight,
    RowSlicePlan,
    SlotSpan,
    WeightCapabilities,
    require_untransposed,
    unsupported_operation_dispatch,
    validate_empty_active_args,
    validate_row_slice_bounds,
    validate_transcode_target_type,
)
from piper_kernels.weights._views import register_view_ops
from piper_kernels.weights.convrot._rotation import SUPPORTED_GROUP_SIZES

_SUPPORTED_LOGICAL_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_CANONICAL_CONVROT_GROUP_SIZES = tuple(reversed(SUPPORTED_GROUP_SIZES))


def _canonical_convrot_group_size(in_features: int) -> int:
    for group_size in _CANONICAL_CONVROT_GROUP_SIZES:
        if in_features % group_size == 0:
            return group_size
    supported = ", ".join(map(str, _CANONICAL_CONVROT_GROUP_SIZES))
    raise ValueError(
        f"GGUF in_features {in_features} is not divisible by any ConvRot group size ({supported})"
    )


def validate_storage(
    packed: torch.Tensor,
    quant_type: int,
    dtype: torch.dtype,
    *,
    require_contiguous: bool = True,
) -> tuple[GGUFQuantizationType, int, int]:
    """Validate packed GGUF matrix storage and return ``(quant_type, rows, in_features)``."""
    normalized = normalize_quant_type(quant_type)
    if dtype not in _SUPPORTED_LOGICAL_DTYPES:
        raise ValueError(f"GGUF logical dtype must be float16, bfloat16, or float32, got {dtype}")
    if not isinstance(packed, torch.Tensor) or isinstance(packed, QuantizedWeight):
        raise TypeError(
            f"GGUF packed storage must be a plain torch.Tensor, got {type(packed).__name__}"
        )
    if packed.layout is not torch.strided:
        raise ValueError("GGUF packed storage must use strided layout")
    if packed.dtype is not torch.uint8 or packed.ndim != 2:
        raise ValueError(
            f"GGUF packed storage must be a 2-D uint8 tensor [rows, row_bytes], "
            f"got {packed.dtype} {tuple(packed.shape)}"
        )
    if require_contiguous and not packed.is_contiguous():
        raise ValueError(
            "GGUF packed storage must be contiguous; use from_quantized to canonicalize storage"
        )
    rows, in_features = logical_shape(tuple(packed.shape), normalized)
    return normalized, rows, in_features


class GgufTensor(QuantizedWeight):  # pyright: ignore[reportIncompatibleMethodOverride]
    """Packed 2-D GGUF weight storage with format-agnostic transcoding into ConvRot INT8.

    Stores a single contiguous 2-D ``uint8`` tensor ``packed`` alongside a normalized
    :class:`~piper_kernels.gguf.GGUFQuantizationType` and logical floating-point dtype.
    Direct execution is currently unsupported (``capabilities.direct_execution == False``);
    transcode into :class:`~piper_kernels.weights.convrot.int8.ConvRotInt8Tensor` via
    :meth:`empty_active` and :meth:`transcode_into`.
    """

    _format_name: ClassVar[str] = "GGUF"
    _contiguous_memory_format_only: ClassVar[bool] = True
    _validates_storage_in_new: ClassVar[bool] = True

    tensor_data_names: ClassVar[list[str]] = ["packed"]
    tensor_attribute_names: ClassVar[list[str]] = ["quant_type", "dtype"]
    optional_tensor_data_names: ClassVar[list[str]] = []
    optional_tensor_attribute_names: ClassVar[list[str]] = []

    packed: torch.Tensor
    quant_type: GGUFQuantizationType

    def __new__(
        cls,
        packed: torch.Tensor,
        quant_type: int,
        dtype: torch.dtype = torch.bfloat16,
        *,
        _validate: bool = True,
    ) -> GgufTensor:
        if _validate:
            normalized, rows, in_features = validate_storage(
                packed, quant_type, dtype, require_contiguous=True
            )
        else:
            normalized = normalize_quant_type(quant_type)
            rows, in_features = logical_shape(tuple(packed.shape), normalized)
        tensor = torch.Tensor._make_wrapper_subclass(
            cls,
            (rows, in_features),
            device=packed.device,
            dtype=dtype,
            requires_grad=False,
        )
        tensor.packed = packed
        tensor.quant_type = normalized
        return cast(GgufTensor, tensor)

    @classmethod
    def from_quantized(
        cls,
        packed: torch.Tensor,
        *,
        quant_type: int,
        logical_dtype: torch.dtype = torch.bfloat16,
    ) -> GgufTensor:
        """Wrap packed 2-D GGUF storage zero-copy when contiguous."""
        normalized, _, _ = validate_storage(
            packed, quant_type, logical_dtype, require_contiguous=False
        )
        return cls(packed.contiguous(), normalized, logical_dtype, _validate=False)

    def _validate_storage_for_export(self) -> None:
        require_untransposed(self, "storage export")
        validate_storage(self.packed, self.quant_type, self.dtype, require_contiguous=True)

    @property
    def default_active_type(self) -> type[torch.Tensor] | None:
        """Default active execution representation for packed GGUF weights."""
        from piper_kernels.weights.convrot.int8.tensor import ConvRotInt8Tensor  # noqa: PLC0415

        return ConvRotInt8Tensor

    @property
    def capabilities(self) -> WeightCapabilities:
        """Return meta-safe layout capabilities for this storage-only GGUF weight."""
        return WeightCapabilities(direct_execution=False)

    def row_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> RowSlicePlan:
        """Return the contiguous ``packed`` span for logical output rows ``[start, end)``."""
        _, _, _, metadata = validate_row_slice_bounds(self, start, end, cpu_slots=cpu_slots)
        row_bytes = int(self.packed.shape[1])
        length = end - start
        return RowSlicePlan(
            slots={"packed": SlotSpan(start * row_bytes, (length, row_bytes))},
            metadata=metadata,
        )

    def empty_active(
        self,
        target_type: type[torch.Tensor],
        *,
        device: torch.device | str,
    ) -> torch.Tensor:
        """Allocate an uninitialized ``ConvRotInt8Tensor`` with canonical ``group_size``."""
        target_device = validate_empty_active_args(self, target_type, device)
        from piper_kernels.weights.convrot.int8.tensor import ConvRotInt8Tensor  # noqa: PLC0415

        if target_type is not ConvRotInt8Tensor:
            raise NotImplementedError(
                f"{type(self).__name__} does not support transcoding to {target_type.__name__}"
            )
        rows, in_features = int(self.shape[0]), int(self.shape[1])
        group_size = _canonical_convrot_group_size(in_features)
        qdata = torch.empty((rows, in_features), dtype=torch.int8, device=target_device)
        scale = torch.empty((rows, 1), dtype=torch.float32, device=target_device)
        return ConvRotInt8Tensor(qdata, scale, group_size, self.dtype)

    def transcode_into(self, target: torch.Tensor) -> None:
        """Decode, rotate, and quantize this GGUF weight into a ``ConvRotInt8Tensor`` in place."""
        from piper_kernels.weights.convrot.int8.tensor import ConvRotInt8Tensor  # noqa: PLC0415

        validate_transcode_target_type(self, target, supported_types=(ConvRotInt8Tensor,))
        assert isinstance(target, ConvRotInt8Tensor)
        require_untransposed(target, "transcode_into")
        target._validate_storage_for_export()
        if target.ndim != 2 or tuple(target.shape) != tuple(self.shape):
            raise ValueError(
                f"GgufTensor transcode_into target shape mismatch: "
                f"expected {tuple(self.shape)}, got {tuple(target.shape)}"
            )
        if target.dtype is not self.dtype:
            raise ValueError(
                f"GgufTensor transcode_into target dtype mismatch: "
                f"expected {self.dtype}, got {target.dtype}"
            )
        if target.device != self.device:
            raise ValueError(
                f"GgufTensor transcode_into requires source and target on the same device, "
                f"got {self.device} and {target.device}"
            )
        if target.act_per_tensor_scale is not None:
            raise ValueError(
                "GgufTensor transcode_into does not support targets with act_per_tensor_scale"
            )
        if not runtime.supports_device(self.device):
            raise ValueError(
                "GgufTensor transcode_into requires a supported Triton accelerator; "
                f"conversion is unavailable on {self.device}"
            )
        from piper_kernels.weights.convrot.int8.triton import convert_gguf_out  # noqa: PLC0415

        convert_gguf_out(
            self.packed,
            int(self.quant_type),
            target.group_size,
            target.qdata,
            target.scale,
        )


register_view_ops(GgufTensor)
GgufTensor.implements(
    [
        torch.ops.aten.linear.default,
        torch.ops.aten.mm.default,
        torch.ops.aten.matmul.default,
        torch.ops.aten.addmm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten._grouped_mm.default,
        torch.ops.aten.add_.Tensor,
        torch.ops.aten.addmm_.default,
        torch.ops.aten.embedding.default,
        torch.ops.aten.new_zeros.default,
        torch.ops.aten.split.Tensor,
    ]
)(unsupported_operation_dispatch)
GgufTensor.implements_torch_function(
    [
        torch.nn.functional.linear,
        torch.matmul,
        torch.Tensor.matmul,
        torch.Tensor.__matmul__,
    ]
)(unsupported_operation_dispatch)


__all__ = ["GgufTensor", "validate_storage"]
