"""OCP MXFP4 and MXFP8 ``QuantizedWeight`` subclasses for zero-I/O planning and transcoding."""

from __future__ import annotations

from typing import ClassVar

import torch

from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._storage import (
    FULL_CHUNK,
    RowChunk,
    SlotGrid,
    WeightCapabilities,
    canonicalize_slot_storage,
    require_untransposed,
    select_slot_rows,
)
from piper_kernels.weights._views import register_view_ops

from .dispatch import dequantize_mxfp_into
from .validation import (
    MXFP_BLOCK_SIZE,
    validate_mxfp_dequantized,
    validate_mxfp_storage,
)


def _make_mxfp_wrapper[T: (Mxfp4Tensor, Mxfp8Tensor)](
    cls: type[T],
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    transposed: bool,
) -> T:
    validate_mxfp_storage(qdata, scale, dtype, is_mxfp4=cls._is_mxfp4)
    logical_shape = (*qdata.shape[:-1], qdata.shape[-1] * 2) if cls._is_mxfp4 else qdata.shape
    return cls._make_wrapper(logical_shape, device=qdata.device, dtype=dtype, transposed=transposed)


def _from_mxfp_quantized[T: (Mxfp4Tensor, Mxfp8Tensor)](
    cls: type[T],
    qdata: torch.Tensor,
    scale: torch.Tensor,
    logical_dtype: torch.dtype,
) -> T:
    validate_mxfp_storage(
        qdata, scale, logical_dtype, is_mxfp4=cls._is_mxfp4, require_contiguous=False
    )
    stacked = qdata.ndim == 3
    return cls(
        canonicalize_slot_storage(qdata, stacked=stacked),
        canonicalize_slot_storage(scale, stacked=stacked),
        logical_dtype,
    )


def _dequantize_mxfp_chunk_fp32(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    chunk: RowChunk,
    *,
    is_mxfp4: bool,
    device: torch.device,
) -> torch.Tensor:
    is_stacked = qdata.ndim == 3
    q3 = select_slot_rows(qdata, chunk, is_stacked=is_stacked, device=device)
    s3 = select_slot_rows(scale, chunk, is_stacked=is_stacked, device=device)
    cols = q3.shape[2] * 2 if is_mxfp4 else q3.shape[2]
    out = q3.new_empty((q3.shape[0], q3.shape[1], cols), dtype=torch.float32, device=device)
    if out.numel() > 0:
        dequantize_mxfp_into(q3, s3, out, is_mxfp4=is_mxfp4)
    return out


class Mxfp4Tensor(QuantizedWeight):
    """OCP MXFP4 (packed E2M1 + block-32 UE8M0) weight for planning and dense transcoding.

    Stores 2-D ``[out, in // 2]`` or 3-D ``[num_slots, out, in // 2]`` ``uint8`` packed
    E2M1 nibbles (low nibble = even column, high nibble = odd column) paired with
    ``[out, in // 32]`` or ``[num_slots, out, in // 32]`` ``uint8`` / ``float8_e8m0fnu``
    UE8M0 scales. Logical shape is ``[out, in]`` or ``[num_slots, out, in]``.

    ``transcode(out=...)`` streams directly into contiguous dense floating-point buffers
    with zero GPU scratch and zero host synchronizations (CUDA/HIP Graph safe). On eager
    materialized calls, ``dequantize()`` additionally validates that no UE8M0 NaN
    (``0xFF``) scales or non-finite outputs occurred (skipped under ``torch.compile``).
    Read-only external format; not registered in Piper v3 checkpoint ``SUPPORTED_WEIGHT_FORMATS``.
    """

    _format_name: ClassVar[str] = "MXFP4"
    _is_mxfp4: ClassVar[bool] = True

    tensor_data_names: ClassVar[tuple[str, ...]] = ("qdata", "scale")
    tensor_attribute_names: ClassVar[tuple[str, ...]] = ("dtype",)
    optional_tensor_attribute_names: ClassVar[tuple[str, ...]] = ("transposed",)
    _transcode_targets: ClassVar[tuple[type[torch.Tensor], ...]] = (torch.Tensor,)

    qdata: torch.Tensor
    scale: torch.Tensor
    transposed: bool = False

    def __new__(
        cls,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        transposed: bool = False,
    ) -> Mxfp4Tensor:
        return _make_mxfp_wrapper(cls, qdata, scale, dtype, transposed)

    def __init__(
        self,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        transposed: bool = False,
    ) -> None:
        super().__init__()
        if self.dtype is not dtype:
            raise RuntimeError(f"MXFP4 wrapper dtype mismatch: {self.dtype} != {dtype}")
        self.qdata = qdata
        self.scale = scale
        self.transposed = transposed

    @classmethod
    def from_quantized(
        cls,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        *,
        logical_dtype: torch.dtype = torch.bfloat16,
    ) -> Mxfp4Tensor:
        """Build an MXFP4 weight from storage, reusing slot-contiguous 3-D and contiguous 2-D."""
        return _from_mxfp_quantized(cls, qdata, scale, logical_dtype)

    @property
    def capabilities(self) -> WeightCapabilities:
        """Return meta-safe layout capabilities for this MXFP4 weight."""
        return WeightCapabilities(
            direct_execution=False, column_sharding=(not self.transposed and self.ndim == 2)
        )

    def _slot_grid(self) -> SlotGrid:
        return SlotGrid(
            {"qdata": (1, 2), "scale": (1, MXFP_BLOCK_SIZE)},
            col_align=MXFP_BLOCK_SIZE,
            col_align_label="MXFP block size",
        )

    def _transcode_into(self, target: torch.Tensor) -> None:
        dequantize_mxfp_into(self.qdata, self.scale, target, is_mxfp4=True)

    def _dequantize_chunk_fp32(
        self, chunk: RowChunk = FULL_CHUNK, *, device: torch.device
    ) -> torch.Tensor:
        return _dequantize_mxfp_chunk_fp32(
            self.qdata, self.scale, chunk, is_mxfp4=True, device=device
        )

    def _validate_dequantized(self, out: torch.Tensor) -> None:
        validate_mxfp_dequantized(self.scale, out, format_name=self._format_name)

    def _validate_storage_for_export(self) -> None:
        require_untransposed(self, "storage export")
        validate_mxfp_storage(self.qdata, self.scale, self.dtype, is_mxfp4=True)


class Mxfp8Tensor(QuantizedWeight):
    """OCP MXFP8 (FP8 + block-32 UE8M0) weight for planning and dense transcoding.

    Stores 2-D ``[out, in]`` or 3-D ``[num_slots, out, in]`` ``float8_e4m3fn`` /
    ``float8_e5m2`` weights paired with ``[out, in // 32]`` or ``[num_slots, out, in // 32]``
    ``uint8`` / ``float8_e8m0fnu`` UE8M0 scales.

    ``transcode(out=...)`` streams directly into contiguous dense floating-point buffers
    with zero GPU scratch and zero host synchronizations (CUDA/HIP Graph safe). On eager
    materialized calls, ``dequantize()`` additionally validates that no UE8M0 NaN
    (``0xFF``) scales or non-finite outputs occurred (skipped under ``torch.compile``).
    Read-only external format; not registered in Piper v3 checkpoint ``SUPPORTED_WEIGHT_FORMATS``.
    """

    _format_name: ClassVar[str] = "MXFP8"
    _is_mxfp4: ClassVar[bool] = False

    tensor_data_names: ClassVar[tuple[str, ...]] = ("qdata", "scale")
    tensor_attribute_names: ClassVar[tuple[str, ...]] = ("dtype",)
    optional_tensor_attribute_names: ClassVar[tuple[str, ...]] = ("transposed",)
    _transcode_targets: ClassVar[tuple[type[torch.Tensor], ...]] = (torch.Tensor,)

    qdata: torch.Tensor
    scale: torch.Tensor
    transposed: bool = False

    def __new__(
        cls,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        transposed: bool = False,
    ) -> Mxfp8Tensor:
        return _make_mxfp_wrapper(cls, qdata, scale, dtype, transposed)

    def __init__(
        self,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        transposed: bool = False,
    ) -> None:
        super().__init__()
        if self.dtype is not dtype:
            raise RuntimeError(f"MXFP8 wrapper dtype mismatch: {self.dtype} != {dtype}")
        self.qdata = qdata
        self.scale = scale
        self.transposed = transposed

    @classmethod
    def from_quantized(
        cls,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        *,
        logical_dtype: torch.dtype = torch.bfloat16,
    ) -> Mxfp8Tensor:
        """Build an MXFP8 weight from storage, reusing slot-contiguous 3-D and contiguous 2-D."""
        return _from_mxfp_quantized(cls, qdata, scale, logical_dtype)

    @property
    def capabilities(self) -> WeightCapabilities:
        """Return meta-safe layout capabilities for this MXFP8 weight."""
        return WeightCapabilities(
            direct_execution=False, column_sharding=(not self.transposed and self.ndim == 2)
        )

    def _slot_grid(self) -> SlotGrid:
        return SlotGrid(
            {"qdata": (1, 1), "scale": (1, MXFP_BLOCK_SIZE)},
            col_align=MXFP_BLOCK_SIZE,
            col_align_label="MXFP block size",
        )

    def _transcode_into(self, target: torch.Tensor) -> None:
        dequantize_mxfp_into(self.qdata, self.scale, target, is_mxfp4=False)

    def _dequantize_chunk_fp32(
        self, chunk: RowChunk = FULL_CHUNK, *, device: torch.device
    ) -> torch.Tensor:
        return _dequantize_mxfp_chunk_fp32(
            self.qdata, self.scale, chunk, is_mxfp4=False, device=device
        )

    def _validate_dequantized(self, out: torch.Tensor) -> None:
        validate_mxfp_dequantized(self.scale, out, format_name=self._format_name)

    def _validate_storage_for_export(self) -> None:
        require_untransposed(self, "storage export")
        validate_mxfp_storage(self.qdata, self.scale, self.dtype, is_mxfp4=False)


register_view_ops(Mxfp4Tensor)
register_view_ops(Mxfp8Tensor)

__all__ = [
    "Mxfp4Tensor",
    "Mxfp8Tensor",
]
