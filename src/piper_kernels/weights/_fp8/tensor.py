"""FP8 ``QuantizedWeight`` subclass for zero-I/O planning and dense transcoding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import ClassVar, Self, cast

import torch

from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._storage import (
    FULL_CHUNK,
    RowChunk,
    StoragePlan,
    WeightCapabilities,
    canonicalize_slot_storage,
    require_untransposed,
    select_slot_rows,
)
from piper_kernels.weights._views import register_view_ops

from ._plans import (
    align_fp8_storage_layout,
    merge_fp8_dim0_tensors,
    plan_fp8_align_storage_layout,
    plan_fp8_col_slice,
    plan_fp8_merge_dim0,
    plan_fp8_row_slice,
    plan_fp8_slot_slices,
    shard_fp8_weight,
)
from .dispatch import dequantize_fp8_into
from .validation import (
    Fp8Layout,
    cdiv,
    resolve_fp8_layout,
    scale_uses_slot_contiguity,
    validate_fp8_dequantized,
    validate_fp8_storage,
)


def _slice_fp8_scale(
    scale: torch.Tensor,
    layout: Fp8Layout,
    chunk: RowChunk,
    *,
    is_stacked: bool,
    block_shape: tuple[int, int] | None,
    out_rows: int,
) -> tuple[torch.Tensor, tuple[int, int] | None]:
    if layout.is_global_scalar:
        return scale.reshape(1, 1, 1), None
    if scale.ndim == 3:
        s_all = scale
    elif is_stacked and scale.ndim == 2:
        s_all = scale.unsqueeze(2)
    else:
        s_all = scale.reshape(layout.scale_slots, layout.scale_m, layout.scale_k)
    s_s = s_all[chunk.slot_slice] if (is_stacked and chunk.slot_slice is not None) else s_all
    if layout.scale_m == 1:
        if layout.scale_k == 1:
            return s_s, None
        chunk_bs = (
            (max(layout.block_m, out_rows), layout.block_k) if block_shape is not None else None
        )
        return s_s, chunk_bs
    bm = layout.block_m
    if chunk.row_indices is not None:
        idx = (
            chunk.row_indices
            if chunk.row_indices.device == s_s.device
            else chunk.row_indices.to(device=s_s.device)
        )
        tile_idx = idx if bm == 1 else (idx // bm)
    elif chunk.row_slice is None:
        return s_s, block_shape
    else:
        r0, r1, step = chunk.row_slice.indices(layout.rows)
        if step != 1:
            raise ValueError(f"FP8 chunk slicing requires step == 1, got {step}")
        r1 = max(r0, r1)
        if r0 % bm == 0:
            chunk_bs = None if (layout.scale_k == 1 and bm == 1) else (bm, layout.block_k)
            return s_s[:, r0 // bm : cdiv(r1, bm), :], chunk_bs
        tile_idx = torch.arange(r0, r1, dtype=torch.int64, device=s_s.device) // bm
    return s_s.index_select(1, tile_idx), (None if layout.scale_k == 1 else (1, layout.block_k))


class Fp8Tensor(QuantizedWeight):
    """FP8 (E4M3FN / E5M2 + scalar/per-row/blockwise float scale) weight for dense transcoding.

    Stores 2-D ``[out, in]`` or 3-D ``[num_slots, out, in]`` ``float8_e4m3fn`` /
    ``float8_e5m2`` payloads paired with a ``float16`` / ``bfloat16`` / ``float32`` scale in
    any supported layout:

    - Global scalar: ``()``, ``(1,)``, ``(1, 1)``, or ``(1, 1, 1)`` (3-D)
    - Per-slot scalar (3-D): ``(num_slots,)``, ``(num_slots, 1)``, or ``(num_slots, 1, 1)``
    - Per-row: ``(..., out)`` or ``(..., out, 1)``
    - 1-D column-block / 2-D tiled blockwise: ``(..., ceil(out / block_m), ceil(in / block_k))``
      with optional explicit ``block_shape=(block_m, block_k)`` metadata (or inferred exact
      power-of-two block dimensions when ``block_shape=None``)

    ``transcode(out=...)`` streams directly into contiguous dense floating-point buffers with
    zero GPU scratch and zero host synchronizations (CUDA/HIP Graph safe). On eager
    materialized calls, ``dequantize()`` additionally validates finiteness (1 host sync on
    valid inputs; skipped under ``torch.compile``). Read-only external format; not registered
    in Piper v3 checkpoint ``SUPPORTED_WEIGHT_FORMATS``.
    """

    _format_name: ClassVar[str] = "FP8"

    tensor_data_names: ClassVar[tuple[str, ...]] = ("qdata", "scale")
    tensor_attribute_names: ClassVar[tuple[str, ...]] = ("dtype",)
    optional_tensor_attribute_names: ClassVar[tuple[str, ...]] = ("block_shape", "transposed")
    _transcode_targets: ClassVar[tuple[type[torch.Tensor], ...]] = (torch.Tensor,)

    qdata: torch.Tensor
    scale: torch.Tensor
    block_shape: tuple[int, int] | None = None
    transposed: bool = False

    def __new__(
        cls,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        block_shape: tuple[int, int] | None = None,
        transposed: bool = False,
    ) -> Fp8Tensor:
        validate_fp8_storage(qdata, scale, dtype, block_shape=block_shape)
        return cls._make_wrapper(
            qdata.shape, device=qdata.device, dtype=dtype, transposed=transposed
        )

    def __init__(
        self,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        block_shape: tuple[int, int] | None = None,
        transposed: bool = False,
    ) -> None:
        super().__init__()
        if self.dtype is not dtype:
            raise RuntimeError(f"FP8 wrapper dtype mismatch: {self.dtype} != {dtype}")
        self.qdata = qdata
        self.scale = scale
        self.block_shape = block_shape
        self.transposed = transposed

    @classmethod
    def from_quantized(
        cls,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        *,
        block_shape: tuple[int, int] | None = None,
        logical_dtype: torch.dtype = torch.bfloat16,
    ) -> Fp8Tensor:
        """Build an FP8 weight from storage, reusing slot-contiguous 3-D and contiguous 2-D."""
        validate_fp8_storage(
            qdata,
            scale,
            logical_dtype,
            block_shape=block_shape,
            require_contiguous=False,
        )
        return cls(
            canonicalize_slot_storage(qdata, stacked=qdata.ndim == 3),
            canonicalize_slot_storage(scale, stacked=scale_uses_slot_contiguity(qdata, scale)),
            logical_dtype,
            block_shape=block_shape,
        )

    @property
    def capabilities(self) -> WeightCapabilities:
        """Return meta-safe layout capabilities for this FP8 weight."""
        return WeightCapabilities(
            direct_execution=False, column_sharding=(not self.transposed and self.ndim == 2)
        )

    def _merge_compatible_metadata(self) -> dict[str, object]:
        return {"dtype": self.dtype}

    def _stable_hash_for_caching(self) -> str:
        if self.block_shape is not None:
            return self._stable_cache_key()
        layout = resolve_fp8_layout(
            tuple(self.qdata.shape), tuple(self.scale.shape), block_shape=None
        )
        bm = int(layout.block_m) if layout.scale_m > 1 else None
        bk = int(layout.block_k) if layout.scale_k > 1 else None
        return self._stable_cache_key((bm, bk))

    def _unsqueeze_slot(self) -> Self:
        return self._apply_fn_to_data(lambda value: value.unsqueeze(0))

    def _require_slot_indexing(self, operation: str) -> None:
        del operation

    def _is_global_scalar_scale(self) -> bool:
        return self.block_shape is None and all(dim == 1 for dim in reversed(self.scale.shape))

    def _select_slot(self, index: int | torch.SymInt) -> Self:
        qdata = torch.ops.aten.select.int(self.qdata, 0, index)
        scale = (
            torch.ops.aten.alias.default(self.scale)
            if self.scale.ndim == 0
            else torch.ops.aten.select.int(
                self.scale, 0, 0 if self._is_global_scalar_scale() else index
            )
        )
        return type(self)(qdata, scale, self.dtype, block_shape=self.block_shape)

    def _slice_slots(
        self, start: int | torch.SymInt | None, end: int | torch.SymInt | None
    ) -> Self:
        qdata = torch.ops.aten.slice.Tensor(self.qdata, 0, start, end, 1)
        scale = (
            torch.ops.aten.alias.default(self.scale)
            if self._is_global_scalar_scale()
            else torch.ops.aten.slice.Tensor(self.scale, 0, start, end, 1)
        )
        return type(self)(qdata, scale, self.dtype, block_shape=self.block_shape)

    def _transcode_into(self, target: torch.Tensor) -> None:
        dequantize_fp8_into(self.qdata, self.scale, target, block_shape=self.block_shape)

    def _dequantize_chunk_fp32(
        self, chunk: RowChunk = FULL_CHUNK, *, device: torch.device
    ) -> torch.Tensor:
        is_stacked = self.qdata.ndim == 3
        layout = resolve_fp8_layout(
            tuple(self.qdata.shape), tuple(self.scale.shape), block_shape=self.block_shape
        )
        q3 = select_slot_rows(self.qdata, chunk, is_stacked=is_stacked, device=device)
        out = q3.new_empty(q3.shape, dtype=torch.float32, device=device)
        if q3.numel() == 0:
            return out
        s_chunk, chunk_block_shape = _slice_fp8_scale(
            self.scale,
            layout,
            chunk,
            is_stacked=is_stacked,
            block_shape=self.block_shape,
            out_rows=q3.shape[1],
        )
        if s_chunk.device != device:
            s_chunk = s_chunk.to(device=device)
        dequantize_fp8_into(q3, s_chunk, out, block_shape=chunk_block_shape)
        return out

    def _validate_dequantized(self, out: torch.Tensor) -> None:
        validate_fp8_dequantized(self.scale, out)

    def _validate_storage_for_export(self) -> None:
        require_untransposed(self, "storage export")
        validate_fp8_storage(self.qdata, self.scale, self.dtype, block_shape=self.block_shape)

    def row_slice_plan(
        self, start: int, end: int, *, cpu_slots: Mapping[str, torch.Tensor] | None = None
    ) -> StoragePlan:
        """Return zero-I/O ``qdata`` and ``scale`` spans for logical rows ``[start, end)``."""
        return plan_fp8_row_slice(self, start, end, cpu_slots=cpu_slots)

    def col_slice_plan(
        self, start: int, end: int, *, cpu_slots: Mapping[str, torch.Tensor] | None = None
    ) -> StoragePlan:
        """Return zero-I/O ``qdata`` and ``scale`` spans for logical columns ``[start, end)``."""
        return plan_fp8_col_slice(self, start, end, cpu_slots=cpu_slots)

    def _slot_slice_plans(
        self,
        indices: Sequence[int],
        *,
        exported: Mapping[str, torch.Tensor],
        cpu_slots: Mapping[str, torch.Tensor] | None,
        metadata: Mapping[str, object],
    ) -> tuple[StoragePlan, ...]:
        return plan_fp8_slot_slices(
            self,
            indices,
            exported=exported,
            cpu_slots=cpu_slots,
            metadata=metadata,
        )

    def _align_storage_layout(self, target: QuantizedWeight) -> Self:
        aligned = align_fp8_storage_layout(self, cast("Fp8Tensor", target))
        if aligned is None:
            return self
        scale, block_shape = aligned
        return type(self)(self.qdata, scale, self.dtype, block_shape=block_shape)

    def _align_storage_layout_plan(self, target: QuantizedWeight) -> StoragePlan | None:
        return plan_fp8_align_storage_layout(self, cast("Fp8Tensor", target))

    def _shard(self, dim: int, start: int, length: int) -> Self:
        qdata, scale, block_shape = shard_fp8_weight(self, dim, start, length)
        return type(self)(qdata, scale, self.dtype, block_shape=block_shape)

    @classmethod
    def _merge_dim0(cls, weights: Sequence[QuantizedWeight], *, stack: bool) -> Self:
        typed = cast("Sequence[Fp8Tensor]", weights)
        qdata, scale, block_shape = merge_fp8_dim0_tensors(typed, stack=stack)
        return cls(qdata, scale, typed[0].dtype, block_shape=block_shape)

    @classmethod
    def _merge_dim0_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
        stack: bool,
    ) -> StoragePlan:
        typed = cast("Sequence[Fp8Tensor]", weights)
        return plan_fp8_merge_dim0(typed, cpu_slots=cpu_slots, stack=stack)


register_view_ops(Fp8Tensor)

__all__ = ["Fp8Tensor"]
