"""Trellis-coded ConvRot linear weight subclass."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Self, cast

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._triton import runtime
from piper_kernels.weights._convrot._rotation import validate_group_size
from piper_kernels.weights._convrot.int8._quantization import (
    dequantize_weight,
    validate_activation_scale,
)
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._dispatch import (
    ColSlicePlan,
    ColSliceSlot,
    GatherSlotSpan,
    QuantizedWeight,
    RowSlicePlan,
    SlotSpan,
    StridedSlotSpan,
    WeightCapabilities,
    require_untransposed,
    strided_2d_slot_span,
    unsupported_operation_dispatch,
    validate_col_slice_bounds,
    validate_cpu_slot_mapping,
    validate_empty_active_args,
    validate_row_slice_bounds,
    validate_transcode_target_type,
)
from piper_kernels.weights._matmul import register_matrix_ops
from piper_kernels.weights._views import register_view_ops
from piper_kernels.weights.trellis._layout import (
    block_width_step,
    stored_bytes_bounds,
    validate_block_size,
)
from piper_kernels.weights.trellis._reference import (
    decode_variable_rows_reference,
)
from piper_kernels.weights.trellis._storage import TrellisHessian, TrellisStorage
from piper_kernels.weights.trellis._triton import (
    decode_variable_rows_int8_out,
)

_SUPPORTED_LOGICAL_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _resolve_block_size(
    block_size: int | None,
    blocks_per_row: int,
    inferred_width: int | None,
    *,
    prefix: str,
) -> int:
    if block_size is not None:
        return block_size
    if inferred_width is None or blocks_per_row == 0 or inferred_width % blocks_per_row:
        raise ValueError(f"{prefix} output storage is incompatible")
    return inferred_width // blocks_per_row


def _validate_bitstream_alignment(bitstreams: torch.Tensor, *, prefix: str) -> None:
    if bitstreams.shape[0] % 4 != 0:
        raise ValueError(
            f"{prefix} bitstreams byte length must be a multiple of 4, got {bitstreams.shape[0]}"
        )
    if bitstreams.storage_offset() % 4 != 0:
        raise ValueError(
            f"{prefix} bitstreams storage offset must be 4-byte aligned, "
            f"got {bitstreams.storage_offset()}"
        )
    if (
        bitstreams.device.type != "meta"
        and not torch.compiler.is_compiling()
        and not isinstance(bitstreams, FakeTensor)
        and detect_fake_mode() is None
        and bitstreams.numel() > 0
        and bitstreams.data_ptr() % 4 != 0
    ):
        raise ValueError(
            f"{prefix} bitstreams data pointer must be 4-byte aligned, got {bitstreams.data_ptr()}"
        )


def validate_trellis_tensors(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    block_size: int | None,
    *,
    inferred_width: int | None = None,
    require_contiguous: bool = True,
    allow_1d_scale: bool = False,
    prefix: str = "ConvRot Trellis",
) -> tuple[int, int, int, torch.Tensor]:
    """Validate trellis tensor shapes, dtypes, alignment, layout, and devices."""
    tensors = (bitstreams, block_scales, scale, row_offsets)
    if any(tensor.layout is not torch.strided for tensor in tensors):
        raise ValueError(f"{prefix} weight storage must use strided layout")

    device = bitstreams.device
    if any(tensor.device != device for tensor in tensors[1:]):
        raise ValueError(
            f"{prefix} weight tensors must share a device, "
            f"got {tuple(tensor.device for tensor in tensors)}"
        )

    if block_size is not None:
        validate_block_size(block_size)
    if bitstreams.dtype is not torch.uint8 or bitstreams.ndim != 1:
        raise ValueError(
            f"{prefix} bitstreams must be a 1-D uint8 tensor "
            f"[total_bytes], got {bitstreams.dtype} {tuple(bitstreams.shape)}"
        )
    _validate_bitstream_alignment(bitstreams, prefix=prefix)
    if block_scales.dtype is not torch.uint8 or block_scales.ndim != 2:
        raise ValueError(
            f"{prefix} block_scales must be a 2-D uint8 tensor "
            f"[out, blocks], got {block_scales.dtype} {tuple(block_scales.shape)}"
        )
    rows, blocks_per_row = block_scales.shape
    resolved_block_size = validate_block_size(
        _resolve_block_size(block_size, blocks_per_row, inferred_width, prefix=prefix)
    )
    if row_offsets.dtype is not torch.int32 or tuple(row_offsets.shape) != (rows + 1,):
        raise ValueError(
            f"{prefix} row_offsets must be int32 with shape {(rows + 1,)}, "
            f"got {row_offsets.dtype} {tuple(row_offsets.shape)}"
        )

    expected_shapes = ((rows,), (rows, 1)) if allow_1d_scale else ((rows, 1),)
    if tuple(scale.shape) not in expected_shapes:
        shape_desc = f"({rows},) or ({rows}, 1)" if allow_1d_scale else f"{(rows, 1)}"
        raise ValueError(f"{prefix} scale must have shape {shape_desc}, got {tuple(scale.shape)}")
    if scale.dtype is not torch.float32:
        raise ValueError(f"{prefix} scale must be float32, got {scale.dtype}")

    if require_contiguous and any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError(
            f"{prefix} storage tensors must be contiguous; "
            "use from_quantized to canonicalize storage"
        )
    return rows, blocks_per_row, resolved_block_size, scale.view(rows, 1)


def validate_row_offsets_values(
    offsets_cpu: torch.Tensor,
    *,
    block_size: int | None = None,
    blocks_per_row: int | None = None,
    bitstream_bytes: int | None = None,
) -> torch.Tensor:
    """Validate materialized int64 CPU row offsets against 2-6 bpw bounds and capacity."""
    if offsets_cpu.ndim != 1 or offsets_cpu.numel() < 1:
        raise ValueError(
            "ConvRot Trellis row_offsets must be a non-empty 1-D int32 tensor, "
            f"got shape {tuple(offsets_cpu.shape)}"
        )
    base_offset = int(offsets_cpu[0].item())
    if base_offset < 0:
        raise ValueError(f"ConvRot Trellis row_offsets must be non-negative, got {base_offset}")
    widths_cpu = offsets_cpu[1:] - offsets_cpu[:-1]
    if widths_cpu.numel() > 0:
        low = int(widths_cpu.min().item())
        high = int(widths_cpu.max().item())
        if block_size is not None:
            size = validate_block_size(block_size)
            min_bytes, max_bytes = stored_bytes_bounds(size)
            step_bytes = block_width_step(size)
            if low < min_bytes or high > max_bytes or bool((widths_cpu % step_bytes != 0).any()):
                raise ValueError(
                    f"trellis variable-row widths for block size {size} must be multiples of "
                    f"{step_bytes} in [{min_bytes}, {max_bytes}] bytes, got [{low}, {high}]"
                )
        elif low < 0:
            raise ValueError(
                f"ConvRot Trellis row_offsets must be non-decreasing, got min diff {low}"
            )
    if blocks_per_row is not None and bitstream_bytes is not None:
        required_bytes = int((offsets_cpu[-1] - offsets_cpu[0]).item()) * blocks_per_row
        if required_bytes > bitstream_bytes:
            raise ValueError(
                "ConvRot Trellis variable-row bitstreams is shorter than row_offsets requires: "
                f"need {required_bytes} bytes, got {bitstream_bytes}"
            )
    return widths_cpu


def row_slice_byte_range(
    offsets_cpu: torch.Tensor,
    *,
    blocks_per_row: int,
    start: int,
    length: int,
) -> tuple[int, int]:
    """Return contiguous bitstream ``(offset, byte_length)`` for ``[start, start + length)``."""
    base_offset = int(offsets_cpu[0].item())
    offset = (int(offsets_cpu[start].item()) - base_offset) * blocks_per_row
    byte_length = int((offsets_cpu[start + length] - offsets_cpu[start]).item()) * blocks_per_row
    return offset, byte_length


def validate_storage(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    block_size: int,
    group_size: int,
    dtype: torch.dtype,
    *,
    act_per_tensor_scale: torch.Tensor | None = None,
    require_contiguous: bool = True,
) -> tuple[int, int]:
    """Validate ConvRot Trellis storage tensors and return ``(rows, in_features)``."""
    validate_group_size(group_size)
    if dtype not in _SUPPORTED_LOGICAL_DTYPES:
        raise ValueError(
            f"ConvRot Trellis logical dtype must be float16, bfloat16, or float32, got {dtype}"
        )
    rows, blocks_per_row, resolved_block_size, _ = validate_trellis_tensors(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        block_size,
        require_contiguous=require_contiguous,
        allow_1d_scale=False,
        prefix="ConvRot Trellis",
    )
    validate_activation_scale(act_per_tensor_scale, bitstreams.device, prefix="ConvRot Trellis")
    in_features = blocks_per_row * resolved_block_size
    if in_features % group_size:
        raise ValueError(
            f"ConvRot Trellis in_features {in_features} is not divisible by group size {group_size}"
        )
    return rows, in_features


class ConvRotTrellisTensor(QuantizedWeight):  # pyright: ignore[reportIncompatibleMethodOverride]
    """Trellis v4 coded ConvRot 2-D weight for direct ``F.linear`` and ``F.embedding`` execution.

    Stores the variable-row packed tensors encoded by
    :class:`~piper_kernels.weights.trellis.TrellisStorage`:
    ``bitstreams`` (4-byte-aligned 1-D uint8 ``[total_bytes]`` with guard-free
    4-byte-aligned blocks), ``block_scales`` (uint8 ``[out, blocks]`` whose
    low 6 bits hold fixed-point block scale ``m_b = code & 63``), ``scale`` (float32
    ``[out, 1]``), and ``row_offsets`` (int32 ``[out + 1]``).

    Caller preconditions match trellis decoding: ``row_offsets`` starts at 0
    with per-row diffs ``row_offsets[r + 1] - row_offsets[r]`` (guard-free code bytes per
    block) being multiples of ``max(4, block_size // 16)`` in
    ``[block_size // 4, 3 * block_size // 4]``
    and ``row_offsets[out] * blocks`` fitting within ``bitstreams``. Every execution path
    and ``dequantize()`` decode the exact same canonical INT8 weights
    ``q = (n * (block_scale & 63) + 128) >> 8`` in ``[-126, 126]``, matching
    ``ConvRotInt8Tensor`` bit-for-bit across CPU, AMD RDNA4, and NVIDIA SM12x. Wrapping
    and inference never issue host readbacks or synchronizations.
    """

    _format_name: ClassVar[str] = "ConvRot Trellis"

    tensor_data_names: ClassVar[list[str]] = [
        "bitstreams",
        "block_scales",
        "scale",
        "row_offsets",
    ]
    tensor_attribute_names: ClassVar[list[str]] = ["block_size", "group_size", "dtype"]
    optional_tensor_data_names: ClassVar[list[str]] = ["act_per_tensor_scale"]
    optional_tensor_attribute_names: ClassVar[list[str]] = ["transposed"]
    cpu_validated_slots: ClassVar[tuple[str, ...]] = ("row_offsets",)

    bitstreams: torch.Tensor
    block_scales: torch.Tensor
    scale: torch.Tensor
    row_offsets: torch.Tensor
    block_size: int
    group_size: int
    act_per_tensor_scale: torch.Tensor | None = None
    transposed: bool = False

    def __new__(
        cls,
        bitstreams: torch.Tensor,
        block_scales: torch.Tensor,
        scale: torch.Tensor,
        row_offsets: torch.Tensor,
        block_size: int,
        group_size: int,
        dtype: torch.dtype = torch.bfloat16,
        act_per_tensor_scale: torch.Tensor | None = None,
        transposed: bool = False,
        *,
        _validate: bool = True,
    ) -> ConvRotTrellisTensor:
        if _validate:
            if type(transposed) is not bool:
                raise TypeError("ConvRot Trellis transposed must be bool")
            rows, in_features = validate_storage(
                bitstreams,
                block_scales,
                scale,
                row_offsets,
                block_size,
                group_size,
                dtype,
                act_per_tensor_scale=act_per_tensor_scale,
                require_contiguous=True,
            )
        else:
            rows = block_scales.shape[0]
            in_features = block_scales.shape[1] * block_size
        tensor = torch.Tensor._make_wrapper_subclass(
            cls,
            (in_features, rows) if transposed else (rows, in_features),
            strides=(1, max(1, in_features)) if transposed else None,
            device=bitstreams.device,
            dtype=dtype,
            requires_grad=False,
        )
        tensor.bitstreams = bitstreams
        tensor.block_scales = block_scales
        tensor.scale = scale
        tensor.row_offsets = row_offsets
        tensor.block_size = block_size
        tensor.group_size = validate_group_size(group_size)
        tensor.act_per_tensor_scale = act_per_tensor_scale
        tensor.transposed = transposed
        return cast(ConvRotTrellisTensor, tensor)

    def _transpose(self) -> Self:
        """Reverse the logical axes while retaining canonical rowwise storage."""
        return type(self)(
            self.bitstreams,
            self.block_scales,
            self.scale,
            self.row_offsets,
            self.block_size,
            self.group_size,
            self.dtype,
            self.act_per_tensor_scale,
            not self.transposed,
        )

    @classmethod
    def from_quantized(
        cls,
        bitstreams: torch.Tensor,
        block_scales: torch.Tensor,
        scale: torch.Tensor,
        row_offsets: torch.Tensor,
        *,
        block_size: int,
        group_size: int,
        logical_dtype: torch.dtype = torch.bfloat16,
        act_per_tensor_scale: torch.Tensor | None = None,
    ) -> ConvRotTrellisTensor:
        """Wrap trellis-coded checkpoint storage without decoding to dense INT8.

        Accepts ``scale`` with shape ``[out]`` or ``[out, 1]`` and 4-byte-aligned 1-D
        ``bitstreams`` paired with ``row_offsets`` (int32 ``[out + 1]``). Contiguous
        storage is reused zero-copy; non-contiguous storage is canonicalized. Optional
        ``act_per_tensor_scale`` is static-INT8 activation calibration metadata
        preserved across storage transport, sharding, and transcoding into
        :class:`~piper_kernels.weights.ConvRotInt8Tensor` (direct
        ``F.linear`` continues to run dynamic W8A8).
        """
        if scale.layout is not torch.strided:
            raise ValueError("ConvRot Trellis weight storage must use strided layout")
        canonical_scale = scale.view(-1, 1) if scale.ndim == 1 else scale
        validate_storage(
            bitstreams,
            block_scales,
            canonical_scale,
            row_offsets,
            block_size,
            group_size,
            logical_dtype,
            act_per_tensor_scale=act_per_tensor_scale,
            require_contiguous=False,
        )
        return cls(
            bitstreams.contiguous(),
            block_scales.contiguous(),
            canonical_scale.contiguous(),
            row_offsets.contiguous(),
            block_size,
            group_size,
            logical_dtype,
            act_per_tensor_scale,
            _validate=False,
        )

    @classmethod
    def from_trellis_storage(
        cls,
        storage: TrellisStorage,
        *,
        group_size: int,
        logical_dtype: torch.dtype = torch.bfloat16,
        act_per_tensor_scale: torch.Tensor | None = None,
    ) -> ConvRotTrellisTensor:
        """Wrap an encoded :class:`~piper_kernels.weights.trellis.TrellisStorage` zero-copy."""
        return cls.from_quantized(
            storage.bitstreams,
            storage.block_scales,
            storage.scale,
            storage.row_offsets,
            block_size=storage.block_size,
            group_size=group_size,
            logical_dtype=logical_dtype,
            act_per_tensor_scale=act_per_tensor_scale,
        )

    @classmethod
    def from_hp(
        cls,
        hp_tensor: torch.Tensor,
        *,
        group_size: int,
        bits_per_weight: float | None = None,
        bytes_per_block: int | None = None,
        hessian: torch.Tensor | TrellisHessian | None = None,
        hessian_damping: float | None = None,
        act_per_tensor_scale: torch.Tensor | None = None,
    ) -> ConvRotTrellisTensor:
        """Rotate and trellis-encode a high-precision 2-D weight into a ``ConvRotTrellisTensor``.

        Delegates encoding to :meth:`~piper_kernels.weights.trellis.TrellisStorage.from_hp`, which
        requires an NVIDIA SM80+ GPU and finite input weights.
        """
        storage = TrellisStorage.from_hp(
            hp_tensor,
            group_size=group_size,
            bits_per_weight=bits_per_weight,
            bytes_per_block=bytes_per_block,
            hessian=hessian,
            hessian_damping=hessian_damping,
        )
        return cls.from_trellis_storage(
            storage,
            group_size=group_size,
            logical_dtype=hp_tensor.dtype,
            act_per_tensor_scale=act_per_tensor_scale,
        )

    def _decode_rows_to_int8(
        self,
        *,
        n_rows: int | torch.SymInt,
        in_features: int,
        block_scales: torch.Tensor,
        row_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode all rows (``row_indices=None``) or only the indexed rows into INT8."""
        use_triton = (
            runtime.supports_device(self.device)
            and not isinstance(self.bitstreams, FakeTensor)
            and detect_fake_mode() is None
        )
        if use_triton:
            values = torch.empty((n_rows, in_features), device=self.device, dtype=torch.int8)
            decode_variable_rows_int8_out(
                self.bitstreams,
                block_scales,
                self.row_offsets,
                self.block_size,
                values,
                row_indices=row_indices,
            )
            return values
        return decode_variable_rows_reference(
            self.bitstreams,
            block_scales,
            self.row_offsets,
            self.block_size,
            row_indices=row_indices,
        )

    def dequantize(self, output_dtype: torch.dtype | None = None) -> torch.Tensor:
        """Recover the logical weight in the unrotated basis and requested dtype."""
        if output_dtype is None:
            output_dtype = self.dtype
        if output_dtype not in _SUPPORTED_LOGICAL_DTYPES:
            raise ValueError(
                "ConvRot Trellis dequantization output dtype must be float16, bfloat16, or "
                f"float32, got {output_dtype}"
            )
        rows, in_features = validate_storage(
            self.bitstreams,
            self.block_scales,
            self.scale,
            self.row_offsets,
            self.block_size,
            self.group_size,
            self.dtype,
            act_per_tensor_scale=self.act_per_tensor_scale,
            require_contiguous=True,
        )
        if (
            self.device.type == "meta"
            or rows == 0
            or in_features == 0
            or isinstance(self.bitstreams, FakeTensor)
            or detect_fake_mode() is not None
        ):
            return self.bitstreams.new_empty(self.shape, dtype=output_dtype)

        values = self._decode_rows_to_int8(
            n_rows=rows,
            in_features=in_features,
            block_scales=self.block_scales,
        )
        with torch.amp.autocast(values.device.type, enabled=False):
            result = dequantize_weight(values, self.scale, self.group_size, output_dtype)
        return result.t() if self.transposed else result

    def _validate_storage_for_export(self) -> None:
        require_untransposed(self, "storage export")
        validate_storage(
            self.bitstreams,
            self.block_scales,
            self.scale,
            self.row_offsets,
            self.block_size,
            self.group_size,
            self.dtype,
            act_per_tensor_scale=self.act_per_tensor_scale,
            require_contiguous=True,
        )

    @property
    def capabilities(self) -> WeightCapabilities:
        """Return meta-safe layout capabilities for this ConvRot Trellis weight."""
        if self.transposed or self.ndim != 2:
            return WeightCapabilities(direct_execution=False)
        return WeightCapabilities(
            direct_execution=True,
            addmm_update=False,
            add_update=False,
            column_sharding=True,
        )

    def _validate_cpu_row_offsets(
        self,
        offsets: torch.Tensor,
        *,
        operation: str,
    ) -> torch.Tensor:
        rows = int(self.shape[0])
        if (
            offsets.ndim != 1
            or offsets.dtype is not torch.int32
            or tuple(offsets.shape) != (rows + 1,)
        ):
            raise ValueError(
                f"ConvRotTrellisTensor {operation} slot 'row_offsets' must be 1-D int32 with shape "
                f"{(rows + 1,)}, got {offsets.dtype} {tuple(offsets.shape)}"
            )
        offsets_cpu = offsets.detach().to(device="cpu", dtype=torch.int64)
        validate_row_offsets_values(
            offsets_cpu,
            block_size=self.block_size,
            blocks_per_row=int(self.block_scales.shape[1]),
            bitstream_bytes=int(self.bitstreams.numel()),
        )
        return offsets_cpu

    def validate_cpu_slots(self, cpu_slots: Mapping[str, torch.Tensor]) -> None:
        """Validate CPU-resident ``row_offsets`` for Trellis layouts."""
        require_untransposed(self, "validate_cpu_slots")
        self._validate_storage_for_export()
        validated = validate_cpu_slot_mapping(
            self,
            cpu_slots,
            expected_names=("row_offsets",),
            operation="validate_cpu_slots",
        )
        self._validate_cpu_row_offsets(validated["row_offsets"], operation="validate_cpu_slots")

    def _resolve_row_offset_cpu_slots(
        self,
        cpu_slots: Mapping[str, torch.Tensor] | None,
    ) -> tuple[Mapping[str, torch.Tensor] | None, tuple[str, ...]]:
        resolved = cpu_slots
        if (
            resolved is None
            and self.row_offsets.device.type == "cpu"
            and not isinstance(self.row_offsets, FakeTensor)
        ):
            resolved = {"row_offsets": self.row_offsets}
        return resolved, ("row_offsets",)

    def row_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> RowSlicePlan:
        """Return contiguous spans for Trellis rows ``[start, end)``."""
        resolved_cpu_slots, expected_cpu = self._resolve_row_offset_cpu_slots(cpu_slots)
        _, _, validated_cpu, metadata = validate_row_slice_bounds(
            self,
            start,
            end,
            cpu_slots=resolved_cpu_slots,
            expected_cpu_slots=expected_cpu,
        )
        length = end - start
        blocks_per_row = int(self.block_scales.shape[1])
        offsets_cpu = self._validate_cpu_row_offsets(
            validated_cpu["row_offsets"], operation="row_slice_plan"
        )
        offset, byte_length = row_slice_byte_range(
            offsets_cpu,
            blocks_per_row=blocks_per_row,
            start=start,
            length=length,
        )
        slots: dict[str, SlotSpan | None] = {
            "bitstreams": SlotSpan(offset, (byte_length,)),
            "block_scales": SlotSpan(start * blocks_per_row, (length, blocks_per_row)),
            "scale": SlotSpan(start, (length, 1)),
            "row_offsets": SlotSpan(start, (length + 1,)),
        }
        if self.act_per_tensor_scale is not None:
            slots["act_per_tensor_scale"] = None
        return RowSlicePlan(slots=slots, metadata=metadata)

    def col_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> ColSlicePlan:
        """Return per-slot spans for Trellis columns ``[start, end)``."""
        resolved_cpu_slots, expected_cpu = self._resolve_row_offset_cpu_slots(cpu_slots)
        rows, _, validated_cpu, metadata = validate_col_slice_bounds(
            self,
            start,
            end,
            alignment=self.group_size,
            cpu_slots=resolved_cpu_slots,
            expected_cpu_slots=expected_cpu,
        )
        length = end - start
        if start % self.block_size or length % self.block_size:
            raise ValueError(
                "ConvRotTrellisTensor col_slice_plan requires start and length to align to "
                f"block_size {self.block_size}, got [{start}, {end})"
            )
        blocks_per_row = int(self.block_scales.shape[1])
        block_start = start // self.block_size
        block_end = end // self.block_size
        block_length = block_end - block_start
        block_scales_span = strided_2d_slot_span(
            rows,
            blocks_per_row,
            block_start,
            block_end,
            shape=(rows, block_length),
        )
        offsets_cpu = self._validate_cpu_row_offsets(
            validated_cpu["row_offsets"], operation="col_slice_plan"
        )
        widths_cpu = offsets_cpu[1:] - offsets_cpu[:-1]
        width_sum = int((offsets_cpu[-1] - offsets_cpu[0]).item())
        total_out_bytes = width_sum * block_length
        bitstreams_span: SlotSpan | StridedSlotSpan | GatherSlotSpan
        if total_out_bytes == 0:
            bitstreams_span = SlotSpan(0, (0,))
        elif rows == 1:
            w0 = int(widths_cpu[0].item())
            bitstreams_span = SlotSpan(w0 * block_start, (total_out_bytes,))
        elif block_start == 0 and block_length == blocks_per_row:
            bitstreams_span = SlotSpan(0, (total_out_bytes,))
        elif bool((widths_cpu == widths_cpu[0]).all()):
            w0 = int(widths_cpu[0].item())
            bitstreams_span = StridedSlotSpan(
                offset=w0 * block_start,
                chunk=w0 * block_length,
                stride=w0 * blocks_per_row,
                num_chunks=rows,
                shape=(total_out_bytes,),
            )
        else:
            row_starts = (
                (offsets_cpu[:-1] - offsets_cpu[0]) * blocks_per_row + widths_cpu * block_start
            ).contiguous()
            row_lengths = (widths_cpu * block_length).contiguous()
            bitstreams_span = GatherSlotSpan(
                offsets=row_starts,
                lengths=row_lengths,
                shape=(total_out_bytes,),
            )
        slots: dict[str, ColSliceSlot] = {
            "bitstreams": bitstreams_span,
            "block_scales": block_scales_span,
            "scale": None,
            "row_offsets": None,
        }
        if self.act_per_tensor_scale is not None:
            slots["act_per_tensor_scale"] = None
        return ColSlicePlan(slots=slots, metadata=metadata)

    def empty_active(
        self,
        target_type: type[torch.Tensor],
        *,
        device: torch.device | str,
    ) -> torch.Tensor:
        """Allocate an uninitialized ``ConvRotInt8Tensor`` matching this Trellis weight."""
        target_device = validate_empty_active_args(self, target_type, device)
        if target_type is not ConvRotInt8Tensor:
            raise NotImplementedError(
                f"{type(self).__name__} does not support transcoding to {target_type.__name__}"
            )
        rows, in_features = int(self.shape[0]), int(self.shape[1])
        qdata = torch.empty((rows, in_features), dtype=torch.int8, device=target_device)
        scale = torch.empty((rows, 1), dtype=torch.float32, device=target_device)
        act_scale = (
            None
            if self.act_per_tensor_scale is None
            else torch.empty((), dtype=torch.float32, device=target_device)
        )
        return ConvRotInt8Tensor(
            qdata,
            scale,
            self.group_size,
            self.dtype,
            act_per_tensor_scale=act_scale,
        )

    def transcode_into(self, target: torch.Tensor) -> None:
        """Decode this Trellis weight in place into a preallocated ``ConvRotInt8Tensor``."""
        validate_transcode_target_type(self, target, supported_types=(ConvRotInt8Tensor,))
        assert isinstance(target, ConvRotInt8Tensor)
        require_untransposed(target, "transcode_into")
        target._validate_storage_for_export()
        if target.ndim != 2 or tuple(target.shape) != tuple(self.shape):
            raise ValueError(
                f"ConvRotTrellisTensor transcode_into target shape mismatch: "
                f"expected {tuple(self.shape)}, got {tuple(target.shape)}"
            )
        if target.dtype is not self.dtype:
            raise ValueError(
                f"ConvRotTrellisTensor transcode_into target dtype mismatch: "
                f"expected {self.dtype}, got {target.dtype}"
            )
        if target.group_size != self.group_size:
            raise ValueError(
                f"ConvRotTrellisTensor transcode_into target group_size mismatch: "
                f"expected {self.group_size}, got {target.group_size}"
            )
        if target.device != self.device:
            raise ValueError(
                f"ConvRotTrellisTensor transcode_into requires source and target on the same "
                f"device, got {self.device} and {target.device}"
            )
        if (self.act_per_tensor_scale is None) != (target.act_per_tensor_scale is None):
            raise ValueError(
                "ConvRotTrellisTensor transcode_into requires matching act_per_tensor_scale "
                "presence between source and target"
            )
        if not runtime.supports_device(self.device):
            raise ValueError(
                "ConvRot Trellis transcode_into requires a supported Triton accelerator; "
                f"decoding is unavailable on {self.device}"
            )
        rows = int(self.shape[0])
        blocks_per_row = int(self.block_scales.shape[1])
        if rows > 0 and blocks_per_row > 0:
            decode_variable_rows_int8_out(
                self.bitstreams,
                self.block_scales,
                self.row_offsets,
                self.block_size,
                target.qdata,
            )
        if target.scale is not self.scale:
            target.scale.copy_(self.scale)
        if self.act_per_tensor_scale is not None:
            assert target.act_per_tensor_scale is not None
            if target.act_per_tensor_scale is not self.act_per_tensor_scale:
                target.act_per_tensor_scale.copy_(self.act_per_tensor_scale)


register_view_ops(ConvRotTrellisTensor)
register_matrix_ops(ConvRotTrellisTensor)
ConvRotTrellisTensor.implements(
    [
        torch.ops.aten.add_.Tensor,
        torch.ops.aten.addmm_.default,
        torch.ops.aten.new_zeros.default,
        torch.ops.aten.split.Tensor,
    ]
)(unsupported_operation_dispatch)


@ConvRotTrellisTensor.implements(torch.ops.aten.embedding.default)
def _embedding_dispatch(
    _func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    _kwargs: dict[str, Any],
) -> torch.Tensor:
    """Decode and dequantize only the looked-up Trellis rows, never the full table.

    The remaining arguments (``padding_idx``, ``scale_grad_by_freq``, ``sparse``) affect
    only gradients, which frozen quantized weights do not have.
    """
    weight, indices = args[0], args[1]
    assert isinstance(weight, ConvRotTrellisTensor)
    require_untransposed(weight, "embedding")
    _, in_features = validate_storage(
        weight.bitstreams,
        weight.block_scales,
        weight.scale,
        weight.row_offsets,
        weight.block_size,
        weight.group_size,
        weight.dtype,
        act_per_tensor_scale=weight.act_per_tensor_scale,
        require_contiguous=True,
    )
    rows = indices.reshape(-1)
    selected_scale = weight.scale.index_select(0, rows)
    n_rows = rows.shape[0]
    if weight.device.type == "meta" or n_rows == 0 or in_features == 0:
        return weight.bitstreams.new_empty((*indices.shape, in_features), dtype=weight.dtype)
    selected_block_scales = weight.block_scales.index_select(0, rows)
    values = weight._decode_rows_to_int8(
        n_rows=n_rows,
        in_features=in_features,
        block_scales=selected_block_scales,
        row_indices=rows,
    )
    with torch.amp.autocast(values.device.type, enabled=False):
        result = dequantize_weight(values, selected_scale, weight.group_size, weight.dtype)
    return result.view(*indices.shape, in_features)


@ConvRotTrellisTensor.implements(torch.ops.aten.linear.default)
@ConvRotTrellisTensor.implements_torch_function(torch.nn.functional.linear)
def _linear_dispatch(
    func: Callable[..., torch.Tensor],
    types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    from piper_kernels.ops._linear.convrot.trellis._functional import (  # noqa: PLC0415
        linear_dispatch,
    )

    return linear_dispatch(func, types, args, kwargs)


__all__ = [
    "ConvRotTrellisTensor",
    "row_slice_byte_range",
    "validate_row_offsets_values",
    "validate_storage",
]
