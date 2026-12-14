"""Trellis-coded ConvRot linear weight subclass."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Self, cast

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._triton import runtime
from piper_kernels.weights._convrot._quantization import (
    SUPPORTED_LOGICAL_DTYPES,
    dequantize_weight,
    validate_activation_scale,
    validate_hp_weight,
)
from piper_kernels.weights._convrot._rotation import validate_group_size
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._dispatch import (
    GatherSlotSpan,
    QuantizedWeight,
    SliceSpan,
    SlotSpan,
    StoragePlan,
    StorageSlotSpec,
    StridedSlotSpan,
    WeightCapabilities,
    fixed_slot_slice_plans,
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
from piper_kernels.weights.trellis._decode.dispatch import (
    decode_slots_int8_out,
    decode_variable_rows_int8_out,
)
from piper_kernels.weights.trellis._encode import encode_hp_trellis
from piper_kernels.weights.trellis._hessian import TrellisHessian
from piper_kernels.weights.trellis._layout import TrellisLayout, stored_bytes_bounds
from piper_kernels.weights.trellis._reference import (
    decode_variable_rows_reference,
)

from ._structural import (
    concat_trellis_rows,
    concat_trellis_slots,
    plan_concat_trellis_rows,
    plan_concat_trellis_slots,
    plan_stack_trellis_slots,
    shard_trellis_weight,
    stack_trellis_slots,
)
from .validation import (
    _canonicalize_storage_tensor,
    _materialize_uniform_row_offsets,
    _materialize_uniform_slot_offsets,
    _unpack_uniform_bitstreams,
    resolve_cpu_slot_offsets,
    row_slice_byte_range,
    validate_cpu_row_offsets,
    validate_stacked_cpu_slots,
    validate_stacked_storage,
    validate_storage,
)


class ConvRotTrellisTensor(QuantizedWeight):
    """Trellis v4 coded ConvRot weight for 2-D linear/embedding and 3-D stacked MoE execution.

    Supports two storage layouts on disk/transport (zero extra metadata keys):

    - **Variable-row storage:** ``bitstreams`` (4-byte-aligned 1-D uint8 ``[total_bytes]``
      with guard-free 4-byte-aligned blocks), ``block_scales`` (uint8 ``[out, blocks]`` or
      ``[num_slots, out, blocks]`` whose low 6 bits hold ``m_b = code & 63``), ``scale``
      (float32 ``[out, 1]`` or ``[num_slots, out, 1]``), and ``row_offsets`` (int32
      ``[out + 1]`` or ``[num_slots, out + 1]``), plus required ``slot_offsets`` (int64
      ``[num_slots]``) for 3-D stacked weights.
    - **Uniform storage (``row_offsets`` omitted):** ``bitstreams`` is 2-D uint8
      ``[out, row_bytes]`` or 3-D uint8 ``[num_slots, out, row_bytes]`` (contiguous or
      slot-contiguous slab view) with no ``row_offsets`` or ``slot_offsets``. The constant
      per-block byte width is derived and validated in O(1) via :class:`TrellisLayout` and
      runtime offsets are materialized on wrap so execution kernels stay unified.

    For 3-D weights, per-slot tensors accept an arbitrary non-overlapping outer
    ``stride(0)`` so interleaved slabs and paged arenas wrap zero-copy via
    :meth:`from_storage`. Wrapping and inference never issue host readbacks or
    synchronizations; validate untrusted variable-row ``row_offsets`` once on CPU with
    :meth:`validate_cpu_slots` (which is O(1) and accepts an empty dict for uniform weights).
    """

    format_id: ClassVar[str] = "convrot_trellis"
    _format_name: ClassVar[str] = "ConvRot Trellis"

    tensor_data_names: ClassVar[tuple[str, ...]] = (
        "bitstreams",
        "block_scales",
        "scale",
    )
    tensor_attribute_names: ClassVar[tuple[str, ...]] = ("block_size", "group_size", "dtype")
    optional_tensor_data_names: ClassVar[tuple[str, ...]] = (
        "row_offsets",
        "act_per_tensor_scale",
        "slot_offsets",
    )
    optional_tensor_attribute_names: ClassVar[tuple[str, ...]] = ("transposed",)
    cpu_validated_slots: ClassVar[tuple[str, ...]] = ("row_offsets", "slot_offsets")
    variable_storage_slots: ClassVar[tuple[tuple[str, str], ...]] = (
        ("bitstreams", "slot_offsets"),
    )

    bitstreams: torch.Tensor
    block_scales: torch.Tensor
    scale: torch.Tensor
    row_offsets: torch.Tensor
    block_size: int
    group_size: int
    act_per_tensor_scale: torch.Tensor | None = None
    slot_offsets: torch.Tensor | None = None
    transposed: bool = False
    _uniform_bytes_per_block: int | None = None

    def __new__(
        cls,
        bitstreams: torch.Tensor,
        block_scales: torch.Tensor,
        scale: torch.Tensor,
        block_size: int,
        group_size: int,
        dtype: torch.dtype = torch.bfloat16,
        row_offsets: torch.Tensor | None = None,
        act_per_tensor_scale: torch.Tensor | None = None,
        slot_offsets: torch.Tensor | None = None,
        transposed: bool = False,
    ) -> ConvRotTrellisTensor:
        if type(transposed) is not bool:
            raise TypeError("ConvRot Trellis transposed must be bool")
        if block_scales.ndim == 3 and transposed:
            raise NotImplementedError("ConvRot Trellis transpose requires a 2-D weight")
        return cls._resolve_and_wrap(
            bitstreams,
            block_scales,
            scale,
            block_size,
            group_size,
            dtype,
            row_offsets,
            act_per_tensor_scale,
            slot_offsets,
            transposed=transposed,
            require_contiguous=True,
        )

    @classmethod
    def _resolve_and_wrap(  # noqa: PLR0913 - mirrors ConvRotTrellisTensor storage slots
        cls,
        bitstreams: torch.Tensor,
        block_scales: torch.Tensor,
        scale: torch.Tensor,
        block_size: int,
        group_size: int,
        dtype: torch.dtype,
        row_offsets: torch.Tensor | None,
        act_per_tensor_scale: torch.Tensor | None,
        slot_offsets: torch.Tensor | None,
        *,
        transposed: bool = False,
        require_contiguous: bool = True,
    ) -> ConvRotTrellisTensor:
        is_stacked = block_scales.ndim == 3
        uniform_w: int | None = None
        if row_offsets is None:
            if slot_offsets is not None:
                raise ValueError(
                    "ConvRot Trellis uniform weights without row_offsets do not accept slot_offsets"
                )
            uniform_w, bitstreams, row_offsets, slot_offsets = _unpack_uniform_bitstreams(
                bitstreams,
                block_scales,
                block_size,
                is_stacked=is_stacked,
                require_contiguous=require_contiguous,
            )
        if is_stacked:
            validate_stacked_storage(
                bitstreams,
                block_scales,
                scale,
                row_offsets,
                slot_offsets,
                block_size,
                group_size,
                dtype,
                act_per_tensor_scale=act_per_tensor_scale,
                require_contiguous=require_contiguous,
            )
        else:
            if slot_offsets is not None:
                raise ValueError("ConvRot Trellis 2-D weights do not accept slot_offsets")
            validate_storage(
                bitstreams,
                block_scales,
                scale,
                row_offsets,
                block_size,
                group_size,
                dtype,
                act_per_tensor_scale=act_per_tensor_scale,
                require_contiguous=require_contiguous,
            )
        if not require_contiguous:
            bitstreams = _canonicalize_storage_tensor(bitstreams, stacked_slot=False)
            block_scales = _canonicalize_storage_tensor(block_scales, stacked_slot=is_stacked)
            scale = _canonicalize_storage_tensor(scale, stacked_slot=is_stacked)
            row_offsets = _canonicalize_storage_tensor(row_offsets, stacked_slot=is_stacked)
            if slot_offsets is not None:
                slot_offsets = _canonicalize_storage_tensor(slot_offsets, stacked_slot=False)
        return cls._wrap_unchecked(
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            block_size,
            group_size,
            dtype,
            act_per_tensor_scale=act_per_tensor_scale,
            slot_offsets=slot_offsets,
            transposed=transposed,
            uniform_bytes_per_block=uniform_w,
        )

    @classmethod
    def _wrap_unchecked(  # noqa: PLR0913 - mirrors ConvRotTrellisTensor storage slots
        cls,
        bitstreams: torch.Tensor,
        block_scales: torch.Tensor,
        scale: torch.Tensor,
        row_offsets: torch.Tensor,
        block_size: int,
        group_size: int,
        dtype: torch.dtype,
        *,
        act_per_tensor_scale: torch.Tensor | None = None,
        slot_offsets: torch.Tensor | None = None,
        transposed: bool = False,
        uniform_bytes_per_block: int | None = None,
    ) -> ConvRotTrellisTensor:
        is_stacked = block_scales.ndim == 3
        if is_stacked:
            num_slots, rows, blocks = block_scales.shape
            in_features = blocks * block_size
            logical_shape: tuple[int, ...] = (num_slots, rows, in_features)
        else:
            rows = block_scales.shape[0]
            in_features = block_scales.shape[1] * block_size
            logical_shape = (in_features, rows) if transposed else (rows, in_features)
        tensor = torch.Tensor._make_wrapper_subclass(
            cls,
            logical_shape,
            strides=(1, max(1, in_features)) if (not is_stacked and transposed) else None,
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
        tensor.slot_offsets = slot_offsets
        tensor.transposed = transposed
        tensor._uniform_bytes_per_block = uniform_bytes_per_block
        return cast(ConvRotTrellisTensor, tensor)

    def __tensor_flatten__(self) -> tuple[list[str], dict[str, Any]]:
        tensor_names, attributes = super().__tensor_flatten__()
        if self._uniform_bytes_per_block is not None:
            attributes["_uniform_bytes_per_block"] = self._uniform_bytes_per_block
        return tensor_names, attributes

    @classmethod
    def __tensor_unflatten__(
        cls,
        tensor_data_dict: Mapping[str, torch.Tensor],
        tensor_attributes: Mapping[str, Any],
        outer_size: object = None,
        outer_stride: object = None,
    ) -> Self:
        del outer_size, outer_stride
        weight = cls(
            tensor_data_dict["bitstreams"],
            tensor_data_dict["block_scales"],
            tensor_data_dict["scale"],
            tensor_attributes["block_size"],
            tensor_attributes["group_size"],
            tensor_attributes["dtype"],
            row_offsets=tensor_data_dict.get("row_offsets"),
            act_per_tensor_scale=tensor_data_dict.get("act_per_tensor_scale"),
            slot_offsets=tensor_data_dict.get("slot_offsets"),
            transposed=tensor_attributes["transposed"],
        )
        if weight._uniform_bytes_per_block is None:
            weight._uniform_bytes_per_block = tensor_attributes.get("_uniform_bytes_per_block")
        return weight

    def __setstate__(self, state: object) -> None:
        super().__setstate__(state)
        if "_uniform_bytes_per_block" not in self.__dict__:
            self._uniform_bytes_per_block = None

    def _export_storage_tensors(self) -> dict[str, torch.Tensor]:
        if self._uniform_bytes_per_block is None:
            return super()._export_storage_tensors()
        leading = tuple(int(d) for d in self.block_scales.shape[:-1])
        row_bytes = self._uniform_bytes_per_block * int(self.block_scales.shape[-1])
        if self.ndim == 3:
            num_slots, rows = leading
            slot_bytes = rows * row_bytes
            arena_bytes = int(self.bitstreams.shape[0])
            if num_slots > 1 and slot_bytes > 0 and arena_bytes > num_slots * slot_bytes:
                slot_stride = (arena_bytes - slot_bytes) // (num_slots - 1)
                bs_view = torch.as_strided(
                    self.bitstreams, (num_slots, rows, row_bytes), (slot_stride, row_bytes, 1)
                )
            else:
                bs_view = self.bitstreams.view(num_slots, rows, row_bytes)
        else:
            bs_view = self.bitstreams.view(leading[0], row_bytes)
        tensors: dict[str, torch.Tensor] = {
            "bitstreams": bs_view,
            "block_scales": self.block_scales,
            "scale": self.scale,
        }
        if self.act_per_tensor_scale is not None:
            tensors["act_per_tensor_scale"] = self.act_per_tensor_scale
        return tensors

    def _require_matrix(self, operation: str) -> None:
        if self.ndim != 2:
            raise NotImplementedError(f"ConvRot Trellis {operation} requires a 2-D weight")

    def _transpose(self) -> Self:
        """Reverse the logical axes while retaining canonical rowwise storage."""
        self._require_matrix("transpose")
        return cast(
            Self,
            type(self)._wrap_unchecked(
                self.bitstreams,
                self.block_scales,
                self.scale,
                self.row_offsets,
                self.block_size,
                self.group_size,
                self.dtype,
                act_per_tensor_scale=self.act_per_tensor_scale,
                slot_offsets=None,
                transposed=not self.transposed,
                uniform_bytes_per_block=self._uniform_bytes_per_block,
            ),
        )

    def _unsqueeze_slot(self) -> Self:
        """Promote a 2-D untransposed weight into a 1-slot 3-D view without reading payloads."""
        self._require_matrix("unsqueeze")
        if self.act_per_tensor_scale is not None:
            raise ValueError("ConvRot Trellis 3-D weights do not support act_per_tensor_scale")
        slot_offsets = _materialize_uniform_slot_offsets(1, 0, like=self.bitstreams)
        row_offsets = (
            self.row_offsets.unsqueeze(0)
            if self._uniform_bytes_per_block is not None
            else (self.row_offsets - self.row_offsets[:1]).unsqueeze(0)
        )
        return cast(
            Self,
            type(self)._wrap_unchecked(
                torch.ops.aten.alias.default(self.bitstreams),
                self.block_scales.unsqueeze(0),
                self.scale.unsqueeze(0),
                row_offsets,
                self.block_size,
                self.group_size,
                self.dtype,
                act_per_tensor_scale=None,
                slot_offsets=slot_offsets,
                transposed=False,
                uniform_bytes_per_block=self._uniform_bytes_per_block,
            ),
        )

    @classmethod
    def from_quantized(
        cls,
        bitstreams: torch.Tensor,
        block_scales: torch.Tensor,
        scale: torch.Tensor,
        row_offsets: torch.Tensor | None = None,
        *,
        block_size: int,
        group_size: int,
        logical_dtype: torch.dtype = torch.bfloat16,
        act_per_tensor_scale: torch.Tensor | None = None,
        slot_offsets: torch.Tensor | None = None,
    ) -> ConvRotTrellisTensor:
        """Wrap 2-D or 3-D trellis-coded storage without decoding to dense INT8.

        Accepts ``scale`` with or without a trailing singleton dimension and either:

        - **Variable-row storage:** 4-byte-aligned 1-D ``bitstreams`` paired with
          ``row_offsets`` (plus ``slot_offsets`` for 3-D stacked weights), or
        - **Uniform storage (``row_offsets=None``):** 2-D ``[out, row_bytes]`` or
          3-D ``[num_slots, out, row_bytes]`` ``bitstreams`` whose constant per-block
          rate is derived from ``bitstreams.shape[-1]`` and ``block_scales.shape[-1]``
          and whose ``row_offsets`` (and ``slot_offsets`` for 3-D) are synthesized on
          read.

        Contiguous 2-D storage and slot-contiguous 3-D storage (including interleaved
        1-DMA slab views) are reused zero-copy; non-contiguous storage is canonicalized.
        """
        if scale.layout is not torch.strided:
            raise ValueError("ConvRot Trellis weight storage must use strided layout")
        is_stacked = block_scales.ndim == 3
        canonical_scale = (
            scale.unsqueeze(2)
            if is_stacked and scale.ndim == 2
            else (scale.view(-1, 1) if not is_stacked and scale.ndim == 1 else scale)
        )
        return cls._resolve_and_wrap(
            bitstreams,
            block_scales,
            canonical_scale,
            block_size,
            group_size,
            logical_dtype,
            row_offsets,
            act_per_tensor_scale,
            slot_offsets,
            require_contiguous=False,
        )

    @classmethod
    def from_hp(
        cls,
        hp_tensor: torch.Tensor,
        *,
        group_size: int,
        code_bits: float | torch.Tensor,
        block_size: int | None = None,
        hessian: torch.Tensor | TrellisHessian | None = None,
        hessian_damping: float | None = None,
        act_per_tensor_scale: torch.Tensor | None = None,
    ) -> ConvRotTrellisTensor:
        """Rotate and Trellis v4 encode a 2-D or 3-D high-precision weight.

        ``hp_tensor`` is a float16, bfloat16, or float32 tensor of shape ``[out, in]``
        or ``[num_slots, out, in]``. Non-empty encoding requires an NVIDIA SM80+ CUDA
        device (Triton 3.9+) and finite rotated values; ``hp_tensor`` is detached first.

        ``group_size`` sets the ConvRot block-Hadamard rotation width (16, 64, or 256).
        ``block_size`` optionally sets the Trellis block width in
        ``{16, 32, 64, 128, 256}`` dividing ``in``, defaulting to
        :func:`~piper_kernels.weights.trellis.resolve_block_size`. ``code_bits`` sets
        the exact payload code bits per weight (excluding the 8-bit block scale) as
        either a uniform scalar or a per-row tensor (``[out]`` for 2-D or
        ``[num_slots, out]`` for 3-D), with every value an exact rung in
        :func:`~piper_kernels.weights.trellis.supported_code_bits`.

        Optionally pass ``hessian`` (a raw 2-D unrotated second-moment matrix
        ``[in, in]`` or a reusable :class:`~piper_kernels.weights.trellis.TrellisHessian`)
        and ``hessian_damping`` (default ``0.1`` for raw tensors) to run Block-LDLQ
        error feedback across blocks from right to left. ``act_per_tensor_scale`` is
        accepted on 2-D weights only.
        """
        source = hp_tensor.detach()
        validate_hp_weight(source, group_size, ndims=(2, 3))
        if source.ndim == 3:
            if act_per_tensor_scale is not None:
                raise ValueError("ConvRot Trellis 3-D weights do not support act_per_tensor_scale")
        else:
            validate_activation_scale(act_per_tensor_scale, source.device, prefix="ConvRot Trellis")
        bitstreams, block_scales, scale, row_offsets, slot_offsets, resolved_block_size = (
            encode_hp_trellis(
                source,
                group_size=group_size,
                code_bits=code_bits,
                block_size=block_size,
                hessian=hessian,
                hessian_damping=hessian_damping,
            )
        )
        uniform_w: int | None = None
        if not isinstance(code_bits, torch.Tensor):
            blocks_per_row = int(block_scales.shape[-1])
            uniform_w = (
                0
                if blocks_per_row == 0
                else TrellisLayout.from_code_bits(resolved_block_size, code_bits).bytes_per_block
            )
        return cls._wrap_unchecked(
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            resolved_block_size,
            group_size,
            source.dtype,
            act_per_tensor_scale=act_per_tensor_scale,
            slot_offsets=slot_offsets,
            uniform_bytes_per_block=uniform_w,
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

    def _validate_2d_storage(self) -> tuple[int, int]:
        return validate_storage(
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

    def _validate_3d_storage(self) -> tuple[int, int, int]:
        return validate_stacked_storage(
            self.bitstreams,
            self.block_scales,
            self.scale,
            self.row_offsets,
            self.slot_offsets,
            self.block_size,
            self.group_size,
            self.dtype,
            act_per_tensor_scale=self.act_per_tensor_scale,
            require_contiguous=True,
        )

    def dequantize(self, output_dtype: torch.dtype | None = None) -> torch.Tensor:
        """Recover the logical weight in the unrotated basis and requested dtype."""
        if output_dtype is None:
            output_dtype = self.dtype
        if output_dtype not in SUPPORTED_LOGICAL_DTYPES:
            raise ValueError(
                "ConvRot Trellis dequantization output dtype must be float16, bfloat16, or "
                f"float32, got {output_dtype}"
            )
        if self.ndim == 3:
            num_slots, rows, in_features = self._validate_3d_storage()
            assert self.slot_offsets is not None
            if (
                self.device.type == "meta"
                or num_slots == 0
                or rows == 0
                or in_features == 0
                or isinstance(self.bitstreams, FakeTensor)
                or detect_fake_mode() is not None
            ):
                return self.bitstreams.new_empty(self.shape, dtype=output_dtype)
            use_triton = (
                runtime.supports_device(self.device)
                and not isinstance(self.bitstreams, FakeTensor)
                and detect_fake_mode() is None
            )
            if use_triton:
                values = torch.empty(
                    (num_slots, rows, in_features), device=self.device, dtype=torch.int8
                )
                decode_slots_int8_out(
                    self.bitstreams,
                    self.block_scales,
                    values,
                    block_size=self.block_size,
                    row_offsets=self.row_offsets,
                    slot_offsets=self.slot_offsets,
                )
            else:
                slot_values = [
                    decode_variable_rows_reference(
                        self.bitstreams[int(self.slot_offsets[s].item()) :],
                        self.block_scales[s],
                        self.row_offsets[s],
                        self.block_size,
                    )
                    for s in range(num_slots)
                ]
                values = torch.stack(slot_values, dim=0)
            with torch.amp.autocast(values.device.type, enabled=False):
                return dequantize_weight(values, self.scale, self.group_size, output_dtype)

        rows, in_features = self._validate_2d_storage()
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
        if self.ndim == 3:
            self._validate_3d_storage()
            return
        self._validate_2d_storage()

    @property
    def capabilities(self) -> WeightCapabilities:
        """Return meta-safe layout capabilities for this ConvRot Trellis weight."""
        if self.transposed:
            return WeightCapabilities(direct_execution=False)
        if self.ndim == 3:
            return WeightCapabilities(direct_execution=True)
        if self.ndim != 2:
            return WeightCapabilities(direct_execution=False)
        return WeightCapabilities(
            direct_execution=True,
            addmm_update=False,
            add_update=False,
            column_sharding=True,
        )

    def validate_cpu_slots(self, cpu_slots: Mapping[str, torch.Tensor]) -> None:
        """Validate CPU-resident ``row_offsets`` (and optional ``slot_offsets`` for 3-D).

        Uniform weights (constructed without ``row_offsets``) are validated in O(1) from
        their storage shapes, so ``cpu_slots`` may be empty.
        """
        require_untransposed(self, "validate_cpu_slots")
        self._validate_storage_for_export()
        is_uniform = self._uniform_bytes_per_block is not None
        if self.ndim == 3:
            validated = validate_cpu_slot_mapping(
                self,
                cpu_slots,
                expected_names=() if is_uniform else ("row_offsets",),
                optional_names=("row_offsets", "slot_offsets") if is_uniform else ("slot_offsets",),
                operation="validate_cpu_slots",
            )
            if "row_offsets" in validated:
                validate_stacked_cpu_slots(
                    validated["row_offsets"],
                    validated.get("slot_offsets"),
                    weight_slot_offsets=self.slot_offsets,
                    num_slots=int(self.shape[0]),
                    rows=int(self.shape[1]),
                    blocks_per_row=int(self.block_scales.shape[2]),
                    block_size=self.block_size,
                    bitstream_bytes=int(self.bitstreams.numel()),
                )
            elif "slot_offsets" in validated:
                resolve_cpu_slot_offsets(
                    validated["slot_offsets"], self.slot_offsets, int(self.shape[0])
                )
            return
        validated = validate_cpu_slot_mapping(
            self,
            cpu_slots,
            expected_names=() if is_uniform else ("row_offsets",),
            optional_names=("row_offsets",) if is_uniform else (),
            operation="validate_cpu_slots",
        )
        if "row_offsets" in validated:
            validate_cpu_row_offsets(
                validated["row_offsets"],
                rows=int(self.shape[0]),
                block_size=self.block_size,
                blocks_per_row=int(self.block_scales.shape[1]),
                bitstream_bytes=int(self.bitstreams.numel()),
                operation="validate_cpu_slots",
            )

    def _resolve_row_offset_cpu_slots(
        self,
        cpu_slots: Mapping[str, torch.Tensor] | None,
    ) -> tuple[Mapping[str, torch.Tensor] | None, tuple[str, ...]]:
        if self._uniform_bytes_per_block is not None:
            return cpu_slots, ()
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
    ) -> StoragePlan:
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
        slots: dict[str, SliceSpan] = {
            "block_scales": SlotSpan(start * blocks_per_row, (length, blocks_per_row)),
            "scale": SlotSpan(start, (length, 1)),
        }
        if self._uniform_bytes_per_block is not None:
            row_bytes = self._uniform_bytes_per_block * blocks_per_row
            slots["bitstreams"] = SlotSpan(start * row_bytes, (length, row_bytes))
        else:
            offsets_cpu = validate_cpu_row_offsets(
                validated_cpu["row_offsets"],
                rows=int(self.shape[0]),
                block_size=self.block_size,
                blocks_per_row=blocks_per_row,
                bitstream_bytes=int(self.bitstreams.numel()),
                operation="row_slice_plan",
            )
            offset, byte_length = row_slice_byte_range(
                offsets_cpu, blocks_per_row=blocks_per_row, start=start, length=length
            )
            slots["bitstreams"] = SlotSpan(offset, (byte_length,))
            slots["row_offsets"] = SlotSpan(start, (length + 1,))
        if self.act_per_tensor_scale is not None:
            slots["act_per_tensor_scale"] = None
        return StoragePlan(slots=slots, metadata=metadata)

    def col_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> StoragePlan:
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
        if self._uniform_bytes_per_block is not None:
            w0 = self._uniform_bytes_per_block
            row_bytes = w0 * blocks_per_row
            out_row_bytes = w0 * block_length
            bitstreams_span: SliceSpan = strided_2d_slot_span(
                rows,
                row_bytes,
                block_start * w0,
                block_end * w0,
                shape=(rows, out_row_bytes),
            )
            slots: dict[str, SliceSpan] = {
                "bitstreams": bitstreams_span,
                "block_scales": block_scales_span,
                "scale": None,
            }
            if self.act_per_tensor_scale is not None:
                slots["act_per_tensor_scale"] = None
            return StoragePlan(slots=slots, metadata=metadata)
        offsets_cpu = validate_cpu_row_offsets(
            validated_cpu["row_offsets"],
            rows=rows,
            block_size=self.block_size,
            blocks_per_row=blocks_per_row,
            bitstream_bytes=int(self.bitstreams.numel()),
            operation="col_slice_plan",
        )
        widths_cpu = offsets_cpu[1:] - offsets_cpu[:-1]
        width_sum = int((offsets_cpu[-1] - offsets_cpu[0]).item())
        total_out_bytes = width_sum * block_length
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
        slots = {
            "bitstreams": bitstreams_span,
            "block_scales": block_scales_span,
            "scale": None,
            "row_offsets": None,
        }
        if self.act_per_tensor_scale is not None:
            slots["act_per_tensor_scale"] = None
        return StoragePlan(slots=slots, metadata=metadata)

    def _slot_slice_plans(
        self,
        indices: Sequence[int],
        *,
        exported: Mapping[str, torch.Tensor],
        cpu_slots: Mapping[str, torch.Tensor] | None,
        metadata: Mapping[str, object],
    ) -> tuple[StoragePlan, ...]:
        if self._uniform_bytes_per_block is not None:
            validate_cpu_slot_mapping(
                self, {} if cpu_slots is None else cpu_slots, operation="slot_slice_plans"
            )
            return fixed_slot_slice_plans(exported, metadata, indices)
        if (
            cpu_slots is None
            and self.row_offsets.device.type == "cpu"
            and not isinstance(self.row_offsets, FakeTensor)
            and self.slot_offsets is not None
            and self.slot_offsets.device.type == "cpu"
            and not isinstance(self.slot_offsets, FakeTensor)
        ):
            cpu_slots = {"row_offsets": self.row_offsets, "slot_offsets": self.slot_offsets}
        validated_cpu = validate_cpu_slot_mapping(
            self,
            {} if cpu_slots is None else cpu_slots,
            expected_names=("row_offsets", "slot_offsets"),
            operation="slot_slice_plans",
        )
        blocks_per_row = int(self.block_scales.shape[2])
        offsets_cpu, slot_offsets_cpu = validate_stacked_cpu_slots(
            validated_cpu["row_offsets"],
            validated_cpu["slot_offsets"],
            weight_slot_offsets=self.slot_offsets,
            num_slots=int(self.shape[0]),
            rows=int(self.shape[1]),
            blocks_per_row=blocks_per_row,
            block_size=self.block_size,
            bitstream_bytes=int(self.bitstreams.numel()),
            operation="slot_slice_plans",
        )
        assert slot_offsets_cpu is not None
        if not indices:
            return ()
        slot_offsets_list = slot_offsets_cpu.tolist()
        slot_totals_list = (offsets_cpu[:, -1] * blocks_per_row).tolist()

        def _bitstream_slot(index: int) -> dict[str, SliceSpan]:
            byte_length = int(slot_totals_list[index])
            byte_offset = 0 if byte_length == 0 else int(slot_offsets_list[index])
            return {"bitstreams": SlotSpan(byte_offset, (byte_length,))}

        return fixed_slot_slice_plans(
            exported,
            metadata,
            indices,
            skip=frozenset({"bitstreams", "slot_offsets"}),
            extra_slots=_bitstream_slot,
        )

    def _needs_align_promotion(self, target: ConvRotTrellisTensor, *, operation: str) -> bool:
        if (self.act_per_tensor_scale is None) != (target.act_per_tensor_scale is None):
            raise ValueError(
                f"ConvRotTrellisTensor {operation} requires matching act_per_tensor_scale "
                "presence between weight and target"
            )
        target_uniform_w = target._uniform_bytes_per_block
        if target_uniform_w is not None:
            if self._uniform_bytes_per_block == target_uniform_w:
                return False
            src_desc = (
                "variable-row"
                if self._uniform_bytes_per_block is None
                else f"uniform ({self._uniform_bytes_per_block} B/block)"
            )
            raise ValueError(
                f"ConvRotTrellisTensor {operation} cannot align {src_desc} weight "
                f"to uniform target ({target_uniform_w} B/block)"
            )
        return self._uniform_bytes_per_block is not None

    def _align_storage_layout(self, target: QuantizedWeight) -> Self:
        assert isinstance(target, ConvRotTrellisTensor)
        if not self._needs_align_promotion(target, operation="align_storage_layout"):
            return self
        row_offsets = self.row_offsets
        rows = int(self.shape[-2])
        if self._uniform_bytes_per_block == 0 and rows > 0:
            min_bytes, _ = stored_bytes_bounds(self.block_size)
            num_slots = int(self.shape[0]) if self.ndim == 3 else None
            row_offsets = _materialize_uniform_row_offsets(
                rows, min_bytes, like=self.bitstreams, num_slots=num_slots
            )
        return cast(
            Self,
            type(self)._wrap_unchecked(
                self.bitstreams,
                self.block_scales,
                self.scale,
                row_offsets,
                self.block_size,
                self.group_size,
                self.dtype,
                act_per_tensor_scale=self.act_per_tensor_scale,
                slot_offsets=self.slot_offsets,
                transposed=False,
                uniform_bytes_per_block=None,
            ),
        )

    def _align_storage_layout_plan(self, target: QuantizedWeight) -> StoragePlan | None:
        assert isinstance(target, ConvRotTrellisTensor)
        if not self._needs_align_promotion(target, operation="align_storage_layout_plan"):
            return None
        uniform_w = self._uniform_bytes_per_block
        assert uniform_w is not None
        rows = int(self.shape[-2])
        blocks_per_row = int(self.block_scales.shape[-1])
        effective_w = (
            stored_bytes_bounds(self.block_size)[0] if uniform_w == 0 and rows > 0 else uniform_w
        )
        num_slots = int(self.shape[0]) if self.ndim == 3 else None
        cpu_anchor = torch.empty(0, device="cpu")
        row_offsets = _materialize_uniform_row_offsets(
            rows, effective_w, like=cpu_anchor, num_slots=num_slots
        )
        slots: dict[str, StorageSlotSpec] = {
            "bitstreams": SlotSpan(0, (int(self.bitstreams.numel()),)),
            "block_scales": None,
            "scale": None,
            "row_offsets": row_offsets,
        }
        if num_slots is not None:
            slots["slot_offsets"] = _materialize_uniform_slot_offsets(
                num_slots, rows * uniform_w * blocks_per_row, like=cpu_anchor
            )
        if self.act_per_tensor_scale is not None:
            slots["act_per_tensor_scale"] = None
        return StoragePlan(slots=slots, metadata=self._export_metadata())

    def empty_active[TargetTensor: torch.Tensor](
        self,
        target_type: type[TargetTensor],
        *,
        device: torch.device | str,
    ) -> TargetTensor:
        """Allocate an uninitialized ``ConvRotInt8Tensor`` matching this Trellis weight."""
        self._require_matrix("empty_active")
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
        return cast(
            TargetTensor,
            ConvRotInt8Tensor(
                qdata,
                scale,
                self.group_size,
                self.dtype,
                act_per_tensor_scale=act_scale,
            ),
        )

    def transcode_into(self, target: torch.Tensor) -> None:
        """Decode this Trellis weight in place into a preallocated ``ConvRotInt8Tensor``."""
        self._require_matrix("transcode_into")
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

    def _shard(self, dim: int, start: int, length: int) -> Self:
        return shard_trellis_weight(self, dim, start, length)

    @classmethod
    def _concat_rows(cls, weights: Sequence[QuantizedWeight]) -> Self:
        return concat_trellis_rows(cls, cast("Sequence[Self]", weights))

    @classmethod
    def _concat_slots(cls, weights: Sequence[QuantizedWeight]) -> Self:
        return concat_trellis_slots(cls, cast("Sequence[Self]", weights))

    @classmethod
    def _stack_slots(cls, weights: Sequence[QuantizedWeight]) -> Self:
        return stack_trellis_slots(cls, cast("Sequence[Self]", weights))

    @classmethod
    def _cat_rows_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
    ) -> StoragePlan:
        return plan_concat_trellis_rows(cls, cast("Sequence[Self]", weights), cpu_slots=cpu_slots)

    @classmethod
    def _cat_slots_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
    ) -> StoragePlan:
        return plan_concat_trellis_slots(cls, cast("Sequence[Self]", weights), cpu_slots=cpu_slots)

    @classmethod
    def _stack_slots_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
    ) -> StoragePlan:
        return plan_stack_trellis_slots(cls, cast("Sequence[Self]", weights), cpu_slots=cpu_slots)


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
    weight._require_matrix("embedding")
    require_untransposed(weight, "embedding")
    _, in_features = weight._validate_2d_storage()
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


__all__ = ["ConvRotTrellisTensor"]
