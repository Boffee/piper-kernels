"""Trellis-coded ConvRot linear weight subclass."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Self, cast

import torch

from piper_kernels._triton import runtime
from piper_kernels._validation import (
    autocast_disabled,
    is_fake_or_compiling,
    reject_autograd,
    unwrap_functional,
)
from piper_kernels.weights._convrot._quantization import (
    dequantize_weight,
    dequantize_weight_into,
)
from piper_kernels.weights._convrot.dispatch import dequantize_convrot_int8_out
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.validation import (
    resolve_target_device,
    validate_activation_scale,
    validate_group_size,
    validate_hp_weight,
)
from piper_kernels.weights._dispatch import (
    QuantizedWeight,
    unsupported_operation_dispatch,
)
from piper_kernels.weights._matmul import register_matrix_ops
from piper_kernels.weights._storage import (
    StoragePlan,
    WeightCapabilities,
    canonicalize_slot_storage,
    is_plain_tensor,
    require_untransposed,
    validate_transcode_target,
)
from piper_kernels.weights._views import register_view_ops
from piper_kernels.weights.trellis._decode.dispatch import (
    decode_slots_int8_out,
    decode_variable_rows_int8_out,
)
from piper_kernels.weights.trellis._encode import encode_hp_trellis
from piper_kernels.weights.trellis._hessian import TrellisHessian
from piper_kernels.weights.trellis._layout import TrellisLayout, uniform_bpb
from piper_kernels.weights.trellis._reference import (
    decode_reference,
    decode_variable_rows_reference,
)

from ._plans import (
    align_trellis_storage_layout,
    materialize_uniform_slot_offsets,
    plan_align_trellis_storage_layout,
    plan_concat_trellis_rows,
    plan_merge_trellis_slots,
    plan_trellis_col_slice,
    plan_trellis_row_slice,
    plan_trellis_slot_slices,
    validate_trellis_cpu_slots,
)
from ._structural import (
    concat_trellis_rows,
    merge_trellis_slots,
    shard_trellis_weight,
)
from .validation import (
    _validate_storage_core,
    validate_stacked_storage,
    validate_storage,
)

_TRELLIS_GPU_DEQUANT_SCRATCH_BYTES = 16 * 1024 * 1024
_TRELLIS_CPU_DEQUANT_CHUNK_ELEMENTS = 2 * 1024 * 1024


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
      slot-contiguous slab view) with ``row_offsets=None`` and ``slot_offsets=None``.
      The constant per-block byte width is derived and validated in O(1) via
      :class:`TrellisLayout` and consumed directly by decode, embedding, linear, and MoE
      kernels with zero offset allocations and no ``int32`` table-size cap.

    For 3-D weights, per-slot tensors accept an arbitrary non-overlapping outer
    ``stride(0)`` so interleaved slabs and paged arenas wrap zero-copy via
    :meth:`from_storage` (caller preconditions: ``row_offsets[:, 0] == 0``,
    ``slot_offsets`` and 3-D uniform ``bitstreams.stride(0)`` are 8-byte aligned for
    ``block_size == 256`` and 4-byte aligned otherwise, and variable-row widths are
    multiples of ``max(4, block_size // 16)`` in
    ``[max(4, block_size // 8), 3 * block_size // 4]``). Wrapping and inference never
    issue host readbacks or synchronizations; validate untrusted variable-row
    ``row_offsets`` / ``slot_offsets`` once on CPU with :meth:`validate_cpu_slots`
    (O(1) with ``{}`` for uniform weights). 2-D weights preserve optional
    ``act_per_tensor_scale`` across transport, sharding, and :meth:`transcode`
    (while direct ``F.linear`` / ``prepare_input`` always runs dynamic W8A8), also
    support row-only ``F.embedding`` on CPU (including ``mmap``) and GPU, and
    :meth:`from_hp` requires NVIDIA ``sm80``/``sm86``/``sm89``/``sm120``/``sm121``
    (``>= 64 KiB`` opt-in SMEM). See ``src/piper_kernels/weights/trellis/README.md``
    for the frozen wire format.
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
    _transcode_targets: ClassVar[tuple[type[torch.Tensor], ...]] = (
        torch.Tensor,
        ConvRotInt8Tensor,
    )

    bitstreams: torch.Tensor
    block_scales: torch.Tensor
    scale: torch.Tensor
    row_offsets: torch.Tensor | None = None
    block_size: int
    group_size: int
    act_per_tensor_scale: torch.Tensor | None = None
    slot_offsets: torch.Tensor | None = None
    transposed: bool = False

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

    @property
    def _uniform_bpb(self) -> int | None:
        """Per-block byte width when stored uniformly (``row_offsets is None``), else ``None``."""
        if self.row_offsets is not None:
            return None
        return uniform_bpb(self.bitstreams, self.block_scales, None)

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
        _validate_storage_core(
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            slot_offsets,
            block_size,
            group_size,
            dtype,
            stacked=is_stacked,
            act_per_tensor_scale=act_per_tensor_scale,
            require_contiguous=require_contiguous,
        )
        if not require_contiguous:
            bitstreams = canonicalize_slot_storage(
                bitstreams, stacked=is_stacked and row_offsets is None
            )
            block_scales = canonicalize_slot_storage(block_scales, stacked=is_stacked)
            scale = canonicalize_slot_storage(scale, stacked=is_stacked)
            if row_offsets is not None:
                row_offsets = canonicalize_slot_storage(row_offsets, stacked=is_stacked)
            if slot_offsets is not None:
                slot_offsets = canonicalize_slot_storage(slot_offsets, stacked=False)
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
        )

    @classmethod
    def _wrap_unchecked(
        cls,
        bitstreams: torch.Tensor,
        block_scales: torch.Tensor,
        scale: torch.Tensor,
        row_offsets: torch.Tensor | None,
        block_size: int,
        group_size: int,
        dtype: torch.dtype,
        *,
        act_per_tensor_scale: torch.Tensor | None = None,
        slot_offsets: torch.Tensor | None = None,
        transposed: bool = False,
    ) -> Self:
        is_stacked = block_scales.ndim == 3
        logical_shape: tuple[int, ...] = (
            (block_scales.shape[0], block_scales.shape[1], block_scales.shape[2] * block_size)
            if is_stacked
            else (block_scales.shape[0], block_scales.shape[1] * block_size)
        )
        tensor = cls._make_wrapper(
            logical_shape, device=bitstreams.device, dtype=dtype, transposed=transposed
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
        return tensor

    def _require_matrix(self, operation: str) -> None:
        if self.ndim != 2:
            raise NotImplementedError(f"ConvRot Trellis {operation} requires a 2-D weight")

    def _transpose(self) -> Self:
        """Reverse the logical axes while retaining canonical rowwise storage."""
        self._require_matrix("transpose")
        return type(self)._wrap_unchecked(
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
        )

    def _unsqueeze_slot(self) -> Self:
        """Promote a 2-D untransposed weight into a 1-slot 3-D view without reading payloads."""
        self._require_matrix("unsqueeze")
        if self.act_per_tensor_scale is not None:
            raise ValueError("ConvRot Trellis 3-D weights do not support act_per_tensor_scale")
        if self.row_offsets is None:
            bitstreams = self.bitstreams.unsqueeze(0)
            row_offsets: torch.Tensor | None = None
            slot_offsets: torch.Tensor | None = None
        else:
            bitstreams = torch.ops.aten.alias.default(self.bitstreams)
            row_offsets = (self.row_offsets - self.row_offsets[:1]).unsqueeze(0)
            slot_offsets = materialize_uniform_slot_offsets(1, 0, like=self.bitstreams)
        return type(self)._wrap_unchecked(
            bitstreams,
            self.block_scales.unsqueeze(0),
            self.scale.unsqueeze(0),
            row_offsets,
            self.block_size,
            self.group_size,
            self.dtype,
            act_per_tensor_scale=None,
            slot_offsets=slot_offsets,
            transposed=False,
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
          rate is derived from ``bitstreams.shape[-1]`` and ``block_scales.shape[-1]``,
          stored and executed directly with ``row_offsets=None`` and ``slot_offsets=None``.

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
        device: torch.device | str | None = None,
    ) -> ConvRotTrellisTensor:
        """Rotate and Trellis v4 encode a 2-D or 3-D high-precision weight.

        ``hp_tensor`` is a float16, bfloat16, or float32 tensor of shape ``[out, in]``
        or ``[num_slots, out, in]``. Non-empty encoding requires a supported NVIDIA CUDA
        target device (``sm80``/``sm86``/``sm89``/``sm120``/``sm121``, ``>= 64 KiB`` opt-in
        SMEM, Triton 3.9+) and finite rotated values; ``hp_tensor`` is detached first.
        Pass ``device`` (defaulting to ``hp_tensor.device``) to stream chunks from a CPU
        or mmap-backed weight directly onto CUDA without holding the full high-precision
        weight in VRAM.

        ``group_size`` sets the ConvRot block-Hadamard rotation width (16, 64, or 256).
        ``block_size`` optionally sets the Trellis block width in
        ``{16, 32, 64, 128, 256}`` dividing ``in``, defaulting to
        :func:`~piper_kernels.weights.trellis.resolve_block_size`. ``code_bits`` sets
        the exact payload code bits per weight (excluding the 8-bit block scale) as
        either a uniform scalar or a per-row tensor (``[out]`` for 2-D or
        ``[num_slots, out]`` for 3-D), with every value an exact rung in
        :func:`~piper_kernels.weights.trellis.supported_code_bits`.

        Optionally pass ``hessian`` (a raw unrotated second-moment matrix ``[in, in]``,
        a per-slot 3-D stack ``[num_slots, in, in]`` for 3-D weights, or a reusable
        :class:`~piper_kernels.weights.trellis.TrellisHessian`) and ``hessian_damping``
        (default ``0.1`` for raw tensors) to run Block-LDLQ error feedback with
        intra-block Schur-metric ``block_scales`` refitting and closed-form H-optimal
        ``scale`` refitting. ``act_per_tensor_scale`` is accepted on 2-D weights only.
        """
        source = hp_tensor.detach()
        validate_hp_weight(source, group_size, ndims=(2, 3))
        target_device = resolve_target_device(
            source.device,
            device,
            prefix="ConvRot Trellis",
            is_symbolic=is_fake_or_compiling((source,)),
        )
        if source.ndim == 3:
            if act_per_tensor_scale is not None:
                raise ValueError("ConvRot Trellis 3-D weights do not support act_per_tensor_scale")
        else:
            validate_activation_scale(act_per_tensor_scale, target_device, prefix="ConvRot Trellis")
        bitstreams, block_scales, scale, row_offsets, slot_offsets, resolved_block_size = (
            encode_hp_trellis(
                source,
                group_size=group_size,
                code_bits=code_bits,
                block_size=block_size,
                hessian=hessian,
                hessian_damping=hessian_damping,
                target_device=target_device,
            )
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
        use_triton = not is_fake_or_compiling((self.bitstreams,)) and runtime.supports_device(
            self.device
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

    def _dequantize_into_gpu(self, target: torch.Tensor) -> None:
        if self.ndim == 2:
            rows, in_features = int(self.shape[0]), int(self.shape[1])
            chunk_rows = min(rows, max(1, _TRELLIS_GPU_DEQUANT_SCRATCH_BYTES // in_features))
            q_buf = torch.empty((chunk_rows, in_features), device=self.device, dtype=torch.int8)
            for r0 in range(0, rows, chunk_rows):
                n = min(chunk_rows, rows - r0)
                decode_variable_rows_int8_out(
                    self.bitstreams,
                    self.block_scales[r0 : r0 + n],
                    self.row_offsets,
                    self.block_size,
                    q_buf[:n],
                    row_start=r0,
                )
                dequantize_convrot_int8_out(
                    q_buf[:n], self.scale[r0 : r0 + n], self.group_size, target[r0 : r0 + n]
                )
            return

        num_slots, rows, in_features = int(self.shape[0]), int(self.shape[1]), int(self.shape[2])
        slot_elems = rows * in_features
        if slot_elems <= _TRELLIS_GPU_DEQUANT_SCRATCH_BYTES:
            chunk_slots = min(num_slots, max(1, _TRELLIS_GPU_DEQUANT_SCRATCH_BYTES // slot_elems))
            chunk_rows = rows
        else:
            chunk_slots = 1
            chunk_rows = min(rows, max(1, _TRELLIS_GPU_DEQUANT_SCRATCH_BYTES // in_features))
        q_buf = torch.empty(
            (chunk_slots, chunk_rows, in_features), device=self.device, dtype=torch.int8
        )
        for s0 in range(0, num_slots, chunk_slots):
            ns = min(chunk_slots, num_slots - s0)
            bs_arg = self.bitstreams[s0 : s0 + ns] if self.row_offsets is None else self.bitstreams
            ro_arg = None if self.row_offsets is None else self.row_offsets[s0 : s0 + ns]
            so_arg = None if self.slot_offsets is None else self.slot_offsets[s0 : s0 + ns]
            for r0 in range(0, rows, chunk_rows):
                n = min(chunk_rows, rows - r0)
                q_slice = q_buf[:ns, :n, :]
                decode_slots_int8_out(
                    bs_arg,
                    self.block_scales[s0 : s0 + ns, r0 : r0 + n],
                    q_slice,
                    block_size=self.block_size,
                    row_offsets=ro_arg,
                    slot_offsets=so_arg,
                    row_start=r0,
                )
                dequantize_convrot_int8_out(
                    q_slice,
                    self.scale[s0 : s0 + ns, r0 : r0 + n],
                    self.group_size,
                    target[s0 : s0 + ns, r0 : r0 + n],
                )

    def _decode_reference_slice(
        self,
        r0: int | None = None,
        r1: int | None = None,
        *,
        slot: int | None = None,
    ) -> torch.Tensor:
        if r0 is None:
            bscales = self.block_scales if slot is None else self.block_scales[slot]
            if self.row_offsets is None:
                bs = self.bitstreams if slot is None else self.bitstreams[slot]
                return decode_variable_rows_reference(bs, bscales, None, self.block_size)
            row_indices = None
        else:
            assert r1 is not None
            bscales = self.block_scales[r0:r1] if slot is None else self.block_scales[slot, r0:r1]
            if self.row_offsets is None:
                bs = self.bitstreams[r0:r1] if slot is None else self.bitstreams[slot, r0:r1]
                return decode_variable_rows_reference(bs, bscales, None, self.block_size)
            row_indices = torch.arange(r0, r1, dtype=torch.int64, device=self.device)
        row_offsets = self.row_offsets if slot is None else self.row_offsets[slot]
        base_offset = None if slot is None else cast(torch.Tensor, self.slot_offsets)[slot]
        return decode_variable_rows_reference(
            self.bitstreams,
            bscales,
            row_offsets,
            self.block_size,
            base_offset=base_offset,
            row_indices=row_indices,
        )

    def _dequantize_into_reference(self, target: torch.Tensor) -> None:
        if is_fake_or_compiling((self.bitstreams, target)):
            if self.ndim == 3 and self.row_offsets is None:
                bpb = self._uniform_bpb
                assert bpb is not None
                values = decode_reference(
                    self.bitstreams.unflatten(-1, (int(self.block_scales.shape[2]), bpb)),
                    self.block_scales,
                    TrellisLayout.from_storage(self.block_size, bpb),
                ).flatten(-2)
            elif self.ndim == 3:
                values = torch.stack(
                    [self._decode_reference_slice(slot=s) for s in range(int(self.shape[0]))],
                    dim=0,
                )
            else:
                values = self._decode_reference_slice()
            dequantize_weight_into(values, self.scale, self.group_size, target)
            return

        rows, in_features = int(self.shape[-2]), int(self.shape[-1])
        chunk_rows = min(rows, max(1, _TRELLIS_CPU_DEQUANT_CHUNK_ELEMENTS // in_features))
        slots: Sequence[int | None] = (None,) if self.ndim == 2 else range(int(self.shape[0]))
        for slot in slots:
            scale_s = self.scale if slot is None else self.scale[slot]
            target_s = target if slot is None else target[slot]
            for r0 in range(0, rows, chunk_rows):
                r1 = min(rows, r0 + chunk_rows)
                q_chunk = (
                    self._decode_reference_slice(slot=slot)
                    if (r0 == 0 and r1 == rows)
                    else self._decode_reference_slice(r0, r1, slot=slot)
                )
                dequantize_weight_into(q_chunk, scale_s[r0:r1], self.group_size, target_s[r0:r1])

    def _transcode_into_dense(self, target: torch.Tensor) -> None:
        if is_fake_or_compiling((self.bitstreams, target)):
            self._dequantize_into_reference(target)
            return
        if self.device.type == "cuda":
            if not runtime.supports_device(self.device):
                raise ValueError(
                    "ConvRot Trellis GPU dequantization requires a supported Triton accelerator, "
                    f"got {self.device}"
                )
            self._dequantize_into_gpu(target)
            return
        self._dequantize_into_reference(target)

    def _validate_storage_for_export(self) -> None:
        require_untransposed(self, "storage export")
        if self.ndim == 3:
            self._validate_3d_storage()
            return
        self._validate_2d_storage()

    def _convrot_prepare_spec(self, *, operator: str) -> tuple[int, torch.Tensor | None]:
        self._validate_storage_for_export()
        reject_autograd(
            self,
            self.scale,
            self.block_scales,
            operator=operator,
        )
        return int(self.group_size), None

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

        Uniform weights (``row_offsets is None``) are validated in O(1) from their
        storage shapes and expect empty ``cpu_slots``.
        """
        validate_trellis_cpu_slots(self, cpu_slots)

    def row_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> StoragePlan:
        """Return contiguous spans for Trellis rows ``[start, end)``."""
        return plan_trellis_row_slice(self, start, end, cpu_slots=cpu_slots)

    def col_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> StoragePlan:
        """Return per-slot spans for Trellis columns ``[start, end)``."""
        return plan_trellis_col_slice(self, start, end, cpu_slots=cpu_slots)

    def _slot_slice_plans(
        self,
        indices: Sequence[int],
        *,
        exported: Mapping[str, torch.Tensor],
        cpu_slots: Mapping[str, torch.Tensor] | None,
        metadata: Mapping[str, object],
    ) -> tuple[StoragePlan, ...]:
        return plan_trellis_slot_slices(
            self,
            indices,
            exported=exported,
            cpu_slots=cpu_slots,
            metadata=metadata,
        )

    def _align_storage_layout(self, target: QuantizedWeight) -> Self:
        assert isinstance(target, ConvRotTrellisTensor)
        return align_trellis_storage_layout(self, target)

    def _align_storage_layout_plan(self, target: QuantizedWeight) -> StoragePlan | None:
        assert isinstance(target, ConvRotTrellisTensor)
        return plan_align_trellis_storage_layout(self, target)

    def _empty_active_target(
        self,
        target_type: type[torch.Tensor],
        *,
        device: torch.device,
    ) -> torch.Tensor:
        assert target_type is ConvRotInt8Tensor
        self._require_matrix("INT8 transcode")
        rows, in_features = self.shape[0], self.shape[1]
        qdata = torch.empty((rows, in_features), dtype=torch.int8, device=device)
        scale = torch.empty((rows, 1), dtype=torch.float32, device=device)
        act_scale = (
            None
            if self.act_per_tensor_scale is None
            else torch.empty((), dtype=torch.float32, device=device)
        )
        return ConvRotInt8Tensor(
            qdata,
            scale,
            self.group_size,
            self.dtype,
            act_per_tensor_scale=act_scale,
        )

    def _validate_transcode_target_out(self, target: torch.Tensor) -> None:
        self._require_matrix("transcode")
        assert isinstance(target, ConvRotInt8Tensor)
        require_untransposed(target, "transcode")
        target._validate_storage_for_export()
        if target.group_size != self.group_size:
            raise ValueError(
                f"ConvRotTrellisTensor transcode out group_size mismatch: "
                f"expected {self.group_size}, got {target.group_size}"
            )
        if (self.act_per_tensor_scale is None) != (target.act_per_tensor_scale is None):
            raise ValueError(
                "ConvRotTrellisTensor transcode requires matching act_per_tensor_scale "
                "presence between source and out"
            )
        target_buffers: list[tuple[str, torch.Tensor]] = [
            ("out.qdata", target.qdata),
            ("out.scale", target.scale),
        ]
        written_buffers: list[torch.Tensor] = [target.qdata]
        if unwrap_functional(target.scale) is not unwrap_functional(self.scale):
            written_buffers.append(target.scale)
        if target.act_per_tensor_scale is not None:
            assert self.act_per_tensor_scale is not None
            target_buffers.append(("out.act_per_tensor_scale", target.act_per_tensor_scale))
            if unwrap_functional(target.act_per_tensor_scale) is not unwrap_functional(
                self.act_per_tensor_scale
            ):
                written_buffers.append(target.act_per_tensor_scale)
        validate_transcode_target(
            self,
            target,
            target_buffers=target_buffers,
            written_buffers=written_buffers,
        )

    def _transcode_into(self, target: torch.Tensor) -> None:
        if is_plain_tensor(target):
            self._transcode_into_dense(target)
            return
        self._require_matrix("transcode")
        assert isinstance(target, ConvRotInt8Tensor)
        if self._is_unmaterialized(target.qdata):
            return
        if not runtime.supports_device(self.device):
            raise ValueError(
                "ConvRot Trellis transcode requires a supported Triton accelerator; "
                f"decoding is unavailable on {self.device}"
            )
        if self.shape[0] > 0 and self.block_scales.shape[1] > 0:
            if torch.compiler.is_compiling():
                target.qdata.copy_(
                    decode_variable_rows_reference(
                        self.bitstreams,
                        self.block_scales,
                        self.row_offsets,
                        self.block_size,
                    )
                )
            else:
                decode_variable_rows_int8_out(
                    self.bitstreams,
                    self.block_scales,
                    self.row_offsets,
                    self.block_size,
                    target.qdata,
                )
        if unwrap_functional(target.scale) is not unwrap_functional(self.scale):
            target.scale.copy_(self.scale)
        if self.act_per_tensor_scale is not None:
            assert target.act_per_tensor_scale is not None
            if unwrap_functional(target.act_per_tensor_scale) is not unwrap_functional(
                self.act_per_tensor_scale
            ):
                target.act_per_tensor_scale.copy_(self.act_per_tensor_scale)

    def _shard(self, dim: int, start: int, length: int) -> Self:
        return shard_trellis_weight(self, dim, start, length)

    @classmethod
    def _merge_dim0(cls, weights: Sequence[QuantizedWeight], *, stack: bool) -> Self:
        typed = cast("Sequence[Self]", weights)
        if stack or typed[0].ndim == 3:
            return merge_trellis_slots(typed, stack=stack)
        return concat_trellis_rows(typed)

    @classmethod
    def _merge_dim0_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
        stack: bool,
    ) -> StoragePlan:
        typed = cast("Sequence[Self]", weights)
        if stack or typed[0].ndim == 3:
            return plan_merge_trellis_slots(typed, cpu_slots=cpu_slots, stack=stack)
        return plan_concat_trellis_rows(typed, cpu_slots=cpu_slots)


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
    with autocast_disabled(values.device):
        result = dequantize_weight(values, selected_scale, weight.group_size, weight.dtype)
    return result.view(*indices.shape, in_features)


__all__ = ["ConvRotTrellisTensor"]
