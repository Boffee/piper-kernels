"""Rotated INT8 W8A8 tensor subclass."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Self, cast

import torch

from piper_kernels.weights._convrot._quantization import (
    dequantize_weight,
    merge_act_per_tensor_scales,
    validate_activation_scale,
)
from piper_kernels.weights._convrot._rotation import validate_group_size
from piper_kernels.weights._convrot.int8._quantization import (
    quantize_weight,
    validate_storage,
)
from piper_kernels.weights._dispatch import (
    ConcatSlotSpan,
    QuantizedWeight,
    SliceSpan,
    SlotSpan,
    StoragePlan,
    StorageSlotSpec,
    WeightCapabilities,
    fixed_slot_slice_plans,
    is_slot_contiguous,
    require_untransposed,
    strided_2d_slot_span,
    validate_col_slice_bounds,
    validate_cpu_slot_mapping,
    validate_row_slice_bounds,
)
from piper_kernels.weights._matmul import register_matrix_ops
from piper_kernels.weights._update import UpdatableWeightMixin, register_update_ops
from piper_kernels.weights._views import register_view_ops

from . import _update


class ConvRotInt8Tensor(UpdatableWeightMixin, QuantizedWeight):  # pyright: ignore[reportIncompatibleMethodOverride]
    """INT8 rotated weight with per-output scale and logical floating dtype.

    Use :meth:`from_quantized` for existing quantized storage, :meth:`from_storage`
    to wrap caller-owned buffers (including outer-strided 3-D byte-slab views)
    zero-copy, or :meth:`from_hp` to rotate and quantize a floating-point weight.
    Linear weights are 2-D
    ``[out, in]``; stacked slot weights are 3-D ``[num_slots, out, in]`` (accepting
    arbitrary non-overlapping outer ``stride(0)``); causal 3x3x3 convolution
    weights have logical shape ``[out, in, 3, 3, 3]`` and packed shape
    ``[out, 3, 3, 3, in]``. All layouts use one scale per output channel.

    Convolution execution requires a finite positive FP32 scalar tensor in
    ``act_per_tensor_scale``, on the weight device. It is checkpoint storage,
    moved and serialized with the weight. Linear execution uses this scale when
    present, or dynamic per-row scaling when it is None. 3-D stacked weights use
    dynamic per-row scaling only and reject ``act_per_tensor_scale``.
    """

    format_id: ClassVar[str] = "convrot_int8"
    _format_name: ClassVar[str] = "ConvRot INT8"
    _update_format_name: ClassVar[str] = "ConvRot"

    tensor_data_names: ClassVar[tuple[str, ...]] = ("qdata", "scale")
    tensor_attribute_names: ClassVar[tuple[str, ...]] = ("group_size", "dtype")
    optional_tensor_data_names: ClassVar[tuple[str, ...]] = ("act_per_tensor_scale",)
    act_per_tensor_scale: torch.Tensor | None = None
    optional_tensor_attribute_names: ClassVar[tuple[str, ...]] = ("transposed",)
    transposed: bool = False

    def __new__(
        cls,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        group_size: int,
        dtype: torch.dtype = torch.bfloat16,
        act_per_tensor_scale: torch.Tensor | None = None,
        transposed: bool = False,
    ) -> "ConvRotInt8Tensor":
        validate_storage(qdata, scale, group_size, dtype)
        if qdata.ndim == 3 and act_per_tensor_scale is not None:
            raise ValueError("ConvRot INT8 3-D weights do not support act_per_tensor_scale")
        validate_activation_scale(act_per_tensor_scale, qdata.device)
        if type(transposed) is not bool:
            raise TypeError("ConvRot INT8 transposed must be bool")
        if qdata.ndim != 2 and transposed:
            raise NotImplementedError("ConvRot INT8 transpose requires a 2-D weight")
        shape = (
            (qdata.shape[0], qdata.shape[4], *qdata.shape[1:4]) if qdata.ndim == 5 else qdata.shape
        )
        return torch.Tensor._make_wrapper_subclass(
            cls,
            shape[::-1] if transposed else shape,
            strides=(1, max(1, qdata.shape[1])) if transposed else None,
            device=qdata.device,
            dtype=dtype,
            requires_grad=False,
        )

    def __init__(
        self,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        group_size: int,
        dtype: torch.dtype = torch.bfloat16,
        act_per_tensor_scale: torch.Tensor | None = None,
        transposed: bool = False,
    ) -> None:
        super().__init__()
        if self.dtype is not dtype:
            raise RuntimeError(f"ConvRot wrapper dtype mismatch: {self.dtype} != {dtype}")
        self.qdata = qdata
        self.scale = scale
        self.group_size = validate_group_size(group_size)
        self.act_per_tensor_scale = act_per_tensor_scale
        self.transposed = transposed

    def _transpose(self) -> Self:
        """Reverse the logical axes while retaining canonical rowwise storage."""
        self._require_matrix("transpose")
        return type(self)(
            self.qdata,
            self.scale,
            self.group_size,
            self.dtype,
            self.act_per_tensor_scale,
            not self.transposed,
        )

    @classmethod
    def from_quantized(
        cls,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        *,
        group_size: int,
        logical_dtype: torch.dtype = torch.bfloat16,
        act_per_tensor_scale: torch.Tensor | None = None,
    ) -> "ConvRotInt8Tensor":
        """Build a weight from quantized storage and canonicalize its layout.

        ``qdata`` contains the rotated INT8 weight and ``scale`` contains one
        float32 value per output channel. A flat scale or a trailing-1 scale is
        accepted for 2-D, 3-D, and 5-D weights. ``logical_dtype`` controls the
        wrapper's floating dtype and default dequantization dtype. Slot-contiguous
        3-D storage (including interleaved 1-DMA slab views) and contiguous
        2-D/5-D storage are reused without copying; non-contiguous storage is
        canonicalized.
        """
        if qdata.ndim == 3:
            num_slots, out_features = qdata.shape[0], qdata.shape[1]
            valid_scale_shapes = ((num_slots, out_features), (num_slots, out_features, 1))
            if tuple(scale.shape) not in valid_scale_shapes:
                raise ValueError(
                    "ConvRot INT8 3-D from_quantized scale must have shape "
                    f"{(num_slots, out_features)} or {(num_slots, out_features, 1)}, "
                    f"got {tuple(scale.shape)}"
                )
            canonical_scale = scale.unsqueeze(2) if scale.ndim == 2 else scale
            canonical_qdata = qdata if is_slot_contiguous(qdata) else qdata.contiguous()
            canonical_scale = (
                canonical_scale
                if is_slot_contiguous(canonical_scale)
                else canonical_scale.contiguous()
            )
            return cls(
                canonical_qdata,
                canonical_scale,
                group_size,
                logical_dtype,
                act_per_tensor_scale,
            )
        if qdata.ndim in (2, 5):
            out_features = qdata.shape[0]
            valid_scale_shapes = ((out_features,), (out_features, 1))
            if tuple(scale.shape) not in valid_scale_shapes:
                raise ValueError(
                    "ConvRot INT8 from_quantized scale must have shape "
                    f"({out_features},) or ({out_features}, 1), got {tuple(scale.shape)}"
                )
        return cls(
            qdata.contiguous(),
            (scale.view(-1, 1) if scale.ndim == 1 else scale).contiguous(),
            group_size,
            logical_dtype,
            act_per_tensor_scale,
        )

    @classmethod
    def from_hp(
        cls,
        hp_tensor: torch.Tensor,
        *,
        group_size: int,
        act_per_tensor_scale: torch.Tensor | None = None,
    ) -> "ConvRotInt8Tensor":
        """Rotate and quantize a high-precision weight into ConvRot INT8 storage."""
        source = hp_tensor.detach()
        if source.ndim == 3 and act_per_tensor_scale is not None:
            raise ValueError("ConvRot INT8 3-D weights do not support act_per_tensor_scale")
        qdata, scale = quantize_weight(source, group_size)
        return cls(qdata, scale, group_size, source.dtype, act_per_tensor_scale)

    def dequantize(self, output_dtype: torch.dtype | None = None) -> torch.Tensor:
        """Recover the logical weight in the unrotated basis and requested dtype."""
        validate_storage(self.qdata, self.scale, self.group_size, self.dtype)
        if output_dtype is None:
            output_dtype = self.dtype
        result = dequantize_weight(self.qdata, self.scale, self.group_size, output_dtype)
        return result.t() if self.transposed else result

    def _validate_storage_for_export(self) -> None:
        require_untransposed(self, "storage export")
        validate_storage(self.qdata, self.scale, self.group_size, self.dtype)
        if self.ndim == 3 and self.act_per_tensor_scale is not None:
            raise ValueError("ConvRot INT8 3-D weights do not support act_per_tensor_scale")
        validate_activation_scale(self.act_per_tensor_scale, self.device)

    @property
    def capabilities(self) -> WeightCapabilities:
        """Return meta-safe layout capabilities for this ConvRot INT8 weight."""
        if self.transposed:
            return WeightCapabilities(direct_execution=False)
        if self.ndim == 2:
            return WeightCapabilities(
                direct_execution=True,
                addmm_update=True,
                add_update=True,
                column_sharding=True,
            )
        if self.ndim == 3:
            return WeightCapabilities(direct_execution=True)
        if self.ndim == 5:
            return WeightCapabilities(
                direct_execution=(
                    self.act_per_tensor_scale is not None
                    and self.dtype in (torch.float16, torch.float32)
                ),
            )
        return WeightCapabilities(direct_execution=False)

    def row_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> StoragePlan:
        """Return contiguous ``qdata`` and ``scale`` spans for logical rows ``[start, end)``."""
        _, cols, _, metadata = validate_row_slice_bounds(self, start, end, cpu_slots=cpu_slots)
        length = end - start
        slots: dict[str, StorageSlotSpec] = {
            "qdata": SlotSpan(start * cols, (length, cols)),
            "scale": SlotSpan(start, (length, 1)),
        }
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
        """Return ``qdata`` and shared ``scale`` spans for input columns ``[start, end)``."""
        rows, cols, _, metadata = validate_col_slice_bounds(
            self,
            start,
            end,
            alignment=self.group_size,
            cpu_slots=cpu_slots,
        )
        length = end - start
        slots: dict[str, StorageSlotSpec] = {
            "qdata": strided_2d_slot_span(rows, cols, start, end, shape=(rows, length)),
            "scale": None,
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
        validate_cpu_slot_mapping(
            self, {} if cpu_slots is None else cpu_slots, operation="slot_slice_plans"
        )
        return fixed_slot_slice_plans(exported, metadata, indices)

    def _check_align_storage_layout(self, target: QuantizedWeight, *, operation: str) -> None:
        assert isinstance(target, ConvRotInt8Tensor)
        if self.ndim != target.ndim and {self.ndim, target.ndim} != {2, 3}:
            raise ValueError(
                f"ConvRotInt8Tensor {operation} cannot align {self.ndim}-D weight "
                f"to {target.ndim}-D target"
            )
        if (self.act_per_tensor_scale is None) != (target.act_per_tensor_scale is None):
            raise ValueError(
                f"ConvRotInt8Tensor {operation} requires matching act_per_tensor_scale "
                "presence between weight and target"
            )

    def _align_storage_layout(self, target: QuantizedWeight) -> Self:
        self._check_align_storage_layout(target, operation="align_storage_layout")
        return self

    def _align_storage_layout_plan(self, target: QuantizedWeight) -> StoragePlan | None:
        self._check_align_storage_layout(target, operation="align_storage_layout_plan")
        return None

    def _unsqueeze_slot(self) -> Self:
        if self.act_per_tensor_scale is not None:
            raise ValueError("ConvRot INT8 3-D weights do not support act_per_tensor_scale")
        return type(self)(
            self.qdata.unsqueeze(0),
            self.scale.unsqueeze(0),
            self.group_size,
            self.dtype,
        )

    def _shard(self, dim: int, start: int, length: int) -> Self:
        if dim == 1 and (start % self.group_size or length % self.group_size):
            raise ValueError(
                f"input-channel shards must align to rotation group size {self.group_size}"
            )
        scale = self.scale.narrow(0, start, length) if dim == 0 else self.scale
        qdata = self.qdata.narrow(dim, start, length)
        names, metadata = self.__tensor_flatten__()
        tensors = {name: getattr(self, name) for name in names}
        tensors.update(qdata=qdata, scale=scale)
        tensors = {
            name: value.clone(memory_format=torch.contiguous_format)
            for name, value in tensors.items()
        }
        return type(self).__tensor_unflatten__(tensors, metadata, None, None)

    @classmethod
    def _concat_rows(cls, weights: Sequence[QuantizedWeight]) -> Self:
        typed = cast("Sequence[ConvRotInt8Tensor]", weights)
        _, metadata = typed[0].__tensor_flatten__()
        if len(typed) == 1:
            qdata = typed[0].qdata.clone(memory_format=torch.contiguous_format)
            scale = typed[0].scale.clone(memory_format=torch.contiguous_format)
        else:
            qdata = torch.cat([w.qdata for w in typed], dim=0)
            scale = torch.cat([w.scale for w in typed], dim=0)
        tensors: dict[str, torch.Tensor] = {"qdata": qdata, "scale": scale}
        act_scale = merge_act_per_tensor_scales(
            [w.act_per_tensor_scale for w in typed], prefix=cls.__name__
        )
        if act_scale is not None:
            tensors["act_per_tensor_scale"] = act_scale
        return cls.__tensor_unflatten__(tensors, metadata, None, None)

    @classmethod
    def _concat_slots(cls, weights: Sequence[QuantizedWeight]) -> Self:
        return cls._concat_rows(weights)

    @classmethod
    def _stack_slots(cls, weights: Sequence[QuantizedWeight]) -> Self:
        typed = cast("Sequence[ConvRotInt8Tensor]", weights)
        if any(w.act_per_tensor_scale is not None for w in typed):
            raise ValueError("ConvRot INT8 3-D weights do not support act_per_tensor_scale")
        qdata = torch.stack([w.qdata for w in typed], dim=0)
        scale = torch.stack([w.scale for w in typed], dim=0)
        return cls(qdata, scale, typed[0].group_size, typed[0].dtype)

    @classmethod
    def _cat_rows_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
    ) -> StoragePlan:
        typed = cast("Sequence[ConvRotInt8Tensor]", weights)
        for idx, weight in enumerate(typed):
            cs = None if cpu_slots is None else cpu_slots[idx]
            validate_cpu_slot_mapping(weight, {} if cs is None else cs, operation="cat_plan")
        act_scale = merge_act_per_tensor_scales(
            [w.act_per_tensor_scale for w in typed], prefix=cls.__name__, clone=False
        )
        total_dim0 = sum(int(w.shape[0]) for w in typed)
        parts: tuple[tuple[int, SliceSpan], ...] = tuple((i, None) for i in range(len(typed)))
        first = typed[0]
        slots: dict[str, StorageSlotSpec] = {
            "qdata": ConcatSlotSpan(parts, (total_dim0, *(int(d) for d in first.qdata.shape[1:]))),
            "scale": ConcatSlotSpan(parts, (total_dim0, *(int(d) for d in first.scale.shape[1:]))),
        }
        if act_scale is not None:
            slots["act_per_tensor_scale"] = None
        return StoragePlan(slots=slots, metadata=first._export_metadata())

    @classmethod
    def _cat_slots_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
    ) -> StoragePlan:
        return cls._cat_rows_plan(weights, cpu_slots=cpu_slots)

    @classmethod
    def _stack_slots_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
    ) -> StoragePlan:
        typed = cast("Sequence[ConvRotInt8Tensor]", weights)
        if any(w.act_per_tensor_scale is not None for w in typed):
            raise ValueError("ConvRot INT8 3-D weights do not support act_per_tensor_scale")
        for idx, weight in enumerate(typed):
            cs = None if cpu_slots is None else cpu_slots[idx]
            validate_cpu_slot_mapping(weight, {} if cs is None else cs, operation="stack_plan")
        first = typed[0]
        num_slots = len(typed)
        q_inner = tuple(int(d) for d in first.qdata.shape)
        s_inner = tuple(int(d) for d in first.scale.shape)
        q_parts: tuple[tuple[int, SliceSpan], ...] = tuple(
            (i, SlotSpan(0, (1, *q_inner))) for i in range(num_slots)
        )
        s_parts: tuple[tuple[int, SliceSpan], ...] = tuple(
            (i, SlotSpan(0, (1, *s_inner))) for i in range(num_slots)
        )
        slots: dict[str, StorageSlotSpec] = {
            "qdata": ConcatSlotSpan(q_parts, (num_slots, *q_inner)),
            "scale": ConcatSlotSpan(s_parts, (num_slots, *s_inner)),
        }
        return StoragePlan(slots=slots, metadata=first._export_metadata())

    def _require_matrix(self, operation: str) -> None:
        if self.ndim != 2:
            raise NotImplementedError(f"ConvRot INT8 {operation} requires a 2-D weight")

    def _update_target(self, operation: str) -> tuple[Any, tuple[object, ...]]:
        self._require_matrix(operation)
        return _update, (self.qdata, self.scale, self.dtype, self.group_size)

    def _stable_hash_for_caching(self) -> str:
        """Return a metadata fingerprint for AOTAutograd's cross-process cache."""
        if self.act_per_tensor_scale is not None:
            # AOT's wrapper cache key omits aliases between inner tensors of different
            # weights. Reusing a graph traced with a shared input scale can silently
            # substitute that scale for an independent one. Keep Dynamo/Inductor
            # compilation and runtime graph reuse, but bypass this unsafe outer cache.
            from torch._functorch._aot_autograd.autograd_cache import (  # noqa: PLC0415
                BypassAOTAutogradCache,
            )

            raise BypassAOTAutogradCache(
                "ConvRot INT8 static input scales may alias across weights"
            )
        return self._stable_cache_key()


register_view_ops(ConvRotInt8Tensor)
register_matrix_ops(ConvRotInt8Tensor)
register_update_ops(ConvRotInt8Tensor, format_name=ConvRotInt8Tensor._update_format_name)


@ConvRotInt8Tensor.implements(torch.ops.aten.embedding.default)
def _embedding_dispatch(
    _func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    _kwargs: dict[str, Any],
) -> torch.Tensor:
    """Dequantize only the looked-up rows, never the whole table.

    The remaining arguments (``padding_idx``, ``scale_grad_by_freq``, ``sparse``) affect
    only gradients, which frozen quantized weights do not have.
    """
    weight, indices = args[0], args[1]
    assert isinstance(weight, ConvRotInt8Tensor)
    weight._require_matrix("embedding")
    require_untransposed(weight, "embedding")
    rows = indices.reshape(-1)
    values = dequantize_weight(
        weight.qdata.index_select(0, rows),
        weight.scale.index_select(0, rows),
        weight.group_size,
        weight.dtype,
    )
    return values.view(*indices.shape, weight.shape[1])
