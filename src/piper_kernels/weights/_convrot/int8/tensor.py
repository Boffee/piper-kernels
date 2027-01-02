"""Rotated INT8 W8A8 tensor subclass."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Self, cast

import torch

from piper_kernels._validation import autocast_disabled, is_fake_or_compiling, reject_autograd
from piper_kernels.weights._convrot._quantization import (
    dequantize_weight,
    dequantize_weight_into,
    re_rotate_int8_chunk_fp32,
)
from piper_kernels.weights._convrot._rotation import rotate_groups
from piper_kernels.weights._convrot.int8._quantization import quantize_weight
from piper_kernels.weights._convrot.int8.validation import validate_storage
from piper_kernels.weights._convrot.validation import (
    merge_act_per_tensor_scales,
    resolve_target_device,
    validate_activation_scale,
    validate_group_size,
    validate_hp_weight,
)
from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._matmul import register_matrix_ops
from piper_kernels.weights._storage import (
    FULL_CHUNK,
    RowChunk,
    SlotGrid,
    StoragePlan,
    WeightCapabilities,
    canonicalize_slot_storage,
    merge_dense_slots_dim0,
    plan_dense_merge_dim0,
    require_untransposed,
    select_slot_rows,
)
from piper_kernels.weights._update import UpdatableWeightMixin, register_update_ops
from piper_kernels.weights._views import register_view_ops

from . import _update


class ConvRotInt8Tensor(UpdatableWeightMixin, QuantizedWeight):  # pyright: ignore[reportIncompatibleMethodOverride]
    """INT8 rotated weight with per-output scale and logical floating dtype.

    Use :meth:`from_quantized` for existing quantized storage, :meth:`from_storage`
    to wrap caller-owned buffers (including outer-strided 3-D byte-slab views)
    zero-copy, or :meth:`from_hp` to rotate and quantize a floating-point weight
    or any untransposed :class:`~piper_kernels.weights.QuantizedWeight`.
    Linear weights are 2-D
    ``[out, in]``; stacked slot weights are 3-D ``[num_slots, out, in]`` (accepting
    arbitrary non-overlapping outer ``stride(0)``); causal 3x3x3 convolution
    weights have logical shape ``[out, in, 3, 3, 3]`` and packed shape
    ``[out, 3, 3, 3, in]``. All layouts use one scale per output channel.

    Convolution execution requires a finite positive FP32 scalar tensor in
    ``act_per_tensor_scale``, on the weight device (calibrated after activation
    and rotation; finite-positive values are a caller precondition, not host-scanned).
    It is checkpoint storage, moved and serialized with the weight. Linear execution
    uses this scale when present, or dynamic per-row scaling when it is None. 3-D
    stacked weights use dynamic per-row scaling only and reject ``act_per_tensor_scale``.

    2-D weights also serve as row-only ``F.embedding`` tables on CPU (including
    ``mmap``) and GPU, and support inference-only GPU in-place ``add_`` / ``addmm_``
    updates (overwriting ``qdata`` and ``scale`` in place—clone first if storage is
    shared; repeated merges are lossy; pass uint64 ``rounding_seed`` for reproducible
    stochastic rounding).
    """

    format_id: ClassVar[str] = "convrot_int8"
    _format_name: ClassVar[str] = "ConvRot INT8"
    _update_format_name: ClassVar[str] = "ConvRot"

    tensor_data_names: ClassVar[tuple[str, ...]] = ("qdata", "scale")
    tensor_attribute_names: ClassVar[tuple[str, ...]] = ("group_size", "dtype")
    optional_tensor_data_names: ClassVar[tuple[str, ...]] = ("act_per_tensor_scale",)
    act_per_tensor_scale: torch.Tensor | None = None
    optional_tensor_attribute_names: ClassVar[tuple[str, ...]] = ("transposed",)
    _transcode_targets: ClassVar[tuple[type[torch.Tensor], ...]] = (torch.Tensor,)
    transposed: bool = False

    def __new__(
        cls,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        group_size: int,
        dtype: torch.dtype = torch.bfloat16,
        act_per_tensor_scale: torch.Tensor | None = None,
        transposed: bool = False,
    ) -> ConvRotInt8Tensor:
        validate_storage(qdata, scale, group_size, dtype)
        if qdata.ndim == 3 and act_per_tensor_scale is not None:
            raise ValueError("ConvRot INT8 3-D weights do not support act_per_tensor_scale")
        validate_activation_scale(act_per_tensor_scale, qdata.device)
        shape = (
            (qdata.shape[0], qdata.shape[4], *qdata.shape[1:4]) if qdata.ndim == 5 else qdata.shape
        )
        return cls._make_wrapper(shape, device=qdata.device, dtype=dtype, transposed=transposed)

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

    @classmethod
    def from_quantized(
        cls,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        *,
        group_size: int,
        logical_dtype: torch.dtype = torch.bfloat16,
        act_per_tensor_scale: torch.Tensor | None = None,
    ) -> ConvRotInt8Tensor:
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
            return cls(
                canonicalize_slot_storage(qdata, stacked=True),
                canonicalize_slot_storage(canonical_scale, stacked=True),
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
        device: torch.device | str | None = None,
    ) -> ConvRotInt8Tensor:
        """Rotate and quantize a dense float or ``QuantizedWeight`` into ConvRot INT8 storage.

        Accepts a floating-point tensor or any untransposed ``QuantizedWeight`` (2-D, 3-D,
        or 5-D ConvRot INT8). Pass ``device`` to stream chunks directly onto a target device
        (for example, quantizing a CPU or mmap-backed weight onto CUDA without materializing
        a full high-precision copy). Defaults to ``hp_tensor.device``.

        ConvRot sources with matching ``group_size`` re-quantize directly in rotated space
        without inverse/forward Hadamard round-trips. ``act_per_tensor_scale`` is never
        inherited from a source ConvRot weight; pass it explicitly if needed. Non-finite
        values or scales raise ``ValueError`` (skipped under ``torch.compile`` / ``FakeTensor``).
        """
        source = hp_tensor.detach()
        validate_hp_weight(source, group_size, ndims=(2, 3, 5))
        if source.ndim == 3 and act_per_tensor_scale is not None:
            raise ValueError("ConvRot INT8 3-D weights do not support act_per_tensor_scale")
        is_symbolic = is_fake_or_compiling((source,))
        target_device = resolve_target_device(
            source.device, device, prefix="ConvRot INT8", is_symbolic=is_symbolic
        )
        validate_activation_scale(act_per_tensor_scale, target_device, prefix="ConvRot INT8")
        qdata, scale = quantize_weight(
            source, group_size, target_device=target_device, is_symbolic=is_symbolic
        )
        return cls(qdata, scale, group_size, source.dtype, act_per_tensor_scale)

    def _transcode_into(self, target: torch.Tensor) -> None:
        dequantize_weight_into(self.qdata, self.scale, self.group_size, target)

    def _rotated_chunk_fp32(
        self,
        chunk: RowChunk = FULL_CHUNK,
        *,
        group_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if self.ndim == 5:
            q_c = self.qdata if chunk.row_slice is None else self.qdata[chunk.row_slice]
            s_c = self.scale if chunk.row_slice is None else self.scale[chunk.row_slice]
            if q_c.device != device:
                q_c = q_c.to(device=device)
            if s_c.device != device:
                s_c = s_c.to(device=device)
            with autocast_disabled(device):
                rot = q_c.to(torch.float32) * s_c.view(-1, 1, 1, 1, 1)
                if self.group_size == group_size:
                    return rot
                return rotate_groups(
                    rotate_groups(rot, self.group_size, dtype=torch.float32),
                    group_size,
                    dtype=torch.float32,
                )
        is_stacked = self.ndim == 3
        q3 = select_slot_rows(self.qdata, chunk, is_stacked=is_stacked, device=device)
        s3 = select_slot_rows(self.scale, chunk, is_stacked=is_stacked, device=device)
        return re_rotate_int8_chunk_fp32(
            q3, s3, src_group_size=self.group_size, dst_group_size=group_size
        )

    def _validate_storage_for_export(self) -> None:
        require_untransposed(self, "storage export")
        validate_storage(self.qdata, self.scale, self.group_size, self.dtype)
        if self.ndim == 3 and self.act_per_tensor_scale is not None:
            raise ValueError("ConvRot INT8 3-D weights do not support act_per_tensor_scale")
        validate_activation_scale(self.act_per_tensor_scale, self.device)

    def _convrot_prepare_spec(self, *, operator: str) -> tuple[int, torch.Tensor | None]:
        self._validate_storage_for_export()
        reject_autograd(
            self,
            self.scale,
            self.act_per_tensor_scale,
            operator=operator,
        )
        return int(self.group_size), self.act_per_tensor_scale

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

    def _slot_grid(self) -> SlotGrid:
        axes: dict[str, tuple[int | None, int | None]] = {"qdata": (1, 1), "scale": (1, None)}
        if self.act_per_tensor_scale is not None:
            axes["act_per_tensor_scale"] = (None, None)
        return SlotGrid(axes, col_align=self.group_size, col_align_label="rotation group size")

    def _unsqueeze_slot(self) -> Self:
        if self.act_per_tensor_scale is not None:
            raise ValueError("ConvRot INT8 3-D weights do not support act_per_tensor_scale")
        return super()._unsqueeze_slot()

    @classmethod
    def _merge_dim0(cls, weights: Sequence[QuantizedWeight], *, stack: bool) -> Self:
        typed = cast("Sequence[ConvRotInt8Tensor]", weights)
        if stack and any(w.act_per_tensor_scale is not None for w in typed):
            raise ValueError("ConvRot INT8 3-D weights do not support act_per_tensor_scale")
        _, metadata = typed[0].__tensor_flatten__()
        tensors = merge_dense_slots_dim0(typed, cls.tensor_data_names, stack=stack)
        if not stack:
            act_scale = merge_act_per_tensor_scales(
                [w.act_per_tensor_scale for w in typed], prefix=cls.__name__
            )
            if act_scale is not None:
                tensors["act_per_tensor_scale"] = act_scale
        return cls.__tensor_unflatten__(tensors, metadata, None, None)

    @classmethod
    def _merge_dim0_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
        stack: bool,
    ) -> StoragePlan:
        typed = cast("Sequence[ConvRotInt8Tensor]", weights)
        if stack and any(w.act_per_tensor_scale is not None for w in typed):
            raise ValueError("ConvRot INT8 3-D weights do not support act_per_tensor_scale")
        act_scale = (
            None
            if stack
            else merge_act_per_tensor_scales(
                [w.act_per_tensor_scale for w in typed], prefix=cls.__name__, clone=False
            )
        )
        return plan_dense_merge_dim0(
            typed,
            cls.tensor_data_names,
            cpu_slots=cpu_slots,
            stack=stack,
            extra_slots={"act_per_tensor_scale": None} if act_scale is not None else None,
        )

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
