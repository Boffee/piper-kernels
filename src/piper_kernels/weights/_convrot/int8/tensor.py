"""Rotated INT8 W8A8 tensor subclass."""

from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Self

import torch

from piper_kernels.weights._convrot._rotation import validate_group_size
from piper_kernels.weights._convrot.int8._quantization import (
    dequantize_weight,
    quantize_weight,
    validate_activation_scale,
    validate_storage,
)
from piper_kernels.weights._dispatch import (
    ColSlicePlan,
    ColSliceSlot,
    QuantizedWeight,
    RowSlicePlan,
    SlotSpan,
    WeightCapabilities,
    require_untransposed,
    strided_2d_slot_span,
    validate_col_slice_bounds,
    validate_row_slice_bounds,
)
from piper_kernels.weights._matmul import register_matrix_ops
from piper_kernels.weights._update import UpdatableWeightMixin, register_update_ops
from piper_kernels.weights._views import register_view_ops

from . import _update


class ConvRotInt8Tensor(UpdatableWeightMixin, QuantizedWeight):  # pyright: ignore[reportIncompatibleMethodOverride]
    """INT8 rotated weight with per-output scale and logical floating dtype.

    Use :meth:`from_quantized` for existing quantized storage or :meth:`from_hp`
    to rotate and quantize a floating-point weight. Linear weights are 2-D;
    causal 3x3x3 convolution weights have logical shape ``[out, in, 3, 3, 3]``
    and packed shape ``[out, 3, 3, 3, in]``. Both use one scale per output.

    Convolution execution requires a finite positive FP32 scalar tensor in
    ``act_per_tensor_scale``, on the weight device. It is checkpoint storage,
    moved and serialized with the weight. Linear execution
    uses this scale when present, or dynamic per-row scaling when it is None.
    Calibrate the input after any activation and rotation for the chosen group size.
    Weight conversion and dequantization alone do not need an activation scale.
    """

    _format_name: ClassVar[str] = "ConvRot INT8"
    _update_format_name: ClassVar[str] = "ConvRot"
    _contiguous_memory_format_only: ClassVar[bool] = True
    _validates_storage_in_new: ClassVar[bool] = True

    tensor_data_names: ClassVar[list[str]] = ["qdata", "scale"]
    tensor_attribute_names: ClassVar[list[str]] = ["group_size", "dtype"]
    optional_tensor_data_names: ClassVar[list[str]] = ["act_per_tensor_scale"]
    act_per_tensor_scale: torch.Tensor | None = None
    optional_tensor_attribute_names: ClassVar[list[str]] = ["transposed"]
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
        validate_activation_scale(act_per_tensor_scale, qdata.device)
        if type(transposed) is not bool:
            raise TypeError("ConvRot INT8 transposed must be bool")
        if qdata.ndim == 5 and transposed:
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
        float32 value per output channel. A flat scale or an ``[out, 1]``
        scale is accepted. ``logical_dtype`` controls the wrapper's floating
        dtype and default dequantization dtype. Convolution qdata has shape
        ``[out, 3, 3, 3, in]``. Contiguous checkpoint storage is reused without
        copying; noncontiguous storage is canonicalized. The optional static
        activation scale is retained directly and must be finite and positive.
        """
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
    ) -> RowSlicePlan:
        """Return contiguous ``qdata`` and ``scale`` spans for logical rows ``[start, end)``."""
        _, cols, _, metadata = validate_row_slice_bounds(self, start, end, cpu_slots=cpu_slots)
        length = end - start
        slots: dict[str, SlotSpan | None] = {
            "qdata": SlotSpan(start * cols, (length, cols)),
            "scale": SlotSpan(start, (length, 1)),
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
        """Return ``qdata`` and shared ``scale`` spans for input columns ``[start, end)``."""
        rows, cols, _, metadata = validate_col_slice_bounds(
            self,
            start,
            end,
            alignment=self.group_size,
            cpu_slots=cpu_slots,
        )
        length = end - start
        slots: dict[str, ColSliceSlot] = {
            "qdata": strided_2d_slot_span(rows, cols, start, end, shape=(rows, length)),
            "scale": None,
        }
        if self.act_per_tensor_scale is not None:
            slots["act_per_tensor_scale"] = None
        return ColSlicePlan(slots=slots, metadata=metadata)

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


@ConvRotInt8Tensor.implements(torch.ops.aten.linear.default)
@ConvRotInt8Tensor.implements_torch_function(torch.nn.functional.linear)
def _linear_dispatch(
    func: Callable[..., torch.Tensor],
    types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    from piper_kernels.ops._linear.convrot.int8._functional import linear_dispatch  # noqa: PLC0415

    return linear_dispatch(func, types, args, kwargs)


@ConvRotInt8Tensor.implements(torch.ops.aten.conv3d.default)
@ConvRotInt8Tensor.implements(torch.ops.aten.conv3d.padding)
@ConvRotInt8Tensor.implements(torch.ops.aten.convolution.default)
@ConvRotInt8Tensor.implements(torch.ops.aten._convolution.default)
@ConvRotInt8Tensor.implements_torch_function(torch.nn.functional.conv3d)
def _conv3d_dispatch(
    func: Callable[..., torch.Tensor],
    types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    from piper_kernels.ops._conv3d.convrot.int8._functional import conv3d_dispatch  # noqa: PLC0415

    return conv3d_dispatch(func, types, args, kwargs)
