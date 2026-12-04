"""Offload-first quantized MoE FFN operators and expert-major weight storage."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch._guards import detect_fake_mode

from piper_kernels._triton import runtime
from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels.ops._linear._ops import PreparedInput, prepare_input
from piper_kernels.weights._convrot.int8._quantization import quantize_weight
from piper_kernels.weights.trellis import TrellisStorage
from piper_kernels.weights.trellis._layout import (
    MAX_BLOCK_SIZE,
    TrellisLayout,
    resolve_block_size,
    resolve_layout,
)

from . import _ops
from .reference import (
    MoEActivation,
    _autocast_disabled,
    is_gated_activation,
    validate_moe_activation_bounds,
)

type MoEWeightFormat = Literal["unquantized", "convrot_int8", "convrot_trellis"]

_SUPPORTED_LOGICAL_DTYPES = _ops._SUPPORTED_LOGICAL_DTYPES


@dataclass(frozen=True, slots=True)
class MoEWeights:
    """Zero-copy view of expert-major unquantized or quantized MoE weights (``[num_slots, ...]``).

    All multi-dimensional per-slot tensors accept an arbitrary non-overlapping outer
    ``stride(0)`` (contiguous within each expert slot) so interleaved per-slot slab pools
    wrap zero-copy without repacking.

    For ``"convrot_trellis"``, every weight uses 4-byte-aligned 1-D variable-row storage:
    contiguous 1-D ``qdata`` (uint8 ``[total_bytes]`` with ``total_bytes % 4 == 0``),
    required ``row_offsets`` (int32 ``[num_slots, out + 1]``), and required ``slot_offsets``
    (int64 ``[num_slots]``). Interleaved 1-DMA slab pools wrap zero-copy by passing
    ``slab.view(-1)`` for ``qdata`` with static ``slot_offsets`` alongside outer-strided
    ``block_scales``, ``scale``, and ``row_offsets`` views. Wrapping and dispatch perform no
    host readbacks: callers must ensure ``row_offsets`` starts at 0 per slot with per-row
    diffs ``row_offsets[s, r + 1] - row_offsets[s, r]`` (guard-free stored bytes per block)
    being multiples of 4 in ``[ceil(2 * block_size / 32) * 4, floor(6 * block_size / 32) * 4]``
    with each slot fitting in ``qdata.numel() - slot_offsets[s]``, and ``slot_offsets``
    entries are non-negative multiples of 4 within ``qdata.numel()``. ``block_scales`` stores
    ``uint8`` fixed-point block scales ``m_b = code & 63`` (all 256 byte values are valid).
    """

    gate_up_qdata: torch.Tensor
    gate_up_scale: torch.Tensor | None
    down_qdata: torch.Tensor
    down_scale: torch.Tensor | None
    logical_dtype: torch.dtype
    group_size: int = 0
    activation_fn: MoEActivation = "swiglu"
    up_first: bool = False
    gate_up_block_scales: torch.Tensor | None = None
    down_block_scales: torch.Tensor | None = None
    gate_up_row_offsets: torch.Tensor | None = None
    down_row_offsets: torch.Tensor | None = None
    gate_up_slot_offsets: torch.Tensor | None = None
    down_slot_offsets: torch.Tensor | None = None
    gate_up_block_size: int = 0
    down_block_size: int = 0
    gate_bound: float | None = None
    up_bound: float | None = None

    def _weight_storage(self) -> _ops._MoEWeightStorage:
        return _ops._MoEWeightStorage(
            gate_up_qdata=self.gate_up_qdata,
            gate_up_scale=self.gate_up_scale,
            down_qdata=self.down_qdata,
            down_scale=self.down_scale,
            group_size=self.group_size,
            activation_fn=self.activation_fn,
            up_first=self.up_first,
            gate_up_block_scales=self.gate_up_block_scales,
            down_block_scales=self.down_block_scales,
            gate_up_row_offsets=self.gate_up_row_offsets,
            down_row_offsets=self.down_row_offsets,
            gate_up_slot_offsets=self.gate_up_slot_offsets,
            down_slot_offsets=self.down_slot_offsets,
            gate_up_block_size=self.gate_up_block_size,
            down_block_size=self.down_block_size,
            gate_bound=self.gate_bound,
            up_bound=self.up_bound,
        )

    def __post_init__(self) -> None:
        if self.logical_dtype not in _SUPPORTED_LOGICAL_DTYPES:
            raise ValueError(
                f"MoE logical_dtype must be float16, bfloat16, or float32, got {self.logical_dtype}"
            )
        resolved_gate_bound, resolved_up_bound = validate_moe_activation_bounds(
            self.activation_fn, self.gate_bound, self.up_bound
        )
        object.__setattr__(self, "gate_bound", resolved_gate_bound)
        object.__setattr__(self, "up_bound", resolved_up_bound)
        weight_format, _, _, _, _ = _ops._validate_weight_storage(self._weight_storage())
        if weight_format == "unquantized" and self.logical_dtype is not self.gate_up_qdata.dtype:
            raise ValueError(
                f"Unquantized MoE logical_dtype {self.logical_dtype} must match weight dtype "
                f"{self.gate_up_qdata.dtype}"
            )

    @property
    def weight_format(self) -> MoEWeightFormat:
        """Return the storage format identifier."""
        if self.gate_up_block_scales is not None or self.down_block_scales is not None:
            return "convrot_trellis"
        if self.gate_up_qdata.is_floating_point():
            return "unquantized"
        return "convrot_int8"

    @property
    def num_slots(self) -> int:
        """Return the number of resident expert slots wrapped by this storage."""
        if self.down_block_scales is not None:
            return self.down_block_scales.shape[0]
        return self.down_qdata.shape[0]

    @property
    def hidden_size(self) -> int:
        """Return the logical model hidden width ``H``."""
        if self.down_block_scales is not None:
            return self.down_block_scales.shape[1]
        return self.down_qdata.shape[1]

    @property
    def intermediate_size(self) -> int:
        """Return the per-expert FFN intermediate width ``I``."""
        if self.down_block_scales is not None:
            return self.down_block_scales.shape[2] * self.down_block_size
        return self.down_qdata.shape[2]

    @property
    def device(self) -> torch.device:
        """Return the storage device shared by all tensors."""
        return self.down_qdata.device

    @classmethod
    def from_quantized(  # noqa: PLR0913 - flat storage constructor mirrors fields
        cls,
        gate_up_qdata: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_qdata: torch.Tensor,
        down_scale: torch.Tensor,
        *,
        logical_dtype: torch.dtype,
        group_size: int = 0,
        activation_fn: MoEActivation = "swiglu",
        up_first: bool = False,
        gate_up_block_scales: torch.Tensor | None = None,
        down_block_scales: torch.Tensor | None = None,
        gate_up_row_offsets: torch.Tensor | None = None,
        down_row_offsets: torch.Tensor | None = None,
        gate_up_slot_offsets: torch.Tensor | None = None,
        down_slot_offsets: torch.Tensor | None = None,
        gate_up_block_size: int = 0,
        down_block_size: int = 0,
        gate_bound: float | None = None,
        up_bound: float | None = None,
    ) -> MoEWeights:
        """Wrap existing expert-major quantized storage without copying."""
        if gate_up_scale.ndim == 3 and gate_up_scale.shape[2] == 1:
            gate_up_scale = gate_up_scale.squeeze(2)
        if down_scale.ndim == 3 and down_scale.shape[2] == 1:
            down_scale = down_scale.squeeze(2)
        return cls(
            gate_up_qdata=gate_up_qdata,
            gate_up_scale=gate_up_scale,
            down_qdata=down_qdata,
            down_scale=down_scale,
            logical_dtype=logical_dtype,
            group_size=group_size,
            activation_fn=activation_fn,
            up_first=up_first,
            gate_up_block_scales=gate_up_block_scales,
            down_block_scales=down_block_scales,
            gate_up_row_offsets=gate_up_row_offsets,
            down_row_offsets=down_row_offsets,
            gate_up_slot_offsets=gate_up_slot_offsets,
            down_slot_offsets=down_slot_offsets,
            gate_up_block_size=gate_up_block_size,
            down_block_size=down_block_size,
            gate_bound=gate_bound,
            up_bound=up_bound,
        )

    @classmethod
    def from_unquantized(
        cls,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        *,
        activation_fn: MoEActivation = "swiglu",
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
    ) -> MoEWeights:
        """Wrap existing expert-major unquantized FP16/BF16/FP32 storage without copying."""
        return cls(
            gate_up_qdata=gate_up_weight,
            gate_up_scale=None,
            down_qdata=down_weight,
            down_scale=None,
            logical_dtype=gate_up_weight.dtype,
            group_size=0,
            activation_fn=activation_fn,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
        )

    @classmethod
    def from_hp(
        cls,
        gate_up_hp: torch.Tensor,
        down_hp: torch.Tensor,
        *,
        weight_format: MoEWeightFormat = "convrot_int8",
        group_size: int | None = None,
        activation_fn: MoEActivation = "swiglu",
        up_first: bool = False,
        bits_per_weight: float | None = None,
        bytes_per_block: int | None = None,
        gate_bound: float | None = None,
        up_bound: float | None = None,
    ) -> MoEWeights:
        """Pack or quantize ``[S, gate_up_out, H]`` and ``[S, H, I]`` weights into slot storage."""
        resolved_group_size = (
            (0 if weight_format == "unquantized" else 64) if group_size is None else group_size
        )
        resolved_gate_bound, resolved_up_bound = _validate_from_hp_inputs(
            gate_up_hp,
            down_hp,
            weight_format=weight_format,
            group_size=resolved_group_size,
            activation_fn=activation_fn,
            up_first=up_first,
            bits_per_weight=bits_per_weight,
            bytes_per_block=bytes_per_block,
            gate_bound=gate_bound,
            up_bound=up_bound,
        )
        up_src = gate_up_hp.detach()
        down_src = down_hp.detach()
        if weight_format == "unquantized":
            up_weight = up_src if _ops._is_slot_contiguous(up_src) else up_src.contiguous()
            down_weight = down_src if _ops._is_slot_contiguous(down_src) else down_src.contiguous()
            return cls(
                gate_up_qdata=up_weight,
                gate_up_scale=None,
                down_qdata=down_weight,
                down_scale=None,
                logical_dtype=up_src.dtype,
                group_size=0,
                activation_fn=activation_fn,
                up_first=up_first,
                gate_bound=resolved_gate_bound,
                up_bound=resolved_up_bound,
            )
        if not (bool(torch.isfinite(up_src).all()) and bool(torch.isfinite(down_src).all())):
            raise ValueError("cannot quantize non-finite MoE weights")

        if weight_format == "convrot_trellis":
            storage_kwargs = _quantize_hp_trellis(
                up_src,
                down_src,
                group_size=resolved_group_size,
                bits_per_weight=bits_per_weight,
                bytes_per_block=bytes_per_block,
            )
        else:
            storage_kwargs = _quantize_hp_int8(up_src, down_src, group_size=resolved_group_size)
        return cls(
            logical_dtype=up_src.dtype,
            group_size=resolved_group_size,
            activation_fn=activation_fn,
            up_first=up_first,
            gate_bound=resolved_gate_bound,
            up_bound=resolved_up_bound,
            **storage_kwargs,
        )

    def _supports_trellis_int8_prep(self, device: torch.device) -> bool:
        """Return whether ``prepare_input`` should emit direct W8A8 INT8 for Trellis."""
        if self.weight_format != "convrot_trellis" or self.group_size <= 0 or device.type != "cuda":
            return False
        is_compiling = torch.compiler.is_compiling()
        if not is_compiling and detect_fake_mode() is not None:
            return False
        if not is_compiling and not runtime.supports_device(device):
            return False
        target = AcceleratorTarget.from_device(device)
        if target.cuda_capability_at_least(8, 0):
            return True
        if not target.is_hip_architecture(*GFX120X_ARCHITECTURES):
            return False
        check_align = not is_compiling
        return _is_rdna4_trellis_int8_proj_eligible(
            self.gate_up_qdata,
            self.gate_up_block_size,
            check_alignment=check_align,
        ) and _is_rdna4_trellis_int8_proj_eligible(
            self.down_qdata,
            self.down_block_size,
            check_alignment=check_align,
        )


def _validate_from_hp_inputs(
    gate_up_hp: torch.Tensor,
    down_hp: torch.Tensor,
    *,
    weight_format: MoEWeightFormat,
    group_size: int,
    activation_fn: MoEActivation,
    up_first: bool,
    bits_per_weight: float | None,
    bytes_per_block: int | None,
    gate_bound: float | None,
    up_bound: float | None,
) -> tuple[float | None, float | None]:
    resolved_bounds = validate_moe_activation_bounds(activation_fn, gate_bound, up_bound)
    if not isinstance(up_first, bool):
        raise TypeError("MoE up_first must be a boolean")
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise TypeError(f"MoE group_size must be an integer, got {group_size!r}")
    if weight_format != "convrot_trellis" and (
        bits_per_weight is not None or bytes_per_block is not None
    ):
        raise ValueError("bits_per_weight and bytes_per_block apply only to convrot_trellis")
    if gate_up_hp.layout is not torch.strided or down_hp.layout is not torch.strided:
        raise ValueError("MoE from_hp weights must use strided layout")
    if gate_up_hp.ndim != 3 or down_hp.ndim != 3:
        raise ValueError("MoE from_hp requires 3-D [num_slots, out, in] tensors")
    logical_dtype = gate_up_hp.dtype
    if logical_dtype not in _SUPPORTED_LOGICAL_DTYPES or down_hp.dtype is not logical_dtype:
        raise ValueError("MoE from_hp weights must share fp16, bf16, or fp32 dtype")
    if gate_up_hp.device != down_hp.device or gate_up_hp.device.type == "meta":
        raise ValueError("MoE from_hp weights must share a non-meta device")
    num_slots, hidden_size, intermediate_size = down_hp.shape
    gate_up_out = intermediate_size * (2 if is_gated_activation(activation_fn) else 1)
    if (
        num_slots != gate_up_hp.shape[0]
        or hidden_size <= 0
        or intermediate_size <= 0
        or tuple(gate_up_hp.shape) != (num_slots, gate_up_out, hidden_size)
    ):
        raise ValueError("MoE from_hp gate_up_hp and down_hp shapes are incompatible")
    _ops.validate_named_weight_format(
        weight_format,
        group_size=group_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
    )
    if weight_format == "convrot_trellis" and (bits_per_weight is None) == (
        bytes_per_block is None
    ):
        raise ValueError("specify exactly one of bits_per_weight or bytes_per_block")
    return resolved_bounds


def _quantize_hp_trellis(
    up_src: torch.Tensor,
    down_src: torch.Tensor,
    *,
    group_size: int,
    bits_per_weight: float | None,
    bytes_per_block: int | None,
) -> dict[str, Any]:
    num_slots, hidden_size, intermediate_size = down_src.shape
    up_out = up_src.shape[1]
    if bits_per_weight is not None:
        up_layout = resolve_layout(hidden_size, bits_per_weight)
        down_layout = resolve_layout(intermediate_size, bits_per_weight)
    else:
        assert bytes_per_block is not None
        up_layout = TrellisLayout.from_storage(resolve_block_size(hidden_size), bytes_per_block)
        down_layout = TrellisLayout.from_storage(
            resolve_block_size(intermediate_size), bytes_per_block
        )
    up_blocks = hidden_size // up_layout.block_size
    down_blocks = intermediate_size // down_layout.block_size
    up_slot_bytes = up_out * up_blocks * up_layout.bytes_per_block
    down_slot_bytes = hidden_size * down_blocks * down_layout.bytes_per_block
    if num_slots == 0:
        return {
            "gate_up_qdata": up_src.new_empty((0,), dtype=torch.uint8),
            "gate_up_scale": up_src.new_empty((0, up_out), dtype=torch.float32),
            "down_qdata": down_src.new_empty((0,), dtype=torch.uint8),
            "down_scale": down_src.new_empty((0, hidden_size), dtype=torch.float32),
            "gate_up_block_scales": up_src.new_empty((0, up_out, up_blocks), dtype=torch.uint8),
            "down_block_scales": down_src.new_empty(
                (0, hidden_size, down_blocks), dtype=torch.uint8
            ),
            "gate_up_row_offsets": up_src.new_empty((0, up_out + 1), dtype=torch.int32),
            "down_row_offsets": down_src.new_empty((0, hidden_size + 1), dtype=torch.int32),
            "gate_up_slot_offsets": up_src.new_empty((0,), dtype=torch.int64),
            "down_slot_offsets": down_src.new_empty((0,), dtype=torch.int64),
            "gate_up_block_size": up_layout.block_size,
            "down_block_size": down_layout.block_size,
        }
    with _autocast_disabled(up_src.device):
        up_items, down_items = (
            [
                TrellisStorage.from_hp(
                    src[s],
                    group_size=group_size,
                    bits_per_weight=bits_per_weight,
                    bytes_per_block=bytes_per_block,
                )
                for s in range(num_slots)
            ]
            for src in (up_src, down_src)
        )
    slot_idx = torch.arange(num_slots, device=up_src.device, dtype=torch.int64)
    return {
        "gate_up_qdata": torch.cat([item.bitstreams for item in up_items]).contiguous(),
        "gate_up_scale": torch.stack([item.scale for item in up_items]).squeeze(-1).contiguous(),
        "down_qdata": torch.cat([item.bitstreams for item in down_items]).contiguous(),
        "down_scale": torch.stack([item.scale for item in down_items]).squeeze(-1).contiguous(),
        "gate_up_block_scales": torch.stack([item.block_scales for item in up_items]).contiguous(),
        "down_block_scales": torch.stack([item.block_scales for item in down_items]).contiguous(),
        "gate_up_row_offsets": torch.stack([item.row_offsets for item in up_items]).contiguous(),
        "down_row_offsets": torch.stack([item.row_offsets for item in down_items]).contiguous(),
        "gate_up_slot_offsets": slot_idx * up_slot_bytes,
        "down_slot_offsets": slot_idx * down_slot_bytes,
        "gate_up_block_size": up_layout.block_size,
        "down_block_size": down_layout.block_size,
    }


def _quantize_hp_int8(
    up_src: torch.Tensor,
    down_src: torch.Tensor,
    *,
    group_size: int,
) -> dict[str, Any]:
    num_slots, hidden_size, intermediate_size = down_src.shape
    up_out = up_src.shape[1]
    if num_slots == 0:
        return {
            "gate_up_qdata": up_src.new_empty((0, up_out, hidden_size), dtype=torch.int8),
            "gate_up_scale": up_src.new_empty((0, up_out), dtype=torch.float32),
            "down_qdata": down_src.new_empty((0, hidden_size, intermediate_size), dtype=torch.int8),
            "down_scale": down_src.new_empty((0, hidden_size), dtype=torch.float32),
        }
    with _autocast_disabled(up_src.device):
        up_pairs, down_pairs = (
            [quantize_weight(src[s], group_size) for s in range(num_slots)]
            for src in (up_src, down_src)
        )
        up_scale = torch.stack([pair[1] for pair in up_pairs]).squeeze(-1).contiguous()
        down_scale = torch.stack([pair[1] for pair in down_pairs]).squeeze(-1).contiguous()
    if not (bool(torch.isfinite(up_scale).all()) and bool(torch.isfinite(down_scale).all())):
        raise ValueError("ConvRot INT8 quantization produced non-finite scales")
    return {
        "gate_up_qdata": torch.stack([pair[0] for pair in up_pairs]).contiguous(),
        "gate_up_scale": up_scale,
        "down_qdata": torch.stack([pair[0] for pair in down_pairs]).contiguous(),
        "down_scale": down_scale,
    }


def _is_rdna4_trellis_int8_proj_eligible(
    qdata: torch.Tensor,
    block_size: int,
    *,
    check_alignment: bool,
) -> bool:
    if (
        block_size < 16
        or block_size > MAX_BLOCK_SIZE
        or block_size % 4 != 0
        or qdata.numel() < 8
        or not qdata.is_contiguous()
    ):
        return False
    return (not check_alignment) or (qdata.data_ptr() % 4 == 0)


def _unwrap_int8_prepared_input(
    prepared_input: PreparedInput,
    *,
    expected_leading: tuple[int | torch.SymInt, ...],
    rows: int | torch.SymInt,
    data_2d: torch.Tensor,
    weights: MoEWeights,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        prepared_input.data.dtype is not torch.int8
        or prepared_input.scale is None
        or prepared_input.scale.dtype is not torch.float32
        or prepared_input.scale.device != weights.device
        or prepared_input.scale.layout is not torch.strided
        or not prepared_input.scale.is_contiguous()
        or tuple(prepared_input.scale.shape) != expected_leading
    ):
        raise ValueError("MoE INT8 prepared_input requires contiguous int8 data and float32 scale")
    return data_2d, prepared_input.scale.view(rows)


def _unwrap_unscaled_prepared_input(
    prepared_input: PreparedInput,
    *,
    expected_format: str,
    expected_dtype: torch.dtype,
    expected_group_size: int,
    data_2d: torch.Tensor,
) -> tuple[torch.Tensor, None]:
    if prepared_input.format != expected_format or prepared_input.group_size != expected_group_size:
        raise ValueError("MoE prepared_input does not match weights")
    if prepared_input.scale is not None:
        raise ValueError("MoE prepared_input scale must be None")
    if prepared_input.data.dtype is not expected_dtype:
        raise ValueError(
            f"MoE prepared_input data must be {expected_dtype}, got {prepared_input.data.dtype}"
        )
    return data_2d, None


def _unwrap_prepared_input(
    prepared_input: PreparedInput | None,
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weights: MoEWeights,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if prepared_input is None:
        return None, None
    if not isinstance(prepared_input, PreparedInput):
        raise TypeError(f"Expected PreparedInput or None, got {type(prepared_input).__name__}")
    expected_leading = tuple(input.shape[:-1])
    if (
        tuple(prepared_input.leading_shape) != expected_leading
        or prepared_input.in_features != weights.hidden_size
        or prepared_input.logical_dtype is not weights.logical_dtype
        or prepared_input.data.device != weights.device
        or prepared_input.input_scale_source is not None
    ):
        raise ValueError("MoE prepared_input does not match weights")
    expected_data_shape = (*expected_leading, weights.hidden_size)
    if (
        prepared_input.data.layout is not torch.strided
        or not prepared_input.data.is_contiguous()
        or tuple(prepared_input.data.shape) != expected_data_shape
    ):
        raise ValueError("MoE prepared_input data must be contiguous and match input shape")
    rows = math.prod(expected_leading)
    data_2d = prepared_input.data.view(rows, weights.hidden_size)

    if weights.weight_format == "convrot_int8" or (
        weights.weight_format == "convrot_trellis" and prepared_input.format == "convrot_int8"
    ):
        if (
            prepared_input.format != "convrot_int8"
            or prepared_input.group_size != weights.group_size
        ):
            raise ValueError("MoE prepared_input does not match weights")
        return _unwrap_int8_prepared_input(
            prepared_input,
            expected_leading=expected_leading,
            rows=rows,
            data_2d=data_2d,
            weights=weights,
        )

    if weights.group_size > 0:
        return _unwrap_unscaled_prepared_input(
            prepared_input,
            expected_format="convrot_rotated",
            expected_dtype=torch.float32,
            expected_group_size=weights.group_size,
            data_2d=data_2d,
        )

    return _unwrap_unscaled_prepared_input(
        prepared_input,
        expected_format="dense",
        expected_dtype=weights.logical_dtype,
        expected_group_size=0,
        data_2d=data_2d,
    )


def moe_ffn(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weights: MoEWeights,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    expert_to_slot: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    accumulate: bool = False,
    prepared_input: PreparedInput | None = None,
    active_slots_hint: int | None = None,
) -> torch.Tensor:
    """Execute a routed MoE FFN with optional slot indirection and in-place accumulation."""
    if not isinstance(accumulate, bool):
        raise TypeError("MoE accumulate must be a bool")
    if accumulate and out is None:
        raise ValueError("accumulate=True requires a caller-owned out tensor")
    if input.dtype is not weights.logical_dtype:
        raise ValueError(
            f"MoE input dtype {input.dtype} must match weight logical_dtype {weights.logical_dtype}"
        )

    prepared_data, prepared_scale = _unwrap_prepared_input(prepared_input, input, weights)

    if active_slots_hint is None:
        hint = 0
    else:
        if isinstance(active_slots_hint, bool) or not isinstance(
            active_slots_hint, (int, torch.SymInt)
        ):
            raise TypeError("MoE active_slots_hint must be an integer or None")
        if active_slots_hint <= 0:
            raise ValueError("MoE active_slots_hint must be positive")
        hint = active_slots_hint

    return _ops.dispatch_moe_ffn(
        _ops._MoEOperands(
            input=input,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            weights=weights._weight_storage(),
            expert_to_slot=expert_to_slot,
            prepared_data=prepared_data,
            prepared_scale=prepared_scale,
            out=out,
            accumulate=accumulate,
            active_slots_hint=hint,
        )
    )


__all__ = [
    "MoEActivation",
    "MoEWeightFormat",
    "MoEWeights",
    "PreparedInput",
    "moe_ffn",
    "prepare_input",
]
