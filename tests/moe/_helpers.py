"""Shared fixtures, weight builders, oracles, and assertion helpers for MoE tests."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal

import pytest
import torch
from _accelerators import convrot_int8_w8a8_available, rdna4_available, sm80_plus_available
from torch.nn import functional as F  # noqa: N812

from piper_kernels.ops import Activation, PreparedActivation, moe_ffn, prepare_input
from piper_kernels.ops._linear.convrot.int8 import reference as int8_reference
from piper_kernels.ops._moe import reference as moe_reference
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from piper_kernels.weights.trellis import TrellisLayout, resolve_block_size

MoEFormat = Literal[
    "convrot_int8",
    "convrot_trellis",
]


ActivationKind = Literal["gelu_tanh", "relu2", "swiglu"]


@dataclass(frozen=True, slots=True)
class MoEFixture:
    """Test-only bundle pairing 3-D gate_up/down weights with MoE activation kwargs."""

    gate_up: torch.Tensor
    down: torch.Tensor
    activation_fn: ActivationKind = "swiglu"
    up_first: bool = False
    gate_bound: float | None = None
    up_bound: float | None = None
    gate_alpha: float | None = None
    up_bias: float | None = None
    input_softcap: float | None = None
    gate_up_scale: torch.Tensor | None = field(init=False, repr=False)
    down_scale: torch.Tensor | None = field(init=False, repr=False)

    def to_activation(self) -> Activation:
        if self.activation_fn == "swiglu":
            return Activation.swiglu(
                up_first=self.up_first,
                gate_bound=self.gate_bound,
                up_bound=self.up_bound,
                gate_alpha=self.gate_alpha,
                up_bias=self.up_bias,
            )
        if self.activation_fn == "relu2":
            return Activation.relu2(input_softcap=self.input_softcap)
        return Activation.gelu_tanh(input_softcap=self.input_softcap)

    def __post_init__(self) -> None:
        gu_scale = (
            self.gate_up.scale.squeeze(2)
            if isinstance(self.gate_up, (ConvRotInt8Tensor, ConvRotTrellisTensor))
            else None
        )
        dn_scale = (
            self.down.scale.squeeze(2)
            if isinstance(self.down, (ConvRotInt8Tensor, ConvRotTrellisTensor))
            else None
        )
        object.__setattr__(self, "gate_up_scale", gu_scale)
        object.__setattr__(self, "down_scale", dn_scale)

    @property
    def weight_format(self) -> Literal["unquantized", "convrot_int8", "convrot_trellis"]:
        if isinstance(self.gate_up, ConvRotTrellisTensor):
            return "convrot_trellis"
        if isinstance(self.gate_up, ConvRotInt8Tensor):
            return "convrot_int8"
        return "unquantized"

    @property
    def logical_dtype(self) -> torch.dtype:
        return self.gate_up.dtype

    @property
    def group_size(self) -> int:
        if isinstance(self.gate_up, (ConvRotInt8Tensor, ConvRotTrellisTensor)):
            return self.gate_up.group_size
        return 0

    @property
    def num_slots(self) -> int:
        return int(self.down.shape[0])

    @property
    def hidden_size(self) -> int:
        return int(self.down.shape[1])

    @property
    def intermediate_size(self) -> int:
        return int(self.down.shape[2])

    @property
    def device(self) -> torch.device:
        return self.down.device

    @property
    def gate_up_qdata(self) -> torch.Tensor:
        if isinstance(self.gate_up, ConvRotTrellisTensor):
            return self.gate_up.bitstreams
        if isinstance(self.gate_up, ConvRotInt8Tensor):
            return self.gate_up.qdata
        return self.gate_up

    @property
    def down_qdata(self) -> torch.Tensor:
        if isinstance(self.down, ConvRotTrellisTensor):
            return self.down.bitstreams
        if isinstance(self.down, ConvRotInt8Tensor):
            return self.down.qdata
        return self.down

    @property
    def gate_up_block_scales(self) -> torch.Tensor | None:
        return self.gate_up.block_scales if isinstance(self.gate_up, ConvRotTrellisTensor) else None

    @property
    def down_block_scales(self) -> torch.Tensor | None:
        return self.down.block_scales if isinstance(self.down, ConvRotTrellisTensor) else None

    @property
    def gate_up_row_offsets(self) -> torch.Tensor | None:
        return self.gate_up.row_offsets if isinstance(self.gate_up, ConvRotTrellisTensor) else None

    @property
    def down_row_offsets(self) -> torch.Tensor | None:
        return self.down.row_offsets if isinstance(self.down, ConvRotTrellisTensor) else None

    @property
    def gate_up_slot_offsets(self) -> torch.Tensor | None:
        return self.gate_up.slot_offsets if isinstance(self.gate_up, ConvRotTrellisTensor) else None

    @property
    def down_slot_offsets(self) -> torch.Tensor | None:
        return self.down.slot_offsets if isinstance(self.down, ConvRotTrellisTensor) else None

    @property
    def gate_up_block_size(self) -> int:
        return self.gate_up.block_size if isinstance(self.gate_up, ConvRotTrellisTensor) else 0

    @property
    def down_block_size(self) -> int:
        return self.down.block_size if isinstance(self.down, ConvRotTrellisTensor) else 0

    @classmethod
    def from_unquantized(
        cls,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        *,
        activation_fn: ActivationKind = "swiglu",
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
        gate_alpha: float | None = None,
        up_bias: float | None = None,
        input_softcap: float | None = None,
    ) -> MoEFixture:
        return cls(
            gate_up=gate_up_weight,
            down=down_weight,
            activation_fn=activation_fn,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            input_softcap=input_softcap,
        )

    @classmethod
    def from_quantized(  # noqa: PLR0913 - mirrors 3-D ConvRot constructors for tests
        cls,
        gate_up_qdata: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_qdata: torch.Tensor,
        down_scale: torch.Tensor,
        *,
        logical_dtype: torch.dtype,
        group_size: int = 0,
        activation_fn: ActivationKind = "swiglu",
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
        gate_alpha: float | None = None,
        up_bias: float | None = None,
        input_softcap: float | None = None,
    ) -> MoEFixture:
        if gate_up_block_scales is not None or down_block_scales is not None:
            assert gate_up_block_scales is not None
            assert down_block_scales is not None
            gate_up: torch.Tensor = ConvRotTrellisTensor.from_quantized(
                gate_up_qdata,
                gate_up_block_scales,
                gate_up_scale,
                gate_up_row_offsets,
                block_size=gate_up_block_size,
                group_size=group_size,
                logical_dtype=logical_dtype,
                slot_offsets=gate_up_slot_offsets,
            )
            down: torch.Tensor = ConvRotTrellisTensor.from_quantized(
                down_qdata,
                down_block_scales,
                down_scale,
                down_row_offsets,
                block_size=down_block_size,
                group_size=group_size,
                logical_dtype=logical_dtype,
                slot_offsets=down_slot_offsets,
            )
        else:
            gate_up = ConvRotInt8Tensor.from_quantized(
                gate_up_qdata,
                gate_up_scale,
                group_size=group_size,
                logical_dtype=logical_dtype,
            )
            down = ConvRotInt8Tensor.from_quantized(
                down_qdata,
                down_scale,
                group_size=group_size,
                logical_dtype=logical_dtype,
            )
        return cls(
            gate_up=gate_up,
            down=down,
            activation_fn=activation_fn,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            input_softcap=input_softcap,
        )

    @classmethod
    def from_hp(  # noqa: PLR0913 - mirrors weight construction for tests
        cls,
        gate_up_hp: torch.Tensor,
        down_hp: torch.Tensor,
        *,
        weight_format: Literal["unquantized", "convrot_int8", "convrot_trellis"] = "convrot_int8",
        group_size: int | None = None,
        activation_fn: ActivationKind = "swiglu",
        up_first: bool = False,
        code_bits: float | torch.Tensor = 4.5,
        block_size: int | None = None,
        gate_bound: float | None = None,
        up_bound: float | None = None,
        gate_alpha: float | None = None,
        up_bias: float | None = None,
        input_softcap: float | None = None,
    ) -> MoEFixture:
        resolved_gs = (
            (0 if weight_format == "unquantized" else 64) if group_size is None else group_size
        )
        if weight_format == "unquantized":
            gate_up: torch.Tensor = gate_up_hp.detach()
            down: torch.Tensor = down_hp.detach()
        elif weight_format == "convrot_trellis":
            gate_up = ConvRotTrellisTensor.from_hp(
                gate_up_hp,
                group_size=resolved_gs,
                code_bits=code_bits,
                block_size=block_size,
            )
            down = ConvRotTrellisTensor.from_hp(
                down_hp,
                group_size=resolved_gs,
                code_bits=code_bits,
                block_size=block_size,
            )
        else:
            gate_up = ConvRotInt8Tensor.from_hp(gate_up_hp, group_size=resolved_gs)
            down = ConvRotInt8Tensor.from_hp(down_hp, group_size=resolved_gs)
        return cls(
            gate_up=gate_up,
            down=down,
            activation_fn=activation_fn,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            input_softcap=input_softcap,
        )


def call_moe(
    x: torch.Tensor | PreparedActivation,
    weights: MoEFixture,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    **kwargs: Any,
) -> torch.Tensor:
    return moe_ffn(
        x,
        weights.gate_up,
        weights.down,
        topk_ids,
        topk_weights,
        activation=weights.to_activation(),
        **kwargs,
    )


def prep_moe(x: torch.Tensor, weights: MoEFixture, **kwargs: Any) -> PreparedActivation:
    return prepare_input(x, weights.gate_up, **kwargs)


MOE_GPU_AVAILABLE = convrot_int8_w8a8_available()
REQUIRE_CUDA_GPU = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU"
)
REQUIRE_MOE_GPU = pytest.mark.skipif(
    not MOE_GPU_AVAILABLE,
    reason="requires supported MoE GPU target (ROCm or NVIDIA SM80+)",
)
REQUIRE_MULTI_MOE_GPU = pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not MOE_GPU_AVAILABLE,
    reason="requires >= 2 supported MoE GPUs",
)
REQUIRE_SM80_GPU = pytest.mark.skipif(
    not sm80_plus_available(),
    reason="requires NVIDIA SM80+ GPU",
)
REQUIRE_RDNA4_GPU = pytest.mark.skipif(
    not rdna4_available(),
    reason="requires supported AMD RDNA4 GPU",
)


def make_dense_weights(
    num_slots: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    activation_fn: ActivationKind = "swiglu",
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    seed: int = 101,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    up_out = intermediate_size * (2 if moe_reference.is_gated_activation(activation_fn) else 1)
    gate_up_hp = (
        torch.randn((num_slots, up_out, hidden_size), generator=generator, dtype=dtype)
        * (hidden_size**-0.5)
    ).to(device)
    down_hp = (
        torch.randn((num_slots, hidden_size, intermediate_size), generator=generator, dtype=dtype)
        * (intermediate_size**-0.5)
    ).to(device)
    return gate_up_hp, down_hp


def trellis_block_scales(shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    return torch.randint(1, 64, shape, dtype=torch.uint8, generator=generator)


def make_trellis_proj_slab(
    num_slots: int,
    out_features: int,
    in_features: int,
    *,
    block_size: int,
    generator: torch.Generator,
    device: str | torch.device,
    code_bits: float = 4.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    blocks_per_row = in_features // block_size
    block_scales = trellis_block_scales((num_slots, out_features, blocks_per_row), generator)
    scale = (torch.rand((num_slots, out_features), generator=generator) * 0.002 + 0.0003) / max(
        1.0, (in_features / 256.0) ** 0.5
    )

    step_bytes = max(4, block_size // 16)
    low_bytes = block_size // 4
    high_bytes = (3 * block_size) // 4
    if code_bits <= 4.0:
        high_bytes = max(
            low_bytes,
            min(high_bytes, TrellisLayout.from_code_bits(block_size, code_bits).bytes_per_block),
        )
    num_choices = (high_bytes - low_bytes) // step_bytes + 1
    # Vary widths across both rows and slots (making 1-D slot totals asymmetric).
    row_widths = (
        low_bytes
        + torch.randint(0, num_choices, (num_slots, out_features), generator=generator) * step_bytes
    ).to(torch.int32)
    if num_slots > 1 and out_features > 0:
        row_widths[0, 0] = low_bytes
        row_widths[1, -1] = high_bytes
    row_offsets = torch.zeros((num_slots, out_features + 1), dtype=torch.int32)
    row_offsets[:, 1:] = row_widths.cumsum(dim=1)
    slot_totals = [int(row_offsets[slot, -1].item()) * blocks_per_row for slot in range(num_slots)]

    chunks: list[torch.Tensor] = []
    offsets: list[int] = []
    cursor = 0
    gap = 16
    for total in slot_totals:
        offsets.append(cursor)
        chunks.append(torch.randint(0, 256, (total,), dtype=torch.uint8, generator=generator))
        # Non-zero 4B-aligned gap ensures kernels index via slot_offsets rather than tight packing.
        chunks.append(torch.full((gap,), 0xA5, dtype=torch.uint8))
        cursor += total + gap
    qdata_1d = torch.cat(chunks) if chunks else torch.empty((0,), dtype=torch.uint8)
    slot_offsets = torch.tensor(offsets, dtype=torch.int64, device=device)
    return (
        qdata_1d.to(device),
        block_scales.to(device),
        scale.to(device),
        row_offsets.to(device),
        slot_offsets,
    )


def make_trellis_moe_weights(  # noqa: PLR0913 - test fixture mirrors MoEFixture fields
    num_slots: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    group_size: int = 64,
    activation_fn: ActivationKind = "swiglu",
    up_first: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    seed: int = 101,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    input_softcap: float | None = None,
    up_block_size: int | None = None,
    down_block_size: int | None = None,
    code_bits: float = 4.5,
) -> MoEFixture:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    up_out = intermediate_size * (2 if moe_reference.is_gated_activation(activation_fn) else 1)
    resolved_up_bs = resolve_block_size(hidden_size) if up_block_size is None else up_block_size
    resolved_dn_bs = (
        resolve_block_size(intermediate_size) if down_block_size is None else down_block_size
    )
    up_qd, up_bs, up_sc, up_ro, up_so = make_trellis_proj_slab(
        num_slots,
        up_out,
        hidden_size,
        block_size=resolved_up_bs,
        generator=generator,
        device=device,
        code_bits=code_bits,
    )
    dn_qd, dn_bs, dn_sc, dn_ro, dn_so = make_trellis_proj_slab(
        num_slots,
        hidden_size,
        intermediate_size,
        block_size=resolved_dn_bs,
        generator=generator,
        device=device,
        code_bits=code_bits,
    )
    return MoEFixture.from_quantized(
        up_qd,
        up_sc,
        dn_qd,
        dn_sc,
        logical_dtype=dtype,
        group_size=group_size,
        activation_fn=activation_fn,
        up_first=up_first,
        gate_up_block_scales=up_bs,
        down_block_scales=dn_bs,
        gate_up_row_offsets=up_ro,
        down_row_offsets=dn_ro,
        gate_up_slot_offsets=up_so,
        down_slot_offsets=dn_so,
        gate_up_block_size=resolved_up_bs,
        down_block_size=resolved_dn_bs,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
        input_softcap=input_softcap,
    )


def decode_trellis_moe_weights_to_int8(weights: MoEFixture) -> MoEFixture:
    assert weights.gate_up_block_scales is not None
    assert weights.down_block_scales is not None
    assert weights.gate_up_row_offsets is not None
    assert weights.down_row_offsets is not None
    assert weights.gate_up_slot_offsets is not None
    assert weights.down_slot_offsets is not None
    num_slots = weights.num_slots
    up_int8: list[torch.Tensor] = []
    dn_int8: list[torch.Tensor] = []
    for slot in range(num_slots):
        up_stream = weights.gate_up_qdata[int(weights.gate_up_slot_offsets[slot].item()) :]
        dn_stream = weights.down_qdata[int(weights.down_slot_offsets[slot].item()) :]
        up_trellis = ConvRotTrellisTensor.from_quantized(
            up_stream,
            weights.gate_up_block_scales[slot],
            weights.gate_up_scale[slot],
            weights.gate_up_row_offsets[slot],
            block_size=weights.gate_up_block_size,
            group_size=weights.group_size,
            logical_dtype=weights.logical_dtype,
        )
        up_t = up_trellis.empty_active(ConvRotInt8Tensor, device=up_trellis.device)
        assert isinstance(up_t, ConvRotInt8Tensor)
        up_trellis.transcode_into(up_t)
        dn_trellis = ConvRotTrellisTensor.from_quantized(
            dn_stream,
            weights.down_block_scales[slot],
            weights.down_scale[slot],
            weights.down_row_offsets[slot],
            block_size=weights.down_block_size,
            group_size=weights.group_size,
            logical_dtype=weights.logical_dtype,
        )
        dn_t = dn_trellis.empty_active(ConvRotInt8Tensor, device=dn_trellis.device)
        assert isinstance(dn_t, ConvRotInt8Tensor)
        dn_trellis.transcode_into(dn_t)
        up_int8.append(up_t.qdata)
        dn_int8.append(dn_t.qdata)
    return MoEFixture.from_quantized(
        torch.stack(up_int8).contiguous(),
        weights.gate_up_scale.contiguous(),
        torch.stack(dn_int8).contiguous(),
        weights.down_scale.contiguous(),
        logical_dtype=weights.logical_dtype,
        group_size=weights.group_size,
        activation_fn=weights.activation_fn,
        up_first=weights.up_first,
        gate_bound=weights.gate_bound,
        up_bound=weights.up_bound,
        gate_alpha=weights.gate_alpha,
        up_bias=weights.up_bias,
        input_softcap=weights.input_softcap,
    )


def make_moe_weights(  # noqa: PLR0913 - test fixture mirrors MoEFixture fields
    num_slots: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    weight_format: MoEFormat,
    group_size: int = 64,
    activation_fn: ActivationKind = "swiglu",
    up_first: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    seed: int = 101,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    input_softcap: float | None = None,
) -> MoEFixture:
    if weight_format == "convrot_trellis":
        return make_trellis_moe_weights(
            num_slots,
            hidden_size,
            intermediate_size,
            group_size=group_size,
            activation_fn=activation_fn,
            up_first=up_first,
            dtype=dtype,
            device=device,
            seed=seed,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            input_softcap=input_softcap,
        )
    gate_up_hp, down_hp = make_dense_weights(
        num_slots,
        hidden_size,
        intermediate_size,
        activation_fn=activation_fn,
        dtype=dtype,
        device=device,
        seed=seed,
    )
    return MoEFixture.from_hp(
        gate_up_hp,
        down_hp,
        weight_format=weight_format,
        group_size=group_size,
        activation_fn=activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
        input_softcap=input_softcap,
    )


def reference_for_weights(
    x: torch.Tensor,
    weights: MoEFixture,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    expert_to_slot: torch.Tensor | None = None,
    prepared: PreparedActivation | None = None,
    out: torch.Tensor | None = None,
    accumulate: bool = False,
) -> torch.Tensor:
    ref_input = x.cpu() if prepared is None else prepared.data.cpu()
    prepared_scale = None if (prepared is None or prepared.scale is None) else prepared.scale.cpu()
    logical_dtype = None if prepared is None else prepared.logical_dtype
    return moe_reference.moe_ffn_reference(
        ref_input,
        topk_ids.cpu(),
        topk_weights.cpu(),
        weights.gate_up_qdata.cpu(),
        None if weights.gate_up_scale is None else weights.gate_up_scale.cpu(),
        weights.down_qdata.cpu(),
        None if weights.down_scale is None else weights.down_scale.cpu(),
        None if expert_to_slot is None else expert_to_slot.cpu(),
        prepared_scale,
        None if out is None else out.detach().cpu().clone(),
        accumulate=accumulate,
        group_size=weights.group_size,
        activation_fn=weights.activation_fn,
        up_first=weights.up_first,
        gate_up_block_scales=(
            None if weights.gate_up_block_scales is None else weights.gate_up_block_scales.cpu()
        ),
        down_block_scales=(
            None if weights.down_block_scales is None else weights.down_block_scales.cpu()
        ),
        gate_up_row_offsets=(
            None if weights.gate_up_row_offsets is None else weights.gate_up_row_offsets.cpu()
        ),
        down_row_offsets=(
            None if weights.down_row_offsets is None else weights.down_row_offsets.cpu()
        ),
        gate_up_slot_offsets=(
            None if weights.gate_up_slot_offsets is None else weights.gate_up_slot_offsets.cpu()
        ),
        down_slot_offsets=(
            None if weights.down_slot_offsets is None else weights.down_slot_offsets.cpu()
        ),
        gate_up_block_size=weights.gate_up_block_size,
        down_block_size=weights.down_block_size,
        gate_bound=weights.gate_bound,
        up_bound=weights.up_bound,
        gate_alpha=weights.gate_alpha,
        up_bias=weights.up_bias,
        input_softcap=weights.input_softcap,
        logical_dtype=logical_dtype,
    )


def oracle_slot_output(
    x_row: torch.Tensor,
    weights: MoEFixture,
    slot: int,
) -> torch.Tensor:
    if weights.weight_format == "convrot_trellis":
        assert weights.gate_up_block_scales is not None
        assert weights.down_block_scales is not None
        assert weights.gate_up_row_offsets is not None
        assert weights.down_row_offsets is not None
        assert weights.gate_up_slot_offsets is not None
        assert weights.down_slot_offsets is not None
        up_stream = weights.gate_up_qdata[int(weights.gate_up_slot_offsets[slot].item()) :].cpu()
        dn_stream = weights.down_qdata[int(weights.down_slot_offsets[slot].item()) :].cpu()
        up_t = ConvRotTrellisTensor.from_quantized(
            up_stream,
            weights.gate_up_block_scales[slot].cpu(),
            weights.gate_up_scale[slot].cpu(),
            weights.gate_up_row_offsets[slot].cpu(),
            block_size=weights.gate_up_block_size,
            group_size=weights.group_size,
            logical_dtype=weights.logical_dtype,
        )
        down_t = ConvRotTrellisTensor.from_quantized(
            dn_stream,
            weights.down_block_scales[slot].cpu(),
            weights.down_scale[slot].cpu(),
            weights.down_row_offsets[slot].cpu(),
            block_size=weights.down_block_size,
            group_size=weights.group_size,
            logical_dtype=weights.logical_dtype,
        )
        mid = F.linear(x_row.float(), up_t.dequantize(torch.float32))
    else:
        up_qdata = weights.gate_up_qdata[slot].cpu()
        up_scale = weights.gate_up_scale[slot].cpu().unsqueeze(-1)
        down_qdata = weights.down_qdata[slot].cpu()
        down_scale = weights.down_scale[slot].cpu().unsqueeze(-1)
        mid = int8_reference.linear(x_row, up_qdata, up_scale, weights.group_size, None).float()
    if moe_reference.is_gated_activation(weights.activation_fn):
        first, second = mid.chunk(2, dim=-1)
        up, gate = (first, second) if weights.up_first else (second, first)
        if weights.gate_bound is not None:
            gate = torch.clamp(gate, max=weights.gate_bound)
        if weights.up_bound is not None:
            up = torch.clamp(up, min=-weights.up_bound, max=weights.up_bound)
        alpha = 1.0 if weights.gate_alpha is None else weights.gate_alpha
        bias = 0.0 if weights.up_bias is None else weights.up_bias
        activated = (up + bias) * (gate * torch.sigmoid(alpha * gate))
    else:
        values = mid
        if weights.input_softcap is not None:
            values = weights.input_softcap * torch.tanh(values / weights.input_softcap)
        if weights.activation_fn == "relu2":
            pos = F.relu(values)
            activated = pos * pos
        else:
            activated = F.gelu(values, approximate="tanh")
    if weights.weight_format == "convrot_int8":
        return int8_reference.linear(activated, down_qdata, down_scale, weights.group_size, None)[0]
    activated_q = activated.to(weights.logical_dtype)
    return F.linear(activated_q.float(), down_t.dequantize(torch.float32))[0]


def independent_moe_oracle(
    x: torch.Tensor,
    weights: MoEFixture,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    expert_to_slot: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    accumulate: bool = False,
) -> torch.Tensor:
    """Compose public ConvRot per-expert projections independently from moe.reference."""
    x_cpu = x.detach().cpu()
    ids_cpu = topk_ids.detach().cpu()
    wts_cpu = topk_weights.detach().cpu()
    slot_map = None if expert_to_slot is None else expert_to_slot.detach().cpu()
    rows = x_cpu.shape[:-1].numel()
    hidden_size = weights.hidden_size
    top_k = ids_cpu.shape[-1]
    result = torch.zeros_like(x_cpu, memory_format=torch.contiguous_format)
    if out is not None and accumulate:
        result.copy_(out.detach().cpu().clone())
    x_2d = x_cpu.reshape(rows, hidden_size)
    ids_2d = ids_cpu.reshape(rows, top_k)
    wts_2d = wts_cpu.reshape(rows, top_k)
    out_2d = result.view(rows, hidden_size)

    for row in range(rows):
        acc = torch.zeros((hidden_size,), dtype=torch.float32)
        had_hit = False
        for k_idx in range(top_k):
            expert = int(ids_2d[row, k_idx].item())
            if slot_map is None:
                slot = expert
            else:
                slot = int(slot_map[expert].item()) if 0 <= expert < slot_map.shape[0] else -1
            if not (0 <= slot < weights.num_slots):
                continue
            had_hit = True
            expert_out = oracle_slot_output(x_2d[row : row + 1], weights, slot)
            acc.add_(expert_out, alpha=float(wts_2d[row, k_idx].float().item()))
        if accumulate:
            if had_hit:
                out_2d[row].copy_((out_2d[row].float() + acc).to(x_cpu.dtype))
        else:
            out_2d[row].copy_(acc.to(x_cpu.dtype))
    return result


def assert_matches_reference(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    weight_format: MoEFormat,
    dtype: torch.dtype,
) -> None:
    expected_dev = expected.to(actual.device)
    assert actual.dtype is dtype
    assert torch.isfinite(actual).all()
    if weight_format == "convrot_int8":
        denom = expected_dev.float().norm().clamp_min(1e-6)
        rel_l2 = (actual.float() - expected_dev.float()).norm() / denom
        assert float(rel_l2) < 0.015
        rtol = 1e-2 if dtype is torch.float32 else (2e-2 if dtype is torch.float16 else 4e-2)
        atol = 1.5e-2 if dtype is torch.float32 else (2e-2 if dtype is torch.float16 else 4e-2)
        torch.testing.assert_close(actual, expected_dev, rtol=rtol, atol=atol)
        return
    if dtype is torch.float32:
        torch.testing.assert_close(actual, expected_dev, rtol=1e-3, atol=1e-3)
    elif dtype is torch.float16:
        torch.testing.assert_close(actual, expected_dev, rtol=1e-2, atol=1e-2)
    else:
        torch.testing.assert_close(actual, expected_dev, rtol=3.5e-2, atol=2e-2)


def assert_trellis_prefill_matches_oracle(
    actual: torch.Tensor,
    x: torch.Tensor,
    weights: MoEFixture,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    expert_to_slot: torch.Tensor | None = None,
    out_before: torch.Tensor | None = None,
    accumulate: bool = False,
) -> None:
    assert actual.dtype is weights.logical_dtype
    assert torch.isfinite(actual).all()
    if MOE_GPU_AVAILABLE:
        int8_oracle_weights = decode_trellis_moe_weights_to_int8(weights)
        expected_w8a8 = reference_for_weights(
            x,
            int8_oracle_weights,
            topk_ids,
            topk_weights,
            expert_to_slot=expert_to_slot,
            out=out_before,
            accumulate=accumulate,
        )
        assert_matches_reference(
            actual, expected_w8a8, weight_format="convrot_int8", dtype=weights.logical_dtype
        )
        return
    expected_a16 = reference_for_weights(
        x,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=expert_to_slot,
        out=out_before,
        accumulate=accumulate,
    )
    assert_matches_reference(
        actual, expected_a16, weight_format="convrot_trellis", dtype=weights.logical_dtype
    )


def assert_trellis_decode_matches_oracle(
    actual: torch.Tensor,
    x: torch.Tensor,
    weights: MoEFixture,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    expert_to_slot: torch.Tensor | None = None,
    out_before: torch.Tensor | None = None,
    accumulate: bool = False,
    rdna4_device: bool | None = None,
) -> None:
    use_w8a8 = (
        (rdna4_available() or sm80_plus_available()) if rdna4_device is None else rdna4_device
    )
    if use_w8a8 and MOE_GPU_AVAILABLE:
        assert_trellis_prefill_matches_oracle(
            actual,
            x,
            weights,
            topk_ids,
            topk_weights,
            expert_to_slot=expert_to_slot,
            out_before=out_before,
            accumulate=accumulate,
        )
        return
    expected_a16 = reference_for_weights(
        x,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=expert_to_slot,
        out=out_before,
        accumulate=accumulate,
    )
    assert_matches_reference(
        actual, expected_a16, weight_format="convrot_trellis", dtype=weights.logical_dtype
    )


def pack_interleaved_slot_slab(
    tensors: list[torch.Tensor],
    *,
    align_bytes: int = 64,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Pack slot-major ``[S, ...]`` tensors into one ``[S, record_stride]`` byte slab."""
    assert tensors
    num_slots = tensors[0].shape[0]
    device = tensors[0].device
    offsets: list[int] = []
    record_bytes = 0
    for tensor in tensors:
        assert tensor.shape[0] == num_slots
        offsets.append(record_bytes)
        slot_bytes = tensor[0].numel() * tensor.element_size()
        record_bytes = ((record_bytes + slot_bytes + align_bytes - 1) // align_bytes) * align_bytes
    slab = torch.zeros((num_slots, record_bytes), device=device, dtype=torch.uint8)
    views: list[torch.Tensor] = []
    for tensor, byte_offset in zip(tensors, offsets, strict=True):
        elem_bytes = tensor.element_size()
        assert record_bytes % elem_bytes == 0
        assert byte_offset % elem_bytes == 0
        contig = tensor.contiguous()
        inner_strides = contig.stride()[1:]
        slot_stride_elems = record_bytes // elem_bytes
        view = slab.view(contig.dtype).as_strided(
            contig.shape,
            (slot_stride_elems, *inner_strides),
            storage_offset=byte_offset // elem_bytes,
        )
        if device.type != "meta":
            view.copy_(contig)
        views.append(view)
    return slab, views


def wrap_in_interleaved_slab(weights: MoEFixture) -> tuple[torch.Tensor, MoEFixture]:
    """Re-pack all slot-major fields of ``weights`` into one interleaved ``stride(0)`` slab."""
    if weights.weight_format == "unquantized":
        slab, views = pack_interleaved_slot_slab([weights.gate_up_qdata, weights.down_qdata])
        return slab, replace(weights, gate_up=views[0], down=views[1])
    assert weights.gate_up_scale is not None
    assert weights.down_scale is not None
    if weights.weight_format == "convrot_int8":
        slab, views = pack_interleaved_slot_slab(
            [
                weights.gate_up_qdata,
                weights.gate_up_scale.unsqueeze(-1),
                weights.down_qdata,
                weights.down_scale.unsqueeze(-1),
            ]
        )
        gu_meta = {"group_size": weights.group_size, "dtype": weights.logical_dtype}
        gu = ConvRotInt8Tensor.from_storage({"qdata": views[0], "scale": views[1]}, gu_meta)
        dn = ConvRotInt8Tensor.from_storage({"qdata": views[2], "scale": views[3]}, gu_meta)
        return slab, replace(weights, gate_up=gu, down=dn)
    assert weights.gate_up_block_scales is not None
    assert weights.down_block_scales is not None
    assert weights.gate_up_row_offsets is not None
    assert weights.down_row_offsets is not None
    assert weights.gate_up_slot_offsets is not None
    assert weights.down_slot_offsets is not None

    def _slot_2d_from_1d(
        qdata: torch.Tensor,
        row_offsets: torch.Tensor,
        slot_offsets: torch.Tensor,
        blocks_per_row: int,
    ) -> torch.Tensor:
        num_slots = slot_offsets.shape[0]
        lengths = [
            int((row_offsets[s, -1] - row_offsets[s, 0]).item()) * blocks_per_row
            for s in range(num_slots)
        ]
        padded = ((max(lengths, default=0) + 3) // 4) * 4
        out = torch.zeros((num_slots, padded), device=qdata.device, dtype=torch.uint8)
        for s, length in enumerate(lengths):
            start = int(slot_offsets[s].item())
            out[s, :length].copy_(qdata[start : start + length])
        return out

    up_2d = _slot_2d_from_1d(
        weights.gate_up_qdata,
        weights.gate_up_row_offsets,
        weights.gate_up_slot_offsets,
        weights.gate_up_block_scales.shape[2],
    )
    dn_2d = _slot_2d_from_1d(
        weights.down_qdata,
        weights.down_row_offsets,
        weights.down_slot_offsets,
        weights.down_block_scales.shape[2],
    )
    fields_list: list[torch.Tensor] = [
        up_2d,
        weights.gate_up_scale.unsqueeze(-1),
        weights.gate_up_block_scales,
        dn_2d,
        weights.down_scale.unsqueeze(-1),
        weights.down_block_scales,
        weights.gate_up_row_offsets,
        weights.down_row_offsets,
    ]
    slab, views = pack_interleaved_slot_slab(fields_list)
    num_slots, record_stride = slab.shape
    base_offsets = torch.arange(num_slots, device=slab.device, dtype=torch.int64) * record_stride
    slab_1d = slab.reshape(-1)
    gu = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": slab_1d,
            "scale": views[1],
            "block_scales": views[2],
            "row_offsets": views[6],
            "slot_offsets": base_offsets + views[0].storage_offset(),
        },
        {
            "block_size": weights.gate_up_block_size,
            "group_size": weights.group_size,
            "dtype": weights.logical_dtype,
        },
    )
    dn = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": slab_1d,
            "scale": views[4],
            "block_scales": views[5],
            "row_offsets": views[7],
            "slot_offsets": base_offsets + views[3].storage_offset(),
        },
        {
            "block_size": weights.down_block_size,
            "group_size": weights.group_size,
            "dtype": weights.logical_dtype,
        },
    )
    return slab, replace(weights, gate_up=gu, down=dn)


def repack_trellis_with_gap(
    qdata: torch.Tensor,
    row_offsets: torch.Tensor,
    slot_offsets: torch.Tensor,
    blocks_per_row: int,
    gap_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    chunks: list[torch.Tensor] = []
    new_offs: list[int] = []
    cursor = 0
    for s in range(slot_offsets.shape[0]):
        src_start = int(slot_offsets[s].item())
        slot_bytes = int(row_offsets[s, -1].item()) * blocks_per_row
        new_offs.append(cursor)
        chunks.append(qdata[src_start : src_start + slot_bytes])
        chunks.append(torch.full((gap_bytes,), 0x5A, dtype=torch.uint8, device=qdata.device))
        cursor += slot_bytes + gap_bytes
    return torch.cat(chunks), torch.tensor(new_offs, dtype=torch.int64, device=qdata.device)


def shift_qdata_by_4b(qdata: torch.Tensor) -> torch.Tensor:
    padded = torch.empty(qdata.numel() + 4, dtype=torch.uint8, device=qdata.device)
    shifted = padded[4:]
    shifted.copy_(qdata)
    assert shifted.data_ptr() % 8 == 4
    return shifted
