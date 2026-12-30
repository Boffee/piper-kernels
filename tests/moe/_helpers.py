"""Shared fixtures, weight builders, oracles, and assertion helpers for MoE tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import pytest
import torch
from _accelerators import convrot_int8_w8a8_available, rdna4_available, sm80_plus_available
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch.nn import functional as F  # noqa: N812

from piper_kernels.ops import Activation, PreparedActivation, moe_ffn, prepare_input
from piper_kernels.ops._linear.convrot.int8 import reference as int8_reference
from piper_kernels.ops._moe import contracts as moe_contracts
from piper_kernels.ops._moe import dispatch as moe_dispatch
from piper_kernels.ops._moe import reference as moe_reference
from piper_kernels.ops._moe import validation as moe_validation
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from piper_kernels.weights.trellis import TrellisLayout, resolve_block_size

MoEFormat = Literal["convrot_int8", "convrot_trellis"]
AllMoEFormat = Literal["unquantized", "convrot_int8", "convrot_trellis"]
ActivationKind = Literal["gelu_tanh", "relu2", "swiglu"]

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32


def _qdata_of(tensor: torch.Tensor) -> torch.Tensor:
    if isinstance(tensor, ConvRotTrellisTensor):
        return tensor.bitstreams
    if isinstance(tensor, ConvRotInt8Tensor):
        return tensor.qdata
    return tensor


def _scale_2d(tensor: torch.Tensor) -> torch.Tensor | None:
    if isinstance(tensor, (ConvRotInt8Tensor, ConvRotTrellisTensor)):
        return tensor.scale.squeeze(2)
    return None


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
        object.__setattr__(self, "gate_up_scale", _scale_2d(self.gate_up))
        object.__setattr__(self, "down_scale", _scale_2d(self.down))

    @property
    def weight_format(self) -> AllMoEFormat:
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
        return _qdata_of(self.gate_up)

    @property
    def down_qdata(self) -> torch.Tensor:
        return _qdata_of(self.down)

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
        cls, gate_up_weight: torch.Tensor, down_weight: torch.Tensor, **act_kw: Any
    ) -> MoEFixture:
        return cls(gate_up=gate_up_weight, down=down_weight, **act_kw)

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
        gate_up_block_scales: torch.Tensor | None = None,
        down_block_scales: torch.Tensor | None = None,
        gate_up_row_offsets: torch.Tensor | None = None,
        down_row_offsets: torch.Tensor | None = None,
        gate_up_slot_offsets: torch.Tensor | None = None,
        down_slot_offsets: torch.Tensor | None = None,
        gate_up_block_size: int = 0,
        down_block_size: int = 0,
        **act_kw: Any,
    ) -> MoEFixture:
        is_trellis = gate_up_block_scales is not None or down_block_scales is not None

        def _build(
            qd: torch.Tensor,
            sc: torch.Tensor,
            bs: torch.Tensor | None,
            ro: torch.Tensor | None,
            so: torch.Tensor | None,
            bsz: int,
        ) -> torch.Tensor:
            if is_trellis:
                assert bs is not None
                return ConvRotTrellisTensor.from_quantized(
                    qd,
                    bs,
                    sc,
                    ro,
                    block_size=bsz,
                    group_size=group_size,
                    logical_dtype=logical_dtype,
                    slot_offsets=so,
                )
            return ConvRotInt8Tensor.from_quantized(
                qd, sc, group_size=group_size, logical_dtype=logical_dtype
            )

        return cls(
            gate_up=_build(
                gate_up_qdata,
                gate_up_scale,
                gate_up_block_scales,
                gate_up_row_offsets,
                gate_up_slot_offsets,
                gate_up_block_size,
            ),
            down=_build(
                down_qdata,
                down_scale,
                down_block_scales,
                down_row_offsets,
                down_slot_offsets,
                down_block_size,
            ),
            **act_kw,
        )

    @classmethod
    def from_hp(
        cls,
        gate_up_hp: torch.Tensor,
        down_hp: torch.Tensor,
        *,
        weight_format: AllMoEFormat = "convrot_int8",
        group_size: int | None = None,
        code_bits: float | torch.Tensor = 4.5,
        block_size: int | None = None,
        **act_kw: Any,
    ) -> MoEFixture:
        resolved_gs = (
            (0 if weight_format == "unquantized" else 64) if group_size is None else group_size
        )

        def _encode(hp: torch.Tensor) -> torch.Tensor:
            if weight_format == "unquantized":
                return hp.detach()
            if weight_format == "convrot_trellis":
                return ConvRotTrellisTensor.from_hp(
                    hp, group_size=resolved_gs, code_bits=code_bits, block_size=block_size
                )
            return ConvRotInt8Tensor.from_hp(hp, group_size=resolved_gs)

        return cls(gate_up=_encode(gate_up_hp), down=_encode(down_hp), **act_kw)


def call_moe(
    x: torch.Tensor | PreparedActivation,
    weights: MoEFixture,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    backend: moe_contracts.MoEBackend | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    if backend is not None:
        if isinstance(x, PreparedActivation) or kwargs:
            raise ValueError("backend override supports raw tensor inputs without extra kwargs")
        storage, _, _, _, _ = moe_validation.extract_weight_storage(
            weights.gate_up, weights.down, activation=weights.to_activation()
        )
        ops = moe_contracts.MoEOperands(
            input=x, topk_ids=topk_ids, topk_weights=topk_weights, weights=storage
        )
        return moe_dispatch.run_moe_ffn(ops, backend=backend)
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
REQUIRE_SM80_GPU = pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
REQUIRE_RDNA4_GPU = pytest.mark.skipif(
    not rdna4_available(), reason="requires supported AMD RDNA4 GPU"
)


def make_dense_weights(
    num_slots: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    activation_fn: ActivationKind = "swiglu",
    dtype: torch.dtype = _BF16,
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
    dtype: torch.dtype = _BF16,
    device: str | torch.device = "cpu",
    seed: int = 101,
    up_block_size: int | None = None,
    down_block_size: int | None = None,
    code_bits: float = 4.5,
    **act_kw: Any,
) -> MoEFixture:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    up_out = intermediate_size * (2 if moe_reference.is_gated_activation(activation_fn) else 1)
    res_up_bs = resolve_block_size(hidden_size) if up_block_size is None else up_block_size
    res_dn_bs = (
        resolve_block_size(intermediate_size) if down_block_size is None else down_block_size
    )
    up_qd, up_bs, up_sc, up_ro, up_so = make_trellis_proj_slab(
        num_slots,
        up_out,
        hidden_size,
        block_size=res_up_bs,
        generator=generator,
        device=device,
        code_bits=code_bits,
    )
    dn_qd, dn_bs, dn_sc, dn_ro, dn_so = make_trellis_proj_slab(
        num_slots,
        hidden_size,
        intermediate_size,
        block_size=res_dn_bs,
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
        gate_up_block_scales=up_bs,
        down_block_scales=dn_bs,
        gate_up_row_offsets=up_ro,
        down_row_offsets=dn_ro,
        gate_up_slot_offsets=up_so,
        down_slot_offsets=dn_so,
        gate_up_block_size=res_up_bs,
        down_block_size=res_dn_bs,
        **act_kw,
    )


def _trellis_slot_tensor(
    proj: torch.Tensor, slot: int, *, on_cpu: bool = False
) -> ConvRotTrellisTensor:
    assert isinstance(proj, ConvRotTrellisTensor)
    assert proj.row_offsets is not None
    assert proj.slot_offsets is not None
    stream = proj.bitstreams[int(proj.slot_offsets[slot].item()) :]
    bs, sc, ro = proj.block_scales[slot], proj.scale.squeeze(2)[slot], proj.row_offsets[slot]
    if on_cpu:
        stream, bs, sc, ro = stream.cpu(), bs.cpu(), sc.cpu(), ro.cpu()
    return ConvRotTrellisTensor.from_quantized(
        stream,
        bs,
        sc,
        ro,
        block_size=proj.block_size,
        group_size=proj.group_size,
        logical_dtype=proj.dtype,
    )


def decode_trellis_moe_weights_to_int8(weights: MoEFixture) -> MoEFixture:
    assert weights.gate_up_scale is not None
    assert weights.down_scale is not None

    def _decode_proj(proj: torch.Tensor, scale: torch.Tensor) -> ConvRotInt8Tensor:
        decoded: list[torch.Tensor] = []
        for slot in range(weights.num_slots):
            slot_t = _trellis_slot_tensor(proj, slot)
            active = slot_t.empty_active(ConvRotInt8Tensor, device=slot_t.device)
            assert isinstance(active, ConvRotInt8Tensor)
            slot_t.transcode_into(active)
            decoded.append(active.qdata)
        return ConvRotInt8Tensor.from_quantized(
            torch.stack(decoded).contiguous(),
            scale.contiguous(),
            group_size=weights.group_size,
            logical_dtype=weights.logical_dtype,
        )

    return replace(
        weights,
        gate_up=_decode_proj(weights.gate_up, weights.gate_up_scale),
        down=_decode_proj(weights.down, weights.down_scale),
    )


def make_moe_weights(
    num_slots: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    weight_format: AllMoEFormat,
    group_size: int = 64,
    activation_fn: ActivationKind = "swiglu",
    dtype: torch.dtype = _BF16,
    device: str | torch.device = "cpu",
    seed: int = 101,
    **act_kw: Any,
) -> MoEFixture:
    if weight_format == "convrot_trellis":
        return make_trellis_moe_weights(
            num_slots,
            hidden_size,
            intermediate_size,
            group_size=group_size,
            activation_fn=activation_fn,
            dtype=dtype,
            device=device,
            seed=seed,
            **act_kw,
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
        **act_kw,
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
    on_cpu: bool = True,
) -> torch.Tensor:
    def _dev(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else (t.cpu() if on_cpu else t)

    ref_input = x if prepared is None else prepared.data
    prepared_scale = None if prepared is None else _dev(prepared.scale)
    out_arg = None if out is None else (out.detach().cpu().clone() if on_cpu else out)
    return moe_reference.moe_ffn_reference(
        ref_input.cpu() if on_cpu else ref_input,
        topk_ids.cpu() if on_cpu else topk_ids,
        topk_weights.cpu() if on_cpu else topk_weights,
        weights.gate_up_qdata.cpu() if on_cpu else weights.gate_up_qdata,
        _dev(weights.gate_up_scale),
        weights.down_qdata.cpu() if on_cpu else weights.down_qdata,
        _dev(weights.down_scale),
        _dev(expert_to_slot),
        prepared_scale,
        out_arg,
        accumulate=accumulate,
        group_size=weights.group_size,
        activation_fn=weights.activation_fn,
        up_first=weights.up_first,
        gate_up_block_scales=_dev(weights.gate_up_block_scales),
        down_block_scales=_dev(weights.down_block_scales),
        gate_up_row_offsets=_dev(weights.gate_up_row_offsets),
        down_row_offsets=_dev(weights.down_row_offsets),
        gate_up_slot_offsets=_dev(weights.gate_up_slot_offsets),
        down_slot_offsets=_dev(weights.down_slot_offsets),
        gate_up_block_size=weights.gate_up_block_size,
        down_block_size=weights.down_block_size,
        gate_bound=weights.gate_bound,
        up_bound=weights.up_bound,
        gate_alpha=weights.gate_alpha,
        up_bias=weights.up_bias,
        input_softcap=weights.input_softcap,
        logical_dtype=None if prepared is None else prepared.logical_dtype,
    )


def oracle_slot_output(x_row: torch.Tensor, weights: MoEFixture, slot: int) -> torch.Tensor:
    down_t: ConvRotTrellisTensor | None = None
    down_qdata: torch.Tensor | None = None
    down_scale: torch.Tensor | None = None
    if weights.weight_format == "convrot_trellis":
        up_t = _trellis_slot_tensor(weights.gate_up, slot, on_cpu=True)
        down_t = _trellis_slot_tensor(weights.down, slot, on_cpu=True)
        mid = F.linear(x_row.float(), up_t.dequantize(_FP32))
    else:
        assert weights.gate_up_scale is not None
        assert weights.down_scale is not None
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
        assert down_qdata is not None
        assert down_scale is not None
        return int8_reference.linear(activated, down_qdata, down_scale, weights.group_size, None)[0]
    assert down_t is not None
    return F.linear(activated.to(weights.logical_dtype).float(), down_t.dequantize(_FP32))[0]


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
    x_cpu, ids_cpu, wts_cpu = x.detach().cpu(), topk_ids.detach().cpu(), topk_weights.detach().cpu()
    slot_map = None if expert_to_slot is None else expert_to_slot.detach().cpu()
    rows, hidden_size, top_k = x_cpu.shape[:-1].numel(), weights.hidden_size, ids_cpu.shape[-1]
    result = torch.zeros_like(x_cpu, memory_format=torch.contiguous_format)
    if out is not None and accumulate:
        result.copy_(out.detach().cpu().clone())
    x_2d = x_cpu.reshape(rows, hidden_size)
    ids_2d, wts_2d = ids_cpu.reshape(rows, top_k), wts_cpu.reshape(rows, top_k)
    out_2d = result.view(rows, hidden_size)

    for row in range(rows):
        acc = torch.zeros((hidden_size,), dtype=_FP32)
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
    weight_format: AllMoEFormat,
    dtype: torch.dtype,
) -> None:
    expected_dev = expected.to(actual.device)
    assert actual.dtype is dtype
    assert torch.isfinite(actual).all()
    if weight_format == "convrot_int8":
        denom = expected_dev.float().norm().clamp_min(1e-6)
        rel_l2 = (actual.float() - expected_dev.float()).norm() / denom
        assert float(rel_l2) < 0.015
        rtol = 1e-2 if dtype is _FP32 else (2e-2 if dtype is _FP16 else 4e-2)
        atol = 1.5e-2 if dtype is _FP32 else (2e-2 if dtype is _FP16 else 4e-2)
        torch.testing.assert_close(actual, expected_dev, rtol=rtol, atol=atol)
        return
    if dtype is _FP32:
        torch.testing.assert_close(actual, expected_dev, rtol=1e-3, atol=1e-3)
    elif dtype is _FP16:
        torch.testing.assert_close(actual, expected_dev, rtol=1e-2, atol=1e-2)
    else:
        torch.testing.assert_close(actual, expected_dev, rtol=3.5e-2, atol=2e-2)


def _assert_trellis_matches_oracle(
    actual: torch.Tensor,
    x: torch.Tensor,
    weights: MoEFixture,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    use_w8a8: bool,
    expert_to_slot: torch.Tensor | None = None,
    out_before: torch.Tensor | None = None,
    accumulate: bool = False,
) -> None:
    assert actual.dtype is weights.logical_dtype
    assert torch.isfinite(actual).all()
    oracle_w = decode_trellis_moe_weights_to_int8(weights) if use_w8a8 else weights
    fmt: MoEFormat = "convrot_int8" if use_w8a8 else "convrot_trellis"
    expected = reference_for_weights(
        x,
        oracle_w,
        topk_ids,
        topk_weights,
        expert_to_slot=expert_to_slot,
        out=out_before,
        accumulate=accumulate,
    )
    assert_matches_reference(actual, expected, weight_format=fmt, dtype=weights.logical_dtype)


def assert_trellis_prefill_matches_oracle(
    actual: torch.Tensor,
    x: torch.Tensor,
    weights: MoEFixture,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    **kw: Any,
) -> None:
    _assert_trellis_matches_oracle(
        actual, x, weights, topk_ids, topk_weights, use_w8a8=MOE_GPU_AVAILABLE, **kw
    )


def assert_trellis_decode_matches_oracle(
    actual: torch.Tensor,
    x: torch.Tensor,
    weights: MoEFixture,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    rdna4_device: bool | None = None,
    **kw: Any,
) -> None:
    use_w8a8 = MOE_GPU_AVAILABLE and (
        (rdna4_available() or sm80_plus_available()) if rdna4_device is None else rdna4_device
    )
    _assert_trellis_matches_oracle(
        actual, x, weights, topk_ids, topk_weights, use_w8a8=use_w8a8, **kw
    )


def pack_interleaved_slot_slab(
    tensors: list[torch.Tensor], *, align_bytes: int = 64
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Pack slot-major ``[S, ...]`` tensors into one ``[S, record_stride]`` byte slab."""
    assert tensors
    num_slots, device = tensors[0].shape[0], tensors[0].device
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
        view = slab.view(contig.dtype).as_strided(
            contig.shape,
            (record_bytes // elem_bytes, *contig.stride()[1:]),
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
        meta = {"group_size": weights.group_size, "dtype": weights.logical_dtype}
        gu = ConvRotInt8Tensor.from_storage({"qdata": views[0], "scale": views[1]}, meta)
        dn = ConvRotInt8Tensor.from_storage({"qdata": views[2], "scale": views[3]}, meta)
        return slab, replace(weights, gate_up=gu, down=dn)

    assert isinstance(weights.gate_up, ConvRotTrellisTensor)
    assert isinstance(weights.down, ConvRotTrellisTensor)

    def _slot_2d(proj: ConvRotTrellisTensor) -> torch.Tensor:
        assert proj.row_offsets is not None
        assert proj.slot_offsets is not None
        ro, so, bpr = proj.row_offsets, proj.slot_offsets, proj.block_scales.shape[2]
        lengths = [int((ro[s, -1] - ro[s, 0]).item()) * bpr for s in range(so.shape[0])]
        out = torch.zeros(
            (so.shape[0], ((max(lengths, default=0) + 3) // 4) * 4),
            device=proj.bitstreams.device,
            dtype=torch.uint8,
        )
        for s, length in enumerate(lengths):
            start = int(so[s].item())
            out[s, :length].copy_(proj.bitstreams[start : start + length])
        return out

    gu_src, dn_src = weights.gate_up, weights.down
    assert gu_src.row_offsets is not None
    assert dn_src.row_offsets is not None
    slab, views = pack_interleaved_slot_slab(
        [
            _slot_2d(gu_src),
            gu_src.scale,
            gu_src.block_scales,
            _slot_2d(dn_src),
            dn_src.scale,
            dn_src.block_scales,
            gu_src.row_offsets,
            dn_src.row_offsets,
        ]
    )
    base_offs = torch.arange(slab.shape[0], device=slab.device, dtype=torch.int64) * slab.shape[1]
    slab_1d = slab.reshape(-1)

    def _wrap_trellis(
        v_q: torch.Tensor,
        v_sc: torch.Tensor,
        v_bs: torch.Tensor,
        v_ro: torch.Tensor,
        block_size: int,
    ) -> ConvRotTrellisTensor:
        return ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": slab_1d,
                "scale": v_sc,
                "block_scales": v_bs,
                "row_offsets": v_ro,
                "slot_offsets": base_offs + v_q.storage_offset(),
            },
            {
                "block_size": block_size,
                "group_size": weights.group_size,
                "dtype": weights.logical_dtype,
            },
        )

    gu = _wrap_trellis(views[0], views[1], views[2], views[6], weights.gate_up_block_size)
    dn = _wrap_trellis(views[3], views[4], views[5], views[7], weights.down_block_size)
    return slab, replace(weights, gate_up=gu, down=dn)


def _repack_trellis_with_gap(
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


# ---------------------------------------------------------------------------
# Shared CUDA Trellis & MoE test helpers (used across vendor & neutral suites)
# ---------------------------------------------------------------------------


def make_trellis_weights(
    num_slots: int,
    hidden: int,
    inter: int,
    *,
    up_bs: int | None = 256,
    dn_bs: int | None = None,
    bpw: float = 4.5,
    act: ActivationKind = "swiglu",
    device: str | torch.device = "cuda",
    **kw: Any,
) -> MoEFixture:
    return make_trellis_moe_weights(
        num_slots,
        hidden,
        inter,
        activation_fn=act,
        device=device,
        up_block_size=up_bs,
        down_block_size=up_bs if dn_bs is None else dn_bs,
        code_bits=bpw,
        **kw,
    )


def make_trellis_pair(
    num_slots: int, hidden: int, inter: int, **kw: Any
) -> tuple[MoEFixture, MoEFixture]:
    w = make_trellis_weights(num_slots, hidden, inter, **kw)
    return w, decode_trellis_moe_weights_to_int8(w)


def replace_trellis_proj(
    tensor: torch.Tensor,
    *,
    qdata: torch.Tensor | None = None,
    block_scales: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    row_offsets: torch.Tensor | None = None,
    slot_offsets: torch.Tensor | None = None,
) -> ConvRotTrellisTensor:
    assert isinstance(tensor, ConvRotTrellisTensor)
    return ConvRotTrellisTensor.from_quantized(
        tensor.bitstreams if qdata is None else qdata,
        tensor.block_scales if block_scales is None else block_scales,
        tensor.scale if scale is None else scale,
        tensor.row_offsets if row_offsets is None else row_offsets,
        block_size=tensor.block_size,
        group_size=tensor.group_size,
        logical_dtype=tensor.dtype,
        slot_offsets=tensor.slot_offsets if slot_offsets is None else slot_offsets,
    )


def slice_strided_trellis_weights(
    w: MoEFixture, *, contiguous_slot_offsets: bool = False
) -> MoEFixture:
    def _slice(t: torch.Tensor) -> ConvRotTrellisTensor:
        assert isinstance(t, ConvRotTrellisTensor)
        assert t.row_offsets is not None
        assert t.slot_offsets is not None
        so = t.slot_offsets[::2].contiguous() if contiguous_slot_offsets else t.slot_offsets[::2]
        return replace_trellis_proj(
            t,
            block_scales=t.block_scales[::2],
            scale=t.scale[::2],
            row_offsets=t.row_offsets[::2],
            slot_offsets=so,
        )

    return replace(w, gate_up=_slice(w.gate_up), down=_slice(w.down))


def with_4b_trellis_qdata(
    w: MoEFixture, *, shift_up: bool = False, shift_down: bool = False
) -> MoEFixture:
    return replace(
        w,
        gate_up=(
            replace_trellis_proj(w.gate_up, qdata=shift_qdata_by_4b(w.gate_up_qdata))
            if shift_up
            else w.gate_up
        ),
        down=(
            replace_trellis_proj(w.down, qdata=shift_qdata_by_4b(w.down_qdata))
            if shift_down
            else w.down
        ),
    )


def repack_trellis_fixture_with_gap(
    w_base: MoEFixture, *, gap_bytes: int
) -> tuple[MoEFixture, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack both MoE Trellis projections with ``gap_bytes`` padding between slots."""

    def _repack(t: torch.Tensor) -> tuple[ConvRotTrellisTensor, torch.Tensor, torch.Tensor]:
        assert isinstance(t, ConvRotTrellisTensor)
        assert t.row_offsets is not None
        assert t.slot_offsets is not None
        q, off = _repack_trellis_with_gap(
            t.bitstreams,
            t.row_offsets,
            t.slot_offsets,
            t.block_scales.shape[2],
            gap_bytes=gap_bytes,
        )
        return replace_trellis_proj(t, qdata=q, slot_offsets=off), q, off

    gu, up_q, up_off = _repack(w_base.gate_up)
    dn, dn_q, dn_off = _repack(w_base.down)
    return replace(w_base, gate_up=gu, down=dn), up_q, up_off, dn_q, dn_off


def cuda_i64(data: Any) -> torch.Tensor:
    return torch.tensor(data, device="cuda", dtype=torch.int64)


def arange_ids(top_k: int) -> torch.Tensor:
    return torch.arange(top_k, device="cuda", dtype=torch.int64).unsqueeze(0)


def randint_ids(
    rows: int, top_k: int, num_slots: int, *, dtype: torch.dtype = torch.int64
) -> torch.Tensor:
    return torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=dtype)


def const_wts(rows: int, top_k: int, val: float, dtype: torch.dtype = _BF16) -> torch.Tensor:
    return torch.full((rows, top_k), val, device="cuda", dtype=dtype)


def rand_x(
    rows: int, hidden: int, dtype: torch.dtype = _BF16, *, scale: float = 0.25
) -> torch.Tensor:
    t = torch.randn((rows, hidden), device="cuda", dtype=dtype)
    return t if scale == 1.0 else t * scale


def softmax_wts(rows: int, top_k: int, dtype: torch.dtype = _BF16) -> torch.Tensor:
    return torch.softmax(torch.randn((rows, top_k), device="cuda", dtype=_FP32), dim=-1).to(dtype)


def rand_wts(rows: int, top_k: int, dtype: torch.dtype = _BF16) -> torch.Tensor:
    return (torch.rand((rows, top_k), device="cuda", dtype=dtype) + 0.1).to(dtype)


def run_moe_and_record(
    x: torch.Tensor | PreparedActivation,
    w: MoEFixture,
    ids: torch.Tensor,
    wts: torch.Tensor,
    **kwargs: Any,
) -> tuple[torch.Tensor, list[str]]:
    return record_triton_launches(lambda: call_moe(x, w, ids, wts, **kwargs))


def assert_matches_i8_ref(
    actual: torch.Tensor,
    x: torch.Tensor,
    w_i8: MoEFixture,
    ids: torch.Tensor,
    wts: torch.Tensor,
    *,
    expert_to_slot: torch.Tensor | None = None,
    base: torch.Tensor | None = None,
) -> torch.Tensor:
    ref = reference_for_weights(x, w_i8, ids, wts, expert_to_slot=expert_to_slot)
    expected = (
        ref if base is None else (base.float() + ref.to(device="cuda", dtype=_FP32)).to(x.dtype)
    )
    assert_matches_reference(actual, expected, weight_format="convrot_trellis", dtype=x.dtype)
    return ref


def assert_neg_zero_bits(t: torch.Tensor) -> None:
    assert torch.equal(t.view(torch.uint8), torch.full_like(t, -0.0).view(torch.uint8))


def assert_graph_replay(
    capture_fn: Callable[[], Any], *, before_replay: Callable[[], Any] | None = None
) -> None:
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        capture_fn()
    if before_replay is not None:
        before_replay()
    graph.replay()
    torch.cuda.synchronize()


def assert_prep_graph_replay(
    x: torch.Tensor,
    w: MoEFixture,
    ids: torch.Tensor,
    wts: torch.Tensor,
    expected: torch.Tensor,
    *,
    base: torch.Tensor | None = None,
) -> None:
    prep = prep_moe(x, w)
    out_g = torch.full_like(x, 1.0) if base is None else base.clone()

    def _reset() -> None:
        if base is None:
            out_g.fill_(1.0)
        else:
            out_g.copy_(base)

    # Warm the exact (has_slot_map=False, accumulate=...) specialization before graph capture.
    call_moe(prep, w, ids, wts, out=out_g, accumulate=base is not None)
    _reset()
    assert_graph_replay(
        lambda: call_moe(prep, w, ids, wts, out=out_g, accumulate=base is not None),
        before_replay=_reset,
    )
    if base is None:
        assert torch.equal(out_g, expected)
    else:
        ref = (base.float() + expected.to(device="cuda", dtype=_FP32)).to(x.dtype)
        assert_matches_reference(out_g, ref, weight_format="convrot_trellis", dtype=x.dtype)


def assert_moe_cuda_graph_patterns(
    rows: int,
    hidden: int,
    run_step: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], Any],
    check_fn: Callable[[torch.Tensor, torch.Tensor], None],
    *,
    expected_fn: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
    ]
    | None = None,
) -> None:
    """Capture an accumulate=True MoE step and replay random, skewed, and all-miss slot patterns."""
    ref_step = run_step if expected_fn is None else expected_fn
    x_buf = torch.randn((rows, hidden), device="cuda", dtype=_BF16)
    ids_buf = randint_ids(rows, 2, 4)
    wts_buf = rand_wts(rows, 2, _BF16)
    slot_map_buf = cuda_i64([1, 2, -1, 0])
    out_buf = torch.full((rows, hidden), 0.25, device="cuda", dtype=_BF16)

    for _ in range(2):
        run_step(x_buf, ids_buf, wts_buf, slot_map_buf, out_buf)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_step(x_buf, ids_buf, wts_buf, slot_map_buf, out_buf)

    patterns = (
        (randint_ids(rows, 2, 4), cuda_i64([3, 0, -1, 1])),
        (torch.zeros((rows, 2), device="cuda", dtype=torch.int64), cuda_i64([2, -1, -1, -1])),
        (randint_ids(rows, 2, 4), torch.full((4,), -1, device="cuda", dtype=torch.int64)),
    )
    for new_ids, new_slots in patterns:
        x_buf.normal_()
        ids_buf.copy_(new_ids)
        slot_map_buf.copy_(new_slots)
        out_buf.fill_(0.5)
        expected = ref_step(x_buf, ids_buf, wts_buf, slot_map_buf, out_buf.clone())
        graph.replay()
        torch.cuda.synchronize()
        check_fn(out_buf, expected)


def assert_compiled_once(
    w: MoEFixture,
    x: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    expected: torch.Tensor,
    *,
    exact: bool = True,
) -> None:
    torch.compiler.reset()
    try:
        compiled = torch.compile(
            lambda a, i, wt: call_moe(a, w, i, wt), fullgraph=True, dynamic=True
        )
        actual = compiled(x, ids, wts)
        if exact:
            assert torch.equal(actual, expected)
        else:
            assert_matches_reference(
                actual, expected, weight_format="convrot_trellis", dtype=x.dtype
            )
    finally:
        torch.compiler.reset()


def assert_compile_dynamic(
    run_fn: Callable[..., torch.Tensor],
    frame_rows: tuple[int, ...],
    extra_rows: tuple[int, ...],
    make_inputs: Callable[[int], tuple[Any, ...]],
    *,
    exact: bool = True,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    inplace_arg: int | None = None,
) -> None:
    def _check(rows_seq: tuple[int, ...], compiled: Any) -> None:
        for rows in rows_seq:
            inp = make_inputs(rows)
            if inplace_arg is None:
                actual, expected = compiled(*inp), run_fn(*inp)
            else:
                eager_inp = list(inp)
                eager_inp[inplace_arg] = inp[inplace_arg].clone()
                actual, expected = compiled(*inp), run_fn(*eager_inp)
                assert actual is inp[inplace_arg]
            if exact:
                assert torch.equal(actual, expected)
            else:
                torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

    torch.compiler.reset()
    try:
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(run_fn, fullgraph=True, dynamic=True, backend=counter)
        with torch.inference_mode():
            _check(frame_rows, compiled)
            assert counter.frame_count == 1
            _check(extra_rows, compiled)
    finally:
        torch.compiler.reset()
