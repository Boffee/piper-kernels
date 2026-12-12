"""Contract, offline-compile, and GPU tests for quantized MoE decode and prefill."""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import pytest
import torch
import triton
from _accelerators import (
    exact_sm120_available,
    forbid_triton_driver,
    mock_cuda_target,
    rocm_fences_only_lds,
    sm80_plus_available,
    trellis_moe_available,
)
from _nvidia_resources import capture_cuda_spill_stores, register_count
from torch._dynamo.testing import CompileCounter, CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import LazyDict

from piper_kernels.ops import (
    PreparedActivation,
    moe_ffn,
    moe_router,
    prepare_input,
)
from piper_kernels.ops._linear.convrot.int8 import reference as int8_reference
from piper_kernels.ops._moe import reference as moe_reference
from piper_kernels.ops._moe import triton as moe_triton
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor, QuantizedWeight
from piper_kernels.weights.trellis import (
    TrellisLayout,
    resolve_block_size,
)

MoEFormat = Literal[
    "convrot_int8",
    "convrot_trellis",
]
ActivationKind = Literal["gelu_tanh", "swiglu"]


@dataclass(frozen=True, slots=True)
class _MoEFixture:
    """Test-only bundle pairing 3-D gate_up/down weights with MoE activation kwargs."""

    gate_up: torch.Tensor
    down: torch.Tensor
    activation_fn: ActivationKind = "swiglu"
    up_first: bool = False
    gate_bound: float | None = None
    up_bound: float | None = None
    gate_alpha: float | None = None
    up_bias: float | None = None
    gate_up_scale: torch.Tensor | None = field(init=False, repr=False)
    down_scale: torch.Tensor | None = field(init=False, repr=False)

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
    ) -> _MoEFixture:
        return cls(
            gate_up=gate_up_weight,
            down=down_weight,
            activation_fn=activation_fn,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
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
    ) -> _MoEFixture:
        if gate_up_block_scales is not None or down_block_scales is not None:
            assert gate_up_block_scales is not None
            assert down_block_scales is not None
            assert gate_up_row_offsets is not None
            assert down_row_offsets is not None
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
    ) -> _MoEFixture:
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
        )


def _call_moe(
    x: torch.Tensor | PreparedActivation,
    weights: _MoEFixture,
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
        activation=weights.activation_fn,
        up_first=weights.up_first,
        gate_bound=weights.gate_bound,
        up_bound=weights.up_bound,
        gate_alpha=weights.gate_alpha,
        up_bias=weights.up_bias,
        **kwargs,
    )


def _prep_moe(x: torch.Tensor, weights: _MoEFixture, **kwargs: Any) -> PreparedActivation:
    return prepare_input(x, weights.gate_up, **kwargs)


def _to_fake_weight(
    fake_mode: FakeTensorMode,
    weight: torch.Tensor,
    *,
    device: str,
) -> torch.Tensor:
    if isinstance(weight, QuantizedWeight):
        tensors, metadata = weight.as_storage()
        fake_tensors = {
            name: fake_mode.from_tensor(buf).to(device) for name, buf in tensors.items()
        }
        return type(weight).from_storage(fake_tensors, metadata)
    return fake_mode.from_tensor(weight).to(device)


_TRELLIS_MOE_GPU_AVAILABLE = trellis_moe_available()
_INT8_MOE_GPU_AVAILABLE = _TRELLIS_MOE_GPU_AVAILABLE


def _is_rdna4_gpu() -> bool:
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":", 1)[0]
    return arch in ("gfx1200", "gfx1201")


_SM120_SHARED_MEMORY_LIMIT = 99 * 1024
# Primary representative ISAs for full offline compile matrices; identical/alias
# ISAs (sm86 == sm89 PTX, sm121 == sm120 ISA, gfx1200 == gfx1201 ISA) are covered
# by dedicated smoke canaries below.
_NVIDIA_TARGETS = [
    GPUTarget("cuda", 80, 32),
    GPUTarget("cuda", 89, 32),
    GPUTarget("cuda", 120, 32),
]
_AMD_TARGETS = [
    ("gfx1201", 32),
]


def _compile_nvidia_and_assert_clean(
    target: GPUTarget,
    *,
    check_int8_mma: bool = False,
    max_spill_stores: dict[str, int] | None = None,
    **kwargs: Any,
) -> dict[str, triton.compiler.CompiledKernel]:
    spills_by_hash, compiler = capture_cuda_spill_stores()
    compiled = moe_triton.compile_moe_kernels(target, compiler=compiler, **kwargs)
    assert compiled
    for name, kernel in compiled.items():
        assert kernel.asm.get("cubin")
        ptx = kernel.asm.get("ptx", "")
        assert ptx
        limit = 0 if max_spill_stores is None else max_spill_stores.get(name, 0)
        assert spills_by_hash[kernel.hash] <= limit
        assert kernel.metadata.shared <= _SM120_SHARED_MEMORY_LIMIT
        if check_int8_mma and name.startswith("int8_grouped"):
            assert "mma.sync" in ptx or "wgmma.mma_async" in ptx
        if name in ("int8_gemv_up", "int8_gemv_down", "int8_gemv_down_fused"):
            assert kernel.metadata.shared == 0
            assert "dp4a.s32.s32" in ptx
    return compiled


def _make_dense_weights(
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


def _trellis_block_scales(shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    return torch.randint(1, 64, shape, dtype=torch.uint8, generator=generator)


def _make_trellis_proj_slab(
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
    block_scales = _trellis_block_scales((num_slots, out_features, blocks_per_row), generator)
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


def _make_trellis_moe_weights(  # noqa: PLR0913 - test fixture mirrors _MoEFixture fields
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
    up_block_size: int | None = None,
    down_block_size: int | None = None,
    code_bits: float = 4.5,
) -> _MoEFixture:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    up_out = intermediate_size * (2 if moe_reference.is_gated_activation(activation_fn) else 1)
    resolved_up_bs = resolve_block_size(hidden_size) if up_block_size is None else up_block_size
    resolved_dn_bs = (
        resolve_block_size(intermediate_size) if down_block_size is None else down_block_size
    )
    up_qd, up_bs, up_sc, up_ro, up_so = _make_trellis_proj_slab(
        num_slots,
        up_out,
        hidden_size,
        block_size=resolved_up_bs,
        generator=generator,
        device=device,
        code_bits=code_bits,
    )
    dn_qd, dn_bs, dn_sc, dn_ro, dn_so = _make_trellis_proj_slab(
        num_slots,
        hidden_size,
        intermediate_size,
        block_size=resolved_dn_bs,
        generator=generator,
        device=device,
        code_bits=code_bits,
    )
    return _MoEFixture.from_quantized(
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
    )


def _decode_trellis_moe_weights_to_int8(weights: _MoEFixture) -> _MoEFixture:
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
    return _MoEFixture.from_quantized(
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
    )


def _make_moe_weights(  # noqa: PLR0913 - test fixture mirrors _MoEFixture fields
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
) -> _MoEFixture:
    if weight_format == "convrot_trellis":
        return _make_trellis_moe_weights(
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
        )
    gate_up_hp, down_hp = _make_dense_weights(
        num_slots,
        hidden_size,
        intermediate_size,
        activation_fn=activation_fn,
        dtype=dtype,
        device=device,
        seed=seed,
    )
    return _MoEFixture.from_hp(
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
    )


def _reference_for_weights(
    x: torch.Tensor,
    weights: _MoEFixture,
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
        logical_dtype=logical_dtype,
    )


def _oracle_slot_output(
    x_row: torch.Tensor,
    weights: _MoEFixture,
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
        activated = F.gelu(mid, approximate="tanh")
    if weights.weight_format == "convrot_int8":
        return int8_reference.linear(activated, down_qdata, down_scale, weights.group_size, None)[0]
    activated_q = activated.to(weights.logical_dtype)
    return F.linear(activated_q.float(), down_t.dequantize(torch.float32))[0]


def _independent_moe_oracle(
    x: torch.Tensor,
    weights: _MoEFixture,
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
            expert_out = _oracle_slot_output(x_2d[row : row + 1], weights, slot)
            acc.add_(expert_out, alpha=float(wts_2d[row, k_idx].float().item()))
        if accumulate:
            if had_hit:
                out_2d[row].copy_((out_2d[row].float() + acc).to(x_cpu.dtype))
        else:
            out_2d[row].copy_(acc.to(x_cpu.dtype))
    return result


def _assert_matches_reference(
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


def _record_triton_launches(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, list[str]]:
    launched: list[str] = []

    def _record_launch(metadata: LazyDict) -> None:
        data = metadata.get()
        if isinstance(data, dict) and "name" in data:
            launched.append(str(data["name"]))

    triton.knobs.runtime.launch_enter_hook.add(_record_launch)
    try:
        output = fn()
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_record_launch)
    return output, launched


def _assert_clean_amd_compile(
    compiled: triton.compiler.CompiledKernel,
    arch: str,
    *,
    check_vgpr_spills: bool = True,
    max_vgpr_spills: int = 0,
    max_private_scratch_bytes: int = 0,
    check_lds_fences: bool = False,
) -> None:
    assert compiled.asm.get("hsaco")
    assert compiled.metadata.global_scratch_size == 0
    amdgcn = compiled.asm.get("amdgcn", "")
    if check_vgpr_spills:
        vgpr_spills = re.search(r"vgpr_spill[^:]*:\s*(\d+)", amdgcn)
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        if vgpr_spills is not None:
            assert int(vgpr_spills.group(1)) <= max_vgpr_spills
        if priv_size is not None:
            assert int(priv_size.group(1)) <= max_private_scratch_bytes
    if check_lds_fences and arch == "gfx1201" and rocm_fences_only_lds():
        assert "global_inv" not in amdgcn


def test_from_hp_and_from_quantized_zero_copy_slab() -> None:
    weights = _make_moe_weights(
        4,
        128,
        192,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        seed=74,
    )
    assert weights.weight_format == "convrot_int8"
    assert weights.num_slots == 4
    assert weights.hidden_size == 128
    assert weights.intermediate_size == 192

    wrapped = _MoEFixture.from_quantized(
        weights.gate_up_qdata,
        weights.gate_up_scale.unsqueeze(-1),
        weights.down_qdata,
        weights.down_scale.unsqueeze(-1),
        logical_dtype=weights.logical_dtype,
        group_size=weights.group_size,
        activation_fn=weights.activation_fn,
        up_first=weights.up_first,
    )
    assert wrapped.weight_format == "convrot_int8"
    assert wrapped.gate_up_qdata.data_ptr() == weights.gate_up_qdata.data_ptr()
    assert wrapped.gate_up_scale.data_ptr() == weights.gate_up_scale.data_ptr()
    assert wrapped.down_qdata.data_ptr() == weights.down_qdata.data_ptr()
    assert wrapped.down_scale.data_ptr() == weights.down_scale.data_ptr()


def test_validation_errors_leave_caller_out_untouched() -> None:
    weights = _make_moe_weights(
        3, 128, 128, weight_format="convrot_int8", group_size=64, dtype=torch.bfloat16, seed=21
    )
    trellis_weights = _make_trellis_moe_weights(
        3, 128, 128, group_size=64, dtype=torch.float16, seed=22
    )
    x = torch.randn((1, 128), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.6, 0.4]], dtype=torch.bfloat16)
    sentinel = torch.full((1, 128), -0.0, dtype=torch.bfloat16)
    out = sentinel.clone()
    before_bits = out.view(torch.uint16).clone()

    with pytest.raises(ValueError, match="out tensor"):
        _call_moe(x, weights, topk_ids, topk_weights, out=None, accumulate=True)
    with pytest.raises(ValueError, match="out tensor"):
        _call_moe(
            x, weights, topk_ids, topk_weights, out=torch.empty((1, 128), dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="out tensor"):
        _call_moe(
            x,
            weights,
            topk_ids,
            topk_weights,
            out=torch.empty((1, 256), dtype=torch.bfloat16)[:, ::2],
        )

    prep_data = torch.zeros((1, 128), dtype=torch.int8)
    prep_scale = torch.ones((1,), dtype=torch.float32)
    bad_dtype_prep = PreparedActivation(
        format="convrot_int8",
        data=prep_data.to(torch.float32),
        scale=prep_scale,
        logical_dtype=weights.logical_dtype,
        leading_shape=(1,),
        in_features=128,
        group_size=weights.group_size,
    )
    bad_noncontig_prep = PreparedActivation(
        format="convrot_int8",
        data=torch.zeros((1, 256), dtype=torch.int8)[:, ::2],
        scale=prep_scale,
        logical_dtype=weights.logical_dtype,
        leading_shape=(1,),
        in_features=128,
        group_size=weights.group_size,
    )
    bad_missing_scale = PreparedActivation(
        format="convrot_int8",
        data=prep_data,
        scale=None,
        logical_dtype=weights.logical_dtype,
        leading_shape=(1,),
        in_features=128,
        group_size=weights.group_size,
    )
    for bad_prep in (bad_dtype_prep, bad_noncontig_prep, bad_missing_scale):
        with pytest.raises(ValueError, match="PreparedActivation"):
            _call_moe(
                bad_prep,
                weights,
                topk_ids,
                topk_weights,
                out=out,
                accumulate=True,
            )
        assert torch.equal(out.view(torch.uint16), before_bits)

    bad_fp16_prep = PreparedActivation(
        format="dense",
        data=torch.zeros((1, 128), dtype=torch.float16),
        scale=None,
        logical_dtype=torch.float16,
        leading_shape=(1,),
        in_features=128,
        group_size=0,
    )
    with pytest.raises(ValueError, match="PreparedActivation"):
        _call_moe(
            bad_fp16_prep,
            trellis_weights,
            topk_ids,
            topk_weights.to(torch.float16),
        )

    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="gradients"):
            _call_moe(
                x.clone().requires_grad_(True),
                weights,
                topk_ids,
                topk_weights,
                out=out,
                accumulate=True,
            )
        with pytest.raises(RuntimeError, match="gradients"):
            _call_moe(
                x,
                weights,
                topk_ids,
                topk_weights.clone().requires_grad_(True),
                out=out,
                accumulate=True,
            )
        with pytest.raises(RuntimeError, match="autograd"):
            _call_moe(
                PreparedActivation(
                    format="convrot_int8",
                    data=torch.zeros((1, 128), dtype=torch.int8),
                    scale=torch.ones((1,), dtype=torch.float32, requires_grad=True),
                    logical_dtype=torch.float16,
                    leading_shape=(1,),
                    in_features=128,
                    group_size=64,
                ),
                trellis_weights,
                topk_ids,
                topk_weights.to(torch.float16),
            )
        with pytest.raises(RuntimeError, match="gradients"):
            _call_moe(
                x,
                weights,
                topk_ids,
                topk_weights,
                out=torch.zeros((1, 128), dtype=torch.bfloat16, requires_grad=True),
                accumulate=True,
            )
    assert torch.equal(out.view(torch.uint16), before_bits)


def test_rejected_inplace_calls_preserve_out_version() -> None:
    torch.manual_seed(22)
    weights = _make_moe_weights(
        3, 128, 128, weight_format="convrot_int8", group_size=64, dtype=torch.bfloat16, seed=21
    )
    x = torch.randn((1, 128), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.6, 0.4]], dtype=torch.bfloat16)
    alias_out = weights.gate_up_scale[0, :64].view(torch.bfloat16).view(1, 128)

    # Rejected mutating calls never bump out._version or break saved autograd graphs.
    for ctx_factory in (torch.enable_grad, torch.no_grad, torch.inference_mode):
        tracked_out = torch.ones((1, 128), dtype=torch.bfloat16)
        grad_leaf = torch.ones((1, 128), dtype=torch.bfloat16, requires_grad=True)
        saved = (grad_leaf * tracked_out).sum()
        with ctx_factory(), pytest.raises(ValueError, match="topk_ids"):
            _call_moe(x, weights, topk_ids.float(), topk_weights, out=tracked_out, accumulate=True)
        assert tracked_out._version == 0
        saved.backward()
        assert grad_leaf.grad is not None

        alias_before = alias_out.clone()
        alias_ver = alias_out._version
        with ctx_factory(), pytest.raises(ValueError, match="alias"):
            _call_moe(x, weights, topk_ids, topk_weights, out=alias_out)
        assert alias_out._version == alias_ver
        assert torch.equal(alias_out, alias_before)

    normal_out = torch.full_like(x, 3.0)
    normal_before = normal_out.clone()
    v_before = normal_out._version
    for ctx_factory in (torch.no_grad, torch.inference_mode):
        with (
            ctx_factory(),
            pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"),
        ):
            _call_moe(x, weights, topk_ids, topk_weights, out=normal_out)
        assert normal_out._version == v_before
        assert torch.equal(normal_out, normal_before)


@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [
        ("convrot_int8", 64),
        ("convrot_trellis", 64),
    ],
)
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)],
)
def test_reference_parity_formats_activations_and_gate_order(
    weight_format: MoEFormat,
    group_size: int,
    activation_fn: ActivationKind,
    up_first: bool,
) -> None:
    torch.manual_seed(30 + group_size + int(up_first))
    weights = _make_moe_weights(
        3,
        128,
        128,
        weight_format=weight_format,
        group_size=group_size,
        activation_fn=activation_fn,
        up_first=up_first,
        dtype=torch.bfloat16,
        seed=40 + group_size,
    )
    x = torch.randn((1, 128), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[2, 0]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.65, 0.35]], dtype=torch.bfloat16)

    actual = _reference_for_weights(x, weights, topk_ids, topk_weights)
    oracle = _independent_moe_oracle(x, weights, topk_ids, topk_weights)
    _assert_matches_reference(actual, oracle, weight_format=weight_format, dtype=torch.bfloat16)

    if weight_format == "convrot_int8" and activation_fn == "swiglu" and not up_first:
        w_scale_fp16 = _MoEFixture.from_quantized(
            torch.full((1, 128, 64), 1, dtype=torch.int8),
            torch.full((1, 128), 0.125, dtype=torch.float32),
            torch.full((1, 64, 64), 1, dtype=torch.int8),
            torch.full((1, 64), 1e4, dtype=torch.float32),
            logical_dtype=torch.float16,
            group_size=64,
        )
        x_scale = torch.ones((1, 64), dtype=torch.float16)
        s_ids = torch.zeros((1, 1), dtype=torch.int64)
        s_wts = torch.full((1, 1), 1e-4, dtype=torch.float16)
        out_fp32_route = _reference_for_weights(x_scale, w_scale_fp16, s_ids, s_wts)
        oracle_fp32_route = _independent_moe_oracle(x_scale, w_scale_fp16, s_ids, s_wts)
        assert torch.isfinite(out_fp32_route).all()
        assert torch.isfinite(oracle_fp32_route).all()
        torch.testing.assert_close(out_fp32_route, oracle_fp32_route, rtol=1e-2, atol=1.0)


def test_reference_up_first_symmetry() -> None:
    up_hp, down_hp = _make_dense_weights(2, 128, 128, dtype=torch.float32, seed=55)
    gate_half, up_half = up_hp.chunk(2, dim=1)
    swapped_hp = torch.cat([up_half, gate_half], dim=1).contiguous()
    w_gate_first = _MoEFixture.from_hp(
        up_hp, down_hp, weight_format="convrot_int8", group_size=64, up_first=False
    )
    w_up_first = _MoEFixture.from_hp(
        swapped_hp, down_hp, weight_format="convrot_int8", group_size=64, up_first=True
    )
    x = torch.randn((1, 128), dtype=torch.float32)
    topk_ids = torch.tensor([[0, 1]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.7, 0.3]], dtype=torch.float32)
    out_gate_first = _reference_for_weights(x, w_gate_first, topk_ids, topk_weights)
    out_up_first = _reference_for_weights(x, w_up_first, topk_ids, topk_weights)
    torch.testing.assert_close(out_gate_first, out_up_first, rtol=1e-5, atol=1e-5)


def test_reference_slot_indirection_misses_accumulate_and_strided_out() -> None:
    weights = _make_moe_weights(
        4, 128, 128, weight_format="convrot_int8", group_size=64, dtype=torch.float32, seed=71
    )
    x = torch.randn((1, 128), dtype=torch.float32)
    expert_to_slot = torch.tensor([2, -1, 0, -1, 3, -1], dtype=torch.int32)
    topk_ids = torch.tensor([[1, 2, 99, -2]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.2, 0.5, 0.2, 0.1]], dtype=torch.float32)

    backing = torch.full((1, 144), float("nan"), dtype=torch.float32)
    out_view = backing[:, :128]
    out_view.fill_(1.5)
    expected = _independent_moe_oracle(
        x,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=expert_to_slot,
        out=out_view,
        accumulate=True,
    )
    actual = moe_reference.moe_ffn_reference(
        x,
        topk_ids,
        topk_weights,
        weights.gate_up_qdata,
        weights.gate_up_scale,
        weights.down_qdata,
        weights.down_scale,
        expert_to_slot,
        out=out_view,
        accumulate=True,
        group_size=weights.group_size,
    )
    assert actual is out_view
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    assert torch.isnan(backing[:, 128:]).all()

    all_miss_ids = torch.tensor([[1, 3, -1, 42]], dtype=torch.int32)
    neg_zero = torch.full((1, 128), -0.0, dtype=torch.float32)
    moe_reference.moe_ffn_reference(
        x,
        all_miss_ids,
        topk_weights,
        weights.gate_up_qdata,
        weights.gate_up_scale,
        weights.down_qdata,
        weights.down_scale,
        expert_to_slot,
        out=neg_zero,
        accumulate=True,
        group_size=weights.group_size,
    )
    assert torch.signbit(neg_zero).all()

    zero_backing = torch.full((1, 144), float("nan"), dtype=torch.float32)
    zero_view = zero_backing[:, :128]
    moe_reference.moe_ffn_reference(
        x,
        all_miss_ids,
        topk_weights,
        weights.gate_up_qdata,
        weights.gate_up_scale,
        weights.down_qdata,
        weights.down_scale,
        expert_to_slot,
        out=zero_view,
        accumulate=False,
        group_size=weights.group_size,
    )
    assert torch.equal(zero_view, torch.zeros_like(zero_view))
    assert torch.isnan(zero_backing[:, 128:]).all()


@pytest.mark.gpu
@pytest.mark.skipif(not _INT8_MOE_GPU_AVAILABLE, reason="requires supported ConvRot INT8 GPU")
@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [
        ("convrot_int8", 64),
        ("convrot_trellis", 64),
    ],
)
def test_gpu_two_wave_prepared_input_accumulation_formats(
    weight_format: MoEFormat, group_size: int
) -> None:
    torch.manual_seed(92 + group_size)
    weights = _make_moe_weights(
        4,
        128,
        128,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.float16,
        device="cuda",
        seed=93 + group_size,
    )
    x = torch.randn((1, 128), device="cuda", dtype=torch.float16)
    topk_ids = torch.tensor([[0, 2, 3, 5]], device="cuda", dtype=torch.int64)
    topk_weights = torch.tensor([[0.4, 0.3, 0.2, 0.1]], device="cuda", dtype=torch.float16)

    full_map = torch.tensor([0, -1, 1, 2, -1, 3], device="cuda", dtype=torch.int64)
    wave1_map = torch.tensor([0, -1, 1, -1, -1, -1], device="cuda", dtype=torch.int64)
    wave2_map = torch.tensor([-1, -1, -1, 2, -1, 3], device="cuda", dtype=torch.int64)

    prepared = _prep_moe(x, weights)
    expected = _call_moe(prepared, weights, topk_ids, topk_weights, expert_to_slot=full_map)

    acc = torch.empty_like(x)
    _call_moe(
        prepared,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=wave1_map,
        out=acc,
        accumulate=False,
    )
    _call_moe(
        prepared,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=wave2_map,
        out=acc,
        accumulate=True,
    )
    rtol = 1e-2
    atol = 1e-2
    torch.testing.assert_close(acc, expected, rtol=rtol, atol=atol)

    # PreparedActivation owns an independent snapshot even when wave 1 writes out=x.
    x_inout = x.clone()
    prepared_inout = _prep_moe(x_inout, weights)
    _call_moe(
        prepared_inout,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=wave1_map,
        out=x_inout,
        accumulate=False,
    )
    _call_moe(
        prepared_inout,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=wave2_map,
        out=x_inout,
        accumulate=True,
    )
    torch.testing.assert_close(x_inout, expected, rtol=rtol, atol=atol)


def test_meta_dispatch_and_validation() -> None:
    # device="meta" dispatch for functional and in-place custom ops.
    meta_w = _MoEFixture.from_quantized(
        torch.empty((2, 256, 128), dtype=torch.int8, device="meta"),
        torch.empty((2, 256), dtype=torch.float32, device="meta"),
        torch.empty((2, 128, 128), dtype=torch.int8, device="meta"),
        torch.empty((2, 128), dtype=torch.float32, device="meta"),
        logical_dtype=torch.bfloat16,
        group_size=64,
    )
    meta_x = torch.empty((1, 128), dtype=torch.bfloat16, device="meta")
    meta_ids = torch.empty((1, 2), dtype=torch.int64, device="meta")
    meta_wts = torch.empty((1, 2), dtype=torch.bfloat16, device="meta")
    meta_out = _call_moe(meta_x, meta_w, meta_ids, meta_wts)
    assert meta_out.device.type == "meta"
    assert meta_out.shape == (1, 128)
    assert meta_out.dtype is torch.bfloat16
    meta_inplace = torch.empty_like(meta_x)
    assert (
        _call_moe(meta_x, meta_w, meta_ids, meta_wts, out=meta_inplace, accumulate=True)
        is meta_inplace
    )
    for ctx_factory in (torch.enable_grad, torch.no_grad, torch.inference_mode):
        v_meta = meta_inplace._version
        with ctx_factory(), pytest.raises(ValueError, match="topk_weights"):
            _call_moe(meta_x, meta_w, meta_ids, meta_wts.to(torch.int32), out=meta_inplace)
        assert meta_inplace._version == v_meta


@pytest.mark.gpu
@pytest.mark.skipif(not _INT8_MOE_GPU_AVAILABLE, reason="requires supported ConvRot INT8 GPU")
def test_gpu_empty_and_multi_row() -> None:
    weights = _make_moe_weights(
        2,
        128,
        128,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=105,
    )

    x_empty = torch.empty((0, 128), device="cuda", dtype=torch.bfloat16)
    ids_empty = torch.empty((0, 2), device="cuda", dtype=torch.int64)
    wts_empty = torch.empty((0, 2), device="cuda", dtype=torch.bfloat16)
    out_empty = torch.empty((0, 128), device="cuda", dtype=torch.bfloat16)
    assert (
        _call_moe(x_empty, weights, ids_empty, wts_empty, out=out_empty, accumulate=True)
        is out_empty
    )

    x_one = torch.randn((1, 128), device="cuda", dtype=torch.bfloat16)
    ids_k0 = torch.empty((1, 0), device="cuda", dtype=torch.int64)
    wts_k0 = torch.empty((1, 0), device="cuda", dtype=torch.bfloat16)
    neg_zero = torch.full((1, 128), -0.0, device="cuda", dtype=torch.bfloat16)
    _call_moe(x_one, weights, ids_k0, wts_k0, out=neg_zero, accumulate=True)
    assert torch.signbit(neg_zero).all()

    up_e0, down_e0 = _make_dense_weights(0, 128, 128, dtype=torch.bfloat16, device="cuda", seed=106)
    w_s0 = _MoEFixture.from_hp(up_e0, down_e0, weight_format="convrot_int8", group_size=64)
    empty_slot_out = torch.full((1, 128), 7.0, device="cuda", dtype=torch.bfloat16)
    _call_moe(
        x_one,
        w_s0,
        torch.tensor([[0]], device="cuda", dtype=torch.int64),
        torch.tensor([[1.0]], device="cuda", dtype=torch.bfloat16),
        out=empty_slot_out,
        accumulate=False,
    )
    assert torch.equal(empty_slot_out, torch.zeros_like(empty_slot_out))

    # Multi-row 2-D and 3-D shapes match reference.
    x_2d = torch.randn((2, 128), device="cuda", dtype=torch.bfloat16)
    ids_2d = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.int64)
    wts_2d = torch.tensor([[0.6, 0.4], [0.25, 0.75]], device="cuda", dtype=torch.bfloat16)
    actual_2d = _call_moe(x_2d, weights, ids_2d, wts_2d)
    expected_2d = _reference_for_weights(x_2d, weights, ids_2d, wts_2d)
    _assert_matches_reference(
        actual_2d, expected_2d, weight_format="convrot_int8", dtype=torch.bfloat16
    )

    x_3d = x_2d.unsqueeze(0)
    actual_3d = _call_moe(x_3d, weights, ids_2d.unsqueeze(0), wts_2d.unsqueeze(0))
    assert actual_3d.shape == (1, 2, 128)
    _assert_matches_reference(
        actual_3d, expected_2d.unsqueeze(0), weight_format="convrot_int8", dtype=torch.bfloat16
    )


def test_overlapping_out_and_weight_aliasing_rejected_before_mutation() -> None:
    # Reject overlapping output rows before mutation.
    w_overlap = _make_moe_weights(
        2, 64, 64, weight_format="convrot_int8", group_size=64, dtype=torch.float32, seed=120
    )
    x3 = torch.randn((3, 64), dtype=torch.float32)
    ids3 = torch.tensor([[0, 1], [1, 0], [0, 0]], dtype=torch.int64)
    wts3 = torch.tensor([[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]], dtype=torch.float32)

    expand_backing = torch.full((1, 64), 3.25, dtype=torch.float32)
    with pytest.raises(ValueError, match="overlap"):
        _call_moe(x3, w_overlap, ids3, wts3, out=expand_backing.expand(3, 64), accumulate=False)
    assert torch.equal(expand_backing, torch.full((1, 64), 3.25, dtype=torch.float32))

    half_stride_backing = torch.full((4, 64), 2.5, dtype=torch.float32)
    with pytest.raises(ValueError, match="overlap"):
        _call_moe(
            x3,
            w_overlap,
            ids3,
            wts3,
            out=torch.as_strided(half_stride_backing, (3, 64), (32, 1)),
            accumulate=True,
        )
    assert torch.equal(half_stride_backing, torch.full((4, 64), 2.5, dtype=torch.float32))

    # out aliasing weight storage is rejected before mutation (including empty routing).
    x1 = torch.randn((1, 64), dtype=torch.float32)
    ids1 = torch.tensor([[0, 1]], dtype=torch.int64)
    aliased_scale_backing = torch.ones((2, 64), dtype=torch.float32)
    w_int8 = _MoEFixture.from_quantized(
        torch.zeros((2, 128, 64), dtype=torch.int8),
        torch.ones((2, 128), dtype=torch.float32),
        torch.zeros((2, 64, 64), dtype=torch.int8),
        aliased_scale_backing,
        logical_dtype=torch.float32,
        group_size=64,
    )
    with pytest.raises(ValueError, match="alias weight storage"):
        _call_moe(x1, w_int8, ids1[:, :0], wts3[:1, :0], out=aliased_scale_backing[:1])
    assert torch.equal(aliased_scale_backing, torch.ones((2, 64), dtype=torch.float32))

    # aot_eager functionalization must also reject weight-aliasing out before copying back.
    @torch.compile(fullgraph=True, backend="aot_eager")
    def compiled_weight_alias(inp: torch.Tensor) -> torch.Tensor:
        return _call_moe(inp, w_int8, ids1, wts3[:1], out=aliased_scale_backing[1:])

    with pytest.raises(Exception, match="alias weight storage"):
        compiled_weight_alias(x1)
    assert torch.equal(aliased_scale_backing, torch.ones((2, 64), dtype=torch.float32))


@pytest.mark.gpu
@pytest.mark.skipif(not _INT8_MOE_GPU_AVAILABLE, reason="requires supported ConvRot INT8 GPU")
def test_gpu_noncontiguous_inputs_and_aliasing_guards() -> None:
    for weight_format, group_size in (
        ("convrot_int8", 64),
        ("convrot_trellis", 64),
    ):
        torch.manual_seed(115 + group_size)
        weights = _make_moe_weights(
            3,
            64,
            64,
            weight_format=weight_format,  # type: ignore[arg-type]
            group_size=group_size,
            dtype=torch.bfloat16,
            device="cuda",
            seed=116 + group_size,
        )
        # 2-D transposed input with stride (1, 3) and 3-D transposed input.
        x_2d_t = torch.randn((64, 3), device="cuda", dtype=torch.bfloat16).t()
        ids_2d = torch.tensor([[0, 2], [1, 0], [2, 1]], device="cuda", dtype=torch.int64)
        wts_2d = torch.tensor(
            [[0.6, 0.4], [0.5, 0.5], [0.3, 0.7]], device="cuda", dtype=torch.bfloat16
        )
        out_2d = _call_moe(x_2d_t, weights, ids_2d, wts_2d)
        assert out_2d.is_contiguous()
        _assert_matches_reference(
            out_2d,
            _reference_for_weights(x_2d_t, weights, ids_2d, wts_2d),
            weight_format=weight_format,  # type: ignore[arg-type]
            dtype=torch.bfloat16,
        )

        x_3d_t = torch.randn((2, 3, 64), device="cuda", dtype=torch.bfloat16).transpose(0, 1)
        ids_3d = torch.tensor([[[0, 1], [1, 2]], [[2, 0], [0, 2]], [[1, 0], [2, 1]]], device="cuda")
        wts_3d = torch.full((3, 2, 2), 0.5, device="cuda", dtype=torch.bfloat16)
        out_3d = _call_moe(x_3d_t, weights, ids_3d, wts_3d)
        assert out_3d.shape == (3, 2, 64)
        assert out_3d.is_contiguous()
        _assert_matches_reference(
            out_3d,
            _reference_for_weights(x_3d_t, weights, ids_3d, wts_3d),
            weight_format=weight_format,  # type: ignore[arg-type]
            dtype=torch.bfloat16,
        )

    w_tr = _make_trellis_moe_weights(
        2, 64, 64, group_size=64, dtype=torch.float32, device="cuda", seed=122
    )
    ids3 = torch.tensor([[0, 1], [1, 0], [0, 0]], device="cuda", dtype=torch.int64)
    wts3 = torch.tensor([[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]], device="cuda", dtype=torch.float32)

    # Shifted input/out and prepared/out aliasing preserves correctness.
    buf = torch.randn((4, 64), device="cuda", dtype=torch.float32)
    x_shift = buf[:-1]
    out_shift = buf[1:]
    expected_shift = _reference_for_weights(x_shift, w_tr, ids3, wts3)
    _call_moe(x_shift, w_tr, ids3, wts3, out=out_shift, accumulate=False)
    _assert_matches_reference(
        out_shift, expected_shift, weight_format="convrot_trellis", dtype=torch.float32
    )

    buf_prep = torch.randn((4, 64), device="cuda", dtype=torch.float32)
    x_prep_shift = buf_prep[:-1]
    prep_shift = _prep_moe(x_prep_shift, w_tr)
    out_prep_shift = buf_prep[1:]
    expected_prep_shift = _reference_for_weights(
        x_prep_shift, w_tr, ids3, wts3, prepared=prep_shift
    )
    _call_moe(prep_shift, w_tr, ids3, wts3, out=out_prep_shift)
    _assert_matches_reference(
        out_prep_shift, expected_prep_shift, weight_format="convrot_trellis", dtype=torch.float32
    )

    # out aliasing routing weights preserves routing reads.
    wts_alias_buf = torch.tensor([[0.6, 0.4] + [0.0] * 62], device="cuda", dtype=torch.float32)
    x1 = torch.randn((1, 64), device="cuda", dtype=torch.float32)
    ids1 = torch.tensor([[0, 1]], device="cuda", dtype=torch.int64)
    expected_alias = _reference_for_weights(x1, w_tr, ids1, wts_alias_buf[:, :2].clone())
    _call_moe(x1, w_tr, ids1, wts_alias_buf[:, :2], out=wts_alias_buf, accumulate=False)
    _assert_matches_reference(
        wts_alias_buf, expected_alias, weight_format="convrot_trellis", dtype=torch.float32
    )

    # Exact M=1 in-place out is input stays valid (including with PreparedActivation).
    x_inplace = x1.clone()
    expected_m1_inplace = _reference_for_weights(x_inplace, w_tr, ids1, wts3[:1])
    assert _call_moe(x_inplace, w_tr, ids1, wts3[:1], out=x_inplace) is x_inplace
    _assert_matches_reference(
        x_inplace, expected_m1_inplace, weight_format="convrot_trellis", dtype=torch.float32
    )

    x_alias_prep = x1.clone()
    prep_inplace = _prep_moe(x_alias_prep, w_tr)
    assert (
        _call_moe(
            prep_inplace,
            w_tr,
            ids1,
            wts3[:1],
            out=x_alias_prep,
        )
        is x_alias_prep
    )
    _assert_matches_reference(
        x_alias_prep, expected_m1_inplace, weight_format="convrot_trellis", dtype=torch.float32
    )


def test_cpu_inference_mode_and_direct_custom_ops() -> None:
    weights = _make_trellis_moe_weights(2, 64, 64, group_size=16, dtype=torch.float16, seed=130)
    trellis_kwargs = {
        "group_size": weights.group_size,
        "activation": weights.activation_fn,
        "up_first": weights.up_first,
        "gate_up_block_scales": weights.gate_up_block_scales,
        "down_block_scales": weights.down_block_scales,
        "gate_up_row_offsets": weights.gate_up_row_offsets,
        "down_row_offsets": weights.down_row_offsets,
        "gate_up_slot_offsets": weights.gate_up_slot_offsets,
        "down_slot_offsets": weights.down_slot_offsets,
        "gate_up_block_size": weights.gate_up_block_size,
        "down_block_size": weights.down_block_size,
    }
    x = torch.randn((1, 64), dtype=torch.float16)
    ids = torch.tensor([[0, 1]], dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], dtype=torch.float16)

    with torch.inference_mode():
        inf_out = torch.full((2, 64), 4.0, dtype=torch.float16)
    x2 = torch.randn((2, 64), dtype=torch.float16)
    ids2 = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    wts2 = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float16)
    with pytest.raises(RuntimeError, match="InferenceMode"):
        _call_moe(x2, weights, ids2, wts2, out=inf_out, accumulate=False)
    assert torch.equal(inf_out, torch.full((2, 64), 4.0, dtype=torch.float16))

    with pytest.raises(RuntimeError, match="InferenceMode"):
        _call_moe(x2, weights, ids2[:, :0], wts2[:, :0], out=inf_out, accumulate=False)
    assert torch.equal(inf_out, torch.full((2, 64), 4.0, dtype=torch.float16))

    # Direct custom-op validation before mutation.
    bad_out = torch.full((1, 5), 9.0, dtype=torch.float16)
    with pytest.raises(ValueError, match="out tensor"):
        torch.ops.piper_kernels.moe_ffn_(
            x,
            ids[:, :0],
            wts[:, :0],
            weights.gate_up_qdata,
            weights.gate_up_scale,
            weights.down_qdata,
            weights.down_scale,
            bad_out,
            **trellis_kwargs,
        )
    assert torch.equal(bad_out, torch.full((1, 5), 9.0, dtype=torch.float16))

    # Dangling prepared_scale and unquantized non-None scale rejection.
    unquant_w = _make_moe_weights(
        2, 64, 64, weight_format="unquantized", group_size=0, dtype=torch.float16, seed=82
    )
    with torch.enable_grad(), pytest.raises(ValueError, match="scale must be None"):
        _call_moe(
            PreparedActivation(
                format="dense",
                data=torch.zeros((1, 64), dtype=torch.float16),
                scale=torch.ones((1,), dtype=torch.float32, requires_grad=True),
                logical_dtype=torch.float16,
                leading_shape=(1,),
                in_features=64,
                group_size=0,
            ),
            unquant_w,
            ids,
            wts,
        )
    with pytest.raises(ValueError, match="scale must be None"):
        torch.ops.piper_kernels.moe_ffn(
            x,
            ids,
            wts,
            weights.gate_up_qdata,
            weights.gate_up_scale,
            weights.down_qdata,
            weights.down_scale,
            prepared_scale=torch.ones((1,), dtype=torch.float32),
            **trellis_kwargs,
        )

    # Direct custom ops also enforce inference-only autograd guards.
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="gradients"):
            torch.ops.piper_kernels.moe_ffn(
                x.clone().requires_grad_(True),
                ids,
                wts,
                weights.gate_up_qdata,
                weights.gate_up_scale,
                weights.down_qdata,
                weights.down_scale,
                **trellis_kwargs,
            )
        grad_out = torch.ones_like(x, requires_grad=True)
        with pytest.raises(RuntimeError, match="gradients"):
            torch.ops.piper_kernels.moe_ffn_(
                x,
                ids,
                wts,
                weights.gate_up_qdata,
                weights.gate_up_scale,
                weights.down_qdata,
                weights.down_scale,
                grad_out,
                **trellis_kwargs,
            )
        assert torch.equal(grad_out, torch.ones_like(grad_out))
        assert grad_out._version == 0


def test_cpu_metadata_and_autocast_edge_cases() -> None:
    weights = _make_moe_weights(
        2, 64, 64, weight_format="convrot_int8", group_size=16, dtype=torch.float16, seed=132
    )
    x = torch.randn((1, 64), dtype=torch.float16)
    ids = torch.tensor([[0, 1]], dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], dtype=torch.float16)

    with pytest.raises(TypeError, match="bool"):
        _call_moe(
            x,
            weights,
            ids,
            wts,
            out=torch.empty_like(x),
            accumulate=torch.tensor(True),  # type: ignore[arg-type]
        )

    neg_backing = torch.full((1, 64), 2.0, dtype=torch.float16)
    with pytest.raises(ValueError, match="negated or conjugated"):
        _call_moe(x, weights, ids, wts, out=torch._neg_view(neg_backing), accumulate=False)
    assert torch.equal(neg_backing, torch.full((1, 64), 2.0, dtype=torch.float16))

    raw_x = torch.randn((1, 64), dtype=torch.float16)
    raw_wts = torch.tensor([[0.6, 0.4]], dtype=torch.float16)
    assert torch.equal(
        _reference_for_weights(torch._neg_view(raw_x), weights, ids, torch._neg_view(raw_wts)),
        _reference_for_weights(-raw_x, weights, ids, -raw_wts),
    )

    up_ok, down_ok = _make_dense_weights(1, 64, 64, dtype=torch.float16, seed=131)
    with pytest.raises(TypeError, match="bool"):
        moe_ffn(x, up_ok, down_ok, ids, wts, up_first=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strided"):
        ConvRotInt8Tensor.from_hp(up_ok.to_sparse(), group_size=64)

    # Post-rotation overflow in from_hp raises ValueError.
    sign16 = torch.tensor(
        [1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, -1, -1, -1, 1], dtype=torch.float32
    )
    up_overflow = sign16.repeat(1, 32, 1) * 1e38
    with pytest.raises(ValueError, match="non-finite"):
        ConvRotInt8Tensor.from_hp(up_overflow, group_size=16)

    # INT8 reduction width limit on meta device (K > 131_071 rejected by moe_ffn).
    wide_gu = ConvRotInt8Tensor.from_quantized(
        torch.empty((1, 32, 131_328), dtype=torch.int8, device="meta"),
        torch.empty((1, 32), dtype=torch.float32, device="meta"),
        group_size=16,
        logical_dtype=torch.bfloat16,
    )
    wide_dn = ConvRotInt8Tensor.from_quantized(
        torch.empty((1, 131_328, 16), dtype=torch.int8, device="meta"),
        torch.empty((1, 131_328), dtype=torch.float32, device="meta"),
        group_size=16,
        logical_dtype=torch.bfloat16,
    )
    with pytest.raises(ValueError, match="131071"):
        moe_ffn(
            torch.empty((1, 131_328), dtype=torch.bfloat16, device="meta"),
            wide_gu,
            wide_dn,
            torch.empty((1, 1), dtype=torch.int64, device="meta"),
            torch.empty((1, 1), dtype=torch.bfloat16, device="meta"),
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _INT8_MOE_GPU_AVAILABLE, reason="requires supported ConvRot INT8 GPU")
def test_gpu_autocast_and_bf16_rounding_parity() -> None:
    weights = _make_trellis_moe_weights(
        2, 64, 64, group_size=16, dtype=torch.float16, device="cuda", seed=132
    )
    x = torch.randn((1, 64), device="cuda", dtype=torch.float16)
    ids = torch.tensor([[0, 1]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.float16)

    # BF16 autocast preserves FP32 behavior across both ConvRot formats and prepared reuse.
    w_int8_ac = _make_moe_weights(
        1,
        16,
        16,
        weight_format="convrot_int8",
        group_size=16,
        dtype=torch.float32,
        device="cuda",
        seed=134,
    )
    x_ac = torch.full((1, 16), 1.001, device="cuda", dtype=torch.float32)
    ids_ac = torch.zeros((1, 1), device="cuda", dtype=torch.int64)
    wts_ac = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        prep_autocast = _prep_moe(x, weights)
        assert prep_autocast.data.dtype is (
            torch.int8 if prep_autocast.format == "convrot_int8" else torch.float32
        )
        out_autocast = _call_moe(prep_autocast, weights, ids, wts)
        assert out_autocast.dtype is torch.float16
        assert torch.equal(out_autocast, _call_moe(x, weights, ids, wts))

        prep_int8_ac = _prep_moe(x_ac, w_int8_ac)
        out_int8_ac = _call_moe(prep_int8_ac, w_int8_ac, ids_ac, wts_ac)
        assert torch.equal(out_int8_ac, _call_moe(x_ac, w_int8_ac, ids_ac, wts_ac))

    # BF16 ConvRot Trellis prepared vs unprepared parity on a rounding-sensitive group-16 vector.
    w_bf16 = _make_trellis_moe_weights(
        2,
        16,
        16,
        group_size=16,
        dtype=torch.bfloat16,
        device="cuda",
        seed=133,
    )
    x_round = torch.zeros((1, 16), device="cuda", dtype=torch.bfloat16)
    x_round[0, :4] = torch.tensor(
        [-515.0, -517.0, 257.0, -259.0], device="cuda", dtype=torch.bfloat16
    )
    prep_bf16 = _prep_moe(x_round, w_bf16)
    assert prep_bf16.data.dtype is (
        torch.int8 if prep_bf16.format == "convrot_int8" else torch.float32
    )
    assert torch.equal(
        _call_moe(prep_bf16, w_bf16, ids, wts.to(torch.bfloat16)),
        _call_moe(x_round, w_bf16, ids, wts.to(torch.bfloat16)),
    )


def test_faketensor_cuda_prepare_and_moe_ffn_all_formats() -> None:
    # FakeTensorMode on cuda covers prepare_input and moe_ffn without touching GPU drivers.
    for fmt, gs in (
        ("convrot_int8", 64),
        ("convrot_trellis", 64),
    ):
        w_fmt = _make_moe_weights(
            2,
            64,
            64,
            weight_format=fmt,  # type: ignore[arg-type]
            group_size=gs,
            dtype=torch.bfloat16,
            seed=140 + gs,
        )
        with FakeTensorMode() as fake_mode, forbid_triton_driver():
            fx = torch.empty((1, 64), device="cuda", dtype=torch.bfloat16)
            fids = torch.empty((1, 2), device="cuda", dtype=torch.int64)
            fwts = torch.empty((1, 2), device="cuda", dtype=torch.bfloat16)
            fake_w = _MoEFixture.from_quantized(
                fake_mode.from_tensor(w_fmt.gate_up_qdata).to("cuda"),
                fake_mode.from_tensor(w_fmt.gate_up_scale).to("cuda"),
                fake_mode.from_tensor(w_fmt.down_qdata).to("cuda"),
                fake_mode.from_tensor(w_fmt.down_scale).to("cuda"),
                logical_dtype=torch.bfloat16,
                group_size=w_fmt.group_size,
                gate_up_block_scales=(
                    None
                    if w_fmt.gate_up_block_scales is None
                    else fake_mode.from_tensor(w_fmt.gate_up_block_scales).to("cuda")
                ),
                down_block_scales=(
                    None
                    if w_fmt.down_block_scales is None
                    else fake_mode.from_tensor(w_fmt.down_block_scales).to("cuda")
                ),
                gate_up_row_offsets=(
                    None
                    if w_fmt.gate_up_row_offsets is None
                    else fake_mode.from_tensor(w_fmt.gate_up_row_offsets).to("cuda")
                ),
                down_row_offsets=(
                    None
                    if w_fmt.down_row_offsets is None
                    else fake_mode.from_tensor(w_fmt.down_row_offsets).to("cuda")
                ),
                gate_up_slot_offsets=(
                    None
                    if w_fmt.gate_up_slot_offsets is None
                    else fake_mode.from_tensor(w_fmt.gate_up_slot_offsets).to("cuda")
                ),
                down_slot_offsets=(
                    None
                    if w_fmt.down_slot_offsets is None
                    else fake_mode.from_tensor(w_fmt.down_slot_offsets).to("cuda")
                ),
                gate_up_block_size=w_fmt.gate_up_block_size,
                down_block_size=w_fmt.down_block_size,
            )
            fprep = _prep_moe(fx, fake_w)
            fout = _call_moe(fprep, fake_w, fids, fwts)
            assert fout.shape == (1, 64)
            assert fout.dtype is torch.bfloat16
            assert fout.device.type == "cuda"


def test_moe_import_avoids_cuda_probes_and_rejects_cpu_compute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CPU MoE compute rejects cleanly without CUDA probes or output mutation.

    Cold-process import isolation (torchao-free, lazy DTensor, zero CUDA init) is
    verified in tests/triton/test_optional_dependencies.py.
    """
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda *_a: (_ for _ in ()).throw(AssertionError("probe")),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_a: (_ for _ in ()).throw(AssertionError("probe")),
    )
    assert PreparedActivation.__name__ == "PreparedActivation"
    torch.manual_seed(7)
    gate_up_hp = torch.randn((3, 256, 128), dtype=torch.bfloat16) * 0.1
    down_hp = torch.randn((3, 128, 128), dtype=torch.bfloat16) * 0.1
    gu_int8 = ConvRotInt8Tensor.from_hp(gate_up_hp, group_size=64)
    dn_int8 = ConvRotInt8Tensor.from_hp(down_hp, group_size=64)
    assert gu_int8.shape == (3, 256, 128)
    x = torch.randn((1, 128), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 2, 1]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.5, 0.5, 0.25]], dtype=torch.bfloat16)
    out = torch.full((1, 128), 0.25, dtype=torch.bfloat16)
    out_before = out.clone()
    v_before = out._version
    for call in (
        lambda: prepare_input(x, gu_int8),
        lambda: moe_ffn(x, gu_int8, dn_int8, topk_ids, topk_weights, out=out, accumulate=True),
    ):
        with pytest.raises(ValueError, match=r"CUDA|GPU|device|CPU|supported"):
            call()
    assert torch.equal(out, out_before)
    assert out._version == v_before


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_reference_trellis_layouts_dtypes_block_sizes(
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(145 + int(dtype is torch.float16))
    # Distinct up/down block sizes (256 vs 128) across asymmetric 1-D slots.
    weights = _make_trellis_moe_weights(
        3,
        256,
        128,
        group_size=64,
        dtype=dtype,
        seed=150,
    )
    assert weights.weight_format == "convrot_trellis"
    assert weights.num_slots == 3
    assert weights.hidden_size == 256
    assert weights.intermediate_size == 128
    assert weights.gate_up_block_size == 256
    assert weights.down_block_size == 128

    x = torch.randn((2, 256), dtype=dtype)
    topk_ids = torch.tensor([[2, 0], [1, 1]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=dtype)
    expected = _reference_for_weights(x, weights, topk_ids, topk_weights)
    oracle = _independent_moe_oracle(x, weights, topk_ids, topk_weights)
    _assert_matches_reference(expected, oracle, weight_format="convrot_trellis", dtype=dtype)

    if dtype is torch.bfloat16:
        # Non-power-of-two matrix widths (448, 192) resolve to power-of-two block_size = 64.
        weights_64 = _make_trellis_moe_weights(
            2,
            448,
            192,
            group_size=16,
            activation_fn="gelu_tanh",
            dtype=dtype,
            seed=151,
        )
        assert weights_64.gate_up_block_size == 64
        assert weights_64.down_block_size == 64
        x_64 = torch.randn((1, 448), dtype=dtype)
        ids_64 = torch.tensor([[1, 0]], dtype=torch.int64)
        wts_64 = torch.tensor([[0.55, 0.45]], dtype=dtype)
        ref_64 = _reference_for_weights(x_64, weights_64, ids_64, wts_64)
        oracle_64 = _independent_moe_oracle(x_64, weights_64, ids_64, wts_64)
        _assert_matches_reference(ref_64, oracle_64, weight_format="convrot_trellis", dtype=dtype)


def test_cpu_trellis_validation_and_empty_hp() -> None:
    # 3-D ConvRotTrellisTensor.from_hp validates arguments and builds num_slots=0 storage.
    empty_up, empty_dn = _make_dense_weights(0, 256, 256, dtype=torch.bfloat16, seed=152)
    empty_gu = ConvRotTrellisTensor.from_hp(empty_up, group_size=64, code_bits=4.5)
    empty_dn_w = ConvRotTrellisTensor.from_hp(empty_dn, group_size=64, code_bits=4.5)
    empty_var = ConvRotTrellisTensor.from_hp(
        empty_up,
        group_size=64,
        code_bits=torch.empty((0, 512), dtype=torch.float32),
        block_size=128,
    )
    assert empty_gu.shape == (0, 512, 256)
    assert empty_dn_w.shape == (0, 256, 256)
    assert empty_gu.bitstreams.ndim == 1
    assert empty_dn_w.bitstreams.ndim == 1
    assert empty_gu.row_offsets.shape == (0, 513)
    assert empty_dn_w.row_offsets.shape == (0, 257)
    assert empty_gu.slot_offsets is not None
    assert empty_gu.slot_offsets.shape == (0,)
    assert empty_dn_w.slot_offsets is not None
    assert empty_dn_w.slot_offsets.shape == (0,)
    assert empty_gu.block_size == 256
    assert empty_dn_w.block_size == 256
    assert empty_var.block_size == 128
    assert empty_var.block_scales.shape == (0, 512, 2)

    with pytest.raises(ValueError, match="code_bits for block size 256"):
        ConvRotTrellisTensor.from_hp(empty_up, group_size=64, code_bits=4.3)
    with pytest.raises(ValueError, match=r"must have shape \(0, 512\)"):
        ConvRotTrellisTensor.from_hp(
            empty_up, group_size=64, code_bits=torch.empty((1, 512), dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="do not support act_per_tensor_scale"):
        ConvRotTrellisTensor.from_hp(
            empty_up,
            group_size=64,
            code_bits=4.5,
            act_per_tensor_scale=torch.tensor(1.0, dtype=torch.float32),
        )

    weights = _make_trellis_moe_weights(
        2,
        128,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        seed=154,
    )
    assert weights.gate_up_block_scales is not None
    assert weights.down_block_scales is not None
    assert weights.gate_up_scale is not None
    assert weights.down_scale is not None
    assert weights.gate_up_row_offsets is not None
    assert weights.down_row_offsets is not None
    assert weights.gate_up_slot_offsets is not None
    assert weights.down_slot_offsets is not None

    # Storage, missing slot_offsets, wrong ndim, dtype, and 4-byte alignment validation errors.
    with pytest.raises(ValueError, match="require slot_offsets"):
        ConvRotTrellisTensor.from_quantized(
            weights.down_qdata,
            weights.down_block_scales,
            weights.down_scale,
            weights.down_row_offsets,
            block_size=128,
            group_size=64,
            logical_dtype=torch.bfloat16,
            slot_offsets=None,
        )
    with pytest.raises(ValueError, match="1-D uint8 tensor"):
        ConvRotTrellisTensor.from_quantized(
            weights.gate_up_qdata.unsqueeze(0),
            weights.gate_up_block_scales,
            weights.gate_up_scale,
            weights.gate_up_row_offsets,
            block_size=128,
            group_size=64,
            logical_dtype=torch.bfloat16,
            slot_offsets=weights.gate_up_slot_offsets,
        )
    with pytest.raises(ValueError, match="slot_offsets must be int64"):
        ConvRotTrellisTensor.from_quantized(
            weights.down_qdata,
            weights.down_block_scales,
            weights.down_scale,
            weights.down_row_offsets,
            block_size=128,
            group_size=64,
            logical_dtype=torch.bfloat16,
            slot_offsets=torch.zeros((2,), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="byte length must be a multiple of 4"):
        ConvRotTrellisTensor.from_quantized(
            torch.zeros((weights.gate_up_qdata.shape[0] + 2,), dtype=torch.uint8),
            weights.gate_up_block_scales,
            weights.gate_up_scale,
            weights.gate_up_row_offsets,
            block_size=128,
            group_size=64,
            logical_dtype=torch.bfloat16,
            slot_offsets=weights.gate_up_slot_offsets,
        )
    unaligned_1d = torch.zeros((weights.gate_up_qdata.shape[0] + 4,), dtype=torch.uint8)[
        1 : 1 + weights.gate_up_qdata.shape[0]
    ]
    with pytest.raises(ValueError, match="storage offset must be 4-byte aligned"):
        ConvRotTrellisTensor.from_quantized(
            unaligned_1d,
            weights.gate_up_block_scales,
            weights.gate_up_scale,
            weights.gate_up_row_offsets,
            block_size=128,
            group_size=64,
            logical_dtype=torch.bfloat16,
            slot_offsets=weights.gate_up_slot_offsets,
        )

    bad_offset_w = _MoEFixture.from_quantized(
        weights.gate_up_qdata,
        weights.gate_up_scale,
        weights.down_qdata,
        weights.down_scale,
        logical_dtype=torch.bfloat16,
        group_size=64,
        gate_up_block_scales=weights.gate_up_block_scales,
        down_block_scales=weights.down_block_scales,
        gate_up_row_offsets=weights.gate_up_row_offsets,
        down_row_offsets=weights.down_row_offsets,
        gate_up_slot_offsets=torch.tensor([-1, 0], dtype=torch.int64),
        down_slot_offsets=weights.down_slot_offsets,
        gate_up_block_size=128,
        down_block_size=128,
    )
    # Negative slot_offsets violate caller preconditions (no host readback);
    # reference clamps safely.
    bad_offset_out = _reference_for_weights(
        torch.randn((1, 128), dtype=torch.bfloat16),
        bad_offset_w,
        torch.tensor([[0, 1]], dtype=torch.int64),
        torch.tensor([[0.5, 0.5]], dtype=torch.bfloat16),
    )
    assert bad_offset_out.shape == (1, 128)
    assert bad_offset_out.dtype == torch.bfloat16
    assert torch.isfinite(bad_offset_out).all()


def test_cpu_trellis_aliasing_and_autograd_guards() -> None:
    weights = _make_trellis_moe_weights(
        2,
        128,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        seed=154,
    )
    x = torch.randn((1, 128), dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1]], dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], dtype=torch.bfloat16)
    out = torch.full((1, 128), 3.0, dtype=torch.bfloat16)
    before = out.clone()

    # Prepared input validation & leaving caller out untouched.
    for bad_prep in (
        PreparedActivation(
            format="convrot_int8",
            data=torch.zeros((1, 128), dtype=torch.int8),
            scale=None,
            logical_dtype=torch.bfloat16,
            leading_shape=(1,),
            in_features=128,
            group_size=64,
        ),
        PreparedActivation(
            format="convrot_int8",
            data=torch.zeros((1, 128), dtype=torch.float32),
            scale=torch.ones((1,), dtype=torch.float32),
            logical_dtype=torch.bfloat16,
            leading_shape=(1,),
            in_features=128,
            group_size=64,
        ),
        PreparedActivation(
            format="dense",
            data=torch.zeros((1, 128), dtype=torch.bfloat16),
            scale=None,
            logical_dtype=torch.bfloat16,
            leading_shape=(1,),
            in_features=128,
            group_size=0,
        ),
        PreparedActivation(
            format="convrot_int8",
            data=torch.zeros((1, 128), dtype=torch.int8),
            scale=torch.ones((1,), dtype=torch.float32),
            logical_dtype=torch.bfloat16,
            leading_shape=(1,),
            in_features=128,
            group_size=16,
        ),
    ):
        with pytest.raises(ValueError, match=r"(PreparedActivation|scale must be None)"):
            _call_moe(bad_prep, weights, ids, wts, out=out, accumulate=True)
        assert torch.equal(out, before)

    # Valid INT8 PreparedActivation is accepted by ConvRot Trellis reference execution.
    valid_int8_prep = PreparedActivation(
        format="convrot_int8",
        data=torch.zeros((1, 128), dtype=torch.int8),
        scale=torch.ones((1,), dtype=torch.float32),
        logical_dtype=torch.bfloat16,
        leading_shape=(1,),
        in_features=128,
        group_size=64,
    )
    int8_prep_out = _reference_for_weights(x, weights, ids, wts, prepared=valid_int8_prep)
    assert torch.equal(int8_prep_out, torch.zeros_like(x))

    # Autograd guard on scale.
    with torch.enable_grad():
        assert weights.gate_up_block_scales is not None
        with pytest.raises(RuntimeError, match="autograd"):
            torch.ops.piper_kernels.moe_ffn(
                x,
                ids,
                wts,
                weights.gate_up_qdata,
                weights.gate_up_scale.clone().requires_grad_(True),
                weights.down_qdata,
                weights.down_scale,
                group_size=64,
                gate_up_block_scales=weights.gate_up_block_scales,
                down_block_scales=weights.down_block_scales,
                gate_up_row_offsets=weights.gate_up_row_offsets,
                down_row_offsets=weights.down_row_offsets,
                gate_up_slot_offsets=weights.gate_up_slot_offsets,
                down_slot_offsets=weights.down_slot_offsets,
                gate_up_block_size=128,
                down_block_size=128,
            )

    # Out aliasing any trellis metadata tensor is rejected before mutation.
    buf = torch.ones((4096,), dtype=torch.uint8)
    out_alias = buf[:256].view(torch.bfloat16).view(1, 128)
    assert weights.gate_up_block_scales is not None
    assert weights.down_block_scales is not None
    assert weights.gate_up_row_offsets is not None
    assert weights.down_row_offsets is not None
    assert weights.gate_up_slot_offsets is not None
    alias_bs_up = buf[:512].view(2, 256, 1)
    alias_bs_dn = buf[:256].view(2, 128, 1)
    alias_ro_up = buf[: 2 * 257 * 4].view(torch.int32).view(2, 257)
    alias_ro_dn = buf[: 2 * 129 * 4].view(torch.int32).view(2, 129)
    alias_so = buf[:16].view(torch.int64).zero_()
    alias_cases: list[dict[str, object]] = [
        {"gate_up_block_scales": alias_bs_up},
        {"down_block_scales": alias_bs_dn},
        {"gate_up_row_offsets": alias_ro_up},
        {"down_row_offsets": alias_ro_dn},
        {"gate_up_slot_offsets": alias_so},
        {"down_slot_offsets": alias_so},
    ]
    for overrides in alias_cases:
        w_alias = _MoEFixture.from_quantized(
            overrides.get("gate_up_qdata", weights.gate_up_qdata),  # type: ignore[arg-type]
            weights.gate_up_scale,
            overrides.get("down_qdata", weights.down_qdata),  # type: ignore[arg-type]
            weights.down_scale,
            logical_dtype=torch.bfloat16,
            group_size=64,
            gate_up_block_scales=overrides.get(
                "gate_up_block_scales",
                weights.gate_up_block_scales,  # type: ignore[arg-type]
            ),
            down_block_scales=overrides.get(
                "down_block_scales",
                weights.down_block_scales,  # type: ignore[arg-type]
            ),
            gate_up_row_offsets=overrides.get(
                "gate_up_row_offsets",
                weights.gate_up_row_offsets,  # type: ignore[arg-type]
            ),
            down_row_offsets=overrides.get(
                "down_row_offsets",
                weights.down_row_offsets,  # type: ignore[arg-type]
            ),
            gate_up_slot_offsets=overrides.get(
                "gate_up_slot_offsets",
                weights.gate_up_slot_offsets,  # type: ignore[arg-type]
            ),
            down_slot_offsets=overrides.get(
                "down_slot_offsets",
                weights.down_slot_offsets,  # type: ignore[arg-type]
            ),
            gate_up_block_size=128,
            down_block_size=128,
        )
        snapshot = buf.clone()
        with pytest.raises(ValueError, match="alias weight storage"):
            _call_moe(x, w_alias, ids[:, :0], wts[:, :0], out=out_alias)
        assert torch.equal(buf, snapshot)


@pytest.mark.gpu
@pytest.mark.skipif(not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires supported Trellis MoE GPU")
def test_gpu_trellis_prepared_waves_and_misses() -> None:
    torch.manual_seed(156)
    w = _make_trellis_moe_weights(
        4,
        128,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=157,
    )
    x = torch.randn((3, 128), device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2], [1, 3], [-1, 5]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.2, 0.8]], device="cuda", dtype=torch.bfloat16)
    slot_map = torch.tensor([2, 0, -1, 3], device="cuda", dtype=torch.int64)
    prep = _prep_moe(x, w)
    if prep.format == "convrot_int8":
        assert prep.data.dtype is torch.int8
        assert prep.scale is not None
    else:
        assert prep.data.dtype is torch.float32
        assert prep.scale is None
    out = torch.full((3, 128), 1.0, device="cuda", dtype=torch.bfloat16)
    expected = _reference_for_weights(
        x, w, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True
    )
    _call_moe(
        prep,
        w,
        ids,
        wts,
        expert_to_slot=slot_map,
        out=out,
        accumulate=True,
    )
    _assert_matches_reference(out, expected, weight_format="convrot_trellis", dtype=torch.bfloat16)


def test_trellis_faketensor_and_meta_dispatch() -> None:
    # FakeTensor (cuda) and meta dispatch on 1-D trellis storage.
    w_1d = _make_trellis_moe_weights(
        2,
        128,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        seed=158,
    )
    with FakeTensorMode() as fake_mode, forbid_triton_driver():
        fx = torch.empty((2, 128), device="cuda", dtype=torch.bfloat16)
        fids = torch.empty((2, 2), device="cuda", dtype=torch.int64)
        fwts = torch.empty((2, 2), device="cuda", dtype=torch.bfloat16)
        assert w_1d.gate_up_block_scales is not None
        assert w_1d.down_block_scales is not None
        assert w_1d.gate_up_row_offsets is not None
        assert w_1d.down_row_offsets is not None
        assert w_1d.gate_up_slot_offsets is not None
        assert w_1d.down_slot_offsets is not None
        fake_w = _MoEFixture.from_quantized(
            fake_mode.from_tensor(w_1d.gate_up_qdata).to("cuda"),
            fake_mode.from_tensor(w_1d.gate_up_scale).to("cuda"),
            fake_mode.from_tensor(w_1d.down_qdata).to("cuda"),
            fake_mode.from_tensor(w_1d.down_scale).to("cuda"),
            logical_dtype=torch.bfloat16,
            group_size=64,
            gate_up_block_scales=fake_mode.from_tensor(w_1d.gate_up_block_scales).to("cuda"),
            down_block_scales=fake_mode.from_tensor(w_1d.down_block_scales).to("cuda"),
            gate_up_row_offsets=fake_mode.from_tensor(w_1d.gate_up_row_offsets).to("cuda"),
            down_row_offsets=fake_mode.from_tensor(w_1d.down_row_offsets).to("cuda"),
            gate_up_slot_offsets=fake_mode.from_tensor(w_1d.gate_up_slot_offsets).to("cuda"),
            down_slot_offsets=fake_mode.from_tensor(w_1d.down_slot_offsets).to("cuda"),
            gate_up_block_size=128,
            down_block_size=128,
        )
        fprep = _prep_moe(fx, fake_w)
        fout = _call_moe(fprep, fake_w, fids, fwts)
        assert fout.shape == (2, 128)
        assert fout.dtype is torch.bfloat16

    meta_w = _MoEFixture.from_quantized(
        torch.empty((1024,), dtype=torch.uint8, device="meta"),
        torch.empty((2, 256), dtype=torch.float32, device="meta"),
        torch.empty((512,), dtype=torch.uint8, device="meta"),
        torch.empty((2, 128), dtype=torch.float32, device="meta"),
        logical_dtype=torch.bfloat16,
        group_size=64,
        gate_up_block_scales=torch.empty((2, 256, 1), dtype=torch.uint8, device="meta"),
        down_block_scales=torch.empty((2, 128, 1), dtype=torch.uint8, device="meta"),
        gate_up_row_offsets=torch.empty((2, 257), dtype=torch.int32, device="meta"),
        down_row_offsets=torch.empty((2, 129), dtype=torch.int32, device="meta"),
        gate_up_slot_offsets=torch.empty((2,), dtype=torch.int64, device="meta"),
        down_slot_offsets=torch.empty((2,), dtype=torch.int64, device="meta"),
        gate_up_block_size=128,
        down_block_size=128,
    )
    meta_x = torch.empty((2, 128), dtype=torch.bfloat16, device="meta")
    meta_ids = torch.empty((2, 2), dtype=torch.int64, device="meta")
    meta_wts = torch.empty((2, 2), dtype=torch.bfloat16, device="meta")
    meta_out = _call_moe(meta_x, meta_w, meta_ids, meta_wts)
    assert meta_out.device.type == "meta"
    assert meta_out.shape == (2, 128)


@pytest.mark.parametrize("target", _NVIDIA_TARGETS)
@pytest.mark.parametrize(("split_k", "accumulate"), [(1, False), (2, True)])
def test_offline_nvidia_compile_zero_spills(
    target: GPUTarget,
    split_k: int,
    accumulate: bool,
) -> None:
    compiled = _compile_nvidia_and_assert_clean(
        target,
        check_int8_mma=True,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        hidden_size=5120,
        intermediate_size=2304,
        group_size=256,
        split_k=split_k,
        accumulate=accumulate,
    )
    assert "int8_gemv_up" in compiled
    assert ".v4.b32" in compiled["int8_gemv_up"].asm["ptx"]
    down_key = "int8_gemv_down_fused" if split_k == 1 else "int8_gemv_down"
    assert down_key in compiled
    assert ".v4.b32" in compiled[down_key].asm["ptx"]
    assert "int8_activate_quant" in compiled
    assert "weighted_reduce" in compiled
    assert ("int8_reduce" in compiled) == (split_k > 1)


def test_offline_compile_validation_and_sm120_routing() -> None:
    sm75 = GPUTarget("cuda", 75, 32)
    sm80 = GPUTarget("cuda", 80, 32)
    sm120 = GPUTarget("cuda", 120, 32)
    sm121 = GPUTarget("cuda", 121, 32)

    bad_targets = [
        sm75,
        GPUTarget("hip", "gfx942", 64),
        GPUTarget("hip", "gfx1100", 32),
        GPUTarget("hip", "gfx1151", 32),
    ]
    for bad_target in bad_targets:
        for bad_fmt in ("unquantized", "convrot_int8", "convrot_trellis"):
            for bad_rows in (1, 8, 256):
                with pytest.raises(ValueError, match="SM80"):
                    moe_triton.compile_moe_kernels(
                        bad_target,
                        rows=bad_rows,
                        top_k=6,
                        weight_format=bad_fmt,
                        logical_dtype=torch.float16,
                        group_size=0 if bad_fmt == "unquantized" else 64,
                    )
    with pytest.raises(ValueError, match="divisible"):
        moe_triton.compile_moe_kernels(
            sm80,
            weight_format="convrot_int8",
            hidden_size=80,
            intermediate_size=64,
            group_size=64,
        )
    with pytest.raises(ValueError, match="must be positive"):
        moe_triton.compile_moe_kernels(sm120, rows=0)

    for prefill_rows, prefill_top_k, prefill_slots in ((17, 6, 8), (16, 65, 64)):
        routed = _compile_nvidia_and_assert_clean(
            sm120, rows=prefill_rows, top_k=prefill_top_k, num_slots=prefill_slots
        )
        assert "int8_grouped_up" in routed
        assert "bucket_count" in routed
    sparse_mid = _compile_nvidia_and_assert_clean(sm120, rows=17, top_k=6, num_slots=64)
    assert {"int8_gemv_up", "int8_gemv_down", "bucket"}.issubset(sparse_mid)

    wide_sm120 = _compile_nvidia_and_assert_clean(sm120, rows=20000, top_k=6)
    assert "int8_grouped_up" in wide_sm120

    wide_chunk_sm120 = moe_triton.compile_moe_kernels(
        sm120,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=4096,
        top_k=6,
        num_slots=512,
        hidden_size=8192,
        intermediate_size=4096,
        group_size=64,
    )
    small_chunk_sm120 = moe_triton.compile_moe_kernels(
        sm120,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=2426,
        top_k=6,
        num_slots=512,
        hidden_size=8192,
        intermediate_size=4096,
        group_size=64,
    )
    assert wide_chunk_sm120["int8_grouped_up"].hash == small_chunk_sm120["int8_grouped_up"].hash
    assert wide_chunk_sm120["bucket_scatter"].hash == small_chunk_sm120["bucket_scatter"].hash

    for smoke_rows in (1, 8, 128):
        smoke = _compile_nvidia_and_assert_clean(
            sm121,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=smoke_rows,
            top_k=6,
            hidden_size=1024,
            intermediate_size=512,
            group_size=64,
        )
        assert smoke

    if sys.platform == "linux":
        gfx1201 = GPUTarget("hip", "gfx1201", 32)
        # Rows > 4 on RDNA4 route to grouped prefill whose seed tracks expected_bucket_tiles.
        grouped_few_slots = moe_triton.compile_moe_kernels(
            gfx1201,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=8,
            top_k=4,
            num_slots=2,
            hidden_size=4096,
            intermediate_size=512,
            group_size=256,
        )
        grouped_many_slots = moe_triton.compile_moe_kernels(
            gfx1201,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=8,
            top_k=4,
            num_slots=64,
            hidden_size=4096,
            intermediate_size=512,
            group_size=256,
        )
        assert (
            grouped_few_slots["int8_grouped_up"].hash != grouped_many_slots["int8_grouped_up"].hash
        )


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP compiler is Linux-only")
@pytest.mark.parametrize(("arch", "warp_size"), _AMD_TARGETS)
@pytest.mark.parametrize(("split_k", "accumulate"), [(1, False), (2, True)])
def test_offline_amd_compile_matrix_and_fences(
    arch: str,
    warp_size: int,
    split_k: int,
    accumulate: bool,
) -> None:
    target = GPUTarget("hip", arch, warp_size)
    compiled = moe_triton.compile_moe_kernels(
        target,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        hidden_size=5120,
        intermediate_size=2304,
        group_size=256,
        split_k=split_k,
        accumulate=accumulate,
    )
    assert compiled
    down_key = "int8_gemv_down_fused" if split_k == 1 else "int8_gemv_down"
    assert {"int8_gemv_up", down_key, "int8_activate_quant", "weighted_reduce"}.issubset(compiled)
    for name, kernel in compiled.items():
        _assert_clean_amd_compile(kernel, arch, check_vgpr_spills=True)
        if name in ("int8_gemv_up", "int8_gemv_down", "int8_gemv_down_fused"):
            assert kernel.metadata.shared == 0
            assert "v_dot4_i32_i8" in kernel.asm["amdgcn"]
            assert "load_b128" in kernel.asm["amdgcn"]


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)],
)
def test_gpu_moe_matches_reference_int8(
    dtype: torch.dtype,
    activation_fn: ActivationKind,
    up_first: bool,
) -> None:
    torch.manual_seed(240 + int(up_first))
    weights = _make_moe_weights(
        4,
        256,
        256,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn=activation_fn,
        up_first=up_first,
        dtype=dtype,
        device="cuda",
        seed=250 + int(up_first),
    )
    x = torch.randn((1, 256), device="cuda", dtype=dtype)
    topk_ids = torch.tensor([[2, 1, 0]], device="cuda", dtype=torch.int64)
    topk_weights = torch.tensor([[0.45, 0.35, 0.2]], device="cuda", dtype=dtype)

    actual = _call_moe(x, weights, topk_ids, topk_weights)
    expected = _reference_for_weights(x, weights, topk_ids, topk_weights)
    _assert_matches_reference(actual, expected, weight_format="convrot_int8", dtype=dtype)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_moe_tails_splitk_multirow_and_deepseek_anchor() -> None:
    # 1. Mid-tile up_first=False + unaligned block_k tails (I=80 g=16 and I=192 g=64)
    for hidden_size, intermediate_size, group_size in ((128, 80, 16), (256, 192, 64)):
        w_int8 = _make_moe_weights(
            2,
            hidden_size,
            intermediate_size,
            weight_format="convrot_int8",
            group_size=group_size,
            up_first=False,
            dtype=torch.bfloat16,
            device="cuda",
            seed=300 + intermediate_size,
        )
        x = torch.randn((1, hidden_size), device="cuda", dtype=torch.bfloat16)
        ids = torch.tensor([[1, 0]], device="cuda", dtype=torch.int64)
        wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.bfloat16)
        _assert_matches_reference(
            _call_moe(x, w_int8, ids, wts),
            _reference_for_weights(x, w_int8, ids, wts),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )

    # 2. Narrow Split-K + M=2 multi-row
    w_narrow = _make_moe_weights(
        2,
        4096,
        256,
        weight_format="convrot_int8",
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        seed=576,
    )
    x2 = torch.randn((2, 4096), device="cuda", dtype=torch.bfloat16)
    ids2 = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.int64)
    wts2 = torch.tensor([[0.7, 0.3], [0.2, 0.8]], device="cuda", dtype=torch.bfloat16)
    _assert_matches_reference(
        _call_moe(x2, w_narrow, ids2, wts2),
        _reference_for_weights(x2, w_narrow, ids2, wts2),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )

    # 3. DeepSeek anchor decode shape H=5120, I=2304, top_k=6.
    torch.manual_seed(330)
    up_hp = torch.randn((6, 4608, 5120), device="cuda", dtype=torch.bfloat16) * (5120**-0.5)
    down_hp = torch.randn((6, 5120, 2304), device="cuda", dtype=torch.bfloat16) * (2304**-0.5)
    ds_ids = torch.tensor([[0, 1, 2, 3, 4, 5]], device="cuda", dtype=torch.int64)
    ds_wts = torch.tensor(
        [[0.25, 0.2, 0.18, 0.15, 0.12, 0.10]], device="cuda", dtype=torch.bfloat16
    )
    x_ds = torch.randn((1, 5120), device="cuda", dtype=torch.bfloat16)
    w_ds = _MoEFixture.from_hp(up_hp, down_hp, weight_format="convrot_int8", group_size=256)
    del up_hp, down_hp
    actual_ds = _call_moe(x_ds, w_ds, ds_ids, ds_wts)
    expected_ds = _reference_for_weights(x_ds, w_ds, ds_ids, ds_wts)
    _assert_matches_reference(
        actual_ds,
        expected_ds,
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_slot_indirection_misses_accumulate_and_strided_out() -> None:
    torch.manual_seed(424)
    weights = _make_moe_weights(
        4,
        256,
        256,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=425,
    )
    x = torch.randn((1, 256), device="cuda", dtype=torch.bfloat16)
    slot_map = torch.tensor([3, -1, 1, -1, 0, -1], device="cuda", dtype=torch.int32)
    ids = torch.tensor([[1, 2, 99, 0]], device="cuda", dtype=torch.int32)
    wts = torch.tensor([[0.25, 0.35, 0.2, 0.2]], device="cuda", dtype=torch.bfloat16)

    backing = torch.full((1, 272), float("nan"), device="cuda", dtype=torch.bfloat16)
    out_view = backing[:, :256]
    out_view.fill_(1.25)
    expected = _reference_for_weights(
        x, weights, ids, wts, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    actual = _call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out_view, accumulate=True)
    assert actual is out_view
    _assert_matches_reference(actual, expected, weight_format="convrot_int8", dtype=torch.bfloat16)
    assert torch.isnan(backing[:, 256:]).all()

    neg_zero_backing = torch.full((1, 272), float("nan"), device="cuda", dtype=torch.bfloat16)
    neg_zero_view = neg_zero_backing[:, :256]
    neg_zero_view.fill_(-0.0)
    all_miss_ids = torch.tensor([[1, 3, -5, 100]], device="cuda", dtype=torch.int32)
    _call_moe(
        x, weights, all_miss_ids, wts, expert_to_slot=slot_map, out=neg_zero_view, accumulate=True
    )
    assert torch.signbit(neg_zero_view).all()
    assert torch.isnan(neg_zero_backing[:, 256:]).all()


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_two_wave_prepared_input_accumulation() -> None:
    torch.manual_seed(444)
    weights = _make_moe_weights(
        4,
        256,
        256,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.float16,
        device="cuda",
        seed=445,
    )
    x = torch.randn((1, 256), device="cuda", dtype=torch.float16)
    ids = torch.tensor([[0, 2, 3, 5]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.4, 0.3, 0.2, 0.1]], device="cuda", dtype=torch.float16)

    full_map = torch.tensor([0, -1, 1, 2, -1, 3], device="cuda", dtype=torch.int64)
    wave1_map = torch.tensor([0, -1, 1, -1, -1, -1], device="cuda", dtype=torch.int64)
    wave2_map = torch.tensor([-1, -1, -1, 2, -1, 3], device="cuda", dtype=torch.int64)

    prepared = _prep_moe(x, weights)
    expected = _call_moe(prepared, weights, ids, wts, expert_to_slot=full_map)
    acc = torch.empty_like(x)
    _call_moe(
        prepared,
        weights,
        ids,
        wts,
        expert_to_slot=wave1_map,
        out=acc,
        accumulate=False,
    )
    _call_moe(
        prepared,
        weights,
        ids,
        wts,
        expert_to_slot=wave2_map,
        out=acc,
        accumulate=True,
    )
    torch.testing.assert_close(acc, expected, rtol=1e-2, atol=1e-2)

    # PreparedActivation owns an independent snapshot even when wave 1 writes out=x.
    x_inout = x.clone()
    prepared_inout = _prep_moe(x_inout, weights)
    _call_moe(
        prepared_inout,
        weights,
        ids,
        wts,
        expert_to_slot=wave1_map,
        out=x_inout,
        accumulate=False,
    )
    _call_moe(
        prepared_inout,
        weights,
        ids,
        wts,
        expert_to_slot=wave2_map,
        out=x_inout,
        accumulate=True,
    )
    torch.testing.assert_close(x_inout, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_launch_canary_int8() -> None:
    torch.manual_seed(400)
    ids = torch.tensor([[0, 1]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.bfloat16)

    # Up-projection Split-K canary (H=16384, I=512 for INT8).
    x_up = torch.randn((1, 16384), device="cuda", dtype=torch.bfloat16)
    w_int8_up = _make_moe_weights(
        2,
        16384,
        512,
        weight_format="convrot_int8",
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        seed=402,
    )
    ref_int8_up = _reference_for_weights(x_up, w_int8_up, ids, wts)
    int8_first, int8_launches = _record_triton_launches(
        lambda: _call_moe(x_up, w_int8_up, ids, wts, active_slots_hint=1)
    )
    int8_second = _call_moe(x_up, w_int8_up, ids, wts, active_slots_hint=1)
    assert torch.equal(int8_first, int8_second)
    _assert_matches_reference(
        int8_first, ref_int8_up, weight_format="convrot_int8", dtype=torch.bfloat16
    )
    assert "int8_moe_gemv_kernel" in int8_launches
    assert "int8_moe_down_fused_kernel" in int8_launches
    w_narrow_sk = _make_moe_weights(
        2,
        16384,
        128,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=403,
    )
    sk_out, sk_launches = _record_triton_launches(
        lambda: _call_moe(x_up, w_narrow_sk, ids, wts, active_slots_hint=1)
    )
    assert "int8_moe_gemv_kernel" in sk_launches
    assert "moe_splitk_reduce_kernel" in sk_launches
    assert "int8_moe_down_fused_kernel" in sk_launches
    _assert_matches_reference(
        sk_out,
        _reference_for_weights(x_up, w_narrow_sk, ids, wts),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )

    # Down-projection Split-K parity and repeatability (H=512, I=16384, active_slots_hint=1).
    x_down = torch.randn((1, 512), device="cuda", dtype=torch.bfloat16)
    w_down = _make_moe_weights(
        2,
        512,
        16384,
        weight_format="convrot_int8",
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        seed=661,
    )
    res_1 = _call_moe(x_down, w_down, ids, wts, active_slots_hint=1)
    res_2 = _call_moe(x_down, w_down, ids, wts, active_slots_hint=1)
    assert torch.equal(res_1, res_2)
    _assert_matches_reference(
        res_1,
        _reference_for_weights(x_down, w_down, ids, wts),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _TRELLIS_MOE_GPU_AVAILABLE,
    reason="requires NVIDIA SM80+ or supported ROCm",
)
@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [
        ("convrot_trellis", 64),
        pytest.param(
            "convrot_int8",
            64,
            marks=pytest.mark.skipif(
                not _INT8_MOE_GPU_AVAILABLE,
                reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
            ),
        ),
    ],
)
def test_gpu_faketensor_prepare_and_ffn(weight_format: MoEFormat, group_size: int) -> None:
    weights = _make_moe_weights(
        2,
        128,
        128,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=415 + group_size,
    )
    with forbid_triton_driver() as guard, FakeTensorMode(allow_non_fake_inputs=True):
        fx = torch.empty((1, 128), device="cuda", dtype=torch.bfloat16)
        fids = torch.empty((1, 2), device="cuda", dtype=torch.int64)
        fwts = torch.empty((1, 2), device="cuda", dtype=torch.bfloat16)
        fprep = _prep_moe(fx, weights)
        fout = _call_moe(fprep, weights, fids, fwts)
        assert fout.shape == (1, 128)
        assert fout.dtype is torch.bfloat16
        assert fout.device.type == "cuda"
        assert guard.call_count == 0


@pytest.mark.gpu
@pytest.mark.skipif(
    not _TRELLIS_MOE_GPU_AVAILABLE,
    reason="requires NVIDIA SM80+ or supported ROCm",
)
@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [
        ("convrot_trellis", 64),
        pytest.param(
            "convrot_int8",
            64,
            marks=pytest.mark.skipif(
                not _INT8_MOE_GPU_AVAILABLE,
                reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
            ),
        ),
    ],
)
def test_gpu_torch_compile_fullgraph(weight_format: MoEFormat, group_size: int) -> None:
    torch._dynamo.reset()
    torch.manual_seed(420 + group_size)
    weights = _make_moe_weights(
        3,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=421 + group_size,
    )
    x = torch.randn((1, 256), device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.bfloat16)
    slot_map = torch.tensor([2, -1, 0], device="cuda", dtype=torch.int64)

    def run_functional(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        return _call_moe(inp, weights, r_ids, r_wts, expert_to_slot=slot_map)

    def run_prepared(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        prep = _prep_moe(inp, weights)
        return _call_moe(prep, weights, r_ids, r_wts, expert_to_slot=slot_map)

    def run_inplace(
        inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor, out_buf: torch.Tensor
    ) -> torch.Tensor:
        return _call_moe(
            inp, weights, r_ids, r_wts, expert_to_slot=slot_map, out=out_buf, accumulate=True
        )

    with torch.inference_mode():
        eager_fn = run_functional(x, ids, wts)
        compiled_fn = torch.compile(run_functional, fullgraph=True)(x, ids, wts)
        assert torch.equal(compiled_fn, eager_fn)

        eager_prep = run_prepared(x, ids, wts)
        compiled_prep = torch.compile(run_prepared, fullgraph=True)(x, ids, wts)
        torch.testing.assert_close(compiled_prep, eager_prep, rtol=1e-4, atol=1e-4)

        eager_out = torch.ones_like(x)
        compiled_out = eager_out.clone()
        run_inplace(x, ids, wts, eager_out)
        torch.compile(run_inplace, fullgraph=True)(x, ids, wts, compiled_out)
        assert torch.equal(compiled_out, eager_out)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_edge_layout_aliasing_and_inference_guards() -> None:
    torch.manual_seed(435)
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    weights = _make_moe_weights(
        3,
        64,
        64,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=436 + group_size,
    )
    x_2d_t = torch.randn((64, 3), device="cuda", dtype=torch.bfloat16).t()
    ids_2d = torch.tensor([[0, 2], [1, 0], [2, 1]], device="cuda", dtype=torch.int64)
    wts_2d = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.3, 0.7]], device="cuda", dtype=torch.bfloat16)
    out_2d = _call_moe(x_2d_t, weights, ids_2d, wts_2d)
    assert out_2d.is_contiguous()
    _assert_matches_reference(
        out_2d,
        _reference_for_weights(x_2d_t, weights, ids_2d, wts_2d),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    x_3d_t = torch.randn((2, 3, 64), device="cuda", dtype=torch.bfloat16).transpose(0, 1)
    ids_3d = torch.tensor(
        [[[0, 1], [1, 2]], [[2, 0], [0, 2]], [[1, 0], [2, 1]]],
        device="cuda",
        dtype=torch.int64,
    )
    wts_3d = torch.full((3, 2, 2), 0.5, device="cuda", dtype=torch.bfloat16)
    out_3d = _call_moe(x_3d_t, weights, ids_3d, wts_3d)
    assert out_3d.shape == (3, 2, 64)
    assert out_3d.is_contiguous()
    _assert_matches_reference(
        out_3d,
        _reference_for_weights(x_3d_t, weights, ids_3d, wts_3d),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    # Shifted buf[:-1] / buf[1:] aliasing.
    buf = torch.randn((4, 64), device="cuda", dtype=torch.bfloat16)
    x_shift = buf[:-1]
    out_shift = buf[1:]
    expected_shift = _reference_for_weights(x_shift, weights, ids_2d, wts_2d)
    _call_moe(x_shift, weights, ids_2d, wts_2d, out=out_shift)
    _assert_matches_reference(
        out_shift,
        expected_shift,
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    # Inference-tensor out outside inference_mode fails before any GPU write.
    with torch.inference_mode():
        inf_out = torch.full((2, 64), 5.0, device="cuda", dtype=torch.bfloat16)
    for empty_k in (False, True):
        r_ids = ids_2d[:2, :0] if empty_k else ids_2d[:2]
        r_wts = wts_2d[:2, :0] if empty_k else wts_2d[:2]
        with pytest.raises(RuntimeError, match="InferenceMode"):
            _call_moe(buf[:2], weights, r_ids, r_wts, out=inf_out, accumulate=False)
        assert torch.equal(inf_out, torch.full((2, 64), 5.0, device="cuda", dtype=torch.bfloat16))

    # Direct custom-op validation before GPU mutation and _neg_view rejection on out.
    bad_out = torch.full((1, 5), 8.0, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="out tensor"):
        torch.ops.piper_kernels.moe_ffn_(
            buf[:1],
            ids_2d[:1, :0],
            wts_2d[:1, :0],
            weights.gate_up_qdata,
            weights.gate_up_scale,
            weights.down_qdata,
            weights.down_scale,
            bad_out,
            group_size=weights.group_size,
        )
    assert torch.equal(bad_out, torch.full((1, 5), 8.0, device="cuda", dtype=torch.bfloat16))

    neg_backing = torch.full((1, 64), 3.0, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="negated or conjugated"):
        _call_moe(buf[:1], weights, ids_2d[:1], wts_2d[:1], out=torch._neg_view(neg_backing))
    assert torch.equal(neg_backing, torch.full((1, 64), 3.0, device="cuda", dtype=torch.bfloat16))

    # Compiled aot_eager rejects out aliasing weight storage before overwriting it.
    orig_scale = weights.down_scale.clone()
    f32_w = _MoEFixture.from_quantized(
        weights.gate_up_qdata,
        weights.gate_up_scale,
        weights.down_qdata,
        weights.down_scale,
        logical_dtype=torch.float32,
        group_size=weights.group_size,
    )
    f32_x = torch.randn((2, 64), device="cuda", dtype=torch.float32)
    f32_w_wts = torch.tensor([[0.6, 0.4], [0.5, 0.5]], device="cuda", dtype=torch.float32)

    @torch.compile(fullgraph=True, backend="aot_eager")
    def gpu_alias_out(
        inp: torch.Tensor,
        alias_w: _MoEFixture = f32_w,
        alias_ids: torch.Tensor = ids_2d[:2],
        alias_wts: torch.Tensor = f32_w_wts,
    ) -> torch.Tensor:
        return _call_moe(inp, alias_w, alias_ids, alias_wts, out=alias_w.down_scale[1:])

    with pytest.raises(Exception, match="alias weight storage"):
        gpu_alias_out(f32_x)
    assert torch.equal(weights.down_scale, orig_scale)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_numerical_overflow_zero_scale_and_bf16_parity() -> None:
    torch.manual_seed(439)
    # 1. Wide FP16 ConvRot INT8 unfused preparation (H=16400, ±24000 -> rotated 96000).
    sign16 = torch.tensor(
        [1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, -1, -1, -1, 1],
        device="cuda",
        dtype=torch.float16,
    )
    x_wide = (sign16.repeat(16400 // 16) * 24000.0).unsqueeze(0)
    up_w_wide, down_w_wide = _make_dense_weights(
        1, 16400, 16, dtype=torch.float16, device="cuda", seed=440
    )
    up_w_wide = up_w_wide * 1e-3
    w_wide = _MoEFixture.from_hp(
        up_w_wide, down_w_wide, weight_format="convrot_int8", group_size=16
    )
    wide_ids = torch.zeros((1, 1), device="cuda", dtype=torch.int64)
    wide_wts = torch.ones((1, 1), device="cuda", dtype=torch.float16)
    prep_wide = _prep_moe(x_wide, w_wide)
    assert prep_wide.scale is not None
    assert torch.isfinite(prep_wide.scale).all()
    actual_wide = _call_moe(prep_wide, w_wide, wide_ids, wide_wts)
    expected_wide = _reference_for_weights(x_wide, w_wide, wide_ids, wide_wts)
    assert torch.isfinite(actual_wide).all()
    assert float(actual_wide.abs().max()) > 0.0
    _assert_matches_reference(
        actual_wide, expected_wide, weight_format="convrot_int8", dtype=torch.float16
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize("weight_format", ["unquantized", "convrot_int8", "convrot_trellis"])
def test_gpu_sm75_rejects_without_mutating_out(
    monkeypatch: pytest.MonkeyPatch,
    weight_format: MoEFormat,
) -> None:
    torch.manual_seed(446)
    weights = _make_moe_weights(
        3,
        128,
        128,
        weight_format=weight_format,
        group_size=0 if weight_format == "unquantized" else 64,
        dtype=torch.float16,
        device="cuda",
    )
    x = torch.randn((1, 128), device="cuda", dtype=torch.float16)
    ids = torch.tensor([[0, 2]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.float16)
    slot_map = torch.tensor([2, -1, 0], device="cuda", dtype=torch.int64)
    out = torch.full_like(x, 7.0)
    out_ver = out._version

    # Initialize Triton driver before stubbing torch.version.hip so isolated ROCm runs keep HIP.
    assert triton.runtime.driver.active is not None
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (7, 5))

    def _call() -> None:
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            _call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)

    _, launches = _record_triton_launches(_call)
    assert launches == []
    assert torch.all(out == 7.0)
    assert out._version == out_ver


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_cuda_graph_replay_slot_updates() -> None:
    torch.manual_seed(514)
    weights = _make_moe_weights(
        4,
        256,
        256,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=515,
    )
    x = torch.randn((1, 256), device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.bfloat16)
    slot_map = torch.tensor([1, -1, 3, -1], device="cuda", dtype=torch.int64)
    out = torch.empty_like(x)

    # Warm up Triton compilation before graph capture.
    _call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)

    # Replay 1: hit case
    init_1 = torch.full((1, 256), 0.5, device="cuda", dtype=torch.bfloat16)
    out.copy_(init_1)
    graph.replay()
    exp_1 = _call_moe(
        x, weights, ids, wts, expert_to_slot=slot_map, out=init_1.clone(), accumulate=True
    )
    assert torch.equal(out, exp_1)

    # Replay 2: all-miss in-place update -> preserves out unchanged
    slot_map.fill_(-1)
    sentinel = torch.full((1, 256), -0.0, device="cuda", dtype=torch.bfloat16)
    out.copy_(sentinel)
    graph.replay()
    assert torch.signbit(out).all()

    # Replay 3: different hit routing & weights mutated in place
    slot_map.copy_(torch.tensor([2, 0, -1, 1], device="cuda", dtype=torch.int64))
    ids.copy_(torch.tensor([[3, 1]], device="cuda", dtype=torch.int64))
    wts.copy_(torch.tensor([[0.3, 0.7]], device="cuda", dtype=torch.bfloat16))
    init_3 = torch.full((1, 256), -1.0, device="cuda", dtype=torch.bfloat16)
    out.copy_(init_3)
    graph.replay()
    exp_3 = _call_moe(
        x, weights, ids, wts, expert_to_slot=slot_map, out=init_3.clone(), accumulate=True
    )
    assert torch.equal(out, exp_3)


@pytest.mark.gpu
@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not _INT8_MOE_GPU_AVAILABLE,
    reason="requires at least two GPUs with a supported MoE backend",
)
def test_gpu_noncurrent_device_preserves_caller_device() -> None:
    torch.manual_seed(470)
    with torch.cuda.device(0):
        target_device = torch.device("cuda", 1)
        x = torch.randn((1, 256), device=target_device, dtype=torch.bfloat16)
        ids = torch.tensor([[1, 0]], device=target_device, dtype=torch.int64)
        wts = torch.tensor([[0.55, 0.45]], device=target_device, dtype=torch.bfloat16)
        weights = _make_moe_weights(
            2,
            256,
            256,
            weight_format="convrot_int8",
            group_size=64,
            dtype=torch.bfloat16,
            device=target_device,
            seed=535,
        )
        prepared = _prep_moe(x, weights)
        assert torch.cuda.current_device() == 0
        assert prepared.data.device == target_device
        actual = _call_moe(prepared, weights, ids, wts)
        assert torch.cuda.current_device() == 0
        assert actual.device == target_device
        expected = _reference_for_weights(x, weights, ids, wts)
        _assert_matches_reference(
            actual,
            expected,
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )


@pytest.mark.parametrize("target", _NVIDIA_TARGETS)
@pytest.mark.parametrize(("rows", "split_k", "accumulate"), [(4, 1, False), (8, 2, True)])
def test_offline_nvidia_small_batch_compile_zero_spills(
    target: GPUTarget,
    rows: int,
    split_k: int,
    accumulate: bool,
) -> None:
    compiled = _compile_nvidia_and_assert_clean(
        target,
        check_int8_mma=True,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=6,
        hidden_size=5120,
        intermediate_size=2304,
        group_size=256,
        split_k=split_k,
        accumulate=accumulate,
    )
    assert {"int8_gemv_up", "int8_gemv_down", "bucket", "int8_activate_quant"}.issubset(compiled)
    assert ".v4.b32" in compiled["int8_gemv_up"].asm["ptx"]
    assert ".v4.b32" in compiled["int8_gemv_down"].asm["ptx"]


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP compiler is Linux-only")
@pytest.mark.parametrize(("arch", "warp_size"), _AMD_TARGETS)
@pytest.mark.parametrize(("rows", "split_k", "accumulate"), [(4, 1, False), (8, 2, True)])
def test_offline_amd_small_batch_compile_matrix_and_fences(
    arch: str,
    warp_size: int,
    rows: int,
    split_k: int,
    accumulate: bool,
) -> None:
    target = GPUTarget("hip", arch, warp_size)
    compiled = moe_triton.compile_moe_kernels(
        target,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=6,
        hidden_size=5120,
        intermediate_size=2304,
        group_size=256,
        split_k=split_k,
        accumulate=accumulate,
    )
    expect_rdna4_dot4 = arch in ("gfx1200", "gfx1201") and rows <= 4
    if expect_rdna4_dot4:
        assert {"int8_gemv_up", "int8_gemv_down", "bucket"}.issubset(compiled)
    else:
        assert {
            "int8_grouped_up",
            "int8_grouped_down",
            "bucket_count",
            "bucket_scan",
            "bucket_scatter",
        }.issubset(compiled)
    for name, kernel in compiled.items():
        _assert_clean_amd_compile(
            kernel,
            arch,
            check_vgpr_spills=True,
            check_lds_fences=name.startswith("int8_grouped"),
        )
        if name.startswith("int8_grouped"):
            assert "v_wmma_i32" in kernel.asm["amdgcn"]
        elif name in ("int8_gemv_up", "int8_gemv_down", "int8_gemv_down_fused"):
            assert kernel.metadata.shared == 0
            assert "v_dot4_i32_i8" in kernel.asm["amdgcn"]
            assert "load_b128" in kernel.asm["amdgcn"]
    if arch == "gfx1201" and rows == 8 and split_k == 2:
        narrow = moe_triton.compile_moe_kernels(
            target,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=8,
            top_k=6,
            hidden_size=5120,
            intermediate_size=1024,
            group_size=256,
            split_k=2,
        )
        for n_name, kernel in narrow.items():
            _assert_clean_amd_compile(
                kernel,
                arch,
                check_vgpr_spills=True,
                check_lds_fences=n_name.startswith("int8_grouped"),
            )


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP compiler is Linux-only")
@pytest.mark.parametrize(
    ("rows", "top_k", "num_slots", "expect_bucket", "expect_fused_down"),
    [
        pytest.param(2, 8, 256, False, True, id="sparse-m2-qwen4"),
        pytest.param(4, 8, 256, True, True, id="sparse-m4-qwen4"),
        pytest.param(2, 2, 8, False, False, id="mixtral-m2-unbatched-no-fused-down"),
        pytest.param(2, 8, 8, True, False, id="dense-m2-batched"),
    ],
)
def test_offline_rdna4_int8_sparse_decode_policy(
    rows: int,
    top_k: int,
    num_slots: int,
    expect_bucket: bool,
    expect_fused_down: bool,
) -> None:
    target = GPUTarget("hip", "gfx1201", 32)
    compiled = moe_triton.compile_moe_kernels(
        target,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=top_k,
        num_slots=num_slots,
        hidden_size=2048,
        intermediate_size=512,
        group_size=256,
        split_k=1,
    )
    assert "int8_gemv_up" in compiled
    assert ("bucket" in compiled) is expect_bucket
    assert ("int8_gemv_down_fused" in compiled) is expect_fused_down
    assert ("int8_gemv_down" in compiled) is (not expect_fused_down)
    for name, kernel in compiled.items():
        if name in ("int8_gemv_up", "int8_gemv_down", "int8_gemv_down_fused"):
            _assert_clean_amd_compile(kernel, "gfx1201", check_vgpr_spills=True)
            assert kernel.metadata.shared == 0
            assert "v_dot4_i32_i8" in kernel.asm["amdgcn"]


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_small_batch_matches_reference() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(500 + group_size)
    weights = _make_moe_weights(
        4,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=501 + group_size,
    )
    slot_map = torch.tensor([3, -1, 1, -1, 0, 2], device="cuda", dtype=torch.int64)
    for rows in (2, 4, 8, 16, 20):
        x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(0, 6, (rows, 3), device="cuda", dtype=torch.int64)
        wts = torch.rand((rows, 3), device="cuda", dtype=torch.bfloat16) + 0.1
        actual = _call_moe(x, weights, ids, wts, expert_to_slot=slot_map)
        expected = _reference_for_weights(x, weights, ids, wts, expert_to_slot=slot_map)
        _assert_matches_reference(
            actual, expected, weight_format=weight_format, dtype=torch.bfloat16
        )

    # Multi-wave prepared input reuse + out=x aliasing across a small batch.
    x_wave = torch.randn((6, 256), device="cuda", dtype=torch.bfloat16)
    ids_wave = torch.tensor(
        [[0, 2, 4, 5], [1, 3, 2, 0], [4, 5, 1, 2], [0, 3, 4, 1], [5, 2, 0, 3], [2, 4, 5, 0]],
        device="cuda",
        dtype=torch.int64,
    )
    wts_wave = torch.full((6, 4), 0.25, device="cuda", dtype=torch.bfloat16)
    wave1 = torch.tensor([3, -1, 1, -1, -1, -1], device="cuda", dtype=torch.int64)
    wave2 = torch.tensor([-1, -1, -1, -1, 0, 2], device="cuda", dtype=torch.int64)
    prep = _prep_moe(x_wave, weights)
    expected_full = _call_moe(prep, weights, ids_wave, wts_wave, expert_to_slot=slot_map)
    out_wave = x_wave.clone()
    _call_moe(
        prep,
        weights,
        ids_wave,
        wts_wave,
        expert_to_slot=wave1,
        out=out_wave,
        accumulate=False,
    )
    _call_moe(
        prep,
        weights,
        ids_wave,
        wts_wave,
        expert_to_slot=wave2,
        out=out_wave,
        accumulate=True,
    )
    rtol = 1e-2 if weight_format != "convrot_int8" else 2e-2
    atol = 1e-2 if weight_format != "convrot_int8" else 2e-2
    torch.testing.assert_close(out_wave, expected_full, rtol=rtol, atol=atol)

    # FP16 and FP32 parity at M=4 (nodot) and M=8 (dot/nodot), plus activations & packing variants.
    for dtype in (torch.float16, torch.float32):
        w_dt = _make_moe_weights(
            4,
            256,
            256,
            weight_format=weight_format,
            group_size=group_size,
            dtype=dtype,
            device="cuda",
            seed=520 + group_size,
        )
        for rows in (4, 8):
            x_dt = torch.randn((rows, 256), device="cuda", dtype=dtype)
            ids_dt = torch.randint(0, 4, (rows, 3), device="cuda", dtype=torch.int64)
            wts_dt = torch.rand((rows, 3), device="cuda", dtype=dtype) + 0.1
            _assert_matches_reference(
                _call_moe(x_dt, w_dt, ids_dt, wts_dt),
                _reference_for_weights(x_dt, w_dt, ids_dt, wts_dt),
                weight_format=weight_format,
                dtype=dtype,
            )

    for activation_fn, up_first in (("swiglu", True), ("gelu_tanh", False)):
        w_act = _make_moe_weights(
            4,
            256,
            256,
            weight_format=weight_format,
            group_size=group_size,
            activation_fn=activation_fn,
            up_first=up_first,
            dtype=torch.bfloat16,
            device="cuda",
            seed=540 + int(up_first),
        )
        x_act = torch.randn((8, 256), device="cuda", dtype=torch.bfloat16)
        ids_act = torch.randint(0, 4, (8, 3), device="cuda", dtype=torch.int64)
        wts_act = torch.rand((8, 3), device="cuda", dtype=torch.bfloat16) + 0.1
        _assert_matches_reference(
            _call_moe(x_act, w_act, ids_act, wts_act),
            _reference_for_weights(x_act, w_act, ids_act, wts_act),
            weight_format=weight_format,
            dtype=torch.bfloat16,
        )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_small_batch_edge_cases_and_launch_counts() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(600 + group_size)
    w = _make_moe_weights(
        3,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=610 + group_size,
    )
    # 1. Duplicate topk_ids + slot overflow (> 16 hits) + trailing 17th row.
    x_dup = torch.randn((4, 256), device="cuda", dtype=torch.bfloat16)
    ids_dup = torch.tensor(
        [[1, 1, 0, 1], [2, 2, 2, 2], [0, 1, 0, 2], [1, 0, 1, 0]],
        device="cuda",
        dtype=torch.int64,
    )
    wts_dup = torch.tensor(
        [
            [0.4, 0.3, 0.2, 0.1],
            [0.1, 0.2, 0.3, 0.4],
            [0.25, 0.25, 0.25, 0.25],
            [0.5, 0.2, 0.2, 0.1],
        ],
        device="cuda",
        dtype=torch.bfloat16,
    )
    _assert_matches_reference(
        _call_moe(x_dup, w, ids_dup, wts_dup),
        _reference_for_weights(x_dup, w, ids_dup, wts_dup),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    x_ovf = torch.randn((16, 256), device="cuda", dtype=torch.bfloat16)
    ids_ovf = torch.zeros((16, 2), device="cuda", dtype=torch.int64)
    wts_ovf = torch.full((16, 2), 0.5, device="cuda", dtype=torch.bfloat16)
    _assert_matches_reference(
        _call_moe(x_ovf, w, ids_ovf, wts_ovf),
        _reference_for_weights(x_ovf, w, ids_ovf, wts_ovf),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    x_17 = torch.randn((17, 256), device="cuda", dtype=torch.bfloat16)
    ids_17 = torch.randint(0, 3, (17, 2), device="cuda", dtype=torch.int64)
    wts_17 = torch.rand((17, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    _assert_matches_reference(
        _call_moe(x_17, w, ids_17, wts_17),
        _reference_for_weights(x_17, w, ids_17, wts_17),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    # 2. Mixed hit & all-miss rows preserving -0.0 and leaving padded out guard intact.
    backing = torch.full((8, 272), float("nan"), device="cuda", dtype=torch.bfloat16)
    out_view = backing[:, :256]
    out_view.fill_(-0.0)
    slot_map = torch.tensor([2, -1, 0, -1], device="cuda", dtype=torch.int64)
    ids_mix = torch.tensor(
        [
            [0, 2, 1],
            [1, 3, 99],
            [2, 1, 0],
            [-1, 1, 3],
            [3, 3, 1],
            [0, 1, 2],
            [10, -2, 1],
            [2, 2, 0],
        ],
        device="cuda",
        dtype=torch.int64,
    )
    wts_mix = torch.rand((8, 3), device="cuda", dtype=torch.bfloat16) + 0.1
    x_mix = torch.randn((8, 256), device="cuda", dtype=torch.bfloat16)
    expected_mix = _reference_for_weights(
        x_mix, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    actual_mix = _call_moe(
        x_mix, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    assert actual_mix is out_view
    assert torch.signbit(actual_mix[[1, 3, 4, 6]]).all()
    _assert_matches_reference(
        actual_mix[[0, 2, 5, 7]],
        expected_mix[[0, 2, 5, 7]],
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )
    assert torch.isnan(backing[:, 256:]).all()

    # 3. Single-pass batched launch counts at M=4 and M=8.
    ids_cnt = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 2]], device="cuda", dtype=torch.int64)
    wts_cnt = torch.full((4, 2), 0.5, device="cuda", dtype=torch.bfloat16)
    x_cnt = torch.randn((4, 256), device="cuda", dtype=torch.bfloat16)
    for rows_cnt in (4, 8):
        ids_r = ids_cnt.repeat(rows_cnt // 4, 1)
        wts_r = wts_cnt.repeat(rows_cnt // 4, 1)
        x_r = x_cnt.repeat(rows_cnt // 4, 1)
        _, launches = _record_triton_launches(
            lambda x_r=x_r, ids_r=ids_r, wts_r=wts_r, w=w: _call_moe(x_r, w, ids_r, wts_r)
        )
        use_gemv = (_is_rdna4_gpu() or sm80_plus_available()) and rows_cnt <= 4
        if use_gemv:
            assert launches.count("moe_bucket_tokens_kernel") == 1
            assert launches.count("int8_moe_gemv_kernel") == 2
        else:
            assert launches.count("moe_prefill_bucket_count_kernel") == 1
            assert launches.count("int8_moe_grouped_gemm_kernel") == 2
        assert launches.count("moe_m1_weighted_reduce_kernel") == 1


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_small_batch_big_k_fallback() -> None:
    torch.manual_seed(640)
    # rows=2, top_k=513 (> _BUCKET_MAX_PAIRS) routes cleanly through prefill bucketing.
    w_tiny = _make_moe_weights(
        2,
        16,
        16,
        weight_format="convrot_int8",
        group_size=16,
        dtype=torch.bfloat16,
        device="cuda",
        seed=640,
    )
    x_bigk = torch.randn((2, 16), device="cuda", dtype=torch.bfloat16)
    ids_bigk = (
        torch.arange(513, device="cuda", dtype=torch.int64).remainder(2).unsqueeze(0).repeat(2, 1)
    )
    wts_bigk = torch.full((2, 513), 1.0 / 513.0, device="cuda", dtype=torch.bfloat16)
    _assert_matches_reference(
        _call_moe(x_bigk, w_tiny, ids_bigk, wts_bigk),
        _reference_for_weights(x_bigk, w_tiny, ids_bigk, wts_bigk),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
@pytest.mark.parametrize("rows", [4, 8])
def test_gpu_small_batch_cuda_graph_replay(rows: int) -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(700 + group_size + rows)
    weights = _make_moe_weights(
        4,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=710 + group_size,
    )
    x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2]], device="cuda", dtype=torch.int64).repeat(rows, 1)
    wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.bfloat16).repeat(rows, 1)
    slot_map = torch.tensor([1, -1, 3, -1], device="cuda", dtype=torch.int64)
    out = torch.empty_like(x)
    _call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)

    init_1 = torch.full((rows, 256), 0.5, device="cuda", dtype=torch.bfloat16)
    out.copy_(init_1)
    graph.replay()
    exp_1 = _call_moe(
        x, weights, ids, wts, expert_to_slot=slot_map, out=init_1.clone(), accumulate=True
    )
    assert torch.equal(out, exp_1)

    slot_map.fill_(-1)
    out.fill_(-0.0)
    graph.replay()
    assert torch.signbit(out).all()

    slot_map.copy_(torch.tensor([2, 0, -1, 1], device="cuda", dtype=torch.int64))
    ids.copy_(torch.tensor([[3, 1]], device="cuda", dtype=torch.int64).repeat(rows, 1))
    wts.copy_(torch.tensor([[0.3, 0.7]], device="cuda", dtype=torch.bfloat16).repeat(rows, 1))
    init_3 = torch.full((rows, 256), -1.0, device="cuda", dtype=torch.bfloat16)
    out.copy_(init_3)
    graph.replay()
    exp_3 = _call_moe(
        x, weights, ids, wts, expert_to_slot=slot_map, out=init_3.clone(), accumulate=True
    )
    assert torch.equal(out, exp_3)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_small_batch_splitk_with_misses() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 256
    dtype = torch.bfloat16
    torch.manual_seed(770 + group_size)
    weights = _make_moe_weights(
        2,
        16384,
        512,
        weight_format=weight_format,
        group_size=group_size,
        dtype=dtype,
        device="cuda",
        seed=771 + group_size,
    )
    slot_map = torch.tensor([1, -1, 0], device="cuda", dtype=torch.int64)
    for rows in (2, 8):
        x = torch.randn((rows, 16384), device="cuda", dtype=dtype)
        ids = torch.tensor(
            [[0, 1], [1, 2], [2, 0], [1, 1]], device="cuda", dtype=torch.int64
        ).repeat((rows + 3) // 4, 1)[:rows]
        wts = torch.tensor(
            [[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.5, 0.5]], device="cuda", dtype=dtype
        ).repeat((rows + 3) // 4, 1)[:rows]
        actual, launches = _record_triton_launches(
            lambda x=x, ids=ids, wts=wts: _call_moe(
                x, weights, ids, wts, expert_to_slot=slot_map, active_slots_hint=1
            )
        )
        if (_is_rdna4_gpu() or sm80_plus_available()) and rows <= 2:
            assert "int8_moe_gemv_kernel" in launches
        else:
            assert "int8_moe_grouped_gemm_kernel" in launches
        expected = _reference_for_weights(x, weights, ids, wts, expert_to_slot=slot_map)
        _assert_matches_reference(actual, expected, weight_format=weight_format, dtype=dtype)

    if _is_rdna4_gpu() or sm80_plus_available():
        w_narrow = _make_moe_weights(
            2,
            16384,
            64,
            weight_format=weight_format,
            group_size=64,
            dtype=dtype,
            device="cuda",
            seed=772 + group_size,
        )
        x2 = torch.randn((2, 16384), device="cuda", dtype=dtype)
        ids2 = torch.tensor([[0, 1], [1, 2]], device="cuda", dtype=torch.int64)
        wts2 = torch.tensor([[0.6, 0.4], [0.3, 0.7]], device="cuda", dtype=dtype)
        actual2, launches2 = _record_triton_launches(
            lambda: _call_moe(
                x2, w_narrow, ids2, wts2, expert_to_slot=slot_map, active_slots_hint=1
            )
        )
        assert "int8_moe_gemv_kernel" in launches2
        assert "moe_splitk_reduce_kernel" in launches2
        _assert_matches_reference(
            actual2,
            _reference_for_weights(x2, w_narrow, ids2, wts2, expert_to_slot=slot_map),
            weight_format=weight_format,
            dtype=dtype,
        )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
@pytest.mark.parametrize(
    ("hidden_size", "intermediate_size", "group_size"), [(128, 80, 16), (256, 192, 64)]
)
@pytest.mark.parametrize(
    ("activation_fn", "up_first"), [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)]
)
def test_gpu_small_batch_int8_unaligned_tails(
    hidden_size: int,
    intermediate_size: int,
    group_size: int,
    activation_fn: ActivationKind,
    up_first: bool,
) -> None:
    torch.manual_seed(780 + intermediate_size + int(up_first))
    weights = _make_moe_weights(
        3,
        hidden_size,
        intermediate_size,
        weight_format="convrot_int8",
        group_size=group_size,
        activation_fn=activation_fn,
        up_first=up_first,
        dtype=torch.bfloat16,
        device="cuda",
        seed=781 + intermediate_size,
    )
    for rows in (4, 8):
        x = torch.randn((rows, hidden_size), device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(0, 3, (rows, 2), device="cuda", dtype=torch.int64)
        wts = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
        _assert_matches_reference(
            _call_moe(x, weights, ids, wts),
            _reference_for_weights(x, weights, ids, wts),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_small_batch_compile_dynamic() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(720 + group_size)
    weights = _make_moe_weights(
        4,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=730 + group_size,
    )
    slot_map = torch.tensor([2, -1, 0, 3], device="cuda", dtype=torch.int64)
    rtol = 1e-3 if weight_format != "convrot_int8" else 1e-2
    atol = 1e-3 if weight_format != "convrot_int8" else 1e-2

    def run_closure(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        return _call_moe(inp, weights, r_ids, r_wts, expert_to_slot=slot_map)

    def run_with_weights(
        inp: torch.Tensor,
        w: _MoEFixture,
        r_ids: torch.Tensor,
        r_wts: torch.Tensor,
        s: torch.Tensor,
    ) -> torch.Tensor:
        return _call_moe(inp, w, r_ids, r_wts, expert_to_slot=s)

    def run_extras(
        inp: torch.Tensor,
        r_ids: torch.Tensor,
        r_wts: torch.Tensor,
        out_buf: torch.Tensor,
        hint: int,
    ) -> torch.Tensor:
        prep = _prep_moe(inp, weights)
        return _call_moe(
            prep,
            weights,
            r_ids,
            r_wts,
            expert_to_slot=slot_map,
            out=out_buf,
            accumulate=True,
            active_slots_hint=hint,
        )

    torch._dynamo.reset()
    counter_closure = CompileCounter()
    compiled_count_closure = torch.compile(
        run_closure, fullgraph=True, dynamic=True, backend=counter_closure
    )
    counter_arg = CompileCounter()
    compiled_count_arg = torch.compile(
        run_with_weights, fullgraph=True, dynamic=True, backend=counter_arg
    )
    with torch.inference_mode():
        # Use M not equal to num_slots (4) so rows==num_slots cannot guard-specialize.
        for rows in (3, 7, 13, 16):
            x_cnt = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
            ids_cnt = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts_cnt = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            compiled_count_closure(x_cnt, ids_cnt, wts_cnt)
            compiled_count_arg(x_cnt, weights, ids_cnt, wts_cnt, slot_map)
    assert counter_closure.frame_count == 1
    assert counter_arg.frame_count == 1

    torch._dynamo.reset()
    compiled_closure = torch.compile(run_closure, fullgraph=True, dynamic=True)
    compiled_arg = torch.compile(run_with_weights, fullgraph=True, dynamic=True)
    compiled_extras = torch.compile(run_extras, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for rows in (3, 7, 16, 1):
            x_dyn = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
            ids_dyn = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts_dyn = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            eager = run_closure(x_dyn, ids_dyn, wts_dyn)
            torch.testing.assert_close(
                compiled_closure(x_dyn, ids_dyn, wts_dyn), eager, rtol=rtol, atol=atol
            )
            torch.testing.assert_close(
                compiled_arg(x_dyn, weights, ids_dyn, wts_dyn, slot_map),
                eager,
                rtol=rtol,
                atol=atol,
            )
            out_eager = torch.ones_like(x_dyn)
            out_comp = out_eager.clone()
            run_extras(x_dyn, ids_dyn, wts_dyn, out_eager, 2)
            compiled_extras(x_dyn, ids_dyn, wts_dyn, out_comp, 2)
            torch.testing.assert_close(out_comp, out_eager, rtol=rtol, atol=atol)

        x_bad = torch.randn((3, 256), device="cuda", dtype=torch.bfloat16)
        ids_bad = torch.randint(0, 4, (3, 2), device="cuda", dtype=torch.int64)
        wts_bad = torch.rand((3, 2), device="cuda", dtype=torch.bfloat16) + 0.1
        out_bad = torch.ones_like(x_bad)
        for bad_hint in (0, -1, True):
            with pytest.raises((TypeError, ValueError, torch._dynamo.exc.TorchDynamoException)):
                compiled_extras(x_bad, ids_bad, wts_bad, out_bad, bad_hint)


@pytest.mark.gpu
@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not _INT8_MOE_GPU_AVAILABLE,
    reason="requires at least two GPUs with a supported MoE backend",
)
def test_gpu_small_batch_noncurrent_device() -> None:
    torch.manual_seed(760)
    with torch.cuda.device(0):
        target_device = torch.device("cuda", 1)
        x_d1 = torch.randn((8, 256), device=target_device, dtype=torch.bfloat16)
        ids_d1 = torch.randint(0, 2, (8, 2), device=target_device, dtype=torch.int64)
        wts_d1 = torch.rand((8, 2), device=target_device, dtype=torch.bfloat16) + 0.1
        w_d1 = _make_moe_weights(
            2,
            256,
            256,
            weight_format="convrot_int8",
            group_size=64,
            dtype=torch.bfloat16,
            device=target_device,
            seed=824,
        )
        prepared = _prep_moe(x_d1, w_d1)
        assert torch.cuda.current_device() == 0
        assert prepared.data.device == target_device
        actual = _call_moe(prepared, w_d1, ids_d1, wts_d1)
        assert torch.cuda.current_device() == 0
        assert actual.device == target_device
        expected = _reference_for_weights(x_d1, w_d1, ids_d1, wts_d1)
        _assert_matches_reference(
            actual, expected, weight_format="convrot_int8", dtype=torch.bfloat16
        )


@pytest.mark.parametrize("target", _NVIDIA_TARGETS)
@pytest.mark.parametrize(("rows", "accumulate"), [(128, False), (256, False), (512, True)])
def test_offline_nvidia_prefill_compile_zero_spills(
    target: GPUTarget,
    rows: int,
    accumulate: bool,
) -> None:
    compiled = _compile_nvidia_and_assert_clean(
        target,
        check_int8_mma=True,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=6,
        num_slots=64,
        hidden_size=5120,
        intermediate_size=2304,
        group_size=256,
        accumulate=accumulate,
    )
    for key in ("bucket_count", "bucket_scan", "bucket_scatter", "weighted_reduce"):
        assert key in compiled
    assert "gather" not in compiled
    assert "int8_grouped_up" in compiled
    assert "int8_grouped_down" in compiled
    if rows == 512:
        # Exercise FP16 and FP32 dense-tier epilogues (64x128x128) zero-spill on every target.
        for extra_dtype in (torch.float16, torch.float32):
            extra = _compile_nvidia_and_assert_clean(
                target,
                check_int8_mma=True,
                weight_format="convrot_int8",
                logical_dtype=extra_dtype,
                rows=rows,
                top_k=6,
                num_slots=64,
                hidden_size=5120,
                intermediate_size=2304,
                group_size=256,
            )
            assert {"int8_grouped_up", "int8_grouped_down"}.issubset(extra)


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP compiler is Linux-only")
@pytest.mark.parametrize(("arch", "warp_size"), _AMD_TARGETS)
@pytest.mark.parametrize(("rows", "accumulate"), [(128, False), (1024, False), (2048, True)])
def test_offline_amd_prefill_compile_matrix_and_fences(
    arch: str,
    warp_size: int,
    rows: int,
    accumulate: bool,
) -> None:
    target = GPUTarget("hip", arch, warp_size)
    compiled = moe_triton.compile_moe_kernels(
        target,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=6,
        num_slots=64,
        hidden_size=5120,
        intermediate_size=2304,
        group_size=256,
        accumulate=accumulate,
    )
    assert "gather" not in compiled
    assert "int8_grouped_up" in compiled
    assert "int8_grouped_down" in compiled
    for name, kernel in compiled.items():
        _assert_clean_amd_compile(
            kernel,
            arch,
            check_vgpr_spills=True,
            check_lds_fences=name.startswith("int8_grouped"),
        )
        if name.startswith("int8_grouped"):
            assert "v_wmma_i32" in kernel.asm["amdgcn"]
    if arch == "gfx1201":
        unaligned = moe_triton.compile_moe_kernels(
            target,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=6,
            num_slots=64,
            hidden_size=144,
            intermediate_size=112,
            group_size=16,
        )
        assert "gather" not in unaligned
        for u_name, kernel in unaligned.items():
            _assert_clean_amd_compile(
                kernel,
                arch,
                check_vgpr_spills=True,
                check_lds_fences=u_name.startswith("int8_grouped"),
            )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_prefill_matches_reference() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(800 + group_size)
    # 1. Dense regime (avg_m >= 20 > 16) across dtypes and activations.
    for activation_fn, up_first in (("swiglu", False), ("swiglu", True), ("gelu_tanh", False)):
        for dtype in (torch.float16, torch.bfloat16):
            w_dense = _make_moe_weights(
                2,
                256,
                256,
                weight_format=weight_format,
                group_size=group_size,
                activation_fn=activation_fn,
                up_first=up_first,
                dtype=dtype,
                device="cuda",
                seed=810 + group_size + int(up_first),
            )
            x = torch.randn((24, 256), device="cuda", dtype=dtype)
            ids = torch.randint(0, 2, (24, 2), device="cuda", dtype=torch.int64)
            wts = torch.rand((24, 2), device="cuda", dtype=dtype) + 0.1
            _assert_matches_reference(
                _call_moe(x, w_dense, ids, wts),
                _reference_for_weights(x, w_dense, ids, wts),
                weight_format=weight_format,
                dtype=dtype,
            )

    # 2. Sparse regime (avg_m = 9 <= 16) across 8 slots.
    w_sparse = _make_moe_weights(
        8,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=820 + group_size,
    )
    x_sp = torch.randn((36, 256), device="cuda", dtype=torch.bfloat16)
    ids_sp = torch.randint(0, 8, (36, 2), device="cuda", dtype=torch.int64)
    wts_sp = torch.rand((36, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    _assert_matches_reference(
        _call_moe(x_sp, w_sparse, ids_sp, wts_sp),
        _reference_for_weights(x_sp, w_sparse, ids_sp, wts_sp),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    # 3-D [B, T, H] input + int32 routing + active_slots_hint switching sparse (9) -> dense (18).
    x_3d = x_sp.view(3, 12, 256)
    ids_32 = torch.randint(0, 10, (3, 12, 2), device="cuda", dtype=torch.int32)
    wts_3d = wts_sp.view(3, 12, 2)
    slot_map_32 = torch.tensor([3, -1, 0, 5, -1, 2, 7, 1, 4, 6], device="cuda", dtype=torch.int32)
    res_3d = _call_moe(
        x_3d, w_sparse, ids_32, wts_3d, expert_to_slot=slot_map_32, active_slots_hint=4
    )
    assert res_3d.shape == (3, 12, 256)
    _assert_matches_reference(
        res_3d,
        _reference_for_weights(x_3d, w_sparse, ids_32, wts_3d, expert_to_slot=slot_map_32),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    # 3. FP32 logical dtype.
    w_f32 = _make_moe_weights(
        2,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.float32,
        device="cuda",
        seed=830 + group_size,
    )
    x_f32 = torch.randn((20, 256), device="cuda", dtype=torch.float32)
    ids_f32 = torch.randint(0, 2, (20, 2), device="cuda", dtype=torch.int64)
    wts_f32 = torch.rand((20, 2), device="cuda", dtype=torch.float32) + 0.1
    _assert_matches_reference(
        _call_moe(x_f32, w_f32, ids_f32, wts_f32),
        _reference_for_weights(x_f32, w_f32, ids_f32, wts_f32),
        weight_format=weight_format,
        dtype=torch.float32,
    )


def _assert_prefill_launch_counts(launches: list[str]) -> None:
    for k_name in (
        "moe_prefill_bucket_count_kernel",
        "moe_prefill_bucket_scatter_kernel",
        "moe_m1_weighted_reduce_kernel",
    ):
        assert launches.count(k_name) == 1
    assert launches.count("int8_moe_grouped_gemm_kernel") == 2
    assert "int8_moe_gemv_kernel" not in launches


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_prefill_skew_tails_waves_and_launches() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(850 + group_size)
    w = _make_moe_weights(
        3,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=855 + group_size,
    )
    # 1. Single-slot heavy skew (> block_m hits on one slot) + duplicate topk_ids + launches.
    x_skew = torch.randn((72, 256), device="cuda", dtype=torch.bfloat16)
    ids_skew = torch.ones((72, 2), device="cuda", dtype=torch.int64)
    wts_skew = torch.rand((72, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    actual_skew, launches = _record_triton_launches(
        lambda: _call_moe(
            x_skew, w, ids_skew, wts_skew, expert_to_slot=torch.tensor([1, 2, 0], device="cuda")
        )
    )
    _assert_prefill_launch_counts(launches)
    _assert_matches_reference(
        actual_skew,
        _reference_for_weights(
            x_skew, w, ids_skew, wts_skew, expert_to_slot=torch.tensor([1, 2, 0], device="cuda")
        ),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    # 2. Mixed hit / all-miss rows preserving -0.0 and padded NaN guard columns + two-wave out=x.
    backing = torch.full((24, 272), float("nan"), device="cuda", dtype=torch.bfloat16)
    out_view = backing[:, :256]
    out_view.fill_(-0.0)
    slot_map = torch.tensor([2, -1, 0, -1], device="cuda", dtype=torch.int64)
    ids_mix = torch.randint(0, 4, (24, 3), device="cuda", dtype=torch.int64)
    ids_mix[1::3] = torch.tensor([1, 3, 99], device="cuda", dtype=torch.int64)
    ids_mix[2::6] = torch.tensor([-1, 1, -2], device="cuda", dtype=torch.int64)
    wts_mix = torch.rand((24, 3), device="cuda", dtype=torch.bfloat16) + 0.1
    x_mix = torch.randn((24, 256), device="cuda", dtype=torch.bfloat16)
    expected_mix = _reference_for_weights(
        x_mix, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    actual_mix = _call_moe(
        x_mix, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    assert actual_mix is out_view
    assert torch.isnan(backing[:, 256:]).all()
    all_miss_rows = [r for r in range(24) if r % 3 == 1 or r % 6 == 2]
    hit_rows = [r for r in range(24) if r not in all_miss_rows]
    assert torch.signbit(actual_mix[all_miss_rows]).all()
    _assert_matches_reference(
        actual_mix[hit_rows],
        expected_mix[hit_rows],
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    x_wave = x_mix.clone()
    prep = _prep_moe(x_wave, w)
    slot_w0 = torch.tensor([0, -1, 1, -1], device="cuda", dtype=torch.int64)
    slot_w1 = torch.tensor([-1, 0, -1, 2], device="cuda", dtype=torch.int64)
    exp_w0 = _reference_for_weights(
        x_wave, w, ids_mix, wts_mix, expert_to_slot=slot_w0, out=x_wave, accumulate=True
    )
    exp_w1 = _reference_for_weights(
        x_wave,
        w,
        ids_mix,
        wts_mix,
        expert_to_slot=slot_w1,
        prepared=prep,
        out=exp_w0,
        accumulate=True,
    )
    _call_moe(
        prep,
        w,
        ids_mix,
        wts_mix,
        expert_to_slot=slot_w0,
        out=x_wave,
        accumulate=True,
    )
    assert (
        _call_moe(
            prep,
            w,
            ids_mix,
            wts_mix,
            expert_to_slot=slot_w1,
            out=x_wave,
            accumulate=True,
        )
        is x_wave
    )
    _assert_matches_reference(x_wave, exp_w1, weight_format=weight_format, dtype=torch.bfloat16)

    x_alias = x_mix.clone()
    exp_alias = _reference_for_weights(
        x_alias, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=x_alias, accumulate=True
    )
    assert (
        _call_moe(
            x_alias, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=x_alias, accumulate=True
        )
        is x_alias
    )
    _assert_matches_reference(x_alias, exp_alias, weight_format=weight_format, dtype=torch.bfloat16)

    # 3. Unaligned N/K tails at M=32 (group_size=16).
    for h_tail, i_tail in ((80, 80), (144, 112)):
        w_tail = _make_moe_weights(
            2,
            h_tail,
            i_tail,
            weight_format=weight_format,
            group_size=16 if group_size > 0 else 0,
            up_first=False,
            dtype=torch.bfloat16,
            device="cuda",
            seed=870 + h_tail,
        )
        x_t = torch.randn((32, h_tail), device="cuda", dtype=torch.bfloat16)
        ids_t = torch.randint(0, 2, (32, 2), device="cuda", dtype=torch.int64)
        wts_t = torch.rand((32, 2), device="cuda", dtype=torch.bfloat16) + 0.1
        _assert_matches_reference(
            _call_moe(x_t, w_tail, ids_t, wts_t),
            _reference_for_weights(x_t, w_tail, ids_t, wts_t),
            weight_format=weight_format,
            dtype=torch.bfloat16,
        )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_prefill_multichunk() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 256
    # Natural multi-chunk prefill (M=600, top_k=64, H=4096, I=1024 exceeds 512 MiB workspace).
    torch.manual_seed(890 + group_size)
    w_mc = _make_moe_weights(
        2,
        4096,
        1024,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=890 + group_size,
    )
    x_mc = torch.randn((600, 4096), device="cuda", dtype=torch.bfloat16)
    ids_mc = torch.randint(0, 2, (600, 64), device="cuda", dtype=torch.int64)
    ids_mc[186] = -1
    ids_mc[550] = -1
    wts_mc = torch.full((600, 64), 1.0 / 64.0, device="cuda", dtype=torch.bfloat16)
    backing = torch.full((600, 4112), float("nan"), device="cuda", dtype=torch.bfloat16)
    out_mc = backing[:, :4096]
    out_mc.fill_(0.25)
    res_mc, launches = _record_triton_launches(
        lambda x_mc=x_mc, w_mc=w_mc, ids_mc=ids_mc, wts_mc=wts_mc, out_mc=out_mc: _call_moe(
            x_mc, w_mc, ids_mc, wts_mc, out=out_mc, accumulate=True
        )
    )
    assert res_mc is out_mc
    assert torch.isnan(backing[:, 4096:]).all()
    assert torch.all(res_mc[186] == 0.25)
    assert torch.all(res_mc[550] == 0.25)
    assert launches.count("moe_prefill_bucket_count_kernel") >= 2
    assert launches.count("moe_m1_weighted_reduce_kernel") >= 2

    sample_rows = [0, 185, 480, 549, 599]
    sample_out = torch.full((len(sample_rows), 4096), 0.25, dtype=torch.bfloat16)
    expected_sample = _reference_for_weights(
        x_mc[sample_rows],
        w_mc,
        ids_mc[sample_rows],
        wts_mc[sample_rows],
        out=sample_out,
        accumulate=True,
    )
    _assert_matches_reference(
        res_mc[sample_rows], expected_sample, weight_format=weight_format, dtype=torch.bfloat16
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_prefill_cuda_graph_replay() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(900 + group_size)
    weights = _make_moe_weights(
        4,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=905 + group_size,
    )
    x_buf = torch.randn((64, 256), device="cuda", dtype=torch.bfloat16)
    ids_buf = torch.randint(0, 4, (64, 2), device="cuda", dtype=torch.int64)
    wts_buf = torch.rand((64, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    slot_map_buf = torch.tensor([1, 2, -1, 0], device="cuda", dtype=torch.int64)
    out_buf = torch.full((64, 256), 0.25, device="cuda", dtype=torch.bfloat16)

    for _ in range(2):
        _call_moe(
            x_buf,
            weights,
            ids_buf,
            wts_buf,
            expert_to_slot=slot_map_buf,
            out=out_buf,
            accumulate=True,
        )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call_moe(
            x_buf,
            weights,
            ids_buf,
            wts_buf,
            expert_to_slot=slot_map_buf,
            out=out_buf,
            accumulate=True,
        )

    patterns = [
        (
            torch.randint(0, 4, (64, 2), device="cuda", dtype=torch.int64),
            torch.tensor([3, 0, -1, 1], device="cuda", dtype=torch.int64),
        ),
        (
            torch.zeros((64, 2), device="cuda", dtype=torch.int64),
            torch.tensor([2, -1, -1, -1], device="cuda", dtype=torch.int64),
        ),
        (
            torch.randint(0, 4, (64, 2), device="cuda", dtype=torch.int64),
            torch.full((4,), -1, device="cuda", dtype=torch.int64),
        ),
    ]
    for new_ids, new_slots in patterns:
        x_buf.normal_()
        ids_buf.copy_(new_ids)
        slot_map_buf.copy_(new_slots)
        out_buf.fill_(0.5)
        expected = _reference_for_weights(
            x_buf,
            weights,
            ids_buf,
            wts_buf,
            expert_to_slot=slot_map_buf,
            out=out_buf,
            accumulate=True,
        )
        graph.replay()
        _assert_matches_reference(
            out_buf, expected, weight_format=weight_format, dtype=torch.bfloat16
        )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_prefill_compile_dynamic_all_regimes() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(920 + group_size)
    weights = _make_moe_weights(
        4,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=925 + group_size,
    )
    slot_map = torch.tensor([2, -1, 0, 3], device="cuda", dtype=torch.int64)
    rtol = 1e-3 if weight_format != "convrot_int8" else 1e-2
    atol = 1e-3 if weight_format != "convrot_int8" else 1e-2

    def run_fn(
        inp: torch.Tensor,
        r_ids: torch.Tensor,
        r_wts: torch.Tensor,
        out_buf: torch.Tensor,
        hint: int,
    ) -> torch.Tensor:
        prep = _prep_moe(inp, weights)
        return _call_moe(
            prep,
            weights,
            r_ids,
            r_wts,
            expert_to_slot=slot_map,
            out=out_buf,
            accumulate=True,
            active_slots_hint=hint,
        )

    torch._dynamo.reset()
    counter = CompileCounter()
    counted = torch.compile(run_fn, fullgraph=True, dynamic=True, backend=counter)
    with torch.inference_mode():
        # Exclude rows=1 from frame_count == 1 (PyTorch Dynamo's 0/1 static specialization).
        for rows in (3, 8, 32, 128):
            x_c = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
            ids_c = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts_c = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            out_c = torch.ones_like(x_c)
            counted(x_c, ids_c, wts_c, out_c, 2)
    assert counter.frame_count == 1

    torch._dynamo.reset()
    compiled = torch.compile(run_fn, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for rows in (3, 8, 32, 128, 1):
            x_d = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
            ids_d = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts_d = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            out_eager = torch.ones_like(x_d)
            out_comp = out_eager.clone()
            run_fn(x_d, ids_d, wts_d, out_eager, 2)
            compiled(x_d, ids_d, wts_d, out_comp, 2)
            torch.testing.assert_close(out_comp, out_eager, rtol=rtol, atol=atol)


@pytest.mark.gpu
@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not _INT8_MOE_GPU_AVAILABLE,
    reason="requires at least two GPUs with a supported MoE backend",
)
def test_gpu_prefill_noncurrent_device() -> None:
    torch.manual_seed(950)
    with torch.cuda.device(0):
        target_device = torch.device("cuda", 1)
        x_d1 = torch.randn((32, 256), device=target_device, dtype=torch.bfloat16)
        ids_d1 = torch.randint(0, 2, (32, 2), device=target_device, dtype=torch.int64)
        wts_d1 = torch.rand((32, 2), device=target_device, dtype=torch.bfloat16) + 0.1
        w_d1 = _make_moe_weights(
            2,
            256,
            256,
            weight_format="convrot_int8",
            group_size=64,
            dtype=torch.bfloat16,
            device=target_device,
            seed=1014,
        )
        prepared = _prep_moe(x_d1, w_d1)
        assert torch.cuda.current_device() == 0
        assert prepared.data.device == target_device
        actual = _call_moe(prepared, w_d1, ids_d1, wts_d1)
        assert torch.cuda.current_device() == 0
        assert actual.device == target_device
        expected = _reference_for_weights(x_d1, w_d1, ids_d1, wts_d1)
        _assert_matches_reference(
            actual, expected, weight_format="convrot_int8", dtype=torch.bfloat16
        )


_TRELLIS_COMPILE_LAYOUTS = [
    pytest.param((256, 512, 512), id="bs256"),
    pytest.param((32, 256, 256), id="bs32"),
]
_TRELLIS_COMPILE_REGIMES = [
    pytest.param(("m1", 1, 2, 1, False), id="m1"),
    pytest.param(("batched", 4, 2, 2, True), id="batched"),
    pytest.param(("prefill", 256, 6, 1, True), id="prefill"),
]


def _assert_sm12x_trellis_w8a8_gemv_ptx(kernel: triton.compiler.CompiledKernel) -> None:
    ptx = kernel.asm["ptx"]
    assert kernel.metadata.shared == 0
    assert ".shared" not in ptx
    assert "bar.sync" not in ptx
    assert "shfl.sync.idx.b32" in ptx
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx
    assert "prmt.b32" in ptx
    assert "cvt.rni.s32.f32" not in ptx
    assert "shf.r.wrap.b32" in ptx


def _assert_sm12x_trellis_w8a8_down_fused_ptx(kernel: triton.compiler.CompiledKernel) -> None:
    assert kernel.metadata.shared <= 64
    ptx = kernel.asm["ptx"]
    assert "shfl.sync.idx.b32" in ptx
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx
    assert "prmt.b32" in ptx
    assert "cvt.rni.s32.f32" not in ptx
    assert "shf.r.wrap.b32" in ptx
    assert "mul.rn.f32" in ptx


def _assert_sm12x_trellis_gluon_ptx(kernel: triton.compiler.CompiledKernel) -> None:
    assert 0 < kernel.metadata.shared <= 99 * 1024
    ptx = kernel.asm["ptx"]
    assert "mma.sync.aligned" in ptx
    assert "shfl.sync.idx.b32" in ptx
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx
    assert "prmt.b32" in ptx
    assert "cvt.rni.s32.f32" not in ptx
    assert "cp.async" in ptx
    assert "shf.r.wrap.b32" in ptx


def _assert_sm12x_trellis_compiled_keys(
    compiled: dict[str, triton.compiler.CompiledKernel],
    *,
    regime: str,
    block_size: int,
    split_k: int,
    top_k: int = 2,
    rows: int | None = None,
) -> None:
    all_w8a8_gemv = {
        "trellis_w8a8_gemv_up",
        "trellis_w8a8_gemv_up_swiglu",
        "trellis_w8a8_gemv_down",
        "trellis_w8a8_gemv_down_fused",
    }
    fast_gluon = {"trellis_gluon_w8a8_up", "trellis_gluon_w8a8_down"}
    if regime == "prefill":
        assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(compiled)
        assert all_w8a8_gemv.isdisjoint(compiled)
        if block_size in (64, 128, 256):
            assert fast_gluon.issubset(compiled)
            for name in fast_gluon:
                _assert_sm12x_trellis_gluon_ptx(compiled[name])
        else:
            assert fast_gluon.isdisjoint(compiled)
    elif block_size in (64, 128, 256):
        expect_fused_up = (regime == "m1") and (split_k == 1)
        up_key = "trellis_w8a8_gemv_up_swiglu" if expect_fused_up else "trellis_w8a8_gemv_up"
        other_up_key = "trellis_w8a8_gemv_up" if expect_fused_up else "trellis_w8a8_gemv_up_swiglu"
        expect_fused_down = (regime == "m1") and (top_k >= 2) and (split_k == 1)
        down_key = "trellis_w8a8_gemv_down_fused" if expect_fused_down else "trellis_w8a8_gemv_down"
        other_down_key = (
            "trellis_w8a8_gemv_down" if expect_fused_down else "trellis_w8a8_gemv_down_fused"
        )
        assert {
            up_key,
            down_key,
            "int8_activate_quant",
            "weighted_reduce",
        }.issubset(compiled)
        assert other_up_key not in compiled
        assert other_down_key not in compiled
        assert fast_gluon.isdisjoint(compiled)
        assert ("int8_reduce" in compiled) is (split_k > 1)
        assert ("bucket" in compiled) is (regime == "batched")
        _assert_sm12x_trellis_w8a8_gemv_ptx(compiled[up_key])
        if expect_fused_down:
            _assert_sm12x_trellis_w8a8_down_fused_ptx(compiled["trellis_w8a8_gemv_down_fused"])
        else:
            _assert_sm12x_trellis_w8a8_gemv_ptx(compiled["trellis_w8a8_gemv_down"])
    else:
        assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(compiled)
        assert (all_w8a8_gemv | fast_gluon).isdisjoint(compiled)


@pytest.mark.parametrize("target", _NVIDIA_TARGETS)
@pytest.mark.parametrize("layout_spec", _TRELLIS_COMPILE_LAYOUTS)
@pytest.mark.parametrize("regime_spec", _TRELLIS_COMPILE_REGIMES)
def test_offline_nvidia_trellis_compile_zero_spills(
    target: GPUTarget,
    layout_spec: tuple[int, int, int],
    regime_spec: tuple[str, int, int, int, bool],
) -> None:
    block_size, hidden_size, inter_size = layout_spec
    regime, rows, top_k, split_k, accumulate = regime_spec
    compiled = _compile_nvidia_and_assert_clean(
        target,
        check_int8_mma=True,
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=top_k,
        num_slots=64,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        group_size=64,
        split_k=split_k,
        accumulate=accumulate,
        block_size=block_size,
    )
    _assert_sm12x_trellis_compiled_keys(
        compiled,
        regime=regime,
        block_size=block_size,
        split_k=split_k,
        top_k=top_k,
        rows=rows,
    )


_RDNA4_TRELLIS_GEMV_EXPECTED_SHARED: dict[str, tuple[int, ...]] = {
    "trellis_moe_int8_dot4_down_fused_coop_kernel": (128,),
    "trellis_moe_int8_dot4_up_swiglu_kernel": (1024, 2048, 4096),
    "trellis_moe_int8_batched_kernel": (0, 512, 2048, 4096, 8192, 16384),
}


def _assert_amd_trellis_compiled_kernels(
    compiled: dict[str, triton.compiler.CompiledKernel],
    arch: str,
) -> None:
    for name, kernel in compiled.items():
        kname = kernel.metadata.name
        expected_shared = _RDNA4_TRELLIS_GEMV_EXPECTED_SHARED.get(kname, (0,))
        is_gemv_lds = name.startswith("trellis_int8_gemv") and kernel.metadata.shared > 0
        is_lds_kernel = name.startswith(("int8_grouped", "trellis_gluon_w8a8")) or is_gemv_lds
        _assert_clean_amd_compile(
            kernel,
            arch,
            check_vgpr_spills=True,
            check_lds_fences=is_lds_kernel,
        )
        amdgcn = kernel.asm["amdgcn"]
        if name.startswith("int8_grouped"):
            assert "v_wmma_i32" in amdgcn
        elif name.startswith("trellis_gluon_w8a8"):
            sgpr_spill = re.search(r"\.sgpr_spill_count:\s*(\d+)", amdgcn)
            assert sgpr_spill is not None, f"missing .sgpr_spill_count in {arch} {name}"
            assert int(sgpr_spill.group(1)) == 0, (
                f"{arch} {name} spilled {sgpr_spill.group(1)} SGPRs"
            )
            if rocm_fences_only_lds():
                assert "global_inv" not in amdgcn
            for instr in (
                "v_wmma_i32",
                "v_dot4_i32_i8",
                "v_perm_b32",
                "v_mul_u32_u24",
                "v_alignbit_b32",
            ):
                assert instr in amdgcn
            assert "v_dot4_u32_u8" not in amdgcn
            assert "v_rndne_f32" not in amdgcn
        elif name.startswith("trellis_int8_gemv"):
            assert kernel.metadata.shared in expected_shared
            if is_gemv_lds and rocm_fences_only_lds():
                assert "global_inv" not in amdgcn
            for instr in (
                "v_dot4_i32_i8",
                "ds_bpermute_b32",
                "v_perm_b32",
                "v_mul_u32_u24",
            ):
                assert instr in amdgcn
            assert "v_dot4_u32_u8" not in amdgcn
            assert "v_rndne_f32" not in amdgcn
        elif name == "trellis_decode":
            assert "v_dot4_i32_i8" in amdgcn
            assert "v_mul_u32_u24" in amdgcn


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP compiler is Linux-only")
@pytest.mark.parametrize(("arch", "warp_size"), _AMD_TARGETS)
@pytest.mark.parametrize("layout_spec", _TRELLIS_COMPILE_LAYOUTS)
@pytest.mark.parametrize("regime_spec", _TRELLIS_COMPILE_REGIMES)
def test_offline_amd_trellis_compile_matrix_and_fences(
    arch: str,
    warp_size: int,
    layout_spec: tuple[int, int, int],
    regime_spec: tuple[str, int, int, int, bool],
) -> None:
    block_size, hidden_size, inter_size = layout_spec
    regime, rows, top_k, split_k, accumulate = regime_spec
    target = GPUTarget("hip", arch, warp_size)
    compiled = moe_triton.compile_moe_kernels(
        target,
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=top_k,
        num_slots=64,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        group_size=64,
        split_k=split_k,
        accumulate=accumulate,
        block_size=block_size,
    )
    is_rdna4 = arch in ("gfx1200", "gfx1201")
    fast_gluon = {"trellis_gluon_w8a8_up", "trellis_gluon_w8a8_down"}
    down_int8_key = (
        "trellis_int8_gemv_down_fused"
        if (regime == "m1" and split_k == 1)
        else "trellis_int8_gemv_down"
    )
    fast_int8 = {
        "trellis_int8_gemv_up",
        down_int8_key,
        "int8_activate_quant",
        "weighted_reduce",
    }
    expect_int8_decode = is_rdna4 and regime != "prefill" and block_size in (16, 32, 64, 128, 256)
    if expect_int8_decode:
        assert fast_int8.issubset(compiled)
        assert ("int8_reduce" in compiled) == (split_k > 1)
        assert ("bucket" in compiled) == (regime == "batched")
        assert fast_gluon.isdisjoint(compiled)
    else:
        assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(compiled)
        expect_gluon = is_rdna4 and block_size in (64, 128, 256)
        assert fast_gluon.issubset(compiled) if expect_gluon else fast_gluon.isdisjoint(compiled)
        assert {
            "trellis_int8_gemv_up",
            "trellis_int8_gemv_up_swiglu",
            "trellis_int8_gemv_down",
            "trellis_int8_gemv_down_fused",
        }.isdisjoint(compiled)
    _assert_amd_trellis_compiled_kernels(compiled, arch)


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP compiler is Linux-only")
@pytest.mark.parametrize("layout_spec", _TRELLIS_COMPILE_LAYOUTS)
def test_offline_rdna4_trellis_dense_batched_compiles_zero_spills(
    layout_spec: tuple[int, int, int],
) -> None:
    block_size, hidden_size, inter_size = layout_spec
    target = GPUTarget("hip", "gfx1201", 32)
    compiled = moe_triton.compile_moe_kernels(
        target,
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=16,
        top_k=8,
        num_slots=16,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        group_size=64,
        split_k=1,
        accumulate=True,
        block_size=block_size,
    )
    assert {
        "trellis_int8_gemv_up",
        "trellis_int8_gemv_down",
        "int8_activate_quant",
        "weighted_reduce",
        "bucket",
    }.issubset(compiled)
    _assert_amd_trellis_compiled_kernels(compiled, "gfx1201")


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP compiler is Linux-only")
@pytest.mark.parametrize("block_size", [64, 128, 256])
def test_offline_rdna4_trellis_moe_gluon_tiers_zero_spills(block_size: int) -> None:
    """Verify RDNA4 Gluon W8A8 compiles zero-spill across all 3 adaptive M-tiers and block sizes."""
    gfx1201 = GPUTarget("hip", "gfx1201", 32)
    for rows, top_k, num_slots in (
        (32, 2, 8),  # low avg_m tier
        (384, 2, 8),  # mid avg_m tier
        (1600, 2, 8),  # high avg_m tier
    ):
        compiled = moe_triton.compile_moe_kernels(
            gfx1201,
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=top_k,
            num_slots=num_slots,
            hidden_size=256,
            intermediate_size=256,
            group_size=64,
            block_size=block_size,
        )
        assert "gather" not in compiled
        assert {"trellis_gluon_w8a8_up", "trellis_gluon_w8a8_down"}.issubset(compiled)
        assert {
            "trellis_int8_gemv_up",
            "trellis_int8_gemv_up_swiglu",
            "trellis_int8_gemv_down",
            "trellis_int8_gemv_down_fused",
        }.isdisjoint(compiled)
        assert 0 < compiled["trellis_gluon_w8a8_up"].metadata.shared <= 64 * 1024
        assert 0 < compiled["trellis_gluon_w8a8_down"].metadata.shared <= 64 * 1024
        _assert_amd_trellis_compiled_kernels(
            {k: v for k, v in compiled.items() if not k.startswith("int8_grouped")},
            "gfx1201",
        )


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP compiler is Linux-only")
def test_offline_rdna4_trellis_moe_fast_paths_and_exclusions() -> None:
    gfx1201 = GPUTarget("hip", "gfx1201", 32)
    plan_fn = moe_triton._policy.plan_trellis_moe_execution
    from_compiler = moe_triton.AcceleratorTarget.from_compiler_target

    # 1. INT8 v_dot4 GEMV across fp16, fp32, and all power-of-two block sizes (16..256),
    #    covering unbatched M=1 fused-down and batched M=2/4/8 across 1w/short/general paths.
    for rows, top_k, hidden_size, inter_size, block_size, group_size, dtype in (
        (1, 1, 256, 256, 64, 64, torch.float16),
        (2, 4, 256, 256, 256, 64, torch.bfloat16),
        (4, 2, 256, 256, 16, 16, torch.float16),
        (1, 2, 256, 256, 64, 64, torch.float32),
        (4, 2, 256, 256, 32, 16, torch.bfloat16),
        (8, 8, 256, 256, 256, 64, torch.bfloat16),
    ):
        compiled = moe_triton.compile_moe_kernels(
            gfx1201,
            weight_format="convrot_trellis",
            logical_dtype=dtype,
            rows=rows,
            top_k=top_k,
            num_slots=8,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            group_size=group_size,
            block_size=block_size,
        )
        down_key = "trellis_int8_gemv_down_fused" if rows == 1 else "trellis_int8_gemv_down"
        assert {
            "trellis_int8_gemv_up",
            down_key,
            "int8_activate_quant",
            "weighted_reduce",
        }.issubset(compiled)
        assert ("bucket" in compiled) == (rows > 1)
        _assert_amd_trellis_compiled_kernels(compiled, "gfx1201")

    # 2. Exclusions on RDNA4: avg_m > 512 prefill and block_size < 64 prefill
    #    route cleanly through W8A8 decoded INT8 scratch grouped GEMM.
    amd_target = from_compiler(gfx1201)
    for rows, bs in ((2080, 64), (32, 32)):
        plan = plan_fn(
            amd_target,
            rows=rows,
            top_k=2,
            num_slots=8,
            active_slots_hint=0,
            logical_dtype=torch.bfloat16,
            hidden_size=256,
            intermediate_size=256,
            gate_up_out=512,
            up_block_size=bs,
            down_block_size=bs,
            activation_fn="swiglu",
        )
        assert plan.kind == "prefill"
        gluon = moe_triton._policy.select_trellis_gluon_prefill_pair(
            amd_target,
            chunk_rows=plan.chunk_rows,
            top_k=2,
            num_slots=8,
            active_slots_hint=0,
            fallback_block_m=16,
            hidden_size=256,
            intermediate_size=256,
            gate_up_out=512,
            up_block_size=bs,
            down_block_size=bs,
        )
        assert gluon is None or (gluon.up_schedule is None and gluon.down_schedule is None)
    fast_keys = {
        "trellis_int8_gemv_up",
        "trellis_int8_gemv_up_swiglu",
        "trellis_int8_gemv_down",
        "trellis_int8_gemv_down_fused",
        "trellis_gluon_w8a8_up",
        "trellis_gluon_w8a8_down",
    }
    compiled_ex = moe_triton.compile_moe_kernels(
        gfx1201,
        weight_format="convrot_trellis",
        num_slots=8,
        logical_dtype=torch.bfloat16,
        rows=32,
        top_k=2,
        hidden_size=256,
        intermediate_size=256,
        group_size=16,
        block_size=32,
    )
    assert fast_keys.isdisjoint(compiled_ex)
    assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(compiled_ex)

    # 3. Minimal gfx1200 canary (avoid multiplying variant options across identical-ISA targets).
    gfx1200 = GPUTarget("hip", "gfx1200", 32)
    for rows, expect_keys in (
        (
            1,
            {
                "trellis_int8_gemv_up",
                "trellis_int8_gemv_down_fused",
                "int8_activate_quant",
                "weighted_reduce",
            },
        ),
        (32, {"trellis_gluon_w8a8_up", "trellis_gluon_w8a8_down"}),
    ):
        canary = moe_triton.compile_moe_kernels(
            gfx1200,
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=2,
            num_slots=8,
            hidden_size=256,
            intermediate_size=256,
            group_size=64,
            block_size=64,
        )
        assert expect_keys.issubset(canary)
        _assert_amd_trellis_compiled_kernels(
            {k: v for k, v in canary.items() if not k.startswith("int8_grouped")},
            "gfx1200",
        )


@pytest.mark.parametrize(
    ("arch", "rows", "top_k", "bs", "hidden", "inter", "split_k", "dtype"),
    [
        (80, 1, 4, 256, 512, 512, 2, torch.bfloat16),
        (80, 1, 4, 256, 512, 512, 1, torch.bfloat16),
        (86, 8, 4, 256, 512, 512, 1, torch.bfloat16),
        (89, 1, 4, 128, 256, 256, 1, torch.float16),
        (120, 1, 1, 256, 512, 512, 1, torch.bfloat16),
        (120, 1, 4, 64, 256, 256, 2, torch.bfloat16),
        (120, 2, 4, 256, 512, 512, 1, torch.bfloat16),
        (120, 4, 4, 128, 256, 256, 1, torch.float16),
        (120, 1, 4, 128, 256, 256, 2, torch.float32),
        (120, 8, 4, 128, 256, 256, 1, torch.bfloat16),
        (120, 1, 4, 256, 512, 512, 1, torch.bfloat16),
        (121, 1, 4, 256, 512, 512, 2, torch.bfloat16),
    ],
)
def test_offline_nvidia_sm12x_trellis_w8a8_decode_fast_paths(
    arch: int,
    rows: int,
    top_k: int,
    bs: int,
    hidden: int,
    inter: int,
    split_k: int,
    dtype: torch.dtype,
) -> None:
    amd_keys = {
        "trellis_int8_gemv_up",
        "trellis_int8_gemv_up_swiglu",
        "trellis_int8_gemv_down",
        "trellis_int8_gemv_down_fused",
    }
    gluon_keys = {"trellis_gluon_w8a8_up", "trellis_gluon_w8a8_down"}
    compiled = _compile_nvidia_and_assert_clean(
        GPUTarget("cuda", arch, 32),
        weight_format="convrot_trellis",
        logical_dtype=dtype,
        rows=rows,
        top_k=top_k,
        num_slots=16,
        hidden_size=hidden,
        intermediate_size=inter,
        group_size=64,
        block_size=bs,
        split_k=split_k,
    )
    _assert_sm12x_trellis_compiled_keys(
        compiled,
        regime="m1" if rows == 1 else "batched",
        block_size=bs,
        split_k=split_k,
        top_k=top_k,
        rows=rows,
    )
    assert amd_keys.isdisjoint(compiled)
    assert gluon_keys.isdisjoint(compiled)


@pytest.mark.parametrize(
    ("arch", "rows", "bs", "hidden", "inter", "dtype"),
    [
        (80, 32, 64, 256, 256, torch.bfloat16),
        (80, 512, 256, 512, 512, torch.bfloat16),
        (86, 128, 128, 256, 256, torch.float16),
        (89, 512, 256, 512, 512, torch.bfloat16),
        (120, 16, 256, 512, 512, torch.bfloat16),
        (120, 32, 64, 256, 256, torch.bfloat16),
        (120, 128, 128, 256, 256, torch.float16),
        (120, 128, 256, 512, 512, torch.bfloat16),
        (120, 256, 128, 256, 256, torch.float32),
        (120, 256, 256, 512, 512, torch.bfloat16),
        (120, 512, 256, 512, 512, torch.bfloat16),
        (120, 1600, 256, 512, 512, torch.bfloat16),
        (121, 32, 64, 256, 256, torch.bfloat16),
    ],
)
def test_offline_nvidia_sm12x_trellis_w8a8_prefill_fast_paths(
    arch: int,
    rows: int,
    bs: int,
    hidden: int,
    inter: int,
    dtype: torch.dtype,
) -> None:
    amd_keys = {
        "trellis_int8_gemv_up",
        "trellis_int8_gemv_up_swiglu",
        "trellis_int8_gemv_down",
        "trellis_int8_gemv_down_fused",
    }
    w8a8_gemv_keys = {
        "trellis_w8a8_gemv_up",
        "trellis_w8a8_gemv_up_swiglu",
        "trellis_w8a8_gemv_down",
        "trellis_w8a8_gemv_down_fused",
    }
    gluon_keys = {"trellis_gluon_w8a8_up", "trellis_gluon_w8a8_down"}
    compiled = _compile_nvidia_and_assert_clean(
        GPUTarget("cuda", arch, 32),
        check_int8_mma=True,
        weight_format="convrot_trellis",
        logical_dtype=dtype,
        rows=rows,
        top_k=2,
        num_slots=8,
        hidden_size=hidden,
        intermediate_size=inter,
        group_size=64,
        block_size=bs,
    )
    assert "gather" not in compiled
    assert gluon_keys.issubset(compiled)
    assert w8a8_gemv_keys.isdisjoint(compiled)
    assert amd_keys.isdisjoint(compiled)
    for name in gluon_keys:
        _assert_sm12x_trellis_gluon_ptx(compiled[name])


def test_offline_nvidia_sm12x_trellis_w8a8_fast_paths_and_exclusions() -> None:
    """Verify SM12x exclusions (avg_m > 512 prefill and block_size < 64) route to scratch."""
    sm120 = GPUTarget("cuda", 120, 32)
    plan_fn = moe_triton._policy.plan_trellis_moe_execution
    nv_target = moe_triton.AcceleratorTarget.from_compiler_target(sm120)
    for rows, bs in ((2080, 64), (2080, 256), (4, 32), (32, 32), (1, 16)):
        plan = plan_fn(
            nv_target,
            rows=rows,
            top_k=2,
            num_slots=8,
            active_slots_hint=0,
            logical_dtype=torch.bfloat16,
            hidden_size=256,
            intermediate_size=256,
            gate_up_out=512,
            up_block_size=bs,
            down_block_size=bs,
            activation_fn="swiglu",
        )
        assert plan.kind == "prefill"
        gluon = moe_triton._policy.select_trellis_gluon_prefill_pair(
            nv_target,
            chunk_rows=plan.chunk_rows,
            top_k=2,
            num_slots=8,
            active_slots_hint=0,
            fallback_block_m=16,
            hidden_size=256,
            intermediate_size=256,
            gate_up_out=512,
            up_block_size=bs,
            down_block_size=bs,
        )
        assert gluon is None or (gluon.up_schedule is None and gluon.down_schedule is None)

    all_fast = {
        "trellis_int8_gemv_up",
        "trellis_int8_gemv_up_swiglu",
        "trellis_int8_gemv_down",
        "trellis_int8_gemv_down_fused",
        "trellis_w8a8_gemv_up",
        "trellis_w8a8_gemv_up_swiglu",
        "trellis_w8a8_gemv_down",
        "trellis_w8a8_gemv_down_fused",
        "trellis_gluon_w8a8_up",
        "trellis_gluon_w8a8_down",
    }
    compiled_ex = moe_triton.compile_moe_kernels(
        sm120,
        weight_format="convrot_trellis",
        top_k=2,
        num_slots=8,
        rows=32,
        logical_dtype=torch.bfloat16,
        block_size=32,
        hidden_size=256,
        intermediate_size=256,
        group_size=16,
    )
    assert all_fast.isdisjoint(compiled_ex)
    assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(compiled_ex)


def test_offline_trellis_compile_validation_errors() -> None:
    sm80 = GPUTarget("cuda", 80, 32)
    with pytest.raises(ValueError, match="block_size"):
        moe_triton.compile_moe_kernels(
            sm80,
            weight_format="convrot_trellis",
            group_size=64,
            hidden_size=256,
            intermediate_size=256,
            block_size=24,
        )
    with pytest.raises(ValueError, match="divisible"):
        moe_triton.compile_moe_kernels(
            sm80,
            weight_format="convrot_trellis",
            group_size=64,
            hidden_size=320,
            intermediate_size=256,
            block_size=256,
        )


def test_offline_trellis_small_block_size_scratch_compiles() -> None:
    sm80 = GPUTarget("cuda", 80, 32)
    sm120 = GPUTarget("cuda", 120, 32)
    decode_sm80 = _compile_nvidia_and_assert_clean(
        sm80,
        check_int8_mma=True,
        weight_format="convrot_trellis",
        rows=1,
        top_k=2,
        hidden_size=512,
        intermediate_size=512,
        group_size=64,
        block_size=32,
    )
    decode_sm120 = _compile_nvidia_and_assert_clean(
        sm120,
        check_int8_mma=True,
        weight_format="convrot_trellis",
        rows=1,
        top_k=2,
        hidden_size=512,
        intermediate_size=512,
        group_size=64,
        block_size=32,
    )
    prefill_compiled = _compile_nvidia_and_assert_clean(
        sm120,
        check_int8_mma=True,
        weight_format="convrot_trellis",
        rows=256,
        top_k=6,
        hidden_size=512,
        intermediate_size=512,
        group_size=64,
        block_size=32,
    )
    assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(decode_sm80)
    assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(decode_sm120)
    assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(prefill_compiled)


def _assert_trellis_prefill_matches_oracle(
    actual: torch.Tensor,
    x: torch.Tensor,
    weights: _MoEFixture,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    expert_to_slot: torch.Tensor | None = None,
    out_before: torch.Tensor | None = None,
    accumulate: bool = False,
) -> None:
    assert actual.dtype is weights.logical_dtype
    assert torch.isfinite(actual).all()
    if _INT8_MOE_GPU_AVAILABLE:
        int8_oracle_weights = _decode_trellis_moe_weights_to_int8(weights)
        expected_w8a8 = _reference_for_weights(
            x,
            int8_oracle_weights,
            topk_ids,
            topk_weights,
            expert_to_slot=expert_to_slot,
            out=out_before,
            accumulate=accumulate,
        )
        _assert_matches_reference(
            actual, expected_w8a8, weight_format="convrot_int8", dtype=weights.logical_dtype
        )
        return
    expected_a16 = _reference_for_weights(
        x,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=expert_to_slot,
        out=out_before,
        accumulate=accumulate,
    )
    _assert_matches_reference(
        actual, expected_a16, weight_format="convrot_trellis", dtype=weights.logical_dtype
    )


def _assert_trellis_decode_matches_oracle(
    actual: torch.Tensor,
    x: torch.Tensor,
    weights: _MoEFixture,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    expert_to_slot: torch.Tensor | None = None,
    out_before: torch.Tensor | None = None,
    accumulate: bool = False,
    rdna4_device: bool | None = None,
) -> None:
    use_w8a8 = (_is_rdna4_gpu() or sm80_plus_available()) if rdna4_device is None else rdna4_device
    if use_w8a8 and _INT8_MOE_GPU_AVAILABLE:
        _assert_trellis_prefill_matches_oracle(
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
    expected_a16 = _reference_for_weights(
        x,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=expert_to_slot,
        out=out_before,
        accumulate=accumulate,
    )
    _assert_matches_reference(
        actual, expected_a16, weight_format="convrot_trellis", dtype=weights.logical_dtype
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires NVIDIA SM80+ or supported ROCm"
)
@pytest.mark.parametrize("rows", [1, 4, 8])
def test_gpu_trellis_m1_and_batched_parity(
    rows: int,
) -> None:
    torch.manual_seed(960 + rows)
    # Cover asymmetric block sizes (256 vs 128), misses, duplicate experts, and out accumulation.
    # 12 slots keeps rows=4 (avg_m=1 -> bm=2) and rows=8 (avg_m=2 -> bm=4) on batched GEMV.
    weights = _make_trellis_moe_weights(
        12,
        256,
        128,
        group_size=64,
        activation_fn="swiglu",
        up_first=(rows == 4),
        dtype=torch.bfloat16,
        device="cuda",
        seed=961 + rows,
    )
    x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    topk_ids = torch.randint(0, 14, (rows, 3), device="cuda", dtype=torch.int64)
    topk_ids[0, 0] = topk_ids[0, 1] = 2  # duplicate slot hit within row
    topk_weights = torch.rand((rows, 3), device="cuda", dtype=torch.bfloat16) + 0.1
    slot_map = torch.tensor(
        [1, -1, 0, 3, -1, 2, 5, 4, 7, 6, 9, 8, 11, 10], device="cuda", dtype=torch.int64
    )

    expected_gemv = (
        (
            "trellis_moe_dp4a_w8a8_up_swiglu_kernel"
            if rows == 1
            else "trellis_moe_dp4a_w8a8_gemv_kernel"
        )
        if sm80_plus_available()
        else (
            (
                "trellis_moe_int8_dot4_gemv_kernel"
                if rows == 1
                else "trellis_moe_int8_batched_kernel"
            )
            if _is_rdna4_gpu()
            else "int8_moe_grouped_gemm_kernel"
        )
    )
    out, launches = _record_triton_launches(
        lambda: _call_moe(x, weights, topk_ids, topk_weights, expert_to_slot=slot_map)
    )
    assert any(expected_gemv in name for name in launches)
    _assert_trellis_decode_matches_oracle(
        out, x, weights, topk_ids, topk_weights, expert_to_slot=slot_map
    )

    # Preserve caller-owned strided out on all-miss accumulate and verify two-wave prepared reuse.
    all_miss = torch.full((rows, 3), -1, device="cuda", dtype=torch.int64)
    backing = torch.full((rows, 288), float("nan"), device="cuda", dtype=torch.bfloat16)
    out_view = backing[:, :256]
    out_view.fill_(2.5)
    _call_moe(x, weights, all_miss, topk_weights, out=out_view, accumulate=True)
    assert torch.equal(out_view, torch.full_like(out_view, 2.5))
    assert torch.isnan(backing[:, 256:]).all()

    prep = _prep_moe(x, weights)
    wave1 = torch.tensor(
        [1, -1, 0, -1, -1, -1, 5, -1, 7, -1, 9, -1, 11, -1], device="cuda", dtype=torch.int64
    )
    wave2 = torch.tensor(
        [-1, -1, -1, 3, -1, 2, -1, 4, -1, 6, -1, 8, -1, 10], device="cuda", dtype=torch.int64
    )
    acc = torch.full_like(x, 0.5)
    acc_before = acc.clone()
    for wave in (wave1, wave2):
        _call_moe(
            prep,
            weights,
            topk_ids,
            topk_weights,
            expert_to_slot=wave,
            out=acc,
            accumulate=True,
        )
    _assert_trellis_decode_matches_oracle(
        acc,
        x,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=slot_map,
        out_before=acc_before,
        accumulate=True,
    )

    # Extra coverage: non-pow2 T=224, GeLU, FP16/FP32, and wide Split-K > 1.
    if rows == 1:
        for dtype, act in ((torch.float16, "gelu_tanh"), (torch.float32, "swiglu")):
            w_224 = _make_trellis_moe_weights(
                3,
                448,
                224,
                group_size=16,
                activation_fn=act,
                dtype=dtype,
                device="cuda",
                seed=965,
            )
            x_224 = torch.randn((1, 448), device="cuda", dtype=dtype)
            ids_224 = torch.tensor([[0, 2]], device="cuda", dtype=torch.int64)
            wts_224 = torch.tensor([[0.6, 0.4]], device="cuda", dtype=dtype)
            _assert_trellis_decode_matches_oracle(
                _call_moe(x_224, w_224, ids_224, wts_224), x_224, w_224, ids_224, wts_224
            )
    if rows == 4:
        # Narrow out_features + deep K triggers split_k_up > 1 and moe_splitk_reduce_kernel.
        w_splitk = _make_trellis_moe_weights(
            2,
            36864,
            64,
            group_size=64,
            activation_fn="gelu_tanh",
            dtype=torch.bfloat16,
            device="cuda",
            seed=966,
        )
        sm_count = torch.cuda.get_device_properties(0).multi_processor_count
        for splitk_rows in (1, 2):
            x_sk = torch.randn((splitk_rows, 36864), device="cuda", dtype=torch.bfloat16)
            ids_sk = torch.zeros((splitk_rows, 1), device="cuda", dtype=torch.int64)
            wts_sk = torch.full((splitk_rows, 1), 0.75, device="cuda", dtype=torch.bfloat16)
            out_sk, launches_sk = _record_triton_launches(
                lambda x_sk=x_sk, ids_sk=ids_sk, wts_sk=wts_sk: _call_moe(
                    x_sk, w_splitk, ids_sk, wts_sk, active_slots_hint=1
                )
            )
            expected_sk_gemv = (
                (
                    "trellis_moe_int8_dot4_gemv_kernel"
                    if splitk_rows == 1
                    else "trellis_moe_int8_batched_kernel"
                )
                if _is_rdna4_gpu() and not sm80_plus_available()
                else expected_gemv
            )
            assert any(expected_sk_gemv in name for name in launches_sk)
            if sm_count >= 32:
                assert any("moe_splitk_reduce_kernel" in name for name in launches_sk)
            _assert_trellis_decode_matches_oracle(out_sk, x_sk, w_splitk, ids_sk, wts_sk)

        # Sparse-batched parity (covers low-avg_m RDNA4 schedule as well as denser batched).
        w_sparse = _make_trellis_moe_weights(
            16,
            256,
            128,
            group_size=64,
            activation_fn="swiglu",
            dtype=torch.bfloat16,
            device="cuda",
            seed=967,
        )
        x_sp = torch.randn((2, 256), device="cuda", dtype=torch.bfloat16)
        ids_sp = torch.tensor([[0, 3], [5, 9]], device="cuda", dtype=torch.int64)
        wts_sp = torch.tensor([[0.6, 0.4], [0.3, 0.7]], device="cuda", dtype=torch.bfloat16)
        _assert_trellis_decode_matches_oracle(
            _call_moe(x_sp, w_sparse, ids_sp, wts_sp), x_sp, w_sparse, ids_sp, wts_sp
        )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires NVIDIA SM80+ or supported ROCm"
)
def test_gpu_trellis_single_slot_high_tile_batched_parity() -> None:
    torch.manual_seed(968)
    w_hi = _make_trellis_moe_weights(
        1,
        32768,
        128,
        group_size=64,
        activation_fn="gelu_tanh",
        dtype=torch.bfloat16,
        device="cuda",
        seed=968,
    )
    x_hi = torch.randn((16, 32768), device="cuda", dtype=torch.bfloat16) * 0.05
    ids_hi = torch.zeros((16, 1), device="cuda", dtype=torch.int64)
    wts_hi = torch.ones((16, 1), device="cuda", dtype=torch.bfloat16)
    # avg_m = 16 > 2 (SM80+) and > 8 (RDNA4): both use Gluon W8A8; other AMD uses scratch.
    expected_kernel = (
        "trellis_moe_gluon_w8a8_kernel"
        if (sm80_plus_available() or _is_rdna4_gpu())
        else "int8_moe_grouped_gemm_kernel"
    )
    out_hi, launches_hi = _record_triton_launches(lambda: _call_moe(x_hi, w_hi, ids_hi, wts_hi))
    assert any(expected_kernel in name for name in launches_hi)
    _assert_trellis_decode_matches_oracle(out_hi, x_hi, w_hi, ids_hi, wts_hi)


def _assert_trellis_prefill_multiwindow_dispatch() -> None:
    # 6 slots x 5632 x 2048 = 66 MiB (> 64 MiB scratch) exercises Gluon vs multi-window scratch.
    w_multi = _make_trellis_moe_weights(
        6,
        2048,
        2816,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=975,
    )
    x_m = torch.randn((24, 2048), device="cuda", dtype=torch.bfloat16)
    ids_m = torch.randint(0, 6, (24, 2), device="cuda", dtype=torch.int64)
    wts_m = torch.rand((24, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    out_m, launches_m = _record_triton_launches(lambda: _call_moe(x_m, w_multi, ids_m, wts_m))
    decode_launches = [name for name in launches_m if "decode_slots_int8_kernel" in name]
    grouped_launches = [name for name in launches_m if "int8_moe_grouped_gemm_kernel" in name]
    gluon_launches = [name for name in launches_m if "trellis_moe_gluon_w8a8_kernel" in name]
    if sm80_plus_available() or _is_rdna4_gpu():
        # SM80+ and RDNA4 route both gate_up and down through fused Gluon W8A8.
        assert len(decode_launches) == 0
        assert len(grouped_launches) == 0
        assert len(gluon_launches) == 2
    else:
        assert len(decode_launches) >= 3  # >=2 up windows + >=1 down window
        assert len(grouped_launches) >= 3
    _assert_trellis_prefill_matches_oracle(out_m, x_m, w_multi, ids_m, wts_m)
    if sm80_plus_available() or _is_rdna4_gpu():
        # Non-Gluon bs=224 (6 * 5824 * 2016 = 67 MiB) still exercises multi-window scratch.
        w_scratch = _make_trellis_moe_weights(
            6,
            2016,
            2912,
            group_size=16,
            dtype=torch.bfloat16,
            device="cuda",
            seed=976,
        )
        x_s = torch.randn((24, 2016), device="cuda", dtype=torch.bfloat16)
        out_s, launches_s = _record_triton_launches(lambda: _call_moe(x_s, w_scratch, ids_m, wts_m))
        assert sum("decode_slots_int8_kernel" in name for name in launches_s) >= 3
        assert sum("int8_moe_grouped_gemm_kernel" in name for name in launches_s) >= 3
        _assert_trellis_prefill_matches_oracle(out_s, x_s, w_scratch, ids_m, wts_m)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires NVIDIA SM80+ or supported ROCm"
)
@pytest.mark.parametrize(
    ("activation_fn", "up_first", "dtype", "rows"),
    [
        pytest.param("gelu_tanh", False, torch.float16, 32, id="gelu-fp16-r32"),
        pytest.param("swiglu", True, torch.bfloat16, 32, id="swiglu-upfirst-bf16-r32"),
        pytest.param("swiglu", False, torch.bfloat16, 64, id="swiglu-bf16-r64"),
    ],
)
def test_gpu_trellis_prefill_parity_and_multichunk(
    activation_fn: ActivationKind,
    up_first: bool,
    dtype: torch.dtype,
    rows: int,
) -> None:
    torch.manual_seed(970 + rows + int(up_first))
    weights = _make_trellis_moe_weights(
        6,
        256,
        128,
        group_size=64,
        activation_fn=activation_fn,
        up_first=up_first,
        dtype=dtype,
        device="cuda",
        seed=971,
    )
    x = torch.randn((rows, 256), device="cuda", dtype=dtype)
    topk_ids = torch.randint(0, 8, (rows, 2), device="cuda", dtype=torch.int64)
    topk_weights = torch.rand((rows, 2), device="cuda", dtype=dtype) + 0.1
    # Map subsets of experts with unmapped slots (slots 4 and 5 stay inactive and get skipped).
    slot_map = torch.tensor([1, -1, 0, 3, -1, 2, -1, -1], device="cuda", dtype=torch.int64)

    actual = _call_moe(x, weights, topk_ids, topk_weights, expert_to_slot=slot_map)
    _assert_trellis_prefill_matches_oracle(
        actual, x, weights, topk_ids, topk_weights, expert_to_slot=slot_map
    )

    # Prepared input reuse across prefill waves with accumulate=True.
    prep = _prep_moe(x, weights)
    wave1 = torch.tensor([1, -1, 0, -1, -1, -1, -1, -1], device="cuda", dtype=torch.int64)
    wave2 = torch.tensor([-1, -1, -1, 3, -1, 2, -1, -1], device="cuda", dtype=torch.int64)
    out_acc = torch.full_like(x, 0.75)
    oracle_acc = out_acc.clone()
    _call_moe(
        prep,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=wave1,
        out=out_acc,
        accumulate=True,
    )
    _call_moe(
        prep,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=wave2,
        out=out_acc,
        accumulate=True,
    )
    if _INT8_MOE_GPU_AVAILABLE:
        int8_oracle = _decode_trellis_moe_weights_to_int8(weights)
        prep_i8 = _prep_moe(x, int8_oracle)
        _call_moe(
            prep_i8,
            int8_oracle,
            topk_ids,
            topk_weights,
            expert_to_slot=wave1,
            out=oracle_acc,
            accumulate=True,
        )
        _call_moe(
            prep_i8,
            int8_oracle,
            topk_ids,
            topk_weights,
            expert_to_slot=wave2,
            out=oracle_acc,
            accumulate=True,
        )
        torch.testing.assert_close(out_acc, oracle_acc, rtol=1e-4, atol=1e-4)
    else:
        _assert_matches_reference(
            out_acc,
            _reference_for_weights(
                x,
                weights,
                topk_ids,
                topk_weights,
                expert_to_slot=slot_map,
                out=oracle_acc,
                accumulate=True,
            ),
            weight_format="convrot_trellis",
            dtype=dtype,
        )

    if rows == 64:
        # Non-pow2 T=224 in prefill regime.
        w_224 = _make_trellis_moe_weights(
            4,
            448,
            224,
            group_size=16,
            dtype=torch.bfloat16,
            device="cuda",
            seed=974,
        )
        x_224 = torch.randn((32, 448), device="cuda", dtype=torch.bfloat16)
        ids_224 = torch.randint(0, 4, (32, 2), device="cuda", dtype=torch.int64)
        wts_224 = torch.rand((32, 2), device="cuda", dtype=torch.bfloat16) + 0.1
        _assert_trellis_prefill_matches_oracle(
            _call_moe(x_224, w_224, ids_224, wts_224), x_224, w_224, ids_224, wts_224
        )

    if up_first and _INT8_MOE_GPU_AVAILABLE:
        _assert_trellis_prefill_multiwindow_dispatch()


@pytest.mark.gpu
@pytest.mark.skipif(
    not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires NVIDIA SM80+ or supported ROCm"
)
def test_gpu_trellis_prefill_edge_cases() -> None:
    torch.manual_seed(973)
    weights = _make_trellis_moe_weights(
        3,
        256,
        128,
        group_size=64,
        dtype=torch.float32,
        device="cuda",
        seed=973,
    )
    x = torch.randn((24, 256), device="cuda", dtype=torch.float32)
    ids_i32 = torch.randint(0, 4, (24, 2), device="cuda", dtype=torch.int32)
    wts = torch.rand((24, 2), device="cuda", dtype=torch.float32) + 0.1
    map_i32 = torch.tensor([1, -1, 0, 2], device="cuda", dtype=torch.int32)

    direct = _call_moe(x, weights, ids_i32, wts, expert_to_slot=map_i32)
    _assert_trellis_prefill_matches_oracle(direct, x, weights, ids_i32, wts, expert_to_slot=map_i32)
    prep = _prep_moe(x, weights)
    alias_out = x.clone()
    _call_moe(
        prep,
        weights,
        ids_i32,
        wts,
        expert_to_slot=map_i32,
        out=alias_out,
    )
    torch.testing.assert_close(alias_out, direct, rtol=1e-5, atol=1e-5)

    all_miss = torch.full((24, 2), -1, device="cuda", dtype=torch.int32)
    backing = torch.full((24, 288), float("nan"), device="cuda", dtype=torch.float32)
    out_view = backing[:, :256]
    out_view.fill_(1.75)
    _call_moe(x, weights, all_miss, wts, out=out_view, accumulate=True)
    assert torch.equal(out_view, torch.full_like(out_view, 1.75))
    assert torch.isnan(backing[:, 256:]).all()


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE, reason="requires SM80+ CUDA or supported ROCm INT8 MoE"
)
def test_gpu_trellis_prefill_intra_expert_row_windowing() -> None:
    torch.manual_seed(976)
    # Single expert where gate_up=72 MiB (>64 MiB) and down=36 MiB (>32 MiB) trigger row windowing.
    weights = _make_trellis_moe_weights(
        1,
        4608,
        8192,
        group_size=64,
        activation_fn="swiglu",
        up_first=False,
        dtype=torch.bfloat16,
        device="cuda",
        seed=977,
    )
    x = torch.randn((24, 4608), device="cuda", dtype=torch.bfloat16)
    topk_ids = torch.zeros((24, 1), device="cuda", dtype=torch.int64)
    topk_weights = torch.full((24, 1), 0.75, device="cuda", dtype=torch.bfloat16)

    # Warm JIT/caches first, then measure peak workspace during windowed execution.
    _ = _call_moe(x, weights, topk_ids, topk_weights)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    actual, launches = _record_triton_launches(
        lambda: _call_moe(x, weights, topk_ids, topk_weights)
    )
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - baseline

    decode_launches = [name for name in launches if "decode_slots_int8_kernel" in name]
    grouped_launches = [name for name in launches if "int8_moe_grouped_gemm_kernel" in name]
    gluon_launches = [name for name in launches if "trellis_moe_gluon_w8a8_kernel" in name]
    if _INT8_MOE_GPU_AVAILABLE and (sm80_plus_available() or _is_rdna4_gpu()):
        assert len(gluon_launches) == 2
        assert len(decode_launches) == 0
        assert len(grouped_launches) == 0
        assert peak_delta < 16 * 1024 * 1024
        _assert_trellis_prefill_matches_oracle(actual, x, weights, topk_ids, topk_weights)

        # avg_m=520 > 512 falls back cleanly to intra-expert row windowing.
        x_hi = torch.randn((520, 4608), device="cuda", dtype=torch.bfloat16)
        ids_hi = torch.zeros((520, 1), device="cuda", dtype=torch.int64)
        wts_hi = torch.full((520, 1), 0.75, device="cuda", dtype=torch.bfloat16)
        _ = _call_moe(x_hi, weights, ids_hi, wts_hi)
        torch.cuda.synchronize()
        baseline_hi = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        actual_hi, launches_hi = _record_triton_launches(
            lambda: _call_moe(x_hi, weights, ids_hi, wts_hi)
        )
        torch.cuda.synchronize()
        peak_delta_hi = torch.cuda.max_memory_allocated() - baseline_hi
        assert not any("trellis_moe_gluon_w8a8_kernel" in name for name in launches_hi)
        dec_hi = [name for name in launches_hi if "decode_slots_int8_kernel" in name]
        grp_hi = [name for name in launches_hi if "int8_moe_grouped_gemm_kernel" in name]
        assert len(dec_hi) > 2
        assert len(grp_hi) == len(dec_hi)
        assert peak_delta_hi < (88 if exact_sm120_available() else 56) * 1024 * 1024
        _assert_trellis_prefill_matches_oracle(actual_hi, x_hi, weights, ids_hi, wts_hi)
        return
    assert len(decode_launches) > 2
    assert len(grouped_launches) == len(decode_launches)
    assert peak_delta < (88 if exact_sm120_available() else 56) * 1024 * 1024
    _assert_trellis_prefill_matches_oracle(actual, x, weights, topk_ids, topk_weights)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_TRELLIS_MOE_GPU_AVAILABLE and _INT8_MOE_GPU_AVAILABLE and _is_rdna4_gpu()),
    reason="requires AMD RDNA4 ROCm GPU with ConvRot INT8 W8A8 support",
)
def test_gpu_rdna4_trellis_prefill_gluon_w8a8_bit_exact() -> None:
    # Cover all 6 M-tiers (avg_m=8, 24, 48, 96, 128, 192, 256, 512), non-multiple-of-128
    # out_features, all block sizes (64..256), and rates up to 6.0 bpw.
    cases: list[
        tuple[
            int,
            int,
            int,
            int,
            int,
            int,
            float,
            torch.dtype,
            ActivationKind,
            float | None,
        ]
    ] = [
        (32, 2, 8, 192, 192, 64, 4.5, torch.bfloat16, "swiglu", 6.0),
        (48, 2, 4, 256, 192, 64, 6.0, torch.float16, "gelu_tanh", None),
        (96, 2, 4, 256, 256, 128, 6.0, torch.float32, "swiglu", None),
        (192, 2, 4, 192, 192, 64, 6.0, torch.bfloat16, "swiglu", None),
        (256, 2, 4, 256, 256, 128, 4.5, torch.bfloat16, "swiglu", None),
        (384, 2, 4, 256, 256, 256, 4.5, torch.float16, "gelu_tanh", None),
        (512, 2, 4, 256, 256, 128, 4.5, torch.bfloat16, "swiglu", None),
        (1024, 2, 4, 256, 256, 256, 4.5, torch.bfloat16, "swiglu", None),
    ]
    for idx, (
        rows,
        top_k,
        num_slots,
        hidden_size,
        inter_size,
        block_size,
        bpw,
        dtype,
        act,
        bound,
    ) in enumerate(cases):
        torch.manual_seed(9800 + idx)
        w = _make_trellis_moe_weights(
            num_slots,
            hidden_size,
            inter_size,
            group_size=64,
            activation_fn=act,
            dtype=dtype,
            device="cuda",
            seed=9810 + idx,
            up_block_size=block_size,
            down_block_size=block_size,
            code_bits=bpw,
            gate_bound=bound,
            up_bound=bound,
        )
        w_i8 = _decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((rows, hidden_size), device="cuda", dtype=dtype) * 0.25
        ids = torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)
        wts = (torch.rand((rows, top_k), device="cuda", dtype=dtype) + 0.1).to(dtype)

        actual, launches = _record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts: _call_moe(x, w, ids, wts)
        )
        expected = _call_moe(x, w_i8, ids, wts)
        gluon_launches = [name for name in launches if "trellis_moe_gluon_w8a8_kernel" in name]
        assert len(gluon_launches) == 2
        assert not any("decode_slots_int8_kernel" in name for name in launches)
        assert torch.equal(actual, expected)

    # Accumulate=True, partial slot map, and all-miss caller-owned output preservation.
    torch.manual_seed(9850)
    w_acc = _make_trellis_moe_weights(
        4,
        256,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=9851,
        up_block_size=64,
        down_block_size=64,
        code_bits=6.0,
    )
    w_acc_i8 = _decode_trellis_moe_weights_to_int8(w_acc)
    x_acc = torch.randn((32, 256), device="cuda", dtype=torch.bfloat16) * 0.25
    ids_acc = torch.randint(0, 6, (32, 2), device="cuda", dtype=torch.int64)
    wts_acc = torch.rand((32, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    slot_map = torch.tensor([1, -1, 0, 3, -1, 2], device="cuda", dtype=torch.int64)
    out_t = torch.full_like(x_acc, 0.5)
    out_i = out_t.clone()
    _call_moe(x_acc, w_acc, ids_acc, wts_acc, expert_to_slot=slot_map, out=out_t, accumulate=True)
    _call_moe(
        x_acc, w_acc_i8, ids_acc, wts_acc, expert_to_slot=slot_map, out=out_i, accumulate=True
    )
    assert torch.equal(out_t, out_i)

    all_miss = torch.full((32, 2), -1, device="cuda", dtype=torch.int64)
    out_miss = torch.full_like(x_acc, 1.25)
    _call_moe(x_acc, w_acc, all_miss, wts_acc, out=out_miss, accumulate=True)
    assert torch.equal(out_miss, torch.full_like(x_acc, 1.25))

    # avg_m = 520 > 512 falls back to decoded INT8 scratch grouped GEMM while staying bit-exact.
    x_fb = torch.randn((1040, 256), device="cuda", dtype=torch.bfloat16) * 0.25
    ids_fb = torch.randint(0, 4, (1040, 2), device="cuda", dtype=torch.int64)
    wts_fb = torch.rand((1040, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    actual_fb, launches_fb = _record_triton_launches(lambda: _call_moe(x_fb, w_acc, ids_fb, wts_fb))
    expected_fb = _call_moe(x_fb, w_acc_i8, ids_fb, wts_fb)
    assert not any("trellis_moe_gluon_w8a8_kernel" in name for name in launches_fb)
    assert sum("decode_slots_int8_kernel" in name for name in launches_fb) >= 2
    assert sum("int8_moe_grouped_gemm_kernel" in name for name in launches_fb) >= 2
    assert torch.equal(actual_fb, expected_fb)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_convrot_int8_gather_free_prefill_tiers_and_trellis_parity() -> None:
    torch.manual_seed(9865)
    # Exercise both RDNA4 INT8 prefill avg_m tiers (20 <= 48, 100 & 160 > 48)
    # plus unaligned (N, K) tail handling across dtypes (gather-free up projection).
    for dtype in (torch.bfloat16, torch.float16):
        w_i8 = _make_moe_weights(
            4,
            208,
            144,
            weight_format="convrot_int8",
            group_size=16,
            dtype=dtype,
            device="cuda",
            seed=9866 + int(dtype is torch.float16),
        )
        slot_map = torch.tensor([2, -1, 0, 3, -1, 1], device="cuda", dtype=torch.int64)
        for rows in (40, 200, 320):
            x = torch.randn((rows, 208), device="cuda", dtype=dtype) * 0.25
            ids = torch.randint(-1, 6, (rows, 2), device="cuda", dtype=torch.int64)
            wts = (torch.rand((rows, 2), device="cuda", dtype=dtype) + 0.1).to(dtype)
            out_actual = torch.full_like(x, 0.5)
            out_expected = out_actual.clone()
            res, launches = _record_triton_launches(
                lambda x=x, w_i8=w_i8, ids=ids, wts=wts, slot_map=slot_map, out_actual=out_actual: (
                    _call_moe(
                        x,
                        w_i8,
                        ids,
                        wts,
                        expert_to_slot=slot_map,
                        out=out_actual,
                        accumulate=True,
                    )
                )
            )
            assert res is out_actual
            assert launches.count("int8_moe_grouped_gemm_kernel") == 2
            expected = _reference_for_weights(
                x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_expected, accumulate=True
            )
            _assert_matches_reference(res, expected, weight_format="convrot_int8", dtype=dtype)

    if _TRELLIS_MOE_GPU_AVAILABLE:
        w_t = _make_trellis_moe_weights(
            4,
            192,
            192,
            group_size=64,
            dtype=torch.bfloat16,
            device="cuda",
            seed=9870,
        )
        w_i8 = _decode_trellis_moe_weights_to_int8(w_t)
        for rows in (40, 200, 320, 400):
            x = torch.randn((rows, 192), device="cuda", dtype=torch.bfloat16) * 0.25
            ids = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            out_t = _call_moe(x, w_t, ids, wts)
            out_i = _call_moe(x, w_i8, ids, wts)
            assert torch.equal(out_t, out_i)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_TRELLIS_MOE_GPU_AVAILABLE and _is_rdna4_gpu()),
    reason="requires AMD RDNA4 ROCm GPU",
)
def test_gpu_rdna4_trellis_decode_int8_dot4_edge_cases() -> None:
    torch.manual_seed(9860)
    # 6.0 bpw, block_size=16, prepared_input, and FP32.
    specs = [
        ("6bpw", 64, 64, 6.0, torch.bfloat16, False),
        ("down_bs16", 64, 16, 6.0, torch.float16, False),
        ("fp16_prep", None, None, 4.5, torch.float16, True),
        ("bf16_prep", None, None, 4.5, torch.bfloat16, True),
        ("fp32", 64, 64, 4.5, torch.float32, False),
    ]
    for idx, (_label, up_bs, dn_bs, bpw, dtype, use_prep) in enumerate(specs):
        w = _make_trellis_moe_weights(
            4,
            256,
            128,
            group_size=64,
            activation_fn="swiglu",
            dtype=dtype,
            device="cuda",
            seed=9861 + idx,
            up_block_size=up_bs,
            down_block_size=dn_bs,
            code_bits=bpw,
        )
        w_int8 = _decode_trellis_moe_weights_to_int8(w)
        for rows in (1, 4, 16):
            x = torch.randn((rows, 256), device="cuda", dtype=dtype) * 0.25
            ids = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts = (torch.rand((rows, 2), device="cuda", dtype=dtype) + 0.1).to(dtype)
            prep = _prep_moe(x, w) if use_prep else None
            if prep is not None:
                assert prep.format == "convrot_int8"
                assert prep.data.dtype is torch.int8
                assert prep.scale is not None
                assert prep.scale.dtype is torch.float32
            actual, launches = _record_triton_launches(
                lambda x=x, w=w, ids=ids, wts=wts, prep=prep: _call_moe(
                    prep if prep is not None else x, w, ids, wts
                )
            )
            if rows == 1:
                assert any("trellis_moe_int8_dot4_gemv_kernel" in name for name in launches)
                assert any("trellis_moe_int8_dot4_down_fused_kernel" in name for name in launches)
            else:
                eff_dn_bs = 128 if dn_bs is None else dn_bs
                exp_dn = (
                    "trellis_moe_int8_dot4_gemv_kernel"
                    if eff_dn_bs < 64
                    else "trellis_moe_int8_batched_kernel"
                )
                assert "trellis_moe_int8_batched_kernel" in launches
                assert exp_dn in launches
            expected_i8 = _call_moe(x, w_int8, ids, wts)
            if dtype != torch.float32:
                assert torch.equal(actual, expected_i8)
            _assert_trellis_decode_matches_oracle(actual, x, w, ids, wts)

    # bs=256 across all 4B-aligned width tiers (64..192B), H=2048 (grid_n=2064 guard),
    # and I=512 (2 blocks/row).
    w_qwen = _make_trellis_moe_weights(
        4,
        2048,
        512,
        group_size=256,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device="cuda",
        seed=9868,
        up_block_size=256,
        down_block_size=256,
        code_bits=4.5,
    )
    w_qwen_i8 = _decode_trellis_moe_weights_to_int8(w_qwen)
    for rows in (1, 4):
        x = torch.randn((rows, 2048), device="cuda", dtype=torch.bfloat16) * 0.25
        ids = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
        wts = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(torch.bfloat16)
        actual = _call_moe(x, w_qwen, ids, wts)
        expected_i8 = _call_moe(x, w_qwen_i8, ids, wts)
        assert torch.equal(actual, expected_i8)

    # Misaligned qdata (storage_offset / data_ptr % 4 != 0) is rejected by _MoEFixture.
    w_base = _make_trellis_moe_weights(
        2,
        256,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=9870,
        up_block_size=64,
        down_block_size=64,
    )
    pad = torch.empty(w_base.gate_up_qdata.numel() + 16, dtype=torch.uint8, device="cuda")
    off = 1 if pad.data_ptr() % 4 == 0 else 0
    misaligned_up = pad[off : off + w_base.gate_up_qdata.numel()].view_as(w_base.gate_up_qdata)
    misaligned_up.copy_(w_base.gate_up_qdata)
    with pytest.raises(ValueError, match="4-byte aligned"):
        _MoEFixture.from_quantized(
            misaligned_up,
            w_base.gate_up_scale,
            w_base.down_qdata,
            w_base.down_scale,
            logical_dtype=torch.bfloat16,
            group_size=64,
            gate_up_block_scales=w_base.gate_up_block_scales,
            down_block_scales=w_base.down_block_scales,
            gate_up_row_offsets=w_base.gate_up_row_offsets,
            down_row_offsets=w_base.down_row_offsets,
            gate_up_slot_offsets=w_base.gate_up_slot_offsets,
            down_slot_offsets=w_base.down_slot_offsets,
            gate_up_block_size=64,
            down_block_size=64,
        )


def _make_rdna4_sparse_decode_fixture(
    seed: int,
) -> tuple[_MoEFixture, _MoEFixture, torch.Tensor, int, int]:
    num_slots, hidden, inter = 16, 2048, 512
    w_trellis = _make_trellis_moe_weights(
        num_slots,
        hidden,
        inter,
        group_size=256,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device="cuda",
        seed=seed,
        up_block_size=256,
        down_block_size=256,
        code_bits=4.5,
    )
    w_i8 = _decode_trellis_moe_weights_to_int8(w_trellis)
    slot_map = torch.tensor(
        [i if i % 4 != 3 else -1 for i in range(num_slots)],
        device="cuda",
        dtype=torch.int64,
    )
    return w_trellis, w_i8, slot_map, num_slots, hidden


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_TRELLIS_MOE_GPU_AVAILABLE and _is_rdna4_gpu()),
    reason="requires AMD RDNA4 ROCm GPU",
)
def test_gpu_rdna4_sparse_decode_unbatched_and_fused_down() -> None:
    """Verify RDNA4 sparse M=2 unbatched and multi-row fused-down decode parity and dispatch."""
    torch.manual_seed(9872)
    w_trellis, w_i8, slot_map, num_slots, hidden = _make_rdna4_sparse_decode_fixture(seed=9873)

    # 1. Trellis sparse decode: M=2/4/8 all route through multi-warp batched LDS up + short down
    #    + weighted_reduce, including H=2048 cliff dodging, all-miss -0.0 preservation, and parity.
    for rows in (2, 4, 8):
        top_k = 2
        x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 0.25
        ids = torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)
        ids[0] = 3  # all-miss row under slot_map
        ids[1, 0] = 3  # partial-miss row
        ids[1, 1] = 2
        wts = (torch.rand((rows, top_k), device="cuda", dtype=torch.bfloat16) + 0.1).to(
            torch.bfloat16
        )
        out_t = torch.full((rows, hidden), -0.0, device="cuda", dtype=torch.bfloat16)
        out_i8 = out_t.clone()
        actual, launches = _record_triton_launches(
            lambda x=x, ids=ids, wts=wts, out_t=out_t: _call_moe(
                x, w_trellis, ids, wts, expert_to_slot=slot_map, out=out_t, accumulate=True
            )
        )
        assert actual is out_t
        assert launches == [
            "rotate_quantize_rows_kernel",
            "moe_bucket_tokens_kernel",
            "trellis_moe_int8_batched_kernel",
            "int8_moe_activate_quant_kernel",
            "trellis_moe_int8_batched_kernel",
            "moe_m1_weighted_reduce_kernel",
        ]
        expected_i8 = _call_moe(
            x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_i8, accumulate=True
        )
        assert torch.signbit(actual[0]).all()
        assert torch.equal(actual, expected_i8)

    # 2. ConvRot INT8 sparse decode: M=2 (top_k=2 -> P*4=16<=16) unbatched+fused_down,
    #    M=4 (top_k=1 -> P*4=16<=16) batched+fused_down, preserving -0.0 on all-miss rows.
    for rows, top_k, expect_bucket in ((2, 2, False), (4, 1, True)):
        x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 0.25
        ids = torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)
        ids[0] = 3  # all-miss row under slot_map
        ids[1, 0] = 4
        wts = (torch.rand((rows, top_k), device="cuda", dtype=torch.bfloat16) + 0.1).to(
            torch.bfloat16
        )
        out_buf = torch.full((rows, hidden), -0.0, device="cuda", dtype=torch.bfloat16)
        expected = _reference_for_weights(
            x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_buf.clone(), accumulate=True
        )
        actual, launches = _record_triton_launches(
            lambda x=x, ids=ids, wts=wts, out_buf=out_buf: _call_moe(
                x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_buf, accumulate=True
            )
        )
        assert ("moe_bucket_tokens_kernel" in launches) is expect_bucket
        assert any("int8_moe_gemv_kernel" in name for name in launches)
        assert any("int8_moe_down_fused_kernel" in name for name in launches)
        assert "moe_m1_weighted_reduce_kernel" not in launches
        assert torch.signbit(actual[0]).all()
        _assert_matches_reference(
            actual[1:], expected[1:], weight_format="convrot_int8", dtype=torch.bfloat16
        )


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_TRELLIS_MOE_GPU_AVAILABLE and _is_rdna4_gpu()),
    reason="requires AMD RDNA4 ROCm GPU",
)
def test_gpu_rdna4_sparse_decode_compile_dynamic() -> None:
    """Verify ``torch.compile(fullgraph=True, dynamic=True)`` across sparse RDNA4 decode paths."""
    torch.manual_seed(9874)
    w_trellis, w_i8, slot_map, num_slots, hidden = _make_rdna4_sparse_decode_fixture(seed=9875)

    for w_cur in (w_trellis, w_i8):

        def _run_compiled(
            inp: torch.Tensor,
            r_ids: torch.Tensor,
            r_wts: torch.Tensor,
            w_cur: _MoEFixture = w_cur,
        ) -> torch.Tensor:
            return _call_moe(inp, w_cur, r_ids, r_wts, expert_to_slot=slot_map)

        torch._dynamo.reset()
        counter = CompileCounter()
        counted = torch.compile(_run_compiled, fullgraph=True, dynamic=True, backend=counter)
        with torch.inference_mode():
            # Start with rows=3 != top_k=2 so Dynamo does not specialize rows == top_k.
            for rows in (3, 2, 4, 8):
                x_c = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 0.25
                ids_c = torch.randint(0, num_slots, (rows, 2), device="cuda", dtype=torch.int64)
                wts_c = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(
                    torch.bfloat16
                )
                counted(x_c, ids_c, wts_c)
        assert counter.frame_count == 1

        torch._dynamo.reset()
        compiled = torch.compile(_run_compiled, fullgraph=True, dynamic=True)
        with torch.inference_mode():
            for rows in (3, 2, 4, 8, 1):
                x_c = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 0.25
                ids_c = torch.randint(0, num_slots, (rows, 2), device="cuda", dtype=torch.int64)
                wts_c = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(
                    torch.bfloat16
                )
                torch.testing.assert_close(
                    compiled(x_c, ids_c, wts_c),
                    _run_compiled(x_c, ids_c, wts_c),
                    rtol=1e-4,
                    atol=1e-4,
                )


def _assert_trellis_int8_prepared(prep: PreparedActivation, rows: int, hidden: int) -> None:
    assert prep.format == "convrot_int8"
    assert prep.data.shape == (rows, hidden)
    assert prep.data.dtype is torch.int8
    assert prep.scale is not None
    assert prep.scale.shape == (rows,)
    assert prep.scale.dtype is torch.float32


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm120_trellis_w8a8_decode_and_prefill_bit_exact() -> None:
    torch.manual_seed(9875)
    # 1. Decode (m1 & batched): dp4a W8A8 GEMV across bs=64/128/192/256, bf16/fp16/fp32,
    #    4B-aligned 1-D storage, prepared_input, activations.
    decode_specs = [
        (
            "6bpw_bs64",
            256,
            128,
            64,
            64,
            6.0,
            torch.bfloat16,
            False,
            "swiglu",
        ),
        (
            "onewin_2bpw_bs256",
            512,
            256,
            256,
            256,
            2.0,
            torch.bfloat16,
            False,
            "swiglu",
        ),
        (
            "le4bpw_bs256",
            768,
            768,
            256,
            256,
            3.5,
            torch.bfloat16,
            False,
            "swiglu",
        ),
        (
            "bs128_fp32",
            256,
            128,
            128,
            128,
            4.5,
            torch.float32,
            False,
            "swiglu",
        ),
        (
            "fp16_prep",
            256,
            128,
            256,
            128,
            4.5,
            torch.float16,
            True,
            "gelu_tanh",
        ),
        (
            "bf16_clamped",
            256,
            128,
            256,
            128,
            4.5,
            torch.bfloat16,
            True,
            "swiglu",
        ),
    ]
    for idx, (label, hidden, inter, up_bs, dn_bs, bpw, dtype, use_prep, act) in enumerate(
        decode_specs
    ):
        bound = 7.0 if label == "bf16_clamped" else None
        w = _make_trellis_moe_weights(
            4,
            hidden,
            inter,
            group_size=64,
            activation_fn=act,
            dtype=dtype,
            device="cuda",
            seed=9876 + idx,
            up_block_size=up_bs,
            down_block_size=dn_bs,
            code_bits=bpw,
            gate_bound=bound,
            up_bound=bound,
        )
        w_int8 = _decode_trellis_moe_weights_to_int8(w)
        for rows in (1, 4):
            x = torch.randn((rows, hidden), device="cuda", dtype=dtype) * 0.25
            ids = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts = (torch.rand((rows, 2), device="cuda", dtype=dtype) + 0.1).to(dtype)
            prep = _prep_moe(x, w) if use_prep else None
            if prep is not None:
                _assert_trellis_int8_prepared(prep, rows, hidden)
            actual, launches = _record_triton_launches(
                lambda x=x, w=w, ids=ids, wts=wts, prep=prep: _call_moe(
                    prep if prep is not None else x, w, ids, wts
                )
            )
            if rows == 1:
                expected_up = (
                    "trellis_moe_dp4a_w8a8_up_swiglu_kernel"
                    if act == "swiglu"
                    else "trellis_moe_dp4a_w8a8_gemv_kernel"
                )
                assert sum(expected_up in name for name in launches) == 1
                assert (
                    sum("trellis_moe_dp4a_w8a8_down_fused_kernel" in name for name in launches) == 1
                )
                assert not any("moe_m1_weighted_reduce_kernel" in name for name in launches)
            else:
                assert sum("trellis_moe_dp4a_w8a8_gemv_kernel" in name for name in launches) >= 2
            if prep is not None:
                assert not any("rotate" in name or "quantize_rows" in name for name in launches)
            assert torch.equal(actual, _call_moe(x, w_int8, ids, wts)), f"{label} rows={rows}"

    # 2. Prefill: Gluon SMEM mma_v2 across all 4 avg_m tiers (16, 32, 64, 128), bs=64/128/256,
    #    gather-free up, bit-exact INT8.
    prefill_specs: list[
        tuple[int, int, int, int, int, int, int, float, torch.dtype, ActivationKind, float | None]
    ] = [
        (32, 2, 4, 256, 128, 64, 64, 6.0, torch.bfloat16, "swiglu", None),
        (96, 2, 4, 256, 128, 128, 128, 4.5, torch.float16, "gelu_tanh", None),
        (200, 2, 4, 384, 192, 128, 64, 4.5, torch.float32, "swiglu", None),
        (400, 2, 4, 256, 128, 256, 128, 4.5, torch.bfloat16, "swiglu", 7.0),
    ]
    for idx, spec in enumerate(prefill_specs):
        rows, top_k, num_slots, hidden, inter, up_bs, dn_bs, bpw, dtype, act, bound = spec
        w = _make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            activation_fn=act,
            dtype=dtype,
            device="cuda",
            seed=9910 + idx,
            up_block_size=up_bs,
            down_block_size=dn_bs,
            code_bits=bpw,
            gate_bound=bound,
            up_bound=bound,
        )
        w_int8 = _decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((rows, hidden), device="cuda", dtype=dtype) * 0.25
        ids = torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)
        wts = (torch.rand((rows, top_k), device="cuda", dtype=dtype) + 0.1).to(dtype)
        actual, launches = _record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts: _call_moe(x, w, ids, wts)
        )
        assert sum("trellis_moe_gluon_w8a8_kernel" in name for name in launches) == 2
        assert not any("decode_slots_int8_kernel" in name for name in launches)
        assert torch.equal(actual, _call_moe(x, w_int8, ids, wts)), f"prefill idx={idx} rows={rows}"
        if idx in (0, 3):
            prep = _prep_moe(x, w)
            _assert_trellis_int8_prepared(prep, rows, hidden)
            actual_prep, prep_launches = _record_triton_launches(
                lambda x=x, w=w, ids=ids, wts=wts, prep=prep: _call_moe(prep, w, ids, wts)
            )
            assert sum("trellis_moe_gluon_w8a8_kernel" in name for name in prep_launches) == 2
            assert not any("rotate" in name or "quantize_rows" in name for name in prep_launches)
            assert torch.equal(actual_prep, actual), f"prefill prep idx={idx} rows={rows}"


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm120_trellis_w8a8_cuda_graph_shifted_offsets_and_fallback() -> None:
    torch.manual_seed(9885)
    # 1. Large out_features (> 2048 rows) + CUDA Graph capture/replay across decode & prefill.
    w_graph = _make_trellis_moe_weights(
        4,
        256,
        1088,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device="cuda",
        seed=9885,
        up_block_size=256,
        down_block_size=64,
    )
    w_graph_i8 = _decode_trellis_moe_weights_to_int8(w_graph)
    for rows, expect_kernel in (
        (1, "trellis_moe_dp4a_w8a8_up_swiglu_kernel"),
        (4, "trellis_moe_dp4a_w8a8_gemv_kernel"),
        (32, "trellis_moe_gluon_w8a8_kernel"),
    ):
        sx = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 0.25
        sids = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
        swts = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(torch.bfloat16)
        sout = torch.empty_like(sx)
        _, g_launches = _record_triton_launches(
            lambda sx=sx, sids=sids, swts=swts, sout=sout: _call_moe(
                sx, w_graph, sids, swts, out=sout
            )
        )
        if rows == 1:
            assert sum(expect_kernel in name for name in g_launches) == 1
            assert (
                sum("trellis_moe_dp4a_w8a8_down_fused_kernel" in name for name in g_launches) == 1
            )
        else:
            assert sum(expect_kernel in name for name in g_launches) >= 2
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _call_moe(sx, w_graph, sids, swts, out=sout)
        sx.copy_(torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 0.25)
        graph.replay()
        assert torch.equal(sout, _call_moe(sx, w_graph_i8, sids, swts))

    # 2. Slice-invariant non-zero per-slot row_offsets[:, 0] on both dp4a decode and Gluon prefill.
    assert w_graph.gate_up_row_offsets is not None
    assert w_graph.down_row_offsets is not None
    up_shift = torch.tensor([[16], [32], [48], [64]], device="cuda", dtype=torch.int32)
    dn_shift = torch.tensor([[12], [24], [36], [48]], device="cuda", dtype=torch.int32)
    w_shifted = _MoEFixture.from_quantized(
        w_graph.gate_up_qdata,
        w_graph.gate_up_scale,
        w_graph.down_qdata,
        w_graph.down_scale,
        logical_dtype=torch.bfloat16,
        group_size=64,
        activation_fn="swiglu",
        gate_up_row_offsets=w_graph.gate_up_row_offsets + up_shift,
        down_row_offsets=w_graph.down_row_offsets + dn_shift,
        gate_up_slot_offsets=w_graph.gate_up_slot_offsets,
        down_slot_offsets=w_graph.down_slot_offsets,
        gate_up_block_scales=w_graph.gate_up_block_scales,
        down_block_scales=w_graph.down_block_scales,
        gate_up_block_size=256,
        down_block_size=64,
    )
    for rows, expect_kernel in (
        (2, "trellis_moe_dp4a_w8a8_gemv_kernel"),
        (32, "trellis_moe_gluon_w8a8_kernel"),
    ):
        x_sh = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 0.25
        ids_sh = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
        wts_sh = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(
            torch.bfloat16
        )
        out_sh, sh_launches = _record_triton_launches(
            lambda x_sh=x_sh, ids_sh=ids_sh, wts_sh=wts_sh: _call_moe(
                x_sh, w_shifted, ids_sh, wts_sh
            )
        )
        assert sum(expect_kernel in name for name in sh_launches) >= 2
        assert torch.equal(out_sh, _call_moe(x_sh, w_graph, ids_sh, wts_sh))

    # 3. Ineligible block_size=32 on SM120 falls back cleanly to scratch W8A8 bit-exact with INT8.
    w_32 = _make_trellis_moe_weights(
        3,
        256,
        128,
        group_size=16,
        dtype=torch.bfloat16,
        device="cuda",
        seed=9890,
        up_block_size=32,
        down_block_size=32,
    )
    w_32_i8 = _decode_trellis_moe_weights_to_int8(w_32)
    for rows in (2, 24):
        x_fb = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 0.25
        ids_fb = torch.randint(0, 3, (rows, 2), device="cuda", dtype=torch.int64)
        wts_fb = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(
            torch.bfloat16
        )
        out_fb, launches_fb = _record_triton_launches(
            lambda x_fb=x_fb, ids_fb=ids_fb, wts_fb=wts_fb: _call_moe(x_fb, w_32, ids_fb, wts_fb)
        )
        assert any("decode_slots_int8_kernel" in name for name in launches_fb)
        assert not any("trellis_moe_dp4a_w8a8_gemv_kernel" in name for name in launches_fb)
        assert not any("trellis_moe_gluon_w8a8_kernel" in name for name in launches_fb)
        assert torch.equal(out_fb, _call_moe(x_fb, w_32_i8, ids_fb, wts_fb))
        prep_fb = _prep_moe(x_fb, w_32)
        _assert_trellis_int8_prepared(prep_fb, rows, 256)
        out_fb_prep, launches_fb_prep = _record_triton_launches(
            lambda x_fb=x_fb, ids_fb=ids_fb, wts_fb=wts_fb, prep_fb=prep_fb: _call_moe(
                prep_fb, w_32, ids_fb, wts_fb
            )
        )
        assert not any("rotate" in name or "quantize_rows" in name for name in launches_fb_prep)
        assert torch.equal(out_fb_prep, out_fb)


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm80_trellis_prepare_input_zero_rows_and_capability_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w_32 = _make_trellis_moe_weights(
        2,
        256,
        128,
        group_size=16,
        dtype=torch.bfloat16,
        device="cuda",
        seed=9895,
        up_block_size=32,
        down_block_size=32,
    )
    x_zero = torch.empty((0, 256), device="cuda", dtype=torch.bfloat16)
    _assert_trellis_int8_prepared(_prep_moe(x_zero, w_32), 0, 256)

    x_cap = torch.randn((2, 256), device="cuda", dtype=torch.bfloat16) * 0.25
    for cap in ((8, 0), (8, 6), (8, 9), (9, 0)):
        with monkeypatch.context() as mp:
            mock_cuda_target(mp, cap)
            _assert_trellis_int8_prepared(_prep_moe(x_cap, w_32), 2, 256)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_TRELLIS_MOE_GPU_AVAILABLE and torch.cuda.device_count() >= 2),
    reason="requires >= 2 supported CUDA/ROCm GPUs",
)
def test_gpu_trellis_executes_cleanly_on_non_current_device() -> None:
    torch.cuda.set_device(0)
    torch.manual_seed(9880)
    dev1 = torch.device("cuda:1")
    dev1_arch = getattr(torch.cuda.get_device_properties(1), "gcnArchName", "").split(":", 1)[0]
    dev1_rdna4 = torch.version.hip is not None and dev1_arch in ("gfx1200", "gfx1201")
    dev1_sm80_plus = sm80_plus_available(dev1)

    w = _make_trellis_moe_weights(
        4,
        256,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        device=dev1,
        seed=9881,
    )
    for rows in (1, 4, 24):
        x = torch.randn((rows, 256), device=dev1, dtype=torch.bfloat16) * 0.25
        ids = torch.randint(0, 4, (rows, 2), device=dev1, dtype=torch.int64)
        wts = torch.rand((rows, 2), device=dev1, dtype=torch.bfloat16) + 0.1
        out = _call_moe(x, w, ids, wts)
        assert out.device == dev1
        assert torch.cuda.current_device() == 0
        if rows >= 24 or dev1_sm80_plus:
            _assert_trellis_prefill_matches_oracle(out, x, w, ids, wts)
            if (dev1_sm80_plus or dev1_rdna4) and _INT8_MOE_GPU_AVAILABLE:
                expected_i8 = _call_moe(x, _decode_trellis_moe_weights_to_int8(w), ids, wts)
                assert torch.equal(out, expected_i8)
        else:
            _assert_trellis_decode_matches_oracle(out, x, w, ids, wts, rdna4_device=dev1_rdna4)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires NVIDIA SM80+ or supported ROCm"
)
def test_gpu_trellis_compile_dynamic_all_regimes() -> None:
    torch.manual_seed(980)
    weights = _make_trellis_moe_weights(
        4,
        256,
        256,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=981,
    )
    slot_map = torch.tensor([2, -1, 0, 3], device="cuda", dtype=torch.int64)

    def run_fn(
        inp: torch.Tensor,
        r_ids: torch.Tensor,
        r_wts: torch.Tensor,
        out_buf: torch.Tensor,
    ) -> torch.Tensor:
        prep = _prep_moe(inp, weights)
        return _call_moe(
            prep,
            weights,
            r_ids,
            r_wts,
            expert_to_slot=slot_map,
            out=out_buf,
            accumulate=True,
        )

    torch._dynamo.reset()
    counter = CompileCounter()
    counted = torch.compile(run_fn, fullgraph=True, dynamic=True, backend=counter)
    with torch.inference_mode():
        # Start above top_k=2 so Dynamo duck-sizing does not specialize rows == top_k.
        for rows in (3, 8, 12, 32):
            x_c = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
            ids_c = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts_c = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            out_c = torch.ones_like(x_c)
            counted(x_c, ids_c, wts_c, out_c)
    assert counter.frame_count == 1

    torch._dynamo.reset()
    compiled = torch.compile(run_fn, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for rows in (3, 8, 12, 32, 1):
            x_d = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
            ids_d = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts_d = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            out_eager = torch.ones_like(x_d)
            out_comp = out_eager.clone()
            run_fn(x_d, ids_d, wts_d, out_eager)
            compiled(x_d, ids_d, wts_d, out_comp)
            torch.testing.assert_close(out_comp, out_eager, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires NVIDIA SM80+ or supported ROCm"
)
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(1, id="m1"),
        pytest.param(4, id="batched"),
        pytest.param(32, id="prefill"),
    ],
)
def test_gpu_trellis_cuda_graph_replay(
    rows: int,
) -> None:
    torch.manual_seed(990 + rows)
    weights = _make_trellis_moe_weights(
        4,
        256,
        256,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=991 + rows,
    )
    x_buf = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    ids_buf = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
    wts_buf = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    slot_map_buf = torch.tensor([1, 2, -1, 0], device="cuda", dtype=torch.int64)
    out_buf = torch.full((rows, 256), 0.25, device="cuda", dtype=torch.bfloat16)

    for _ in range(2):
        _call_moe(
            x_buf,
            weights,
            ids_buf,
            wts_buf,
            expert_to_slot=slot_map_buf,
            out=out_buf,
            accumulate=True,
        )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call_moe(
            x_buf,
            weights,
            ids_buf,
            wts_buf,
            expert_to_slot=slot_map_buf,
            out=out_buf,
            accumulate=True,
        )

    patterns = [
        (
            torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64),
            torch.tensor([3, 0, -1, 1], device="cuda", dtype=torch.int64),
        ),
        (
            torch.zeros((rows, 2), device="cuda", dtype=torch.int64),
            torch.tensor([2, -1, -1, -1], device="cuda", dtype=torch.int64),
        ),
        (
            torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64),
            torch.full((4,), -1, device="cuda", dtype=torch.int64),
        ),
    ]
    for new_ids, new_slots in patterns:
        x_buf.normal_()
        ids_buf.copy_(new_ids)
        slot_map_buf.copy_(new_slots)
        out_buf.fill_(0.5)
        expected_eager = _call_moe(
            x_buf,
            weights,
            ids_buf,
            wts_buf,
            expert_to_slot=slot_map_buf,
            out=out_buf.clone(),
            accumulate=True,
        )
        graph.replay()
        torch.testing.assert_close(out_buf, expected_eager, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires NVIDIA SM80+ or supported ROCm"
)
def test_gpu_trellis_reference_cuda_graph_replay() -> None:
    torch.manual_seed(995)
    weights = _make_trellis_moe_weights(
        4,
        256,
        256,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=996,
    )
    x_buf = torch.randn((2, 256), device="cuda", dtype=torch.bfloat16)
    ids_buf = torch.randint(0, 4, (2, 2), device="cuda", dtype=torch.int64)
    wts_buf = torch.rand((2, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    slot_map_buf = torch.tensor([1, 2, -1, 0], device="cuda", dtype=torch.int64)
    out_buf = torch.full((2, 256), 0.25, device="cuda", dtype=torch.bfloat16)

    def _run_ref(out_target: torch.Tensor) -> torch.Tensor:
        return moe_reference.moe_ffn_reference(
            x_buf,
            ids_buf,
            wts_buf,
            weights.gate_up_qdata,
            weights.gate_up_scale,
            weights.down_qdata,
            weights.down_scale,
            expert_to_slot=slot_map_buf,
            out=out_target,
            accumulate=True,
            group_size=weights.group_size,
            activation_fn=weights.activation_fn,
            up_first=weights.up_first,
            gate_up_block_scales=weights.gate_up_block_scales,
            down_block_scales=weights.down_block_scales,
            gate_up_row_offsets=weights.gate_up_row_offsets,
            down_row_offsets=weights.down_row_offsets,
            gate_up_slot_offsets=weights.gate_up_slot_offsets,
            down_slot_offsets=weights.down_slot_offsets,
            gate_up_block_size=weights.gate_up_block_size,
            down_block_size=weights.down_block_size,
        )

    for _ in range(2):
        _run_ref(out_buf)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_ref(out_buf)

    patterns = [
        (
            torch.randint(0, 4, (2, 2), device="cuda", dtype=torch.int64),
            torch.tensor([3, 0, -1, 1], device="cuda", dtype=torch.int64),
        ),
        (
            torch.zeros((2, 2), device="cuda", dtype=torch.int64),
            torch.tensor([2, -1, -1, -1], device="cuda", dtype=torch.int64),
        ),
        (
            torch.randint(0, 4, (2, 2), device="cuda", dtype=torch.int64),
            torch.full((4,), -1, device="cuda", dtype=torch.int64),
        ),
    ]
    for new_ids, new_slots in patterns:
        x_buf.normal_()
        ids_buf.copy_(new_ids)
        slot_map_buf.copy_(new_slots)
        out_buf.fill_(0.5)
        expected_eager = _run_ref(out_buf.clone())
        graph.replay()
        torch.testing.assert_close(out_buf, expected_eager, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("target", "weight_format", "group_size"),
    [
        (target, weight_format, group_size)
        for target in _NVIDIA_TARGETS
        for weight_format, group_size in (
            ("convrot_trellis", 64),
            ("convrot_int8", 64),
        )
    ],
)
@pytest.mark.parametrize(("rows", "split_k"), [(1, 2), (256, 1)])
def test_offline_nvidia_gelu_tanh_compile_zero_spills(
    target: GPUTarget,
    weight_format: MoEFormat,
    group_size: int,
    rows: int,
    split_k: int,
) -> None:
    _compile_nvidia_and_assert_clean(
        target,
        check_int8_mma=True,
        weight_format=weight_format,
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=4,
        hidden_size=512,
        intermediate_size=512,
        group_size=group_size,
        activation_fn="gelu_tanh",
        split_k=split_k,
    )


@pytest.mark.parametrize("target", _NVIDIA_TARGETS)
@pytest.mark.parametrize(("rows", "split_k"), [(1, 2), (4, 1), (256, 1)])
def test_offline_nvidia_int8_unaligned_nk_compile_zero_spills(
    target: GPUTarget,
    rows: int,
    split_k: int,
) -> None:
    _compile_nvidia_and_assert_clean(
        target,
        check_int8_mma=True,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=4,
        num_slots=64,
        hidden_size=144,
        intermediate_size=112,
        group_size=16,
        split_k=split_k,
    )


@pytest.mark.parametrize(
    ("target", "weight_format", "group_size"),
    [
        (target, weight_format, group_size)
        for target in _NVIDIA_TARGETS
        for weight_format, group_size in (
            ("convrot_trellis", 64),
            ("convrot_int8", 64),
        )
    ],
)
def test_offline_nvidia_batched_block_p_1024_compile_zero_spills(
    target: GPUTarget,
    weight_format: MoEFormat,
    group_size: int,
) -> None:
    compiled = _compile_nvidia_and_assert_clean(
        target,
        check_int8_mma=True,
        weight_format=weight_format,
        logical_dtype=torch.bfloat16,
        rows=16,
        top_k=64,
        num_slots=64,
        hidden_size=256,
        intermediate_size=256,
        group_size=group_size,
    )
    assert "bucket" in compiled or "bucket_count" in compiled


@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [("convrot_trellis", 64), ("convrot_int8", 64)],
)
@pytest.mark.parametrize(("rows", "split_k"), [(1, 2), (4, 1), (256, 1)])
def test_offline_optional_null_pointers_compile_zero_spills(
    weight_format: MoEFormat,
    group_size: int,
    rows: int,
    split_k: int,
) -> None:
    for target in _NVIDIA_TARGETS:
        _compile_nvidia_and_assert_clean(
            target,
            check_int8_mma=True,
            weight_format=weight_format,
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            hidden_size=512,
            intermediate_size=512,
            group_size=group_size,
            has_slot_map=False,
            split_k=split_k,
        )
    if sys.platform == "linux":
        amd_target = GPUTarget("hip", "gfx1201", 32)
        compiled = moe_triton.compile_moe_kernels(
            amd_target,
            weight_format=weight_format,
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            hidden_size=512,
            intermediate_size=512,
            group_size=group_size,
            has_slot_map=False,
            split_k=split_k,
        )
        for name, kernel in compiled.items():
            check_spills = not name.startswith(("int8_matmul", "int8_grouped"))
            _assert_clean_amd_compile(kernel, "gfx1201", check_vgpr_spills=check_spills)


def _select_m1_grid_y_splitk_shape(num_sms: int) -> tuple[int, int, int, int, int]:
    """Return minimal ``(slots, hidden, inter, group_size, est_split_k_up)`` triggering Split-K."""
    if _is_rdna4_gpu() or sm80_plus_available():
        slots, hidden, inter, group_size = 2, 4096, 64, 64
        est_split_k_up = min((4 * num_sms) // (slots * ((2 * inter) // 4)), 8)
        return slots, hidden, inter, group_size, est_split_k_up
    if num_sms >= 128:
        slots, hidden, inter, group_size = 4, 2048, 512, 256
    elif num_sms >= 64:
        slots, hidden, inter, group_size = 4, 4096, 256, 256
    else:
        slots, hidden, inter, group_size = 4, 8192, 128, 128
    est_split_k_up = min(num_sms // (slots * ((2 * inter) // 64)), 16)
    return slots, hidden, inter, group_size, est_split_k_up


def _assert_m1_grid_y_splitk(ids: torch.Tensor, wts: torch.Tensor, top_k: int) -> None:
    """Exercise flattened ``moe_splitk_reduce_kernel`` and guard ``up_partial`` peak VRAM."""
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    if num_sms < 32:
        return
    sk_slots, sk_h, sk_i, sk_g, est_split_k_up = _select_m1_grid_y_splitk_shape(num_sms)
    w_splitk = _make_moe_weights(
        sk_slots,
        sk_h,
        sk_i,
        weight_format="convrot_int8",
        group_size=sk_g,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1006,
    )
    x_splitk = torch.randn((1, sk_h), device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    actual_sk, launches_sk = _record_triton_launches(
        lambda: _call_moe(x_splitk, w_splitk, ids, wts, active_slots_hint=sk_slots)
    )
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - baseline
    assert "int8_moe_gemv_kernel" in launches_sk
    assert "moe_splitk_reduce_kernel" in launches_sk
    assert "int8_moe_activate_quant_kernel" in launches_sk
    # Guard against overlapping up_partial and down_partial allocations in _run_w8a8_chunk.
    up_partial_bytes = max(2, est_split_k_up) * top_k * (2 * sk_i) * 4
    down_partial_bytes = top_k * sk_h * 4
    assert peak_delta < up_partial_bytes + down_partial_bytes
    _assert_matches_reference(
        actual_sk,
        _independent_moe_oracle(x_splitk, w_splitk, ids, wts),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _TRELLIS_MOE_GPU_AVAILABLE,
    reason="requires NVIDIA SM80+ or supported ROCm",
)
def test_gpu_m1_top_k_exceeds_cuda_grid_y_limit() -> None:
    torch.manual_seed(1001)
    expected_trellis_gemv = (
        "trellis_moe_dp4a_w8a8_up_swiglu_kernel"
        if sm80_plus_available()
        else (
            "trellis_moe_int8_dot4_gemv_kernel"
            if _is_rdna4_gpu()
            else "int8_moe_grouped_gemm_kernel"
        )
    )
    expected_trellis_wide = (
        "trellis_moe_int8_dot4_up_swiglu_kernel"
        if _is_rdna4_gpu() and not sm80_plus_available()
        else expected_trellis_gemv
    )
    formats: list[tuple[MoEFormat, int, int, int, str]] = [
        ("convrot_trellis", 64, 256, 256, expected_trellis_gemv),
        # Wide H on ConvRot Trellis M1 (down_proj grid_x * blockDim.x exceeds HIP grid_size_x).
        ("convrot_trellis", 64, 2048, 256, expected_trellis_wide),
    ]
    if _INT8_MOE_GPU_AVAILABLE:
        formats.append(("convrot_int8", 64, 64, 64, "int8_moe_gemv_kernel"))

    top_k = 70_000
    hit_cols = torch.tensor([0, 35_000, 69_999], device="cuda", dtype=torch.int64)
    ids = torch.full((1, top_k), -1, device="cuda", dtype=torch.int64)
    ids[0, hit_cols] = torch.tensor([0, 1, 0], device="cuda", dtype=torch.int64)
    wts = torch.zeros((1, top_k), device="cuda", dtype=torch.bfloat16)
    wts[0, hit_cols] = torch.tensor([0.3, 0.5, 0.2], device="cuda", dtype=torch.bfloat16)

    for weight_format, group_size, hidden_size, inter_size, expected_kernel in formats:
        weights = _make_moe_weights(
            2,
            hidden_size,
            inter_size,
            weight_format=weight_format,
            group_size=group_size,
            dtype=torch.bfloat16,
            device="cuda",
            seed=1002 + hidden_size + inter_size + group_size,
        )
        x = torch.randn((1, hidden_size), device="cuda", dtype=torch.bfloat16)
        actual, launches = _record_triton_launches(
            lambda x=x, weights=weights: _call_moe(x, weights, ids, wts, active_slots_hint=2)
        )
        assert expected_kernel in launches
        if _is_rdna4_gpu() and weight_format == "convrot_trellis":
            assert "trellis_moe_int8_dot4_down_fused_coop_kernel" in launches
        elif sm80_plus_available() and weight_format == "convrot_trellis":
            assert "trellis_moe_dp4a_w8a8_down_fused_kernel" in launches
        elif (_is_rdna4_gpu() or sm80_plus_available()) and weight_format == "convrot_int8":
            assert "int8_moe_down_fused_kernel" in launches
        else:
            assert "moe_m1_weighted_reduce_kernel" in launches
        assert "int8_moe_activate_quant_kernel" in launches
        if weight_format == "convrot_trellis":
            _assert_trellis_decode_matches_oracle(actual, x, weights, ids, wts)
        else:
            _assert_matches_reference(
                actual,
                _independent_moe_oracle(x, weights, ids, wts),
                weight_format=weight_format,
                dtype=torch.bfloat16,
            )
        del weights, x, actual

    if _INT8_MOE_GPU_AVAILABLE:
        # rows=2, top_k=70_000 with H=2048, I=512 overflows 512 MiB workspace on a single row,
        # triggering select_moe_execution_regime prefill-to-M1 fallback.
        w_int8 = _make_moe_weights(
            2,
            2048,
            512,
            weight_format="convrot_int8",
            group_size=64,
            dtype=torch.bfloat16,
            device="cuda",
            seed=1005,
        )
        x_two = torch.randn((2, 2048), device="cuda", dtype=torch.bfloat16)
        ids_two = ids.repeat(2, 1)
        wts_two = wts.repeat(2, 1)
        actual_two, launches_two = _record_triton_launches(
            lambda: _call_moe(x_two, w_int8, ids_two, wts_two, active_slots_hint=2)
        )
        assert "int8_moe_gemv_kernel" in launches_two
        assert "int8_moe_down_fused_kernel" in launches_two
        _assert_matches_reference(
            actual_two,
            _independent_moe_oracle(x_two, w_int8, ids_two, wts_two),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )
        del w_int8, x_two, ids_two, wts_two, actual_two
        _assert_m1_grid_y_splitk(ids, wts, top_k)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_sm70_trellis_gelu_tanh_rejects_without_mutating_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(1009)
    weights = _make_trellis_moe_weights(
        3,
        256,
        256,
        group_size=64,
        activation_fn="gelu_tanh",
        dtype=torch.float16,
        device="cuda",
        seed=1010,
    )
    x = torch.randn((2, 256), device="cuda", dtype=torch.float16)
    ids = torch.tensor([[0, 2], [1, 0]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4], [0.25, 0.75]], device="cuda", dtype=torch.float16)
    slot_map = torch.tensor([2, -1, 0], device="cuda", dtype=torch.int64)
    out = torch.full_like(x, -5.0)
    out_ver = out._version

    # Initialize Triton driver before stubbing torch.version.hip so isolated ROCm runs keep HIP.
    assert triton.runtime.driver.active is not None
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (7, 0))

    def _call() -> None:
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            _call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out)

    _, launches = _record_triton_launches(_call)
    assert launches == []
    assert torch.all(out == -5.0)
    assert out._version == out_ver


@pytest.mark.gpu
@pytest.mark.skipif(not _INT8_MOE_GPU_AVAILABLE, reason="requires supported ConvRot INT8 GPU")
def test_compile_dynamic_active_slots_hint_single_frame() -> None:
    torch.manual_seed(1015)
    weights = _make_moe_weights(
        4,
        64,
        64,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.float32,
        device="cuda",
        seed=1016,
    )

    def _fn(inp: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
        return _call_moe(inp, weights, ids, wts, active_slots_hint=inp.shape[0])

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(_fn, backend=counter, fullgraph=True, dynamic=True)
    for rows in (3, 5, 7):
        x = torch.randn((rows, 64), device="cuda", dtype=torch.float32)
        ids = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
        wts = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.float32)
        actual = compiled(x, ids, wts)
        expected = _reference_for_weights(x, weights, ids, wts)
        _assert_matches_reference(
            actual, expected, weight_format="convrot_int8", dtype=torch.float32
        )
    assert counter.frame_count == 1
    torch._dynamo.reset()


def test_swiglu_clamped_validation_bounds_out_version_and_linear_isolation() -> None:
    torch.manual_seed(1100)
    w_base = _make_moe_weights(
        2, 64, 64, weight_format="convrot_int8", group_size=64, dtype=torch.float32, seed=1101
    )
    x = torch.randn((2, 64), dtype=torch.float32)
    ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    wts = torch.full((2, 2), 0.5, dtype=torch.float32)

    # gelu_tanh rejects non-None bounds; unsupported activation_fn="swiglu_clamped" is rejected.
    up_gelu_hp, down_gelu_hp = _make_dense_weights(
        2, 64, 64, activation_fn="gelu_tanh", dtype=torch.float32, seed=1102
    )
    gu_gelu = ConvRotInt8Tensor.from_hp(up_gelu_hp, group_size=64)
    dn_gelu = ConvRotInt8Tensor.from_hp(down_gelu_hp, group_size=64)
    for bad_pair in ((1.0, None), (None, 1.0), (1.0, 1.0)):
        with pytest.raises(ValueError, match="does not accept"):
            moe_ffn(
                x,
                gu_gelu,
                dn_gelu,
                ids,
                wts,
                activation="gelu_tanh",
                gate_bound=bad_pair[0],
                up_bound=bad_pair[1],
            )
        with pytest.raises(ValueError, match="does not accept"):
            torch.ops.piper_kernels.moe_ffn(
                x,
                ids,
                wts,
                w_base.gate_up_qdata,
                w_base.gate_up_scale,
                w_base.down_qdata,
                w_base.down_scale,
                group_size=64,
                activation="gelu_tanh",
                gate_bound=bad_pair[0],
                up_bound=bad_pair[1],
            )
        with pytest.raises(ValueError, match="does not accept"):
            moe_triton.compile_moe_kernels(
                GPUTarget("cuda", 120, 32),
                activation_fn="gelu_tanh",
                gate_bound=bad_pair[0],
                up_bound=bad_pair[1],
            )

    # swiglu accepts independent positive finite bounds and rejects invalid values / removed names.
    with pytest.raises(ValueError, match="activation"):
        moe_ffn(
            x,
            w_base.gate_up,
            w_base.down,
            ids,
            wts,
            activation="swiglu_clamped",  # type: ignore[arg-type]
            gate_bound=2.0,
            up_bound=2.0,
        )
    for ok_pair in ((None, None), (2.0, None), (None, 2.0), (2.0, 3.0)):
        meta_y = moe_ffn(
            torch.empty((2, 64), dtype=torch.float32, device="meta"),
            ConvRotInt8Tensor.from_storage(
                {k: v.to("meta") for k, v in w_base.gate_up.as_storage()[0].items()},
                w_base.gate_up.as_storage()[1],
            ),
            ConvRotInt8Tensor.from_storage(
                {k: v.to("meta") for k, v in w_base.down.as_storage()[0].items()},
                w_base.down.as_storage()[1],
            ),
            torch.empty((2, 2), dtype=torch.int64, device="meta"),
            torch.empty((2, 2), dtype=torch.float32, device="meta"),
            activation="swiglu",
            gate_bound=ok_pair[0],
            up_bound=ok_pair[1],
        )
        assert meta_y.shape == (2, 64)

    for bad_val in (0.0, -1.0, math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError, match="finite and positive"):
            moe_ffn(
                x,
                w_base.gate_up,
                w_base.down,
                ids,
                wts,
                activation="swiglu",
                gate_bound=bad_val,
                up_bound=2.0,
            )
        with pytest.raises(ValueError, match="finite and positive"):
            moe_reference.moe_ffn_reference(
                x,
                ids,
                wts,
                w_base.gate_up_qdata,
                w_base.gate_up_scale,
                w_base.down_qdata,
                w_base.down_scale,
                group_size=64,
                activation_fn="swiglu",
                gate_bound=2.0,
                up_bound=bad_val,
            )

    for bad_type in (True, False, 1j, "1.0", torch.tensor(1.0)):
        with pytest.raises(TypeError):
            moe_ffn(
                x,
                w_base.gate_up,
                w_base.down,
                ids,
                wts,
                activation="swiglu",
                gate_bound=bad_type,  # type: ignore[arg-type]
                up_bound=2.0,
            )

    # Rejected inplace custom_op preserves caller out bytes and out._version.
    out = torch.full((2, 64), 3.25, dtype=torch.float32)
    expected_out = out.clone()
    prev_version = out._version
    with torch.no_grad(), pytest.raises(ValueError, match="finite and positive"):
        torch.ops.piper_kernels.moe_ffn_(
            x,
            ids,
            wts,
            w_base.gate_up_qdata,
            w_base.gate_up_scale,
            w_base.down_qdata,
            w_base.down_scale,
            out,
            group_size=64,
            activation="swiglu",
            gate_bound=-2.0,
            up_bound=2.0,
        )
    assert out._version == prev_version
    assert torch.equal(out, expected_out)
    with torch.inference_mode():
        inf_out = torch.full((2, 64), 3.25, dtype=torch.float32)
        expected_inf = inf_out.clone()
        with pytest.raises(ValueError, match="finite and positive"):
            torch.ops.piper_kernels.moe_ffn_(
                x,
                ids,
                wts,
                w_base.gate_up_qdata,
                w_base.gate_up_scale,
                w_base.down_qdata,
                w_base.down_scale,
                inf_out,
                group_size=64,
                activation="swiglu",
                gate_bound=-2.0,
                up_bound=2.0,
            )
        assert torch.equal(inf_out, expected_inf)

    # Linear ConvRot INT8 rejects removed "swiglu_clamped" and unknown activation names.
    lin_w = ConvRotInt8Tensor.from_hp(torch.randn(32, 64, dtype=torch.float32), group_size=64)
    lin_x = torch.randn(2, 128, dtype=torch.float32)
    with pytest.raises(ValueError, match="unsupported input activation"):
        prepare_input(lin_x, lin_w, activation="swiglu_clamped")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported input activation"):
        torch.ops.piper_kernels.convrot_int8_prepare_input(lin_x, 64, "swiglu_clamped")
    with pytest.raises(ValueError, match="unsupported input activation"):
        prepare_input(lin_x, lin_w, activation="swiglu_unknown")  # type: ignore[arg-type]


def test_swiglu_clamped_faketensor_all_formats() -> None:
    torch.manual_seed(1105)
    ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    x_bf16 = torch.randn(2, 64, dtype=torch.bfloat16)
    wts_bf16 = torch.full((2, 2), 0.5, dtype=torch.bfloat16)
    for weight_format, group_size in (
        ("convrot_int8", 64),
        ("convrot_trellis", 64),
    ):
        real_w = _make_moe_weights(
            2,
            64,
            64,
            weight_format=weight_format,
            group_size=group_size,
            activation_fn="swiglu",
            gate_bound=5.0,
            up_bound=6.0,
            dtype=torch.bfloat16,
            seed=1104 + group_size,
        )
        with FakeTensorMode() as fake_mode:
            fake_x = fake_mode.from_tensor(x_bf16).to("cuda")
            fake_ids = fake_mode.from_tensor(ids).to("cuda")
            fake_wts = fake_mode.from_tensor(wts_bf16).to("cuda")
            fake_w = _MoEFixture.from_quantized(
                fake_mode.from_tensor(real_w.gate_up_qdata).to("cuda"),
                fake_mode.from_tensor(real_w.gate_up_scale).to("cuda"),
                fake_mode.from_tensor(real_w.down_qdata).to("cuda"),
                fake_mode.from_tensor(real_w.down_scale).to("cuda"),
                logical_dtype=torch.bfloat16,
                group_size=real_w.group_size,
                activation_fn="swiglu",
                up_first=False,
                gate_up_block_scales=(
                    None
                    if real_w.gate_up_block_scales is None
                    else fake_mode.from_tensor(real_w.gate_up_block_scales).to("cuda")
                ),
                down_block_scales=(
                    None
                    if real_w.down_block_scales is None
                    else fake_mode.from_tensor(real_w.down_block_scales).to("cuda")
                ),
                gate_up_row_offsets=(
                    None
                    if real_w.gate_up_row_offsets is None
                    else fake_mode.from_tensor(real_w.gate_up_row_offsets).to("cuda")
                ),
                down_row_offsets=(
                    None
                    if real_w.down_row_offsets is None
                    else fake_mode.from_tensor(real_w.down_row_offsets).to("cuda")
                ),
                gate_up_slot_offsets=(
                    None
                    if real_w.gate_up_slot_offsets is None
                    else fake_mode.from_tensor(real_w.gate_up_slot_offsets).to("cuda")
                ),
                down_slot_offsets=(
                    None
                    if real_w.down_slot_offsets is None
                    else fake_mode.from_tensor(real_w.down_slot_offsets).to("cuda")
                ),
                gate_up_block_size=real_w.gate_up_block_size,
                down_block_size=real_w.down_block_size,
                gate_bound=5.0,
                up_bound=6.0,
            )
            with forbid_triton_driver():
                fake_out = _call_moe(fake_x, fake_w, fake_ids, fake_wts)
            assert fake_out.shape == (2, 64)
            assert fake_out.dtype is torch.bfloat16


def test_swiglu_clamped_semantics_asymmetry_and_up_first_reference() -> None:
    # Construct exact gate/up values testing:
    # - gate < -gate_bound stays UNCLAMPED (strictly differs from silu(-gate_bound) * up)
    # - gate > gate_bound is capped at gate_bound
    # - up < -up_bound and up > up_bound are symmetrically clamped to [-up_bound, up_bound]
    torch.manual_seed(1110)
    hidden_size, inter_size = 64, 64
    gate_bound, up_bound = 2.0, 3.5

    # Drive mid = x @ W_gate_up^T directly with orthogonal-unit slice on first 4 coords.
    gate_up_hp = torch.zeros((1, 2 * inter_size, hidden_size), dtype=torch.float32)
    down_hp = torch.eye(hidden_size, inter_size, dtype=torch.float32).unsqueeze(0)

    # Row 0: gate = -10.0 (< -gate_bound -> unclamped!), up = 8.0 (> up_bound -> clamped to 3.5)
    # Row 1: gate = +10.0 (> gate_bound -> capped to 2.0), up = -8.0 (< -up_bound -> -3.5)
    # Row 2: gate = -1.5 (inside), up = 2.0 (inside)
    # Row 3: gate = +1.5 (inside), up = -2.0 (inside)
    gate_vals = torch.tensor([-10.0, 10.0, -1.5, 1.5], dtype=torch.float32)
    up_vals = torch.tensor([8.0, -8.0, 2.0, -2.0], dtype=torch.float32)
    for idx in range(4):
        gate_up_hp[0, idx, idx] = gate_vals[idx]
        gate_up_hp[0, inter_size + idx, idx] = up_vals[idx]

    w_gf_true = _MoEFixture.from_hp(
        gate_up_hp,
        down_hp,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        up_first=False,
        gate_bound=gate_bound,
        up_bound=up_bound,
    )
    # Swap gate and up halves and set up_first=True -> storage and output must match identically.
    gate_up_swapped = torch.cat(
        [gate_up_hp[:, inter_size:], gate_up_hp[:, :inter_size]], dim=1
    ).contiguous()
    w_gf_false = _MoEFixture.from_hp(
        gate_up_swapped,
        down_hp,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        up_first=True,
        gate_bound=gate_bound,
        up_bound=up_bound,
    )

    x = torch.zeros((1, hidden_size), dtype=torch.float32)
    x[0, :4] = 1.0
    ids = torch.tensor([[0]], dtype=torch.int64)
    wts = torch.tensor([[1.0]], dtype=torch.float32)

    out_true = _reference_for_weights(x, w_gf_true, ids, wts)
    out_false = _reference_for_weights(x, w_gf_false, ids, wts)
    oracle_true = _independent_moe_oracle(x, w_gf_true, ids, wts)
    torch.testing.assert_close(out_true, oracle_true, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_true, out_false, rtol=1e-5, atol=1e-5)

    # Explicitly confirm gate < -gate_bound was NOT clamped to -gate_bound on coordinate 0:
    expected_unclamped_neg_gate = float(F.silu(torch.tensor(-10.0)) * up_bound)
    wrong_clamped_neg_gate = float(F.silu(torch.tensor(-gate_bound)) * up_bound)
    assert abs(float(out_true[0, 0].item()) - expected_unclamped_neg_gate) < 0.05
    assert abs(float(out_true[0, 0].item()) - wrong_clamped_neg_gate) > 0.25


@pytest.mark.gpu
@pytest.mark.skipif(not _INT8_MOE_GPU_AVAILABLE, reason="requires supported ConvRot INT8 GPU")
def test_swiglu_clamped_symfloat_dynamic_compile() -> None:
    torch.manual_seed(1120)
    weights = _make_moe_weights(
        3,
        64,
        64,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        gate_bound=3.0,
        up_bound=4.0,
        dtype=torch.float32,
        device="cuda",
        seed=1121,
    )
    x = torch.randn((3, 64), device="cuda", dtype=torch.float32) * 3.0
    ids = torch.tensor([[0, 1], [1, 2], [2, 0]], device="cuda", dtype=torch.int64)
    wts = torch.full((3, 2), 0.5, device="cuda", dtype=torch.float32)

    def _op_fn(inp: torch.Tensor, bound: float) -> torch.Tensor:
        return torch.ops.piper_kernels.moe_ffn(
            inp,
            ids,
            wts,
            weights.gate_up_qdata,
            weights.gate_up_scale,
            weights.down_qdata,
            weights.down_scale,
            group_size=64,
            activation="swiglu",
            up_first=False,
            gate_bound=bound,
            up_bound=bound,
        )

    torch._dynamo.reset()
    compiled_op = torch.compile(_op_fn, backend="eager", fullgraph=True, dynamic=True)
    for bound in (2.0, 5.5, 9.25):
        actual = compiled_op(x, bound)
        expected = moe_reference.moe_ffn_reference(
            x.cpu(),
            ids.cpu(),
            wts.cpu(),
            weights.gate_up_qdata.cpu(),
            weights.gate_up_scale.cpu(),
            weights.down_qdata.cpu(),
            weights.down_scale.cpu(),
            group_size=64,
            activation_fn="swiglu",
            up_first=False,
            gate_bound=bound,
            up_bound=bound,
        )
        _assert_matches_reference(
            actual, expected, weight_format="convrot_int8", dtype=torch.float32
        )

    compiled_err_types = (ValueError, RuntimeError, torch._dynamo.exc.TorchDynamoException)
    for bad_bound in (0.0, -1.0, math.inf, -math.inf, math.nan):
        with pytest.raises(compiled_err_types):
            compiled_op(x, bad_bound)
        torch._dynamo.reset()
        cold = torch.compile(_op_fn, backend="eager", fullgraph=True, dynamic=True)
        with pytest.raises(compiled_err_types):
            cold(x, bad_bound)

    def _public_fn(inp: torch.Tensor, inp_ids: torch.Tensor, inp_wts: torch.Tensor) -> torch.Tensor:
        return _call_moe(inp, weights, inp_ids, inp_wts)

    torch._dynamo.reset()
    pub_counter = CompileCounter()
    compiled_pub = torch.compile(_public_fn, backend=pub_counter, fullgraph=True, dynamic=True)
    for rows in (5, 7, 11):
        xr = torch.randn((rows, 64), device="cuda", dtype=torch.float32) * 2.5
        ir = torch.randint(0, 3, (rows, 2), device="cuda", dtype=torch.int64)
        wr = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.float32)
        _assert_matches_reference(
            compiled_pub(xr, ir, wr),
            _reference_for_weights(xr, weights, ir, wr),
            weight_format="convrot_int8",
            dtype=torch.float32,
        )
    assert pub_counter.frame_count == 1
    torch._dynamo.reset()


def test_swiglu_clamped_compile_hashes() -> None:
    # Kernel hash invariance across (gate_bound, up_bound) values vs swiglu specialization.
    sm120 = GPUTarget("cuda", 120, 32)
    for target, fmt, gs, rows, key in (
        (sm120, "unquantized", 0, 1, "activate"),
        (sm120, "convrot_trellis", 64, 1, "trellis_w8a8_gemv_up_swiglu"),
        (sm120, "convrot_trellis", 64, 2, "int8_activate_quant"),
        (sm120, "convrot_int8", 64, 64, "int8_activate_quant"),
        (sm120, "convrot_int8", 64, 1, "int8_activate_quant"),
    ):
        c_plain = moe_triton.compile_moe_kernels(
            target,
            weight_format=fmt,
            group_size=gs,
            rows=rows,
            top_k=2,
            activation_fn="swiglu",
        )
        c_b1 = moe_triton.compile_moe_kernels(
            target,
            weight_format=fmt,
            group_size=gs,
            rows=rows,
            top_k=2,
            activation_fn="swiglu",
            gate_bound=6.0,
            up_bound=6.0,
        )
        c_b2 = moe_triton.compile_moe_kernels(
            target,
            weight_format=fmt,
            group_size=gs,
            rows=rows,
            top_k=2,
            activation_fn="swiglu",
            gate_bound=11.0,
            up_bound=13.0,
        )
        assert c_b1[key].hash == c_b2[key].hash
        assert c_b1[key].hash != c_plain[key].hash


@pytest.mark.parametrize(
    ("target", "up_first"),
    [
        (GPUTarget("cuda", 80, 32), False),
        (GPUTarget("cuda", 89, 32), True),
        (GPUTarget("cuda", 120, 32), False),
        (GPUTarget("cuda", 120, 32), True),
    ],
    ids=["sm80-gate-first", "sm89-up-first", "sm120-gate-first", "sm120-up-first"],
)
def test_offline_nvidia_swiglu_clamped_and_wide_int8_zero_spills(
    target: GPUTarget,
    up_first: bool,
) -> None:
    format_cases: list[tuple[MoEFormat, int, int]] = [
        ("convrot_int8", 64, 1),
        ("convrot_int8", 64, 8),
        ("convrot_int8", 64, 64),
        ("convrot_trellis", 64, 1),
        ("convrot_trellis", 64, 64),
    ]
    for weight_format, group_size, rows in format_cases:
        _compile_nvidia_and_assert_clean(
            target,
            weight_format=weight_format,
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            hidden_size=256,
            intermediate_size=256,
            group_size=group_size,
            activation_fn="swiglu",
            up_first=up_first,
            gate_bound=7.0,
            up_bound=7.0,
        )

    # Wide intermediate_size up to 131_056 must compile activate_quant (+ split pass) cleanly.
    wide_cases = (
        (130_816, 256, "swiglu", {"gate_bound": None, "up_bound": None}, 1),
        (130_816, 256, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 64),
        (131_056, 16, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 1),
        (131_056, 16, "gelu_tanh", {"gate_bound": None, "up_bound": None}, 1),
        (131_056, 16, "gelu_tanh", {"gate_bound": None, "up_bound": None}, 64),
    )
    for inter_size, gs, act, bounds, rows in wide_cases:
        compiled = _compile_nvidia_and_assert_clean(
            target,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=2,
            hidden_size=256,
            intermediate_size=inter_size,
            group_size=gs,
            activation_fn=act,
            up_first=up_first,
            **bounds,
        )
        assert "int8_activate_quant" in compiled
        assert ("int8_activate_quant_split" in compiled) == (rows == 1)


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP compiler is Linux-only")
@pytest.mark.parametrize(("arch", "warp_size"), _AMD_TARGETS)
@pytest.mark.parametrize("up_first", [False, True])
def test_offline_amd_swiglu_clamped_and_wide_int8_compile(
    arch: str,
    warp_size: int,
    up_first: bool,
) -> None:
    target = GPUTarget("hip", arch, warp_size)
    for weight_format, rows in (
        ("convrot_int8", 1),
        ("convrot_int8", 8),
        ("convrot_int8", 64),
        ("convrot_trellis", 1),
        ("convrot_trellis", 64),
    ):
        compiled = moe_triton.compile_moe_kernels(
            target,
            weight_format=weight_format,
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            hidden_size=256,
            intermediate_size=256,
            group_size=64,
            activation_fn="swiglu",
            up_first=up_first,
            gate_bound=7.0,
            up_bound=7.0,
        )
        for name, kernel in compiled.items():
            check_spills = not name.startswith("int8_grouped")
            _assert_clean_amd_compile(kernel, arch, check_vgpr_spills=check_spills)

    wide_cases = (
        (130_816, 256, "swiglu", {"gate_bound": None, "up_bound": None}, 1),
        (130_816, 256, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 64),
        (131_056, 16, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 1),
        (131_056, 16, "gelu_tanh", {"gate_bound": None, "up_bound": None}, 1),
        (131_056, 16, "gelu_tanh", {"gate_bound": None, "up_bound": None}, 64),
    )
    for inter_size, gs, act, bounds, rows in wide_cases:
        compiled = moe_triton.compile_moe_kernels(
            target,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=2,
            hidden_size=256,
            intermediate_size=inter_size,
            group_size=gs,
            activation_fn=act,
            up_first=up_first,
            **bounds,
        )
        assert "int8_activate_quant" in compiled
        assert ("int8_activate_quant_split" in compiled) == (rows == 1)
        _assert_clean_amd_compile(compiled["int8_activate_quant"], arch, check_vgpr_spills=True)
        if rows == 1:
            _assert_clean_amd_compile(
                compiled["int8_activate_quant_split"], arch, check_vgpr_spills=True
            )
    compiled_wide_trellis = moe_triton.compile_moe_kernels(
        target,
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=1,
        top_k=2,
        hidden_size=256,
        intermediate_size=14_336,
        group_size=64,
        activation_fn="swiglu",
        up_first=up_first,
    )
    assert "int8_activate_quant" in compiled_wide_trellis
    assert "int8_activate_quant_split" in compiled_wide_trellis
    for key in ("int8_activate_quant", "int8_activate_quant_split"):
        _assert_clean_amd_compile(compiled_wide_trellis[key], arch, check_vgpr_spills=True)


@pytest.mark.gpu
@pytest.mark.skipif(not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires GPU Triton MoE backend")
@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [
        ("convrot_int8", 64),
        ("convrot_trellis", 64),
    ],
)
@pytest.mark.parametrize("rows", [1, 4, 64])
@pytest.mark.parametrize("up_first", [False, True])
def test_gpu_swiglu_clamped_parity_all_formats_and_regimes(
    weight_format: MoEFormat,
    group_size: int,
    rows: int,
    up_first: bool,
) -> None:
    if weight_format == "convrot_int8" and not _INT8_MOE_GPU_AVAILABLE:
        pytest.skip("requires INT8 GPU MoE backend")

    torch.manual_seed(1200 + rows + group_size + int(up_first))
    num_slots, hidden_size, inter_size, top_k = 3, 256, 256, 2
    gate_bound, up_bound = 0.75, 1.25
    weights = _make_moe_weights(
        num_slots,
        hidden_size,
        inter_size,
        weight_format=weight_format,
        group_size=group_size,
        activation_fn="swiglu",
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1210 + rows + int(up_first),
    )
    # Input scale 2.5 pushes mid strongly past both +L and -L on gate and up.
    x = torch.randn((rows, hidden_size), device="cuda", dtype=torch.bfloat16) * 2.5
    ids = torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)
    wts = torch.softmax(torch.randn((rows, top_k), device="cuda"), dim=-1).to(torch.bfloat16)

    actual = _call_moe(x, weights, ids, wts)
    if weight_format == "convrot_trellis" and (
        rows >= 17 or _is_rdna4_gpu() or sm80_plus_available()
    ):
        # ConvRot Trellis executes via W8A8 (all batch sizes on SM80+/RDNA4; prefill elsewhere).
        int8_equiv = _decode_trellis_moe_weights_to_int8(weights)
        expected = _reference_for_weights(x, int8_equiv, ids, wts)
        _assert_matches_reference(
            actual, expected, weight_format="convrot_int8", dtype=torch.bfloat16
        )
    else:
        expected = _reference_for_weights(x, weights, ids, wts)
        _assert_matches_reference(
            actual, expected, weight_format=weight_format, dtype=torch.bfloat16
        )

    # Confirm clamp materially altered output relative to unclamped swiglu.
    unclamped = _MoEFixture.from_quantized(
        weights.gate_up_qdata,
        weights.gate_up_scale,
        weights.down_qdata,
        weights.down_scale,
        logical_dtype=weights.logical_dtype,
        group_size=weights.group_size,
        activation_fn="swiglu",
        up_first=weights.up_first,
        gate_up_block_scales=weights.gate_up_block_scales,
        down_block_scales=weights.down_block_scales,
        gate_up_row_offsets=weights.gate_up_row_offsets,
        down_row_offsets=weights.down_row_offsets,
        gate_up_slot_offsets=weights.gate_up_slot_offsets,
        down_slot_offsets=weights.down_slot_offsets,
        gate_up_block_size=weights.gate_up_block_size,
        down_block_size=weights.down_block_size,
    )
    out_unclamped = _call_moe(x, unclamped, ids, wts)
    assert float((actual.float() - out_unclamped.float()).abs().max().item()) > 0.5

    # Verify prepare_input reuse matches direct execution.
    prep = _prep_moe(x, weights)
    actual_prep = _call_moe(prep, weights, ids, wts)
    torch.testing.assert_close(actual_prep, actual, rtol=1e-3, atol=1e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not _INT8_MOE_GPU_AVAILABLE, reason="requires INT8 GPU MoE backend")
def test_gpu_int8_decoupled_wide_tiled_misses_splitk_compile_and_cuda_graph() -> None:
    torch.manual_seed(1300)
    # 1) Wide intermediate_size (> 4096 threshold) exercises both split-I (num_pairs <= 128)
    # and the 2-pass single-CTA fallback (num_pairs > 128), plus partial-tail width 4608.
    for up_first in (False, True):
        w_wide = _make_moe_weights(
            2,
            256,
            6144,
            weight_format="convrot_int8",
            group_size=64,
            activation_fn="swiglu",
            up_first=up_first,
            gate_bound=1.5,
            up_bound=2.0,
            dtype=torch.bfloat16,
            device="cuda",
            seed=1301 + int(up_first),
        )
        for rows in (1, 4, 32, 65):
            xw = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 3.5
            idsw = torch.randint(0, 2, (rows, 2), device="cuda", dtype=torch.int64)
            wtsw = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.bfloat16)
            actual_w, launches_w = _record_triton_launches(
                lambda xw=xw, w_wide=w_wide, idsw=idsw, wtsw=wtsw: _call_moe(xw, w_wide, idsw, wtsw)
            )
            assert "int8_moe_activate_quant_kernel" in launches_w
            assert ("int8_moe_quantize_split_kernel" in launches_w) == (rows * 2 <= 128)
            assert "rotate_quantize_rows_kernel" not in launches_w[1:]
            expected_w = _reference_for_weights(xw, w_wide, idsw, wtsw)
            _assert_matches_reference(
                actual_w, expected_w, weight_format="convrot_int8", dtype=torch.bfloat16
            )

    # 2) Missed slots + split_k_up > 1 + accumulate=False/True verify mid=torch.empty safety.
    w_sk = _make_moe_weights(
        2,
        4096,
        512,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        up_first=False,
        gate_bound=2.0,
        up_bound=2.0,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1310,
    )
    slot_map = torch.tensor([0, -1, 1], device="cuda", dtype=torch.int64)
    for rows in (1, 4, 24):
        xs = torch.randn((rows, 4096), device="cuda", dtype=torch.bfloat16) * 2.5
        ids_miss = torch.tensor([[1, 2]] * rows, device="cuda", dtype=torch.int64)
        ids_all_miss = torch.full((rows, 2), 1, device="cuda", dtype=torch.int64)
        wtss = torch.tensor([[0.7, 0.3]] * rows, device="cuda", dtype=torch.bfloat16)

        actual_m = _call_moe(xs, w_sk, ids_miss, wtss, expert_to_slot=slot_map)
        expected_m = _reference_for_weights(xs, w_sk, ids_miss, wtss, expert_to_slot=slot_map)
        _assert_matches_reference(
            actual_m, expected_m, weight_format="convrot_int8", dtype=torch.bfloat16
        )

        out_acc = torch.full((rows, 4096), 1.5, device="cuda", dtype=torch.bfloat16)
        ref_acc = _reference_for_weights(
            xs, w_sk, ids_all_miss, wtss, expert_to_slot=slot_map, out=out_acc, accumulate=True
        )
        _call_moe(
            xs, w_sk, ids_all_miss, wtss, expert_to_slot=slot_map, out=out_acc, accumulate=True
        )
        torch.testing.assert_close(out_acc, ref_acc.to("cuda"), rtol=1e-4, atol=1e-4)

    # 3) GPU torch.compile(fullgraph=True, dynamic=True) & CUDA graph replay with swiglu_clamped.
    w_cg = _make_moe_weights(
        3,
        256,
        256,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        up_first=False,
        gate_bound=1.5,
        up_bound=2.5,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1320,
    )

    def _gpu_fn(inp: torch.Tensor, inp_ids: torch.Tensor, inp_wts: torch.Tensor) -> torch.Tensor:
        return _call_moe(inp, w_cg, inp_ids, inp_wts)

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled_gpu = torch.compile(_gpu_fn, backend=counter, fullgraph=True, dynamic=True)
    for rows in (5, 7, 24):
        xg = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 2.5
        ig = torch.randint(0, 3, (rows, 2), device="cuda", dtype=torch.int64)
        wg = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.bfloat16)
        _assert_matches_reference(
            compiled_gpu(xg, ig, wg),
            _reference_for_weights(xg, w_cg, ig, wg),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )
    assert counter.frame_count == 1
    torch._dynamo.reset()

    for rows in (1, 24):
        x_buf = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 3.0
        ids_buf = torch.randint(0, 3, (rows, 2), device="cuda", dtype=torch.int64)
        wts_buf = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.bfloat16)
        out_buf = torch.empty_like(x_buf)
        # Warm up Triton compilation before graph capture.
        _call_moe(x_buf, w_cg, ids_buf, wts_buf, out=out_buf)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _call_moe(x_buf, w_cg, ids_buf, wts_buf, out=out_buf)
        x_buf.copy_(torch.randn_like(x_buf) * 3.0)
        graph.replay()
        torch.cuda.synchronize()
        _assert_matches_reference(
            out_buf,
            _reference_for_weights(x_buf, w_cg, ids_buf, wts_buf),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _INT8_MOE_GPU_AVAILABLE, reason="requires INT8 GPU MoE backend")
def test_gpu_int8_wide_split_i_partial_tail_misses_trellis_and_cuda_graph() -> None:
    torch.manual_seed(1305)
    slot_map = torch.tensor([0, -1, 1], device="cuda", dtype=torch.int64)
    w_tail = _make_moe_weights(
        2,
        256,
        4608,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        up_first=False,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1305,
    )
    for rows in (1, 4, 24):
        xt = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 2.5
        ids_miss = torch.tensor([[1, 2]] * rows, device="cuda", dtype=torch.int64)
        ids_all_miss = torch.full((rows, 2), 1, device="cuda", dtype=torch.int64)
        wtst = torch.tensor([[0.7, 0.3]] * rows, device="cuda", dtype=torch.bfloat16)
        actual, launches = _record_triton_launches(
            lambda xt=xt, ids_miss=ids_miss, wtst=wtst: _call_moe(
                xt, w_tail, ids_miss, wtst, expert_to_slot=slot_map
            )
        )
        assert "int8_moe_quantize_split_kernel" in launches
        expected = _reference_for_weights(xt, w_tail, ids_miss, wtst, expert_to_slot=slot_map)
        _assert_matches_reference(
            actual, expected, weight_format="convrot_int8", dtype=torch.bfloat16
        )
        out_acc = torch.full((rows, 256), 1.25, device="cuda", dtype=torch.bfloat16)
        ref_acc = _reference_for_weights(
            xt,
            w_tail,
            ids_all_miss,
            wtst,
            expert_to_slot=slot_map,
            out=out_acc,
            accumulate=True,
        )
        _call_moe(
            xt,
            w_tail,
            ids_all_miss,
            wtst,
            expert_to_slot=slot_map,
            out=out_acc,
            accumulate=True,
        )
        torch.testing.assert_close(out_acc, ref_acc.to("cuda"), rtol=1e-4, atol=1e-4)

    for rows in (1, 24):
        x_buf = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 3.0
        ids_buf = torch.randint(0, 2, (rows, 2), device="cuda", dtype=torch.int64)
        wts_buf = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.bfloat16)
        out_buf = torch.empty_like(x_buf)
        _call_moe(x_buf, w_tail, ids_buf, wts_buf, out=out_buf)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _call_moe(x_buf, w_tail, ids_buf, wts_buf, out=out_buf)
        x_buf.copy_(torch.randn_like(x_buf) * 3.0)
        graph.replay()
        torch.cuda.synchronize()
        _assert_matches_reference(
            out_buf,
            _reference_for_weights(x_buf, w_tail, ids_buf, wts_buf),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )

    if _is_rdna4_gpu() or sm80_plus_available():
        w_trellis = _make_moe_weights(
            2,
            576,
            4608,
            weight_format="convrot_trellis",
            group_size=64,
            activation_fn="swiglu",
            up_first=False,
            dtype=torch.bfloat16,
            device="cuda",
            seed=1306,
        )
        int8_equiv = _decode_trellis_moe_weights_to_int8(w_trellis)
        for rows in (1, 24):
            xtr = torch.randn((rows, 576), device="cuda", dtype=torch.bfloat16) * 2.0
            idstr = torch.randint(0, 2, (rows, 2), device="cuda", dtype=torch.int64)
            wtstr = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.bfloat16)
            actual_tr, launches_tr = _record_triton_launches(
                lambda xtr=xtr, idstr=idstr, wtstr=wtstr: _call_moe(xtr, w_trellis, idstr, wtstr)
            )
            assert "int8_moe_quantize_split_kernel" in launches_tr
            expected_tr = _reference_for_weights(xtr, int8_equiv, idstr, wtstr)
            _assert_matches_reference(
                actual_tr, expected_tr, weight_format="convrot_int8", dtype=torch.bfloat16
            )


def _assert_moe_custom_ops_pass_opcheck(device: str) -> None:
    w = _make_moe_weights(
        3,
        64,
        64,
        weight_format="convrot_int8",
        group_size=16,
        activation_fn="swiglu",
        up_first=False,
        gate_bound=3.0,
        up_bound=4.0,
        dtype=torch.bfloat16,
        device=device,
        seed=1330,
    )
    x = torch.randn((3, 64), device=device, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 2], [2, 0]], device=device, dtype=torch.int32)
    wts = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]], device=device, dtype=torch.float32)
    base_args = (x, ids, wts, w.gate_up_qdata, w.gate_up_scale, w.down_qdata, w.down_scale)
    min_kwargs = {"group_size": w.group_size}
    full_kwargs = {
        "group_size": w.group_size,
        "activation": "swiglu",
        "up_first": False,
        "active_slots_hint": 2,
        "gate_bound": 3.0,
        "up_bound": 4.0,
    }
    for kwargs in (min_kwargs, full_kwargs):
        res = torch.library.opcheck(torch.ops.piper_kernels.moe_ffn.default, base_args, kwargs)
        assert set(res.values()) == {"SUCCESS"}
        out = torch.zeros_like(x)
        res_inplace = torch.library.opcheck(
            torch.ops.piper_kernels.moe_ffn_.default,
            (*base_args, out),
            {**kwargs, "accumulate": True},
        )
        assert set(res_inplace.values()) == {"SUCCESS"}

    prep_int8 = _prep_moe(x, w)
    assert prep_int8.scale is not None
    prep_base = (
        prep_int8.data,
        ids,
        wts,
        w.gate_up_qdata,
        w.gate_up_scale,
        w.down_qdata,
        w.down_scale,
    )
    prep_kwargs = {
        **full_kwargs,
        "prepared_scale": prep_int8.scale,
        "logical_dtype": x.dtype,
    }
    res_prep = torch.library.opcheck(
        torch.ops.piper_kernels.moe_ffn.default, prep_base, prep_kwargs
    )
    assert set(res_prep.values()) == {"SUCCESS"}
    res_prep_in = torch.library.opcheck(
        torch.ops.piper_kernels.moe_ffn_.default,
        (*prep_base, torch.zeros_like(x)),
        {**prep_kwargs, "accumulate": True},
    )
    assert set(res_prep_in.values()) == {"SUCCESS"}


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE, reason="requires supported ConvRot INT8 GPU target"
)
def test_gpu_moe_custom_ops_pass_opcheck() -> None:
    _assert_moe_custom_ops_pass_opcheck("cuda")


def _pack_interleaved_slot_slab(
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


def _wrap_in_interleaved_slab(weights: _MoEFixture) -> tuple[torch.Tensor, _MoEFixture]:
    """Re-pack all slot-major fields of ``weights`` into one interleaved ``stride(0)`` slab."""
    if weights.weight_format == "unquantized":
        slab, views = _pack_interleaved_slot_slab([weights.gate_up_qdata, weights.down_qdata])
        return slab, replace(weights, gate_up=views[0], down=views[1])
    assert weights.gate_up_scale is not None
    assert weights.down_scale is not None
    if weights.weight_format == "convrot_int8":
        slab, views = _pack_interleaved_slot_slab(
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
    slab, views = _pack_interleaved_slot_slab(fields_list)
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


def _assert_invalid_slab_strides_rejected(
    int8_w: _MoEFixture, trellis_w: _MoEFixture, num_slots: int, hidden: int, inter: int
) -> None:
    # Overlapping outer stride (stride(0) < inner_numel) must be rejected by from_storage.
    overlap_q = int8_w.gate_up_qdata.as_strided(
        int8_w.gate_up_qdata.shape, (int8_w.gate_up_qdata[0].numel() - 1, hidden, 1)
    )
    assert int8_w.gate_up_scale is not None
    with pytest.raises(ValueError, match="contiguous per slot"):
        ConvRotInt8Tensor.from_storage(
            {"qdata": overlap_q, "scale": int8_w.gate_up_scale.unsqueeze(-1)},
            {"group_size": 64, "dtype": torch.bfloat16},
        )

    # Non-contiguous inner dims (transposed inner matrix) must be rejected by from_storage.
    bad_inner = torch.randint(
        -127, 128, (num_slots, hidden, 2 * inter), dtype=torch.int8
    ).transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous per slot"):
        ConvRotInt8Tensor.from_storage(
            {"qdata": bad_inner, "scale": int8_w.gate_up_scale.unsqueeze(-1)},
            {"group_size": 64, "dtype": torch.bfloat16},
        )

    # Non-contiguous 1-D slot_offsets must be rejected by from_storage.
    assert trellis_w.gate_up_slot_offsets is not None
    assert trellis_w.gate_up_block_scales is not None
    assert trellis_w.gate_up_scale is not None
    assert trellis_w.gate_up_row_offsets is not None
    strided_so = torch.zeros((num_slots * 2,), dtype=torch.int64)[::2]
    strided_so.copy_(trellis_w.gate_up_slot_offsets)
    with pytest.raises(ValueError, match="contiguous"):
        ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": trellis_w.gate_up_qdata,
                "block_scales": trellis_w.gate_up_block_scales,
                "scale": trellis_w.gate_up_scale.unsqueeze(-1),
                "row_offsets": trellis_w.gate_up_row_offsets,
                "slot_offsets": strided_so,
            },
            {
                "block_size": trellis_w.gate_up_block_size,
                "group_size": 64,
                "dtype": torch.bfloat16,
            },
        )


def test_stride0_slot_slab_views_wrap_zero_copy_and_reject_invalid_strides() -> None:
    num_slots, hidden, inter = 4, 128, 64
    gu_hp, dn_hp = _make_dense_weights(num_slots, hidden, inter, dtype=torch.bfloat16, seed=1401)
    int8_w = _MoEFixture.from_hp(gu_hp, dn_hp, weight_format="convrot_int8", group_size=64)
    trellis_w = _make_trellis_moe_weights(
        num_slots,
        hidden,
        inter,
        group_size=64,
        up_block_size=64,
        down_block_size=64,
        seed=1403,
    )

    slab_i8, wrapped_i8 = _wrap_in_interleaved_slab(int8_w)
    slab_i8_ptr = slab_i8.untyped_storage().data_ptr()
    assert wrapped_i8.gate_up_qdata.untyped_storage().data_ptr() == slab_i8_ptr
    assert wrapped_i8.down_qdata.untyped_storage().data_ptr() == slab_i8_ptr
    assert wrapped_i8.gate_up_qdata.stride(0) > int8_w.gate_up_qdata[0].numel()
    assert wrapped_i8.down_qdata.stride(0) > int8_w.down_qdata[0].numel()
    assert not wrapped_i8.gate_up_qdata.is_contiguous()
    assert wrapped_i8.weight_format == "convrot_int8"

    slab_tr, wrapped_tr = _wrap_in_interleaved_slab(trellis_w)
    slab_tr_ptr = slab_tr.untyped_storage().data_ptr()
    assert wrapped_tr.gate_up_qdata.untyped_storage().data_ptr() == slab_tr_ptr
    assert wrapped_tr.down_qdata.untyped_storage().data_ptr() == slab_tr_ptr
    assert wrapped_tr.gate_up_qdata.ndim == 1
    assert wrapped_tr.down_qdata.ndim == 1
    assert wrapped_tr.gate_up_block_scales is not None
    assert wrapped_tr.gate_up_row_offsets is not None
    assert wrapped_tr.gate_up_slot_offsets is not None
    assert wrapped_tr.down_slot_offsets is not None
    assert trellis_w.gate_up_block_scales is not None
    assert wrapped_tr.gate_up_block_scales.untyped_storage().data_ptr() == slab_tr_ptr
    assert wrapped_tr.gate_up_row_offsets.untyped_storage().data_ptr() == slab_tr_ptr
    assert wrapped_tr.gate_up_block_scales.stride(0) > trellis_w.gate_up_block_scales[0].numel()
    assert not wrapped_tr.gate_up_block_scales.is_contiguous()
    assert not wrapped_tr.gate_up_row_offsets.is_contiguous()
    assert torch.equal(
        wrapped_tr.gate_up_slot_offsets[1:] - wrapped_tr.gate_up_slot_offsets[:-1],
        torch.full((num_slots - 1,), slab_tr.stride(0), dtype=torch.int64),
    )
    assert wrapped_tr.weight_format == "convrot_trellis"

    _assert_invalid_slab_strides_rejected(int8_w, trellis_w, num_slots, hidden, inter)

    # Meta tracing works with interleaved stride(0) quantized slabs.
    meta_int8 = _MoEFixture.from_quantized(
        torch.empty((num_slots, 2 * inter, hidden), device="meta", dtype=torch.int8),
        torch.empty((num_slots, 2 * inter), device="meta", dtype=torch.float32),
        torch.empty((num_slots, hidden, inter), device="meta", dtype=torch.int8),
        torch.empty((num_slots, hidden), device="meta", dtype=torch.float32),
        logical_dtype=torch.bfloat16,
        group_size=64,
    )
    _, meta_w = _wrap_in_interleaved_slab(meta_int8)
    meta_x = torch.empty((3, hidden), device="meta", dtype=torch.bfloat16)
    meta_ids = torch.empty((3, 2), device="meta", dtype=torch.int64)
    meta_wts = torch.empty((3, 2), device="meta", dtype=torch.bfloat16)
    meta_out = _call_moe(meta_x, meta_w, meta_ids, meta_wts)
    assert meta_out.shape == meta_x.shape
    assert meta_out.device.type == "meta"


@pytest.mark.gpu
@pytest.mark.skipif(not _INT8_MOE_GPU_AVAILABLE, reason="requires supported MoE GPU target")
def test_gpu_stride0_slab_parity_all_formats_and_cudagraph() -> None:
    torch.manual_seed(1420)
    device = torch.device("cuda")
    num_slots, hidden, inter = 6, 128, 64
    slot_map = torch.tensor([0, -1, 1, 2, -1, 3, 4, 5], device=device, dtype=torch.int64)
    gu_hp, dn_hp = _make_dense_weights(
        num_slots, hidden, inter, dtype=torch.bfloat16, device=device, seed=1421
    )

    cases: list[tuple[str, _MoEFixture]] = [
        ("int8", _MoEFixture.from_hp(gu_hp, dn_hp, weight_format="convrot_int8", group_size=64)),
        (
            "trellis_var1d_slab",
            _make_trellis_moe_weights(
                num_slots,
                hidden,
                inter,
                group_size=64,
                device=device,
                up_block_size=64,
                down_block_size=64,
                seed=1423,
            ),
        ),
        (
            "trellis_fallback_bs32",
            _make_trellis_moe_weights(
                num_slots,
                96,
                96,
                group_size=16,
                device=device,
                up_block_size=32,
                down_block_size=32,
                seed=1425,
            ),
        ),
    ]

    for label, w_contig in cases:
        _slab, w_slab = _wrap_in_interleaved_slab(w_contig)
        h_dim = w_contig.hidden_size
        for rows in (1, 4, 40):
            x = torch.randn((rows, h_dim), device=device, dtype=torch.bfloat16)
            ids = torch.randint(0, slot_map.shape[0], (rows, 2), device=device, dtype=torch.int64)
            wts = torch.softmax(
                torch.randn((rows, 2), device=device, dtype=torch.float32), dim=-1
            ).to(torch.bfloat16)
            y_c = _call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map)
            y_s = _call_moe(x, w_slab, ids, wts, expert_to_slot=slot_map)
            assert torch.equal(y_c, y_s), f"slab parity mismatch for {label} rows={rows}"

            out_c = torch.randn_like(x)
            out_s = out_c.clone()
            _call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map, out=out_c, accumulate=True)
            _call_moe(x, w_slab, ids, wts, expert_to_slot=slot_map, out=out_s, accumulate=True)
            assert torch.equal(out_c, out_s), f"slab accumulate mismatch for {label} rows={rows}"

        if label in ("int8", "trellis_var1d_slab"):
            for rows in (1, 24):
                x_buf = torch.randn((rows, h_dim), device=device, dtype=torch.bfloat16)
                ids_buf = torch.randint(
                    0, slot_map.shape[0], (rows, 2), device=device, dtype=torch.int64
                )
                wts_buf = torch.full((rows, 2), 0.5, device=device, dtype=torch.bfloat16)
                out_buf = torch.empty_like(x_buf)
                _call_moe(x_buf, w_slab, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    _call_moe(x_buf, w_slab, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)
                x_buf.copy_(torch.randn_like(x_buf))
                graph.replay()
                torch.cuda.synchronize()
                expected = _call_moe(x_buf, w_contig, ids_buf, wts_buf, expert_to_slot=slot_map)
                assert torch.equal(out_buf, expected)


def _pack_trellis_split_arena_moe(
    w_contig: _MoEFixture,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, _MoEFixture]:
    """Pack Trellis MoE fixed metadata into one meta_slab and bitstreams into one shared arena."""
    assert w_contig.gate_up_scale is not None
    assert w_contig.down_scale is not None
    assert w_contig.gate_up_block_scales is not None
    assert w_contig.down_block_scales is not None
    assert w_contig.gate_up_row_offsets is not None
    assert w_contig.down_row_offsets is not None
    assert w_contig.gate_up_slot_offsets is not None
    assert w_contig.down_slot_offsets is not None

    device = w_contig.gate_up_qdata.device
    num_slots = w_contig.num_slots
    meta_slab, views = _pack_interleaved_slot_slab(
        [
            w_contig.gate_up_scale.unsqueeze(-1),
            w_contig.gate_up_block_scales,
            w_contig.down_scale.unsqueeze(-1),
            w_contig.down_block_scales,
            w_contig.gate_up_row_offsets,
            w_contig.down_row_offsets,
        ]
    )
    up_blocks = w_contig.gate_up_block_scales.shape[2]
    dn_blocks = w_contig.down_block_scales.shape[2]
    arena_chunks: list[torch.Tensor] = []
    up_offsets = [0] * num_slots
    dn_offsets = [0] * num_slots
    cursor = 0
    gap = 16
    for s in reversed(range(num_slots)):
        up_start = int(w_contig.gate_up_slot_offsets[s].item())
        up_len = int(w_contig.gate_up_row_offsets[s, -1].item()) * up_blocks
        dn_start = int(w_contig.down_slot_offsets[s].item())
        dn_len = int(w_contig.down_row_offsets[s, -1].item()) * dn_blocks
        up_offsets[s] = cursor
        arena_chunks.append(w_contig.gate_up_qdata[up_start : up_start + up_len].clone())
        arena_chunks.append(torch.full((gap,), 0x5A, dtype=torch.uint8, device=device))
        cursor += up_len + gap
        dn_offsets[s] = cursor
        arena_chunks.append(w_contig.down_qdata[dn_start : dn_start + dn_len].clone())
        arena_chunks.append(torch.full((gap,), 0xA5, dtype=torch.uint8, device=device))
        cursor += dn_len + gap
    payload_arena = torch.cat(arena_chunks)
    up_slot_offsets = torch.tensor(up_offsets, dtype=torch.int64, device=device)
    dn_slot_offsets = torch.tensor(dn_offsets, dtype=torch.int64, device=device)

    gu = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": payload_arena,
            "scale": views[0],
            "block_scales": views[1],
            "row_offsets": views[4],
            "slot_offsets": up_slot_offsets,
        },
        {
            "block_size": w_contig.gate_up_block_size,
            "group_size": w_contig.group_size,
            "dtype": w_contig.logical_dtype,
        },
    )
    dn = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": payload_arena,
            "scale": views[2],
            "block_scales": views[3],
            "row_offsets": views[5],
            "slot_offsets": dn_slot_offsets,
        },
        {
            "block_size": w_contig.down_block_size,
            "group_size": w_contig.group_size,
            "dtype": w_contig.logical_dtype,
        },
    )
    assert gu.bitstreams is payload_arena
    assert dn.bitstreams is payload_arena
    assert gu.slot_offsets is up_slot_offsets
    assert dn.slot_offsets is dn_slot_offsets
    return (
        meta_slab,
        payload_arena,
        up_slot_offsets,
        dn_slot_offsets,
        replace(w_contig, gate_up=gu, down=dn),
    )


@pytest.mark.gpu
@pytest.mark.skipif(not _INT8_MOE_GPU_AVAILABLE, reason="requires supported MoE GPU target")
def test_gpu_trellis_split_arena_mixed_bpw_in_place_rebind_compile_and_cudagraph() -> None:
    """Shared 1-D Trellis payload arena + in-place slot_offsets swap under compile & CUDAGraph."""
    torch.manual_seed(1430)
    device = torch.device("cuda")
    num_slots, hidden, inter = 6, 128, 64
    slot_map = torch.tensor([0, -1, 1, 2, -1, 3, 4, 5], device=device, dtype=torch.int64)
    w_contig = _make_trellis_moe_weights(
        num_slots,
        hidden,
        inter,
        group_size=64,
        device=device,
        up_block_size=64,
        down_block_size=64,
        seed=1431,
    )
    meta_slab, _payload_arena, up_slot_offsets, dn_slot_offsets, w_arena = (
        _pack_trellis_split_arena_moe(w_contig)
    )
    gu, dn = w_arena.gate_up, w_arena.down
    assert isinstance(gu, ConvRotTrellisTensor)
    assert isinstance(dn, ConvRotTrellisTensor)

    # Eager parity across decode (rows=1), batched (rows=4), and prefill (rows=40) + accumulate.
    for rows in (1, 4, 40):
        x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16)
        ids = torch.randint(0, slot_map.shape[0], (rows, 2), device=device, dtype=torch.int64)
        wts = torch.softmax(torch.randn((rows, 2), device=device, dtype=torch.float32), dim=-1).to(
            torch.bfloat16
        )
        assert torch.equal(
            _call_moe(x, w_arena, ids, wts, expert_to_slot=slot_map),
            _call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map),
        )
        out_c = torch.randn_like(x)
        out_a = out_c.clone()
        _call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map, out=out_c, accumulate=True)
        _call_moe(x, w_arena, ids, wts, expert_to_slot=slot_map, out=out_a, accumulate=True)
        assert torch.equal(out_a, out_c)

    # torch.compile(fullgraph=True, dynamic=True) parity.
    compiled_moe = torch.compile(
        lambda x_in, ids_in, wts_in: moe_ffn(x_in, gu, dn, ids_in, wts_in, expert_to_slot=slot_map),
        fullgraph=True,
        dynamic=True,
    )
    for rows in (1, 16):
        x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16)
        ids = torch.randint(0, slot_map.shape[0], (rows, 2), device=device, dtype=torch.int64)
        wts = torch.full((rows, 2), 0.5, device=device, dtype=torch.bfloat16)
        assert torch.equal(
            compiled_moe(x, ids, wts),
            _call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map),
        )

    # Capture CUDAGraph, then swap slot 0 <-> slot 5 in place (meta_slab + live slot_offsets)
    # and replay the SAME captured graph and compiled function without re-wrapping or recapturing.
    x_buf = torch.randn((1, hidden), device=device, dtype=torch.bfloat16)
    ids_buf = torch.tensor([[0, 7]], device=device, dtype=torch.int64)
    wts_buf = torch.tensor([[0.75, 0.25]], device=device, dtype=torch.bfloat16)
    out_buf = torch.empty_like(x_buf)
    _call_moe(x_buf, w_arena, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call_moe(x_buf, w_arena, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)

    row0 = meta_slab[0].clone()
    meta_slab[0].copy_(meta_slab[5])
    meta_slab[5].copy_(row0)
    for so in (up_slot_offsets, dn_slot_offsets):
        tmp = so[0].clone()
        so[0].copy_(so[5])
        so[5].copy_(tmp)

    swapped_slot_map = slot_map.clone()
    swapped_slot_map[0] = 5
    swapped_slot_map[7] = 0

    x_buf.copy_(torch.randn_like(x_buf))
    graph.replay()
    torch.cuda.synchronize()
    expected_after_swap = _call_moe(
        x_buf, w_contig, ids_buf, wts_buf, expert_to_slot=swapped_slot_map
    )
    assert torch.equal(out_buf, expected_after_swap)
    assert torch.equal(compiled_moe(x_buf, ids_buf, wts_buf), expected_after_swap)


def test_unquantized_moe_weights_constructors_and_validation() -> None:
    gu = torch.randn((3, 48, 32), dtype=torch.bfloat16)
    dn = torch.randn((3, 32, 24), dtype=torch.bfloat16)
    w = _MoEFixture.from_unquantized(gu, dn)
    assert w.weight_format == "unquantized"
    assert w.group_size == 0
    assert w.gate_up_scale is None
    assert w.down_scale is None
    assert w.num_slots == 3
    assert w.hidden_size == 32
    assert w.intermediate_size == 24
    assert w.gate_up_qdata.data_ptr() == gu.data_ptr()
    assert w.down_qdata.data_ptr() == dn.data_ptr()

    # Interleaved slab views remain zero-copy plain 3-D tensors.
    slab, w_slab = _wrap_in_interleaved_slab(w)
    slab_ptr = slab.untyped_storage().data_ptr()
    assert w_slab.gate_up_qdata.untyped_storage().data_ptr() == slab_ptr
    assert w_slab.down_qdata.untyped_storage().data_ptr() == slab_ptr

    x = torch.randn((2, 32), dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
    wts = torch.full((2, 2), 0.5, dtype=torch.bfloat16)

    # Validation errors on moe_ffn: bad dtypes, mismatched formats, non-3D weights, non-slot-contig.
    with pytest.raises(ValueError, match="dtype"):
        moe_ffn(x, gu.to(torch.int8), dn.to(torch.int8), ids, wts)
    with pytest.raises(ValueError, match="share dtype"):
        moe_ffn(x, gu, dn.to(torch.float16), ids, wts)
    with pytest.raises(ValueError, match="3-D"):
        moe_ffn(x, gu[0], dn, ids, wts)
    gu_t = torch.randn((3, 32, 48), dtype=torch.bfloat16).transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous per expert slot"):
        moe_ffn(x, gu_t, dn, ids, wts)
    gu_i8 = ConvRotInt8Tensor.from_hp(
        torch.randn((3, 128, 64), dtype=torch.bfloat16), group_size=64
    )
    dn_fp = torch.randn((3, 64, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="same weight format"):
        moe_ffn(torch.randn((2, 64), dtype=torch.bfloat16), gu_i8, dn_fp, ids, wts)
    dn_i8_gs16 = ConvRotInt8Tensor.from_hp(
        torch.randn((3, 64, 64), dtype=torch.bfloat16), group_size=16
    )
    with pytest.raises(ValueError, match="share group_size"):
        moe_ffn(torch.randn((2, 64), dtype=torch.bfloat16), gu_i8, dn_i8_gs16, ids, wts)

    # Zero-slot unquantized storage works on meta without error.
    meta_y = moe_ffn(
        torch.empty((2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((0, 48, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((0, 32, 24), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 2), dtype=torch.int64, device="meta"),
        torch.empty((2, 2), dtype=torch.bfloat16, device="meta"),
    )
    assert meta_y.shape == (2, 32)


def test_unquantized_moe_cpu_and_autograd_rejection() -> None:
    gu = torch.randn((3, 48, 32), dtype=torch.bfloat16)
    dn = torch.randn((3, 32, 24), dtype=torch.bfloat16)
    w = _MoEFixture.from_unquantized(gu, dn)
    gu_grad = gu.clone().requires_grad_(True)
    w_grad = _MoEFixture.from_unquantized(gu_grad, dn)
    x = torch.randn((2, 32), dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
    wts = torch.full((2, 2), 0.5, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="autograd"):
        _call_moe(x, w_grad, ids, wts)

    # out aliasing weight storage is rejected cleanly.
    alias_out = gu[0, :2, :]
    with pytest.raises(ValueError, match="alias"):
        _call_moe(x, w, ids, wts, out=alias_out)

    # CPU execution and prepare_input reject cleanly without mutating out.
    out_buf = torch.full_like(x, 3.0)
    out_version = out_buf._version
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        _call_moe(x, w, ids, wts)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        _call_moe(x, w, ids, wts, out=out_buf)
    assert torch.equal(out_buf, torch.full_like(x, 3.0))
    assert out_buf._version == out_version
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        _prep_moe(x, w)


def test_unquantized_moe_meta_and_fake_tensor_tracing() -> None:
    meta_w = _MoEFixture.from_unquantized(
        torch.empty((3, 48, 32), device="meta", dtype=torch.bfloat16),
        torch.empty((3, 32, 24), device="meta", dtype=torch.bfloat16),
    )
    _, meta_slab = _wrap_in_interleaved_slab(meta_w)
    meta_x = torch.empty((3, 32), device="meta", dtype=torch.bfloat16)
    meta_prep = _prep_moe(meta_x, meta_slab)
    assert meta_prep.format == "dense"
    assert meta_prep.scale is None
    assert meta_prep.data.device.type == "meta"
    meta_out = _call_moe(
        meta_prep,
        meta_slab,
        torch.empty((3, 2), device="meta", dtype=torch.int64),
        torch.empty((3, 2), device="meta", dtype=torch.bfloat16),
    )
    assert meta_out.shape == meta_x.shape
    assert meta_out.device.type == "meta"

    with FakeTensorMode():
        fake_slab = torch.empty((3, 48 * 32 + 32 * 24 + 64), device="meta", dtype=torch.bfloat16)
        fake_gu = fake_slab.as_strided((3, 48, 32), (fake_slab.stride(0), 32, 1), storage_offset=0)
        fake_dn = fake_slab.as_strided(
            (3, 32, 24), (fake_slab.stride(0), 24, 1), storage_offset=48 * 32
        )
        fake_w = _MoEFixture.from_unquantized(fake_gu, fake_dn)
        fake_x = torch.empty((4, 32), device="meta", dtype=torch.bfloat16)
        fake_y = _call_moe(
            fake_x,
            fake_w,
            torch.empty((4, 2), device="meta", dtype=torch.int64),
            torch.empty((4, 2), device="meta", dtype=torch.bfloat16),
        )
        assert fake_y.shape == fake_x.shape
        assert fake_y.dtype is torch.bfloat16


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_unquantized_moe_reference_matches_oracle(dtype: torch.dtype) -> None:
    torch.manual_seed(1410)
    num_slots, hidden, inter = 4, 77, 35
    slot_map = torch.tensor([0, -1, 1, 2, -1, 3], dtype=torch.int64)
    for act_fn, up_first, g_bound, u_bound in (
        ("swiglu", False, None, None),
        ("swiglu", True, None, None),
        ("swiglu", False, 2.5, 3.0),
        ("gelu_tanh", False, None, None),
    ):
        gu_hp, dn_hp = _make_dense_weights(
            num_slots, hidden, inter, activation_fn=act_fn, dtype=dtype, seed=1411
        )
        w = _MoEFixture.from_unquantized(
            gu_hp,
            dn_hp,
            activation_fn=act_fn,
            up_first=up_first,
            gate_bound=g_bound,
            up_bound=u_bound,
        )
        _, w_slab = _wrap_in_interleaved_slab(w)
        x = torch.randn((3, hidden), dtype=dtype)
        ids = torch.randint(0, slot_map.shape[0], (3, 2), dtype=torch.int64)
        wts = torch.softmax(torch.randn((3, 2), dtype=torch.float32), dim=-1).to(dtype)
        ref_c = _reference_for_weights(x, w, ids, wts, expert_to_slot=slot_map)
        ref_s = _reference_for_weights(x, w_slab, ids, wts, expert_to_slot=slot_map)
        assert torch.equal(ref_c, ref_s)
        assert ref_c.dtype is dtype
        assert ref_c.shape == x.shape


@pytest.mark.parametrize(
    "target",
    _NVIDIA_TARGETS,
    ids=lambda t: f"sm{t.arch}",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_offline_nvidia_unquantized_moe_compile_zero_spills(
    target: GPUTarget, dtype: torch.dtype
) -> None:
    with forbid_triton_driver():
        for rows, hidden, inter in (
            (1, 256, 256),
            (32, 256, 256),
            (256, 256, 256),
            (256, 77, 35),
        ):
            _compile_nvidia_and_assert_clean(
                target,
                weight_format="unquantized",
                logical_dtype=dtype,
                rows=rows,
                top_k=4,
                num_slots=16,
                hidden_size=hidden,
                intermediate_size=inter,
            )


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP compiler is Linux-only")
@pytest.mark.parametrize(("arch", "warp_size"), _AMD_TARGETS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_offline_amd_unquantized_moe_compile_zero_spills(
    arch: str, warp_size: int, dtype: torch.dtype
) -> None:
    target = GPUTarget("hip", arch, warp_size)
    with forbid_triton_driver():
        for rows, hidden, inter in (
            (1, 256, 256),
            (32, 256, 256),
            (256, 256, 256),
            (256, 77, 35),
        ):
            compiled = moe_triton.compile_moe_kernels(
                target,
                weight_format="unquantized",
                logical_dtype=dtype,
                rows=rows,
                top_k=4,
                num_slots=16,
                hidden_size=hidden,
                intermediate_size=inter,
            )
            assert compiled
            for kernel in compiled.values():
                _assert_clean_amd_compile(kernel, arch, check_vgpr_spills=True)


@pytest.mark.gpu
@pytest.mark.skipif(not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires supported Triton GPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gpu_unquantized_moe_correctness_and_features(dtype: torch.dtype) -> None:
    torch.manual_seed(1430)
    device = torch.device("cuda")
    num_slots = 6
    slot_map = torch.tensor([0, -1, 1, 2, -1, 3, 4, 5], device=device, dtype=torch.int64)
    rtol, atol = (
        (2e-2, 2e-2)
        if dtype is torch.bfloat16
        else ((5e-3, 5e-3) if dtype is torch.float16 else (1e-4, 1e-4))
    )

    for hidden, inter, act_fn, up_first, g_bound, u_bound in (
        (128, 64, "swiglu", False, None, None),
        (77, 35, "swiglu", True, None, None),
        (96, 48, "swiglu", False, 2.0, 2.5),
        (80, 40, "gelu_tanh", False, None, None),
    ):
        gu_hp, dn_hp = _make_dense_weights(
            num_slots,
            hidden,
            inter,
            activation_fn=act_fn,
            dtype=dtype,
            device=device,
            seed=1431,
        )
        w = _MoEFixture.from_unquantized(
            gu_hp,
            dn_hp,
            activation_fn=act_fn,
            up_first=up_first,
            gate_bound=g_bound,
            up_bound=u_bound,
        )
        _slab, w_slab = _wrap_in_interleaved_slab(w)
        for rows in (1, 4, 24, 96):
            x = torch.randn((rows, hidden), device=device, dtype=dtype)
            ids = torch.randint(0, slot_map.shape[0], (rows, 3), device=device, dtype=torch.int64)
            wts = torch.softmax(
                torch.randn((rows, 3), device=device, dtype=torch.float32), dim=-1
            ).to(dtype)
            y_c = _call_moe(x, w, ids, wts, expert_to_slot=slot_map)
            y_s = _call_moe(x, w_slab, ids, wts, expert_to_slot=slot_map)
            assert torch.equal(y_c, y_s)
            ref = _reference_for_weights(x, w, ids, wts, expert_to_slot=slot_map).to(device)
            torch.testing.assert_close(y_s, ref, rtol=rtol, atol=atol)

    # prepare_input (residual + norm_weight + norm_out), accumulate, all-miss, and out is x.
    gu_hp, dn_hp = _make_dense_weights(num_slots, 128, 64, dtype=dtype, device=device, seed=1432)
    _slab, w_slab = _wrap_in_interleaved_slab(_MoEFixture.from_unquantized(gu_hp, dn_hp))
    x1 = torch.randn((1, 128), device=device, dtype=dtype)
    residual = torch.randn((1, 128), device=device, dtype=dtype)
    norm_weight = torch.randn((128,), device=device, dtype=dtype)
    norm_out = torch.empty_like(x1)
    prepared = _prep_moe(x1, w_slab, residual=residual, norm_weight=norm_weight, norm_out=norm_out)
    assert prepared.format == "dense"
    assert prepared.scale is None
    assert prepared.data.untyped_storage().data_ptr() != norm_out.untyped_storage().data_ptr()
    assert prepared.data.untyped_storage().data_ptr() != x1.untyped_storage().data_ptr()
    # Two-wave reuse of prepared_input while accumulating into caller-owned norm_out in-place.
    norm_snapshot = norm_out.clone()
    ids1 = torch.tensor([[0, 2]], device=device, dtype=torch.int64)
    wts1 = torch.tensor([[0.6, 0.4]], device=device, dtype=dtype)
    ids2 = torch.tensor([[3, 5]], device=device, dtype=torch.int64)
    wts2 = torch.tensor([[0.7, 0.3]], device=device, dtype=dtype)
    _call_moe(
        prepared,
        w_slab,
        ids1,
        wts1,
        expert_to_slot=slot_map,
        out=norm_out,
        accumulate=True,
    )
    _call_moe(
        prepared,
        w_slab,
        ids2,
        wts2,
        expert_to_slot=slot_map,
        out=norm_out,
        accumulate=True,
    )
    ref_waves = _reference_for_weights(
        norm_snapshot,
        w_slab,
        ids1,
        wts1,
        expert_to_slot=slot_map,
        out=norm_snapshot.clone(),
        accumulate=True,
    )
    ref_waves = _reference_for_weights(
        norm_snapshot,
        w_slab,
        ids2,
        wts2,
        expert_to_slot=slot_map,
        out=ref_waves,
        accumulate=True,
    ).to(device)
    torch.testing.assert_close(norm_out, ref_waves, rtol=rtol, atol=atol)

    # All-miss leaves caller-owned out untouched.
    out_miss = torch.randn((4, 128), device=device, dtype=dtype)
    out_miss_orig = out_miss.clone()
    _call_moe(
        torch.randn((4, 128), device=device, dtype=dtype),
        w_slab,
        torch.full((4, 2), 1, device=device, dtype=torch.int64),
        torch.full((4, 2), 0.5, device=device, dtype=dtype),
        expert_to_slot=slot_map,
        out=out_miss,
        accumulate=True,
    )
    assert torch.equal(out_miss, out_miss_orig)


@pytest.mark.gpu
@pytest.mark.skipif(not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires supported Triton GPU")
def test_gpu_unquantized_moe_compile_cudagraph_and_opcheck() -> None:
    torch.manual_seed(1435)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    slot_map = torch.tensor([0, -1, 1, 2, -1, 3, 4, 5], device=device, dtype=torch.int64)
    gu_hp, dn_hp = _make_dense_weights(6, 128, 64, dtype=dtype, device=device, seed=1436)
    w_contig = _MoEFixture.from_unquantized(gu_hp, dn_hp)
    _slab, w_slab = _wrap_in_interleaved_slab(w_contig)

    # CUDA Graph capture & replay on strided unquantized slab across decode and prefill.
    for rows in (1, 24):
        x_buf = torch.randn((rows, 128), device=device, dtype=dtype)
        ids_buf = torch.randint(0, slot_map.shape[0], (rows, 2), device=device, dtype=torch.int64)
        wts_buf = torch.full((rows, 2), 0.5, device=device, dtype=dtype)
        out_buf = torch.empty_like(x_buf)
        _call_moe(x_buf, w_slab, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _call_moe(x_buf, w_slab, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)
        x_buf.copy_(torch.randn_like(x_buf))
        graph.replay()
        torch.cuda.synchronize()
        expected = _call_moe(x_buf, w_contig, ids_buf, wts_buf, expert_to_slot=slot_map)
        assert torch.equal(out_buf, expected)

    # torch.compile(fullgraph=True, dynamic=True) on CUDA (dynamic rows > top_k).
    counter = CompileCounter()

    def _fn(inp: torch.Tensor, t_ids: torch.Tensor, t_wts: torch.Tensor) -> torch.Tensor:
        return _call_moe(inp, w_slab, t_ids, t_wts, expert_to_slot=slot_map)

    compiled_fn = torch.compile(_fn, backend=counter, fullgraph=True, dynamic=True)
    for rows in (3, 5, 24):
        xc = torch.randn((rows, 128), device=device, dtype=dtype)
        idsc = torch.randint(0, slot_map.shape[0], (rows, 2), device=device, dtype=torch.int64)
        wtsc = torch.full((rows, 2), 0.5, device=device, dtype=dtype)
        yc = compiled_fn(xc, idsc, wtsc)
        refc = _reference_for_weights(xc, w_slab, idsc, wtsc, expert_to_slot=slot_map).to(device)
        torch.testing.assert_close(yc, refc, rtol=2e-2, atol=2e-2)
    assert counter.frame_count == 1

    # opcheck on CUDA with None scales and stride(0) slab.
    xc = torch.randn((3, 128), device=device, dtype=dtype)
    idsc = torch.tensor([[0, 1], [1, 2], [2, 0]], device=device, dtype=torch.int32)
    wtsc = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]], device=device, dtype=torch.float32)
    base_args = (xc, idsc, wtsc, w_slab.gate_up_qdata, None, w_slab.down_qdata, None)
    res = torch.library.opcheck(
        torch.ops.piper_kernels.moe_ffn.default, base_args, {"group_size": 0}
    )
    assert set(res.values()) == {"SUCCESS"}
    out_op = torch.zeros_like(xc)
    res_in = torch.library.opcheck(
        torch.ops.piper_kernels.moe_ffn_.default,
        (*base_args, out_op),
        {"group_size": 0, "accumulate": True},
    )
    assert set(res_in.values()) == {"SUCCESS"}


@pytest.mark.gpu
@pytest.mark.skipif(not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires supported Triton GPU")
def test_gpu_unquantized_moe_prepare_input_rejects_unsupported_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda")
    gu_hp, dn_hp = _make_dense_weights(2, 128, 64, dtype=torch.bfloat16, device=device, seed=1437)
    w = _MoEFixture.from_unquantized(gu_hp, dn_hp)
    x = torch.randn((2, 128), device=device, dtype=torch.bfloat16)
    residual = torch.randn((2, 128), device=device, dtype=torch.bfloat16)
    residual_orig = residual.clone()
    residual_ver = residual._version
    norm_weight = torch.randn((128,), device=device, dtype=torch.bfloat16)
    norm_out = torch.randn((2, 128), device=device, dtype=torch.bfloat16)
    norm_out_orig = norm_out.clone()
    norm_out_ver = norm_out._version

    monkeypatch.setattr(triton.runtime, "driver", None)
    with pytest.raises(ValueError, match="supported CUDA or ROCm GPU"):
        _prep_moe(x, w, residual=residual)
    assert torch.equal(residual, residual_orig)
    assert residual._version == residual_ver

    with pytest.raises(ValueError, match="supported CUDA or ROCm GPU"):
        _prep_moe(x, w, residual=residual, norm_weight=norm_weight, norm_out=norm_out)
    assert torch.equal(residual, residual_orig)
    assert residual._version == residual_ver
    assert torch.equal(norm_out, norm_out_orig)
    assert norm_out._version == norm_out_ver

    with pytest.raises(ValueError, match="supported CUDA or ROCm GPU"):
        _prep_moe(x, w)


def test_weighted_reduce_vec_k_schedule_and_offline_zero_spills() -> None:
    select_vec_k = moe_triton._schedule.select_weighted_reduce_vec_k
    expected = {0: 0, 1: 2, 2: 2, 3: 4, 4: 4, 5: 8, 8: 8, 9: 16, 16: 16, 17: 0}
    for top_k, vec_k in expected.items():
        assert select_vec_k(top_k) == vec_k

    sm120 = GPUTarget("cuda", 120, 32)
    for top_k in (1, 8, 16, 17):
        for split_k in (1, 2):
            compiled = _compile_nvidia_and_assert_clean(
                sm120,
                weight_format="convrot_trellis",
                logical_dtype=torch.bfloat16,
                rows=1,
                top_k=top_k,
                num_slots=32,
                hidden_size=256,
                intermediate_size=256,
                group_size=64,
                split_k=split_k,
                block_size=256,
                accumulate=True,
            )
            assert "weighted_reduce" in compiled


@pytest.mark.gpu
@pytest.mark.skipif(not _INT8_MOE_GPU_AVAILABLE, reason="requires supported W8A8 MoE GPU")
@pytest.mark.parametrize("weight_format", ["convrot_int8", "convrot_trellis"])
def test_gpu_vectorized_weighted_reduce_topk_edge_cases(weight_format: MoEFormat) -> None:
    torch.manual_seed(1440)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_slots = 18
    hidden, inter = 256, 256
    weights = _make_moe_weights(
        num_slots,
        hidden,
        inter,
        weight_format=weight_format,
        group_size=64,
        dtype=dtype,
        device=device,
        seed=1441,
    )
    slot_map = torch.tensor(
        [i if i % 3 != 1 else -1 for i in range(num_slots + 4)],
        device=device,
        dtype=torch.int64,
    )

    for rows in (1, 4):
        x = torch.randn((rows, hidden), device=device, dtype=dtype)
        prepared = _prep_moe(x, weights)
        for top_k in (1, 3, 8, 17):
            ids = torch.stack(
                [torch.randperm(slot_map.shape[0], device=device)[:top_k] for _ in range(rows)]
            ).to(torch.int64)
            wts = torch.softmax(
                torch.randn((rows, top_k), device=device, dtype=torch.float32), dim=-1
            ).to(dtype)
            # Inject NaN router weight on miss lanes to verify masked loads skip misses cleanly.
            is_miss = slot_map[ids] < 0
            wts_with_nan = torch.where(is_miss, torch.full_like(wts, float("nan")), wts)
            wts_ref = torch.where(is_miss, torch.zeros_like(wts), wts)

            init = torch.randn((rows, hidden), device=device, dtype=dtype)
            out = init.clone()
            _call_moe(
                prepared,
                weights,
                ids,
                wts_with_nan,
                expert_to_slot=slot_map,
                out=out,
                accumulate=True,
            )
            ref = _reference_for_weights(
                x,
                weights,
                ids,
                wts_ref,
                expert_to_slot=slot_map,
                out=init.clone(),
                accumulate=True,
            ).to(device)
            _assert_matches_reference(out, ref, weight_format=weight_format, dtype=dtype)

            # All-miss with accumulate=True preserves -0.0 bit-for-bit.
            miss_ids = torch.full((rows, top_k), 1, device=device, dtype=torch.int64)
            sentinel = torch.full((rows, hidden), -0.0, device=device, dtype=dtype)
            _call_moe(
                prepared,
                weights,
                miss_ids,
                torch.full((rows, top_k), float("nan"), device=device, dtype=dtype),
                expert_to_slot=slot_map,
                out=sentinel,
                accumulate=True,
            )
            assert torch.signbit(sentinel).all()


def test_nvidia_batched_sparse_variable_trellis_schedule_policy() -> None:
    """Verify NVIDIA Trellis M=1, batched, and Gluon schedule selection across SM80-SM121."""
    select_sched = moe_triton._policy._nvidia_policy.select_trellis_w8a8_gemv_schedule
    resolve_gluon = moe_triton._policy._nvidia_policy.resolve_trellis_gluon_w8a8_schedule
    from_compiler = moe_triton.AcceleratorTarget.from_compiler_target

    for arch in (80, 86, 89, 90, 120, 121):
        gt = GPUTarget("cuda", arch, 32)
        target = from_compiler(gt)
        for block_size in (64, 128, 256):
            m1_sched = select_sched(
                target,
                batched=False,
                num_pairs=4,
                expected_slots=32,
                logical_dtype=torch.bfloat16,
                out_features=512,
                in_features=512,
                block_size=block_size,
            )
            assert m1_sched is not None
            assert m1_sched.block_m == 1
            is_bs256 = block_size == 256
            assert m1_sched.num_warps == (2 if (arch == 86 or is_bs256) else 1)
            assert m1_sched.rows_per_warp == (
                2 if ((arch == 89 and block_size == 128) or is_bs256) else 4
            )
            assert m1_sched.maxnreg is None

        for kwargs, exp_bm in (
            ({"num_pairs": 8, "expected_slots": 32, "block_size": 128}, 2),
            ({"num_pairs": 16, "expected_slots": 32, "block_size": 256}, 2),
            ({"num_pairs": 32, "expected_slots": 32, "block_size": 64}, 2),
            ({"num_pairs": 16, "expected_slots": 128, "block_size": 256, "rows": 2}, 2),
            ({"num_pairs": 33, "expected_slots": 32, "block_size": 256}, 4),
            ({"num_pairs": 64, "expected_slots": 32, "block_size": 128}, 4),
            ({"num_pairs": 16, "expected_slots": 128, "block_size": 64, "rows": 4}, 4),
            ({"num_pairs": 16, "expected_slots": 128, "block_size": 256, "rows": 4}, 4),
        ):
            for is_down in (False, True):
                batched_sched = select_sched(
                    target,
                    batched=True,
                    logical_dtype=torch.bfloat16,
                    out_features=512,
                    in_features=512,
                    num_pairs=kwargs["num_pairs"],
                    expected_slots=kwargs["expected_slots"],
                    block_size=kwargs["block_size"],
                    rows=kwargs.get("rows"),
                    is_down=is_down,
                )
                assert batched_sched is not None
                assert batched_sched.block_m == exp_bm
                assert batched_sched.num_warps == 4
                assert batched_sched.rows_per_warp == (4 if is_down else 2)
                assert batched_sched.maxnreg is None

        for bs in (64, 128, 256):
            m1_dn = select_sched(
                target,
                batched=False,
                num_pairs=8,
                expected_slots=8,
                logical_dtype=torch.bfloat16,
                out_features=512,
                in_features=512,
                block_size=bs,
                rows=1,
                is_down=True,
            )
            assert m1_dn is not None
            assert m1_dn.fused_down_maxnreg == (128 if (arch == 80 and bs == 256) else None)

        for bs in (64, 128, 256):
            for avg_m in (16, 32, 64, 128):
                g_sched = resolve_gluon(target, avg_m=avg_m, block_size=bs)
                assert g_sched is not None
                exp_gluon_mr = 128 if (arch in (89, 120, 121) and bs == 256) else None
                assert g_sched.maxnreg == exp_gluon_mr


@pytest.mark.parametrize("arch", [80, 89, 120])
@pytest.mark.parametrize("block_size", [64, 128, 256])
def test_nvidia_batched_sparse_variable_trellis_schedule_and_offline_zero_spills(
    arch: int, block_size: int
) -> None:
    gt = GPUTarget("cuda", arch, 32)
    expect_pdl = arch >= 100
    for rows in (2, 4):
        compiled = _compile_nvidia_and_assert_clean(
            gt,
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            num_slots=32,
            hidden_size=512,
            intermediate_size=512,
            group_size=64,
            block_size=block_size,
        )
        assert {
            "bucket",
            "trellis_w8a8_gemv_up",
            "int8_activate_quant",
            "trellis_w8a8_gemv_down",
            "weighted_reduce",
        }.issubset(compiled)
        assert "trellis_w8a8_gemv_up_swiglu" not in compiled
        assert "trellis_w8a8_gemv_down_fused" not in compiled
        for proj_key in ("trellis_w8a8_gemv_up", "trellis_w8a8_gemv_down"):
            _assert_sm12x_trellis_w8a8_gemv_ptx(compiled[proj_key])
            ptx = compiled[proj_key].asm["ptx"]
            assert ("griddepcontrol.wait" in ptx) is expect_pdl
            assert ("griddepcontrol.launch_dependents" in ptx) is expect_pdl
        assert ("griddepcontrol.launch_dependents" in compiled["bucket"].asm["ptx"]) is expect_pdl
        assert ("griddepcontrol.wait" in compiled["int8_activate_quant"].asm["ptx"]) is expect_pdl
        assert ("griddepcontrol.wait" in compiled["weighted_reduce"].asm["ptx"]) is expect_pdl


@pytest.mark.parametrize("arch", [80, 89, 120])
def test_nvidia_bs256_bm4_down_split_load_occupancy_and_splitk_v2(arch: int) -> None:
    """Verify bs=256 dynamic bm=4 down_proj uses u32.cs (<=128r) and short-K bpr<=2 uses v2.u32."""
    gt = GPUTarget("cuda", arch, 32)
    # Dynamic-loop bpr=4: non-Split-K bm=4 down_proj splits pair loads into u32.cs (<=128r),
    # while up_proj, bm=2, and Split-K stay on full 64-bit v2.u32.
    for rows in (2, 4):
        compiled = _compile_nvidia_and_assert_clean(
            gt,
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            num_slots=32,
            hidden_size=1024,
            intermediate_size=1024,
            group_size=64,
            block_size=256,
        )
        up_ptx = compiled["trellis_w8a8_gemv_up"].asm["ptx"]
        dn_ptx = compiled["trellis_w8a8_gemv_down"].asm["ptx"]
        assert "ld.global.cs.v2.u32" in up_ptx
        assert "ld.global.cs.u32" not in up_ptx
        assert "ld.global.cs.v2.u32" in dn_ptx
        assert ("ld.global.cs.u32" in dn_ptx) is (rows == 4)
        if rows == 4:
            dn_regs = register_count(compiled["trellis_w8a8_gemv_down"])
            if dn_regs is not None:
                assert dn_regs <= 128, f"SM{arch} m4_dn_4r reg cliff: {dn_regs}r"

    # Short-K bpr in {1, 2} (bs=256 and bs=128): unrolled static_bpr stays <=48r/<=64r (0B
    # spills, 0 SMEM) and keeps full 64-bit v2.u32 loads without split u32.cs.
    short_k_cases = (
        (
            (256, 1, 48, 2),
            (256, 1, 48, 4),
            (256, 2, 64, 2),
            (256, 2, 64, 4),
            (128, 1, 48, 4),
            (128, 2, 48, 4),
        )
        if arch == 120
        else ((256, 1, 48, 4), (256, 2, 64, 4), (128, 2, 48, 2))
    )
    for bs, bpr, max_regs, rows in short_k_cases:
        compiled_sk_bpr = _compile_nvidia_and_assert_clean(
            gt,
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            num_slots=32,
            hidden_size=max(512, bs * bpr),
            intermediate_size=bs * bpr,
            group_size=64,
            block_size=bs,
        )
        dn_k = compiled_sk_bpr["trellis_w8a8_gemv_down"]
        assert dn_k.metadata.shared == 0
        if bs == 256:
            dn_ptx = dn_k.asm["ptx"]
            assert "ld.global.cs.v2.u32" in dn_ptx
            assert "ld.global.cs.u32" not in dn_ptx
        dn_regs = register_count(dn_k)
        if dn_regs is not None:
            assert dn_regs <= max_regs, (
                f"SM{arch} bs={bs} bpr={bpr} rows={rows} reg cap: {dn_regs}r > {max_regs}r"
            )

    compiled_sk = _compile_nvidia_and_assert_clean(
        gt,
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=4,
        top_k=4,
        num_slots=32,
        hidden_size=1024,
        intermediate_size=1024,
        group_size=64,
        block_size=256,
        split_k=2,
    )
    sk_dn_ptx = compiled_sk["trellis_w8a8_gemv_down"].asm["ptx"]
    assert "ld.global.cs.v2.u32" in sk_dn_ptx
    assert "ld.global.cs.u32" not in sk_dn_ptx
    sk_dn_regs = register_count(compiled_sk["trellis_w8a8_gemv_down"])
    if sk_dn_regs is not None:
        assert sk_dn_regs <= 128, f"SM{arch} m4_dn_4r splitk reg cliff: {sk_dn_regs}r"


def _expected_fused_down_plan(arch: int, bs: int, top_k: int) -> tuple[bool, int, int | None]:
    rem = top_k % 4
    if bs == 64:
        return (False, 2, None) if top_k == 2 else (True, 0, None)
    if rem in (1, 2):
        has_full = top_k >= 4
        if arch == 80 and bs == 256 and has_full:
            return has_full, rem, 128
        return has_full, rem, None
    return True, 0, (128 if (arch == 80 and bs == 256) else None)


def test_nvidia_m1_fused_down_tail_coop_schedule_policy() -> None:
    """Verify M=1 fused-down cooperative-tail policy across SM80-SM121."""
    select_sched = moe_triton._policy._nvidia_policy.select_trellis_w8a8_gemv_schedule
    from_compiler = moe_triton.AcceleratorTarget.from_compiler_target

    for arch in (80, 86, 89, 120, 121):
        target = from_compiler(GPUTarget("cuda", arch, 32))
        for bs in (64, 128, 256):
            for tk in (2, 3, 6, 8, 9):
                sched = select_sched(
                    target,
                    batched=False,
                    num_pairs=tk,
                    expected_slots=max(8, tk),
                    logical_dtype=torch.bfloat16,
                    out_features=512,
                    in_features=512,
                    block_size=bs,
                    rows=1,
                    is_down=True,
                )
                assert sched is not None
                exp_hf, exp_tm, exp_mr = _expected_fused_down_plan(arch, bs, tk)
                assert sched.fused_down_has_full is exp_hf
                assert sched.fused_down_tail_mode == exp_tm
                assert sched.fused_down_maxnreg == exp_mr


@pytest.mark.parametrize("arch", [80, 89, 120])
@pytest.mark.parametrize("bs", [64, 128, 256])
def test_nvidia_m1_fused_down_tail_coop_schedule_and_offline_zero_spills(
    arch: int, bs: int
) -> None:
    """Verify M=1 fused-down cooperative-tail zero-spill offline builds on primary NVIDIA ISAs."""
    gt = GPUTarget("cuda", arch, 32)
    cases = (
        ((2, False, False), (6, False, False), (6, True, True), (9, True, True))
        if arch == 120
        else ((2, False, False), (6, True, True), (9, False, False))
    )
    for tail_top_k, has_slot_map, accumulate in cases:
        spills_dn, dn_compiler = capture_cuda_spill_stores()
        compiled = moe_triton.compile_moe_kernels(
            gt,
            compiler=dn_compiler,
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=1,
            top_k=tail_top_k,
            num_slots=16,
            hidden_size=512,
            intermediate_size=512,
            group_size=64,
            block_size=bs,
            has_slot_map=has_slot_map,
            accumulate=accumulate,
        )
        assert "trellis_w8a8_gemv_down_fused" in compiled
        dn_kernel = compiled["trellis_w8a8_gemv_down_fused"]
        assert dn_kernel.asm.get("cubin")
        assert spills_dn[dn_kernel.hash] == 0
        _assert_sm12x_trellis_w8a8_down_fused_ptx(dn_kernel)
        if bs == 256:
            for kernel in compiled.values():
                assert spills_dn[kernel.hash] == 0


@pytest.mark.gpu
@pytest.mark.skipif(not _INT8_MOE_GPU_AVAILABLE, reason="requires supported W8A8 MoE GPU")
def test_gpu_trellis_var1d_aligned_and_batched_single_warp() -> None:
    torch.manual_seed(1450)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hidden, inter = 512, 512

    # Cover 4B-aligned 1-D slots across <=4 bpw and mixed <=6 bpw rates and odd slot counts.
    for num_slots, bpw in (
        (32, 4.0),
        (32, 5.0),
        (19, 5.0),
    ):
        weights = _make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            up_block_size=256,
            down_block_size=256,
            code_bits=bpw,
            dtype=dtype,
            device=device,
            seed=1451 + num_slots + int(bpw * 10),
        )
        for rows in (1, 4):
            top_k = 4
            x = torch.randn((rows, hidden), device=device, dtype=dtype)
            ids = torch.stack(
                [
                    torch.tensor([(r * 3 + k) % num_slots for k in range(top_k)], device=device)
                    for r in range(rows)
                ]
            ).to(torch.int64)
            wts = torch.softmax(
                torch.randn((rows, top_k), device=device, dtype=torch.float32), dim=-1
            ).to(dtype)
            prepared = _prep_moe(x, weights)
            out = _call_moe(prepared, weights, ids, wts)
            ref = _reference_for_weights(x, weights, ids, wts).to(device)
            _assert_matches_reference(out, ref, weight_format="convrot_trellis", dtype=dtype)

    # Verify torch.compile(fullgraph=True, dynamic=True) and CUDA graph replay on sparse M=4,
    # and confirm the SM80+ Gluon W8A8 GEMV runs without a separate fill kernel before bucketing.
    weights_graph = _make_trellis_moe_weights(
        32,
        hidden,
        inter,
        group_size=64,
        up_block_size=256,
        down_block_size=256,
        code_bits=4.0,
        dtype=dtype,
        device=device,
        seed=1460,
    )
    x4 = torch.randn((4, hidden), device=device, dtype=dtype)
    ids4 = torch.stack([torch.randperm(32, device=device)[:4] for _ in range(4)]).to(torch.int64)
    wts4 = torch.full((4, 4), 0.25, device=device, dtype=dtype)
    prep4 = _prep_moe(x4, weights_graph)
    ref4 = _reference_for_weights(x4, weights_graph, ids4, wts4).to(device)

    compiled_fn = torch.compile(
        lambda a, i, w: _call_moe(a, weights_graph, i, w),
        fullgraph=True,
        dynamic=True,
    )
    out_compiled = compiled_fn(x4, ids4, wts4)
    _assert_matches_reference(out_compiled, ref4, weight_format="convrot_trellis", dtype=dtype)

    out_graph = torch.empty_like(x4)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _call_moe(prep4, weights_graph, ids4, wts4, out=out_graph)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call_moe(prep4, weights_graph, ids4, wts4, out=out_graph)
    out_graph.zero_()
    graph.replay()
    torch.cuda.synchronize()
    _assert_matches_reference(out_graph, ref4, weight_format="convrot_trellis", dtype=dtype)

    if sm80_plus_available():
        _, launches = _record_triton_launches(
            lambda: _call_moe(prep4, weights_graph, ids4, wts4, out=out_graph)
        )
        assert launches == [
            "moe_bucket_tokens_kernel",
            "trellis_moe_dp4a_w8a8_gemv_kernel",
            "int8_moe_activate_quant_kernel",
            "trellis_moe_dp4a_w8a8_gemv_kernel",
            "moe_m1_weighted_reduce_kernel",
        ]


@pytest.mark.gpu
@pytest.mark.skipif(not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires MoE GPU target")
def test_gpu_moe_bucket_tokens_inline_neg_one_init_prepoisoned() -> None:
    torch.manual_seed(1470)
    device = torch.device("cuda")
    bucket_kernel = moe_triton.moe_bucket_tokens_kernel
    max_bucket_tiles = moe_triton._schedule.max_bucket_tiles

    for block_m in (2, 4, 8, 16):
        for num_pairs, num_slots, mode in (
            (1, 8, "all_miss"),
            (7, 4, "mixed"),
            (32, 256, "mixed"),
            (33, 5, "overflow"),
            (256, 16, "mixed"),
            (32, 1, "single_slot"),
        ):
            if mode == "all_miss":
                topk = torch.full((num_pairs,), -1, device=device, dtype=torch.int64)
            elif mode == "single_slot":
                topk = torch.zeros((num_pairs,), device=device, dtype=torch.int64)
            else:
                topk = torch.randint(
                    -2, num_slots + 2, (num_pairs,), device=device, dtype=torch.int64
                )
            max_tiles = max_bucket_tiles(num_pairs, num_slots, block_m)
            block_p = triton.next_power_of_2(max(16, num_pairs))
            # Pre-poison outputs to prove inline -1 initialization leaves zero stale entries.
            tile_slots = torch.full((max_tiles,), 777_777, device=device, dtype=torch.int32)
            tile_pair_ids = torch.full(
                (max_tiles, block_m), 999_999, device=device, dtype=torch.int32
            )
            bucket_kernel[(1,)](
                topk,
                None,
                tile_slots,
                tile_pair_ids,
                num_slots,
                num_slots,
                num_pairs,
                max_tiles,
                block_p=block_p,
                block_m=block_m,
                has_slot_map=False,
                num_warps=moe_triton._schedule.select_bucket_num_warps(block_p),
            )

            by_slot: dict[int, list[int]] = {}
            for pair_idx, slot_val in enumerate(topk.tolist()):
                if 0 <= slot_val < num_slots:
                    by_slot.setdefault(slot_val, []).append(pair_idx)
            exp_slots = [-1] * max_tiles
            exp_pairs = [[-1] * block_m for _ in range(max_tiles)]
            tile_idx = 0
            for slot_val in sorted(by_slot):
                pairs = by_slot[slot_val]
                for start in range(0, len(pairs), block_m):
                    exp_slots[tile_idx] = slot_val
                    for lane, pair_idx in enumerate(pairs[start : start + block_m]):
                        exp_pairs[tile_idx][lane] = pair_idx
                    tile_idx += 1
            assert tile_slots.tolist() == exp_slots
            assert tile_pair_ids.tolist() == exp_pairs


@pytest.mark.parametrize("arch", [80, 89, 120])
def test_nvidia_trellis_midbatch_avgm_dispatch_and_offline_zero_spills(arch: int) -> None:
    use_batched = moe_triton._policy._nvidia_policy.use_trellis_w8a8_batched_decode
    if arch == 120:
        assert not use_batched(
            rows=1, top_k=8, expected_slots=256, up_block_size=256, down_block_size=256
        )
        assert use_batched(
            rows=16, top_k=2, expected_slots=16, up_block_size=256, down_block_size=256
        )
        assert not use_batched(
            rows=16, top_k=8, expected_slots=4, up_block_size=256, down_block_size=256
        )
        assert use_batched(rows=16, top_k=8, expected_slots=4, up_block_size=32, down_block_size=32)
        assert not use_batched(
            rows=2, top_k=513, expected_slots=1024, up_block_size=256, down_block_size=256
        )
        for bs in (64, 128, 256):
            assert use_batched(
                rows=24, top_k=8, expected_slots=256, up_block_size=bs, down_block_size=bs
            )
            assert use_batched(
                rows=32, top_k=8, expected_slots=256, up_block_size=bs, down_block_size=bs
            )
            assert not use_batched(
                rows=33, top_k=8, expected_slots=256, up_block_size=bs, down_block_size=bs
            )
        assert not use_batched(
            rows=200, top_k=8, expected_slots=2048, up_block_size=256, down_block_size=256
        )

    gemv_keys = {"trellis_w8a8_gemv_up", "trellis_w8a8_gemv_down", "bucket"}
    gluon_keys = {"trellis_gluon_w8a8_up", "trellis_gluon_w8a8_down"}
    gt = GPUTarget("cuda", arch, 32)
    for rows, num_slots in ((24, 256), (16, 64)):
        compiled = _compile_nvidia_and_assert_clean(
            gt,
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=8,
            num_slots=num_slots,
            hidden_size=512,
            intermediate_size=512,
            group_size=64,
            block_size=256,
        )
        assert gemv_keys.issubset(compiled)
        assert gluon_keys.isdisjoint(compiled)
    for rows, hint in ((32, 0), (16, 16)):
        compiled_pf = _compile_nvidia_and_assert_clean(
            gt,
            check_int8_mma=True,
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=8,
            num_slots=128,
            active_slots_hint=hint,
            hidden_size=512,
            intermediate_size=512,
            group_size=64,
            block_size=256,
        )
        assert gluon_keys.issubset(compiled_pf)
        assert {"trellis_w8a8_gemv_up", "trellis_w8a8_gemv_down"}.isdisjoint(compiled_pf)


def _assert_trellis_cuda_graph_replay(
    weights: _MoEFixture,
    w_i8: _MoEFixture,
    x_buf: torch.Tensor,
    ids_buf: torch.Tensor,
    wts_buf: torch.Tensor,
) -> None:
    out_g = torch.empty_like(x_buf)
    prep = _prep_moe(x_buf, weights)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _call_moe(prep, weights, ids_buf, wts_buf, out=out_g)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call_moe(prep, weights, ids_buf, wts_buf, out=out_g)
    x_buf.copy_(torch.randn_like(x_buf) * 0.25)
    prep_new = _prep_moe(x_buf, weights)
    prep.data.copy_(prep_new.data)
    assert prep.scale is not None
    assert prep_new.scale is not None
    prep.scale.copy_(prep_new.scale)
    out_g.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, _call_moe(x_buf, w_i8, ids_buf, wts_buf))


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm80_trellis_midbatch_avgm_dispatch_parity_compile_and_cudagraph() -> None:
    torch.manual_seed(1480)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_slots, hidden, inter, top_k = 64, 256, 256, 3
    weights = _make_trellis_moe_weights(
        num_slots,
        hidden,
        inter,
        group_size=64,
        up_block_size=256,
        down_block_size=256,
        code_bits=4.5,
        dtype=dtype,
        device=device,
        seed=1481,
    )
    w_i8 = _decode_trellis_moe_weights_to_int8(weights)

    def _make_batch(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.randn((rows, hidden), device=device, dtype=dtype) * 0.25
        ids = torch.stack(
            [torch.randperm(num_slots, device=device)[:top_k] for _ in range(rows)]
        ).to(torch.int64)
        wts = torch.softmax(torch.randn((rows, top_k), device=device, dtype=torch.float32), dim=-1)
        return x, ids, wts.to(dtype)

    # rows=20 -> pairs=60 <= 64 stays on bucketed dp4a GEMV and matches INT8 bit-exact.
    x20, ids20, wts20 = _make_batch(20)
    out20, launches20 = _record_triton_launches(lambda: _call_moe(x20, weights, ids20, wts20))
    assert "moe_bucket_tokens_kernel" in launches20
    assert sum("trellis_moe_dp4a_w8a8_gemv_kernel" in name for name in launches20) == 2
    assert not any("trellis_moe_gluon_w8a8_kernel" in name for name in launches20)
    assert torch.equal(out20, _call_moe(x20, w_i8, ids20, wts20))

    # active_slots_hint=8 raises avg_m to 7.5 -> routes to Gluon prefill while staying bit-exact.
    out20_hint, launches20_hint = _record_triton_launches(
        lambda: _call_moe(x20, weights, ids20, wts20, active_slots_hint=8)
    )
    assert sum("trellis_moe_gluon_w8a8_kernel" in name for name in launches20_hint) == 2
    assert not any("trellis_moe_dp4a_w8a8_gemv_kernel" in name for name in launches20_hint)
    assert torch.equal(out20_hint, out20)

    # rows=24 -> pairs=72 > 64 switches to Gluon prefill and matches INT8 bit-exact.
    x24, ids24, wts24 = _make_batch(24)
    out24, launches24 = _record_triton_launches(lambda: _call_moe(x24, weights, ids24, wts24))
    assert sum("trellis_moe_gluon_w8a8_kernel" in name for name in launches24) == 2
    assert not any("trellis_moe_dp4a_w8a8_gemv_kernel" in name for name in launches24)
    assert torch.equal(out24, _call_moe(x24, w_i8, ids24, wts24))

    # Dynamic torch.compile(fullgraph=True, dynamic=True) stays single-frame across M=5..36.
    def _run(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        return _call_moe(inp, weights, r_ids, r_wts)

    torch._dynamo.reset()
    counter = CompileCounter()
    counted = torch.compile(_run, fullgraph=True, dynamic=True, backend=counter)
    with torch.inference_mode():
        for rows in (5, 12, 20, 24, 36):
            counted(*_make_batch(rows))
    assert counter.frame_count == 1

    torch._dynamo.reset()
    compiled = torch.compile(_run, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        assert torch.equal(compiled(x20, ids20, wts20), out20)
        assert torch.equal(compiled(x24, ids24, wts24), out24)

    _assert_trellis_cuda_graph_replay(weights, w_i8, x20, ids20, wts20)


@pytest.mark.parametrize("target", _NVIDIA_TARGETS)
def test_offline_nvidia_int8_dp4a_gemv_matrix_and_exclusions(target: GPUTarget) -> None:
    """Verify SM80-SM121 ConvRot INT8 dp4a GEMV compiles spill-free with 128-bit loads."""
    # 1. M=1 fused down + Split-K, bm=4 batched, and bm=8 sparse mid-batch prefill (incl. 1024p).
    for rows, top_k, num_slots, split_k, accumulate, hidden, inter in (
        (1, 8, 128, 1, False, 4096, 1536),
        (1, 8, 128, 1, True, 2048, 768),
        (1, 8, 128, 2, False, 4096, 768),
        (4, 8, 128, 1, False, 4096, 1536),
        (64, 8, 128, 1, False, 4096, 1536),
        (128, 8, 256, 1, True, 4096, 1536),
    ):
        compiled = _compile_nvidia_and_assert_clean(
            target,
            check_int8_mma=True,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=top_k,
            num_slots=num_slots,
            hidden_size=hidden,
            intermediate_size=inter,
            group_size=64,
            split_k=split_k,
            accumulate=accumulate,
        )
        assert "int8_gemv_up" in compiled
        assert ".v4.b32" in compiled["int8_gemv_up"].asm["ptx"]
        if rows == 1 and split_k == 1:
            assert "int8_gemv_down_fused" in compiled
            assert "int8_gemv_down" not in compiled
            assert ".v4.b32" in compiled["int8_gemv_down_fused"].asm["ptx"]
        else:
            assert "int8_gemv_down" in compiled
            assert "int8_gemv_down_fused" not in compiled
            assert ".v4.b32" in compiled["int8_gemv_down"].asm["ptx"]
        if rows > 1:
            assert "bucket" in compiled
        assert {"int8_activate_quant", "weighted_reduce"}.issubset(compiled)

    # 2. Narrow vector widths (vec_u32=1, 2, 4) compile spill-free.
    for hidden, inter, group_size, expect_vec in (
        (512, 512, 64, ".v4.b32"),
        (256, 256, 64, ".v2.b32"),
        (144, 112, 16, None),
    ):
        narrow = _compile_nvidia_and_assert_clean(
            target,
            weight_format="convrot_int8",
            logical_dtype=torch.float16,
            rows=1,
            top_k=4,
            num_slots=16,
            hidden_size=hidden,
            intermediate_size=inter,
            group_size=group_size,
        )
        assert {"int8_gemv_up", "int8_gemv_down_fused"}.issubset(narrow)
        if expect_vec is not None:
            assert expect_vec in narrow["int8_gemv_up"].asm["ptx"]
            assert expect_vec in narrow["int8_gemv_down_fused"].asm["ptx"]

    # 3. Exclusions: avg_m > 4 (batched or prefill) and num_pairs > 1024 route to grouped GEMM
    #    with distinct tile hashes across the 16 / 32 / 64 avg_m prefill tiers.
    tier_hashes: list[str] = []
    for rows, top_k, num_slots in (
        (8, 2, 1),
        (32, 2, 4),
        (128, 8, 128),
        (256, 8, 64),
        (512, 8, 64),
    ):
        excluded = _compile_nvidia_and_assert_clean(
            target,
            check_int8_mma=True,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=top_k,
            num_slots=num_slots,
            hidden_size=512,
            intermediate_size=512,
            group_size=64,
        )
        assert not any(k.startswith("int8_gemv") for k in excluded)
        assert {"int8_grouped_up", "int8_grouped_down"}.issubset(excluded)
        if rows in (8, 256, 512):
            tier_hashes.append(excluded["int8_grouped_up"].hash)
    assert len(set(tier_hashes)) == 3


def _assert_nvidia_dp4a_strided_slabs(w_base: _MoEFixture, x_m1: torch.Tensor) -> None:
    """Verify outer-strided weight slabs across vec_u32=4, 2, and 1 match contiguous weights."""
    device = x_m1.device
    ids_hit = torch.tensor([[0, 2]], device=device, dtype=torch.int64)
    wts_hit = torch.tensor([[0.6, 0.4]], device=device, dtype=torch.bfloat16)
    expected = _call_moe(x_m1, w_base, ids_hit, wts_hit)
    up_raw = w_base.gate_up_qdata
    dn_raw = w_base.down_qdata
    for pad_elems in (16, 8, 4):
        up_buf = torch.empty(
            (4, up_raw.shape[1] * up_raw.shape[2] + pad_elems), device=device, dtype=torch.int8
        )
        dn_buf = torch.empty(
            (4, dn_raw.shape[1] * dn_raw.shape[2] + pad_elems), device=device, dtype=torch.int8
        )
        up_slab = up_buf[:, : up_raw.shape[1] * up_raw.shape[2]].view_as(up_raw)
        dn_slab = dn_buf[:, : dn_raw.shape[1] * dn_raw.shape[2]].view_as(dn_raw)
        up_slab.copy_(up_raw)
        dn_slab.copy_(dn_raw)
        w_strided = _MoEFixture.from_quantized(
            up_slab,
            w_base.gate_up_scale,
            dn_slab,
            w_base.down_scale,
            logical_dtype=torch.bfloat16,
            group_size=64,
            activation_fn="swiglu",
        )
        out_s, s_launches = _record_triton_launches(
            lambda w_s=w_strided: _call_moe(x_m1, w_s, ids_hit, wts_hit)
        )
        assert "int8_moe_gemv_kernel" in s_launches
        assert "int8_moe_down_fused_kernel" in s_launches
        assert torch.equal(out_s, expected)

    # Unaligned slot stride (stride(0) % 4 != 0) falls back cleanly to grouped GEMM.
    up_unaligned_buf = torch.empty(
        (4, up_raw.shape[1] * up_raw.shape[2] + 1), device=device, dtype=torch.int8
    )
    up_unaligned = up_unaligned_buf[:, : up_raw.shape[1] * up_raw.shape[2]].view_as(up_raw)
    up_unaligned.copy_(up_raw)
    w_unaligned = _MoEFixture.from_quantized(
        up_unaligned,
        w_base.gate_up_scale,
        w_base.down_qdata,
        w_base.down_scale,
        logical_dtype=torch.bfloat16,
        group_size=64,
        activation_fn="swiglu",
    )
    out_u, u_launches = _record_triton_launches(
        lambda: _call_moe(x_m1, w_unaligned, ids_hit, wts_hit)
    )
    assert u_launches.count("int8_moe_grouped_gemm_kernel") == 2
    assert "int8_moe_gemv_kernel" not in u_launches
    _assert_matches_reference(
        out_u,
        _reference_for_weights(x_m1, w_unaligned, ids_hit, wts_hit),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_nvidia_int8_dp4a_gemv_tails_misses_and_slabs() -> None:
    """Exercise NVIDIA SM80+ INT8 dp4a GEMV tails, dtypes, misses, slabs, and down Split-K."""
    device = torch.device("cuda")
    torch.manual_seed(1501)

    for idx, (hidden, inter, group_size, dtype) in enumerate(
        (
            (2048, 768, 64, torch.bfloat16),
            (512, 512, 64, torch.float16),
            (256, 256, 64, torch.float32),
            (272, 272, 16, torch.bfloat16),
            (144, 112, 16, torch.bfloat16),
        )
    ):
        w = _make_moe_weights(
            4,
            hidden,
            inter,
            weight_format="convrot_int8",
            group_size=group_size,
            dtype=dtype,
            device=device,
            seed=1510 + idx,
        )
        for rows in (1, 4, 8):
            x = torch.randn((rows, hidden), device=device, dtype=dtype) * 0.25
            ids = torch.randint(0, 4, (rows, 2), device=device, dtype=torch.int64)
            wts = (torch.rand((rows, 2), device=device, dtype=dtype) + 0.1).to(dtype)
            actual, launches = _record_triton_launches(
                lambda x=x, w=w, ids=ids, wts=wts: _call_moe(x, w, ids, wts)
            )
            assert "int8_moe_gemv_kernel" in launches
            if rows == 1:
                assert "int8_moe_down_fused_kernel" in launches
            else:
                assert launches.count("int8_moe_gemv_kernel") == 2
            _assert_matches_reference(
                actual,
                _reference_for_weights(x, w, ids, wts),
                weight_format="convrot_int8",
                dtype=dtype,
            )

    # M=1 fused down: all-miss -0.0 preservation, NaN router weights on miss, non-contig out.
    w_miss = _make_moe_weights(
        4,
        256,
        768,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device=device,
        seed=1530,
    )
    x_m1 = torch.randn((1, 256), device=device, dtype=torch.bfloat16) * 0.25
    slot_map = torch.tensor([2, -1, 0, -1], device=device, dtype=torch.int64)
    backing = torch.full((1, 272), float("nan"), device=device, dtype=torch.bfloat16)
    out_view = backing[:, :256]
    out_view.fill_(-0.0)
    ids_all_miss = torch.tensor([[1, 3, -1, 99]], device=device, dtype=torch.int64)
    wts_nan = torch.full((1, 4), float("nan"), device=device, dtype=torch.bfloat16)
    _, miss_launches = _record_triton_launches(
        lambda: _call_moe(
            x_m1,
            w_miss,
            ids_all_miss,
            wts_nan,
            expert_to_slot=slot_map,
            out=out_view,
            accumulate=True,
        )
    )
    assert "int8_moe_down_fused_kernel" in miss_launches
    assert torch.signbit(out_view).all()
    assert (out_view == 0).all()
    assert torch.isnan(backing[:, 256:]).all()

    ids_partial = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int64)
    wts_partial = torch.tensor(
        [[0.6, float("nan"), 0.4, float("nan")]], device=device, dtype=torch.bfloat16
    )
    out_part = backing[:, :256]
    out_part.fill_(0.5)
    expected_part = _reference_for_weights(
        x_m1,
        w_miss,
        ids_partial,
        wts_partial,
        expert_to_slot=slot_map,
        out=out_part.clone(),
        accumulate=True,
    )
    _call_moe(
        x_m1,
        w_miss,
        ids_partial,
        wts_partial,
        expert_to_slot=slot_map,
        out=out_part,
        accumulate=True,
    )
    assert torch.isnan(backing[:, 256:]).all()
    _assert_matches_reference(
        out_part, expected_part, weight_format="convrot_int8", dtype=torch.bfloat16
    )
    _assert_nvidia_dp4a_strided_slabs(w_miss, x_m1)


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_nvidia_int8_dp4a_gemv_regimes_splitk_and_compile() -> None:
    """Verify down Split-K, sparse prefill vs Tensor-Core cutoff, and dynamic torch.compile."""
    device = torch.device("cuda")
    torch.manual_seed(1535)

    # 1. Down-projection Split-K (H=64 -> dn_n_tiles=16; I=16384 -> weight_bytes=1 MiB).
    if torch.cuda.get_device_properties(0).multi_processor_count >= 16:
        w_dn_sk = _make_moe_weights(
            2,
            64,
            16384,
            weight_format="convrot_int8",
            group_size=64,
            dtype=torch.bfloat16,
            device=device,
            seed=1535,
        )
        x_dn_sk = torch.randn((1, 64), device=device, dtype=torch.bfloat16) * 0.25
        ids_dn = torch.tensor([[0, 1]], device=device, dtype=torch.int64)
        wts_dn = torch.tensor([[0.6, 0.4]], device=device, dtype=torch.bfloat16)
        out_dn_sk, dn_sk_launches = _record_triton_launches(
            lambda: _call_moe(x_dn_sk, w_dn_sk, ids_dn, wts_dn, active_slots_hint=1)
        )
        assert dn_sk_launches.count("int8_moe_gemv_kernel") == 2
        assert "int8_moe_down_fused_kernel" not in dn_sk_launches
        assert "moe_m1_weighted_reduce_kernel" in dn_sk_launches
        _assert_matches_reference(
            out_dn_sk,
            _reference_for_weights(x_dn_sk, w_dn_sk, ids_dn, wts_dn),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )

    # 2. Sparse mid-batch prefill (avg_m<=4 -> dp4a bm=8) vs dense (avg_m>=8 -> grouped GEMM)
    #    and single-frame torch.compile(fullgraph=True, dynamic=True) across all regimes.
    w_reg = _make_moe_weights(
        16,
        512,
        768,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device=device,
        seed=1540,
    )

    def _make_reg_batch(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.randn((rows, 512), device=device, dtype=torch.bfloat16) * 0.25
        ids = (torch.arange(rows * 2, device=device, dtype=torch.int64) % 16).view(rows, 2)
        wts = torch.full((rows, 2), 0.5, device=device, dtype=torch.bfloat16)
        return x, ids, wts

    batches = {rows: _make_reg_batch(rows) for rows in (1, 4, 16, 32, 64, 128, 256, 512)}
    eager_outs: dict[int, torch.Tensor] = {}
    for rows, (xb, idsb, wtsb) in batches.items():
        out_b, launches_b = _record_triton_launches(
            lambda xb=xb, idsb=idsb, wtsb=wtsb: _call_moe(xb, w_reg, idsb, wtsb)
        )
        eager_outs[rows] = out_b
        if rows == 1:
            assert "int8_moe_gemv_kernel" in launches_b
            assert "int8_moe_down_fused_kernel" in launches_b
        elif rows <= 32:
            assert launches_b.count("int8_moe_gemv_kernel") == 2
            assert "int8_moe_grouped_gemm_kernel" not in launches_b
        else:
            assert launches_b.count("int8_moe_grouped_gemm_kernel") == 2
            assert "int8_moe_gemv_kernel" not in launches_b
        _assert_matches_reference(
            out_b,
            _reference_for_weights(xb, w_reg, idsb, wtsb),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )

    # 3. Verify FP16 and FP32 dense-tier (64x128x128) prefill parity with hoisted input_scale.
    for extra_dtype in (torch.float16, torch.float32):
        w_extra = _make_moe_weights(
            4,
            256,
            256,
            weight_format="convrot_int8",
            group_size=64,
            dtype=extra_dtype,
            device=device,
            seed=1550 + extra_dtype.itemsize,
        )
        x_extra = torch.randn((128, 256), device=device, dtype=extra_dtype) * 0.25
        ids_extra = (torch.arange(256, device=device, dtype=torch.int64) % 4).view(128, 2)
        wts_extra = torch.full((128, 2), 0.5, device=device, dtype=extra_dtype)
        out_extra, extra_launches = _record_triton_launches(
            lambda x_e=x_extra, w_e=w_extra, i_e=ids_extra, wt_e=wts_extra: _call_moe(
                x_e, w_e, i_e, wt_e
            )
        )
        assert extra_launches.count("int8_moe_grouped_gemm_kernel") == 2
        _assert_matches_reference(
            out_extra,
            _reference_for_weights(x_extra, w_extra, ids_extra, wts_extra),
            weight_format="convrot_int8",
            dtype=extra_dtype,
        )

    def _run_reg(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        return _call_moe(inp, w_reg, r_ids, r_wts)

    torch._dynamo.reset()
    counter = CompileCounter()
    counted = torch.compile(_run_reg, fullgraph=True, dynamic=True, backend=counter)
    with torch.inference_mode():
        # Start at rows >= 2 so Dynamo does not 0/1-specialize dim 0.
        for rows in (4, 16, 32, 64, 128, 256, 512):
            counted(*batches[rows])
    assert counter.frame_count == 1

    torch._dynamo.reset()
    compiled_fn = torch.compile(_run_reg, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for rows in (1, 4, 16, 32, 64, 128, 256, 512):
            assert torch.equal(compiled_fn(*batches[rows]), eager_outs[rows])


def test_parameterized_swiglu_moe_validation_reference_and_faketensor() -> None:
    torch.manual_seed(1702)
    # 1) Validation of gate_alpha and up_bias alongside activation_fn and bounds.
    w_base = _make_moe_weights(
        2, 64, 64, weight_format="convrot_int8", group_size=64, activation_fn="swiglu", seed=1702
    )
    w_gelu = _make_moe_weights(
        2, 64, 64, weight_format="convrot_int8", group_size=64, activation_fn="gelu_tanh", seed=1703
    )
    x_val = torch.randn((1, 64), dtype=torch.float32)
    ids_val = torch.tensor([[0]], dtype=torch.int64)
    wts_val = torch.tensor([[1.0]], dtype=torch.float32)
    for w_src, bad_kwargs, match in (
        (w_base, {"gate_alpha": 0.0}, "gate_alpha must be finite and positive"),
        (w_base, {"gate_alpha": -1.702}, "gate_alpha must be finite and positive"),
        (w_base, {"gate_alpha": float("inf")}, "gate_alpha must be finite and positive"),
        (w_base, {"up_bias": float("nan")}, "up_bias must be finite"),
        (w_base, {"up_bias": float("-inf")}, "up_bias must be finite"),
        (w_gelu, {"gate_alpha": 1.702}, "does not accept gate_alpha"),
        (w_gelu, {"up_bias": 1.0}, "does not accept up_bias"),
    ):
        with pytest.raises(ValueError, match=match):
            _call_moe(x_val, replace(w_src, **bad_kwargs), ids_val, wts_val)

    # 2) Reference parity across GPT-OSS, custom, one-sided bounds, and unclamped affine SwiGLU.
    hidden, inter = 6, 8
    x = torch.ones((1, hidden), dtype=torch.float32)
    ids = torch.tensor([[0]], dtype=torch.int64)
    wts = torch.tensor([[1.0]], dtype=torch.float32)
    gate_vals = torch.tensor([-20.0, -7.0, -1.0, 0.0, 1.5, 7.0, 12.0, 25.0], dtype=torch.float32)
    up_vals = torch.tensor([10.0, -12.0, 0.0, 0.0, 2.0, -7.0, 7.0, 15.0], dtype=torch.float32)
    down_hp = torch.eye(hidden, inter, dtype=torch.float32).unsqueeze(0)

    for g_b, u_b, alpha, bias in (
        (7.0, 7.0, 1.702, 1.0),
        (8.0, 5.0, 1.5, 0.5),
        (7.0, None, None, None),
        (None, 7.0, None, None),
        (None, None, 1.702, 1.0),
    ):
        g_c = gate_vals if g_b is None else gate_vals.clamp(max=g_b)
        u_c = up_vals if u_b is None else up_vals.clamp(-u_b, u_b)
        eff_alpha = 1.0 if alpha is None else alpha
        eff_bias = 0.0 if bias is None else bias
        expected_out = (g_c * torch.sigmoid(eff_alpha * g_c) * (u_c + eff_bias))[:hidden].unsqueeze(
            0
        )
        for up_first in (False, True):
            gu_hp = torch.zeros((1, 2 * inter, hidden), dtype=torch.float32)
            gu_hp[0, :inter, 0] = up_vals if up_first else gate_vals
            gu_hp[0, inter:, 0] = gate_vals if up_first else up_vals
            out = moe_reference.moe_ffn_reference(
                x,
                ids,
                wts,
                gu_hp,
                None,
                down_hp,
                None,
                activation_fn="swiglu",
                up_first=up_first,
                gate_bound=g_b,
                up_bound=u_b,
                gate_alpha=alpha,
                up_bias=bias,
            )
            torch.testing.assert_close(out, expected_out, rtol=1e-5, atol=1e-5)

    # 3) FakeTensor tracing across all three MoE formats with parameterized SwiGLU.
    ids_ft = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    x_ft = torch.randn(2, 64, dtype=torch.bfloat16)
    wts_ft = torch.full((2, 2), 0.5, dtype=torch.bfloat16)
    for fmt, gs in (("unquantized", 0), ("convrot_int8", 64), ("convrot_trellis", 64)):
        w = _make_moe_weights(
            2,
            64,
            64,
            weight_format=fmt,
            group_size=gs,
            activation_fn="swiglu",
            gate_bound=7.0,
            up_bound=7.0,
            gate_alpha=1.702,
            up_bias=1.0,
            dtype=torch.bfloat16,
            seed=1705 + gs,
        )
        with FakeTensorMode() as fake_mode:
            fw = replace(
                w,
                gate_up=_to_fake_weight(fake_mode, w.gate_up, device="meta"),
                down=_to_fake_weight(fake_mode, w.down, device="meta"),
            )
            fout = _call_moe(
                fake_mode.from_tensor(x_ft).to("meta"),
                fw,
                fake_mode.from_tensor(ids_ft).to("meta"),
                fake_mode.from_tensor(wts_ft).to("meta"),
            )
            assert fout.shape == (2, 64)
            assert fout.dtype is torch.bfloat16


def test_parameterized_swiglu_moe_compile_hashes_and_offline_targets() -> None:
    # Distinct compile hashes for plain / clamped / clamped+affine, and identical hash reuse
    # across distinct runtime (gate_bound, up_bound, gate_alpha, up_bias) values.
    target_nv = GPUTarget("cuda", 120, 32)
    for fmt, gs, rows, key in (
        ("unquantized", 0, 64, "activate"),
        ("convrot_int8", 64, 1, "int8_activate_quant"),
        ("convrot_int8", 64, 64, "int8_activate_quant"),
        ("convrot_trellis", 64, 64, "int8_activate_quant"),
    ):
        base = {"weight_format": fmt, "group_size": gs, "rows": rows, "top_k": 2}
        c_plain = moe_triton.compile_moe_kernels(target_nv, activation_fn="swiglu", **base)
        c_clamped = moe_triton.compile_moe_kernels(
            target_nv, activation_fn="swiglu", gate_bound=7.0, up_bound=7.0, **base
        )
        c_one_sided = moe_triton.compile_moe_kernels(
            target_nv, activation_fn="swiglu", gate_bound=7.0, **base
        )
        c_gpt_oss = moe_triton.compile_moe_kernels(
            target_nv,
            activation_fn="swiglu",
            gate_bound=7.0,
            up_bound=7.0,
            gate_alpha=1.702,
            up_bias=1.0,
            **base,
        )
        c_custom = moe_triton.compile_moe_kernels(
            target_nv,
            activation_fn="swiglu",
            gate_bound=8.0,
            up_bound=5.0,
            gate_alpha=1.5,
            up_bias=0.5,
            **base,
        )
        assert c_clamped[key].hash == c_one_sided[key].hash
        assert c_gpt_oss[key].hash == c_custom[key].hash
        assert len({c_plain[key].hash, c_clamped[key].hash, c_gpt_oss[key].hash}) == 3

    # Clean zero-spill offline compile on primary NVIDIA SM80/SM89/SM120 and AMD gfx1201.
    gpt_oss_kwargs: dict[str, Any] = {
        "activation_fn": "swiglu",
        "gate_bound": 7.0,
        "up_bound": 7.0,
        "gate_alpha": 1.702,
        "up_bias": 1.0,
    }
    magi2_cases = (
        ("convrot_int8", 64, 1),
        ("convrot_int8", 64, 64),
        ("convrot_trellis", 64, 1),
        ("convrot_trellis", 64, 64),
    )
    for target in _NVIDIA_TARGETS:
        for fmt, gs, rows in magi2_cases:
            _compile_nvidia_and_assert_clean(
                target,
                weight_format=fmt,
                logical_dtype=torch.bfloat16,
                rows=rows,
                top_k=6,
                hidden_size=256,
                intermediate_size=1280,
                group_size=gs,
                up_first=False,
                **gpt_oss_kwargs,
            )
        _compile_nvidia_and_assert_clean(
            target,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=1,
            top_k=2,
            hidden_size=256,
            intermediate_size=130_816,
            group_size=256,
            up_first=True,
            **gpt_oss_kwargs,
        )

    for arch, formats in (("gfx1201", magi2_cases), ("gfx1200", (("convrot_int8", 64, 64),))):
        target = GPUTarget("hip", arch, 32)
        for fmt, gs, rows in formats:
            compiled = moe_triton.compile_moe_kernels(
                target,
                weight_format=fmt,
                logical_dtype=torch.bfloat16,
                rows=rows,
                top_k=6,
                hidden_size=256,
                intermediate_size=1280,
                group_size=gs,
                up_first=False,
                **gpt_oss_kwargs,
            )
            for name, kernel in compiled.items():
                _assert_clean_amd_compile(
                    kernel, arch, check_vgpr_spills=not name.startswith("int8_grouped")
                )


@pytest.mark.gpu
@pytest.mark.skipif(not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires GPU MoE backend")
@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [("unquantized", 0), ("convrot_int8", 64), ("convrot_trellis", 64)],
)
@pytest.mark.parametrize("rows", [1, 4, 64])
@pytest.mark.parametrize("up_first", [False, True])
def test_gpu_parameterized_swiglu_moe_parity_all_formats_and_regimes(
    weight_format: MoEFormat,
    group_size: int,
    rows: int,
    up_first: bool,
) -> None:
    if weight_format == "convrot_int8" and not _INT8_MOE_GPU_AVAILABLE:
        pytest.skip("requires INT8 GPU MoE backend")

    torch.manual_seed(1750 + rows + group_size + int(up_first))
    num_slots, hidden_size, inter_size, top_k = 3, 256, 256, 2
    base_weights = _make_moe_weights(
        num_slots,
        hidden_size,
        inter_size,
        weight_format=weight_format,
        group_size=group_size,
        activation_fn="swiglu",
        up_first=up_first,
        gate_bound=7.0,
        up_bound=7.0,
        gate_alpha=1.702,
        up_bias=1.0,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1760 + rows + int(up_first),
    )
    x = torch.randn((rows, hidden_size), device="cuda", dtype=torch.bfloat16) * 3.0
    ids = torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)
    wts = torch.softmax(torch.randn((rows, top_k), device="cuda"), dim=-1).to(torch.bfloat16)
    trellis_as_int8 = weight_format == "convrot_trellis" and (
        rows >= 17 or _is_rdna4_gpu() or sm80_plus_available()
    )

    def _check(w: _MoEFixture) -> torch.Tensor:
        actual = _call_moe(x, w, ids, wts)
        ref_w = _decode_trellis_moe_weights_to_int8(w) if trellis_as_int8 else w
        ref_fmt: MoEFormat = "convrot_int8" if trellis_as_int8 else weight_format
        _assert_matches_reference(
            actual, _reference_for_weights(x, ref_w, ids, wts), weight_format=ref_fmt, dtype=x.dtype
        )
        return actual

    actual_gpt_oss = _check(base_weights)
    _check(replace(base_weights, gate_bound=7.0, up_bound=None, gate_alpha=None, up_bias=None))
    _check(replace(base_weights, gate_bound=None, up_bound=None, gate_alpha=1.5, up_bias=0.5))

    plain_weights = replace(
        base_weights, gate_bound=None, up_bound=None, gate_alpha=None, up_bias=None
    )
    assert (
        float((actual_gpt_oss.float() - _call_moe(x, plain_weights, ids, wts).float()).abs().max())
        > 0.5
    )

    prep = _prep_moe(x, base_weights)
    torch.testing.assert_close(
        _call_moe(prep, base_weights, ids, wts),
        actual_gpt_oss,
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.gpu
@pytest.mark.skipif(not _INT8_MOE_GPU_AVAILABLE, reason="requires INT8 GPU MoE backend")
def test_gpu_parameterized_swiglu_moe_magi2_shape_compile_opcheck_and_graph() -> None:
    torch.manual_seed(1780)
    # MAGI-2 Preview Multi-Head MoE per-head shape: H=256, I=1280, top_k=6, strided head output.
    w_m2 = _make_moe_weights(
        8,
        256,
        1280,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        up_first=False,
        gate_bound=7.0,
        up_bound=7.0,
        gate_alpha=1.702,
        up_bias=1.0,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1781,
    )

    def _batch(
        num_rows: int, scale: float = 2.5
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.randn((num_rows, 256), device="cuda", dtype=torch.bfloat16) * scale,
            torch.randint(0, 8, (num_rows, 6), device="cuda", dtype=torch.int64),
            torch.softmax(torch.randn((num_rows, 6), device="cuda"), dim=-1).to(torch.bfloat16),
        )

    rows = 48
    x, ids, wts = _batch(rows)
    multihead_out = torch.full((rows, 4, 256), 9.0, device="cuda", dtype=torch.bfloat16)
    head_view = multihead_out[:, 1, :]
    _call_moe(x, w_m2, ids, wts, out=head_view)
    _assert_matches_reference(
        head_view,
        _reference_for_weights(x, w_m2, ids, wts),
        weight_format="convrot_int8",
        dtype=x.dtype,
    )
    assert torch.equal(multihead_out[:, 0, :], torch.full_like(head_view, 9.0))
    assert torch.equal(multihead_out[:, 2:, :], torch.full_like(multihead_out[:, 2:, :], 9.0))

    # Plain _MoEFixture stays at 1 Inductor frame (no SymFloat restart); parameterized SwiGLU
    # stays at 1 Dynamo frame across dynamic rows and traces varying float params without breaks.
    w_plain = replace(w_m2, gate_bound=None, up_bound=None, gate_alpha=None, up_bias=None)
    torch._dynamo.reset()
    plain_counter = CompileCounterWithBackend("inductor")
    compiled_plain = torch.compile(
        lambda inp, inp_ids, inp_wts: _call_moe(inp, w_plain, inp_ids, inp_wts),
        backend=plain_counter,
        fullgraph=True,
        dynamic=True,
    )
    for r in (5, 17):
        xr, ir, wr = _batch(r)
        torch.testing.assert_close(
            compiled_plain(xr, ir, wr), _call_moe(xr, w_plain, ir, wr), rtol=0, atol=0
        )
    assert plain_counter.frame_count == 1

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled_gpu = torch.compile(
        lambda inp, inp_ids, inp_wts: _call_moe(inp, w_m2, inp_ids, inp_wts),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    for r in (5, 17, 48):
        xr, ir, wr = _batch(r)
        _assert_matches_reference(
            compiled_gpu(xr, ir, wr),
            _reference_for_weights(xr, w_m2, ir, wr),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )
    assert counter.frame_count == 1
    torch._dynamo.reset()

    op_mid = (
        w_m2.gate_up_qdata,
        w_m2.gate_up_scale,
        w_m2.down_qdata,
        w_m2.down_scale,
        None,
        None,
        64,
        "swiglu",
        False,
        0,
        None,
        None,
        None,
        None,
        None,
        None,
        0,
        0,
    )
    compiled_params = torch.compile(
        lambda inp, inp_ids, inp_wts, g_b, u_b, alpha, bias: torch.ops.piper_kernels.moe_ffn(
            inp, inp_ids, inp_wts, *op_mid, g_b, u_b, alpha, bias
        ),
        backend="eager",
        fullgraph=True,
        dynamic=True,
    )
    for r, g_b, u_b, alpha, bias in (
        (5, 7.0, 7.0, 1.702, 1.0),
        (17, 8.0, 6.0, 1.5, 0.5),
        (48, 5.5, 9.0, 2.0, -0.25),
    ):
        xr, ir, wr = _batch(r)
        w_cur = replace(w_m2, gate_bound=g_b, up_bound=u_b, gate_alpha=alpha, up_bias=bias)
        _assert_matches_reference(
            compiled_params(xr, ir, wr, g_b, u_b, alpha, bias),
            _reference_for_weights(xr, w_cur, ir, wr),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )
    torch._dynamo.reset()

    # opcheck & CUDA / HIP graph capture and replay.
    x_op, ids_op, wts_op = _batch(4, scale=2.0)
    torch.library.opcheck(
        torch.ops.piper_kernels.moe_ffn, (x_op, ids_op, wts_op, *op_mid, 7.0, 7.0, 1.702, 1.0)
    )

    x_buf, ids_buf, wts_buf = _batch(24)
    out_buf = torch.empty_like(x_buf)
    _call_moe(x_buf, w_m2, ids_buf, wts_buf, out=out_buf)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call_moe(x_buf, w_m2, ids_buf, wts_buf, out=out_buf)
    x_buf.copy_(torch.randn_like(x_buf) * 2.5)
    graph.replay()
    torch.cuda.synchronize()
    _assert_matches_reference(
        out_buf,
        _reference_for_weights(x_buf, w_m2, ids_buf, wts_buf),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )


def test_prefill_chunk_balance_and_rdna4_schedules() -> None:
    sched = moe_triton._schedule
    amd_pol = moe_triton._policy._amd_policy
    gfx1201 = moe_triton.AcceleratorTarget.from_compiler_target(GPUTarget("hip", "gfx1201", 32))

    # Balanced multi-chunk sizing keeps chunk count identical while eliminating tiny tail chunks,
    # driven purely by PREFILL_WORKSPACE_BYTES (no 65,535 pair ceiling).
    assert not hasattr(sched, "PREFILL_MAX_PAIRS")
    bpp_qwen4 = sched.prefill_bytes_per_pair(
        is_int8=True,
        hidden_size=2048,
        intermediate_size=512,
        gate_up_out=1024,
        logical_elem_bytes=2,
    )
    assert sched.select_prefill_chunk_rows(4096, 8, bpp_qwen4) == 4096
    assert sched.select_prefill_chunk_rows(8192, 8, bpp_qwen4) == 4096
    assert sched.select_prefill_chunk_rows(12288, 8, bpp_qwen4) == 6144
    bpp_mc = sched.prefill_bytes_per_pair(
        is_int8=True,
        hidden_size=4096,
        intermediate_size=1024,
        gate_up_out=2048,
        logical_elem_bytes=2,
    )
    assert sched.select_prefill_chunk_rows(600, 64, bpp_mc) == 300
    max_pairs_qwen4 = sched.max_prefill_pairs(bpp_qwen4)
    assert sched.select_prefill_chunk_rows(8, max_pairs_qwen4 + 1, bpp_qwen4) == 1
    assert sched.select_moe_execution_regime(8, max_pairs_qwen4 + 1, bpp_qwen4) == ("m1", 1)

    # Narrow shapes fit >65,535 rows and >65,535 pairs in a single prefill chunk within 512 MiB.
    bpp_narrow = sched.prefill_bytes_per_pair(
        is_int8=True,
        hidden_size=256,
        intermediate_size=256,
        gate_up_out=512,
        logical_elem_bytes=2,
    )
    assert sched.max_prefill_pairs(bpp_narrow) > 65_535
    assert sched.select_moe_execution_regime(70_000, 1, bpp_narrow) == ("prefill", 70_000)
    assert sched.select_moe_execution_regime(35_000, 2, bpp_narrow) == ("prefill", 35_000)
    assert sched.select_prefill_chunk_rows(20_000, 8, 4368) == 10_000

    for rows, top_k, bpp in (
        (500, 8, 8192),
        (10_000, 8, 9000),
        (20_000, 8, 4096),
        (20_000, 8, 12_000),
    ):
        max_pairs_mem = sched.max_prefill_pairs(bpp)
        max_rows = max(1, min(rows, max_pairs_mem // top_k))
        chunk = sched.select_prefill_chunk_rows(rows, top_k, bpp)
        assert 1 <= chunk <= max_rows
        assert sched.cdiv(rows, chunk) == sched.cdiv(rows, max_rows)

    # 2-D tile-grid packing keeps grid_y==1 when workitems fit and spills cleanly above HIP limit.
    assert moe_triton.moe_2d_tile_grid(4, 70_000, num_warps=8, is_amd_hip=True) == (280_000, 1, 1)
    gx_hip, gy_hip, gz_hip = moe_triton.moe_2d_tile_grid(1024, 70_000, num_warps=8, is_amd_hip=True)
    assert gz_hip == 1
    assert gy_hip > 1
    assert gx_hip * 8 * 64 <= 0xFFFF_FFFF

    # RDNA4 prefill uses 2 warps for compact weighted_reduce and narrow activate_quant only.
    assert sched.select_weighted_reduce_num_warps(use_compact_map=True, is_amd_hip=True) == 2
    assert sched.select_weighted_reduce_num_warps(use_compact_map=False, is_amd_hip=True) == 4
    assert sched.select_weighted_reduce_num_warps(use_compact_map=True, is_amd_hip=False) == 4
    assert sched.select_int8_activate_schedule(512, use_compact_map=True, is_amd_hip=True) == (
        True,
        512,
        2,
    )
    assert sched.select_int8_activate_schedule(768, use_compact_map=True, is_amd_hip=True) == (
        True,
        1024,
        2,
    )
    assert sched.select_int8_activate_schedule(2048, use_compact_map=True, is_amd_hip=True) == (
        True,
        2048,
        4,
    )
    assert sched.select_int8_activate_schedule(512, use_compact_map=False, is_amd_hip=True) == (
        True,
        512,
        4,
    )
    assert sched.select_int8_activate_schedule(512, use_compact_map=True, is_amd_hip=False) == (
        True,
        512,
        4,
    )

    # RDNA4 Trellis 3 adaptive tiers (32/128/256) and 2-tier ConvRot INT8 prefill thresholds.
    tier_checks = (
        (8, 32),
        (24, 32),
        (25, 128),
        (48, 128),
        (192, 128),
        (193, 256),
        (512, 256),
    )
    for avg_m, expected_bm in tier_checks:
        g_sched = amd_pol.resolve_trellis_gluon_w8a8_schedule(gfx1201, avg_m=avg_m, block_size=256)
        assert g_sched is not None
        assert g_sched.block_m == expected_bm
    assert amd_pol.resolve_trellis_gluon_w8a8_schedule(gfx1201, avg_m=513, block_size=256) is None
    fb_sched = amd_pol.resolve_trellis_gluon_w8a8_schedule(
        gfx1201, avg_m=16, block_size=256, bucket_block_m=16
    )
    assert fb_sched is not None
    assert fb_sched.block_m == 16
    assert (
        amd_pol.resolve_trellis_gluon_w8a8_schedule(
            gfx1201, avg_m=32, block_size=256, bucket_block_m=64
        )
        is None
    )
    assert (
        amd_pol.select_int8_prefill_schedule(
            gfx1201, chunk_rows=24, top_k=2, num_slots=1, active_slots_hint=0
        ).block_m
        == 16
    )
    assert (
        amd_pol.select_int8_prefill_schedule(
            gfx1201, chunk_rows=32, top_k=2, num_slots=1, active_slots_hint=0
        ).block_m
        == 128
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _INT8_MOE_GPU_AVAILABLE,
    reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
)
def test_gpu_prefill_bucket_scan_large_slots_and_misses() -> None:
    # Exercise multi-iteration bucket scan (> PREFILL_BUCKET_SCAN_BLOCK_S = 1024 slots),
    # mixed hits/misses, and all-miss caller output preservation. Keep rows * top_k >
    # BUCKET_MAX_PAIRS (1024) so NVIDIA stays on prefill bucketing rather than raw INT8 GEMV.
    torch.manual_seed(9880)
    num_slots = 1152
    rows, top_k, hidden, inter = 300, 4, 128, 128
    w = _make_moe_weights(
        num_slots,
        hidden,
        inter,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=9881,
    )
    x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 0.25
    ids = torch.randint(-32, num_slots + 32, (rows, top_k), device="cuda", dtype=torch.int64)
    # Guarantee hits in both the first (< 1024) and second (>= 1024) scan blocks.
    ids[:8, 0] = torch.arange(1100, 1108, device="cuda", dtype=torch.int64)
    ids[8:16, 0] = torch.arange(0, 8, device="cuda", dtype=torch.int64)
    wts = (torch.rand((rows, top_k), device="cuda", dtype=torch.bfloat16) + 0.1).to(torch.bfloat16)

    actual, launches = _record_triton_launches(lambda: _call_moe(x, w, ids, wts))
    assert "moe_prefill_bucket_scan_kernel" in launches
    expected = _reference_for_weights(x, w, ids, wts)
    _assert_matches_reference(actual, expected, weight_format="convrot_int8", dtype=torch.bfloat16)

    all_miss = torch.full((rows, top_k), -1, device="cuda", dtype=torch.int64)
    neg_zero = torch.full_like(x, -0.0)
    _call_moe(x, w, all_miss, wts, out=neg_zero, accumulate=True)
    assert torch.signbit(neg_zero).all()


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_TRELLIS_MOE_GPU_AVAILABLE and _INT8_MOE_GPU_AVAILABLE and _is_rdna4_gpu()),
    reason="requires AMD RDNA4 ROCm GPU with ConvRot INT8 W8A8 support",
)
def test_gpu_rdna4_trellis_adaptive_m_tiles_bit_exact() -> None:
    # Construct skewed per-slot counts so a single launch exercises quarter, half, and full
    # adaptive M-tile branches across all 3 tiers (32, 128, 256) and bs=64/128/256.
    cases = [
        ([4, 16, 18, 34], 256),  # avg_m=18 -> bm=32 (hits <=16 and >16, plus 32+2 tail)
        ([12, 46, 90, 148], 64),  # avg_m=74 -> bm=128 (hits <=32, <=64, >64, plus 128+20 tail)
        ([16, 48, 80, 144], 128),  # avg_m=72 -> bm=128 bs=128 (hits <=32, <=64, >64, 128+16)
        ([20, 96, 200, 564], 256),  # avg_m=220 -> bm=256 (hits <=64, <=128, >128, plus 256+256+52)
    ]
    for idx, (counts, block_size) in enumerate(cases):
        torch.manual_seed(9890 + idx)
        num_slots = len(counts)
        total_pairs = sum(counts)
        rows = total_pairs // 2
        assert total_pairs % 2 == 0
        w = _make_trellis_moe_weights(
            num_slots,
            256,
            256,
            group_size=64,
            dtype=torch.bfloat16,
            device="cuda",
            seed=9895 + idx,
            up_block_size=block_size,
            down_block_size=block_size,
            code_bits=4.5,
        )
        w_i8 = _decode_trellis_moe_weights_to_int8(w)
        flat_ids = torch.cat(
            [torch.full((c,), s, device="cuda", dtype=torch.int64) for s, c in enumerate(counts)]
        )
        perm = torch.randperm(total_pairs, device="cuda")
        ids = flat_ids[perm].view(rows, 2).contiguous()
        x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 0.25
        wts = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(torch.bfloat16)

        actual, launches = _record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts: _call_moe(x, w, ids, wts)
        )
        expected = _call_moe(x, w_i8, ids, wts)
        assert sum("trellis_moe_gluon_w8a8_kernel" in name for name in launches) == 2
        assert torch.equal(actual, expected)
        # Also verify aligned 128-row ConvRot INT8 adaptive M-tiles against CPU reference.
        if idx == 1:
            ref = _reference_for_weights(x, w_i8, ids, wts)
            _assert_matches_reference(
                expected, ref, weight_format="convrot_int8", dtype=torch.bfloat16
            )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_prefill_exceeds_65535_rows_and_pairs() -> None:
    """Verify single-chunk prefill executes cleanly above 65,535 rows and 65,535 routed pairs."""
    torch.manual_seed(9920)
    rows_hi = 70_000
    sample_rows_hi = [0, 1, 32_767, 65_534, 65_535, 65_536, 69_998, 69_999]
    ids_hi = torch.randint(0, 2, (rows_hi, 1), device="cuda", dtype=torch.int64)
    ids_hi[65_536, 0] = -1
    wts_hi = (torch.rand((rows_hi, 1), device="cuda", dtype=torch.bfloat16) + 0.1).to(
        torch.bfloat16
    )

    # rows=70_000, top_k=1 exercises packed 2-D grid in moe_m1_weighted_reduce_kernel (>65,535 rows)
    # and >65,535 pairs in a single chunk for unquantized and ConvRot INT8.
    formats_hi: list[tuple[MoEFormat, int, str]] = [
        ("unquantized", 0, "unquantized_moe_grouped_gemm_kernel"),
    ]
    if _INT8_MOE_GPU_AVAILABLE:
        formats_hi.append(("convrot_int8", 64, "int8_moe_grouped_gemm_kernel"))

    for weight_format, group_size, expected_gemm in formats_hi:
        w = _make_moe_weights(
            2,
            64,
            64,
            weight_format=weight_format,
            group_size=group_size,
            dtype=torch.bfloat16,
            device="cuda",
            seed=9925 + group_size,
        )
        x = torch.randn((rows_hi, 64), device="cuda", dtype=torch.bfloat16) * 0.25
        actual, launches = _record_triton_launches(
            lambda x=x, w=w: _call_moe(x, w, ids_hi, wts_hi, active_slots_hint=2)
        )
        assert launches.count("moe_prefill_bucket_count_kernel") == 1
        assert launches.count("moe_m1_weighted_reduce_kernel") == 1
        assert expected_gemm in launches
        assert torch.all(actual[65_536] == 0)
        ref = _reference_for_weights(
            x[sample_rows_hi], w, ids_hi[sample_rows_hi], wts_hi[sample_rows_hi]
        )
        _assert_matches_reference(
            actual[sample_rows_hi], ref, weight_format=weight_format, dtype=torch.bfloat16
        )
        del w, x, actual

    # rows=35_000, top_k=2 (70,000 pairs) with 140 slots (avg_m=500 <= 512) exercises
    # Trellis Gluon W8A8 prefill in a single chunk on RDNA4 and NVIDIA SM80+.
    if _TRELLIS_MOE_GPU_AVAILABLE and _INT8_MOE_GPU_AVAILABLE:
        rows_tr = 35_000
        num_slots_tr = 140
        sample_rows_tr = [0, 1, 16_384, 32_767, 32_768, 34_998, 34_999]
        w_tr = _make_trellis_moe_weights(
            num_slots_tr,
            64,
            64,
            group_size=64,
            dtype=torch.bfloat16,
            device="cuda",
            seed=9930,
            up_block_size=64,
            down_block_size=64,
            code_bits=4.5,
        )
        w_tr_i8 = _decode_trellis_moe_weights_to_int8(w_tr)
        x_tr = torch.randn((rows_tr, 64), device="cuda", dtype=torch.bfloat16) * 0.25
        ids_tr = torch.randint(0, num_slots_tr, (rows_tr, 2), device="cuda", dtype=torch.int64)
        ids_tr[32_768] = -1
        wts_tr = (torch.rand((rows_tr, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(
            torch.bfloat16
        )
        actual_tr, launches_tr = _record_triton_launches(
            lambda: _call_moe(x_tr, w_tr, ids_tr, wts_tr, active_slots_hint=num_slots_tr)
        )
        expected_tr = _call_moe(x_tr, w_tr_i8, ids_tr, wts_tr, active_slots_hint=num_slots_tr)
        assert launches_tr.count("moe_prefill_bucket_count_kernel") == 1
        assert launches_tr.count("moe_m1_weighted_reduce_kernel") == 1
        if _is_rdna4_gpu() or sm80_plus_available():
            assert sum("trellis_moe_gluon_w8a8_kernel" in name for name in launches_tr) == 2
        assert torch.all(actual_tr[32_768] == 0)
        assert torch.equal(actual_tr, expected_tr)
        ref_tr = _reference_for_weights(
            x_tr[sample_rows_tr], w_tr_i8, ids_tr[sample_rows_tr], wts_tr[sample_rows_tr]
        )
        _assert_matches_reference(
            actual_tr[sample_rows_tr], ref_tr, weight_format="convrot_int8", dtype=torch.bfloat16
        )


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm80_plus_trellis_w8a8_m1_fused_down_contracts() -> None:
    """Verify NVIDIA SM80+ M=1 parallel-expert fused Trellis down_proj contracts."""
    torch.manual_seed(9940)
    device = torch.device("cuda")
    num_slots, hidden, inter = 12, 512, 512
    slot_map = torch.full((24,), -1, device=device, dtype=torch.int64)
    slot_map[2 : 2 + num_slots] = torch.arange(num_slots, device=device, dtype=torch.int64)

    for idx, (bs, bpw, top_k, dtype) in enumerate(
        (
            (256, 4.0, 8, torch.bfloat16),
            (256, 5.0, 3, torch.bfloat16),
            (128, 4.5, 6, torch.float16),
            (64, 5.5, 4, torch.float32),
        )
    ):
        w = _make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            dtype=dtype,
            device=device,
            seed=9941 + idx,
            up_block_size=bs,
            down_block_size=bs,
            code_bits=bpw,
        )
        w_i8 = _decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((1, hidden), device=device, dtype=dtype) * 0.25
        prep = _prep_moe(x, w)
        ids = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0)
        wts = torch.softmax(torch.randn((1, top_k), device=device, dtype=torch.float32), dim=-1).to(
            dtype
        )

        actual, launches = _record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts, prep=prep: _call_moe(prep, w, ids, wts)
        )
        assert launches == [
            "trellis_moe_dp4a_w8a8_up_swiglu_kernel",
            "int8_moe_activate_quant_kernel",
            "trellis_moe_dp4a_w8a8_down_fused_kernel",
        ]
        _assert_matches_reference(
            actual,
            _reference_for_weights(x, w_i8, ids, wts),
            weight_format="convrot_trellis",
            dtype=dtype,
        )

        # Partial hits + accumulate=True, and all-miss -0.0 / zero handling via expert_to_slot.
        mixed_ids = (ids + 2).clamp(max=23)
        mixed_ids[0, 0] = 0
        base = torch.randn((1, hidden), device=device, dtype=dtype) * 0.5
        out_acc = base.clone()
        _call_moe(
            prep,
            w,
            mixed_ids,
            wts,
            expert_to_slot=slot_map,
            out=out_acc,
            accumulate=True,
        )
        ref_acc = base.to(torch.float32) + _reference_for_weights(
            x, w_i8, mixed_ids, wts, expert_to_slot=slot_map
        ).to(device=device, dtype=torch.float32)
        _assert_matches_reference(
            out_acc, ref_acc.to(dtype), weight_format="convrot_trellis", dtype=dtype
        )

        miss_ids = torch.zeros_like(ids)
        sentinel = torch.full((1, hidden), -0.0, device=device, dtype=dtype)
        _call_moe(
            prep,
            w,
            miss_ids,
            wts,
            expert_to_slot=slot_map,
            out=sentinel,
            accumulate=True,
        )
        assert torch.equal(
            sentinel.view(torch.uint8), torch.full_like(sentinel, -0.0).view(torch.uint8)
        )
        out_zero = torch.ones((1, hidden), device=device, dtype=dtype)
        _call_moe(
            prep,
            w,
            miss_ids,
            wts,
            expert_to_slot=slot_map,
            out=out_zero,
            accumulate=False,
        )
        assert torch.all(out_zero == 0)


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm80_plus_trellis_w8a8_m1_fused_down_strided_compile_and_graph() -> None:
    """Verify strided-slot metadata, top_k=1 fallback, torch.compile, and CUDA Graph on M=1."""
    torch.manual_seed(9960)
    device = torch.device("cuda")
    w_full = _make_trellis_moe_weights(
        8,
        512,
        512,
        group_size=64,
        dtype=torch.bfloat16,
        device=device,
        seed=9960,
        up_block_size=256,
        down_block_size=256,
        code_bits=4.5,
    )
    assert w_full.gate_up_row_offsets is not None
    assert w_full.down_row_offsets is not None
    assert w_full.gate_up_slot_offsets is not None
    assert w_full.down_slot_offsets is not None
    assert w_full.gate_up_block_scales is not None
    assert w_full.down_block_scales is not None
    w_strided = _MoEFixture.from_quantized(
        w_full.gate_up_qdata,
        w_full.gate_up_scale[::2],
        w_full.down_qdata,
        w_full.down_scale[::2],
        logical_dtype=torch.bfloat16,
        group_size=64,
        activation_fn="swiglu",
        gate_up_row_offsets=w_full.gate_up_row_offsets[::2],
        down_row_offsets=w_full.down_row_offsets[::2],
        gate_up_slot_offsets=w_full.gate_up_slot_offsets[::2],
        down_slot_offsets=w_full.down_slot_offsets[::2],
        gate_up_block_scales=w_full.gate_up_block_scales[::2],
        down_block_scales=w_full.down_block_scales[::2],
        gate_up_block_size=256,
        down_block_size=256,
    )
    assert not w_strided.down_scale.is_contiguous()
    x_s = torch.randn((1, 512), device=device, dtype=torch.bfloat16) * 0.25
    ids_s = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int64)
    wts_s = torch.tensor([[0.1, 0.2, 0.3, 0.4]], device=device, dtype=torch.bfloat16)
    out_s, launches_s = _record_triton_launches(lambda: _call_moe(x_s, w_strided, ids_s, wts_s))
    assert "trellis_moe_dp4a_w8a8_down_fused_kernel" in launches_s
    _assert_matches_reference(
        out_s,
        _reference_for_weights(x_s, _decode_trellis_moe_weights_to_int8(w_strided), ids_s, wts_s),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )

    # top_k=1 uses unfused GEMV + weighted_reduce; top_k=8 works under torch.compile & CUDA Graph.
    w_full_i8 = _decode_trellis_moe_weights_to_int8(w_full)
    ids_k1 = torch.tensor([[2]], device=device, dtype=torch.int64)
    wts_k1 = torch.tensor([[0.75]], device=device, dtype=torch.bfloat16)
    out_k1, launches_k1 = _record_triton_launches(lambda: _call_moe(x_s, w_full, ids_k1, wts_k1))
    assert "trellis_moe_dp4a_w8a8_down_fused_kernel" not in launches_k1
    assert "moe_m1_weighted_reduce_kernel" in launches_k1
    _assert_matches_reference(
        out_k1,
        _reference_for_weights(x_s, w_full_i8, ids_k1, wts_k1),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )

    ids_k8 = torch.arange(8, device=device, dtype=torch.int64).unsqueeze(0)
    wts_k8 = torch.full((1, 8), 0.125, device=device, dtype=torch.bfloat16)
    ref_k8 = _reference_for_weights(x_s, w_full_i8, ids_k8, wts_k8)
    compiled_fn = torch.compile(
        lambda a, i, wt: _call_moe(a, w_full, i, wt), fullgraph=True, dynamic=True
    )
    _assert_matches_reference(
        compiled_fn(x_s, ids_k8, wts_k8),
        ref_k8,
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )

    prep_g = _prep_moe(x_s, w_full)
    out_g = torch.randn_like(x_s)
    base_g = out_g.clone()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        _call_moe(prep_g, w_full, ids_k8, wts_k8, out=out_g, accumulate=True)
    out_g.copy_(base_g)
    graph.replay()
    torch.cuda.synchronize()
    _assert_matches_reference(
        out_g,
        (base_g.to(torch.float32) + ref_k8.to(device=device, dtype=torch.float32)).to(
            torch.bfloat16
        ),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm80_plus_trellis_w8a8_mtp_batched_adaptive_tiles() -> None:
    """Verify M=2..16 NVIDIA Trellis MTP adaptive tile-fill dispatch across routing patterns."""
    torch.manual_seed(9970)
    device = torch.device("cuda")
    num_slots, top_k, hidden, inter = 64, 4, 512, 512

    for idx, (bs, bpw) in enumerate(((256, 4.0), (256, 5.0), (128, 4.5), (64, 4.0))):
        w = _make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            dtype=torch.bfloat16,
            device=device,
            seed=9971 + idx,
            up_block_size=bs,
            down_block_size=bs,
            code_bits=bpw,
        )
        w_i8 = _decode_trellis_moe_weights_to_int8(w)
        for rows in (2, 3, 4, 8, 16):
            x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16) * 0.25
            wts = torch.softmax(
                torch.randn((rows, top_k), device=device, dtype=torch.float32), dim=-1
            ).to(torch.bfloat16)
            prep = _prep_moe(x, w)
            ids_shared = torch.arange(top_k, device=device, dtype=torch.int64).expand(rows, top_k)
            ids_disjoint = (
                torch.arange(rows * top_k, device=device, dtype=torch.int64).reshape(rows, top_k)
                % num_slots
            )
            ids_mixed = ids_disjoint.clone()
            ids_mixed[:, :2] = torch.tensor([0, 1], device=device, dtype=torch.int64)
            ids_mixed[-1, -1] = -1
            for name, ids in (
                ("shared", ids_shared),
                ("mixed", ids_mixed),
                ("disjoint", ids_disjoint),
            ):
                actual, launches = _record_triton_launches(
                    lambda x=x, w=w, ids=ids, wts=wts, prep=prep: _call_moe(prep, w, ids, wts)
                )
                assert sum("trellis_moe_dp4a_w8a8_gemv_kernel" in n for n in launches) >= 2
                assert torch.equal(actual, _call_moe(x, w_i8, ids, wts)), (
                    f"bs={bs} rows={rows} {name}"
                )

        if bs == 256 and bpw == 4.0:
            x4 = torch.randn((4, hidden), device=device, dtype=torch.bfloat16) * 0.25
            ids4 = torch.tensor(
                [[0, 1, 2, 3], [0, 1, 4, 5], [0, 1, 6, 7], [0, 1, 8, -1]],
                device=device,
                dtype=torch.int64,
            )
            wts4 = torch.full((4, top_k), 0.25, device=device, dtype=torch.bfloat16)
            expected4 = _call_moe(x4, w_i8, ids4, wts4)
            compiled_mtp = torch.compile(
                lambda a, i, wt, w_cur=w: _call_moe(a, w_cur, i, wt), fullgraph=True, dynamic=True
            )
            assert torch.equal(compiled_mtp(x4, ids4, wts4), expected4)
            prep4, out4 = _prep_moe(x4, w), torch.empty_like(x4)
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                _call_moe(prep4, w, ids4, wts4, out=out4)
            out4.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out4, expected4)


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm80_plus_trellis_w8a8_m1_fused_down_variable_row_tail_coop() -> None:
    """Verify M=1 fused-down cooperative tail across variable-row weights, odd K, and graphs."""
    torch.manual_seed(9980)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    # Cover all block sizes, variable-row (2..6 bpw) and <=4 bpw, even and odd blocks_per_row
    # (including blocks_per_row == 1 and == 3), and all top_k % 4 remainders.
    configs = (
        (256, 512, 256, 6.0, (2, 5, 6, 9)),  # bs=256, bpr=1 (odd!), variable 2..6 bpw
        (256, 512, 512, 6.0, (2, 3, 6, 7, 8, 9, 10)),  # bs=256, bpr=2, variable 2..6 bpw
        (256, 512, 768, 6.0, (2, 6, 9)),  # bs=256, bpr=3 (odd!), variable 2..6 bpw
        (256, 512, 512, 4.0, (2, 6, 9)),  # bs=256, bpr=2, <=4.0 bpw
        (128, 512, 384, 6.0, (2, 6, 9)),  # bs=128, bpr=3 (odd!), variable 2..6 bpw
        (64, 512, 192, 6.0, (2, 6, 9)),  # bs=64, bpr=3, top_k=2 coop + top_k=6/9 standard
    )
    for idx, (bs, hidden, inter, code_bits, top_ks) in enumerate(configs):
        num_slots = 12
        w = _make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            dtype=dtype,
            device=device,
            seed=9981 + idx,
            up_block_size=bs,
            down_block_size=bs,
            code_bits=code_bits,
        )
        w_i8 = _decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((1, hidden), device=device, dtype=dtype) * 0.25
        prep = _prep_moe(x, w)
        for top_k in top_ks:
            ids = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0)
            wts = torch.softmax(
                torch.randn((1, top_k), device=device, dtype=torch.float32), dim=-1
            ).to(dtype)
            actual, launches = _record_triton_launches(
                lambda x=x, w=w, ids=ids, wts=wts, prep=prep: _call_moe(
                    prep if prep is not None else x, w, ids, wts
                )
            )
            assert launches == [
                "trellis_moe_dp4a_w8a8_up_swiglu_kernel",
                "int8_moe_activate_quant_kernel",
                "trellis_moe_dp4a_w8a8_down_fused_kernel",
            ]
            _assert_matches_reference(
                actual,
                _reference_for_weights(x, w_i8, ids, wts),
                weight_format="convrot_trellis",
                dtype=dtype,
            )

    # Partial slot maps (misses in both full pass and cooperative tail), accumulate=True -0.0
    # preservation, torch.compile(fullgraph=True, dynamic=True), and CUDA Graph for top_k in (6, 9).
    w_q4 = _make_trellis_moe_weights(
        12,
        512,
        512,
        group_size=64,
        dtype=dtype,
        device=device,
        seed=9995,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_q4_i8 = _decode_trellis_moe_weights_to_int8(w_q4)
    x_q4 = torch.randn((1, 512), device=device, dtype=dtype) * 0.25
    prep_q4 = _prep_moe(x_q4, w_q4)
    slot_map = torch.full((24,), -1, device=device, dtype=torch.int64)
    slot_map[2:14] = torch.arange(12, device=device, dtype=torch.int64)
    compiled_fn = torch.compile(
        lambda a, i, wt: _call_moe(a, w_q4, i, wt), fullgraph=True, dynamic=True
    )

    for top_k in (6, 9):
        ids = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0)
        wts = torch.softmax(torch.randn((1, top_k), device=device, dtype=torch.float32), dim=-1).to(
            dtype
        )
        # Miss expert 0 (in main pass) and last expert (in cooperative tail).
        mixed_ids = ids + 2
        mixed_ids[0, 0] = 0
        mixed_ids[0, -1] = 1
        base = torch.randn((1, 512), device=device, dtype=dtype) * 0.5
        out_acc = base.clone()
        _call_moe(
            prep_q4,
            w_q4,
            mixed_ids,
            wts,
            expert_to_slot=slot_map,
            out=out_acc,
            accumulate=True,
        )
        ref_acc = base.to(torch.float32) + _reference_for_weights(
            x_q4, w_q4_i8, mixed_ids, wts, expert_to_slot=slot_map
        ).to(device=device, dtype=torch.float32)
        _assert_matches_reference(
            out_acc, ref_acc.to(dtype), weight_format="convrot_trellis", dtype=dtype
        )

        # All-miss leaves -0.0 untouched on accumulate=True and zeros on accumulate=False.
        miss_ids = torch.zeros_like(ids)
        sentinel = torch.full((1, 512), -0.0, device=device, dtype=dtype)
        _call_moe(
            prep_q4,
            w_q4,
            miss_ids,
            wts,
            expert_to_slot=slot_map,
            out=sentinel,
            accumulate=True,
        )
        assert torch.equal(
            sentinel.view(torch.uint8), torch.full_like(sentinel, -0.0).view(torch.uint8)
        )
        out_zero = torch.ones((1, 512), device=device, dtype=dtype)
        _call_moe(
            prep_q4,
            w_q4,
            miss_ids,
            wts,
            expert_to_slot=slot_map,
            out=out_zero,
            accumulate=False,
        )
        assert torch.all(out_zero == 0)

        # torch.compile(fullgraph=True, dynamic=True) + CUDA Graph parity.
        ref = _reference_for_weights(x_q4, w_q4_i8, ids, wts)
        _assert_matches_reference(
            compiled_fn(x_q4, ids, wts), ref, weight_format="convrot_trellis", dtype=dtype
        )
        out_g = base.clone()
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            _call_moe(prep_q4, w_q4, ids, wts, out=out_g, accumulate=True)
        out_g.copy_(base)
        graph.replay()
        torch.cuda.synchronize()
        _assert_matches_reference(
            out_g,
            (base.to(torch.float32) + ref.to(device=device, dtype=torch.float32)).to(dtype),
            weight_format="convrot_trellis",
            dtype=dtype,
        )


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP compiler is Linux-only")
@pytest.mark.parametrize(("inter_size", "max_vgprs"), [(256, 64), (512, 64), (768, 84)])
def test_offline_rdna4_trellis_down_fused_coop_dispatch_and_zero_spills(
    inter_size: int, max_vgprs: int
) -> None:
    """Verify RDNA4 cooperative down_fused compile dispatch, 0 spills, and <=64 VGPRs."""
    gfx1201 = GPUTarget("hip", "gfx1201", 32)
    if inter_size == 256:
        # 1. Pure-Python policy audit across all 12 eligibility boundaries + non-coop compile.
        plan_fn = moe_triton._policy.plan_trellis_moe_execution
        amd_target = moe_triton.AcceleratorTarget.from_compiler_target(gfx1201)
        for top_k, block_size, inter_b, expect_coop in (
            (2, 256, 512, False),
            (3, 256, 512, False),
            (9, 128, 256, False),
            (9, 64, 256, False),
            (9, 256, 1024, False),
            (4, 256, 256, True),
            (5, 256, 512, True),
            (6, 256, 768, True),
            (7, 256, 512, True),
            (8, 256, 512, True),
            (9, 256, 512, True),
            (10, 256, 256, True),
        ):
            plan = plan_fn(
                amd_target,
                rows=1,
                top_k=top_k,
                num_slots=16,
                active_slots_hint=0,
                logical_dtype=torch.bfloat16,
                hidden_size=2048,
                intermediate_size=inter_b,
                gate_up_out=2 * inter_b,
                up_block_size=block_size,
                down_block_size=block_size,
                activation_fn="swiglu",
            )
            assert plan.decode_plan is not None
            assert plan.decode_plan.use_fused_down is True
            assert (
                moe_triton._policy._amd_policy.use_trellis_down_fused_coop(
                    top_k=top_k,
                    block_size=block_size,
                    blocks_per_row=inter_b // block_size,
                )
                is expect_coop
            )
        # Compile representative non-coop boundary + gfx1200 canary.
        for tgt, tk, bs, inter_c, exp_name in (
            (gfx1201, 3, 256, 512, "trellis_moe_int8_dot4_down_fused_kernel"),
            (gfx1201, 9, 256, 1024, "trellis_moe_int8_dot4_down_fused_kernel"),
            (
                GPUTarget("hip", "gfx1200", 32),
                9,
                256,
                512,
                "trellis_moe_int8_dot4_down_fused_coop_kernel",
            ),
        ):
            compiled = moe_triton.compile_moe_kernels(
                tgt,
                weight_format="convrot_trellis",
                logical_dtype=torch.bfloat16,
                rows=1,
                top_k=tk,
                num_slots=16,
                hidden_size=2048,
                intermediate_size=inter_c,
                group_size=64,
                block_size=bs,
            )
            down_k = compiled["trellis_int8_gemv_down_fused"]
            assert down_k.metadata.name == exp_name
            _assert_amd_trellis_compiled_kernels(
                {"trellis_int8_gemv_down_fused": down_k}, str(tgt.arch)
            )

    # 2. Full gfx1201 audit across bpr in 1..3 (I=256/512/768), slot_map, accumulate, and dtypes.
    for has_slot_map, accumulate, dtype in (
        (False, False, torch.bfloat16),
        (True, True, torch.bfloat16),
        (False, False, torch.float16),
        (True, True, torch.float32),
    ):
        compiled = moe_triton.compile_moe_kernels(
            gfx1201,
            weight_format="convrot_trellis",
            logical_dtype=dtype,
            rows=1,
            top_k=9,
            num_slots=16,
            hidden_size=2048,
            intermediate_size=inter_size,
            group_size=64,
            block_size=256,
            has_slot_map=has_slot_map,
            accumulate=accumulate,
        )
        down_k = compiled["trellis_int8_gemv_down_fused"]
        assert down_k.metadata.name == "trellis_moe_int8_dot4_down_fused_coop_kernel"
        amdgcn = down_k.asm["amdgcn"]
        spill_match = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        vgpr_match = re.search(r"\.vgpr_count:\s*(\d+)", amdgcn)
        assert spill_match is not None
        assert int(spill_match.group(1)) == 0, f"gfx1201 I={inter_size} spilled"
        assert vgpr_match is not None
        assert int(vgpr_match.group(1)) <= max_vgprs, (
            f"gfx1201 I={inter_size} vgpr={vgpr_match.group(1)} > {max_vgprs}"
        )
        _assert_amd_trellis_compiled_kernels({"trellis_int8_gemv_down_fused": down_k}, "gfx1201")


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_TRELLIS_MOE_GPU_AVAILABLE and _is_rdna4_gpu()),
    reason="requires AMD RDNA4 ROCm GPU",
)
def test_gpu_rdna4_trellis_m1_fused_down_coop_shapes() -> None:
    """Verify RDNA4 cooperative 4-warp x 4-row down_fused dispatch and parity across shapes."""
    torch.manual_seed(9996)
    device = torch.device("cuda")

    # Cover cooperative shapes (bs=256, bpr in 1..3, top_k >= 4, including 2048/4096 wave-cliff
    # grids) and 1-warp exclusions (top_k < 4, bs=128, bpr=4), across variable 2..6 and <=4 bpw.
    configs: tuple[tuple[int, int, int, float, torch.dtype, tuple[int, ...], bool], ...] = (
        (256, 2048, 512, 6.0, torch.bfloat16, (4, 5, 6, 7, 8, 9, 10), True),
        (256, 4096, 512, 6.0, torch.bfloat16, (9,), True),
        (256, 256, 256, 6.0, torch.bfloat16, (5, 6, 9), True),
        (256, 512, 768, 6.0, torch.float16, (6, 9), True),
        (256, 512, 512, 4.0, torch.float32, (6, 8, 9), True),
        (256, 512, 512, 6.0, torch.bfloat16, (2, 3), False),
        (256, 512, 1024, 6.0, torch.bfloat16, (9,), False),
        (128, 512, 256, 6.0, torch.bfloat16, (6, 9), False),
    )
    for idx, (bs, hidden, inter, code_bits, dtype, top_ks, expect_coop) in enumerate(configs):
        num_slots = 12
        w = _make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            dtype=dtype,
            device=device,
            seed=9997 + idx,
            up_block_size=bs,
            down_block_size=bs,
            code_bits=code_bits,
        )
        w_i8 = _decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((1, hidden), device=device, dtype=dtype) * 0.25
        prep = _prep_moe(x, w)
        expected_down = (
            "trellis_moe_int8_dot4_down_fused_coop_kernel"
            if expect_coop
            else "trellis_moe_int8_dot4_down_fused_kernel"
        )
        for top_k in top_ks:
            ids = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0)
            wts = torch.softmax(
                torch.randn((1, top_k), device=device, dtype=torch.float32), dim=-1
            ).to(dtype)
            actual, launches = _record_triton_launches(
                lambda x=x, w=w, ids=ids, wts=wts, prep=prep: _call_moe(
                    prep if prep is not None else x, w, ids, wts
                )
            )
            expected_up = (
                "trellis_moe_int8_dot4_up_swiglu_kernel"
                if (bs == 256 and hidden in (1024, 2048, 3072, 4096))
                else "trellis_moe_int8_dot4_gemv_kernel"
            )
            assert launches == [
                expected_up,
                "int8_moe_activate_quant_kernel",
                expected_down,
            ]
            _assert_matches_reference(
                actual,
                _reference_for_weights(x, w_i8, ids, wts),
                weight_format="convrot_trellis",
                dtype=dtype,
            )


def _assert_rdna4_4b_aligned_down_falls_back(
    w_q4: _MoEFixture,
    w_q4_i8: _MoEFixture,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    pad = torch.empty(w_q4.down_qdata.numel() + 16, dtype=torch.uint8, device=device)
    off = 4 if pad.data_ptr() % 8 == 0 else (4 - pad.data_ptr() % 8) % 8
    assert (pad.data_ptr() + off) % 8 == 4
    qdata_4b = pad[off : off + w_q4.down_qdata.numel()].view_as(w_q4.down_qdata)
    qdata_4b.copy_(w_q4.down_qdata)
    w_4b = _MoEFixture.from_quantized(
        w_q4.gate_up_qdata,
        w_q4.gate_up_scale,
        qdata_4b,
        w_q4.down_scale,
        logical_dtype=dtype,
        group_size=256,
        gate_up_block_scales=w_q4.gate_up_block_scales,
        down_block_scales=w_q4.down_block_scales,
        gate_up_row_offsets=w_q4.gate_up_row_offsets,
        down_row_offsets=w_q4.down_row_offsets,
        gate_up_slot_offsets=w_q4.gate_up_slot_offsets,
        down_slot_offsets=w_q4.down_slot_offsets,
        gate_up_block_size=256,
        down_block_size=256,
    )
    x1 = torch.randn((1, 2048), device=device, dtype=dtype) * 0.25
    ids9 = torch.arange(9, device=device, dtype=torch.int64).unsqueeze(0)
    wts9 = torch.softmax(torch.randn((1, 9), device=device, dtype=torch.float32), dim=-1).to(dtype)
    actual_4b, launches_4b = _record_triton_launches(lambda: _call_moe(x1, w_4b, ids9, wts9))
    assert "trellis_moe_int8_dot4_down_fused_kernel" in launches_4b
    assert "trellis_moe_int8_dot4_down_fused_coop_kernel" not in launches_4b
    _assert_matches_reference(
        actual_4b,
        _reference_for_weights(x1, w_q4_i8, ids9, wts9),
        weight_format="convrot_trellis",
        dtype=dtype,
    )


def _assert_rdna4_m1_coop_slot_map_and_acc(
    x2: torch.Tensor,
    ids2: torch.Tensor,
    wts2: torch.Tensor,
    w_q4: _MoEFixture,
    w_q4_i8: _MoEFixture,
    slot_map: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Verify M=1 cooperative down_fused all-miss -0.0 preservation and partial-miss accumulate."""
    out_m1_miss = torch.full((1, 2048), -0.0, device=device, dtype=dtype)
    prep1_miss = _prep_moe(x2[:1], w_q4)
    _, launches_m1_miss = _record_triton_launches(
        lambda: _call_moe(
            prep1_miss,
            w_q4,
            ids2[:1],
            wts2[:1],
            expert_to_slot=slot_map,
            out=out_m1_miss,
            accumulate=True,
        )
    )
    assert "trellis_moe_int8_dot4_down_fused_coop_kernel" in launches_m1_miss
    assert torch.equal(
        out_m1_miss[0].view(torch.uint8),
        torch.full_like(out_m1_miss[0], -0.0).view(torch.uint8),
    )
    base1 = torch.randn((1, 2048), device=device, dtype=dtype) * 0.5
    out_m1_part = base1.clone()
    prep1_part = _prep_moe(x2[1:2], w_q4)
    _, launches_m1_part = _record_triton_launches(
        lambda: _call_moe(
            prep1_part,
            w_q4,
            ids2[1:2],
            wts2[1:2],
            expert_to_slot=slot_map,
            out=out_m1_part,
            accumulate=True,
        )
    )
    assert "trellis_moe_int8_dot4_down_fused_coop_kernel" in launches_m1_part
    ref_m1_part = base1[0].to(torch.float32) + _reference_for_weights(
        x2[1:2], w_q4_i8, ids2[1:2], wts2[1:2], expert_to_slot=slot_map
    )[0].to(device=device, dtype=torch.float32)
    _assert_matches_reference(
        out_m1_part[0], ref_m1_part.to(dtype), weight_format="convrot_trellis", dtype=dtype
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_TRELLIS_MOE_GPU_AVAILABLE and _is_rdna4_gpu()),
    reason="requires AMD RDNA4 ROCm GPU",
)
def test_gpu_rdna4_trellis_m1_fused_down_coop_edges_and_compile() -> None:
    """Verify RDNA4 down_fused M=1, M=2 batched, slot_map, accumulate, compile, and graph."""
    torch.manual_seed(10009)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    w_q4 = _make_trellis_moe_weights(
        20,
        2048,
        512,
        group_size=256,
        dtype=dtype,
        device=device,
        seed=10010,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_q4_i8 = _decode_trellis_moe_weights_to_int8(w_q4)
    slot_map = torch.full((32,), -1, device=device, dtype=torch.int64)
    slot_map[2:22] = torch.arange(20, device=device, dtype=torch.int64)
    compiled_fn = torch.compile(
        lambda a, i, wt: _call_moe(a, w_q4, i, wt), fullgraph=True, dynamic=True
    )

    for top_k in (6, 8, 9):
        x2 = torch.randn((2, 2048), device=device, dtype=dtype) * 0.25
        prep2 = _prep_moe(x2, w_q4)
        ids2 = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0).repeat(2, 1) + 2
        ids2[0] = 0  # all-miss row 0
        ids2[1, 0] = 0  # miss in main loop
        ids2[1, -1] = 1  # miss in cooperative tail
        wts2 = torch.softmax(
            torch.randn((2, top_k), device=device, dtype=torch.float32), dim=-1
        ).to(dtype)

        _assert_rdna4_m1_coop_slot_map_and_acc(
            x2, ids2, wts2, w_q4, w_q4_i8, slot_map, dtype, device
        )

        # M=2 batched multi-warp path preserves -0.0 on all-miss rows and accumulates accurately.
        base2 = torch.randn((2, 2048), device=device, dtype=dtype) * 0.5
        base2[0] = -0.0
        out_acc = base2.clone()
        _, launches_acc = _record_triton_launches(
            lambda x2=x2, ids2=ids2, wts2=wts2, out_acc=out_acc, prep2=prep2: _call_moe(
                prep2,
                w_q4,
                ids2,
                wts2,
                expert_to_slot=slot_map,
                out=out_acc,
                accumulate=True,
            )
        )
        assert launches_acc.count("trellis_moe_int8_batched_kernel") == 2
        assert "moe_m1_weighted_reduce_kernel" in launches_acc
        assert torch.equal(
            out_acc[0].view(torch.uint8), torch.full_like(out_acc[0], -0.0).view(torch.uint8)
        )
        ref_row1 = base2[1].to(torch.float32) + _reference_for_weights(
            x2[1:2], w_q4_i8, ids2[1:2], wts2[1:2], expert_to_slot=slot_map
        )[0].to(device=device, dtype=torch.float32)
        _assert_matches_reference(
            out_acc[1], ref_row1.to(dtype), weight_format="convrot_trellis", dtype=dtype
        )

        miss_ids = torch.zeros((1, top_k), device=device, dtype=torch.int64)
        out_zero = torch.ones((1, 2048), device=device, dtype=dtype)
        _call_moe(
            x2[:1],
            w_q4,
            miss_ids,
            wts2[:1],
            expert_to_slot=slot_map,
            out=out_zero,
            accumulate=False,
        )
        assert torch.all(out_zero == 0)

        ids1 = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0)
        ref1 = _reference_for_weights(x2[:1], w_q4_i8, ids1, wts2[:1])
        _assert_matches_reference(
            compiled_fn(x2[:1], ids1, wts2[:1]), ref1, weight_format="convrot_trellis", dtype=dtype
        )
        out_g = base2[1:2].clone()
        prep1 = _prep_moe(x2[:1], w_q4)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            _call_moe(prep1, w_q4, ids1, wts2[:1], out=out_g, accumulate=True)
        out_g.copy_(base2[1:2])
        graph.replay()
        torch.cuda.synchronize()
        _assert_matches_reference(
            out_g,
            (base2[1:2].to(torch.float32) + ref1.to(device=device, dtype=torch.float32)).to(dtype),
            weight_format="convrot_trellis",
            dtype=dtype,
        )

    _assert_rdna4_4b_aligned_down_falls_back(w_q4, w_q4_i8, dtype, device)


def test_nvidia_m1_fused_up_swiglu_schedule_policy() -> None:
    """Verify M=1 fused SwiGLU up_proj schedule gating across SM80-SM121."""
    plan_fn = moe_triton._policy.plan_trellis_moe_execution
    from_compiler = moe_triton.AcceleratorTarget.from_compiler_target

    for arch in (80, 86, 89, 120, 121):
        target = from_compiler(GPUTarget("cuda", arch, 32))
        for bs in (64, 128, 256):
            for act_fn in ("swiglu", "gelu_tanh"):
                for rows in (1, 2):
                    plan = plan_fn(
                        target,
                        rows=rows,
                        top_k=8,
                        num_slots=16,
                        active_slots_hint=0,
                        logical_dtype=torch.bfloat16,
                        hidden_size=512,
                        intermediate_size=256,
                        gate_up_out=512 if act_fn == "swiglu" else 256,
                        up_block_size=bs,
                        down_block_size=bs,
                        activation_fn=act_fn,
                    )
                    assert plan.kind == "w8a8_decode"
                    assert plan.decode_plan is not None
                    expect_fused = (rows == 1) and (act_fn == "swiglu")
                    assert plan.decode_plan.use_fused_up_swiglu is expect_fused
                    nv_up = plan.decode_plan.up_schedule
                    assert hasattr(nv_up, "fused_up_maxnreg")
                    assert nv_up.fused_up_maxnreg == (64 if (rows == 1 and arch >= 120) else None)


@pytest.mark.parametrize("arch", [80, 89, 120])
@pytest.mark.parametrize("bs", [64, 128, 256])
def test_nvidia_m1_fused_up_swiglu_schedule_and_offline_zero_spills(arch: int, bs: int) -> None:
    """Verify M=1 fused SwiGLU up_proj 0-spill / 0-SMEM builds on primary NVIDIA ISAs."""
    gt = GPUTarget("cuda", arch, 32)
    expect_pdl = arch >= 100
    variant_cases = (
        (
            (2, torch.bfloat16, False, False, False),
            (3, torch.float16, True, True, True),
            (1, torch.float32, True, False, False),
        )
        if arch == 120
        else (
            (2, torch.bfloat16, False, False, False),
            (3, torch.float16, True, True, True),
        )
    )
    for hidden_mult, dtype, has_slot_map, up_first, clamped in variant_cases:
        spills_up, up_compiler = capture_cuda_spill_stores()
        compiled = moe_triton.compile_moe_kernels(
            gt,
            compiler=up_compiler,
            weight_format="convrot_trellis",
            logical_dtype=dtype,
            rows=1,
            top_k=9,
            num_slots=16,
            hidden_size=hidden_mult * bs,
            intermediate_size=bs,
            group_size=64,
            activation_fn="swiglu",
            up_first=up_first,
            has_slot_map=has_slot_map,
            block_size=bs,
            gate_bound=7.0 if clamped else None,
            up_bound=7.0 if clamped else None,
            gate_alpha=1.25 if clamped else None,
            up_bias=0.5 if clamped else None,
        )
        assert "trellis_w8a8_gemv_up_swiglu" in compiled
        assert "trellis_w8a8_gemv_up" not in compiled
        up_k = compiled["trellis_w8a8_gemv_up_swiglu"]
        assert up_k.asm.get("cubin")
        assert spills_up[up_k.hash] == 0
        _assert_sm12x_trellis_w8a8_gemv_ptx(up_k)
        assert ("griddepcontrol.wait" in up_k.asm["ptx"]) is expect_pdl
        assert ("griddepcontrol.launch_dependents" in up_k.asm["ptx"]) is expect_pdl
        act_k = compiled["int8_activate_quant"]
        assert ("griddepcontrol.wait" in act_k.asm["ptx"]) is expect_pdl
        assert ("griddepcontrol.launch_dependents" in act_k.asm["ptx"]) is expect_pdl
        dn_k = compiled["trellis_w8a8_gemv_down_fused"]
        assert spills_up[dn_k.hash] == 0
        assert ("griddepcontrol.wait" in dn_k.asm["ptx"]) is expect_pdl

    if bs == 256:
        # Non-swiglu (gelu_tanh) stays on the unfused up_proj kernel.
        if arch == 120:
            compiled_gelu = moe_triton.compile_moe_kernels(
                gt,
                weight_format="convrot_trellis",
                logical_dtype=torch.bfloat16,
                rows=1,
                top_k=4,
                num_slots=16,
                hidden_size=2 * bs,
                intermediate_size=bs,
                group_size=64,
                activation_fn="gelu_tanh",
                block_size=bs,
            )
            assert "trellis_w8a8_gemv_up" in compiled_gelu
            assert "trellis_w8a8_gemv_up_swiglu" not in compiled_gelu

        # Audit 3-D grid (>65535 top_k) with clamped/affine SwiGLU & slot map.
        spills_1d, c_1d = capture_cuda_spill_stores()
        compiled_1d = moe_triton.compile_moe_kernels(
            gt,
            compiler=c_1d,
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=1,
            top_k=70_000,
            num_slots=16,
            hidden_size=2048,
            intermediate_size=512,
            group_size=64,
            activation_fn="swiglu",
            up_first=True,
            has_slot_map=True,
            block_size=256,
            gate_bound=6.0,
            up_bound=6.0,
            gate_alpha=1.5,
            up_bias=0.25,
        )
        ck = compiled_1d["trellis_w8a8_gemv_up_swiglu"]
        assert ck.asm.get("cubin")
        assert spills_1d[ck.hash] == 0
        _assert_sm12x_trellis_w8a8_gemv_ptx(ck)


def _assert_nvidia_up_swiglu_strided_and_misses(device: torch.device) -> None:
    """Verify strided expert metadata views (has_slot_stride) and partial/all-miss routing."""
    # 1. Strided expert metadata views (w[::2] stride(0) = 2x dense) + partial misses + odd bpr=3.
    hidden = 768
    inter = 256
    num_slots_full = 8
    w_full = _make_trellis_moe_weights(
        num_slots_full,
        hidden,
        inter,
        group_size=64,
        activation_fn="swiglu",
        up_first=True,
        dtype=torch.bfloat16,
        device=device,
        seed=11224,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
        gate_bound=5.0,
        up_bound=6.0,
        gate_alpha=1.2,
        up_bias=0.3,
    )
    gu_base = w_full.gate_up
    dn_base = w_full.down
    assert isinstance(gu_base, ConvRotTrellisTensor)
    assert isinstance(dn_base, ConvRotTrellisTensor)
    gu_strided = ConvRotTrellisTensor.from_quantized(
        gu_base.bitstreams,
        gu_base.block_scales[::2],
        gu_base.scale[::2],
        gu_base.row_offsets[::2],
        block_size=gu_base.block_size,
        group_size=gu_base.group_size,
        logical_dtype=gu_base.dtype,
        slot_offsets=gu_base.slot_offsets[::2].contiguous(),
    )
    dn_strided = ConvRotTrellisTensor.from_quantized(
        dn_base.bitstreams,
        dn_base.block_scales[::2],
        dn_base.scale[::2],
        dn_base.row_offsets[::2],
        block_size=dn_base.block_size,
        group_size=dn_base.group_size,
        logical_dtype=dn_base.dtype,
        slot_offsets=dn_base.slot_offsets[::2].contiguous(),
    )
    w_strided = _MoEFixture(
        gate_up=gu_strided,
        down=dn_strided,
        activation_fn=w_full.activation_fn,
        up_first=w_full.up_first,
        gate_bound=w_full.gate_bound,
        up_bound=w_full.up_bound,
        gate_alpha=w_full.gate_alpha,
        up_bias=w_full.up_bias,
    )
    w_strided_i8 = _decode_trellis_moe_weights_to_int8(w_strided)
    x = torch.randn((1, hidden), device=device, dtype=torch.bfloat16) * 0.25
    slot_map = torch.tensor([2, -1, 0, 3, -1, 1], device=device, dtype=torch.int64)
    ids = torch.tensor([[0, 1, 3, 4, 5]], device=device, dtype=torch.int64)
    wts = torch.tensor([[0.3, 0.2, 0.25, 0.1, 0.15]], device=device, dtype=torch.bfloat16)
    prep_strided = _prep_moe(x, w_strided)
    actual, launches = _record_triton_launches(
        lambda: _call_moe(
            prep_strided,
            w_strided,
            ids,
            wts,
            expert_to_slot=slot_map,
        )
    )
    assert launches == [
        "trellis_moe_dp4a_w8a8_up_swiglu_kernel",
        "int8_moe_activate_quant_kernel",
        "trellis_moe_dp4a_w8a8_down_fused_kernel",
    ]
    expected_i8 = _call_moe(x, w_strided_i8, ids, wts, expert_to_slot=slot_map)
    assert torch.equal(actual, expected_i8)

    # 2. All-miss routing produces zero output cleanly without mutating unmapped pairs.
    ids_miss = torch.tensor([[1, 4, 1, 4]], device=device, dtype=torch.int64)
    wts_miss = torch.full((1, 4), 0.25, device=device, dtype=torch.bfloat16)
    actual_miss = _call_moe(x, w_strided, ids_miss, wts_miss, expert_to_slot=slot_map)
    assert torch.equal(actual_miss, torch.zeros_like(actual_miss))


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm80_plus_trellis_w8a8_m1_fused_up_swiglu_variable_row() -> None:
    """Verify M=1 fused SwiGLU up_proj across variable-row bpw, odd bpr/inter, dtypes, & graphs."""
    torch.manual_seed(9973)
    device = torch.device("cuda")

    # 1. Mixed variable-row (2..6 bpw across paired gate/up rows), even & odd blocks_per_row
    #    (bpr=1, 2, 3, 8), bs=64/128/256, dtypes bf16/fp16/fp32, up_first, clamped/affine,
    #    and bit-exact torch.equal parity vs ConvRot INT8.
    cases: tuple[
        tuple[
            int,
            int,
            int,
            int,
            torch.dtype,
            bool,
            float | None,
            float | None,
            float | None,
            float | None,
        ],
        ...,
    ] = (
        (256, 2048, 512, 9, torch.bfloat16, False, None, None, None, None),
        (256, 768, 256, 6, torch.bfloat16, True, 6.0, 7.0, 1.25, 0.5),
        (256, 256, 256, 4, torch.float16, False, 5.0, None, None, None),
        (128, 384, 256, 5, torch.float16, True, None, 6.0, 0.85, -0.25),
        (64, 192, 128, 3, torch.float32, False, 4.0, 5.0, 1.1, 0.2),
    )
    for idx, (bs, hidden, inter, top_k, dtype, up_first, gb, ub, ga, ubi) in enumerate(cases):
        num_slots = max(12, top_k + 2)
        w = _make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            activation_fn="swiglu",
            up_first=up_first,
            dtype=dtype,
            device=device,
            seed=11050 + idx,
            up_block_size=bs,
            down_block_size=bs,
            code_bits=3.5 if idx == 2 else 6.0,
            gate_bound=gb,
            up_bound=ub,
            gate_alpha=ga,
            up_bias=ubi,
        )
        w_i8 = _decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((1, hidden), device=device, dtype=dtype) * 0.25
        prep = _prep_moe(x, w)
        ids = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0)
        wts = torch.softmax(torch.randn((1, top_k), device=device, dtype=torch.float32), dim=-1).to(
            dtype
        )

        actual, launches = _record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts, prep=prep: _call_moe(prep, w, ids, wts)
        )
        assert launches == [
            "trellis_moe_dp4a_w8a8_up_swiglu_kernel",
            "int8_moe_activate_quant_kernel",
            "trellis_moe_dp4a_w8a8_down_fused_kernel",
        ]
        expected_i8 = _call_moe(x, w_i8, ids, wts)
        if dtype in (torch.bfloat16, torch.float16) or top_k <= 2:
            assert torch.equal(actual, expected_i8), f"bit-exact mismatch on case {idx}"
        else:
            # FP32 down_fused parallel-warp reduction differs from serial INT8 by <=1 ULP for k>=3.
            torch.testing.assert_close(actual, expected_i8, atol=1e-6, rtol=1e-6)
        _assert_matches_reference(
            actual,
            _reference_for_weights(x, w_i8, ids, wts),
            weight_format="convrot_trellis",
            dtype=dtype,
        )

    # 2. gelu_tanh stays on the unfused GEMV kernel and stays bit-exact.
    w_gelu = _make_trellis_moe_weights(
        8,
        512,
        256,
        group_size=64,
        activation_fn="gelu_tanh",
        dtype=torch.bfloat16,
        device=device,
        seed=11101,
        up_block_size=256,
        down_block_size=256,
        code_bits=4.5,
    )
    w_gelu_i8 = _decode_trellis_moe_weights_to_int8(w_gelu)
    x_g = torch.randn((1, 512), device=device, dtype=torch.bfloat16) * 0.25
    ids_g = torch.tensor([[0, 3, 5, 7]], device=device, dtype=torch.int64)
    wts_g = torch.full((1, 4), 0.25, device=device, dtype=torch.bfloat16)
    prep_g = _prep_moe(x_g, w_gelu)
    actual_g, launches_g = _record_triton_launches(lambda: _call_moe(prep_g, w_gelu, ids_g, wts_g))
    assert launches_g == [
        "trellis_moe_dp4a_w8a8_gemv_kernel",
        "int8_moe_activate_quant_kernel",
        "trellis_moe_dp4a_w8a8_down_fused_kernel",
    ]
    assert torch.equal(actual_g, _call_moe(x_g, w_gelu_i8, ids_g, wts_g))

    # 3. Strided expert metadata views (has_slot_stride=True), partial & all-miss routing.
    _assert_nvidia_up_swiglu_strided_and_misses(device)

    # 4. torch.compile(fullgraph=True, dynamic=True) + CUDA Graph on variable-row M=1 fused SwiGLU.
    w_var = _make_trellis_moe_weights(
        12,
        512,
        512,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=11199,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_var_i8 = _decode_trellis_moe_weights_to_int8(w_var)
    x_v = torch.randn((1, 512), device=device, dtype=torch.bfloat16) * 0.25
    ids_v = torch.arange(9, device=device, dtype=torch.int64).unsqueeze(0)
    wts_v = torch.full((1, 9), 1.0 / 9.0, device=device, dtype=torch.bfloat16)
    expected_v = _call_moe(x_v, w_var_i8, ids_v, wts_v)
    compiled_fn = torch.compile(
        lambda a, i, wt: _call_moe(a, w_var, i, wt), fullgraph=True, dynamic=True
    )
    assert torch.equal(compiled_fn(x_v, ids_v, wts_v), expected_v)

    prep_v = _prep_moe(x_v, w_var)
    out_v = torch.empty_like(x_v)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        _call_moe(prep_v, w_var, ids_v, wts_v, out=out_v)
    out_v.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_v, expected_v)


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


def _shift_qdata_by_4b(qdata: torch.Tensor) -> torch.Tensor:
    padded = torch.empty(qdata.numel() + 4, dtype=torch.uint8, device=qdata.device)
    shifted = padded[4:]
    shifted.copy_(qdata)
    assert shifted.data_ptr() % 8 == 4
    return shifted


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm80_plus_trellis_w8a8_bs256_align8_and_4b_fallback() -> None:
    """Verify bs=256 MoE uses 8B v2.u32 loads on 8B-aligned slots and falls back on 4B qdata."""
    device = torch.device("cuda")
    w_base = _make_trellis_moe_weights(
        12,
        512,
        512,
        group_size=256,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=11220,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    assert w_base.gate_up_slot_offsets is not None
    assert w_base.down_slot_offsets is not None
    assert w_base.gate_up_row_offsets is not None
    assert w_base.down_row_offsets is not None
    assert w_base.gate_up_block_scales is not None
    assert w_base.down_block_scales is not None
    assert w_base.gate_up_scale is not None
    assert w_base.down_scale is not None

    def _wrap(
        qdata: torch.Tensor,
        bscales: torch.Tensor,
        scale: torch.Tensor,
        roff: torch.Tensor,
        soff: torch.Tensor,
    ) -> ConvRotTrellisTensor:
        return ConvRotTrellisTensor.from_quantized(
            qdata,
            bscales,
            scale,
            roff,
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
            slot_offsets=soff,
        )

    # 1. 8-byte-aligned (non-16B) slot_offsets stay on the fused bs=256 dp4a v2.u32 path.
    up_q8, up_off8 = _repack_trellis_with_gap(
        w_base.gate_up_qdata,
        w_base.gate_up_row_offsets,
        w_base.gate_up_slot_offsets,
        w_base.gate_up_block_scales.shape[2],
        gap_bytes=8,
    )
    dn_q8, dn_off8 = _repack_trellis_with_gap(
        w_base.down_qdata,
        w_base.down_row_offsets,
        w_base.down_slot_offsets,
        w_base.down_block_scales.shape[2],
        gap_bytes=8,
    )
    assert int(up_off8[1].item()) % 16 == 8
    assert int(dn_off8[1].item()) % 16 == 8
    w_gap8 = replace(
        w_base,
        gate_up=_wrap(
            up_q8,
            w_base.gate_up_block_scales,
            w_base.gate_up_scale,
            w_base.gate_up_row_offsets,
            up_off8,
        ),
        down=_wrap(
            dn_q8,
            w_base.down_block_scales,
            w_base.down_scale,
            w_base.down_row_offsets,
            dn_off8,
        ),
    )
    w_i8 = _decode_trellis_moe_weights_to_int8(w_gap8)
    for rows in (1, 4):
        x = torch.randn((rows, 512), device=device, dtype=torch.bfloat16) * 0.25
        ids = torch.arange(rows * 4, device=device, dtype=torch.int64).view(rows, 4) % 12
        wts = torch.full((rows, 4), 0.25, device=device, dtype=torch.bfloat16)
        actual, launches = _record_triton_launches(
            lambda x=x, ids=ids, wts=wts: _call_moe(x, w_gap8, ids, wts)
        )
        if rows == 1:
            assert "trellis_moe_dp4a_w8a8_up_swiglu_kernel" in launches
            assert "trellis_moe_dp4a_w8a8_down_fused_kernel" in launches
        else:
            assert "trellis_moe_dp4a_w8a8_gemv_kernel" in launches
        assert torch.equal(actual, _call_moe(x, w_i8, ids, wts))

    # 2. 4B-not-8B qdata base pointers fall back cleanly without misaligned-address faults.
    w_q4 = replace(
        w_base,
        gate_up=_wrap(
            _shift_qdata_by_4b(up_q8),
            w_base.gate_up_block_scales,
            w_base.gate_up_scale,
            w_base.gate_up_row_offsets,
            up_off8,
        ),
        down=_wrap(
            _shift_qdata_by_4b(dn_q8),
            w_base.down_block_scales,
            w_base.down_scale,
            w_base.down_row_offsets,
            dn_off8,
        ),
    )
    x1 = torch.randn((1, 512), device=device, dtype=torch.bfloat16) * 0.25
    ids1 = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int64)
    wts1 = torch.full((1, 4), 0.25, device=device, dtype=torch.bfloat16)
    out_q4, launches_q4 = _record_triton_launches(lambda: _call_moe(x1, w_q4, ids1, wts1))
    assert "trellis_moe_dp4a_w8a8_up_swiglu_kernel" not in launches_q4
    assert "trellis_moe_dp4a_w8a8_down_fused_kernel" not in launches_q4
    _assert_matches_reference(
        out_q4,
        _reference_for_weights(x1, w_i8, ids1, wts1),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm80_plus_trellis_w8a8_m1_pdl_and_router_graph() -> None:
    """Verify M=1 MoE PDL CUDA Graph replay (full prep->up->act->down & router->prepared)."""
    device = torch.device("cuda")
    torch.manual_seed(11200)
    w_var = _make_trellis_moe_weights(
        12,
        512,
        512,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=11201,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_var_i8 = _decode_trellis_moe_weights_to_int8(w_var)
    x_v = torch.randn((1, 512), device=device, dtype=torch.bfloat16) * 0.25
    ids_v = torch.arange(9, device=device, dtype=torch.int64).unsqueeze(0)
    wts_v = torch.full((1, 9), 1.0 / 9.0, device=device, dtype=torch.bfloat16)

    # Full internal PDL chain (prepare_input -> up_swiglu -> act_quant -> down_fused).
    static_x_full = x_v.clone()
    out_full = torch.empty_like(x_v)
    _call_moe(static_x_full, w_var, ids_v, wts_v, out=out_full)
    torch.cuda.synchronize()
    graph_full = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_full):
        _call_moe(static_x_full, w_var, ids_v, wts_v, out=out_full)
    for replay_seed in (11210, 11211):
        torch.manual_seed(replay_seed)
        static_x_full.copy_(torch.randn_like(x_v) * 0.25)
        out_full.zero_()
        graph_full.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_full, _call_moe(static_x_full, w_var_i8, ids_v, wts_v))

    # Race-safety: moe_router writes topk_ids immediately before moe_ffn(PreparedActivation, ...).
    router_w = torch.randn((12, 512), device=device, dtype=torch.bfloat16) * 0.1
    static_x_r = x_v.clone()
    out_r = torch.empty_like(x_v)
    r_ids0, r_wts0 = moe_router(static_x_r, router_w, top_k=9, renormalize=True)
    prep0 = _prep_moe(static_x_r, w_var)
    _call_moe(prep0, w_var, r_ids0, r_wts0, out=out_r)
    torch.cuda.synchronize()
    graph_router = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_router):
        prep_r = _prep_moe(static_x_r, w_var)
        r_ids, r_wts = moe_router(static_x_r, router_w, top_k=9, renormalize=True)
        _call_moe(prep_r, w_var, r_ids, r_wts, out=out_r)
    for replay_seed in (11220, 11221, 11222):
        torch.manual_seed(replay_seed)
        static_x_r.copy_(torch.randn_like(x_v) * 0.25)
        out_r.zero_()
        graph_router.replay()
        torch.cuda.synchronize()
        exp_ids, exp_wts = moe_router(static_x_r, router_w, top_k=9, renormalize=True)
        assert torch.equal(out_r, _call_moe(static_x_r, w_var_i8, exp_ids, exp_wts))


def _assert_nvidia_batched_strided_and_misses(device: torch.device) -> None:
    """Verify batched strided metadata views (has_slot_stride=True) and partial/all-miss rows."""
    w_full = _make_trellis_moe_weights(
        16,
        768,
        256,
        group_size=64,
        activation_fn="swiglu",
        up_first=True,
        dtype=torch.bfloat16,
        device=device,
        seed=11280,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    gu_b, dn_b = w_full.gate_up, w_full.down
    assert isinstance(gu_b, ConvRotTrellisTensor)
    assert isinstance(dn_b, ConvRotTrellisTensor)
    w_strided = _MoEFixture(
        gate_up=ConvRotTrellisTensor.from_quantized(
            gu_b.bitstreams,
            gu_b.block_scales[::2],
            gu_b.scale[::2],
            gu_b.row_offsets[::2],
            block_size=gu_b.block_size,
            group_size=gu_b.group_size,
            logical_dtype=gu_b.dtype,
            slot_offsets=gu_b.slot_offsets[::2].contiguous(),
        ),
        down=ConvRotTrellisTensor.from_quantized(
            dn_b.bitstreams,
            dn_b.block_scales[::2],
            dn_b.scale[::2],
            dn_b.row_offsets[::2],
            block_size=dn_b.block_size,
            group_size=dn_b.group_size,
            logical_dtype=dn_b.dtype,
            slot_offsets=dn_b.slot_offsets[::2].contiguous(),
        ),
        activation_fn="swiglu",
        up_first=True,
    )
    w_strided_i8 = _decode_trellis_moe_weights_to_int8(w_strided)
    slot_map = torch.tensor([0, -1, 1, 2, -1, 3, 4, 5, 6, 7], device=device, dtype=torch.int64)
    x_s = torch.randn((4, 768), device=device, dtype=torch.bfloat16) * 0.25
    ids_s = torch.tensor(
        [[0, 1, 2, 4], [0, 2, 3, 5], [0, 3, 6, 7], [1, 4, 1, 4]],
        device=device,
        dtype=torch.int64,
    )
    wts_s = torch.full((4, 4), 0.25, device=device, dtype=torch.bfloat16)
    actual_s = _call_moe(x_s, w_strided, ids_s, wts_s, expert_to_slot=slot_map)
    expected_s = _call_moe(x_s, w_strided_i8, ids_s, wts_s, expert_to_slot=slot_map)
    assert torch.equal(actual_s, expected_s)
    assert torch.equal(actual_s[3], torch.zeros_like(actual_s[3]))


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm80_plus_trellis_w8a8_batched_pdl_router_graph_and_edge_cases() -> None:
    """Verify batched M=2..6 2-vs-4 GEMV parity, strided/misses, compile, & PDL CUDA Graphs."""
    device = torch.device("cuda")
    torch.manual_seed(11250)

    # 1. Mixed 1/2/3/4-token tile fills exercising both sides of the 2-vs-4 branch + v1/v3 masks,
    #    covering short-K static_bpr=1/2, dynamic bpr>=3, bs=64/128/256, and bf16/fp16/fp32.
    for idx, (bs, hidden, inter, dtype) in enumerate(
        (
            (256, 512, 256, torch.bfloat16),  # bs=256 static_bpr=1 (down) & 2 (up)
            (256, 512, 512, torch.bfloat16),  # bs=256 static_bpr=2
            (256, 768, 768, torch.bfloat16),  # bs=256 dynamic bpr=3 (split u32.cs)
            (128, 256, 128, torch.float16),  # bs=128 static_bpr=1 (down) & 2 (up)
            (128, 384, 256, torch.float16),  # bs=128 static_bpr=2 (down) & dynamic (up)
            (64, 192, 128, torch.float32),
        )
    ):
        w = _make_trellis_moe_weights(
            20,
            hidden,
            inter,
            group_size=64,
            activation_fn="swiglu",
            dtype=dtype,
            device=device,
            seed=11260 + idx,
            up_block_size=bs,
            down_block_size=bs,
            code_bits=6.0,
        )
        w_i8 = _decode_trellis_moe_weights_to_int8(w)
        # Rows=6 with explicit slot multiplicities: slot 0 -> 4 hits, slot 1 -> 3 hits,
        # slot 2 -> 2 hits, slots 3..14 -> 1 hit each (exercises 1/2/3/4-token tiles in one call).
        ids6 = torch.tensor(
            [
                [0, 1, 2, 3],
                [0, 1, 2, 4],
                [0, 1, 5, 6],
                [0, 7, 8, 9],
                [10, 11, 12, 13],
                [14, 15, 16, 17],
            ],
            device=device,
            dtype=torch.int64,
        )
        for rows in (2, 4, 6):
            x = torch.randn((rows, hidden), device=device, dtype=dtype) * 0.25
            ids = ids6[:rows]
            wts = torch.softmax(
                torch.randn((rows, 4), device=device, dtype=torch.float32), dim=-1
            ).to(dtype)
            prep = _prep_moe(x, w)
            actual, launches = _record_triton_launches(
                lambda prep=prep, w=w, ids=ids, wts=wts: _call_moe(prep, w, ids, wts)
            )
            assert launches == [
                "moe_bucket_tokens_kernel",
                "trellis_moe_dp4a_w8a8_gemv_kernel",
                "int8_moe_activate_quant_kernel",
                "trellis_moe_dp4a_w8a8_gemv_kernel",
                "moe_m1_weighted_reduce_kernel",
            ]
            expected_i8 = _call_moe(x, w_i8, ids, wts)
            assert torch.equal(actual, expected_i8), f"mismatch on bs={bs} dtype={dtype} M={rows}"
            _assert_matches_reference(
                actual,
                _reference_for_weights(x, w_i8, ids, wts),
                weight_format="convrot_trellis",
                dtype=dtype,
            )

    # 2. Strided expert metadata (has_slot_stride=True), partial & all-miss routing.
    _assert_nvidia_batched_strided_and_misses(device)


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm80_plus_trellis_w8a8_batched_pdl_and_router_graph() -> None:
    """Verify batched M=2..6 dynamic compile & 5-stage PDL CUDA Graphs (full & router->prepared)."""
    device = torch.device("cuda")
    torch.manual_seed(11289)
    w_g = _make_trellis_moe_weights(
        64,
        512,
        512,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=11290,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_g_i8 = _decode_trellis_moe_weights_to_int8(w_g)
    compiled_fn = torch.compile(
        lambda a, i, wt: _call_moe(a, w_g, i, wt), fullgraph=True, dynamic=True
    )
    router_w = torch.randn((64, 512), device=device, dtype=torch.bfloat16) * 0.1
    for rows in (2, 4, 6):
        x_m = torch.randn((rows, 512), device=device, dtype=torch.bfloat16) * 0.25
        r_ids0, r_wts0 = moe_router(x_m, router_w, top_k=9, renormalize=True)
        assert torch.equal(compiled_fn(x_m, r_ids0, r_wts0), _call_moe(x_m, w_g_i8, r_ids0, r_wts0))

        # Full internal 5-stage PDL CUDA Graph.
        static_x = x_m.clone()
        out_full = torch.empty_like(x_m)
        _call_moe(static_x, w_g, r_ids0, r_wts0, out=out_full)
        torch.cuda.synchronize()
        graph_full = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_full):
            _call_moe(static_x, w_g, r_ids0, r_wts0, out=out_full)
        for seed in (11300 + rows, 11310 + rows):
            torch.manual_seed(seed)
            static_x.copy_(torch.randn_like(x_m) * 0.25)
            out_full.zero_()
            graph_full.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_full, _call_moe(static_x, w_g_i8, r_ids0, r_wts0))

        # Race-safety: moe_router -> moe_ffn(PreparedActivation) inside CUDA Graph.
        static_xr = x_m.clone()
        out_r = torch.empty_like(x_m)
        prep0 = _prep_moe(static_xr, w_g)
        _call_moe(prep0, w_g, r_ids0, r_wts0, out=out_r)
        torch.cuda.synchronize()
        graph_router = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_router):
            prep_r = _prep_moe(static_xr, w_g)
            r_ids, r_wts = moe_router(static_xr, router_w, top_k=9, renormalize=True)
            _call_moe(prep_r, w_g, r_ids, r_wts, out=out_r)
        for seed in (11320 + rows, 11330 + rows, 11340 + rows):
            torch.manual_seed(seed)
            static_xr.copy_(torch.randn_like(x_m) * 0.25)
            out_r.zero_()
            graph_router.replay()
            torch.cuda.synchronize()
            exp_ids, exp_wts = moe_router(static_xr, router_w, top_k=9, renormalize=True)
            assert torch.equal(out_r, _call_moe(static_xr, w_g_i8, exp_ids, exp_wts))


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP compiler is Linux-only")
def test_offline_rdna4_trellis_fused_up_swiglu_and_wave32_activate_quant() -> None:
    """Verify RDNA4 fused up_proj+SwiGLU gating, cliff dodger, 0-spill builds, & wave32 act_q."""
    amd_policy = moe_triton._policy._amd_policy
    plan_fn = moe_triton._policy.plan_trellis_moe_execution
    from_compiler = moe_triton.AcceleratorTarget.from_compiler_target

    # 1. Policy gating across hidden_size, block_size, activation, and sparse vs batched rows.
    for arch in ("gfx1200", "gfx1201"):
        target = from_compiler(GPUTarget("hip", arch, 32))
        for rows, num_slots, bs, hidden, act_fn, expect_fused in (
            (1, 16, 256, 1024, "swiglu", True),
            (1, 16, 256, 2048, "swiglu", True),
            (1, 16, 256, 3072, "swiglu", True),
            (1, 16, 256, 4096, "swiglu", True),
            (2, 16, 256, 2048, "swiglu", False),  # M=2 routes to batched path (M=1 only)
            (1, 16, 256, 2048, "gelu_tanh", False),
            (1, 16, 128, 2048, "swiglu", False),
            (1, 16, 256, 512, "swiglu", False),
            (1, 16, 256, 768, "swiglu", False),
            (1, 16, 256, 5120, "swiglu", False),
            (4, 8, 256, 2048, "swiglu", False),  # dense batched
        ):
            plan = plan_fn(
                target,
                rows=rows,
                top_k=6,
                num_slots=num_slots,
                active_slots_hint=0,
                logical_dtype=torch.bfloat16,
                hidden_size=hidden,
                intermediate_size=256,
                gate_up_out=512 if act_fn == "swiglu" else 256,
                up_block_size=bs,
                down_block_size=bs,
                activation_fn=act_fn,
            )
            assert plan.kind == "w8a8_decode"
            assert plan.decode_plan is not None
            assert plan.decode_plan.use_fused_up_swiglu is expect_fused

    # 2. Wave-cliff dodger keeps neither total waves nor row waves in gfx1201 [2033..2048] mod 2048.
    for inter_size, num_pairs in ((512, 6), (512, 8), (512, 9), (256, 8), (2048, 1)):
        grid_n = amd_policy.resolve_trellis_up_swiglu_grid_n(inter_size, num_pairs)
        assert grid_n >= triton.cdiv(inter_size, amd_policy.FUSED_UP_SWIGLU_WARPS)
        for waves in (
            grid_n * amd_policy.FUSED_UP_SWIGLU_WARPS * num_pairs,
            grid_n * amd_policy.FUSED_UP_SWIGLU_WARPS,
        ):
            rem = waves % 2048
            assert not (waves >= 2033 and (rem == 0 or rem >= 2033)), (
                f"wave cliff hit for I={inter_size} P={num_pairs}: grid_n={grid_n}, waves={waves}"
            )

    # 3. Full gfx1201 compile audit across bpr in (4, 8, 12, 16), dtypes, clamped/affine,
    #    3-D top_k=70_000, and wave32 ds_bpermute_b32 int8_activate_quant (+ gfx1200 canary).
    gt = GPUTarget("hip", "gfx1201", 32)
    for hidden, inter, max_vgprs, dtype, has_slot_map, up_first, clamped, top_k in (
        (1024, 256, 64, torch.bfloat16, False, False, False, 9),
        (2048, 512, 64, torch.bfloat16, True, False, False, 9),
        (2048, 512, 64, torch.float16, True, True, True, 70_000),
        (3072, 512, 84, torch.float32, False, True, False, 8),
        (4096, 512, 84, torch.bfloat16, True, False, True, 6),
    ):
        compiled = moe_triton.compile_moe_kernels(
            gt,
            weight_format="convrot_trellis",
            logical_dtype=dtype,
            rows=1,
            top_k=top_k,
            num_slots=16,
            hidden_size=hidden,
            intermediate_size=inter,
            group_size=64,
            activation_fn="swiglu",
            up_first=up_first,
            has_slot_map=has_slot_map,
            block_size=256,
            gate_bound=6.0 if clamped else None,
            up_bound=7.0 if clamped else None,
            gate_alpha=1.25 if clamped else None,
            up_bias=0.5 if clamped else None,
        )
        assert "trellis_int8_gemv_up_swiglu" in compiled
        assert "trellis_int8_gemv_up" not in compiled
        up_k = compiled["trellis_int8_gemv_up_swiglu"]
        up_asm = up_k.asm["amdgcn"]
        vgpr_match = re.search(r"\.vgpr_count:\s*(\d+)", up_asm)
        assert vgpr_match is not None
        assert int(vgpr_match.group(1)) <= max_vgprs, (
            f"gfx1201 H={hidden} vgpr={vgpr_match.group(1)} > {max_vgprs}"
        )
        _assert_amd_trellis_compiled_kernels(compiled, "gfx1201")

        act_k = compiled["int8_activate_quant"]
        act_asm = act_k.asm["amdgcn"]
        assert "ds_bpermute_b32" in act_asm
        assert act_k.metadata.shared <= 64
        if rocm_fences_only_lds():
            assert "global_inv" not in act_asm

    # Exclusions: gelu_tanh and split_k>1 stay on unfused trellis_int8_gemv_up.
    for act_fn, split_k in (("gelu_tanh", 1), ("swiglu", 2)):
        compiled_ex = moe_triton.compile_moe_kernels(
            gt,
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=1,
            top_k=8,
            num_slots=16,
            hidden_size=2048,
            intermediate_size=512,
            group_size=64,
            activation_fn=act_fn,
            split_k=split_k,
            block_size=256,
        )
        assert "trellis_int8_gemv_up" in compiled_ex
        assert "trellis_int8_gemv_up_swiglu" not in compiled_ex
        _assert_amd_trellis_compiled_kernels(compiled_ex, "gfx1201")

    canary = moe_triton.compile_moe_kernels(
        GPUTarget("hip", "gfx1200", 32),
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=1,
        top_k=9,
        num_slots=16,
        hidden_size=2048,
        intermediate_size=512,
        group_size=64,
        activation_fn="swiglu",
        block_size=256,
    )
    assert "trellis_int8_gemv_up_swiglu" in canary
    _assert_amd_trellis_compiled_kernels(canary, "gfx1200")


def _assert_rdna4_up_swiglu_strided_and_4b(device: torch.device) -> None:
    """Verify strided expert metadata views, misses, duplicates, and 4B qdata fallback."""
    # 1. Strided [::2] metadata views + partial/all-miss + duplicate slot hits.
    w_full = _make_trellis_moe_weights(
        8,
        2048,
        512,
        group_size=64,
        activation_fn="swiglu",
        up_first=True,
        dtype=torch.bfloat16,
        device=device,
        seed=12201,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
        gate_bound=5.0,
        up_bound=6.0,
        gate_alpha=1.2,
        up_bias=0.3,
    )
    gu_base = w_full.gate_up
    dn_base = w_full.down
    assert isinstance(gu_base, ConvRotTrellisTensor)
    assert isinstance(dn_base, ConvRotTrellisTensor)
    gu_strided = ConvRotTrellisTensor.from_quantized(
        gu_base.bitstreams,
        gu_base.block_scales[::2],
        gu_base.scale[::2],
        gu_base.row_offsets[::2],
        block_size=gu_base.block_size,
        group_size=gu_base.group_size,
        logical_dtype=gu_base.dtype,
        slot_offsets=gu_base.slot_offsets[::2].contiguous(),
    )
    dn_strided = ConvRotTrellisTensor.from_quantized(
        dn_base.bitstreams,
        dn_base.block_scales[::2],
        dn_base.scale[::2],
        dn_base.row_offsets[::2],
        block_size=dn_base.block_size,
        group_size=dn_base.group_size,
        logical_dtype=dn_base.dtype,
        slot_offsets=dn_base.slot_offsets[::2].contiguous(),
    )
    w_strided = _MoEFixture(
        gate_up=gu_strided,
        down=dn_strided,
        activation_fn=w_full.activation_fn,
        up_first=w_full.up_first,
        gate_bound=w_full.gate_bound,
        up_bound=w_full.up_bound,
        gate_alpha=w_full.gate_alpha,
        up_bias=w_full.up_bias,
    )
    w_strided_i8 = _decode_trellis_moe_weights_to_int8(w_strided)
    x = torch.randn((1, 2048), device=device, dtype=torch.bfloat16) * 0.25
    slot_map = torch.tensor([2, -1, 0, 3, -1, 1], device=device, dtype=torch.int64)
    ids = torch.tensor([[0, 1, 3, 4, 5, 0]], device=device, dtype=torch.int64)
    wts = torch.tensor([[0.25, 0.15, 0.2, 0.1, 0.15, 0.15]], device=device, dtype=torch.bfloat16)
    prep = _prep_moe(x, w_strided)
    actual, launches = _record_triton_launches(
        lambda: _call_moe(prep, w_strided, ids, wts, expert_to_slot=slot_map)
    )
    assert launches == [
        "trellis_moe_int8_dot4_up_swiglu_kernel",
        "int8_moe_activate_quant_kernel",
        "trellis_moe_int8_dot4_down_fused_coop_kernel",
    ]
    _assert_matches_reference(
        actual,
        _reference_for_weights(x, w_strided_i8, ids, wts, expert_to_slot=slot_map),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )

    # 2. All-miss routing produces exact zeros.
    ids_miss = torch.tensor([[1, 4, 1, 4]], device=device, dtype=torch.int64)
    wts_miss = torch.full((1, 4), 0.25, device=device, dtype=torch.bfloat16)
    assert torch.equal(
        _call_moe(x, w_strided, ids_miss, wts_miss, expert_to_slot=slot_map),
        torch.zeros_like(x),
    )

    # 3. 4B-aligned (non-8B) gate_up_qdata falls back cleanly to unfused dot4 GEMV.
    pad = torch.empty(w_full.gate_up_qdata.numel() + 16, dtype=torch.uint8, device=device)
    off = 4 if pad.data_ptr() % 8 == 0 else (4 - pad.data_ptr() % 8) % 8
    assert (pad.data_ptr() + off) % 8 == 4
    qdata_4b = pad[off : off + w_full.gate_up_qdata.numel()].view_as(w_full.gate_up_qdata)
    qdata_4b.copy_(w_full.gate_up_qdata)
    w_4b = _MoEFixture.from_quantized(
        qdata_4b,
        w_full.gate_up_scale,
        w_full.down_qdata,
        w_full.down_scale,
        logical_dtype=torch.bfloat16,
        group_size=64,
        activation_fn=w_full.activation_fn,
        up_first=w_full.up_first,
        gate_up_block_scales=w_full.gate_up_block_scales,
        down_block_scales=w_full.down_block_scales,
        gate_up_row_offsets=w_full.gate_up_row_offsets,
        down_row_offsets=w_full.down_row_offsets,
        gate_up_slot_offsets=w_full.gate_up_slot_offsets,
        down_slot_offsets=w_full.down_slot_offsets,
        gate_up_block_size=256,
        down_block_size=256,
        gate_bound=w_full.gate_bound,
        up_bound=w_full.up_bound,
        gate_alpha=w_full.gate_alpha,
        up_bias=w_full.up_bias,
    )
    w_full_i8 = _decode_trellis_moe_weights_to_int8(w_full)
    ids4 = torch.tensor([[0, 2, 4, 6, 1, 3]], device=device, dtype=torch.int64)
    actual_4b, launches_4b = _record_triton_launches(lambda: _call_moe(x, w_4b, ids4, wts))
    assert "trellis_moe_int8_dot4_gemv_kernel" in launches_4b
    assert "trellis_moe_int8_dot4_up_swiglu_kernel" not in launches_4b
    actual_full, launches_full = _record_triton_launches(lambda: _call_moe(x, w_full, ids4, wts))
    assert "trellis_moe_int8_dot4_up_swiglu_kernel" in launches_full
    assert torch.equal(actual_full, actual_4b)
    _assert_matches_reference(
        actual_4b,
        _reference_for_weights(x, w_full_i8, ids4, wts),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )


def _assert_rdna4_up_swiglu_compile_and_graph(device: torch.device) -> None:
    """Verify torch.compile(fullgraph=True, dynamic=True) and HIP Graph replay on fused up_proj."""
    w_var = _make_trellis_moe_weights(
        12,
        2048,
        512,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=12199,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_var_i8 = _decode_trellis_moe_weights_to_int8(w_var)
    x_v = torch.randn((1, 2048), device=device, dtype=torch.bfloat16) * 0.25
    ids_v = torch.arange(9, device=device, dtype=torch.int64).unsqueeze(0)
    wts_v = torch.full((1, 9), 1.0 / 9.0, device=device, dtype=torch.bfloat16)
    eager_v = _call_moe(x_v, w_var, ids_v, wts_v)
    _assert_matches_reference(
        eager_v,
        _reference_for_weights(x_v, w_var_i8, ids_v, wts_v),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )
    compiled_fn = torch.compile(
        lambda a, i, wt: _call_moe(a, w_var, i, wt), fullgraph=True, dynamic=True
    )
    assert torch.equal(compiled_fn(x_v, ids_v, wts_v), eager_v)

    prep_v = _prep_moe(x_v, w_var)
    out_v = torch.empty_like(x_v)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        _call_moe(prep_v, w_var, ids_v, wts_v, out=out_v)
    out_v.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_v, eager_v)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_TRELLIS_MOE_GPU_AVAILABLE and _is_rdna4_gpu()),
    reason="requires AMD RDNA4 ROCm GPU",
)
def test_gpu_rdna4_trellis_fused_up_swiglu_variable_row() -> None:
    """Verify RDNA4 fused up_proj+SwiGLU across bpr=4/8/12/16, cliff grids, M=2, compile, graph."""
    torch.manual_seed(12101)
    device = torch.device("cuda")

    # 1. Mixed variable-row 2..6 bpw across all supported bpr=(4, 8, 12, 16), cliff top_k=(6, 8, 9),
    #    M=1 and sparse M=2, bf16/fp16/fp32, up_first, and clamped/affine SwiGLU.
    cases: tuple[
        tuple[
            int,
            int,
            int,
            int,
            torch.dtype,
            bool,
            float | None,
            float | None,
            float | None,
            float | None,
        ],
        ...,
    ] = (
        (1, 2048, 512, 9, torch.bfloat16, False, None, None, None, None),
        (1, 2048, 512, 8, torch.bfloat16, False, None, None, None, None),
        (1, 2048, 512, 6, torch.bfloat16, True, 6.0, 7.0, 1.25, 0.5),
        (1, 2048, 512, 2, torch.bfloat16, True, 6.0, 7.0, 1.25, 0.5),
        (2, 2048, 256, 6, torch.bfloat16, False, None, None, None, None),
        (1, 1024, 256, 9, torch.float16, True, 5.0, None, None, None),
        (1, 3072, 512, 8, torch.float16, False, None, 6.0, 0.85, -0.25),
        (1, 4096, 512, 6, torch.float32, True, 4.0, 5.0, 1.1, 0.2),
    )
    for idx, (rows, hidden, inter, top_k, dtype, up_first, gb, ub, ga, ubi) in enumerate(cases):
        num_slots = max(16, rows * top_k + 4)
        w = _make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            activation_fn="swiglu",
            up_first=up_first,
            dtype=dtype,
            device=device,
            seed=12110 + idx,
            up_block_size=256,
            down_block_size=256,
            code_bits=4.0 if idx == 5 else 6.0,
            gate_bound=gb,
            up_bound=ub,
            gate_alpha=ga,
            up_bias=ubi,
        )
        w_i8 = _decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((rows, hidden), device=device, dtype=dtype) * 0.25
        prep = _prep_moe(x, w)
        ids = torch.arange(rows * top_k, device=device, dtype=torch.int64).view(rows, top_k)
        wts = torch.softmax(
            torch.randn((rows, top_k), device=device, dtype=torch.float32), dim=-1
        ).to(dtype)

        actual, launches = _record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts, prep=prep: _call_moe(prep, w, ids, wts)
        )
        if rows == 1:
            expected_down = (
                "trellis_moe_int8_dot4_down_fused_coop_kernel"
                if top_k >= 4
                else "trellis_moe_int8_dot4_down_fused_kernel"
            )
            assert launches == [
                "trellis_moe_int8_dot4_up_swiglu_kernel",
                "int8_moe_activate_quant_kernel",
                expected_down,
            ]
        else:
            assert launches == [
                "moe_bucket_tokens_kernel",
                "trellis_moe_int8_batched_kernel",
                "int8_moe_activate_quant_kernel",
                "trellis_moe_int8_batched_kernel",
                "moe_m1_weighted_reduce_kernel",
            ]
        expected_i8 = _call_moe(x, w_i8, ids, wts)
        if top_k < 4 and dtype in (torch.bfloat16, torch.float16):
            assert torch.equal(actual, expected_i8), f"bit-exact mismatch on RDNA4 case {idx}"
        elif dtype in (torch.bfloat16, torch.float16):
            # Cooperative 4-warp down_fused tree-reduces k>=4 experts vs serial int8 (<=1 ULP).
            torch.testing.assert_close(actual.float(), expected_i8.float(), atol=1e-5, rtol=1e-2)
        else:
            torch.testing.assert_close(actual, expected_i8, atol=1e-6, rtol=1e-6)
        _assert_matches_reference(
            actual,
            _reference_for_weights(x, w_i8, ids, wts),
            weight_format="convrot_trellis",
            dtype=dtype,
        )

    # 2. gelu_tanh stays on unfused GEMV and remains accurate.
    w_gelu = _make_trellis_moe_weights(
        10,
        2048,
        512,
        group_size=64,
        activation_fn="gelu_tanh",
        dtype=torch.bfloat16,
        device=device,
        seed=12150,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_gelu_i8 = _decode_trellis_moe_weights_to_int8(w_gelu)
    x_g = torch.randn((1, 2048), device=device, dtype=torch.bfloat16) * 0.25
    ids_g = torch.tensor([[0, 2, 5, 7, 8, 9]], device=device, dtype=torch.int64)
    wts_g = torch.full((1, 6), 1.0 / 6.0, device=device, dtype=torch.bfloat16)
    prep_g = _prep_moe(x_g, w_gelu)
    actual_g, launches_g = _record_triton_launches(lambda: _call_moe(prep_g, w_gelu, ids_g, wts_g))
    assert launches_g == [
        "trellis_moe_int8_dot4_gemv_kernel",
        "int8_moe_activate_quant_kernel",
        "trellis_moe_int8_dot4_down_fused_coop_kernel",
    ]
    _assert_matches_reference(
        actual_g,
        _reference_for_weights(x_g, w_gelu_i8, ids_g, wts_g),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )

    # 3. Asymmetric block sizes (up bs=256, down bs=64) with non-pow2 inter_size=320 exercises
    #    wave32 activate_quant tail masking (320 < block_k=512) and matches INT8 bit-exact.
    w_asym = _make_trellis_moe_weights(
        8,
        1024,
        320,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=12188,
        up_block_size=256,
        down_block_size=64,
        code_bits=6.0,
    )
    w_asym_i8 = _decode_trellis_moe_weights_to_int8(w_asym)
    x_a = torch.randn((1, 1024), device=device, dtype=torch.bfloat16) * 0.25
    ids_a = torch.tensor([[0, 2, 5, 7]], device=device, dtype=torch.int64)
    wts_a = torch.full((1, 4), 0.25, device=device, dtype=torch.bfloat16)
    prep_a = _prep_moe(x_a, w_asym)
    actual_a, launches_a = _record_triton_launches(lambda: _call_moe(prep_a, w_asym, ids_a, wts_a))
    assert launches_a == [
        "trellis_moe_int8_dot4_up_swiglu_kernel",
        "int8_moe_activate_quant_kernel",
        "trellis_moe_int8_dot4_down_fused_kernel",
    ]
    assert torch.equal(actual_a, _call_moe(x_a, w_asym_i8, ids_a, wts_a))

    # 4. Strided views, misses, 4B qdata fallback, torch.compile, and HIP Graph.
    _assert_rdna4_up_swiglu_strided_and_4b(device)
    _assert_rdna4_up_swiglu_compile_and_graph(device)


@pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP compiler is Linux-only")
def test_offline_rdna4_trellis_batched_multiwarp_zero_spills() -> None:
    """Verify RDNA4 batched multi-warp policy, cliff dodger, and 0-spill gfx1200/gfx1201 builds."""
    amd_policy = moe_triton._policy._amd_policy
    plan_fn = moe_triton._policy.plan_trellis_moe_execution
    from_compiler = moe_triton.AcceleratorTarget.from_compiler_target

    # 1. Policy routing across block_m=(2, 4), short/lds/general/1w kinds, and M=2..8 batching.
    for arch in ("gfx1200", "gfx1201"):
        target = from_compiler(GPUTarget("hip", arch, 32))
        for rows, hidden, inter, bs, exp_bm, exp_up_kind, exp_dn_kind in (
            (2, 2048, 256, 256, 2, "batched_lds", "batched_short"),
            (3, 2048, 512, 256, 4, "batched_lds", "batched_short"),
            (8, 1024, 768, 256, 4, "batched_lds", "batched_short"),
            (4, 3072, 1024, 256, 4, "batched_lds", "batched_lds"),
            (4, 4096, 512, 256, 4, "batched_lds", "batched_short"),
            (4, 1280, 512, 256, 4, "batched_general", "batched_short"),
            (4, 512, 256, 128, 4, "batched_general", "batched_general"),
            (2, 512, 256, 64, 2, "batched_general", "batched_general"),
            (4, 256, 128, 32, 4, "1w", "1w"),
        ):
            plan = plan_fn(
                target,
                rows=rows,
                top_k=9,
                num_slots=64,
                active_slots_hint=0,
                logical_dtype=torch.bfloat16,
                hidden_size=hidden,
                intermediate_size=inter,
                gate_up_out=2 * inter,
                up_block_size=bs,
                down_block_size=bs,
                activation_fn="swiglu",
            )
            assert plan.kind == "w8a8_decode"
            assert plan.decode_plan is not None
            dp = plan.decode_plan
            assert dp.batched is True
            assert dp.use_fused_up_swiglu is False
            assert dp.use_fused_down is False
            assert dp.up_schedule.block_m == exp_bm
            assert dp.down_schedule.block_m == exp_bm
            assert dp.up_schedule.kind == exp_up_kind
            assert dp.down_schedule.kind == exp_dn_kind

    # 2. 2-D wave-cliff dodger keeps neither total waves nor row waves in [2033..2048] mod 2048.
    for out_f, block_n, grid_tiles, nw in (
        (1024, 8, 18, 8),
        (1024, 8, 27, 8),
        (512, 8, 18, 8),
        (512, 8, 72, 8),
        (2048, 16, 18, 4),
        (2048, 16, 36, 4),
        (2048, 16, 72, 4),
    ):
        grid_n = amd_policy.resolve_trellis_batched_grid_n(out_f, block_n, grid_tiles, nw)
        assert grid_n >= triton.cdiv(out_f, block_n)
        for waves in (grid_n * grid_tiles * nw, grid_n * nw):
            rem = waves % 2048
            assert not (waves >= 2033 and (rem == 0 or rem >= 2033)), (
                f"wave cliff hit for out={out_f} bn={block_n} tiles={grid_tiles} nw={nw}: "
                f"grid_n={grid_n}, waves={waves}"
            )

    # 3. Offline gfx1201 compile audit (+ gfx1200 canary): 0 VGPR/SGPR spills, exact LDS, VGPR caps.
    gt = GPUTarget("hip", "gfx1201", 32)
    compile_cases = (
        (2, 2048, 256, 256, 1, torch.bfloat16, 4096, 512, 64, 64),
        (4, 2048, 512, 256, 1, torch.bfloat16, 8192, 512, 64, 64),
        (4, 1024, 768, 256, 1, torch.float16, 4096, 512, 64, 64),
        (4, 3072, 1024, 256, 1, torch.float32, 16384, 4096, 96, 64),
        (2, 4096, 512, 256, 1, torch.bfloat16, 8192, 512, 96, 64),
        (4, 512, 256, 256, 1, torch.float16, 512, 512, 64, 64),
        (4, 1280, 512, 256, 2, torch.bfloat16, 0, 0, 64, 64),
        (2, 512, 256, 128, 1, torch.bfloat16, 0, 0, 64, 64),
        (4, 512, 256, 64, 1, torch.float32, 0, 0, 64, 64),
    )
    for (
        rows,
        hidden,
        inter,
        bs,
        split_k,
        dtype,
        exp_up_sh,
        exp_dn_sh,
        max_up_v,
        max_dn_v,
    ) in compile_cases:
        compiled = moe_triton.compile_moe_kernels(
            gt,
            weight_format="convrot_trellis",
            logical_dtype=dtype,
            rows=rows,
            top_k=9,
            num_slots=64,
            hidden_size=hidden,
            intermediate_size=inter,
            group_size=64,
            split_k=split_k,
            block_size=bs,
        )
        up_k = compiled["trellis_int8_gemv_up"]
        dn_k = compiled["trellis_int8_gemv_down"]
        assert up_k.metadata.name == "trellis_moe_int8_batched_kernel"
        assert dn_k.metadata.name == "trellis_moe_int8_batched_kernel"
        assert up_k.metadata.shared == exp_up_sh
        assert dn_k.metadata.shared == exp_dn_sh
        for k_obj, vgpr_cap in ((up_k, max_up_v), (dn_k, max_dn_v)):
            amdgcn = k_obj.asm["amdgcn"]
            vgpr_m = re.search(r"\.vgpr_count:\s*(\d+)", amdgcn)
            sgpr_spill_m = re.search(r"\.sgpr_spill_count:\s*(\d+)", amdgcn)
            assert vgpr_m is not None
            assert int(vgpr_m.group(1)) <= vgpr_cap, (
                f"gfx1201 {k_obj.metadata.name} vgpr={vgpr_m.group(1)} > {vgpr_cap}"
            )
            assert sgpr_spill_m is not None
            assert int(sgpr_spill_m.group(1)) == 0
        _assert_amd_trellis_compiled_kernels(compiled, "gfx1201")

    canary_batched = moe_triton.compile_moe_kernels(
        GPUTarget("hip", "gfx1200", 32),
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=4,
        top_k=9,
        num_slots=64,
        hidden_size=2048,
        intermediate_size=512,
        group_size=64,
        block_size=256,
    )
    assert canary_batched["trellis_int8_gemv_up"].metadata.name == "trellis_moe_int8_batched_kernel"
    _assert_amd_trellis_compiled_kernels(canary_batched, "gfx1200")


@pytest.mark.parametrize(
    "target",
    [
        GPUTarget("cuda", 86, 32),
        GPUTarget("cuda", 121, 32),
        pytest.param(
            GPUTarget("hip", "gfx1200", 32),
            marks=pytest.mark.skipif(sys.platform != "linux", reason="ROCm HIP is Linux-only"),
        ),
    ],
    ids=["sm86", "sm121", "gfx1200"],
)
@pytest.mark.parametrize(
    ("weight_format", "rows"),
    [("convrot_int8", 1), ("convrot_int8", 256), ("unquantized", 32)],
)
def test_offline_secondary_isa_smoke_canaries(
    target: GPUTarget,
    weight_format: Literal["convrot_int8", "unquantized"],
    rows: int,
) -> None:
    """Smoke-check identical/alias ISAs (sm86, sm121, gfx1200) without multiplying matrices."""
    if target.backend == "cuda":
        _compile_nvidia_and_assert_clean(
            target,
            check_int8_mma=(weight_format == "convrot_int8"),
            weight_format=weight_format,
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            num_slots=16,
            hidden_size=512,
            intermediate_size=512,
            group_size=64 if weight_format == "convrot_int8" else 0,
        )
    else:
        compiled = moe_triton.compile_moe_kernels(
            target,
            weight_format=weight_format,
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            num_slots=16,
            hidden_size=512,
            intermediate_size=512,
            group_size=64 if weight_format == "convrot_int8" else 0,
        )
        assert compiled
        for name, kernel in compiled.items():
            check_spills = not name.startswith("int8_grouped")
            _assert_clean_amd_compile(kernel, str(target.arch), check_vgpr_spills=check_spills)


def _assert_rdna4_batched_edges_compile_and_graph(device: torch.device) -> None:
    """Verify strided block_scales, 4B qdata fallback, dynamic compile, and HIP Graph on M=2..8."""
    w_full = _make_trellis_moe_weights(
        16,
        2048,
        512,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=12399,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_full_i8 = _decode_trellis_moe_weights_to_int8(w_full)

    # Non-contiguous strided block_scales on both up_proj (lds) and down_proj (short).
    up_bs_pad = torch.empty(
        (w_full.gate_up_block_scales.shape[0], w_full.gate_up_block_scales.shape[1], 10),
        dtype=torch.uint8,
        device=device,
    )
    up_bs_pad[:, :, :8].copy_(w_full.gate_up_block_scales)
    dn_bs_pad = torch.empty(
        (w_full.down_block_scales.shape[0], w_full.down_block_scales.shape[1], 5),
        dtype=torch.uint8,
        device=device,
    )
    dn_bs_pad[:, :, :2].copy_(w_full.down_block_scales)
    w_strided = _MoEFixture.from_quantized(
        w_full.gate_up_qdata,
        w_full.gate_up_scale,
        w_full.down_qdata,
        w_full.down_scale,
        logical_dtype=torch.bfloat16,
        group_size=64,
        gate_up_block_scales=up_bs_pad[:, :, :8],
        down_block_scales=dn_bs_pad[:, :, :2],
        gate_up_row_offsets=w_full.gate_up_row_offsets,
        down_row_offsets=w_full.down_row_offsets,
        gate_up_slot_offsets=w_full.gate_up_slot_offsets,
        down_slot_offsets=w_full.down_slot_offsets,
        gate_up_block_size=256,
        down_block_size=256,
    )
    x4 = torch.randn((4, 2048), device=device, dtype=torch.bfloat16) * 0.25
    ids4 = torch.randint(0, 16, (4, 6), device=device, dtype=torch.int64)
    wts4 = torch.softmax(torch.randn((4, 6), device=device, dtype=torch.float32), dim=-1).to(
        torch.bfloat16
    )
    eager4 = _call_moe(x4, w_full, ids4, wts4)
    strided4, launches_strided = _record_triton_launches(
        lambda: _call_moe(x4, w_strided, ids4, wts4)
    )
    assert launches_strided.count("trellis_moe_int8_batched_kernel") == 2
    assert torch.equal(strided4, eager4)

    # 4B-aligned (non-8B) qdata cleanly falls back to 1w dot4_gemv on batched M=4.
    pad_u = torch.empty(w_full.gate_up_qdata.numel() + 16, dtype=torch.uint8, device=device)
    off_u = 4 if pad_u.data_ptr() % 8 == 0 else (4 - pad_u.data_ptr() % 8) % 8
    qdata_up_4b = pad_u[off_u : off_u + w_full.gate_up_qdata.numel()].view_as(w_full.gate_up_qdata)
    qdata_up_4b.copy_(w_full.gate_up_qdata)
    pad_d = torch.empty(w_full.down_qdata.numel() + 16, dtype=torch.uint8, device=device)
    off_d = 4 if pad_d.data_ptr() % 8 == 0 else (4 - pad_d.data_ptr() % 8) % 8
    qdata_dn_4b = pad_d[off_d : off_d + w_full.down_qdata.numel()].view_as(w_full.down_qdata)
    qdata_dn_4b.copy_(w_full.down_qdata)
    w_4b = _MoEFixture.from_quantized(
        qdata_up_4b,
        w_full.gate_up_scale,
        qdata_dn_4b,
        w_full.down_scale,
        logical_dtype=torch.bfloat16,
        group_size=64,
        gate_up_block_scales=w_full.gate_up_block_scales,
        down_block_scales=w_full.down_block_scales,
        gate_up_row_offsets=w_full.gate_up_row_offsets,
        down_row_offsets=w_full.down_row_offsets,
        gate_up_slot_offsets=w_full.gate_up_slot_offsets,
        down_slot_offsets=w_full.down_slot_offsets,
        gate_up_block_size=256,
        down_block_size=256,
    )
    out_4b, launches_4b = _record_triton_launches(lambda: _call_moe(x4, w_4b, ids4, wts4))
    assert launches_4b.count("trellis_moe_int8_dot4_gemv_kernel") == 2
    assert torch.equal(out_4b, eager4)

    # torch.compile(fullgraph=True, dynamic=True) across changing M in (1, 2, 4, 8).
    compiled_fn = torch.compile(
        lambda a, i, wt: _call_moe(a, w_full, i, wt), fullgraph=True, dynamic=True
    )
    for m_dyn in (1, 2, 4, 8):
        xm = torch.randn((m_dyn, 2048), device=device, dtype=torch.bfloat16) * 0.25
        idm = torch.randint(0, 16, (m_dyn, 6), device=device, dtype=torch.int64)
        wtm = torch.softmax(torch.randn((m_dyn, 6), device=device, dtype=torch.float32), dim=-1).to(
            torch.bfloat16
        )
        eager_m = _call_moe(xm, w_full, idm, wtm)
        assert torch.equal(compiled_fn(xm, idm, wtm), eager_m)
        _assert_matches_reference(
            eager_m,
            _reference_for_weights(xm, w_full_i8, idm, wtm),
            weight_format="convrot_trellis",
            dtype=torch.bfloat16,
        )

    # HIP Graph capture & replay on batched M=4.
    prep4 = _prep_moe(x4, w_full)
    out_g = torch.empty_like(x4)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        _call_moe(prep4, w_full, ids4, wts4, out=out_g)
    out_g.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, eager4)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_TRELLIS_MOE_GPU_AVAILABLE and _is_rdna4_gpu()),
    reason="requires AMD RDNA4 ROCm GPU",
)
def test_gpu_rdna4_trellis_batched_multiwarp_parity_and_edges() -> None:
    """Verify RDNA4 batched multi-warp parity, active_m=1..4 tiles, edges, compile, & HIP Graph."""
    torch.manual_seed(12301)
    device = torch.device("cuda")

    # Realistic MTP/overlapping + shared-expert routing hitting active_m=1..4 and multi-tile
    # experts across bpr=1..3 (short), bpr=4/8/12/16 (lds), bs=64/128/bpr=5 (general), and
    # non-pow2 intermediate shapes.
    shape_cases = (
        (2, 2048, 256, 256, torch.bfloat16),
        (3, 2048, 512, 256, torch.bfloat16),
        (6, 1024, 768, 256, torch.float16),
        (8, 2048, 512, 256, torch.bfloat16),
        (4, 3072, 1024, 256, torch.bfloat16),
        (4, 4096, 512, 256, torch.float32),
        (4, 512, 320, 256, torch.bfloat16),
        (4, 1280, 512, 256, torch.bfloat16),
        (4, 512, 256, 128, torch.bfloat16),
        (3, 512, 256, 64, torch.float16),
    )
    for idx, (rows, hidden, inter, bs, dtype) in enumerate(shape_cases):
        down_bs = bs if inter % bs == 0 else 64
        num_slots = 16
        top_k = 5
        w = _make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            activation_fn="swiglu",
            dtype=dtype,
            device=device,
            seed=12310 + idx,
            up_block_size=bs,
            down_block_size=down_bs,
            code_bits=6.0,
        )
        w_i8 = _decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((rows, hidden), device=device, dtype=dtype) * 0.25
        # Craft routing so slot 0 is shared by all rows (multi-tile when rows > 4),
        # slot 1 gets min(3, rows) hits, slot 2 gets min(2, rows), and others get 1 hit.
        ids = torch.zeros((rows, top_k), device=device, dtype=torch.int64)
        for r in range(rows):
            ids[r, 0] = 0
            ids[r, 1] = 1 if r < 3 else (4 + r) % num_slots
            ids[r, 2] = 2 if r < 2 else (7 + r) % num_slots
            ids[r, 3] = (3 + r) % num_slots
            ids[r, 4] = (10 + r) % num_slots
        wts = torch.softmax(
            torch.randn((rows, top_k), device=device, dtype=torch.float32), dim=-1
        ).to(dtype)

        actual, launches = _record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts: _call_moe(x, w, ids, wts)
        )
        assert launches == [
            "rotate_quantize_rows_kernel",
            "moe_bucket_tokens_kernel",
            "trellis_moe_int8_batched_kernel",
            "int8_moe_activate_quant_kernel",
            "trellis_moe_int8_batched_kernel",
            "moe_m1_weighted_reduce_kernel",
        ], f"case {idx} (M={rows}, H={hidden}, I={inter}, bs={bs}): {launches}"
        expected_i8 = _call_moe(x, w_i8, ids, wts)
        if dtype in (torch.bfloat16, torch.float16):
            assert torch.equal(actual, expected_i8), f"bit-exact mismatch on case {idx}"
        else:
            torch.testing.assert_close(actual, expected_i8, atol=1e-6, rtol=1e-6)
        _assert_matches_reference(
            actual,
            _reference_for_weights(x, w_i8, ids, wts),
            weight_format="convrot_trellis",
            dtype=dtype,
        )

    _assert_rdna4_batched_edges_compile_and_graph(device)


def _repack_moe_fixture_with_gap(
    w_base: _MoEFixture,
    *,
    gap_bytes: int,
    block_size: int,
    dtype: torch.dtype,
) -> tuple[_MoEFixture, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack both MoE Trellis projections with ``gap_bytes`` padding between slots."""
    assert w_base.gate_up_slot_offsets is not None
    assert w_base.down_slot_offsets is not None
    assert w_base.gate_up_row_offsets is not None
    assert w_base.down_row_offsets is not None
    assert w_base.gate_up_block_scales is not None
    assert w_base.down_block_scales is not None
    assert w_base.gate_up_scale is not None
    assert w_base.down_scale is not None
    up_q, up_off = _repack_trellis_with_gap(
        w_base.gate_up_qdata,
        w_base.gate_up_row_offsets,
        w_base.gate_up_slot_offsets,
        w_base.gate_up_block_scales.shape[2],
        gap_bytes=gap_bytes,
    )
    dn_q, dn_off = _repack_trellis_with_gap(
        w_base.down_qdata,
        w_base.down_row_offsets,
        w_base.down_slot_offsets,
        w_base.down_block_scales.shape[2],
        gap_bytes=gap_bytes,
    )
    repacked = replace(
        w_base,
        gate_up=ConvRotTrellisTensor.from_quantized(
            up_q,
            w_base.gate_up_block_scales,
            w_base.gate_up_scale,
            w_base.gate_up_row_offsets,
            block_size=block_size,
            group_size=64,
            logical_dtype=dtype,
            slot_offsets=up_off,
        ),
        down=ConvRotTrellisTensor.from_quantized(
            dn_q,
            w_base.down_block_scales,
            w_base.down_scale,
            w_base.down_row_offsets,
            block_size=block_size,
            group_size=64,
            logical_dtype=dtype,
            slot_offsets=dn_off,
        ),
    )
    return repacked, up_q, up_off, dn_q, dn_off


def _assert_rdna4_bs256_invalid_slot_offsets_zeroed(
    w_gap8: _MoEFixture,
    up_q8: torch.Tensor,
    up_off8: torch.Tensor,
    dn_q8: torch.Tensor,
    dn_off8: torch.Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Verify invalid live GPU bs=256 slot_offsets zero the bad slot across all AMD kernels."""
    assert w_gap8.gate_up_block_scales is not None
    assert w_gap8.down_block_scales is not None
    assert w_gap8.gate_up_scale is not None
    assert w_gap8.down_scale is not None
    assert w_gap8.gate_up_row_offsets is not None
    assert w_gap8.down_row_offsets is not None

    def _with_offsets(
        up_q: torch.Tensor, up_so: torch.Tensor, dn_q: torch.Tensor, dn_so: torch.Tensor
    ) -> _MoEFixture:
        return replace(
            w_gap8,
            gate_up=ConvRotTrellisTensor.from_quantized(
                up_q,
                w_gap8.gate_up_block_scales,
                w_gap8.gate_up_scale,
                w_gap8.gate_up_row_offsets,
                block_size=256,
                group_size=64,
                logical_dtype=dtype,
                slot_offsets=up_so,
            ),
            down=ConvRotTrellisTensor.from_quantized(
                dn_q,
                w_gap8.down_block_scales,
                w_gap8.down_scale,
                w_gap8.down_row_offsets,
                block_size=256,
                group_size=64,
                logical_dtype=dtype,
                slot_offsets=dn_so,
            ),
        )

    slot_map_miss = torch.arange(8, device=device, dtype=torch.int64)
    slot_map_miss[1] = -1
    w_4b_fb = _with_offsets(
        _shift_qdata_by_4b(up_q8), up_off8.clone(), _shift_qdata_by_4b(dn_q8), dn_off8.clone()
    )
    assert w_4b_fb.gate_up_slot_offsets is not None
    assert w_4b_fb.down_slot_offsets is not None

    x1 = torch.randn((1, 1024), device=device, dtype=dtype) * 0.25
    x4 = torch.randn((4, 1024), device=device, dtype=dtype) * 0.25
    ids_m1_k6 = torch.tensor([[0, 2, 3, 4, 5, 1]], device=device, dtype=torch.int64)
    ids_m1_k5 = torch.tensor([[0, 2, 3, 4, 1]], device=device, dtype=torch.int64)
    ids_m1_k4 = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int64)
    ids_m1_k2 = torch.tensor([[0, 1]], device=device, dtype=torch.int64)
    ids_m4_k2 = torch.tensor([[0, 1], [2, 1], [1, 3], [0, 2]], device=device, dtype=torch.int64)
    wts_k6 = torch.full((1, 6), 1.0 / 6.0, device=device, dtype=dtype)
    wts_k5 = torch.full((1, 5), 0.2, device=device, dtype=dtype)
    wts_k4 = torch.full((1, 4), 0.25, device=device, dtype=dtype)
    wts_k2 = torch.full((1, 2), 0.5, device=device, dtype=dtype)
    wts_m4 = torch.full((4, 2), 0.5, device=device, dtype=dtype)

    ref_m1_k6 = _call_moe(x1, w_gap8, ids_m1_k6, wts_k6, expert_to_slot=slot_map_miss)
    ref_m1_k5 = _call_moe(x1, w_gap8, ids_m1_k5, wts_k5, expert_to_slot=slot_map_miss)
    ref_m1_k4 = _call_moe(x1, w_gap8, ids_m1_k4, wts_k4, expert_to_slot=slot_map_miss)
    ref_m1_k2 = _call_moe(x1, w_gap8, ids_m1_k2, wts_k2, expert_to_slot=slot_map_miss)
    ref_m4 = _call_moe(x4, w_gap8, ids_m4_k2, wts_m4, expert_to_slot=slot_map_miss)

    for mutate_down in (False, True):
        target_numel = dn_q8.numel() if mutate_down else up_q8.numel()
        bad_vals = (
            ("misaligned_4b", 4),
            ("oob_tail", target_numel - 4),
            ("oob_far", target_numel + 64),
            ("negative", -8),
        )
        for bad_kind, bad_val in bad_vals:
            up_so = up_off8.clone()
            dn_so = dn_off8.clone()
            (dn_so if mutate_down else up_so)[1] = bad_val
            w_bad = _with_offsets(up_q8, up_so, dn_q8, dn_so)
            assert torch.equal(_call_moe(x1, w_bad, ids_m1_k6, wts_k6), ref_m1_k6)
            assert torch.equal(_call_moe(x1, w_bad, ids_m1_k5, wts_k5), ref_m1_k5)
            assert torch.equal(_call_moe(x1, w_bad, ids_m1_k4, wts_k4), ref_m1_k4)
            assert torch.equal(_call_moe(x1, w_bad, ids_m1_k2, wts_k2), ref_m1_k2)
            assert torch.equal(_call_moe(x4, w_bad, ids_m4_k2, wts_m4), ref_m4)

            if bad_kind in ("misaligned_4b", "oob_tail"):
                w_4b_fb.gate_up_slot_offsets.copy_(up_so)
                w_4b_fb.down_slot_offsets.copy_(dn_so)
                out_fb, launches_fb = _record_triton_launches(
                    lambda: _call_moe(x4, w_4b_fb, ids_m4_k2, wts_m4)
                )
                assert launches_fb.count("trellis_moe_int8_dot4_gemv_kernel") == 2
                assert torch.equal(out_fb, ref_m4)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_TRELLIS_MOE_GPU_AVAILABLE and _is_rdna4_gpu()),
    reason="requires AMD RDNA4 ROCm GPU",
)
def test_gpu_rdna4_trellis_slot_offsets_align_and_bounds_guards() -> None:
    """Verify RDNA4 Trellis MoE 8B/4B slot_offsets alignment and buffer-length bounds guards."""
    torch.manual_seed(12401)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    # 1. 8B-aligned (non-16B) slot_offsets work bit-exact on bs=256 M=1 and M=4.
    w_base = _make_trellis_moe_weights(
        8,
        1024,
        512,
        group_size=64,
        activation_fn="swiglu",
        dtype=dtype,
        device=device,
        seed=12402,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_gap8, up_q8, up_off8, dn_q8, dn_off8 = _repack_moe_fixture_with_gap(
        w_base, gap_bytes=8, block_size=256, dtype=dtype
    )
    assert int(up_off8[1].item()) % 16 == 8
    assert int(dn_off8[1].item()) % 16 == 8
    w_gap8_i8 = _decode_trellis_moe_weights_to_int8(w_gap8)
    valid_cases = (
        (
            1,
            5,
            (
                "trellis_moe_int8_dot4_up_swiglu_kernel",
                "trellis_moe_int8_dot4_down_fused_coop_kernel",
            ),
        ),
        (
            1,
            2,
            (
                "trellis_moe_int8_dot4_up_swiglu_kernel",
                "trellis_moe_int8_dot4_down_fused_kernel",
            ),
        ),
        (4, 4, ("trellis_moe_int8_batched_kernel",)),
    )
    for rows, top_k, exp_kernels in valid_cases:
        x = torch.randn((rows, 1024), device=device, dtype=dtype) * 0.25
        ids = torch.arange(rows * top_k, device=device, dtype=torch.int64).view(rows, top_k) % 8
        wts = torch.softmax(torch.randn((rows, top_k), device=device), dim=-1).to(dtype)
        actual, launches = _record_triton_launches(
            lambda x=x, ids=ids, wts=wts: _call_moe(x, w_gap8, ids, wts)
        )
        for kname in exp_kernels:
            assert kname in launches
        expected_i8 = _call_moe(x, w_gap8_i8, ids, wts)
        if top_k < 4 or rows > 1:
            assert torch.equal(actual, expected_i8)
        else:
            _assert_matches_reference(
                actual,
                _reference_for_weights(x, w_gap8_i8, ids, wts),
                weight_format="convrot_trellis",
                dtype=dtype,
            )

    # 2. Live-mutated invalid bs=256 slot_offsets safely zero the bad slot across all AMD kernels.
    _assert_rdna4_bs256_invalid_slot_offsets_zeroed(
        w_gap8, up_q8, up_off8, dn_q8, dn_off8, dtype=dtype, device=device
    )

    # 3. bs=128 keeps 4B slot_offsets valid (gap=4) while guarding OOB / non-4B offsets.
    w_128 = _make_trellis_moe_weights(
        6,
        512,
        256,
        group_size=64,
        activation_fn="swiglu",
        dtype=dtype,
        device=device,
        seed=12403,
        up_block_size=128,
        down_block_size=128,
        code_bits=4.0,
    )
    w_128_g4, _, up_off4, dn_q4, dn_off4 = _repack_moe_fixture_with_gap(
        w_128, gap_bytes=4, block_size=128, dtype=dtype
    )
    assert int(up_off4[1].item()) % 8 == 4
    assert int(dn_off4[1].item()) % 8 == 4
    w_128_i8 = _decode_trellis_moe_weights_to_int8(w_128_g4)
    x_128 = torch.randn((4, 512), device=device, dtype=dtype) * 0.25
    ids_128 = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3]], device=device, dtype=torch.int64)
    wts_128 = torch.full((4, 2), 0.5, device=device, dtype=dtype)
    actual_128, launches_128 = _record_triton_launches(
        lambda: _call_moe(x_128, w_128_g4, ids_128, wts_128)
    )
    assert launches_128.count("trellis_moe_int8_batched_kernel") == 2
    assert torch.equal(actual_128, _call_moe(x_128, w_128_i8, ids_128, wts_128))

    slot_map_128 = torch.arange(6, device=device, dtype=torch.int64)
    slot_map_128[1] = -1
    ref_128_miss = _call_moe(x_128, w_128_g4, ids_128, wts_128, expert_to_slot=slot_map_128)
    assert w_128_g4.down_slot_offsets is not None
    for bad_val in (2, dn_q4.numel(), -4):
        w_128_g4.down_slot_offsets[1] = bad_val
        assert torch.equal(_call_moe(x_128, w_128_g4, ids_128, wts_128), ref_128_miss)
    torch.cuda.synchronize()
