"""NVIDIA SM12x zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV handoff interface for Trellis v4.

TODO(trellis-v4): Port ``trellis_moe_dp4a_w8a8_gemv_kernel``, ``launch_trellis_w8a8_proj``,
and ``compile_moe_w8a8_gemv`` to Trellis v4 (V=2, L=18, circular wrap, Fix8+Rnd, no
``needs_w2``) and re-enable ``select_trellis_w8a8_gemv_schedule`` in ``policy.py``.
"""

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.primitives import TritonCompileFn, default_triton_compile

from .._routing_triton import ChunkRouting
from .policy import NvidiaMoeW8A8GemvSchedule


def launch_trellis_w8a8_proj(  # noqa: PLR0913 - mirrors MoE projection launcher
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    qdata: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    slot_offsets: torch.Tensor | None,
    block_size: int,
    routing: ChunkRouting,
    output: torch.Tensor,
    *,
    out_features: int,
    num_slots: int,
    split_k: int,
    batched: bool,
    per_expert_input: bool,
    is_splitk: bool,
    write_raw_int32: bool,
    schedule: NvidiaMoeW8A8GemvSchedule,
) -> None:
    """Raise ``NotImplementedError`` until the parallel SM12x Trellis v4 port lands."""
    del (
        x_q,
        x_scale,
        qdata,
        block_scales,
        row_scale,
        row_offsets,
        slot_offsets,
        block_size,
        routing,
        output,
        out_features,
        num_slots,
        split_k,
        batched,
        per_expert_input,
        is_splitk,
        write_raw_int32,
        schedule,
    )
    raise NotImplementedError(
        "Trellis v4 NVIDIA SM12x Gluon dp4a W8A8 MoE GEMV is pending the parallel SM12x port."
    )


def compile_moe_w8a8_gemv(  # noqa: PLR0913 - mirrors MoE offline compiler interface
    target: GPUTarget,
    *,
    schedule: NvidiaMoeW8A8GemvSchedule,
    block_size: int,
    bytes_per_block: int | None,
    logical_dtype: torch.dtype,
    variable_rows: bool,
    has_slot_offsets: bool,
    has_slot_map: bool,
    batched: bool,
    per_expert_input: bool,
    is_splitk: bool,
    write_raw_int32: bool,
    has_tail_bytes: bool,
    bucket_block_m: int | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Raise ``NotImplementedError`` until the parallel SM12x Trellis v4 port lands."""
    del (
        target,
        schedule,
        block_size,
        bytes_per_block,
        logical_dtype,
        variable_rows,
        has_slot_offsets,
        has_slot_map,
        batched,
        per_expert_input,
        is_splitk,
        write_raw_int32,
        has_tail_bytes,
        bucket_block_m,
        compile_fn,
    )
    raise NotImplementedError(
        "Trellis v4 NVIDIA SM12x Gluon dp4a W8A8 MoE GEMV is pending the parallel SM12x port."
    )


__all__ = ["compile_moe_w8a8_gemv", "launch_trellis_w8a8_proj"]
