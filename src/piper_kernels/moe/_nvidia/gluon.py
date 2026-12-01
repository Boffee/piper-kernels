"""NVIDIA SM12x Gluon SMEM W8A8 ``mma_v2`` MoE handoff interface for Trellis v4.

TODO(trellis-v4): Port ``trellis_moe_gluon_w8a8_kernel``, ``launch_moe_gluon_w8a8``, and
``compile_moe_gluon_w8a8`` to Trellis v4 (V=2, L=18, circular wrap, Fix8+Rnd, no ``needs_w2``)
and re-enable ``select_trellis_gluon_w8a8_schedule`` in ``policy.py``.
"""

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.primitives import TritonCompileFn, default_triton_compile
from piper_kernels.trellis._layout import TrellisLayout

from .._routing_triton import PrefillBuckets
from .policy import NvidiaMoeGluonW8A8Schedule


def launch_moe_gluon_w8a8(  # noqa: PLR0913 - mirrors MoE grouped GEMM launcher
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    qdata: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    buckets: PrefillBuckets,
    output: torch.Tensor,
    *,
    block_size: int,
    schedule: NvidiaMoeGluonW8A8Schedule,
    row_offsets: torch.Tensor | None = None,
    slot_offsets: torch.Tensor | None = None,
    top_k: int = 1,
    gather_free: bool = False,
) -> None:
    """Raise ``NotImplementedError`` until the parallel SM12x Trellis v4 port lands."""
    del (
        x_q,
        x_scale,
        qdata,
        block_scales,
        row_scale,
        buckets,
        output,
        block_size,
        schedule,
        row_offsets,
        slot_offsets,
        top_k,
        gather_free,
    )
    raise NotImplementedError(
        "Trellis v4 NVIDIA SM12x Gluon SMEM W8A8 MoE is pending the parallel SM12x port."
    )


def compile_moe_gluon_w8a8(
    target: GPUTarget,
    *,
    schedule: NvidiaMoeGluonW8A8Schedule,
    block_size: int,
    layout: TrellisLayout,
    out_dtype: torch.dtype,
    variable_rows: bool = False,
    has_slot_offsets: bool = False,
    gather_free: bool = False,
    has_tail_bytes: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Raise ``NotImplementedError`` until the parallel SM12x Trellis v4 port lands."""
    del (
        target,
        schedule,
        block_size,
        layout,
        out_dtype,
        variable_rows,
        has_slot_offsets,
        gather_free,
        has_tail_bytes,
        compile_fn,
    )
    raise NotImplementedError(
        "Trellis v4 NVIDIA SM12x Gluon SMEM W8A8 MoE is pending the parallel SM12x port."
    )


__all__ = ["compile_moe_gluon_w8a8", "launch_moe_gluon_w8a8"]
