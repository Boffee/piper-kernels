"""NVIDIA SM12x zero-SMEM Gluon ``dp4a`` W8A8 Linear GEMV handoff interface for Trellis v4.

TODO(trellis-v4): Port ``trellis_dp4a_w8a8_gemv_kernel``, ``launch_w8a8_gemv``, and
``compile_w8a8_gemv`` to Trellis v4 (V=2, L=18, circular wrap, Fix8+Rnd, no ``needs_w2``)
and re-enable ``select_w8a8_gemv_schedule`` in ``policy.py``.
"""

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.primitives import TritonCompileFn, default_triton_compile
from piper_kernels.trellis._layout import TrellisLayout

from .policy import NvidiaW8A8GemvSchedule


def launch_w8a8_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    block_size: int,
    schedule: NvidiaW8A8GemvSchedule,
) -> bool:
    """Return ``False`` to fall back to shared v4 Triton decode + ConvRotInt8 until ported."""
    del (
        input_qdata,
        input_scale,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        output,
        block_size,
        schedule,
    )
    return False


def compile_w8a8_gemv(
    target: GPUTarget,
    *,
    schedule: NvidiaW8A8GemvSchedule,
    block_size: int,
    layout: TrellisLayout,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    variable_rows: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> dict[str, triton.compiler.CompiledKernel]:
    """Raise ``NotImplementedError`` until the parallel SM12x Trellis v4 port lands."""
    del target, schedule, block_size, layout, input_dtype, bias_dtype, variable_rows, compile_fn
    raise NotImplementedError(
        "Trellis v4 NVIDIA SM12x Gluon dp4a W8A8 linear GEMV is pending the parallel SM12x port."
    )


__all__ = ["compile_w8a8_gemv", "launch_w8a8_gemv"]
