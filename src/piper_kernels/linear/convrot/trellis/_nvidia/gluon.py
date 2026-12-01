"""NVIDIA SM12x Gluon SMEM W8A8 ``mma_v2`` Linear handoff interface for Trellis v4.

TODO(trellis-v4): Port ``trellis_gluon_w8a8_kernel``, ``launch_w8a8``, and
``compile_gluon_w8a8`` to Trellis v4 (V=2, L=18, circular wrap, Fix8+Rnd, no ``needs_w2``)
and re-enable ``select_gluon_w8a8_schedule`` in ``policy.py``.
"""

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.primitives import TritonCompileFn, default_triton_compile
from piper_kernels.trellis._layout import TrellisLayout

from .._policy import GluonW8A8Launch
from .policy import NvidiaGluonW8A8Schedule

REDUCE_BLOCK_N = 128


def launch_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor,
    output: torch.Tensor,
    *,
    launch: GluonW8A8Launch,
    schedule: NvidiaGluonW8A8Schedule,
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
        launch,
        schedule,
    )
    return False


def compile_gluon_w8a8(
    target: GPUTarget,
    *,
    schedule: NvidiaGluonW8A8Schedule,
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
        "Trellis v4 NVIDIA SM12x Gluon SMEM W8A8 linear is pending the parallel SM12x port."
    )


__all__ = ["REDUCE_BLOCK_N", "compile_gluon_w8a8", "launch_w8a8"]
