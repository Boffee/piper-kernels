"""NVIDIA execution planning for dense Piper Attention.

Every supported NVIDIA target (SM8x and SM12x) runs the ``cp.async`` Gluon
kernel with per-thread Q/K scales, derived V log-scale bounds, per-chunk FP32
``k_bias`` computed directly from SMEM Q and ``key_center``, and packed UINT8
probability conversion. Ragged lengths reuse one compiled kernel.

- D64 gives each warp 32 query rows (``block_m=128``) and quantizes
  floating-point Q in the kernel prologue. On SM12x, windowed D64 uses
  ``block_m=64`` to eliminate register spills and halve window-boundary work;
  on SM8x, pre-quantized causal D64 uses ``block_m=64`` to trim diagonal work.
- D128 gives each warp 16 query rows (``block_m=64``) and keeps separate Q
  preparation. SM8x applies a 232-register cap to retain two CTAs per SM; SM12x
  runs uncapped to avoid windowed spills while still fitting two CTAs per SM.
"""

from dataclasses import asdict, dataclass

from piper_kernels._triton.targets import AcceleratorTarget

from .._validation import WindowMode, resolve_window_mode

BLOCK_M_VALUES = (64, 128)


@dataclass(frozen=True, slots=True)
class PiperAttentionExecutionPlan:
    """Host-side launch choices for NVIDIA dense Piper Attention."""

    block_m: int
    max_registers: int | None = None
    fuse_query_quantization: bool = False
    output_ctas_per_sm: int = 0

    def __post_init__(self) -> None:
        if self.block_m not in BLOCK_M_VALUES:
            raise ValueError("Piper Attention block_m must be 64 or 128")
        if self.max_registers is not None and (
            isinstance(self.max_registers, bool)
            or not isinstance(self.max_registers, int)
            or not 64 <= self.max_registers <= 255
        ):
            raise ValueError("Piper Attention max_registers must be None or an integer in 64..255")
        if (
            isinstance(self.output_ctas_per_sm, bool)
            or not isinstance(self.output_ctas_per_sm, int)
            or self.output_ctas_per_sm < 0
        ):
            raise ValueError("Piper Attention output_ctas_per_sm must be a nonnegative integer")

    def as_dict(self) -> dict[str, object]:
        """Return execution choices as serializable benchmark metadata."""
        return asdict(self)


def supports_target(target: AcceleratorTarget) -> bool:
    """Require the NVIDIA MMAv2 lowering handled by the mixed-sign extension."""
    return target.supports_uint8_int8_mma


def supports_quantized_query(target: AcceleratorTarget) -> bool:
    """Return whether NVIDIA ``target`` supports native quantized-query dense Piper."""
    return target.is_cuda_capability(12) or target.is_cuda_capability(8, 9)


def select_execution_plan(
    target: AcceleratorTarget,
    *,
    head_dim: int,
    is_causal: bool = False,
    quantized_query: bool = False,
    window_mode: WindowMode | None = None,
) -> PiperAttentionExecutionPlan:
    """Select the NVIDIA Gluon launch plan from target, head width, and window mode.

    ``quantized_query`` selects a plan for Q that a fused producer already quantized.
    """
    resolved_mode = resolve_window_mode(is_causal, window_mode)
    wide = head_dim == 128
    if target.is_sm12x:
        return PiperAttentionExecutionPlan(
            block_m=64 if wide or resolved_mode == "windowed" else 128,
            max_registers=None,
            fuse_query_quantization=not wide and not quantized_query,
            # Measured four-warp noncausal kernels fit two CTAs per SM on SM12x.
            # Zero leaves output chunk planning independent of device occupancy.
            output_ctas_per_sm=2 if resolved_mode == "none" else 0,
        )
    return PiperAttentionExecutionPlan(
        block_m=64 if wide or (resolved_mode == "causal" and quantized_query) else 128,
        max_registers=232 if wide else None,
        fuse_query_quantization=not wide and not quantized_query,
        output_ctas_per_sm=0,
    )
