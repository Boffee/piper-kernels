"""Host planning, scratch allocation, and finalization for ConvRot INT8 head epilogues."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import torch
import triton

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import acquire_last_cta_counters, device_context
from piper_kernels._triton.targets import AcceleratorTarget

from ._backend import select_vendor_backend
from .kernels.head_epilogue import (
    convrot_int8_quantize_head_groups_kernel,
    convrot_int8_quantize_head_stride64_kernel,
)

_DEFAULT_LAST_CTA_MAX_TOKENS = 16
_DEFAULT_PDL_MAX_TOKENS = 16
_STRIDE64_MAX_IN_FEATURES = 4096
_EMPTY_EPILOGUE_KWARGS: Mapping[str, object] = MappingProxyType({})


def _convrot_head_flags(
    *,
    q_heads: int,
    head_dim: int,
    group_size: int,
    has_input_scale: bool,
) -> tuple[bool, bool, bool]:
    """Return ``(use_fused, needs_stride64, needs_rot_buf)`` for a head-per-CTA epilogue."""
    use_fused = group_size > 0 and (
        (group_size <= head_dim)
        or (
            group_size == 256
            and head_dim == 128
            and (q_heads * head_dim) <= _STRIDE64_MAX_IN_FEATURES
        )
    )
    needs_stride64 = use_fused and (group_size == 256) and (head_dim == 128)
    needs_rot_buf = use_fused and ((not has_input_scale) or needs_stride64)
    return use_fused, needs_stride64, needs_rot_buf


def convrot_head_needs_rot_buf(
    *,
    q_heads: int,
    head_dim: int,
    group_size: int,
    has_input_scale: bool,
) -> bool:
    """Return whether a head-per-CTA ConvRot epilogue requires a rotated FP32 staging buffer."""
    return _convrot_head_flags(
        q_heads=q_heads,
        head_dim=head_dim,
        group_size=group_size,
        has_input_scale=has_input_scale,
    )[2]


@dataclass(frozen=True, slots=True)
class ConvRotHeadEpiloguePlan:
    """Resolved schedule flags for a head-per-CTA ConvRot INT8 epilogue."""

    use_fused: bool
    needs_stride64: bool
    needs_rot_buf: bool
    use_last_cta: bool
    group_size: int
    h4_groups: int
    q_heads: int
    num_heads_pad: int
    has_static_scale: bool
    accel_backend: Literal["cuda", "hip"]
    use_pdl: bool
    reciprocal_scale: bool

    def reduce_constexprs(self) -> dict[str, object]:
        """Return ConvRot epilogue constexpr kwargs for a head-per-CTA reduce kernel."""
        return {
            "convrot_h4_groups": self.h4_groups,
            "needs_stride64": self.needs_stride64,
            "has_static_scale": self.has_static_scale,
            "use_last_cta_quant": self.use_last_cta,
            "num_heads_pad": self.num_heads_pad,
            "accelerator_backend": self.accel_backend,
            "pdl_launch_dependents": self.use_pdl,
        }

    def quant_launch_kwargs(self) -> dict[str, object]:
        """Return PDL / AMD LDS-fence launch kwargs for the active parallel quant kernel."""
        if not (self.needs_rot_buf and not self.use_last_cta):
            return {}
        if self.use_pdl:
            return {
                "pdl_wait": True,
                "pdl_launch_dependents": True,
                "launch_pdl": True,
            }
        return lds_only_fence_options(
            AcceleratorTarget(self.accel_backend), allow=self.needs_stride64
        )


def plan_convrot_head_epilogue(
    *,
    batch: int,
    seq_q: int,
    q_heads: int,
    head_dim: int,
    group_size: int,
    has_input_scale: bool,
    target: AcceleratorTarget,
    use_last_cta: bool | None = None,
    pdl_max_tokens: int | None = None,
) -> ConvRotHeadEpiloguePlan:
    """Resolve fused head-epilogue mode, cross-head stride-64 flag, last-CTA, and PDL."""
    backend = select_vendor_backend(target)
    use_fused, needs_stride64, needs_rot_buf = _convrot_head_flags(
        q_heads=q_heads,
        head_dim=head_dim,
        group_size=group_size,
        has_input_scale=has_input_scale,
    )
    total_tokens = batch * seq_q
    # AMD RDNA4 benefits from single-launch last-CTA fusion; NVIDIA prefers parallel quant + PDL.
    resolved_last_cta = (
        (
            backend.prefer_last_cta_head_epilogue
            and needs_rot_buf
            and (total_tokens <= _DEFAULT_LAST_CTA_MAX_TOKENS)
        )
        if use_last_cta is None
        else (needs_rot_buf and use_last_cta)
    )
    pdl_cap = _DEFAULT_PDL_MAX_TOKENS if pdl_max_tokens is None else pdl_max_tokens
    # Gate PDL on the host and emit unconditional PREEXIT (pdl_max_grid_x=0): on Blackwell SM120,
    # predicated `@!P0 PREEXIT` stalls overlap on 512-CTA grids and specializes cubins per q_heads.
    use_pdl = (
        use_fused
        and (not resolved_last_cta)
        and backend.use_pdl(target)
        and (pdl_cap > 0)
        and (total_tokens <= pdl_cap)
    )
    return ConvRotHeadEpiloguePlan(
        use_fused=use_fused,
        needs_stride64=needs_stride64,
        needs_rot_buf=needs_rot_buf,
        use_last_cta=resolved_last_cta,
        group_size=group_size,
        h4_groups=min(group_size, head_dim) if use_fused else 0,
        q_heads=q_heads,
        num_heads_pad=triton.next_power_of_2(q_heads) if resolved_last_cta else 1,
        has_static_scale=use_fused and has_input_scale,
        accel_backend=backend.accelerator_backend,
        use_pdl=use_pdl,
        reciprocal_scale=backend.reciprocal_scale,
    )


@dataclass(frozen=True, slots=True)
class ConvRotHeadEpilogue:
    """Bound head-per-CTA ConvRot epilogue owning plan, scratch, kernel kwargs, and finalizer."""

    plan: ConvRotHeadEpiloguePlan
    reduce_dst: torch.Tensor
    kernel_kwargs: Mapping[str, object]
    _rot_buf: torch.Tensor
    _grp_amax: torch.Tensor
    _static_scale_arg: torch.Tensor
    _final_out: torch.Tensor
    _final_qscale: torch.Tensor
    _total_tokens: int
    _head_dim: int

    @classmethod
    def prepare(
        cls,
        query: torch.Tensor,
        *,
        final_out: torch.Tensor,
        final_qscale: torch.Tensor,
        group_size: int,
        input_scale: torch.Tensor | None = None,
        target: AcceleratorTarget | None = None,
        use_last_cta: bool | None = None,
        pdl_max_tokens: int | None = None,
    ) -> ConvRotHeadEpilogue:
        """Plan and allocate scratch buffers/counters for one head-epilogue launch."""
        batch, seq_q, q_heads, head_dim = query.shape
        total_tokens = batch * seq_q
        dev = query.device
        resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
        plan = plan_convrot_head_epilogue(
            batch=batch,
            seq_q=seq_q,
            q_heads=q_heads,
            head_dim=head_dim,
            group_size=group_size,
            has_input_scale=input_scale is not None,
            target=resolved_target,
            use_last_cta=use_last_cta,
            pdl_max_tokens=pdl_max_tokens,
        )
        reduce_dst = (
            torch.empty((batch, seq_q, q_heads, head_dim), dtype=query.dtype, device=dev)
            if (group_size > 0 and not plan.use_fused)
            else final_out
        )
        rot_buf = (
            torch.empty((total_tokens * q_heads, head_dim), dtype=torch.float32, device=dev)
            if plan.needs_rot_buf
            else final_qscale
        )
        grp_amax = (
            torch.empty((total_tokens, q_heads), dtype=torch.float32, device=dev)
            if (plan.needs_rot_buf and not plan.needs_stride64)
            else final_qscale
        )
        static_scale_arg = input_scale if input_scale is not None else final_qscale
        if plan.use_fused:
            done_cnt: torch.Tensor | None = None
            if plan.use_last_cta:
                with device_context(dev):
                    done_cnt = acquire_last_cta_counters(dev, total_tokens)
            kernel_kwargs: Mapping[str, object] = {
                "rot_buf_ptr": rot_buf,
                "grp_amax_ptr": grp_amax,
                "done_cnt_ptr": done_cnt,
                "static_scale_ptr": static_scale_arg,
                "scale_ptr": final_qscale,
                **plan.reduce_constexprs(),
            }
        else:
            kernel_kwargs = _EMPTY_EPILOGUE_KWARGS
        return cls(
            plan=plan,
            reduce_dst=reduce_dst,
            kernel_kwargs=kernel_kwargs,
            _rot_buf=rot_buf,
            _grp_amax=grp_amax,
            _static_scale_arg=static_scale_arg,
            _final_out=final_out,
            _final_qscale=final_qscale,
            _total_tokens=total_tokens,
            _head_dim=head_dim,
        )

    def finalize(self) -> torch.Tensor | None:
        """Finish fused head quantization, or return ``reduce_dst`` for standalone prep."""
        if self._total_tokens == 0:
            return None
        plan = self.plan
        if plan.needs_rot_buf and not plan.use_last_cta:
            recip_scale = plan.reciprocal_scale
            quant_kwargs = plan.quant_launch_kwargs()
            with device_context(self._rot_buf.device):
                if plan.needs_stride64:
                    num_groups = plan.q_heads // 2
                    num_groups_pad = triton.next_power_of_2(num_groups)
                    convrot_int8_quantize_head_stride64_kernel[(self._total_tokens,)](
                        self._rot_buf,
                        self._static_scale_arg,
                        self._final_out,
                        self._final_qscale,
                        num_groups,
                        num_groups_pad=num_groups_pad,
                        has_static_scale=plan.has_static_scale,
                        recip_scale=recip_scale,
                        num_warps=min(8, max(2, num_groups_pad // 2)),
                        **quant_kwargs,
                    )
                    return None
                convrot_int8_quantize_head_groups_kernel[(self._total_tokens * plan.q_heads,)](
                    self._rot_buf,
                    self._grp_amax,
                    self._final_out,
                    self._final_qscale,
                    plan.q_heads,
                    num_heads_pad=triton.next_power_of_2(plan.q_heads),
                    head_dim=self._head_dim,
                    recip_scale=recip_scale,
                    num_warps=1,
                    **quant_kwargs,
                )
            return None
        if plan.group_size > 0 and not plan.use_fused:
            return self.reduce_dst
        return None


__all__ = [
    "ConvRotHeadEpilogue",
    "ConvRotHeadEpiloguePlan",
    "convrot_head_needs_rot_buf",
    "plan_convrot_head_epilogue",
]
