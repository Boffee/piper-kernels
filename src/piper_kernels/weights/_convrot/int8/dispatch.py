"""Host vendor-door routing, activation prep, and head-epilogue launchers for ConvRot INT8."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import torch
import triton

from piper_kernels._input_activations import (
    Activation,
    activation_kernel_kwargs,
    activation_name,
    activation_width,
)
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import supports_warp32_rotation, warp32_launch_config
from piper_kernels._triton.runtime import acquire_last_cta_counters, device_context
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels.weights._convrot.int8._packing import fused_preparation_chunks
from piper_kernels.weights._convrot.kernels import (
    convrot_quantize_head_groups_kernel,
    convrot_quantize_head_stride64_kernel,
)

from ._amd import backend as _amd_backend
from ._nvidia import backend as _nvidia_backend
from .kernels.quantize import (
    convrot_int8_quantize_rows_kernel,
    convrot_int8_quantize_split_k_rows_kernel,
    convrot_int8_rotate_quantize_rows_kernel,
    convrot_int8_rotate_quantize_split_k_kernel,
    convrot_int8_rotate_quantize_streaming_rows_kernel,
)

_SPLIT_K_BLOCK_K = 1024
_SPLIT_K_REDUCE_BLOCK = 256
_SPLIT_K_NUM_WARPS = 4
_SPLIT_K_WORKSPACE_BYTES = 32 * 1024 * 1024
_STREAMING_K_BLOCK_K = 2048
_STREAMING_K_NUM_WARPS = 8
_DEFAULT_STREAMING_MIN_ROWS = 128

type VendorBackend = _amd_backend.AmdBackend | _nvidia_backend.NvidiaBackend


def select_vendor_backend(target: AcceleratorTarget) -> VendorBackend:
    """Return the static NVIDIA or AMD capability backend for ``target``."""
    if target.is_amd_hip:
        return _amd_backend.BACKEND
    return _nvidia_backend.BACKEND


def use_convrot_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ConvRot INT8 prep kernels should emit PDL dependent launches."""
    return select_vendor_backend(target).use_pdl(target)


def fused_rotate_quantize_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    group_size: int,
    *,
    activation: Activation | None = None,
    input_scale: torch.Tensor | None = None,
    num_warps: int | None = None,  # noqa: ARG001 - LinearBackend protocol compatibility
    target: AcceleratorTarget | None = None,
) -> None:
    """Rotate and quantize to ``input_qdata`` in a single in-register pass.

    Shared by NVIDIA SM80+ and AMD RDNA4 launchers. ``input_qdata`` defines the
    activated row width; SwiGLU requires a raw ``[gate | up]`` (or ``[up | gate]``
    when ``up_first=True``) input with twice that width.
    """
    if input.ndim != 2 or input_qdata.ndim != 2:
        raise ValueError(
            "fused preparation tensors must be 2-D, "
            f"got shapes {tuple(input.shape)} and {tuple(input_qdata.shape)}"
        )
    m, k = input_qdata.shape
    expected_input_shape = (m, k * activation_width(activation))
    if tuple(input.shape) != expected_input_shape:
        raise ValueError(
            f"fused preparation input must have shape {expected_input_shape}, "
            f"got {tuple(input.shape)}"
        )
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    fused_chunks = fused_preparation_chunks(k)
    if fused_chunks is None:
        raise ValueError(f"fused preparation does not support row width {k}")
    chunk_count, chunk_size = fused_chunks
    use_warp32, launch_warps, grid_x = warp32_launch_config(
        resolved,
        m,
        chunk_size,
        group_size,
        default_num_warps=4,
        num_wgps=device_multiprocessor_count(input.device),
    )
    if not use_warp32:
        raise ValueError(f"ConvRot INT8 preparation has no optimized policy for {resolved}")
    backend = select_vendor_backend(resolved)
    rows_arg: int | None = m if backend.pass_fused_rotate_rows else None
    with device_context(input.device):
        convrot_int8_rotate_quantize_rows_kernel[(grid_x,)](
            input,
            input_qdata,
            row_scales,
            k,
            chunk_size=chunk_size,
            num_chunks=chunk_count,
            group_size=group_size,
            activation_fn=activation_name(activation),
            accelerator_backend=resolved.backend,
            static_scale_ptr=input_scale,
            up_first=False if activation is None else activation._up_first,
            **activation_kernel_kwargs(activation),
            rows=rows_arg,
            pdl_launch_dependents=backend.use_pdl(resolved),
            num_warps=launch_warps,
            **lds_only_fence_options(backend.lds_only_fences),
        )


def _fill_empty_k_scales(
    row_scales: torch.Tensor,
    input_scale: torch.Tensor | None,
) -> None:
    if input_scale is None:
        row_scales.fill_(1e-30)
    else:
        row_scales.copy_(input_scale.reshape(()).expand_as(row_scales))


def rotate_quantize_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    group_size: int,
    *,
    activation: Activation | None = None,
    input_scale: torch.Tensor | None = None,
    target: AcceleratorTarget | None = None,
    streaming_min_rows: int = _DEFAULT_STREAMING_MIN_ROWS,
) -> None:
    """Rotate and quantize any supported width via single-pass or split/streaming-K."""
    m, k = input_qdata.shape
    if m == 0:
        return
    if k == 0:
        _fill_empty_k_scales(row_scales, input_scale)
        return
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    fused_chunks = fused_preparation_chunks(k)
    if fused_chunks is not None and supports_warp32_rotation(resolved, fused_chunks[1], group_size):
        fused_rotate_quantize_input(
            input,
            input_qdata,
            row_scales,
            group_size,
            activation=activation,
            input_scale=input_scale,
            target=resolved,
        )
        return
    split_rotate_quantize_input(
        input,
        input_qdata,
        row_scales,
        group_size,
        activation=activation,
        input_scale=input_scale,
        target=resolved,
        streaming_min_rows=streaming_min_rows,
    )


def split_rotate_quantize_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    group_size: int,
    *,
    activation: Activation | None = None,
    input_scale: torch.Tensor | None = None,
    target: AcceleratorTarget | None = None,
    streaming_min_rows: int = _DEFAULT_STREAMING_MIN_ROWS,
) -> None:
    """Rotate and quantize wide rows via single-pass static, streaming-K, or split-K tiling."""
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    m, k = input_qdata.shape
    if m == 0:
        return
    if k == 0:
        _fill_empty_k_scales(row_scales, input_scale)
        return
    num_tiles = triton.cdiv(k, _SPLIT_K_BLOCK_K)
    has_static = input_scale is not None
    act_fn = activation_name(activation)
    up_first = False if activation is None else activation._up_first
    act_kwargs = activation_kernel_kwargs(activation)
    split_warp32 = supports_warp32_rotation(resolved, _SPLIT_K_BLOCK_K, group_size)
    backend = select_vendor_backend(resolved)
    fence_opts = lds_only_fence_options(backend.lds_only_fences)
    with device_context(input.device):
        if has_static:
            convrot_int8_rotate_quantize_split_k_kernel[(m, num_tiles)](
                input,
                None,
                None,
                input_qdata,
                row_scales,
                input_scale,
                m,
                k,
                num_tiles,
                block_k=_SPLIT_K_BLOCK_K,
                group_size=group_size,
                activation_fn=act_fn,
                accelerator_backend=resolved.backend,
                up_first=up_first,
                has_static_scale=True,
                **act_kwargs,
                use_warp32=split_warp32,
                num_warps=_SPLIT_K_NUM_WARPS,
                **fence_opts,
            )
            return

        if m >= streaming_min_rows:
            stream_warp32 = supports_warp32_rotation(resolved, _STREAMING_K_BLOCK_K, group_size)
            convrot_int8_rotate_quantize_streaming_rows_kernel[(m,)](
                input,
                input_qdata,
                row_scales,
                m,
                k,
                block_k=_STREAMING_K_BLOCK_K,
                group_size=group_size,
                activation_fn=act_fn,
                accelerator_backend=resolved.backend,
                up_first=up_first,
                **act_kwargs,
                use_warp32=stream_warp32,
                num_warps=_STREAMING_K_NUM_WARPS,
                **fence_opts,
            )
            return

        chunk_rows = min(m, max(1, _SPLIT_K_WORKSPACE_BYTES // (k * 4)))
        rot_buf = torch.empty((chunk_rows, k), device=input.device, dtype=torch.float32)
        partial_amax = torch.empty(
            (chunk_rows, num_tiles), device=input.device, dtype=torch.float32
        )
        for start in range(0, m, chunk_rows):
            stop = min(start + chunk_rows, m)
            n_rows = stop - start
            convrot_int8_rotate_quantize_split_k_kernel[(n_rows, num_tiles)](
                input[start:stop],
                rot_buf,
                partial_amax,
                None,
                None,
                None,
                n_rows,
                k,
                num_tiles,
                block_k=_SPLIT_K_BLOCK_K,
                group_size=group_size,
                activation_fn=act_fn,
                accelerator_backend=resolved.backend,
                up_first=up_first,
                has_static_scale=False,
                **act_kwargs,
                use_warp32=split_warp32,
                num_warps=_SPLIT_K_NUM_WARPS,
                **fence_opts,
            )
            convrot_int8_quantize_split_k_rows_kernel[(n_rows, num_tiles)](
                rot_buf,
                partial_amax,
                input_qdata[start:stop],
                row_scales[start:stop],
                n_rows,
                k,
                num_tiles,
                block_k=_SPLIT_K_BLOCK_K,
                reduce_block=_SPLIT_K_REDUCE_BLOCK,
                accelerator_backend=resolved.backend,
                num_warps=_SPLIT_K_NUM_WARPS,
            )


def quantize_input(
    rotated: torch.Tensor,
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    input_scale: torch.Tensor | None = None,
    num_warps: int,
    target: AcceleratorTarget | None = None,
) -> None:
    """Apply the portable split-path rowwise quantization."""
    resolved = AcceleratorTarget.from_device(rotated.device) if target is None else target
    backend = select_vendor_backend(resolved)
    m, k = rotated.shape
    with device_context(rotated.device):
        convrot_int8_quantize_rows_kernel[(m,)](
            rotated,
            input_qdata,
            row_scales,
            k,
            block_size=max(128, triton.next_power_of_2(k)),
            reciprocal_scale=backend.reciprocal_scale,
            static_scale_ptr=input_scale,
            num_warps=num_warps,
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
    lds_only_fences: bool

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
        return lds_only_fence_options(self.lds_only_fences, allow=self.needs_stride64)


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
        lds_only_fences=backend.lds_only_fences,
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
    _input_scale: torch.Tensor | None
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
            _input_scale=input_scale,
            _total_tokens=total_tokens,
            _head_dim=head_dim,
        )

    def finalize(self) -> None:
        """Finish ConvRot INT8 quantization when not already completed inside the head kernel."""
        if self._total_tokens == 0:
            return
        plan = self.plan
        if plan.needs_rot_buf and not plan.use_last_cta:
            recip_scale = plan.reciprocal_scale
            quant_kwargs = plan.quant_launch_kwargs()
            with device_context(self._rot_buf.device):
                if plan.needs_stride64:
                    num_groups = plan.q_heads // 2
                    num_groups_pad = triton.next_power_of_2(num_groups)
                    convrot_quantize_head_stride64_kernel[(self._total_tokens,)](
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
                    return
                convrot_quantize_head_groups_kernel[(self._total_tokens * plan.q_heads,)](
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
        elif plan.group_size > 0 and not plan.use_fused:
            in_features = plan.q_heads * self._head_dim
            rotate_quantize_input(
                self.reduce_dst.reshape(self._total_tokens, in_features),
                self._final_out.reshape(self._total_tokens, in_features),
                self._final_qscale.reshape(self._total_tokens),
                plan.group_size,
                input_scale=self._input_scale,
            )


__all__ = [
    "ConvRotHeadEpilogue",
    "ConvRotHeadEpiloguePlan",
    "VendorBackend",
    "convrot_head_needs_rot_buf",
    "fused_rotate_quantize_input",
    "plan_convrot_head_epilogue",
    "quantize_input",
    "rotate_quantize_input",
    "select_vendor_backend",
    "split_rotate_quantize_input",
    "use_convrot_pdl",
]
