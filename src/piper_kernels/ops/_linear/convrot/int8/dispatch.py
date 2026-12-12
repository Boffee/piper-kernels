"""Shared host orchestration and target selection for ConvRot INT8 linear execution.

Vendor modules supply tuning selection and GPU kernel launchers; shared buffer
allocation, operand reshaping, validation, and residual-epilogue fallback live
once in :class:`LinearBackend`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol

import torch
import triton

from piper_kernels._input_activations import (
    ActivationSpec,
    apply_activation_spec,
    input_activation_width,
    validate_activation_spec,
)
from piper_kernels._residual import ResidualAdd
from piper_kernels._residual.triton import apply_residual_add
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear._dispatch import group_multi_projection_chunks
from piper_kernels.ops._linear._splitk import device_sm_count
from piper_kernels.weights._convrot import triton as _convrot_triton
from piper_kernels.weights._convrot.int8 import triton as _convrot_int8_triton

from . import _generic, kernels
from ._amd.backend import BACKEND as _AMD_VENDOR
from ._amd.tuning import resolve_arch_tuning as _resolve_amd_tuning
from ._nvidia.backend import BACKEND as _NVIDIA_VENDOR
from ._nvidia.tuning import resolve_arch_tuning as _resolve_nvidia_tuning
from .contracts import (
    GemmOperands,
    Int8LinearBackend,
    LinearExecutionPlan,
    MultiGemmOperands,
    ResidualOperands,
    SwigluOperands,
)

MAX_INT8_MULTI_PROJS = 4
MAX_INT8_MULTI_GEMV_ROWS = 2
MAX_INT8_MULTI_GEMM_ROWS = 16


def _validate_and_pack_chunk(
    in_features: int,
    weight_qdata: Sequence[torch.Tensor],
    weight_scales: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    outputs: Sequence[torch.Tensor],
) -> (
    tuple[
        tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], ...],
        tuple[int, ...],
        int,
    ]
    | None
):
    """Validate 2..4 sibling INT8 weights/scales/biases and pack 4 padded projection tuples."""
    num_projs = len(weight_qdata)
    if not 2 <= num_projs <= MAX_INT8_MULTI_PROJS:
        return None

    bias_dtype: torch.dtype | None = None
    dummy_bias: torch.Tensor | None = None
    bias_mask = 0
    for idx in range(num_projs):
        wq = weight_qdata[idx]
        ws = weight_scales[idx]
        b = biases[idx]
        n = wq.shape[0]
        if (
            n <= 0
            or wq.ndim != 2
            or wq.shape[1] != in_features
            or wq.dtype is not torch.int8
            or not wq.is_contiguous()
            or ws.dtype is not torch.float32
            or ws.numel() != n
            or not ws.is_contiguous()
        ):
            return None
        if b is not None:
            if b.ndim != 1 or b.shape[0] != n or not b.is_contiguous():
                return None
            if bias_dtype is None:
                bias_dtype = b.dtype
                dummy_bias = b
            elif b.dtype is not bias_dtype:
                return None
            bias_mask |= 1 << idx

    fallback_bias = dummy_bias if dummy_bias is not None else outputs[0]
    pad_w = list(weight_qdata)
    pad_s = [s.reshape(-1) for s in weight_scales]
    pad_b = [b if b is not None else fallback_bias for b in biases]
    pad_o = list(outputs)
    ns = [w.shape[0] for w in weight_qdata]
    while len(pad_w) < MAX_INT8_MULTI_PROJS:
        pad_w.append(pad_w[-1])
        pad_s.append(pad_s[-1])
        pad_b.append(pad_b[-1])
        pad_o.append(pad_o[-1])
        ns.append(0)
    packed = tuple((pad_w[i], pad_s[i], pad_b[i], pad_o[i], ns[i]) for i in range(4))
    return packed, tuple(ns), bias_mask


class PreparationBackend(Protocol):
    """Input preparation can run without an optimized matrix implementation."""

    def prepare_input(
        self,
        input: torch.Tensor,  # noqa: A002
        group_size: int,
        activation_fn: str | None = None,
        input_scale: torch.Tensor | None = None,
        *,
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
        gate_alpha: float | None = None,
        up_bias: float | None = None,
        out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class _PreparationKernels(Protocol):
    def fused_rotate_quantize_input(  # noqa: PLR0913
        self,
        input: torch.Tensor,  # noqa: A002
        input_qdata: torch.Tensor,
        row_scales: torch.Tensor,
        group_size: int,
        *,
        activation_fn: str | None = None,
        input_scale: torch.Tensor | None = None,
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
        gate_alpha: float | None = None,
        up_bias: float | None = None,
        num_warps: int,
        target: AcceleratorTarget | None = None,
    ) -> None: ...

    def split_rotate_quantize_input(
        self,
        input: torch.Tensor,  # noqa: A002
        input_qdata: torch.Tensor,
        row_scales: torch.Tensor,
        group_size: int,
        *,
        activation: ActivationSpec,
        input_scale: torch.Tensor | None = None,
        target: AcceleratorTarget | None = None,
        streaming_min_rows: int = 128,
    ) -> None: ...

    def quantize_input(
        self,
        rotated: torch.Tensor,
        input_qdata: torch.Tensor,
        row_scales: torch.Tensor,
        *,
        input_scale: torch.Tensor | None = None,
        num_warps: int,
        target: AcceleratorTarget | None = None,
    ) -> None: ...


# Non-fused rows wider than this threshold use split-K / streaming-K tiling so
# large reductions (e.g., K > 16384 on AMD or K > 49152 on NVIDIA) avoid huge
# whole-row quantization tiles and unbounded FP32 workspaces while keeping
# narrow forced-split schedules on the existing single-block path.
_SPLIT_K_PREPARATION_MIN_WIDTH = 4096
_DEFAULT_STREAMING_PREPARATION_MIN_ROWS = 128


def _streaming_preparation_min_rows(target: AcceleratorTarget, num_sms: int) -> int:
    """Return the minimum batch size where 1-CTA-per-row streaming saturates the GPU."""
    if num_sms <= 0:
        return _DEFAULT_STREAMING_PREPARATION_MIN_ROWS
    # RDNA4 HIP devices report WGP counts (2 CUs / 4 SIMD32s per WGP),
    # whereas NVIDIA CUDA reports per-SM counts.
    return (4 if target.is_amd_hip else 2) * num_sms


def _prepare_output_view(
    out: torch.Tensor | None,
    *,
    rows: int,
    width: int,
    expected_shape: tuple[int, ...],
    logical_dtype: torch.dtype,
    device: torch.device,
    label: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if out is None:
        output = torch.empty((rows, width), device=device, dtype=logical_dtype)
        return output, output.reshape(expected_shape)
    if out.shape != expected_shape or out.dtype is not logical_dtype or out.device != device:
        raise ValueError(
            f"{label} must match expected shape {expected_shape}, dtype {logical_dtype}, "
            f"and device {device}"
        )
    if out.ndim == 0 or out.stride(-1) != 1:
        raise ValueError("prepared INT8 GEMM output must be column-contiguous")
    try:
        output = out.view(rows, width)
    except RuntimeError as error:
        raise ValueError(f"{label} must be viewable as a 2-D row-strided matrix") from error
    if output.stride(1) != 1:
        raise ValueError("prepared INT8 GEMM output must be column-contiguous")
    return output, out


class LinearBackend:
    """Shared host orchestration bound to one accelerator backend and kernel launcher.

    Prepared inputs contain contiguous INT8 data of shape ``[..., K]`` and FP32
    row scales of shape ``[...]``. Preparation depends on input width, dtype,
    group size, activation, and optional static input scale, never on output width.
    Projections apply row scales after INT32 accumulation and preserve the
    existing bias and logical-dtype rounding contract.

    Caller-owned preparation buffers are contiguous and returned unchanged.
    Projection outputs may have a row stride but must be column-contiguous;
    paired projections write adjacent columns for two equal-shaped weights.
    Neither operation may write beyond the supplied output views.
    """

    def __init__(
        self,
        vendor: Int8LinearBackend,
        *,
        prep_kernels: _PreparationKernels = _convrot_int8_triton,
    ) -> None:
        self.vendor = vendor
        self._prep_kernels = prep_kernels

    def default_execution_plan(
        self,
        weight_qdata: torch.Tensor,
        *,
        target: AcceleratorTarget | None = None,
        rows: int | None = None,
    ) -> LinearExecutionPlan:
        """Resolve production tuning, accepting an explicit target for offline tuning."""
        target = AcceleratorTarget.from_device(weight_qdata.device) if target is None else target
        return self.vendor.select_execution_plan(
            target,
            in_features=weight_qdata.shape[1],
            rows=rows,
            out_features=weight_qdata.shape[0],
        )

    def prepare_input_with_plan(  # noqa: PLR0913
        self,
        input: torch.Tensor,  # noqa: A002 - match linear terminology
        in_features: int,
        group_size: int,
        *,
        activation_fn: str | None,
        input_scale: torch.Tensor | None = None,
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
        gate_alpha: float | None = None,
        up_bias: float | None = None,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget,
        out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate and quantize an input, optionally into caller-owned storage."""
        spec = validate_activation_spec(
            activation_fn,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
        )
        input_2d = input.resolve_neg().resolve_conj().reshape(-1, input.shape[-1]).contiguous()
        m = input_2d.shape[0]
        leading_shape = input.shape[:-1]
        expected_q_shape = (*leading_shape, in_features)
        expected_s_shape = tuple(leading_shape)
        if out is None:
            input_qdata = torch.empty(
                (m, in_features),
                device=input.device,
                dtype=torch.int8,
            )
            row_scales = torch.empty(m, device=input.device, dtype=torch.float32)
            result = (
                input_qdata.reshape(expected_q_shape),
                row_scales.reshape(expected_s_shape),
            )
        else:
            result = out
            q_out, s_out = result
            if (
                q_out.shape != expected_q_shape
                or q_out.dtype is not torch.int8
                or q_out.device != input.device
                or s_out.shape != expected_s_shape
                or s_out.dtype is not torch.float32
                or s_out.device != input.device
            ):
                raise ValueError(
                    "prepared INT8 input buffers must match expected shapes "
                    f"{expected_q_shape} (int8) and {expected_s_shape} (float32) "
                    f"on device {input.device}"
                )
            if not q_out.is_contiguous() or not s_out.is_contiguous():
                raise ValueError("prepared INT8 input buffers must be contiguous")
            input_qdata = q_out.view(m, in_features)
            row_scales = s_out.view(m)
        if m == 0:
            return result
        if execution_plan.fuse_rotation_quantization:
            self._prep_kernels.fused_rotate_quantize_input(
                input_2d,
                input_qdata,
                row_scales,
                group_size,
                activation_fn=spec.activation_fn,
                input_scale=input_scale,
                up_first=spec.up_first,
                gate_bound=spec.gate_bound,
                up_bound=spec.up_bound,
                gate_alpha=spec.gate_alpha,
                up_bias=spec.up_bias,
                num_warps=execution_plan.fused_num_warps,
                target=target,
            )
        elif in_features > _SPLIT_K_PREPARATION_MIN_WIDTH:
            self._prep_kernels.split_rotate_quantize_input(
                input_2d,
                input_qdata,
                row_scales,
                group_size,
                activation=spec,
                input_scale=input_scale,
                target=target,
                streaming_min_rows=_streaming_preparation_min_rows(
                    target, device_sm_count(input_2d.device)
                ),
            )
        else:
            transformed_input = apply_activation_spec(input_2d, spec)
            rotated = torch.empty(
                transformed_input.shape,
                device=transformed_input.device,
                dtype=torch.float32,
            )
            _convrot_triton.rotate_input(
                transformed_input,
                rotated,
                group_size,
                num_warps=execution_plan.rotation_num_warps,
            )
            self._prep_kernels.quantize_input(
                rotated,
                input_qdata,
                row_scales,
                input_scale=input_scale,
                num_warps=execution_plan.quantization_num_warps,
                target=target,
            )
        return result

    def execute_prepared_linear(
        self,
        input_qdata: torch.Tensor,
        input_scale: torch.Tensor,
        weight_qdata: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        logical_dtype: torch.dtype,
        execution_plan: LinearExecutionPlan,
        *,
        out: torch.Tensor | None = None,
        second_projection: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        target: AcceleratorTarget | None = None,
    ) -> torch.Tensor:
        """Project prepared INT8 input, optionally to two equal-width independent weights.

        Paired projections share a launch and write adjacent output columns without
        packing weights. ``out`` may provide caller-owned, row-strided storage.
        """
        leading_shape = input_qdata.shape[:-1]
        m = math.prod(leading_shape)
        k = input_qdata.shape[-1]
        n = weight_qdata.shape[0]
        paired = second_projection is not None
        if second_projection is None:
            second_weight, second_scale, second_bias = weight_qdata, weight_scale, None
        else:
            second_weight, second_scale, second_bias = second_projection
            if second_weight.shape != weight_qdata.shape:
                raise ValueError("paired INT8 projections must have matching weight shapes")
        output_features = n * (2 if paired else 1)
        output, result = _prepare_output_view(
            out,
            rows=m,
            width=output_features,
            expected_shape=(*leading_shape, output_features),
            logical_dtype=logical_dtype,
            device=input_qdata.device,
            label="prepared INT8 GEMM output",
        )
        if not m or not n:
            return result
        input_qdata_2d = input_qdata.reshape(m, k)
        input_scale_1d = input_scale.reshape(m)
        self.vendor.launch_prepared_linear(
            GemmOperands(
                input_qdata=input_qdata_2d,
                input_scale=input_scale_1d,
                weight_qdata=weight_qdata,
                weight_scale=weight_scale,
                bias=bias,
                output=output,
                second_weight=second_weight,
                second_scale=second_scale,
                second_bias=second_bias,
                paired=paired,
            ),
            logical_dtype=logical_dtype,
            execution_plan=execution_plan,
            target=target,
        )
        return result

    def run_linear(  # noqa: PLR0913
        self,
        input: torch.Tensor,  # noqa: A002
        weight_qdata: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        group_size: int,
        *,
        activation_fn: str | None = None,
        input_scale: torch.Tensor | None = None,
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
        gate_alpha: float | None = None,
        up_bias: float | None = None,
        execution_plan: LinearExecutionPlan | None = None,
        target: AcceleratorTarget | None = None,
    ) -> torch.Tensor:
        """Run ConvRot input preparation and INT8 GEMM under one target and plan."""
        spec = validate_activation_spec(
            activation_fn,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
        )
        original_shape = input.shape
        k = weight_qdata.shape[1]
        expected_width = k * input_activation_width(spec.activation_fn)
        if original_shape[-1] != expected_width:
            operation = (
                "activated linear input" if spec.activation_fn is not None else "linear input"
            )
            raise ValueError(
                f"{operation} has {original_shape[-1]} features, expected {expected_width}"
            )
        target = AcceleratorTarget.from_device(input.device) if target is None else target
        plan = (
            execution_plan
            if execution_plan is not None
            else self.default_execution_plan(
                weight_qdata,
                target=target,
                rows=math.prod(original_shape[:-1]),
            )
        )
        input_qdata, row_scales = self.prepare_input_with_plan(
            input,
            k,
            group_size,
            activation_fn=spec.activation_fn,
            input_scale=input_scale,
            up_first=spec.up_first,
            gate_bound=spec.gate_bound,
            up_bound=spec.up_bound,
            gate_alpha=spec.gate_alpha,
            up_bias=spec.up_bias,
            execution_plan=plan,
            target=target,
        )
        return self.execute_prepared_linear(
            input_qdata,
            row_scales,
            weight_qdata,
            weight_scale,
            bias,
            input.dtype,
            plan,
            target=target,
        )

    def linear(  # noqa: PLR0913
        self,
        input: torch.Tensor,  # noqa: A002
        weight_qdata: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        group_size: int,
        activation_fn: str | None = None,
        input_scale: torch.Tensor | None = None,
        *,
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
        gate_alpha: float | None = None,
        up_bias: float | None = None,
    ) -> torch.Tensor:
        """Run ConvRot input rotation, quantization, and INT8 GEMM."""
        return self.run_linear(
            input,
            weight_qdata,
            weight_scale,
            bias,
            group_size,
            activation_fn=activation_fn,
            input_scale=input_scale,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
        )

    def prepare_input(  # noqa: PLR0913
        self,
        input: torch.Tensor,  # noqa: A002 - match linear terminology
        group_size: int,
        activation_fn: str | None = None,
        input_scale: torch.Tensor | None = None,
        *,
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
        gate_alpha: float | None = None,
        up_bias: float | None = None,
        out: tuple[torch.Tensor, torch.Tensor] | None = None,
        target: AcceleratorTarget | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply an optional activation, then rotate and quantize a linear input."""
        spec = validate_activation_spec(
            activation_fn,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
        )
        in_features = input.shape[-1] // input_activation_width(spec.activation_fn)
        target = AcceleratorTarget.from_device(input.device) if target is None else target
        plan = self.vendor.select_execution_plan(target, in_features=in_features)
        return self.prepare_input_with_plan(
            input,
            in_features,
            group_size,
            activation_fn=spec.activation_fn,
            input_scale=input_scale,
            up_first=spec.up_first,
            gate_bound=spec.gate_bound,
            up_bound=spec.up_bound,
            gate_alpha=spec.gate_alpha,
            up_bias=spec.up_bias,
            execution_plan=plan,
            target=target,
            out=out,
        )

    def linear_prepared(
        self,
        input_qdata: torch.Tensor,
        input_scale: torch.Tensor,
        weight_qdata: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        logical_dtype: torch.dtype,
        *,
        out: torch.Tensor | None = None,
        second_projection: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        target: AcceleratorTarget | None = None,
    ) -> torch.Tensor:
        """Apply one weight to an input prepared by the matching operator."""
        target = AcceleratorTarget.from_device(input_qdata.device) if target is None else target
        plan = self.default_execution_plan(
            weight_qdata, target=target, rows=math.prod(input_qdata.shape[:-1])
        )
        return self.execute_prepared_linear(
            input_qdata,
            input_scale,
            weight_qdata,
            weight_scale,
            bias,
            logical_dtype,
            plan,
            out=out,
            second_projection=second_projection,
            target=target,
        )

    def linear_prepared_multi(
        self,
        input_qdata: torch.Tensor,
        input_scale: torch.Tensor,
        weight_qdata: Sequence[torch.Tensor],
        weight_scales: Sequence[torch.Tensor],
        biases: Sequence[torch.Tensor | None],
        logical_dtype: torch.dtype,
        *,
        target: AcceleratorTarget | None = None,
    ) -> list[torch.Tensor]:
        """Execute sibling ConvRot INT8 projections sharing one prepared INT8 activation."""
        resolved_target = (
            AcceleratorTarget.from_device(input_qdata.device) if target is None else target
        )
        leading_shape = input_qdata.shape[:-1]
        rows = math.prod(leading_shape)
        in_features = input_qdata.shape[-1]
        results: list[torch.Tensor | None] = [None] * len(weight_qdata)
        for idx, wq in enumerate(weight_qdata):
            if wq.shape[0] == 0 or rows == 0:
                results[idx] = input_qdata.new_empty(
                    (*leading_shape, wq.shape[0]), dtype=logical_dtype
                )
        if rows == 0:
            return [out for out in results if out is not None]

        q_2d = input_qdata.reshape(rows, in_features).contiguous()
        s_1d = input_scale.reshape(rows).contiguous()

        for chunk in group_multi_projection_chunks(
            weight_qdata, biases, max_projs=MAX_INT8_MULTI_PROJS
        ):
            launched = False
            if len(chunk) >= 2 and in_features > 0 and rows <= MAX_INT8_MULTI_GEMM_ROWS:
                chunk_outs = [
                    torch.empty(
                        (rows, weight_qdata[i].shape[0]),
                        device=input_qdata.device,
                        dtype=logical_dtype,
                    )
                    for i in chunk
                ]
                launched = self._try_launch_multi_chunk(
                    q_2d,
                    s_1d,
                    [weight_qdata[i] for i in chunk],
                    [weight_scales[i] for i in chunk],
                    [biases[i] for i in chunk],
                    chunk_outs,
                    target=resolved_target,
                )
                if launched:
                    for idx, out in zip(chunk, chunk_outs, strict=True):
                        results[idx] = out.reshape(*leading_shape, weight_qdata[idx].shape[0])
            if not launched:
                for idx in chunk:
                    results[idx] = self.linear_prepared(
                        input_qdata,
                        input_scale,
                        weight_qdata[idx],
                        weight_scales[idx],
                        biases[idx],
                        logical_dtype,
                        target=resolved_target,
                    )
        return [out for out in results if out is not None]

    def _try_launch_multi_chunk(
        self,
        input_qdata: torch.Tensor,
        input_scale: torch.Tensor,
        weight_qdata: Sequence[torch.Tensor],
        weight_scales: Sequence[torch.Tensor],
        biases: Sequence[torch.Tensor | None],
        outputs: Sequence[torch.Tensor],
        *,
        target: AcceleratorTarget,
    ) -> bool:
        """Launch fused INT8 multi-GEMV (M=1..2) or multi-GEMM (M=3..16) across 2..4 siblings."""
        rows, in_features = input_qdata.shape
        validated = (
            _validate_and_pack_chunk(in_features, weight_qdata, weight_scales, biases, outputs)
            if 1 <= rows <= MAX_INT8_MULTI_GEMM_ROWS and in_features > 0
            else None
        )
        if validated is None:
            return False
        (p0, p1, p2, p3), ns, bias_mask = validated
        num_projs = len(weight_qdata)
        total_n = sum(ns[:num_projs])
        if self.vendor.try_launch_multi_gemv(
            target,
            weight_qdata,
            MultiGemmOperands(
                input_qdata=input_qdata,
                input_scale=input_scale,
                packed=(p0, p1, p2, p3),
                ns=ns,
                num_projs=num_projs,
                bias_mask=bias_mask,
            ),
        ):
            return True
        cfg = self.vendor.multi_gemm_config(target)
        if cfg is None:
            return False
        block_m, block_n, block_k, num_warps, num_stages, explicit_bias_fma = cfg

        if rows <= MAX_INT8_MULTI_GEMV_ROWS:
            gemv_bk = min(512, max(64, triton.next_power_of_2(in_features)))
            gemv_warps = 2 if (rows == 1 and total_n > 2048) else 1
            opts = self.vendor.multi_compiler_options(target, is_gemm=False)
            with device_context(input_qdata.device):
                kernels.int8_multi_gemv_kernel[(total_n,)](
                    input_qdata,
                    input_scale,
                    *p0,
                    *p1,
                    *p2,
                    *p3,
                    in_features,
                    num_projs=num_projs,
                    block_m=rows,
                    block_k=gemv_bk,
                    bias_mask=bias_mask,
                    explicit_bias_fma=explicit_bias_fma,
                    num_warps=gemv_warps,  # pyright: ignore[reportCallIssue]
                    **opts,
                )
            return True

        if in_features % 16 != 0:
            return False
        m_tiles = triton.cdiv(rows, block_m)
        total_n_tiles = sum(triton.cdiv(n, block_n) for n in ns[:num_projs])
        aligned_nk = (in_features % block_k == 0) and all(n % block_n == 0 for n in ns[:num_projs])
        accumulator_seed = self.vendor.gemm_accumulator_seed(
            target, in_features, m_tiles * total_n_tiles
        )
        opts = self.vendor.multi_compiler_options(target, is_gemm=True)
        with device_context(input_qdata.device):
            kernels.int8_multi_gemm_kernel[(m_tiles, total_n_tiles)](
                input_qdata,
                input_scale,
                *p0,
                *p1,
                *p2,
                *p3,
                rows,
                in_features,
                num_projs=num_projs,
                block_m=block_m,
                block_n=block_n,
                block_k=block_k,
                aligned_m=(rows % block_m == 0),
                aligned_nk=aligned_nk,
                bias_mask=bias_mask,
                explicit_bias_fma=explicit_bias_fma,
                accumulator_seed=accumulator_seed,
                num_stages=num_stages,  # pyright: ignore[reportCallIssue]
                num_warps=num_warps,  # pyright: ignore[reportCallIssue]
                **opts,
            )
        return True

    def supports_prepared_swiglu(
        self,
        weight_qdata: torch.Tensor,
        second_weight: torch.Tensor,
        logical_dtype: torch.dtype,
        *,
        rows: int | None = None,
        execution_plan: LinearExecutionPlan | None = None,
        target: AcceleratorTarget | None = None,
    ) -> bool:
        """Return whether paired INT8 inputs can fuse SwiGLU into the projection."""
        target = AcceleratorTarget.from_device(weight_qdata.device) if target is None else target
        if (
            execution_plan is None
            and self in (_nvidia_backend, _amd_backend)
            and select_linear_backend_for_target(target) is not self
        ):
            return False
        plan = (
            execution_plan
            if execution_plan is not None
            else self.default_execution_plan(weight_qdata, target=target, rows=rows)
        )
        return self.vendor.supports_prepared_swiglu(
            weight_qdata,
            second_weight,
            logical_dtype,
            rows=rows,
            execution_plan=plan,
            target=target,
        )

    def linear_prepared_swiglu(  # noqa: PLR0913
        self,
        input_qdata: torch.Tensor,
        input_scale: torch.Tensor,
        weight_qdata: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        second_projection: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
        logical_dtype: torch.dtype,
        *,
        activation: ActivationSpec | None = None,
        out: torch.Tensor | None = None,
        execution_plan: LinearExecutionPlan | None = None,
        target: AcceleratorTarget | None = None,
    ) -> torch.Tensor:
        """Project prepared INT8 input through paired up/gate weights and apply SwiGLU."""
        spec = ActivationSpec(activation_fn="swiglu") if activation is None else activation
        if not spec.is_gated:
            raise ValueError(
                f"prepared INT8 SwiGLU requires activation='swiglu', got {spec.activation_fn!r}"
            )
        leading_shape = input_qdata.shape[:-1]
        m = math.prod(leading_shape)
        k = input_qdata.shape[-1]
        n = weight_qdata.shape[0]
        second_weight, second_scale, second_bias = second_projection
        if second_weight.shape != weight_qdata.shape:
            raise ValueError("paired INT8 projections must have matching weight shapes")
        output, result = _prepare_output_view(
            out,
            rows=m,
            width=n,
            expected_shape=(*leading_shape, n),
            logical_dtype=logical_dtype,
            device=input_qdata.device,
            label="prepared INT8 SwiGLU output",
        )
        if not m or not n:
            return result
        target = AcceleratorTarget.from_device(input_qdata.device) if target is None else target
        plan = (
            execution_plan
            if execution_plan is not None
            else self.default_execution_plan(weight_qdata, target=target, rows=m)
        )
        if self.vendor.try_launch_prepared_swiglu(
            SwigluOperands(
                input_qdata=input_qdata.reshape(m, k),
                input_scale=input_scale.reshape(m),
                weight_qdata=weight_qdata,
                weight_scale=weight_scale,
                bias=bias,
                output=output,
                second_weight=second_weight,
                second_scale=second_scale,
                second_bias=second_bias,
                activation_spec=spec,
            ),
            execution_plan=plan,
            target=target,
        ):
            return result
        paired = self.execute_prepared_linear(
            input_qdata,
            input_scale,
            weight_qdata,
            weight_scale,
            bias,
            logical_dtype,
            plan,
            second_projection=second_projection,
            target=target,
        )
        activated = apply_activation_spec(
            paired,
            ActivationSpec(
                activation_fn="swiglu",
                up_first=True,
                gate_bound=spec.gate_bound,
                up_bound=spec.up_bound,
                gate_alpha=spec.gate_alpha,
                up_bias=spec.up_bias,
            ),
        ).to(logical_dtype)
        if out is None:
            return activated
        result.copy_(activated)
        return result

    def linear_prepared_residual(
        self,
        input_qdata: torch.Tensor,
        input_scale: torch.Tensor,
        weight_qdata: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        residual_add: ResidualAdd,
        *,
        row_offset: int = 0,
        projection_scratch: torch.Tensor | None = None,
        target: AcceleratorTarget | None = None,
    ) -> torch.Tensor:
        """Project one chunk and update the corresponding residual output rows.

        The owning fusion validates ``residual_add`` once. ``row_offset`` locates
        this chunk in its flattened rows; the result has the input's leading shape
        and aliases ``residual_add.output``. The residual owns the output dtype.
        Both native and standalone epilogues preserve projection rounding before
        FP32 residual arithmetic and the final cast.

        Optional ``projection_scratch`` is a column-contiguous chunk buffer with
        the projection's shape, dtype, and device, disjoint from live operands.
        Only the standalone fallback uses it; the backend owns that decision.
        """
        leading_shape = input_qdata.shape[:-1]
        m = math.prod(leading_shape)
        n, k = weight_qdata.shape
        target = AcceleratorTarget.from_device(input_qdata.device) if target is None else target
        plan = self.default_execution_plan(weight_qdata, target=target, rows=m)
        output = residual_add.output.view(-1, n)[row_offset : row_offset + m]
        if not m or not n:
            return output.view(*leading_shape, n)
        if self.vendor.try_launch_prepared_residual(
            ResidualOperands(
                input_qdata=input_qdata.reshape(m, k),
                input_scale=input_scale.reshape(m),
                weight_qdata=weight_qdata,
                weight_scale=weight_scale,
                bias=bias,
                output=output,
                residual_add=residual_add,
                row_offset=row_offset,
            ),
            execution_plan=plan,
            target=target,
        ):
            return output.view(*leading_shape, n)
        projection = self.execute_prepared_linear(
            input_qdata,
            input_scale,
            weight_qdata,
            weight_scale,
            bias,
            residual_add.base.dtype,
            plan,
            out=projection_scratch,
            target=target,
        )
        return apply_residual_add(projection, residual_add, row_offset)


# Dynamic backend slots accept test doubles in unit tests.
_nvidia_backend: Any = LinearBackend(_NVIDIA_VENDOR)
_amd_backend: Any = LinearBackend(_AMD_VENDOR)


def select_linear_backend_for_target(target: AcceleratorTarget) -> LinearBackend | None:
    """Select the optimized backend for an explicit accelerator target, or None."""
    if _resolve_nvidia_tuning(target) is not None:
        return _nvidia_backend
    return _amd_backend if _resolve_amd_tuning(target) is not None else None


def select_linear_backend(
    input: torch.Tensor,  # noqa: A002
    *,
    target: AcceleratorTarget | None = None,
) -> LinearBackend | None:
    """Select compatible linear/preparation/projection operations, or None."""
    resolved_target = AcceleratorTarget.from_device(input.device) if target is None else target
    return select_linear_backend_for_target(resolved_target)


def require_linear_backend(input: torch.Tensor) -> LinearBackend:  # noqa: A002
    """Resolve an optimized op emitted by the compiler or called explicitly."""
    backend = select_linear_backend(input)
    if backend is None:
        raise ValueError(f"ConvRot INT8 optimized linear is unavailable on {input.device}")
    return backend


def select_preparation_backend(input: torch.Tensor) -> PreparationBackend:  # noqa: A002
    """Prefer tuned preparation, with generic execution on other devices."""
    return select_linear_backend(input) or _generic


__all__ = [
    "LinearBackend",
    "PreparationBackend",
    "require_linear_backend",
    "select_linear_backend",
    "select_linear_backend_for_target",
    "select_preparation_backend",
]
