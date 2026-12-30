"""Host orchestration, Triton launch, and offline compilation for ``candidate_selector``."""

# Triton JIT launcher kwargs (num_warps) are outside Python signatures.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    build_kernel_source,
    default_triton_compile,
    opt_ptr,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import WARP_SIZE, AcceleratorTarget

from .kernels import candidate_selector_kernel
from .validation import SelectorControls

_MAX_WARPS = 16
_INT_POINTER_TYPES: dict[torch.dtype, str] = {
    torch.int32: "*i32",
    torch.int64: "*i64",
}


def alloc_outputs(
    candidate_ids: torch.Tensor, *, return_probs: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate ``(selected_ids, candidate_probs)`` outputs matching ``candidate_ids``."""
    batch, seq_len, top_k = candidate_ids.shape
    out_ids = candidate_ids.new_empty((batch, seq_len), dtype=torch.int64)
    out_probs = (
        candidate_ids.new_empty((batch, seq_len, top_k), dtype=torch.float32)
        if return_probs
        else candidate_ids.new_empty((0,), dtype=torch.float32)
    )
    return out_ids, out_probs


def select_schedule(
    top_k: int,
    rank: int,
    *,
    may_be_stochastic: bool = False,
    return_probs: bool = False,
) -> tuple[int, int, int]:
    """Choose ``(block_k, block_r, num_warps)`` for zero VGPR/SGPR spills across all targets."""
    block_k = max(16, triton.next_power_of_2(top_k))
    # Greedy without probs fits 8 elems/thread; softmax/stochastic paths cap at 4 elems/thread
    # so NVIDIA and AMDGCN wave32 stay at 0 VGPR/SGPR spills across all K and R.
    greedy_fast = (not may_be_stochastic) and (not return_probs)
    warp_elems = WARP_SIZE * (8 if greedy_fast else 4)
    max_r = max(16, (_MAX_WARPS * warp_elems) // block_k)
    block_r = min(max_r, max(16, triton.next_power_of_2(rank)))
    num_warps = min(_MAX_WARPS, max(2, (block_k * block_r) // warp_elems))
    return block_k, block_r, num_warps


def _prep_control_tensor(t: torch.Tensor | None) -> tuple[torch.Tensor | None, bool]:
    if t is None:
        return None, False
    flat = t.reshape(-1)
    if flat.stride(0) != 1:
        flat = flat.contiguous()
    return flat, flat.numel() > 1


def launch_candidate_selector(
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden_gate: torch.Tensor,
    anchor_ids: torch.Tensor,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    controls: SelectorControls,
    *,
    return_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused single-CTA-per-sequence ``candidate_selector`` kernel on GPU."""
    batch, seq_len, top_k = candidate_ids.shape
    vocab_size, rank = predecessor_codebook.shape
    out_ids, out_probs = alloc_outputs(candidate_ids, return_probs=return_probs)
    if batch == 0 or seq_len == 0:
        return out_ids, out_probs

    cand_l, unary_l, gate_l, anchor_l, pred_l, succ_l = (
        t if t.stride(-1) == 1 else t.contiguous()
        for t in (
            candidate_ids,
            unary_logits,
            hidden_gate,
            anchor_ids,
            predecessor_codebook,
            successor_codebook,
        )
    )
    temp_t, temp_per_row = _prep_control_tensor(controls.temperature_tensor)
    seed_t, seed_per_row = _prep_control_tensor(controls.seed_tensor)
    pos_t, pos_per_row = _prep_control_tensor(controls.pos_tensor)
    ctrl_row_mask = int(temp_per_row) | (int(seed_per_row) << 1) | (int(pos_per_row) << 2)

    block_k, block_r, num_warps = select_schedule(
        top_k, rank, may_be_stochastic=controls.may_be_stochastic, return_probs=return_probs
    )
    fence_opts = lds_only_fence_options(AcceleratorTarget.from_device(candidate_ids.device))

    with device_context(candidate_ids.device):
        candidate_selector_kernel[(batch,)](
            cand_l,
            unary_l,
            gate_l,
            anchor_l,
            pred_l,
            succ_l,
            temp_t,
            seed_t,
            pos_t,
            out_ids,
            out_probs if return_probs else None,
            seq_len,
            vocab_size,
            rank,
            top_k,
            cand_l.stride(0),
            cand_l.stride(1),
            unary_l.stride(0),
            unary_l.stride(1),
            gate_l.stride(0),
            gate_l.stride(1),
            pred_l.stride(0),
            succ_l.stride(0),
            ctrl_row_mask,
            float(controls.temperature),
            int(controls.seed),
            int(controls.pos),
            may_be_stochastic=controls.may_be_stochastic,
            block_k=block_k,
            block_r=block_r,
            num_warps=num_warps,
            **fence_opts,
        )

    return out_ids, out_probs


def compile_candidate_selector_kernel(
    target: GPUTarget,
    *,
    top_k: int,
    rank: int,
    float_dtype: torch.dtype = torch.bfloat16,
    id_dtype: torch.dtype = torch.int64,
    may_be_stochastic: bool = False,
    has_control_tensors: bool = False,
    return_probs: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile ``candidate_selector_kernel`` offline for ``target``."""
    fp_ptr = TRITON_FLOAT_POINTER_TYPES[float_dtype]
    id_ptr = _INT_POINTER_TYPES[id_dtype]
    block_k, block_r, num_warps = select_schedule(
        top_k, rank, may_be_stochastic=may_be_stochastic, return_probs=return_probs
    )
    src = build_kernel_source(
        candidate_selector_kernel,
        constexprs={
            "may_be_stochastic": may_be_stochastic,
            "block_k": block_k,
            "block_r": block_r,
        },
        overrides={
            "cand_ids_ptr": id_ptr,
            "unary_ptr": fp_ptr,
            "gate_ptr": fp_ptr,
            "anchor_ptr": id_ptr,
            "pred_cb_ptr": fp_ptr,
            "succ_cb_ptr": fp_ptr,
            "temp_ptr": opt_ptr(has_control_tensors, "*fp32"),
            "seed_ptr": opt_ptr(has_control_tensors, "*i64"),
            "pos_ptr": opt_ptr(has_control_tensors, "*i64"),
            "out_ids_ptr": "*i64",
            "out_probs_ptr": opt_ptr(return_probs, "*fp32"),
            "temp_default": "fp32",
            "seed_default": "i64",
            "pos_default": "i64",
        },
        default_arg_type=lambda name: "i64" if name.startswith("stride_") else "i32",
    )
    fence_opts = lds_only_fence_options(AcceleratorTarget.from_compiler_target(target))
    return compile_fn(src, target, {"num_warps": num_warps, **fence_opts})


__all__ = [
    "alloc_outputs",
    "compile_candidate_selector_kernel",
    "launch_candidate_selector",
    "select_schedule",
]
