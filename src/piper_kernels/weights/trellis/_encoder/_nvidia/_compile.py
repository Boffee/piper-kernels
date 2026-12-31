"""Offline compilation source builders for NVIDIA Trellis v4 Viterbi kernels."""

from __future__ import annotations

from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from . import kernels as viterbi_kernels
from ._policy import (
    BUCKET_HIST_BLOCK,
    BUCKET_SCATTER_BLOCK,
    PACK_W_BLOCK,
    SHARED_NEED,
    TRACEBACK_SEQUENCES,
    viterbi_bp_bytes,
    viterbi_butterfly_steps,
    viterbi_csr_bp_bytes,
    viterbi_csr_compile_args,
    viterbi_forward_compile_args,
    viterbi_geometry,
)


def viterbi_utility_compile_sources() -> list[tuple[ASTSource, dict[str, object]]]:
    """Build offline compile ``(ASTSource, options)`` specs for NVIDIA Viterbi Triton helpers."""
    return [
        (
            ASTSource(
                viterbi_kernels.trellis_viterbi_bucket_hist_nvidia_kernel,
                {"scale_codes_ptr": "*u8", "counts_ptr": "*i32", "n": "i32"},
                constexprs={"block": BUCKET_HIST_BLOCK},
            ),
            {"num_warps": 4},
        ),
        (
            ASTSource(
                viterbi_kernels.trellis_viterbi_bucket_plan_nvidia_kernel,
                {
                    "counts_ptr": "*i32",
                    "bin_slot_base_ptr": "*i32",
                    "bin_cursor_ptr": "*i32",
                    "active_ctas_ptr": "*i32",
                },
                constexprs={"rows_per_cta": 32},
            ),
            {"num_warps": 2},
        ),
        (
            ASTSource(
                viterbi_kernels.trellis_viterbi_bucket_scatter_nvidia_kernel,
                {
                    "scale_codes_ptr": "*u8",
                    "counts_ptr": "*i32",
                    "bin_slot_base_ptr": "*i32",
                    "bin_cursor_ptr": "*i32",
                    "slot_to_row_ptr": "*i32",
                    "row_to_slot_ptr": "*i32",
                    "mb_cta_ptr": "*i32",
                    "n": "i32",
                },
                constexprs={"rows_per_cta": 32, "block": BUCKET_SCATTER_BLOCK},
            ),
            {"num_warps": 4},
        ),
        (
            ASTSource(
                viterbi_kernels.trellis_viterbi_pack_pairs_nvidia_kernel,
                {
                    "w_u32_ptr": "*u32",
                    "slot_to_row_ptr": "*i32",
                    "active_ctas_ptr": "*i32",
                    "w0_packed_ptr": "*u32",
                    "w1_packed_ptr": "*u32",
                    "batch_pairs": "i32",
                    "length": "i32",
                    "slot_offset": "i32",
                },
                constexprs={"pairs_per_cta": 16, "block_p": PACK_W_BLOCK},
            ),
            {"num_warps": 4},
        ),
        (
            ASTSource(
                viterbi_kernels.trellis_viterbi_traceback_nvidia_kernel,
                {
                    "bp_pair_ptr": "*u8",
                    "slot_to_row_ptr": "*i32",
                    "row_to_slot_ptr": "*i32",
                    "active_ctas_ptr": "*i32",
                    "out_pair_ptr": "*u32",
                    "overlap_ptr": "*i32",
                    "states_ptr": "*i32",
                    "batch": "i32",
                    "num_pairs": "i32",
                    "trace_steps": "i32",
                    "write_bp_from": "i32",
                    "slot_offset": "i32",
                    "nb_slots": "i32",
                },
                constexprs={
                    "rows_per_cta": 8,
                    "state_bits": 18,
                    "step_bits": 2,
                    "m_steps": 4,
                    "bp_width": 1 << 15,
                    "bp_bytes": 1,
                    "bp_pack2": True,
                    "block": TRACEBACK_SEQUENCES,
                    "has_overlap": True,
                },
            ),
            {"num_warps": 2},
        ),
    ]


def viterbi_forward_compile_source(
    step_bits: int,
    *,
    has_warmup: bool,
    butterfly: bool,
) -> tuple[GluonASTSource, dict[str, object], int]:
    """Build ``(GluonASTSource, options, shared_limit)`` for L=18 butterfly or SMEM Viterbi."""
    threads, pairs = viterbi_geometry(18, step_bits)
    m_steps = viterbi_butterfly_steps(18, step_bits, pairs)
    if butterfly and m_steps <= 0:
        raise ValueError(f"Expected butterfly schedule for step_bits={step_bits}, got m_steps=0")
    if not butterfly and m_steps != 0:
        raise ValueError(
            f"Expected pure-SMEM schedule for step_bits={step_bits}, got m_steps={m_steps}"
        )
    bp_sig = {1: "*u8", 2: "*u16", 4: "*u32"}[viterbi_bp_bytes(step_bits)]
    signature: dict[str, str] = {
        "w0_pair_ptr": "*u32",
        "w1_pair_ptr": "*u32",
        "mb_cta_ptr": "*i32",
        "active_ctas_ptr": "*i32",
        "start_pair_ptr": "*i32",
        "out_ptr": "*u32",
        "bp_pair_ptr": bp_sig,
        "num_pairs": "i32",
        "cta_offset": "i32",
        "length": "i32",
        "constrained": "i32",
        "write_bp_from": "i32",
    }
    constexprs, options = viterbi_forward_compile_args(
        18, step_bits, m_steps, threads, pairs, cost_only=False, has_warmup=has_warmup
    )
    if butterfly:
        signature.update(ws_ptr="*u32", total_ctas="i32", grid_size="i32")
        kernel = viterbi_kernels.trellis_viterbi_forward_butterfly_nvidia_kernel
    else:
        kernel = viterbi_kernels.trellis_viterbi_forward_smem_nvidia_kernel
    return GluonASTSource(kernel, signature, constexprs=constexprs), options, SHARED_NEED


def viterbi_csr_compile_source(
    step_bits: int,
) -> tuple[GluonASTSource, dict[str, object], int]:
    """Build ``(GluonASTSource, options, shared_limit)`` for high-rate Uniform-2D CSR Viterbi."""
    bp_sig = {1: "*u8", 2: "*u16"}[viterbi_csr_bp_bytes(step_bits)]
    signature: dict[str, str] = {
        "w_u32_ptr": "*u32",
        "scale_codes_ptr": "*u8",
        "offsets_ptr": "*i32",
        "csr_states_ptr": "*u32",
        "integral_ptr": "*i32",
        "bp_ws_ptr": bp_sig,
        "states_out_ptr": "*i32",
        "n_rows": "i32",
        "length": "i32",
        "overlap_span": "i32",
        "grid_size": "i32",
    }
    constexprs, options = viterbi_csr_compile_args(step_bits)
    shared_limit = 2 * (1 << (18 - step_bits)) * 4
    return (
        GluonASTSource(
            viterbi_kernels.trellis_viterbi_tail_biting_csr_nvidia_kernel,
            signature,
            constexprs=constexprs,
        ),
        options,
        shared_limit,
    )


__all__ = [
    "viterbi_csr_compile_source",
    "viterbi_forward_compile_source",
    "viterbi_utility_compile_sources",
]
