"""Pure-Python NVIDIA capability and schedule policy for Trellis v4 persistent Viterbi."""

from __future__ import annotations

import math

from piper_kernels._triton.targets import WARP_SIZE, nvidia_single_cta_maxnreg

FP16_SCALE = 0.03125
"""Exact 2^-5 multiplier for normalized weights and decoded INT8 codes in FP16."""

SHARED_NEED = 64 * 1024
"""Opt-in shared memory per CTA of the largest kernel (64 KiB; reduction reuses inactive SMEM)."""

SMEM_MAX_CAP_PAIRS = SHARED_NEED // 8  # 8192: 2 phases * CAP * PAIRS * 4B <= 64 KiB.
MAX_MB_BINS = 64
BUCKET_HIST_BLOCK = 1024
BUCKET_SCATTER_BLOCK = 256
PACK_W_BLOCK = 128
TRACEBACK_SEQUENCES = 64
# Relative 1-wave runtime by pairs_per_cta (amortized hash decode + FP16x2 FMA).
_PAIRS_WAVE_COST: tuple[tuple[int, float], ...] = (
    (1, 1.0),
    (2, 1.4),
    (4, 2.2),
    (8, 3.9),
    (16, 6.6),
)
_EST_MB_PADDING_CTAS = 12
CSR_GRID = 64
_CSR_MIN_STEP_BITS = 6
_CSR_MAX_STEP_BITS = 12
# Target 1024 active threads/SM (65536 / 1024 = 64 regs/thread) with zero spills on SM80-SM120.
_CSR_MAX_REGS = 64


def viterbi_csr_supported(state_bits: int, step_bits: int) -> bool:
    """Whether ``(state_bits, step_bits)`` uses the high-rate Uniform-2D CSR tail-biting kernel."""
    return state_bits == 18 and _CSR_MIN_STEP_BITS <= step_bits <= _CSR_MAX_STEP_BITS


def _viterbi_csr_threads(step_bits: int) -> int:
    if step_bits <= 7:
        return 512
    if step_bits <= 9:
        return 256
    return 128


def viterbi_csr_bp_bytes(step_bits: int) -> int:
    """Per-state backpointer width in bytes for 1-row-per-CTA CSR Viterbi (1 for k<=8, 2 else)."""
    return 1 if step_bits <= 8 else 2


def viterbi_csr_cta_bp_bytes(step_bits: int, length: int) -> int:
    """Per-CTA backpointer workspace bytes for one persistent CSR Viterbi CTA."""
    return length * (1 << (18 - step_bits)) * viterbi_csr_bp_bytes(step_bits)


def viterbi_csr_compile_args(step_bits: int) -> tuple[dict[str, object], dict[str, object]]:
    """Return ``(constexprs, options)`` shared by live CSR launches and offline compile specs."""
    threads = _viterbi_csr_threads(step_bits)
    cap = 1 << (18 - step_bits)
    min_edges = 3 * cap + 1024
    # Center 16x16 cell density is ~450 states/cell; start near the center window width.
    base_win = max(2, math.isqrt(min_edges // 450))
    constexprs: dict[str, object] = {
        "step_bits": step_bits,
        "threads": threads,
        "base_win": base_win,
        "min_edges": min_edges,
    }
    return constexprs, {"num_warps": threads // WARP_SIZE, "maxnreg": _CSR_MAX_REGS}


def viterbi_csr_sm_ctas(step_bits: int, num_rows: int) -> int:
    """SM-equivalent work units accounting for ``1024 // threads`` concurrent CTAs per SM."""
    ctas_per_sm = 1024 // _viterbi_csr_threads(step_bits)
    return (num_rows + ctas_per_sm - 1) // ctas_per_sm


def viterbi_csr_grid_size(
    step_bits: int, num_rows: int, length: int, num_sms: int, budget_bytes: int
) -> int:
    """Persistent CTA grid size targeting 1024 active threads/SM within ``budget_bytes``."""
    threads = _viterbi_csr_threads(step_bits)
    cta_bp_bytes = viterbi_csr_cta_bp_bytes(step_bits, length)
    max_ctas_by_mem = max(1, budget_bytes // max(1, cta_bp_bytes))
    target_ctas = max(1, num_sms) * (1024 // threads)
    return min(num_rows, max_ctas_by_mem, target_ctas)


def viterbi_bp_bytes(step_bits: int) -> int:
    """Stored backpointer element width in bytes: 1 (2b/4b per row), 2 (8b), or 4 (16b)."""
    if step_bits <= 4:
        return 1
    if step_bits <= 8:
        return 2
    return 4


def viterbi_forward_compile_args(
    state_bits: int,
    step_bits: int,
    m_steps: int,
    threads: int,
    pairs: int,
    *,
    cost_only: bool,
    has_warmup: bool,
) -> tuple[dict[str, object], dict[str, object]]:
    """Return ``(constexprs, options)`` shared by live launches and offline compile specs."""
    constexprs: dict[str, object] = {
        "state_bits": state_bits,
        "step_bits": step_bits,
        "threads": threads,
        "pairs": pairs,
        "cost_only": cost_only,
        "has_warmup": has_warmup,
    }
    options: dict[str, object] = {"num_warps": threads // WARP_SIZE}
    if m_steps > 0:
        constexprs["m_steps"] = m_steps
        if threads <= 512:
            options["maxnreg"] = nvidia_single_cta_maxnreg(threads // WARP_SIZE)
    return constexprs, options


def supports_viterbi_properties(capability: tuple[int, int], shared_optin: int) -> bool:
    """Whether an NVIDIA GPU with these properties runs the persistent forward kernels."""
    return capability >= (8, 0) and shared_optin >= SHARED_NEED


def viterbi_butterfly_steps(state_bits: int, step_bits: int, pairs: int) -> int:
    """Steps fused inside SMEM per outer butterfly tile (0 = pure SMEM, no global ping-pong)."""
    out_bits = state_bits - step_bits
    if ((1 << out_bits) * pairs) <= SMEM_MAX_CAP_PAIRS:
        return 0
    if step_bits >= 5:
        return 1
    m = (8 + step_bits - 1) // step_bits
    while m * step_bits >= out_bits or ((1 << (m * step_bits)) * pairs) > SMEM_MAX_CAP_PAIRS:
        m -= 1
    return m if m >= 1 else 1


def viterbi_geometry(state_bits: int, step_bits: int) -> tuple[int, int]:
    """Large-batch ``(threads, max_pairs_per_cta)`` for ``(L, K)`` (<=8 MiB/CTA)."""
    cap_bits = state_bits - step_bits
    if cap_bits >= 15:
        geom = (512, 2)
    elif cap_bits >= 13:
        geom = (512, 4)
    elif cap_bits >= 11:
        geom = (512, 8)
    elif cap_bits == 10:
        geom = (256, 8)
    elif cap_bits >= 8:
        geom = (256, 16)
    elif cap_bits == 7 or (cap_bits == 6 and step_bits >= 10):
        geom = (128, 16)
    else:
        geom = (32 if cap_bits == 0 else 64, 16)
    return geom


def _threads_for_schedule(state_bits: int, step_bits: int, pairs: int) -> int:
    """Zero-spill CTA thread count for ``(L, K, pairs)``."""
    if viterbi_butterfly_steps(state_bits, step_bits, pairs) > 0:
        return 512
    if state_bits != 18 or pairs >= 8:
        return viterbi_geometry(state_bits, step_bits)[0]
    if pairs == 4 and step_bits >= 9:
        return 512
    return 1024


def select_viterbi_schedule(
    state_bits: int,
    step_bits: int,
    num_rows: int,
    num_sms: int,
    *,
    cost_only: bool = False,
) -> tuple[int, int, int]:
    """Choose ``(threads, pairs_per_cta, m_steps)`` minimizing estimated GPU wave time."""
    sms = max(1, num_sms)
    max_pairs = viterbi_geometry(state_bits, step_bits)[1]
    if state_bits == 18 and not cost_only:
        best_pairs, best_cost = 1, float("inf")
        for p, wave_cost in _PAIRS_WAVE_COST:
            if p > max_pairs:
                break
            est_ctas = min(num_rows, (num_rows + 2 * p - 1) // (2 * p) + _EST_MB_PADDING_CTAS)
            waves = (est_ctas + sms - 1) // sms
            cost = waves * wave_cost
            if cost < best_cost:
                best_cost, best_pairs = cost, p
        pairs = best_pairs
    else:
        min_waves = 2 if viterbi_butterfly_steps(state_bits, step_bits, max_pairs) > 0 else 3
        if max_pairs > 4 and num_rows >= 2 * max_pairs * min_waves * sms:
            pairs = max_pairs
        else:
            pairs = min(4, max_pairs)
    threads = _threads_for_schedule(state_bits, step_bits, pairs)
    return threads, pairs, viterbi_butterfly_steps(state_bits, step_bits, pairs)


__all__ = [
    "BUCKET_HIST_BLOCK",
    "BUCKET_SCATTER_BLOCK",
    "CSR_GRID",
    "FP16_SCALE",
    "MAX_MB_BINS",
    "PACK_W_BLOCK",
    "SHARED_NEED",
    "SMEM_MAX_CAP_PAIRS",
    "TRACEBACK_SEQUENCES",
    "select_viterbi_schedule",
    "supports_viterbi_properties",
    "viterbi_bp_bytes",
    "viterbi_butterfly_steps",
    "viterbi_csr_bp_bytes",
    "viterbi_csr_compile_args",
    "viterbi_csr_cta_bp_bytes",
    "viterbi_csr_grid_size",
    "viterbi_csr_sm_ctas",
    "viterbi_csr_supported",
    "viterbi_forward_compile_args",
    "viterbi_geometry",
]
