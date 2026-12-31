"""Host runtime and launch orchestration for NVIDIA FP16x2 persistent Trellis v4 Viterbi.

One Gluon launch executes all ``T`` V=2 steps for a batch, packing two rows per 32-bit
word (``half2``) in registers, shared memory, and (for large state tables) global/L2
ping-pong workspace. Weights are pre-normalized once by the caller as
``(w / p2) * FP16_SCALE`` with shape ``[N, T, 2]``, and ``scale_codes`` holds the 6-bit
integer block scale ``m_b = code & 63`` (``[N]``). Every step decodes each state via the
parallel 24-bit multiplicative hash and exact ``Fix8+Rnd`` integer scaling
``q_i = (n_i * m_b + 128) >> 8`` into native ``half2`` values and evaluates
``(w0 - q0)^2 + (w1 - q1)^2`` without host-managed step loops.

One unified SMEM inner step covers the entire constant-stride ``k in [2..12]`` (1.0-6.0 bpw)
range using power-of-2 state-major ``[PHASES, TILE_CAP, PAIRS]`` storage for 128-bit
vectorized loads and stores and an ``i``-outer / ``p``-inner loop that amortizes each state
decode across 2 to 32 rows (``PAIRS in {1, 2, 4, 8, 16}``, chosen by batch size to avoid
wave-tail stalls):

- **Pure SMEM** (``CAP * PAIRS <= 8192``, i.e. ``<= 64 KiB``: ``L == 18, k >= 8``, coarse
  ``L in {10, 12}``, and small/medium batches on ``k in {5, 6, 7}``): two alternating
  ``[CAP, PAIRS]`` SMEM buffers with hoisted ``prevs`` reloads when ``SHIFT > 0`` and
  bit-exact 2-level chunked argmin on ``L == 18, k >= 9``.
- **Group-parallel SMEM butterfly** (``CAP * PAIRS > 8192``: large batches on
  ``L == 18, k in {2..7}``): batches ``GROUPS`` outer butterfly tiles simultaneously in
  ``<= 64 KiB`` SMEM (16 independent warp-local tiles with ``M = 1`` for ``k in {5, 6, 7}``;
  coalesced-gather multi-step tiles with ``M = 2`` for ``k == 4``, ``M = 3`` for ``k == 3``,
  and ``M = 4`` for ``k == 2``), touching the persistent global/L2 ``[GRID, 2, CAP, PAIRS]``
  ping-pong buffer once per ``M`` steps and storing backpointers in tile-contiguous order
  (2-bit packed for ``k == 2``).
"""

# Triton/Gluon kernel grid launches pass constexprs and compiler options dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

import functools
from dataclasses import dataclass, replace

import torch
import triton
from triton.compiler import CompiledKernel

from piper_kernels._triton.runtime import device_context, triton_version
from piper_kernels._triton.targets import (
    WARP_SIZE,
    AcceleratorTarget,
    device_multiprocessor_count,
    nvidia_max_active_ctas_per_sm,
)

from ..._layout import STATE_BITS, VECTOR_DIM
from ..._reference import compute_code_numerator_pairs
from ._policy import (
    BUCKET_HIST_BLOCK,
    BUCKET_SCATTER_BLOCK,
    CSR_GRID,
    FP16_SCALE,
    MAX_MB_BINS,
    PACK_W_BLOCK,
    SHARED_NEED,
    TRACEBACK_SEQUENCES,
    select_viterbi_schedule,
    supports_viterbi_properties,
    viterbi_bp_bytes,
    viterbi_csr_bp_bytes,
    viterbi_csr_compile_args,
    viterbi_csr_cta_bp_bytes,
    viterbi_csr_grid_size,
    viterbi_csr_sm_ctas,
    viterbi_csr_supported,
    viterbi_forward_compile_args,
    viterbi_geometry,
)
from .kernels import (
    trellis_viterbi_bucket_hist_nvidia_kernel,
    trellis_viterbi_bucket_plan_nvidia_kernel,
    trellis_viterbi_bucket_scatter_nvidia_kernel,
    trellis_viterbi_forward_butterfly_nvidia_kernel,
    trellis_viterbi_forward_smem_nvidia_kernel,
    trellis_viterbi_pack_pairs_nvidia_kernel,
    trellis_viterbi_tail_biting_csr_nvidia_kernel,
    trellis_viterbi_traceback_nvidia_kernel,
)

_MIN_TRITON = (3, 9)
_TRITON_VERSION = triton_version()
# Cap multi-wave backpointer batching and concurrent worker-stream pools at 512 MiB; default
# calls still run at least one full GPU wave (<= 1.36 GiB on 170-SM sm120 under <= 8 MiB/CTA).
BACKPOINTER_BUDGET_BYTES = 512 << 20

type _Specialization = tuple[int, int, int, int, int, bool, bool]


def _cta_bp_bytes(state_bits: int, step_bits: int, pairs_per_cta: int, trace_steps: int) -> int:
    cap = 1 << (state_bits - step_bits)
    bp_width = (cap >> 1) if step_bits == 2 else cap
    return pairs_per_cta * trace_steps * bp_width * viterbi_bp_bytes(step_bits)


@dataclass(frozen=True, slots=True)
class _WalkConfig:
    """Resolved schedule and backpointer geometry for one Viterbi walk launch."""

    state_bits: int
    step_bits: int
    m_steps: int
    threads: int
    pairs_per_cta: int
    length: int
    write_bp_from: int
    cost_only: bool
    num_sms: int

    @property
    def trace_steps(self) -> int:
        return self.length - self.write_bp_from

    @property
    def rows_per_cta(self) -> int:
        return 2 * self.pairs_per_cta

    @property
    def cap(self) -> int:
        return 1 << (self.state_bits - self.step_bits)

    @property
    def bp_bytes(self) -> int:
        return viterbi_bp_bytes(self.step_bits)

    @property
    def bp_pack2(self) -> bool:
        return self.step_bits == 2

    @property
    def bp_width(self) -> int:
        return (self.cap >> 1) if self.bp_pack2 else self.cap

    @property
    def bp_dtype(self) -> torch.dtype:
        return _bp_dtype(self.bp_bytes)

    @property
    def has_warmup(self) -> bool:
        return (not self.cost_only) and (self.write_bp_from > 0)

    @property
    def specialization(self) -> _Specialization:
        return (
            self.state_bits,
            self.step_bits,
            self.m_steps,
            self.threads,
            self.pairs_per_cta,
            self.cost_only,
            self.has_warmup,
        )


@dataclass(frozen=True, slots=True)
class _BucketLayout:
    """Zero-sync GPU ``m_b``-bucket packing tensors for one input batch."""

    slot_to_row: torch.Tensor
    row_to_slot: torch.Tensor
    mb_cta: torch.Tensor
    active_ctas: torch.Tensor
    total_ctas: int


@functools.cache
def _supports_index(index: int) -> bool:
    props = torch.cuda.get_device_properties(index)
    return supports_viterbi_properties(
        (props.major, props.minor), props.shared_memory_per_block_optin
    )


def _index(device: torch.device) -> int:
    return torch.cuda.current_device() if device.index is None else device.index


def supports_encoder_device(device: torch.device) -> bool:
    """Whether ``run_viterbi`` runs on ``device``: NVIDIA SM80+ with ``SHARED_NEED`` bytes
    of opt-in shared memory per CTA under Triton 3.9+."""
    if _TRITON_VERSION < _MIN_TRITON:
        return False
    target = AcceleratorTarget.from_device(device)
    if not (target.is_nvidia_cuda and target.is_supported):
        return False
    return _supports_index(_index(device))


def _bp_dtype(bp_bytes: int) -> torch.dtype:
    return {1: torch.uint8, 2: torch.uint16, 4: torch.uint32}[bp_bytes]


@functools.cache
def _compiled_smem(specialization: _Specialization, index: int) -> CompiledKernel:
    state_bits, step_bits, m_steps, threads, pairs, cost_only, has_warmup = specialization
    u32, i32 = torch.uint32, torch.int32
    bp_dtype = _bp_dtype(viterbi_bp_bytes(step_bits))
    constexprs, options = viterbi_forward_compile_args(
        state_bits, step_bits, m_steps, threads, pairs, cost_only=cost_only, has_warmup=has_warmup
    )
    with torch.cuda.device(index):
        kernel = trellis_viterbi_forward_smem_nvidia_kernel.warmup(
            u32, u32, i32, i32, i32, u32, bp_dtype, 1, 0, 1, 0, 0, grid=(1,),
            **constexprs, **options,
        )  # fmt: skip
        # Private: n_regs is populated only once the CUDA module handle is initialized.
        kernel._init_handles()
    return kernel


@functools.cache
def _wave_ctas_for_index(specialization: _Specialization, index: int) -> int:
    _, _, m_steps, threads, _, _, _ = specialization
    if m_steps > 0:
        return max(1, device_multiprocessor_count(index))
    kernel = _compiled_smem(specialization, index)
    props = torch.cuda.get_device_properties(index)
    target = AcceleratorTarget.from_device(torch.device("cuda", index))
    max_ctas_per_sm = nvidia_max_active_ctas_per_sm(
        target,
        n_regs=int(getattr(kernel, "n_regs", 0) or 0),
        shared_bytes=int(getattr(getattr(kernel, "metadata", None), "shared", 0) or 0),
        num_warps=threads // WARP_SIZE,
        regs_per_sm=int(getattr(props, "regs_per_multiprocessor", 0) or 0) or None,
        max_threads_per_sm=props.max_threads_per_multi_processor,
        smem_per_sm=props.shared_memory_per_multiprocessor,
    )
    return props.multi_processor_count * max_ctas_per_sm


def _max_bucket_ctas(n: int, rows_per_cta: int) -> int:
    """Exact tight upper bound on padded CTA count across up to 64 ``m_b`` bins."""
    active_bins = min(MAX_MB_BINS, n)
    return active_bins + (n - active_bins) // rows_per_cta


@functools.cache
def _uniform_csr_tables(index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build and cache the 1.03 MiB 64x64 uniform numerator CSR + integral image for ``2^18``."""
    device = torch.device("cuda", index)
    with torch.cuda.device(index), torch.inference_mode(False), torch.no_grad():
        all_s = torch.arange(1 << STATE_BITS, dtype=torch.int64, device=device)
        n0, n1 = compute_code_numerator_pairs(all_s)
        bx = ((n0 + 512) >> 4).clamp(0, CSR_GRID - 1)
        by = ((n1 + 512) >> 4).clamp(0, CSR_GRID - 1)
        cell = by * CSR_GRID + bx
        sorted_states = torch.argsort(cell).to(torch.uint32).contiguous()
        cell_counts = torch.bincount(cell, minlength=CSR_GRID * CSR_GRID)
        cell_offsets = torch.zeros(CSR_GRID * CSR_GRID + 1, dtype=torch.int32, device=device)
        torch.cumsum(cell_counts, dim=0, out=cell_offsets[1:])
        integral = torch.zeros((CSR_GRID + 1, CSR_GRID + 1), dtype=torch.int32, device=device)
        integral[1:, 1:] = cell_counts.view(CSR_GRID, CSR_GRID).cumsum(0).cumsum(1)
        # Synchronize once so concurrent worker streams may read these immutable tables safely.
        torch.cuda.current_stream(index).synchronize()
    return sorted_states, cell_offsets, integral


def estimate_viterbi_bucket_work(
    state_bits: int,
    step_bits: int,
    num_blocks: int,
    length: int,
    num_sms: int,
) -> tuple[int, int]:
    """Estimate ``(padded_ctas, backpointer_bytes)`` for one Viterbi bucket launch."""
    if num_blocks <= 0:
        return (0, 0)
    if viterbi_csr_supported(state_bits, step_bits):
        grid_size = viterbi_csr_grid_size(
            step_bits, num_blocks, length, num_sms, BACKPOINTER_BUDGET_BYTES
        )
        return (
            viterbi_csr_sm_ctas(step_bits, num_blocks),
            grid_size * viterbi_csr_cta_bp_bytes(step_bits, length),
        )
    _, pairs, _ = select_viterbi_schedule(
        state_bits, step_bits, num_blocks, num_sms, cost_only=False
    )
    padded_ctas = _max_bucket_ctas(num_blocks, 2 * pairs)
    cta_bytes = _cta_bp_bytes(state_bits, step_bits, pairs, length)
    wave_cap = max(num_sms, BACKPOINTER_BUDGET_BYTES // max(1, cta_bytes))
    return (padded_ctas, min(padded_ctas, wave_cap) * cta_bytes)


def _bucket_pack_rows(scale_codes: torch.Tensor, rows_per_cta: int) -> _BucketLayout:
    """Zero-sync GPU ``m_b``-bucket packing for ``scale_codes [N]``."""
    n = scale_codes.shape[0]
    device = scale_codes.device
    max_ctas = _max_bucket_ctas(n, rows_per_cta)
    max_slots = max_ctas * rows_per_cta
    codes = scale_codes.contiguous()

    with device_context(device):
        counts = torch.zeros(MAX_MB_BINS, dtype=torch.int32, device=device)
        bin_slot_base = torch.empty(MAX_MB_BINS, dtype=torch.int32, device=device)
        bin_cursor = torch.empty(MAX_MB_BINS, dtype=torch.int32, device=device)
        active_ctas = torch.empty(1, dtype=torch.int32, device=device)
        slot_to_row = torch.zeros(max_slots, dtype=torch.int32, device=device)
        row_to_slot = torch.empty(n, dtype=torch.int32, device=device)
        mb_cta = torch.empty(max_ctas, dtype=torch.int32, device=device)

        trellis_viterbi_bucket_hist_nvidia_kernel[(triton.cdiv(n, BUCKET_HIST_BLOCK),)](
            codes, counts, n, block=BUCKET_HIST_BLOCK, num_warps=4
        )
        trellis_viterbi_bucket_plan_nvidia_kernel[(1,)](
            counts,
            bin_slot_base,
            bin_cursor,
            active_ctas,
            rows_per_cta=rows_per_cta,
            num_warps=2,
        )
        trellis_viterbi_bucket_scatter_nvidia_kernel[(triton.cdiv(n, BUCKET_SCATTER_BLOCK),)](
            codes,
            counts,
            bin_slot_base,
            bin_cursor,
            slot_to_row,
            row_to_slot,
            mb_cta,
            n,
            rows_per_cta=rows_per_cta,
            block=BUCKET_SCATTER_BLOCK,
            num_warps=4,
        )

    return _BucketLayout(slot_to_row, row_to_slot, mb_cta, active_ctas, max_ctas)


def _pack_w_pairs(
    w_u32: torch.Tensor,
    buckets: _BucketLayout,
    w0_packed: torch.Tensor,
    w1_packed: torch.Tensor,
    *,
    cfg: _WalkConfig,
    batch_pairs: int,
    slot_offset: int,
) -> None:
    """Pack ``w_u32 [N, T]`` into pre-allocated ``[T, batch_pairs]`` uint32 (``half2``) grids."""
    grid = (cfg.length, triton.cdiv(batch_pairs, PACK_W_BLOCK))
    with device_context(w_u32.device):
        trellis_viterbi_pack_pairs_nvidia_kernel[grid](
            w_u32,
            buckets.slot_to_row,
            buckets.active_ctas,
            w0_packed,
            w1_packed,
            batch_pairs,
            cfg.length,
            slot_offset,
            pairs_per_cta=cfg.pairs_per_cta,
            block_p=PACK_W_BLOCK,
            num_warps=4,
        )


def _launch_forward(
    w_packed: tuple[torch.Tensor, torch.Tensor],
    buckets: _BucketLayout,
    start_pair: torch.Tensor,
    out_pair: torch.Tensor,
    bp_pair: torch.Tensor,
    ws: torch.Tensor | None,
    *,
    cfg: _WalkConfig,
    nb_ctas: int,
    cta_offset: int,
    constrained: int,
) -> None:
    w0_packed, w1_packed = w_packed
    nb_pairs = nb_ctas * cfg.pairs_per_cta
    constexprs, options = viterbi_forward_compile_args(
        cfg.state_bits,
        cfg.step_bits,
        cfg.m_steps,
        cfg.threads,
        cfg.pairs_per_cta,
        cost_only=cfg.cost_only,
        has_warmup=cfg.has_warmup,
    )
    kwargs = {**constexprs, **options}
    with device_context(w0_packed.device):
        if cfg.m_steps > 0:
            assert ws is not None
            grid = min(nb_ctas, cfg.num_sms)
            trellis_viterbi_forward_butterfly_nvidia_kernel[(grid,)](
                w0_packed, w1_packed, buckets.mb_cta, buckets.active_ctas, start_pair, out_pair,
                bp_pair, ws, nb_pairs, cta_offset, nb_ctas, grid, cfg.length, constrained,
                cfg.write_bp_from, **kwargs,
            )  # fmt: skip
        else:
            trellis_viterbi_forward_smem_nvidia_kernel[(nb_ctas,)](
                w0_packed, w1_packed, buckets.mb_cta, buckets.active_ctas, start_pair, out_pair,
                bp_pair, nb_pairs, cta_offset, cfg.length, constrained, cfg.write_bp_from, **kwargs,
            )  # fmt: skip


def _resolve_batch_ctas(
    cfg: _WalkConfig,
    total_ctas: int,
    device: torch.device,
    max_backpointer_bytes: int | None,
) -> int:
    if cfg.cost_only:
        return total_ctas
    cta_bytes = _cta_bp_bytes(cfg.state_bits, cfg.step_bits, cfg.pairs_per_cta, cfg.trace_steps)
    budget = BACKPOINTER_BUDGET_BYTES if max_backpointer_bytes is None else max_backpointer_bytes
    max_bp_ctas = budget // cta_bytes
    if total_ctas <= max_bp_ctas:
        return total_ctas
    wave_ctas = max(1, _wave_ctas_for_index(cfg.specialization, _index(device)))
    if max_bp_ctas >= wave_ctas:
        return (max_bp_ctas // wave_ctas) * wave_ctas
    if max_backpointer_bytes is None:
        return min(total_ctas, wave_ctas)
    return max(1, max_bp_ctas)


def _validate_w_norm_h(w_norm_h: torch.Tensor) -> tuple[int, int]:
    if w_norm_h.ndim != 3 or w_norm_h.shape[2] != VECTOR_DIM:
        raise ValueError(
            f"w_norm_h must have shape [N, T, {VECTOR_DIM}], got {tuple(w_norm_h.shape)}"
        )
    return w_norm_h.shape[0], w_norm_h.shape[1]


def _resolve_walk_config(
    state_bits: int,
    step_bits: int,
    w_norm_h: torch.Tensor,
    *,
    cost_only: bool,
    write_bp_from: int = 0,
) -> _WalkConfig:
    num_sms = max(1, device_multiprocessor_count(w_norm_h.device))
    threads, pairs_per_cta, m_steps = select_viterbi_schedule(
        state_bits, step_bits, w_norm_h.shape[0], num_sms, cost_only=cost_only
    )
    return _WalkConfig(
        state_bits=state_bits,
        step_bits=step_bits,
        m_steps=m_steps,
        threads=threads,
        pairs_per_cta=pairs_per_cta,
        length=w_norm_h.shape[1],
        write_bp_from=write_bp_from,
        cost_only=cost_only,
        num_sms=num_sms,
    )


def _as_aligned_u32(w_norm_h: torch.Tensor) -> torch.Tensor:
    """Return a 4-byte-aligned contiguous ``uint32`` view of FP16x2 ``w_norm_h [N, T, 2]``."""
    w_contig = w_norm_h.contiguous()
    if w_contig.data_ptr() % 4 != 0:
        w_contig = w_contig.clone()
    return w_contig.view(torch.uint32)


def _run_walk(
    w_norm_h: torch.Tensor,
    buckets: _BucketLayout,
    overlap: torch.Tensor | None,
    cfg: _WalkConfig,
    *,
    max_backpointer_bytes: int | None = None,
) -> torch.Tensor:
    device = w_norm_h.device
    n = w_norm_h.shape[0]

    with device_context(device):
        w_u32 = _as_aligned_u32(w_norm_h)

        batch_ctas = _resolve_batch_ctas(cfg, buckets.total_ctas, device, max_backpointer_bytes)
        batch_pairs = batch_ctas * cfg.pairs_per_cta
        w0_buf = torch.empty(cfg.length * batch_pairs, dtype=torch.uint32, device=device)
        w1_buf = torch.empty(cfg.length * batch_pairs, dtype=torch.uint32, device=device)
        out_buf = torch.empty(batch_pairs, dtype=torch.uint32, device=device)
        dummy_start = torch.empty(1, dtype=torch.int32, device=device)
        ws = (
            torch.empty(
                min(batch_ctas, cfg.num_sms) * 2 * cfg.cap * cfg.pairs_per_cta,
                dtype=torch.uint32,
                device=device,
            )
            if cfg.m_steps > 0
            else None
        )

        if cfg.cost_only:
            w0_packed = w0_buf.view(cfg.length, batch_pairs)
            w1_packed = w1_buf.view(cfg.length, batch_pairs)
            bp_pair = torch.empty(1, dtype=cfg.bp_dtype, device=device)
            _pack_w_pairs(
                w_u32,
                buckets,
                w0_packed,
                w1_packed,
                cfg=cfg,
                batch_pairs=batch_pairs,
                slot_offset=0,
            )
            _launch_forward(
                (w0_packed, w1_packed), buckets, dummy_start, out_buf, bp_pair, ws,
                cfg=cfg, nb_ctas=buckets.total_ctas, cta_offset=0, constrained=0,
            )  # fmt: skip
            return out_buf.view(torch.float16).view(-1)[buckets.row_to_slot]

        bp_storage = torch.empty(
            cfg.trace_steps * batch_pairs * cfg.bp_width, dtype=cfg.bp_dtype, device=device
        )
        overlap_c = None if overlap is None else overlap.to(torch.int32).contiguous()
        dummy_ov = torch.empty(1, dtype=torch.int32, device=device)
        states_t = torch.empty((cfg.trace_steps, n), dtype=torch.int32, device=device)

        for c0 in range(0, buckets.total_ctas, batch_ctas):
            nb_ctas = min(buckets.total_ctas, c0 + batch_ctas) - c0
            nb_pairs = nb_ctas * cfg.pairs_per_cta
            nb_slots = nb_ctas * cfg.rows_per_cta
            slot_offset = c0 * cfg.rows_per_cta
            w0_packed = w0_buf[: cfg.length * nb_pairs].view(cfg.length, nb_pairs)
            w1_packed = w1_buf[: cfg.length * nb_pairs].view(cfg.length, nb_pairs)
            out_pair = out_buf[:nb_pairs]
            _pack_w_pairs(
                w_u32, buckets, w0_packed, w1_packed, cfg=cfg, batch_pairs=nb_pairs,
                slot_offset=slot_offset,
            )  # fmt: skip
            if overlap_c is None:
                start_pair = dummy_start
                constrained = 0
            else:
                s_slice = buckets.slot_to_row[slot_offset : slot_offset + nb_slots]
                ov_b = overlap_c[s_slice].to(torch.int64).view(nb_pairs, 2)
                start_pair = (ov_b[:, 0] | (ov_b[:, 1] << 16)).to(torch.int32).contiguous()
                constrained = 1
            bp_pair = bp_storage[: cfg.trace_steps * nb_pairs * cfg.bp_width].view(
                cfg.trace_steps, nb_pairs, cfg.bp_width
            )
            _launch_forward(
                (w0_packed, w1_packed), buckets, start_pair, out_pair, bp_pair, ws,
                cfg=cfg, nb_ctas=nb_ctas, cta_offset=c0, constrained=constrained,
            )  # fmt: skip
            trellis_viterbi_traceback_nvidia_kernel[(triton.cdiv(nb_slots, TRACEBACK_SEQUENCES),)](
                bp_pair,
                buckets.slot_to_row,
                buckets.row_to_slot,
                buckets.active_ctas,
                out_pair,
                dummy_ov if overlap_c is None else overlap_c,
                states_t,
                n,
                nb_pairs,
                cfg.trace_steps,
                cfg.write_bp_from,
                slot_offset,
                nb_slots,
                rows_per_cta=cfg.rows_per_cta,
                state_bits=cfg.state_bits,
                step_bits=cfg.step_bits,
                m_steps=cfg.m_steps,
                bp_width=cfg.bp_width,
                bp_bytes=cfg.bp_bytes,
                bp_pack2=cfg.bp_pack2,
                block=TRACEBACK_SEQUENCES,
                has_overlap=overlap_c is not None,
                num_warps=2,
            )
        del bp_storage, w0_buf, w1_buf, out_buf, ws
        return states_t.T.contiguous()


def run_viterbi(
    state_bits: int,
    step_bits: int,
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    overlap: torch.Tensor | None = None,
    *,
    cost_only: bool = False,
    write_bp_from: int = 0,
    max_backpointer_bytes: int | None = None,
) -> torch.Tensor:
    """Run constant-stride FP16x2 V=2 Viterbi over ``w_norm_h [N, T, 2]`` and ``scale_codes [N]``.

    With ``cost_only=True``, returns minimum final costs ``[N]`` (float16) without writing
    backpointers. Otherwise traces back steps ``write_bp_from..T-1`` and returns ``state_bits``-bit
    states ``[N, T - write_bp_from]`` (int32).
    """
    if cost_only and overlap is not None:
        raise ValueError("overlap is not supported with cost_only=True")
    n, length = _validate_w_norm_h(w_norm_h)
    if write_bp_from < 0 or write_bp_from > length:
        raise ValueError(f"write_bp_from must be in [0, {length}], got {write_bp_from}")
    device = w_norm_h.device
    trace_steps = length - write_bp_from
    if n == 0:
        if cost_only:
            return torch.empty(0, dtype=torch.float16, device=device)
        return torch.empty(0, trace_steps, dtype=torch.int32, device=device)
    if not cost_only and trace_steps == 0:
        return torch.empty(n, 0, dtype=torch.int32, device=device)

    cfg = _resolve_walk_config(
        state_bits, step_bits, w_norm_h, cost_only=cost_only, write_bp_from=write_bp_from
    )
    buckets = _bucket_pack_rows(scale_codes, cfg.rows_per_cta)
    return _run_walk(w_norm_h, buckets, overlap, cfg, max_backpointer_bytes=max_backpointer_bytes)


def _run_tail_biting_csr(
    step_bits: int,
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    overlap_span: int,
    *,
    max_backpointer_bytes: int | None = None,
) -> torch.Tensor:
    device = w_norm_h.device
    n, length, _ = w_norm_h.shape
    num_sms = max(1, device_multiprocessor_count(device))
    budget = BACKPOINTER_BUDGET_BYTES if max_backpointer_bytes is None else max_backpointer_bytes
    grid_size = viterbi_csr_grid_size(step_bits, n, length, num_sms, budget)
    cap = 1 << (STATE_BITS - step_bits)
    bp_dtype = _bp_dtype(viterbi_csr_bp_bytes(step_bits))
    sorted_states, cell_offsets, integral = _uniform_csr_tables(_index(device))
    constexprs, options = viterbi_csr_compile_args(step_bits)

    with device_context(device):
        w_u32 = _as_aligned_u32(w_norm_h).reshape(n, length)
        bp_ws = torch.empty((grid_size, length, cap), dtype=bp_dtype, device=device)
        states_out = torch.empty((n, length), dtype=torch.int32, device=device)
        trellis_viterbi_tail_biting_csr_nvidia_kernel[(grid_size,)](
            w_u32,
            scale_codes.contiguous(),
            cell_offsets,
            sorted_states,
            integral,
            bp_ws,
            states_out,
            n,
            length,
            overlap_span,
            grid_size,
            **constexprs,
            **options,
        )
        del bp_ws
        return states_out


def run_viterbi_tail_biting(
    state_bits: int,
    step_bits: int,
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    overlap_span: int,
    *,
    max_backpointer_bytes: int | None = None,
) -> torch.Tensor:
    """Run QTIP Algorithm 4 overlap + constrained tail-biting Viterbi.

    Uses the single-launch persistent Uniform-2D CSR kernel for ``state_bits == 18`` and
    ``step_bits in [6..12]`` (3.0-6.0 bpw), and the exact shared-bucket two-pass path otherwise.
    """
    n, length = _validate_w_norm_h(w_norm_h)
    if length < 2:
        raise ValueError(f"tail-biting Viterbi requires length >= 2, got {length}")
    if overlap_span <= 0 or overlap_span > length // 2:
        raise ValueError(f"overlap_span must be in [1, {length // 2}], got {overlap_span}")
    if n == 0:
        return torch.empty(0, length, dtype=torch.int32, device=w_norm_h.device)
    if viterbi_csr_supported(state_bits, step_bits):
        return _run_tail_biting_csr(
            step_bits,
            w_norm_h,
            scale_codes,
            overlap_span,
            max_backpointer_bytes=max_backpointer_bytes,
        )

    cfg_main = _resolve_walk_config(state_bits, step_bits, w_norm_h, cost_only=False)
    buckets = _bucket_pack_rows(scale_codes, cfg_main.rows_per_cta)
    ov_w_h = torch.cat((w_norm_h[:, length - overlap_span :], w_norm_h[:, :overlap_span]), dim=1)
    cfg_ov = replace(cfg_main, length=2 * overlap_span, write_bp_from=overlap_span)
    ov_states = _run_walk(
        ov_w_h, buckets, None, cfg_ov, max_backpointer_bytes=max_backpointer_bytes
    )
    overlap = (ov_states[:, 0] >> step_bits).contiguous()
    del ov_w_h, ov_states
    return _run_walk(
        w_norm_h, buckets, overlap, cfg_main, max_backpointer_bytes=max_backpointer_bytes
    )


__all__ = [
    "BACKPOINTER_BUDGET_BYTES",
    "FP16_SCALE",
    "SHARED_NEED",
    "estimate_viterbi_bucket_work",
    "run_viterbi",
    "run_viterbi_tail_biting",
    "select_viterbi_schedule",
    "supports_encoder_device",
    "supports_viterbi_properties",
    "viterbi_geometry",
]
