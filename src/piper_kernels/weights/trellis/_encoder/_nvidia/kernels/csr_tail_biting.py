"""Gluon persistent Uniform-2D CSR tail-biting Viterbi kernel for high-rate Trellis v4.

For ``L = 18`` and ``step_bits in [6..12]`` (3.0-6.0 bpw), all ``2^18`` Trellis v4 codewords
are pre-binned once per GPU into a 1.03 MiB 64x64 uniform spatial CSR over the integer
numerator plane ``(N0, N1) in [-512, 512)^2`` (bin width 16) plus a 16.5 KiB 65x65 2-D
prefix-sum table (integral image). Each persistent CTA processes whole rows independently in
<= 32 KiB SMEM without ``m_b``-bucket packing in one unified two-stage loop:

- **Stage 0 (overlap):** runs ``2 * overlap_span`` unconstrained CSR steps, reduces the best
  final state in SMEM, and traces back ``overlap_span`` steps to obtain ``j0``.
- **Stage 1 (constrained main):** runs ``length`` steps starting and ending at ``j0`` using
  exact zero-atomic transitions at ``t = 0`` (plus ``t = 1`` when ``step_bits < out_bits``)
  and exact register-reduced incoming edges to ``j0`` at ``t = length - 1``, then traces back
  ``j0`` in-CTA directly into ``states_out``.

At every CSR step, the square window centered on the true target ``(N0*, N1*)`` expands via
``O(1)`` integral-image lookups until it contains at least ``min_edges = 3 * cap + 1024``
codewords—guaranteeing supercritical connectivity everywhere without radial clipping. Edge
costs are packed as ``(fp16_cost_u16 << 16) | arg`` and merged with ``atom.shared.min.u32``
against sentinel ``0x7C00FFFF`` (sanitized to ``0`` on backpointer store), keeping results
deterministic and tail-biting-valid even under FP16 cost overflow.
"""

# Gluon's frontend has no starred unpacking and uses runtime constexpr specialization.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportAttributeAccessIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .._policy import CSR_GRID
from ._primitives import (
    IDENTITY_SMEM_LAYOUT,
    decode_v2_h2,
    eval_v2_cost,
    shared_address,
    thread_index,
    thread_layout,
)

_CSR_GRID = gl.constexpr(CSR_GRID)
_INTEGRAL_STRIDE = gl.constexpr(CSR_GRID + 1)
_INF_U32 = gl.constexpr(0x7C00FFFF)  # FP16 +inf cost in hi 16 bits, sentinel 0xFFFF > max arg


@gluon.jit
def _splat_u32(val, threads: gl.constexpr):
    return gl.full([threads], 0, gl.uint32, thread_layout(threads)) | val.to(gl.uint32)


@gluon.jit
def _st_shared(addr, val, keep=0, predicated: gl.constexpr = False):
    if predicated:
        gl.inline_asm(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.shared.u32 [$0], $1; }",
            ("r", "r", "r"),
            [addr, val, keep],
            (),
            is_pure=False,
        )
    else:
        gl.inline_asm("st.shared.u32 [$0], $1;", ("r", "r"), [addr, val], (), is_pure=False)


@gluon.jit
def _ld_shared(addr, keep=0, predicated: gl.constexpr = False, default_u32: gl.constexpr = 0):
    if predicated:
        asm: gl.constexpr = (
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; "
            f"mov.u32 $0, {default_u32}; @p ld.shared.u32 $0, [$1]; }}"
        )
        return gl.inline_asm_elementwise(
            asm, "=r,r,r", [addr, keep], dtype=gl.uint32, is_pure=False, pack=1
        )
    return gl.inline_asm_elementwise(
        "ld.shared.u32 $0, [$1];", "=r,r", [addr], dtype=gl.uint32, is_pure=False, pack=1
    )


@gluon.jit
def _atom_min_shared(addr, val, keep=0, predicated: gl.constexpr = False):
    if predicated:
        gl.inline_asm(
            "{ .reg .pred p; .reg .u32 tmp; setp.ne.b32 p, $2, 0; "
            "@p atom.shared.min.u32 tmp, [$0], $1; }",
            ("r", "r", "r"),
            [addr, val, keep],
            (),
            is_pure=False,
        )
    else:
        gl.inline_asm(
            "{ .reg .u32 tmp; atom.shared.min.u32 tmp, [$0], $1; }",
            ("r", "r"),
            [addr, val],
            (),
            is_pure=False,
        )


@gluon.jit
def _eval_edge_packed(
    s, mb_x4_v, w0_h, w1_h, in_addr, zero_v,
    step_bits: gl.constexpr, out_bits: gl.constexpr, from_zero: gl.constexpr,
):  # fmt: skip
    """Decode ``s`` via ``_primitives`` and return packed ``(fp16_cost << 16) | arg``."""
    q0, q1 = decode_v2_h2(s, mb_x4_v)
    prev_h = (
        zero_v if from_zero else (_ld_shared(in_addr + ((s >> step_bits).to(gl.int32) << 2)) >> 16)
    )
    tot_h = eval_v2_cost(w0_h, w1_h, q0, q1, prev_h)
    return (tot_h << 16) | (s >> out_bits)


@gluon.jit
def _fill_smem(base_addr, val_v, tid, cap: gl.constexpr, threads: gl.constexpr):
    for ci in gl.static_range((cap + threads - 1) // threads):
        idx = ci * threads + tid
        if ci * threads + threads <= cap:
            _st_shared(base_addr + idx * 4, val_v)
        else:
            _st_shared(base_addr + idx * 4, val_v, (idx < cap).to(gl.int32), True)


@gluon.jit
def _store_bp_from_smem(
    out_addr, bp_row_ptr, tid, cap: gl.constexpr, threads: gl.constexpr, bp_u8: gl.constexpr
):
    for ci in gl.static_range((cap + threads - 1) // threads):
        idx = ci * threads + tid
        if ci * threads + threads <= cap:
            word = _ld_shared(out_addr + idx * 4)
            safe = gl.where(word == _INF_U32, 0, word)
            gl.store(
                bp_row_ptr + idx,
                (safe & 0xFF).to(gl.uint8) if bp_u8 else (safe & 0xFFFF).to(gl.uint16),
            )
        else:
            m = idx < cap
            word = _ld_shared(out_addr + idx * 4, m.to(gl.int32), True, 0)
            safe = gl.where(word == _INF_U32, 0, word)
            gl.store(
                bp_row_ptr + idx,
                (safe & 0xFF).to(gl.uint8) if bp_u8 else (safe & 0xFFFF).to(gl.uint16),
                mask=m,
            )


@gluon.jit
def _rect_count(integral_ptr, x0, y0, win):
    x1 = x0 + win
    y1 = y0 + win
    return (
        gl.load(integral_ptr + y1 * _INTEGRAL_STRIDE + x1)
        - gl.load(integral_ptr + y1 * _INTEGRAL_STRIDE + x0)
        - gl.load(integral_ptr + y0 * _INTEGRAL_STRIDE + x1)
        + gl.load(integral_ptr + y0 * _INTEGRAL_STRIDE + x0)
    )


@gluon.jit
def _win_origin(hb, win):
    return gl.minimum(gl.maximum((hb + 1 - win) >> 1, 0), _CSR_GRID - win)


@gluon.jit
def _csr_step_window(
    w_h2, inv_mb_scale, mb_x4_v, in_addr, out_addr, zero_v, tid,
    offsets_ptr, states_ptr, integral_ptr,
    step_bits: gl.constexpr, out_bits: gl.constexpr, cap: gl.constexpr, threads: gl.constexpr,
    base_win: gl.constexpr, min_edges: gl.constexpr,
):  # fmt: skip
    w0_f = (w_h2 & 0xFFFF).to(gl.uint16).to(gl.float16, bitcast=True).to(gl.float32) * inv_mb_scale
    w1_f = (w_h2 >> 16).to(gl.uint16).to(gl.float16, bitcast=True).to(gl.float32) * inv_mb_scale
    hb0 = gl.minimum(gl.maximum(((w0_f + 512.0) * 0.125).to(gl.int32), 0), 2 * _CSR_GRID - 1)
    hb1 = gl.minimum(gl.maximum(((w1_f + 512.0) * 0.125).to(gl.int32), 0), 2 * _CSR_GRID - 1)

    win = base_win + (hb0 & 0)
    x0 = _win_origin(hb0, win)
    y0 = _win_origin(hb1, win)
    while (win < _CSR_GRID) and (_rect_count(integral_ptr, x0, y0, win) < min_edges):
        win = gl.minimum(win + gl.maximum(1, win >> 3), _CSR_GRID)
        x0 = _win_origin(hb0, win)
        y0 = _win_origin(hb1, win)

    w0_h = _splat_u32(w_h2 & 0xFFFF, threads)
    w1_h = _splat_u32(w_h2 >> 16, threads)
    for dy in range(win):
        c_start = (y0 + dy) * _CSR_GRID + x0
        p0 = gl.load(offsets_ptr + c_start)
        p1 = gl.load(offsets_ptr + c_start + win)
        cur = p0
        while cur + threads <= p1:
            s = gl.load(states_ptr + cur + tid)
            packed = _eval_edge_packed(
                s, mb_x4_v, w0_h, w1_h, in_addr, zero_v, step_bits, out_bits, False
            )
            _atom_min_shared(out_addr + ((s & (cap - 1)).to(gl.int32) << 2), packed)
            cur = cur + threads
        if cur < p1:
            pos = cur + tid
            m = pos < p1
            s = gl.load(states_ptr + pos, mask=m, other=0)
            packed = _eval_edge_packed(
                s, mb_x4_v, w0_h, w1_h, in_addr, zero_v, step_bits, out_bits, False
            )
            _atom_min_shared(
                out_addr + ((s & (cap - 1)).to(gl.int32) << 2), packed, m.to(gl.int32), True
            )


@gluon.jit
def _exact_dense_step(
    a_base, w_h2, mb_x4_v, in_addr, out_addr, inf_v, zero_v, tid, zero_dyn,
    step_bits: gl.constexpr, out_bits: gl.constexpr, cap: gl.constexpr, threads: gl.constexpr,
    n_sub: gl.constexpr, from_zero: gl.constexpr,
):  # fmt: skip
    """Zero-atomic exact step for Stage 1 ``t=0`` (``k>=9``) and ``t=1`` (``k<=8``)."""
    w0_h = _splat_u32(w_h2 & 0xFFFF, threads)
    w1_h = _splat_u32(w_h2 >> 16, threads)
    iters_j: gl.constexpr = (cap + threads - 1) // threads
    for ci in range(zero_dyn + iters_j):
        j_idx = ci * threads + tid
        j_safe = j_idx.to(gl.uint32) & (cap - 1)
        best_j = inf_v
        for sub in range(zero_dyn + n_sub):
            s = ((a_base | sub.to(gl.uint32)) << out_bits) | j_safe
            best_j = gl.minimum(
                best_j,
                _eval_edge_packed(
                    s, mb_x4_v, w0_h, w1_h, in_addr, zero_v, step_bits, out_bits, from_zero
                ),
            )
        if cap >= threads:
            _st_shared(out_addr + j_idx * 4, best_j)
        else:
            _st_shared(out_addr + j_idx * 4, best_j, (j_idx < cap).to(gl.int32), True)


@gluon.jit
def _exact_last_step(
    j0, w_h2, mb_x4_v, in_addr, out_addr, inf_v, zero_v, tid, zero_dyn,
    step_bits: gl.constexpr, out_bits: gl.constexpr, threads: gl.constexpr,
):  # fmt: skip
    """Register-reduced exact incoming edges into ``j0`` on the last step of Stage 1."""
    k_edges: gl.constexpr = 1 << step_bits
    w0_h = _splat_u32(w_h2 & 0xFFFF, threads)
    w1_h = _splat_u32(w_h2 >> 16, threads)
    j0_u = j0.to(gl.uint32)
    best_j0 = inf_v
    if k_edges >= threads:
        for ei in range(zero_dyn + (k_edges // threads)):
            s = ((ei * threads + tid).to(gl.uint32) << out_bits) | j0_u
            best_j0 = gl.minimum(
                best_j0,
                _eval_edge_packed(
                    s, mb_x4_v, w0_h, w1_h, in_addr, zero_v, step_bits, out_bits, False
                ),
            )
    else:
        m = tid < k_edges
        s = (gl.where(m, tid, 0).to(gl.uint32) << out_bits) | j0_u
        cand = _eval_edge_packed(
            s, mb_x4_v, w0_h, w1_h, in_addr, zero_v, step_bits, out_bits, False
        )
        best_j0 = gl.where(m, cand, inf_v)
    _atom_min_shared(_splat_u32(out_addr + j0 * 4, threads), best_j0)


@gluon.jit
def _dispatch_csr_step(
    is_main, t, length, j0, w_h2, inv_mb_scale, mb_x4_v, in_addr, out_addr,
    inf_v, zero_v, tid, zero_dyn, offsets_ptr, csr_states_ptr, integral_ptr,
    step_bits: gl.constexpr, out_bits: gl.constexpr, cap: gl.constexpr, threads: gl.constexpr,
    base_win: gl.constexpr, min_edges: gl.constexpr,
):  # fmt: skip
    """Run one Stage 0 or Stage 1 step (exact boundary on Stage 1 t=0/1/last, CSR otherwise)."""
    k_edges: gl.constexpr = 1 << step_bits
    if is_main and (t == 0):
        if step_bits >= out_bits:
            shift_t0: gl.constexpr = step_bits - out_bits
            _exact_dense_step(
                j0.to(gl.uint32) << shift_t0, w_h2, mb_x4_v, in_addr, out_addr, inf_v, zero_v,
                tid, zero_dyn, step_bits, out_bits, cap, threads, 1 << shift_t0, True,
            )  # fmt: skip
        else:
            gl.static_assert(k_edges <= threads)
            _fill_smem(out_addr, inf_v, tid, cap, threads)
            gl.barrier()
            w0_h = _splat_u32(w_h2 & 0xFFFF, threads)
            w1_h = _splat_u32(w_h2 >> 16, threads)
            m = tid < k_edges
            s = (j0.to(gl.uint32) << step_bits) | gl.where(m, tid, 0).to(gl.uint32)
            packed = _eval_edge_packed(
                s, mb_x4_v, w0_h, w1_h, in_addr, zero_v, step_bits, out_bits, True
            )
            _st_shared(out_addr + ((s & (cap - 1)).to(gl.int32) << 2), packed, m.to(gl.int32), True)
    elif (step_bits < out_bits) and is_main and (t == 1):
        d_bits: gl.constexpr = out_bits - step_bits
        shift_t1: gl.constexpr = step_bits - d_bits
        _exact_dense_step(
            (j0.to(gl.uint32) & ((1 << d_bits) - 1)) << shift_t1, w_h2, mb_x4_v, in_addr,
            out_addr, inf_v, zero_v, tid, zero_dyn, step_bits, out_bits, cap, threads,
            1 << shift_t1, False,
        )  # fmt: skip
    else:
        _fill_smem(out_addr, inf_v, tid, cap, threads)
        gl.barrier()
        if is_main and (t == length - 1):
            _exact_last_step(
                j0, w_h2, mb_x4_v, in_addr, out_addr, inf_v, zero_v, tid, zero_dyn,
                step_bits, out_bits, threads,
            )  # fmt: skip
        else:
            _csr_step_window(
                w_h2, inv_mb_scale, mb_x4_v, in_addr, out_addr, zero_v, tid, offsets_ptr,
                csr_states_ptr, integral_ptr, step_bits, out_bits, cap, threads,
                base_win, min_edges,
            )  # fmt: skip


@gluon.jit
def _reduce_min_state_smem(buf_addr, red_addr, tid, cap: gl.constexpr, threads: gl.constexpr):
    """Find best final state index (smallest-index tie-break) in SMEM ``buf_addr [cap]``."""
    best = gl.full([threads], 0xFFFFFFFF, gl.uint32, thread_layout(threads))
    for ci in gl.static_range((cap + threads - 1) // threads):
        idx = ci * threads + tid
        if ci * threads + threads <= cap:
            w = _ld_shared(buf_addr + idx * 4)
            best = gl.minimum(best, (w & 0xFFFF0000) | idx.to(gl.uint32))
        else:
            m = idx < cap
            w = _ld_shared(buf_addr + idx * 4, m.to(gl.int32), True, 0xFFFFFFFF)
            best = gl.minimum(best, gl.where(m, (w & 0xFFFF0000) | idx.to(gl.uint32), 0xFFFFFFFF))
    red_addr_v = _splat_u32(red_addr, threads)
    _st_shared(
        red_addr_v,
        gl.full([threads], 0xFFFFFFFF, gl.uint32, thread_layout(threads)),
        (tid == 0).to(gl.int32),
        True,
    )
    gl.barrier()
    _atom_min_shared(red_addr_v, best)
    gl.barrier()
    win_w = gl.inline_asm(
        "ld.shared.u32 $0, [$1];", ("=r", "r"), [red_addr], gl.uint32, is_pure=False
    )
    return (win_w & 0xFFFF).to(gl.int32)


@gluon.jit(do_not_specialize=["n_rows", "length", "overlap_span", "grid_size"])
def trellis_viterbi_tail_biting_csr_nvidia_kernel(
    w_u32_ptr,
    scale_codes_ptr,
    offsets_ptr,
    csr_states_ptr,
    integral_ptr,
    bp_ws_ptr,
    states_out_ptr,
    n_rows,
    length,
    overlap_span,
    grid_size,
    step_bits: gl.constexpr,
    threads: gl.constexpr,
    base_win: gl.constexpr,
    min_edges: gl.constexpr,
) -> None:
    """Single-launch persistent Stage 3a+3b Uniform-2D CSR tail-biting Viterbi (``k in 6..12``)."""
    out_bits: gl.constexpr = 18 - step_bits
    cap: gl.constexpr = 1 << out_bits
    bp_u8: gl.constexpr = step_bits <= 8
    layout: gl.constexpr = thread_layout(threads)
    tid = thread_index(threads)

    smem = gl.allocate_shared_memory(gl.uint32, [2 * cap], IDENTITY_SMEM_LAYOUT)
    buf0_addr = shared_address(smem)
    buf1_addr = buf0_addr + (cap * 4)
    inf_v = gl.full([threads], _INF_U32, gl.uint32, layout)
    zero_v = gl.full([threads], 0, gl.uint32, layout)
    zero_dyn = length & 0

    pid = gl.program_id(0)
    bp_cta_base = pid.to(gl.int64) * length.to(gl.int64) * cap
    bid = pid
    while bid < n_rows:
        mb = (gl.load(scale_codes_ptr + bid).to(gl.uint32)) & 63
        mb_x4_v = _splat_u32(mb * 0x01010101, threads)
        inv_mb_scale = 8192.0 / gl.maximum(mb.to(gl.float32), 1.0)
        w_row_base = bid.to(gl.int64) * length.to(gl.int64)

        j0 = zero_dyn
        for stage in range(2):
            is_main = stage == 1
            steps = gl.where(is_main, length, 2 * overlap_span)
            write_from = gl.where(is_main, 0, overlap_span)
            if not is_main:
                _fill_smem(buf0_addr, zero_v, tid, cap, threads)
            gl.barrier()

            for t in range(steps):
                src_t = gl.where(
                    is_main,
                    t,
                    gl.where(t < overlap_span, length - overlap_span + t, t - overlap_span),
                )
                w_h2 = gl.load(w_u32_ptr + w_row_base + src_t)
                in_addr = gl.where((t & 1) == 0, buf0_addr, buf1_addr)
                out_addr = gl.where((t & 1) == 0, buf1_addr, buf0_addr)
                _dispatch_csr_step(
                    is_main, t, length, j0, w_h2, inv_mb_scale, mb_x4_v, in_addr, out_addr,
                    inf_v, zero_v, tid, zero_dyn, offsets_ptr, csr_states_ptr, integral_ptr,
                    step_bits, out_bits, cap, threads, base_win, min_edges,
                )  # fmt: skip
                gl.barrier()
                if t >= write_from:
                    _store_bp_from_smem(
                        out_addr,
                        bp_ws_ptr + bp_cta_base + (t - write_from).to(gl.int64) * cap,
                        tid,
                        cap,
                        threads,
                        bp_u8,
                    )

            gl.barrier()
            tb_steps = gl.where(is_main, length, overlap_span)
            # Stage 0 has even length 2*overlap_span, so final costs always live in buf0_addr.
            j_tb = (
                j0 if is_main else _reduce_min_state_smem(buf0_addr, buf1_addr, tid, cap, threads)
            )
            z_v = gl.zeros_like(tid)
            for i in range(tb_steps):
                bp_t = tb_steps - 1 - i
                a = gl.load(bp_ws_ptr + bp_cta_base + bp_t.to(gl.int64) * cap + j_tb).to(gl.int32)
                st = (a << out_bits) | j_tb
                if is_main:
                    gl.store(states_out_ptr + w_row_base + bp_t + z_v, st + z_v, mask=tid == 0)
                j_tb = st >> step_bits
            j0 = j_tb
        gl.barrier()
        bid = bid + grid_size


__all__ = ["trellis_viterbi_tail_biting_csr_nvidia_kernel"]
