"""Gluon persistent Uniform-2D CSR tail-biting Viterbi kernel for high-rate Trellis v4.

For ``L = 18`` and ``step_bits in [6..12]`` (3.0-6.0 bpw), all ``2^18`` Trellis v4 codewords
are pre-binned once per GPU into a 1.02 MiB 64x64 uniform spatial CSR over the integer
numerator plane ``(N0, N1) in [-512, 512)^2`` (bin width 16). Each persistent CTA processes
whole rows independently in <= 32 KiB SMEM without ``m_b``-bucket packing:

- **Stage 3a (overlap):** runs ``2 * overlap_span`` unconstrained CSR steps, reduces the best
  final state in SMEM, and traces back ``overlap_span`` steps to obtain the boundary state
  ``j0``.
- **Stage 3b (constrained main):** runs ``length`` steps starting and ending at ``j0`` using
  exact zero-atomic transitions at ``t = 0`` (plus ``t = 1`` when ``step_bits < out_bits``)
  and exact register-reduced incoming edges to ``j0`` at ``t = length - 1``, then traces back
  ``j0`` in-CTA directly into ``states_out``.

Every candidate edge is packed as ``(fp16_cost_u16 << 16) | arg`` and merged via
``atom.shared.min.u32``. Because non-negative FP16 bit patterns preserve numeric order,
every incoming edge to a given state has a unique ``arg <= 4095 < 0xFFFF``, and unhit SMEM
slots use sentinel ``0x7C00FFFF`` (sanitized to ``0`` on backpointer write), the result is
deterministic and preserves valid tail-biting paths even under FP16 cost overflow.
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
    shared_address,
    thread_index,
    thread_layout,
)

# Radial thresholds squared in numerator space (std(N) ~ 148, support [-512, 508]):
# project extreme outliers radially onto r <= 400 so axes still cover up to N ~ 496-512
# while worst-case diagonal windows stay strictly supercritical (> 1.5x cap states).
_R1_SQ = gl.constexpr(44100.0)  # 210^2
_R2_SQ = gl.constexpr(102400.0)  # 320^2
_R_MAX_SQ = gl.constexpr(160000.0)  # 400^2
_R_MAX = gl.constexpr(400.0)
_CSR_GRID = gl.constexpr(CSR_GRID)
_INF_U32 = gl.constexpr(0x7C00FFFF)  # FP16 +inf cost in hi 16 bits, sentinel 0xFFFF > max arg


@gluon.constexpr_function
def _csr_edge_ptx(mode: str, step_bits: int, out_bits: int) -> str:
    """Build PTX for CSR Fix8+Rnd decode + FP16 V=2 edge cost + optional SMEM atomic min."""
    pred = mode == "scatter_pred"
    o = 1 if pred else 0
    mb_r, w0_r, w1_r = f"${2 + o}", f"${3 + o}", f"${4 + o}"
    decode = (
        "mov.b32 neg36, 0xD080D080; "
        "mul.lo.u32 h0, $1, 0x009e3779; "
        "mul.lo.u32 h1, $1, 0x00da9423; "
        f"dp4a.s32.s32 u0, {mb_r}, h0, 32896; "
        f"dp4a.s32.s32 u1, {mb_r}, h1, 32896; "
        "prmt.b32 r0, u0, 0x00005000, 0x5151; "
        "prmt.b32 r1, u1, 0x00005000, 0x5151; "
        "add.rn.f16x2 q0, r0, neg36; "
        "add.rn.f16x2 q1, r1, neg36; "
        f"sub.f16x2 d0, {w0_r}, q0; "
        f"sub.f16x2 d1, {w1_r}, q1; "
    )
    if mode == "eval_t0":
        return (
            "{ .reg .u32 h0, h1, u0, u1, arg, packed; "
            ".reg .b32 r0, r1, neg36, q0, q1, d0, d1, tot_h; "
            + decode
            + "mul.rn.f16x2 tot_h, d0, d0; "
            "fma.rn.f16x2 tot_h, d1, d1, tot_h; "
            "shl.b32 packed, tot_h, 16; "
            f"shr.u32 arg, $1, {out_bits}; "
            "or.b32 $0, packed, arg; }"
        )
    in_r = f"${5 + o}"
    ld_prev = (
        "setp.ne.b32 p, $2, 0; mov.u32 tmp, 0; mov.u32 prev_w, 0; "
        f"shr.u32 prev_st, $1, {step_bits}; shl.b32 p_addr, prev_st, 2; "
        f"add.u32 p_addr, p_addr, {in_r}; @p ld.shared.u32 prev_w, [p_addr]; "
        if pred
        else (
            f"shr.u32 prev_st, $1, {step_bits}; shl.b32 p_addr, prev_st, 2; "
            f"add.u32 p_addr, p_addr, {in_r}; ld.shared.u32 prev_w, [p_addr]; "
        )
    )
    cost_pack = (
        "shr.u32 prev_h, prev_w, 16; "
        "fma.rn.f16x2 tot_h, d0, d0, prev_h; "
        "fma.rn.f16x2 tot_h, d1, d1, tot_h; "
        "shl.b32 packed, tot_h, 16; "
        f"shr.u32 arg, $1, {out_bits}; "
        "or.b32 packed, packed, arg; "
    )
    if mode == "eval":
        return (
            "{ .reg .u32 h0, h1, u0, u1, prev_st, p_addr, prev_w, arg, packed; "
            ".reg .b32 r0, r1, neg36, q0, q1, d0, d1, prev_h, tot_h; "
            + ld_prev
            + decode
            + cost_pack
            + "mov.u32 $0, packed; }"
        )
    out_r, mask_r = f"${6 + o}", f"${7 + o}"
    decl = ".reg .pred p; " if pred else ""
    atom_op = "@p atom.shared.min.u32" if pred else "atom.shared.min.u32"
    return (
        f"{{ {decl}"
        ".reg .u32 h0, h1, u0, u1, prev_st, next_st, p_addr, o_addr, prev_w, arg, packed, tmp; "
        ".reg .b32 r0, r1, neg36, q0, q1, d0, d1, prev_h, tot_h; "
        + ld_prev
        + decode
        + cost_pack
        + f"and.b32 next_st, $1, {mask_r}; "
        "shl.b32 o_addr, next_st, 2; "
        f"add.u32 o_addr, o_addr, {out_r}; "
        f"{atom_op} tmp, [o_addr], packed; "
        "mov.u32 $0, tmp; }"
    )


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
def _csr_edge_scatter(
    s, mb_x4, w0_h, w1_h, in_addr, out_addr, mask_cap,
    step_bits: gl.constexpr, out_bits: gl.constexpr,
):  # fmt: skip
    return gl.inline_asm_elementwise(
        _csr_edge_ptx("scatter", step_bits, out_bits),
        "=r,r,r,r,r,r,r,r",
        [s, mb_x4, w0_h, w1_h, in_addr, out_addr, mask_cap],
        dtype=gl.uint32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _csr_edge_scatter_pred(
    s, pred, mb_x4, w0_h, w1_h, in_addr, out_addr, mask_cap,
    step_bits: gl.constexpr, out_bits: gl.constexpr,
):  # fmt: skip
    return gl.inline_asm_elementwise(
        _csr_edge_ptx("scatter_pred", step_bits, out_bits),
        "=r,r,r,r,r,r,r,r,r",
        [s, pred, mb_x4, w0_h, w1_h, in_addr, out_addr, mask_cap],
        dtype=gl.uint32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _csr_edge_eval(s, mb_x4, w0_h, w1_h, in_addr, step_bits: gl.constexpr, out_bits: gl.constexpr):
    return gl.inline_asm_elementwise(
        _csr_edge_ptx("eval", step_bits, out_bits),
        "=r,r,r,r,r,r",
        [s, mb_x4, w0_h, w1_h, in_addr],
        dtype=gl.uint32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _csr_edge_eval_t0(s, mb_x4, w0_h, w1_h, out_bits: gl.constexpr):
    return gl.inline_asm_elementwise(
        _csr_edge_ptx("eval_t0", 0, out_bits),
        "=r,r,r,r,r",
        [s, mb_x4, w0_h, w1_h],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _fill_smem(base_addr, val_v, tid, cap: gl.constexpr, threads: gl.constexpr):
    iters: gl.constexpr = (cap + threads - 1) // threads
    for ci in gl.static_range(iters):
        idx = ci * threads + tid
        addr = base_addr + idx * 4
        if ci * threads + threads <= cap:
            _st_shared(addr, val_v)
        else:
            _st_shared(addr, val_v, (idx < cap).to(gl.int32), True)


@gluon.jit
def _store_bp_from_smem(
    out_addr, bp_row_ptr, tid, cap: gl.constexpr, threads: gl.constexpr, bp_u8: gl.constexpr
):
    iters: gl.constexpr = (cap + threads - 1) // threads
    for ci in gl.static_range(iters):
        idx = ci * threads + tid
        addr = out_addr + idx * 4
        if ci * threads + threads <= cap:
            word = _ld_shared(addr)
            safe = gl.where(word == _INF_U32, 0, word)
            bp_val = (safe & 0xFF).to(gl.uint8) if bp_u8 else (safe & 0xFFFF).to(gl.uint16)
            gl.store(bp_row_ptr + idx, bp_val)
        else:
            m = idx < cap
            word = _ld_shared(addr, m.to(gl.int32), True, 0)
            safe = gl.where(word == _INF_U32, 0, word)
            bp_val = (safe & 0xFF).to(gl.uint8) if bp_u8 else (safe & 0xFFFF).to(gl.uint16)
            gl.store(bp_row_ptr + idx, bp_val, mask=m)


@gluon.jit
def _csr_step_window(
    w_h2, inv_mb_scale, mb_x4_v, in_addr_v, out_addr_v, mask_cap_v, tid,
    offsets_ptr, states_ptr,
    step_bits: gl.constexpr, out_bits: gl.constexpr, threads: gl.constexpr,
    w0_tier: gl.constexpr, w1_tier: gl.constexpr, w2_tier: gl.constexpr,
):  # fmt: skip
    w0_u16 = (w_h2 & 0xFFFF).to(gl.uint16)
    w1_u16 = (w_h2 >> 16).to(gl.uint16)
    n0 = w0_u16.to(gl.float16, bitcast=True).to(gl.float32) * inv_mb_scale
    n1 = w1_u16.to(gl.float16, bitcast=True).to(gl.float32) * inv_mb_scale
    r2 = n0 * n0 + n1 * n1
    if r2 > _R_MAX_SQ:
        scale = _R_MAX * gl.rsqrt(r2)
        n0 = n0 * scale
        n1 = n1 * scale
    win = gl.where(r2 > _R2_SQ, w2_tier, gl.where(r2 > _R1_SQ, w1_tier, w0_tier))
    hb0 = gl.minimum(gl.maximum(((n0 + 512.0) * 0.125).to(gl.int32), 0), 2 * _CSR_GRID - 1)
    hb1 = gl.minimum(gl.maximum(((n1 + 512.0) * 0.125).to(gl.int32), 0), 2 * _CSR_GRID - 1)
    x0 = gl.minimum(gl.maximum((hb0 + 1 - win) >> 1, 0), _CSR_GRID - win)
    y0 = gl.minimum(gl.maximum((hb1 + 1 - win) >> 1, 0), _CSR_GRID - win)

    w0_h = _splat_u32(w_h2 & 0xFFFF, threads)
    w1_h = _splat_u32(w_h2 >> 16, threads)

    for dy in range(win):
        c_start = (y0 + dy) * _CSR_GRID + x0
        p0 = gl.load(offsets_ptr + c_start)
        p1 = gl.load(offsets_ptr + c_start + win)
        cur = p0
        while cur + threads <= p1:
            s = gl.load(states_ptr + cur + tid)
            _csr_edge_scatter(
                s, mb_x4_v, w0_h, w1_h, in_addr_v, out_addr_v, mask_cap_v, step_bits, out_bits
            )
            cur = cur + threads
        if cur < p1:
            pos = cur + tid
            m = pos < p1
            s = gl.load(states_ptr + pos, mask=m, other=0)
            _csr_edge_scatter_pred(
                s,
                m.to(gl.int32),
                mb_x4_v,
                w0_h,
                w1_h,
                in_addr_v,
                out_addr_v,
                mask_cap_v,
                step_bits,
                out_bits,
            )


@gluon.jit
def _reduce_min_state_smem(buf_addr, red_addr, tid, cap: gl.constexpr, threads: gl.constexpr):
    """Find best final state index (smallest-index tie-break) in SMEM ``buf_addr [cap]``."""
    best = gl.full([threads], 0xFFFFFFFF, gl.uint32, thread_layout(threads))
    iters: gl.constexpr = (cap + threads - 1) // threads
    for ci in gl.static_range(iters):
        idx = ci * threads + tid
        if ci * threads + threads <= cap:
            w = _ld_shared(buf_addr + idx * 4)
            best = gl.minimum(best, (w & 0xFFFF0000) | idx.to(gl.uint32))
        else:
            m = idx < cap
            w = _ld_shared(buf_addr + idx * 4, m.to(gl.int32), True, 0xFFFFFFFF)
            cand = gl.where(m, (w & 0xFFFF0000) | idx.to(gl.uint32), 0xFFFFFFFF)
            best = gl.minimum(best, cand)

    red_addr_v = _splat_u32(red_addr, threads)
    _st_shared(
        red_addr_v, gl.full([threads], 0xFFFFFFFF, gl.uint32, thread_layout(threads)),
        (tid == 0).to(gl.int32), True,
    )  # fmt: skip
    gl.barrier()
    gl.inline_asm_elementwise(
        "atom.shared.min.u32 $0, [$1], $2;",
        "=r,r,r",
        [red_addr_v, best],
        dtype=gl.uint32,
        is_pure=False,
        pack=1,
    )
    gl.barrier()
    win_w = gl.inline_asm(
        "ld.shared.u32 $0, [$1];", ("=r", "r"), [red_addr], gl.uint32, is_pure=False
    )
    return (win_w & 0xFFFF).to(gl.int32)


@gluon.jit
def _stage3b_exact_t0_dense(
    j0, w_h2, mb_x4_v, out_addr, inf_v, tid,
    step_bits: gl.constexpr, out_bits: gl.constexpr, cap: gl.constexpr, threads: gl.constexpr,
):  # fmt: skip
    """Zero-atomic exact constrained ``t=0`` when ``step_bits >= out_bits`` (all states hit)."""
    w0_h = _splat_u32(w_h2 & 0xFFFF, threads)
    w1_h = _splat_u32(w_h2 >> 16, threads)
    shift_t0: gl.constexpr = step_bits - out_bits
    n_sub: gl.constexpr = 1 << shift_t0
    a_base = j0.to(gl.uint32) << shift_t0
    iters_j: gl.constexpr = (cap + threads - 1) // threads
    for ci in gl.static_range(iters_j):
        j_idx = ci * threads + tid
        best_j = inf_v
        for sub in range(n_sub):
            s = ((a_base | sub.to(gl.uint32)) << out_bits) | (j_idx.to(gl.uint32) & (cap - 1))
            best_j = gl.minimum(best_j, _csr_edge_eval_t0(s, mb_x4_v, w0_h, w1_h, out_bits))
        addr = out_addr + j_idx * 4
        if ci * threads + threads <= cap:
            _st_shared(addr, best_j)
        else:
            _st_shared(addr, best_j, (j_idx < cap).to(gl.int32), True)


@gluon.jit
def _stage3b_exact_t0_sparse(
    j0, w_h2, mb_x4_v, out_addr, inf_v, tid,
    step_bits: gl.constexpr, out_bits: gl.constexpr, cap: gl.constexpr, threads: gl.constexpr,
):  # fmt: skip
    """Zero-atomic exact constrained ``t=0`` when ``step_bits < out_bits`` (2^k distinct states)."""
    k_edges: gl.constexpr = 1 << step_bits
    gl.static_assert(k_edges <= threads)
    _fill_smem(out_addr, inf_v, tid, cap, threads)
    gl.barrier()
    w0_h = _splat_u32(w_h2 & 0xFFFF, threads)
    w1_h = _splat_u32(w_h2 >> 16, threads)
    m = tid < k_edges
    s = (j0.to(gl.uint32) << step_bits) | gl.where(m, tid, 0).to(gl.uint32)
    packed = _csr_edge_eval_t0(s, mb_x4_v, w0_h, w1_h, out_bits)
    next_st = (s & (cap - 1)).to(gl.int32)
    _st_shared(out_addr + next_st * 4, packed, m.to(gl.int32), True)


@gluon.jit
def _stage3b_exact_t1_dense(
    j0, w_h2, mb_x4_v, in_addr_v, out_addr, inf_v, tid,
    step_bits: gl.constexpr, out_bits: gl.constexpr, cap: gl.constexpr, threads: gl.constexpr,
):  # fmt: skip
    """Zero-atomic exact constrained ``t=1`` when ``step_bits < out_bits`` (all states hit)."""
    d_bits: gl.constexpr = out_bits - step_bits
    shift_t1: gl.constexpr = step_bits - d_bits
    n_sub: gl.constexpr = 1 << shift_t1
    gl.static_assert(shift_t1 >= 0)
    gl.static_assert((cap % threads) == 0)
    w0_h = _splat_u32(w_h2 & 0xFFFF, threads)
    w1_h = _splat_u32(w_h2 >> 16, threads)
    a_base = (j0.to(gl.uint32) & ((1 << d_bits) - 1)) << shift_t1
    for ci in gl.static_range(cap // threads):
        j_idx = ci * threads + tid
        j_u = j_idx.to(gl.uint32)
        best_j = inf_v
        for sub in range(n_sub):
            s = ((a_base | sub.to(gl.uint32)) << out_bits) | j_u
            best_j = gl.minimum(
                best_j, _csr_edge_eval(s, mb_x4_v, w0_h, w1_h, in_addr_v, step_bits, out_bits)
            )
        _st_shared(out_addr + j_idx * 4, best_j)


@gluon.jit
def _stage3b_exact_last(
    j0, w_h2, mb_x4_v, in_addr_v, out_addr, inf_v, tid,
    step_bits: gl.constexpr, out_bits: gl.constexpr, threads: gl.constexpr,
):  # fmt: skip
    """Register-reduced exact incoming edges into ``j0`` on the last step of Stage 3b."""
    k_edges: gl.constexpr = 1 << step_bits
    w0_h = _splat_u32(w_h2 & 0xFFFF, threads)
    w1_h = _splat_u32(w_h2 >> 16, threads)
    j0_u = j0.to(gl.uint32)
    best_j0 = inf_v
    if k_edges >= threads:
        for ei in gl.static_range(k_edges // threads):
            s = ((ei * threads + tid).to(gl.uint32) << out_bits) | j0_u
            cand = _csr_edge_eval(s, mb_x4_v, w0_h, w1_h, in_addr_v, step_bits, out_bits)
            best_j0 = gl.minimum(best_j0, cand)
    else:
        m = tid < k_edges
        s = (gl.where(m, tid, 0).to(gl.uint32) << out_bits) | j0_u
        cand = _csr_edge_eval(s, mb_x4_v, w0_h, w1_h, in_addr_v, step_bits, out_bits)
        best_j0 = gl.where(m, cand, inf_v)
    gl.inline_asm_elementwise(
        "atom.shared.min.u32 $0, [$1], $2;",
        "=r,r,r",
        [_splat_u32(out_addr + j0 * 4, threads), best_j0],
        dtype=gl.uint32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _stage3b_step_or_last(
    t, length, j0, w_h2, inv_mb_scale, mb_x4_v, in_addr_v, out_addr, out_addr_v,
    mask_cap_v, inf_v, tid, offsets_ptr, csr_states_ptr,
    step_bits: gl.constexpr, out_bits: gl.constexpr, cap: gl.constexpr, threads: gl.constexpr,
    w0_tier: gl.constexpr, w1_tier: gl.constexpr, w2_tier: gl.constexpr,
):  # fmt: skip
    _fill_smem(out_addr, inf_v, tid, cap, threads)
    gl.barrier()
    if t == length - 1:
        _stage3b_exact_last(
            j0, w_h2, mb_x4_v, in_addr_v, out_addr, inf_v, tid, step_bits, out_bits, threads
        )
    else:
        _csr_step_window(
            w_h2, inv_mb_scale, mb_x4_v, in_addr_v, out_addr_v, mask_cap_v, tid,
            offsets_ptr, csr_states_ptr, step_bits, out_bits, threads, w0_tier, w1_tier, w2_tier,
        )  # fmt: skip


@gluon.jit
def _run_stage3a_overlap(
    w_u32_ptr, w_row_base, length, overlap_span, inv_mb_scale, mb_x4_v,
    buf0_addr, buf1_addr, mask_cap_v, inf_v, zero_v, tid,
    offsets_ptr, csr_states_ptr, bp_ws_ptr, bp_cta_base,
    step_bits: gl.constexpr, out_bits: gl.constexpr, cap: gl.constexpr,
    threads: gl.constexpr, bp_u8: gl.constexpr,
    w0_tier: gl.constexpr, w1_tier: gl.constexpr, w2_tier: gl.constexpr,
):  # fmt: skip
    """Run unconstrained overlap walk of length ``2 * overlap_span`` and return ``j0``."""
    _fill_smem(buf0_addr, zero_v, tid, cap, threads)
    gl.barrier()

    ov_len = 2 * overlap_span
    for t in range(ov_len):
        src_t = gl.where(t < overlap_span, length - overlap_span + t, t - overlap_span)
        w_h2 = gl.load(w_u32_ptr + w_row_base + src_t)
        phase = t & 1
        in_addr = gl.where(phase == 0, buf0_addr, buf1_addr)
        out_addr = gl.where(phase == 0, buf1_addr, buf0_addr)
        in_addr_v = _splat_u32(in_addr, threads)
        out_addr_v = _splat_u32(out_addr, threads)

        _fill_smem(out_addr, inf_v, tid, cap, threads)
        gl.barrier()
        _csr_step_window(
            w_h2, inv_mb_scale, mb_x4_v, in_addr_v, out_addr_v, mask_cap_v, tid,
            offsets_ptr, csr_states_ptr, step_bits, out_bits, threads,
            w0_tier, w1_tier, w2_tier,
        )  # fmt: skip
        gl.barrier()
        if t >= overlap_span:
            _store_bp_from_smem(
                out_addr,
                bp_ws_ptr + bp_cta_base + (t - overlap_span).to(gl.int64) * cap,
                tid,
                cap,
                threads,
                bp_u8,
            )

    # ov_len = 2 * overlap_span is always even, so final costs live in buf0_addr.
    j = _reduce_min_state_smem(buf0_addr, buf1_addr, tid, cap, threads)
    for i in range(overlap_span):
        bp_t = overlap_span - 1 - i
        a = gl.load(bp_ws_ptr + bp_cta_base + bp_t.to(gl.int64) * cap + j).to(gl.int32)
        j = ((a << out_bits) | j) >> step_bits
    return j


@gluon.jit
def _run_stage3b_constrained(
    j0, w_u32_ptr, w_row_base, length, inv_mb_scale, mb_x4_v,
    buf0_addr, buf1_addr, mask_cap_v, inf_v, tid,
    offsets_ptr, csr_states_ptr, bp_ws_ptr, bp_cta_base, states_out_ptr,
    step_bits: gl.constexpr, out_bits: gl.constexpr, cap: gl.constexpr,
    threads: gl.constexpr, bp_u8: gl.constexpr,
    w0_tier: gl.constexpr, w1_tier: gl.constexpr, w2_tier: gl.constexpr,
):  # fmt: skip
    """Run constrained tail-biting walk ``j0 -> j0`` and trace back directly to ``states_out``."""
    # Sync Stage 3a traceback/reduction reads before Stage 3b overwrites buf1_addr and bp_ws.
    gl.barrier()

    for t in range(length):
        w_h2 = gl.load(w_u32_ptr + w_row_base + t)
        phase = t & 1
        in_addr = gl.where(phase == 0, buf0_addr, buf1_addr)
        out_addr = gl.where(phase == 0, buf1_addr, buf0_addr)
        in_addr_v = _splat_u32(in_addr, threads)
        out_addr_v = _splat_u32(out_addr, threads)

        if t == 0:
            if step_bits >= out_bits:
                _stage3b_exact_t0_dense(
                    j0, w_h2, mb_x4_v, out_addr, inf_v, tid, step_bits, out_bits, cap, threads
                )
            else:
                _stage3b_exact_t0_sparse(
                    j0, w_h2, mb_x4_v, out_addr, inf_v, tid, step_bits, out_bits, cap, threads
                )
        elif step_bits < out_bits:
            if t == 1:
                _stage3b_exact_t1_dense(
                    j0, w_h2, mb_x4_v, in_addr_v, out_addr, inf_v, tid,
                    step_bits, out_bits, cap, threads,
                )  # fmt: skip
            else:
                _stage3b_step_or_last(
                    t, length, j0, w_h2, inv_mb_scale, mb_x4_v, in_addr_v, out_addr, out_addr_v,
                    mask_cap_v, inf_v, tid, offsets_ptr, csr_states_ptr,
                    step_bits, out_bits, cap, threads, w0_tier, w1_tier, w2_tier,
                )  # fmt: skip
        else:
            _stage3b_step_or_last(
                t, length, j0, w_h2, inv_mb_scale, mb_x4_v, in_addr_v, out_addr, out_addr_v,
                mask_cap_v, inf_v, tid, offsets_ptr, csr_states_ptr,
                step_bits, out_bits, cap, threads, w0_tier, w1_tier, w2_tier,
            )  # fmt: skip

        gl.barrier()
        _store_bp_from_smem(
            out_addr, bp_ws_ptr + bp_cta_base + t.to(gl.int64) * cap, tid, cap, threads, bp_u8
        )

    gl.barrier()
    j_tb = j0
    z_v = gl.zeros_like(tid)
    for i in range(length):
        bp_t = length - 1 - i
        a = gl.load(bp_ws_ptr + bp_cta_base + bp_t.to(gl.int64) * cap + j_tb).to(gl.int32)
        st = (a << out_bits) | j_tb
        gl.store(states_out_ptr + w_row_base + bp_t + z_v, st + z_v, mask=tid == 0)
        j_tb = st >> step_bits


@gluon.jit(do_not_specialize=["n_rows", "length", "overlap_span", "grid_size"])
def trellis_viterbi_tail_biting_csr_nvidia_kernel(
    w_u32_ptr,
    scale_codes_ptr,
    offsets_ptr,
    csr_states_ptr,
    bp_ws_ptr,
    states_out_ptr,
    n_rows,
    length,
    overlap_span,
    grid_size,
    step_bits: gl.constexpr,
    threads: gl.constexpr,
    w0_tier: gl.constexpr,
    w1_tier: gl.constexpr,
    w2_tier: gl.constexpr,
) -> None:
    """Single-launch persistent Stage 3a+3b Uniform-2D CSR tail-biting Viterbi (``k in 6..12``)."""
    out_bits: gl.constexpr = 18 - step_bits
    cap: gl.constexpr = 1 << out_bits
    bp_u8: gl.constexpr = step_bits <= 8
    layout: gl.constexpr = thread_layout(threads)
    tid = thread_index(threads)

    smem = gl.allocate_shared_memory(gl.uint32, [2 * cap], IDENTITY_SMEM_LAYOUT)
    base_addr = shared_address(smem)
    buf0_addr = base_addr
    buf1_addr = base_addr + (cap * 4)

    mask_cap_v = gl.full([threads], cap - 1, gl.uint32, layout)
    inf_v = gl.full([threads], _INF_U32, gl.uint32, layout)
    zero_v = gl.full([threads], 0, gl.uint32, layout)

    pid = gl.program_id(0)
    bp_cta_base = pid.to(gl.int64) * length.to(gl.int64) * cap
    bid = pid
    while bid < n_rows:
        mb = (gl.load(scale_codes_ptr + bid).to(gl.uint32)) & 63
        mb_x4_v = _splat_u32(mb * 0x01010101, threads)
        inv_mb_scale = 8192.0 / gl.maximum(mb.to(gl.float32), 1.0)
        w_row_base = bid.to(gl.int64) * length.to(gl.int64)

        j0 = _run_stage3a_overlap(
            w_u32_ptr, w_row_base, length, overlap_span, inv_mb_scale, mb_x4_v,
            buf0_addr, buf1_addr, mask_cap_v, inf_v, zero_v, tid,
            offsets_ptr, csr_states_ptr, bp_ws_ptr, bp_cta_base,
            step_bits, out_bits, cap, threads, bp_u8, w0_tier, w1_tier, w2_tier,
        )  # fmt: skip
        _run_stage3b_constrained(
            j0, w_u32_ptr, w_row_base, length, inv_mb_scale, mb_x4_v,
            buf0_addr, buf1_addr, mask_cap_v, inf_v, tid,
            offsets_ptr, csr_states_ptr, bp_ws_ptr, bp_cta_base, states_out_ptr,
            step_bits, out_bits, cap, threads, bp_u8, w0_tier, w1_tier, w2_tier,
        )  # fmt: skip
        gl.barrier()
        bid = bid + grid_size


__all__ = ["trellis_viterbi_tail_biting_csr_nvidia_kernel"]
