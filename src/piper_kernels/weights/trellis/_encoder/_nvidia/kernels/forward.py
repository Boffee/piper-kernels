"""Gluon SMEM and butterfly forward kernels for NVIDIA Trellis v4 persistent Viterbi."""

# Gluon's frontend has no starred unpacking, so per-pair tuples grow by concatenation.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportAttributeAccessIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ._primitives import (
    IDENTITY_SMEM_LAYOUT,
    bit_length_minus_1,
    bp_bytes,
    bp_pack2,
    butterfly_groups,
    decode_v2_h2,
    load_pairs,
    load_u32_vec,
    merge_chunk_min,
    merge_h2_candidates,
    pack_bp,
    pack_bp_2states,
    pingpong_parts,
    prev_reload_period,
    reduce_parts_bfly,
    refine_smem_chunk,
    shared_address,
    smem_2level_chunk,
    smem_prev_idx,
    store_pairs,
    store_u32_vec,
    thread_index,
    thread_layout,
    update_v2_pairs,
    warp_sync,
)


@gluon.jit
def _step_smem_tile(
    t, in_addr, out_addr, out_g_ptr, j_hi, c_bits, cta, mb_x4,
    w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
    state_bits: gl.constexpr, tile_bits: gl.constexpr, outer_bits: gl.constexpr,
    threads: gl.constexpr, groups: gl.constexpr, pairs: gl.constexpr, step_bits: gl.constexpr,
    min_only: gl.constexpr, bp_bytes_val: gl.constexpr, bp_pack2_val: gl.constexpr,
    write_global: gl.constexpr, streaming: gl.constexpr,
):  # fmt: skip
    """Unified SMEM step for both pure SMEM (``GROUPS == 1``) and group-parallel butterfly tiles."""
    gl.static_assert((state_bits & 1) == 0)
    out_bits: gl.constexpr = state_bits - step_bits
    cap: gl.constexpr = 1 << out_bits
    bp_width: gl.constexpr = (cap >> 1) if bp_pack2_val else cap
    grp_threads: gl.constexpr = threads // groups
    parts: gl.constexpr = pingpong_parts(grp_threads, tile_bits)
    gl.static_assert(parts <= 32)
    part_bits: gl.constexpr = bit_length_minus_1(parts)
    num_lanes: gl.constexpr = grp_threads // parts
    outputs: gl.constexpr = (1 << tile_bits) // num_lanes
    two_level: gl.constexpr = smem_2level_chunk(state_bits, step_bits, pairs, min_only)
    max_a_per_part: gl.constexpr = (1 << step_bits) // parts
    chunk: gl.constexpr = (
        two_level if two_level > 0 else (8 if max_a_per_part >= 8 else max_a_per_part)
    )
    a_stride: gl.constexpr = parts * chunk
    gl.static_assert((1 << step_bits) >= a_stride)
    a_iters: gl.constexpr = (1 << step_bits) // a_stride
    shift: gl.constexpr = step_bits - tile_bits
    reload_p: gl.constexpr = prev_reload_period(shift, chunk)
    tile_layout: gl.constexpr = thread_layout(threads)

    tid = thread_index(threads)
    ltid = tid if groups == 1 else (tid & (grp_threads - 1))
    part = ltid & (parts - 1)
    idx = ltid >> part_bits
    is_owner = (part == 0).to(gl.int32)
    is_even_lane = (tid & 1) == 0

    w0p = ()
    w1p = ()
    cta_pair0 = cta * pairs
    bp_t_base = ((t - write_bp_from) * num_pairs + cta_pair0).to(gl.int64)
    for p in gl.static_range(pairs):
        w_off = t * num_pairs + cta_pair0 + p
        w0p = w0p + (gl.load(w0_pair_ptr + w_off),)  # noqa: RUF005
        w1p = w1p + (gl.load(w1_pair_ptr + w_off),)  # noqa: RUF005

    inf_h2 = gl.full([threads], 0x7C007C00, gl.uint32, tile_layout)
    zero_u32 = gl.full([threads], 0, gl.uint32, tile_layout)
    if outer_bits > 0:
        j_hi_u32 = j_hi.to(gl.uint32)
        c_bits_u32 = c_bits.to(gl.uint32)
        low_mask = (gl.full((), 1, gl.uint32) << c_bits_u32) - 1
        hi_shift = (outer_bits + c_bits).to(gl.uint32)
        bp_group_base = j_hi.to(gl.int32) << tile_bits
    else:
        j_hi_u32 = 0
        c_bits_u32 = 0
        low_mask = 0
        hi_shift = 0
        bp_group_base = 0

    for e in range(outputs):
        j = e * num_lanes + idx
        j_u32 = j.to(gl.uint32)
        if outer_bits > 0:
            low_c = j_u32 & low_mask
            high_a = j_u32 >> c_bits_u32
            j_actual = (high_a << hi_shift) | (j_hi_u32 << c_bits_u32) | low_c
            bp_idx = bp_group_base + j
        else:
            j_actual = j_u32
            bp_idx = j

        bests = ()
        args = ()
        for _ in gl.static_range(pairs):
            bests = bests + (inf_h2,)  # noqa: RUF005
            args = args + (zero_u32,)  # noqa: RUF005
        for a_it in range(a_iters):
            a_base = (a_it * a_stride + part * chunk).to(gl.uint32)
            s_base = (a_base << out_bits) | j_actual
            cb = bests
            ca = args
            for grp in gl.static_range(chunk // reload_p):
                p_idx = smem_prev_idx(a_base + (grp * reload_p), j, shift, tile_bits, step_bits)
                prevs = load_pairs(in_addr, p_idx, pairs, True)
                for sub in gl.static_range(reload_p):
                    q0, q1 = decode_v2_h2(s_base + ((grp * reload_p + sub) << out_bits), mb_x4)
                    cand_a = a_base + (grp * reload_p + sub)
                    cb, ca = update_v2_pairs(
                        w0p, w1p, q0, q1, prevs, cb, ca, cand_a | (cand_a << 16), zero_u32,
                        pairs, True if two_level > 0 else min_only,
                        0 if (two_level > 0 and grp == 0 and sub == 0) else -1,
                    )  # fmt: skip
            if two_level > 0:
                a_base_h2 = a_base | (a_base << 16)
                new_bests = ()
                new_args = ()
                for p in gl.static_range(pairs):
                    b_cur, wa_cur = merge_chunk_min(bests[p], cb[p], args[p], a_base_h2)
                    new_bests = new_bests + (b_cur,)  # noqa: RUF005
                    new_args = new_args + (wa_cur,)  # noqa: RUF005
                bests = new_bests
                args = new_args
            else:
                bests = cb
                args = ca

        out_u = ()
        for p in gl.static_range(pairs):
            arg_p = (
                refine_smem_chunk(
                    in_addr,
                    j,
                    j_u32,
                    w0p[p],
                    w1p[p],
                    args[p],
                    mb_x4,
                    zero_u32,
                    p,
                    pairs,
                    shift,
                    out_bits,
                    step_bits,
                    chunk,
                    reload_p,
                )
                if two_level > 0
                else args[p]
            )
            best, arg = reduce_parts_bfly(bests[p], arg_p, parts, min_only)
            out_u = out_u + (best,)  # noqa: RUF005
            if not min_only:
                bp_p_ptr = bp_pair_ptr + (bp_t_base + p) * bp_width
                if bp_pack2_val:
                    gl.store(
                        bp_p_ptr + (bp_idx >> 1),
                        pack_bp_2states(arg),
                        mask=is_even_lane,
                        eviction_policy="evict_first",
                    )
                elif parts == 1:
                    gl.store(
                        bp_p_ptr + bp_idx,
                        pack_bp(arg, bp_bytes_val),
                        eviction_policy="evict_first",
                    )
                else:
                    gl.store(
                        bp_p_ptr + bp_idx,
                        pack_bp(arg, bp_bytes_val),
                        mask=part == 0,
                        eviction_policy="evict_first",
                    )

        if write_global:
            store_pairs(out_g_ptr, j_actual, out_u, pairs, False, is_owner, parts != 1, streaming)
        else:
            store_pairs(out_addr, j, out_u, pairs, True, is_owner, parts != 1)


@gluon.jit
def _dispatch_step(
    t, in_addr, out_addr, out_g_ptr, j_hi, c_bits, cta, mb_x4,
    w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
    state_bits: gl.constexpr, tile_bits: gl.constexpr, outer_bits: gl.constexpr,
    threads: gl.constexpr, groups: gl.constexpr, pairs: gl.constexpr, step_bits: gl.constexpr,
    cost_only: gl.constexpr, has_warmup: gl.constexpr, bp_bytes_val: gl.constexpr,
    bp_pack2_val: gl.constexpr, write_global: gl.constexpr, streaming: gl.constexpr,
):  # fmt: skip
    """Dispatch one ``_step_smem_tile``, suppressing BP writes during warmup steps."""
    if has_warmup and (t < write_bp_from):
        _step_smem_tile(
            t, in_addr, out_addr, out_g_ptr, j_hi, c_bits, cta, mb_x4,
            w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
            state_bits, tile_bits, outer_bits, threads, groups, pairs, step_bits,
            True, bp_bytes_val, bp_pack2_val, write_global, streaming,
        )  # fmt: skip
    else:
        _step_smem_tile(
            t, in_addr, out_addr, out_g_ptr, j_hi, c_bits, cta, mb_x4,
            w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
            state_bits, tile_bits, outer_bits, threads, groups, pairs, step_bits,
            cost_only, bp_bytes_val, bp_pack2_val, write_global, streaming,
        )  # fmt: skip


@gluon.jit
def _init_cost_vals(v, s0s, s1s, constrained, zero_u32, h_inf_lo, h_inf_hi, pairs: gl.constexpr):
    vals = ()
    for p in gl.static_range(pairs):
        lo = gl.where((v == s0s[p]) | (constrained == 0), zero_u32, h_inf_lo)
        hi = gl.where((v == s1s[p]) | (constrained == 0), zero_u32, h_inf_hi)
        vals = vals + (lo | hi,)  # noqa: RUF005
    return vals


@gluon.jit
def _init_costs(
    buf_base, cta, start_pair_ptr, constrained, zero_dyn,
    threads: gl.constexpr, pairs: gl.constexpr, width0: gl.constexpr, shared: gl.constexpr,
):  # fmt: skip
    """Initialize phase-0 path costs (0 everywhere if unconstrained, else 0 at start state)."""
    tile_layout: gl.constexpr = thread_layout(threads)
    size: gl.constexpr = 1 << width0
    tid = gl.arange(0, threads, tile_layout)
    zero_u32 = gl.full([threads], 0, gl.uint32, tile_layout)
    h_inf_lo = gl.full([threads], 0x00007C00, gl.uint32, tile_layout)
    h_inf_hi = gl.full([threads], 0x7C000000, gl.uint32, tile_layout)
    cta_pair0 = cta * pairs
    s0s = ()
    s1s = ()
    for p in gl.static_range(pairs):
        sp = gl.load(start_pair_ptr + cta_pair0 + p, mask=constrained != 0, other=0)
        s0s = s0s + ((sp & 0xFFFF).to(gl.int32),)  # noqa: RUF005
        s1s = s1s + (((sp >> 16) & 0xFFFF).to(gl.int32),)  # noqa: RUF005

    if size >= threads:
        for i in range(zero_dyn + (size // threads)):
            v = i * threads + tid
            vals = _init_cost_vals(v, s0s, s1s, constrained, zero_u32, h_inf_lo, h_inf_hi, pairs)
            store_pairs(buf_base, v, vals, pairs, shared)
    else:
        keep = (tid < size).to(gl.int32)
        vals = _init_cost_vals(tid, s0s, s1s, constrained, zero_u32, h_inf_lo, h_inf_hi, pairs)
        store_pairs(buf_base, tid, vals, pairs, shared, keep, True)


@gluon.jit
def _load_one_pair(p_base, idx, pairs: gl.constexpr, shared: gl.constexpr):
    ptr = (p_base + idx * (pairs * 4)) if shared else (p_base + idx.to(gl.int64) * pairs)
    return load_u32_vec(ptr, 1, 0, shared)[0]


@gluon.jit
def _reduce_final_min(
    buf_base, red_addr, cta, out_ptr, zero_dyn,
    threads: gl.constexpr, pairs: gl.constexpr, width0: gl.constexpr,
    cost_only: gl.constexpr, shared: gl.constexpr,
):  # fmt: skip
    """Final min/argmin reduction across ``[CAP, PAIRS]`` in SMEM or global workspace."""
    tile_layout: gl.constexpr = thread_layout(threads)
    num_warps: gl.constexpr = threads // 32
    size: gl.constexpr = 1 << width0
    tid = thread_index(threads)
    lane = tid & 31
    warp = tid >> 5
    is_lane0 = (lane == 0).to(gl.int32)
    z_i32 = gl.zeros_like(tid)
    w_slot = lane & (num_warps - 1)
    inf_h2 = gl.full([threads], 0x7C007C00, gl.uint32, tile_layout)
    cta_pair0 = cta * pairs

    for p in range(zero_dyn + pairs):
        p_base = (buf_base + p * 4) if shared else (buf_base + p)
        if size >= threads:
            best = _load_one_pair(p_base, tid, pairs, shared)
            arg = (tid | (tid << 16)).to(gl.uint32)
            for i in range(1, zero_dyn + (size // threads)):
                v = i * threads + tid
                val = _load_one_pair(p_base, v, pairs, shared)
                best, arg = merge_h2_candidates(
                    best, val, arg, (v | (v << 16)).to(gl.uint32), cost_only
                )
        else:
            safe_tid = gl.where(tid < size, tid, 0)
            best = gl.where(tid < size, _load_one_pair(p_base, safe_tid, pairs, shared), inf_h2)
            arg = (safe_tid | (safe_tid << 16)).to(gl.uint32)
        if size > 1:
            best, arg = reduce_parts_bfly(best, arg, 32, cost_only)
        if num_warps > 1:
            store_u32_vec(red_addr + warp * 4, (best,), 0, 1, 0, True, is_lane0, True)
            if not cost_only:
                store_u32_vec(
                    red_addr + (num_warps + warp) * 4, (arg,), 0, 1, 0, True, is_lane0, True
                )
            gl.barrier()
            wb = load_u32_vec(red_addr + w_slot * 4, 1, 0, True)[0]
            wa = (
                load_u32_vec(red_addr + (num_warps + w_slot) * 4, 1, 0, True)[0]
                if not cost_only
                else wb
            )
            wb, wa = reduce_parts_bfly(wb, wa, num_warps, cost_only)
            res = wb if cost_only else wa
        else:
            res = best if cost_only else arg
        gl.store(out_ptr + cta_pair0 + p + z_i32, res, mask=tid == 0)
        if num_warps > 1:
            gl.barrier()


@gluon.jit(do_not_specialize=["num_pairs", "cta_offset", "length", "constrained", "write_bp_from"])
def trellis_viterbi_forward_smem_nvidia_kernel(
    w0_pair_ptr, w1_pair_ptr, mb_cta_ptr, active_ctas_ptr, start_pair_ptr, out_ptr, bp_pair_ptr,
    num_pairs, cta_offset, length, constrained, write_bp_from,
    state_bits: gl.constexpr, step_bits: gl.constexpr, threads: gl.constexpr, pairs: gl.constexpr,
    cost_only: gl.constexpr, has_warmup: gl.constexpr,
) -> None:  # fmt: skip
    """Pure SMEM ping-pong forward whenever two ``[CAP, PAIRS]`` phases fit inside 64 KiB SMEM."""
    out_bits: gl.constexpr = state_bits - step_bits
    cap: gl.constexpr = 1 << out_bits
    num_warps: gl.constexpr = threads // 32
    bp_bytes_val: gl.constexpr = bp_bytes(step_bits)
    bp_pack2_val: gl.constexpr = bp_pack2(step_bits)
    gl.static_assert(num_warps == 1 or (cap * pairs) >= (2 * num_warps))

    smem = gl.allocate_shared_memory(gl.uint32, [2 * cap * pairs], IDENTITY_SMEM_LAYOUT)

    cta = gl.program_id(0)
    active_ctas = gl.load(active_ctas_ptr)
    if cta_offset + cta < active_ctas:
        smem_addr = shared_address(smem)
        zero_dyn = length & 0

        mb_u32 = gl.load(mb_cta_ptr + cta_offset + cta).to(gl.uint32)
        mb_x4 = mb_u32 | (mb_u32 << 8) | (mb_u32 << 16) | (mb_u32 << 24)

        _init_costs(
            smem_addr, cta, start_pair_ptr, constrained, zero_dyn, threads, pairs, out_bits, True
        )
        gl.barrier()

        for t in range(length):
            in_phase = t & 1
            in_addr = smem_addr + in_phase * (cap * pairs * 4)
            out_addr = smem_addr + (in_phase ^ 1) * (cap * pairs * 4)
            _dispatch_step(
                t, in_addr, out_addr, out_ptr, 0, step_bits, cta, mb_x4,
                w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                state_bits, out_bits, 0, threads, 1, pairs, step_bits,
                cost_only, has_warmup, bp_bytes_val, bp_pack2_val, False, False,
            )  # fmt: skip
            gl.barrier()

        if cost_only or (constrained == 0):
            final_phase = length & 1
            final_addr = smem_addr + final_phase * (cap * pairs * 4)
            red_addr = smem_addr + (final_phase ^ 1) * (cap * pairs * 4)
            _reduce_final_min(
                final_addr, red_addr, cta, out_ptr, zero_dyn,
                threads, pairs, out_bits, cost_only, True,
            )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "num_pairs",
        "cta_offset",
        "total_ctas",
        "grid_size",
        "length",
        "constrained",
        "write_bp_from",
    ]
)
def trellis_viterbi_forward_butterfly_nvidia_kernel(
    w0_pair_ptr, w1_pair_ptr, mb_cta_ptr, active_ctas_ptr, start_pair_ptr, out_ptr, bp_pair_ptr,
    ws_ptr, num_pairs, cta_offset, total_ctas, grid_size, length, constrained, write_bp_from,
    state_bits: gl.constexpr, step_bits: gl.constexpr, m_steps: gl.constexpr, threads: gl.constexpr,
    pairs: gl.constexpr, cost_only: gl.constexpr, has_warmup: gl.constexpr,
) -> None:  # fmt: skip
    """Persistent group-parallel SMEM butterfly forward when ``CAP * PAIRS`` exceeds 64 KiB."""
    out_bits: gl.constexpr = state_bits - step_bits
    cap: gl.constexpr = 1 << out_bits
    tile_bits: gl.constexpr = m_steps * step_bits
    tile_cap: gl.constexpr = 1 << tile_bits
    outer_bits: gl.constexpr = out_bits - tile_bits
    num_outer: gl.constexpr = 1 << outer_bits
    groups: gl.constexpr = butterfly_groups(state_bits, step_bits, m_steps, pairs, threads)
    grp_threads: gl.constexpr = threads // groups
    grp_bits: gl.constexpr = bit_length_minus_1(grp_threads)
    groups_bits: gl.constexpr = bit_length_minus_1(groups)
    num_warps: gl.constexpr = threads // 32
    warp_local: gl.constexpr = grp_threads == 32
    coalesced_gather: gl.constexpr = m_steps > 1
    streaming: gl.constexpr = out_bits >= 15
    smem_phases: gl.constexpr = 1 if m_steps == 1 else 2
    bp_bytes_val: gl.constexpr = bp_bytes(step_bits)
    bp_pack2_val: gl.constexpr = bp_pack2(step_bits)
    g_iters: gl.constexpr = num_outer // groups
    gl.static_assert(tile_cap >= grp_threads)
    gl.static_assert((groups * smem_phases * tile_cap * pairs) >= (2 * num_warps))

    smem = gl.allocate_shared_memory(
        gl.uint32, [groups * smem_phases * tile_cap * pairs], IDENTITY_SMEM_LAYOUT
    )
    smem_base = shared_address(smem)

    pid = gl.program_id(0)
    ws_cta = ws_ptr + pid.to(gl.int64) * (2 * cap * pairs)
    active_ctas = gl.load(active_ctas_ptr)
    rem_ctas = active_ctas - cta_offset
    batch_active = gl.minimum(total_ctas, gl.where(rem_ctas > 0, rem_ctas, 0))

    zero_dyn = length & 0
    cta = pid
    while cta < batch_active:
        mb_u32 = gl.load(mb_cta_ptr + cta_offset + cta).to(gl.uint32)
        mb_x4 = mb_u32 | (mb_u32 << 8) | (mb_u32 << 16) | (mb_u32 << 24)

        _init_costs(
            ws_cta, cta, start_pair_ptr, constrained, zero_dyn, threads, pairs, out_bits, False
        )
        gl.barrier()

        g_phase = zero_dyn
        t_base = zero_dyn
        while t_base < length:
            m_run = gl.minimum(m_steps, length - t_base)
            in_g_ptr = ws_cta + g_phase * (cap * pairs)
            out_g_ptr = ws_cta + (g_phase ^ 1) * (cap * pairs)

            for gi in range(zero_dyn + g_iters):
                g_base = gi * groups
                tid_g = thread_index(threads)
                grp_id = tid_g >> grp_bits
                w_addr = smem_base + grp_id * (smem_phases * tile_cap * pairs * 4)
                g_off = (tid_g & (groups - 1)) if coalesced_gather else grp_id
                idx_sub = (
                    (tid_g >> groups_bits) if coalesced_gather else (tid_g & (grp_threads - 1))
                )
                g_addr = smem_base + g_off * (smem_phases * tile_cap * pairs * 4)
                for e in range(tile_cap // grp_threads):
                    idx = e * grp_threads + idx_sub
                    g_in = (idx << outer_bits) | (g_base + g_off)
                    vals = load_pairs(in_g_ptr, g_in, pairs, False, streaming)
                    store_pairs(g_addr, idx, vals, pairs, True)
                if coalesced_gather or not warp_local:
                    gl.barrier()
                else:
                    warp_sync()

                j_hi = g_base + grp_id
                if m_steps > 1:
                    for r in range(m_run - 1):
                        t = t_base + r
                        s_in = r & 1
                        in_addr = w_addr + s_in * (tile_cap * pairs * 4)
                        out_addr = w_addr + (s_in ^ 1) * (tile_cap * pairs * 4)
                        _dispatch_step(
                            t, in_addr, out_addr, out_g_ptr, j_hi, (r + 1) * step_bits, cta, mb_x4,
                            w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                            state_bits, tile_bits, outer_bits, threads, groups, pairs, step_bits,
                            cost_only, has_warmup, bp_bytes_val, bp_pack2_val, False, streaming,
                        )  # fmt: skip
                        if warp_local:
                            warp_sync()
                        else:
                            gl.barrier()

                r_last = m_run - 1
                s_last = (r_last & 1) if m_steps > 1 else 0
                in_addr = w_addr + s_last * (tile_cap * pairs * 4)
                _dispatch_step(
                    t_base + r_last, in_addr, w_addr, out_g_ptr, j_hi, m_run * step_bits, cta,
                    mb_x4, w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                    state_bits, tile_bits, outer_bits, threads, groups, pairs, step_bits,
                    cost_only, has_warmup, bp_bytes_val, bp_pack2_val, True, streaming,
                )  # fmt: skip
                if coalesced_gather or not warp_local:
                    gl.barrier()
                else:
                    warp_sync()

            if (not coalesced_gather) and warp_local:
                gl.barrier()
            g_phase = g_phase ^ 1
            t_base = t_base + m_steps

        if cost_only or (constrained == 0):
            ws_final = ws_cta + g_phase * (cap * pairs)
            _reduce_final_min(
                ws_final, smem_base, cta, out_ptr, zero_dyn,
                threads, pairs, out_bits, cost_only, False,
            )  # fmt: skip
        cta = cta + grid_size


__all__ = [
    "trellis_viterbi_forward_butterfly_nvidia_kernel",
    "trellis_viterbi_forward_smem_nvidia_kernel",
]
