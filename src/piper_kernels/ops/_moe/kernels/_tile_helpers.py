"""Pure Gluon JIT routing and lane-loading helpers shared across MoE kernels."""

# Gluon JIT helpers use layout/constexpr patterns not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _gluon_unpack_2d_tile_pid(n_tiles):
    """Unpack ``(pid_n, item_idx)`` from ``(n_tiles * items_per_x, grid_y[, split_k])``."""
    pid_0 = gl.program_id(0)
    pid_n = pid_0 % n_tiles
    item_idx = pid_0 // n_tiles
    if gl.num_programs(1) > 1:
        items_per_x = gl.num_programs(0) // n_tiles
        item_idx = gl.program_id(1) * items_per_x + item_idx
    return pid_n, item_idx


@gluon.jit
def _gluon_resolve_slot(
    topk_ids_ptr, expert_to_slot_ptr, k_idx, num_experts, num_slots, has_slot_map: gl.constexpr
):
    """Resolve logical expert ID for ``k_idx`` to a slot index, or ``-1`` on miss."""
    expert_id = gl.load(topk_ids_ptr + k_idx).to(gl.int64)
    if has_slot_map:
        in_range = (expert_id >= 0) & (expert_id < num_experts)
        slot = gl.load(
            expert_to_slot_ptr + gl.where(in_range, expert_id, 0), mask=in_range, other=-1
        ).to(gl.int64)
    else:
        slot = expert_id
    return gl.where((slot >= 0) & (slot < num_slots), slot, -1)


@gluon.jit
def _weighted_mul_f32(val, weight, accelerator_backend: gl.constexpr = "cuda"):
    """Multiply by router weight; unfused ``mul.rn.f32`` on CUDA matches ``weighted_reduce``."""
    gl.static_assert((accelerator_backend == "cuda") | (accelerator_backend == "hip"))
    if accelerator_backend == "hip":
        return val * weight
    return gl.inline_asm_elementwise(
        asm="mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[val, weight],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _load_tile_lane(
    tile_pair_ids_ptr,
    pair_base,
    lane: gl.constexpr,
    m0,
    top_k,
    per_expert_input: gl.constexpr,
    enabled: gl.constexpr,
):
    """Load one batched tile lane ``(pair_id, valid, input_row_idx)`` when ``enabled``."""
    if not enabled:
        return gl.full((), 0, gl.int64), False, m0
    p = gl.load(tile_pair_ids_ptr + pair_base + lane).to(gl.int64)
    v = p >= 0
    return p, v, (p if per_expert_input else (p // top_k)) if v else m0


@gluon.jit
def _load_tile_lane_i32(
    tile_pair_ids_ptr,
    pair_base,
    lane: gl.constexpr,
    m0,
    top_k,
    per_expert_input: gl.constexpr,
    enabled: gl.constexpr,
):
    """Load one batched tile lane ``(pair_id, valid, input_row_idx)`` in 32-bit integers."""
    if not enabled:
        return gl.full((), 0, gl.int32), False, m0
    p = gl.load(tile_pair_ids_ptr + pair_base + lane)
    v = p >= 0
    safe_p = gl.where(v, p, 0)
    m = gl.where(v, safe_p if per_expert_input else (safe_p // top_k), m0)
    return safe_p, v, m


@gluon.jit
def _load_tile_lanes(
    tile_pair_ids_ptr,
    pair_base,
    p0,
    m0,
    top_k,
    per_expert_input: gl.constexpr,
    block_m: gl.constexpr,
    as_i32: gl.constexpr = True,
):
    """Load ``block_m`` batched tile lanes as ``(pairs, valids, m_ids)`` tuples."""
    ps = (p0,)
    vs = (True,)
    ms = (m0,)
    for lane in gl.static_range(1, block_m):
        if as_i32:
            pi, vi, mi = _load_tile_lane_i32(
                tile_pair_ids_ptr, pair_base, lane, m0, top_k, per_expert_input, True
            )
        else:
            pi, vi, mi = _load_tile_lane(
                tile_pair_ids_ptr, pair_base, lane, m0, top_k, per_expert_input, True
            )
        ps += (pi,)
        vs += (vi,)
        ms += (mi,)
    return ps, vs, ms


@gluon.jit
def _gluon_reduce_splitk_rows(
    partial_ptr,
    x_scale_ptr,
    w_scale,
    output_ptr,
    n_idx,
    n_mask,
    zero_acc,
    out64,
    split_stride,
    split_k,
    pairs,
    m_ids,
    valids,
    active_m: gl.constexpr,
):
    """Sum ``split_k`` INT32 partials in parallel across warp/wave32 lanes and store outputs."""
    acc_layout: gl.constexpr = zero_acc.type.layout
    is_2d: gl.constexpr = len(zero_acc.shape) == 2
    lane_width: gl.constexpr = zero_acc.shape[1] if is_2d else zero_acc.shape[0]
    gl.static_assert(lane_width == 32)
    k_layout: gl.constexpr = gl.SliceLayout(0, acc_layout) if is_2d else acc_layout
    k_lane = gl.arange(0, lane_width, layout=k_layout)
    row_offs = ()
    sums = ()
    for i in gl.static_range(active_m):
        row_offs += (pairs[i].to(gl.int64) * out64 + n_idx,)
        sums += (zero_acc,)
    for s_base in range(0, split_k, lane_width):
        s_idx = s_base + k_lane
        s_valid = (
            (s_idx < split_k)[None, :] & n_mask[:, None] if is_2d else (s_idx < split_k) & n_mask
        )
        s_off = (
            (s_idx.to(gl.int64) * split_stride)[None, :]
            if is_2d
            else s_idx.to(gl.int64) * split_stride
        )
        next_sums = ()
        for i in gl.static_range(active_m):
            s_i = sums[i]
            if i == 0 or valids[i]:
                off_i = row_offs[i][:, None] if is_2d else row_offs[i]
                s_i = s_i + gl.load(
                    partial_ptr + s_off + off_i,
                    mask=s_valid,
                    other=0,
                    cache_modifier=".cg",
                )
            next_sums += (s_i,)
        sums = next_sums
    for i in gl.static_range(active_m):
        if i == 0 or valids[i]:
            tot = gl.sum(sums[i], axis=1) if is_2d else gl.sum(sums[i], axis=0)
            xs = gl.load(x_scale_ptr + m_ids[i].to(gl.int64)).to(gl.float32)
            val = (tot.to(gl.float32) * xs) * w_scale
            gl.store(
                output_ptr + row_offs[i],
                val.to(output_ptr.dtype.element_ty),
                mask=n_mask,
            )
