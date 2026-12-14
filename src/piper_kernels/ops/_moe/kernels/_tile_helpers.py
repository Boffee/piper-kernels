"""Pure Gluon JIT routing and lane-loading helpers shared across MoE kernels."""

# Gluon JIT helpers use layout/constexpr patterns not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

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
def _weighted_mul_f32(val, weight, is_amd_hip: gl.constexpr = False):
    """Multiply by router weight; unfused ``mul.rn.f32`` on CUDA matches ``weighted_reduce``."""
    if is_amd_hip:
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
