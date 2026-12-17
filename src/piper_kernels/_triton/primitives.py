"""Shared format-independent Triton device primitives."""

# Triton's JIT DSL types are not fully represented in its Python typing surface.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def f32_to_sortable_u32(values):
    """Map IEEE-754 float32 (normalizing ``-0.0`` to ``+0.0``) to order-preserving uint32."""
    bits = values.to(tl.uint32, bitcast=True)
    bits = tl.where(bits == 0x80000000, tl.cast(0, tl.uint32), bits)
    neg = (bits & 0x80000000) != 0
    return bits ^ tl.where(neg, tl.cast(0xFFFFFFFF, tl.uint32), tl.cast(0x80000000, tl.uint32))


@triton.jit
def sortable_u32_to_f32(ordered):
    """Invert :func:`f32_to_sortable_u32` back to exact IEEE-754 float32."""
    neg = (ordered & 0x80000000) == 0
    bits = ordered ^ tl.where(neg, tl.cast(0xFFFFFFFF, tl.uint32), tl.cast(0x80000000, tl.uint32))
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def pack_f32_topk_key(values, indices, valid=True):
    """Pack ``(f32, index)`` into descending-sortable ``uint64`` keys (lowest index wins ties).

    Invalid lanes pack to ``0`` so ``tl.topk(..., descending=True)`` orders all valid keys
    ahead of masked lanes (including ``-inf``, whose sortable key is ``0x007FFFFF > 0``).
    """
    u_val = f32_to_sortable_u32(values)
    inv_idx = tl.cast(0xFFFFFFFF, tl.uint32) - indices.to(tl.uint32)
    packed = (u_val.to(tl.uint64) << 32) | inv_idx.to(tl.uint64)
    return tl.where(valid, packed, tl.cast(0, tl.uint64))


@triton.jit
def unpack_f32_topk_key(keys):
    """Unpack ``uint64`` keys from :func:`pack_f32_topk_key` into ``(values_f32, indices_i32)``.

    Zero sentinel keys unpack safely to ``(-inf, 0)`` rather than ``-NaN``.
    """
    is_valid = keys != tl.cast(0, tl.uint64)
    values = tl.where(is_valid, sortable_u32_to_f32((keys >> 32).to(tl.uint32)), -float("inf"))
    indices = tl.where(
        is_valid,
        (tl.cast(0xFFFFFFFF, tl.uint32) - (keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32),
        0,
    )
    return values, indices


@triton.jit
def splitk_tile_bounds(total_tiles, pid_k, split_k):
    """Return balanced Split-K tile interval ``[tile_start, tile_end)`` for ``pid_k``."""
    base_tiles = total_tiles // split_k
    remainder_tiles = total_tiles % split_k
    tile_start = pid_k * base_tiles + tl.minimum(pid_k, remainder_tiles)
    tile_end = tile_start + base_tiles + tl.where(pid_k < remainder_tiles, 1, 0)
    return tile_start, tile_end


@triton.jit
def swizzle_grouped_pid(pid, max_tiles, num_pid_n, group_m: tl.constexpr):
    """Map linear 1-D ``pid`` to ``(tile_idx, pid_n)`` with optional L2 group swizzling."""
    if group_m > 0:
        num_pid_in_group = group_m * num_pid_n
        group_id = pid // num_pid_in_group
        pid_in_group = pid % num_pid_in_group
        first_pid_m = group_id * group_m
        actual_group_m = tl.minimum(max_tiles - first_pid_m, group_m)
        tile_idx = first_pid_m + pid_in_group % actual_group_m
        pid_n = pid_in_group // actual_group_m
    else:
        tile_idx = pid // num_pid_n
        pid_n = pid % num_pid_n
    return tile_idx, pid_n


@triton.jit
def wait_global_stores(accelerator_backend: tl.constexpr):
    """Drain the wave's in-flight global stores on AMD HIP before an LDS-only barrier/atomic."""
    if accelerator_backend == "hip":
        tl.inline_asm_elementwise(
            asm="s_wait_storecnt 0x0;",
            constraints="=v",
            args=[],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def arrive_last_cta(
    counter_ptr,
    expected_arrivals,
    accelerator_backend: tl.constexpr,
    reset_on_last: tl.constexpr = False,
):
    """Drain global stores, GPU ``acq_rel``-increment ``counter_ptr``, and return last-CTA bool.

    Callers publishing cross-CTA partial buffers before calling :func:`arrive_last_cta` must
    use ``cache_modifier=".cg"`` on both partial ``tl.store``s and last-CTA ``tl.load``s.

    When ``reset_on_last=False`` (default), callers must supply a pre-zeroed counter per
    arrival group (for example, stream-ordered ``torch.zeros`` or prologue-CTA zeroing).
    When ``reset_on_last=True``, the winning last CTA resets ``counter_ptr`` back to ``0``
    via a GPU-scope ``relaxed`` atomic exchange so reusable counter rings from
    :func:`piper_kernels._triton.runtime.acquire_last_cta_counters` (or an explicit
    :class:`piper_kernels.ops.GraphWorkspace` for zero-memset CUDA/HIP Graph lanes)
    require no per-op ``torch.zeros`` memset launch. Because all other CTAs
    in the launch have already completed their ``atomic_add`` before the last CTA observes
    ``expected_arrivals - 1``, self-resetting is race-free whenever overlapping launches
    use disjoint counter slots.
    """
    wait_global_stores(accelerator_backend)
    is_last = tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu") == expected_arrivals - 1
    if reset_on_last:  # noqa: SIM102 - keep constexpr guard outer so disabled emits zero IR
        if is_last:
            tl.atomic_xchg(counter_ptr, 0, sem="relaxed", scope="gpu")
    return is_last


@triton.jit
def gdc_wait(enabled: tl.constexpr):
    """Wait for the primary PDL grid's global writes to become visible when enabled."""
    if enabled:
        tl.extra.cuda.gdc_wait()


@triton.jit
def gdc_launch_dependents(enabled: tl.constexpr, max_grid_x: tl.constexpr = 0):
    """Trigger launch of dependent PDL grids when enabled (and within optional grid cap)."""
    if enabled:  # noqa: SIM102 - keep constexpr guard outer so disabled emits zero IR
        if max_grid_x <= 0 or tl.num_programs(0) <= max_grid_x:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def int8_scale_from_max(absolute_max, reciprocal_scale: tl.constexpr = False):
    """Construct an unclamped INT8 scale with the backend's scalar-division lowering.

    HIP PyTorch divides by a scalar using a rounded FP32 reciprocal. Request
    that explicitly on HIP; retain the established CUDA expression by default.
    """
    if reciprocal_scale:
        return absolute_max * (1.0 / 127.0)
    return absolute_max / 127.0


# Adding 1.5 * 2**23 (0x4B400000) to a value in [-128, 127] places the sum in the
# unit-ULP FP32 binade [2**23, 2**24), so IEEE-754 fadd rounds to nearest-even and
# the low 8 mantissa bits hold the exact two's-complement int8 code.
@triton.jit
def round_to_int8_u32(scaled, symmetric: tl.constexpr = False):
    """Round to nearest-even INT8 and return raw IEEE-754 ``uint32`` (low byte = ``int8``)."""
    clamped = tl.clamp(scaled, -127.0, 127.0) if symmetric else tl.clamp(scaled, -128.0, 127.0)
    return (clamped + 12582912.0).to(tl.uint32, bitcast=True)


@triton.jit
def round_to_int8(scaled, symmetric: tl.constexpr = False):
    """Round to nearest-even INT8 (``[-127, 127]`` if ``symmetric``, else ``[-128, 127]``)."""
    return round_to_int8_u32(scaled, symmetric).to(tl.int8)


__all__ = [
    "arrive_last_cta",
    "f32_to_sortable_u32",
    "gdc_launch_dependents",
    "gdc_wait",
    "int8_scale_from_max",
    "pack_f32_topk_key",
    "round_to_int8",
    "round_to_int8_u32",
    "sortable_u32_to_f32",
    "splitk_tile_bounds",
    "swizzle_grouped_pid",
    "unpack_f32_topk_key",
    "wait_global_stores",
]
