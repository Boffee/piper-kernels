"""NVIDIA PTX byte-sum, bitfield, and Fix8+Rnd ISA primitives for Trellis v4 decoding."""

# Triton/Gluon's JIT decorator and inline PTX intrinsic signatures are not fully typed.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .._constants import (
    BLOCK_SCALE_MASK,
    BLOCK_SCALE_ROUND,
    HASH_MULTIPLIER_0,
    HASH_MULTIPLIER_1,
    STATE_BITS,
    VECTOR_DIM,
)

if (
    VECTOR_DIM != 2
    or STATE_BITS != 18
    or HASH_MULTIPLIER_0 != 0x009E3779
    or HASH_MULTIPLIER_1 != 0x00DA9423
    or BLOCK_SCALE_MASK != 63
    or BLOCK_SCALE_ROUND != 128
):
    raise AssertionError(
        "NVIDIA PTX Trellis v4 ISA hardcodes V=2, L=18, M0=0x009E3779, M1=0x00DA9423, "
        f"scale_mask=63, round=128; got V={VECTOR_DIM}, L={STATE_BITS}, "
        f"M0={HASH_MULTIPLIER_0:#x}, M1={HASH_MULTIPLIER_1:#x}"
    )

_SCALE_MASK_GL = gl.constexpr(BLOCK_SCALE_MASK)


def _ptx_fix8_pair(s0: str, s1: str, mb: str, out: str) -> str:
    """Emit PTX hashing two 18-bit V=2 states ``(s0, s1)`` into 4 packed Fix8+Rnd INT8 bytes."""
    return (
        f"mul.lo.u32 h0, {s0}, 0x009e3779;\n"
        f"mul.lo.u32 h1, {s0}, 0x00da9423;\n"
        f"dp4a.s32.s32 h0, {mb}, h0, 128;\n"
        f"dp4a.s32.s32 h1, {mb}, h1, 128;\n"
        f"prmt.b32 {s0}, h0, h1, 0x0051;\n"
        f"mul.lo.u32 h0, {s1}, 0x009e3779;\n"
        f"mul.lo.u32 h1, {s1}, 0x00da9423;\n"
        f"dp4a.s32.s32 h0, {mb}, h0, 128;\n"
        f"dp4a.s32.s32 h1, {mb}, h1, 128;\n"
        f"prmt.b32 {s1}, h0, h1, 0x0051;\n"
        f"prmt.b32 {out}, {s0}, {s1}, 0x5410;\n"
    )


def _ptx_shfl_pair(sh_ae: int, sh_ao: int, odd_pred: str, shfl_c: int = 31) -> str:
    """Emit PTX routing an even/odd bitstream word pair ``($2, $3)`` into ``(w0, w1)``."""
    return (
        f"shr.u32 ae, $4, {sh_ae};\n"
        f"shr.u32 ao, $4, {sh_ao};\n"
        f"shfl.sync.idx.b32 e, $2, ae, {shfl_c}, 0xffffffff;\n"
        f"shfl.sync.idx.b32 o, $3, ao, {shfl_c}, 0xffffffff;\n"
        f"{odd_pred}\n"
        "selp.b32 w0, o, e, p;\n"
        "selp.b32 w1, e, o, p;\n"
    )


def _make_ptx_shfl_decode_8w(shfl_c: int, *, win64: bool) -> str:
    """Build PTX routing even/odd bitstream pairs via 2 (win64) or 4 shuffles into 8xINT8."""
    if win64:
        return (
            "{\n"
            ".reg .u32 ae, ao, e, o, w0, w1, lo, hi, rel, d1, d2, d3, odd;\n"
            ".reg .u32 s0, s1, s2, s3, h0, h1;\n"
            ".reg .pred p;\n"
            + _ptx_shfl_pair(5, 10, "and.b32 odd, $4, 0x8000;\nsetp.ne.b32 p, odd, 0;", shfl_c)
            + "shf.r.wrap.b32 lo, w0, w1, $4;\n"
            "and.b32 rel, $4, 31;\n"
            "shr.u32 hi, w1, rel;\n"
            "shr.u32 d1, $4, 16;\n"
            "shl.b32 d2, d1, 1;\n"
            "add.u32 d3, d2, d1;\n"
            "shf.r.wrap.b32 s1, lo, 0, d1;\n"
            "shf.r.wrap.b32 s2, lo, hi, d2;\n"
            "shf.r.wrap.b32 s3, lo, hi, d3;\n"
            "and.b32 s0, lo, 0x3ffff;\n"
            "and.b32 s1, s1, 0x3ffff;\n"
            "and.b32 s2, s2, 0x3ffff;\n"
            "and.b32 s3, s3, 0x3ffff;\n"
            + _ptx_fix8_pair("s0", "s1", "$5", "$0")
            + _ptx_fix8_pair("s2", "s3", "$5", "$1")
            + "}\n"
        )
    return (
        "{\n"
        ".reg .u32 ae, ao, e, o, w0, w1, mb, odd;\n"
        ".reg .u32 s0, s1, h0, h1;\n"
        ".reg .pred p;\n"
        + _ptx_shfl_pair(5, 10, "and.b32 odd, $4, 0x8000;\nsetp.ne.b32 p, odd, 0;", shfl_c)
        + "shf.r.wrap.b32 s0, w0, w1, $4;\n"
        "shf.r.wrap.b32 s1, s0, 0, $5;\n"
        "and.b32 s0, s0, 0x3ffff;\n"
        "and.b32 s1, s1, 0x3ffff;\n"
        + _ptx_fix8_pair("s0", "s1", "$6", "$0")
        + "shr.u32 mb, $4, 16;\n"
        + _ptx_shfl_pair(21, 26, "setp.lt.s32 p, $4, 0;", shfl_c)
        + "shf.r.wrap.b32 s0, w0, w1, mb;\n"
        "shf.r.wrap.b32 s1, s0, 0, $5;\n"
        "and.b32 s0, s0, 0x3ffff;\n"
        "and.b32 s1, s1, 0x3ffff;\n" + _ptx_fix8_pair("s0", "s1", "$6", "$1") + "}\n"
    )


_PTX_PACKED32_2STATES_4W = tl.constexpr(
    "{\n"
    ".reg .u32 s0, s1, h0, h1;\n"
    "shf.r.clamp.b32 s0, $1, $2, $3;\n"
    "bfe.u32 s1, s0, $4, 18;\n"
    "and.b32 s0, s0, 0x3ffff;\n" + _ptx_fix8_pair("s0", "s1", "$5", "$0") + "}\n"
)

_PTX_SHFL_DECODE_8W_WIN64 = gl.constexpr(_make_ptx_shfl_decode_8w(31, win64=True))
_PTX_SHFL_DECODE_8W_4SHFL = gl.constexpr(_make_ptx_shfl_decode_8w(31, win64=False))
_PTX_SHFL16_DECODE_8W_WIN64 = gl.constexpr(_make_ptx_shfl_decode_8w(0x101F, win64=True))
_PTX_SHFL16_DECODE_8W_4SHFL = gl.constexpr(_make_ptx_shfl_decode_8w(0x101F, win64=False))

_PTX_FIX8_PAIR_4W = gl.constexpr(_ptx_fix8_pair("s0", "s1", "$3", "$0"))


@triton.jit
def dp4a_signed_byte_sum_i32(x: tl.tensor) -> tl.tensor:
    """Sum the four signed int8 bytes of ``x`` via NVIDIA ``dp4a.s32.s32``."""
    return tl.inline_asm_elementwise(
        asm="dp4a.s32.s32 $0, 0x01010101, $1, 0;",
        constraints="=r,r",
        args=[x],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def packed32_dp4a_2states_4w_int8(
    w0: tl.tensor,
    w1: tl.tensor,
    rel0: tl.tensor,
    d1: tl.tensor,
    mb_x4: tl.tensor,
) -> tl.tensor:
    """Extract 2 consecutive 18-bit V=2 states from ``(w0, w1)`` and pack 4 Fix8+Rnd INT8 weights.

    Since ``d1 <= 12`` and ``STATE_BITS == 18``, ``d1 + 18 <= 30 <= 32`` holds across all
    supported rates (1..6 bpw) without a third word.
    """
    zero_u = tl.zeros(w0.shape, dtype=tl.uint32)
    rel0_b = rel0.to(tl.uint32) + zero_u
    d1_b = d1.to(tl.uint32) + zero_u
    mb_x4_b = mb_x4.to(tl.uint32) + zero_u
    return tl.inline_asm_elementwise(
        asm=_PTX_PACKED32_2STATES_4W,
        constraints="=&r,r,r,r,r,r",
        args=[w0.to(tl.uint32), w1.to(tl.uint32), rel0_b, d1_b, mb_x4_b],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_prep_mb_dp4a(b_sc_u8, row_safe):
    """Prepare ``mb_x4`` to fuse signed byte-sum and Fix8+Rnd scale into one ``dp4a.s32.s32``.

    For ``m_b = b_sc_u8 & 63`` in ``[0, 63]``, ``mb_x4 = {m_b, m_b, m_b, m_b}`` (signed int8),
    so ``dp4a.s32.s32(mb_x4, h, 128) == signed_byte_sum(h) * m_b + 128 == n * m_b + 128``
    whose byte 1 is exact ``Fix8+Rnd`` ``q`` in ``[-126, 125]``. Masking ``m_b = 0`` for unsafe
    rows produces ``0 * signed_byte_sum + 128 = 128`` (byte 1 == 0).
    """
    mb = gl.where(row_safe, (b_sc_u8 & _SCALE_MASK_GL).to(gl.int32), 0)
    return gl.inline_asm_elementwise(
        asm="prmt.b32 $0, $1, $1, 0x0000;",
        constraints="=r,r",
        args=[mb],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_resolve_slot_base(
    slot_offsets_ptr,
    slot,
    slot_ok,
    bitstreams_bytes,
    slot_byte_stride,
    block_size: gl.constexpr,
    has_row_offsets: gl.constexpr = True,
):
    """Validate 3-D uniform or 1-D variable-row slot byte offset and available slot capacity."""
    min_slot_bytes: gl.constexpr = 8 if block_size == 256 else 4
    slot_align_mask: gl.constexpr = 7 if block_size == 256 else 3
    if has_row_offsets:
        raw_slot_base = gl.load(slot_offsets_ptr + slot).to(gl.int64)
    else:
        s64 = slot.to(gl.int64)
        raw_slot_base = s64 * ((s64 * 0) + slot_byte_stride)
    valid_slot = (
        slot_ok
        & (raw_slot_base >= 0)
        & (raw_slot_base <= bitstreams_bytes - min_slot_bytes)
        & ((raw_slot_base & slot_align_mask) == 0)
    )
    safe_slot_base = gl.where(valid_slot, raw_slot_base, 0)
    slot_avail_bytes = gl.where(valid_slot, bitstreams_bytes - safe_slot_base, 0)
    return valid_slot, safe_slot_base, slot_avail_bytes


@gluon.jit
def gluon_decode_row_bounds(
    row_offsets_ptr,
    rn_safe,
    n_mask,
    blocks_per_row,
    slot_avail_bytes,
    block_size: gl.constexpr,
    uniform_bpb=0,
    has_row_offsets: gl.constexpr = True,
    scalar_meta: gl.constexpr = False,
):
    """Validate Trellis row offsets and return ``(step_bits, safe_1d, meta_valid, row_wb, wpb)``."""
    num_steps: gl.constexpr = block_size // 2
    max_width: gl.constexpr = (6 * block_size) // 8
    # 32-bit uint32 word indices stay strictly non-negative iff row_end_in_slot < 2**33 (8 GiB),
    # even on >8 GiB 3-D MoE arenas or direct launches; host planners route >8 GiB per-slot
    # uniform weights through the 64-bit decode path.
    max_slot_bytes: gl.constexpr = 1 << 33
    bpr_i64 = blocks_per_row.to(gl.int64)
    if has_row_offsets:
        base_off = gl.load(row_offsets_ptr).to(gl.int32)
        row_off = gl.load(row_offsets_ptr + rn_safe).to(gl.int32)
        row_next = gl.load(row_offsets_ptr + rn_safe + 1).to(gl.int32)
        valid_off = (base_off >= 0) & (row_off >= base_off) & (row_next >= row_off)
        rel_off = gl.where(valid_off, row_off - base_off, 0).to(gl.int64)
        rel_end = gl.where(valid_off, row_next - base_off, 0).to(gl.int64)
        width = gl.where(valid_off, row_next - row_off, 0)
        if block_size == 256:
            # Every valid bs=256 Trellis rung has width in 32..192 in 16-byte steps (wpb in
            # 8..48, even), so relative row offsets are 8-byte aligned and blocks have even pairs.
            valid_w = (
                valid_off
                & (width >= 32)
                & (width <= max_width)
                & ((width & 15) == 0)
                & ((rel_off & 7) == 0)
            )
        else:
            valid_w = valid_off & (width >= 4) & (width <= max_width)
        safe_width = gl.where(valid_w, width, 0)
        eff_step_bits = (safe_width * 8) // num_steps
        row_in_slot_bytes = rel_off * bpr_i64
        row_end_in_slot = rel_end * bpr_i64
        row_safe_1d = (
            valid_w
            & n_mask
            & (row_end_in_slot <= slot_avail_bytes)
            & (row_end_in_slot < max_slot_bytes)
        )
        row_safe_2d = row_safe_1d[:, None]
        row_wb = gl.where(row_safe_2d, (row_in_slot_bytes >> 2)[:, None], 0).to(gl.int32)
        wpb = gl.where(row_safe_2d, (safe_width >> 2)[:, None], 0)
        return eff_step_bits, row_safe_1d, row_safe_2d, row_wb, wpb
    else:
        ub = uniform_bpb.to(gl.int32)
        if block_size == 256:
            valid_w = (ub >= 32) & (ub <= max_width) & ((ub & 15) == 0)
        else:
            valid_w = (ub >= 4) & (ub <= max_width)
        safe_width = gl.where(valid_w, ub, 0)
        eff_step_bits_s = (safe_width * 8) // num_steps
        row_bytes_s = safe_width.to(gl.int64) * bpr_i64
        slot_has_row0 = (
            valid_w
            & (row_bytes_s > 0)
            & (row_bytes_s <= slot_avail_bytes)
            & (row_bytes_s < max_slot_bytes)
        )
        row_in_slot_bytes = rn_safe.to(gl.int64) * row_bytes_s
        row_end_in_slot = row_in_slot_bytes + row_bytes_s
        # Unsigned check guards both row_end_in_slot >= 2**33 and signed int64 overflow
        # (0 < row_bytes_s < 2**33 and rn_safe < 2**31 keep (rn_safe + 1) * row_bytes_s < 2**64).
        row_safe_1d = (
            slot_has_row0
            & n_mask
            & (row_end_in_slot.to(gl.uint64) < max_slot_bytes)
            & (row_end_in_slot <= slot_avail_bytes)
        )
        row_safe_2d = row_safe_1d[:, None]
        row_wb = gl.where(row_safe_2d, (row_in_slot_bytes >> 2)[:, None], 0).to(gl.int32)
        if scalar_meta:
            wpb_s = gl.where(slot_has_row0, safe_width >> 2, 0)
            return eff_step_bits_s, row_safe_1d, slot_has_row0, row_wb, wpb_s
        else:
            return (
                (rn_safe * 0) + eff_step_bits_s,
                row_safe_1d,
                row_safe_2d,
                row_wb,
                gl.where(row_safe_2d, safe_width >> 2, 0),
            )


@gluon.jit
def gluon_load_bs_word(
    bs_u32_ptr,
    word_idx,
    extra_mask,
    has_extra_mask: gl.constexpr,
):
    """Load one 4-byte-aligned ``uint32`` bitstream word."""
    if has_extra_mask:
        res = gl.load(
            bs_u32_ptr + word_idx,
            mask=extra_mask,
            other=0,
            eviction_policy="evict_first",
        )
    else:
        res = gl.load(bs_u32_ptr + word_idx, eviction_policy="evict_first")
    return res


@gluon.jit
def gluon_load_bs_pair_u32(bs_u32_ptr, word_idx, split_u32: gl.constexpr = False):
    """Load an 8-byte-aligned pair of consecutive ``uint32`` bitstream words (``.cs`` hint).

    When ``split_u32=True``, emits two separate ``ld.global.cs.u32`` instructions sharing the
    same 64-bit base address (``[$1]`` and ``[$1+4]``). On 4-row-per-warp ``block_m == 4``
    multi-branch GEMV loops, grouping the even loads ahead of the odd loads avoids a
    ``ptxas-blackwell`` pre-RA occupancy cliff (``150 -> 110`` regs on SM12x, 0 spills across
    SM80..SM121) while leaving 2-D linear and 2-row/single-branch kernels on 64-bit ``v2.u32``.
    """
    ptr = bs_u32_ptr + word_idx
    if split_u32:
        we = gl.inline_asm_elementwise(
            asm="ld.global.cs.u32 $0, [$1];",
            constraints="=r,l",
            args=[ptr],
            dtype=gl.uint32,
            is_pure=False,
            pack=1,
        )
        wo = gl.inline_asm_elementwise(
            asm="ld.global.cs.u32 $0, [$1+4];",
            constraints="=r,l",
            args=[ptr],
            dtype=gl.uint32,
            is_pure=False,
            pack=1,
        )
        return we, wo
    return gl.inline_asm_elementwise(
        asm="ld.global.cs.v2.u32 {$0, $1}, [$2];",
        constraints="=r,=r,l",
        args=[ptr],
        dtype=(gl.uint32, gl.uint32),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def gluon_load_x_pair_u32(x_u32_ptr, word_idx):
    """Load an 8-byte-aligned pair of consecutive ``uint32`` activation words (``.ca`` hint)."""
    return gl.inline_asm_elementwise(
        asm="ld.global.ca.v2.u32 {$0, $1}, [$2];",
        constraints="=r,=r,l",
        args=[x_u32_ptr + word_idx],
        dtype=(gl.uint32, gl.uint32),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def gluon_cta_rows_win64(
    row_offsets_ptr,
    row0,
    n,
    count: gl.constexpr,
    uniform_bpb=0,
    has_row_offsets: gl.constexpr = True,
):
    """Return scalar True iff all in-bounds rows in ``[row0, row0 + count)`` fit in ``win64``.

    For ``block_size == 256``, one 64-bit bit-window covers all 4 consecutive V=2 states per lane
    for every rung with ``step_bits <= 6`` (``<= 3.0 bpw``, ``width <= 96``) plus ``step_bits == 8``
    (``4.0 bpw``, ``width == 128`` where ``rel0 == 0`` for every lane). Pure scalar loads from one
    ``row_offsets`` cache line avoid SMEM, CTA barriers, and host readbacks (slice-invariant).
    """
    if has_row_offsets:
        off_prev = gl.load(row_offsets_ptr + gl.minimum(row0, n)).to(gl.int32)
        all_ok = gl.full((), True, gl.int1)
        for i in gl.static_range(count):
            r_idx = row0 + i
            off_next = gl.load(row_offsets_ptr + gl.minimum(r_idx + 1, n)).to(gl.int32)
            rw = off_next - off_prev
            all_ok = all_ok & ((r_idx >= n) | (rw <= 96) | (rw == 128))
            off_prev = off_next
        res = all_ok
    else:
        rw = uniform_bpb.to(gl.int32)
        res = (rw <= 96) | (rw == 128)
    return res


@gluon.jit
def _pack_bs256_half16(first_step, step_bits, wpb, pair_min=0, wrap_lane=0):
    """Pack 4-weight V=2 pair-shuffle metadata into 16 bits: ``rel0|ae<<5|ao<<10|odd<<15``.

    Supports both whole-block layouts (``pair_min=0, wrap_lane=0``, circular wrap to pair 0 at
    lane 0) and 16-lane half-warp split subtiles (subtile 1 starts at ``pair_min=step_bits``
    with wrap pair 0 staged at ``wrap_lane=15``).
    """
    sb0 = (first_step * step_bits).to(gl.uint32)
    wpb_u = gl.maximum(wpb, 1).to(gl.uint32)
    fw0 = sb0 >> 5
    rel0 = sb0 & 31
    odd = fw0 & 1
    fw0_rel = fw0 - (pair_min << 1)
    ae_nowrap = gl.where(odd != 0, (fw0_rel + 1) >> 1, fw0_rel >> 1)
    wraps = (fw0 + 1) >= wpb_u
    ae = gl.where(wraps & (odd != 0), wrap_lane, ae_nowrap)
    ao = fw0_rel >> 1
    return rel0 | (ae << 5) | (ao << 10) | (odd << 15)


@gluon.jit
def gluon_pack_bs256_meta_v2_shfl(
    g_u32,
    step_bits,
    wpb,
    win64: gl.constexpr,
    sub: gl.constexpr = 0,
    is_whole=True,
    scalar_rate: gl.constexpr = False,
):
    """Pack per-row ``block_size == 256`` pair-shuffle metadata into one ``uint32``.

    Shared by 32-lane whole-block GEMV (``sub=0, is_whole=True``) and 16-lane half-warp GEMM
    subtiles (``sub in {0, 1}``). When ``win64=True``, bits ``0..15`` hold group A and bits
    ``16..19`` hold ``step_bits``; when ``win64=False``, bits ``0..15`` hold group A and bits
    ``16..31`` hold group B.
    """
    base_step: gl.constexpr = sub * 64
    g = g_u32.to(gl.uint32) if scalar_rate else g_u32[None, :].to(gl.uint32)
    sb = step_bits.to(gl.uint32) if scalar_rate else step_bits[:, None].to(gl.uint32)
    if (sub == 1) and (not win64):
        pair_min = gl.where(is_whole, sb * 0, sb)
        wrap_lane = gl.where(is_whole, 0, 15).to(gl.uint32)
    else:
        pair_min = 0
        wrap_lane = 0
    lo = _pack_bs256_half16(base_step + g * 4, sb, wpb, pair_min, wrap_lane)
    if win64:
        packed = lo | (sb << 16)
    else:
        hi = _pack_bs256_half16(base_step + g * 4 + 2, sb, wpb, pair_min, wrap_lane)
        packed = lo | (hi << 16)
    return packed[None, :] if scalar_rate else packed


@gluon.jit
def ptx_shfl_decode_v2_8w(
    we,
    wo,
    meta,
    d1,
    mb_x4,
    win64: gl.constexpr,
    half_warp: gl.constexpr = False,
    is_pure: gl.constexpr = False,
):
    """Route even/odd ``bs=256`` bitstream pairs via 2 (``win64``) or 4 shuffles into 8xINT8.

    When ``half_warp=True``, shuffles use 16-lane segments (``0x101F``). On ``win64=False``,
    ``shf.r.wrap.b32`` natively masks ``d1 & 31``, so callers may pass packed per-row ``aux``
    metadata directly as long as ``d1 <= 12`` occupies bits ``0..4`` (bit ``4 == 0``).
    """
    if win64:
        asm: gl.constexpr = _PTX_SHFL16_DECODE_8W_WIN64 if half_warp else _PTX_SHFL_DECODE_8W_WIN64
        return gl.inline_asm_elementwise(
            asm=asm,
            constraints="=&r,=&r,r,r,r,r",
            args=[we, wo, meta, mb_x4],
            dtype=(gl.uint32, gl.uint32),
            is_pure=is_pure,
            pack=1,
        )
    asm4: gl.constexpr = _PTX_SHFL16_DECODE_8W_4SHFL if half_warp else _PTX_SHFL_DECODE_8W_4SHFL
    return gl.inline_asm_elementwise(
        asm=asm4,
        constraints="=&r,=&r,r,r,r,r,r",
        args=[we, wo, meta, d1, mb_x4],
        dtype=(gl.uint32, gl.uint32),
        is_pure=is_pure,
        pack=1,
    )


@gluon.jit
def gluon_pack_block_meta_v2_shfl(
    g_u32,
    step_bits,
    wpb,
    scalar_rate: gl.constexpr = False,
):
    """Pack whole-block circular V=2 metadata (``bs=64/128``) into 26 bits of one ``uint32``.

    Layout: ``rel0[0..4] | fw0_rel[5..9] | fw1_rel[10..14] | d1[15..19] | word_off[20..25]``.
    Every shift and lane-index field sits on a 5-bit boundary so ``shf.r.wrap.b32`` and
    ``shfl.sync.idx.b32`` consume shifted fields directly without ``bfe.u32``.
    """
    g = g_u32.to(gl.uint32) if scalar_rate else g_u32[None, :].to(gl.uint32)
    sb = step_bits if scalar_rate else step_bits[:, None]
    wpb_u = gl.maximum(wpb, 1).to(gl.uint32)
    sb0 = (sb * (g * 2)).to(gl.uint32)
    fw0 = sb0 >> 5
    rel0 = sb0 & 31
    d1 = sb.to(gl.uint32) + gl.zeros_like(rel0)
    word_off = gl.minimum(g, wpb_u - 1)
    fw1 = gl.where(fw0 + 1 < wpb_u, fw0 + 1, 0)
    packed = rel0 | (fw0 << 5) | (fw1 << 10) | (d1 << 15) | (word_off << 20)
    return packed[None, :] if scalar_rate else packed


@gluon.jit
def ptx_shfl_decode_v2_4w_packed(w_lane, packed_meta, mb_x4, shfl_c: gl.constexpr):
    """Unpack 26-bit per-row V=2 metadata, shuffle ``(w0, w1)``, and decode 4xINT8 u32."""
    return gl.inline_asm_elementwise(
        asm=(
            f"{{\n"
            f".reg .u32 w0, w1, fw0, fw1, d1, s0, s1, h0, h1;\n"
            f"shr.u32 fw0, $2, 5;\n"
            f"shr.u32 fw1, $2, 10;\n"
            f"shfl.sync.idx.b32 w0, $1, fw0, {shfl_c}, 0xffffffff;\n"
            f"shfl.sync.idx.b32 w1, $1, fw1, {shfl_c}, 0xffffffff;\n"
            f"shf.r.wrap.b32 s0, w0, w1, $2;\n"
            f"shr.u32 d1, $2, 15;\n"
            f"shf.r.wrap.b32 s1, s0, 0, d1;\n"
            f"and.b32 s0, s0, 0x3ffff;\n"
            f"and.b32 s1, s1, 0x3ffff;\n"
            f"{_PTX_FIX8_PAIR_4W}"
            f"}}\n"
        ),
        constraints="=&r,r,r,r",
        args=[w_lane, packed_meta, mb_x4],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def ptx_dp4a_s32(a_u32, b_u32, c_i32):
    """Accumulate signed 4-way ``int8`` dot product into ``c_i32`` via ``dp4a.s32.s32``."""
    return gl.inline_asm_elementwise(
        asm="dp4a.s32.s32 $0, $1, $2, $3;",
        constraints="=r,r,r,r",
        args=[a_u32, b_u32, c_i32],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


__all__ = [
    "dp4a_signed_byte_sum_i32",
    "gluon_cta_rows_win64",
    "gluon_decode_row_bounds",
    "gluon_load_bs_pair_u32",
    "gluon_load_bs_word",
    "gluon_load_x_pair_u32",
    "gluon_pack_block_meta_v2_shfl",
    "gluon_pack_bs256_meta_v2_shfl",
    "gluon_prep_mb_dp4a",
    "gluon_resolve_slot_base",
    "packed32_dp4a_2states_4w_int8",
    "ptx_dp4a_s32",
    "ptx_shfl_decode_v2_4w_packed",
    "ptx_shfl_decode_v2_8w",
]
