"""RDNA4 1-stage Gluon LDS W8A8 WMMA kernel and offline compiler for ConvRot Trellis linear."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import GluonASTSource
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import rdna4

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget, rdna4_int8_accumulator_seed
from piper_kernels.trellis._layout import (
    CODE_OFFSET,
    LCG_INCREMENT,
    LCG_MULTIPLIER,
    UE4M4_BIAS,
    TrellisLayout,
)

from .policy import Rdna4GluonW8A8Schedule, select_gluon_w8a8_schedule

if LCG_INCREMENT != 0 or LCG_MULTIPLIER != 0x009E3779 or CODE_OFFSET != 510:
    raise AssertionError(
        f"AMD Gluon u24/sad_u8 WMMA kernel hardcodes A=0x009E3779, B=0, offset=510; "
        f"got A={LCG_MULTIPLIER:#x}, B={LCG_INCREMENT}, offset={CODE_OFFSET}"
    )

_UE4M4_EXP_OFFSET = gl.constexpr((127 - UE4M4_BIAS) << 23)


@gluon.jit
def _decode_ue4m4(code):
    """Decode unsigned E4M4 (bias 15) scale bytes into exact finite FP32 multipliers."""
    c = code.to(gl.uint32)
    bits = (c << 19) + _UE4M4_EXP_OFFSET
    val = bits.to(gl.float32, bitcast=True)
    return gl.where(c == 0, 0.0, val)


@gluon.jit
def _decode_4_and_pack_u32_fast(w0, w1, rel0, d1, d2, d3, b_sc):
    """Extract 4 LE states from ``(w0, w1)``, decode, round/clamp INT8, and pack into u32."""
    packed, _, _, _ = gl.inline_asm_elementwise(
        asm="""
        v_alignbit_b32 $0, $5, $4, $6;
        v_bfe_u32 $1, $0, $7, 16;
        v_bfe_u32 $2, $0, $8, 16;
        v_bfe_u32 $3, $0, $9, 16;
        v_and_b32 $0, 0xffff, $0;
        v_mul_u32_u24 $0, 0x9e3779, $0;
        v_mul_u32_u24 $1, 0x9e3779, $1;
        v_mul_u32_u24 $2, 0x9e3779, $2;
        v_mul_u32_u24 $3, 0x9e3779, $3;
        v_sad_u8 $0, $0, 0, -510;
        v_sad_u8 $1, $1, 0, -510;
        v_sad_u8 $2, $2, 0, -510;
        v_sad_u8 $3, $3, 0, -510;
        v_cvt_f32_i32 $0, $0;
        v_cvt_f32_i32 $1, $1;
        v_cvt_f32_i32 $2, $2;
        v_cvt_f32_i32 $3, $3;
        v_mul_f32 $0, $0, $10;
        v_mul_f32 $1, $1, $10;
        v_mul_f32 $2, $2, $10;
        v_mul_f32 $3, $3, $10;
        v_rndne_f32 $0, $0;
        v_rndne_f32 $1, $1;
        v_rndne_f32 $2, $2;
        v_rndne_f32 $3, $3;
        v_max_f32 $0, 0xc2fe0000, $0;
        v_max_f32 $1, 0xc2fe0000, $1;
        v_max_f32 $2, 0xc2fe0000, $2;
        v_max_f32 $3, 0xc2fe0000, $3;
        v_min_f32 $0, 0x42fe0000, $0;
        v_min_f32 $1, 0x42fe0000, $1;
        v_min_f32 $2, 0x42fe0000, $2;
        v_min_f32 $3, 0x42fe0000, $3;
        v_cvt_i32_f32 $0, $0;
        v_cvt_i32_f32 $1, $1;
        v_cvt_i32_f32 $2, $2;
        v_cvt_i32_f32 $3, $3;
        v_perm_b32 $0, $1, $0, 0x00000400;
        v_perm_b32 $2, $3, $2, 0x00000400;
        v_perm_b32 $0, $2, $0, 0x05040100;
        """,
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v,v",
        args=[w0, w1, rel0, d1, d2, d3, b_sc],
        dtype=(gl.uint32, gl.int32, gl.int32, gl.int32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def _decode_4_and_pack_u32_wide(st0, st1, st2, st3, b_sc):
    """Decode 4 already-extracted 16-bit states, round/clamp INT8, and pack into u32."""
    packed, _, _, _ = gl.inline_asm_elementwise(
        asm="""
        v_mul_u32_u24 $0, 0x9e3779, $4;
        v_mul_u32_u24 $1, 0x9e3779, $5;
        v_mul_u32_u24 $2, 0x9e3779, $6;
        v_mul_u32_u24 $3, 0x9e3779, $7;
        v_sad_u8 $0, $0, 0, -510;
        v_sad_u8 $1, $1, 0, -510;
        v_sad_u8 $2, $2, 0, -510;
        v_sad_u8 $3, $3, 0, -510;
        v_cvt_f32_i32 $0, $0;
        v_cvt_f32_i32 $1, $1;
        v_cvt_f32_i32 $2, $2;
        v_cvt_f32_i32 $3, $3;
        v_mul_f32 $0, $0, $8;
        v_mul_f32 $1, $1, $8;
        v_mul_f32 $2, $2, $8;
        v_mul_f32 $3, $3, $8;
        v_rndne_f32 $0, $0;
        v_rndne_f32 $1, $1;
        v_rndne_f32 $2, $2;
        v_rndne_f32 $3, $3;
        v_max_f32 $0, 0xc2fe0000, $0;
        v_max_f32 $1, 0xc2fe0000, $1;
        v_max_f32 $2, 0xc2fe0000, $2;
        v_max_f32 $3, 0xc2fe0000, $3;
        v_min_f32 $0, 0x42fe0000, $0;
        v_min_f32 $1, 0x42fe0000, $1;
        v_min_f32 $2, 0x42fe0000, $2;
        v_min_f32 $3, 0x42fe0000, $3;
        v_cvt_i32_f32 $0, $0;
        v_cvt_i32_f32 $1, $1;
        v_cvt_i32_f32 $2, $2;
        v_cvt_i32_f32 $3, $3;
        v_perm_b32 $0, $1, $0, 0x00000400;
        v_perm_b32 $2, $3, $2, 0x00000400;
        v_perm_b32 $0, $2, $0, 0x05040100;
        """,
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v",
        args=[st0, st1, st2, st3, b_sc],
        dtype=(gl.uint32, gl.int32, gl.int32, gl.int32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def _align16_u32(hi, lo, sh):
    """Extract low 16 bits starting at bit ``sh`` across little-endian ``(hi, lo)``."""
    return gl.inline_asm_elementwise(
        asm="v_alignbit_b32 $0, $1, $2, $3;\n\tv_and_b32 $0, 0xffff, $0;",
        constraints="=&v,v,v,v",
        args=[hi, lo, sh],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit(
    do_not_specialize=[
        "m",
        "n",
        "k",
        "blocks_per_row",
        "bytes_per_block",
        "step_bits",
        "num_wide_steps",
        "full_words",
    ]
)
def trellis_gluon_w8a8_kernel(
    a_ptr,
    a_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    m,
    n,
    k,
    blocks_per_row,
    bytes_per_block,
    step_bits,
    num_wide_steps,
    full_words,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    warps_m: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    block_size: gl.constexpr,
    has_bias: gl.constexpr,
    needs_w2: gl.constexpr,
    accumulator_seed: gl.constexpr,
):
    """Decode Trellis blocks on the fly into 1-stage LDS and accumulate INT8 WMMAs."""
    pid_n = gl.program_id(0)
    pid_m = gl.program_id(1)
    sub_tiles: gl.constexpr = block_size // 64
    words_per_block = bytes_per_block >> 2

    if num_warps_cfg == 8:
        warp_bases: gl.constexpr = [[1, 0], [0, 1], [0, 2]]
    elif warps_m == 1:
        warp_bases: gl.constexpr = [[0, 1], [0, 2]]
    else:
        warp_bases: gl.constexpr = [[1, 0], [0, 1]]

    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=2, transposed=True, warp_bases=warp_bases
    )
    a_dot_layout: gl.constexpr = gl.DotOperandLayout(0, wmma_layout, k_width=8)
    b_dot_layout: gl.constexpr = gl.DotOperandLayout(1, wmma_layout, k_width=8)

    smem_a_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=8, per_phase=2, max_phase=8, order=[1, 0]
    )
    smem_b_i8_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=16, per_phase=1, max_phase=4, order=[1, 0]
    )
    smem_b_u32_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=4, per_phase=1, max_phase=4, order=[1, 0]
    )

    smem_a = gl.allocate_shared_memory(gl.int8, [block_m, 64], smem_a_layout)
    smem_b = gl.allocate_shared_memory(gl.int8, [block_n, 64], smem_b_i8_layout)
    smem_b_u32 = smem_b.reinterpret(gl.uint32, [block_n, 16], smem_b_u32_layout)

    a_load_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps_cfg, 1], [1, 0])
    b_dec_layout: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [num_warps_cfg, 1], [1, 0])

    rm_a = pid_m * block_m + gl.arange(0, block_m, layout=gl.SliceLayout(1, a_load_layout))
    rk_a = gl.arange(0, 64, layout=gl.SliceLayout(0, a_load_layout))
    rm_a_safe = gl.minimum(rm_a, m - 1)
    a_row_base = rm_a_safe[:, None] * k + rk_a[None, :]

    rn_b = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(1, b_dec_layout))
    rn_b_safe = gl.minimum(rn_b, n - 1)
    g16 = gl.arange(0, 16, layout=gl.SliceLayout(0, b_dec_layout))

    bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32))
    row_words = blocks_per_row * words_per_block
    row_word_base = rn_b_safe * row_words
    row_bscale_base = rn_b_safe * blocks_per_row

    zero_b = gl.zeros([block_n, 16], gl.uint32, layout=b_dec_layout)
    acc = gl.full([block_m, block_n], accumulator_seed, gl.int32, layout=wmma_layout)

    for blk in range(blocks_per_row):
        b_sc_u8 = gl.load(
            b_scale_ptr
            + (row_bscale_base + blk)[:, None]
            + gl.zeros([1, 16], gl.int32, layout=b_dec_layout)
        )
        b_sc = _decode_ue4m4(b_sc_u8)
        blk_word_base = (row_word_base + blk * words_per_block)[:, None]
        k_blk = blk * block_size

        # Dynamic loop avoids unrolling the Trellis block and exhausting VGPRs.
        for sub in range(sub_tiles):
            s0 = (sub * 64) + g16 * 4
            sbit0 = step_bits * s0 + ((s0 + 1) * num_wide_steps) // block_size
            sbit1 = step_bits * (s0 + 1) + ((s0 + 2) * num_wide_steps) // block_size
            sbit2 = step_bits * (s0 + 2) + ((s0 + 3) * num_wide_steps) // block_size
            sbit3 = step_bits * (s0 + 3) + ((s0 + 4) * num_wide_steps) // block_size
            first_word = sbit0 >> 5
            bit_bias = -(first_word << 5)
            rel0 = (sbit0 + bit_bias).to(gl.uint32)[None, :] + zero_b

            w_idx = blk_word_base + first_word[None, :]
            w0 = gl.load(bs_u32_ptr + w_idx, eviction_policy="evict_first")
            w1 = gl.load(bs_u32_ptr + w_idx + 1, eviction_policy="evict_first")
            if not needs_w2:
                d1 = (sbit1 - sbit0).to(gl.uint32)[None, :] + zero_b
                d2 = (sbit2 - sbit0).to(gl.uint32)[None, :] + zero_b
                d3 = (sbit3 - sbit0).to(gl.uint32)[None, :] + zero_b
                packed = _decode_4_and_pack_u32_fast(w0, w1, rel0, d1, d2, d3, b_sc)
            else:
                w2 = gl.load(
                    bs_u32_ptr + w_idx + 2,
                    mask=(w_idx + 2) < full_words,
                    other=0,
                    eviction_policy="evict_first",
                )
                rel1 = (sbit1 + bit_bias).to(gl.uint32)[None, :] + zero_b
                rel2 = (sbit2 + bit_bias).to(gl.uint32)[None, :] + zero_b
                rel3 = (sbit3 + bit_bias).to(gl.uint32)[None, :] + zero_b
                st0 = _align16_u32(w1, w0, rel0)
                st1 = _align16_u32(
                    gl.where(rel1 < 32, w1, w2), gl.where(rel1 < 32, w0, w1), rel1 & 31
                )
                st2 = _align16_u32(
                    gl.where(rel2 < 32, w1, w2), gl.where(rel2 < 32, w0, w1), rel2 & 31
                )
                st3 = _align16_u32(
                    gl.where(rel3 < 32, w1, w2), gl.where(rel3 < 32, w0, w1), rel3 & 31
                )
                packed = _decode_4_and_pack_u32_wide(st0, st1, st2, st3, b_sc)

            a_val = gl.load(a_ptr + a_row_base + (k_blk + sub * 64))
            smem_a.store(a_val)
            smem_b_u32.store(packed)
            gl.barrier()

            a_frag = smem_a.load(a_dot_layout)
            b_frag = smem_b.permute((1, 0)).load(b_dot_layout)
            acc = rdna4.wmma(a_frag, b_frag, acc)
            gl.barrier()

    rm_out = pid_m * block_m + gl.arange(0, block_m, layout=gl.SliceLayout(1, wmma_layout))
    rn_out = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(0, wmma_layout))
    m_mask = rm_out < m
    n_mask = rn_out < n

    a_sc = gl.load(a_scale_ptr + rm_out, mask=m_mask, other=0.0)
    r_sc = gl.load(r_scale_ptr + rn_out, mask=n_mask, other=0.0)
    row_scaled = (acc - accumulator_seed).to(gl.float32) * a_sc[:, None]
    if has_bias:
        bias = gl.load(bias_ptr + rn_out, mask=n_mask, other=0.0).to(gl.float32)
        out = row_scaled * r_sc[None, :] + bias[None, :]
    else:
        out = row_scaled * r_sc[None, :]
    gl.store(
        out_ptr + rm_out[:, None] * n + rn_out[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def try_launch_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_widths: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    block_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Launch the RDNA4 Gluon LDS W8A8 WMMA kernel when eligible; return False for fallback."""
    if (
        row_widths is not None
        or bitstreams.ndim != 3
        or input_qdata.ndim != 2
        or output.ndim != 2
        or input_qdata.dtype != torch.int8
        or input_scale.dtype != torch.float32
        or bitstreams.dtype != torch.uint8
        or block_scales.dtype != torch.uint8
        or scale.dtype != torch.float32
        or not input_qdata.is_contiguous()
        or not input_scale.is_contiguous()
        or not bitstreams.is_contiguous()
        or not block_scales.is_contiguous()
        or not scale.is_contiguous()
        or not output.is_contiguous()
        or bitstreams.data_ptr() % 4 != 0
    ):
        return False

    m, k = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    if (
        bitstreams.shape[:2] != (n, blocks_per_row)
        or output.shape != (m, n)
        or input_scale.numel() != m
        or scale.numel() != n
        or (bias is not None and (bias.ndim != 1 or bias.shape[0] != n or not bias.is_contiguous()))
    ):
        return False

    bytes_per_block = bitstreams.shape[2]
    schedule = select_gluon_w8a8_schedule(
        target,
        m,
        out_features=n,
        in_features=k,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        variable_rows=False,
    )
    if schedule is None:
        return False

    layout = TrellisLayout.from_storage(block_size, bytes_per_block)
    needs_w2 = layout.block_bits > 5 * layout.block_size
    m_tiles = triton.cdiv(m, schedule.block_m)
    n_tiles = triton.cdiv(n, schedule.block_n)
    accumulator_seed = rdna4_int8_accumulator_seed(target, k, m_tiles * n_tiles)

    with device_context(input_qdata.device):
        trellis_gluon_w8a8_kernel[(n_tiles, m_tiles)](
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            bias if bias is not None else output,
            output,
            m,
            n,
            k,
            blocks_per_row,
            layout.bytes_per_block,
            layout.step_bits,
            layout.num_wide_steps,
            bitstreams.numel() >> 2,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            warps_m=schedule.warps_m,
            num_warps_cfg=schedule.num_warps,
            block_size=block_size,
            has_bias=bias is not None,
            needs_w2=needs_w2,
            accumulator_seed=accumulator_seed,
            **lds_only_fence_options(True),
            num_warps=schedule.num_warps,
        )
    return True


def compile_gluon_w8a8(
    target: GPUTarget,
    *,
    schedule: Rdna4GluonW8A8Schedule,
    out_features: int,
    input_features: int,
    block_size: int,
    layout: TrellisLayout,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    rows: int,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 Gluon LDS W8A8 WMMA kernel offline for ``target``."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    needs_w2 = layout.block_bits > 5 * layout.block_size
    accel = AcceleratorTarget.from_compiler_target(target)
    output_tiles = triton.cdiv(rows, schedule.block_m) * triton.cdiv(out_features, schedule.block_n)
    accumulator_seed = rdna4_int8_accumulator_seed(accel, input_features, output_tiles)
    signature: dict[str, str] = {
        "a_ptr": "*i8",
        "a_scale_ptr": "*fp32",
        "bs_ptr": "*u8",
        "b_scale_ptr": "*u8",
        "r_scale_ptr": "*fp32",
        "bias_ptr": bias_ty,
        "out_ptr": out_ty,
        "m": "i32",
        "n": "i32",
        "k": "i32",
        "blocks_per_row": "i32",
        "bytes_per_block": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "full_words": "i32",
    }
    constexprs: dict[str, object] = {
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "warps_m": schedule.warps_m,
        "num_warps_cfg": schedule.num_warps,
        "block_size": block_size,
        "has_bias": bias_dtype is not None,
        "needs_w2": needs_w2,
        "accumulator_seed": accumulator_seed,
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(7)}
    options: dict[str, object] = {"num_warps": schedule.num_warps, **lds_only_fence_options(True)}
    return compile_fn(
        GluonASTSource(
            trellis_gluon_w8a8_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        options,
    )


__all__ = [
    "compile_gluon_w8a8",
    "trellis_gluon_w8a8_kernel",
    "try_launch_w8a8",
]
