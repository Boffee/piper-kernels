"""Compile coverage for Trellis v4 decode and encode kernels across target families."""

import re
import sys

import pytest
import triton
from _nvidia_resources import compile_with_spill_stores
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels.weights.trellis._triton import decode_int8_kernel

_HIP = pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")


def _assert_decode_compiles_zero_spills(
    target: GPUTarget,
    *,
    tile_steps: int,
    q_u32_aligned: bool,
    has_row_indices: bool = False,
) -> None:
    signature = {
        "bitstreams": "*u8",
        "block_scales": "*u8",
        "qdata": "*i8",
        "row_offsets": "*i32",
        "num_blocks": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "row_start": "i32",
    }
    is_rdna4 = target.backend == "hip" and target.arch in ("gfx1200", "gfx1201")
    use_rdna4_dot4 = is_rdna4
    num_warps = 1 if is_rdna4 else 2
    constexprs: dict[str, object] = {
        "tile_steps": tile_steps,
        "tile_blocks": 4,
        "use_dp4a": target.backend == "cuda",
        "q_u32_aligned": q_u32_aligned,
        "use_rdna4_dot4": use_rdna4_dot4,
        "has_row_indices": has_row_indices,
    }
    if has_row_indices:
        signature["row_indices"] = "*i64"
    else:
        constexprs["row_indices"] = None
    if target.backend == "hip":
        compiled = triton.compile(
            ASTSource(decode_int8_kernel, signature, constexprs=constexprs),
            target=target,
            options={"num_warps": num_warps},
        )
        assert compiled.asm["hsaco"]
        amdgcn = compiled.asm["amdgcn"]
        assert ("v_dot4_i32_i8" in amdgcn) is use_rdna4_dot4
        assert "v_mul_u32_u24" in amdgcn
        if use_rdna4_dot4:
            assert "v_alignbit_b32" in amdgcn
            assert "v_bfe_u32" in amdgcn
            assert "v_perm_b32" in amdgcn
            assert "v_mad_i32_i24" not in amdgcn
        vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None
        assert int(vgpr_spills.group(1)) == 0
        assert priv_size is not None
        assert int(priv_size.group(1)) == 0
        return
    compiled, spills = compile_with_spill_stores(
        ASTSource(decode_int8_kernel, signature, constexprs=constexprs),
        target=target,
        options={"num_warps": num_warps},
    )
    ptx = compiled.asm["ptx"]
    assert ptx
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx
    assert "prmt.b32" in ptx
    assert "shf.r.clamp.b32" in ptx
    assert "bfe.u32" in ptx
    assert spills == 0


@pytest.mark.parametrize(
    "has_row_indices",
    [
        pytest.param(False, id="contiguous"),
        pytest.param(True, id="row-indices"),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[GPUTarget("cuda", architecture, 32) for architecture in (80, 120)],
        pytest.param(GPUTarget("hip", "gfx1201", 32), marks=_HIP),
    ],
    ids=lambda target: f"{target.backend}-{target.arch}",
)
def test_decode_kernel_compiles(
    target: GPUTarget,
    has_row_indices: bool,
) -> None:
    _assert_decode_compiles_zero_spills(
        target,
        tile_steps=256,
        q_u32_aligned=True,
        has_row_indices=has_row_indices,
    )


@pytest.mark.parametrize(
    ("target", "tile_steps", "q_u32_aligned"),
    [
        pytest.param(GPUTarget("cuda", 120, 32), 16, True, id="sm120-t16-aligned"),
        pytest.param(GPUTarget("cuda", 120, 32), 64, True, id="sm120-t64-aligned"),
        pytest.param(GPUTarget("cuda", 120, 32), 64, False, id="sm120-t64-q-unaligned"),
        pytest.param(GPUTarget("cuda", 120, 32), 128, True, id="sm120-t128-aligned"),
        pytest.param(GPUTarget("cuda", 120, 32), 256, False, id="sm120-t256-q-unaligned"),
        pytest.param(
            GPUTarget("hip", "gfx1201", 32), 256, True, marks=_HIP, id="gfx1201-t256-aligned"
        ),
        pytest.param(
            GPUTarget("hip", "gfx1201", 32), 256, False, marks=_HIP, id="gfx1201-t256-q-unaligned"
        ),
    ],
)
def test_decode_kernel_variant_paths_compile(
    target: GPUTarget,
    tile_steps: int,
    q_u32_aligned: bool,
) -> None:
    _assert_decode_compiles_zero_spills(
        target,
        tile_steps=tile_steps,
        q_u32_aligned=q_u32_aligned,
    )


_NVIDIA_SM80_TARGETS = [GPUTarget("cuda", architecture, 32) for architecture in (80, 86, 89, 120)]


@pytest.mark.parametrize("target", _NVIDIA_SM80_TARGETS, ids=lambda target: f"cuda-{target.arch}")
def test_encoder_triton_kernels_compile(target: GPUTarget) -> None:
    from piper_kernels.weights.trellis import _encoder  # noqa: PLC0415
    from piper_kernels.weights.trellis._nvidia import gluon_forward  # noqa: PLC0415

    sources = [
        (
            ASTSource(
                _encoder._estimate_block_scales_kernel,
                {
                    "w_ptr": "*fp32",
                    "out_scale_ptr": "*fp32",
                    "out_cap_amax_ptr": "*fp32",
                    "num_blocks": "i32",
                    "blocks_per_row": "i32",
                    "c_q_ptr": "*fp32",
                },
                constexprs={"block_size": 256},
            ),
            {"num_warps": 4},
        ),
        (
            ASTSource(
                _encoder._score_row_multipliers_kernel,
                {
                    "w_ptr": "*fp32",
                    "sc_ptr": "*fp32",
                    "eff_s_ptr": "*fp32",
                    "out_err_ptr": "*fp32",
                    "num_blocks": "i32",
                    "blocks_per_row": "i32",
                    "c_q_ptr": "*fp32",
                },
                constexprs={"block_size": 256, "num_mults": 29},
            ),
            {"num_warps": 4},
        ),
        (
            ASTSource(
                _encoder._refit_block_scale_kernel,
                {
                    "w_ptr": "*fp32",
                    "states_ptr": "*i64",
                    "p2_ptr": "*fp32",
                    "base_codes_ptr": "*u8",
                    "out_codes_ptr": "*u8",
                    "w_orig_ptr": "*fp32",
                    "delta_out_ptr": "*fp32",
                    "num_blocks": "i32",
                    "w_orig_row_stride": "i64",
                },
                constexprs={"num_steps": 128, "radius": 8, "write_delta": True},
            ),
            {"num_warps": 4, "enable_fp_fusion": False},
        ),
        (
            ASTSource(
                _encoder._pack_states_kernel,
                {
                    "states_ptr": "*i64",
                    "dst_ptr": "*u8",
                    "dst_row_byte_starts_ptr": "*i64",
                    "num_blocks": "i32",
                    "block_byte_offset": "i64",
                    "blocks_per_row": "i32",
                },
                constexprs={
                    "num_steps": 128,
                    "step_bits": 9,
                    "code_bytes": 144,
                    "block_bytes_pow2": 256,
                },
            ),
            {"num_warps": 4},
        ),
        (
            ASTSource(
                gluon_forward._bucket_hist_kernel,
                {"scale_codes_ptr": "*u8", "counts_ptr": "*i32", "n": "i32"},
                constexprs={"block": 1024},
            ),
            {"num_warps": 4},
        ),
        (
            ASTSource(
                gluon_forward._bucket_plan_kernel,
                {
                    "counts_ptr": "*i32",
                    "bin_slot_base_ptr": "*i32",
                    "bin_cursor_ptr": "*i32",
                    "active_ctas_ptr": "*i32",
                },
                constexprs={"rows_per_cta": 24},
            ),
            {"num_warps": 2},
        ),
        (
            ASTSource(
                gluon_forward._bucket_scatter_kernel,
                {
                    "scale_codes_ptr": "*u8",
                    "counts_ptr": "*i32",
                    "bin_slot_base_ptr": "*i32",
                    "bin_cursor_ptr": "*i32",
                    "slot_to_row_ptr": "*i32",
                    "row_to_slot_ptr": "*i32",
                    "mb_cta_ptr": "*i32",
                    "n": "i32",
                },
                constexprs={"rows_per_cta": 24, "block": 256},
            ),
            {"num_warps": 4},
        ),
        (
            ASTSource(
                gluon_forward._pack_w_pairs_kernel,
                {
                    "w_u32_ptr": "*u32",
                    "slot_to_row_ptr": "*i32",
                    "active_ctas_ptr": "*i32",
                    "w0_packed_ptr": "*u32",
                    "w1_packed_ptr": "*u32",
                    "batch_pairs": "i32",
                    "length": "i32",
                    "slot_offset": "i32",
                },
                constexprs={"pairs_per_cta": 12, "block_p": 128},
            ),
            {"num_warps": 4},
        ),
    ]
    for source, options in sources:
        compiled, spills = compile_with_spill_stores(source, target=target, options=options)
        assert compiled.asm["ptx"]
        assert spills == 0
