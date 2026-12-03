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
    variable_rows: bool,
    exact_pow2: bool,
    has_tail_bytes: bool,
    ptr_aligned: bool,
    q_u32_aligned: bool,
    has_row_indices: bool = False,
) -> None:
    signature = {
        "bitstreams": "*u8",
        "block_scales": "*u8",
        "qdata": "*i8",
        "num_blocks": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "block_size": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "bytes_per_block": "i32",
        "row_start": "i32",
    }
    is_rdna4 = target.backend == "hip" and target.arch in ("gfx1200", "gfx1201")
    use_sad_u8 = is_rdna4
    num_warps = 1 if is_rdna4 else 2
    constexprs: dict[str, object] = {
        "tile_steps": tile_steps,
        "tile_blocks": 4,
        "variable_rows": variable_rows,
        "exact_pow2": exact_pow2,
        "use_dp4a": target.backend == "cuda",
        "has_tail_bytes": has_tail_bytes,
        "ptr_aligned": ptr_aligned,
        "q_u32_aligned": q_u32_aligned,
        "use_sad_u8": use_sad_u8,
        "has_row_indices": has_row_indices,
    }
    if variable_rows:
        signature["row_offsets"] = "*i32"
    else:
        constexprs["row_offsets"] = None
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
        assert ("v_sad_u8" in amdgcn) is use_sad_u8
        assert "v_mul_u32_u24" in amdgcn
        if use_sad_u8:
            assert "v_alignbit_b32" in amdgcn
            assert "v_bfe_u32" in amdgcn
            if q_u32_aligned:
                assert "v_mad_i32_i24" in amdgcn
                assert "v_perm_b32" in amdgcn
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
    assert "dp4a.s32.u32" in ptx
    assert "shf.r.clamp.b32" in ptx
    assert "bfe.u32" in ptx
    assert spills == 0


@pytest.mark.parametrize(
    ("variable_rows", "exact_pow2", "has_row_indices"),
    [
        pytest.param(False, True, False, id="uniform-pow2"),
        pytest.param(True, False, False, id="var-nonpow2"),
        pytest.param(True, False, True, id="var-row-indices"),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[GPUTarget("cuda", architecture, 32) for architecture in (70, 75, 80, 120)],
        pytest.param(GPUTarget("hip", "gfx942", 64), marks=_HIP),
        pytest.param(GPUTarget("hip", "gfx1201", 32), marks=_HIP),
    ],
    ids=lambda target: f"{target.backend}-{target.arch}",
)
def test_decode_kernel_compiles(
    target: GPUTarget,
    variable_rows: bool,
    exact_pow2: bool,
    has_row_indices: bool,
) -> None:
    _assert_decode_compiles_zero_spills(
        target,
        tile_steps=256,
        variable_rows=variable_rows,
        exact_pow2=exact_pow2,
        has_tail_bytes=variable_rows,
        ptr_aligned=True,
        q_u32_aligned=True,
        has_row_indices=has_row_indices,
    )


@pytest.mark.parametrize(
    (
        "target",
        "tile_steps",
        "variable_rows",
        "exact_pow2",
        "has_tail_bytes",
        "ptr_aligned",
        "q_u32_aligned",
    ),
    [
        pytest.param(
            GPUTarget("cuda", 120, 32),
            64,
            False,
            True,
            False,
            True,
            True,
            id="sm120-t64-u-pow2",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            64,
            True,
            False,
            True,
            True,
            False,
            id="sm120-t64-var-nonpow2-q-unaligned",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            128,
            False,
            False,
            False,
            True,
            True,
            id="sm120-t128-u-nonpow2",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            256,
            True,
            False,
            True,
            False,
            True,
            id="sm120-t256-var-ptr-unaligned",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            256,
            True,
            False,
            True,
            True,
            False,
            id="sm120-t256-var-q-unaligned",
        ),
        pytest.param(
            GPUTarget("hip", "gfx942", 64),
            256,
            False,
            True,
            False,
            True,
            True,
            marks=_HIP,
            id="gfx942-t256-u-pow2",
        ),
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            256,
            False,
            True,
            False,
            True,
            True,
            marks=_HIP,
            id="gfx1201-t256-u-pow2-aligned",
        ),
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            256,
            True,
            False,
            True,
            False,
            False,
            marks=_HIP,
            id="gfx1201-t256-var-unaligned",
        ),
    ],
)
def test_decode_kernel_variant_paths_compile(
    target: GPUTarget,
    tile_steps: int,
    variable_rows: bool,
    exact_pow2: bool,
    has_tail_bytes: bool,
    ptr_aligned: bool,
    q_u32_aligned: bool,
) -> None:
    _assert_decode_compiles_zero_spills(
        target,
        tile_steps=tile_steps,
        variable_rows=variable_rows,
        exact_pow2=exact_pow2,
        has_tail_bytes=has_tail_bytes,
        ptr_aligned=ptr_aligned,
        q_u32_aligned=q_u32_aligned,
    )


_NVIDIA_SM80_TARGETS = [GPUTarget("cuda", architecture, 32) for architecture in (80, 86, 89, 120)]


@pytest.mark.parametrize("target", _NVIDIA_SM80_TARGETS, ids=lambda target: f"cuda-{target.arch}")
def test_encoder_triton_kernels_compile(target: GPUTarget) -> None:
    from piper_kernels.weights.trellis import _encoder  # noqa: PLC0415

    sources = [
        (
            ASTSource(
                _encoder._estimate_block_scales_kernel,
                {
                    "w_ptr": "*fp32",
                    "out_scale_ptr": "*fp32",
                    "out_cap_amax_ptr": "*fp32",
                    "num_blocks": "i32",
                    "c_q": "fp32",
                },
                constexprs={"block_size": 256, "tile_t": 256},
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
                    "c_q": "fp32",
                },
                constexprs={"block_size": 256, "tile_t": 256, "num_mults": 29},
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
                    "window_codes_ptr": "*u8",
                    "out_idx_ptr": "*i32",
                    "num_blocks": "i32",
                },
                constexprs={"num_steps": 128, "tile_steps": 128, "num_cands": 17},
            ),
            {"num_warps": 4, "enable_fp_fusion": False},
        ),
    ]
    for source, options in sources:
        compiled, spills = compile_with_spill_stores(source, target=target, options=options)
        assert compiled.asm["ptx"]
        assert spills == 0
