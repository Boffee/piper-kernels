"""Compile coverage for Trellis v4 decode and encode kernels across target families."""

import pytest
from _compile_matrix import arch_covering_params
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels.weights.trellis._decode.kernels import (
    trellis_decode_int8_kernel,
    trellis_decode_slots_int8_kernel,
)
from piper_kernels.weights.trellis._encoder._nvidia._compile import (
    viterbi_csr_compile_source,
    viterbi_forward_compile_source,
    viterbi_utility_compile_sources,
)
from piper_kernels.weights.trellis._encoder.kernels import (
    trellis_encode_estimate_scales_kernel,
    trellis_encode_pack_states_kernel,
    trellis_encode_refit_scale_kernel,
    trellis_encode_refit_scale_schur_kernel,
    trellis_encode_score_multipliers_kernel,
)

_ROW_OFFSET_MODES = (
    pytest.param(True, id="variable"),
    pytest.param(False, id="uniform"),
)
_DECODE_TARGETS = (
    *[cuda_target(architecture) for architecture in (80, 120)],
    pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP),
)


def _decode_compile_args(
    target: GPUTarget,
    *,
    tile_steps: int,
    q_u32_aligned: bool,
    has_row_offsets: bool,
) -> tuple[dict[str, str], dict[str, object], bool]:
    is_rdna4 = target.backend == "hip" and target.arch in ("gfx1200", "gfx1201")
    signature: dict[str, str] = {
        "bitstreams": "*u8",
        "block_scales": "*u8",
        "qdata": "*i8",
        "num_blocks": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "row_start": "i64",
        "uniform_bpb": "i32",
    }
    constexprs: dict[str, object] = {
        "tile_steps": tile_steps,
        "tile_blocks": 4,
        "use_dp4a": target.backend == "cuda",
        "q_u32_aligned": q_u32_aligned,
        "use_rdna4_dot4": is_rdna4,
        "has_row_offsets": has_row_offsets,
    }
    if has_row_offsets:
        signature["row_offsets"] = "*i32"
    else:
        constexprs["row_offsets"] = None
    return signature, constexprs, is_rdna4


def _assert_decode_compiles_zero_spills(
    target: GPUTarget,
    *,
    tile_steps: int,
    q_u32_aligned: bool,
    has_row_indices: bool = False,
    has_row_offsets: bool = True,
) -> None:
    signature, constexprs, is_rdna4 = _decode_compile_args(
        target,
        tile_steps=tile_steps,
        q_u32_aligned=q_u32_aligned,
        has_row_offsets=has_row_offsets,
    )
    constexprs["has_row_indices"] = has_row_indices
    if has_row_indices:
        signature["row_indices"] = "*i64"
    else:
        constexprs["row_indices"] = None
    source = ASTSource(trellis_decode_int8_kernel, signature, constexprs=constexprs)
    compiled = compile_and_assert_zero_spills(source, target, {"num_warps": 1 if is_rdna4 else 2})
    if target.backend == "hip":
        amdgcn = compiled.asm["amdgcn"]
        assert ("v_dot4_i32_i8" in amdgcn) is is_rdna4
        assert "v_mul_u32_u24" in amdgcn
        if is_rdna4:
            assert "v_alignbit_b32" in amdgcn
            assert "v_bfe_u32" in amdgcn
            assert "v_perm_b32" in amdgcn
            assert "v_mad_i32_i24" not in amdgcn
        return
    ptx = compiled.asm["ptx"]
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx
    assert "prmt.b32" in ptx
    assert "shf.r.clamp.b32" in ptx
    assert "bfe.u32" in ptx


@pytest.mark.parametrize(
    ("target", "has_row_indices", "has_row_offsets"),
    [
        *(
            pytest.param(
                target,
                has_ri,
                has_ro,
                marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
                id=(
                    f"{target.backend}-{target.arch}-"
                    f"{'ri' if has_ri else 'contig'}-{'var' if has_ro else 'unif'}"
                ),
            )
            for target in (cuda_target(120), hip_target("gfx1201"))
            for has_ri in (False, True)
            for has_ro in (True, False)
        ),
        pytest.param(cuda_target(80), True, False, id="cuda-80-ri-unif"),
    ],
)
def test_decode_kernel_compiles(
    target: GPUTarget,
    has_row_indices: bool,
    has_row_offsets: bool,
) -> None:
    _assert_decode_compiles_zero_spills(
        target,
        tile_steps=256,
        q_u32_aligned=True,
        has_row_indices=has_row_indices,
        has_row_offsets=has_row_offsets,
    )


@pytest.mark.parametrize(
    ("target", "has_row_offsets"),
    [
        pytest.param(cuda_target(120), True, id="cuda-120-variable"),
        pytest.param(cuda_target(120), False, id="cuda-120-uniform"),
        pytest.param(
            hip_target("gfx1201"), True, marks=REQUIRES_LINUX_HIP, id="hip-gfx1201-variable"
        ),
        pytest.param(
            hip_target("gfx1201"), False, marks=REQUIRES_LINUX_HIP, id="hip-gfx1201-uniform"
        ),
        pytest.param(cuda_target(80), True, id="cuda-80-variable"),
    ],
)
def test_decode_slots_kernel_compiles_zero_spills(
    target: GPUTarget,
    has_row_offsets: bool,
) -> None:
    signature, constexprs, is_rdna4 = _decode_compile_args(
        target, tile_steps=256, q_u32_aligned=True, has_row_offsets=has_row_offsets
    )
    signature.update(
        {
            "active_counts_ptr": "*i32",
            "rows_per_slot": "i32",
            "row_offsets_stride": "i64",
            "slot_byte_stride": "i64",
        }
    )
    constexprs["filter_active"] = True
    if has_row_offsets:
        signature["slot_offsets_ptr"] = "*i64"
    else:
        constexprs["slot_offsets_ptr"] = None
    source = ASTSource(trellis_decode_slots_int8_kernel, signature, constexprs=constexprs)
    compile_and_assert_zero_spills(source, target, {"num_warps": 1 if is_rdna4 else 2})


@pytest.mark.parametrize(
    ("target", "tile_steps", "q_u32_aligned"),
    [
        pytest.param(cuda_target(120), 16, True, id="sm120-t16-aligned"),
        pytest.param(cuda_target(120), 64, True, id="sm120-t64-aligned"),
        pytest.param(cuda_target(120), 64, False, id="sm120-t64-q-unaligned"),
        pytest.param(cuda_target(120), 128, True, id="sm120-t128-aligned"),
        pytest.param(cuda_target(120), 256, False, id="sm120-t256-q-unaligned"),
        pytest.param(
            hip_target("gfx1201"), 256, True, marks=REQUIRES_LINUX_HIP, id="gfx1201-t256-aligned"
        ),
        pytest.param(
            hip_target("gfx1201"),
            256,
            False,
            marks=REQUIRES_LINUX_HIP,
            id="gfx1201-t256-q-unaligned",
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


_NVIDIA_PRIMARY_TARGETS = [cuda_target(architecture) for architecture in (80, 89, 120)]
_NVIDIA_SM86_CANARY = cuda_target(86)


def _encoder_triton_sources() -> list[tuple[ASTSource, dict[str, object]]]:
    return [
        (
            ASTSource(
                trellis_encode_estimate_scales_kernel,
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
                trellis_encode_score_multipliers_kernel,
                {
                    "w_ptr": "*fp32",
                    "sc_ptr": "*fp32",
                    "best_s_ptr": "*fp32",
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
                trellis_encode_refit_scale_kernel,
                {
                    "w_ptr": "*fp32",
                    "states_ptr": "*i32",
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
        *(
            (
                ASTSource(
                    trellis_encode_refit_scale_schur_kernel,
                    {
                        "w_col_ptr": "*fp32",
                        "states_ptr": "*i32",
                        "row_scale_ptr": "*fp32",
                        "base_codes_ptr": "*u8",
                        "l_bb_ptr": "*fp32",
                        "out_codes_ptr": "*u8",
                        "q_out_ptr": "*i8",
                        "w_orig_ptr": "*fp32",
                        "delta_out_ptr": "*fp32",
                        "rows_per_slot": "i32",
                        "l_bb_slot_stride": "i64",
                        "out_codes_slot_stride": "i64",
                        "out_codes_row_stride": "i32",
                        "q_slot_stride": "i64",
                        "q_row_stride": "i32",
                        "w_orig_slot_stride": "i64",
                        "w_orig_row_stride": "i32",
                        "delta_slot_stride": "i64",
                        "delta_row_stride": "i32",
                    },
                    constexprs={
                        "block_size": block_size,
                        "bm": 32,
                        "bk": min(block_size, 32),
                        "bn": min(block_size, 64),
                        "radius": 8,
                        "write_delta": write_delta,
                    },
                ),
                {"num_warps": 8 if block_size >= 64 else 4, "num_stages": 1},
            )
            for block_size, write_delta in (
                (16, True),
                (32, True),
                (64, True),
                (128, True),
                (256, True),
                (256, False),
            )
        ),
        (
            ASTSource(
                trellis_encode_pack_states_kernel,
                {
                    "states_ptr": "*i32",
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
                trellis_encode_pack_states_kernel,
                {
                    "states_ptr": "*i32",
                    "dst_ptr": "*u8",
                    "dst_row_byte_starts_ptr": "*i64",
                    "num_blocks": "i32",
                    "block_byte_offset": "i64",
                    "blocks_per_row": "i32",
                },
                constexprs={
                    "num_steps": 128,
                    "step_bits": 2,
                    "code_bytes": 32,
                    "block_bytes_pow2": 32,
                },
            ),
            {"num_warps": 4},
        ),
        *viterbi_utility_compile_sources(),
    ]


@pytest.mark.parametrize(
    ("target", "slice_step"),
    [
        pytest.param(cuda_target(120), None, id="cuda-120-all"),
        pytest.param(cuda_target(80), (0, 2), id="cuda-80-even"),
        pytest.param(cuda_target(89), (1, 2), id="cuda-89-odd"),
    ],
)
def test_encoder_triton_kernels_compile(
    target: GPUTarget, slice_step: tuple[int, int] | None
) -> None:
    sources = _encoder_triton_sources()
    selected = sources if slice_step is None else sources[slice_step[0] :: slice_step[1]]
    for source, options in selected:
        compile_and_assert_zero_spills(source, target, options)


def test_encoder_triton_kernels_sm86_smoke_compile() -> None:
    """Smoke-check identical-PTX sm86 on the heaviest encoder and traceback Triton kernels."""
    smoke_names = {
        "trellis_encode_refit_scale_kernel",
        "trellis_encode_refit_scale_schur_kernel",
        "trellis_viterbi_traceback_nvidia_kernel",
    }
    smoke = [
        (source, options)
        for source, options in _encoder_triton_sources()
        if source.name in smoke_names
    ]
    assert {source.name for source, _ in smoke} == smoke_names
    for source, options in smoke:
        compile_and_assert_zero_spills(source, _NVIDIA_SM86_CANARY, options)


def _viterbi_covering_cases(step_bits_values: tuple[int, ...], canary_k: int) -> list[object]:
    """Full (K, warmup) matrix on sm120, 1-per-K split across sm89/sm80, plus sm86 canary."""
    full_cases = [
        (step_bits, has_warmup)
        for step_bits in step_bits_values
        for has_warmup in ((True, False) if step_bits % 2 == 0 else (False, True))
    ]
    sm8x_cases = [(step_bits, step_bits % 2 == 0) for step_bits in step_bits_values]
    return [
        *arch_covering_params(
            full_cases,
            primary=cuda_target(120),
            canaries=[(_NVIDIA_SM86_CANARY, (canary_k, True))],
            id_fn=lambda t, c: f"cuda-{t.arch}-k{c[0]}-{'warmup' if c[1] else 'direct'}",
        ),
        *arch_covering_params(
            sm8x_cases,
            split=(cuda_target(89), cuda_target(80)),
            id_fn=lambda t, c: f"cuda-{t.arch}-k{c[0]}-{'warmup' if c[1] else 'direct'}",
        ),
    ]


_VITERBI_BUTTERFLY_CASES = _viterbi_covering_cases((2, 3, 4, 5, 6, 7), canary_k=4)


@pytest.mark.parametrize(("target", "step_bits", "has_warmup"), _VITERBI_BUTTERFLY_CASES)
def test_viterbi_butterfly_kernel_compiles_zero_spills(
    target: GPUTarget, step_bits: int, has_warmup: bool
) -> None:
    source, options, shared_limit = viterbi_forward_compile_source(
        step_bits, has_warmup=has_warmup, butterfly=True
    )
    compiled = compile_and_assert_zero_spills(source, target, options)
    assert compiled.metadata.shared <= shared_limit


_VITERBI_SMEM_CASES = _viterbi_covering_cases((8, 9, 10, 11, 12), canary_k=10)


@pytest.mark.parametrize(("target", "step_bits", "has_warmup"), _VITERBI_SMEM_CASES)
def test_viterbi_smem_kernel_compiles_zero_spills(
    target: GPUTarget, step_bits: int, has_warmup: bool
) -> None:
    source, options, shared_limit = viterbi_forward_compile_source(
        step_bits, has_warmup=has_warmup, butterfly=False
    )
    compiled = compile_and_assert_zero_spills(source, target, options)
    assert compiled.metadata.shared <= shared_limit


_VITERBI_CSR_CASES = [
    *arch_covering_params(
        [(k,) for k in range(6, 13)],
        primary=cuda_target(120),
        canaries=[(_NVIDIA_SM86_CANARY, (10,))],
        id_fn=lambda t, c: f"cuda-{t.arch}-k{c[0]}",
    ),
    *arch_covering_params(
        [(k,) for k in range(6, 13)],
        split=(cuda_target(89), cuda_target(80)),
        id_fn=lambda t, c: f"cuda-{t.arch}-k{c[0]}",
    ),
]


@pytest.mark.parametrize(("target", "step_bits"), _VITERBI_CSR_CASES)
def test_viterbi_csr_tail_biting_kernel_compiles_zero_spills(
    target: GPUTarget, step_bits: int
) -> None:
    source, options, shared_limit = viterbi_csr_compile_source(step_bits)
    compiled = compile_and_assert_zero_spills(source, target, options)
    assert compiled.metadata.shared <= shared_limit
