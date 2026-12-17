"""Offline multi-target compile and zero-spill tests for ``vocab_topk`` and block verify."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.compiler import ASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._sampling._amd.backend import BACKEND as AMD_BACKEND
from piper_kernels.ops._sampling._nvidia.backend import BACKEND as NVIDIA_BACKEND
from piper_kernels.ops._sampling.contracts import (
    COMPACT_CAP,
    FAST_TOP_K,
    HIST_BIN_SCALE,
    HIST_BINS,
    MAX_VOCAB_CHUNKS,
    RADIX_BINS,
    REDUCE_CHUNK_TILE,
    SamplingInputs,
)
from piper_kernels.ops._sampling.kernels import (
    sampling_topk_stage1_reduce_kernel,
    sampling_topk_stage1_stats_kernel,
    sampling_topk_stage3_compact_kernel,
    sampling_topk_stage4_top64_kernel,
    sampling_topk_stage5_fallback_kernel,
    sampling_verify_stage4b_fallback_kernel,
    sampling_verify_stage4c_block_residual_fallback_kernel,
    sampling_verify_stage5_accept_and_sample_kernel,
    sampling_verify_stage5b_fallback_sample_kernel,
)

# Canonical Triton parameter types shared across sampling/topk/verify kernels.
_PARAM_TYPES: dict[str, str] = {
    "logits_ptr": "*bf16",
    "out_vals_ptr": "*bf16",
    "draft_tokens_ptr": "*i64",
    "out_ids_ptr": "*i64",
    "out_tokens_ptr": "*i64",
    "next_token_ptr": "*i64",
    "chunk_arg_ptr": "*i64",
    "cand_keys_ptr": "*i64",
    "fb_bounds_ptr": "*i64",
    "fb_i64_ptr": "*i64",
    "seed_ptr": "*i64",
    "pos_ptr": "*i64",
    "chunk_max_ptr": "*fp32",
    "chunk_anchor_ptr": "*fp32",
    "tau_ptr": "*fp32",
    "draft_probs_ptr": "*fp32",
    "temp_ptr": "*fp32",
    "topp_ptr": "*fp32",
    "minp_ptr": "*fp32",
    "pres_ptr": "*fp32",
    "freq_ptr": "*fp32",
    "rep_ptr": "*fp32",
    "gmax_ptr": "*fp32",
    "gsum_ptr": "*fp32",
    "top_probs_ptr": "*fp32",
    "p_draft_ptr": "*fp32",
    "fb_f32_ptr": "*fp32",
    "fb_res_mass_ptr": "*fp32",
    "res_scale_ptr": "*fp32",
    "chunk_hist_ptr": "*i32",
    "cnt_ptr": "*i32",
    "resolved_ptr": "*i32",
    "valid_len_ptr": "*i32",
    "logit_offsets_ptr": "*i32",
    "bitmask_ptr": "*i32",
    "state_ptr": "*i32",
    "state_indices_ptr": "*i32",
    "topk_ptr": "*i32",
    "top_ids_ptr": "*i32",
    "argmax_ptr": "*i32",
    "num_accepted_ptr": "*i32",
    "sample_done_ptr": "*i32",
    "vocab_size": "i32",
    "num_chunks": "i32",
    "num_draft": "i32",
    "k": "i32",
    "ctrl_row_mask": "i32",
    "topk_default": "i64",
    "seed_default": "i64",
    "pos_default": "i64",
    "temp_default": "fp32",
    "topp_default": "fp32",
    "minp_default": "fp32",
    "pres_default": "fp32",
    "freq_default": "fp32",
    "rep_default": "fp32",
}

_COMMON_OPTIONAL_STEP_PTRS = (
    "valid_len_ptr",
    "logit_offsets_ptr",
    "bitmask_ptr",
    "state_ptr",
    "state_indices_ptr",
    "temp_ptr",
    "topp_ptr",
    "minp_ptr",
    "pres_ptr",
    "freq_ptr",
    "rep_ptr",
)


def _build_source(
    fn: Any,
    constexprs: dict[str, object],
    *,
    none_ptrs: tuple[str, ...] = (),
) -> ASTSource:
    """Build an ``ASTSource`` from ``fn``'s signature using shared canonical parameter types."""
    consts = dict(constexprs)
    sig: dict[str, str] = {}
    none_set = set(none_ptrs)
    for name in inspect.signature(fn.fn).parameters:
        if name in consts:
            continue
        if name in none_set:
            sig[name] = "constexpr"
            consts[name] = None
        elif name.startswith("stride_"):
            sig[name] = "i64"
        else:
            sig[name] = _PARAM_TYPES[name]
    return ASTSource(fn=fn, signature=sig, constexprs=consts)


def _sampling_kernel_cases(
    acc_target: AcceleratorTarget,
) -> list[tuple[str, ASTSource, dict[str, object]]]:
    backend = NVIDIA_BACKEND if acc_target.is_nvidia_cuda else AMD_BACKEND
    plan = backend.plan(
        acc_target,
        SamplingInputs(num_rows=64, vocab_size=151_936),
        sm_count=64,
    )
    stage1_opts: dict[str, object] = {"num_warps": plan.stage1_warps}
    compact_opts: dict[str, object] = {"num_warps": plan.compact_warps}
    reduce_opts: dict[str, object] = {"num_warps": plan.reduce_warps}
    fallback_opts: dict[str, object] = {"num_warps": plan.fallback_warps}

    cases: list[tuple[str, ASTSource, dict[str, object]]] = [
        (
            f"topk_stage1_stats_hist={need_hist}",
            _build_source(
                sampling_topk_stage1_stats_kernel,
                {
                    "need_hist": need_hist,
                    "block_v": plan.block_v,
                    "hist_bins": HIST_BINS,
                    "bin_scale": HIST_BIN_SCALE,
                },
                none_ptrs=("chunk_anchor_ptr", "chunk_hist_ptr") if not need_hist else (),
            ),
            stage1_opts,
        )
        for need_hist in (False, True)
    ]

    for is_k1 in (True, False):
        cases.append(
            (
                f"topk_stage1_k1={is_k1}",
                _build_source(
                    sampling_topk_stage1_reduce_kernel,
                    {
                        "is_k1": is_k1,
                        "fast_k": FAST_TOP_K,
                        "compact_cap": COMPACT_CAP,
                        "hist_bins": HIST_BINS,
                        "bin_scale": HIST_BIN_SCALE,
                        "max_chunks": MAX_VOCAB_CHUNKS,
                        "chunk_tile": REDUCE_CHUNK_TILE,
                    },
                    none_ptrs=(
                        "chunk_anchor_ptr",
                        "chunk_hist_ptr",
                        "cnt_ptr",
                        "tau_ptr",
                        "fb_bounds_ptr",
                        "resolved_ptr",
                    )
                    if is_k1
                    else (),
                ),
                reduce_opts,
            )
        )

    step_consts = {
        "has_valid_len": False,
        "is_ragged": False,
        "has_bitmask": False,
        "penalty_state_mode": 0,
        "has_state_indices": False,
        "block_v": plan.fallback_block_v,
    }
    cases.extend(
        [
            (
                "topk_stage3_compact",
                _build_source(
                    sampling_topk_stage3_compact_kernel,
                    {"block_v": plan.block_v, "compact_cap": COMPACT_CAP},
                ),
                compact_opts,
            ),
            (
                "topk_stage4_top64",
                _build_source(
                    sampling_topk_stage4_top64_kernel,
                    {"fast_k": FAST_TOP_K, "compact_cap": COMPACT_CAP},
                ),
                reduce_opts,
            ),
            (
                "topk_stage5_fallback",
                _build_source(
                    sampling_topk_stage5_fallback_kernel,
                    {
                        "fast_k": FAST_TOP_K,
                        "compact_cap": COMPACT_CAP,
                        "block_v": plan.fallback_block_v,
                        "radix_bins": RADIX_BINS,
                    },
                ),
                fallback_opts,
            ),
            (
                "verify_stage4b_fallback",
                _build_source(
                    sampling_verify_stage4b_fallback_kernel,
                    {**step_consts, "radix_bins": RADIX_BINS},
                    none_ptrs=(*_COMMON_OPTIONAL_STEP_PTRS, "topk_ptr"),
                ),
                fallback_opts,
            ),
            (
                "verify_stage4c_block_dense",
                _build_source(
                    sampling_verify_stage4c_block_residual_fallback_kernel,
                    step_consts,
                    none_ptrs=_COMMON_OPTIONAL_STEP_PTRS,
                ),
                fallback_opts,
            ),
        ]
    )

    for label, need_stoch, has_dp, block_v in (
        ("verify_stage5_greedy", False, False, False),
        ("verify_stage5_block_dirac", True, False, True),
        ("verify_stage5_block_dense", True, True, True),
    ):
        none_ptrs: list[str] = ["valid_len_ptr", "temp_ptr", "seed_ptr", "pos_ptr"]
        if not need_stoch:
            none_ptrs.extend(
                (
                    "draft_probs_ptr",
                    "top_ids_ptr",
                    "top_probs_ptr",
                    "p_draft_ptr",
                    "resolved_ptr",
                    "fb_res_mass_ptr",
                    "res_scale_ptr",
                    "sample_done_ptr",
                )
            )
        elif not has_dp:
            none_ptrs.extend(("draft_probs_ptr", "fb_res_mass_ptr", "res_scale_ptr"))
        cases.append(
            (
                label,
                _build_source(
                    sampling_verify_stage5_accept_and_sample_kernel,
                    {
                        "has_draft_probs": has_dp,
                        "has_fb_res_mass": need_stoch and has_dp and block_v,
                        "has_valid_len": False,
                        "need_stochastic": need_stoch,
                        "block_verification": block_v,
                        "fast_k": FAST_TOP_K,
                    },
                    none_ptrs=tuple(none_ptrs),
                ),
                reduce_opts,
            )
        )

    for label, has_dp in (
        ("verify_stage5b_block_dirac", False),
        ("verify_stage5b_block_dense", True),
    ):
        none_5b = [*_COMMON_OPTIONAL_STEP_PTRS, "seed_ptr", "pos_ptr"]
        if not has_dp:
            none_5b.extend(("draft_probs_ptr", "res_scale_ptr"))
        cases.append(
            (
                label,
                _build_source(
                    sampling_verify_stage5b_fallback_sample_kernel,
                    {**step_consts, "has_draft_probs": has_dp, "block_verification": True},
                    none_ptrs=tuple(none_5b),
                ),
                fallback_opts,
            )
        )

    return cases


@pytest.mark.parametrize(
    "arch",
    [
        pytest.param(80, id="sm80"),
        pytest.param(89, id="sm89"),
        pytest.param(120, id="sm120"),
    ],
)
def test_offline_sampling_nvidia_compile_zero_spills(arch: int) -> None:
    """Verify 0-spill NVIDIA offline compilation for vocab_topk and block_verification kernels."""
    target = cuda_target(arch)
    acc_target = AcceleratorTarget.from_compiler_target(target)
    for label, source, options in _sampling_kernel_cases(acc_target):
        # Baseline stage5b Dirac at sm80/sm89 manual tuning (block_v=2048, warps=8) has 8 B
        # spill stores on main (0 B on autotuned sm120); block_verification=True compiles
        # identically for Dirac (use_block_scale=False) and adds 0 B across all targets.
        max_spills = 8 if (arch < 120 and label == "verify_stage5b_block_dirac") else 0
        compile_and_assert_zero_spills(
            source,
            target,
            options,
            max_cuda_spill_bytes=max_spills,
            context=f"sm{arch}:{label}",
        )


@REQUIRES_LINUX_HIP
def test_offline_sampling_amd_compile_zero_spills() -> None:
    """Verify 0-VGPR/scratch and tight SGPR-spill budgets on AMD RDNA4 for sampling kernels."""
    target = hip_target("gfx1201")
    acc_target = AcceleratorTarget.from_compiler_target(target)
    for label, source, options in _sampling_kernel_cases(acc_target):
        # Baseline stage5b dense on gfx1201 has 2 SGPR spills (4 with block residual_scale);
        # all other 13 kernels (including stage4b and stage4c) enforce 0 SGPR spills.
        max_sgpr = 4 if label == "verify_stage5b_block_dense" else 0
        compile_and_assert_zero_spills(
            source,
            target,
            options,
            max_sgpr_spills=max_sgpr,
            context=f"gfx1201:{label}",
        )
