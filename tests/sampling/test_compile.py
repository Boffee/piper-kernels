"""Offline multi-target compile and zero-spill tests for ``vocab_topk`` and block verify."""

from __future__ import annotations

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
    sampling_verify_stage5_accept_and_sample_kernel,
    sampling_verify_stage5b_fallback_sample_kernel,
)


def _with_none_ptrs(
    base_sig: dict[str, str],
    base_consts: dict[str, object],
    none_ptrs: tuple[str, ...],
) -> tuple[dict[str, str], dict[str, object]]:
    sig = dict(base_sig)
    consts = dict(base_consts)
    for name in none_ptrs:
        sig[name] = "constexpr"
        consts[name] = None
    return sig, consts


_TOPK_STAGE1_STATS_SIG: dict[str, str] = {
    "logits_ptr": "*bf16",
    "chunk_max_ptr": "*fp32",
    "chunk_arg_ptr": "*i64",
    "chunk_anchor_ptr": "*fp32",
    "chunk_hist_ptr": "*i32",
    "vocab_size": "i32",
    "num_chunks": "i32",
    "stride_logits_row": "i64",
}

_TOPK_STAGE1_SIG: dict[str, str] = {
    "chunk_max_ptr": "*fp32",
    "chunk_arg_ptr": "*i64",
    "chunk_anchor_ptr": "*fp32",
    "chunk_hist_ptr": "*i32",
    "out_vals_ptr": "*bf16",
    "out_ids_ptr": "*i64",
    "cnt_ptr": "*i32",
    "tau_ptr": "*fp32",
    "fb_bounds_ptr": "*i64",
    "resolved_ptr": "*i32",
    "k": "i32",
    "num_chunks": "i32",
}

_TOPK_STAGE3_COMPACT_SIG: dict[str, str] = {
    "logits_ptr": "*bf16",
    "tau_ptr": "*fp32",
    "cnt_ptr": "*i32",
    "cand_keys_ptr": "*i64",
    "vocab_size": "i32",
    "num_chunks": "i32",
    "stride_logits_row": "i64",
}

_TOPK_STAGE4_SIG: dict[str, str] = {
    "cand_keys_ptr": "*i64",
    "cnt_ptr": "*i32",
    "tau_ptr": "*fp32",
    "out_vals_ptr": "*bf16",
    "out_ids_ptr": "*i64",
    "resolved_ptr": "*i32",
    "k": "i32",
}

_TOPK_STAGE5_SIG: dict[str, str] = {
    "logits_ptr": "*bf16",
    "fb_bounds_ptr": "*i64",
    "resolved_ptr": "*i32",
    "cand_keys_ptr": "*i64",
    "out_vals_ptr": "*bf16",
    "out_ids_ptr": "*i64",
    "vocab_size": "i32",
    "k": "i32",
    "stride_logits_row": "i64",
}

_VERIFY_STAGE4B_SIG: dict[str, str] = {
    "logits_ptr": "*bf16",
    "draft_tokens_ptr": "*i64",
    "draft_probs_ptr": "*fp32",
    "valid_len_ptr": "*i32",
    "logit_offsets_ptr": "*i32",
    "bitmask_ptr": "*i32",
    "state_ptr": "*i32",
    "state_indices_ptr": "*i32",
    "temp_ptr": "*fp32",
    "topk_ptr": "*i32",
    "topp_ptr": "*fp32",
    "minp_ptr": "*fp32",
    "pres_ptr": "*fp32",
    "freq_ptr": "*fp32",
    "rep_ptr": "*fp32",
    "argmax_ptr": "*i32",
    "gmax_ptr": "*fp32",
    "gsum_ptr": "*fp32",
    "fb_bounds_ptr": "*i64",
    "resolved_ptr": "*i32",
    "p_draft_ptr": "*fp32",
    "fb_i64_ptr": "*i64",
    "fb_f32_ptr": "*fp32",
    "fb_res_mass_ptr": "*fp32",
    "num_draft": "i32",
    "vocab_size": "i32",
    "stride_tl_b": "i64",
    "stride_tl_k": "i64",
    "stride_dt_b": "i64",
    "stride_dp_b": "i64",
    "stride_dp_k": "i64",
    "stride_bm_b": "i64",
    "stride_bm_k": "i64",
    "stride_state_row": "i64",
    "ctrl_row_mask": "i32",
    "temp_default": "fp32",
    "topk_default": "i64",
    "topp_default": "fp32",
    "minp_default": "fp32",
    "pres_default": "fp32",
    "freq_default": "fp32",
    "rep_default": "fp32",
}

_VERIFY_STAGE5_SIG: dict[str, str] = {
    "draft_tokens_ptr": "*i64",
    "draft_probs_ptr": "*fp32",
    "valid_len_ptr": "*i32",
    "temp_ptr": "*fp32",
    "seed_ptr": "*i64",
    "pos_ptr": "*i64",
    "top_ids_ptr": "*i32",
    "top_probs_ptr": "*fp32",
    "argmax_ptr": "*i32",
    "p_draft_ptr": "*fp32",
    "resolved_ptr": "*i32",
    "fb_res_mass_ptr": "*fp32",
    "res_scale_ptr": "*fp32",
    "out_tokens_ptr": "*i64",
    "num_accepted_ptr": "*i32",
    "next_token_ptr": "*i64",
    "sample_done_ptr": "*i32",
    "num_draft": "i32",
    "vocab_size": "i32",
    "stride_dt_b": "i64",
    "stride_dp_b": "i64",
    "stride_dp_k": "i64",
    "ctrl_row_mask": "i32",
    "temp_default": "fp32",
    "seed_default": "i64",
    "pos_default": "i64",
}

_VERIFY_STAGE5B_SIG: dict[str, str] = {
    "logits_ptr": "*bf16",
    "draft_tokens_ptr": "*i64",
    "draft_probs_ptr": "*fp32",
    "valid_len_ptr": "*i32",
    "logit_offsets_ptr": "*i32",
    "bitmask_ptr": "*i32",
    "state_ptr": "*i32",
    "state_indices_ptr": "*i32",
    "temp_ptr": "*fp32",
    "topp_ptr": "*fp32",
    "minp_ptr": "*fp32",
    "pres_ptr": "*fp32",
    "freq_ptr": "*fp32",
    "rep_ptr": "*fp32",
    "seed_ptr": "*i64",
    "pos_ptr": "*i64",
    "argmax_ptr": "*i32",
    "gmax_ptr": "*fp32",
    "fb_i64_ptr": "*i64",
    "fb_f32_ptr": "*fp32",
    "res_scale_ptr": "*fp32",
    "num_accepted_ptr": "*i32",
    "sample_done_ptr": "*i32",
    "out_tokens_ptr": "*i64",
    "next_token_ptr": "*i64",
    "num_draft": "i32",
    "vocab_size": "i32",
    "stride_tl_b": "i64",
    "stride_tl_k": "i64",
    "stride_dt_b": "i64",
    "stride_dp_b": "i64",
    "stride_dp_k": "i64",
    "stride_bm_b": "i64",
    "stride_bm_k": "i64",
    "stride_state_row": "i64",
    "ctrl_row_mask": "i32",
    "temp_default": "fp32",
    "topp_default": "fp32",
    "minp_default": "fp32",
    "pres_default": "fp32",
    "freq_default": "fp32",
    "rep_default": "fp32",
    "seed_default": "i64",
    "pos_default": "i64",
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

    cases: list[tuple[str, ASTSource, dict[str, object]]] = []

    for need_hist in (False, True):
        ts1_sig, ts1_consts = _with_none_ptrs(
            _TOPK_STAGE1_STATS_SIG,
            {
                "need_hist": need_hist,
                "block_v": plan.block_v,
                "hist_bins": HIST_BINS,
                "bin_scale": HIST_BIN_SCALE,
            },
            ("chunk_anchor_ptr", "chunk_hist_ptr") if not need_hist else (),
        )
        cases.append(
            (
                f"topk_stage1_stats_hist={need_hist}",
                ASTSource(
                    fn=sampling_topk_stage1_stats_kernel,
                    signature=ts1_sig,
                    constexprs=ts1_consts,
                ),
                stage1_opts,
            )
        )

    for is_k1 in (True, False):
        s1_sig, s1_consts = _with_none_ptrs(
            _TOPK_STAGE1_SIG,
            {
                "is_k1": is_k1,
                "fast_k": FAST_TOP_K,
                "compact_cap": COMPACT_CAP,
                "hist_bins": HIST_BINS,
                "bin_scale": HIST_BIN_SCALE,
                "max_chunks": MAX_VOCAB_CHUNKS,
                "chunk_tile": REDUCE_CHUNK_TILE,
            },
            (
                "chunk_anchor_ptr",
                "chunk_hist_ptr",
                "cnt_ptr",
                "tau_ptr",
                "fb_bounds_ptr",
                "resolved_ptr",
            )
            if is_k1
            else (),
        )
        cases.append(
            (
                f"topk_stage1_k1={is_k1}",
                ASTSource(
                    fn=sampling_topk_stage1_reduce_kernel, signature=s1_sig, constexprs=s1_consts
                ),
                reduce_opts,
            )
        )

    cases.append(
        (
            "topk_stage3_compact",
            ASTSource(
                fn=sampling_topk_stage3_compact_kernel,
                signature=_TOPK_STAGE3_COMPACT_SIG,
                constexprs={"block_v": plan.block_v, "compact_cap": COMPACT_CAP},
            ),
            compact_opts,
        )
    )
    cases.append(
        (
            "topk_stage4_top64",
            ASTSource(
                fn=sampling_topk_stage4_top64_kernel,
                signature=_TOPK_STAGE4_SIG,
                constexprs={"fast_k": FAST_TOP_K, "compact_cap": COMPACT_CAP},
            ),
            reduce_opts,
        )
    )
    cases.append(
        (
            "topk_stage5_fallback",
            ASTSource(
                fn=sampling_topk_stage5_fallback_kernel,
                signature=_TOPK_STAGE5_SIG,
                constexprs={
                    "fast_k": FAST_TOP_K,
                    "compact_cap": COMPACT_CAP,
                    "block_v": plan.fallback_block_v,
                    "radix_bins": RADIX_BINS,
                },
            ),
            fallback_opts,
        )
    )

    for label, block_dense_res in (
        ("verify_stage4b_leviathan", False),
        ("verify_stage4b_block_dense", True),
    ):
        none_4b = [*_COMMON_OPTIONAL_STEP_PTRS, "topk_ptr"]
        if not block_dense_res:
            none_4b.extend(("draft_probs_ptr", "fb_res_mass_ptr"))
        s4b_sig, s4b_consts = _with_none_ptrs(
            _VERIFY_STAGE4B_SIG,
            {
                "has_valid_len": False,
                "is_ragged": False,
                "has_bitmask": False,
                "penalty_state_mode": 0,
                "has_state_indices": False,
                "block_dense_residual": block_dense_res,
                "block_v": plan.fallback_block_v,
                "radix_bins": RADIX_BINS,
            },
            tuple(none_4b),
        )
        cases.append(
            (
                label,
                ASTSource(
                    fn=sampling_verify_stage4b_fallback_kernel,
                    signature=s4b_sig,
                    constexprs=s4b_consts,
                ),
                fallback_opts,
            )
        )

    for label, need_stoch, has_dp, block_v in (
        ("verify_stage5_greedy", False, False, False),
        ("verify_stage5_block_dirac", True, False, True),
        ("verify_stage5_block_dense", True, True, True),
    ):
        none_ptrs: list[str] = ["valid_len_ptr", "temp_ptr", "seed_ptr", "pos_ptr"]
        has_fb_rm = need_stoch and has_dp and block_v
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
        s5_sig, s5_consts = _with_none_ptrs(
            _VERIFY_STAGE5_SIG,
            {
                "has_draft_probs": has_dp,
                "has_fb_res_mass": has_fb_rm,
                "has_valid_len": False,
                "need_stochastic": need_stoch,
                "block_verification": block_v,
                "fast_k": FAST_TOP_K,
            },
            tuple(none_ptrs),
        )
        cases.append(
            (
                label,
                ASTSource(
                    fn=sampling_verify_stage5_accept_and_sample_kernel,
                    signature=s5_sig,
                    constexprs=s5_consts,
                ),
                reduce_opts,
            )
        )

    for label, has_dp in (
        ("verify_stage5b_block_dirac", False),
        ("verify_stage5b_block_dense", True),
    ):
        none_ptrs_5b = [*_COMMON_OPTIONAL_STEP_PTRS, "seed_ptr", "pos_ptr"]
        if not has_dp:
            none_ptrs_5b.extend(("draft_probs_ptr", "res_scale_ptr"))
        s5b_sig, s5b_consts = _with_none_ptrs(
            _VERIFY_STAGE5B_SIG,
            {
                "has_draft_probs": has_dp,
                "has_valid_len": False,
                "is_ragged": False,
                "has_bitmask": False,
                "penalty_state_mode": 0,
                "has_state_indices": False,
                "block_verification": True,
                "block_v": plan.fallback_block_v,
            },
            tuple(none_ptrs_5b),
        )
        cases.append(
            (
                label,
                ASTSource(
                    fn=sampling_verify_stage5b_fallback_sample_kernel,
                    signature=s5b_sig,
                    constexprs=s5b_consts,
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
    """Verify 0-VGPR/scratch-spill AMD RDNA4 offline compilation for vocab_topk and block_verify."""
    target = hip_target("gfx1201")
    acc_target = AcceleratorTarget.from_compiler_target(target)
    for label, source, options in _sampling_kernel_cases(acc_target):
        compile_and_assert_zero_spills(
            source,
            target,
            options,
            context=f"gfx1201:{label}",
        )
