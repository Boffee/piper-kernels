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
    sampling_sample_fallback_kernel,
    sampling_topk_compact_kernel,
    sampling_topk_fallback_kernel,
    sampling_topk_reduce_kernel,
    sampling_topk_stats_kernel,
    sampling_topk_top64_kernel,
    sampling_verify_accept_and_sample_kernel,
    sampling_verify_block_residual_fallback_kernel,
    sampling_verify_fallback_sample_kernel,
    sampling_verify_fallback_thresholds_kernel,
    sampling_vocab_compact_kernel,
    sampling_vocab_reduce_kernel,
    sampling_vocab_stats_kernel,
    sampling_vocab_top64_kernel,
)

# Canonical Triton parameter types shared across sampling/topk/verify kernels.
_PARAM_TYPES: dict[str, str] = {
    "logits_ptr": "*bf16",
    "out_vals_ptr": "*bf16",
    "draft_tokens_ptr": "*i64",
    "draft_prob_indices_ptr": "*i64",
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
    "chunk_sum_ptr": "*fp32",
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
    "top_q_ptr": "*fp32",
    "p_draft_ptr": "*fp32",
    "q_draft_ptr": "*fp32",
    "fb_f32_ptr": "*fp32",
    "fb_res_mass_ptr": "*fp32",
    "res_scale_ptr": "*fp32",
    "out_probs_ptr": "*fp32",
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
    "num_cand": "i32",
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
    "logit_scale": "fp32",
    "logit_softcap": "fp32",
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


def _verify_reduce_and_top64_cases(
    reduce_opts: dict[str, object],
) -> list[tuple[str, ASTSource, dict[str, object]]]:
    """Build compile cases for verify-mode ``vocab_reduce`` and ``vocab_top64`` (dense & sparse)."""
    cases: list[tuple[str, ASTSource, dict[str, object]]] = []
    common_reduce = (
        "valid_len_ptr",
        "temp_ptr",
        "topk_ptr",
        "topp_ptr",
        "minp_ptr",
        "out_ids_ptr",
        "out_probs_ptr",
    )
    common_top64 = (
        "valid_len_ptr",
        "topk_ptr",
        "topp_ptr",
        "minp_ptr",
        "seed_ptr",
        "pos_ptr",
        "out_ids_ptr",
        "out_probs_ptr",
    )
    for suffix, dp_mode in (("none", 0), ("dense", 1), ("sparse", 2)):
        extra_none = (
            ("draft_probs_ptr", "draft_prob_indices_ptr", "q_draft_ptr", "top_q_ptr")
            if dp_mode == 0
            else (("draft_prob_indices_ptr",) if dp_mode == 1 else ())
        )
        reduce_none = (*common_reduce, *extra_none)
        top64_none = (
            *common_top64,
            *(p for p in extra_none if p != "q_draft_ptr"),
        )
        cases.append(
            (
                f"vocab_reduce_verify_{suffix}",
                _build_source(
                    sampling_vocab_reduce_kernel,
                    {
                        "is_verify": True,
                        "draft_probs_mode": dp_mode,
                        "has_valid_len": False,
                        "need_stochastic": True,
                        "need_sum_exp": True,
                        "fast_k": FAST_TOP_K,
                        "compact_cap": COMPACT_CAP,
                        "hist_bins": HIST_BINS,
                        "bin_scale": HIST_BIN_SCALE,
                        "max_chunks": MAX_VOCAB_CHUNKS,
                        "chunk_tile": REDUCE_CHUNK_TILE,
                    },
                    none_ptrs=reduce_none,
                ),
                reduce_opts,
            )
        )
        cases.append(
            (
                f"vocab_top64_verify_{suffix}",
                _build_source(
                    sampling_vocab_top64_kernel,
                    {
                        "is_verify": True,
                        "draft_probs_mode": dp_mode,
                        "has_valid_len": False,
                        "fast_k": FAST_TOP_K,
                        "compact_cap": COMPACT_CAP,
                    },
                    none_ptrs=top64_none,
                ),
                reduce_opts,
            )
        )
    return cases


def _sampling_kernel_cases(
    acc_target: AcceleratorTarget,
) -> list[tuple[str, ASTSource, dict[str, object]]]:
    backend = NVIDIA_BACKEND if acc_target.is_nvidia_cuda else AMD_BACKEND
    plan = backend.plan(
        acc_target,
        SamplingInputs(num_rows=64, vocab_size=151_936),
        num_multiprocessors=64,
    )
    stats_opts: dict[str, object] = {"num_warps": plan.stats_warps}
    compact_opts: dict[str, object] = {"num_warps": plan.compact_warps}
    reduce_opts: dict[str, object] = {"num_warps": plan.reduce_warps}
    fallback_opts: dict[str, object] = {"num_warps": plan.fallback_warps}
    no_xform = ("logit_scale", "logit_softcap")
    step_consts: dict[str, object] = {
        "has_valid_len": False,
        "is_ragged": False,
        "has_bitmask": False,
        "penalty_state_mode": 0,
        "has_state_indices": False,
        "block_v": plan.fallback_block_v,
    }
    vocab_none_ptrs = (
        "draft_tokens_ptr",
        "logit_offsets_ptr",
        "bitmask_ptr",
        "state_ptr",
        "state_indices_ptr",
        "temp_ptr",
        "pres_ptr",
        "freq_ptr",
        "rep_ptr",
    )

    cases: list[tuple[str, ASTSource, dict[str, object]]] = []

    def _add_xform(
        label: str,
        fn: Any,
        consts: dict[str, object],
        opts: dict[str, object],
        *,
        none_ptrs: tuple[str, ...] = (),
        both: bool = True,
    ) -> None:
        variants = (("", no_xform), ("_scale_softcap", ())) if both else (("_scale_softcap", ()),)
        for suffix, xform_none in variants:
            cases.append(
                (
                    f"{label}{suffix}",
                    _build_source(fn, consts, none_ptrs=(*none_ptrs, *xform_none)),
                    opts,
                )
            )

    for need_hist in (False, True):
        _add_xform(
            f"topk_stats_hist={need_hist}",
            sampling_topk_stats_kernel,
            {
                "need_hist": need_hist,
                "block_v": plan.stats_block_v,
                "hist_bins": HIST_BINS,
                "bin_scale": HIST_BIN_SCALE,
            },
            stats_opts,
            none_ptrs=("chunk_anchor_ptr", "chunk_hist_ptr") if not need_hist else (),
            both=True,
        )

    for is_k1 in (True, False):
        cases.append(
            (
                f"topk_reduce_k1={is_k1}",
                _build_source(
                    sampling_topk_reduce_kernel,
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

    _add_xform(
        "topk_compact",
        sampling_topk_compact_kernel,
        {"block_v": plan.compact_block_v, "compact_cap": COMPACT_CAP},
        compact_opts,
    )
    cases.append(
        (
            "topk_top64",
            _build_source(
                sampling_topk_top64_kernel, {"fast_k": FAST_TOP_K, "compact_cap": COMPACT_CAP}
            ),
            reduce_opts,
        )
    )
    _add_xform(
        "topk_fallback",
        sampling_topk_fallback_kernel,
        {
            "fast_k": FAST_TOP_K,
            "compact_cap": COMPACT_CAP,
            "block_v": plan.fallback_block_v,
            "radix_bins": RADIX_BINS,
        },
        fallback_opts,
    )
    _add_xform(
        "vocab_stats",
        sampling_vocab_stats_kernel,
        {
            **step_consts,
            "is_verify": False,
            "need_sum_exp": True,
            "need_hist": True,
            "block_v": plan.stats_block_v,
            "hist_bins": HIST_BINS,
            "bin_scale": HIST_BIN_SCALE,
        },
        stats_opts,
        none_ptrs=("valid_len_ptr", *vocab_none_ptrs),
        both=False,
    )
    _add_xform(
        "vocab_compact",
        sampling_vocab_compact_kernel,
        {
            "is_verify": False,
            "is_ragged": False,
            "has_bitmask": False,
            "penalty_state_mode": 0,
            "has_state_indices": False,
            "block_v": plan.compact_block_v,
            "compact_cap": COMPACT_CAP,
        },
        compact_opts,
        none_ptrs=vocab_none_ptrs,
        both=False,
    )
    _add_xform(
        "sample_fallback",
        sampling_sample_fallback_kernel,
        {
            "is_ragged": False,
            "has_bitmask": False,
            "penalty_state_mode": 0,
            "has_state_indices": False,
            "block_v": plan.fallback_block_v,
            "radix_bins": RADIX_BINS,
        },
        fallback_opts,
        none_ptrs=(*vocab_none_ptrs, "topk_ptr", "topp_ptr", "minp_ptr", "seed_ptr", "pos_ptr"),
        both=False,
    )
    _add_xform(
        "verify_fallback_thresholds",
        sampling_verify_fallback_thresholds_kernel,
        {**step_consts, "radix_bins": RADIX_BINS},
        fallback_opts,
        none_ptrs=(*_COMMON_OPTIONAL_STEP_PTRS, "topk_ptr"),
    )
    cases.extend(_verify_reduce_and_top64_cases(reduce_opts))

    for label, dp_mode in (
        ("verify_block_residual_fallback", 1),
        ("verify_block_residual_fallback_sparse", 2),
    ):
        none_br = (
            (*_COMMON_OPTIONAL_STEP_PTRS, "draft_prob_indices_ptr")
            if dp_mode == 1
            else _COMMON_OPTIONAL_STEP_PTRS
        )
        _add_xform(
            label,
            sampling_verify_block_residual_fallback_kernel,
            {**step_consts, "draft_probs_mode": dp_mode},
            fallback_opts,
            none_ptrs=none_br,
        )

    for label, need_stoch, has_dp, block_v in (
        ("verify_accept_greedy", False, False, False),
        ("verify_accept_block_dirac", True, False, True),
        ("verify_accept_block_draft_probs", True, True, True),
    ):
        none_ptrs: list[str] = ["valid_len_ptr", "temp_ptr", "seed_ptr", "pos_ptr"]
        if not need_stoch:
            none_ptrs.extend(
                (
                    "top_ids_ptr",
                    "top_probs_ptr",
                    "top_q_ptr",
                    "p_draft_ptr",
                    "q_draft_ptr",
                    "resolved_ptr",
                    "fb_res_mass_ptr",
                    "res_scale_ptr",
                    "sample_done_ptr",
                )
            )
        elif not has_dp:
            none_ptrs.extend(("top_q_ptr", "q_draft_ptr", "fb_res_mass_ptr", "res_scale_ptr"))
        cases.append(
            (
                label,
                _build_source(
                    sampling_verify_accept_and_sample_kernel,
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
                {"num_warps": 1},
            )
        )

    for label, dp_mode, xform_none in (
        ("verify_fallback_sample_block_dirac", 0, no_xform),
        ("verify_fallback_sample_block_dense", 1, no_xform),
        ("verify_fallback_sample_block_dense_scale_softcap", 1, ()),
        ("verify_fallback_sample_block_sparse", 2, no_xform),
        ("verify_fallback_sample_block_sparse_scale_softcap", 2, ()),
    ):
        none_5b = [*_COMMON_OPTIONAL_STEP_PTRS, "seed_ptr", "pos_ptr", *xform_none]
        if dp_mode == 0:
            none_5b.extend(("draft_probs_ptr", "draft_prob_indices_ptr", "res_scale_ptr"))
        elif dp_mode == 1:
            none_5b.append("draft_prob_indices_ptr")
        cases.append(
            (
                label,
                _build_source(
                    sampling_verify_fallback_sample_kernel,
                    {**step_consts, "draft_probs_mode": dp_mode, "block_verification": True},
                    none_ptrs=tuple(none_5b),
                ),
                fallback_opts,
            )
        )

    return cases


_SM8X_COVERING_LABELS = (
    # Covers every sampling kernel family on shared sm80/sm89 manual tuning.
    "topk_stats_hist=True_scale_softcap",
    "topk_reduce_k1=False",
    "topk_compact_scale_softcap",
    "topk_top64",
    "topk_fallback_scale_softcap",
    "vocab_stats_scale_softcap",
    "vocab_reduce_verify_none",
    "vocab_reduce_verify_dense",
    "vocab_reduce_verify_sparse",
    "vocab_compact_scale_softcap",
    "vocab_top64_verify_none",
    "vocab_top64_verify_dense",
    "vocab_top64_verify_sparse",
    "sample_fallback_scale_softcap",
    "verify_fallback_thresholds_scale_softcap",
    "verify_block_residual_fallback_scale_softcap",
    "verify_block_residual_fallback_sparse_scale_softcap",
    "verify_accept_block_draft_probs",
    "verify_fallback_sample_block_dirac",
    "verify_fallback_sample_block_dense_scale_softcap",
    "verify_fallback_sample_block_sparse_scale_softcap",
)
_ALL_SAMPLING_LABELS = tuple(
    label for label, _, _ in _sampling_kernel_cases(AcceleratorTarget("cuda", "sm120"))
)


@pytest.mark.parametrize(
    ("arch", "label"),
    [
        *(pytest.param(120, label, id=f"sm120-{label}") for label in _ALL_SAMPLING_LABELS),
        *(
            pytest.param(80, label, id=f"sm80-{label}")
            for idx, label in enumerate(_SM8X_COVERING_LABELS)
            if idx % 2 == 0 or label == "verify_fallback_sample_block_dirac"
        ),
        *(
            pytest.param(89, label, id=f"sm89-{label}")
            for idx, label in enumerate(_SM8X_COVERING_LABELS)
            if idx % 2 == 1 and label != "verify_fallback_sample_block_dirac"
        ),
    ],
)
def test_offline_sampling_nvidia_compile_zero_spills(arch: int, label: str) -> None:
    """Verify 0-spill NVIDIA offline compilation for vocab_topk and block_verification kernels."""
    target = cuda_target(arch)
    acc_target = AcceleratorTarget.from_compiler_target(target)
    cases = {
        case_label: (source, options)
        for case_label, source, options in _sampling_kernel_cases(acc_target)
    }
    source, options = cases[label]
    # Baseline verify_fallback_sample Dirac at sm80/sm89 manual tuning (block_v=2048, warps=8)
    # has 8 B spill stores (0 B on autotuned sm120); block_verification=True compiles
    # identically for Dirac (use_block_scale=False) and adds 0 B across all targets.
    max_spills = 8 if (arch < 120 and label == "verify_fallback_sample_block_dirac") else 0
    compile_and_assert_zero_spills(
        source,
        target,
        options,
        max_cuda_spill_bytes=max_spills,
        context=f"sm{arch}:{label}",
    )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("label", _ALL_SAMPLING_LABELS)
def test_offline_sampling_amd_compile_zero_spills(label: str) -> None:
    """Verify 0-VGPR/scratch and tight SGPR-spill budgets on AMD RDNA4 for sampling kernels."""
    target = hip_target("gfx1201")
    acc_target = AcceleratorTarget.from_compiler_target(target)
    cases = {
        case_label: (source, options)
        for case_label, source, options in _sampling_kernel_cases(acc_target)
    }
    source, options = cases[label]
    # Cold-path verify fallback kernels at tuned block_v=2048/warps=8 permit tight,
    # zero-scratch SGPR-to-VGPR lane-spill budgets (still strictly 0 VGPR / 0 private scratch).
    # All hot-path sampling/topk/verify pipeline kernels plus sample_fallback and topk_fallback
    # enforce 0 SGPR / 0 VGPR / 0 scratch spills.
    max_sgpr_by_label = {
        "verify_fallback_thresholds": 19,
        "verify_fallback_thresholds_scale_softcap": 22,
        "verify_block_residual_fallback": 19,
        "verify_block_residual_fallback_scale_softcap": 26,
        "verify_block_residual_fallback_sparse": 17,
        "verify_block_residual_fallback_sparse_scale_softcap": 20,
        "verify_fallback_sample_block_dirac": 64,
        "verify_fallback_sample_block_dense": 66,
        "verify_fallback_sample_block_dense_scale_softcap": 77,
        "verify_fallback_sample_block_sparse": 53,
        "verify_fallback_sample_block_sparse_scale_softcap": 56,
    }
    compile_and_assert_zero_spills(
        source,
        target,
        options,
        max_sgpr_spills=max_sgpr_by_label.get(label, 0),
        context=f"gfx1201:{label}",
    )
