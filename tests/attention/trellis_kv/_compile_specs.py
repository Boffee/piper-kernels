"""Shared Triton/Gluon kernel signatures and alignment attrs for Trellis KV compile tests."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any


def build_sig(groups: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Build a Triton ASTSource signature from ``(type_str, 'arg1 arg2 ...')`` pairs."""
    return {name: ty for ty, names in groups for name in names.split()}


def div16_attrs(indices: Iterable[int]) -> dict[tuple[int], list[list[object]]]:
    """Build ``tt.divisibility = 16`` ASTSource pointer attributes for ``indices``."""
    return {(idx,): [["tt.divisibility", 16]] for idx in indices}


DECODE_SIG: dict[str, str] = build_sig(
    (
        ("*i8", "q_int8_ptr"),
        ("*u32", "k_bs_ptr v_bs_ptr"),
        ("*fp32", "q_scale_ptr k_scale_ptr v_scale_ptr out_rot_ptr lse_ptr"),
        (
            "*i32",
            "page_table_ptr num_pages_ptr blk_table_ptr num_blocks_ptr "
            "tail_len_ptr q_offsets_ptr union_mask_ptr union_cnt_ptr",
        ),
        (
            "i64",
            "k_bs_s0 k_sc_s0 v_bs_s0 v_sc_s0 pt_sb pt_sp bt_s0 bt_s1 bt_sq "
            "nb_sb nb_sh nb_sq window_left window_right q_offset_scalar",
        ),
        (
            "i32",
            "seq_q m_pad num_pool_pages max_pages max_blocks tail_cap "
            "split_k num_eff_heads n_union_groups",
        ),
    )
)
DECODE_ATTRS = div16_attrs(range(16))

FUSED_TAIL_SIG: dict[str, str] = build_sig(
    (
        ("*bf16", "q_ptr tk_ptr tv_ptr"),
        ("*i32", "tail_len_ptr tail_mask_ptr"),
        (
            "i64",
            "q_sb q_sh q_ss tk_sb tk_sh tk_st tv_sb tv_sh tv_st "
            "tm_sb tm_sh tm_sq tail_left tail_right",
        ),
        ("i32", "tail_cap"),
        ("fp32", "sm_scale_log2"),
    )
)

REDUCE_SIG: dict[str, str] = {
    **build_sig(
        (
            (
                "*fp32",
                "out_rot_ptr lse_ptr tail_out_ptr tail_lse_ptr sinks_ptr "
                "final_lse_ptr rot_buf_ptr grp_amax_ptr static_scale_ptr scale_ptr",
            ),
            ("*bf16", "final_out_ptr gate_ptr"),
            ("*i32", "done_cnt_ptr num_pages_ptr"),
            ("i64", "gate_sb gate_sq gate_sh gate_sd"),
            (
                "i32",
                "sinks_stride num_q_heads num_kv_heads seq_q m_pad split_k m_pad_tail tail_split_k",
            ),
        )
    ),
    **FUSED_TAIL_SIG,
}
REDUCE_AMD_SIG: dict[str, str] = {**REDUCE_SIG, "sinks_stride": "i64"}
CONVROT_REDUCE_SIG: dict[str, str] = {**REDUCE_SIG, "final_out_ptr": "*i8"}
CONVROT_REDUCE_AMD_SIG: dict[str, str] = {**REDUCE_AMD_SIG, "final_out_ptr": "*i8"}
REDUCE_ATTRS = div16_attrs(range(7))

LIVE_TAIL_SIG: dict[str, str] = build_sig(
    (
        ("*bf16", "q_ptr tk_ptr tv_ptr"),
        ("*i32", "tail_len_ptr tail_mask_ptr"),
        ("*fp32", "tail_out_ptr tail_lse_ptr"),
        (
            "i64",
            "q_sb q_sh q_ss tk_sb tk_sh tk_st tv_sb tv_sh tv_st "
            "tail_left tail_right tm_sb tm_sh tm_sq",
        ),
        ("i32", "seq_q tail_cap m_pad_tail tail_split_k num_eff_heads mask_words"),
        ("fp32", "sm_scale"),
    )
)
LIVE_TAIL_ATTRS = div16_attrs(range(6))
LIVE_TAIL_SPARSE_MODES = ((False, False), (True, False), (True, True))

PREP_Q_SIG: dict[str, str] = build_sig(
    (
        ("*bf16", "q_ptr"),
        ("*i8", "q_int8_ptr"),
        ("*fp32", "q_scale_ptr"),
        ("*i32", "num_pages_ptr bt_ptr nb_ptr tail_mask_ptr"),
        ("i64", "q_sb q_sh q_ss q_prep_ctas bt_sb bt_sh bt_sq nb_sb nb_sq"),
        (
            "i32",
            "num_q_heads num_kv_heads seq_q m_pad max_pages max_blocks tail_mask_words",
        ),
        ("fp32", "sm_scale"),
    )
)
PREP_Q_ATTRS = div16_attrs((0, 1, 2, 12, 13, 14, 15))

STAGE1_SIG: dict[str, str] = build_sig(
    (
        ("*fp32", "out_rot_ptr lse_ptr mid_out_ptr mid_lse_ptr"),
        ("i32", "num_q_heads num_kv_heads seq_q m_pad split_k num_chunks"),
    )
)
STAGE1_ATTRS = div16_attrs(range(4))

QUANT_GROUPS_SIG: dict[str, str] = build_sig(
    (("*fp32", "rot_buf_ptr grp_amax_ptr scale_ptr"), ("*i8", "qdata_ptr"), ("i32", "num_q_heads"))
)
QUANT_STRIDE64_SIG: dict[str, str] = build_sig(
    (
        ("*fp32", "rot_buf_ptr static_scale_ptr scale_ptr"),
        ("*i8", "qdata_ptr"),
        ("i32", "num_groups"),
    )
)
QUANT_ATTRS = div16_attrs(range(4))

UNION_SIG: dict[str, str] = build_sig(
    (
        ("*i32", "bt_ptr nb_ptr q_offsets_ptr out_blk_ptr out_mask_ptr out_cnt_ptr num_pages_ptr"),
        ("i64", "bt_sb bt_sh bt_sq nb_sb nb_sq win_left win_right q_offset_scalar"),
        ("i32", "seq_q max_blocks max_valid_blk u_cap max_pages"),
    )
)
UNION_ATTRS = div16_attrs(range(6))


def unique_tail_rule_probes(
    rules: Sequence[Any],
    match_rule: Callable[..., Any],
) -> list[tuple[int, int]]:
    """Return one ``(head_dim, m_real)`` probe per distinct ``(head_dim, TailConfig)`` rule."""
    probes: list[tuple[int, int]] = []
    for head_dim in (128, 256):
        prev_max_m = 0
        seen: set[Any] = set()
        for rule in rules:
            if rule.d != head_dim:
                continue
            if rule.max_m is None:
                m_real = max(256, prev_max_m + 1)
            else:
                m_real = 8 if prev_max_m < 8 <= rule.max_m else rule.max_m
                prev_max_m = max(prev_max_m, rule.max_m)
            assert match_rule(rules, head_dim=head_dim, m=m_real) == rule.cfg
            if rule.cfg not in seen:
                seen.add(rule.cfg)
                probes.append((head_dim, m_real))
    return probes


def decode_constexprs(
    *,
    head_dim: int,
    block_m: int,
    k_bpw: int,
    v_bpw: int,
    **overrides: Any,
) -> dict[str, Any]:
    """Build Trellis decode/prefill Gluon constexprs with shared defaults."""
    consts: dict[str, Any] = {
        "gqa": 8,
        "pack_gqa": True,
        "has_page_table": True,
        "is_sparse": False,
        "sparse_per_head": False,
        "sparse_per_query": False,
        "has_q_offsets": False,
        "has_win_left": False,
        "has_win_right": False,
        "has_tail_len": False,
        "block_m": block_m,
        "head_dim": head_dim,
        "page_tok": 64,
        "k_bpw": k_bpw,
        "v_bpw": v_bpw,
        "block_tokens": 4,
        "has_num_blocks": True,
        "has_union_mask": False,
        "sparse_group_q": 1,
        "is_fallback_m0": False,
        "fallback_m_pad": 1,
        "has_frozen_page_cap": False,
    }
    consts.update(overrides)
    return consts


def reduce_constexprs(
    *,
    backend: str,
    head_dim: int,
    block_s: int,
    fused_tail: bool,
    **overrides: Any,
) -> dict[str, Any]:
    """Build ``trellis_kv_split_reduce_unrotate_kernel`` constexprs with shared defaults."""
    consts: dict[str, Any] = {
        "gqa": 8,
        "pack_gqa": True,
        "head_dim": head_dim,
        "has_frozen": True,
        "has_tail": True,
        "has_sinks": True,
        "block_s": block_s,
        "frozen_per_query": False,
        "m_pad_per_q": 1,
        "frozen_group_q": 1,
        "frozen_flat": False,
        "has_gate": True,
        "gate_is_scalar": False,
        "gate_contig_d": True,
        "convrot_h4_groups": 0,
        "needs_stride64": False,
        "has_static_scale": False,
        "use_last_cta_quant": False,
        "num_heads_pad": 1,
        "accelerator_backend": backend,
        "recip_scale": backend == "hip",
        "pdl_wait": False,
        "pdl_launch_dependents": False,
        "pdl_max_grid_x": 0,
        "fused_tail": fused_tail,
        "has_tail_left": fused_tail,
        "has_tail_right": fused_tail,
        "sparse_tail": fused_tail,
        "sparse_per_head": fused_tail,
        "sparse_per_query": fused_tail,
        "tail_mask_words": 1,
        "block_tokens": 4,
        "has_num_pages": False,
    }
    consts.update(overrides)
    return consts


def assert_warp32_lane_layout(compiled: Any, *, expected_instr: str) -> None:
    """Assert every warp32 butterfly inline-asm op uses a 1:1 32-lane per-warp TTGIR layout."""
    ttgir: str = compiled.asm["ttgir"]
    layouts = dict(re.findall(r"#(blocked\d*|linear\d*|slice\d*)\s*=\s*(#ttg\.[^\n]+)", ttgir))
    hits = [line for line in ttgir.splitlines() if expected_instr in line]
    assert hits, f"Expected {expected_instr!r} in TTGIR"
    for line in hits:
        match = re.search(r"tensor<([^>]+)>", line)
        assert match is not None, f"Missing tensor type on warp32 op: {line}"
        ty = match.group(1)
        assert ty.startswith("32x"), f"Expected 32-lane tensor on warp32 op, got {ty}"
        lref = re.search(r"#(blocked\d*|linear\d*|slice\d*)", ty)
        assert lref is not None, f"Missing layout ref on warp32 op: {ty}"
        ldef = layouts.get(lref.group(1), "")
        ok_blocked = "sizePerThread = [1]" in ldef and "threadsPerWarp = [32]" in ldef
        ok_linear = (
            "register = []" in ldef
            and "lane = [[1], [2], [4], [8], [16]]" in ldef
            and "warp = []" in ldef
        )
        assert ok_blocked or ok_linear, (
            f"Unsafe non-1:1 warp32 layout {ldef!r} on {expected_instr!r}: {line}"
        )


def make_attention_inputs(inputs_cls: Any, **overrides: Any) -> Any:
    """Construct a Trellis ``AttentionInputs`` with compact defaults and per-test overrides."""
    fields: dict[str, Any] = {
        "batch": 1,
        "seq_q": 1,
        "q_heads": 16,
        "kv_heads": 2,
        "head_dim": 128,
        "page_tokens": 64,
        "max_pages": 0,
        "max_blocks": 0,
        "tail_cap": 0,
        "has_frozen": True,
        "has_tail": False,
        "is_sparse": False,
        "sparse_per_query": False,
        "has_sparse_window": False,
        "block_tokens": 1,
        "frozen_left": -1,
        "use_fused_convrot": False,
        "needs_rot_buf": False,
    }
    fields.update(overrides)
    return inputs_cls(**fields)
