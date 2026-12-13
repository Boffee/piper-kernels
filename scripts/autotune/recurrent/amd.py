"""AMD RDNA4 Model C autotuning stages for recurrent ops (causal conv1d and Gated DeltaNet)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._recurrent._amd import backend as amd_backend
from piper_kernels.ops._recurrent._amd import tuning as amd_tuning
from piper_kernels.ops._recurrent._tuning import (
    Conv1dConfig,
    Conv1dRule,
    GdnChunkConfig,
    GdnChunkRule,
    match_conv1d_config,
    match_gdn_chunk_config,
)

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    collapse_runs,
    prune_subsumed_rules,
    register_stage,
)
from ._harness import (
    CONV1D_SHAPES,
    GdnWorkloadSpec,
    build_conv1d_harness,
    build_conv1d_rules,
    build_gdn_chunk_harness,
    build_gdn_chunk_rules,
    build_gdn_recurrent_harness,
)

_AMD_GDN_RECURRENT_SHAPES: tuple[tuple[int, int | None], ...] = (
    (64, None),
    (128, 3),
    (128, None),
    (256, None),
)

_AMD_GDN_CHUNK_DTYPE_ORDER: tuple[str, ...] = ("float32", "bfloat16")
_AMD_GDN_CHUNK_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("float32", 128, 32),
    ("float32", 128, 128),
    ("bfloat16", 64, 64),
    ("bfloat16", 64, 128),
    ("bfloat16", 128, 64),
    ("bfloat16", 128, 128),
)


def _amd_gdn_recurrent_seq_len(max_seq_len: int | None) -> int:
    return max_seq_len if max_seq_len is not None else 4


def _amd_gdn_recurrent_workloads(shape: tuple[int, int | None]) -> tuple[GdnWorkloadSpec, ...]:
    block_k, max_seq_len = shape
    seq_len = 1 if max_seq_len is not None else 4
    plain = GdnWorkloadSpec(
        batch=1,
        seq_len=seq_len,
        h_k=4,
        h_v=16,
        d_k=block_k,
        d_v=128,
        has_state=False,
        commit=True,
    )
    if block_k != 128:
        return (plain,)
    norm = GdnWorkloadSpec(
        batch=1,
        seq_len=seq_len,
        h_k=4,
        h_v=16,
        d_k=block_k,
        d_v=128,
        has_state=False,
        commit=True,
        has_rms_norm=True,
    )
    return (plain, norm)


def _amd_gdn_recurrent_spill_specs(shape: tuple[int, int | None]) -> tuple[GdnWorkloadSpec, ...]:
    block_k, max_seq_len = shape
    seq_len = 1 if max_seq_len is not None else 4
    base = GdnWorkloadSpec(
        batch=1,
        seq_len=seq_len,
        h_k=4,
        h_v=16,
        d_k=block_k,
        d_v=128,
        has_state=True,
        commit=True,
    )
    if block_k != 128:
        return (base,)
    norm = GdnWorkloadSpec(
        batch=1,
        seq_len=seq_len,
        h_k=4,
        h_v=16,
        d_k=block_k,
        d_v=128,
        has_state=True,
        commit=True,
        has_rms_norm=True,
    )
    return (base, norm)


def _build_amd_gdn_recurrent_rules(
    report: StageReport[tuple[int, int | None], amd_tuning.AmdGdnRecurrentConfig],
) -> tuple[amd_tuning.AmdGdnRecurrentRule, ...]:
    by_bk: dict[int, list[tuple[int | None, amd_tuning.AmdGdnRecurrentConfig]]] = defaultdict(list)
    for res in report.results:
        block_k, max_seq_len = res.shape
        by_bk[block_k].append((max_seq_len, res.winner))

    ordered_bks = sorted(by_bk)
    rules: list[amd_tuning.AmdGdnRecurrentRule] = []
    for bk_idx, block_k in enumerate(ordered_bks):
        rule_bk = None if bk_idx == len(ordered_bks) - 1 else block_k
        for sl_bound, cfg in collapse_runs(by_bk[block_k]):
            rules.append(
                amd_tuning.AmdGdnRecurrentRule(
                    max_block_k=rule_bk,
                    max_seq_len=sl_bound,
                    cfg=cfg,
                )
            )
    return tuple(
        prune_subsumed_rules(
            rules,
            exact=lambda _r: 0,
            bounds=lambda r: (r.max_block_k, r.max_seq_len),
            cfg=lambda r: r.cfg,
        )
    )


def _build_amd_gdn_chunk_rules(
    report: StageReport[tuple[str, int, int], GdnChunkConfig],
) -> tuple[GdnChunkRule, ...]:
    return build_gdn_chunk_rules(report, dtype_order=_AMD_GDN_CHUNK_DTYPE_ORDER)


def _prepare_amd_conv1d(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[int, Conv1dConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(
        lambda _channels, cfg: amd_backend.make_backend(
            replace(prod, conv1d=replace(prod.conv1d, rules=(Conv1dRule(cfg=cfg),)))
        )
    )
    return build_conv1d_harness(dev, target, make_be=make_be)


def _prepare_amd_gdn_recurrent(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int | None], amd_tuning.AmdGdnRecurrentConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(
        lambda _shape, cfg: amd_backend.make_backend(
            replace(
                prod,
                gdn_recurrent=replace(
                    prod.gdn_recurrent,
                    rules=(amd_tuning.AmdGdnRecurrentRule(cfg=cfg),),
                ),
            )
        )
    )
    return build_gdn_recurrent_harness(
        dev,
        target,
        workloads_for_shape=_amd_gdn_recurrent_workloads,
        spill_specs_for_shape=_amd_gdn_recurrent_spill_specs,
        make_be=make_be,
        seed_base=350,
    )


def _prepare_amd_gdn_chunk(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[str, int, int], GdnChunkConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(
        lambda _shape, cfg: amd_backend.make_backend(
            replace(prod, gdn_chunk=replace(prod.gdn_chunk, rules=(GdnChunkRule(cfg=cfg),)))
        )
    )
    return build_gdn_chunk_harness(dev, target, make_be=make_be, probe_fp16_with_bf16=True)


CONV1D = register_stage(
    StageDefinition[int, Conv1dConfig](
        stage_id="recurrent.conv1d",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 causal_conv1d channel tiles, step warps, and prefill block_t/warps "
            "across narrow (C=256) and wide (C=1024) channel tiers."
        ),
        tuning=amd_tuning,
        rules_field="conv1d",
        shapes=CONV1D_SHAPES,
        space=(
            CandidateFamily(
                Conv1dConfig,
                axes={
                    "block_c": (64, 128),
                    "step_warps": (2, 4),
                    "prefill_block_t": (16, 32),
                    "prefill_warps": Refine((2, 4, 8), coarse=4),
                },
            ),
        ),
        spill_key=lambda _channels, cfg: cfg,
        prod_cfg=lambda arch, channels: match_conv1d_config(arch.conv1d.rules, channels=channels),
        build_rules=build_conv1d_rules,
        candidate_rule=lambda channels, cfg: Conv1dRule(max_channels=channels, cfg=cfg),
        prepare=_prepare_amd_conv1d,
        coarse_anchor_only=False,
    )
)

GDN_RECURRENT = register_stage(
    StageDefinition[tuple[int, int | None], amd_tuning.AmdGdnRecurrentConfig](
        stage_id="recurrent.gdn_recurrent",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 recurrent GDN decode (block_v, num_warps, prefer_full_rms_norm) "
            "rules across block_k=64, 128 (short/multi-step), and 256."
        ),
        tuning=amd_tuning,
        rules_field="gdn_recurrent",
        shapes=_AMD_GDN_RECURRENT_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdGdnRecurrentConfig,
                name="AmdGdnRecurrentConfig[bk64]",
                when=Guard(
                    "block_k == 64 always prefers full-head RMSNorm fusion on RDNA4",
                    lambda _t, s: s[0] == 64,
                ),
                axes={
                    "block_v": (16, 32, 64),
                    "num_warps": (2, 4, 8),
                    "prefer_full_rms_norm": True,
                },
            ),
            CandidateFamily(
                amd_tuning.AmdGdnRecurrentConfig,
                name="AmdGdnRecurrentConfig[bk128]",
                when=Guard(
                    "block_k == 128 tunes V-tile, warps, and full-head RMSNorm fusion",
                    lambda _t, s: s[0] == 128,
                ),
                axes={
                    "block_v": (16, 32, 64),
                    "num_warps": (2, 4, 8),
                    "prefer_full_rms_norm": (False, True),
                },
            ),
            CandidateFamily(
                amd_tuning.AmdGdnRecurrentConfig,
                name="AmdGdnRecurrentConfig[bk256]",
                when=Guard(
                    "block_k == 256 runs split-V recurrent tiling without full-head RMSNorm",
                    lambda _t, s: s[0] == 256,
                ),
                axes={
                    "block_v": (16, 32, 64),
                    "num_warps": (2, 4, 8),
                    "prefer_full_rms_norm": False,
                },
            ),
        ),
        spill_key=lambda s, cfg: (s[0], cfg),
        prod_cfg=lambda arch, s: amd_tuning.match_gdn_recurrent_config(
            arch.gdn_recurrent.rules,
            block_k=s[0],
            seq_len=_amd_gdn_recurrent_seq_len(s[1]),
        ),
        build_rules=_build_amd_gdn_recurrent_rules,
        candidate_rule=lambda s, cfg: amd_tuning.AmdGdnRecurrentRule(
            max_block_k=s[0], max_seq_len=s[1], cfg=cfg
        ),
        prepare=_prepare_amd_gdn_recurrent,
        coarse_anchor_only=False,
    )
)

GDN_CHUNK = register_stage(
    StageDefinition[tuple[str, int, int], GdnChunkConfig](
        stage_id="recurrent.gdn_chunk",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 chunked GDN prefill prep, WY, scan, and output tiling/warps "
            "across FP32 and 16-bit (BF16/FP16) buckets."
        ),
        tuning=amd_tuning,
        rules_field="gdn_chunk",
        shapes=_AMD_GDN_CHUNK_SHAPES,
        space=(
            CandidateFamily(
                GdnChunkConfig,
                name="GdnChunkConfig[rdna4_fp32]",
                when=Guard(
                    "RDNA4 FP32 chunked prefill uses single-stage FP32 tiles",
                    lambda _t, s: s[0] == "float32",
                ),
                axes={
                    "prep_block_t": (8, 16),
                    "tril_warps": 2,
                    "wy_block_d": 64,
                    "wy_warps": (4, 8),
                    "scan_block_v": (16, 32),
                    "scan_warps": Refine((4, 8), coarse=8),
                    "scan_stages": 1,
                    "out_pre_decay_q": False,
                    "out_block_k": (32, 64),
                    "out_block_v": (32, 64),
                    "out_warps": Refine((4, 8), coarse=8),
                    "out_stages": 1,
                },
            ),
            CandidateFamily(
                GdnChunkConfig,
                name="GdnChunkConfig[rdna4_16bit]",
                when=Guard(
                    "RDNA4 16-bit chunked prefill tunes WY, scan, and output tiles/warps",
                    lambda _t, s: s[0] != "float32",
                ),
                axes={
                    "prep_block_t": Refine((8, 16), coarse=8),
                    "tril_warps": 2,
                    "wy_block_d": (64, 128),
                    "wy_warps": Refine((4, 8), coarse=8),
                    "scan_block_v": (16, 32, 64),
                    "scan_warps": (4, 8),
                    "scan_stages": 1,
                    "out_pre_decay_q": False,
                    "out_block_k": Refine((32, 64), coarse=64),
                    "out_block_v": (64, 128),
                    "out_warps": (4, 8),
                    "out_stages": 1,
                },
            ),
        ),
        spill_key=lambda s, cfg: (s[0], s[1], cfg),
        prod_cfg=lambda arch, s: match_gdn_chunk_config(
            arch.gdn_chunk.rules, dtype=s[0], block_k=s[1], d_v=s[2]
        ),
        build_rules=_build_amd_gdn_chunk_rules,
        candidate_rule=lambda s, cfg: GdnChunkRule(
            dtype=s[0], max_block_k=s[1], max_d_v=s[2], cfg=cfg
        ),
        prepare=_prepare_amd_gdn_chunk,
        coarse_anchor_only=False,
    )
)

__all__ = ["CONV1D", "GDN_CHUNK", "GDN_RECURRENT"]
