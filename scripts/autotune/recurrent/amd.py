"""AMD RDNA4 Model C autotuning stages for recurrent ops (causal conv1d and Gated DeltaNet)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._recurrent._amd import backend as amd_backend
from piper_kernels.ops._recurrent._amd import tuning as amd_tuning
from piper_kernels.ops._recurrent._tuning import Conv1dConfig, GdnChunkConfig

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    collapse_runs,
    prune_subsumed_rules,
    register_stage,
)
from ._harness import (
    GdnWorkloadSpec,
    build_gdn_recurrent_harness,
    register_conv1d_stage,
    register_gdn_chunk_stage,
)

_AMD = VendorPlugin(("hip",), amd_tuning, amd_tuning.resolve_arch_tuning, amd_backend.make_backend)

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


def _amd_gdn_recurrent_specs(
    shape: tuple[int, int | None], *, has_state: bool
) -> tuple[GdnWorkloadSpec, ...]:
    block_k, max_seq_len = shape
    seq_len = 1 if max_seq_len is not None else 4
    base = GdnWorkloadSpec(
        batch=1,
        seq_len=seq_len,
        h_k=4,
        h_v=16,
        d_k=block_k,
        d_v=128,
        has_state=has_state,
        commit=True,
    )
    if block_k != 128:
        return (base,)
    return (base, replace(base, has_rms_norm=True))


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


def _prepare_amd_gdn_recurrent(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int | None], amd_tuning.AmdGdnRecurrentConfig]:
    return build_gdn_recurrent_harness(
        dev,
        target,
        workloads_for_shape=lambda s: _amd_gdn_recurrent_specs(s, has_state=False),
        spill_specs_for_shape=lambda s: _amd_gdn_recurrent_specs(s, has_state=True),
        make_be=_AMD.rules_backend(
            target,
            "gdn_recurrent",
            lambda _s, cfg: amd_tuning.AmdGdnRecurrentRule(cfg=cfg),
        ),
        seed_base=350,
    )


CONV1D = register_conv1d_stage(
    _AMD,
    description=(
        "Tune AMD RDNA4 causal_conv1d channel tiles, step warps, and prefill block_t/warps "
        "across narrow (C=256) and wide (C=1024) channel tiers."
    ),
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
)

GDN_RECURRENT = register_stage(
    StageDefinition[tuple[int, int | None], amd_tuning.AmdGdnRecurrentConfig](
        stage_id="recurrent.gdn_recurrent",
        backends=_AMD.backends,
        description=(
            "Tune AMD RDNA4 recurrent GDN decode (block_v, num_warps, prefer_full_rms_norm) "
            "rules across block_k=64, 128 (short/multi-step), and 256."
        ),
        tuning=_AMD.tuning,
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
                name="AmdGdnRecurrentConfig[bk128_full]",
                when=Guard(
                    "block_k == 128 full-head RMSNorm fusion",
                    lambda _t, s: s[0] == 128,
                ),
                axes={
                    "block_v": (16, 32, 64),
                    "num_warps": (2, 4, 8),
                    "prefer_full_rms_norm": True,
                    "fuse_norm_split_v": False,
                },
            ),
            CandidateFamily(
                amd_tuning.AmdGdnRecurrentConfig,
                name="AmdGdnRecurrentConfig[bk128_split_v]",
                when=Guard(
                    "block_k == 128 split-V tiling with optional wait-free split-V RMSNorm",
                    lambda _t, s: s[0] == 128,
                ),
                axes={
                    "block_v": (16, 32, 64),
                    "num_warps": (2, 4, 8),
                    "prefer_full_rms_norm": False,
                    "fuse_norm_split_v": (False, True),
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
                    "num_warps": (4, 8),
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

GDN_CHUNK = register_gdn_chunk_stage(
    _AMD,
    description=(
        "Tune AMD RDNA4 chunked GDN prefill prep, WY, scan, and output tiling/warps "
        "across FP32 and 16-bit (BF16/FP16) buckets."
    ),
    shapes=_AMD_GDN_CHUNK_SHAPES,
    dtype_order=_AMD_GDN_CHUNK_DTYPE_ORDER,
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
    probe_fp16_with_bf16=True,
)

__all__ = ["CONV1D", "GDN_CHUNK", "GDN_RECURRENT"]
