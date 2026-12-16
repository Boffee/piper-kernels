"""NVIDIA Model C autotuning stages for recurrent ops (``causal_conv1d``, ``gated_delta_net``)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._recurrent._nvidia import backend as nv_backend
from piper_kernels.ops._recurrent._nvidia import tuning as nv_tuning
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

_NV = VendorPlugin(("cuda",), nv_tuning, nv_tuning.resolve_arch_tuning, nv_backend.make_backend)

_NV_GDN_RECURRENT_SHAPES: tuple[tuple[int, int | None], ...] = (
    (64, 1),
    (64, None),
    (128, 1),
    (128, None),
    (256, 1),
    (256, None),
)

_NV_GDN_CHUNK_DTYPE_ORDER: tuple[str, ...] = ("float32", "bfloat16", "float16")
_NV_GDN_CHUNK_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("float32", 128, 128),
    ("bfloat16", 64, 64),
    ("bfloat16", 64, 128),
    ("bfloat16", 128, 64),
    ("bfloat16", 128, 128),
    ("float16", 64, 128),
    ("float16", 128, 128),
)


def _nv_gdn_recurrent_seq_len(max_seq_len: int | None) -> int:
    return max_seq_len if max_seq_len is not None else 4


def _nv_gdn_recurrent_specs(
    shape: tuple[int, int | None], *, has_state: bool
) -> tuple[GdnWorkloadSpec, ...]:
    block_k, max_seq_len = shape
    seq_len = _nv_gdn_recurrent_seq_len(max_seq_len)
    base = GdnWorkloadSpec(
        batch=1,
        seq_len=seq_len,
        h_k=4,
        h_v=16,
        d_k=block_k,
        d_v=128,
        has_state=has_state,
        commit=True,
        has_rms_norm=True,
    )
    if block_k == 64:
        return (base, replace(base, d_v=64, has_rms_norm=True))
    if block_k == 128:
        return (
            base,
            replace(base, seq_len=4, has_state=True, commit=False, has_rms_norm=False),
        )
    return (base,)


def _build_nv_gdn_recurrent_rules(
    report: StageReport[tuple[int, int | None], nv_tuning.NvidiaGdnRecurrentConfig],
) -> tuple[nv_tuning.NvidiaGdnRecurrentRule, ...]:
    by_bk: dict[int, list[tuple[int | None, nv_tuning.NvidiaGdnRecurrentConfig]]] = defaultdict(
        list
    )
    for res in report.results:
        block_k, max_seq_len = res.shape
        by_bk[block_k].append((max_seq_len, res.winner))

    ordered_bks = sorted(by_bk)
    rules: list[nv_tuning.NvidiaGdnRecurrentRule] = []
    for bk_idx, block_k in enumerate(ordered_bks):
        rule_bk = None if bk_idx == len(ordered_bks) - 1 else block_k
        for sl_bound, cfg in collapse_runs(by_bk[block_k]):
            rules.append(
                nv_tuning.NvidiaGdnRecurrentRule(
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


def _prepare_nv_gdn_recurrent(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int | None], nv_tuning.NvidiaGdnRecurrentConfig]:
    return build_gdn_recurrent_harness(
        dev,
        target,
        workloads_for_shape=lambda s: _nv_gdn_recurrent_specs(s, has_state=True),
        spill_specs_for_shape=lambda s: _nv_gdn_recurrent_specs(s, has_state=True),
        make_be=_NV.rules_backend(
            target,
            "gdn_recurrent",
            lambda _s, cfg: nv_tuning.NvidiaGdnRecurrentRule(cfg=cfg),
        ),
        seed_base=300,
    )


CONV1D = register_conv1d_stage(
    _NV,
    description=(
        "Tune NVIDIA causal_conv1d channel tiles, step warps, and prefill block_t/warps "
        "across narrow (C=256) and wide (C=1024) channel tiers."
    ),
    space=(
        CandidateFamily(
            Conv1dConfig,
            axes={
                "block_c": (64, 128),
                "step_warps": (2, 4),
                "prefill_block_t": (16, 32, 64),
                "prefill_warps": Refine((2, 4, 8), coarse=4),
            },
        ),
    ),
)

GDN_RECURRENT = register_stage(
    StageDefinition[tuple[int, int | None], nv_tuning.NvidiaGdnRecurrentConfig](
        stage_id="recurrent.gdn_recurrent",
        backends=_NV.backends,
        description=(
            "Tune NVIDIA recurrent GDN decode (block_v, num_warps, wide-V verify, "
            "full/split-V RMSNorm fusion) rules across block_k=64, 128, and 256 and M=1/multi-step."
        ),
        tuning=_NV.tuning,
        rules_field="gdn_recurrent",
        shapes=_NV_GDN_RECURRENT_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaGdnRecurrentConfig,
                name="NvidiaGdnRecurrentConfig[bk64_full]",
                when=Guard(
                    "block_k == 64 full-head RMSNorm fusion for d_v <= rms_norm_max_d_v",
                    lambda _t, s: s[0] == 64,
                ),
                axes={
                    "block_v": (16, 32, 64),
                    "num_warps": (2, 4, 8),
                    "wide_v_verify_or_many_heads": False,
                    "prefer_full_rms_norm": True,
                    "fuse_norm_split_v": (False, True),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaGdnRecurrentConfig,
                name="NvidiaGdnRecurrentConfig[bk64_split_v]",
                when=Guard(
                    "block_k == 64 split-V tiling with optional wait-free split-V RMSNorm",
                    lambda _t, s: s[0] == 64,
                ),
                axes={
                    "block_v": (16, 32),
                    "num_warps": (2, 4, 8),
                    "wide_v_verify_or_many_heads": False,
                    "prefer_full_rms_norm": False,
                    "fuse_norm_split_v": (False, True),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaGdnRecurrentConfig,
                name="NvidiaGdnRecurrentConfig[bk128_narrow]",
                when=Guard(
                    "block_k == 128 with block_v == 16 supports wide-V verify and split-V RMSNorm",
                    lambda _t, s: s[0] == 128,
                ),
                axes={
                    "block_v": 16,
                    "num_warps": (2, 4, 8),
                    "wide_v_verify_or_many_heads": (False, True),
                    "prefer_full_rms_norm": False,
                    "fuse_norm_split_v": (False, True),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaGdnRecurrentConfig,
                name="NvidiaGdnRecurrentConfig[bk128_wide]",
                when=Guard(
                    "block_k == 128 with block_v >= 32 uses uniform V tiling",
                    lambda _t, s: s[0] == 128,
                ),
                axes={
                    "block_v": (32, 64),
                    "num_warps": (2, 4, 8),
                    "wide_v_verify_or_many_heads": False,
                    "prefer_full_rms_norm": False,
                    "fuse_norm_split_v": (False, True),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaGdnRecurrentConfig,
                name="NvidiaGdnRecurrentConfig[bk256]",
                when=Guard(
                    "block_k == 256 uses uniform split-V tiling with optional split-V RMSNorm",
                    lambda _t, s: s[0] == 256,
                ),
                axes={
                    "block_v": (16, 32, 64),
                    "num_warps": (2, 4, 8),
                    "wide_v_verify_or_many_heads": False,
                    "prefer_full_rms_norm": False,
                    "fuse_norm_split_v": (False, True),
                },
            ),
        ),
        spill_key=lambda s, cfg: (s[0], cfg),
        prod_cfg=lambda arch, s: nv_tuning.match_gdn_recurrent_config(
            arch.gdn_recurrent.rules,
            block_k=s[0],
            seq_len=_nv_gdn_recurrent_seq_len(s[1]),
        ),
        build_rules=_build_nv_gdn_recurrent_rules,
        candidate_rule=lambda s, cfg: nv_tuning.NvidiaGdnRecurrentRule(
            max_block_k=s[0], max_seq_len=s[1], cfg=cfg
        ),
        prepare=_prepare_nv_gdn_recurrent,
        coarse_anchor_only=False,
        use_cuda_graph=True,
    )
)

GDN_CHUNK = register_gdn_chunk_stage(
    _NV,
    description=(
        "Tune NVIDIA chunked GDN prefill prep, WY, scan, and output tiling/staging rules "
        "across FP32, BF16, and FP16."
    ),
    shapes=_NV_GDN_CHUNK_SHAPES,
    dtype_order=_NV_GDN_CHUNK_DTYPE_ORDER,
    space=(
        CandidateFamily(
            GdnChunkConfig,
            name="GdnChunkConfig[fp32]",
            when=Guard(
                "FP32 chunked prefill uses single-stage FP32-safe scan/output tiles",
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
            name="GdnChunkConfig[16bit]",
            when=Guard(
                "16-bit chunked prefill tunes scan/output tiling, pre-decayed Q, and stages",
                lambda _t, s: s[0] != "float32",
            ),
            axes={
                "prep_block_t": Refine((8, 16), coarse=16),
                "tril_warps": 2,
                "wy_block_d": 64,
                "wy_warps": Refine((4, 8), coarse=8),
                "scan_block_v": (16, 32),
                "scan_warps": Refine((4, 8), coarse=4),
                "scan_stages": (1, 2),
                "out_pre_decay_q": (False, True),
                "out_block_k": (32, 64),
                "out_block_v": (64, 128),
                "out_warps": Refine((4, 8), coarse=8),
                "out_stages": (2, 3),
            },
        ),
    ),
)

__all__ = ["CONV1D", "GDN_CHUNK", "GDN_RECURRENT"]
