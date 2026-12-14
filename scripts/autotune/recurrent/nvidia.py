"""NVIDIA Model C autotuning stages for recurrent ops (``causal_conv1d``, ``gated_delta_net``)."""

from __future__ import annotations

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
    compress_rules,
    register_stage,
)
from ._harness import (
    GdnWorkloadSpec,
    build_gdn_recurrent_harness,
    register_conv1d_stage,
    register_gdn_chunk_stage,
)

_NV = VendorPlugin(("cuda",), nv_tuning, nv_tuning.resolve_arch_tuning, nv_backend.make_backend)

_NV_GDN_RECURRENT_SHAPES: tuple[int, ...] = (64, 128, 256)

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


def _nv_gdn_recurrent_specs(block_k: int, *, has_state: bool) -> tuple[GdnWorkloadSpec, ...]:
    base = GdnWorkloadSpec(
        batch=1,
        seq_len=1,
        h_k=4,
        h_v=16,
        d_k=block_k,
        d_v=128,
        has_state=has_state,
        commit=True,
    )
    if block_k != 128:
        return (base,)
    return (base, replace(base, seq_len=4, has_state=True, commit=False))


def _build_nv_gdn_recurrent_rules(
    report: StageReport[int, nv_tuning.NvidiaGdnRecurrentConfig],
) -> tuple[nv_tuning.NvidiaGdnRecurrentRule, ...]:
    return tuple(
        nv_tuning.NvidiaGdnRecurrentRule(max_block_k=bound, cfg=cfg)
        for _exact, bound, cfg in compress_rules(
            report.results,
            exact_key=lambda _bk: 0,
            range_key=int,
        )
    )


def _prepare_nv_gdn_recurrent(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[int, nv_tuning.NvidiaGdnRecurrentConfig]:
    return build_gdn_recurrent_harness(
        dev,
        target,
        workloads_for_shape=lambda bk: _nv_gdn_recurrent_specs(bk, has_state=False),
        spill_specs_for_shape=lambda bk: _nv_gdn_recurrent_specs(bk, has_state=True),
        make_be=_NV.rules_backend(
            target,
            "gdn_recurrent",
            lambda _bk, cfg: nv_tuning.NvidiaGdnRecurrentRule(cfg=cfg),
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
    StageDefinition[int, nv_tuning.NvidiaGdnRecurrentConfig](
        stage_id="recurrent.gdn_recurrent",
        backends=_NV.backends,
        description=(
            "Tune NVIDIA recurrent GDN decode (block_v, num_warps, wide-V verify/many-heads) "
            "rules across block_k=64, 128, and 256."
        ),
        tuning=_NV.tuning,
        rules_field="gdn_recurrent",
        shapes=_NV_GDN_RECURRENT_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaGdnRecurrentConfig,
                name="NvidiaGdnRecurrentConfig[bk128_narrow]",
                when=Guard(
                    "block_k == 128 with block_v == 16 supports wide-V verify/many-heads",
                    lambda _t, bk: bk == 128,
                ),
                axes={
                    "block_v": 16,
                    "num_warps": (2, 4, 8),
                    "wide_v_verify_or_many_heads": (False, True),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaGdnRecurrentConfig,
                name="NvidiaGdnRecurrentConfig[bk128_wide]",
                when=Guard(
                    "block_k == 128 with block_v >= 32 uses uniform V tiling",
                    lambda _t, bk: bk == 128,
                ),
                axes={
                    "block_v": (32, 64),
                    "num_warps": (2, 4, 8),
                    "wide_v_verify_or_many_heads": False,
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaGdnRecurrentConfig,
                name="NvidiaGdnRecurrentConfig[other_bk]",
                when=Guard(
                    "block_k != 128 uses uniform recurrent tiling across verify and commit",
                    lambda _t, bk: bk != 128,
                ),
                axes={
                    "block_v": (16, 32, 64),
                    "num_warps": (2, 4, 8),
                    "wide_v_verify_or_many_heads": False,
                },
            ),
        ),
        spill_key=lambda bk, cfg: (bk, cfg),
        prod_cfg=lambda arch, bk: nv_tuning.match_gdn_recurrent_config(
            arch.gdn_recurrent.rules, block_k=bk
        ),
        build_rules=_build_nv_gdn_recurrent_rules,
        candidate_rule=lambda bk, cfg: nv_tuning.NvidiaGdnRecurrentRule(max_block_k=bk, cfg=cfg),
        prepare=_prepare_nv_gdn_recurrent,
        coarse_anchor_only=False,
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
