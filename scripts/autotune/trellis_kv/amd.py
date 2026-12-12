"""AMD gfx1200/gfx1201 Model C autotuning stage definitions for Trellis KV attention."""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._trellis_kv._amd import backend as amd_backend
from piper_kernels.attention._trellis_kv._amd import kernels as amd_kernels
from piper_kernels.attention._trellis_kv._amd import tuning as amd_tuning
from piper_kernels.attention._trellis_kv._tuning import (
    ReduceRule,
    Rule,
    SparseUnionConfig,
    TailConfig,
)

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    register_stage,
)
from ._harness import (
    REDUCE_SHAPES,
    SPARSE_UNION_SHAPES,
    TAIL_SHAPES,
    build_dm_rules,
    build_reduce_rules,
    build_sparse_union_space,
    make_frozen_spill_probe,
    make_sparse_union_validator,
    match_sparse_union_prod,
    prepare_frozen_stage,
    prepare_reduce_stage,
    prepare_sparse_union_stage,
    prepare_tail_stage,
)

_HASH_UCAP = amd_tuning.AMD_SPARSE_UNION_HASH_MAX_UCAP


# ---------------------------------------------------------------------------
# AMD frozen attention (writable -> frozen.rules)
# ---------------------------------------------------------------------------


def _frozen_kernel(cfg: amd_tuning.AmdFrozenConfig) -> object:
    if isinstance(cfg, amd_tuning.AmdDecodeM0Config):
        return amd_kernels.trellis_decode_m0_amd_kernel
    return amd_kernels.trellis_prefill_m1_amd_kernel


def _prepare_frozen(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], amd_tuning.AmdFrozenConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    assert prod is not None

    @cache
    def make_be(d: int, cfg: amd_tuning.AmdFrozenConfig) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(
            replace(prod, frozen=replace(prod.frozen, rules=(Rule(d=d, cfg=cfg),)))
        )

    spills = make_frozen_spill_probe(dev, kernel_for_cfg=_frozen_kernel, make_be=make_be)
    return prepare_frozen_stage(dev, make_be=make_be, spills_fn=spills)


FROZEN = register_stage(
    StageDefinition(
        stage_id="trellis_kv.frozen",
        backends=("hip",),
        description="Tune AMD frozen.rules across 2k/8k/32k x bpw=(4,6) with bpw=6 spill checks.",
        tuning=amd_tuning,
        rules_field="frozen",
        shapes=tuple((d, m) for d in (128, 256) for m in (1, 8, 16, 32, 64, 128, 256)),
        space=(
            CandidateFamily(
                amd_tuning.AmdDecodeM0Config,
                when=Guard("decode kernel targets small M (<=32)", lambda _t, s: s[1] <= 32),
                axes={
                    "bm": 16,
                    "tile": 32,
                    "warps": lambda _t, s: (s[0] // 128,),
                    "ctas_per_wgp": Refine((4, 6, 8, 12), coarse=8),
                },
            ),
            CandidateFamily(
                amd_tuning.AmdPrefillM1Config,
                when=Guard("prefill kernel targets M >= 16", lambda _t, s: s[1] >= 16),
                axes={
                    ("bm", "warps"): ((64, 4), (128, 8), (256, 16)),
                    "tile": 64,
                    "ctas_per_wgp": Refine((1, 2, 4, 6), coarse=2),
                },
            ),
        ),
        spill_key=lambda s, c: (s[0], type(c), c.bm, c.warps, c.tile),
        prod_cfg=lambda arch, s: amd_tuning.match_rule(arch.frozen.rules, head_dim=s[0], m=s[1]),
        build_rules=build_dm_rules,
        candidate_rule=lambda s, c: Rule(d=s[0], max_m=s[1], cfg=c),
        prepare=_prepare_frozen,
    )
)


# ---------------------------------------------------------------------------
# AMD live-tail attention (writable -> tail.rules)
# ---------------------------------------------------------------------------


def _prepare_tail(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], TailConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    assert prod is not None
    return prepare_tail_stage(
        dev,
        target,
        make_be=cache(
            lambda d, cfg: amd_backend.make_backend(
                replace(
                    prod,
                    tail=replace(
                        prod.tail,
                        fused_max_cap=0,
                        fused_max_cap_m1=0,
                        rules=(Rule(d=d, cfg=cfg),),
                    ),
                )
            )
        ),
    )


TAIL = register_stage(
    StageDefinition(
        stage_id="trellis_kv.tail",
        backends=("hip",),
        description="Tune AMD tail.rules across tail_len=64/256 with 3-regime spill checks.",
        tuning=amd_tuning,
        rules_field="tail",
        shapes=TAIL_SHAPES,
        space=(
            CandidateFamily(
                TailConfig,
                axes={
                    "bm": (16, 32, 64),
                    "bn": lambda _t, s: (16, 32, 64) if s[0] == 128 else (16, 32),
                    "warps": (2, 4, 8),
                    "stages": 1,
                },
                where=(
                    Guard(
                        "tile area <=2048 (D=128) or <=1024 (D=256) for RDNA4 LDS/VGPR budget",
                        lambda _t, s, c: c.bm * c.bn <= (2048 if s[0] == 128 else 1024),
                    ),
                ),
            ),
        ),
        spill_key=lambda s, c: (s[0], c),
        prod_cfg=lambda arch, s: amd_tuning.match_rule(arch.tail.rules, head_dim=s[0], m=s[1]),
        build_rules=build_dm_rules,
        candidate_rule=lambda s, c: Rule(d=s[0], max_m=s[1], cfg=c),
        prepare=_prepare_tail,
    )
)


# ---------------------------------------------------------------------------
# AMD Split-KV reduction (writable -> reduce.rules)
# ---------------------------------------------------------------------------


REDUCE = register_stage(
    StageDefinition(
        stage_id="trellis_kv.reduce",
        backends=("hip",),
        description="Tune AMD reduce.rules across decode+prefill and D=128/256 with spill checks.",
        tuning=amd_tuning,
        rules_field="reduce",
        shapes=REDUCE_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdReduceConfig,
                axes={"block_s": (4, 8, 16, 32), "warps": (1, 2, 4, 8)},
                derive={"last_cta_warps": lambda _t, _s, f: max(4, f["warps"])},
            ),
        ),
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, sk: amd_tuning.match_split_k_rule(
            arch.reduce.rules, has_frozen=True, split_k=sk
        ),
        build_rules=build_reduce_rules,
        candidate_rule=lambda sk, c: ReduceRule(max_split_k=sk, cfg=c),
        prepare=prepare_reduce_stage,
    )
)


# ---------------------------------------------------------------------------
# AMD sparse block union (report-only)
# ---------------------------------------------------------------------------


def _prepare_sparse_union(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[bool, int, int, int, int], SparseUnionConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    assert prod is not None
    return prepare_sparse_union_stage(
        dev,
        make_be=cache(
            lambda pq, cfg: amd_backend.make_backend(
                replace(
                    prod,
                    sparse_union=replace(
                        prod.sparse_union,
                        rules=(amd_tuning.SparseUnionRule(per_query=pq, cfg=cfg),),
                    ),
                )
            )
        ),
    )


SPARSE_UNION = register_stage(
    StageDefinition(
        stage_id="trellis_kv.sparse_union",
        backends=("hip",),
        description="Tune AMD per-query and shared sparse_union across gqa=4/8/16.",
        tuning=amd_tuning,
        rules_field=None,
        shapes=SPARSE_UNION_SHAPES,
        space=build_sparse_union_space(
            vendor="AMD",
            allowed_bms=(64, 128, 256),
            max_hash_ucap=_HASH_UCAP,
            bitonic_max_pad=8192,
            bitonic_pad_label="8192",
        ),
        prod_cfg=match_sparse_union_prod,
        validate_candidate=make_sparse_union_validator(
            vendor="AMD",
            max_warps=8,
            allowed_bms=(64, 128, 256),
            max_hash_ucap=_HASH_UCAP,
        ),
        prepare=_prepare_sparse_union,
    )
)

__all__ = [
    "FROZEN",
    "REDUCE",
    "SPARSE_UNION",
    "TAIL",
]
