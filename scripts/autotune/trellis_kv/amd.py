"""AMD gfx1200/gfx1201 Model C autotuning stage definitions for Trellis KV attention."""

from __future__ import annotations

from dataclasses import replace

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._trellis_kv._amd import backend as amd_backend
from piper_kernels.attention._trellis_kv._amd import tuning as amd_tuning
from piper_kernels.attention._trellis_kv._tuning import (
    Rule,
    SparseUnionConfig,
    TailConfig,
    validate_sparse_union_tuning,
)

from ..engine import (
    CandidateFamily,
    FixedCandidate,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    register_stage,
)
from ._harness import (
    REDUCE_SHAPES,
    SPARSE_UNION_MIN_GROUP_GUARD,
    SPARSE_UNION_SHAPES,
    TAIL_SHAPES,
    build_reduce_rules,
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


def _prepare_frozen(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], amd_tuning.FrozenConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    return prepare_frozen_stage(
        dev,
        make_be=lambda d, cfg: amd_backend.make_backend(
            replace(prod, frozen=replace(prod.frozen, rules=(Rule(d=d, cfg=cfg),)))
        ),
    )


FROZEN = register_stage(
    StageDefinition(
        stage_id="trellis_kv.frozen",
        backends=("hip",),
        description="Tune AMD frozen.rules using geomean across 2k, 8k, and 32k KV contexts.",
        tuning=amd_tuning,
        rules_field="frozen",
        shapes=tuple((d, m) for d in (128, 256) for m in (1, 8, 16, 32, 64, 128, 256)),
        space=(
            CandidateFamily(
                amd_tuning.DecodeM0Config,
                when=Guard("decode kernel targets small M (<=32)", lambda _t, s: s[1] <= 32),
                axes={
                    "bm": 16,
                    "tile": 32,
                    "warps": lambda _t, s: (s[0] // 128,),
                    "ctas_per_wgp": Refine((4, 6, 8, 12), coarse=8),
                },
            ),
            CandidateFamily(
                amd_tuning.PrefillM1Config,
                axes={
                    ("bm", "warps"): ((64, 4), (128, 8), (256, 16)),
                    "tile": 64,
                    "ctas_per_wgp": Refine((1, 2, 4, 6), coarse=2),
                },
            ),
        ),
        prod_cfg=lambda arch, s: amd_tuning.match_rule(arch.frozen.rules, head_dim=s[0], m=s[1]),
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
    return prepare_tail_stage(
        dev,
        make_be=lambda d, cfg: amd_backend.make_backend(
            replace(
                prod,
                tail=replace(
                    prod.tail,
                    fused_max_cap=0,
                    fused_max_cap_m1=0,
                    rules=(Rule(d=d, cfg=cfg),),
                ),
            )
        ),
    )


TAIL = register_stage(
    StageDefinition(
        stage_id="trellis_kv.tail",
        backends=("hip",),
        description="Tune AMD tail.rules with worst-case 3-regime sparse+window spill inspection.",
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
        description="Tune AMD reduce.rules (BLOCK_S, warps) across split_k=4..32 (D=128/256).",
        tuning=amd_tuning,
        rules_field="reduce",
        shapes=REDUCE_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.ReduceConfig,
                axes={"block_s": (4, 8, 16, 32), "warps": (1, 2, 4, 8)},
                derive={"last_cta_warps": lambda _t, _s, f: max(4, f["warps"])},
            ),
        ),
        prod_cfg=lambda arch, sk: amd_tuning.match_split_k_rule(
            arch.reduce.rules, has_frozen=True, split_k=sk
        ),
        build_rules=build_reduce_rules,
        prepare=prepare_reduce_stage,
    )
)


# ---------------------------------------------------------------------------
# AMD sparse block union (report-only)
# ---------------------------------------------------------------------------


def _validate_sparse_cand(
    _target: AcceleratorTarget,
    _shape: tuple[int, int, int, int],
    cfg: SparseUnionConfig,
) -> None:
    validate_sparse_union_tuning(
        amd_tuning.SparseUnionTuning(
            max_warps=8, rules=(amd_tuning.SparseUnionRule(per_query=True, cfg=cfg),)
        ),
        allowed_bms=(64, 128, 256),
        max_hash_ucap=_HASH_UCAP,
        vendor="AMD",
    )


def _prepare_sparse_union(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int, int, int], SparseUnionConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    return prepare_sparse_union_stage(
        dev,
        make_be=lambda cfg: amd_backend.make_backend(
            replace(
                prod,
                sparse_union=replace(
                    prod.sparse_union,
                    rules=(amd_tuning.SparseUnionRule(per_query=True, cfg=cfg),),
                ),
            )
        ),
    )


SPARSE_UNION = register_stage(
    StageDefinition(
        stage_id="trellis_kv.sparse_union",
        backends=("hip",),
        description="Tune AMD per-query sparse_union across low- and moderate-drift regimes.",
        tuning=amd_tuning,
        rules_field=None,
        shapes=SPARSE_UNION_SHAPES,
        space=(
            FixedCandidate(None, reason="baseline without sparse block union"),
            CandidateFamily(
                amd_tuning.SparseUnionHashConfig,
                when=Guard(
                    "requires >=2x block budget within AMD hash u_cap (2560) "
                    "and >=2 grouped queries",
                    lambda _t, s: s[3] * 2 <= _HASH_UCAP and min(32, 256 // s[1], s[2]) >= 2,
                ),
                axes={
                    "bm": (64, 128, 256),
                    "max_gq": (16, 32),
                    "max_ucap": _HASH_UCAP,
                    "max_ratio": Refine(
                        lambda _t, s: tuple(
                            r for r in (2, 3, 4, 5, 6, 8) if r * s[3] <= _HASH_UCAP
                        ),
                        coarse=lambda _t, _s, vals: vals[-1],
                    ),
                },
                where=(SPARSE_UNION_MIN_GROUP_GUARD,),
            ),
            CandidateFamily(
                amd_tuning.SparseUnionBitonicConfig,
                when=Guard(
                    "requires >=2x block budget within bitonic pad cap (8192) "
                    "and >=2 grouped queries",
                    lambda _t, s: s[3] * 2 <= 8192 and min(16, 64 // s[1], s[2]) >= 2,
                ),
                axes={"bm": 64, "max_gq": 16, "max_ratio": 2, "max_pad": 8192},
            ),
        ),
        prod_cfg=match_sparse_union_prod,
        validate_candidate=_validate_sparse_cand,
        prepare=_prepare_sparse_union,
    )
)
