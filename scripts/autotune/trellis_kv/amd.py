"""AMD gfx1200/gfx1201 Model C autotuning stage definitions for Trellis KV attention."""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._trellis_kv import triton as trellis_triton
from piper_kernels.attention._trellis_kv._amd import backend as amd_backend
from piper_kernels.attention._trellis_kv._amd import kernels as amd_kernels
from piper_kernels.attention._trellis_kv._amd import tuning as amd_tuning
from piper_kernels.attention._trellis_kv._tuning import (
    Rule,
    SparseUnionConfig,
    TailConfig,
    validate_sparse_union_tuning,
)

from .._precompile import is_capturing
from ..engine import (
    CandidateFamily,
    FixedCandidate,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    compiled_spills,
    register_stage,
)
from ._harness import (
    REDUCE_SHAPES,
    SPARSE_UNION_MIN_GROUP_GUARD,
    SPARSE_UNION_SHAPES,
    TAIL_SHAPES,
    build_reduce_rules,
    make_frozen_spill_probe,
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


def _frozen_kernel(cfg: amd_tuning.FrozenConfig) -> object:
    if isinstance(cfg, amd_tuning.DecodeM0Config):
        return amd_kernels._trellis_decode_m0_amd_kernel
    return amd_kernels._trellis_prefill_m1_amd_kernel


def _prepare_frozen(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], amd_tuning.FrozenConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)

    @cache
    def make_be(d: int, cfg: amd_tuning.FrozenConfig) -> amd_backend.AmdBackend:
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
        prepare=_prepare_frozen,
    )
)


# ---------------------------------------------------------------------------
# AMD live-tail attention (writable -> tail.rules)
# ---------------------------------------------------------------------------


_TAIL_I64_SIG: dict[str, str] = {
    "q_ptr": "*bf16",
    "tk_ptr": "*bf16",
    "tv_ptr": "*bf16",
    "tail_len_ptr": "*i32",
    "tail_out_ptr": "*fp32",
    "tail_lse_ptr": "*fp32",
    "q_sb": "i64",
    "q_sh": "i64",
    "q_ss": "i64",
    "tk_sb": "i64",
    "tk_sh": "i64",
    "tk_st": "i64",
    "tv_sb": "i64",
    "tv_sh": "i64",
    "tv_st": "i64",
    "seq_q": "i32",
    "tail_cap": "i32",
    "M_pad_tail": "i32",
    "tail_split_k": "i32",
    "H_eff": "i32",
    "sm_scale": "fp32",
    "tail_left": "i64",
    "tail_right": "i64",
    "tail_mask_ptr": "*i32",
    "tm_sb": "i64",
    "tm_sh": "i64",
    "tm_sq": "i64",
    "mask_words": "i32",
}
_TAIL_I64_ATTRS = {(idx,): [["tt.divisibility", 16]] for idx in range(6)}


def _tail_i64_spills(arch: str, d: int, cfg: TailConfig) -> int:
    """Compile worst-case i64 (no pointer_range=32) tail regimes matching test_amd_compile.py."""
    gpu_target = GPUTarget("hip", arch, 32)
    worst = 0
    for sparse_tail, sparse_pq in ((False, False), (True, False), (True, True)):
        compiled = triton.compile(
            ASTSource(
                trellis_triton._live_tail_attn_kernel,
                _TAIL_I64_SIG,
                constexprs={
                    "GQA": 8,
                    "PACK_GQA": True,
                    "HAS_LEFT": True,
                    "HAS_RIGHT": True,
                    "BLOCK_M": cfg.bm,
                    "BLOCK_N": cfg.bn,
                    "D": d,
                    "SPARSE_TAIL": sparse_tail,
                    "SPARSE_PER_HEAD": sparse_tail,
                    "SPARSE_PER_QUERY": sparse_pq,
                },
                attrs=_TAIL_I64_ATTRS,
            ),
            target=gpu_target,
            options={"num_warps": cfg.warps, "num_stages": cfg.stages},
        )
        worst = max(worst, compiled_spills(compiled, include_amd_sgpr=True))
    return worst


def _prepare_tail(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], TailConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    base = prepare_tail_stage(
        dev,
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
    arch = "gfx1200" if target.is_hip_architecture("gfx1200") else "gfx1201"

    def spills(shape: tuple[int, int], cfg: TailConfig) -> int:
        rt_spills = base.spills(shape, cfg) if base.spills is not None else 0
        if is_capturing():
            return 0
        return max(rt_spills or 0, _tail_i64_spills(arch, shape[0], cfg))

    return StageHarness(runners=base.runners, check=base.check, spills=spills)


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
                amd_tuning.ReduceConfig,
                axes={"block_s": (4, 8, 16, 32), "warps": (1, 2, 4, 8)},
                derive={"last_cta_warps": lambda _t, _s, f: max(4, f["warps"])},
            ),
        ),
        spill_key=lambda _s, c: c,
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
    shape: tuple[bool, int, int, int, int],
    cfg: SparseUnionConfig,
) -> None:
    validate_sparse_union_tuning(
        amd_tuning.SparseUnionTuning(
            max_warps=8, rules=(amd_tuning.SparseUnionRule(per_query=shape[0], cfg=cfg),)
        ),
        allowed_bms=(64, 128, 256),
        max_hash_ucap=_HASH_UCAP,
        vendor="AMD",
    )


def _prepare_sparse_union(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[bool, int, int, int, int], SparseUnionConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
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
        space=(
            FixedCandidate(None, reason="baseline without sparse block union"),
            CandidateFamily(
                amd_tuning.SparseUnionHashConfig,
                when=Guard(
                    "per-query hash requires >=2x block budget within AMD u_cap (2560) "
                    "and >=2 grouped queries",
                    lambda _t, s: (
                        s[0] and s[4] * 2 <= _HASH_UCAP and min(32, 256 // s[2], s[3]) >= 2
                    ),
                ),
                axes={
                    "bm": (64, 128, 256),
                    "max_gq": (16, 32),
                    "max_ucap": _HASH_UCAP,
                    "max_ratio": Refine(
                        lambda _t, s: tuple(
                            r for r in (2, 3, 4, 5, 6, 8) if r * s[4] <= _HASH_UCAP
                        ),
                        coarse=lambda _t, _s, vals: vals[-1],
                    ),
                },
                where=(SPARSE_UNION_MIN_GROUP_GUARD,),
            ),
            CandidateFamily(
                amd_tuning.SparseUnionBitonicConfig,
                when=Guard(
                    "per-query bitonic requires >=2x block budget within pad cap (8192) "
                    "and >=2 grouped queries",
                    lambda _t, s: s[0] and s[4] * 2 <= 8192 and min(16, 64 // s[2], s[3]) >= 2,
                ),
                axes={"bm": 64, "max_gq": 16, "max_ratio": 2, "max_pad": 8192},
            ),
            CandidateFamily(
                amd_tuning.SparseUnionSharedConfig,
                when=Guard(
                    "shared-mask union applies when per_query=False with >=2 grouped queries",
                    lambda _t, s: (not s[0]) and min(32, 256 // s[2], s[3]) >= 2,
                ),
                axes={"bm": (64, 128, 256), "max_gq": (16, 32)},
                where=(SPARSE_UNION_MIN_GROUP_GUARD,),
            ),
        ),
        prod_cfg=match_sparse_union_prod,
        validate_candidate=_validate_sparse_cand,
        prepare=_prepare_sparse_union,
    )
)
