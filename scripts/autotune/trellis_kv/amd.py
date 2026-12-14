"""AMD gfx1200/gfx1201 Model C autotuning stage definitions for Trellis KV attention."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import TrellisKVPagePool
from piper_kernels.attention._trellis_kv import kernels as trellis_kernels
from piper_kernels.attention._trellis_kv._amd import backend as amd_backend
from piper_kernels.attention._trellis_kv._amd import kernels as amd_kernels
from piper_kernels.attention._trellis_kv._amd import tuning as amd_tuning
from piper_kernels.attention._trellis_kv._tuning import (
    ReduceRule,
    Rule,
    SparseUnionConfig,
    TailConfig,
)
from piper_kernels.attention._trellis_kv.dispatch import freeze_trellis_kv_pages_dispatch

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    register_stage,
    triton_spills,
)
from ._harness import (
    KV_HEADS,
    REDUCE_SHAPES,
    SPARSE_UNION_SHAPES,
    TAIL_SHAPES,
    build_dm_rules,
    build_reduce_rules,
    build_sparse_union_rules,
    build_sparse_union_space,
    make_frozen_spill_probe,
    make_pool,
    match_sparse_union_prod,
    prepare_frozen_stage,
    prepare_reduce_stage,
    prepare_sparse_union_stage,
    prepare_tail_stage,
    run_attn,
)

_HASH_UCAP = amd_tuning.AMD_SPARSE_UNION_HASH_MAX_UCAP


# ---------------------------------------------------------------------------
# AMD frozen attention (writable -> frozen.rules)
# ---------------------------------------------------------------------------


def _frozen_kernel(cfg: amd_tuning.AmdFrozenConfig) -> object:
    if isinstance(cfg, amd_tuning.AmdDecodeM0Config):
        return amd_kernels.trellis_kv_decode_m0_amd_kernel
    return amd_kernels.trellis_kv_prefill_m1_amd_kernel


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
# AMD sparse block union (writable -> sparse_union.rules)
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
        description="Tune AMD per-query and shared sparse_union.rules across gqa=4/8/16.",
        tuning=amd_tuning,
        rules_field="sparse_union",
        shapes=SPARSE_UNION_SHAPES,
        space=build_sparse_union_space(
            vendor="AMD",
            allowed_bms=(64, 128, 256),
            max_hash_ucap=_HASH_UCAP,
            bitonic_max_pad=8192,
            bitonic_pad_label="8192",
        ),
        prod_cfg=match_sparse_union_prod,
        build_rules=build_sparse_union_rules,
        candidate_rule=lambda s, c: amd_tuning.SparseUnionRule(per_query=s[0], cfg=c),
        prepare=_prepare_sparse_union,
    )
)


# ---------------------------------------------------------------------------
# AMD Viterbi KV encoder (writable -> encoder)
# ---------------------------------------------------------------------------

_AMD_ENCODER_WORKLOADS: tuple[tuple[int, int, int], ...] = (
    (1, 128, 4),
    (4, 256, 4),
    (16, 128, 2),
    (16, 128, 3),
    (16, 128, 6),
    (16, 256, 3),
    (16, 256, 5),
    (64, 128, 4),
)
_AMD_ENCODER_SPILL_PROBES: tuple[tuple[int, int], ...] = ((128, 2), (128, 4), (256, 6))


def _prepare_amd_encoder(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdEncoderTuning]:
    prod = amd_tuning.resolve_arch_tuning(target)
    assert prod is not None

    @cache
    def make_be(cfg: amd_tuning.AmdEncoderTuning) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(replace(prod, encoder=cfg))

    def _runner(
        num_pages: int, d: int, bpw: int
    ) -> Callable[[amd_tuning.AmdEncoderTuning], torch.Tensor]:
        gen = torch.Generator(device=dev).manual_seed(550 + num_pages + d + bpw)
        k = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
        v = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
        pids = torch.arange(num_pages, dtype=torch.int32, device=dev)
        pool = TrellisKVPagePool.empty(
            num_pages, 2, d, page_tokens=64, key_bpw=bpw, value_bpw=bpw, device=dev
        )

        def _run(cfg: amd_tuning.AmdEncoderTuning) -> torch.Tensor:
            freeze_trellis_kv_pages_dispatch(
                k,
                v,
                pids,
                pool.key_bitstreams,
                pool.key_scale,
                pool.value_bitstreams,
                pool.value_scale,
                key_bpw=bpw,
                value_bpw=bpw,
                backend=make_be(cfg),
            )
            return pool.key_bitstreams

        return _run

    spill_runners = [_runner(1, d, bpw) for d, bpw in _AMD_ENCODER_SPILL_PROBES]

    def runners(_shape: str) -> list[Callable[[amd_tuning.AmdEncoderTuning], torch.Tensor]]:
        return [_runner(pages, d, bpw) for pages, d, bpw in _AMD_ENCODER_WORKLOADS]

    def spills(_shape: str, cfg: amd_tuning.AmdEncoderTuning) -> int:
        return triton_spills(
            amd_kernels.trellis_kv_viterbi_encode_paged_amd_kernel,
            [lambda fn=fn: fn(cfg) for fn in spill_runners],
            include_amd_sgpr=True,
        )

    return StageHarness(
        runners=runners,
        spills=spills,
        check=lambda ref, out: bool(torch.equal(ref, out)),
    )


ENCODER = register_stage(
    StageDefinition[str, amd_tuning.AmdEncoderTuning](
        stage_id="trellis_kv.encoder",
        backends=("hip",),
        description=(
            "Tune AMD Viterbi encoder rht_num_warps, l2_budget_mb, and wgp_max_threads with spills."
        ),
        tuning=amd_tuning,
        patch_field="encoder",
        shapes=("encoder",),
        space=(
            CandidateFamily(
                amd_tuning.AmdEncoderTuning,
                axes={
                    "rht_num_warps": (2, 4, 8),
                    "l2_budget_mb": (16, 24, 32),
                    "wgp_max_threads": (512, 768, 1024),
                },
                where=(
                    Guard(
                        "28-32 WGP scratch exceeds 24 MiB only when wgp_max_threads >= 1024",
                        lambda _t, _s, c: c.l2_budget_mb <= 24 or c.wgp_max_threads >= 1024,
                    ),
                ),
            ),
        ),
        spill_key=lambda _s, _c: True,
        prod_cfg=lambda arch, _s: arch.encoder,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_encoder,
        coarse_anchor_only=False,
    )
)


# ---------------------------------------------------------------------------
# AMD ConvRot quantization cutoff (writable -> quant)
# ---------------------------------------------------------------------------

_AMD_QUANT_WORKLOADS: tuple[tuple[int, int], ...] = (
    (1, 128),
    (4, 128),
    (8, 256),
    (16, 128),
    (32, 256),
    (64, 128),
)


def _prepare_amd_quant(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdQuantTuning]:
    prod = amd_tuning.resolve_arch_tuning(target)
    assert prod is not None
    pool = make_pool(dev, 128, 32)
    np_ = torch.tensor([32], dtype=torch.int32, device=dev)

    @cache
    def make_be(cfg: amd_tuning.AmdQuantTuning) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(replace(prod, quant=cfg))

    def _make_q(seq_q: int, seed: int) -> torch.Tensor:
        gen = torch.Generator(device=dev).manual_seed(seed)
        return torch.randn(
            (1, seq_q, KV_HEADS * 8, 128), generator=gen, device=dev, dtype=torch.bfloat16
        )

    q_probe = _make_q(1, 610)

    def runners(_shape: str) -> list[Callable[[amd_tuning.AmdQuantTuning], torch.Tensor]]:
        out: list[Callable[[amd_tuning.AmdQuantTuning], torch.Tensor]] = []
        for idx, (seq_q, gs) in enumerate(_AMD_QUANT_WORKLOADS):
            q = _make_q(seq_q, 620 + idx)

            def _make_runner(
                q_in: torch.Tensor = q, group_size: int = gs
            ) -> Callable[[amd_tuning.AmdQuantTuning], torch.Tensor]:
                def _run(cfg: amd_tuning.AmdQuantTuning) -> torch.Tensor:
                    return run_attn(
                        q_in,
                        backend=make_be(cfg),
                        pool=pool,
                        pages=(None, np_, 32),
                        convrot_group_size=group_size,
                    )

                return _run

            out.append(_make_runner())
        return out

    def spills(_shape: str, cfg: amd_tuning.AmdQuantTuning) -> int:
        if cfg.last_cta_max_tokens <= 0:
            return 0
        be = make_be(cfg)
        probes: list[Callable[[], object]] = [
            lambda group_size=gs: run_attn(
                q_probe,
                backend=be,
                pool=pool,
                pages=(None, np_, 32),
                convrot_group_size=group_size,
            )
            for gs in (128, 256)
        ]
        return triton_spills(
            trellis_kernels.trellis_kv_split_reduce_unrotate_kernel,
            probes,
            include_amd_sgpr=True,
        )

    return StageHarness(runners=runners, spills=spills)


QUANT = register_stage(
    StageDefinition[str, amd_tuning.AmdQuantTuning](
        stage_id="trellis_kv.quant",
        backends=("hip",),
        description=(
            "Tune AMD ConvRot quant.last_cta_max_tokens fused-epilogue vs parallel cutoff."
        ),
        tuning=amd_tuning,
        patch_field="quant",
        shapes=("quant",),
        space=(
            CandidateFamily(
                amd_tuning.AmdQuantTuning,
                axes={"last_cta_max_tokens": (0, 4, 8, 16, 32, 64)},
            ),
        ),
        spill_key=lambda _s, c: c.last_cta_max_tokens > 0,
        prod_cfg=lambda arch, _s: arch.quant,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_quant,
        coarse_anchor_only=False,
    )
)

__all__ = [
    "ENCODER",
    "FROZEN",
    "QUANT",
    "REDUCE",
    "SPARSE_UNION",
    "TAIL",
]
