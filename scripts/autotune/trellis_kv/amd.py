"""AMD gfx1200/gfx1201 Model C autotuning stage definitions for Trellis KV attention."""

from __future__ import annotations

from collections.abc import Callable

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._trellis_kv import kernels as trellis_kernels
from piper_kernels.attention._trellis_kv._amd import backend as amd_backend
from piper_kernels.attention._trellis_kv._amd import kernels as amd_kernels
from piper_kernels.attention._trellis_kv._amd import tuning as amd_tuning
from piper_kernels.attention._trellis_kv._tuning import Rule, TailConfig
from piper_kernels.attention._trellis_kv.dispatch import freeze_trellis_kv_pages_dispatch

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    VendorPlugin,
    build_workload_stage_harness,
    max_kernel_spills,
    register_stage,
)
from ._harness import (
    KV_HEADS,
    build_dm_rules,
    make_encoder_runner,
    make_frozen_spill_probe,
    make_pool,
    prepare_frozen_stage,
    register_reduce_stage,
    register_sparse_union_stage,
    register_tail_stage,
    run_attn,
)

_AMD = VendorPlugin(
    backends=("hip",),
    tuning=amd_tuning,
    resolve=amd_tuning.resolve_arch_tuning,
    make_backend=amd_backend.make_backend,
)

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
    make_be = _AMD.rules_backend(target, "frozen", lambda d, cfg: Rule(d=d, cfg=cfg))
    spills = make_frozen_spill_probe(dev, target, kernel_for_cfg=_frozen_kernel, make_be=make_be)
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
# AMD live-tail, Split-KV reduction, and sparse block union
# ---------------------------------------------------------------------------

TAIL = register_tail_stage(
    _AMD,
    vendor_name="AMD",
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
    tail_overrides={"fused_max_cap": 0, "fused_max_cap_m1": 0},
)

REDUCE = register_reduce_stage(
    _AMD,
    description="Tune AMD reduce.rules across decode+prefill and D=128/256 with spill checks.",
    space=(
        CandidateFamily(
            amd_tuning.AmdReduceConfig,
            axes={"block_s": (4, 8, 16, 32), "warps": (1, 2, 4, 8)},
            derive={"last_cta_warps": lambda _t, _s, f: max(4, f["warps"])},
        ),
    ),
)

SPARSE_UNION = register_sparse_union_stage(
    _AMD,
    vendor_name="AMD",
    allowed_bms=(64, 128, 256),
    max_hash_ucap=amd_tuning.AMD_SPARSE_UNION_HASH_MAX_UCAP,
    bitonic_max_pad=8192,
    bitonic_pad_label="8192",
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
    make_be = _AMD.field_backend(target, "encoder")
    freeze_fn = freeze_trellis_kv_pages_dispatch

    def _runner(
        num_pages: int, d: int, bpw: int
    ) -> Callable[[amd_tuning.AmdEncoderTuning], torch.Tensor]:
        return make_encoder_runner(
            dev,
            num_pages=num_pages,
            d=d,
            bpw=bpw,
            seed_base=550,
            make_be=make_be,
            freeze_fn=freeze_fn,
        )

    spill_runners = [_runner(1, d, bpw) for d, bpw in _AMD_ENCODER_SPILL_PROBES]
    return StageHarness(
        runners=lambda _s: [_runner(pages, d, bpw) for pages, d, bpw in _AMD_ENCODER_WORKLOADS],
        spills=lambda _s, cfg: max_kernel_spills(
            target,
            [
                (
                    amd_kernels.trellis_kv_viterbi_encode_paged_amd_kernel,
                    [lambda fn=fn: fn(cfg) for fn in spill_runners],
                )
            ],
        ),
        check=lambda ref, out: bool(torch.equal(ref, out)),
    )


ENCODER = _AMD.register_field_stage(
    stage_id="trellis_kv.encoder",
    description=(
        "Tune AMD Viterbi encoder rht_num_warps, l2_budget_mb, and wgp_max_threads with spills."
    ),
    patch_field="encoder",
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
    prepare=_prepare_amd_encoder,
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
    pool = make_pool(dev, 128, 32)
    np_ = torch.tensor([32], dtype=torch.int32, device=dev)

    def _make_fix(spec: tuple[int, int], seed: int) -> tuple[torch.Tensor, int]:
        seq_q, gs = spec
        gen = torch.Generator(device=dev).manual_seed(seed)
        q = torch.randn(
            (1, seq_q, KV_HEADS * 8, 128), generator=gen, device=dev, dtype=torch.bfloat16
        )
        return q, gs

    return build_workload_stage_harness(
        target,
        workloads=_AMD_QUANT_WORKLOADS,
        spill_pairs=lambda cfg: (
            ()
            if cfg.last_cta_max_tokens <= 0
            else ((trellis_kernels.trellis_kv_split_reduce_unrotate_kernel, ((1, 128), (1, 256))),)
        ),
        make_be=_AMD.field_backend(target, "quant"),
        make_fixture=_make_fix,
        run_fixture=lambda fix, be: run_attn(
            fix[0], backend=be, pool=pool, pages=(None, np_, 32), convrot_group_size=fix[1]
        ),
        seed_base=620,
    )


QUANT = _AMD.register_field_stage(
    stage_id="trellis_kv.quant",
    description="Tune AMD ConvRot quant.last_cta_max_tokens fused-epilogue vs parallel cutoff.",
    patch_field="quant",
    space=(
        CandidateFamily(
            amd_tuning.AmdQuantTuning,
            axes={"last_cta_max_tokens": (0, 4, 8, 16, 32, 64)},
        ),
    ),
    spill_key=lambda _s, c: c.last_cta_max_tokens > 0,
    prepare=_prepare_amd_quant,
)

__all__ = [
    "ENCODER",
    "FROZEN",
    "QUANT",
    "REDUCE",
    "SPARSE_UNION",
    "TAIL",
]
