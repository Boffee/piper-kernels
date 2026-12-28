"""AMD gfx1200/gfx1201 V2 autotuning stage definitions for Trellis KV attention."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig, DispatchThreshold
from piper_kernels.attention._trellis_kv import kernels as trellis_kernels
from piper_kernels.attention._trellis_kv._amd import backend as amd_backend
from piper_kernels.attention._trellis_kv._amd import kernels as amd_kernels
from piper_kernels.attention._trellis_kv._amd import tuning as amd_tuning
from piper_kernels.attention._trellis_kv.contracts import TrellisKVBackend
from piper_kernels.attention._trellis_kv.dispatch import freeze_trellis_kv_pages_dispatch

from .._v2 import prepare_fixed_field, register_fixed_stage, register_threshold_stage
from ..engine import StageHarness, all_launched_spills, default_int8_parity, resolve_prod_tuning
from ._harness import (
    KV_HEADS,
    make_encoder_runner,
    make_pool,
    register_frozen_wave_stages,
    register_fused_tail_threshold_stage,
    register_reduce_stage,
    register_sparse_union_stage,
    register_tail_wave_stages,
    run_attn,
)

_AMD_DECODE_PAGE_COUNTS: tuple[int, ...] = (32, 128, 512, 2048)
_AMD_PREFILL_PAGE_COUNTS: tuple[int, ...] = (32, 128, 512)


def _amd_reduce_workloads(split_k: int) -> tuple[tuple[int, int, int], ...]:
    """Return RDNA4 ``(kv_heads, gqa, seq_q)`` grids covering the 2048-warp SPI cliff & 128K."""
    if split_k <= 32:
        return ((KV_HEADS, 8, 1), (KV_HEADS, 8, 8), (KV_HEADS, 8, 16))
    if split_k <= 64:
        return ((1, 16, 1), (2, 16, 1), (2, 16, 2), (2, 16, 4))
    return ((1, 16, 1), (2, 16, 1), (2, 16, 2))


FROZEN_D128, FROZEN_D256 = register_frozen_wave_stages(
    backends=("hip",),
    vendor_name="AMD",
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
    page_counts_for_variant=lambda v: (
        _AMD_DECODE_PAGE_COUNTS if v == "decode_m0" else _AMD_PREFILL_PAGE_COUNTS
    ),
    # Guard bpw=6 VGPR/scratch spills on all frozen kernels; prefill_m1 bpw=6 windowed dense
    # has 0 scratch spills with up to 11 SGPR-to-VGPR lane spills, so enforce SGPR=0 on decode_m0.
    include_amd_sgpr=lambda cfg: cfg.variant == "decode_m0",
    spill_kernels=(
        amd_kernels.trellis_kv_decode_m0_amd_kernel,
        amd_kernels.trellis_kv_prefill_m1_amd_kernel,
    ),
)

TAIL_D128, TAIL_D256 = register_tail_wave_stages(
    backends=("hip",),
    vendor_name="AMD",
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
)

REDUCE = register_reduce_stage(
    backends=("hip",),
    vendor_name="AMD",
    tuning=amd_tuning,
    split_ks=(16, 32, 64, 128),
    workloads_for_split_k=_amd_reduce_workloads,
)

SPARSE_UNION = register_sparse_union_stage(
    backends=("hip",),
    vendor_name="AMD",
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
)

FUSED_TAIL_MAX_CAP = register_fused_tail_threshold_stage(
    backends=("hip",),
    vendor_name="AMD",
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
)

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


def _amd_encoder_parity(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Allow rare <=0.1% 1-ULP Viterbi tie-break diffs across ``rht_num_warps`` reduction trees."""
    if out.dtype != ref.dtype or out.shape != ref.shape:
        return False
    return int((ref != out).sum().item()) * 1000 <= ref.numel()


def _build_amd_encoder_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[BlockConfig], TrellisKVBackend],
) -> StageHarness[str, BlockConfig]:
    freeze_fn = freeze_trellis_kv_pages_dispatch

    def _runner(num_pages: int, d: int, bpw: int) -> Callable[[BlockConfig], torch.Tensor]:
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
        spills=lambda _s, cfg: all_launched_spills(
            target,
            [lambda fn=fn: fn(cfg) for fn in spill_runners],
        ),
        check=_amd_encoder_parity,
    )


ENCODER = register_fixed_stage(
    stage_id="trellis_kv.encoder",
    backends=("hip",),
    description="Tune AMD Viterbi encoder BlockConfig (wgp_max_threads, rht_num_warps).",
    tuning=amd_tuning,
    stage_field="encoder",
    prepare=prepare_fixed_field(
        tuning=amd_tuning,
        make_backend=amd_backend.make_backend,
        stage_field="encoder",
        build_harness=_build_amd_encoder_harness,
    ),
    use_cuda_graph=True,
    cold_l2=True,
)


def _prepare_last_cta_quant(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[int, bool]:
    prod = resolve_prod_tuning(amd_tuning.resolve_arch_tuning, target)
    pool_128 = make_pool(dev, 128, 32)
    pool_256 = make_pool(dev, 256, 32)
    np_ = torch.tensor([32], dtype=torch.int32, device=dev)

    @cache
    def _make_be(limit: int) -> TrellisKVBackend:
        return amd_backend.make_backend(
            replace(prod, last_cta_quant_max_tokens=DispatchThreshold(limit=limit))
        )

    @cache
    def _spill_probes(seq_q: int) -> tuple[Callable[[], torch.Tensor], ...]:
        probes: list[Callable[[], torch.Tensor]] = []
        for d, pool in ((128, pool_128), (256, pool_256)):
            gen = torch.Generator(device=dev).manual_seed(625 + d + seq_q * 13)
            q = torch.randn(
                (1, seq_q, KV_HEADS * 8, d), generator=gen, device=dev, dtype=torch.bfloat16
            )
            probes.append(
                lambda q=q, p=pool, sq=seq_q: run_attn(
                    q,
                    backend=_make_be(sq),
                    pool=p,
                    pages=(None, np_),
                    convrot_group_size=128,
                )
            )
        return tuple(probes)

    def runners(seq_q: int) -> list[Callable[[bool], torch.Tensor]]:
        out: list[Callable[[bool], torch.Tensor]] = []
        for gs in (128, 256):
            gen = torch.Generator(device=dev).manual_seed(620 + seq_q * 13 + gs)
            q = torch.randn(
                (1, seq_q, KV_HEADS * 8, 128), generator=gen, device=dev, dtype=torch.bfloat16
            )
            out.append(
                lambda on, q=q, gs=gs, sq=seq_q: run_attn(
                    q,
                    backend=_make_be(sq if on else 0),
                    pool=pool_128,
                    pages=(None, np_),
                    convrot_group_size=gs,
                )
            )
        return out

    def spills(seq_q: int, enabled: bool) -> int:
        if not enabled:
            return 0
        return all_launched_spills(
            target,
            _spill_probes(seq_q),
            kernels=(trellis_kernels.trellis_kv_split_reduce_unrotate_kernel,),
        )

    return StageHarness(runners=runners, spills=spills, check=default_int8_parity)


LAST_CTA_QUANT_MAX_TOKENS = register_threshold_stage(
    stage_id="trellis_kv.last_cta_quant_max_tokens",
    backends=("hip",),
    description="Tune AMD ConvRot last_cta_quant_max_tokens fused-epilogue vs parallel cutoff.",
    tuning=amd_tuning,
    stage_field="last_cta_quant_max_tokens",
    prepare=_prepare_last_cta_quant,
    min_probe=4,
    max_probe=512,
    enable_reason="fuse ConvRot INT8 quant into last CTA of reduce",
    disable_reason="launch parallel ConvRot INT8 quant kernel",
    use_cuda_graph=True,
    cold_l2=True,
)

__all__ = [
    "ENCODER",
    "FROZEN_D128",
    "FROZEN_D256",
    "FUSED_TAIL_MAX_CAP",
    "LAST_CTA_QUANT_MAX_TOKENS",
    "REDUCE",
    "SPARSE_UNION",
    "TAIL_D128",
    "TAIL_D256",
]
