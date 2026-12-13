"""AMD RDNA4 Model C autotuning stages for ``SlotCache``."""

from __future__ import annotations

from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.cache._slot_cache._amd import backend as amd_backend
from piper_kernels.cache._slot_cache._amd import tuning as amd_tuning
from piper_kernels.cache._slot_cache._tuning import (
    EwmaConfig,
    S3FifoConfig,
    TransferConfig,
    WavesConfig,
)

from ..engine import StageDefinition, StageHarness, register_stage
from ._harness import (
    EWMA_SPACE,
    S3_FIFO_SPACE,
    TRANSFER_SPACE,
    WAVES_SPACE,
    build_ewma_harness,
    build_s3_fifo_harness,
    build_transfer_harness,
    build_waves_harness,
)


def _prepare_amd_ewma(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, EwmaConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, ewma=cfg)))
    return build_ewma_harness(dev, target, make_be=make_be)


def _prepare_amd_s3_fifo(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, S3FifoConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, s3_fifo=cfg)))
    return build_s3_fifo_harness(dev, target, make_be=make_be)


def _prepare_amd_transfer(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, TransferConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, transfer=cfg)))
    return build_transfer_harness(dev, target, make_be=make_be)


def _prepare_amd_waves(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, WavesConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, waves=cfg)))
    return build_waves_harness(dev, target, make_be=make_be)


EWMA = register_stage(
    StageDefinition[str, EwmaConfig](
        stage_id="slot_cache.ewma",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 EWMA fetch and rebalance directory planner scan block sizes and warps."
        ),
        tuning=amd_tuning,
        patch_field="ewma",
        shapes=("ewma",),
        space=EWMA_SPACE,
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, _s: arch.ewma,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_ewma,
        coarse_anchor_only=False,
    )
)

S3_FIFO = register_stage(
    StageDefinition[str, S3FifoConfig](
        stage_id="slot_cache.s3_fifo",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 S3-FIFO fetch and put directory planner tile/batch/scan widths and "
            "warps."
        ),
        tuning=amd_tuning,
        patch_field="s3_fifo",
        shapes=("s3_fifo",),
        space=S3_FIFO_SPACE,
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, _s: arch.s3_fifo,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_s3_fifo,
        coarse_anchor_only=False,
    )
)

TRANSFER = register_stage(
    StageDefinition[str, TransferConfig](
        stage_id="slot_cache.transfer",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 UVA byte-slab transfer and write-through block widths, warps, and grid."
        ),
        tuning=amd_tuning,
        patch_field="transfer",
        shapes=("transfer",),
        space=TRANSFER_SPACE,
        spill_key=lambda _s, c: (
            c.small_warps,
            c.medium_block_words,
            c.large_block_words,
            c.large_warps,
        ),
        prod_cfg=lambda arch, _s: arch.transfer,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_transfer,
        coarse_anchor_only=False,
    )
)

WAVES = register_stage(
    StageDefinition[str, WavesConfig](
        stage_id="slot_cache.waves",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 O(K) wave planner and transient scratch wave staging blocks and warps."
        ),
        tuning=amd_tuning,
        patch_field="waves",
        shapes=("waves",),
        space=WAVES_SPACE,
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, _s: arch.waves,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_waves,
        coarse_anchor_only=False,
    )
)

__all__ = ["EWMA", "S3_FIFO", "TRANSFER", "WAVES"]
