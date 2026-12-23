"""AMD RDNA4 V2 autotune stage for ``prepare_attention_qkv``."""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig, TraitValue
from piper_kernels.attention._qkv_prepare._amd import tuning as amd_tuning

from .._v2 import register_trait_stage
from ..engine import StageHarness
from ._harness import build_prepare_trait_harness


def _prepare_amd_trait(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[TraitValue, ...], BlockConfig]:
    return build_prepare_trait_harness(dev, target)


PREPARE = register_trait_stage(
    stage_id="qkv_prepare.prepare",
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 prepare_attention_qkv TraitTable[BlockConfig] across "
        "head_dim buckets 64..1024 with AMDGPU spill verification."
    ),
    tuning=amd_tuning,
    stage_field="prepare",
    prepare=_prepare_amd_trait,
)

__all__ = ["PREPARE"]
