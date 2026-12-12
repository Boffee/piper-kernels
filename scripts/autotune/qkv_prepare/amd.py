"""AMD RDNA4 Model C autotuning stage definitions for ``prepare_attention_qkv``."""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._qkv_prepare._amd import tuning as amd_tuning
from piper_kernels.attention._qkv_prepare._tuning import (
    PrepareConfig,
    PrepareRule,
    match_prepare_config,
)

from ..engine import StageDefinition, StageHarness, register_stage
from ._harness import (
    PREPARE_SPACE,
    QKV_PREPARE_SHAPES,
    build_prepare_harness,
    build_prepare_rules,
)


def _prepare_amd(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], PrepareConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    return build_prepare_harness(dev, target, pdl_max_tokens=0)


PREPARE = register_stage(
    StageDefinition[tuple[int, int], PrepareConfig](
        stage_id="qkv_prepare.prepare",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 prepare_attention_qkv (num_warps, tokens_per_cta) rules across "
            "head_dim 64..1024 and token counts 1..4096 with AMDGPU spill verification."
        ),
        tuning=amd_tuning,
        rules_field="prepare",
        shapes=QKV_PREPARE_SHAPES,
        space=PREPARE_SPACE,
        spill_key=lambda s, c: (s[0], c.num_warps, c.tokens_per_cta == 1),
        prod_cfg=lambda arch, s: match_prepare_config(
            arch.prepare.rules, head_dim=s[0], total_tokens=s[1]
        ),
        build_rules=build_prepare_rules,
        candidate_rule=lambda s, c: PrepareRule(max_head_dim=s[0], max_tokens=s[1], cfg=c),
        prepare=_prepare_amd,
        coarse_anchor_only=False,
    )
)

__all__ = ["PREPARE"]
