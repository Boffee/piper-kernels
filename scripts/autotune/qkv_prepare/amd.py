"""AMD RDNA4 Model C autotuning stage definitions for ``prepare_attention_qkv``."""

from __future__ import annotations

from piper_kernels.attention._qkv_prepare._amd import tuning as amd_tuning

from ._harness import register_prepare_stage

PREPARE = register_prepare_stage(
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 prepare_attention_qkv (num_warps, tokens_per_cta) rules across "
        "head_dim 64..1024 and token counts 1..4096 with AMDGPU spill verification."
    ),
    tuning=amd_tuning,
    resolve_arch_tuning=amd_tuning.resolve_arch_tuning,
)

__all__ = ["PREPARE"]
