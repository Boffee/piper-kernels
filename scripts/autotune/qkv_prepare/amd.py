"""AMD RDNA4 V2 autotune stage for ``prepare_attention_qkv``."""

from __future__ import annotations

from piper_kernels.attention._qkv_prepare._amd import backend as amd_backend
from piper_kernels.attention._qkv_prepare._amd import tuning as amd_tuning

from .._v2 import prepare_trait_field, register_trait_stage
from ._harness import build_prepare_trait_harness

PREPARE = register_trait_stage(
    stage_id="qkv_prepare.prepare",
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 prepare_attention_qkv TraitTable[BlockConfig] across "
        "head_dim buckets 64..1024 with AMDGPU spill verification."
    ),
    tuning=amd_tuning,
    stage_field="prepare",
    prepare=prepare_trait_field(
        tuning=amd_tuning,
        make_backend=amd_backend.make_backend,
        stage_field="prepare",
        build_harness=build_prepare_trait_harness,
    ),
)

__all__ = ["PREPARE"]
