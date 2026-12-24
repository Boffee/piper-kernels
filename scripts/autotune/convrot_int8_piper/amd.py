"""AMD RDNA4 V2 autotuning stages for sparse ConvRot INT8 Q/K/V projections."""

from __future__ import annotations

from piper_kernels.attention._projected.convrot.int8_piper._amd import (
    backend as amd_backend,
)
from piper_kernels.attention._projected.convrot.int8_piper._amd import (
    tuning as amd_tuning,
)

from ._harness import register_projection_stage

QUERY = register_projection_stage(
    "query",
    backends=("hip",),
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
    packed_amd=True,
    description=(
        "Tune AMD RDNA4 ConvRot INT8 sparse-Piper query Triton TraitTable[TileConfig] "
        "across D=64/128."
    ),
    seed_base=2100,
)
KEY = register_projection_stage(
    "key",
    backends=("hip",),
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
    packed_amd=True,
    description=(
        "Tune AMD RDNA4 ConvRot INT8 sparse-Piper key Triton TraitTable[TileConfig] "
        "across D=64/128."
    ),
    seed_base=2200,
)
VALUE = register_projection_stage(
    "value",
    backends=("hip",),
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
    packed_amd=True,
    description=(
        "Tune AMD RDNA4 ConvRot INT8 sparse-Piper value Triton TraitTable[TileConfig] "
        "across D=64/128."
    ),
    seed_base=2300,
)

__all__ = ["KEY", "QUERY", "VALUE"]
