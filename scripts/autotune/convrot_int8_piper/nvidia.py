"""NVIDIA SM8x and SM12x V2 autotuning stages for sparse ConvRot INT8 Q/K/V projections."""

from __future__ import annotations

from piper_kernels.attention._projected.convrot.int8_piper._nvidia import (
    backend as nv_backend,
)
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import (
    tuning as nv_tuning,
)

from ._harness import register_projection_stage

QUERY = register_projection_stage(
    "query",
    backends=("cuda",),
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
    packed_amd=False,
    description=(
        "Tune NVIDIA SM8x/SM12x ConvRot INT8 sparse-Piper query Triton TraitTable[TileConfig] "
        "across D=64/128."
    ),
    seed_base=1100,
)
KEY = register_projection_stage(
    "key",
    backends=("cuda",),
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
    packed_amd=False,
    description=(
        "Tune NVIDIA SM8x/SM12x ConvRot INT8 sparse-Piper key Triton TraitTable[TileConfig] "
        "across D=64/128."
    ),
    seed_base=1200,
)
VALUE = register_projection_stage(
    "value",
    backends=("cuda",),
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
    packed_amd=False,
    description=(
        "Tune NVIDIA SM8x/SM12x ConvRot INT8 sparse-Piper value Triton TraitTable[TileConfig] "
        "across D=64/128."
    ),
    seed_base=1300,
)

__all__ = ["KEY", "QUERY", "VALUE"]
