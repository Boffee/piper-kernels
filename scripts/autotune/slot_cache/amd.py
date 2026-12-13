"""AMD RDNA4 Model C autotuning stages for ``SlotCache``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.cache._slot_cache._amd import backend as amd_backend
from piper_kernels.cache._slot_cache._amd import tuning as amd_tuning
from piper_kernels.cache._slot_cache.contracts import SlotCacheBackend

from ._harness import register_shared_stages


def _bind_amd(target: AcceleratorTarget) -> Callable[[str, object], SlotCacheBackend]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    return lambda field, cfg: amd_backend.make_backend(replace(prod, **{field: cfg}))


EWMA, S3_FIFO, TRANSFER, WAVES = register_shared_stages(
    backends=("hip",),
    vendor_label="AMD RDNA4",
    tuning=amd_tuning,
    bind_target=_bind_amd,
)

__all__ = ["EWMA", "S3_FIFO", "TRANSFER", "WAVES"]
