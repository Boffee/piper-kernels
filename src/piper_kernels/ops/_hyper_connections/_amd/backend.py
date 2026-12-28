"""AMD RDNA4 HIP 1-shot planner backend bridging V2 ``tuning.json`` to HC plans."""

from __future__ import annotations

from functools import partial

from piper_kernels._triton.targets import AcceleratorTarget, resolve_multiprocessor_count

from .._planning import BaseHyperConnectionsBackend, next_pow2
from ..contracts import HcPrepareInputs, HcPrepareInt8M1Plan
from .launch import INT8_M1_ALIGN_BYTES, AmdInt8M1Launch, launch_int8_m1
from .tuning import AmdArchTuning, resolve_arch_tuning


class AmdHyperConnectionsBackend(BaseHyperConnectionsBackend[AmdArchTuning]):
    """1-shot AMD RDNA4 Hyper-Connections planner bound to ``tuning.json`` or an override."""

    _vendor_name = "AMD"
    _lds_only_fences = True
    _prep_default_warps = 4
    _reduce_num_stages = 1

    def _lookup_arch(self, target: AcceleratorTarget) -> AmdArchTuning | None:
        return resolve_arch_tuning(target)

    def plan_int8_m1(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareInt8M1Plan:
        """Resolve AMD RDNA4 2-kernel ``M=1`` ConvRot INT8 ``v_dot4`` plan and launcher."""
        arch = self._resolve_arch(target)
        down = arch.int8_m1_down
        up = arch.int8_m1_up
        flat_dim = inputs.num_streams * inputs.hidden_dim

        down_block_k = min(down.block_k, max(256, next_pow2(flat_dim)))
        down_num_warps = down_block_k // 256
        up_block_r = min(1024, max(256, next_pow2(inputs.rank)))
        block_g = next_pow2(inputs.num_streams)
        # Wide rank (> 256) doubles per-wave VGPR accumulators; cap packed gh <= 16 for 0B spills.
        max_gh = up.block_size if up_block_r <= 256 else min(up.block_size, 16)
        up_block_h = max(1, min(16, max_gh // block_g))
        spec = AmdInt8M1Launch(
            down_block_n=down.block_n,
            down_block_k=down_block_k,
            down_num_warps=down_num_warps,
            down_num_stages=down.num_stages,
            up_block_h=up_block_h,
            up_block_r_u32=up_block_r // 4,
            up_num_warps=up_block_r // 256,
            up_num_stages=up.num_stages,
            num_wgps=resolve_multiprocessor_count(target, num_sms),
        )
        return HcPrepareInt8M1Plan(
            align_bytes=INT8_M1_ALIGN_BYTES,
            launch=partial(launch_int8_m1, spec=spec),
            spec=spec,
        )


def make_backend(arch: AmdArchTuning | None = None) -> AmdHyperConnectionsBackend:
    """Construct an AMD RDNA4 Hyper-Connections planner bound to ``arch`` or ``tuning.json``."""
    return AmdHyperConnectionsBackend(arch=arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "AmdHyperConnectionsBackend",
    "make_backend",
]
