"""NVIDIA CUDA 1-shot planner backend bridging V2 ``tuning.json`` to Hyper-Connections plans."""

from __future__ import annotations

from functools import partial

from piper_kernels._triton.targets import AcceleratorTarget, resolve_compute_unit_count
from piper_kernels._tuning import clamp_pow2_block_size

from .._planning import BaseHyperConnectionsBackend, next_pow2
from ..contracts import HcPrepareInputs, HcPrepareInt8M1Plan
from .launch import INT8_M1_ALIGN_BYTES, NvidiaInt8M1Launch, launch_int8_m1
from .tuning import NvidiaArchTuning, resolve_arch_tuning, target_supports_pdl

_INT8_M1_MAX_SPLIT_K = 32


class NvidiaHyperConnectionsBackend(BaseHyperConnectionsBackend[NvidiaArchTuning]):
    """1-shot NVIDIA Hyper-Connections planner bound to ``tuning.json`` or an explicit override."""

    _vendor_name = "NVIDIA"

    def _lookup_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning | None:
        return resolve_arch_tuning(target)

    def _use_pdl(self, target: AcceleratorTarget) -> bool:
        return target_supports_pdl(target)

    def plan_int8_m1(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareInt8M1Plan:
        """Resolve NVIDIA 3-kernel ``M=1`` ConvRot INT8 ``dp4a`` plan and bound launcher."""
        arch = self._resolve_arch(target)
        down = arch.int8_m1_down
        up = arch.int8_m1_up
        flat_dim = inputs.num_streams * inputs.hidden_dim

        k_chunks = max(1, (flat_dim + down.block_k - 1) // down.block_k)
        active_split_k = min(_INT8_M1_MAX_SPLIT_K, k_chunks)
        reduce_split_k = next_pow2(active_split_k)
        block_g = next_pow2(inputs.num_streams)
        eff_cus = resolve_compute_unit_count(target, num_sms)
        up_block_h = clamp_pow2_block_size(
            max(1, up.block_size // block_g),
            items=inputs.hidden_dim,
            num_multiprocessors=eff_cus,
            target_ctas_per_mp=1,
        )
        reduce_block_r = min(1024, max(256, next_pow2(inputs.rank)))
        up_block_r_u32 = min(64, max(4, next_pow2(max(4, inputs.rank // 4))))
        spec = NvidiaInt8M1Launch(
            active_split_k=active_split_k,
            reduce_split_k=reduce_split_k,
            down_block_n=down.block_n,
            down_block_k=down.block_k,
            down_num_warps=down.num_warps,
            down_num_stages=down.num_stages,
            down_one_shot=active_split_k == k_chunks,
            reduce_block_r=reduce_block_r,
            reduce_num_warps=4,
            reduce_num_stages=2,
            up_block_h=up_block_h,
            up_block_r_u32=up_block_r_u32,
            up_num_warps=up.num_warps,
            up_num_stages=up.num_stages,
            use_pdl=target_supports_pdl(target),
        )
        return HcPrepareInt8M1Plan(
            align_bytes=INT8_M1_ALIGN_BYTES,
            launch=partial(launch_int8_m1, spec=spec),
            spec=spec,
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaHyperConnectionsBackend:
    """Construct an NVIDIA Hyper-Connections planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaHyperConnectionsBackend(arch=arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "NvidiaHyperConnectionsBackend",
    "make_backend",
]
