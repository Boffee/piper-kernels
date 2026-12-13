"""AMD RDNA4 HIP 1-shot planner backend bridging ``tuning.json`` to Hyper-Connections plans."""

from __future__ import annotations

from functools import partial

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    HcPrepareInputs,
    HcPrepareInt8M1Plan,
    HcPrepareM1Plan,
    HcPrepareTcPlan,
    MhcRmsProjInputs,
    MhcRmsProjPlan,
    snap_stream_aligned_split_k,
)
from .launch import INT8_M1_ALIGN_BYTES, AmdInt8M1Launch, launch_int8_m1
from .tuning import (
    AmdArchTuning,
    floor_pow2,
    match_mhc_proj_config,
    next_pow2,
    resolve_arch_tuning,
)


class AmdHyperConnectionsBackend:
    """1-shot AMD RDNA4 Hyper-Connections planner bound to ``tuning.json`` or an override."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"hyper_connections has no AMD tuning for {target}")
        return resolved if self._arch is None else self._arch

    def plan_dense_m1(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareM1Plan:
        """Resolve AMD RDNA4 2-kernel dense ``M=1`` ``hc_prepare`` launch plan."""
        cfg = self._resolve_arch(target).dense_m1
        flat_dim = inputs.num_streams * inputs.hidden_dim
        large_k = flat_dim >= 4096
        block_k = cfg.large_k_block_k if large_k else 256
        down_num_warps = cfg.large_k_down_warps if large_k else 1
        max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)
        # On ROCm/RDNA4, num_sms reports WGPs (2 CUs per WGP).
        cu_count = (num_sms if num_sms > 0 else 32) * 2
        desired_sk = cfg.small_n_split_k if inputs.n_down <= cu_count * 8 else cfg.large_n_split_k
        split_k = min(desired_sk, max(1, max_k_splits // 2))
        if flat_dim < 2 * block_k:
            split_k = 1
        split_k = floor_pow2(split_k)

        block_r = min(256, max(16, next_pow2(inputs.rank)))
        block_h = (
            cfg.large_h_up_block_h
            if inputs.hidden_dim >= 1024
            else (4 if inputs.hidden_dim >= 512 else 2)
        )
        return HcPrepareM1Plan(
            split_k=split_k,
            down_block_n=1,
            down_block_k=block_k,
            down_num_warps=down_num_warps,
            down_num_stages=cfg.down_num_stages,
            up_block_h=block_h,
            up_block_r=block_r,
            up_num_warps=cfg.up_num_warps,
            up_num_stages=cfg.up_num_stages,
        )

    def plan_dense_tc(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareTcPlan:
        """Resolve AMD RDNA4 3-kernel dense WMMA ``hc_prepare`` launch plan."""
        cfg = self._resolve_arch(target).dense_tc
        flat_dim = inputs.num_streams * inputs.hidden_dim
        block_m = 32 if (inputs.total_rows is not None and inputs.total_rows > 16) else 16
        block_n = 16
        block_k = 128 if flat_dim >= 512 else 64
        max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)

        cu_count = (num_sms if num_sms > 0 else 32) * 2
        m_tiles = (
            1 if inputs.total_rows is None else max(1, (inputs.total_rows + block_m - 1) // block_m)
        )
        n_tiles = max(1, (inputs.n_down + block_n - 1) // block_n)
        mn_tiles = m_tiles * n_tiles
        target_ctas = max(1, cu_count * cfg.ctas_per_cu)
        raw_sk = max(1, (target_ctas + mn_tiles - 1) // mn_tiles)
        split_k = min(cfg.max_split_k, raw_sk, max(1, max_k_splits // 2))
        if flat_dim < 2 * block_k:
            split_k = 1
        split_k = floor_pow2(split_k)

        block_g = next_pow2(inputs.num_streams)
        if inputs.hidden_dim >= 512:
            up_block_h = min(16, max(cfg.up_target_gh // block_g, 2))
        else:
            up_block_h = max(16 // block_g, 4) if block_g <= 4 else max(16 // block_g, 2)
        up_block_r = min(cfg.up_max_block_r, max(16, next_pow2(inputs.rank)))
        up_num_warps = 4 if (up_block_r >= 64 or block_m > 16 or up_block_h * block_g > 16) else 2
        return HcPrepareTcPlan(
            max_fused_rows=cfg.max_fused_rows,
            split_k=split_k,
            block_m=block_m,
            down_block_n=block_n,
            down_block_k=block_k,
            down_num_warps=4 if (block_k >= 128 or block_m > 16) else 2,
            down_num_stages=cfg.down_num_stages,
            reduce_block_n=256,
            reduce_num_warps=4,
            up_block_h=up_block_h,
            up_block_r=up_block_r,
            up_num_warps=up_num_warps,
            up_num_stages=cfg.up_num_stages,
            prep_default_warps=4,
            reduce_num_stages=1,
            use_pdl=False,
            lds_only_fences=True,
        )

    def plan_int8_m1(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
    ) -> HcPrepareInt8M1Plan:
        """Resolve AMD RDNA4 2-kernel ``M=1`` ConvRot INT8 ``v_dot4`` plan and launcher."""
        cfg = self._resolve_arch(target).int8_m1
        flat_dim = inputs.num_streams * inputs.hidden_dim
        down_block_k = (
            cfg.large_k_block_k
            if flat_dim >= 4096
            else (1024 if flat_dim >= 1024 else (512 if flat_dim >= 512 else 256))
        )
        down_block_n = (
            cfg.large_down_block_n
            if (inputs.rank >= 256 and flat_dim >= 4096)
            else (2 if (inputs.rank >= 128 and flat_dim >= 1024) else 1)
        )
        up_block_r = min(1024, max(256, next_pow2(inputs.rank)))
        block_g = next_pow2(inputs.num_streams)
        target_gh = (
            cfg.up_r256_target_gh
            if (up_block_r == 256 and inputs.hidden_dim >= 512)
            else cfg.up_wide_r_target_gh
        )
        up_block_h = max(1, min(16, target_gh // block_g))
        down_num_warps = down_block_k // 256
        up_block_r_u32 = up_block_r // 4
        up_num_warps = up_block_r // 256
        spec = AmdInt8M1Launch(
            down_block_n=down_block_n,
            down_block_k=down_block_k,
            down_num_warps=down_num_warps,
            up_block_h=up_block_h,
            up_block_r_u32=up_block_r_u32,
            up_num_warps=up_num_warps,
        )
        return HcPrepareInt8M1Plan(
            down_block_n=down_block_n,
            down_block_k=down_block_k,
            down_num_warps=down_num_warps,
            up_block_h=up_block_h,
            up_block_r_u32=up_block_r_u32,
            up_num_warps=up_num_warps,
            align_bytes=INT8_M1_ALIGN_BYTES,
            launch=partial(launch_int8_m1, spec=spec),
        )

    def plan_int8_tc(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareTcPlan:
        """Resolve AMD RDNA4 4-kernel small-batch ConvRot INT8 WMMA launch plan."""
        cfg = self._resolve_arch(target).int8_tc
        flat_dim = inputs.num_streams * inputs.hidden_dim
        block_m = 32 if (inputs.total_rows is not None and inputs.total_rows > 16) else 16
        # hc_down_int8_tc_kernel handles dense inject only for whole tiles starting at >= rank.
        if block_m == 16 and inputs.rank % cfg.m16_down_block_n == 0:
            block_n = cfg.m16_down_block_n
        elif inputs.rank >= 64 and inputs.rank % 32 == 0:
            block_n = 32
        else:
            block_n = 16
        block_k = 128 if block_n == 64 else (256 if flat_dim >= 512 else 64)
        while block_k > 64 and inputs.hidden_dim % block_k != 0:
            block_k //= 2
        max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)

        cu_count = (num_sms if num_sms > 0 else 32) * 2
        m_tiles = (
            1 if inputs.total_rows is None else max(1, (inputs.total_rows + block_m - 1) // block_m)
        )
        n_tiles = max(1, (inputs.n_down + block_n - 1) // block_n)
        max_sk = cfg.m16_max_split_k if block_m == 16 else cfg.m32_max_split_k
        desired_sk = min(
            max_sk, max(1, (cu_count * cfg.ctas_per_cu) // (m_tiles * n_tiles)), max_k_splits
        )
        split_k = snap_stream_aligned_split_k(
            desired_sk,
            num_streams=inputs.num_streams,
            hidden_dim=inputs.hidden_dim,
            block_k=block_k,
        )

        block_g = next_pow2(inputs.num_streams)
        if inputs.hidden_dim >= 512:
            up_block_h = min(16, max(64 // block_g, 2))
        else:
            up_block_h = max(16 // block_g, 4) if block_g <= 4 else max(16 // block_g, 2)
        up_block_r = (
            min(cfg.up_m16_max_block_r, max(32, next_pow2(inputs.rank)))
            if (block_m == 16 and block_g <= 4)
            else min(cfg.up_m32_max_block_r, max(32, next_pow2(inputs.rank)))
        )
        return HcPrepareTcPlan(
            max_fused_rows=cfg.max_fused_rows,
            split_k=split_k,
            block_m=block_m,
            down_block_n=block_n,
            down_block_k=block_k,
            down_num_warps=cfg.down_num_warps,
            down_num_stages=cfg.down_num_stages,
            reduce_block_n=min(1024, max(16, next_pow2(inputs.rank))),
            reduce_num_warps=4,
            up_block_h=up_block_h,
            up_block_r=up_block_r,
            up_num_warps=cfg.up_num_warps,
            up_num_stages=cfg.up_num_stages,
            prep_default_warps=4,
            reduce_num_stages=1,
            use_pdl=False,
            lds_only_fences=True,
        )

    def plan_mhc_rms_proj(
        self,
        target: AcceleratorTarget,
        inputs: MhcRmsProjInputs,
    ) -> MhcRmsProjPlan:
        """Resolve AMD RDNA4 ``mhc_rms_proj_kernel`` launch plan."""
        arch = self._resolve_arch(target)
        cfg = match_mhc_proj_config(
            arch.mhc_proj,
            use_ieee_dot=inputs.use_ieee_dot,
            split_fp32_w=inputs.split_fp32_w,
            block_n=inputs.block_n,
        )
        return MhcRmsProjPlan(
            block_m=cfg.block_m,
            block_k=cfg.block_k,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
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
