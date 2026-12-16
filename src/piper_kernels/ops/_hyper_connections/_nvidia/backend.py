"""NVIDIA CUDA 1-shot planner backend bridging ``tuning.json`` to Hyper-Connections plans."""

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
from .launch import INT8_M1_ALIGN_BYTES, NvidiaInt8M1Launch, launch_int8_m1
from .tuning import (
    NvidiaArchTuning,
    NvidiaInt8TcConfig,
    NvidiaTcConfig,
    clamp_pow2_split_k,
    default_up_block_h,
    match_int8_m1_config,
    match_mhc_proj_config,
    next_pow2,
    resolve_arch_tuning,
)


def _select_tc_split_k(
    cfg: NvidiaTcConfig | NvidiaInt8TcConfig,
    *,
    num_sms: int,
    total_rows: int | None,
    flat_dim: int,
    n_down: int,
    block_m: int,
    block_n: int,
    block_k: int,
    round_up: bool,
) -> int:
    m_tiles = 1 if total_rows is None else max(1, (total_rows + block_m - 1) // block_m)
    n_tiles = max(1, (n_down + block_n - 1) // block_n)
    mn_tiles = m_tiles * n_tiles
    target_ctas = max(1, num_sms * cfg.ctas_per_sm) if num_sms > 0 else cfg.default_target_ctas
    raw_sk = max(
        1, (target_ctas + mn_tiles - 1) // mn_tiles if round_up else target_ctas // mn_tiles
    )
    return clamp_pow2_split_k(min(cfg.max_split_k, raw_sk), flat_dim=flat_dim, block_k=block_k)


class NvidiaHyperConnectionsBackend:
    """1-shot NVIDIA Hyper-Connections planner bound to ``tuning.json`` or an explicit override."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"hyper_connections has no NVIDIA tuning for {target}")
        return resolved if self._arch is None else self._arch

    def plan_m1(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareM1Plan:
        """Resolve NVIDIA 2-kernel ``M=1`` ``hc_prepare`` launch plan."""
        del num_sms
        arch = self._resolve_arch(target)
        cfg = arch.m1
        flat_dim = inputs.num_streams * inputs.hidden_dim
        block_k = cfg.down_block_k
        desired_sk = cfg.small_n_split_k if inputs.n_down <= 512 else cfg.large_n_split_k
        split_k = clamp_pow2_split_k(desired_sk, flat_dim=flat_dim, block_k=block_k)

        block_r = min(256, max(16, next_pow2(inputs.rank)))
        block_h = cfg.up_block_h if inputs.hidden_dim >= 512 else min(cfg.up_block_h, 2)
        return HcPrepareM1Plan(
            split_k=split_k,
            down_block_n=cfg.down_block_n,
            down_block_k=block_k,
            down_num_warps=cfg.down_num_warps,
            down_num_stages=cfg.down_num_stages,
            up_block_h=block_h,
            up_block_r=block_r,
            up_num_warps=cfg.up_num_warps,
            up_num_stages=cfg.up_num_stages,
            use_pdl=arch.use_pdl,
        )

    def plan_tc(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareTcPlan:
        """Resolve NVIDIA 2-kernel TC ``hc_prepare`` launch plan."""
        arch = self._resolve_arch(target)
        cfg = arch.tc
        flat_dim = inputs.num_streams * inputs.hidden_dim
        block_m = 32 if (inputs.total_rows is not None and inputs.total_rows > 16) else 16
        block_n = 16
        block_k = 128 if flat_dim >= 512 else 64
        split_k = _select_tc_split_k(
            cfg,
            num_sms=num_sms,
            total_rows=inputs.total_rows,
            flat_dim=flat_dim,
            n_down=inputs.n_down,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            round_up=False,
        )
        down_num_warps = cfg.down_small_warps if (block_m == 16 and split_k >= 16) else 4

        block_g = next_pow2(inputs.num_streams)
        if cfg.up_target_gh > 16 and inputs.hidden_dim >= 512:
            up_block_h = min(16, max(cfg.up_target_gh // block_g, 2))
        else:
            up_block_h = default_up_block_h(block_g)
        up_block_r = min(cfg.up_max_block_r, max(16, next_pow2(inputs.rank)))
        up_num_warps = 4 if (up_block_r >= 256 or block_m > 16 or up_block_h * block_g > 16) else 2
        return HcPrepareTcPlan(
            max_fused_rows=cfg.max_fused_rows,
            split_k=split_k,
            block_m=block_m,
            down_block_n=block_n,
            down_block_k=block_k,
            down_num_warps=down_num_warps,
            down_num_stages=cfg.down_num_stages,
            up_block_h=up_block_h,
            up_block_r=up_block_r,
            up_num_warps=up_num_warps,
            up_num_stages=cfg.up_num_stages,
            use_pdl=arch.use_pdl,
        )

    def plan_int8_m1(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
    ) -> HcPrepareInt8M1Plan:
        """Resolve NVIDIA 3-kernel ``M=1`` ConvRot INT8 ``dp4a`` plan and bound launcher."""
        arch = self._resolve_arch(target)
        flat_dim = inputs.num_streams * inputs.hidden_dim
        cfg = match_int8_m1_config(arch.int8_m1, flat_dim=flat_dim)
        down_block_k = cfg.down_block_k
        down_block_n = cfg.down_block_n
        down_num_warps = down_block_k // 256

        k_chunks = max(1, (flat_dim + down_block_k - 1) // down_block_k)
        active_split_k = min(cfg.max_split_k, k_chunks)
        reduce_split_k = next_pow2(active_split_k)
        block_g = next_pow2(inputs.num_streams)
        max_h_for_gh16 = max(1, 16 // block_g)
        # Keep packed gh = block_g * up_block_h <= 16 for 0B spills across sm80..sm121.
        up_block_h = (
            min(cfg.up_block_h, max_h_for_gh16)
            if inputs.hidden_dim >= 512
            else min(cfg.up_block_h, 2)
        )
        reduce_block_r = min(1024, max(256, next_pow2(inputs.rank)))
        up_block_r_u32 = min(64, max(4, next_pow2(max(4, inputs.rank // 4))))
        down_one_shot = active_split_k == k_chunks
        spec = NvidiaInt8M1Launch(
            active_split_k=active_split_k,
            reduce_split_k=reduce_split_k,
            down_block_n=down_block_n,
            down_block_k=down_block_k,
            down_num_warps=down_num_warps,
            down_one_shot=down_one_shot,
            reduce_block_r=reduce_block_r,
            reduce_num_warps=4,
            up_block_h=up_block_h,
            up_block_r_u32=up_block_r_u32,
            up_num_warps=cfg.up_num_warps,
            use_pdl=arch.use_pdl,
        )
        return HcPrepareInt8M1Plan(
            align_bytes=INT8_M1_ALIGN_BYTES,
            launch=partial(launch_int8_m1, spec=spec),
            spec=spec,
        )

    def plan_int8_tc(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareTcPlan:
        """Resolve NVIDIA 4-kernel small-batch ConvRot INT8 Tensor-Core launch plan."""
        arch = self._resolve_arch(target)
        cfg = arch.int8_tc
        flat_dim = inputs.num_streams * inputs.hidden_dim
        block_m = 32 if (inputs.total_rows is not None and inputs.total_rows > 16) else 16
        can_one_shot_k256 = (
            flat_dim >= 4096 and inputs.hidden_dim % 256 == 0 and flat_dim // 256 <= 40
        )
        m32_one_shot = (
            cfg.m32_one_shot_k256
            and inputs.total_rows is not None
            and 16 < inputs.total_rows <= 32
            and can_one_shot_k256
        )
        if (block_m == 16 and flat_dim >= 1024) or m32_one_shot:
            block_k = 256
        elif flat_dim >= 512:
            block_k = 128
        else:
            block_k = 64
        while block_k > 64 and inputs.hidden_dim % block_k != 0:
            block_k //= 2
        m32_bn = (
            cfg.m32_down_block_n
            if (
                block_m > 16
                and inputs.rank >= cfg.m32_down_block_n
                and inputs.rank % cfg.m32_down_block_n == 0
            )
            else 16
        )
        max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)
        if (block_m == 16 or m32_one_shot) and can_one_shot_k256:
            split_k = max_k_splits
        else:
            split_k = _select_tc_split_k(
                cfg,
                num_sms=num_sms,
                total_rows=inputs.total_rows,
                flat_dim=flat_dim,
                n_down=inputs.n_down,
                block_m=block_m,
                block_n=m32_bn if block_m > 16 else 16,
                block_k=block_k,
                round_up=True,
            )
        split_k = snap_stream_aligned_split_k(
            split_k,
            num_streams=inputs.num_streams,
            hidden_dim=inputs.hidden_dim,
            block_k=block_k,
        )
        is_one_shot = flat_dim % block_k == 0 and split_k == max_k_splits
        if block_m > 16:
            block_n = m32_bn
        elif (
            block_k == 256
            and is_one_shot
            and inputs.rank >= 128
            and inputs.rank % cfg.one_shot_wide_block_n == 0
        ):
            block_n = cfg.one_shot_wide_block_n
        else:
            block_n = 16
        down_num_warps = (
            8
            if (block_m > 16 and block_n >= 32)
            else (cfg.down_small_warps if (block_m == 16 and split_k >= 16) else 4)
        )

        block_g = next_pow2(inputs.num_streams)
        if cfg.up_target_gh > 16 and inputs.hidden_dim >= 512:
            up_block_h = min(16, max(cfg.up_target_gh // block_g, 2))
        elif block_m > 16 and inputs.hidden_dim >= 512 and block_g <= 4:
            up_block_h = 32 // block_g
        else:
            up_block_h = default_up_block_h(block_g)
        up_max_r = cfg.up_m32_max_block_r if block_m > 16 else 256
        up_block_r = min(up_max_r, max(32, next_pow2(inputs.rank)))
        # 32x16x256 one-shot tiles spill at 4 warps on sm80/sm120/sm121; gh=32 or 8 warps is 0B.
        # Similarly, looped (rank > up_block_r) 32x64x128+ tiles need 8 warps for 0B spills.
        up_num_warps = (
            8
            if (
                block_m > 16
                and (
                    (up_block_h * block_g <= 16 and up_block_r >= 256)
                    or (up_block_h * block_g >= 64 and inputs.rank > up_block_r)
                )
            )
            else 4
        )
        return HcPrepareTcPlan(
            max_fused_rows=cfg.max_fused_rows,
            split_k=split_k,
            block_m=block_m,
            down_block_n=block_n,
            down_block_k=block_k,
            down_num_warps=down_num_warps,
            down_num_stages=cfg.down_num_stages,
            reduce_block_n=min(1024, max(16, next_pow2(inputs.rank))),
            reduce_num_warps=4,
            up_block_h=up_block_h,
            up_block_r=up_block_r,
            up_num_warps=up_num_warps,
            up_num_stages=cfg.up_num_stages,
            prep_default_warps=8,
            reduce_num_stages=2,
            use_pdl=arch.use_pdl,
            lds_only_fences=False,
        )

    def plan_mhc_rms_proj(
        self,
        target: AcceleratorTarget,
        inputs: MhcRmsProjInputs,
    ) -> MhcRmsProjPlan:
        """Resolve NVIDIA ``mhc_rms_proj_kernel`` launch plan."""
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


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaHyperConnectionsBackend:
    """Construct an NVIDIA Hyper-Connections planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaHyperConnectionsBackend(arch=arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "NvidiaHyperConnectionsBackend",
    "make_backend",
]
