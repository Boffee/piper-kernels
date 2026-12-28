"""Shared Triton-free V2 planners bridging closed-vocabulary tuning tables to HC plans."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from piper_kernels._triton.targets import (
    AcceleratorTarget,
    resolve_compute_unit_count,
    resolve_max_warps_per_cu,
    resolve_multiprocessor_count,
)
from piper_kernels._tuning import (
    BlockConfig,
    DispatchThreshold,
    TileConfig,
    TraitTable,
    WaveSchedule,
    clamp_pow2_block_size,
    plan_split_k,
    select_splitk_tile,
    select_tile,
)

from .contracts import (
    MHC_PROJ_BLOCK_SIZES,
    HcPrepareInputs,
    HcPrepareM1Plan,
    HcPrepareTcPlan,
    MhcRmsProjInputs,
    MhcRmsProjPlan,
    snap_stream_aligned_split_k,
)

# Target 50% physical CU warp occupancy for DRAM latency hiding, capped at 24 warps/CU
# (24 warps/SM on NVIDIA 48-64w SMs; 16 wave32/CU on AMD RDNA4 32-wave CUs).
_TARGET_WARPS_PER_CU_CAP = 24
_M1_MAX_SPLIT_K = 16
_TC_MAX_SPLIT_K = 32


def _target_warps_per_cu(target: AcceleratorTarget) -> int:
    return min(_TARGET_WARPS_PER_CU_CAP, resolve_max_warps_per_cu(target) // 2)


class HyperConnectionsArchTable(Protocol):
    """Structural protocol satisfied by both NVIDIA and AMD V2 ``ArchTuning`` tables."""

    @property
    def m1_down(self) -> TileConfig: ...
    @property
    def m1_up(self) -> BlockConfig: ...
    @property
    def tc_down(self) -> WaveSchedule[TileConfig]: ...
    @property
    def tc_up(self) -> WaveSchedule[TileConfig]: ...
    @property
    def tc_max_rows(self) -> DispatchThreshold: ...
    @property
    def int8_m1_down(self) -> TileConfig: ...
    @property
    def int8_m1_up(self) -> BlockConfig: ...
    @property
    def int8_tc_down(self) -> WaveSchedule[TileConfig]: ...
    @property
    def int8_tc_up(self) -> WaveSchedule[TileConfig]: ...
    @property
    def int8_tc_max_rows(self) -> DispatchThreshold: ...
    @property
    def mhc_proj(self) -> TraitTable[TileConfig]: ...


def next_pow2(n: int) -> int:
    """Return the smallest power of two >= ``max(1, n)``."""
    return 1 << (n - 1).bit_length() if n > 1 else 1


def row_norm_warps(block_d: int, *, dual_read: bool = False) -> int:
    """Choose warp count (2..16) algebraically for a single-pass row-reduction norm kernel.

    Maps ``block_d`` in ``16..256 -> 2``, ``512..1024 -> 4``, ``2048..4096 -> 8``, ``8192 -> 16``
    (halving the 16-warp threshold to ``4096`` when ``dual_read`` holds two live stream reads).
    """
    eff = block_d * 2 if (dual_read and block_d > 1024) else block_d
    shift = max(1, (eff.bit_length() - 6) // 2)
    return min(16, 1 << shift)


def _mhc_proj_dtype_key(*, use_ieee_dot: bool, split_fp32_w: bool) -> str:
    """Map ``mhc_rms_proj_kernel`` precision flags onto canonical ``MHC_PROJ_DTYPES`` trait key."""
    if use_ieee_dot and split_fp32_w:
        raise ValueError("use_ieee_dot and split_fp32_w are mutually exclusive")
    if use_ieee_dot:
        return "float32"
    return "bfloat16_fp32w" if split_fp32_w else "bfloat16"


def _divisible_pow2_tile(desired: int, *, dim: int, min_val: int) -> int:
    val = desired
    while val > min_val and dim % val != 0:
        val //= 2
    return val


def _useful_block_m_cap(schedule: WaveSchedule[TileConfig], *, rows: int) -> int | None:
    """Return ``ceil(rows / min_bm) * min_bm`` if wider M-tiles would only add dead M-padding."""
    min_bm = min(e.config.block_m for e in schedule.tiles)
    cap = ((rows + min_bm - 1) // min_bm) * min_bm
    return cap if any(e.config.block_m > cap for e in schedule.tiles) else None


def _useful_block_m_predicate(
    schedule: WaveSchedule[TileConfig], *, rows: int
) -> Callable[[TileConfig], bool] | None:
    cap = _useful_block_m_cap(schedule, rows=rows)
    return None if cap is None else (lambda t: t.block_m <= cap)


def _wave_mps(schedule: WaveSchedule[TileConfig], eff_mps: int, eff_cus: int) -> int:
    """Use physical MP/WGP count for 2-term calibrated schedules; legacy CU count otherwise."""
    return eff_mps if schedule.has_two_term_costs else eff_cus


def build_m1_plan(
    arch: HyperConnectionsArchTable,
    target: AcceleratorTarget,
    inputs: HcPrepareInputs,
    *,
    num_sms: int = 0,
    use_pdl: bool = False,
) -> HcPrepareM1Plan:
    """Resolve 2-kernel ``M=1`` ``hc_prepare`` launch plan from a V2 arch table."""
    flat_dim = inputs.num_streams * inputs.hidden_dim
    eff_cus = resolve_compute_unit_count(target, num_sms)
    down = arch.m1_down
    up = arch.m1_up

    down_block_k = min(down.block_k, max(256, next_pow2(flat_dim)))
    target_waves = max(1, _target_warps_per_cu(target) // down.num_warps)
    split_k = plan_split_k(
        (1, down.block_n, down_block_k),
        rows=1,
        cols=inputs.n_down,
        k=flat_dim,
        num_multiprocessors=eff_cus,
        target_waves=target_waves,
        min_k_per_split=2 * down_block_k,
        max_splits=_M1_MAX_SPLIT_K,
        pow2=True,
    )
    up_block_r = min(256, max(16, next_pow2(inputs.rank)))
    up_block_h = clamp_pow2_block_size(
        up.block_size,
        items=inputs.hidden_dim,
        num_multiprocessors=eff_cus,
        target_ctas_per_mp=1,
    )
    return HcPrepareM1Plan(
        split_k=split_k,
        down_block_n=down.block_n,
        down_block_k=down_block_k,
        down_num_warps=down.num_warps,
        down_num_stages=down.num_stages,
        up_block_h=up_block_h,
        up_block_r=up_block_r,
        up_num_warps=up.num_warps,
        up_num_stages=up.num_stages,
        use_pdl=use_pdl,
    )


def build_tc_plan(
    arch: HyperConnectionsArchTable,
    target: AcceleratorTarget,
    inputs: HcPrepareInputs,
    *,
    num_sms: int = 0,
    use_pdl: bool = False,
) -> HcPrepareTcPlan:
    """Resolve 2-kernel Tensor-Core/WMMA ``hc_prepare`` launch plan from a V2 arch table."""
    flat_dim = inputs.num_streams * inputs.hidden_dim
    eff_rows = 16 if inputs.total_rows is None else max(1, inputs.total_rows)
    eff_mps = resolve_multiprocessor_count(target, num_sms)
    eff_cus = resolve_compute_unit_count(target, num_sms)

    down_tile, split_k = select_splitk_tile(
        arch.tc_down,
        rows=eff_rows,
        cols=inputs.n_down,
        k=flat_dim,
        num_multiprocessors=eff_mps if arch.tc_down.k_ref is not None else eff_cus,
        target_warps_per_mp=_target_warps_per_cu(target),
        max_splits=_TC_MAX_SPLIT_K,
        pow2=True,
        predicate=_useful_block_m_predicate(arch.tc_down, rows=eff_rows),
    )
    down_block_k = min(down_tile.block_k, max(64, next_pow2(flat_dim)))

    block_g = next_pow2(inputs.num_streams)
    up_tile = select_tile(
        arch.tc_up,
        rows=eff_rows,
        cols=block_g * inputs.hidden_dim,
        num_multiprocessors=_wave_mps(arch.tc_up, eff_mps, eff_cus),
        predicate=_useful_block_m_predicate(arch.tc_up, rows=eff_rows),
    )
    up_block_h = max(1, min(16, up_tile.block_n // block_g))
    up_block_r = min(up_tile.block_k, max(16, next_pow2(inputs.rank)))
    return HcPrepareTcPlan(
        max_fused_rows=arch.tc_max_rows.limit,
        split_k=split_k,
        block_m=down_tile.block_m,
        down_block_n=down_tile.block_n,
        down_block_k=down_block_k,
        down_num_warps=down_tile.num_warps,
        down_num_stages=down_tile.num_stages,
        up_block_m=up_tile.block_m,
        up_block_h=up_block_h,
        up_block_r=up_block_r,
        up_num_warps=up_tile.num_warps,
        up_num_stages=up_tile.num_stages,
        use_pdl=use_pdl,
    )


def _int8_tc_down_predicate(
    schedule: WaveSchedule[TileConfig], *, rows: int, rank: int, hidden_dim: int
) -> Callable[[TileConfig], bool] | None:
    """Prefer tiles avoiding dead M-padding while satisfying ``rank % bn`` and ``hidden % bk``."""
    cap = _useful_block_m_cap(schedule, rows=rows)
    pool = tuple(e.config for e in schedule.tiles if cap is None or e.config.block_m <= cap)
    req_nk = any(rank % t.block_n == 0 and hidden_dim % t.block_k == 0 for t in pool)
    req_n = (not req_nk) and any(rank % t.block_n == 0 for t in pool)
    if cap is None and not req_nk and not req_n:
        return None
    return lambda t: (
        (cap is None or t.block_m <= cap)
        and (not (req_nk or req_n) or rank % t.block_n == 0)
        and (not req_nk or hidden_dim % t.block_k == 0)
    )


def build_int8_tc_plan(
    arch: HyperConnectionsArchTable,
    target: AcceleratorTarget,
    inputs: HcPrepareInputs,
    *,
    num_sms: int = 0,
    use_pdl: bool = False,
    lds_only_fences: bool = False,
    prep_default_warps: int = 8,
    reduce_num_stages: int = 2,
) -> HcPrepareTcPlan:
    """Resolve 4-kernel small-batch ConvRot INT8 TC/WMMA ``hc_prepare`` launch plan."""
    flat_dim = inputs.num_streams * inputs.hidden_dim
    eff_rows = 16 if inputs.total_rows is None else max(1, inputs.total_rows)
    eff_mps = resolve_multiprocessor_count(target, num_sms)
    eff_cus = resolve_compute_unit_count(target, num_sms)

    pred = _int8_tc_down_predicate(
        arch.int8_tc_down, rows=eff_rows, rank=inputs.rank, hidden_dim=inputs.hidden_dim
    )
    down_tile, raw_split_k = select_splitk_tile(
        arch.int8_tc_down,
        rows=eff_rows,
        cols=inputs.n_down,
        k=flat_dim,
        num_multiprocessors=eff_mps if arch.int8_tc_down.k_ref is not None else eff_cus,
        target_warps_per_mp=_target_warps_per_cu(target),
        max_splits=_TC_MAX_SPLIT_K,
        pow2=False,
        predicate=pred,
    )
    # Whole-tile unquantized inject requires rank % down_block_n == 0, and single-stream
    # INT32 Split-K requires hidden_dim % down_block_k == 0.
    down_block_n = _divisible_pow2_tile(down_tile.block_n, dim=inputs.rank, min_val=16)
    down_block_k = _divisible_pow2_tile(down_tile.block_k, dim=inputs.hidden_dim, min_val=64)
    split_k = snap_stream_aligned_split_k(
        raw_split_k,
        num_streams=inputs.num_streams,
        hidden_dim=inputs.hidden_dim,
        block_k=down_block_k,
    )

    block_g = next_pow2(inputs.num_streams)
    up_tile = select_tile(
        arch.int8_tc_up,
        rows=eff_rows,
        cols=block_g * inputs.hidden_dim,
        num_multiprocessors=_wave_mps(arch.int8_tc_up, eff_mps, eff_cus),
        predicate=_useful_block_m_predicate(arch.int8_tc_up, rows=eff_rows),
    )
    up_block_h = max(1, min(16, up_tile.block_n // block_g))
    up_block_r = min(up_tile.block_k, max(32, next_pow2(inputs.rank)))
    return HcPrepareTcPlan(
        max_fused_rows=arch.int8_tc_max_rows.limit,
        split_k=split_k,
        block_m=down_tile.block_m,
        down_block_n=down_block_n,
        down_block_k=down_block_k,
        down_num_warps=down_tile.num_warps,
        down_num_stages=down_tile.num_stages,
        reduce_block_n=min(1024, max(16, next_pow2(inputs.rank))),
        reduce_num_warps=4,
        up_block_m=up_tile.block_m,
        up_block_h=up_block_h,
        up_block_r=up_block_r,
        up_num_warps=up_tile.num_warps,
        up_num_stages=up_tile.num_stages,
        prep_default_warps=prep_default_warps,
        reduce_num_stages=reduce_num_stages,
        use_pdl=use_pdl,
        lds_only_fences=lds_only_fences,
    )


def build_mhc_rms_proj_plan(
    arch: HyperConnectionsArchTable,
    inputs: MhcRmsProjInputs,
) -> MhcRmsProjPlan:
    """Resolve ``mhc_rms_proj_kernel`` launch plan from ``TraitTable[TileConfig]``."""
    dtype_key = _mhc_proj_dtype_key(
        use_ieee_dot=inputs.use_ieee_dot,
        split_fp32_w=inputs.split_fp32_w,
    )
    bucket = next(
        (b for b in MHC_PROJ_BLOCK_SIZES if inputs.block_n <= b),
        MHC_PROJ_BLOCK_SIZES[-1],
    )
    cfg = arch.mhc_proj.entries[(dtype_key, bucket)]
    return MhcRmsProjPlan(
        block_m=cfg.block_m,
        block_k=cfg.block_k,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )


class BaseHyperConnectionsBackend[ArchT: HyperConnectionsArchTable]:
    """Shared 1-shot planner base forwarding ``m1``, ``tc``, ``int8_tc``, and ``mhc_proj``."""

    _vendor_name: str = ""
    _lds_only_fences: bool = False
    _prep_default_warps: int = 8
    _reduce_num_stages: int = 2

    def __init__(self, arch: ArchT | None = None) -> None:
        self._arch = arch

    def _lookup_arch(self, target: AcceleratorTarget) -> ArchT | None:
        raise NotImplementedError

    def _use_pdl(self, target: AcceleratorTarget) -> bool:
        del target
        return False

    def _resolve_arch(self, target: AcceleratorTarget) -> ArchT:
        resolved = self._lookup_arch(target)
        if resolved is None:
            raise ValueError(f"hyper_connections has no {self._vendor_name} tuning for {target}")
        return resolved if self._arch is None else self._arch

    def plan_m1(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareM1Plan:
        """Resolve 2-kernel ``M=1`` ``hc_prepare`` launch plan."""
        return build_m1_plan(
            self._resolve_arch(target),
            target,
            inputs,
            num_sms=num_sms,
            use_pdl=self._use_pdl(target),
        )

    def plan_tc(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareTcPlan:
        """Resolve 2-kernel TC/WMMA ``hc_prepare`` launch plan."""
        return build_tc_plan(
            self._resolve_arch(target),
            target,
            inputs,
            num_sms=num_sms,
            use_pdl=self._use_pdl(target),
        )

    def plan_int8_tc(
        self,
        target: AcceleratorTarget,
        inputs: HcPrepareInputs,
        *,
        num_sms: int = 0,
    ) -> HcPrepareTcPlan:
        """Resolve 4-kernel small-batch ConvRot INT8 TC/WMMA launch plan."""
        return build_int8_tc_plan(
            self._resolve_arch(target),
            target,
            inputs,
            num_sms=num_sms,
            use_pdl=self._use_pdl(target),
            lds_only_fences=self._lds_only_fences,
            prep_default_warps=self._prep_default_warps,
            reduce_num_stages=self._reduce_num_stages,
        )

    def plan_mhc_rms_proj(
        self,
        target: AcceleratorTarget,
        inputs: MhcRmsProjInputs,
    ) -> MhcRmsProjPlan:
        """Resolve ``mhc_rms_proj_kernel`` launch plan."""
        return build_mhc_rms_proj_plan(self._resolve_arch(target), inputs)


__all__ = [
    "BaseHyperConnectionsBackend",
    "HyperConnectionsArchTable",
    "build_int8_tc_plan",
    "build_m1_plan",
    "build_mhc_rms_proj_plan",
    "build_tc_plan",
    "next_pow2",
    "row_norm_warps",
]
