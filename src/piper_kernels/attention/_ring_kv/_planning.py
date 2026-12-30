"""Shared Triton-free V2 planner bridging ``WaveSchedule`` and ``TraitTable`` to ``RingKVPlan``."""

from __future__ import annotations

from typing import ClassVar, Protocol

from piper_kernels._triton.targets import (
    AcceleratorTarget,
    resolve_compute_unit_count,
    resolve_max_warps_per_cu,
    resolve_multiprocessor_count,
)
from piper_kernels._tuning import (
    BlockConfig,
    TileConfig,
    TraitTable,
    WaveSchedule,
    select_splitk_tile,
)

from .contracts import (
    MAX_SPLITS,
    PACK_GQA_MAX_SEQ_Q,
    SPLIT_K_WORKSPACE_BYTES,
    RingKVInputs,
    RingKVPlan,
)

_MIN_SPLIT_BLOCK_S = 4
_SINGLE_SPLIT_REDUCE_WARPS = 2
# Analytical fallback ceilings for uncalibrated WaveSchedules (k_ref is None):
# 16 warps/CU (= 4x 4-warp CTAs/CU, bounded by half of physical CU wave slots) and
# 128 KV tokens/split so short caches stay single-kernel without a calibrated reduce model.
_MAX_TARGET_WARPS_PER_CU = 16
_UNCALIBRATED_MIN_TOKENS_PER_SPLIT = 128


class _RingKVArchTable(Protocol):
    @property
    def attn_d64(self) -> WaveSchedule[TileConfig]: ...
    @property
    def attn_d128(self) -> WaveSchedule[TileConfig]: ...
    @property
    def attn_d256(self) -> WaveSchedule[TileConfig]: ...
    @property
    def reduce(self) -> TraitTable[BlockConfig]: ...


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


def resolve_reduce_config(
    cfg: BlockConfig,
    *,
    split_k: int,
    min_warps: int = 1,
) -> tuple[int, int]:
    """Derive ``(block_s, num_warps)`` monotonically from a tuned ``BlockConfig``."""
    if split_k <= 1:
        return 1, max(min_warps, min(cfg.num_warps, _SINGLE_SPLIT_REDUCE_WARPS))
    block_s = min(cfg.block_size, _next_pow2(max(_MIN_SPLIT_BLOCK_S, split_k)))
    return block_s, max(min_warps, min(cfg.num_warps, block_s))


def _attn_schedule_for_head_dim(arch: _RingKVArchTable, head_dim: int) -> WaveSchedule[TileConfig]:
    if head_dim == 64:
        return arch.attn_d64
    if head_dim == 128:
        return arch.attn_d128
    if head_dim == 256:
        return arch.attn_d256
    raise ValueError(f"ring_kv_attention supports head_dim in (64, 128, 256), got {head_dim}")


def build_ring_kv_plan(
    arch: _RingKVArchTable,
    target: AcceleratorTarget,
    inputs: RingKVInputs,
    *,
    num_multiprocessors: int = 0,
    lds_only_fences: bool = False,
) -> RingKVPlan:
    """Resolve tile geometry, Split-KV degree, and reduce config from a V2 arch table."""
    gqa = inputs.q_heads // inputs.kv_heads
    # Power-of-2 GQA keeps m_offs // gqa and m_offs % gqa to a shift/mask (0 NVIDIA spills).
    pack_gqa = gqa > 1 and (gqa & (gqa - 1)) == 0 and inputs.seq_q < PACK_GQA_MAX_SEQ_Q
    h_eff = inputs.kv_heads if pack_gqa else inputs.q_heads
    m_real = (inputs.seq_q * gqa) if pack_gqa else inputs.seq_q

    max_kv = inputs.cache_cap + inputs.seq_extra
    est_kv = min(max_kv, inputs.eff_left + inputs.seq_q) if inputs.eff_left is not None else max_kv

    schedule = _attn_schedule_for_head_dim(arch, inputs.head_dim)
    calibrated = schedule.k_ref is not None
    eff_mps = (
        resolve_multiprocessor_count(target, num_multiprocessors)
        if calibrated
        else resolve_compute_unit_count(target, num_multiprocessors)
    )
    work_cap = MAX_SPLITS if calibrated else max(1, est_kv // _UNCALIBRATED_MIN_TOKENS_PER_SPLIT)
    target_warps = min(_MAX_TARGET_WARPS_PER_CU, resolve_max_warps_per_cu(target) // 2)

    def _max_splits(cfg: TileConfig) -> int:
        m_pad = _cdiv(m_real, cfg.block_m) * cfg.block_m
        bytes_per_split = max(1, inputs.batch * h_eff * m_pad * (inputs.head_dim + 1) * 4)
        return min(MAX_SPLITS, work_cap, max(1, SPLIT_K_WORKSPACE_BYTES // bytes_per_split))

    tile, split_k = select_splitk_tile(
        schedule,
        rows=m_real,
        cols=inputs.head_dim,
        k=max(1, est_kv),
        batch=inputs.batch * h_eff,
        num_multiprocessors=eff_mps,
        target_warps_per_mp=target_warps,
        max_splits=_max_splits,
    )
    m_blocks = _cdiv(m_real, tile.block_m)
    reduce_block_s, reduce_num_warps = resolve_reduce_config(
        arch.reduce.select(head_dim=inputs.head_dim),
        split_k=split_k,
        min_warps=inputs.reduce_min_warps,
    )
    return RingKVPlan(
        pack_gqa=pack_gqa,
        block_m=tile.block_m,
        block_n=tile.block_k,
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
        m_blocks=m_blocks,
        m_pad=m_blocks * tile.block_m,
        h_eff=h_eff,
        split_k=split_k,
        reduce_block_s=reduce_block_s,
        reduce_num_warps=reduce_num_warps,
        lds_only_fences=lds_only_fences,
    )


class RingKVPlannerBase[ArchT: _RingKVArchTable]:
    """Shared 1-shot CPU planner base for vendor ``ring_kv_attention`` backends."""

    _lds_only_fences: ClassVar[bool] = False

    def __init__(self, arch: ArchT | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> ArchT:
        raise NotImplementedError

    def plan(
        self,
        target: AcceleratorTarget,
        inputs: RingKVInputs,
        *,
        num_multiprocessors: int = 0,
    ) -> RingKVPlan:
        """Resolve complete ``RingKVPlan`` for ``target`` and ``inputs``."""
        return build_ring_kv_plan(
            self._resolve_arch(target),
            target,
            inputs,
            num_multiprocessors=num_multiprocessors,
            lds_only_fences=self._lds_only_fences,
        )


__all__ = [
    "RingKVPlannerBase",
    "build_ring_kv_plan",
    "resolve_reduce_config",
]
