"""NVIDIA CUDA host backend bridging V2 ``tuning.py`` to pure Gluon ``kernels/``."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING

from piper_kernels._triton.targets import (
    NVIDIA_CTA_RESERVED_SMEM_BYTES,
    WARP_SIZE,
    AcceleratorTarget,
    device_last_level_cache_bytes,
    device_multiprocessor_count,
    resolve_max_shared_mem_bytes,
    resolve_max_warps_per_mp,
    resolve_multiprocessor_count,
    resolve_shared_mem_bytes_per_mp,
)
from piper_kernels._tuning import TileConfig

from .._planning import (
    build_attention_plan,
    cdiv,
    prepare_attention_stages,
    resolve_reduce_config,
)
from ..contracts import (
    EMPTY_KWARGS,
    TRELLIS_KV_STATE_BITS,
    AttentionInputs,
    AttentionPlan,
    EncoderPlan,
    FrozenPassPlan,
    HashUnionPlan,
)
from .kernels import (
    trellis_kv_decode_m0_nvidia_kernel,
    trellis_kv_prefill_m1_nvidia_kernel,
    trellis_kv_prefill_m1_ws_nvidia_kernel,
    trellis_kv_sparse_union_hash_nvidia_kernel,
)
from .launch import (
    NvidiaEncoderLaunch,
    NvidiaStage1ReduceLaunch,
    launch_split_kv_reduce_stage1,
    launch_viterbi_encode,
)
from .tuning import (
    NVIDIA_DECODE_MAX_SPLITS,
    NVIDIA_ENCODER_RHT_WARPS,
    NVIDIA_PREFILL_MAX_SPLITS,
    NVIDIA_SPARSE_UNION_HASH_CAP_32K,
    NVIDIA_SPARSE_UNION_HASH_CAP_64K,
    NVIDIA_SPARSE_UNION_HASH_MAX_DUPS,
    NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K,
    NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K,
    NVIDIA_SPARSE_UNION_HASH_WARPS,
    NvidiaArchTuning,
    resolve_arch_tuning,
    smem_bytes_for_persistent_encoder,
    smem_tier_encoder_geometry,
    target_encoder_l2_budget_bytes,
)

if TYPE_CHECKING:
    import torch

# NVIDIA two-stage Split-KV reduction geometry (hardware-invariant across SM80-SM121).
_STAGE1_MIN_SPLIT_K = 64
_STAGE1_CHUNK_S = 32
_STAGE1_WARPS = 4
_STAGE1_MAX_ROWS_DIV = 2
# Blackwell PDL epilogue wave ceiling: enable PDL while reduce grid stays <= 4 SM waves.
_PDL_EPILOGUE_WAVE_MULT = 4
# Persistent Viterbi 4-pair floor: use 1-pair only when 4-pair leaves SMs idle (<1 CTA/SM).
_ENCODER_4PAIR_MIN_WAVES = 1

_HASH_UNION_32K = HashUnionPlan(
    kernel=trellis_kv_sparse_union_hash_nvidia_kernel,
    kwargs=MappingProxyType(
        {
            "hash_cap": NVIDIA_SPARSE_UNION_HASH_CAP_32K,
            "n_warps": NVIDIA_SPARSE_UNION_HASH_WARPS,
            "num_warps": NVIDIA_SPARSE_UNION_HASH_WARPS,
        }
    ),
)
_HASH_UNION_64K = HashUnionPlan(
    kernel=trellis_kv_sparse_union_hash_nvidia_kernel,
    kwargs=MappingProxyType(
        {
            "hash_cap": NVIDIA_SPARSE_UNION_HASH_CAP_64K,
            "n_warps": NVIDIA_SPARSE_UNION_HASH_WARPS,
            "num_warps": NVIDIA_SPARSE_UNION_HASH_WARPS,
        }
    ),
)


def _frozen_pass(
    cfg: TileConfig,
    *,
    pdl_kwargs: Mapping[str, object] = EMPTY_KWARGS,
) -> FrozenPassPlan:
    if cfg.variant == "decode_m0":
        kernel = trellis_kv_decode_m0_nvidia_kernel
    elif cfg.variant == "prefill_m1_ws":
        kernel = trellis_kv_prefill_m1_ws_nvidia_kernel
    else:
        kernel = trellis_kv_prefill_m1_nvidia_kernel
    kwargs: dict[str, object] = {"n_warps": cfg.num_warps, "num_warps": cfg.num_warps}
    if cfg.maxnreg is not None:
        kwargs["maxnreg"] = cfg.maxnreg
    if pdl_kwargs:
        kwargs.update(pdl_kwargs)
    return FrozenPassPlan(kernel=kernel, block_m=cfg.block_m, kwargs=kwargs)


def _build_pdl_kwargs(
    *,
    use_decode_pdl: bool,
    launch_separate_tail: bool,
    needs_stage1: bool,
    pdl_supported: bool,
) -> tuple[
    Mapping[str, object],
    Mapping[str, object],
    Mapping[str, object],
    Mapping[str, object],
]:
    """Build Programmatic Dependent Launch edge kwargs (empty mappings when disabled)."""
    decode_pdl_to_tail = use_decode_pdl and launch_separate_tail
    decode_pdl_to_reduce = use_decode_pdl and (not launch_separate_tail) and (not needs_stage1)
    reduce_pdl_wait = (needs_stage1 and pdl_supported) or decode_pdl_to_reduce

    prep_kw: Mapping[str, object] = (
        {
            "pdl_launch_dependents": True,
            "pdl_max_grid_x": 0,
            # Keep 0-SMEM warp32 prep in a nonzero SMEM carveout tier (512 B/CTA)
            # so SM12x PDL chains into decode/live_tail avoid a ~3.2 us L1/SMEM carveout flush.
            "min_shared_mem": 512,
        }
        if use_decode_pdl
        else EMPTY_KWARGS
    )
    frozen_kw: Mapping[str, object] = (
        {
            "pdl_wait": True,
            "pdl_launch_dependents": decode_pdl_to_tail or decode_pdl_to_reduce,
            "launch_pdl": True,
        }
        if use_decode_pdl
        else EMPTY_KWARGS
    )
    tail_kw: Mapping[str, object] = {"launch_pdl": True} if decode_pdl_to_tail else EMPTY_KWARGS
    reduce_kw: Mapping[str, object] = (
        {"pdl_wait": True, "launch_pdl": True} if reduce_pdl_wait else EMPTY_KWARGS
    )
    return prep_kw, frozen_kw, tail_kw, reduce_kw


class NvidiaBackend:
    """Flat 1-shot NVIDIA CUDA Trellis KV planner backend."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"Unsupported NVIDIA Trellis KV target: {target}")
        return resolved if self._arch is None else self._arch

    def plan_encoder_for_target(
        self,
        target: AcceleratorTarget,
        *,
        bpw: int,
        head_dim: int,
        total_tokens: int,
        fuse_kv: bool,
        num_sms: int = 0,
        llc_bytes: int = 0,
    ) -> EncoderPlan:
        """Resolve an NVIDIA Viterbi encoder plan for ``target`` (CPU-testable)."""
        arch = self._resolve_arch(target)
        sms = resolve_multiprocessor_count(target, num_sms)
        smem_cap = resolve_max_shared_mem_bytes(target)
        smem_per_sm = resolve_shared_mem_bytes_per_mp(target)
        l2_budget_bytes = target_encoder_l2_budget_bytes(target, llc_bytes)
        return self._plan_encoder(
            arch,
            sms,
            smem_cap=smem_cap,
            smem_per_sm=smem_per_sm,
            l2_budget_bytes=l2_budget_bytes,
            bpw=bpw,
            head_dim=head_dim,
            total_tokens=total_tokens,
            fuse_kv=fuse_kv,
        )

    def plan_encoder(
        self,
        device: torch.device,
        *,
        bpw: int,
        head_dim: int,
        total_tokens: int,
        fuse_kv: bool,
    ) -> EncoderPlan:
        """Resolve NVIDIA Viterbi encoder config and launcher in one shot."""
        target = AcceleratorTarget.from_device(device)
        return self.plan_encoder_for_target(
            target,
            bpw=bpw,
            head_dim=head_dim,
            total_tokens=total_tokens,
            fuse_kv=fuse_kv,
            num_sms=device_multiprocessor_count(device),
            llc_bytes=device_last_level_cache_bytes(device),
        )

    @staticmethod
    def _plan_encoder(
        arch: NvidiaArchTuning,
        num_sms: int,
        *,
        smem_cap: int,
        smem_per_sm: int,
        l2_budget_bytes: int,
        bpw: int,
        head_dim: int,
        total_tokens: int,
        fuse_kv: bool,
    ) -> EncoderPlan:
        sms = max(1, num_sms)
        cap = 1 << (TRELLIS_KV_STATE_BITS - bpw)
        bp_mode = 0 if bpw == 2 else (1 if bpw <= 4 else 2)
        total_pairs = total_tokens if fuse_kv else (total_tokens // 2)

        # Tier 1: small batch fits in 1 resident SMEM-BP wave (zero global backpointer traffic).
        smem_thr, smem_st, smem_dbuf, ctas_smem = smem_tier_encoder_geometry(
            bpw, head_dim, smem_cap=smem_cap
        )
        if 0 < total_pairs <= ctas_smem * sms:
            thr, st, grps, pairs, smem_bp, dbuf = smem_thr, smem_st, 1, 1, True, smem_dbuf
            num_grps_per_side = total_tokens // 2
            bp_step_u32 = (
                (cap // 8) if bp_mode == 0 else ((cap // 4) if bp_mode == 1 else (cap // 2))
            )
            grid_ctas = max(1, total_pairs)
        else:
            # Tier 2 (1-pair) vs Tier 3 (4-pair) using the per-bpw tuned throughput geometry.
            cfg = arch.encoder.select(bits_per_weight=bpw)
            thr = cfg.block_size
            st = cap // thr
            grps = (cfg.num_warps * WARP_SIZE) // thr
            dbuf = cfg.num_stages >= 2
            smem_bp = False

            grps_4pair_side = cdiv(total_tokens, 8)
            total_grps_4pair = (2 * grps_4pair_side) if fuse_kv else grps_4pair_side
            needed_ctas_4pair = cdiv(total_grps_4pair, grps)
            if total_pairs > 0 and needed_ctas_4pair < _ENCODER_4PAIR_MIN_WAVES * sms:
                pairs = 1
                num_grps_per_side = total_tokens // 2
                bp_step_u32 = (
                    (cap // 8) if bp_mode == 0 else ((cap // 4) if bp_mode == 1 else (cap // 2))
                )
            else:
                pairs = 4
                num_grps_per_side = grps_4pair_side
                bp_step_u32 = (cap // 2) if bp_mode == 0 else (cap if bp_mode == 1 else cap * 2)

            total_grps = (2 * num_grps_per_side) if fuse_kv else num_grps_per_side
            needed_ctas = max(1, cdiv(total_grps, grps))
            smem_bytes = smem_bytes_for_persistent_encoder(bpw, grps, dbuf, pairs=pairs)
            # Driver reserves NVIDIA_CTA_RESERVED_SMEM_BYTES per resident CTA (matches cuOccupancy).
            smem_ctas = max(1, smem_per_sm // (smem_bytes + NVIDIA_CTA_RESERVED_SMEM_BYTES))
            bp_bytes_per_grp = head_dim * bp_step_u32 * 4
            l2_ctas = max(1, l2_budget_bytes // max(1, sms * bp_bytes_per_grp * grps))
            ctas_per_sm = max(1, min(smem_ctas, l2_ctas))
            grid_ctas = min(needed_ctas, sms * ctas_per_sm)

        grid_slots = grid_ctas * grps
        num_warps = (grps * thr) // WARP_SIZE
        spec = NvidiaEncoderLaunch(
            bpw=bpw,
            cap=cap,
            grps=grps,
            thr=thr,
            st=st,
            pairs=pairs,
            smem_bp=smem_bp,
            dbuf=dbuf,
            bp_step_u32=bp_step_u32,
            num_grps_per_side=num_grps_per_side,
            grid_ctas=grid_ctas,
            grid_slots=grid_slots,
            num_warps=num_warps,
            num_sms=sms,
        )
        return EncoderPlan(
            rht_num_warps=NVIDIA_ENCODER_RHT_WARPS,
            grid_ctas=grid_ctas,
            num_warps=num_warps,
            run_fused=partial(launch_viterbi_encode, spec=spec),
            launch=spec,
        )

    def plan(
        self,
        target: AcceleratorTarget,
        inputs: AttentionInputs,
        *,
        num_sms: int = 0,
    ) -> AttentionPlan:
        """Resolve a complete 1-shot NVIDIA attention plan for ``target`` (CPU-testable)."""
        arch = self._resolve_arch(target)
        sms = resolve_multiprocessor_count(target, num_sms)
        return self._plan_for_arch(
            arch,
            sms,
            inputs,
            pdl_supported=target.supports_pdl,
            fallback_warps_per_sm=resolve_max_warps_per_mp(target) // 6,
        )

    def plan_attention(self, device: torch.device, inputs: AttentionInputs) -> AttentionPlan:
        """Resolve a complete 1-shot NVIDIA attention execution plan for ``device``."""
        target = AcceleratorTarget.from_device(device)
        return self.plan(target, inputs, num_sms=device_multiprocessor_count(device))

    @staticmethod
    def _plan_for_arch(
        arch: NvidiaArchTuning,
        num_sms: int,
        inp: AttentionInputs,
        *,
        pdl_supported: bool,
        fallback_warps_per_sm: int,
    ) -> AttentionPlan:
        sms = max(1, num_sms)
        frozen_schedule = arch.frozen_d256 if inp.head_dim == 256 else arch.frozen_d128
        tail_schedule = arch.tail_d256 if inp.head_dim == 256 else arch.tail_d128
        prep = prepare_attention_stages(
            inp,
            frozen_schedule=frozen_schedule,
            tail_schedule=tail_schedule,
            sparse_union=arch.sparse_union,
            fused_tail_max_cap=arch.fused_tail_max_cap,
            hash_max_ucap=NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K,
            hash_max_dups=NVIDIA_SPARSE_UNION_HASH_MAX_DUPS,
            num_mps=sms,
            decode_max_splits=NVIDIA_DECODE_MAX_SPLITS,
            prefill_max_splits=NVIDIA_PREFILL_MAX_SPLITS,
            frozen_target_warps_per_mp=fallback_warps_per_sm,
            tail_target_warps_per_mp=fallback_warps_per_sm,
        )
        fg = prep.frozen
        eff_split_k = prep.eff_split_k
        hash_union = (
            (
                _HASH_UNION_32K
                if fg.u_cap <= NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K
                else _HASH_UNION_64K
            )
            if fg.use_hash_union
            else None
        )

        use_decode_pdl = (
            inp.has_frozen
            and pdl_supported
            and prep.frozen_cfg is not None
            and prep.frozen_cfg.variant == "decode_m0"
            and (not fg.use_sparse_union)
            and (not fg.needs_fallback)
        )
        needs_stage1 = (
            inp.has_frozen
            and (eff_split_k > _STAGE1_MIN_SPLIT_K)
            and (prep.base.total_rows <= sms // _STAGE1_MAX_ROWS_DIV)
        )
        reduce_split_k = cdiv(eff_split_k, _STAGE1_CHUNK_S) if needs_stage1 else eff_split_k
        reduce_block_s, reduce_num_warps = resolve_reduce_config(
            arch.reduce,
            has_frozen=inp.has_frozen,
            split_k=reduce_split_k,
        )

        prep_kw, frozen_pdl_kw, tail_kw, reduce_kw = _build_pdl_kwargs(
            use_decode_pdl=use_decode_pdl,
            launch_separate_tail=inp.has_tail and (not prep.use_fused_small_tail),
            needs_stage1=needs_stage1,
            pdl_supported=pdl_supported,
        )
        pdl_epilogue_max_tokens = (
            max(1, (_PDL_EPILOGUE_WAVE_MULT * sms) // max(1, inp.q_heads)) if pdl_supported else 0
        )
        run_pre_reduce = (
            partial(
                launch_split_kv_reduce_stage1,
                spec=NvidiaStage1ReduceLaunch(
                    q_heads=inp.q_heads,
                    kv_heads=inp.kv_heads,
                    seq_q=inp.seq_q,
                    m_out=fg.m_out,
                    eff_split_k=eff_split_k,
                    num_chunks=reduce_split_k,
                    total_rows=prep.base.total_rows,
                    head_dim=inp.head_dim,
                    gqa=prep.base.gqa,
                    pack_gqa=prep.base.pack_gqa_tail,
                    frozen_per_query=prep.base.use_per_query_frozen,
                    m_pad_per_q=fg.m_out_per_q,
                    frozen_group_q=fg.frozen_group_q,
                    stage1_chunk_s=_STAGE1_CHUNK_S,
                    stage1_warps=_STAGE1_WARPS,
                    pdl_launch_dependents=pdl_supported,
                ),
            )
            if needs_stage1
            else None
        )
        return build_attention_plan(
            prep,
            accel_backend="cuda",
            frozen_pass=(
                _frozen_pass(prep.frozen_cfg, pdl_kwargs=frozen_pdl_kw)
                if prep.frozen_cfg is not None
                else None
            ),
            fallback_pass=(
                _frozen_pass(prep.fallback_cfg) if prep.fallback_cfg is not None else None
            ),
            hash_union=hash_union,
            reduce_block_s=reduce_block_s,
            reduce_num_warps=reduce_num_warps,
            pdl_epilogue_max_tokens=pdl_epilogue_max_tokens,
            prep_kwargs=prep_kw,
            tail_kwargs=tail_kw,
            reduce_kwargs=reduce_kw,
            run_pre_reduce=run_pre_reduce,
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Build an NVIDIA backend, either resolving tuning per-device or pinned to ``arch``."""
    return NvidiaBackend(arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "NvidiaBackend",
    "make_backend",
]
