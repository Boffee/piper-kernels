"""NVIDIA CUDA host backend bridging ``tuning/`` to pure Gluon ``kernels/``."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING

from piper_kernels._triton.runtime import device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget

from .._planning import build_attention_plan, cdiv, prepare_attention_stages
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
    NVIDIA_SPARSE_UNION_HASH_CAP_32K,
    NVIDIA_SPARSE_UNION_HASH_CAP_64K,
    NVIDIA_SPARSE_UNION_HASH_MAX_DUPS,
    NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K,
    NVIDIA_SPARSE_UNION_HASH_WARPS,
    NvidiaArchTuning,
    NvidiaDecodeM0Config,
    NvidiaEncoderTuning,
    NvidiaFrozenConfig,
    NvidiaPrefillM1Config,
    NvidiaPrefillM1WSConfig,
    match_encoder_rule,
    match_reduce_rule,
    resolve_arch_tuning,
    select_split_k,
)

if TYPE_CHECKING:
    import torch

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
    cfg: NvidiaFrozenConfig,
    *,
    pdl_kwargs: Mapping[str, object] = EMPTY_KWARGS,
) -> FrozenPassPlan:
    match cfg:
        case NvidiaDecodeM0Config():
            kernel = trellis_kv_decode_m0_nvidia_kernel
        case NvidiaPrefillM1WSConfig():
            kernel = trellis_kv_prefill_m1_ws_nvidia_kernel
        case NvidiaPrefillM1Config():
            kernel = trellis_kv_prefill_m1_nvidia_kernel
    kwargs: dict[str, object] = {"n_warps": cfg.warps, "num_warps": cfg.warps}
    if cfg.maxnreg is not None:
        kwargs["maxnreg"] = cfg.maxnreg
    if pdl_kwargs:
        kwargs.update(pdl_kwargs)
    return FrozenPassPlan(kernel=kernel, block_m=cfg.bm, kwargs=kwargs)


def _build_pdl_kwargs(
    *,
    use_decode_pdl: bool,
    launch_separate_tail: bool,
    needs_stage1: bool,
    pdl_epilogue: bool,
    use_fused_convrot: bool,
    q_heads: int,
    max_prep_grid_x: int,
    max_epilogue_tokens: int,
) -> tuple[
    Mapping[str, object],
    Mapping[str, object],
    Mapping[str, object],
    Mapping[str, object],
    Mapping[str, object],
    Mapping[str, object],
]:
    """Build Programmatic Dependent Launch edge kwargs (empty mappings when disabled)."""
    decode_pdl_to_reduce = use_decode_pdl and (not launch_separate_tail) and (not needs_stage1)
    reduce_pdl_wait = (needs_stage1 and pdl_epilogue) or decode_pdl_to_reduce

    prep_kw: Mapping[str, object] = (
        {
            "pdl_launch_dependents": True,
            "pdl_max_grid_x": max_prep_grid_x,
            # Keep 0-SMEM warp32 prep in the >=16 KB SMEM carveout tier (32 CTAs/SM * 512 B)
            # so SM12x PDL chains into decode/live_tail avoid a ~3.2 us L1/SMEM carveout flush.
            "min_shared_mem": 512,
        }
        if use_decode_pdl
        else EMPTY_KWARGS
    )
    frozen_kw: Mapping[str, object] = (
        {
            "pdl_wait": True,
            "pdl_launch_dependents": launch_separate_tail or decode_pdl_to_reduce,
            "launch_pdl": True,
        }
        if use_decode_pdl
        else EMPTY_KWARGS
    )
    tail_kw: Mapping[str, object] = {"launch_pdl": True} if use_decode_pdl else EMPTY_KWARGS

    reduce_kw: dict[str, object] = {}
    if reduce_pdl_wait:
        reduce_kw["pdl_wait"] = True
        reduce_kw["launch_pdl"] = True
    if use_fused_convrot and pdl_epilogue:
        reduce_kw["pdl_launch_dependents"] = True
        reduce_kw["pdl_max_grid_x"] = max_epilogue_tokens * q_heads

    if pdl_epilogue:
        quant_stride64_kw: Mapping[str, object] = {
            "pdl_wait": True,
            "pdl_launch_dependents": True,
            "pdl_max_grid_x": max_epilogue_tokens,
            "launch_pdl": True,
        }
        quant_groups_kw: Mapping[str, object] = {
            "pdl_wait": True,
            "pdl_launch_dependents": True,
            "pdl_max_grid_x": max_epilogue_tokens * q_heads,
            "launch_pdl": True,
        }
    else:
        quant_stride64_kw = EMPTY_KWARGS
        quant_groups_kw = EMPTY_KWARGS

    return (
        prep_kw,
        frozen_kw,
        tail_kw,
        reduce_kw if reduce_kw else EMPTY_KWARGS,
        quant_stride64_kw,
        quant_groups_kw,
    )


class NvidiaBackend:
    """Flat 1-shot NVIDIA CUDA Trellis KV planner backend."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _arch_for(self, device: torch.device) -> NvidiaArchTuning:
        if self._arch is not None:
            return self._arch
        target = AcceleratorTarget.from_device(device)
        arch = resolve_arch_tuning(target)
        if arch is None:
            raise ValueError(f"Unsupported NVIDIA Trellis KV target: {target}")
        return arch

    def _pinned_arch(self, method: str) -> NvidiaArchTuning:
        if self._arch is None:
            raise ValueError(
                f"NvidiaBackend.{method}() requires a pinned arch; use the device-resolved method"
            )
        return self._arch

    def plan_encoder_for_sms(
        self,
        *,
        bpw: int,
        head_dim: int,
        total_tokens: int,
        fuse_kv: bool,
        num_sms: int,
    ) -> EncoderPlan:
        """Resolve an NVIDIA Viterbi encoder plan for a pinned ``arch`` (CPU-testable)."""
        return self._plan_encoder(
            self._pinned_arch("plan_encoder_for_sms").encoder,
            num_sms,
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
        return self._plan_encoder(
            self._arch_for(device).encoder,
            max(1, device_sm_count(device)),
            bpw=bpw,
            head_dim=head_dim,
            total_tokens=total_tokens,
            fuse_kv=fuse_kv,
        )

    @staticmethod
    def _plan_encoder(
        enc: NvidiaEncoderTuning,
        num_sms: int,
        *,
        bpw: int,
        head_dim: int,
        total_tokens: int,
        fuse_kv: bool,
    ) -> EncoderPlan:
        sms = max(1, num_sms)
        total_pairs = total_tokens if fuse_kv else (total_tokens // 2)
        cfg = match_encoder_rule(
            enc,
            bpw=bpw,
            head_dim=head_dim,
            total_pairs=total_pairs,
            num_sms=sms,
        )
        cap = 1 << (TRELLIS_KV_STATE_BITS - bpw)
        bp_mode = 0 if bpw == 2 else (1 if bpw <= 4 else 2)
        if cfg.pairs == 1:
            num_grps_per_side = total_tokens // 2
            bp_step_u32 = (
                (cap // 8) if bp_mode == 0 else ((cap // 4) if bp_mode == 1 else (cap // 2))
            )
        else:
            num_grps_per_side = cdiv(total_tokens, 8)
            bp_step_u32 = (cap // 2) if bp_mode == 0 else (cap if bp_mode == 1 else cap * 2)
        total_grps = (2 * num_grps_per_side) if fuse_kv else num_grps_per_side
        needed_ctas = cdiv(total_grps, cfg.grps)
        if cfg.smem_bp:
            grid_ctas = needed_ctas
        else:
            bp_bytes_per_grp = head_dim * bp_step_u32 * 4
            max_ctas_per_sm_by_mem = (enc.l2_budget_mb * 1024 * 1024) // max(
                1, sms * bp_bytes_per_grp * cfg.grps
            )
            ctas_per_sm = max(1, min(cfg.ctas, max_ctas_per_sm_by_mem))
            grid_ctas = min(needed_ctas, sms * ctas_per_sm)
        grid_slots = grid_ctas * cfg.grps
        num_warps = (cfg.grps * cfg.thr) // 32
        spec = NvidiaEncoderLaunch(
            bpw=bpw,
            cap=cap,
            grps=cfg.grps,
            thr=cfg.thr,
            st=cfg.st,
            pairs=cfg.pairs,
            smem_bp=cfg.smem_bp,
            dbuf=cfg.dbuf,
            bp_step_u32=bp_step_u32,
            num_grps_per_side=num_grps_per_side,
            grid_ctas=grid_ctas,
            grid_slots=grid_slots,
            num_warps=num_warps,
        )
        return EncoderPlan(
            rht_num_warps=enc.rht_num_warps,
            grid_ctas=grid_ctas,
            num_warps=num_warps,
            run_fused=partial(launch_viterbi_encode, spec=spec),
            launch=spec,
        )

    def plan(self, inputs: AttentionInputs, *, num_sms: int) -> AttentionPlan:
        """Resolve a complete 1-shot attention plan for a pinned ``arch`` (CPU-testable)."""
        return self._plan_for_arch(self._pinned_arch("plan"), num_sms, inputs)

    def plan_attention(self, device: torch.device, inputs: AttentionInputs) -> AttentionPlan:
        """Resolve a complete 1-shot NVIDIA attention execution plan for ``device``."""
        return self._plan_for_arch(self._arch_for(device), max(1, device_sm_count(device)), inputs)

    @staticmethod
    def _plan_for_arch(
        arch: NvidiaArchTuning,
        num_sms: int,
        inp: AttentionInputs,
    ) -> AttentionPlan:
        sms = max(1, num_sms)
        prep = prepare_attention_stages(
            inp,
            sparse_union=arch.sparse_union,
            frozen_rules=arch.frozen.rules,
            tail_rules=arch.tail.rules,
            hash_max_dups=NVIDIA_SPARSE_UNION_HASH_MAX_DUPS,
            fused_tail_max_seq_q=arch.tail.fused_max_seq_q,
            fused_tail_max_cap=arch.tail.fused_max_cap,
            tail_target_ctas=max(1, sms * arch.tail.ctas_per_sm),
            tail_max_splits=arch.tail.max_splits,
        )
        fg = prep.frozen
        eff_split_k = (
            select_split_k(
                prep.frozen_cfg,
                workspace_bytes=arch.frozen.split_k_workspace_bytes,
                base_ctas=fg.base_ctas,
                total_tiles=fg.total_tiles,
                num_sms=sms,
                bytes_per_split=fg.bytes_per_split,
            )
            if prep.frozen_cfg is not None
            else 1
        )
        hash_union = (
            (
                _HASH_UNION_32K
                if fg.u_cap <= NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K
                else _HASH_UNION_64K
            )
            if fg.use_hash_union
            else None
        )

        supports_decode_pdl = (
            isinstance(prep.frozen_cfg, NvidiaDecodeM0Config) and prep.frozen_cfg.pdl
        )
        use_decode_pdl = (
            inp.has_frozen
            and supports_decode_pdl
            and (not fg.use_sparse_union)
            and (not fg.needs_fallback)
        )
        needs_stage1 = (
            inp.has_frozen
            and (eff_split_k > arch.reduce.stage1_min_split_k)
            and (prep.base.total_rows <= sms // arch.reduce.stage1_max_rows_div)
        )
        reduce_split_k = (
            cdiv(eff_split_k, arch.reduce.stage1_chunk_s) if needs_stage1 else eff_split_k
        )
        reduce_cfg = match_reduce_rule(
            arch.reduce,
            has_frozen=inp.has_frozen,
            reduce_split_k=reduce_split_k,
        )

        prep_kw, frozen_pdl_kw, tail_kw, reduce_kw, q64_kw, qgrp_kw = _build_pdl_kwargs(
            use_decode_pdl=use_decode_pdl,
            launch_separate_tail=inp.has_tail and (not prep.use_fused_small_tail),
            needs_stage1=needs_stage1,
            pdl_epilogue=arch.pdl_epilogue,
            use_fused_convrot=inp.use_fused_convrot,
            q_heads=inp.q_heads,
            max_prep_grid_x=arch.pdl_max_prep_grid_x,
            max_epilogue_tokens=arch.pdl_max_epilogue_tokens,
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
                    stage1_chunk_s=arch.reduce.stage1_chunk_s,
                    stage1_warps=arch.reduce.stage1_warps,
                    pdl_launch_dependents=arch.pdl_epilogue,
                ),
            )
            if needs_stage1
            else None
        )
        return build_attention_plan(
            prep,
            accel_backend="cuda",
            eff_split_k=eff_split_k,
            frozen_pass=(
                _frozen_pass(prep.frozen_cfg, pdl_kwargs=frozen_pdl_kw)
                if prep.frozen_cfg is not None
                else None
            ),
            fallback_pass=(
                _frozen_pass(prep.fallback_cfg) if prep.fallback_cfg is not None else None
            ),
            hash_union=hash_union,
            reduce_block_s=reduce_cfg.block_s,
            reduce_num_warps=reduce_cfg.warps,
            prep_kwargs=prep_kw,
            tail_kwargs=tail_kw,
            reduce_kwargs=reduce_kw,
            quant_stride64_kwargs=q64_kw,
            quant_groups_kwargs=qgrp_kw,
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
