"""AMD gfx1200/gfx1201 host backend bridging ``tuning/`` to pure Gluon ``kernels/``."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget

from .._planning import build_attention_plan, prepare_attention_stages
from ..contracts import (
    TRELLIS_KV_STATE_BITS,
    AttentionInputs,
    AttentionPlan,
    EncoderPlan,
    FrozenPassPlan,
    HashUnionPlan,
)
from .kernels import (
    _build_sparse_union_hash_amd_kernel,
    _trellis_decode_m0_amd_kernel,
    _trellis_prefill_m1_amd_kernel,
    launch_viterbi_encode_amd,
)
from .tuning import (
    AMD_SPARSE_UNION_HASH_CAP,
    AMD_SPARSE_UNION_HASH_MAX_DUPS,
    AMD_SPARSE_UNION_HASH_WARPS,
    AmdArchTuning,
    DecodeM0Config,
    FrozenConfig,
    PrefillM1Config,
    match_reduce_rule,
    resolve_arch_tuning,
    select_split_k,
)

if TYPE_CHECKING:
    import torch

_LDS_FENCE_OPTS: Mapping[str, object] = MappingProxyType(lds_only_fence_options(True))
_HASH_UNION_PLAN = HashUnionPlan(
    kernel=_build_sparse_union_hash_amd_kernel,
    kwargs=MappingProxyType(
        {
            "HASH_CAP": AMD_SPARSE_UNION_HASH_CAP,
            "NUM_WARPS": AMD_SPARSE_UNION_HASH_WARPS,
            "num_warps": AMD_SPARSE_UNION_HASH_WARPS,
            "num_stages": 1,
            **_LDS_FENCE_OPTS,
        }
    ),
)


def _frozen_pass(cfg: FrozenConfig) -> FrozenPassPlan:
    match cfg:
        case DecodeM0Config():
            kernel = _trellis_decode_m0_amd_kernel
        case PrefillM1Config():
            kernel = _trellis_prefill_m1_amd_kernel
    return FrozenPassPlan(
        kernel=kernel,
        block_m=cfg.bm,
        kwargs={
            "L_BITS": TRELLIS_KV_STATE_BITS,
            "num_warps": cfg.warps,
            "num_stages": 1,
            **_LDS_FENCE_OPTS,
        },
    )


class AmdBackend:
    """Flat 1-shot AMD gfx1200/gfx1201 Trellis KV planner backend."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _arch_for(self, device: torch.device) -> AmdArchTuning:
        if self._arch is not None:
            return self._arch
        return resolve_arch_tuning(AcceleratorTarget.from_device(device))

    def _pinned_arch(self, method: str) -> AmdArchTuning:
        if self._arch is None:
            raise ValueError(
                f"AmdBackend.{method}() requires a pinned arch; use the device-resolved method"
            )
        return self._arch

    def plan_encoder_for_wgps(
        self,
        *,
        bpw: int,
        num_wgps: int,
    ) -> EncoderPlan:
        """Resolve an AMD Viterbi encoder plan for a pinned ``arch`` (CPU-testable)."""
        return self._plan_encoder_for_arch(
            self._pinned_arch("plan_encoder_for_wgps"), num_wgps, bpw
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
        """Resolve AMD Viterbi encoder plan in one shot."""
        del head_dim, total_tokens, fuse_kv
        return self._plan_encoder_for_arch(
            self._arch_for(device), max(1, device_sm_count(device)), bpw
        )

    @staticmethod
    def _plan_encoder_for_arch(
        arch: AmdArchTuning,
        num_wgps: int,
        bpw: int,
    ) -> EncoderPlan:
        enc = arch.encoder
        return EncoderPlan(
            rht_num_warps=enc.rht_num_warps,
            run_fused=partial(
                launch_viterbi_encode_amd,
                bpw=bpw,
                wgp_lds_bytes=enc.wgp_lds_bytes,
                l2_budget_mb=enc.l2_budget_mb,
                num_wgps=max(1, num_wgps),
            ),
        )

    def plan(self, inputs: AttentionInputs, *, num_wgps: int) -> AttentionPlan:
        """Resolve a complete 1-shot attention plan for a pinned ``arch`` (CPU-testable)."""
        return self._plan_for_arch(self._pinned_arch("plan"), num_wgps, inputs)

    def plan_attention(self, device: torch.device, inputs: AttentionInputs) -> AttentionPlan:
        """Resolve a complete 1-shot AMD attention execution plan for ``device``."""
        return self._plan_for_arch(self._arch_for(device), max(1, device_sm_count(device)), inputs)

    @staticmethod
    def _plan_for_arch(
        arch: AmdArchTuning,
        num_wgps: int,
        inp: AttentionInputs,
    ) -> AttentionPlan:
        wgps = max(1, num_wgps)
        max_fused_cap = arch.tail.fused_max_cap_m1 if inp.seq_q == 1 else arch.tail.fused_max_cap
        prep = prepare_attention_stages(
            inp,
            sparse_union=arch.sparse_union,
            frozen_rules=arch.frozen.rules,
            tail_rules=arch.tail.rules,
            hash_max_dups=AMD_SPARSE_UNION_HASH_MAX_DUPS,
            fused_tail_max_seq_q=arch.tail.fused_max_seq_q,
            fused_tail_max_cap=max_fused_cap,
            tail_target_ctas=max(1, wgps * arch.tail.ctas_per_wgp),
            tail_max_splits=arch.tail.max_splits,
        )
        eff_split_k = (
            select_split_k(
                prep.frozen_cfg,
                workspace_bytes=arch.frozen.split_k_workspace_bytes,
                cus_per_wgp=arch.frozen.cus_per_wgp,
                base_ctas=prep.frozen.base_ctas,
                total_tiles=prep.frozen.total_tiles,
                num_wgps=wgps,
                bytes_per_split=prep.frozen.bytes_per_split,
            )
            if prep.frozen_cfg is not None
            else 1
        )
        use_last_cta_quant = inp.needs_rot_buf and (
            prep.base.total_tokens <= arch.quant.last_cta_max_tokens
        )
        reduce_block_s, reduce_num_warps = match_reduce_rule(
            arch.reduce,
            has_frozen=inp.has_frozen,
            eff_split_k=eff_split_k,
            use_last_cta_quant=use_last_cta_quant,
        )
        return build_attention_plan(
            prep,
            accel_backend="hip",
            eff_split_k=eff_split_k,
            frozen_pass=_frozen_pass(prep.frozen_cfg) if prep.frozen_cfg is not None else None,
            fallback_pass=(
                _frozen_pass(prep.fallback_cfg) if prep.fallback_cfg is not None else None
            ),
            hash_union=_HASH_UNION_PLAN if prep.frozen.use_hash_union else None,
            reduce_block_s=reduce_block_s,
            reduce_num_warps=reduce_num_warps,
            use_last_cta_quant=use_last_cta_quant,
            reduce_kwargs=_LDS_FENCE_OPTS,
            quant_stride64_kwargs=_LDS_FENCE_OPTS,
        )


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Build an AMD backend, either resolving tuning per-device or pinned to ``arch``."""
    return AmdBackend(arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "AmdBackend",
    "make_backend",
]
