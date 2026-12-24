"""AMD gfx1200/gfx1201 host backend bridging ``tuning/`` to pure Gluon ``kernels/``."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_multiprocessor_count
from piper_kernels._triton.targets import AcceleratorTarget

from .._planning import build_attention_plan, cdiv, prepare_attention_stages
from ..contracts import (
    TRELLIS_KV_STATE_BITS,
    AttentionInputs,
    AttentionPlan,
    EncoderPlan,
    FrozenPassPlan,
    HashUnionPlan,
)
from .kernels import (
    trellis_kv_decode_m0_amd_kernel,
    trellis_kv_prefill_m1_amd_kernel,
    trellis_kv_sparse_union_hash_amd_kernel,
)
from .launch import AmdEncoderLaunch, launch_viterbi_encode
from .tuning import (
    AMD_LAST_CTA_MIN_WARPS,
    AMD_SPARSE_UNION_HASH_CAP_32K,
    AMD_SPARSE_UNION_HASH_CAP_64K,
    AMD_SPARSE_UNION_HASH_MAX_DUPS,
    AMD_SPARSE_UNION_HASH_MAX_UCAP_32K,
    AMD_SPARSE_UNION_HASH_WARPS,
    AmdArchTuning,
    AmdDecodeM0Config,
    AmdEncoderTuning,
    AmdFrozenConfig,
    AmdPrefillM1Config,
    match_split_k_rule,
    resolve_arch_tuning,
    select_split_k,
)

if TYPE_CHECKING:
    import torch

_AMD_WGP_LDS_BYTES = 65_536
_LDS_FENCE_OPTS: Mapping[str, object] = MappingProxyType(lds_only_fence_options(True))
_HASH_UNION_32K = HashUnionPlan(
    kernel=trellis_kv_sparse_union_hash_amd_kernel,
    kwargs=MappingProxyType(
        {
            "hash_cap": AMD_SPARSE_UNION_HASH_CAP_32K,
            "n_warps": AMD_SPARSE_UNION_HASH_WARPS,
            "num_warps": AMD_SPARSE_UNION_HASH_WARPS,
            "num_stages": 1,
            **_LDS_FENCE_OPTS,
        }
    ),
)
_HASH_UNION_64K = HashUnionPlan(
    kernel=trellis_kv_sparse_union_hash_amd_kernel,
    kwargs=MappingProxyType(
        {
            "hash_cap": AMD_SPARSE_UNION_HASH_CAP_64K,
            "n_warps": AMD_SPARSE_UNION_HASH_WARPS,
            "num_warps": AMD_SPARSE_UNION_HASH_WARPS,
            "num_stages": 1,
            **_LDS_FENCE_OPTS,
        }
    ),
)


def _frozen_pass(cfg: AmdFrozenConfig) -> FrozenPassPlan:
    match cfg:
        case AmdDecodeM0Config():
            kernel = trellis_kv_decode_m0_amd_kernel
        case AmdPrefillM1Config():
            kernel = trellis_kv_prefill_m1_amd_kernel
    return FrozenPassPlan(
        kernel=kernel,
        block_m=cfg.bm,
        kwargs={
            "l_bits": TRELLIS_KV_STATE_BITS,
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
        target = AcceleratorTarget.from_device(device)
        arch = resolve_arch_tuning(target)
        if arch is None:
            raise ValueError(f"Unsupported AMD Trellis KV target: {target}")
        return arch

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
        head_dim: int = 128,
        total_tokens: int = 64,
        fuse_kv: bool = True,
    ) -> EncoderPlan:
        """Resolve an AMD Viterbi encoder plan for a pinned ``arch`` (CPU-testable)."""
        return self._plan_encoder(
            self._pinned_arch("plan_encoder_for_wgps").encoder,
            num_wgps,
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
        """Resolve AMD Viterbi encoder plan in one shot."""
        return self._plan_encoder(
            self._arch_for(device).encoder,
            max(1, device_multiprocessor_count(device)),
            bpw=bpw,
            head_dim=head_dim,
            total_tokens=total_tokens,
            fuse_kv=fuse_kv,
        )

    @staticmethod
    def _plan_encoder(
        enc: AmdEncoderTuning,
        num_wgps: int,
        *,
        bpw: int,
        head_dim: int,
        total_tokens: int,
        fuse_kv: bool,
    ) -> EncoderPlan:
        wgps = max(1, num_wgps)
        l_bits = TRELLIS_KV_STATE_BITS
        m_bits = l_bits - bpw
        cap = 1 << m_bits
        threads = min(max(32, cap), 256)
        use_readlane = (m_bits < bpw) and (cap == 32)
        bp_itemsize = 2 if bpw == 2 else 4
        bp_step_stride = cap * (2 if bpw > 4 else 1)
        lds_bytes = (1 << l_bits) * 4 + (0 if use_readlane else (2 * cap * 16))
        ctas_per_wgp = max(1, min(_AMD_WGP_LDS_BYTES // lds_bytes, enc.wgp_max_threads // threads))
        bp_bytes_per_grp = head_dim * bp_step_stride * bp_itemsize
        max_slots_by_l2 = max(wgps, (enc.l2_budget_mb * 1024 * 1024) // max(1, bp_bytes_per_grp))
        num_groups = cdiv(total_tokens, 8)
        total_groups = (2 * num_groups) if fuse_kv else num_groups
        grid_ctas = max(1, min(total_groups, wgps * ctas_per_wgp, max_slots_by_l2))
        num_warps = threads // 32
        spec = AmdEncoderLaunch(
            bpw=bpw,
            cap=cap,
            threads=threads,
            use_readlane=use_readlane,
            bp_step_stride=bp_step_stride,
            grid_ctas=grid_ctas,
            num_warps=num_warps,
        )
        return EncoderPlan(
            rht_num_warps=enc.rht_num_warps,
            grid_ctas=grid_ctas,
            num_warps=num_warps,
            run_fused=partial(launch_viterbi_encode, spec=spec),
            launch=spec,
        )

    def plan(self, inputs: AttentionInputs, *, num_wgps: int) -> AttentionPlan:
        """Resolve a complete 1-shot attention plan for a pinned ``arch`` (CPU-testable)."""
        return self._plan_for_arch(self._pinned_arch("plan"), num_wgps, inputs)

    def plan_attention(self, device: torch.device, inputs: AttentionInputs) -> AttentionPlan:
        """Resolve a complete 1-shot AMD attention execution plan for ``device``."""
        return self._plan_for_arch(
            self._arch_for(device), max(1, device_multiprocessor_count(device)), inputs
        )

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
        reduce_cfg = match_split_k_rule(
            arch.reduce.rules,
            has_frozen=inp.has_frozen,
            split_k=eff_split_k,
        )
        reduce_num_warps = (
            max(AMD_LAST_CTA_MIN_WARPS, reduce_cfg.warps)
            if use_last_cta_quant
            else reduce_cfg.warps
        )
        hash_union = (
            (
                _HASH_UNION_32K
                if prep.frozen.u_cap <= AMD_SPARSE_UNION_HASH_MAX_UCAP_32K
                else _HASH_UNION_64K
            )
            if prep.frozen.use_hash_union
            else None
        )
        return build_attention_plan(
            prep,
            accel_backend="hip",
            eff_split_k=eff_split_k,
            frozen_pass=_frozen_pass(prep.frozen_cfg) if prep.frozen_cfg is not None else None,
            fallback_pass=(
                _frozen_pass(prep.fallback_cfg) if prep.fallback_cfg is not None else None
            ),
            hash_union=hash_union,
            reduce_block_s=reduce_cfg.block_s,
            reduce_num_warps=reduce_num_warps,
            use_last_cta_quant=use_last_cta_quant,
            tail_kwargs=_LDS_FENCE_OPTS,
            reduce_kwargs=_LDS_FENCE_OPTS,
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
