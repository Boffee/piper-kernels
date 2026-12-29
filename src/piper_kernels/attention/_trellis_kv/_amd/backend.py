"""AMD gfx1200/gfx1201 host backend bridging V2 ``tuning.py`` to pure Gluon ``kernels/``."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.targets import (
    WARP_SIZE,
    AcceleratorTarget,
    device_last_level_cache_bytes,
    device_multiprocessor_count,
    resolve_max_shared_mem_bytes,
    resolve_max_warps_per_mp,
    resolve_multiprocessor_count,
)
from piper_kernels._tuning import TileConfig

from .._planning import (
    AttentionVendorPolicy,
    build_attention_plan,
    cdiv,
    prepare_attention_stages,
    resolve_reduce_config,
)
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
    AMD_DECODE_MAX_SPLITS,
    AMD_LAST_CTA_MIN_WARPS,
    AMD_PREFILL_MAX_SPLITS,
    AMD_SPARSE_UNION_HASH_CAP_32K,
    AMD_SPARSE_UNION_HASH_CAP_64K,
    AMD_SPARSE_UNION_HASH_MAX_DUPS,
    AMD_SPARSE_UNION_HASH_MAX_UCAP_32K,
    AMD_SPARSE_UNION_HASH_MAX_UCAP_64K,
    AMD_SPARSE_UNION_HASH_WARPS,
    AmdArchTuning,
    resolve_arch_tuning,
    target_encoder_l2_budget_bytes,
)

if TYPE_CHECKING:
    import torch

# Uncalibrated prefill min-K guard (unused once 2-term k_ref is calibrated).
_PREFILL_FALLBACK_MIN_K_PER_SPLIT = 256
_AMD_ATTN_POLICY = AttentionVendorPolicy(
    hash_max_ucap=AMD_SPARSE_UNION_HASH_MAX_UCAP_64K,
    hash_max_dups=AMD_SPARSE_UNION_HASH_MAX_DUPS,
    decode_max_splits=AMD_DECODE_MAX_SPLITS,
    prefill_max_splits=AMD_PREFILL_MAX_SPLITS,
    uncalibrated_prefill_min_k_per_split=_PREFILL_FALLBACK_MIN_K_PER_SPLIT,
)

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


def _frozen_pass(cfg: TileConfig) -> FrozenPassPlan:
    kernel = (
        trellis_kv_decode_m0_amd_kernel
        if cfg.variant == "decode_m0"
        else trellis_kv_prefill_m1_amd_kernel
    )
    return FrozenPassPlan(
        kernel=kernel,
        block_m=cfg.block_m,
        kwargs={
            "l_bits": TRELLIS_KV_STATE_BITS,
            "num_warps": cfg.num_warps,
            "num_stages": cfg.num_stages,
            **_LDS_FENCE_OPTS,
        },
    )


class AmdBackend:
    """Flat 1-shot AMD gfx1200/gfx1201 Trellis KV planner backend."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"Unsupported AMD Trellis KV target: {target}")
        return resolved if self._arch is None else self._arch

    def plan_encoder_for_target(
        self,
        target: AcceleratorTarget,
        *,
        bpw: int,
        head_dim: int = 128,
        total_tokens: int = 64,
        fuse_kv: bool = True,
        num_wgps: int = 0,
        llc_bytes: int = 0,
    ) -> EncoderPlan:
        """Resolve an AMD Viterbi encoder plan for ``target`` (CPU-testable)."""
        arch = self._resolve_arch(target)
        wgps = resolve_multiprocessor_count(target, num_wgps)
        l2_budget_bytes = target_encoder_l2_budget_bytes(target, llc_bytes)
        return self._plan_encoder(
            arch,
            wgps,
            lds_cap_bytes=resolve_max_shared_mem_bytes(target),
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
        """Resolve AMD Viterbi encoder plan in one shot."""
        target = AcceleratorTarget.from_device(device)
        return self.plan_encoder_for_target(
            target,
            bpw=bpw,
            head_dim=head_dim,
            total_tokens=total_tokens,
            fuse_kv=fuse_kv,
            num_wgps=device_multiprocessor_count(device),
            llc_bytes=device_last_level_cache_bytes(device),
        )

    @staticmethod
    def _plan_encoder(
        arch: AmdArchTuning,
        num_wgps: int,
        *,
        lds_cap_bytes: int,
        l2_budget_bytes: int,
        bpw: int,
        head_dim: int,
        total_tokens: int,
        fuse_kv: bool,
    ) -> EncoderPlan:
        wgps = max(1, num_wgps)
        l_bits = TRELLIS_KV_STATE_BITS
        m_bits = l_bits - bpw
        cap = 1 << m_bits
        threads = min(max(WARP_SIZE, cap), 256)
        use_readlane = (m_bits < bpw) and (cap == 32)
        bp_itemsize = 2 if bpw == 2 else 4
        bp_step_stride = cap * (2 if bpw > 4 else 1)
        lds_bytes = (1 << l_bits) * 4 + (0 if use_readlane else (2 * cap * 16))
        ctas_per_wgp = max(1, min(lds_cap_bytes // lds_bytes, arch.encoder.block_size // threads))
        bp_bytes_per_grp = head_dim * bp_step_stride * bp_itemsize
        max_slots_by_l2 = max(wgps, l2_budget_bytes // max(1, bp_bytes_per_grp))
        num_groups = cdiv(total_tokens, 8)
        total_groups = (2 * num_groups) if fuse_kv else num_groups
        grid_ctas = max(1, min(total_groups, wgps * ctas_per_wgp, max_slots_by_l2))
        num_warps = threads // WARP_SIZE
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
            rht_num_warps=arch.encoder.num_warps,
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
        num_wgps: int = 0,
    ) -> AttentionPlan:
        """Resolve a complete 1-shot AMD attention plan for ``target`` (CPU-testable)."""
        arch = self._resolve_arch(target)
        wgps = resolve_multiprocessor_count(target, num_wgps)
        return self._plan_for_arch(
            arch, wgps, inputs, max_warps_per_wgp=resolve_max_warps_per_mp(target)
        )

    def plan_attention(self, device: torch.device, inputs: AttentionInputs) -> AttentionPlan:
        """Resolve a complete 1-shot AMD attention execution plan for ``device``."""
        target = AcceleratorTarget.from_device(device)
        return self.plan(target, inputs, num_wgps=device_multiprocessor_count(device))

    @staticmethod
    def _plan_for_arch(
        arch: AmdArchTuning,
        num_wgps: int,
        inp: AttentionInputs,
        *,
        max_warps_per_wgp: int,
    ) -> AttentionPlan:
        wgps = max(1, num_wgps)
        frozen_schedule = arch.frozen_d256 if inp.head_dim == 256 else arch.frozen_d128
        tail_schedule = arch.tail_d256 if inp.head_dim == 256 else arch.tail_d128
        prep = prepare_attention_stages(
            inp,
            frozen_schedule=frozen_schedule,
            tail_schedule=tail_schedule,
            sparse_union=arch.sparse_union,
            fused_tail_max_cap=arch.fused_tail_max_cap,
            policy=_AMD_ATTN_POLICY,
            num_mps=wgps,
            # Uncalibrated occupancy targets (37.5% frozen, 25% tail of 64-wave RDNA4 WGP).
            frozen_target_warps_per_mp=(3 * max_warps_per_wgp) // 8,
            tail_target_warps_per_mp=max_warps_per_wgp // 4,
        )
        use_last_cta_quant = inp.needs_rot_buf and arch.last_cta_quant_max_tokens.allows(
            prep.base.total_tokens
        )
        reduce_block_s, reduce_num_warps = resolve_reduce_config(
            arch.reduce,
            has_frozen=inp.has_frozen,
            split_k=prep.eff_split_k,
            min_warps=AMD_LAST_CTA_MIN_WARPS if use_last_cta_quant else 1,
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
            frozen_pass=_frozen_pass(prep.frozen_cfg) if prep.frozen_cfg is not None else None,
            fallback_pass=(
                _frozen_pass(prep.fallback_cfg) if prep.fallback_cfg is not None else None
            ),
            hash_union=hash_union,
            reduce_block_s=reduce_block_s,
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
