"""NVIDIA V2 autotuning stage definitions for Trellis KV attention."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import torch

from piper_kernels._triton.runtime import device_multiprocessor_count
from piper_kernels._triton.targets import (
    AcceleratorTarget,
    resolve_max_shared_mem_bytes,
    resolve_multiprocessor_count,
    resolve_warp_size,
)
from piper_kernels._tuning import BlockConfig, TraitValue
from piper_kernels.attention._trellis_kv._nvidia import backend as nv_backend
from piper_kernels.attention._trellis_kv._nvidia import kernels as nv_kernels
from piper_kernels.attention._trellis_kv._nvidia import tuning as nv_tuning
from piper_kernels.attention._trellis_kv.contracts import TrellisKVBackend

from .._v2 import prepare_trait_field, register_trait_stage
from ..engine import StageHarness, all_launched_spills, unaligned_spills
from ._harness import (
    KV_HEADS,
    make_encoder_runner,
    register_frozen_wave_stages,
    register_fused_tail_threshold_stage,
    register_reduce_stage,
    register_sparse_union_stage,
    register_tail_wave_stages,
)

FROZEN_D128, FROZEN_D256 = register_frozen_wave_stages(
    backends=("cuda",),
    vendor_name="NVIDIA",
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
    spill_kernels=(
        nv_kernels.trellis_kv_decode_m0_nvidia_kernel,
        nv_kernels.trellis_kv_prefill_m1_nvidia_kernel,
        nv_kernels.trellis_kv_prefill_m1_ws_nvidia_kernel,
    ),
    enable_i64_spills=True,
)

TAIL_D128, TAIL_D256 = register_tail_wave_stages(
    backends=("cuda",),
    vendor_name="NVIDIA",
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
)

REDUCE = register_reduce_stage(
    backends=("cuda",),
    vendor_name="NVIDIA",
    tuning=nv_tuning,
    split_ks=(16, 32),
    workloads_for_split_k=lambda _sk: ((KV_HEADS, 8, 1), (KV_HEADS, 8, 16)),
)

SPARSE_UNION = register_sparse_union_stage(
    backends=("cuda",),
    vendor_name="NVIDIA",
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
)

FUSED_TAIL_MAX_CAP = register_fused_tail_threshold_stage(
    backends=("cuda",),
    vendor_name="NVIDIA",
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
)

_ENCODER_I64_EXTRA = frozenset({"num_grps_per_side", "total_tokens", "grid_slots"})


def _build_encoder_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[tuple[TraitValue, ...], BlockConfig], TrellisKVBackend],
) -> StageHarness[tuple[TraitValue, ...], BlockConfig]:
    def _runner(
        num_pages: int, d: int, key: tuple[TraitValue, ...]
    ) -> Callable[[BlockConfig], torch.Tensor]:
        bpw = int(key[0])
        return make_encoder_runner(
            dev,
            num_pages=num_pages,
            d=d,
            bpw=bpw,
            seed_base=500,
            make_be=lambda cfg, k=key: make_be(k, cfg),
        )

    @cache
    def _spill_runner(
        num_pages: int, d: int, key: tuple[TraitValue, ...]
    ) -> Callable[[BlockConfig], torch.Tensor]:
        return _runner(num_pages, d, key)

    def runners(key: tuple[TraitValue, ...]) -> list[Callable[[BlockConfig], torch.Tensor]]:
        # Sweep medium-to-large page counts so 4-pair persistent throughput generalizes without
        # overfitting a single grid wave-quantization point.
        return [_runner(npg, d, key) for npg in (8, 32, 128) for d in (128, 256)]

    def spills(key: tuple[TraitValue, ...], cfg: BlockConfig) -> int:
        # Probe Tier 3 (64 pages persistent 4-pair) and Tier 2 (1-pair L2 BP when window exists)
        # across D=128/256 with runtime and full i64-stride offline signatures.
        bpw = int(key[0])
        sms = resolve_multiprocessor_count(
            target, device_multiprocessor_count(dev) if dev.type == "cuda" else 0
        )
        smem_cap = resolve_max_shared_mem_bytes(target)
        grps = (cfg.num_warps * resolve_warp_size(target)) // cfg.block_size
        probe_specs: list[tuple[int, int]] = [(64, 128), (64, 256)]
        for d in (128, 256):
            _, _, _, ctas_smem = nv_tuning.smem_tier_encoder_geometry(bpw, d, smem_cap=smem_cap)
            min_t2_pages = (ctas_smem * sms) // 128 + 1
            max_t2_pages = (sms * grps - 1) // 32
            if min_t2_pages <= max_t2_pages:
                probe_specs.append((min_t2_pages, d))
        rt = all_launched_spills(
            target,
            [lambda npg=npg, d=d: _spill_runner(npg, d, key)(cfg) for npg, d in probe_specs],
            kernels=(nv_kernels.trellis_kv_viterbi_encode_paged_nvidia_kernel,),
        )
        i64 = max(
            unaligned_spills(
                target,
                lambda npg=npg, d=d: _spill_runner(npg, d, key)(cfg),
                kernels=(nv_kernels.trellis_kv_viterbi_encode_paged_nvidia_kernel,),
                keep_ptr_div16=True,
                widen_i64=lambda n: n in _ENCODER_I64_EXTRA or n.endswith(("_stride", "_s0")),
                variants=(({}, {"is_value": True}),),
            )
            for npg, d in probe_specs
        )
        return max(rt, i64)

    return StageHarness(
        runners=runners,
        spills=spills,
        check=lambda ref, out: bool(torch.equal(ref, out)),
    )


ENCODER = register_trait_stage(
    stage_id="trellis_kv.encoder",
    backends=("cuda",),
    description="Tune NVIDIA Viterbi encoder TraitTable[BlockConfig] across bits_per_weight=2..6.",
    tuning=nv_tuning,
    stage_field="encoder",
    prepare=prepare_trait_field(
        tuning=nv_tuning,
        make_backend=nv_backend.make_backend,
        stage_field="encoder",
        build_harness=_build_encoder_harness,
    ),
    use_cuda_graph=True,
    cold_l2=True,
)

__all__ = [
    "ENCODER",
    "FROZEN_D128",
    "FROZEN_D256",
    "FUSED_TAIL_MAX_CAP",
    "REDUCE",
    "SPARSE_UNION",
    "TAIL_D128",
    "TAIL_D256",
]
