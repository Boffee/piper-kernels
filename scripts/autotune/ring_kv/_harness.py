"""Shared V2 GPU workload harnesses, calibration, and spill probes for ``ring_kv_attention``."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from types import ModuleType
from typing import Any

import torch

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import BlockConfig, TileConfig, TraitValue, WaveSchedule, WaveTile
from piper_kernels.attention._ring_kv import kernels as ring_kv_kernels
from piper_kernels.attention._ring_kv._planning import resolve_reduce_config
from piper_kernels.attention._ring_kv.contracts import (
    CONVROT_LAST_CTA_MIN_WARPS,
    HEAD_DIMS,
    MAX_SPLITS,
    RingKVBackend,
    RingKVInputs,
    RingKVPlan,
)
from piper_kernels.attention._ring_kv.dispatch import launch_ring_kv_attention, select_plan

from .._v2 import (
    WaveTileShape,
    make_wave_calibrator,
    register_trait_stage,
    register_wave_schedule_stage,
)
from ..engine import (
    StageDefinition,
    StageHarness,
    all_launched_spills,
    resolve_prod_tuning,
    unaligned_spills,
)

# 6144 = 96*64 = 192*32 = 384*16 tokens keeps ref_k_tiles divisible by {1,2,3,4,6,8,12,16,24,32}
# across all block_n in {16,32,64} (giving 4-point Split-K NNLS over {2,4,8,16}); batch=1 keeps
# K/V identically L2-resident across every wave and Split-K probe so T(2w)=2*T(w).
ATTN_CALIB_K = 6144
_ATTN_KERNEL = ring_kv_kernels.ring_kv_attention_kernel
_REDUCE_KERNEL = ring_kv_kernels.ring_kv_split_reduce_kernel


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _make_pinned_plan(
    *,
    target: AcceleratorTarget,
    cfg: TileConfig,
    reduce_cfg: BlockConfig,
    seq_q: int,
    q_heads: int,
    kv_heads: int,
    split_k: int,
    pack_gqa: bool,
    reduce_min_warps: int = 1,
) -> RingKVPlan:
    gqa = q_heads // kv_heads
    h_eff = kv_heads if pack_gqa else q_heads
    m_real = (seq_q * gqa) if pack_gqa else seq_q
    m_blocks = _cdiv(m_real, cfg.block_m)
    m_pad = m_blocks * cfg.block_m
    reduce_block_s, reduce_num_warps = resolve_reduce_config(
        reduce_cfg,
        split_k=split_k,
        min_warps=reduce_min_warps,
    )
    return RingKVPlan(
        pack_gqa=pack_gqa,
        block_m=cfg.block_m,
        block_n=cfg.block_k,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
        m_blocks=m_blocks,
        m_pad=m_pad,
        h_eff=h_eff,
        split_k=split_k,
        reduce_block_s=reduce_block_s,
        reduce_num_warps=reduce_num_warps,
        lds_only_fences=target.is_amd_hip,
    )


def _make_ring_tensors(  # noqa: PLR0913 - benchmark tensor fixture builder
    dev: torch.device,
    *,
    batch: int,
    seq_q: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    cache_cap: int,
    seq_extra: int = 0,
    dtype: torch.dtype = torch.bfloat16,
    cache_len_dtype: torch.dtype = torch.int32,
    seed: int = 100,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    gen = torch.Generator(device=dev).manual_seed(seed)
    q = torch.randn((batch, seq_q, q_heads, head_dim), generator=gen, device=dev, dtype=dtype)
    kc = torch.randn((batch, cache_cap, kv_heads, head_dim), generator=gen, device=dev, dtype=dtype)
    vc = torch.randn((batch, cache_cap, kv_heads, head_dim), generator=gen, device=dev, dtype=dtype)
    cl = torch.full((batch,), cache_cap + 17, dtype=cache_len_dtype, device=dev)
    if seq_extra > 0:
        ke: torch.Tensor | None = torch.randn(
            (batch, seq_extra, kv_heads, head_dim), generator=gen, device=dev, dtype=dtype
        )
        ve: torch.Tensor | None = torch.randn(
            (batch, seq_extra, kv_heads, head_dim), generator=gen, device=dev, dtype=dtype
        )
    else:
        ke = None
        ve = None
    return q, kc, vc, cl, ke, ve


def _launch_with_plan(  # noqa: PLR0913 - mirrors launch_ring_kv_attention operands
    q: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    cl: torch.Tensor,
    *,
    plan: RingKVPlan,
    ke: torch.Tensor | None = None,
    ve: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    eff_left: int | None = None,
    eff_right: int | None = 0,
    return_lse: bool = False,
    convrot_group_size: int = 0,
) -> torch.Tensor:
    out, _, _ = launch_ring_kv_attention(
        q,
        kc,
        vc,
        cl,
        k_extra=ke,
        v_extra=ve,
        sinks=sinks,
        attn_gate=attn_gate,
        scale=1.0 / math.sqrt(q.shape[-1]),
        eff_left=eff_left,
        eff_right=eff_right,
        return_lse=return_lse,
        convrot_group_size=convrot_group_size,
        plan_override=plan,
    )
    return out


def prepare_attn_wave_stage(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    head_dim: int,
    tuning: ModuleType,
    make_backend: Callable[[Any], RingKVBackend],
    stage_field: str,
) -> StageHarness[WaveTileShape, TileConfig]:
    """Build a V2 WaveSchedule harness for ``ring_kv.attn_d{64,128,256}``."""
    num_mps = max(1, device_multiprocessor_count(dev))
    prod = resolve_prod_tuning(tuning.resolve_arch_tuning, target)
    reduce_cfg: BlockConfig = prod.reduce.select(head_dim=head_dim)

    def _make_be(cfg: TileConfig) -> RingKVBackend:
        return make_backend(replace(prod, **{stage_field: WaveSchedule(tiles=(WaveTile(cfg),))}))

    @cache
    def _spill_fixture(
        seq_q: int,
        q_heads: int,
        kv_heads: int,
        seq_extra: int,
        dtype: torch.dtype,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        # Use non-1, non-div16 batch/seq_q/cache_cap/seq_extra so m_blocks > 1 and Triton never
        # constant-folds away m_block/split_k/stride live ranges during spill auditing.
        return _make_ring_tensors(
            dev,
            batch=3,
            seq_q=seq_q,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            cache_cap=259,
            seq_extra=seq_extra,
            dtype=dtype,
            seed=900 + head_dim + seq_q + q_heads + seq_extra,
        )

    def spills(_shape: WaveTileShape, cfg: TileConfig) -> int:
        f_pack_bf16 = _spill_fixture(17, 32, 4, 13, torch.bfloat16)
        f_pack_fp16 = _spill_fixture(17, 16, 4, 13, torch.float16)
        f_unpack = _spill_fixture(131, 12, 4, 0, torch.bfloat16)
        p_partials = _make_pinned_plan(
            target=target,
            cfg=cfg,
            reduce_cfg=reduce_cfg,
            seq_q=17,
            q_heads=32,
            kv_heads=4,
            split_k=5,
            pack_gqa=True,
        )
        p_direct = _make_pinned_plan(
            target=target,
            cfg=cfg,
            reduce_cfg=reduce_cfg,
            seq_q=17,
            q_heads=16,
            kv_heads=4,
            split_k=1,
            pack_gqa=True,
        )
        p_unpack = _make_pinned_plan(
            target=target,
            cfg=cfg,
            reduce_cfg=reduce_cfg,
            seq_q=131,
            q_heads=12,
            kv_heads=4,
            split_k=5,
            pack_gqa=False,
        )
        probes: list[Callable[[], object]] = [
            lambda: _launch_with_plan(
                *f_pack_bf16[:4],
                plan=p_partials,
                ke=f_pack_bf16[4],
                ve=f_pack_bf16[5],
                eff_left=127,
                eff_right=0,
            ),
            lambda: _launch_with_plan(
                *f_pack_fp16[:4],
                plan=p_direct,
                ke=f_pack_fp16[4],
                ve=f_pack_fp16[5],
                eff_left=127,
                eff_right=0,
                return_lse=True,
            ),
            lambda: _launch_with_plan(
                *f_unpack[:4],
                plan=p_unpack,
                eff_left=127,
                eff_right=0,
            ),
        ]
        rt_spills = all_launched_spills(target, probes, kernels=(_ATTN_KERNEL,))
        unaligned_checks = [
            unaligned_spills(
                target,
                probe,
                kernels=(_ATTN_KERNEL,),
                keep_ptr_div16=False,
                widen_i64=None,
            )
            for probe in probes
        ]
        i64_spills = unaligned_spills(
            target,
            probes[0],
            kernels=(_ATTN_KERNEL,),
            keep_ptr_div16=False,
            widen_i64=lambda n: (
                n in ("win_left", "win_right") or n.endswith(("_sb", "_sq", "_sh", "_st"))
            ),
            variants=(({"cache_len_ptr": "*i64"}, {}),),
        )
        return max(rt_spills, *unaligned_checks, i64_spills)

    def runners(shape: WaveTileShape) -> list[Callable[[TileConfig], torch.Tensor]]:
        bm = shape[1] if len(shape) == 3 else shape[0]
        seq_q_batched = max(1, bm // 8)
        f_b64 = _make_ring_tensors(
            dev,
            batch=64,
            seq_q=seq_q_batched,
            q_heads=32,
            kv_heads=4,
            head_dim=head_dim,
            cache_cap=512,
            seed=201 + head_dim + bm,
        )
        f_b64_extra = _make_ring_tensors(
            dev,
            batch=64,
            seq_q=seq_q_batched,
            q_heads=32,
            kv_heads=4,
            head_dim=head_dim,
            cache_cap=1024,
            seq_extra=8,
            seed=202 + head_dim + bm,
        )
        f_b1_decode = _make_ring_tensors(
            dev,
            batch=1,
            seq_q=seq_q_batched,
            q_heads=32,
            kv_heads=4,
            head_dim=head_dim,
            cache_cap=2048,
            seed=203 + head_dim + bm,
        )
        f_prefill = _make_ring_tensors(
            dev,
            batch=1,
            seq_q=512,
            q_heads=32,
            kv_heads=4,
            head_dim=head_dim,
            cache_cap=2048,
            seed=204 + head_dim + bm,
        )

        def _run_batched(cfg: TileConfig) -> torch.Tensor:
            plan = _make_pinned_plan(
                target=target,
                cfg=cfg,
                reduce_cfg=reduce_cfg,
                seq_q=seq_q_batched,
                q_heads=32,
                kv_heads=4,
                split_k=1,
                pack_gqa=True,
            )
            return _launch_with_plan(*f_b64[:4], plan=plan, eff_right=0)

        def _run_batched_extra(cfg: TileConfig) -> torch.Tensor:
            plan = _make_pinned_plan(
                target=target,
                cfg=cfg,
                reduce_cfg=reduce_cfg,
                seq_q=seq_q_batched,
                q_heads=32,
                kv_heads=4,
                split_k=1,
                pack_gqa=True,
            )
            return _launch_with_plan(
                *f_b64_extra[:4],
                plan=plan,
                ke=f_b64_extra[4],
                ve=f_b64_extra[5],
                eff_left=1023,
                eff_right=0,
            )

        def _run_b1_decode(cfg: TileConfig) -> torch.Tensor:
            sk = min(MAX_SPLITS, max(1, 2048 // cfg.block_k))
            plan = _make_pinned_plan(
                target=target,
                cfg=cfg,
                reduce_cfg=reduce_cfg,
                seq_q=seq_q_batched,
                q_heads=32,
                kv_heads=4,
                split_k=sk,
                pack_gqa=True,
            )
            return _launch_with_plan(*f_b1_decode[:4], plan=plan, eff_right=0)

        def _run_prefill(cfg: TileConfig) -> torch.Tensor:
            plan = _make_pinned_plan(
                target=target,
                cfg=cfg,
                reduce_cfg=reduce_cfg,
                seq_q=512,
                q_heads=32,
                kv_heads=4,
                split_k=1,
                pack_gqa=False,
            )
            return _launch_with_plan(*f_prefill[:4], plan=plan, eff_right=0)

        return [_run_batched, _run_batched_extra, _run_b1_decode, _run_prefill]

    @cache
    def _calib_kv(eff_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device=dev).manual_seed(600 + head_dim + eff_k)
        kc = torch.randn((1, eff_k, 1, head_dim), generator=gen, device=dev, dtype=torch.bfloat16)
        vc = torch.randn((1, eff_k, 1, head_dim), generator=gen, device=dev, dtype=torch.bfloat16)
        cl = torch.full((1,), eff_k, dtype=torch.int32, device=dev)
        return kc, vc, cl

    def _cal_probe(
        cfg: TileConfig, base_ctas: int, split_k: int, k: int | None
    ) -> tuple[Callable[[], object], int]:
        eff_k = ATTN_CALIB_K if k is None else k
        seq_q = base_ctas * cfg.block_m
        kc, vc, cl = _calib_kv(eff_k)
        gen = torch.Generator(device=dev).manual_seed(700 + head_dim + cfg.block_m + base_ctas)
        q = torch.randn((1, seq_q, 1, head_dim), generator=gen, device=dev, dtype=torch.bfloat16)
        if k is None:
            # Verify production planner round-trip at split_k=1 on the candidate WaveSchedule.
            inp = RingKVInputs(
                batch=1,
                seq_q=seq_q,
                q_heads=1,
                kv_heads=1,
                head_dim=head_dim,
                cache_cap=eff_k,
            )
            plan = replace(
                select_plan(target, inp, num_multiprocessors=num_mps, backend=_make_be(cfg)),
                split_k=1,
                reduce_block_s=1,
            )
        else:
            plan = _make_pinned_plan(
                target=target,
                cfg=cfg,
                reduce_cfg=reduce_cfg,
                seq_q=seq_q,
                q_heads=1,
                kv_heads=1,
                split_k=split_k,
                pack_gqa=False,
            )
        return (
            lambda _q=q, _kc=kc, _vc=vc, _cl=cl, _p=plan: _launch_with_plan(
                _q, _kc, _vc, _cl, plan=_p, eff_left=None, eff_right=None
            )
        ), 1

    return StageHarness(
        runners=runners,
        spills=spills,
        calibrate=make_wave_calibrator(
            num_mps=num_mps,
            make_probe=_cal_probe,
            k_ref=ATTN_CALIB_K,
            split_fixed_base_ctas=1,
        ),
    )


def prepare_reduce_trait_stage(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    tuning: ModuleType,
) -> StageHarness[tuple[TraitValue, ...], BlockConfig]:
    """Build a V2 TraitTable harness tuning ``ring_kv.reduce`` per ``head_dim``."""
    prod = resolve_prod_tuning(tuning.resolve_arch_tuning, target)

    def _default_attn_tile(head_dim: int) -> TileConfig:
        sched: WaveSchedule[TileConfig] = getattr(prod, f"attn_d{head_dim}")
        return sched.tiles[0].config

    def _make_reduce_workload(
        head_dim: int,
        *,
        batch: int,
        seq_q: int,
        q_heads: int,
        kv_heads: int,
        split_k: int,
        seed: int,
    ) -> Callable[[BlockConfig], torch.Tensor]:
        gqa = q_heads // kv_heads
        m_pad = max(16, _cdiv(seq_q * gqa, 16) * 16)
        gen = torch.Generator(device=dev).manual_seed(seed)
        sout = torch.randn(
            (batch, kv_heads, split_k, m_pad, head_dim),
            generator=gen,
            device=dev,
            dtype=torch.float32,
        )
        slse = torch.randn(
            (batch, kv_heads, split_k, m_pad),
            generator=gen,
            device=dev,
            dtype=torch.float32,
        )
        sinks = torch.randn((q_heads,), generator=gen, device=dev, dtype=torch.float32)
        gate = torch.randn(
            (batch, seq_q, q_heads, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
        )
        out = torch.empty((batch, seq_q, q_heads, head_dim), device=dev, dtype=torch.bfloat16)
        lse = torch.empty((batch, seq_q, q_heads), device=dev, dtype=torch.float32)
        fence_kw = lds_only_fence_options(target.is_amd_hip)
        g_sb = int(gate.stride(0)) if batch > 1 else 0
        g_sq = int(gate.stride(1)) if seq_q > 1 else 0
        g_sh = int(gate.stride(2)) if q_heads > 1 else 0
        g_sd = int(gate.stride(3))

        def _run(cfg: BlockConfig) -> torch.Tensor:
            block_s, num_warps = resolve_reduce_config(cfg, split_k=split_k)
            with device_context(dev):
                _REDUCE_KERNEL[(batch * seq_q * q_heads,)](
                    sout,
                    slse,
                    sinks,
                    gate,
                    out,
                    lse,
                    1,
                    g_sb,
                    g_sq,
                    g_sh,
                    g_sd,
                    seq_q,
                    q_heads,
                    kv_heads,
                    m_pad,
                    split_k,
                    gqa=gqa,
                    pack_gqa=True,
                    store_lse=True,
                    has_sinks=True,
                    has_gate=True,
                    gate_is_scalar=False,
                    block_s=block_s,
                    head_dim=head_dim,
                    num_warps=num_warps,
                    accelerator_backend=target.backend,
                    **fence_kw,
                )
            return out

        return _run

    @cache
    def _spill_convrot_fixture(
        head_dim: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        q_heads = 32 if head_dim == 128 else 16
        kv_heads = 4
        q, kc, vc, cl, _, _ = _make_ring_tensors(
            dev,
            batch=2,
            seq_q=4,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            cache_cap=256,
            seed=950 + head_dim,
        )
        gen = torch.Generator(device=dev).manual_seed(960 + head_dim)
        sinks = torch.randn((q_heads,), generator=gen, device=dev, dtype=torch.float32)
        gate = torch.randn(
            (2, 4, q_heads, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
        )
        return q, kc, vc, cl, sinks, gate

    def spills(trait_key: tuple[TraitValue, ...], cfg: BlockConfig) -> int:
        head_dim = int(trait_key[0])
        q, kc, vc, cl, sinks, gate = _spill_convrot_fixture(head_dim)
        q_heads = int(q.shape[2])
        kv_heads = int(kc.shape[2])
        attn_tile = _default_attn_tile(head_dim)
        min_w = CONVROT_LAST_CTA_MIN_WARPS if target.is_amd_hip else 1
        p_split = _make_pinned_plan(
            target=target,
            cfg=attn_tile,
            reduce_cfg=cfg,
            seq_q=4,
            q_heads=q_heads,
            kv_heads=kv_heads,
            split_k=16,
            pack_gqa=True,
            reduce_min_warps=min_w,
        )
        p_s1 = _make_pinned_plan(
            target=target,
            cfg=attn_tile,
            reduce_cfg=cfg,
            seq_q=4,
            q_heads=q_heads,
            kv_heads=kv_heads,
            split_k=1,
            pack_gqa=True,
            reduce_min_warps=min_w,
        )
        group_sizes = (64, 256) if head_dim == 128 else (64 if head_dim < 128 else 256,)
        p_plain_split = _make_pinned_plan(
            target=target,
            cfg=attn_tile,
            reduce_cfg=cfg,
            seq_q=4,
            q_heads=q_heads,
            kv_heads=kv_heads,
            split_k=16,
            pack_gqa=True,
            reduce_min_warps=1,
        )
        p_plain_s1 = _make_pinned_plan(
            target=target,
            cfg=attn_tile,
            reduce_cfg=cfg,
            seq_q=4,
            q_heads=q_heads,
            kv_heads=kv_heads,
            split_k=1,
            pack_gqa=True,
            reduce_min_warps=1,
        )
        probes: list[Callable[[], object]] = [
            lambda: _launch_with_plan(
                q,
                kc,
                vc,
                cl,
                plan=p_plain_split,
                sinks=sinks,
                attn_gate=gate,
                return_lse=True,
            ),
            lambda: _launch_with_plan(
                q,
                kc,
                vc,
                cl,
                plan=p_plain_s1,
                sinks=sinks,
                attn_gate=gate,
                return_lse=True,
            ),
        ]
        for gs in group_sizes:
            probes.extend(
                [
                    lambda _gs=gs: _launch_with_plan(
                        q,
                        kc,
                        vc,
                        cl,
                        plan=p_split,
                        sinks=sinks,
                        attn_gate=gate,
                        return_lse=True,
                        convrot_group_size=_gs,
                    ),
                    lambda _gs=gs: _launch_with_plan(
                        q,
                        kc,
                        vc,
                        cl,
                        plan=p_s1,
                        sinks=sinks,
                        attn_gate=gate,
                        return_lse=True,
                        convrot_group_size=_gs,
                    ),
                ]
            )
        return all_launched_spills(target, probes, kernels=(_REDUCE_KERNEL,))

    def runners(trait_key: tuple[TraitValue, ...]) -> list[Callable[[BlockConfig], torch.Tensor]]:
        head_dim = int(trait_key[0])
        return [
            _make_reduce_workload(
                head_dim, batch=1, seq_q=1, q_heads=32, kv_heads=4, split_k=32, seed=401 + head_dim
            ),
            _make_reduce_workload(
                head_dim, batch=1, seq_q=4, q_heads=32, kv_heads=4, split_k=16, seed=402 + head_dim
            ),
            _make_reduce_workload(
                head_dim, batch=64, seq_q=4, q_heads=32, kv_heads=4, split_k=8, seed=403 + head_dim
            ),
        ]

    return StageHarness(runners=runners, spills=spills)


def register_shared_stages(
    *,
    backends: tuple[str, ...],
    tuning: ModuleType,
    make_backend: Callable[[Any], RingKVBackend],
    vendor_label: str,
) -> tuple[
    StageDefinition[WaveTileShape, TileConfig],
    StageDefinition[WaveTileShape, TileConfig],
    StageDefinition[WaveTileShape, TileConfig],
    StageDefinition[tuple[TraitValue, ...], BlockConfig],
]:
    """Register all 4 shared V2 stages (``attn_d64``, ``attn_d128``, ``attn_d256``, ``reduce``)."""
    attn_stages: list[StageDefinition[WaveTileShape, TileConfig]] = []
    for head_dim in HEAD_DIMS:
        stage_field = f"attn_d{head_dim}"
        attn_stages.append(
            register_wave_schedule_stage(
                stage_id=f"ring_kv.{stage_field}",
                backends=backends,
                description=(
                    f"Tune {vendor_label} ring_kv {stage_field} WaveSchedule across batched "
                    "decode, DFlash2 extra, B=1 Split-KV, and prefill with 2-term calibration."
                ),
                tuning=tuning,
                stage_field=stage_field,
                prepare=lambda dev, tgt, hd=head_dim, sf=stage_field: prepare_attn_wave_stage(
                    dev,
                    tgt,
                    head_dim=hd,
                    tuning=tuning,
                    make_backend=make_backend,
                    stage_field=sf,
                ),
                use_cuda_graph=True,
                cold_l2=False,
            )
        )
    reduce_stage = register_trait_stage(
        stage_id="ring_kv.reduce",
        backends=backends,
        description=(
            f"Tune {vendor_label} ring_kv Split-KV reduce TraitTable per head_dim "
            "with sinks, gate, and ConvRot zero-spill verification."
        ),
        tuning=tuning,
        stage_field="reduce",
        prepare=lambda dev, tgt: prepare_reduce_trait_stage(dev, tgt, tuning=tuning),
        use_cuda_graph=True,
        cold_l2=False,
    )
    return attn_stages[0], attn_stages[1], attn_stages[2], reduce_stage


__all__ = [
    "ATTN_CALIB_K",
    "prepare_attn_wave_stage",
    "prepare_reduce_trait_stage",
    "register_shared_stages",
]
