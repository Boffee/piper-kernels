"""Shared V2 GPU workload harnesses, calibration, and spill probes for ``ring_kv_attention``."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache, partial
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

# 6144 = 96*64 = 192*32 = 384*16 keeps ref_k_tiles divisible by {1,2,3,4,6,8,12,16,24,32} across
# block_n in {16,32,64} (4-point Split-K NNLS over {2,4,8,16}); batch=1 keeps K/V identically
# L2-resident across every wave and Split-K probe so T(2w)=2*T(w).
ATTN_CALIB_K = 6144
_ATTN_KERNEL = ring_kv_kernels.ring_kv_attention_kernel
_REDUCE_KERNEL = ring_kv_kernels.ring_kv_split_reduce_kernel


@dataclass(frozen=True, slots=True)
class _RingFixture:
    q: torch.Tensor
    kc: torch.Tensor
    vc: torch.Tensor
    cl: torch.Tensor
    ke: torch.Tensor | None = None
    ve: torch.Tensor | None = None


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _pin_plan(
    target: AcceleratorTarget,
    cfg: TileConfig,
    reduce_cfg: BlockConfig,
    *,
    seq_q: int,
    q_heads: int,
    kv_heads: int,
    split_k: int,
    pack_gqa: bool,
    min_warps: int = 1,
) -> RingKVPlan:
    h_eff = kv_heads if pack_gqa else q_heads
    m_real = (seq_q * (q_heads // kv_heads)) if pack_gqa else seq_q
    m_blocks = _cdiv(m_real, cfg.block_m)
    rbs, rnw = resolve_reduce_config(reduce_cfg, split_k=split_k, min_warps=min_warps)
    return RingKVPlan(
        pack_gqa=pack_gqa,
        block_m=cfg.block_m,
        block_n=cfg.block_k,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
        m_blocks=m_blocks,
        m_pad=m_blocks * cfg.block_m,
        h_eff=h_eff,
        split_k=split_k,
        reduce_block_s=rbs,
        reduce_num_warps=rnw,
        lds_only_fences=target.is_amd_hip,
    )


def _make_fixture(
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
    seed: int = 100,
) -> _RingFixture:
    gen = torch.Generator(device=dev).manual_seed(seed)
    q = torch.randn((batch, seq_q, q_heads, head_dim), generator=gen, device=dev, dtype=dtype)
    kc = torch.randn((batch, cache_cap, kv_heads, head_dim), generator=gen, device=dev, dtype=dtype)
    vc = torch.randn((batch, cache_cap, kv_heads, head_dim), generator=gen, device=dev, dtype=dtype)
    cl = torch.full((batch,), cache_cap + 17, dtype=torch.int32, device=dev)
    ke = (
        torch.randn((batch, seq_extra, kv_heads, head_dim), generator=gen, device=dev, dtype=dtype)
        if seq_extra > 0
        else None
    )
    ve = (
        torch.randn((batch, seq_extra, kv_heads, head_dim), generator=gen, device=dev, dtype=dtype)
        if seq_extra > 0
        else None
    )
    return _RingFixture(q, kc, vc, cl, ke, ve)


def _run_fixture(
    fix: _RingFixture,
    plan: RingKVPlan,
    *,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    eff_left: int | None = None,
    eff_right: int | None = 0,
    return_lse: bool = False,
    convrot_group_size: int = 0,
) -> torch.Tensor:
    out, _, _ = launch_ring_kv_attention(
        fix.q,
        fix.kc,
        fix.vc,
        fix.cl,
        k_extra=fix.ke,
        v_extra=fix.ve,
        sinks=sinks,
        attn_gate=attn_gate,
        scale=1.0 / math.sqrt(fix.q.shape[-1]),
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

    # Non-1, non-div16 dims prevent Triton constant-folding of m_block/split_k/stride live ranges.
    _spill_specs = (
        (17, 32, 4, 13, torch.bfloat16, 5, True, False),
        (17, 16, 4, 13, torch.float16, 1, True, True),
        (131, 12, 4, 0, torch.bfloat16, 5, False, False),
    )

    @cache
    def _spill_fix(
        seq_q: int, q_heads: int, kv_heads: int, seq_extra: int, dtype: torch.dtype
    ) -> _RingFixture:
        return _make_fixture(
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
        probes: list[Callable[[], object]] = [
            partial(
                _run_fixture,
                _spill_fix(sq, qh, kvh, ex, dt),
                _pin_plan(
                    target,
                    cfg,
                    reduce_cfg,
                    seq_q=sq,
                    q_heads=qh,
                    kv_heads=kvh,
                    split_k=sk,
                    pack_gqa=pk,
                ),
                eff_left=127,
                eff_right=0,
                return_lse=lse,
            )
            for sq, qh, kvh, ex, dt, sk, pk, lse in _spill_specs
        ]
        rt = all_launched_spills(target, probes, kernels=(_ATTN_KERNEL,))
        unaligned = [
            unaligned_spills(
                target, p, kernels=(_ATTN_KERNEL,), keep_ptr_div16=False, widen_i64=None
            )
            for p in probes
        ]
        i64 = unaligned_spills(
            target,
            probes[0],
            kernels=(_ATTN_KERNEL,),
            keep_ptr_div16=False,
            widen_i64=lambda n: (
                n in ("win_left", "win_right") or n.endswith(("_sb", "_sq", "_sh", "_st"))
            ),
            variants=(({"cache_len_ptr": "*i64"}, {}),),
        )
        return max(rt, *unaligned, i64)

    def runners(shape: WaveTileShape) -> list[Callable[[TileConfig], torch.Tensor]]:
        bm = shape[1] if len(shape) == 3 else shape[0]
        sq_b = max(1, bm // 8)
        # Each row: batch, seq_q, cap, extra, eff_left, pack_gqa, split_k_for_bk.
        workloads: tuple[tuple[int, int, int, int, int | None, bool, Callable[[int], int]], ...] = (
            (64, sq_b, 512, 0, None, True, lambda _bk: 1),
            (64, sq_b, 1024, 8, 1023, True, lambda _bk: 1),
            (1, sq_b, 2048, 0, None, True, lambda bk: min(MAX_SPLITS, max(1, 2048 // bk))),
            (1, 512, 2048, 0, None, False, lambda _bk: 1),
        )
        out: list[Callable[[TileConfig], torch.Tensor]] = []
        for idx, (b, sq, cap, extra, wl, pack, sk_fn) in enumerate(workloads):
            fix = _make_fixture(
                dev,
                batch=b,
                seq_q=sq,
                q_heads=32,
                kv_heads=4,
                head_dim=head_dim,
                cache_cap=cap,
                seq_extra=extra,
                seed=201 + idx + head_dim + bm,
            )

            def _run(
                cfg: TileConfig,
                _fix: _RingFixture = fix,
                _sq: int = sq,
                _wl: int | None = wl,
                _pk: bool = pack,
                _sk: Callable[[int], int] = sk_fn,
            ) -> torch.Tensor:
                plan = _pin_plan(
                    target,
                    cfg,
                    reduce_cfg,
                    seq_q=_sq,
                    q_heads=32,
                    kv_heads=4,
                    split_k=_sk(cfg.block_k),
                    pack_gqa=_pk,
                )
                return _run_fixture(_fix, plan, eff_left=_wl, eff_right=0)

            out.append(_run)
        return out

    @cache
    def _calib_kv(eff_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device=dev).manual_seed(600 + head_dim + eff_k)
        return (
            torch.randn((1, eff_k, 1, head_dim), generator=gen, device=dev, dtype=torch.bfloat16),
            torch.randn((1, eff_k, 1, head_dim), generator=gen, device=dev, dtype=torch.bfloat16),
            torch.full((1,), eff_k, dtype=torch.int32, device=dev),
        )

    def _cal_probe(
        cfg: TileConfig, base_ctas: int, split_k: int, k: int | None
    ) -> tuple[Callable[[], object], int]:
        eff_k = ATTN_CALIB_K if k is None else k
        seq_q = base_ctas * cfg.block_m
        kc, vc, cl = _calib_kv(eff_k)
        gen = torch.Generator(device=dev).manual_seed(700 + head_dim + cfg.block_m + base_ctas)
        q = torch.randn((1, seq_q, 1, head_dim), generator=gen, device=dev, dtype=torch.bfloat16)
        fix = _RingFixture(q, kc, vc, cl)
        if k is None:
            inp = RingKVInputs(1, seq_q, 1, 1, head_dim, eff_k)
            plan = replace(
                select_plan(target, inp, num_multiprocessors=num_mps, backend=_make_be(cfg)),
                split_k=1,
                reduce_block_s=1,
            )
        else:
            plan = _pin_plan(
                target,
                cfg,
                reduce_cfg,
                seq_q=seq_q,
                q_heads=1,
                kv_heads=1,
                split_k=split_k,
                pack_gqa=False,
            )
        return (lambda _f=fix, _p=plan: _run_fixture(_f, _p, eff_left=None, eff_right=None)), 1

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
    fence_kw = lds_only_fence_options(target.is_amd_hip)

    @cache
    def _spill_bundle(head_dim: int) -> tuple[_RingFixture, torch.Tensor, torch.Tensor]:
        q_heads = 32 if head_dim == 128 else 16
        fix = _make_fixture(
            dev,
            batch=2,
            seq_q=4,
            q_heads=q_heads,
            kv_heads=4,
            head_dim=head_dim,
            cache_cap=256,
            seed=950 + head_dim,
        )
        gen = torch.Generator(device=dev).manual_seed(960 + head_dim)
        sinks = torch.randn((q_heads,), generator=gen, device=dev, dtype=torch.float32)
        gate = torch.randn(
            (2, 4, q_heads, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
        )
        return fix, sinks, gate

    def spills(trait_key: tuple[TraitValue, ...], cfg: BlockConfig) -> int:
        head_dim = int(trait_key[0])
        fix, sinks, gate = _spill_bundle(head_dim)
        attn_tile: TileConfig = getattr(prod, f"attn_d{head_dim}").tiles[0].config
        q_heads, kv_heads = int(fix.q.shape[2]), int(fix.kc.shape[2])
        group_sizes = (0, 64, 256) if head_dim == 128 else (0, 64 if head_dim < 128 else 256)
        probes: list[Callable[[], object]] = [
            partial(
                _run_fixture,
                fix,
                _pin_plan(
                    target,
                    attn_tile,
                    cfg,
                    seq_q=4,
                    q_heads=q_heads,
                    kv_heads=kv_heads,
                    split_k=sk,
                    pack_gqa=True,
                    min_warps=(CONVROT_LAST_CTA_MIN_WARPS if (gs > 0 and target.is_amd_hip) else 1),
                ),
                sinks=sinks,
                attn_gate=gate,
                return_lse=True,
                convrot_group_size=gs,
            )
            for gs in group_sizes
            for sk in (16, 1)
        ]
        return all_launched_spills(target, probes, kernels=(_REDUCE_KERNEL,))

    def runners(trait_key: tuple[TraitValue, ...]) -> list[Callable[[BlockConfig], torch.Tensor]]:
        head_dim = int(trait_key[0])
        q_heads, kv_heads, gqa = 32, 4, 8
        out_runners: list[Callable[[BlockConfig], torch.Tensor]] = []
        for idx, (batch, seq_q, split_k) in enumerate(((1, 1, 32), (1, 4, 16), (64, 4, 8))):
            m_pad = max(16, _cdiv(seq_q * gqa, 16) * 16)
            gen = torch.Generator(device=dev).manual_seed(401 + idx + head_dim)
            sout = torch.randn(
                (batch, kv_heads, split_k, m_pad, head_dim),
                generator=gen,
                device=dev,
                dtype=torch.float32,
            )
            slse = torch.randn(
                (batch, kv_heads, split_k, m_pad), generator=gen, device=dev, dtype=torch.float32
            )
            sinks = torch.randn((q_heads,), generator=gen, device=dev, dtype=torch.float32)
            gate = torch.randn(
                (batch, seq_q, q_heads, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
            )
            out = torch.empty((batch, seq_q, q_heads, head_dim), device=dev, dtype=torch.bfloat16)
            lse = torch.empty((batch, seq_q, q_heads), device=dev, dtype=torch.float32)
            g_s = (
                int(gate.stride(0)) if batch > 1 else 0,
                int(gate.stride(1)) if seq_q > 1 else 0,
                int(gate.stride(2)),
                int(gate.stride(3)),
            )

            def _run(
                cfg: BlockConfig,
                _b: int = batch,
                _sq: int = seq_q,
                _sk: int = split_k,
                _mp: int = m_pad,
                _so: torch.Tensor = sout,
                _sl: torch.Tensor = slse,
                _sn: torch.Tensor = sinks,
                _gt: torch.Tensor = gate,
                _gs: tuple[int, int, int, int] = g_s,
                _out: torch.Tensor = out,
                _lse: torch.Tensor = lse,
            ) -> torch.Tensor:
                bs, nw = resolve_reduce_config(cfg, split_k=_sk)
                with device_context(dev):
                    _REDUCE_KERNEL[(_b * _sq * q_heads,)](
                        _so,
                        _sl,
                        _sn,
                        _gt,
                        _out,
                        _lse,
                        1,
                        *_gs,
                        _sq,
                        q_heads,
                        kv_heads,
                        _mp,
                        _sk,
                        gqa=gqa,
                        pack_gqa=True,
                        store_lse=True,
                        has_sinks=True,
                        has_gate=True,
                        gate_is_scalar=False,
                        block_s=bs,
                        head_dim=head_dim,
                        num_warps=nw,
                        accelerator_backend=target.backend,
                        **fence_kw,
                    )
                return _out

            out_runners.append(_run)
        return out_runners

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
    attn_stages = [
        register_wave_schedule_stage(
            stage_id=f"ring_kv.attn_d{hd}",
            backends=backends,
            description=(
                f"Tune {vendor_label} ring_kv attn_d{hd} WaveSchedule across batched decode, "
                "DFlash2 extra, B=1 Split-KV, and prefill with 2-term calibration."
            ),
            tuning=tuning,
            stage_field=f"attn_d{hd}",
            prepare=lambda dev, tgt, _hd=hd: prepare_attn_wave_stage(
                dev,
                tgt,
                head_dim=_hd,
                tuning=tuning,
                make_backend=make_backend,
                stage_field=f"attn_d{_hd}",
            ),
            use_cuda_graph=True,
            cold_l2=False,
        )
        for hd in HEAD_DIMS
    ]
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
