"""Offline autotuning stages for Trellis KV attention (AMD gfx120x & NVIDIA SM8x/SM12x)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import TrellisKVPagePool
from piper_kernels.attention._trellis_kv import triton as trellis_triton
from piper_kernels.attention._trellis_kv._amd import backend as amd_backend
from piper_kernels.attention._trellis_kv._amd import tuning as amd_tuning
from piper_kernels.attention._trellis_kv._nvidia import backend as nv_backend
from piper_kernels.attention._trellis_kv._nvidia import tuning as nv_tuning
from piper_kernels.attention._trellis_kv._tuning import match_sparse_union_config
from piper_kernels.attention._trellis_kv.contracts import TrellisKVBackend
from piper_kernels.attention._trellis_kv.dispatch import (
    freeze_trellis_kv_pages_dispatch,
    run_trellis_kv_attention_dispatch,
)

from .engine import StageSpec, register_stage, triton_spills

_AMD_MODS = {"gfx1200": amd_tuning.gfx1200, "gfx1201": amd_tuning.gfx1201}
_NV_MODS = {
    "sm80": nv_tuning.sm80,
    "sm86": nv_tuning.sm86,
    "sm89": nv_tuning.sm89,
    "sm120": nv_tuning.sm120,
    "sm121": nv_tuning.sm121,
}


def _amd_file(target: AcceleratorTarget) -> Path:
    mod = _AMD_MODS.get(target.architecture or "", amd_tuning.gfx1201)
    assert mod.__file__ is not None
    return Path(mod.__file__)


def _nv_file(target: AcceleratorTarget) -> Path:
    arch = target.architecture or "sm86"
    mod = _NV_MODS.get(arch, nv_tuning.sm120 if target.is_sm12x else nv_tuning.sm86)
    assert mod.__file__ is not None
    return Path(mod.__file__)


def _make_pool(dev: torch.device, d: int, num_pages: int) -> TrellisKVPagePool:
    gen = torch.Generator(device=dev).manual_seed(42)
    k = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
    v = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
    pool = TrellisKVPagePool.empty(
        num_pages, 2, d, page_tokens=64, key_bpw=4, value_bpw=4, device=dev
    )
    pids = torch.arange(num_pages, dtype=torch.int32, device=dev)
    freeze_trellis_kv_pages_dispatch(
        k,
        v,
        pids,
        pool.key_bitstreams,
        pool.key_scale,
        pool.value_bitstreams,
        pool.value_scale,
        key_bpw=4,
        value_bpw=4,
    )
    return pool


def _run_attn(
    q: torch.Tensor,
    *,
    backend: TrellisKVBackend,
    pool: TrellisKVPagePool | None = None,
    pages: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    sparse: tuple[torch.Tensor, torch.Tensor] | None = None,
    tail: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    window: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    dev = q.device
    if pool is None:
        empty_bs = torch.empty((0, 2, 64, 16), dtype=torch.uint32, device=dev)
        empty_sc = torch.empty((0, 2, 64), dtype=torch.float32, device=dev)
        k_bs, k_sc, v_bs, v_sc = empty_bs, empty_sc, empty_bs, empty_sc
    else:
        k_bs, k_sc, v_bs, v_sc = (
            pool.key_bitstreams,
            pool.key_scale,
            pool.value_bitstreams,
            pool.value_scale,
        )
    pt, np_, hint = pages if pages is not None else (None, None, 0)
    bt, nb = sparse if sparse is not None else (None, None)
    tk, tv, tlen = tail if tail is not None else (None, None, None)
    out, _, _ = run_trellis_kv_attention_dispatch(
        q,
        k_bs,
        k_sc,
        v_bs,
        v_sc,
        pt,
        np_,
        block_indices=bt,
        num_blocks=nb,
        tail_key=tk,
        tail_value=tv,
        tail_len=tlen,
        sinks=None,
        scale=1.0 / math.sqrt(q.shape[-1]),
        is_causal=False,
        active_pages_hint=hint,
        window_left=window[0],
        window_right=window[1],
        key_bpw=4,
        value_bpw=4,
        backend=backend,
    )
    return out


def _make_q(dev: torch.device, d: int, m: int, seed_base: int) -> torch.Tensor:
    seq_q, gqa = ((1, m) if m <= 8 else (m // 8, 8)) if m <= 32 else (m, 4)
    gen = torch.Generator(device=dev).manual_seed(seed_base + d + m)
    return torch.randn((1, seq_q, 2 * gqa, d), generator=gen, device=dev, dtype=torch.bfloat16)


@register_stage("trellis_kv.frozen", backends=("hip",), table="FROZEN_RULES", target_file=_amd_file)
def amd_frozen(
    dev: torch.device, target: AcceleratorTarget
) -> StageSpec[tuple[int, int], amd_tuning.FrozenConfig]:
    """Tune AMD FROZEN_RULES using geometric mean across 2k, 8k, and 32k KV contexts."""
    page_counts = (32, 128, 512)
    pools = {d: _make_pool(dev, d, max(page_counts)) for d in (128, 256)}
    prod = amd_tuning.resolve_arch_tuning(target)

    def bind(shape: tuple[int, int]) -> list[Callable[[amd_tuning.FrozenConfig], torch.Tensor]]:
        d, m = shape
        q = _make_q(dev, d, m, 100)
        workloads = [
            (
                torch.arange(n, dtype=torch.int32, device=dev).unsqueeze(0),
                torch.tensor([n], dtype=torch.int32, device=dev),
                n,
            )
            for n in page_counts
        ]
        return [
            lambda cfg, w=w: _run_attn(
                q,
                pool=pools[d],
                pages=w,
                backend=amd_backend.make_backend(
                    replace(
                        prod, frozen=replace(prod.frozen, rules=(amd_tuning.Rule(d=d, cfg=cfg),))
                    )
                ),
            )
            for w in workloads
        ]

    def candidates(shape: tuple[int, int]) -> list[amd_tuning.FrozenConfig]:
        d, m = shape
        cands: list[amd_tuning.FrozenConfig] = [
            amd_tuning.PrefillM1Config(bm=64, warps=4, tile=64, ctas_per_wgp=4),
            amd_tuning.PrefillM1Config(bm=128, warps=8, tile=64, ctas_per_wgp=2),
            amd_tuning.PrefillM1Config(bm=256, warps=16, tile=64, ctas_per_wgp=1),
        ]
        if m <= 32:
            cands.insert(
                0, amd_tuning.DecodeM0Config(bm=16, warps=d // 128, tile=32, ctas_per_wgp=8)
            )
        return cands

    def refine(
        _shape: tuple[int, int], finalists: Sequence[amd_tuning.FrozenConfig]
    ) -> list[amd_tuning.FrozenConfig]:
        return [
            replace(cfg, ctas_per_wgp=ctas)
            for cfg in finalists
            for ctas in (
                (4, 6, 8, 12) if isinstance(cfg, amd_tuning.DecodeM0Config) else (1, 2, 4, 6)
            )
        ]

    return StageSpec(
        name="trellis_kv.amd.frozen (geomean 2k/8k/32k)",
        shapes=[(d, m) for d in (128, 256) for m in (1, 8, 16, 32, 64, 128, 256)],
        candidates=candidates,
        refine=refine,
        bind=bind,
        production_cfg=lambda s: amd_tuning.match_rule(prod.frozen.rules, head_dim=s[0], m=s[1]),
    )


@register_stage("trellis_kv.tail", backends=("hip",), table="TAIL_RULES", target_file=_amd_file)
def amd_tail(
    dev: torch.device, target: AcceleratorTarget
) -> StageSpec[tuple[int, int], amd_tuning.TailConfig]:
    """Tune AMD TAIL_RULES with automatic worst-case sparse+window spill inspection."""
    prod = amd_tuning.resolve_arch_tuning(target)
    spill_cache: dict[tuple[int, amd_tuning.TailConfig], int] = {}

    # Probe all 3 sparse+window regimes of _live_tail_attn_kernel:
    # - seq_q=1:  PACK_GQA=True,  SPARSE_PER_QUERY=False (shared mask)
    # - seq_q=2:  PACK_GQA=True,  SPARSE_PER_QUERY=True  (per-query mask)
    # - seq_q=64: PACK_GQA=False, SPARSE_PER_QUERY=True  (prefill per-query mask)
    def _make_tail_probe(
        d: int, seq_q: int
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ]:
        return (
            torch.randn((1, seq_q, 16, d), device=dev, dtype=torch.bfloat16),
            (
                torch.randn((1, 256, 2, d), device=dev, dtype=torch.bfloat16),
                torch.randn((1, 256, 2, d), device=dev, dtype=torch.bfloat16),
                torch.tensor([256], dtype=torch.int32, device=dev),
            ),
            (
                torch.arange(16, dtype=torch.int32, device=dev)
                .view(1, 1, 1, 16)
                .expand(1, seq_q, 2, 16)
                .contiguous(),
                torch.full((1, seq_q), 16, dtype=torch.int32, device=dev),
            ),
        )

    probe_inputs = {
        d: tuple(_make_tail_probe(d, seq_q) for seq_q in (1, 2, 64)) for d in (128, 256)
    }

    def _tail_be(d: int, cfg: amd_tuning.TailConfig) -> TrellisKVBackend:
        return amd_backend.make_backend(
            replace(
                prod,
                tail=replace(
                    prod.tail,
                    fused_max_cap=0,
                    fused_max_cap_m1=0,
                    rules=(amd_tuning.Rule(d=d, cfg=cfg),),
                ),
            )
        )

    def spills(shape: tuple[int, int], cfg: amd_tuning.TailConfig) -> int:
        key = (shape[0], cfg)
        if key not in spill_cache:
            be = _tail_be(shape[0], cfg)
            spill_cache[key] = triton_spills(
                trellis_triton._live_tail_attn_kernel,
                [
                    lambda q_p=q_p, tail_p=tail_p, sparse_p=sparse_p: _run_attn(
                        q_p,
                        backend=be,
                        tail=tail_p,
                        sparse=sparse_p,
                        window=(128, 128),
                    )
                    for q_p, tail_p, sparse_p in probe_inputs[shape[0]]
                ],
            )
        return spill_cache[key]

    def bind(shape: tuple[int, int]) -> Callable[[amd_tuning.TailConfig], torch.Tensor]:
        d, m = shape
        q = _make_q(dev, d, m, 200)
        gen = torch.Generator(device=dev).manual_seed(250 + d + m)
        tail = (
            torch.randn((1, 256, 2, d), generator=gen, device=dev, dtype=torch.bfloat16),
            torch.randn((1, 256, 2, d), generator=gen, device=dev, dtype=torch.bfloat16),
            torch.tensor([256], dtype=torch.int32, device=dev),
        )
        return lambda cfg: _run_attn(q, backend=_tail_be(d, cfg), tail=tail)

    def candidates(shape: tuple[int, int]) -> list[amd_tuning.TailConfig]:
        d = shape[0]
        return [
            amd_tuning.TailConfig(bm=bm, bn=bn, warps=w, stages=1)
            for bm in (16, 32, 64)
            for bn in ((16, 32, 64) if d == 128 else (16, 32))
            for w in (2, 4, 8)
            if bm * bn <= (2048 if d == 128 else 1024)
        ]

    return StageSpec(
        name="trellis_kv.amd.tail",
        shapes=[(d, m) for d in (128, 256) for m in (8, 32, 64, 128, 256)],
        candidates=candidates,
        bind=bind,
        spills=spills,
        production_cfg=lambda s: amd_tuning.match_rule(prod.tail.rules, head_dim=s[0], m=s[1]),
    )


@register_stage("trellis_kv.sparse_union", backends=("hip",))
def amd_sparse_union(
    dev: torch.device, target: AcceleratorTarget
) -> StageSpec[tuple[int, int, int, int], amd_tuning.SparseUnionConfig]:
    """Tune AMD per-query SPARSE_UNION_RULES across Hash, Bitonic, and None."""
    num_pages = 256
    pools = {d: _make_pool(dev, d, num_pages) for d in (128, 256)}
    prod = amd_tuning.resolve_arch_tuning(target)
    u_cap = amd_tuning.AMD_SPARSE_UNION_HASH_MAX_UCAP
    pages = (
        torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0),
        torch.tensor([num_pages], dtype=torch.int32, device=dev),
        num_pages,
    )

    def bind(
        shape: tuple[int, int, int, int],
    ) -> Callable[[amd_tuning.SparseUnionConfig], torch.Tensor]:
        d, gqa, seq_q, max_blocks = shape
        gen = torch.Generator(device=dev).manual_seed(300 + d + gqa + seq_q + max_blocks)
        q = torch.randn((1, seq_q, 2 * gqa, d), generator=gen, device=dev, dtype=torch.bfloat16)
        base = torch.arange(max_blocks, dtype=torch.int32, device=dev)[None, :]
        drift = (torch.arange(seq_q, dtype=torch.int32, device=dev) * 2)[:, None]
        bt = (
            ((base + drift) % (num_pages * 16))
            .view(1, seq_q, 1, max_blocks)
            .expand(1, seq_q, 2, max_blocks)
            .contiguous()
        )
        sparse = (bt, torch.full((1, seq_q), max_blocks, dtype=torch.int32, device=dev))
        return lambda cfg: _run_attn(
            q,
            pool=pools[d],
            pages=pages,
            sparse=sparse,
            backend=amd_backend.make_backend(
                replace(
                    prod,
                    sparse_union=replace(
                        prod.sparse_union,
                        rules=(amd_tuning.SparseUnionRule(per_query=True, cfg=cfg),),
                    ),
                )
            ),
        )

    def candidates(shape: tuple[int, int, int, int]) -> list[amd_tuning.SparseUnionConfig]:
        _d, gqa, seq_q, blks = shape
        cands: list[amd_tuning.SparseUnionConfig] = [None]
        for bm in (64, 128, 256):
            for gq in (16, 32):
                if min(gq, bm // gqa, seq_q) < 2:
                    continue
                if blks * 2 <= u_cap:
                    cands.append(
                        amd_tuning.SparseUnionHashConfig(
                            bm=bm, max_gq=gq, max_ratio=8, max_ucap=u_cap
                        )
                    )
                if blks * 2 <= 8192 and gq == 16 and bm == 64:
                    cands.append(
                        amd_tuning.SparseUnionBitonicConfig(
                            bm=64, max_gq=16, max_ratio=2, max_pad=8192
                        )
                    )
        return list(dict.fromkeys(cands))

    def refine(
        shape: tuple[int, int, int, int], finalists: Sequence[amd_tuning.SparseUnionConfig]
    ) -> list[amd_tuning.SparseUnionConfig]:
        return [
            replace(cfg, max_ratio=r)
            for cfg in finalists
            if isinstance(cfg, amd_tuning.SparseUnionHashConfig)
            for r in (2, 3, 4, 5, 6, 8)
            if r * shape[3] <= cfg.max_ucap
        ]

    def prod_cfg(shape: tuple[int, int, int, int]) -> amd_tuning.SparseUnionConfig:
        d, gqa, seq_q, blks = shape
        return match_sparse_union_config(
            prod.sparse_union.rules,
            head_dim=d,
            gqa=gqa,
            seq_q=seq_q,
            max_blocks=blks,
            per_query=True,
        )

    return StageSpec(
        name="trellis_kv.amd.sparse_union (per_query=True)",
        shapes=[
            (d, gqa, seq_q, blks)
            for d in (128, 256)
            for gqa in (4, 8)
            for seq_q in (64, 256)
            for blks in (256, 512, 1024)
        ],
        candidates=candidates,
        refine=refine,
        bind=bind,
        production_cfg=prod_cfg,
    )


@register_stage("trellis_kv.frozen", backends=("cuda",), table="FROZEN_RULES", target_file=_nv_file)
def nvidia_frozen(
    dev: torch.device, target: AcceleratorTarget
) -> StageSpec[tuple[int, int], nv_tuning.FrozenConfig]:
    """Tune NVIDIA FROZEN_RULES, racing DecodeM0 vs PrefillM1 (and PrefillM1WS on SM12x)."""
    pools = {d: _make_pool(dev, d, 128) for d in (128, 256)}
    prod = nv_tuning.resolve_arch_tuning(target)
    pages = (
        torch.arange(128, dtype=torch.int32, device=dev).unsqueeze(0),
        torch.tensor([128], dtype=torch.int32, device=dev),
        128,
    )

    def bind(shape: tuple[int, int]) -> Callable[[nv_tuning.FrozenConfig], torch.Tensor]:
        d, m = shape
        q = _make_q(dev, d, m, 100)
        return lambda cfg: _run_attn(
            q,
            pool=pools[d],
            pages=pages,
            backend=nv_backend.make_backend(
                replace(prod, frozen=replace(prod.frozen, rules=(nv_tuning.Rule(d=d, cfg=cfg),)))
            ),
        )

    def candidates(shape: tuple[int, int]) -> list[nv_tuning.FrozenConfig]:
        d, m = shape
        w64, c64, r64 = (4, 2, 255) if d == 128 else (8, 1, None)
        cands: list[nv_tuning.FrozenConfig] = [
            nv_tuning.PrefillM1Config(bm=64, warps=w64, tile=64, ctas=c64, maxnreg=r64),
            nv_tuning.PrefillM1Config(bm=128, warps=8, tile=64, ctas=1),
        ]
        if target.is_sm12x:
            cands += [
                nv_tuning.PrefillM1WSConfig(
                    bm=64, warps=w64, tile=64, ctas=c64, maxnreg=128 if d == 128 else None
                ),
                nv_tuning.PrefillM1WSConfig(bm=128, warps=8, tile=64, ctas=1),
            ]
        if m <= 32:
            tile = 64 if d == 128 else 32
            cands.insert(
                0,
                nv_tuning.DecodeM0Config(bm=16, warps=2, tile=tile, ctas=6, maxnreg=168, pdl=True)
                if target.is_sm12x
                else nv_tuning.DecodeM0Config(bm=16, warps=2, tile=tile, ctas=4, maxnreg=255),
            )
        return cands

    return StageSpec(
        name=f"trellis_kv.nvidia.{target.architecture}.frozen",
        shapes=[(d, m) for d in (128, 256) for m in (1, 8, 16, 32, 64, 128)],
        candidates=candidates,
        bind=bind,
        production_cfg=lambda s: nv_tuning.match_rule(prod.frozen.rules, head_dim=s[0], m=s[1]),
    )
