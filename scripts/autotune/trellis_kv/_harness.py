"""Shared V2 GPU workload harnesses, calibration, and spill probes for Trellis KV autotuning."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cache
from types import ModuleType
from typing import Any

import torch

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context, device_multiprocessor_count
from piper_kernels._triton.targets import AcceleratorTarget, resolve_multiprocessor_count
from piper_kernels._tuning import (
    BlockConfig,
    DispatchThreshold,
    TileConfig,
    WaveSchedule,
    WaveTile,
)
from piper_kernels.attention import TrellisKVPagePool
from piper_kernels.attention._trellis_kv import kernels as trellis_kernels
from piper_kernels.attention._trellis_kv._planning import resolve_reduce_config
from piper_kernels.attention._trellis_kv.contracts import (
    AttentionInputs,
    AttentionPlan,
    EncoderPlan,
    TrellisKVBackend,
)
from piper_kernels.attention._trellis_kv.dispatch import (
    freeze_trellis_kv_pages_dispatch,
    run_trellis_kv_attention_dispatch,
)

from .._v2 import (
    WaveTileShape,
    make_wave_calibrator,
    prepare_fixed_field,
    register_fixed_stage,
    register_threshold_stage,
    register_wave_schedule_stage,
)
from ..engine import (
    StageDefinition,
    StageHarness,
    all_launched_spills,
    resolve_prod_tuning,
    unaligned_spills,
)

KV_HEADS = 4
FROZEN_PAGE_COUNTS = (32, 128, 512)
FROZEN_BPWS = (4, 6)
FROZEN_CALIB_K = 8192
TAIL_LENS = (128, 256, 512)
TAIL_CALIB_K = 1024

_FROZEN_I64_NAMES: frozenset[str] = frozenset(
    {
        "pt_sb",
        "pt_sp",
        "bt_s0",
        "bt_s1",
        "bt_sq",
        "nb_sb",
        "nb_sh",
        "nb_sq",
        "window_left",
        "window_right",
        "q_offset_scalar",
    }
)
_FROZEN_I64_M0_VARIANTS: tuple[tuple[dict[str, str], dict[str, object]], ...] = (
    (
        {},
        {
            "has_tail_len": True,
            "has_q_offsets": True,
            "has_win_left": True,
            "has_win_right": True,
            "pack_gqa": True,
            "gqa": 8,
        },
    ),
    (
        {},
        {
            "is_sparse": True,
            "sparse_per_head": True,
            "sparse_per_query": True,
            "has_frozen_page_cap": True,
            "has_num_blocks": True,
            "has_q_offsets": True,
            "has_win_left": True,
            "has_win_right": True,
            "is_fallback_m0": True,
            "fallback_m_pad": 64,
            "block_tokens": 4,
            "pack_gqa": True,
            "gqa": 8,
        },
    ),
)
_FROZEN_I64_M1_VARIANTS: tuple[tuple[dict[str, str], dict[str, object]], ...] = (
    (
        {},
        {
            "has_tail_len": True,
            "has_q_offsets": True,
            "has_win_left": True,
            "has_win_right": True,
        },
    ),
    (
        {},
        {
            "is_sparse": True,
            "sparse_per_head": True,
            "sparse_per_query": True,
            "has_union_mask": True,
            "has_num_blocks": True,
            "has_frozen_page_cap": True,
            "has_win_left": False,
            "has_win_right": False,
            "has_q_offsets": False,
            "sparse_group_q": 32,
            "block_tokens": 4,
            "pack_gqa": True,
            "gqa": 8,
        },
    ),
)


class _PinnedAttentionBackend:
    """Delegate ``TrellisKVBackend`` pinning Split-K and disabling PDL for clean 2-term calib."""

    def __init__(
        self,
        base: TrellisKVBackend,
        *,
        reduce_cfg: BlockConfig,
        eff_split_k: int | None = None,
        tail_split_k: int | None = None,
    ) -> None:
        self._base = base
        self._reduce_cfg = reduce_cfg
        self._eff_split_k = eff_split_k
        self._tail_split_k = tail_split_k

    def plan_encoder(
        self,
        device: torch.device,
        *,
        bpw: int,
        head_dim: int,
        total_tokens: int,
        fuse_kv: bool,
    ) -> EncoderPlan:
        return self._base.plan_encoder(
            device, bpw=bpw, head_dim=head_dim, total_tokens=total_tokens, fuse_kv=fuse_kv
        )

    def plan_attention(self, device: torch.device, inputs: AttentionInputs) -> AttentionPlan:
        plan = self._base.plan_attention(device, inputs)
        updates: dict[str, object] = {
            "prep_kwargs": {},
            "tail_kwargs": {k: v for k, v in plan.tail_kwargs.items() if k != "launch_pdl"},
            "reduce_kwargs": {
                k: v for k, v in plan.reduce_kwargs.items() if k not in ("pdl_wait", "launch_pdl")
            },
            "pdl_epilogue_max_tokens": 0,
            "run_pre_reduce": None,
        }
        if plan.frozen_pass is not None:
            updates["frozen_pass"] = replace(
                plan.frozen_pass,
                kwargs={
                    k: v
                    for k, v in plan.frozen_pass.kwargs.items()
                    if k not in ("pdl_wait", "pdl_launch_dependents", "launch_pdl")
                },
            )
        if self._eff_split_k is not None:
            rbs, rnw = resolve_reduce_config(
                self._reduce_cfg, has_frozen=inputs.has_frozen, split_k=self._eff_split_k
            )
            updates["eff_split_k"] = self._eff_split_k
            updates["reduce_block_s"] = rbs
            updates["reduce_num_warps"] = rnw
        if self._tail_split_k is not None:
            updates["tail_split_k"] = self._tail_split_k
        return replace(plan, **updates)


def make_pool(
    dev: torch.device,
    d: int,
    num_pages: int,
    *,
    bpw: int = 4,
    kv_heads: int = KV_HEADS,
) -> TrellisKVPagePool:
    """Create and encode a deterministic synthetic TrellisKVPagePool on ``dev``."""
    gen = torch.Generator(device=dev).manual_seed(42 + bpw + kv_heads * 7)
    k = torch.randn((num_pages, 64, kv_heads, d), generator=gen, device=dev, dtype=torch.bfloat16)
    v = torch.randn((num_pages, 64, kv_heads, d), generator=gen, device=dev, dtype=torch.bfloat16)
    pool = TrellisKVPagePool.empty(
        num_pages, kv_heads, d, page_tokens=64, key_bpw=bpw, value_bpw=bpw, device=dev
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
        key_bpw=bpw,
        value_bpw=bpw,
    )
    return pool


def make_q(
    dev: torch.device, d: int, m: int, seed_base: int, *, kv_heads: int = KV_HEADS
) -> torch.Tensor:
    """Create a deterministic bf16 query tensor matching decode/MTP/prefill ``m`` buckets."""
    seq_q, gqa = ((1, m) if m <= 8 else (m // 8, 8)) if m <= 32 else (m, 4)
    gen = torch.Generator(device=dev).manual_seed(seed_base + d + m)
    return torch.randn(
        (1, seq_q, kv_heads * gqa, d), generator=gen, device=dev, dtype=torch.bfloat16
    )


def run_attn(  # noqa: PLR0913
    q: torch.Tensor,
    *,
    backend: TrellisKVBackend,
    pool: TrellisKVPagePool | None = None,
    pages: tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
    sparse: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    block_tokens: int = 1,
    tail: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    window: tuple[int, int] = (-1, -1),
    is_causal: bool = False,
    query_offset_scalar: int = -1,
    convrot_group_size: int = 0,
) -> torch.Tensor:
    """Invoke production ``run_trellis_kv_attention_dispatch`` with an injected backend."""
    dev = q.device
    if pool is None:
        key_bpw = value_bpw = 4
        kv_heads = int(tail[0].shape[2]) if tail is not None else KV_HEADS
        wpb = (4 * q.shape[-1]) // 32
        empty_bs = torch.empty((0, kv_heads, 64, wpb), dtype=torch.uint32, device=dev)
        empty_sc = torch.empty((0, kv_heads, 64), dtype=torch.float32, device=dev)
        k_bs, k_sc, v_bs, v_sc = empty_bs, empty_sc, empty_bs, empty_sc
    else:
        key_bpw = int(pool.key_bpw)
        value_bpw = int(pool.value_bpw)
        k_bs, k_sc, v_bs, v_sc = pool.buffers()
    pt, np_ = pages if pages is not None else (None, None)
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
        block_tokens=block_tokens,
        tail_key=tk,
        tail_value=tv,
        tail_len=tlen,
        sinks=None,
        scale=1.0 / math.sqrt(q.shape[-1]),
        is_causal=is_causal,
        window_left=window[0],
        window_right=window[1],
        query_offset_scalar=query_offset_scalar,
        convrot_group_size=convrot_group_size,
        key_bpw=key_bpw,
        value_bpw=value_bpw,
        backend=backend,
    )
    return out


def _launch_frozen_stage1_only(  # noqa: PLR0913 - direct Gluon launch harness
    dev: torch.device,
    *,
    plan: AttentionPlan,
    pool: TrellisKVPagePool,
    q_int8: torch.Tensor,
    q_scale: torch.Tensor,
    num_pages: torch.Tensor,
    out_rot: torch.Tensor,
    lse: torch.Tensor,
    batch: int,
    seq_q: int,
    pages: int,
    head_dim: int,
) -> torch.Tensor:
    """Launch only the Stage-1 frozen Gluon kernel at ``split_k=1`` for pure wave calibration."""
    assert plan.frozen_pass is not None
    fp = plan.frozen_pass
    k_bs, k_sc, v_bs, v_sc = pool.buffers()
    num_pool_pages = pool.key_bitstreams.shape[0]
    k_bs_s0 = k_bs.stride(0) if num_pool_pages > 1 else 0
    k_sc_s0 = k_sc.stride(0) if num_pool_pages > 1 else 0
    v_bs_s0 = v_bs.stride(0) if num_pool_pages > 1 else 0
    v_sc_s0 = v_sc.stride(0) if num_pool_pages > 1 else 0
    clean_kw = {
        k: v
        for k, v in fp.kwargs.items()
        if k not in ("pdl_wait", "pdl_launch_dependents", "launch_pdl")
    }
    with device_context(dev):
        fp.kernel[(plan.m_blocks, batch * plan.h_eff_frozen, 1)](
            q_int8,
            q_scale,
            k_bs,
            k_sc,
            v_bs,
            v_sc,
            num_pages,
            num_pages,
            num_pages,
            num_pages,
            num_pages,
            num_pages,
            num_pages,
            num_pages,
            out_rot,
            lse,
            k_bs_s0,
            k_sc_s0,
            v_bs_s0,
            v_sc_s0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            seq_q,
            plan.m_pad,
            num_pool_pages,
            pages,
            0,
            0,
            -1,
            -1,
            0,
            1,
            plan.h_eff_frozen,
            1,
            gqa=plan.gqa,
            pack_gqa=plan.pack_gqa_frozen,
            has_page_table=False,
            is_sparse=False,
            sparse_per_head=False,
            sparse_per_query=False,
            has_q_offsets=False,
            has_win_left=False,
            has_win_right=False,
            has_tail_len=False,
            block_m=fp.block_m,
            head_dim=head_dim,
            page_tok=64,
            k_bpw=int(pool.key_bpw),
            v_bpw=int(pool.value_bpw),
            block_tokens=1,
            has_num_blocks=False,
            has_union_mask=False,
            sparse_group_q=1,
            is_fallback_m0=False,
            fallback_m_pad=1,
            has_frozen_page_cap=False,
            **clean_kw,
        )
    return out_rot


def prepare_frozen_wave_stage(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    head_dim: int,
    tuning: ModuleType,
    make_backend: Callable[[Any], TrellisKVBackend],
    stage_field: str,
    page_counts_for_variant: Callable[[str | None], Sequence[int]] | None = None,
    include_amd_sgpr: Callable[[TileConfig], bool] | None = None,
    spill_kernels: Sequence[object] = (),
    enable_i64_spills: bool = False,
) -> StageHarness[WaveTileShape, TileConfig]:
    """Build a V2 WaveSchedule harness with 2-term hardware calibration for frozen KV."""
    prod = resolve_prod_tuning(tuning.resolve_arch_tuning, target)
    num_mps = resolve_multiprocessor_count(target, device_multiprocessor_count(dev))
    pages_fn: Callable[[str | None], Sequence[int]] = (
        (lambda _v: FROZEN_PAGE_COUNTS)
        if page_counts_for_variant is None
        else page_counts_for_variant
    )
    max_pages = max(*pages_fn("decode_m0"), *pages_fn("prefill_m1"), FROZEN_CALIB_K // 64)

    @cache
    def _make_be(cfg: TileConfig) -> TrellisKVBackend:
        return make_backend(replace(prod, **{stage_field: WaveSchedule(tiles=(WaveTile(cfg),))}))

    pools = {bpw: make_pool(dev, head_dim, max_pages, bpw=bpw) for bpw in FROZEN_BPWS}
    pool_bpw6 = make_pool(dev, head_dim, 2, bpw=6)
    probe_pages = (
        torch.arange(2, dtype=torch.int32, device=dev).unsqueeze(0),
        torch.tensor([2], dtype=torch.int32, device=dev),
    )
    probe_q_m0 = make_q(dev, head_dim, 8, 150)
    probe_q_m1 = make_q(dev, head_dim, 64, 150)
    probe_bi_bt1 = torch.arange(32, dtype=torch.int32, device=dev).view(1, 1, 32)
    cal_pool_1h = make_pool(dev, head_dim, FROZEN_CALIB_K // 64, bpw=4, kv_heads=1)

    def spills(_shape: WaveTileShape, cfg: TileConfig) -> int:
        be = _make_be(cfg)
        check_sgpr = None if include_amd_sgpr is None else include_amd_sgpr(cfg)
        is_m0 = cfg.variant == "decode_m0"
        probe_q = probe_q_m0 if is_m0 else probe_q_m1
        dense_probe = lambda: run_attn(  # noqa: E731
            probe_q,
            pool=pool_bpw6,
            pages=probe_pages,
            window=(64, 0),
            backend=be,
        )
        rt_spills = all_launched_spills(
            target,
            [
                dense_probe,
                lambda: run_attn(
                    probe_q,
                    pool=pool_bpw6,
                    pages=probe_pages,
                    sparse=(probe_bi_bt1, None),
                    block_tokens=1,
                    window=(64, 0),
                    query_offset_scalar=64,
                    backend=be,
                ),
            ],
            kernels=spill_kernels or None,
            include_amd_sgpr=check_sgpr,
        )
        if not (enable_i64_spills and spill_kernels):
            return rt_spills
        i64_spills = unaligned_spills(
            target,
            dense_probe,
            kernels=spill_kernels,
            keep_ptr_div16=True,
            widen_i64=lambda n: n in _FROZEN_I64_NAMES or n.endswith("_s0"),
            variants=_FROZEN_I64_M0_VARIANTS if is_m0 else _FROZEN_I64_M1_VARIANTS,
            include_amd_sgpr=check_sgpr,
        )
        return max(rt_spills, i64_spills)

    def runners(shape: WaveTileShape) -> list[Callable[[TileConfig], torch.Tensor]]:
        variant = shape[0] if len(shape) == 3 else None
        bm = shape[1] if len(shape) == 3 else shape[0]
        m_val = 8 if variant == "decode_m0" else max(bm, 128)
        q = make_q(dev, head_dim, m_val, 100)
        workloads = [
            (
                bpw,
                (
                    torch.arange(n, dtype=torch.int32, device=dev).unsqueeze(0),
                    torch.tensor([n], dtype=torch.int32, device=dev),
                ),
            )
            for n in pages_fn(variant)
            for bpw in FROZEN_BPWS
        ]
        return [
            lambda cfg, bpw=bpw, w=w: run_attn(q, pool=pools[bpw], pages=w, backend=_make_be(cfg))
            for bpw, w in workloads
        ]

    def _cal_probe(
        cfg: TileConfig, base_ctas: int, split_k: int, k: int | None
    ) -> tuple[Callable[[], object], int]:
        eff_k = FROZEN_CALIB_K if k is None else k
        pages = max(1, eff_k // 64)
        is_m0 = cfg.variant == "decode_m0"
        if is_m0:
            batch, seq_q, q_heads = base_ctas, 1, 8
        else:
            batch, seq_q, q_heads = 1, base_ctas * cfg.block_m, 1
        gen = torch.Generator(device=dev).manual_seed(700 + head_dim + cfg.block_m + base_ctas)
        np_t = torch.full((batch,), pages, dtype=torch.int32, device=dev)
        be = _make_be(cfg)
        if k is None:
            plan = be.plan_attention(
                dev,
                AttentionInputs(
                    batch=batch,
                    seq_q=seq_q,
                    q_heads=q_heads,
                    kv_heads=1,
                    head_dim=head_dim,
                    page_tokens=64,
                    max_pages=pages,
                    max_blocks=0,
                    tail_cap=0,
                    has_frozen=True,
                    has_tail=False,
                    is_sparse=False,
                    sparse_per_query=False,
                    has_sparse_window=False,
                    frozen_left=-1,
                    needs_rot_buf=False,
                ),
            )
            q_int8 = torch.randint(
                -127,
                128,
                (batch, plan.h_eff_frozen, plan.m_pad, head_dim),
                dtype=torch.int8,
                device=dev,
            )
            q_scale = torch.ones(
                (batch, plan.h_eff_frozen, plan.m_pad), dtype=torch.float32, device=dev
            )
            out_rot = torch.empty(
                (batch, plan.h_eff_frozen, 1, plan.m_out, head_dim), dtype=torch.float32, device=dev
            )
            lse = torch.empty(
                (batch, plan.h_eff_frozen, 1, plan.m_out), dtype=torch.float32, device=dev
            )
            return (
                lambda _p=plan, _qi=q_int8, _qs=q_scale, _np=np_t, _o=out_rot, _l=lse: (
                    _launch_frozen_stage1_only(
                        dev,
                        plan=_p,
                        pool=cal_pool_1h,
                        q_int8=_qi,
                        q_scale=_qs,
                        num_pages=_np,
                        out_rot=_o,
                        lse=_l,
                        batch=batch,
                        seq_q=seq_q,
                        pages=pages,
                        head_dim=head_dim,
                    )
                ),
                1,
            )
        q = torch.randn(
            (batch, seq_q, q_heads, head_dim), generator=gen, device=dev, dtype=torch.bfloat16
        )
        pinned = _PinnedAttentionBackend(be, reduce_cfg=prod.reduce, eff_split_k=split_k)
        return (
            lambda _q=q, _np=np_t, _be=pinned: run_attn(
                _q, pool=cal_pool_1h, pages=(None, _np), backend=_be
            ),
            1,
        )

    return StageHarness(
        runners=runners,
        spills=spills,
        calibrate=make_wave_calibrator(
            num_mps=num_mps,
            make_probe=_cal_probe,
            k_ref=FROZEN_CALIB_K,
        ),
    )


def register_frozen_wave_stages(
    *,
    backends: tuple[str, ...],
    vendor_name: str,
    tuning: ModuleType,
    make_backend: Callable[[Any], TrellisKVBackend],
    page_counts_for_variant: Callable[[str | None], Sequence[int]] | None = None,
    include_amd_sgpr: Callable[[TileConfig], bool] | None = None,
    spill_kernels: Sequence[object] = (),
    enable_i64_spills: bool = False,
) -> tuple[StageDefinition[WaveTileShape, TileConfig], StageDefinition[WaveTileShape, TileConfig]]:
    """Register V2 ``trellis_kv.frozen_d128`` and ``trellis_kv.frozen_d256`` WaveSchedule stages."""
    stages: list[StageDefinition[WaveTileShape, TileConfig]] = []
    for head_dim in (128, 256):
        stage_field = f"frozen_d{head_dim}"
        stages.append(
            register_wave_schedule_stage(
                stage_id=f"trellis_kv.{stage_field}",
                backends=backends,
                description=(
                    f"Tune {vendor_name} {stage_field} WaveSchedule across 2k/8k/32k x bpw=(4,6) "
                    "with 2-term Split-KV calibration and bpw=6 spills."
                ),
                tuning=tuning,
                stage_field=stage_field,
                prepare=lambda dev, tgt, hd=head_dim, sf=stage_field: prepare_frozen_wave_stage(
                    dev,
                    tgt,
                    head_dim=hd,
                    tuning=tuning,
                    make_backend=make_backend,
                    stage_field=sf,
                    page_counts_for_variant=page_counts_for_variant,
                    include_amd_sgpr=include_amd_sgpr,
                    spill_kernels=spill_kernels,
                    enable_i64_spills=enable_i64_spills,
                ),
                use_cuda_graph=True,
                cold_l2=True,
            )
        )
    return stages[0], stages[1]


def _make_tail_probes(
    dev: torch.device,
    head_dim: int,
) -> tuple[
    tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ],
    ...,
]:
    def _one(
        seq_q: int,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ]:
        return (
            torch.randn((1, seq_q, KV_HEADS * 8, head_dim), device=dev, dtype=torch.bfloat16),
            (
                torch.randn((1, 256, KV_HEADS, head_dim), device=dev, dtype=torch.bfloat16),
                torch.randn((1, 256, KV_HEADS, head_dim), device=dev, dtype=torch.bfloat16),
                torch.tensor([256], dtype=torch.int32, device=dev),
            ),
            (
                torch.arange(16, dtype=torch.int32, device=dev)
                .view(1, 1, 1, 16)
                .expand(1, seq_q, KV_HEADS, 16)
                .contiguous(),
                torch.full((1, seq_q), 16, dtype=torch.int32, device=dev),
            ),
        )

    return tuple(_one(seq_q) for seq_q in (1, 2, 64))


def prepare_tail_wave_stage(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    head_dim: int,
    tuning: ModuleType,
    make_backend: Callable[[Any], TrellisKVBackend],
    stage_field: str,
) -> StageHarness[WaveTileShape, TileConfig]:
    """Build a V2 WaveSchedule harness with 2-term calibration and 3-regime spills for tail."""
    prod = resolve_prod_tuning(tuning.resolve_arch_tuning, target)
    num_mps = resolve_multiprocessor_count(target, device_multiprocessor_count(dev))
    extra_kw: dict[str, Any] = lds_only_fence_options(True) if target.is_amd_hip else {}
    tail_kernel: Any = trellis_kernels.trellis_kv_live_tail_attn_kernel

    @cache
    def _make_be(cfg: TileConfig) -> TrellisKVBackend:
        return make_backend(
            replace(
                prod,
                **{
                    stage_field: WaveSchedule(tiles=(WaveTile(cfg),)),
                    "fused_tail_max_cap": DispatchThreshold(limit=0),
                },
            )
        )

    probe_inputs = _make_tail_probes(dev, head_dim)
    empty_pages = (None, torch.zeros((1,), dtype=torch.int32, device=dev))

    def spills(_shape: WaveTileShape, cfg: TileConfig) -> int:
        be = _make_be(cfg)
        rt_probes = [
            lambda q_p=q_p, tail_p=tail_p, sparse_p=sparse_p, bt=bt: run_attn(
                q_p,
                backend=be,
                pages=empty_pages,
                tail=tail_p,
                sparse=sparse_p,
                block_tokens=bt,
                window=(128, 128),
            )
            for bt in (1, 4)
            for q_p, tail_p, sparse_p in probe_inputs
        ]
        rt_spills = all_launched_spills(
            target,
            rt_probes,
            kernels=(trellis_kernels.trellis_kv_live_tail_attn_kernel,),
        )
        gqa = 8 if target.is_amd_hip else 4
        pack_modes = (True,) if target.is_amd_hip else (True, False)
        i64_variants = tuple(
            (
                {},
                {
                    "gqa": gqa,
                    "pack_gqa": pack_gqa,
                    "sparse_tail": sparse_tail,
                    "sparse_per_head": sparse_tail,
                    "sparse_per_query": sparse_pq,
                    "block_tokens": bt,
                },
            )
            for pack_gqa in pack_modes
            for sparse_tail, sparse_pq, bt in (
                (False, False, 4),
                (True, False, 4),
                (True, True, 4),
                (True, False, 1),
                (True, True, 1),
            )
        )
        i64_spills = unaligned_spills(
            target,
            rt_probes[0],
            kernels=(trellis_kernels.trellis_kv_live_tail_attn_kernel,),
            keep_ptr_div16=True,
            widen_i64=lambda n: (
                n in ("tail_left", "tail_right") or n.endswith(("_sb", "_sh", "_ss", "_st", "_sq"))
            ),
            variants=i64_variants,
        )
        return max(rt_spills, i64_spills)

    def runners(shape: WaveTileShape) -> list[Callable[[TileConfig], torch.Tensor]]:
        bm = shape[1] if len(shape) == 3 else shape[0]
        m_val = max(bm, 64)
        q = make_q(dev, head_dim, m_val, 200)
        workloads = []
        for tlen in TAIL_LENS:
            gen = torch.Generator(device=dev).manual_seed(250 + head_dim + m_val + tlen)
            workloads.append(
                (
                    torch.randn(
                        (1, tlen, KV_HEADS, head_dim),
                        generator=gen,
                        device=dev,
                        dtype=torch.bfloat16,
                    ),
                    torch.randn(
                        (1, tlen, KV_HEADS, head_dim),
                        generator=gen,
                        device=dev,
                        dtype=torch.bfloat16,
                    ),
                    torch.tensor([tlen], dtype=torch.int32, device=dev),
                )
            )
        return [lambda cfg, t=t: run_attn(q, backend=_make_be(cfg), tail=t) for t in workloads]

    def _cal_probe(
        cfg: TileConfig, base_ctas: int, split_k: int, k: int | None
    ) -> tuple[Callable[[], object], int]:
        eff_k = TAIL_CALIB_K if k is None else k
        seq_q = base_ctas * cfg.block_m
        gen = torch.Generator(device=dev).manual_seed(750 + head_dim + cfg.block_m + base_ctas)
        q = torch.randn((1, seq_q, 1, head_dim), generator=gen, device=dev, dtype=torch.bfloat16)
        tk = torch.randn((1, eff_k, 1, head_dim), generator=gen, device=dev, dtype=torch.bfloat16)
        tv = torch.randn((1, eff_k, 1, head_dim), generator=gen, device=dev, dtype=torch.bfloat16)
        tlen = torch.tensor([eff_k], dtype=torch.int32, device=dev)
        if k is None:
            tail_out = torch.empty((1, 1, 1, seq_q, head_dim), dtype=torch.float32, device=dev)
            tail_lse = torch.empty((1, 1, 1, seq_q), dtype=torch.float32, device=dev)
            dummy_i32 = tlen
            sm_scale = 1.0 / math.sqrt(head_dim)

            def _run_stage1() -> torch.Tensor:
                with device_context(dev):
                    tail_kernel[(base_ctas, 1, 1)](
                        q,
                        tk,
                        tv,
                        tlen,
                        tail_out,
                        tail_lse,
                        0,
                        0,
                        q.stride(1),
                        0,
                        0,
                        tk.stride(1),
                        0,
                        0,
                        tv.stride(1),
                        seq_q,
                        eff_k,
                        seq_q,
                        1,
                        1,
                        sm_scale,
                        -1,
                        -1,
                        dummy_i32,
                        0,
                        0,
                        0,
                        0,
                        gqa=1,
                        pack_gqa=False,
                        has_left=False,
                        has_right=False,
                        block_m=cfg.block_m,
                        block_n=cfg.block_k,
                        head_dim=head_dim,
                        sparse_tail=False,
                        sparse_per_head=False,
                        sparse_per_query=False,
                        block_tokens=1,
                        num_warps=cfg.num_warps,
                        num_stages=cfg.num_stages,
                        **extra_kw,
                    )
                return tail_out

            return _run_stage1, 1
        pinned = _PinnedAttentionBackend(
            _make_be(cfg), reduce_cfg=prod.reduce, tail_split_k=split_k
        )
        return lambda _q=q, _t=(tk, tv, tlen), _be=pinned: run_attn(_q, backend=_be, tail=_t), 1

    return StageHarness(
        runners=runners,
        spills=spills,
        calibrate=make_wave_calibrator(
            num_mps=num_mps,
            make_probe=_cal_probe,
            k_ref=TAIL_CALIB_K,
        ),
    )


def register_tail_wave_stages(
    *,
    backends: tuple[str, ...],
    vendor_name: str,
    tuning: ModuleType,
    make_backend: Callable[[Any], TrellisKVBackend],
) -> tuple[StageDefinition[WaveTileShape, TileConfig], StageDefinition[WaveTileShape, TileConfig]]:
    """Register V2 ``trellis_kv.tail_d128`` and ``trellis_kv.tail_d256`` WaveSchedule stages."""
    stages: list[StageDefinition[WaveTileShape, TileConfig]] = []
    for head_dim in (128, 256):
        stage_field = f"tail_d{head_dim}"
        stages.append(
            register_wave_schedule_stage(
                stage_id=f"trellis_kv.{stage_field}",
                backends=backends,
                description=(
                    f"Tune {vendor_name} {stage_field} WaveSchedule across tail_len=128/256/512 "
                    "with 2-term calibration and 3-regime spill checks."
                ),
                tuning=tuning,
                stage_field=stage_field,
                prepare=lambda dev, tgt, hd=head_dim, sf=stage_field: prepare_tail_wave_stage(
                    dev,
                    tgt,
                    head_dim=hd,
                    tuning=tuning,
                    make_backend=make_backend,
                    stage_field=sf,
                ),
                use_cuda_graph=True,
                cold_l2=True,
            )
        )
    return stages[0], stages[1]


def register_reduce_stage(
    *,
    backends: tuple[str, ...],
    vendor_name: str,
    tuning: ModuleType,
    split_ks: Sequence[int],
    workloads_for_split_k: Callable[[int], Sequence[tuple[int, int, int]]],
) -> StageDefinition[str, BlockConfig]:
    """Register a V2 ``trellis_kv.reduce`` BlockConfig stage."""

    def _prepare(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, BlockConfig]:
        extra_kw: dict[str, Any] = lds_only_fence_options(True) if target.is_amd_hip else {}
        reduce_kernel: Any = trellis_kernels.trellis_kv_split_reduce_unrotate_kernel

        def _make_runner(
            split_k: int, seq_q: int, d: int, *, kv_heads: int, gqa: int
        ) -> Callable[[BlockConfig], torch.Tensor]:
            q_heads = kv_heads * gqa
            m_out = seq_q * gqa
            total_rows = seq_q * q_heads
            gen = torch.Generator(device=dev).manual_seed(
                400 + split_k + seq_q * 7 + d + kv_heads * 13
            )
            out_rot = torch.randn(
                (1, kv_heads, split_k, m_out, d), generator=gen, device=dev, dtype=torch.float32
            )
            lse = torch.randn(
                (1, kv_heads, split_k, m_out), generator=gen, device=dev, dtype=torch.float32
            )
            dummy = torch.empty((1,), device=dev, dtype=torch.float32)
            final_out = torch.empty((1, seq_q, q_heads, d), device=dev, dtype=torch.bfloat16)
            final_lse = torch.empty((1, q_heads, seq_q), device=dev, dtype=torch.float32)

            def _run(cfg: BlockConfig) -> torch.Tensor:
                block_s, warps = resolve_reduce_config(cfg, has_frozen=True, split_k=split_k)
                with device_context(dev):
                    reduce_kernel[(total_rows,)](
                        out_rot,
                        lse,
                        dummy,
                        dummy,
                        dummy,
                        final_out,
                        final_lse,
                        0,
                        q_heads,
                        kv_heads,
                        seq_q,
                        m_out,
                        split_k,
                        1,
                        1,
                        gqa=gqa,
                        pack_gqa=True,
                        head_dim=d,
                        has_frozen=True,
                        has_tail=False,
                        has_sinks=False,
                        block_s=block_s,
                        accelerator_backend=target.backend,
                        num_warps=warps,
                        **extra_kw,
                    )
                return final_out

            return _run

        def _make_spill_probe(d: int) -> Callable[[BlockConfig], torch.Tensor]:
            kv_heads, gqa, seq_q = KV_HEADS, 8, 1
            q_heads = kv_heads * gqa
            m_out = seq_q * gqa
            total_rows = seq_q * q_heads
            out_rot = torch.zeros((1, kv_heads, max_sk, m_out, d), device=dev, dtype=torch.float32)
            lse = torch.zeros((1, kv_heads, max_sk, m_out), device=dev, dtype=torch.float32)
            sinks = torch.zeros((q_heads,), device=dev, dtype=torch.float32)
            gate = torch.ones((1, seq_q, q_heads, d), device=dev, dtype=torch.bfloat16)
            q_bf16 = torch.zeros((1, seq_q, q_heads, d), device=dev, dtype=torch.bfloat16)
            tk = torch.zeros((1, 16, kv_heads, d), device=dev, dtype=torch.bfloat16)
            tv = torch.zeros((1, 16, kv_heads, d), device=dev, dtype=torch.bfloat16)
            tlen = torch.tensor([16], device=dev, dtype=torch.int32)
            tmask = torch.ones((1, kv_heads, seq_q, 1), device=dev, dtype=torch.int32)
            dummy_f32 = torch.empty((1,), device=dev, dtype=torch.float32)
            dummy_i32 = torch.zeros((1,), device=dev, dtype=torch.int32)
            final_lse = torch.empty((1, q_heads, seq_q), device=dev, dtype=torch.float32)
            final_out = torch.empty((1, seq_q, q_heads, d), device=dev, dtype=torch.bfloat16)
            rot_buf = torch.empty((1, seq_q, q_heads, d), device=dev, dtype=torch.float32)
            grp_amax = torch.zeros((1, seq_q, q_heads), device=dev, dtype=torch.float32)
            scale_out = torch.empty((1, seq_q, q_heads), device=dev, dtype=torch.float32)
            final_i8 = torch.empty((1, seq_q, q_heads, d), device=dev, dtype=torch.int8)

            def _run(cfg: BlockConfig) -> torch.Tensor:
                block_s, warps = resolve_reduce_config(cfg, has_frozen=True, split_k=max_sk)
                with device_context(dev):
                    # High-register-pressure fused-tail + gate + sinks probe.
                    reduce_kernel[(total_rows,)](
                        out_rot,
                        lse,
                        dummy_f32,
                        dummy_f32,
                        sinks,
                        final_out,
                        final_lse,
                        0,
                        q_heads,
                        kv_heads,
                        seq_q,
                        m_out,
                        max_sk,
                        1,
                        1,
                        gate_ptr=gate,
                        gate_sb=gate.stride(0),
                        gate_sq=gate.stride(1),
                        gate_sh=gate.stride(2),
                        gate_sd=gate.stride(3),
                        q_ptr=q_bf16,
                        tk_ptr=tk,
                        tv_ptr=tv,
                        tail_len_ptr=tlen,
                        tail_mask_ptr=tmask,
                        q_sb=q_bf16.stride(0),
                        q_sh=q_bf16.stride(2),
                        q_ss=q_bf16.stride(1),
                        tk_sb=tk.stride(0),
                        tk_sh=tk.stride(2),
                        tk_st=tk.stride(1),
                        tv_sb=tv.stride(0),
                        tv_sh=tv.stride(2),
                        tv_st=tv.stride(1),
                        tm_sb=tmask.stride(0),
                        tm_sh=tmask.stride(1),
                        tm_sq=tmask.stride(2),
                        tail_left=16,
                        tail_right=16,
                        tail_cap=16,
                        sm_scale_log2=1.0,
                        gqa=gqa,
                        pack_gqa=True,
                        head_dim=d,
                        has_frozen=True,
                        has_tail=True,
                        has_sinks=True,
                        block_s=block_s,
                        has_gate=True,
                        fused_tail=True,
                        has_tail_left=True,
                        has_tail_right=True,
                        sparse_tail=True,
                        sparse_per_head=True,
                        sparse_per_query=True,
                        tail_mask_words=1,
                        block_tokens=4,
                        accelerator_backend=target.backend,
                        num_warps=warps,
                        **extra_kw,
                    )
                    if target.is_amd_hip:
                        reduce_kernel[(total_rows,)](
                            out_rot,
                            lse,
                            dummy_f32,
                            dummy_f32,
                            sinks,
                            final_i8,
                            final_lse,
                            0,
                            q_heads,
                            kv_heads,
                            seq_q,
                            m_out,
                            max_sk,
                            1,
                            1,
                            rot_buf_ptr=rot_buf,
                            grp_amax_ptr=grp_amax,
                            done_cnt_ptr=dummy_i32,
                            scale_ptr=scale_out,
                            gqa=gqa,
                            pack_gqa=True,
                            head_dim=d,
                            has_frozen=True,
                            has_tail=False,
                            has_sinks=True,
                            block_s=block_s,
                            convrot_h4_groups=1,
                            use_last_cta_quant=True,
                            num_heads_pad=q_heads,
                            accelerator_backend=target.backend,
                            num_warps=max(4, warps),
                            **extra_kw,
                        )
                return final_out

            return _run

        max_sk = max(split_ks)
        spill_probes = [
            *(_make_runner(max_sk, 1, d, kv_heads=KV_HEADS, gqa=8) for d in (128, 256)),
            *(_make_spill_probe(d) for d in (128, 256)),
        ]
        all_runners = [
            _make_runner(sk, sq, d, kv_heads=kvh, gqa=gqa)
            for sk in split_ks
            for kvh, gqa, sq in workloads_for_split_k(sk)
            for d in (128, 256)
        ]

        return StageHarness(
            runners=lambda _s: all_runners,
            spills=lambda _s, cfg: all_launched_spills(
                target,
                [lambda fn=fn: fn(cfg) for fn in spill_probes],
                kernels=(trellis_kernels.trellis_kv_split_reduce_unrotate_kernel,),
            ),
        )

    return register_fixed_stage(
        stage_id="trellis_kv.reduce",
        backends=backends,
        description=f"Tune {vendor_name} Split-KV reduce BlockConfig ceiling across D=128/256.",
        tuning=tuning,
        stage_field="reduce",
        prepare=_prepare,
        use_cuda_graph=True,
        cold_l2=True,
    )


def register_sparse_union_stage(
    *,
    backends: tuple[str, ...],
    vendor_name: str,
    tuning: ModuleType,
    make_backend: Callable[[Any], TrellisKVBackend],
) -> StageDefinition[str, BlockConfig]:
    """Register a V2 ``trellis_kv.sparse_union`` BlockConfig stage (bitonic pad & warp cap)."""

    def _build(
        dev: torch.device,
        target: AcceleratorTarget,
        make_be: Callable[[BlockConfig], TrellisKVBackend],
    ) -> StageHarness[str, BlockConfig]:
        num_pages = 512
        pool = make_pool(dev, 128, num_pages)
        pages = (
            torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0),
            torch.tensor([num_pages], dtype=torch.int32, device=dev),
        )
        # Cover shared 2048/4096/8192-block windows (exercises bitonic warps 4/8/16 and
        # bitonic_max_pad 4096 vs 8192) plus per-query 2600-block bt=4.
        specs: list[tuple[bool, int, int, int]] = [
            (False, 256, 2048, 4),
            (False, 256, 4096, 4),
            (False, 256, 8192, 4),
            (True, 256, 2600, 4),
        ]
        workloads: list[Callable[[BlockConfig], torch.Tensor]] = []
        for per_query, seq_q, max_blocks, bt in specs:
            total_blks = num_pages * (64 // bt)
            gen = torch.Generator(device=dev).manual_seed(350 + int(per_query) * 19 + max_blocks)
            q = torch.randn(
                (1, seq_q, KV_HEADS * 8, 128), generator=gen, device=dev, dtype=torch.bfloat16
            )
            if not per_query:
                base = torch.arange(
                    total_blks - max_blocks, total_blks, dtype=torch.int32, device=dev
                )
                bt_t = (
                    base.view(1, 1, 1, max_blocks).expand(1, 1, KV_HEADS, max_blocks).contiguous()
                )
                nb_t = torch.tensor([[max_blocks]], dtype=torch.int32, device=dev)
                q_off = num_pages * 64 - seq_q
                workloads.append(
                    lambda cfg, q=q, sp=(bt_t, nb_t), bt=bt, qo=q_off: run_attn(
                        q,
                        pool=pool,
                        pages=pages,
                        sparse=sp,
                        block_tokens=bt,
                        is_causal=True,
                        query_offset_scalar=qo,
                        backend=make_be(cfg),
                    )
                )
            else:
                base = torch.arange(max_blocks, dtype=torch.int32, device=dev)
                bt_t = (
                    (
                        (
                            base[None, :]
                            + (torch.arange(seq_q, dtype=torch.int32, device=dev) * 2)[:, None]
                        )
                        % total_blks
                    )
                    .view(1, seq_q, 1, max_blocks)
                    .expand(1, seq_q, KV_HEADS, max_blocks)
                    .contiguous()
                )
                nb_t = torch.full((1, seq_q), max_blocks, dtype=torch.int32, device=dev)
                workloads.append(
                    lambda cfg, q=q, sp=(bt_t, nb_t), bt=bt: run_attn(
                        q,
                        pool=pool,
                        pages=pages,
                        sparse=sp,
                        block_tokens=bt,
                        backend=make_be(cfg),
                    )
                )

        def _spills(_s: str, cfg: BlockConfig) -> int:
            # Shared 2048/4096 always launch bitonic; 8192 + per-query 2600 launch when pad >= 8192.
            probes = workloads if cfg.block_size >= 8192 else workloads[:2]
            return all_launched_spills(
                target,
                [lambda fn=fn: fn(cfg) for fn in probes],
                kernels=(trellis_kernels.trellis_kv_sparse_block_union_kernel,),
            )

        return StageHarness(runners=lambda _s: workloads, spills=_spills)

    return register_fixed_stage(
        stage_id="trellis_kv.sparse_union",
        backends=backends,
        description=f"Tune {vendor_name} sparse_union bitonic pad and warp ceiling.",
        tuning=tuning,
        stage_field="sparse_union",
        prepare=prepare_fixed_field(
            tuning=tuning,
            make_backend=make_backend,
            stage_field="sparse_union",
            build_harness=_build,
        ),
        use_cuda_graph=True,
        cold_l2=True,
    )


def register_fused_tail_threshold_stage(
    *,
    backends: tuple[str, ...],
    vendor_name: str,
    tuning: ModuleType,
    make_backend: Callable[[Any], TrellisKVBackend],
) -> StageDefinition[int, bool]:
    """Register V2 ``trellis_kv.fused_tail_max_cap`` crossover DispatchThreshold stage."""

    def _prepare(dev: torch.device, target: AcceleratorTarget) -> StageHarness[int, bool]:
        prod = resolve_prod_tuning(tuning.resolve_arch_tuning, target)
        pool = make_pool(dev, 128, 32)
        pool_256 = make_pool(dev, 256, 32)
        pages = (
            torch.arange(32, dtype=torch.int32, device=dev).unsqueeze(0),
            torch.tensor([32], dtype=torch.int32, device=dev),
        )

        @cache
        def _make_be(limit: int) -> TrellisKVBackend:
            return make_backend(replace(prod, fused_tail_max_cap=DispatchThreshold(limit=limit)))

        def runners(cap: int) -> list[Callable[[bool], torch.Tensor]]:
            out: list[Callable[[bool], torch.Tensor]] = []
            for d, p in ((128, pool), (256, pool_256)):
                for seq_q in (1, 4, 8):
                    gen = torch.Generator(device=dev).manual_seed(640 + d + seq_q * 11 + cap)
                    q = torch.randn(
                        (1, seq_q, KV_HEADS * 8, d), generator=gen, device=dev, dtype=torch.bfloat16
                    )
                    tk = torch.randn(
                        (1, cap, KV_HEADS, d), generator=gen, device=dev, dtype=torch.bfloat16
                    )
                    tv = torch.randn(
                        (1, cap, KV_HEADS, d), generator=gen, device=dev, dtype=torch.bfloat16
                    )
                    tl = torch.tensor([cap], dtype=torch.int32, device=dev)
                    out.append(
                        lambda on, q=q, p=p, tail=(tk, tv, tl), c=cap: run_attn(
                            q,
                            pool=p,
                            pages=pages,
                            tail=tail,
                            backend=_make_be(c if on else 0),
                        )
                    )
            return out

        @cache
        def _spill_probes(cap: int) -> tuple[Callable[[], torch.Tensor], ...]:
            probes: list[Callable[[], torch.Tensor]] = []
            for d, p in ((128, pool), (256, pool_256)):
                gen = torch.Generator(device=dev).manual_seed(640 + d + 11 + cap)
                q = torch.randn(
                    (1, 1, KV_HEADS * 8, d), generator=gen, device=dev, dtype=torch.bfloat16
                )
                tk = torch.randn(
                    (1, cap, KV_HEADS, d), generator=gen, device=dev, dtype=torch.bfloat16
                )
                tv = torch.randn(
                    (1, cap, KV_HEADS, d), generator=gen, device=dev, dtype=torch.bfloat16
                )
                tl = torch.tensor([cap], dtype=torch.int32, device=dev)
                probes.append(
                    lambda q=q, p=p, tail=(tk, tv, tl), c=cap: run_attn(
                        q,
                        pool=p,
                        pages=pages,
                        tail=tail,
                        backend=_make_be(c),
                    )
                )
            return tuple(probes)

        def spills(cap: int, enabled: bool) -> int:
            if not enabled:
                return 0
            return all_launched_spills(
                target,
                _spill_probes(cap),
                kernels=(trellis_kernels.trellis_kv_split_reduce_unrotate_kernel,),
            )

        return StageHarness(runners=runners, spills=spills)

    return register_threshold_stage(
        stage_id="trellis_kv.fused_tail_max_cap",
        backends=backends,
        description=(
            f"Tune {vendor_name} fused_tail_max_cap crossover between 1-D fused tail in reduce "
            "and separate 2-D FlashAttention live-tail."
        ),
        tuning=tuning,
        stage_field="fused_tail_max_cap",
        prepare=_prepare,
        min_probe=4,
        max_probe=512,
        enable_reason="fuse live tail inside Split-KV reduce",
        disable_reason="launch separate FlashAttention live-tail kernel",
        use_cuda_graph=True,
        cold_l2=True,
    )


def make_encoder_runner[CfgT](
    dev: torch.device,
    *,
    num_pages: int,
    d: int,
    bpw: int,
    seed_base: int,
    make_be: Callable[[CfgT], TrellisKVBackend],
    freeze_fn: Callable[..., object] | None = None,
) -> Callable[[CfgT], torch.Tensor]:
    """Build a deterministic Viterbi page-encoder benchmark runner for ``(num_pages, d, bpw)``."""
    gen = torch.Generator(device=dev).manual_seed(seed_base + num_pages + d + bpw)
    k = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
    v = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
    pids = torch.arange(num_pages, dtype=torch.int32, device=dev)
    pool = TrellisKVPagePool.empty(
        num_pages, 2, d, page_tokens=64, key_bpw=bpw, value_bpw=bpw, device=dev
    )

    def _run(cfg: CfgT) -> torch.Tensor:
        fn = freeze_trellis_kv_pages_dispatch if freeze_fn is None else freeze_fn
        fn(
            k,
            v,
            pids,
            pool.key_bitstreams,
            pool.key_scale,
            pool.value_bitstreams,
            pool.value_scale,
            key_bpw=bpw,
            value_bpw=bpw,
            backend=make_be(cfg),
        )
        return pool.key_bitstreams

    return _run


__all__ = [
    "FROZEN_BPWS",
    "FROZEN_CALIB_K",
    "FROZEN_PAGE_COUNTS",
    "KV_HEADS",
    "TAIL_CALIB_K",
    "TAIL_LENS",
    "make_encoder_runner",
    "make_pool",
    "make_q",
    "prepare_frozen_wave_stage",
    "prepare_tail_wave_stage",
    "register_frozen_wave_stages",
    "register_fused_tail_threshold_stage",
    "register_reduce_stage",
    "register_sparse_union_stage",
    "register_tail_wave_stages",
    "run_attn",
]
