"""Cold-DRAM ``--cudagraph`` benchmarks for M=1..16 decode & speculative verify ops (#543, #579)."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from lib.microbench import (
    MIB,
    bench_cuda_pool_us,
    capture_triton_launches,
    cold_pool_size,
    effective_bandwidth_gbs,
    format_launch_summary,
    last_level_cache_bytes,
    require_cuda_device,
    stabilize_gpu_clocks,
)

from piper_kernels.attention import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    trellis_attention,
)
from piper_kernels.ops import (
    Activation,
    MoERouterScoring,
    Norm,
    causal_conv1d,
    gated_delta_net,
    hc_prepare,
    linear,
    linear_projections,
    moe_ffn,
    moe_router,
    norm,
    prepare_input,
    stream_step,
)
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor


@dataclass(frozen=True, slots=True)
class _BenchConfig:
    device: torch.device
    tokens: int
    cudagraph: bool
    cold: bool
    cache_mult: float
    iters: int
    llc_bytes: int
    moe_overlap: float = 0.0

    @property
    def target_pool_bytes(self) -> int:
        return int(self.llc_bytes * self.cache_mult) if self.cold else 0

    @property
    def mode_label(self) -> str:
        return f"{'cudagraph' if self.cudagraph else 'eager'}, {'cold' if self.cold else 'warm'}"

    def pool_size(
        self,
        bytes_per_slot: int,
        *,
        min_cold: int = 1,
        max_cold: int | None = None,
        warm_pool: int = 16,
    ) -> int:
        if not self.cold:
            return warm_pool
        return cold_pool_size(
            bytes_per_slot,
            self.target_pool_bytes,
            min_pool=min_cold,
            max_pool=max_cold,
        )

    def print_banner(self, title: str, *, extra: str = "") -> None:
        print(
            f"\n=== {title} M={self.tokens} ({self.mode_label}{extra}, "
            f"LLC={self.llc_bytes // MIB} MiB, target_pool={self.target_pool_bytes // MIB} MiB, "
            f"{torch.cuda.get_device_name(self.device)}) ==="
        )


def _measure_pools(
    cfg: _BenchConfig,
    *pools: Sequence[Callable[[], object]],
    warmup_passes: int = 4,
    passes: int | None = None,
) -> list[tuple[float, list[str]]]:
    """Warm up, capture Triton kernel launches, stabilize clocks, and time each callable pool."""
    run_passes = cfg.iters if passes is None else passes
    with torch.inference_mode():
        for pool in pools:
            pool[0]()
        torch.cuda.synchronize()
        launches: list[list[str]] = []
        for pool in pools:
            with capture_triton_launches() as launched:
                pool[0]()
                torch.cuda.synchronize()
            launches.append(launched)
        stabilize_gpu_clocks(cfg.device)
        latencies = [
            bench_cuda_pool_us(
                pool,
                warmup_passes=warmup_passes,
                passes=run_passes,
                cudagraph=cfg.cudagraph,
            )
            for pool in pools
        ]
    return list(zip(latencies, launches, strict=True))


@dataclass(frozen=True, slots=True)
class _RouterCase:
    label: str
    num_experts: int
    hidden_size: int
    top_k: int
    x_dtype: torch.dtype
    w_dtype: torch.dtype
    scoring: MoERouterScoring = "softmax"
    has_bias: bool = False
    has_corr: bool = False
    num_shared: int = 0
    has_shared_gate: bool = False


_ROUTER_CASES: tuple[_RouterCase, ...] = (
    _RouterCase(
        "E256 H2048 k8 bf16 + 1sg (Qwen4)",
        256,
        2048,
        8,
        torch.bfloat16,
        torch.bfloat16,
        num_shared=1,
        has_shared_gate=True,
    ),
    _RouterCase(
        "E256 H2048 k8 fp32w + 1sg (Qwen4)",
        256,
        2048,
        8,
        torch.bfloat16,
        torch.float32,
        num_shared=1,
        has_shared_gate=True,
    ),
    _RouterCase(
        "E256 H2048 k8 bf16 routed-only",
        256,
        2048,
        8,
        torch.bfloat16,
        torch.bfloat16,
    ),
    _RouterCase(
        "E128 H2048 k8 bf16 (Qwen3-MoE)",
        128,
        2048,
        8,
        torch.bfloat16,
        torch.bfloat16,
    ),
    _RouterCase(
        "E256 H4096 k8 bf16 + 1sg",
        256,
        4096,
        8,
        torch.bfloat16,
        torch.bfloat16,
        num_shared=1,
        has_shared_gate=True,
    ),
    _RouterCase(
        "E256 H7168 k8 bf16 sig+corr (DS-V3)",
        256,
        7168,
        8,
        torch.bfloat16,
        torch.bfloat16,
        scoring="sigmoid",
        has_corr=True,
    ),
    _RouterCase(
        "E512 H2048 k10 bf16 + 1sg",
        512,
        2048,
        10,
        torch.bfloat16,
        torch.bfloat16,
        num_shared=1,
        has_shared_gate=True,
    ),
    _RouterCase(
        "E160 H2048 k6 bf16 non-pow2",
        160,
        2048,
        6,
        torch.bfloat16,
        torch.bfloat16,
        has_bias=True,
    ),
)


def _make_router_call(
    x: torch.Tensor,
    w: torch.Tensor,
    sw: torch.Tensor | None,
    bias: torch.Tensor | None,
    corr: torch.Tensor | None,
    case: _RouterCase,
    *,
    prepare_for: torch.Tensor | None = None,
    unfused_prepare_for: torch.Tensor | None = None,
) -> Callable[[], object]:
    num_shared = case.num_shared if case.num_shared > 0 else None
    if unfused_prepare_for is not None:
        return lambda: (
            moe_router(
                x,
                w,
                top_k=case.top_k,
                bias=bias,
                scoring=case.scoring,
                renormalize=True,
                correction_bias=corr,
                num_shared_experts=num_shared,
                shared_gate_weight=sw,
            ),
            prepare_input(x, unfused_prepare_for),
        )
    return lambda: moe_router(
        x,
        w,
        top_k=case.top_k,
        bias=bias,
        scoring=case.scoring,
        renormalize=True,
        correction_bias=corr,
        num_shared_experts=num_shared,
        shared_gate_weight=sw,
        prepare_for=prepare_for,
    )


def _bench_moe_router(cfg: _BenchConfig, *, with_prepare_for: bool = False) -> None:
    device = cfg.device
    tokens = cfg.tokens
    cold = cfg.cold
    tag = "moe_router + prepare_for" if with_prepare_for else "moe_router"
    cfg.print_banner(tag)
    if with_prepare_for:
        print(
            f"{'Workload':44s} {'Pool':>4s} {'Unfused':>8s} {'Fused':>8s} {'Speedup':>8s}  "
            f"{'Fused launched kernels'}"
        )
    else:
        print(
            f"{'Workload':44s} {'Pool':>4s} {'Bytes/call':>10s} "
            f"{'us':>8s} {'GB/s':>8s}  {'Launched kernels'}"
        )

    for case in _ROUTER_CASES:
        sg_rows = case.num_shared if case.has_shared_gate else 0
        w_bytes = (case.num_experts + sg_rows) * case.hidden_size * case.w_dtype.itemsize
        x_bytes = tokens * case.hidden_size * case.x_dtype.itemsize
        extra_bytes = (case.num_experts * 4 if case.has_bias else 0) + (
            case.num_experts * 4 if case.has_corr else 0
        )
        out_bytes = tokens * (case.top_k + case.num_shared) * 8
        total_bytes = w_bytes + x_bytes + extra_bytes + out_bytes
        pool_size = cfg.pool_size(w_bytes, min_cold=1, warm_pool=16)
        alloc_count = pool_size if cold else 1
        scale = case.hidden_size**-0.5

        x = torch.randn(tokens, case.hidden_size, device=device, dtype=case.x_dtype)
        w_pool = [
            torch.randn(case.num_experts, case.hidden_size, device=device, dtype=case.w_dtype)
            * scale
            for _ in range(alloc_count)
        ]
        sw_pool = (
            [
                torch.randn(sg_rows, case.hidden_size, device=device, dtype=case.w_dtype) * scale
                for _ in range(alloc_count)
            ]
            if case.has_shared_gate
            else None
        )
        bias = (
            torch.randn(case.num_experts, device=device, dtype=torch.float32) * 0.1
            if case.has_bias
            else None
        )
        corr = (
            torch.randn(case.num_experts, device=device, dtype=torch.float32) * 0.1
            if case.has_corr
            else None
        )
        prep_weight = (
            ConvRotInt8Tensor.from_hp(
                torch.randn(1, 256, case.hidden_size, device=device, dtype=case.x_dtype) * 0.05,
                group_size=256,
            )
            if with_prepare_for
            else None
        )

        fns = [
            _make_router_call(
                x,
                w_pool[idx if cold else 0],
                None if sw_pool is None else sw_pool[idx if cold else 0],
                bias,
                corr,
                case,
                prepare_for=prep_weight,
            )
            for idx in range(pool_size)
        ]

        if with_prepare_for and prep_weight is not None:
            unfused_fns = [
                _make_router_call(
                    x,
                    w_pool[idx if cold else 0],
                    None if sw_pool is None else sw_pool[idx if cold else 0],
                    bias,
                    corr,
                    case,
                    unfused_prepare_for=prep_weight,
                )
                for idx in range(pool_size)
            ]
            (us, launched), (us_unfused, _) = _measure_pools(cfg, fns, unfused_fns)
            print(
                f"{case.label:44s} {pool_size:4d} {us_unfused:8.2f} {us:8.2f} "
                f"{us_unfused / us:7.2f}x  {format_launch_summary(launched)}"
            )
            del unfused_fns
        else:
            [(us, launched)] = _measure_pools(cfg, fns)
            bw_gbs = effective_bandwidth_gbs(total_bytes, us)
            print(
                f"{case.label:44s} {pool_size:4d} {total_bytes / MIB:8.2f}MB "
                f"{us:8.2f} {bw_gbs:8.1f}  {format_launch_summary(launched)}"
            )
        del w_pool, sw_pool, fns, prep_weight


_SWIGLU = Activation.swiglu()
_RELU2_SOFTCAP = Activation.relu2(input_softcap=16.0)


@dataclass(frozen=True, slots=True)
class _MoeTrellisCase:
    label: str
    hidden_size: int
    inter_size: int
    top_k: int
    routed_bpbs: tuple[int, ...]
    shared_bpb: int
    block_size: int = 256
    prepared: bool = True
    activation: Activation = _SWIGLU


_QWEN4_ROUTED_BPBS: tuple[int, ...] = (80, 96, 112, 128, 144, 160, 176)

_MOE_TRELLIS_CASES: tuple[_MoeTrellisCase, ...] = (
    _MoeTrellisCase("var_qwen4 H2048 I512 k9 (8+1sh)", 2048, 512, 9, _QWEN4_ROUTED_BPBS, 192),
    _MoeTrellisCase(
        "var_qwen4 H2048 I512 k9 full (prep+moe)",
        2048,
        512,
        9,
        _QWEN4_ROUTED_BPBS,
        192,
        prepared=False,
    ),
    _MoeTrellisCase("var_qwen4 H2048 I512 k8 routed", 2048, 512, 8, _QWEN4_ROUTED_BPBS, 192),
    _MoeTrellisCase("var_qwen4 H2048 I512 k6", 2048, 512, 6, _QWEN4_ROUTED_BPBS, 192),
    _MoeTrellisCase("var_qwen4 H2048 I256 k9 (TP=2)", 2048, 256, 9, _QWEN4_ROUTED_BPBS, 192),
    _MoeTrellisCase(
        "var_qwen4 H2048 I256 k9 full (TP=2)",
        2048,
        256,
        9,
        _QWEN4_ROUTED_BPBS,
        192,
        prepared=False,
    ),
    _MoeTrellisCase("unif4 H2048 I512 k9 (128B)", 2048, 512, 9, (128,), 128),
    _MoeTrellisCase("unif6 H2048 I512 k9 (192B)", 2048, 512, 9, (192,), 192),
    _MoeTrellisCase(
        "var_latent H768 I512 k10 relu2+sc",
        768,
        512,
        10,
        _QWEN4_ROUTED_BPBS,
        192,
        activation=_RELU2_SOFTCAP,
    ),
    _MoeTrellisCase(
        "var_latent H768 I2048 k10 relu2+sc",
        768,
        2048,
        10,
        _QWEN4_ROUTED_BPBS,
        192,
        activation=_RELU2_SOFTCAP,
    ),
    _MoeTrellisCase(
        "var_wide H2048 I512 k8 relu2+sc",
        2048,
        512,
        8,
        _QWEN4_ROUTED_BPBS,
        192,
        activation=_RELU2_SOFTCAP,
    ),
)


def _make_cold_trellis_3d(
    n_routed: int,
    n_shared: int,
    out_features: int,
    in_features: int,
    *,
    routed_bpbs: tuple[int, ...],
    shared_bpb: int,
    block_size: int,
    device: torch.device,
    seed: int,
) -> tuple[ConvRotTrellisTensor, int, int]:
    """Construct synthetic cold-DRAM variable-row 3-D ``ConvRotTrellisTensor`` weights."""
    blocks = in_features // block_size
    num_slots = n_routed + n_shared
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx_r = torch.randint(0, len(routed_bpbs), (n_routed, out_features), generator=gen)
    bpb_r = torch.tensor(routed_bpbs, dtype=torch.int64)[idx_r]
    bpb_s = torch.full((n_shared, out_features), shared_bpb, dtype=torch.int64)
    row_bpb = torch.cat((bpb_r, bpb_s), dim=0)
    row_offsets = torch.zeros((num_slots, out_features + 1), dtype=torch.int32)
    row_offsets[:, 1:] = torch.cumsum(row_bpb, dim=1).to(torch.int32)
    slot_sizes = row_offsets[:, -1].to(torch.int64) * blocks
    slot_offsets = torch.zeros(num_slots, dtype=torch.int64)
    slot_offsets[1:] = torch.cumsum(slot_sizes[:-1], dim=0)
    bitstreams = torch.randint(
        0, 256, (int(slot_sizes.sum().item()),), dtype=torch.uint8, device=device
    )
    block_scales = torch.randint(
        1, 200, (num_slots, out_features, blocks), dtype=torch.uint8, device=device
    )
    scale = torch.full((num_slots, out_features, 1), 0.01, dtype=torch.float32, device=device)
    weight = ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        row_offsets.to(device),
        slot_offsets=slot_offsets.to(device),
        block_size=block_size,
        group_size=block_size,
        logical_dtype=torch.bfloat16,
    )
    meta_bytes = out_features * blocks + out_features * 4 + (out_features + 1) * 4
    routed_bytes = int(slot_sizes[:n_routed].float().mean().item()) + meta_bytes
    shared_bytes = int(slot_sizes[n_routed:].float().mean().item()) + meta_bytes
    return weight, routed_bytes, shared_bytes


def _make_moe_id_set(
    tokens: int,
    routed_k: int,
    *,
    base_routed: int,
    n_routed: int,
    shared_slot: int | None,
    overlap: float,
) -> list[list[int]]:
    """Build deterministic disjoint (``overlap=0``) or MTP-correlated routed expert IDs."""
    step = max(0, routed_k - int(routed_k * overlap))
    rows: list[list[int]] = []
    for t in range(tokens):
        row = [(base_routed + t * step + j) % n_routed for j in range(routed_k)]
        if shared_slot is not None:
            row.append(shared_slot)
        rows.append(row)
    return rows


def _bench_moe_trellis(cfg: _BenchConfig) -> None:
    device = cfg.device
    tokens = cfg.tokens
    cold = cfg.cold
    moe_overlap = cfg.moe_overlap
    ov_str = f", overlap={moe_overlap:.0%}" if (tokens > 1 and moe_overlap > 0.0) else ""
    cfg.print_banner("moe_ffn Trellis", extra=ov_str)
    print(
        f"{'Workload':44s} {'Sets':>4s} {'Bytes/call':>10s} "
        f"{'us':>8s} {'GB/s':>8s}  {'Launched kernels'}"
    )

    for idx, case in enumerate(_MOE_TRELLIS_CASES):
        has_shared = case.top_k == 9
        routed_k = 8 if has_shared else case.top_k
        step = max(0, routed_k - int(routed_k * moe_overlap))
        unique_routed = routed_k + max(0, tokens - 1) * step
        avg_bpb = sum(case.routed_bpbs) / len(case.routed_bpbs)
        up_out = 2 * case.inter_size if case.activation.is_gated else case.inter_size
        est_call_bytes = int(
            (unique_routed + (1 if has_shared else 0))
            * (up_out * case.hidden_size + case.hidden_size * case.inter_size)
            * (avg_bpb / case.block_size)
        )
        min_sets = 16 if tokens == 1 else 6
        n_sets = cfg.pool_size(est_call_bytes, min_cold=min_sets, warm_pool=16)
        n_routed = max(unique_routed, n_sets * unique_routed)
        n_shared = n_sets if has_shared else 1

        w_up, up_r, up_s = _make_cold_trellis_3d(
            n_routed,
            n_shared,
            up_out,
            case.hidden_size,
            routed_bpbs=case.routed_bpbs,
            shared_bpb=case.shared_bpb,
            block_size=case.block_size,
            device=device,
            seed=100 + idx,
        )
        w_dn, dn_r, dn_s = _make_cold_trellis_3d(
            n_routed,
            n_shared,
            case.hidden_size,
            case.inter_size,
            routed_bpbs=case.routed_bpbs,
            shared_bpb=case.shared_bpb,
            block_size=case.block_size,
            device=device,
            seed=200 + idx,
        )
        x = torch.randn(tokens, case.hidden_size, device=device, dtype=torch.bfloat16) * 0.25
        prep = prepare_input(x, w_up) if case.prepared else None
        inp = prep if prep is not None else x
        out = torch.empty_like(x)
        wts = torch.full(
            (tokens, case.top_k), 1.0 / case.top_k, device=device, dtype=torch.bfloat16
        )
        id_sets = [
            torch.tensor(
                _make_moe_id_set(
                    tokens,
                    routed_k,
                    base_routed=(s if cold else 0) * unique_routed,
                    n_routed=n_routed,
                    shared_slot=(n_routed + (s if cold else 0)) if has_shared else None,
                    overlap=moe_overlap,
                ),
                device=device,
                dtype=torch.int32,
            )
            for s in range(n_sets)
        ]
        act = case.activation
        fns: list[Callable[[], object]] = [
            (
                lambda inp=inp, w_up=w_up, w_dn=w_dn, ids=ids, wts=wts, out=out, act=act: moe_ffn(
                    inp, w_up, w_dn, ids, wts, out=out, activation=act
                )
            )
            for ids in id_sets
        ]
        total_bytes = unique_routed * (up_r + dn_r) + ((up_s + dn_s) if has_shared else 0)

        [(us, launched)] = _measure_pools(cfg, fns)
        bw_gbs = effective_bandwidth_gbs(total_bytes, us)
        print(
            f"{case.label:44s} {n_sets:4d} {total_bytes / MIB:8.2f}MB "
            f"{us:8.2f} {bw_gbs:8.1f}  {format_launch_summary(launched)}"
        )
        del w_up, w_dn, fns, id_sets


@dataclass(frozen=True, slots=True)
class _PrepareInputCase:
    label: str
    rows: int
    width: int
    group_size: int = 256
    has_residual: bool = False
    has_norm: bool = False
    has_norm_out: bool = False
    group_dim: int | None = None
    gate_type: str | None = None


_PREPARE_INPUT_CASES: tuple[_PrepareInputCase, ...] = (
    _PrepareInputCase("plain K=512 M=9 (MoE down)", 9, 512),
    _PrepareInputCase("plain K=2048 M=1", 1, 2048),
    _PrepareInputCase("plain K=4096 M=1", 1, 4096),
    _PrepareInputCase(
        "res+norm+nout K=2048 M=1 (Qwen4 80x/tok)",
        1,
        2048,
        has_residual=True,
        has_norm=True,
        has_norm_out=True,
    ),
    _PrepareInputCase(
        "norm+nout K=2048 M=1",
        1,
        2048,
        has_norm=True,
        has_norm_out=True,
    ),
    _PrepareInputCase(
        "res+norm+nout K=4096 M=1",
        1,
        4096,
        has_residual=True,
        has_norm=True,
        has_norm_out=True,
    ),
    _PrepareInputCase(
        "grp32x128 norm+silu K=4096 M=1 (GDN)",
        1,
        4096,
        has_norm=True,
        group_dim=128,
        gate_type="silu",
    ),
    _PrepareInputCase(
        "input_gate sig K=4096 M=1 (attn out)",
        1,
        4096,
        gate_type="sigmoid",
    ),
)


def _bench_prepare_input(cfg: _BenchConfig) -> None:
    device = cfg.device
    tokens = cfg.tokens
    cfg.print_banner("prepare_input decode")
    print(
        f"{'Workload':44s} {'Pool':>4s} {'Bytes/call':>10s} "
        f"{'us':>8s} {'GB/s':>8s}  {'Launched kernels'}"
    )

    for case in _PREPARE_INPUT_CASES:
        rows = case.rows * tokens
        label = case.label.replace(f"M={case.rows}", f"M={rows}", 1)
        w = ConvRotInt8Tensor.from_quantized(
            torch.zeros(64, case.width, device=device, dtype=torch.int8),
            torch.ones(64, device=device, dtype=torch.float32),
            group_size=case.group_size,
            logical_dtype=torch.bfloat16,
        )
        elem_bytes = 2
        bytes_per_call = (
            rows * case.width * elem_bytes  # x read
            + rows * case.width  # q_out write
            + rows * 4  # scale write
            + (2 * rows * case.width * elem_bytes if case.has_residual else 0)
            + (case.width * elem_bytes if case.has_norm else 0)
            + (rows * case.width * elem_bytes if case.has_norm_out else 0)
            + (rows * case.width * elem_bytes if case.gate_type is not None else 0)
        )
        pool_len = cfg.pool_size(bytes_per_call, min_cold=32, max_cold=256, warm_pool=32)
        x_shape = (
            (rows, case.width // case.group_dim, case.group_dim)
            if case.group_dim is not None
            else (rows, case.width)
        )
        nw_shape = (
            (case.width // case.group_dim, case.group_dim)
            if case.group_dim is not None
            else (case.width,)
        )

        fns: list[Callable[[], object]] = []
        for _ in range(pool_len):
            x = torch.randn(x_shape, device=device, dtype=torch.bfloat16) * 0.25
            res = torch.randn_like(x) if case.has_residual else None
            nw = (
                torch.ones(nw_shape, device=device, dtype=torch.bfloat16) if case.has_norm else None
            )
            gate = torch.randn_like(x) if case.gate_type is not None else None
            nout = torch.empty_like(x) if case.has_norm_out else None
            kw: dict[str, Any] = {}
            if res is not None:
                kw["residual"] = res
            if nw is not None:
                base_norm = Norm.rms(nw, eps=1e-6)
                kw["norm"] = (
                    base_norm
                    if gate is None
                    else base_norm.gated(
                        gate,
                        gate_type="sigmoid" if case.gate_type == "sigmoid" else "silu",
                    )
                )
            elif gate is not None:
                kw["input_gate"] = gate
                kw["input_gate_type"] = case.gate_type
            if nout is not None:
                kw["norm_out"] = nout
            fns.append(lambda x=x, w=w, kw=kw: prepare_input(x, w, **kw))

        [(us, launched)] = _measure_pools(cfg, fns)
        bw_gbs = effective_bandwidth_gbs(bytes_per_call, us)
        print(
            f"{label:44s} {pool_len:4d} {bytes_per_call / 1024:8.1f}KB "
            f"{us:8.2f} {bw_gbs:8.1f}  {format_launch_summary(launched)}"
        )


@dataclass(frozen=True, slots=True)
class _LinearTrellisCase:
    label: str
    out_features: tuple[int, ...]
    in_features: int
    bpbs: tuple[int, ...] = (64, 128, 128, 128, 128, 128, 192, 192)
    rows: int = 1
    block_size: int = 256
    with_norm: bool = False


_LINEAR_TRELLIS_CASES: tuple[_LinearTrellisCase, ...] = (
    _LinearTrellisCase("prepared var 256x8192 (HC tiny-N)", (256,), 8192),
    _LinearTrellisCase("prepared var 512x8192", (512,), 8192),
    _LinearTrellisCase("prepared var 256x4096", (256,), 4096),
    _LinearTrellisCase("prepared var 512x4096", (512,), 4096),
    _LinearTrellisCase("prepared var 1024x4096", (1024,), 4096),
    _LinearTrellisCase("prepared var 2048x4096 (o_proj/out)", (2048,), 4096),
    _LinearTrellisCase("prepared unif4 2048x4096", (2048,), 4096, bpbs=(128,)),
    _LinearTrellisCase("prepared var 4096x4096", (4096,), 4096),
    _LinearTrellisCase("prepared var 2048x8192", (2048,), 8192),
    _LinearTrellisCase("prepared var 2048x2048", (2048,), 2048),
    _LinearTrellisCase("prepared var 4096x2048", (4096,), 2048),
    _LinearTrellisCase("prepared var 6144x2048", (6144,), 2048),
    _LinearTrellisCase("prepared var 8192x2048", (8192,), 2048),
    _LinearTrellisCase("prepared var 12288x2048", (12288,), 2048),
    _LinearTrellisCase("prepared var 16384x2048", (16384,), 2048),
    _LinearTrellisCase("prepared var 248320x2048 (lm_head)", (248320,), 2048),
    _LinearTrellisCase("proj var QSA QKV [4096,512,512]x2048", (4096, 512, 512), 2048),
    _LinearTrellisCase("proj var GDN in [4096,4096,2048]x2048", (4096, 4096, 2048), 2048),
    _LinearTrellisCase("proj var QKV+g [4096,4096,512,512]x2048", (4096, 4096, 512, 512), 2048),
    _LinearTrellisCase("proj var Dual [2048,2048]x4096", (2048, 2048), 4096),
    _LinearTrellisCase("norm+lin var 2048x4096 (o_proj/out)", (2048,), 4096, with_norm=True),
    _LinearTrellisCase(
        "norm+proj var QSA QKV [4096,512,512]x2048", (4096, 512, 512), 2048, with_norm=True
    ),
    _LinearTrellisCase(
        "norm+proj var GDN in [4096,4096,2048]x2048", (4096, 4096, 2048), 2048, with_norm=True
    ),
)


def _make_cold_trellis_2d(
    out_features: int,
    in_features: int,
    *,
    bpbs: tuple[int, ...],
    block_size: int,
    device: torch.device,
    seed: int,
) -> tuple[ConvRotTrellisTensor, int]:
    """Construct one synthetic cold-DRAM 2-D ``ConvRotTrellisTensor`` weight."""
    bpr = in_features // block_size
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bpbs_t = torch.tensor(bpbs, dtype=torch.int32)
    row_widths = bpbs_t[torch.arange(out_features, dtype=torch.int64) % len(bpbs)]
    row_offsets = torch.zeros(out_features + 1, dtype=torch.int32)
    row_offsets[1:] = torch.cumsum(row_widths, dim=0)
    total_bs_bytes = int(row_offsets[-1].item()) * bpr
    bitstreams = torch.randint(0, 256, (total_bs_bytes,), generator=gen, dtype=torch.uint8).to(
        device
    )
    block_scales = torch.randint(8, 120, (out_features, bpr), generator=gen, dtype=torch.uint8).to(
        device
    )
    scale = (torch.rand((out_features, 1), generator=gen, dtype=torch.float32) * 0.002 + 0.0005).to(
        device
    )
    weight = ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        row_offsets.to(device),
        block_size=block_size,
        group_size=block_size,
        logical_dtype=torch.bfloat16,
    )
    total_bytes = (
        total_bs_bytes + block_scales.numel() + scale.numel() * 4 + row_offsets.numel() * 4
    )
    return weight, total_bytes


def _bench_linear_trellis(cfg: _BenchConfig) -> None:
    device = cfg.device
    tokens = cfg.tokens
    cold = cfg.cold
    cfg.print_banner("linear_trellis")
    print(
        f"{'Workload':44s} {'Pool':>4s} {'Bytes/call':>10s} "
        f"{'us':>8s} {'GB/s':>8s}  {'Launched kernels'}"
    )

    for idx, case in enumerate(_LINEAR_TRELLIS_CASES):
        ws0: list[ConvRotTrellisTensor] = []
        total_bytes = 0
        for p_idx, n_out in enumerate(case.out_features):
            w, nb = _make_cold_trellis_2d(
                n_out,
                case.in_features,
                bpbs=case.bpbs,
                block_size=case.block_size,
                device=device,
                seed=100 + idx * 16 + p_idx,
            )
            ws0.append(w)
            total_bytes += nb
        pool_size = cfg.pool_size(total_bytes, min_cold=2, warm_pool=16)
        alloc_count = pool_size if cold else 1
        w_pool = [ws0] + [
            [
                _make_cold_trellis_2d(
                    n_out,
                    case.in_features,
                    bpbs=case.bpbs,
                    block_size=case.block_size,
                    device=device,
                    seed=10000 + idx * 1000 + s * 16 + p_idx,
                )[0]
                for p_idx, n_out in enumerate(case.out_features)
            ]
            for s in range(1, alloc_count)
        ]

        rows = case.rows * tokens
        x = torch.randn((rows, case.in_features), device=device, dtype=torch.bfloat16) * 0.25
        nw = (
            torch.randn((case.in_features,), device=device, dtype=torch.bfloat16) * 0.1 + 1.0
            if case.with_norm
            else None
        )
        norm = Norm.rms(nw) if nw is not None else None
        if case.with_norm and len(case.out_features) == 1:
            fns: list[Callable[[], object]] = [
                (
                    lambda inp=x, w=w_pool[s if cold else 0][0], norm_=norm: linear(
                        prepare_input(inp, w, norm=norm_), w
                    )
                )
                for s in range(pool_size)
            ]
        elif len(case.out_features) == 1:
            prep = prepare_input(x, ws0[0])
            fns = [
                (lambda p=prep, w=w_pool[s if cold else 0][0]: linear(p, w))
                for s in range(pool_size)
            ]
        else:
            fns = [
                (
                    lambda inp=x, ws=w_pool[s if cold else 0], norm_=norm: linear_projections(
                        inp, ws, norm=norm_
                    )
                )
                for s in range(pool_size)
            ]

        case_iters = min(cfg.iters, 10) if sum(case.out_features) > 65536 else cfg.iters
        [(us, launched)] = _measure_pools(cfg, fns, passes=case_iters)
        bw_gbs = effective_bandwidth_gbs(total_bytes, us)
        print(
            f"{case.label:44s} {pool_size:4d} {total_bytes / MIB:8.2f}MB "
            f"{us:8.2f} {bw_gbs:8.1f}  {format_launch_summary(launched)}"
        )
        del w_pool, fns


@dataclass(frozen=True, slots=True)
class _GdnConvCase:
    label: str
    batch: int
    seq_len: int
    h_k: int
    h_v: int
    d_k: int
    d_v: int
    kernel_size: int = 4
    ring_size: int = 4
    with_norm: bool = False
    commit: bool = True


_GDN_CONV_CASES: tuple[_GdnConvCase, ...] = (
    _GdnConvCase("Qwen4-35B M=1 16->32 d128 k4", 1, 1, 16, 32, 128, 128, 4, 4, False),
    _GdnConvCase("Qwen4-35B M=1 16->32 d128 k4 +norm", 1, 1, 16, 32, 128, 128, 4, 4, True),
    _GdnConvCase("Qwen4 M=1 16->48 d128 k4", 1, 1, 16, 48, 128, 128, 4, 4, False),
    _GdnConvCase("Qwen4 M=1 16->48 d128 k4 +norm", 1, 1, 16, 48, 128, 128, 4, 4, True),
    _GdnConvCase("Qwen4-35B M=4 16->32 d128 k4 +norm r16", 1, 4, 16, 32, 128, 128, 4, 16, True),
    _GdnConvCase("Qwen4-35B B=4 M=1 16->32 d128 k4 +norm", 4, 1, 16, 32, 128, 128, 4, 4, True),
)


def _gdn_conv_cases_for_tokens(tokens: int) -> tuple[_GdnConvCase, ...]:
    if tokens == 1:
        return _GDN_CONV_CASES
    # Wide power-of-two ring (>= (K - 1) + M) exercises inline race-free multi-token commit.
    commit_ring = max(16, 1 << (3 + tokens - 1).bit_length())
    return (
        _GdnConvCase(
            f"Qwen4-35B M={tokens} 16->32 d128 k4 +norm r{commit_ring}",
            1,
            tokens,
            16,
            32,
            128,
            128,
            4,
            commit_ring,
            True,
        ),
        _GdnConvCase(
            f"Qwen4-35B M={tokens} 16->32 d128 k4 +norm ro",
            1,
            tokens,
            16,
            32,
            128,
            128,
            4,
            4,
            True,
            commit=False,
        ),
        _GdnConvCase(
            f"Qwen4 M={tokens} 16->48 d128 k4 +norm r{commit_ring}",
            1,
            tokens,
            16,
            48,
            128,
            128,
            4,
            commit_ring,
            True,
        ),
        _GdnConvCase(
            f"Qwen4 M={tokens} 16->48 d128 k4 +norm ro",
            1,
            tokens,
            16,
            48,
            128,
            128,
            4,
            4,
            True,
            commit=False,
        ),
    )


@dataclass(frozen=True, slots=True)
class _GdnConvInputs:
    case: _GdnConvCase
    qkv: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    a: torch.Tensor
    beta: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    nw: torch.Tensor | None
    z: torch.Tensor | None
    cpos: torch.Tensor


def _make_gdn_inputs(case: _GdnConvCase, device: torch.device) -> _GdnConvInputs:
    qk_dim = case.h_k * case.d_k
    c_dim = 2 * qk_dim + case.h_v * case.d_v
    qkv = torch.randn((case.batch, case.seq_len, c_dim), device=device, dtype=torch.bfloat16)
    qkv.mul_(0.1)
    return _GdnConvInputs(
        case=case,
        qkv=qkv,
        q=qkv[:, :, :qk_dim].view(case.batch, case.seq_len, case.h_k, case.d_k),
        k=qkv[:, :, qk_dim : 2 * qk_dim].view(case.batch, case.seq_len, case.h_k, case.d_k),
        v=qkv[:, :, 2 * qk_dim :].view(case.batch, case.seq_len, case.h_v, case.d_v),
        a=torch.full(
            (case.batch, case.seq_len, case.h_v), -0.5, device=device, dtype=torch.float32
        ),
        beta=torch.zeros((case.batch, case.seq_len, case.h_v), device=device, dtype=torch.float32),
        a_log=torch.full((case.h_v,), -1.5, device=device, dtype=torch.float32),
        dt_bias=torch.zeros((case.h_v,), device=device, dtype=torch.float32),
        nw=torch.ones((case.d_v,), device=device, dtype=torch.bfloat16) if case.with_norm else None,
        z=(
            torch.randn(
                (case.batch, case.seq_len, case.h_v, case.d_v),
                device=device,
                dtype=torch.bfloat16,
            )
            * 0.25
            if case.with_norm
            else None
        ),
        cpos=torch.full((case.batch,), case.kernel_size - 1, device=device, dtype=torch.int32),
    )


def _make_gdn_unfused_call(
    inp: _GdnConvInputs,
    cw: torch.Tensor,
    cb: torch.Tensor,
    cs: torch.Tensor,
    state: torch.Tensor,
) -> Callable[[], object]:
    case = inp.case
    qk_dim = case.h_k * case.d_k
    gdn_norm = (
        Norm.rms(inp.nw, eps=1e-6).gated(inp.z) if case.with_norm and inp.z is not None else None
    )

    def _call() -> torch.Tensor:
        y = causal_conv1d(
            inp.qkv, cw, cb, conv_state=cs, conv_state_pos=inp.cpos, commit=case.commit
        )
        q = y[:, :, :qk_dim].view(case.batch, case.seq_len, case.h_k, case.d_k)
        k = y[:, :, qk_dim : 2 * qk_dim].view(case.batch, case.seq_len, case.h_k, case.d_k)
        v = y[:, :, 2 * qk_dim :].view(case.batch, case.seq_len, case.h_v, case.d_v)
        return gated_delta_net(
            q,
            k,
            v,
            inp.a,
            inp.beta,
            a_log=inp.a_log,
            dt_bias=inp.dt_bias,
            norm=gdn_norm,
            state=state,
            commit=case.commit,
        )

    return _call


def _make_gdn_fused_call(
    inp: _GdnConvInputs,
    cw: torch.Tensor,
    cb: torch.Tensor,
    cs_ring: torch.Tensor,
    state: torch.Tensor,
) -> Callable[[], object]:
    gdn_norm = (
        Norm.rms(inp.nw, eps=1e-6).gated(inp.z)
        if inp.case.with_norm and inp.z is not None
        else None
    )
    return lambda: gated_delta_net(
        inp.q,
        inp.k,
        inp.v,
        inp.a,
        inp.beta,
        a_log=inp.a_log,
        dt_bias=inp.dt_bias,
        norm=gdn_norm,
        state=state,
        conv_weight=cw,
        conv_bias=cb,
        conv_state=cs_ring,
        conv_state_pos=inp.cpos,
        commit=inp.case.commit,
    )


def _gdn_conv_traffic_bytes(case: _GdnConvCase) -> tuple[int, int]:
    """Return ``(fused_rw_bytes, per_slot_pool_bytes)`` for one GDN+conv decode case."""
    qk_dim = case.h_k * case.d_k
    v_dim = case.h_v * case.d_v
    c_dim = 2 * qk_dim + v_dim
    state_len = case.kernel_size - 1
    state_bytes = case.batch * case.h_v * case.d_k * case.d_v * 4
    state_rw_mult = 2 if case.commit else 1
    conv_rw_rows = state_len + (min(case.seq_len, state_len) if case.commit else 0)
    conv_rw_bytes = case.batch * conv_rw_rows * c_dim * 2
    conv_w_bytes = (c_dim * case.kernel_size + c_dim) * 2
    io_bytes = (
        case.batch * case.seq_len * (c_dim + v_dim + (v_dim if case.with_norm else 0)) * 2
        + (case.d_v * 2 if case.with_norm else 0)
        + (case.batch * case.seq_len * case.h_v * 2 + case.h_v * 2) * 4
    )
    total_bytes = state_rw_mult * state_bytes + conv_rw_bytes + conv_w_bytes + io_bytes
    per_slot_bytes = state_bytes + case.batch * case.ring_size * c_dim * 2 + conv_w_bytes
    return total_bytes, per_slot_bytes


def _bench_gdn_conv(cfg: _BenchConfig) -> None:
    device = cfg.device
    tokens = cfg.tokens
    cold = cfg.cold
    cfg.print_banner("gdn_conv decode")
    print(
        f"{'Workload':44s} {'Pool':>4s} {'Bytes':>8s} "
        f"{'Unf us':>8s} {'Fus us':>8s} {'Spd':>6s} {'GB/s':>7s}  {'Fused kernels'}"
    )

    for case in _gdn_conv_cases_for_tokens(tokens):
        c_dim = 2 * case.h_k * case.d_k + case.h_v * case.d_v
        total_bytes, per_slot_bytes = _gdn_conv_traffic_bytes(case)
        pool_size = cfg.pool_size(per_slot_bytes, min_cold=4, warm_pool=16)
        alloc_count = pool_size if cold else 1
        inp = _make_gdn_inputs(case, device)

        cw_pool = [
            torch.randn((c_dim, case.kernel_size), device=device, dtype=torch.bfloat16) * 0.25
            for _ in range(alloc_count)
        ]
        cb_pool = [
            torch.randn((c_dim,), device=device, dtype=torch.bfloat16) * 0.05
            for _ in range(alloc_count)
        ]
        state_pool = [
            torch.randn(
                (case.batch, case.h_v, case.d_k, case.d_v), device=device, dtype=torch.float32
            )
            * 0.05
            for _ in range(alloc_count)
        ]
        cs_ring_pool = [
            torch.randn((case.batch, case.ring_size, c_dim), device=device, dtype=torch.bfloat16)
            * 0.1
            for _ in range(alloc_count)
        ]

        unfused_fns = [
            _make_gdn_unfused_call(
                inp,
                cw_pool[s if cold else 0],
                cb_pool[s if cold else 0],
                cs_ring_pool[s if cold else 0],
                state_pool[s if cold else 0],
            )
            for s in range(pool_size)
        ]
        fused_fns = [
            _make_gdn_fused_call(
                inp,
                cw_pool[s if cold else 0],
                cb_pool[s if cold else 0],
                cs_ring_pool[s if cold else 0],
                state_pool[s if cold else 0],
            )
            for s in range(pool_size)
        ]

        (unf_us, unf_launched), (fus_us, fus_launched) = _measure_pools(cfg, unfused_fns, fused_fns)
        bw_gbs = effective_bandwidth_gbs(total_bytes, fus_us)
        speedup = unf_us / fus_us
        kernel_summary = f"{format_launch_summary(fus_launched)} (vs {len(unf_launched)}x)"
        print(
            f"{case.label:44s} {pool_size:4d} {total_bytes / MIB:6.2f}MB "
            f"{unf_us:8.2f} {fus_us:8.2f} {speedup:5.2f}x {bw_gbs:7.1f}  {kernel_summary}"
        )
        del cw_pool, cb_pool, state_pool, cs_ring_pool, unfused_fns, fused_fns


@dataclass(frozen=True, slots=True)
class _TrellisDecodeEpilogueCase:
    label: str
    batch: int = 1
    seq_q: int = 1
    q_heads: int = 16
    kv_heads: int = 2
    head_dim: int = 256
    out_features: int = 2048
    num_blocks: int = 512
    tail_len: int = 8
    group_size: int = 256
    gate_scalar: bool = False


_TRELLIS_DECODE_CASES: tuple[_TrellisDecodeEpilogueCase, ...] = (
    _TrellisDecodeEpilogueCase("QSA H16/2 D256 K256+t8 +gate -> o_proj[2048]", num_blocks=256),
    _TrellisDecodeEpilogueCase("QSA H16/2 D256 K512+t8 +gate -> o_proj[2048]"),
    _TrellisDecodeEpilogueCase("QSA H16/2 D256 K512+t8 +sgate -> o_proj[2048]", gate_scalar=True),
    _TrellisDecodeEpilogueCase("QSA B4 H16/2 D256 K512+t8 +gate -> o_proj", batch=4),
    _TrellisDecodeEpilogueCase("QSA H16/2 D128 K512+t8 +gate -> o_proj[2048]", head_dim=128),
)


def _build_cold_trellis_kv_pools(
    num_pages: int,
    page_tokens: int,
    kv_heads: int,
    head_dim: int,
    pool_size: int,
    *,
    device: torch.device,
) -> list[TrellisKVPagePool]:
    raw_k = torch.randn(
        (num_pages, page_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    base_pool = TrellisKVPagePool.empty(
        num_pages,
        kv_heads,
        head_dim,
        page_tokens=page_tokens,
        key_bpw=4,
        value_bpw=4,
        device=device,
    )
    freeze_trellis_kv_pages_(
        raw_k,
        torch.randn_like(raw_k),
        base_pool,
        torch.arange(num_pages, dtype=torch.int32, device=device),
    )
    return [base_pool] + [
        TrellisKVPagePool.from_tensors(
            base_pool.key_bitstreams.clone(),
            base_pool.key_scale.clone(),
            base_pool.value_bitstreams.clone(),
            base_pool.value_scale.clone(),
            head_dim=head_dim,
        )
        for _ in range(pool_size - 1)
    ]


def _bench_trellis_decode_case(
    cfg: _BenchConfig,
    case: _TrellisDecodeEpilogueCase,
    idx: int,
) -> None:
    device = cfg.device
    tokens = cfg.tokens
    page_tokens, o_proj_bpbs = 16, (128, 128, 128, 160)  # Qwen4 4.25 bpw variable-row o_proj
    seq_q = case.seq_q * tokens
    label = case.label if tokens == 1 else f"Q={seq_q} {case.label}"
    in_features = case.q_heads * case.head_dim
    num_pages = max(16, (case.num_blocks + 3) // 4)
    kv_bytes = case.num_blocks * 4 * case.kv_heads * (case.head_dim // 2 + 4) * 2
    w_base, o_w_bytes = _make_cold_trellis_2d(
        case.out_features,
        in_features,
        bpbs=o_proj_bpbs,
        block_size=case.group_size,
        device=device,
        seed=9100 + idx,
    )
    total_bytes = kv_bytes + o_w_bytes
    pool_size = cfg.pool_size(total_bytes, min_cold=1, max_cold=128, warm_pool=1)

    q = torch.randn(
        (case.batch, seq_q, case.q_heads, case.head_dim), dtype=torch.bfloat16, device=device
    )
    gate = torch.randn(
        (case.batch, seq_q, case.q_heads, 1 if case.gate_scalar else case.head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    tk = torch.randn(
        (case.batch, max(16, case.tail_len), case.kv_heads, case.head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    pt = (
        torch.arange(num_pages, dtype=torch.int32, device=device)
        .expand(case.batch, -1)
        .contiguous()
    )
    common_kw: dict[str, Any] = {
        "num_pages": torch.full((case.batch,), num_pages, dtype=torch.int32, device=device),
        "block_indices": torch.arange(case.num_blocks, dtype=torch.int32, device=device)
        .view(1, 1, -1)
        .expand(case.batch, 1, -1)
        .contiguous(),
        "num_blocks": torch.full(
            (case.batch, 1), case.num_blocks, dtype=torch.int32, device=device
        ),
        "block_tokens": 4,
        "tail_key": tk,
        "tail_value": torch.randn_like(tk),
        "tail_len": torch.full((case.batch,), case.tail_len, dtype=torch.int32, device=device),
        "sinks": torch.zeros((case.q_heads,), dtype=torch.float32, device=device),
    }
    kv_pools = _build_cold_trellis_kv_pools(
        num_pages, page_tokens, case.kv_heads, case.head_dim, pool_size, device=device
    )
    w_pools = [w_base] + [
        _make_cold_trellis_2d(
            case.out_features,
            in_features,
            bpbs=o_proj_bpbs,
            block_size=case.group_size,
            device=device,
            seed=9100 + idx * 64 + s,
        )[0]
        for s in range(1, pool_size)
    ]
    gate_flat = (
        gate.squeeze(-1) if case.gate_scalar else gate.reshape(case.batch, seq_q, in_features)
    )

    def _make_pair(
        kp: TrellisKVPagePool, ow: ConvRotTrellisTensor
    ) -> tuple[Callable[[], object], Callable[[], object]]:
        def _unfused() -> object:
            out = trellis_attention(q, kp, pt, **common_kw)
            prep = prepare_input(
                out.reshape(case.batch, seq_q, in_features),
                ow,
                input_gate=gate_flat,
                input_gate_type="sigmoid",
            )
            return linear(prep, ow)

        def _fused() -> object:
            prep = trellis_attention(q, kp, pt, **common_kw, attn_gate=gate, prepare_for=ow)
            return linear(prep, ow)

        return _unfused, _fused

    pairs = [_make_pair(kv_pools[s], w_pools[s]) for s in range(pool_size)]
    unfused_fns = [p[0] for p in pairs]
    fused_fns = [p[1] for p in pairs]

    (unf_us, unf_launched), (fus_us, fus_launched) = _measure_pools(cfg, unfused_fns, fused_fns)
    bw_gbs = effective_bandwidth_gbs(total_bytes, fus_us)
    kernel_summary = f"{format_launch_summary(fus_launched)} (vs {len(unf_launched)}x)"
    print(
        f"{label:46s} {pool_size:4d} {total_bytes / MIB:6.2f}MB "
        f"{unf_us:8.2f} {fus_us:8.2f} {unf_us / fus_us:5.2f}x {bw_gbs:7.1f}  {kernel_summary}"
    )


def _bench_trellis_decode_epilogue(cfg: _BenchConfig) -> None:
    """Benchmark unfused vs fused trellis_attention(attn_gate, prepare_for) + o_proj."""
    cfg.print_banner("trellis_attention + attn_gate + prepare_for -> o_proj")
    print(
        f"{'Case':46s} {'Pool':>4s} {'Bytes':>8s} {'Unfused':>8s} {'Fused':>8s} "
        f"{'Speedup':>7s} {'GB/s':>7s}  Kernels"
    )
    print("-" * 124)
    for idx, case in enumerate(_TRELLIS_DECODE_CASES):
        _bench_trellis_decode_case(cfg, case, idx)


@dataclass(frozen=True, slots=True)
class _HcPrepareCase:
    label: str
    num_streams: int
    hidden_size: int
    rank: int
    group_size: int = 256


_HC_PREPARE_CASES: tuple[_HcPrepareCase, ...] = (
    _HcPrepareCase("Qwen4 G4 H2048 R256 gs256 int8", 4, 2048, 256, 256),
    _HcPrepareCase("Qwen4 G4 H2048 R256 gs64 int8", 4, 2048, 256, 64),
    _HcPrepareCase("Qwen4 G4 H2560 R256 gs256 int8", 4, 2560, 256, 256),
)


def _make_cold_convrot_int8_2d(
    out_features: int,
    in_features: int,
    *,
    group_size: int,
    device: torch.device,
) -> tuple[ConvRotInt8Tensor, int]:
    qdata = torch.randint(-120, 121, (out_features, in_features), device=device, dtype=torch.int8)
    scale = torch.full((out_features,), 0.002, device=device, dtype=torch.float32)
    weight = ConvRotInt8Tensor.from_quantized(
        qdata,
        scale,
        group_size=group_size,
        logical_dtype=torch.bfloat16,
    )
    return weight, out_features * in_features + out_features * 4


def _make_hc_prepare_callables(
    case: _HcPrepareCase,
    *,
    device: torch.device,
    tokens: int,
    cold: bool,
    pool_size: int,
) -> tuple[
    list[Callable[[], object]],
    list[Callable[[], object]],
    list[Callable[[], object]],
    tuple[object, ...],
]:
    flat = case.num_streams * case.hidden_size
    alloc_count = pool_size if cold else 1
    wd_pool = [
        _make_cold_convrot_int8_2d(case.rank, flat, group_size=case.group_size, device=device)[0]
        for _ in range(alloc_count)
    ]
    wu_pool = [
        _make_cold_convrot_int8_2d(flat, case.rank, group_size=case.group_size, device=device)[0]
        for _ in range(alloc_count)
    ]
    wi_pool = [
        torch.randn((case.num_streams, flat), device=device, dtype=torch.bfloat16) * 0.02
        for _ in range(alloc_count)
    ]
    nw_pool = [
        torch.ones((case.num_streams, case.hidden_size), device=device, dtype=torch.bfloat16)
        for _ in range(alloc_count)
    ]
    streams_pool = [
        torch.randn(
            (tokens, case.num_streams, case.hidden_size), device=device, dtype=torch.bfloat16
        )
        * 0.25
        for _ in range(alloc_count)
    ]
    x_normed = (
        torch.randn(
            (tokens, case.num_streams, case.hidden_size), device=device, dtype=torch.bfloat16
        )
        * 0.25
    )
    # Keep branch update tiny so repeated in-place CUDA graph replays stay finite.
    branch_out = torch.randn((tokens, case.hidden_size), device=device, dtype=torch.bfloat16) * 1e-3
    inj_prev = torch.zeros((tokens, case.num_streams), device=device, dtype=torch.bfloat16)

    def _make_hc_only(
        wd: ConvRotInt8Tensor, wu: ConvRotInt8Tensor, wi: torch.Tensor
    ) -> Callable[[], object]:
        return lambda: hc_prepare(x_normed, wd, wu, inject_weight=wi)

    def _make_two_op(
        st: torch.Tensor,
        nw: torch.Tensor,
        wd: ConvRotInt8Tensor,
        wu: ConvRotInt8Tensor,
        wi: torch.Tensor,
    ) -> Callable[[], object]:
        def _call() -> object:
            scale = 2.0 * torch.sigmoid(inj_prev.float() / float(st.shape[-2]))
            updated = stream_step(st, branch_out, None, scale, out=st)
            normed = norm(updated, Norm.rms(nw, eps=1e-6))
            return hc_prepare(normed, wd, wu, inject_weight=wi)

        return _call

    def _make_fused(
        st: torch.Tensor,
        nw: torch.Tensor,
        wd: ConvRotInt8Tensor,
        wu: ConvRotInt8Tensor,
        wi: torch.Tensor,
    ) -> Callable[[], object]:
        return lambda: hc_prepare(
            branch_out,
            wd,
            wu,
            inject_weight=wi,
            residual=st,
            residual_scale=inj_prev,
            residual_scale_mode="hc_sigmoid",
            norm=Norm.rms(nw, eps=1e-6),
        )

    slots = [s if cold else 0 for s in range(pool_size)]
    hc_fns = [_make_hc_only(wd_pool[i], wu_pool[i], wi_pool[i]) for i in slots]
    two_op_fns = [
        _make_two_op(streams_pool[i], nw_pool[i], wd_pool[i], wu_pool[i], wi_pool[i]) for i in slots
    ]
    fused_fns = [
        _make_fused(streams_pool[i], nw_pool[i], wd_pool[i], wu_pool[i], wi_pool[i]) for i in slots
    ]
    keepalive = (wd_pool, wu_pool, wi_pool, nw_pool, streams_pool, x_normed, branch_out, inj_prev)
    return hc_fns, two_op_fns, fused_fns, keepalive


def _bench_hc_prepare(cfg: _BenchConfig) -> None:
    """Benchmark cold-DRAM ConvRotInt8 hc_prepare, 2-op rms_norm+hc, and 1-op fused (#579)."""
    device = cfg.device
    tokens = cfg.tokens
    cold = cfg.cold
    cfg.print_banner("hc_prepare ConvRotInt8")
    print(
        f"{'Workload':34s} {'Pool':>4s} {'Bytes':>8s} "
        f"{'HC us':>8s} {'GB/s':>7s} {'2-op us':>8s} {'1-op us':>8s}  {'Kernels'}"
    )

    for case in _HC_PREPARE_CASES:
        flat = case.num_streams * case.hidden_size
        w_dn_bytes = case.rank * flat + case.rank * 4
        w_up_bytes = flat * case.rank + flat * 4
        w_inj_bytes = case.num_streams * flat * 2
        act_bytes = tokens * (flat + case.hidden_size + case.num_streams) * 2
        hc_bytes = w_dn_bytes + w_up_bytes + w_inj_bytes + act_bytes
        per_slot_bytes = w_dn_bytes + w_up_bytes + w_inj_bytes + flat * 2 + tokens * flat * 2
        pool_size = cfg.pool_size(per_slot_bytes, min_cold=8, warm_pool=16)
        hc_fns, two_op_fns, fused_fns, keepalive = _make_hc_prepare_callables(
            case, device=device, tokens=tokens, cold=cold, pool_size=pool_size
        )

        (hc_us, hc_launched), (two_op_us, two_op_launched), (fused_us, fused_launched) = (
            _measure_pools(cfg, hc_fns, two_op_fns, fused_fns)
        )
        bw_gbs = effective_bandwidth_gbs(hc_bytes, hc_us)
        kernel_summary = (
            f"HC {format_launch_summary(hc_launched)} | "
            f"2-op {len(two_op_launched)}x | 1-op {format_launch_summary(fused_launched)}"
        )
        print(
            f"{case.label:34s} {pool_size:4d} {hc_bytes / MIB:6.2f}MB "
            f"{hc_us:8.2f} {bw_gbs:7.1f} {two_op_us:8.2f} {fused_us:8.2f}  {kernel_summary}"
        )
        del hc_fns, two_op_fns, fused_fns, keepalive


_ALL_OPS: tuple[str, ...] = (
    "moe_router",
    "moe_trellis",
    "prepare_input",
    "linear_trellis",
    "gdn_conv",
    "trellis_decode",
    "hc_prepare",
)

_OP_RUNNERS: dict[str, Callable[[_BenchConfig], None]] = {
    "moe_router": _bench_moe_router,
    "moe_router_prep": lambda cfg: _bench_moe_router(cfg, with_prepare_for=True),
    "moe_trellis": _bench_moe_trellis,
    "prepare_input": _bench_prepare_input,
    "linear_trellis": _bench_linear_trellis,
    "gdn_conv": _bench_gdn_conv,
    "trellis_decode": _bench_trellis_decode_epilogue,
    "hc_prepare": _bench_hc_prepare,
}


def _parse_tokens(raw: str) -> tuple[int, ...]:
    values: list[int] = []
    for part in raw.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        try:
            val = int(stripped)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid token count {stripped!r}") from exc
        if val <= 0:
            raise argparse.ArgumentTypeError(f"token count must be positive, got {val}")
        if val not in values:
            values.append(val)
    if not values:
        raise argparse.ArgumentTypeError("at least one positive token count is required")
    return tuple(values)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--op",
        choices=("all", *_OP_RUNNERS),
        default="all",
        help="operator subset to benchmark",
    )
    parser.add_argument(
        "--tokens",
        type=_parse_tokens,
        default=(1,),
        help="comma-separated token counts M to benchmark (e.g. '1,2,3,4,5,6'; default: '1')",
    )
    parser.add_argument("--cudagraph", action="store_true", help="replay inside a CUDA/HIP Graph")
    parser.add_argument("--warm", action="store_true", help="reuse one weight copy (warm cache)")
    parser.add_argument(
        "--cache-mult",
        type=float,
        default=3.0,
        help="cold weight pool size as a multiple of last-level cache (default: 3.0)",
    )
    parser.add_argument(
        "--moe-overlap",
        type=float,
        default=0.0,
        help="routed expert overlap fraction across consecutive tokens in moe_trellis (0.0..1.0)",
    )
    parser.add_argument("--iters", type=int, default=40, help="outer measurement iterations")
    args = parser.parse_args(argv)

    device = require_cuda_device("benchmarks/bench_m1_decode.py")
    llc_bytes = last_level_cache_bytes(device)
    stabilize_gpu_clocks(device)

    selected = _ALL_OPS if args.op == "all" else (args.op,)
    for tokens in args.tokens:
        cfg = _BenchConfig(
            device=device,
            tokens=tokens,
            cudagraph=args.cudagraph,
            cold=not args.warm,
            cache_mult=args.cache_mult,
            iters=args.iters,
            llc_bytes=llc_bytes,
            moe_overlap=args.moe_overlap,
        )
        for op_name in selected:
            _OP_RUNNERS[op_name](cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
