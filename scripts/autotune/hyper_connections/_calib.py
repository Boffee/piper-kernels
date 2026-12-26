"""Direct 2-term hardware calibration fixtures and launchers for Hyper-Connections TC kernels."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import torch
import triton

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import TileConfig
from piper_kernels.ops._hyper_connections.kernels import (
    hc_down_int8_tc_kernel,
    hc_down_tc_kernel,
    hc_reduce_rot_quant_kernel,
    hc_up_mix_int8_tc_kernel,
    hc_up_mix_packed_tc_kernel,
)

CALIB_NUM_STREAMS = 4
CALIB_HIDDEN_DIM = 2048
CALIB_FLAT_DIM = CALIB_NUM_STREAMS * CALIB_HIDDEN_DIM
CALIB_DOWN_MAX_RANK = 256
CALIB_UP_RANK = 256
# Tournament screening runs down kernels at split_k=16 (16 full waves/CU) and up kernels at
# 32 full waves/CU so ~2 us hardware timer ticks stay below 2% quantization; post-tournament
# 2-term roofline & NNLS Split-K calibration probes explicit (base_ctas, split_k, k) points.
CALIB_DOWN_SPLIT_K = 16
CALIB_UP_TARGET_WAVES = 32


def zero_tail_grid(target_tiles: int, *, max_dim1_tiles: int) -> tuple[int, int]:
    """Factor ``target_tiles`` into ``(dim0_tiles, dim1_tiles)`` with zero wave tail."""
    cap = min(max(1, max_dim1_tiles), max(1, target_tiles))
    dim1 = max((d for d in range(cap, 0, -1) if target_tiles % d == 0), default=1)
    return max(1, target_tiles // dim1), dim1


def down_calib_dims_for_ctas(base_ctas: int, bm: int, bn: int, *, eff_mps: int) -> tuple[int, int]:
    """Factor ``base_ctas`` with zero wave tail at rank <= ``CALIB_DOWN_MAX_RANK``.

    Choosing ``n_tiles`` as the largest divisor of ``eff_mps`` with ``n_tiles * bn <=
    CALIB_DOWN_MAX_RANK`` keeps the weight matrix compact and eliminates partial tail waves across
    all ``w = 1, 4, 8, 12, 16, 24, 32`` and Split-K probes on both pow2 and non-pow2 GPUs.
    """
    _, n_tiles = zero_tail_grid(eff_mps, max_dim1_tiles=max(1, CALIB_DOWN_MAX_RANK // bn))
    m_tiles = max(1, (base_ctas + n_tiles - 1) // n_tiles)
    return m_tiles * bm, n_tiles * bn


def up_group_size(rank: int) -> int:
    """Return the largest supported ConvRot INT8 group size dividing ``rank``."""
    for size in (256, 64, 16):
        if rank % size == 0:
            return size
    raise ValueError(f"Unsupported ConvRot INT8 rank {rank}")


def make_tc_down_calib_tensors(
    dev: torch.device,
    calib_m: int,
    calib_rank: int,
    *,
    seed: int,
    flat_dim: int = CALIB_FLAT_DIM,
    split_k: int = CALIB_DOWN_SPLIT_K,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate deterministic tensors for direct Split-K ``hc_down_tc_kernel`` calibration."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden_dim = flat_dim // CALIB_NUM_STREAMS
    x = torch.randn(
        (calib_m, CALIB_NUM_STREAMS, hidden_dim), generator=gen, dtype=torch.bfloat16
    ).to(dev)
    w = (torch.randn((calib_rank, flat_dim), generator=gen) * (flat_dim**-0.5)).to(
        device=dev, dtype=torch.bfloat16
    )
    b = (torch.randn((calib_rank,), generator=gen) * 0.05).to(device=dev, dtype=torch.bfloat16)
    h_act = torch.empty((calib_m, calib_rank), dtype=torch.bfloat16, device=dev)
    if split_k > 1:
        partials = torch.empty((split_k * calib_m * calib_rank,), dtype=torch.float32, device=dev)
        done_cnt = torch.zeros(
            ((calib_m // 16) * (calib_rank // 16),), dtype=torch.int32, device=dev
        )
    else:
        partials = h_act
        done_cnt = h_act
    return x, w, b, partials, done_cnt, h_act


def run_tc_down_calib(
    tensors: tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ],
    target: AcceleratorTarget,
    cfg: TileConfig,
    *,
    split_k: int = CALIB_DOWN_SPLIT_K,
) -> torch.Tensor:
    """Launch ``hc_down_tc_kernel`` with fused inject (``has_inj=True``) at ``split_k``."""
    x, w, b, partials, done_cnt, h_act = tensors
    calib_m, calib_rank = int(h_act.shape[0]), int(h_act.shape[1])
    flat_dim = int(w.shape[1])
    grid = (
        triton.cdiv(calib_rank, cfg.block_n),
        triton.cdiv(calib_m, cfg.block_m),
        split_k,
    )
    with device_context(x.device):
        hc_down_tc_kernel[grid](
            x,
            w,
            w,
            partials if split_k > 1 else h_act,
            done_cnt if split_k > 1 else h_act,
            b,
            x,
            h_act,
            h_act,
            calib_m,
            calib_rank,
            CALIB_NUM_STREAMS,
            flat_dim,
            calib_rank,
            flat_dim,
            w.stride(0),
            w.stride(0),
            1.0,
            use_silu=True,
            has_down_bias=True,
            has_inj=True,
            has_inj_bias=True,
            split_k=split_k,
            block_m=cfg.block_m,
            block_n=cfg.block_n,
            block_k=cfg.block_k,
            accelerator_backend=target.backend,
            use_pdl=False,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
        )
    return h_act


def make_tc_up_calib_tensors(
    dev: torch.device, calib_m: int, calib_h: int, *, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate deterministic tensors for direct saturated ``hc_up_mix_packed_tc_kernel`` timing."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    flat_dim = CALIB_NUM_STREAMS * calib_h
    h_act = torch.randn((calib_m, CALIB_UP_RANK), generator=gen, dtype=torch.bfloat16).to(dev)
    w_up = (torch.randn((flat_dim, CALIB_UP_RANK), generator=gen) * (CALIB_UP_RANK**-0.5)).to(
        device=dev, dtype=torch.bfloat16
    )
    x = torch.randn((calib_m, CALIB_NUM_STREAMS, calib_h), generator=gen, dtype=torch.bfloat16).to(
        dev
    )
    up_b = (torch.randn((flat_dim,), generator=gen) * 0.05).to(device=dev, dtype=torch.bfloat16)
    out = torch.empty((calib_m, calib_h), dtype=torch.bfloat16, device=dev)
    return h_act, w_up, x, up_b, out


def run_tc_up_calib(
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    cfg: TileConfig,
) -> torch.Tensor:
    """Launch ``hc_up_mix_packed_tc_kernel`` directly for 2-term hardware calibration."""
    h_act, w_up, x, up_b, out = tensors
    calib_m, calib_h = int(out.shape[0]), int(out.shape[1])
    flat_dim = CALIB_NUM_STREAMS * calib_h
    up_bh = max(1, cfg.block_n // CALIB_NUM_STREAMS)
    grid = (triton.cdiv(calib_h, up_bh), triton.cdiv(calib_m, cfg.block_m))
    with device_context(x.device):
        hc_up_mix_packed_tc_kernel[grid](
            h_act,
            w_up,
            x,
            up_b,
            out,
            calib_m,
            CALIB_UP_RANK,
            calib_h,
            flat_dim,
            w_up.stride(0),
            num_streams=CALIB_NUM_STREAMS,
            block_g=CALIB_NUM_STREAMS,
            scale_h_fp32=False,
            has_up_bias=True,
            r_fits=cfg.block_k >= CALIB_UP_RANK,
            block_m=cfg.block_m,
            block_h=up_bh,
            block_r=cfg.block_k,
            use_pdl=False,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
        )
    return out


def make_int8_tc_down_calib_tensors(
    dev: torch.device,
    calib_m: int,
    calib_rank: int,
    *,
    seed: int,
    flat_dim: int = CALIB_FLAT_DIM,
    split_k: int = CALIB_DOWN_SPLIT_K,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Allocate deterministic tensors for direct saturated ``hc_down_int8_tc_kernel`` timing."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_q = torch.randint(-64, 65, (calib_m, flat_dim), generator=gen, dtype=torch.int8).to(dev)
    x_s = torch.full((calib_m, CALIB_NUM_STREAMS), 0.01, dtype=torch.float32, device=dev)
    w_q = torch.randint(-64, 65, (calib_rank, flat_dim), generator=gen, dtype=torch.int8).to(dev)
    w_s = torch.full((calib_rank,), 0.01 / (flat_dim**0.5), dtype=torch.float32, device=dev)
    x_hp = torch.empty((1,), dtype=torch.bfloat16, device=dev)
    partials = torch.empty((split_k, calib_m, calib_rank), dtype=torch.float32, device=dev)
    down_b = (torch.randn((calib_rank,), generator=gen) * 0.05).to(device=dev, dtype=torch.bfloat16)
    hq = torch.empty((calib_m, calib_rank), dtype=torch.int8, device=dev)
    hs = torch.empty((calib_m,), dtype=torch.float32, device=dev)
    return x_q, x_s, w_q, w_s, x_hp, partials, down_b, hq, hs


def run_int8_tc_down_calib(
    tensors: tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
    target: AcceleratorTarget,
    cfg: TileConfig,
    *,
    split_k: int = CALIB_DOWN_SPLIT_K,
    run_reduce: bool = False,
) -> torch.Tensor:
    """Launch ``hc_down_int8_tc_kernel`` (and optional Stage-2 reduce) at ``split_k``."""
    x_q, x_s, w_q, w_s, x_hp, partials, down_b, hq, hs = tensors
    calib_m, calib_rank = int(partials.shape[1]), int(partials.shape[2])
    flat_dim = int(w_q.shape[1])
    if flat_dim % CALIB_NUM_STREAMS != 0:
        raise ValueError(
            f"flat_dim ({flat_dim}) must be divisible by CALIB_NUM_STREAMS ({CALIB_NUM_STREAMS})"
        )
    hip_opts = lds_only_fence_options(target.is_amd_hip)
    hidden_dim = flat_dim // CALIB_NUM_STREAMS
    grid = (
        triton.cdiv(calib_rank, cfg.block_n),
        triton.cdiv(calib_m, cfg.block_m),
        split_k,
    )
    with device_context(x_q.device):
        hc_down_int8_tc_kernel[grid](
            x_q,
            x_s,
            w_q,
            w_s,
            x_hp,
            x_hp,
            w_q,
            w_s,
            partials,
            calib_m,
            calib_rank,
            flat_dim,
            calib_rank,
            flat_dim,
            flat_dim,
            inject_mode=1,
            split_k=split_k,
            block_m=cfg.block_m,
            block_n=cfg.block_n,
            block_k=cfg.block_k,
            use_pdl=False,
            num_streams=CALIB_NUM_STREAMS,
            hidden_dim=hidden_dim,
            one_shot=False,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            **hip_opts,
        )
        if run_reduce:
            group_size = up_group_size(calib_rank)
            block_r = min(1024, max(16, triton.next_power_of_2(calib_rank)))
            reduce_split_k = triton.next_power_of_2(split_k)
            hc_reduce_rot_quant_kernel[(calib_m,)](
                partials,
                down_b,
                down_b,
                hs,
                hq,
                hs,
                hq,
                calib_m,
                calib_rank,
                CALIB_NUM_STREAMS,
                calib_rank,
                split_k,
                1.0,
                use_silu=True,
                has_down_bias=True,
                has_inj=False,
                has_inj_bias=False,
                has_static_scale=False,
                split_k=reduce_split_k,
                group_size=group_size,
                inv_sqrt_g=group_size**-0.5,
                block_r=block_r,
                block_g=CALIB_NUM_STREAMS,
                accelerator_backend=target.backend,
                use_pdl=False,
                num_warps=4,
                num_stages=1 if target.is_amd_hip else 2,
                **hip_opts,
            )
            return hq
    return partials


def make_int8_tc_up_calib_tensors(
    dev: torch.device, calib_m: int, calib_h: int, *, seed: int
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Allocate deterministic tensors for direct saturated ``hc_up_mix_int8_tc_kernel`` timing."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    flat_dim = CALIB_NUM_STREAMS * calib_h
    hq = torch.randint(-64, 65, (calib_m, CALIB_UP_RANK), generator=gen, dtype=torch.int8).to(dev)
    hs = torch.full((calib_m,), 0.01, dtype=torch.float32, device=dev)
    wq = torch.randint(-64, 65, (flat_dim, CALIB_UP_RANK), generator=gen, dtype=torch.int8).to(dev)
    ws = torch.full((flat_dim,), 0.01 / (CALIB_UP_RANK**0.5), dtype=torch.float32, device=dev)
    x = torch.randn((calib_m, CALIB_NUM_STREAMS, calib_h), generator=gen, dtype=torch.bfloat16).to(
        dev
    )
    up_b = (torch.randn((flat_dim,), generator=gen) * 0.05).to(device=dev, dtype=torch.bfloat16)
    out = torch.empty((calib_m, calib_h), dtype=torch.bfloat16, device=dev)
    return hq, hs, wq, ws, x, up_b, out


def run_int8_tc_up_calib(
    tensors: tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
    target: AcceleratorTarget,
    cfg: TileConfig,
) -> torch.Tensor:
    """Launch ``hc_up_mix_int8_tc_kernel`` directly for 2-term hardware calibration."""
    hq, hs, wq, ws, x, up_b, out = tensors
    calib_m, calib_h = int(out.shape[0]), int(out.shape[1])
    flat_dim = CALIB_NUM_STREAMS * calib_h
    hip_opts = lds_only_fence_options(target.is_amd_hip)
    up_bh = max(1, cfg.block_n // CALIB_NUM_STREAMS)
    grid = (triton.cdiv(calib_h, up_bh), triton.cdiv(calib_m, cfg.block_m))
    with device_context(x.device):
        hc_up_mix_int8_tc_kernel[grid](
            hq,
            hs,
            wq,
            ws,
            x,
            up_b,
            out,
            calib_m,
            CALIB_UP_RANK,
            calib_h,
            flat_dim,
            num_streams=CALIB_NUM_STREAMS,
            block_g=CALIB_NUM_STREAMS,
            has_up_bias=True,
            r_fits=cfg.block_k >= CALIB_UP_RANK,
            block_m=cfg.block_m,
            block_h=up_bh,
            block_r=cfg.block_k,
            use_pdl=False,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            **hip_opts,
        )
    return out


__all__ = [
    "CALIB_DOWN_MAX_RANK",
    "CALIB_DOWN_SPLIT_K",
    "CALIB_FLAT_DIM",
    "CALIB_HIDDEN_DIM",
    "CALIB_NUM_STREAMS",
    "CALIB_UP_RANK",
    "CALIB_UP_TARGET_WAVES",
    "down_calib_dims_for_ctas",
    "make_int8_tc_down_calib_tensors",
    "make_int8_tc_up_calib_tensors",
    "make_tc_down_calib_tensors",
    "make_tc_up_calib_tensors",
    "run_int8_tc_down_calib",
    "run_int8_tc_up_calib",
    "run_tc_down_calib",
    "run_tc_up_calib",
    "up_group_size",
    "zero_tail_grid",
]
