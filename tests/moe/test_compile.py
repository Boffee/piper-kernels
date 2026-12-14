"""Kernel-level and offline compile tests for MoE routing and bucketing."""

from __future__ import annotations

import pytest
import torch
import triton
from _accelerators import convrot_int8_w8a8_available

from piper_kernels.ops._moe.contracts import max_bucket_tiles, select_bucket_num_warps
from piper_kernels.ops._moe.kernels import moe_bucket_tokens_kernel

_TRELLIS_MOE_GPU_AVAILABLE = convrot_int8_w8a8_available()


@pytest.mark.gpu
@pytest.mark.skipif(not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires MoE GPU target")
def test_gpu_moe_bucket_tokens_inline_neg_one_init_prepoisoned() -> None:
    """Verify inline -1 initialization in ``moe_bucket_tokens_kernel`` overwrites stale tiles."""
    torch.manual_seed(1470)
    device = torch.device("cuda")

    for block_m in (2, 4, 8, 16):
        for num_pairs, num_slots, mode in (
            (1, 8, "all_miss"),
            (7, 4, "mixed"),
            (32, 256, "mixed"),
            (33, 5, "overflow"),
            (256, 16, "mixed"),
            (32, 1, "single_slot"),
        ):
            if mode == "all_miss":
                topk = torch.full((num_pairs,), -1, device=device, dtype=torch.int64)
            elif mode == "single_slot":
                topk = torch.zeros((num_pairs,), device=device, dtype=torch.int64)
            else:
                topk = torch.randint(
                    -2, num_slots + 2, (num_pairs,), device=device, dtype=torch.int64
                )
            max_tiles = max_bucket_tiles(num_pairs, num_slots, block_m)
            block_p = triton.next_power_of_2(max(16, num_pairs))
            # Pre-poison outputs to prove inline -1 initialization leaves zero stale entries.
            tile_slots = torch.full((max_tiles,), 777_777, device=device, dtype=torch.int32)
            tile_pair_ids = torch.full(
                (max_tiles, block_m), 999_999, device=device, dtype=torch.int32
            )
            moe_bucket_tokens_kernel[(1,)](
                topk,
                None,
                tile_slots,
                tile_pair_ids,
                num_slots,
                num_slots,
                num_pairs,
                max_tiles,
                block_p=block_p,
                block_m=block_m,
                has_slot_map=False,
                num_warps=select_bucket_num_warps(block_p),
            )

            by_slot: dict[int, list[int]] = {}
            for pair_idx, slot_val in enumerate(topk.tolist()):
                if 0 <= slot_val < num_slots:
                    by_slot.setdefault(slot_val, []).append(pair_idx)
            exp_slots = [-1] * max_tiles
            exp_pairs = [[-1] * block_m for _ in range(max_tiles)]
            tile_idx = 0
            for slot_val in sorted(by_slot):
                pairs = by_slot[slot_val]
                for start in range(0, len(pairs), block_m):
                    exp_slots[tile_idx] = slot_val
                    for lane, pair_idx in enumerate(pairs[start : start + block_m]):
                        exp_pairs[tile_idx][lane] = pair_idx
                    tile_idx += 1
            assert tile_slots.tolist() == exp_slots
            assert tile_pair_ids.tolist() == exp_pairs
