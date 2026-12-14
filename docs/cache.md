# GPU Slot Caches

`piper_kernels.cache` provides GPU-driven pinned-host <-> device fixed-slot caches for
offloading MoE experts, paged/block KV caches, and lookup tables without host readbacks
or synchronization. All hit/miss resolution, eviction policy updates, and PCIe UVA
transfers execute directly on the GPU, preserving `torch.compile(fullgraph=True,
dynamic=True)` and CUDA/HIP Graph capture.

Native cache execution operators (`cache_fetch_`, `cache_put_`, `cache_rebalance_`,
`cache_plan_waves_`, `cache_stage_wave_`) require **NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`)** or **AMD RDNA4
(`gfx1200`/`gfx1201`)** on Linux or 64-bit Windows (see
[supported accelerators](../README.md#supported-accelerators)) and raise `ValueError` on
CPU or unsupported GPUs before mutating caller-owned storage.
`slot_cache_storage_specs`, `TieredSlab`, and `SlotCache` also support `meta` and CUDA
`FakeTensorMode` shape tracing.

## Public surface

Exported from `piper_kernels.cache`:

| Symbol | Purpose |
|---|---|
| `TieredSlab` | Paired `(pinned CPU host, GPU device)` `uint8` byte slab descriptor (2-D fixed-stride or 1-D byte arena with static `int64` GPU offsets and optional per-tier `tier_slot_bytes`) |
| `SlotCache` | Frozen handle over `1..N` `TieredSlab`s and caller-owned directory tensors (`item_to_slot` and `item_to_host` are the stable public seam), supporting single-tier or multi-tier resident partitions sharing one scratch pool |
| `SlotCacheSpecs` / `slot_cache_storage_specs` | Exact directory tensor shapes and dtypes for caller-managed allocation |
| `WavePlan` | GPU active-miss plan (`miss_items` of shape `(min(requested_ids.numel(), num_items),)` padded with `-1`, plus `num_misses`) returned by `cache_plan_waves_` |
| `cache_fetch_` | Resolve requested item IDs into device slots, pulling misses from pinned host RAM on GPU |
| `cache_plan_waves_` | Single-launch O(K) GPU planner that clears stale persistent scratch mappings, compacts unique active offloaded misses, and optionally updates EWMA via O(1) inverse-scale decay (`policy="ewma"`) |
| `cache_stage_wave_` | Stage one wave of misses 1-way into transient scratch (full or ping-pong `double_buffer=True` half) and emit a wave-only `expert_to_slot` (`policy="ewma"`) |
| `cache_put_` | Single-pass GPU write-through from staging sources to pinned host RAM and VRAM (`policy="s3_fifo"`, `mode="inclusive"`) |
| `cache_rebalance_` | Swap hot offloaded items with coldest resident victims per tier (`policy="ewma"`) |
| `CacheMode` / `CachePolicy` | `Literal["exclusive", "inclusive"]` and `Literal["ewma", "s3_fifo"]` |

## Choosing a mode and policy

| Mode / Policy | Best for | Behavior |
|---|---|---|
| `mode="exclusive"`, `policy="ewma"` | **MoE experts** (per-layer or global `N = 10K+` banks, tight VRAM budgets) | Each item exists in exactly one place (VRAM **or** host RAM). Promotions perform in-place full-duplex UVA register swaps (`host[h] <-> device[v]`); `O(1)` global inverse-scale decay + deterministic power-of-32 sampled victims (exact scan for tiers `<= 32` slots) + `hysteresis` + persistent inclusive scratch keep `fetch()` `O(num_requested)` independent of `num_items`/`num_resident` while avoiding swap thrashing and supporting `cache_rebalance_`. |
| `mode="inclusive"`, `policy="s3_fifo"` | **Paged / sparse KV caches** (`N = 4K–100K+` blocks) | Pinned host RAM holds a full backing copy (`item_to_host[id]`); VRAM caches a hot subset with free evictions (0 PCIe write-back). Fixed 10% Small / 90% Main / 90% Ghost rings with 2-bit CLOCK frequencies run in amortized `O(num_requested + num_scratch)` independent of `num_items` (at most one bounded resident-queue pass per step when heavily hot or pinned). |

`mode="inclusive"` with `policy="ewma"` and `mode="exclusive"` with `policy="s3_fifo"` are
also supported by `cache_fetch_`. `cache_put_` requires `mode="inclusive"` and
`policy="s3_fifo"`; `cache_rebalance_`, `cache_plan_waves_`, and `cache_stage_wave_`
require `policy="ewma"`.

## Quick start

### MoE expert cache (`exclusive` + `ewma`)

```python
import torch
from piper_kernels.cache import SlotCache, TieredSlab, cache_fetch_, cache_rebalance_

device = torch.device("cuda")
host_slab = torch.empty((96, 16384), dtype=torch.uint8, pin_memory=True)
dev_slab = torch.empty((32 + 8, 16384), dtype=torch.uint8, device=device)

cache = SlotCache.empty(
    slabs=(TieredSlab(host=host_slab, device=dev_slab),),
    num_items=128,
    num_resident=32,
    num_scratch=8,
    mode="exclusive",
    policy="ewma",
    initial_resident_items=list(range(32)),
    initial_host_items=list(range(32, 128)),
)

with torch.inference_mode():
    # Decode (M = 1): single fetch + single moe_ffn call
    slots = cache_fetch_(topk_ids, cache, promote=True, max_promote=2, decay=0.99, hysteresis=1.05)
    # Pass `cache.item_to_slot` (or `slots`) to `moe_ffn` over views of `dev_slab`.
    cache_rebalance_(cache, max_swaps=2, hysteresis=1.05)
```

### MoE wave streaming & ping-pong overlap (`cache_plan_waves_` + `cache_stage_wave_`)

For prefill (`M > 1`) or tight-VRAM decode/MTP where misses stream 1-way through transient
scratch without swapping exclusive resident slots, run Wave 0 over `cache.item_to_slot` and
accumulate remaining waves through `cache_stage_wave_`:

```python
from piper_kernels.cache import cache_plan_waves_, cache_stage_wave_
from piper_kernels.ops import moe_ffn, prepare_input

with torch.inference_mode():
    prepared = prepare_input(hidden_states, gate_up_weight)
    plan = cache_plan_waves_(topk_ids, cache, update_stats=True, decay=0.99)

    # Wave 0: all currently resident experts
    moe_ffn(
        prepared,
        gate_up_weight,
        down_weight,
        topk_ids,
        topk_weights,
        expert_to_slot=cache.item_to_slot,
        out=out,
        accumulate=False,
    )

    # Waves 1..W: stream remaining active misses in batches of `cache.num_scratch`
    num_waves = (int(plan.num_misses.item()) + cache.num_scratch - 1) // cache.num_scratch
    # (Or loop a fixed `ceil(cache.num_host_slots / cache.num_scratch)` for zero-sync graphs.)
    wave_map = torch.empty_like(cache.item_to_slot)
    for w in range(num_waves):
        cache_stage_wave_(plan, cache, w, out=wave_map)
        moe_ffn(
            prepared,
            gate_up_weight,
            down_weight,
            topk_ids,
            topk_weights,
            expert_to_slot=wave_map,
            out=out,
            accumulate=True,
        )
```

Pass `double_buffer=True` (requires even `cache.num_scratch >= 2`) to alternate between
scratch halves `[0..H)` and `[H..2H)` (`H = cache.num_scratch // 2`, `base = (wave & 1) * H`)
and overlap `moe_ffn` on a compute stream with `cache_stage_wave_` on a copy stream using two
alternating `out=` buffers (`wave_maps[w & 1]`). Because `cache_plan_waves_` unconditionally
clears any stale persistent scratch mappings (e.g., left by `cache_fetch_`) in-kernel before
scanning and wave staging never registers new entries into `cache.item_to_slot`, Wave 0 stays
strictly resident-only and `cache.item_to_slot` remains read-only so Wave 0 can overlap safely
with staging wave `0` across both eager calls and CUDA/HIP Graph replays. Wait on the prior
compute wave on the copy stream before reusing the same half on wave `w + 2`.

### Paged / sparse KV cache (`inclusive` + `s3_fifo` + `cache_put_`)

```python
import torch
from piper_kernels.cache import SlotCache, TieredSlab, cache_fetch_, cache_put_

device = torch.device("cuda")
slot_bytes = 2176  # e.g. one packed 4-token Trellis KV block (4-byte aligned)
host_kv = torch.empty((65536, slot_bytes), dtype=torch.uint8, pin_memory=True)
dev_kv = torch.empty((4096 + 64, slot_bytes), dtype=torch.uint8, device=device)

kv_cache = SlotCache.empty(
    slabs=(TieredSlab(host=host_kv, device=dev_kv),),
    num_items=65536,
    num_resident=4096,
    num_scratch=64,
    mode="inclusive",
    policy="s3_fifo",
)

with torch.inference_mode():
    # Commit completed block(s) from a small GPU staging tensor [M, slot_bytes].
    # Pass `commit_ids = [-1]` on non-commit decode steps for a zero-work no-op inside CUDA Graphs.
    cache_put_(commit_ids, kv_cache, sources=(staging_bytes,), admit=True)

    # Pull top-k sparse blocks into VRAM (O(K) per step, zero host syncs).
    active_slots = cache_fetch_(topk_block_ids, kv_cache)
```

## Layout, validation, and graph contracts

- **Multi-slab, 1-D byte arenas & mixed-bitrate tiers:** `SlotCache` accepts `1..N`
  `TieredSlab`s driven by a single directory decision (fused into 1 UVA kernel launch per
  group of up to 3 slabs, with SM100+ PDL overlap). Each slab side can be a 2-D `uint8`
  tensor (`[num_slots, slot_bytes]`, contiguous or 4-byte-aligned row stride) or a
  contiguous 1-D `uint8` arena indexed by a static `int64` GPU `offsets` tensor with
  explicit 4-byte-aligned `slot_bytes` (supporting mixed-bitrate `ConvRotTrellisTensor`
  bitstreams). For `policy="ewma"`, a single `SlotCache` may partition resident and host
  slots across multiple bitrate tiers via `tier_resident_counts` and `tier_host_counts`
  while sharing one inclusive scratch pool at the end; slabs whose byte width varies by
  tier pass `tier_slot_bytes=(b0, b1, ...)` so exclusive swaps stay strictly within each
  expert's home tier and transfers copy only that tier's exact payload bytes.
- **Shared multi-tier tables:** Multiple `SlotCache` handles may share one caller-owned
  `item_to_slot` tensor across disjoint `[slot_base, slot_base + num_resident +
  num_scratch)` ranges (`slot_base + num_resident + num_scratch - 1 <= 2**31 - 1`). Each
  cache only scores, pins, and mutates items owned by its tier.
- **Invalid/sentinel IDs & active pinning:** `requested_ids` and `item_ids` accept `int32`
  or `int64` GPU tensors of any shape. Entries `< 0` or `>= num_items` (checked in 64-bit
  before narrowing) are GPU-side no-ops returning `-1`. All active hits in a step are
  pinned against eviction during that step; unpromoted misses spill into `num_scratch`
  slots. For `policy="ewma"`, `cache_fetch_` keeps scratch slots as a persistent inclusive
  EWMA cache across `cache_fetch_` and `cache_rebalance_` (delivering zero-PCIe hits on
  bursty repeats while keeping the backing copy in pinned host RAM), whereas wave streaming
  treats scratch as transient (`cache_plan_waves_` unconditionally clears stale persistent
  scratch mappings in-kernel before scanning so Wave 0 is strictly resident-only, and
  `cache_stage_wave_` exposes wave slots solely through `wave_to_slot` without writing new
  entries into `cache.item_to_slot`); for
  `policy="s3_fifo"`, `Small` already provides cross-step caching and scratch slots are
  transient (cleared at the start of the next call).
- **Write-through coherence (`cache_put_`):** `sources` must contain one 2-D GPU `uint8`
  tensor `[item_ids.numel(), slot_bytes]` per slab (disjoint from cache storage). Duplicate
  valid IDs within a single call use last-write-wins with zero write races. When
  `admit=False`, already-resident items still update in VRAM alongside pinned host RAM so
  VRAM never goes stale.
- **Lifecycle resets:** `cache.clear_scratch_()` clears only scratch slot mappings while
  preserving resident slots and policy scores (enabling sequential cross-layer sharing of a
  single global bitstream scratch arena). `cache.reset_scores_()` clears policy metadata
  (EWMA scores/hits or S3-FIFO frequencies/ghost) while preserving current residency.
  `cache.reset_()` additionally clears scratch mappings and, in `inclusive` mode, resets
  resident mappings and S3-FIFO queues.
- **Safety:** Every op validates dtypes, devices, alignment, pinning, non-aliasing, and
  target support before mutating caller-owned storage, rejects autograd and
  negated/conjugated views, and contains zero host readbacks or synchronizations on
  inference paths.
