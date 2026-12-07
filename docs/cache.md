# GPU Slot Caches

`piper_kernels.cache` provides GPU-driven pinned-host <-> device fixed-slot caches for
offloading MoE experts, paged/block KV caches, and lookup tables without host readbacks
or synchronization. All hit/miss resolution, eviction policy updates, and PCIe UVA
transfers execute directly on the GPU, preserving `torch.compile(fullgraph=True,
dynamic=True)` and CUDA/HIP Graph capture.

Native cache execution operators (`cache_fetch_`, `cache_put_`, `cache_rebalance_`)
require **NVIDIA SM8x/SM12x** or **AMD RDNA4 (`gfx1200`/`gfx1201`)** on Linux or 64-bit
Windows (see [supported accelerators](../README.md#supported-accelerators)) and raise
`ValueError` on CPU or unsupported GPUs before mutating caller-owned storage.
`slot_cache_storage_specs`, `TieredSlab`, and `SlotCache` also support `meta` and CUDA
`FakeTensorMode` shape tracing.

## Public surface

Exported from `piper_kernels.cache` (not re-exported at top-level `piper_kernels`):

| Symbol | Purpose |
|---|---|
| `TieredSlab` | Paired `(pinned CPU host, GPU device)` `uint8` byte slab descriptor (2-D fixed-stride or 1-D byte arena with static `int64` GPU offsets) |
| `SlotCache` | Frozen handle over `1..N` `TieredSlab`s and caller-owned directory tensors (`item_to_slot` and `item_to_host` are the stable public seam) |
| `SlotCacheSpecs` / `slot_cache_storage_specs` | Exact directory tensor shapes and dtypes for caller-managed allocation |
| `cache_fetch_` | Resolve requested item IDs into device slots, pulling misses from pinned host RAM on GPU |
| `cache_put_` | Single-pass GPU write-through from staging sources to pinned host RAM and VRAM (`policy="s3_fifo"`, `mode="inclusive"`) |
| `cache_rebalance_` | Swap hot offloaded items with coldest resident victims (`policy="ewma"`) |
| `CacheMode` / `CachePolicy` | `Literal["exclusive", "inclusive"]` and `Literal["ewma", "s3_fifo"]` |

## Choosing a mode and policy

| Mode / Policy | Best for | Behavior |
|---|---|---|
| `mode="exclusive"`, `policy="ewma"` | **MoE experts** (`N <= 512`, tight VRAM slot budgets) | Each item exists in exactly one place (VRAM **or** host RAM). Promotions perform in-place full-duplex UVA register swaps (`host[h] <-> device[v]`); EWMA scores + `hysteresis` + scratch slots prevent swap thrashing and support `cache_rebalance_`. |
| `mode="inclusive"`, `policy="s3_fifo"` | **Paged / sparse KV caches** (`N = 4K–100K+` blocks) | Pinned host RAM holds a full backing copy (`item_to_host[id]`); VRAM caches a hot subset with free evictions (0 PCIe write-back). Fixed 10% Small / 90% Main / 90% Ghost rings with 2-bit CLOCK frequencies run in amortized `O(num_requested + num_scratch)` independent of `num_items` (at most one bounded resident-queue pass per step when heavily hot or pinned). |

`mode="inclusive"` with `policy="ewma"` and `mode="exclusive"` with `policy="s3_fifo"` are
also supported by `cache_fetch_`. `cache_put_` requires `mode="inclusive"` and
`policy="s3_fifo"`; `cache_rebalance_` requires `policy="ewma"`.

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
    slots = cache_fetch_(topk_ids, cache, promote=True, max_promote=2, decay=0.99, hysteresis=1.05)
    # Pass `cache.item_to_slot` (or `slots`) to `moe_ffn` over views of `dev_slab`.
    cache_rebalance_(cache, max_swaps=2, hysteresis=1.05)
```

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

- **Multi-slab & 1-D byte arenas:** `SlotCache` accepts `1..N` `TieredSlab`s driven by a
  single directory decision. Each slab side can be a 2-D `uint8` tensor (`[num_slots,
  slot_bytes]`, contiguous or 4-byte-aligned row stride) or a contiguous 1-D `uint8` arena
  indexed by a static `int64` GPU `offsets` tensor with explicit 4-byte-aligned
  `slot_bytes` (supporting mixed-bitrate `ConvRotTrellisTensor` bitstreams).
- **Shared multi-tier tables:** Multiple `SlotCache` handles may share one caller-owned
  `item_to_slot` tensor across disjoint `[slot_base, slot_base + num_resident +
  num_scratch)` ranges (`slot_base + num_resident + num_scratch - 1 <= 2**31 - 1`). Each
  cache only scores, pins, and mutates items owned by its tier.
- **Invalid/sentinel IDs & active pinning:** `requested_ids` and `item_ids` accept `int32`
  or `int64` GPU tensors of any shape. Entries `< 0` or `>= num_items` (checked in 64-bit
  before narrowing) are GPU-side no-ops returning `-1`. All active hits in a step are
  pinned against eviction during that step; unpromoted misses spill into `num_scratch`
  slots. For `policy="ewma"`, scratch slots act as a persistent inclusive EWMA cache
  across `cache_fetch_` and `cache_rebalance_` (delivering zero-PCIe hits on bursty
  repeats while keeping the backing copy in pinned host RAM); for `policy="s3_fifo"`,
  `Small` already provides cross-step caching and scratch slots are transient (cleared at
  the start of the next call).
- **Write-through coherence (`cache_put_`):** `sources` must contain one 2-D GPU `uint8`
  tensor `[item_ids.numel(), slot_bytes]` per slab (disjoint from cache storage). Duplicate
  valid IDs within a single call use last-write-wins with zero write races. When
  `admit=False`, already-resident items still update in VRAM alongside pinned host RAM so
  VRAM never goes stale.
- **Lifecycle resets:** `cache.reset_scores_()` clears policy metadata (EWMA scores/hits
  or S3-FIFO frequencies/ghost) while preserving current residency. `cache.reset_()`
  additionally clears scratch mappings and, in `inclusive` mode, resets resident
  mappings and S3-FIFO queues.
- **Safety:** Every op validates dtypes, devices, alignment, pinning, non-aliasing, and
  target support before mutating caller-owned storage, rejects autograd and
  negated/conjugated views, and contains zero host readbacks or synchronizations on
  inference paths.
