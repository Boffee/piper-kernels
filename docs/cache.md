# GPU Slot Caches

`piper_kernels.cache` provides two clean, GPU-driven fixed-slot cache abstractions without host
readbacks or synchronization, preserving `torch.compile(fullgraph=True, dynamic=True)` and
CUDA/HIP Graph capture:

- **Host-less residency directories + predicated slab scatter (`SlotDirectory` +
  `cache_plan_fetch_` / `cache_plan_waves_` / `cache_build_wave_map_` /
  `cache_scatter_slabs_`):** pure GPU-only EWMA residency/eviction planning separated from byte
  transport for immutable externally staged stores (such as 4-tier VRAM → RAM → NVMe weight
  offload using small pinned staging buffers).
- **Inclusive pinned-host ↔ device UVA caches (`SlotCache` + `cache_fetch_` / `cache_put_`):**
  self-contained S3-FIFO write-through UVA transport for mutable GPU-produced caches (such as
  paged/sparse KV pools where pinned host RAM holds a backing copy and VRAM caches a hot subset
  with free evictions).

Native cache execution operators (`cache_fetch_`, `cache_put_`, `cache_plan_fetch_`,
`cache_plan_waves_`, `cache_build_wave_map_`, `cache_scatter_slabs_`) require **NVIDIA
(`sm80`/`sm86`/`sm89`/`sm120`/`sm121`)** or **AMD RDNA4 (`gfx1200`/`gfx1201`)** on Linux or
64-bit Windows (see [supported accelerators](../README.md#supported-accelerators)) and raise
`ValueError` on CPU or unsupported GPUs before mutating caller-owned storage.
`slot_cache_storage_specs`, `slot_directory_storage_specs`, `TieredSlab`, `SlotCache`, and
`SlotDirectory` also support `meta` and CUDA `FakeTensorMode` shape tracing.

## Public surface

Exported from `piper_kernels.cache`:

| Symbol | Purpose |
|---|---|
| `SlotDirectory` | Pure host-less GPU residency directory handle (`policy="ewma"`), owning zero byte slabs, optional multi-tier `tier_resident_counts` / `item_tier`, read-only `ewma` / `slot_to_item` accessors, and zero-readback `commit_resident_()` |
| `SlotDirectorySpecs` / `slot_directory_storage_specs` | Exact metadata tensor shapes and dtypes for caller-managed `SlotDirectory` allocation |
| `FetchPlan` | GPU fetch plan (`slot_ids`, `miss_items`, directory-local `dst_slots`, `num_misses`) returned by `cache_plan_fetch_` |
| `WavePlan` | GPU active-miss plan (`miss_items` padded with `-1`, plus `num_misses`) returned by `cache_plan_waves_` |
| `cache_plan_fetch_` | Single-launch O(K) GPU EWMA fetch planner on `SlotDirectory` writing `(miss_items, dst_slots, num_misses)` strictly in VRAM without re-staging active scratch hits |
| `cache_plan_waves_` | Single-launch O(K) GPU planner on `SlotDirectory` that clears stale persistent scratch mappings, compacts unique active offloaded misses, and optionally updates EWMA via O(1) inverse-scale decay |
| `cache_build_wave_map_` | Single-CTA GPU wave-only `wave_to_slot` map builder for `SlotDirectory` (supports `double_buffer=True`, zero mutations to `item_to_slot`) |
| `cache_scatter_slabs_` | Pure GPU-predicated pinned-host → VRAM scatter over 1..N slabs (indexed `dst_slots` or consecutive `dst_slot_start`, optional per-item `item_bytes`, zero PCIe reads on empty chunks) |
| `TieredSlab` | Paired `(pinned CPU host, GPU device)` `uint8` byte slab descriptor (2-D fixed-stride or 1-D byte arena with static `int64` GPU offsets) |
| `SlotCache` | Frozen handle over `1..N` `TieredSlab`s and caller-owned inclusive S3-FIFO directory tensors (`item_to_slot` and `item_to_host` are the stable public seam) |
| `SlotCacheSpecs` / `slot_cache_storage_specs` | Exact directory tensor shapes and dtypes for caller-managed `SlotCache` allocation |
| `cache_fetch_` | Resolve requested item IDs into device slots, pulling misses H2D from pinned host RAM on GPU (`SlotCache`, `policy="s3_fifo"`) |
| `cache_put_` | Single-pass GPU write-through from staging sources to pinned host RAM and VRAM (`SlotCache`, `policy="s3_fifo"`) |
| `CachePolicy` | `Literal["ewma", "s3_fifo"]` |

## Choosing the right abstraction

| Abstraction | Best for | Behavior |
|---|---|---|
| `SlotDirectory` (`policy="ewma"`) + `cache_scatter_slabs_` | **Immutable weight offload** (e.g., 4-tier VRAM → RAM → NVMe MoE banks, mixed-bitrate tiers) | Separates GPU residency decisions from byte transport (zero multi-GB pinned slabs, zero D2H writeback swaps). `O(1)` global inverse-scale decay + deterministic power-of-32 sampled victims (exact scan for tiers `<= 32` slots) + `hysteresis` + persistent inclusive scratch keep `cache_plan_fetch_` `O(num_requested)` independent of `num_items`/`num_resident`. |
| `SlotCache` (`policy="s3_fifo"`) + `cache_fetch_` / `cache_put_` | **Mutable paged / sparse KV caches** (`N = 4K–100K+` blocks) | Inclusive write-through: pinned host RAM holds a full backing copy (`item_to_host[id]`) and VRAM caches a hot subset with free evictions (0 PCIe write-back). Fixed 10% Small / 90% Main / 90% Ghost rings with 2-bit CLOCK frequencies run in amortized `O(num_requested + num_scratch)` independent of `num_items` with zero host syncs. |

## Quick start

### Host-staged immutable weight offload (`SlotDirectory` + `cache_scatter_slabs_`)

For immutable weights backed by an external host/NVMe store and small pinned staging buffers,
separate GPU directory planning from predicated slab scatter:

```python
import torch
from piper_kernels.cache import (
    SlotDirectory,
    cache_build_wave_map_,
    cache_plan_fetch_,
    cache_plan_waves_,
    cache_scatter_slabs_,
)

device = torch.device("cuda")
directory = SlotDirectory.empty(
    num_items=1024,
    num_resident=128,
    num_scratch=16,
    policy="ewma",
    device=device,
    initial_resident_items=list(range(128)),
)

with torch.inference_mode():
    # Pre-allocated GPU buffers (disjoint slices of one control tensor allow 1 tiny D2H copy).
    ctrl = torch.empty((1 + 16,), dtype=torch.int32, device=device)
    dst_slots = torch.empty((16,), dtype=torch.int32, device=device)

    # Decode: plan on GPU (bounds-checked per-layer subrange), stage misses on host, scatter to VRAM.
    plan = cache_plan_fetch_(
        topk_ids,
        directory,
        item_offset=layer_idx * 128,
        item_count=128,
        max_promote=2,
        out_num_misses=ctrl[:1],
        out_miss_items=ctrl[1:],
        out_dst_slots=dst_slots,
    )
    # Caller copies `ctrl` D2H async, stages chunk into pinned `staging_slabs`, then scatters:
    cache_scatter_slabs_(
        staging_slabs,
        dev_slabs,
        num_items=plan.num_misses,
        dst_offsets=dev_offsets,
        item_ids=plan.miss_items,
        item_bytes=item_bytes,
        dst_slots=plan.dst_slots,
        slice_start=0,
        slice_len=chunk_slots,
    )

    # Prefill waves: plan misses, build wave map once per wave, scatter chunks into scratch.
    wave_plan = cache_plan_waves_(
        topk_ids,
        directory,
        item_offset=layer_idx * 128,
        item_count=128,
        out_num_misses=ctrl[:1],
        out_miss_items=ctrl[1:],
    )
    wave_map = cache_build_wave_map_(wave_plan, directory, wave=0, double_buffer=True)
    cache_scatter_slabs_(
        staging_slabs,
        dev_slabs,
        num_items=wave_plan.num_misses,
        dst_offsets=dev_offsets,
        item_ids=wave_plan.miss_items,
        item_bytes=item_bytes,
        dst_slots=None,
        dst_slot_start=directory.num_resident,
        slice_start=0,
        slice_len=chunk_slots,
    )

# Step-boundary rebalance: caller transfers hot items to victim VRAM slots, then commits atomically.
directory.commit_resident_(promoted_items, victim_slots)
```

Pass `double_buffer=True` to `cache_build_wave_map_` (requires even `directory.num_scratch >= 2`)
to alternate between scratch halves `[0..H)` and `[H..2H)` (`H = directory.num_scratch // 2`,
`base = (wave & 1) * H`) and overlap `moe_ffn` on a compute stream with staging/scattering the
next wave on a copy stream using two alternating `out=` buffers (`wave_maps[w & 1]`). Because
`cache_plan_waves_` unconditionally clears stale persistent scratch mappings in-kernel before
scanning and `cache_build_wave_map_` never mutates `directory.item_to_slot`, Wave 0 stays
strictly resident-only and race-free across eager calls and CUDA/HIP Graph replays.

### Paged / sparse KV cache (`SlotCache` + `s3_fifo` + `cache_put_`)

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

- **Host-less `SlotDirectory` contracts:**
  - `SlotDirectory` owns pure GPU metadata (zero byte slabs) and supports optional multi-tier
    resident partitions via `tier_resident_counts` + `item_tier: int32[num_items]` (`0..T-1` for
    evictable tiers, `-1` for unowned or resident-only items excluded from eviction and miss
    planning).
  - `cache_plan_fetch_` and `cache_plan_waves_` accept bounds-checked local-to-global ID windows
    `(item_offset, item_count)` (out-of-range positive IDs `>= item_count` map to `-1` and never
    touch neighboring partitions) and caller-owned GPU output buffers (`out_miss_items`,
    `out_dst_slots`, `out_num_misses`), allowing disjoint slices of a single packed control tensor
    (`ctrl[:1]` + `ctrl[1:]`). When running under `torch.inference_mode()`, allocate any packed
    control buffer inside `torch.inference_mode()` (or pass separate tensors) so slice views
    remain mutable.
  - `cache_plan_fetch_` preserves active scratch hits in-place without emitting them into
    `miss_items`, and writes directory-local `dst_slots` in `[0, num_resident + num_scratch)`
    (ready to pass directly to `cache_scatter_slabs_`).
  - `directory.commit_resident_(items, resident_slots)` atomically updates resident placements,
    evicts replaced occupants, clears promoted scratch or moved resident entries, and lowers
    `empty_cursor` without host readbacks.
- **Predicated multi-slab scatter (`cache_scatter_slabs_`):**
  - Pure pinned-host → GPU byte transport over `[slice_start, slice_start + slice_len)` with zero
    directory or wave-map side effects; fuses up to 3 slabs per Triton launch and caps the grid to
    the vendor-tuned `scatter_max_grid` (16 CTAs by default) to saturate PCIe without hogging SMs.
  - Supports 2-D `uint8` slabs (4-byte-aligned width/stride) and contiguous 1-D `uint8` arenas
    with static `int64` GPU `dst_offsets`, indexed (`dst_slots`) or contiguous (`dst_slot_start`)
    destination placement, and optional per-item `item_bytes[k]` (copying exact byte lengths,
    including non-4-byte-aligned tails, without touching trailing padding or guard bytes).
  - Exits immediately with zero PCIe reads and zero VRAM writes when `slice_start >= num_items[0]`.
- **Inclusive `SlotCache` multi-slab & 1-D byte arenas:**
  - `SlotCache` accepts `1..N` `TieredSlab`s driven by one S3-FIFO directory decision (fused into
    1 H2D UVA launch per group of up to 3 slabs, with SM100+ PDL overlap). Each slab side can be a
    2-D `uint8` tensor (`[num_slots, slot_bytes]`, contiguous or 4-byte-aligned row stride) or a
    contiguous 1-D `uint8` arena indexed by a static `int64` GPU `offsets` tensor with explicit
    4-byte-aligned `slot_bytes`.
  - Multiple `SlotCache` or `SlotDirectory` handles may share one caller-owned `item_to_slot`
    tensor across disjoint `[slot_base, slot_base + num_resident + num_scratch)` ranges
    (`slot_base + num_resident + num_scratch - 1 <= 2**31 - 1`).
  - `cache_put_` accepts one 2-D GPU `uint8` source `[item_ids.numel(), slot_bytes]` per slab
    (disjoint from cache storage). Duplicate valid IDs within one call use last-write-wins with
    zero write races; when `admit=False`, already-resident items still update in VRAM alongside
    pinned host RAM so VRAM never goes stale.
- **Invalid/sentinel IDs & lifecycle resets:**
  - `requested_ids` and `item_ids` accept `int32` or `int64` GPU tensors of any shape. Entries
    `< 0` or out of bounds (checked in 64-bit before narrowing) are GPU-side no-ops returning `-1`.
  - `clear_scratch_()` clears only scratch mappings while preserving resident slots and policy
    scores; `reset_scores_()` resets policy metadata while keeping residency intact; `reset_()`
    additionally clears scratch and resident mappings (and resets S3-FIFO rings / EWMA cursor).
