# GPU Slot Caches

`piper_kernels.cache` provides one unified, domain-agnostic, GPU-driven fixed-slot caching
toolkit without host readbacks or synchronizations, preserving
`torch.compile(fullgraph=True, dynamic=True)` and CUDA/HIP Graph capture:

- **Host-less residency directories (`SlotDirectory` + `cache_plan_fetch_` / `cache_plan_put_` /
  `cache_plan_waves_` / `cache_build_wave_map_`):** pure GPU-only residency, eviction, and wave
  planning supporting both `policy="ewma"` (frequency-scored multi-tier residency + wave
  streaming) and `policy="s3_fifo"` (Small/Main/Ghost scan-resistant residency + exclusive put
  planning).
- **Bidirectional GPU↔CPU mailbox exchange (`HostMailbox` + `cache_exchange_slabs_`):**
  caller-owned mapped host ring using non-RMW system-scope `release`/`acquire` polling,
  zero-copy indirect host pointers (`src_ptrs` / `dst_ptrs`), 1-RTT full-duplex in-place swap
  (evict D2H + fetch H2D concurrently), GPU-source `put` swaps, and `timeout_ns` poison
  recovery.

Native cache execution operators (`cache_plan_fetch_`, `cache_plan_put_`, `cache_plan_waves_`,
`cache_build_wave_map_`, `cache_exchange_slabs_`) require **NVIDIA
(`sm80`/`sm86`/`sm89`/`sm120`/`sm121`)** or **AMD RDNA4 (`gfx1200`/`gfx1201`)** on Linux or
64-bit Windows (see [supported accelerators](../README.md#supported-accelerators)) and raise
`ValueError` on CPU or unsupported GPUs before mutating caller-owned storage.
`slot_directory_storage_specs`, `host_mailbox_specs`, `SlotDirectory`, and `HostMailbox` also
support `meta` and CUDA `FakeTensorMode` shape tracing.

## Public surface

Exported from `piper_kernels.cache`:

| Symbol | Purpose |
|---|---|
| `SlotDirectory` | Pure host-less GPU residency directory handle (`policy="ewma"` or `"s3_fifo"`), owning zero byte slabs; supports per-item `invalidate_()` for both policies plus optional multi-tier `tier_resident_counts` / `item_tier`, `ewma`, `copy_scores_from_()`, and `commit_resident_()` for `"ewma"` |
| `SlotDirectorySpecs` / `slot_directory_storage_specs` | Exact metadata tensor shapes and dtypes for caller-managed `SlotDirectory` allocation |
| `ExchangePlan` | Unified GPU plan (`num_ops`, optional `slot_ids`, `fetch_items`, `evict_items`, `src_indices`, `dst_slots`) returned by `cache_plan_fetch_`, `cache_plan_put_`, and `cache_plan_waves_` and accepted directly by `cache_exchange_slabs_(..., plan=...)` |
| `HostMailbox` | Validated GPU handle over a caller-owned mapped host ring (`ring_ptr`, `state[4]`, `.status` poison latch, `scratch_ptrs`, `timeout_ns`) |
| `HostMailboxSpecs` / `host_mailbox_specs` | Exact 64-byte-aligned binary ring wire layout (`max_slabs` up to 16, default 3), field byte offsets, and GPU control tensor shapes |
| `cache_plan_fetch_` | Single-launch GPU fetch planner on `SlotDirectory` (`"ewma"` or `"s3_fifo"`), optionally recording 1-to-1 aligned `evict_items` |
| `cache_plan_put_` | Single-launch GPU put planner on `SlotDirectory(policy="s3_fifo")` with last-write-wins dedup, resident admission/eviction, and non-admitted D2H spill IDs |
| `cache_plan_waves_` | Single-launch O(K) GPU wave planner on `SlotDirectory(policy="ewma")` clearing stale scratch mappings and compacting unique offloaded misses |
| `cache_build_wave_map_` | Single-CTA GPU wave-only `wave_to_slot` map builder for `SlotDirectory` (supports `double_buffer=True`, zero mutations to `item_to_slot`) |
| `cache_exchange_slabs_` | Bidirectional multi-slab (up to `max_slabs <= 16` in 1 doorbell RTT) GPU↔Host byte mover over `HostMailbox`: H2D fetch, D2H save, 1-RTT full-duplex in-place swap, and GPU-source `put` swap |
| `CachePolicy` | `Literal["ewma", "s3_fifo"]` |

## Choosing a policy

| Policy | Best for | Behavior |
|---|---|---|
| `policy="ewma"` | **Read-only hot-subset caching & wave streaming** (e.g., offloaded weights, mixed-tier banks) | `O(1)` global inverse-scale decay + deterministic power-of-32 sampled victims + `hysteresis` + persistent scratch hits + `cache_plan_waves_` / `cache_build_wave_map_` (`double_buffer=True`) + `commit_resident_()`. |
| `policy="s3_fifo"` | **Exclusive read/write fixed-slot pools** (e.g., paged/sparse state caches with `N = 4K–100K+` items) | Fixed 10% Small / 90% Main / 90% Ghost rings with 2-bit CLOCK frequencies, amortized `O(num_requested + num_scratch)`, `cache_plan_fetch_(..., record_evictions=True)` + `cache_plan_put_`. |

## Quick start

### Read-only fetch + 2-stream wave streaming (`policy="ewma"`)

```python
import torch
from piper_kernels.cache import (
    HostMailbox,
    SlotDirectory,
    cache_build_wave_map_,
    cache_exchange_slabs_,
    cache_plan_fetch_,
    cache_plan_waves_,
    host_mailbox_specs,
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

specs = host_mailbox_specs(num_slots=2, max_items=64, max_slabs=3)
# Caller allocates zeroed 64B-aligned mapped host ring of `specs.ring_bytes`, starts host worker,
# and passes its GPU-accessible device pointer in `ring_ptr`:
mailbox = HostMailbox(device=device, ring_ptr=ring_ptr, specs=specs)

with torch.inference_mode():
    # Decode: plan on GPU (bounds-checked per-partition subrange), then H2D fetch via mailbox.
    plan = cache_plan_fetch_(
        topk_ids,
        directory,
        item_offset=layer_idx * 128,
        item_count=128,
        max_promote=2,
    )
    cache_exchange_slabs_(
        dev_slabs,
        mailbox,
        plan=plan,
        slot_offsets=dev_offsets,
        slot_bytes=slab_bytes,
        item_bytes=item_bytes,
        tag=layer_idx,
    )

    # Prefill waves: plan misses, build double-buffered wave map, stream chunks into scratch.
    wave_plan = cache_plan_waves_(
        topk_ids,
        directory,
        item_offset=layer_idx * 128,
        item_count=128,
    )
    wave_map = cache_build_wave_map_(wave_plan, directory, wave=0, double_buffer=True)
    cache_exchange_slabs_(
        dev_slabs,
        mailbox,
        plan=wave_plan,
        slot_start=directory.num_resident,
        slice_start=0,
        slice_len=chunk_slots,
        slot_offsets=dev_offsets,
        slot_bytes=slab_bytes,
        item_bytes=item_bytes,
        tag=layer_idx,
    )
```

### Exclusive read/write fetch & put (`policy="s3_fifo"` + 1-RTT full-duplex swap)

```python
import torch
from piper_kernels.cache import (
    SlotDirectory,
    cache_exchange_slabs_,
    cache_plan_fetch_,
    cache_plan_put_,
)

directory = SlotDirectory.empty(
    num_items=65536,
    num_resident=4096,
    num_scratch=64,
    policy="s3_fifo",
    device=device,
)

with torch.inference_mode():
    # Commit newly produced GPU items: VRAM-only (0 CPU wakeups) when no victims are evicted,
    # in-place D2H victim save + VRAM write on eviction, or direct D2H spill when not admitted.
    put_plan = cache_plan_put_(commit_ids, directory, admit=True)
    cache_exchange_slabs_(
        dev_slabs,
        mailbox,
        plan=put_plan,
        put_sources=staging_sources,
    )

    # Fetch missing items with 1-to-1 aligned evicted victims: 1 doorbell round-trip +
    # full-duplex simultaneous D2H victim save & H2D miss load in one GPU kernel!
    fetch_plan = cache_plan_fetch_(topk_block_ids, directory, record_evictions=True)
    cache_exchange_slabs_(
        dev_slabs,
        mailbox,
        plan=fetch_plan,
    )
```

## HostMailbox wire contract

`host_mailbox_specs(num_slots=2, max_items=64, max_slabs=3)` (supporting `1 <= max_slabs <= 16`)
defines the exact 64-byte-aligned per-slot wire layout shared between GPU kernels and the
caller's host polling worker:

- **Host memory coherence:** Allocate the ring in fine-grained, system-coherent mapped host
  memory (`cudaHostAllocMapped` on CUDA; **`hipHostMallocCoherent`** on AMD ROCm/HIP). Do not
  use non-coherent mapped buffers on ROCm, as GPU system-scope `release`/`acquire` polling
  requires coherent host visibility over PCIe.
- **Cacheline 0 (GPU → CPU):** `req_seq: int64` (offset 0, release-store after writing header
  and item IDs), `num_fetch: int32` (8), `num_evict: int32` (12), `num_slabs: int32` (16),
  `tag: int32` (20), `flags: int32` (24), `promoted_mask: uint64[4]` (offset 32,
  `specs.off_promoted_mask`, packed into Cacheline 0 padding with 0 extra bytes in `slot_bytes`
  and 0 extra PCIe traffic; bit `i` = `(promoted_mask[i >> 6] >> (i & 63)) & 1` is set iff
  `fetch_items[i]` landed in a resident slot `< num_resident`).
- **Cacheline 1 (CPU → GPU):** `ack_seq: int64` (offset 64, release-store after populating
  `src_ptrs`/`dst_ptrs` and `status`), `status: int32` (72, `0` = OK, nonzero = error sentinel;
  on nonzero `status`, the GPU latches `mailbox.status` and short-circuits without executing
  copies or signaling `done_seq`, so host workers must not wait for `done_seq` on error).
- **Cacheline 2 (GPU → CPU):** `done_seq: int64` (offset 128, release-store after all GPU
  blocks finish reading `src_ptrs` and flushing D2H writes to `dst_ptrs`, allowing the host
  worker to drop read/write pins or drain bounce buffers).
- **Cacheline 3 (CPU → GPU):** `free_gen: int64` (offset 192, exact-equality generation counter
  written by the host worker as `gen + 1` once a ring slot's post-`done_seq` cleanup finishes,
  polled by the GPU when reusing that ring slot for generation `gen >= 1`).
- **Payload arrays (64-byte aligned from offset 256):** `fetch_items: int32[max_items]`,
  `evict_items: int32[max_items]`, `src_ptrs: uint64[max_slabs, max_items]`,
  `dst_ptrs: uint64[max_slabs, max_items]`. Pointers are GPU-accessible device addresses (`0`
  skips that item/direction); the host worker transparently returns direct mapped pinned
  pointers for zero-copy hits or bounce-buffer pointers for pageable/storage fallback.
- **Pointer alignment for 128-bit vector transfers:** For any slab whose `slot_bytes` and base
  address (`slab.data_ptr()`) are multiples of 16 bytes (and whose row stride `slab.stride(0)`
  is a multiple of 16 bytes for 2-D slabs), `cache_exchange_slabs_` issues 128-bit
  (`v4`/`b128`) streaming loads/stores on both NVIDIA and AMD RDNA4, and **requires nonzero
  `src_ptrs`/`dst_ptrs` (and any `slot_offsets` entries) for that slab to be 16-byte aligned**
  (4-byte alignment suffices when `slot_bytes`, `slab.stride(0)`, or `slab.data_ptr()` is not
  16-byte aligned).

## Layout, validation, and graph contracts

- **Zero-work fast paths:** `cache_exchange_slabs_` exits immediately on GPU without signaling
  the host worker when `slice_start >= num_ops[0]`, when all item IDs in the slice are `< 0`,
  or on GPU-source `put` steps with zero evictions.
- **Fault / timeout poison latch:** On poll timeout or nonzero host `status`, `HostMailbox`
  latches the failing step into `mailbox.status` (`state[2:3]` of the 4-element `int64`
  `state` buffer). All subsequent launches on that mailbox short-circuit immediately so
  captured CUDA/HIP Graphs never hang or trip Windows WDDM TDR. Never clear `status` alone —
  synchronize both GPU and host worker and recreate or zero both the ring and `mailbox.state`.
- **Deadlock-free 2-launch architecture & automatic chunking:** Every exchange runs a 1-CTA
  doorbell followed by bounded multi-CTA copy launches (overlapped via hardware PDL on
  `sm120`/`sm121` and stream-ordered on `sm80`–`sm89` and `gfx1200`/`gfx1201`), avoiding
  multi-CTA cooperative spin-deadlocks on smaller GPUs and Windows WDDM while leaving SMs free
  for concurrent compute streams. When `len(slabs) > 3` (up to `max_slabs <= 16`), one
  doorbell RTT resolves all slabs and the GPU chunks copy launches in groups of 3 slabs,
  publishing `done_seq` on the final chunk. Likewise, when a plan or `slice_len` exceeds
  `mailbox.specs.max_items`, `cache_exchange_slabs_` automatically chunks the transfer across
  back-to-back `max_items` slices without truncating (unused trailing chunks exit on GPU with
  zero host wakeups).
- **Single-stream `HostMailbox` ownership:** Each `HostMailbox` owns one GPU `state[4]` and one
  `scratch_ptrs` buffer, so concurrent GPU streams must each own their own `HostMailbox`.
  `num_slots >= 2` pipelines consecutive exchanges on that single stream against CPU
  post-`done_seq` cleanup (bounce drain / pin release) on earlier ring slots.
- **Exclusive ownership of resident vs. scratch slots:** In `cache_plan_fetch_`, promoted items
  receive local slots `< directory.num_resident` while temporary scratch spill items receive
  slots `>= directory.num_resident` (and always report `evict_items[i] == -1`). `ExchangePlan`
  carries `num_resident` automatically into `cache_exchange_slabs_` (or pass `num_resident=`
  explicitly for raw tensors), which sets bit `i` in Cacheline 0 `promoted_mask` iff
  `fetch_items[i]` landed in a resident slot. Exclusive host stores must keep `src_ptrs` alive
  through `ack_seq` → `done_seq` and, upon observing `done_seq` (with `status == 0`), release
  `fetch_items[i]` iff bit `i` of `promoted_mask` is `1` (covering both swaps and promotions
  into empty resident slots) and retain `fetch_items[i]` iff bit `i` is `0` (temporary scratch).
- **Lifecycle resets, per-item invalidation & score transfer:** `invalidate_(items)`
  (step-boundary, zero host readbacks, supported for both `"s3_fifo"` and `"ewma"`) clears
  matching resident and scratch mappings owned by the directory, reclaims vacated S3-FIFO slots
  directly onto `free_stack` while compacting Small/Main rings and clearing matching Ghost
  entries (or lowers the EWMA empty-slot cursor and zeros `ewma[items]`), treats empty,
  duplicate, or untracked IDs as no-ops, and validates `[0, num_items)` on Python sequences
  while ignoring out-of-range GPU tensor sentinels (such as `-1` padding); `clear_scratch_()`
  clears scratch mappings while keeping resident slots and policy state intact;
  `reset_scores_()` resets policy scores/stamps/ghost state while keeping residency intact;
  `copy_scores_from_(other)` (`policy="ewma"` only) copies both `ewma` and its internal scale
  state onto a rebuilt directory (e.g., after shifting `tier_resident_counts` or
  `num_resident`) with zero host readbacks while leaving residency and cursor/pin metadata
  intact; `reset_()` clears all mappings and resets policy state.
