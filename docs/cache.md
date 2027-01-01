# GPU Slot Caches & HostMailbox Wire Protocol

`piper_kernels.cache` provides host-less GPU slot-residency directories (`SlotDirectory`) and
bidirectional GPU↔CPU slab exchange (`HostMailbox` + `cache_exchange_slabs_`) with zero host
readbacks or synchronizations, preserving `torch.compile(fullgraph=True, dynamic=True)` and
CUDA/HIP Graph capture. See [`piper_kernels.cache`](../src/piper_kernels/cache/__init__.py)
docstrings and [tests/public_api_snapshot.txt](../tests/public_api_snapshot.txt) for exact
signatures.

Native cache ops follow [supported accelerators](../README.md#supported-accelerators)
(raising `ValueError` on CPU or unsupported GPUs before mutating storage).
`slot_directory_storage_specs` and `host_mailbox_specs` run on CPU, and `SlotDirectory` /
`HostMailbox` support `meta` and CUDA `FakeTensorMode` tracing.

## Policies

| Policy | Best for | Behavior |
|---|---|---|
| `policy="ewma"` | Read-only hot-subset caching & wave streaming (e.g. offloaded weights) | `O(1)` inverse-scale decay + power-of-32 sampled victims + `hysteresis` + persistent scratch + `cache_plan_waves_` / `cache_build_wave_map_` (`double_buffer=True`) + `commit_resident_()` / `copy_scores_from_()`. |
| `policy="s3_fifo"` | Exclusive read/write fixed-slot pools (`N = 4K–100K+` items) | 10% Small / 90% Main / 90% Ghost rings with 2-bit CLOCK frequencies, amortized `O(num_requested + num_scratch)`, `cache_plan_fetch_(..., record_evictions=True)` + `cache_plan_put_`. |

## Typical call sequence

```python
import torch
from piper_kernels.cache import (
    HostMailbox,
    SlotDirectory,
    cache_exchange_slabs_,
    cache_plan_fetch_,
    cache_plan_put_,
    host_mailbox_specs,
)

device = torch.device("cuda")
directory = SlotDirectory.empty(
    num_items=65536, num_resident=4096, num_scratch=64, policy="s3_fifo", device=device
)
specs = host_mailbox_specs(num_slots=2, max_items=64, max_slabs=3)
# Caller allocates zeroed 64B-aligned coherent mapped host ring of `specs.ring_bytes`:
mailbox = HostMailbox(device=device, ring_ptr=ring_ptr, specs=specs)

with torch.inference_mode():
    put_plan = cache_plan_put_(commit_ids, directory, admit=True)
    cache_exchange_slabs_(dev_slabs, mailbox, plan=put_plan, put_sources=staging_sources)
    fetch_plan = cache_plan_fetch_(topk_ids, directory, record_evictions=True)
    cache_exchange_slabs_(dev_slabs, mailbox, plan=fetch_plan)
```

## HostMailbox wire contract

`host_mailbox_specs(num_slots=2, max_items=64, max_slabs=3)` (`16 <= max_items <= 2048` power
of two, `1 <= max_slabs <= 16`) defines the 64-byte-aligned per-slot wire layout shared
between GPU kernels and the caller's host polling worker:

- **Host memory coherence:** Allocate the ring in fine-grained, system-coherent mapped host
  memory (`cudaHostAllocMapped` on CUDA; **`hipHostMallocCoherent`** on AMD ROCm/HIP). Do not
  use non-coherent mapped buffers on ROCm—system-scope `release`/`acquire` polling requires
  coherent PCIe visibility.
- **Cacheline 0 (GPU → CPU):** `req_seq: int64` (offset `0`, release-store after writing header
  and payload arrays), `num_fetch: int32` (`8`), `num_evict: int32` (`12`), `num_slabs: int32`
  (`16`), `tag: int32` (`20`), `flags: int32` (`24`); bytes `28..63` are reserved padding.
- **Cacheline 1 (CPU → GPU):** `ack_seq: int64` (offset `64`, release-store after populating
  `src_ptrs`/`dst_ptrs` and `status`), `status: int32` (`72`; `0` = OK, nonzero = error
  sentinel). On nonzero `status`, the GPU latches the poison/fault state and short-circuits
  without executing copies or signaling `done_seq`—host workers must not wait for `done_seq` on
  error.
- **Cacheline 2 (GPU → CPU):** `done_seq: int64` (offset `128`, release-store after all GPU
  blocks finish reading `src_ptrs` and flushing D2H writes to `dst_ptrs`, allowing the host
  worker to drop read/write pins or drain bounce buffers).
- **Cacheline 3 (CPU → GPU):** `free_gen: int64` (offset `192`, exact-equality generation
  counter written by the host worker as `gen + 1` once post-`done_seq` cleanup finishes, polled
  by the GPU when reusing that ring slot for generation `gen >= 1`).
- **Payload arrays (64-byte aligned from offset `256`):** `fetch_items: int32[max_items]`
  (offset `256`), `evict_items: int32[max_items]` (`specs.off_evict_items`),
  `promoted_flags: uint8[max_items]` (`specs.off_promoted_flags`; for `i in [0, num_fetch)`,
  byte `i` is `1` iff `fetch_items[i]` landed in a resident slot `< num_resident`, else `0`),
  `src_ptrs: uint64[max_slabs, max_items]` (`specs.off_src_ptrs`), and
  `dst_ptrs: uint64[max_slabs, max_items]` (`specs.off_dst_ptrs`). Pointers are GPU-accessible
  device addresses (`0` skips that item/direction); the host worker returns direct mapped
  pinned pointers for zero-copy hits or bounce-buffer pointers for pageable/storage fallback.
- **Ring-trailer fault cacheline (GPU → CPU, offset `specs.off_fault = num_slots * slot_bytes`):**
  A dedicated 64-byte cacheline at the end of the ring (`specs.ring_bytes = specs.off_fault + 64`)
  holding a single zero-initialized `int64` fault latch (`0` when healthy, never written on the
  happy path so CPU threads read it from L1-Shared cache with zero false sharing). On any GPU
  fault, the doorbell release-stores `(seq << 8) | fault_code` once (`1` = `ack_seq` timeout,
  `2` = `free_gen` timeout, `3` = nonzero host `status`, `4` = submit while non-blocking
  exchange pending, `5` = invalid `complete_()` pending state). Host status checks can poll this
  word lock-free with zero GPU syncs (even while the worker thread is stalled); workers should
  poll it in both the `req_seq` idle loop (aborting before staging a poisoned request) and the
  `done_seq` wait loop, re-checking `done_seq == expected_seq` once after observing a nonzero
  fault word (Acquire) so a completed request `N` commits cleanly if request `N + 1` immediately
  faulted.
- **128-bit vector transfer alignment:** For any slab whose `slot_bytes`, `slab.data_ptr()`,
  and (for 2-D slabs) `slab.stride(0)` are multiples of 16 bytes, `cache_exchange_slabs_`
  issues 128-bit (`v4`/`b128`) streaming loads/stores on NVIDIA and AMD RDNA4 and **requires
  nonzero `src_ptrs`/`dst_ptrs` (and `slot_offsets` entries) for that slab to be 16-byte
  aligned** (4-byte alignment suffices otherwise).

## Runtime, graph & ownership contracts

- **Zero-work fast paths:** `cache_exchange_slabs_` exits on GPU without signaling the host
  worker when `slice_start >= num_ops[0]`, all slice item IDs are `< 0`, or a GPU-source `put`
  has zero evictions.
- **Fault / timeout poison latch:** On any poll timeout, nonzero host `status`, or split-phase
  misuse, `HostMailbox` poisons GPU `state[2]` (`active_seq = -2` in
  `int64[3] = [seq, arrive, active_seq]`) and release-stores packed `(seq << 8) | fault_code`
  once into mapped host `ring[specs.off_fault]`. All subsequent launches short-circuit
  immediately (preserving the first fault and never hanging captured CUDA/HIP Graphs or
  tripping Windows WDDM TDR), while the host observes the fault immediately with zero GPU
  synchronizations. Never clear the latch alone—synchronize both GPU and host worker, then
  recreate or zero both the ring and `mailbox.state`.
- **Deadlock-free 2-launch design, single-stream split & auto-chunking:** Every synchronous
  exchange runs a 1-CTA doorbell followed by bounded multi-CTA copy launches (PDL-overlapped on
  `sm120`/`sm121`, stream-ordered on `sm80`–`sm89` and `gfx1200`/`gfx1201`), avoiding
  cooperative spin-deadlocks on smaller GPUs and Windows WDDM while leaving SMs free for compute
  streams. `len(slabs) > 3` (up to `max_slabs <= 16`) resolves all slabs in 1 doorbell RTT and
  chunks copy launches in groups of 3 (publishing `done_seq` on the final chunk); slices
  exceeding `specs.max_items` auto-chunk into back-to-back `max_items` slices (unused trailing
  chunks exit with 0 host wakeups). For single-stream overlap of host RAM/NVMe preparation behind
  GPU compute (without side streams or cross-stream events), call
  `pending = cache_exchange_slabs_(..., non_blocking=True)` (single-chunk `<= specs.max_items`,
  rings `req_seq` with `promoted_flags` and returns a `PendingExchange` immediately) followed by
  `pending.complete_()` (polls `ack_seq`, runs D2H/H2D slab copies, and rings `done_seq`) on the
  same GPU stream. `PendingExchange` is single-use—calling `complete_()` twice raises
  `RuntimeError` and drops references on completion. Strict single-in-flight ordering is enforced
  on GPU via `mailbox.state[2]` (`active_seq`) for host-backed plans (`fetch_items` or
  `evict_items` present with a non-empty slice): starting another exchange while a non-blocking
  submission is pending poisons `active_seq = -2` and publishes the fault to
  `ring[specs.off_fault]` cleanly instead of deadlocking (host-less VRAM-only `put_sources` plans
  bypass the doorbell and run their copy in `complete_()`).
- **Exclusive resident vs. scratch handoff (`promoted_flags`):** Promoted items land in local
  slots `< directory.num_resident` while temporary scratch spills land in `>= num_resident`
  (always reporting `evict_items[i] == -1`). `ExchangePlan` carries `num_resident` into
  `cache_exchange_slabs_`, setting byte `i` of `promoted_flags` (`uint8[max_items]`) to `1`
  iff `fetch_items[i]` landed in a resident slot (for `i in [0, num_fetch)`). Exclusive host
  stores must keep `src_ptrs` alive through `ack_seq` → `done_seq`, then on `done_seq`
  (`status == 0`) release `fetch_items[i]` iff `promoted_flags[i] != 0` and retain it iff `0`.
- **Stream ownership & lifecycle methods:** See `HostMailbox` (one mailbox per concurrent GPU
  stream) and `SlotDirectory` (`invalidate_`, `clear_scratch_`, `reset_scores_`,
  `copy_scores_from_`, `reset_`) docstrings in [`piper_kernels.cache`](../src/piper_kernels/cache/_cache.py).
