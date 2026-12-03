# Attention

Piper's attention operators approximate attention through quantization. Choose the
operator for your model's semantics, then check quality on representative inputs.
All quantized attention compute operators (`piper_attention`,
`SparsePiperAttention`, `freeze_kv_chunks_`, `piper_attention_decode`,
`freeze_trellis_kv_pages_`, and `trellis_attention_decode`) require
a supported GPU and raise `ValueError` on CPU or unsupported GPUs before mutating
caller-owned storage (`meta` and CUDA `FakeTensorMode` shape tracing remain
supported; `reference.py` modules provide parity oracles, not runtime fallbacks).

| Operator | Use when | Q/K/V layout | Input dtype |
|---|---|---|---|
| `projected_attention` | Full stateless attention block (Q/K/V/O projections, optional QK-Norm, RoPE, dense/sparse attention, bounded query chunking, head slicing, residual update) | `[batch, sequence, features]` | FP16, BF16 (FP32/FP64 with `attention="sdpa"`) |
| `piper_attention` | Every query attends all keys, or causal / sliding-window attention is needed | `[batch, heads, sequence, features]` | FP16, BF16 |
| `piper_attention_decode` | Decoding, MTP verification, or offset-causal chunked prefill against a frozen `PiperKVChunkPool` plus live tail | Query `[batch, q_heads, seq_q, features]`; chunked pool + `[batch, kv_heads, tail_cap, features]` | FP16, BF16 |
| `trellis_attention_decode` | Dense paged or 4-token micro-block sparse decoding against a `TrellisKVPagePool` (`2..6 bpw`, `D=128/256`, optional live tail & learned `sinks`) | Query `[batch, q_heads, seq_q, features]`; paged pool (`16`/`32`/`64` tok/page) + optional `[batch, kv_heads, tail_cap, features]` | FP16, BF16 |
| `SparsePiperAttention` | The model supplies a block layout and per-head sparse budgets | `[batch, sequence, heads, features]` | FP16, BF16, FP32 |

Dense `piper_attention`, `SparsePiperAttention`, and `PiperKVChunkPool` require head
dimensions of 64 or 128 (`TrellisKVPagePool` supports 128 or 256); all require a
contiguous final feature dimension (outer dimensions may be strided), matching operand
devices, and are inference-only (use detached inputs or run under `torch.no_grad()` /
`torch.inference_mode()`). `piper_attention` and `SparsePiperAttention` require matching
Q/K/V dtypes and return the query shape and dtype (`piper_attention` also returns
optional FP32 natural-log `lse` when `return_lse=True`), whereas `piper_attention_decode`
and `trellis_attention_decode` read quantized KV pool buffers plus an optional
query-dtype tail and can also return FP32 natural-log `lse` via `return_lse=True`.

## Dense attention

This example runs on a supported GPU (`piper_attention` requires NVIDIA SM8x/SM12x
or AMD RDNA4). CPU and unsupported GPUs raise `ValueError`.

```python
import torch
from piper_kernels import piper_attention

device = "cuda"
q = torch.randn(1, 4, 65, 64, device=device, dtype=torch.float16)
k = torch.randn(1, 2, 97, 64, device=device, dtype=torch.float16)
v = torch.randn_like(k)

with torch.inference_mode():
    output = piper_attention(q, k, v)  # [1, 4, 65, 64], grouped-query attention
    causal = piper_attention(q, q, q, is_causal=True)
    windowed, lse = piper_attention(q, k, v, window_left=15, window_right=4, return_lse=True)
```

Non-causal calls allow different query and key lengths. K and V must have the same
shape, and all sequences must be nonempty. Causal calls require equal query/key
lengths; there is no offset-causal decoding mode. `piper_attention` accepts optional
inclusive sliding-window bounds `window_left: int | None = None` and
`window_right: int | None = None` (nonnegative integers or `None` for unlimited):
query `i` attends key `j` iff `(window_left is None or j >= i - window_left)` and
`(eff_right is None or j <= i + eff_right)` where `eff_right = 0` when
`is_causal=True` (caps any positive `window_right` to `0`) and `eff_right = window_right`
otherwise. Queries whose visible key set is empty return `0.0` output and `-inf` LSE.
`scale` defaults to `head_dim**-0.5` and, when supplied, must be finite and positive.
This entry point does not accept arbitrary attention masks or dropout.

Piper infers grouped-query attention from the shapes: `Hq` must be an integer
multiple of `Hkv`, and query head `h` reads KV head `h // (Hq // Hkv)`. This includes
multi-query attention with one KV head; do not repeat K/V yourself.

Dense Piper uses INT8 Q/K and per-token INT8 V, centering K and V independently per
1024-token chunk (`K1024 + V1024`) on both non-causal and causal calls. Because chunks
share no cross-chunk statistics, token-sharded chunks need no cross-chunk state and
future tokens in later chunks never affect earlier outputs (tokens sharing a causal
chunk share its local statistics).

Dense Piper requires NVIDIA SM8x/SM12x or AMD RDNA4 (`gfx1200`/`gfx1201`).
CPU and unsupported GPUs raise `ValueError`. See
[`_quantization.py`](../src/piper_kernels/attention/_piper/_quantization.py),
[`_nvidia/policy.py`](../src/piper_kernels/attention/_piper/_nvidia/policy.py),
and [`_amd/gluon.py`](../src/piper_kernels/attention/_piper/_amd/gluon.py)
for arithmetic, architecture differences, and scheduling.

## Sparse attention

Sparse Piper is non-causal self-attention. Q/K/V must have the same sequence length,
at least 64 rows. It supports the same GQA head relationship as dense Piper, but
uses sequence-major tensors and one keep ratio per **query** head.

```python
import torch
from piper_kernels import SparsePiperAttention

device = "cuda"
q = torch.randn(1, 193, 4, 64, device=device, dtype=torch.bfloat16)
k = torch.randn(1, 193, 2, 64, device=device, dtype=torch.bfloat16)
v = torch.randn_like(k)
attention = SparsePiperAttention((0.5, 0.5, 1.0, 1.0), routing="minmax")

with torch.inference_mode():
    output = attention(q, k, v, sparse_key_blocks=2, sparse_query_blocks=2)
assert output.shape == q.shape
```

Here, the first 128 key rows form two routeable K64 blocks. Routed queries select
blocks from that prefix; they also attend **every** key in the remaining 65 rows,
within the same softmax. Only the first 128 query rows are routed; later queries
attend all keys densely. Omitting `sparse_query_blocks` routes every query block;
zero makes every query dense.

Keep ratios lie in `(0, 1]` and belong to immutable model configuration. Physical
budgets round to whole blocks across heads, with at least one retained block per
head. `attention.resolve_head_keep_blocks(sparse_key_blocks)` returns the exact
per-query-head budgets as a tuple of Python integers. Routes are recomputed from
the current Q/K values on every call. The default `"minmax"` policy scores
extrema summaries; `"mean"` scores block means. The application owns the ratio
profile and its quality validation. Even a full keep budget uses sparse Piper's
per-`K64` tile centering and quantization (`K64 + V64`), which differs numerically from
dense Piper's `V` quantization.

`sparse_key_blocks` counts complete physical blocks in the leading key prefix and
must be between 1 and `min(sequence_length // 64, 65536)`. A compact partial final
block therefore belongs to the dense suffix. `sparse_query_blocks` may range from
zero through `ceil(sequence_length / 64)`. `scale` has the same contract as dense
attention.

For a layout with padding **inside** blocks, pass `block_lengths`: a contiguous
INT32 tensor on the input device containing one length in `[1, 64]` per physical
K64 block. Sequence storage must then have exactly `64 * len(block_lengths)` rows;
valid tokens occupy the beginning of each block. Padding is excluded from
attention. Output keeps that physical layout, and padded query outputs are
unspecified: gather only valid rows. Supplying valid length values is the caller's
responsibility under the [validation contract](development.md#validation-contract).

Native sparse backends cover NVIDIA SM8x/SM120 and AMD RDNA4 (`gfx1200`/`gfx1201`).
CPU and unsupported GPUs raise `ValueError` (`meta` and CUDA `FakeTensorMode` shape
tracing remain supported). Quantized and exact sparse references live in
[`reference.py`](../src/piper_kernels/attention/_sparse_piper/reference.py)
for parity testing, not runtime fallbacks.

### Caller-forced tiles (experimental)

Pass contiguous device INT32 `force_tile_ids` (`[query_blocks, capacity]`) and
`force_tile_counts` (`[query_blocks]`) to pin active prefix IDs across batches and
heads, filling each head's remaining keep budget by score selection (dense suffixes
ignore routes). As metadata-only caller preconditions: supply one row per physical
query block, keep counts in `[0, min(capacity, min(budgets))]` where
`budgets = attention.resolve_head_keep_blocks(sparse_key_blocks)` (budgets couple
across heads, so recompute when the profile or `sparse_key_blocks` changes), and keep
active IDs unique in `[0, sparse_key_blocks)`.

IDs and counts can update in place at fixed shapes without recompiling (zeros disable
forcing), explicit CUDA graphs replay updated buffers, and compatible ConvRot INT8
fusions preserve forced routing (coarse residual is unaffected). For dynamic sequence
lengths or force capacities in `torch.compile`, mark those dimensions with
`torch._dynamo.mark_dynamic` on inputs and force tensors (head counts/dims stay fixed).

### Coarse residual

`sparse_piper_coarse_residual` returns a separate branch residual (pure PyTorch,
runnable on CPU and GPU): it derives
mean/minmax block scores, mean-pools `V`, expands to token rows, and multiplies
the supplied gate directly without applying an activation. Q/K/V and the gate
must match in shape (equal head counts) with matching query dtype/device on the
gate. Pass `routing="mean"` or `"minmax"` and a finite positive `coarse_scale`;
`coarse_key_blocks` defaults to all available blocks and supports compact tails and
`block_lengths`. See [coarse.py](../src/piper_kernels/attention/_sparse_piper/coarse.py).
Fused `projected_attention` paths can accumulate fine and coarse outputs in FP32 before
casting, so outputs can differ slightly from standalone addition.

## Persistent chunk-major KV pool

Dense KV chunks of 1024 finalized tokens can be quantized and
stored persistently in a global layer-shared `PiperKVChunkPool` via
`freeze_kv_chunks_` and sized from `kv_chunk_storage_specs`:

```python
import torch
from piper_kernels.attention import PiperKVChunkPool, freeze_kv_chunks_, kv_chunk_storage_specs

device = torch.device("cuda")
specs = kv_chunk_storage_specs(
    num_slots=8, kv_heads=4, head_dim=128, device=device, kv_dtype=torch.uint8
)
pool = PiperKVChunkPool.from_tensors(
    **{
        name: torch.empty(shape, device=device, dtype=dtype)
        for name, (shape, dtype) in specs.items()
    }
)

new_k = torch.randn(2, 4, 1024, 128, device=device, dtype=torch.bfloat16)
new_v = torch.randn(2, 4, 1024, 128, device=device, dtype=torch.bfloat16)
slot_ids = torch.tensor([0, 3], device=device, dtype=torch.int32)

with torch.inference_mode():
    freeze_kv_chunks_(new_k, new_v, pool, slot_ids)
```

Pool and operator contract:

- **Buffer geometry:** Parameterized by `num_slots >= 0`, `kv_heads >= 1`, and
  `head_dim` in `{64, 128}`, with all 6 buffers on the same device: `key_int8`
  (`[num_slots, kv_heads, 1024, head_dim]`), `value_int8`
  (`[num_slots, kv_heads, 16, head_dim, 64]`), `key_scale` (`float32`,
  `[num_slots, kv_heads, 1024]` on NVIDIA SM8x or `[num_slots, kv_heads, 16]`
  elsewhere; `kv_chunk_storage_specs` defaults portable targets to `16`), `key_center`
  and `value_mean` (`float32`, `[num_slots, kv_heads, head_dim]`), and `value_scale`
  (`float32`, `[num_slots, kv_heads, 1024]`). `key_int8` and `value_int8` must match
  in dtype (`torch.int8` or `torch.uint8`).
- **Opaque target-family storage & host staging:** `value_int8`'s trailing 64-token axis
  uses target-specific ordering (WMMA-packed on RDNA4 `gfx1200`/`gfx1201`, unpermuted
  elsewhere), and on GPU (`cuda` / ROCm) both `freeze_kv_chunks_` and
  `piper_attention_decode` enforce the active GPU's required `key_scale` width (`1024`
  on NVIDIA SM8x, `16` on other supported GPUs). `PiperKVChunkPool` and
  `kv_chunk_storage_specs` remain supported on CPU for host staging and offload, while
  `freeze_kv_chunks_` and `piper_attention_decode` require a supported CUDA/ROCm GPU and
  raise `ValueError` on CPU or unsupported devices before mutating `pool`. When allocating
  CPU staging buffers for GPU host-DMA swapping, pass the target GPU `device` (or `"sm80"`
  / `"sm120"` / `"gfx1201"`) to `kv_chunk_storage_specs` instead of `None`/`"cpu"`;
  frozen slab bytes are portable across devices in the same target family, not across
  differing target families.
- **Shared byte arenas and strided `stride(0)`:** `key_int8` and `value_int8` accept
  either `torch.int8` (default) or `torch.uint8` so callers managing dynamic shared byte
  arenas (such as interleaved `[num_slots, 2, kv_heads, 1024, head_dim]` views and
  `uint8` MoE buffers) can share one `uint8` backing allocation while keeping FP32
  metadata in separate `float32` buffers. Every pool tensor must be dense row-major
  within each slot, with 16-byte-aligned base pointers, storage offsets, and multi-slot
  `stride(0)` byte steps (`stride(0) >= slot_elements`), and pairwise disjoint per-slot
  byte spans.
- **Slot freezing:** `freeze_kv_chunks_` quantizes non-overlapping `key` / `value` inputs
  of shape `[num_new, kv_heads, 1024, head_dim]` sharing dtype (`float16` or `bfloat16`)
  and `pool.device` (`stride(-1) == 1`; outer dims may be strided) directly into
  contiguous `int32` `slot_ids` (`[num_new]`, non-overlapping with `pool`) using zero
  host readbacks. Entries `< 0` or `>= pool.num_slots`, `num_new == 0`, and
  `pool.num_slots == 0` are safe no-ops leaving untouched slots unchanged; valid
  `slot_ids` within a single call must be distinct. `freeze_kv_chunks_` is inference-only
  (enforcing `InferenceMode` if any pool buffer is an inference tensor) and supports CUDA
  Graph capture and `torch.compile(fullgraph=True, dynamic=True)`.
- **Grouped Split-KV decode, chunked prefill & LSE wave merge:** `piper_attention_decode`
  automatically selects the kernel path by `seq_q` and GPU target:
  - On NVIDIA SM8x/SM12x and AMD RDNA4 (`gfx1200`/`gfx1201`), finalized
    `PiperKVChunkPool` slots always execute native GQA-packed INT8-Q/UINT8-P
    tensor-core attention across all `seq_q >= 1`:
    - For `seq_q < 64` (decode and speculative verification), queries are packed by KV
      head (`gqa_group * seq_q`) with exact per-row query quantization, run with
      subtile-granular Split-KV over finalized pool slots, and combined in a single
      Split-KV reduction with the direct BF16/FP16 live tail (zero tail quantization
      launch overhead).
    - For `seq_q >= 64` (multi-turn / long-prompt chunked prefill), frozen pool slots run
      chunked INT8-Q/UINT8-P alongside a K1024/V1024 chunk-centered quantized live tail
      (supporting arbitrary non-64-aligned causal offsets `active_tail - seq_q`,
      zero-copy pool reads, and two-wave FP32 LSE merging).
  - On supported CUDA/ROCm GPUs without native quantized tensor-core Piper support (e.g.,
    SM75, SM90, SM100, `gfx942`, `gfx1100`, `gfx1151`), `piper_attention_decode` keeps
    queries and softmax probabilities in FP32 while dequantizing frozen INT8 K/V slots
    (approximating FP32 SDPA rather than INT8-Q/UINT8-P) via native Triton Split-KV
    kernels; CPU and unsupported devices raise `ValueError`.
  All paths share the same operator API, zero host readbacks,
  `torch.compile(fullgraph=True, dynamic=True)`, and CUDA Graph capture support. Native
  INT8-Q/UINT8-P frozen pool execution approximates FP32 SDPA within INT8/UINT8 Piper
  quantization error rather than matching FP32-Q/P Split-KV bitwise; at `seq_q >= 64`,
  K1024/V1024 tail centering also shares per-chunk statistics across causal queries
  within each 1024-token tail chunk. It attends `query` (`[batch, q_heads, seq_q, head_dim]`
  in `float16`/`bfloat16`,
  `q_heads` a multiple of `pool.kv_heads`, `seq_q >= 1`) against active slots addressed
  through `chunk_to_slot` (`[batch, max_chunks]` `int32` or `None` for direct
  `0..num_slots-1` indexing) and `num_chunks` (`[batch]` contiguous `int32`, clamped to
  `[0, max_chunks]`), optionally combined with an unfrozen live tail (`tail_key`,
  `tail_value` `[batch, kv_heads, tail_cap, head_dim]` and contiguous `tail_len`
  `[batch]` `int32`, clamped to `[0, tail_cap]`; all three provided or all `None`). Slot
  indices `< 0` or `>= pool.num_slots` are safely skipped with zero host readbacks.
  `scale` defaults to `head_dim**-0.5` and, when supplied, must be finite and positive.
  With `is_causal=True` (default) and a live tail, frozen chunks remain visible prior to
  the live tail while tail tokens obey `token_idx <= active_tail - seq_q + q_pos`
  (including `seq_q == 1`, non-64-aligned offsets, and `seq_q > active_tail`); with
  `is_causal=False`, all active
  tail tokens up to `tail_len` are visible to every query token (`is_causal` is a no-op
  when `tail_key` is `None` and both `window_left` and `window_right` are `None`).
  Optional `window_left` and `window_right` (nonnegative integers or `None`) apply
  inclusive position windows across frozen chunks (`[c * 1024, (c + 1) * 1024)`) and the
  live tail (`active_chunks * 1024 + t`) with `q_pos = total_kv - seq_q + q_idx` and
  `eff_right = 0` when `is_causal=True`, clipping invisible frozen chunks/tiles before
  Split-KV partitioning and skipping out-of-window chunks with zero host readbacks.
  Pass `return_lse=True` to receive `(output, lse)` with FP32
  natural-log `lse` (`[batch, q_heads, seq_q]`; `0.0` output and `-inf` LSE when zero
  valid tokens exist). As numerical preconditions, inputs should keep the rotated FP32
  dot product `q · k_center` finite (overflowing products yield `+inf` chunk bias and
  `NaN`/`+inf` LSE) and keep `query`, active tail keys (`tail_key[:, :, :active_tail]`),
  and active value buffers (`tail_value[:, :, :active_tail]` and active pool value tensors)
  finite (non-finite active entries can poison quantization scales/means or trigger IEEE
  `0.0 * NaN`). Split-KV decode
  kernels use `active_chunks_hint` (non-negative int; `0` derives splits from
  `max_chunks`) for launch parallelism only. Combine multi-wave
  results with `merge_attention_lse(outputs, lses)`: it accepts strided `outputs`
  sharing dtype in `{float16, bfloat16, float32, float64}` and matching-device `lses`
  whose per-wave dtypes may vary independently within that set, returns `merged_out` in
  `outputs[0].dtype` and `merged_lse` in `float64` whenever any input uses `float64` (else
  `float32`), masks exact `-inf` waves, propagates `NaN` (`+inf` LSE yields `NaN`), and
  executes a single-launch fused Triton kernel on GPU for `1..8` waves (7-wave chunks
  for `> 8` waves) across arbitrary `head_dim`, strided `[..., head_dim]` views, and
  `torch.compile(fullgraph=True, dynamic=True)`, falling back to PyTorch for CPU,
  autograd, `float64`, and negated/conjugated views.

```python
import torch
from piper_kernels.attention import (
    PiperKVChunkPool,
    freeze_kv_chunks_,
    merge_attention_lse,
    piper_attention_decode,
)

device = torch.device("cuda")
pool = PiperKVChunkPool.empty(num_slots=4, kv_heads=2, head_dim=64, device=device)

with torch.inference_mode():
    freeze_kv_chunks_(
        torch.randn(2, 2, 1024, 64, device=device, dtype=torch.bfloat16),
        torch.randn(2, 2, 1024, 64, device=device, dtype=torch.bfloat16),
        pool,
        torch.tensor([1, 3], device=device, dtype=torch.int32),
    )
    query = torch.randn(1, 6, 3, 64, device=device, dtype=torch.bfloat16)
    chunk_to_slot = torch.tensor([[1, 3]], device=device, dtype=torch.int32)
    num_chunks = torch.tensor([2], device=device, dtype=torch.int32)
    tail_key = torch.randn(1, 2, 16, 64, device=device, dtype=torch.bfloat16)
    tail_value = torch.randn_like(tail_key)
    tail_len = torch.tensor([5], device=device, dtype=torch.int32)

    out, lse = piper_attention_decode(
        query,
        pool,
        chunk_to_slot,
        num_chunks,
        tail_key=tail_key,
        tail_value=tail_value,
        tail_len=tail_len,
        return_lse=True,
    )
    # Multi-wave example (frozen chunks first, tail wave second):
    out_frozen, lse_frozen = piper_attention_decode(
        query, pool, chunk_to_slot, num_chunks, return_lse=True
    )
    out_tail, lse_tail = piper_attention_decode(
        query,
        pool,
        torch.empty((1, 0), device=device, dtype=torch.int32),
        torch.zeros_like(num_chunks),
        tail_key=tail_key,
        tail_value=tail_value,
        tail_len=tail_len,
        return_lse=True,
    )
    merged_out, merged_lse = merge_attention_lse([out_frozen, out_tail], [lse_frozen, lse_tail])
```

## Paged & 4-token sparse Trellis KV pool (`TrellisKVPagePool`)

For higher KV compression (`2..6 bpw`, independently configurable via `key_bpw` and
`value_bpw`), fine-grained paged KV management (`page_tokens` in `{16, 32, 64}`),
4-token micro-block sparse decoding, learned attention `sinks`, and wider heads
(`head_dim` in `{128, 256}`), use `TrellisKVPagePool`, `trellis_kv_storage_specs`,
`freeze_trellis_kv_pages_`, and `trellis_attention_decode` (exported from
`piper_kernels.attention`):

```python
import torch
from piper_kernels.attention import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    trellis_attention_decode,
)

device = torch.device("cuda")
pool = TrellisKVPagePool.empty(
    num_pages=16,
    kv_heads=4,
    head_dim=256,
    page_tokens=64,
    key_bpw=4,
    value_bpw=4,
    device=device,
)

with torch.inference_mode():
    freeze_trellis_kv_pages_(
        torch.randn(4, 4, 64, 256, device=device, dtype=torch.bfloat16),
        torch.randn(4, 4, 64, 256, device=device, dtype=torch.bfloat16),
        pool,
        torch.tensor([0, 3, 5, 7], device=device, dtype=torch.int32),
    )
    query = torch.randn(1, 24, 1, 256, device=device, dtype=torch.bfloat16)
    page_table = torch.tensor([[0, 3, 5, 7]], device=device, dtype=torch.int32)
    num_pages = torch.tensor([4], device=device, dtype=torch.int32)

    # Dense paged decode (with optional learned attention sinks):
    sinks = torch.zeros(24, device=device, dtype=torch.float32)
    out, lse = trellis_attention_decode(
        query, pool, page_table, num_pages, sinks=sinks, return_lse=True
    )

    # 4-token micro-block sparse decode (logical block IDs via page_table, or
    # physical block IDs when page_table=None):
    block_indices = torch.tensor([[0, 3, 17, 42]], device=device, dtype=torch.int32)
    num_blocks = torch.tensor([4], device=device, dtype=torch.int32)
    sparse_out = trellis_attention_decode(
        query,
        pool,
        page_table,
        block_indices=block_indices,
        num_blocks=num_blocks,
    )
```

Pool and operator contract:

- **Uncentered token-major storage:** Uses a fixed `V=1, L=11` token-major layout in the
  deterministic signed-Hadamard rotated basis with zero chunk-mean or cross-page coupling,
  backing 6 disjoint per-page tensors (sized via `trellis_kv_storage_specs` /
  `TrellisKVPagePool.storage_specs` and wrapped zero-copy via
  `TrellisKVPagePool.from_tensors(..., head_dim=head_dim)`): `key_bitstreams`
  (`[num_pages, kv_heads, page_tokens, key_wpb]` `uint32`), `key_seeds`
  (`[num_pages, kv_heads, page_tokens]` `uint16`), `key_scale`
  (`[num_pages, kv_heads, page_tokens]` `float32`), and matching `value_bitstreams`,
  `value_seeds`, `value_scale`, where `*_wpb = (*_bpw * head_dim) // 32` and
  `page_tokens` is `16`, `32`, or `64` (default `64`). All six buffers follow the same
  16-byte-aligned strided `stride(0)` and disjoint-span rules as `PiperKVChunkPool`.
- **Page freezing:** `freeze_trellis_kv_pages_(key, value, pool, page_ids)` quantizes
  non-overlapping `[num_new, kv_heads, page_tokens, head_dim]` (`float16`/`bfloat16`)
  pages directly into contiguous `int32` `page_ids` (`[num_new]`) with zero host
  readbacks. Entries `< 0` or `>= pool.num_pages`, `num_new == 0`, and
  `pool.num_pages == 0` are safe no-ops leaving untouched pages unchanged; valid
  `page_ids` within a single call must be distinct.
- **Dense paged & 4-token sparse decode:** `trellis_attention_decode` supports two modes:
  - **Dense paged (`block_indices=None`):** Requires contiguous 1-D `int32` `num_pages`
    (`[batch]`) and optional 2-D `int32` `page_table` (`[batch, max_pages]`, or `None` for
    direct `0..num_pages-1` addressing). Causal and sliding-window bounds
    (`is_causal`, `window_left`, `window_right`) apply across frozen pages and the
    optional live BF16/FP16 tail (`tail_key`, `tail_value`, `tail_len`).
  - **4-token sparse (`block_indices` and `num_blocks` provided together):** Selects
    4-token micro-blocks via `block_indices` (`[batch, max_blocks]` shared across KV
    heads or `[batch, kv_heads, max_blocks]` per KV head, `int32`, contiguous last dim)
    and contiguous `num_blocks` (`[batch]` `int32`, clamped to `[0, max_blocks]`);
    `num_pages` is optional and ignored. When `page_table is None`, block IDs address
    physical pool blocks `blk // (page_tokens // 4)`; when `page_table` is supplied,
    block IDs address logical blocks translated through `page_table`. Invalid/OOB block
    or page IDs are safely masked. All selected sparse blocks are visible while
    `is_causal`/`window_left`/`window_right` apply to the optional live tail.
- **Learned attention sinks & LSE merging:** Optional 1-D `sinks` (`[q_heads]`,
  `float16`/`bfloat16`/`float32`, strided) adds `exp(sinks[h])` to each query head's
  softmax denominator with zero value contribution (yielding `0.0` output and
  `lse == sinks[h]` when zero keys are visible). Combine with local BF16 window/tail
  waves using `return_lse=True` and `merge_attention_lse`.
- **Supported targets & graphs:** `TrellisKVPagePool` storage allocation and wrapping
  work on CPU for host staging, and `meta` / CUDA `FakeTensorMode` tracing are supported.
  Native `freeze_trellis_kv_pages_` and `trellis_attention_decode` compute kernels
  currently target AMD RDNA4 (`gfx1200`/`gfx1201`) across all `seq_q >= 1`,
  `torch.compile(fullgraph=True, dynamic=True)`, and CUDA/HIP Graph capture; CPU and
  non-RDNA4 GPUs raise `ValueError` before mutating `pool`.

## Projected attention

`projected_attention` (exported from `piper_kernels` and `piper_kernels.attention`) runs a
complete stateless attention block—Q/K/V projections, optional per-head Q/K RMSNorm and
split-half RoPE, dense or sparse attention, output projection, and optional gated/indexed
residual updates—behind one format-polymorphic call without FX graph pattern matching:

```python
import torch
from piper_kernels import SparsePiperAttention, prepare_input, projected_attention

# Dense or cross-attention with ConvRotInt8Tensor / ConvRotTrellisTensor / dense weights:
prep = prepare_input(hidden, q_weight, norm_weight=attn_norm_weight, norm_eps=1e-5)
projected_attention(
    hidden,
    q_weight,
    k_weight,
    v_weight,
    o_weight,
    head_dim=128,
    q_norm_weight=q_norm,
    k_norm_weight=k_norm,
    cos=cos,
    sin=sin,
    residual=hidden,
    residual_gate=gate,
    residual_gate_indices=gate_indices,
    out=hidden,  # in-place residual update
    chunk_rows=8192,  # bounded query-window chunk size
    head_slices=2,  # halve peak K/V activation memory
    prepared_input=prep,  # reuse fused norm+rotation snapshot
)

# Sparse DiT block with fused chunked coarse-gate projection:
projected_attention(
    hidden,
    q_weight,
    k_weight,
    v_weight,
    o_weight,
    head_dim=128,
    q_norm_weight=q_norm,
    k_norm_weight=k_norm,
    cos=cos,
    sin=sin,
    sparse=SparsePiperAttention(keep_ratios, routing="minmax"),
    sparse_key_blocks=num_key_blocks,
    block_lengths=block_lengths,
    coarse_gate_weight=coarse_gate_weight,
    coarse_scale=coarse_scale,
    residual=hidden,
    residual_gate=gate,
    residual_gate_indices=gate_indices,
    out=hidden,
    head_slices=2,
)
```

Key contracts:

- **Explicit dense backend (`attention`):** Selects dense attention explicitly via
  `attention: ProjectedAttentionBackend = "piper"` (exported from
  `piper_kernels.attention`):
  - `attention="piper"` (default): runs quantized `piper_attention` across dense,
    quantized, and mixed weights (FP16/BF16, `head_dim` 64 or 128, inference-only,
    supported NVIDIA SM8x/SM12x or AMD RDNA4 GPU; `meta` and CUDA `FakeTensorMode`
    tracing remain supported; CPU and unsupported GPUs/dtypes/head dims raise `ValueError`
    before mutating `out`).
  - `attention="sdpa"`: runs floating-point PyTorch SDPA across dense, quantized, or mixed
    weights (CPU or GPU for dense weights; FP16/BF16/FP32/FP64; arbitrary `head_dim`).
    Bypasses the fused ConvRot INT8 attention path and cannot be combined with `sparse`.
- **Weight formats & autograd:** Accepts dense floating-point `torch.Tensor` weights (with
  autograd when `attention="sdpa"`, `sparse=None`, and `out=None`), `ConvRotInt8Tensor`,
  and `ConvRotTrellisTensor`, including mixed combinations. `attention="piper"`,
  quantized or sparse calls, and `out != None` are inference-only (`RuntimeError` under
  autograd); quantized weights require a supported GPU (`ValueError` on CPU; `meta`
  tracing is supported).
- **Direct ConvRot INT8 fast paths:** Homogeneous `ConvRotInt8Tensor` blocks with per-head
  Q/K RMSNorm and split-half RoPE on supported GPUs (SM89/SM120 and AMD RDNA4; MHA for
  sparse, MHA/GQA and self/cross-attention for dense with `attention="piper"`) dispatch
  directly to fused direct-to-INT8 Q/K/V projection, bounded `chunk_rows` query-window
  attention-to-output projection, optional `head_slices` K/V slicing, and fused residual
  epilogues—eagerly and under `torch.compile(fullgraph=True, dynamic=True)`.
- **Modular KV-cached LLM decode:** Keep stateful KV-cached attention modular with
  `prepare_input`, `linear_projections`, `freeze_kv_chunks_`, and `piper_attention_decode`.

## Compilation

Standalone attention (`piper_attention`, `SparsePiperAttention`) and
`projected_attention` compile directly with `torch.compile(..., fullgraph=True)`
without custom Inductor compiler options. Replacing `SparsePiperAttention` with
another profile of the same head count and routing policy reuses compiled
graphs. Because runtime profiles and multi-chunk fused attention disable
automatic Inductor CUDA graph capture around those ops, use explicit CUDA graphs
when a profile is fixed and recapture if it changes.

For in-place gated residual updates without full-size intermediate output
buffers, pass `residual=hidden, residual_gate=..., residual_gate_indices=..., out=hidden`
(and optionally `head_slices=2` to halve active K/V memory) directly to
`projected_attention`. ConvRot INT8 fused attention uses fused 16-bit
[residual epilogues](../src/piper_kernels/ops/_linear/convrot/int8/_nvidia/gluon_tma.py)
on SM120 and RDNA4; see the
[fusion internals](../src/piper_kernels/attention/_convrot_int8_piper/README.md)
for storage contracts, bounded-window internals, and head slicing.

Return to [README](../README.md), [weights](weights.md), or
[benchmarks](../benchmarks/README.md).
