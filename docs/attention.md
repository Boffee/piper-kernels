# Attention

Piper's attention operators approximate attention through quantization. Choose the
operator for your model's semantics, then check quality on representative inputs.
All quantized attention compute operators (`piper_attention`,
`sparse_piper_attention`, `freeze_trellis_kv_pages_`, and `trellis_attention`)
require **NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`)** or **AMD RDNA4 (`gfx1200`/`gfx1201`)** on Linux or 64-bit
Windows (see [supported accelerators](../README.md#supported-accelerators)) and raise
`ValueError` on CPU or unsupported GPUs before mutating caller-owned storage (`meta` and
CUDA `FakeTensorMode` shape tracing remain supported; `reference.py` modules provide parity
oracles, not runtime fallbacks).

| Operator | Use when | Q/K/V layout | Input dtype |
|---|---|---|---|
| `projected_attention` | Full stateless attention block (Q/K/V/O projections, optional QK-Norm, RoPE, dense/sparse attention, learned `sinks`, output `attn_gate`, bounded query chunking, head slicing, residual update) | `[batch, sequence, features]` | FP16, BF16 (FP32/FP64 with `attention="sdpa"`) |
| `piper_attention` | Every query attends all keys, or causal / sliding-window attention (with optional `sinks`) is needed | `[batch, sequence, heads, features]` | FP16, BF16 |
| `trellis_attention` | Dense paged or block-sparse attention (`block_tokens` in `{1, 2, 4, 8, 16, 32}`) against a `TrellisKVPagePool` (`2..6 bpw`, `D=128/256`, optional live tail & learned `sinks`) | Query `[batch, seq_q, q_heads, features]`; paged pool (`4`/`16`/`32`/`64` tok/page) + optional `[batch, tail_cap, kv_heads, features]` | FP16, BF16 |
| `ring_kv_attention` | Unquantized BF16/FP16 FlashAttention over a circular ring KV buffer (`slot = pos % cache_cap`) with optional ephemeral suffix KV (`k_extra`/`v_extra`), sliding windows, `sinks`, `attn_gate`, and fused `prepare_for=` ConvRot INT8 epilogue (DFlash2 drafting & target SWA layers) | Query `[batch, seq_q, q_heads, D]`; ring `[batch, cache_cap, kv_heads, D]` + optional suffix `[batch, seq_extra, kv_heads, D]` | FP16, BF16 |
| `prepare_attention_qkv` | Fused single-launch pre-attention QK-Norm (`Norm.rms`, weighted or weightless), optional full/partial split-half RoPE (or NoPE), and flat/paged KV-cache scatter (`2 <= D <= 1024`) | `[batch, seq_len, heads, head_dim]` (outer dims may be strided) | FP16, BF16, FP32 |
| `sparse_piper_attention` | The model supplies a block layout and per-head sparse budgets via `SparsePiperConfig` (with optional `sinks`) | `[batch, sequence, heads, features]` | FP16, BF16, FP32 |

Dense `piper_attention` and `sparse_piper_attention` require head dimensions of 64, 128,
or 256 (`TrellisKVPagePool` supports 128 or 256); all require a contiguous final feature
dimension (outer dimensions may be strided), matching operand devices, and are
inference-only (use detached inputs or run under `torch.no_grad()` /
`torch.inference_mode()`). `piper_attention` and `sparse_piper_attention` require matching
Q/K/V dtypes and return the query shape and dtype (`piper_attention` also returns
optional FP32 natural-log `lse` when `return_lse=True`), whereas
`trellis_attention` reads quantized `TrellisKVPagePool` buffers plus an optional
query-dtype tail and can also return FP32 natural-log `lse` via `return_lse=True`.

## Dense attention

This example runs on a supported GPU (`piper_attention` requires NVIDIA `sm80`/`sm86`/`sm89`/`sm120`/`sm121`
or AMD RDNA4). CPU and unsupported GPUs raise `ValueError`.

```python
import torch
from piper_kernels.attention import piper_attention

device = "cuda"
q = torch.randn(1, 65, 4, 64, device=device, dtype=torch.float16)
k = torch.randn(1, 97, 2, 64, device=device, dtype=torch.float16)
v = torch.randn_like(k)

with torch.inference_mode():
    output = piper_attention(q, k, v)  # [1, 65, 4, 64], grouped-query attention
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
otherwise. Queries whose visible key set is empty return `0.0` output and `-inf` LSE
(or `sinks` when `sinks` is provided). Optional `sinks` (strided 1-D FP16, BF16, or FP32
on the query device with shape `[query_heads]`, matching `trellis_attention`) adds
`exp(sinks)` to the softmax denominator with zero value contribution
(`O * sigmoid(LSE - s)` and `logaddexp(LSE, s)`), folded purely in the FP32 epilogue.
`scale` defaults to `head_dim**-0.5` and, when supplied, must be finite and positive.
This entry point does not accept arbitrary attention masks or dropout.

Piper infers grouped-query attention from the shapes: `Hq` must be an integer
multiple of `Hkv`, and query head `h` reads KV head `h // (Hq // Hkv)`. This includes
multi-query attention with one KV head; do not repeat K/V yourself.

Dense Piper uses unified per-token INT8 Q/K and per-token 5-D tile-packed INT8 V across
both NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`) and AMD RDNA4 (`gfx1200`/`gfx1201`),
centering K and V independently per 64-token block (`K64 + V64`) on both non-causal
and causal calls—the same quantized arithmetic engine used by `sparse_piper_attention`.
Because blocks share no cross-block statistics, token-sharded chunks need no cross-block
state and future tokens in later 64-token blocks never affect earlier outputs (tokens
sharing a causal 64-token block share its local statistics).

Dense Piper requires NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`, running direct-MMA
K/V ping-pong `cp.async` Gluon kernels) or AMD RDNA4 (`gfx1200`/`gfx1201`, running pinned-VOPD
Gluon kernels). CPU and unsupported GPUs raise `ValueError`. See
[`kernels/preparation.py`](../src/piper_kernels/attention/_piper/kernels/preparation.py),
[`_nvidia/tuning.py`](../src/piper_kernels/attention/_piper/_nvidia/tuning.py),
and [`_amd/kernels/attention.py`](../src/piper_kernels/attention/_piper/_amd/kernels/attention.py)
for arithmetic, architecture differences, and scheduling.

## Sparse attention

Sparse Piper is non-causal self-attention. Q/K/V must have the same sequence length,
at least 64 rows. It supports the same token-major `[batch, sequence, heads, features]`
layout and GQA head relationship as dense Piper (returning contiguous
`[batch, sequence, heads, features]` output), using one keep
ratio per **query** head.

```python
import torch
from piper_kernels.attention import SparsePiperConfig, sparse_piper_attention

device = "cuda"
q = torch.randn(1, 193, 4, 64, device=device, dtype=torch.bfloat16)
k = torch.randn(1, 193, 2, 64, device=device, dtype=torch.bfloat16)
v = torch.randn_like(k)
config = SparsePiperConfig((0.5, 0.5, 1.0, 1.0), routing="minmax")

with torch.inference_mode():
    output = sparse_piper_attention(q, k, v, config, sparse_key_blocks=2, sparse_query_blocks=2)
assert output.shape == q.shape
```

Here, the first 128 key rows form two routeable K64 blocks. Routed queries select
blocks from that prefix; they also attend **every** key in the remaining 65 rows,
within the same softmax. Only the first 128 query rows are routed; later queries
attend all keys densely. Omitting `sparse_query_blocks` routes every query block;
zero makes every query dense.

Keep ratios belong to an immutable `SparsePiperConfig` and may be either a
per-query-head sequence/1-D tensor or a single scalar float broadcast across all
query heads:

- **Score-picked ratios in `(0, 1]`:** physical budgets round to whole blocks across
  heads, with at least one retained block per head.
  `config.resolve_head_keep_blocks(sparse_key_blocks, num_heads=...)` returns the
  exact per-query-head budgets as a tuple of Python integers. Routes are recomputed from
  the current Q/K values on every call. The default `"minmax"` policy scores extrema
  summaries; `"mean"` scores block means. A full keep budget uses the same per-`K64`
  tile centering (`K64 + V64`) with per-token INT8 Q/K/V quantization and 5-D tile-packed
  V storage as dense `piper_attention`.
- **Exact caller-supplied routes (`0.0`):** `SparsePiperConfig(0.0)` (or all-zero
  per-head ratios) skips block summaries, score matmuls, and top-k selection completely
  and reads `force_block_indices` and `force_block_counts` directly in the attention
  kernel. Mixing `0.0` and positive ratios in one profile raises `ValueError`.

`sparse_key_blocks` counts complete physical blocks in the leading key prefix and
must be between 1 and `min(sequence_length // 64, 65536)` for score-picked profiles
(or `1..sequence_length // 64` for zero-ratio direct `int32` routes). A compact partial
final block therefore belongs to the dense suffix. `sparse_query_blocks` may range from
zero through `ceil(sequence_length / 64)`. `scale` has the same contract as dense
attention. Optional `sinks` (strided 1-D FP16, BF16, or FP32 on the input device with
shape `[query_heads]`) folds a natural-log attention sink into the FP32 epilogue before
any optional coarse residual.

For a layout with padding **inside** blocks, pass `block_lengths`: a contiguous
INT32 tensor on the input device containing one length in `[1, 64]` per physical
K64 block. Sequence storage must then have exactly `64 * len(block_lengths)` rows;
valid tokens occupy the beginning of each block. Padding is excluded from
attention. Output keeps that physical layout, and padded query outputs are
unspecified: gather only valid rows. Supplying valid length values is the caller's
responsibility under the [validation contract](dev/writing-ops.md#validation-contract).

Native sparse backends cover NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`, running
direct-MMA K/V ping-pong `cp.async` Gluon kernels) and AMD RDNA4 (`gfx1200`/`gfx1201`,
running pinned-VOPD Gluon kernels) across `head_dim` in `{64, 128, 256}`.
CPU and unsupported GPUs raise `ValueError` (`meta` and CUDA `FakeTensorMode` shape
tracing remain supported). Quantized and exact sparse references live in
[`reference.py`](../src/piper_kernels/attention/_piper/reference.py)
for parity testing, not runtime fallbacks.

### Caller-forced blocks (experimental)

Pass device INT32 `force_block_indices` and `force_block_counts` to supply or pin K64
block indices in the sparse prefix (dense suffixes and query blocks
`>= sparse_query_blocks` ignore routes):

- **With `keep_ratio = 0.0` (exact caller-supplied routes):** accepts shared 2-D/1-D
  storage (`[query_blocks, capacity]`, `[query_blocks]`) or 4-D/3-D storage
  (`[B_route, H_route, query_blocks, capacity]`, `[B_route, H_route, query_blocks]`)
  with contiguous last axis, supporting size-1 batch/head broadcasting and GQA head
  groups (`query_heads % H_route == 0`). Per-query counts may vary freely in
  `[0, min(capacity, sparse_key_blocks)]` (including `0`, producing exact `0.0` output
  when there is no dense suffix; `capacity == 0` is valid). Summaries, block scoring,
  and radix selection are bypassed completely when no coarse residual is requested, and
  compatible ConvRot INT8 chunked `projected_attention` fusions (including `chunk_rows`,
  `head_slices`, `block_lengths`, `sinks`, `attn_gate`, and optional `coarse_gate`
  residuals) slice and forward these routes directly.
- **With `keep_ratio > 0.0` (fixed-budget forced + top-k):** accepts shared contiguous
  2-D/1-D (`[query_blocks, capacity]`, `[query_blocks]`, or broadcast `[1, 1, ...]`)
  and pins each row's active prefix across batches and heads while filling each head's
  remaining keep budget by score selection. Keep counts in
  `[0, min(capacity, min(budgets))]` where
  `budgets = attention.resolve_head_keep_blocks(sparse_key_blocks, num_heads=...)`.

As metadata-only caller preconditions (zero host readbacks): supply one row per physical
query block, keep active indices unique in `[0, sparse_key_blocks)` (sorted ascending
recommended when composing with window bounds), and leave padding slots after
`force_block_counts` arbitrary (never read). Indices and counts can update in place at
fixed shapes without recompiling (zeros disable forcing), explicit CUDA graphs replay
updated buffers, and compatible ConvRot INT8 fusions preserve forced routing (coarse
residual is unaffected). For dynamic sequence lengths or capacities in `torch.compile`,
mark those dimensions with `torch._dynamo.mark_dynamic` on inputs and force tensors.

### Coarse residual

`sparse_piper_coarse_residual` returns a separate branch residual (pure PyTorch,
runnable on CPU and GPU): it derives
mean/minmax block scores, mean-pools `V`, expands to token rows, and multiplies
the supplied gate directly without applying an activation. It uses the same
token-major `[batch, sequence, heads, features]` layout and GQA head relationship as
`sparse_piper_attention` (`q_heads % kv_heads == 0` with matching K/V shapes), and
`coarse_gate` must match `query`'s shape, dtype, and device. Pass `routing="mean"` or
`"minmax"` and a finite positive `coarse_scale`; `coarse_key_blocks` defaults to all
available blocks and supports compact tails and `block_lengths`. See
[ops.py](../src/piper_kernels/attention/_piper/ops.py).
Fused `projected_attention` paths can accumulate fine and coarse outputs in FP32 before
casting, so outputs can differ slightly from standalone addition.

## Paged & block-sparse Trellis KV pool (`TrellisKVPagePool`)

For higher KV compression (`2..6 bpw`, independently configurable via `key_bpw` and
`value_bpw`), fine-grained paged KV management (`page_tokens` in `{4, 16, 32, 64}`),
generalized block-sparse attention (`block_tokens` in `{1, 2, 4, 8, 16, 32}` dividing
`page_tokens`, default `1`), learned attention `sinks`, and wider heads
(`head_dim` in `{128, 256}`), use `TrellisKVPagePool`, `trellis_kv_storage_specs`,
`freeze_trellis_kv_pages_`, and `trellis_attention` (exported from
`piper_kernels.attention`):

```python
import torch
from piper_kernels.attention import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    trellis_attention,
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
        torch.randn(4, 64, 4, 256, device=device, dtype=torch.bfloat16),
        torch.randn(4, 64, 4, 256, device=device, dtype=torch.bfloat16),
        pool,
        torch.tensor([0, 3, 5, 7], device=device, dtype=torch.int32),
    )
    query = torch.randn(1, 1, 24, 256, device=device, dtype=torch.bfloat16)
    page_table = torch.tensor([[0, 3, 5, 7]], device=device, dtype=torch.int32)
    num_pages = torch.tensor([4], device=device, dtype=torch.int32)

    # Dense paged attention (with optional learned attention sinks):
    sinks = torch.zeros(24, device=device, dtype=torch.float32)
    out, lse = trellis_attention(query, pool, page_table, num_pages, sinks=sinks, return_lse=True)

    # Block-sparse attention (default block_tokens=1, or 2/4/8/16/32; logical block IDs
    # via page_table, or physical block IDs when page_table=None):
    block_indices = torch.tensor([[[0, 3, 17, 42]]], device=device, dtype=torch.int32)
    sparse_out = trellis_attention(
        query,
        pool,
        page_table,
        block_indices=block_indices,
        block_tokens=4,
    )
```

Pool and operator contract:

- **Uncentered circular token-major storage:** Uses a guard-free circular tail-biting
  `V=1, L=11` token-major layout in the deterministic signed-Hadamard rotated basis with
  zero chunk-mean, seed-buffer, or cross-page coupling, backing 4 disjoint per-page
  tensors (sized via `trellis_kv_storage_specs` / `TrellisKVPagePool.storage_specs` and
  wrapped zero-copy via `TrellisKVPagePool.from_tensors(..., head_dim=head_dim)`):
  `key_bitstreams` (`[num_pages, kv_heads, page_tokens, key_wpb]` `uint32`), `key_scale`
  (`[num_pages, kv_heads, page_tokens]` `float32`), and matching `value_bitstreams`,
  `value_scale`, where `*_wpb = (*_bpw * head_dim) // 32` and `page_tokens` is `4`, `16`,
  `32`, or `64` (default `64`). Every pool tensor must be dense row-major within each
  page, with 16-byte-aligned base pointers, storage offsets, and multi-page `stride(0)`
  byte steps (`stride(0) >= page_elements`), and pairwise disjoint per-page byte spans
  (enabling shared arena views).
- **Page freezing:** `freeze_trellis_kv_pages_(key, value, pool, page_ids)` quantizes
  non-overlapping `[num_new, page_tokens, kv_heads, head_dim]` (`float16`/`bfloat16`)
  pages directly into contiguous `int32` `page_ids` (`[num_new]`) with zero host
  readbacks. Entries `< 0` or `>= pool.num_pages`, `num_new == 0`, and
  `pool.num_pages == 0` are safe no-ops leaving untouched pages unchanged; valid
  `page_ids` within a single call must be distinct.
- **Dense paged & block-sparse attention:** `trellis_attention` expects token-major
  `query` (`[batch, seq_q, q_heads, head_dim]`) and returns `output`
  (`[batch, seq_q, q_heads, head_dim]`, plus FP32 natural-log `lse`
  `[batch, seq_q, q_heads]` when `return_lse=True`). It supports two modes:
  - **Dense paged (`block_indices=None`):** Requires contiguous 1-D `int32` `num_pages`
    (`[batch]`) and optional 2-D `int32` `page_table` (`[batch, max_pages]`, or `None` for
    direct `0..num_pages-1` addressing). Causal and sliding-window bounds
    (`is_causal`, `window_left`, `window_right`) apply across frozen pages and the
    optional live BF16/FP16 tail (`tail_key`, `tail_value` `[batch, tail_cap, kv_heads, head_dim]`,
    `tail_len`).
  - **Block-sparse (`block_indices` provided):** Selects `block_tokens`-token blocks
    (power of 2 in `{1, 2, 4, 8, 16, 32}` dividing `pool.page_tokens`; default `1`,
    matching `sparse_indexer_topk`). `block_indices` is `int32` with contiguous last dim,
    either 3-D `[batch, q_or_1, max_blocks]` (head-shared; direct output of
    `sparse_indexer_topk`, with `q_or_1 in {1, seq_q}`) or 4-D
    `[batch, q_or_1, kv_heads_or_1, max_blocks]` (per-KV-head or size-1 broadcast head
    dim). Optional `num_blocks` is 2-D `int32` `[batch, q_or_1]` matching
    `block_indices.shape[:2]` (contiguous last dim, clamped to `[0, max_blocks]`), or
    `None` to scan all `max_blocks` entries and skip `-1` sentinels. When there is no live
    tail, `num_pages` is optional; if supplied, frozen pages only attend blocks
    `< active_pages * (page_tokens // block_tokens)` (where `active_pages` is
    `num_pages[b]` clamped to `[0, max_pages]`). Combining sparse mode with a live tail
    (`tail_key`, `tail_value`, `tail_len`) requires contiguous 1-D `int32` `num_pages`
    (`[batch]`) to define the frozen/tail boundary: frozen pages only attend blocks
    `< active_pages * (page_tokens // block_tokens)`, complete `block_tokens`-token blocks
    inside the live tail attend if and only if their global block ID
    `frozen_blocks + (t // block_tokens)` appears in `block_indices` (set membership:
    duplicate tail block IDs attend each tail token at most once), and trailing open-group
    (`0..block_tokens-1`-token) tail tokens remain unconditionally visible within
    causal/window bounds—matching `update_sparse_indexer_keys_` + `sparse_indexer_topk`
    across `block_tokens=1` (e.g. DSA / Mistral 5 Nano) and `block_tokens=4` (e.g. QSA).
    When `page_table is None`, block IDs address physical pool blocks
    `blk // (page_tokens // block_tokens)`; when `page_table` is supplied, block IDs
    address logical blocks translated through `page_table`. Invalid/OOB block or page IDs
    are safely masked. By default (`query_offset=None`), every selected sparse block is
    visible while `is_causal`/`window_left`/`window_right` apply to the optional live
    tail. Passing optional `query_offset` (non-negative `int` / `SymInt` or contiguous
    `int32` `[batch]` device tensor; sparse mode only) enables logical-position masking
    inside selected blocks (`k_pos = block_id * block_tokens + offset` against
    `q_pos = query_offset + q` with `is_causal`, `window_left`, and `window_right`),
    letting chunked sparse prefill freeze full pages first and attend exact partial
    open-group (`0..block_tokens-1`-token) tail blocks without extra tail work.
- **Post-sink output gate & fused `o_proj` input preparation:** Optional `attn_gate`
  (strided 4-D `float16`/`bfloat16`/`float32` `[batch, seq_q, q_heads, 1]` per-head scalar
  or `[batch, seq_q, q_heads, head_dim]` elementwise, matching `projected_attention`)
  multiplies each head output by `sigmoid(attn_gate)` in FP32 after sinks directly inside
  the Split-KV reduction kernel. Passing `prepare_for=o_proj.weight` (a 2-D
  `ConvRotInt8Tensor`, `ConvRotTrellisTensor`, or unquantized floating-point `[out_features,
  q_heads * head_dim]` weight matching `query.dtype` and `query.device`) fuses ConvRot INT8
  rotation and quantization (`group_size` in `{16, 64, 256}`, dynamic or static
  `act_per_tensor_scale`, with zero-LDS 1-CTA/token warp32 fusion for `q_heads * head_dim
  <= 4096` and `sm120`/`sm121` PDL) into the same epilogue and returns a
  [`PreparedActivation`](weights.md#shared-input-preparation-and-sibling-projections) ready for
  `linear` (or `(prepared, lse)` when `return_lse=True`).
- **Learned attention sinks & LSE merging:** Optional 1-D `sinks` (`[q_heads]`,
  `float16`/`bfloat16`/`float32`, strided) adds `exp(sinks[h])` to each query head's
  softmax denominator with zero value contribution (yielding `0.0` output and
  `lse == sinks[h]` when zero keys are visible). Combine multi-wave results (e.g.,
  frozen pages + local BF16 window/tail) with `return_lse=True` and
  `merge_attention_lse(outputs, lses, sinks=...)`: it accepts strided `outputs` sharing
  dtype in `{float16, bfloat16, float32, float64}`, matching-device `lses` whose per-wave
  dtypes may vary independently within that set, and optional same-rank broadcastable
  `sinks` (matching `outputs[0].shape[:-1]` via size-1 axes, e.g. `[1, 1, H]` for
  `[B, Q, H]`, folded once into the final merge step). It returns `merged_out` in
  `outputs[0].dtype` and `merged_lse` in `float64` whenever any input uses `float64`
  (else `float32`), masks exact `-inf` waves/sinks, propagates `NaN` (`+inf` LSE or sink
  yields `NaN`), and executes a single-launch fused Triton kernel on GPU for `1..8` waves
  (7-wave chunks for `> 8` waves, folding `sinks` once on the final chunk) across
  arbitrary `head_dim`, strided `[..., head_dim]` views, and
  `torch.compile(fullgraph=True, dynamic=True)`, falling back to PyTorch for CPU,
  autograd, `float64`, and negated/conjugated views.
- **Supported targets & graphs:** `TrellisKVPagePool` storage allocation and wrapping
  work on CPU for host staging, and `meta` / CUDA `FakeTensorMode` tracing are supported.
  Native `freeze_trellis_kv_pages_` and `trellis_attention` compute kernels
  target NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`) and AMD RDNA4
  (`gfx1200`/`gfx1201`) across all `seq_q >= 1`,
  `torch.compile(fullgraph=True, dynamic=True)`, and CUDA/HIP Graph capture; CPU and
  unsupported GPUs raise `ValueError` before mutating `pool`. See
  [`_trellis_kv/_nvidia/`](../src/piper_kernels/attention/_trellis_kv/_nvidia/) and
  [`_trellis_kv/_amd/`](../src/piper_kernels/attention/_trellis_kv/_amd/) for backend
  schedules and Gluon kernel architecture.

## Block-pooled sparse indexing

`SparseIndexerKeyCache`, `sparse_indexer_storage_specs`, `update_sparse_indexer_keys_`,
and `sparse_indexer_topk` (exported from `piper_kernels.attention`) provide reusable GPU
block-key compression and fused ReLU-sum scoring + deterministic `topk_per_row` block
selection for long-context sparse attention (such as Qwen4 QSA with `block_tokens=4`,
`D_idx in {128, 256}`, `H_idx in {4, 16}` and DeepSeek DSA / Hy4 Flash / Mistral 5 Nano
with `block_tokens=1` and signed `head_weights`):

```python
import torch
from piper_kernels.attention import (
    SparseIndexerKeyCache,
    sparse_indexer_topk,
    update_sparse_indexer_keys_,
)
from piper_kernels.ops import Norm

device = torch.device("cuda")
cache = SparseIndexerKeyCache.empty(
    batch_size=1, max_blocks=16384, head_dim=256, block_tokens=4, rope_dim=128, device=device
)
raw_k = torch.randn(1, 2051, 256, device=device, dtype=torch.bfloat16)
cos = torch.randn(1, 2051, 128, device=device, dtype=torch.bfloat16)
sin = torch.randn(1, 2051, 128, device=device, dtype=torch.bfloat16)
k_norm_w = torch.zeros(256, device=device, dtype=torch.bfloat16)
q = torch.randn(1, 4, 16, 256, device=device, dtype=torch.bfloat16)

with torch.inference_mode():
    # Averages raw keys across block_tokens=4 first, then 1+w RMSNorm, then group-start RoPE.
    num_blocks = update_sparse_indexer_keys_(
        raw_k, cache, cos=cos, sin=sin, norm=Norm.rms(k_norm_w, weight_offset=1.0)
    )
    block_ids, block_counts, tail_starts, tail_lengths = sparse_indexer_topk(
        q,
        cache.pooled_keys,
        top_k=512,
        block_tokens=4,
        is_causal=True,
        query_offset=2047,
        num_key_blocks=num_blocks,
        return_open_tail=True,
    )
```

Key contracts:

- **Block-key compression & zero-rollback circular ring (`update_sparse_indexer_keys_`):**
  Averages un-normed, un-rotated `raw_keys` (`[batch, seq_len, head_dim]`,
  `float16`/`bfloat16`/`float32`, `1 <= head_dim <= 256`) over each complete
  `block_tokens`-token group in FP32, then applies optional ungated normalization—either
  `Norm.rms` (supporting optional 1-D `weight`, `eps`, and `weight_offset` for
  `weight_offset + weight`, defaulting to `weight_offset=0.0`; pass `1.0` for zero-centered
  `1 + weight`) or mean-subtracting `Norm.layer` (supporting optional 1-D `weight`, `bias`,
  `eps`, and `weight_offset`)—followed by optional split-half group-start RoPE (`cos`, `sin`
  of shape `[1 or batch, seq_len, rope_dim]` for even `rope_dim <= head_dim`). Takes a
  caller-owned read-only `start_pos` (nonnegative `int`, default `0`, or 1-D `int32` device
  tensor `[batch]`, never mutated by the kernel) and stores open-group keys and group-start
  `(cos, sin)` in `cache`'s circular rings (`tail_keys` of shape
  `[batch, tail_ring_size, head_dim]` indexed by `pos % tail_ring_size`; `tail_cos`/`tail_sin`
  of shape `[batch, tail_ring_size // block_tokens, rope_dim]` indexed by
  `(pos // block_tokens) % (tail_ring_size // block_tokens)`). For speculative MTP
  verification with up to `max_verify = K + 1` tokens, allocate
  `tail_ring_size >= (block_tokens - 1) + max_verify` (positive multiple of `block_tokens`,
  e.g., `16` for `block_tokens=4, K <= 8`): incoming writes never clobber committed
  open-group slots, so advancing `start_pos += accepted` commits accepted entries
  automatically and rejected entries past `new_pos` are overwritten on the next step in a
  single GPU launch with zero replay or rollback buffers. For `block_tokens == 1`, no tail
  ring is allocated and writes land directly at `pooled_keys[:, pos + t]`.
- **Optional symmetric per-block INT8 cache (`dtype=torch.int8`):** Passing
  `dtype=torch.int8` to `SparseIndexerKeyCache.empty` (with optional floating-point
  `tail_dtype`, defaulting to `bfloat16`) or wrapping `int8` `pooled_keys` alongside
  `float32` `key_scales` (`[batch, max_blocks]`) via `SparseIndexerKeyCache.from_tensors`
  halves pooled key VRAM footprint. `update_sparse_indexer_keys_` fuses per-block
  symmetric INT8 quantization (`scale = max(|x|) / 127`) into block compression while
  keeping open-group `tail_keys` in floating point; pass `key_scales=cache.key_scales` to
  `sparse_indexer_topk` to score against INT8 keys with dynamic per-head INT8 queries.
- **Fused scoring & deterministic `topk_per_row` (`sparse_indexer_topk`):** Scores
  `query` (`[batch, seq_q, h_idx, d_idx]`, `float16`/`bfloat16`/`float32`) against `key`
  (`[batch, k_blocks, d_idx]`, matching `query.dtype` or `int8` paired with `float32`
  `key_scales` of shape `[batch, k_blocks]`) with
  `sum_h w[b, q, h] * ReLU(scale * dot(q_h, k))` (unit weights when
  `head_weights=None`, default `scale = d_idx**-0.5`) over bounded query chunks without
  materializing full `[B, Q, K_blocks]` matrices. Returns `int32` `block_ids`
  (`[batch, seq_q, top_k]`, strictly ascending valid IDs padded with `-1`) and
  `block_counts` (`[batch, seq_q]`), plus optional `(tail_starts, tail_lengths)` when
  `return_open_tail=True` so trailing open-group tokens (`0..block_tokens - 1`) remain
  disjoint from selected blocks without duplication. Exact ties (including `0.0` ReLU
  ties) break deterministically by smaller block ID, and rows with
  `visible_blocks <= top_k` bypass scoring.
- **Caller-managed storage, slicing & arenas:** `sparse_indexer_storage_specs` /
  `SparseIndexerKeyCache.storage_specs` accepts optional `tail_ring_size` (defaulting to
  `block_tokens` when `block_tokens > 1`) and returns the exact `(shape, dtype)` dict of
  active fields (omitting inactive `tail_*` / `key_scales`, all sharing dim 0 `batch_size`),
  matching `SparseIndexerKeyCache.from_tensors(**views, block_tokens=...)` and
  `cache.tensors()`. `SparseIndexerKeyCache` carries no internal token counters (all buffers
  are pure position-addressed arrays needing no zero-init or reset; resetting a sequence is
  just setting caller `start_pos = 0`) and supports interleaved per-slot shared arena views
  (such as `piper_loader.PageCache`) across eager execution, `torch.compile(fullgraph=True,
  dynamic=True)`, and CUDA/HIP Graph capture. Use `cache.slice(start, end)` for zero-copy
  batch-dimension views across all active fields.
- **Targets & tracing:** `SparseIndexerKeyCache` allocation and wrapping support CPU
  host staging, `meta`, and GPU. Compute kernels require a supported CUDA or ROCm GPU
  (raising `ValueError` on CPU before mutating `cache`) and support `meta` / CUDA
  `FakeTensorMode` tracing, `torch.compile(fullgraph=True, dynamic=True)`, and CUDA/HIP
  Graph capture.

## Ring-buffered & ephemeral-suffix KV attention

For unquantized BF16/FP16 sliding-window layers (such as local SWA target layers and
DFlash2 draft models) or short/medium flat KV caches where keeping KV uncompressed in a
fixed-size circular ring buffer avoids quantization and page-table overhead, pair
`prepare_attention_qkv` (scatter at `slot_indices = pos % cache_cap`) with
`ring_kv_attention` (exported from `piper_kernels.attention`):

```python
import torch
from piper_kernels.attention import ring_kv_attention

device = torch.device("cuda")
q = torch.randn(1, 16, 32, 128, device=device, dtype=torch.bfloat16)
ring_k = torch.randn(1, 2048, 2, 128, device=device, dtype=torch.bfloat16)
ring_v = torch.randn(1, 2048, 2, 128, device=device, dtype=torch.bfloat16)
cache_len = torch.tensor([5000], device=device, dtype=torch.int32)  # wrapped past cache_cap
block_k = torch.randn(1, 16, 2, 128, device=device, dtype=torch.bfloat16)
block_v = torch.randn(1, 16, 2, 128, device=device, dtype=torch.bfloat16)

with torch.inference_mode():
    # DFlash2 bidirectional block drafting: persistent context ring + throwaway block KV
    draft_out = ring_kv_attention(
        q,
        ring_k,
        ring_v,
        cache_len,
        k_extra=block_k,
        v_extra=block_v,
        is_causal=False,
        window_left=2047,
    )
    # Target causal sliding-window decode/verify with post-sink sigmoid output gate
    gate = torch.randn(1, 16, 32, 128, device=device, dtype=torch.bfloat16)
    swa_out, lse = ring_kv_attention(
        q,
        ring_k,
        ring_v,
        cache_len,
        attn_gate=gate,
        is_causal=True,
        window_left=2047,
        return_lse=True,
    )
```

Key contracts:

- **Circular ring addressing & arbitrary capacity:** `k_cache` and `v_cache`
  (`[batch, cache_cap, kv_heads, head_dim]`, `cache_cap >= 1`, `head_dim in {64, 128, 256}`,
  `float16`/`bfloat16`, contiguous last dim) store logical position `pos` at physical slot
  `pos % cache_cap`. `cache_len` (1-D strided `[batch]` `int32`/`int64` GPU tensor) gives
  the monotonically growing committed logical length per sequence (negative entries clamp to
  `0`; values `> cache_cap` expose the trailing `cache_cap` tokens
  `[cache_len[b] - cache_cap .. cache_len[b] - 1]`). Inactive slots beyond `cache_len[b]`
  are never read (`torch.empty` caches are safe).
- **Optional ephemeral suffix KV (`k_extra`, `v_extra`):** When supplied (matching
  `[batch, seq_extra, kv_heads, head_dim]`, `seq_extra >= 0`), the suffix tokens sit at
  logical positions `[cache_len[b] .. cache_len[b] + seq_extra - 1]` and participate in the
  same fused FP32 online softmax without concatenating or mutating `k_cache`/`v_cache`.
- **Bottom-right causal & sliding-window alignment:** Query `q` (`0 <= q < seq_q`) sits at
  logical position `q_pos = max(0, cache_len[b]) + seq_extra - seq_q + q` and attends visible keys
  `k_pos` satisfying `(window_left is None or k_pos >= q_pos - window_left)` and
  `(eff_right is None or k_pos <= q_pos + eff_right)` where `eff_right = 0` when
  `is_causal=True` (default) and `eff_right = window_right` otherwise. Queries with zero
  visible keys return `0.0` output and `-inf` LSE (or `sinks[h]` when `sinks` is provided).
- **Optional `sinks`, `attn_gate`, `return_lse`, and `prepare_for`:** Matches
  `trellis_attention`—strided 1-D `[q_heads]` natural-log `sinks`, strided 4-D
  `[batch, seq_q, q_heads, 1|head_dim]` post-sink FP32 sigmoid `attn_gate`, optional FP32
  natural-log `lse` (`[batch, seq_q, q_heads]`), and optional `prepare_for=o_proj.weight`
  (2-D `ConvRotInt8Tensor`, `ConvRotTrellisTensor`, or unquantized float
  `[out_features, q_heads * head_dim]`) to fuse ConvRot INT8 rotation/quantization into
  the reduction epilogue and return a `PreparedActivation` ready for `piper_kernels.ops.linear`.
- **Execution & targets:** Inference-only (rejects autograd and negated/conjugated views),
  supports `meta` / CUDA `FakeTensorMode`, `torch.compile(fullgraph=True, dynamic=True)`,
  and CUDA/HIP Graph capture with zero host readbacks on NVIDIA
  (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`) and AMD RDNA4 (`gfx1200`/`gfx1201`); CPU and
  unsupported GPUs raise `ValueError`.

## Pre-attention QK-Norm, RoPE & KV-cache scatter

`prepare_attention_qkv` (exported from `piper_kernels.attention`) fuses strided Q/K/V
unpacking (such as packed QKV or interleaved `[Q, gate]` projections), optional per-head
FP32 RMSNorm (weighted or weightless via `Norm.rms`), optional full or partial split-half
RoPE (omit `cos` and `sin` for NoPE layers), and optional flat or paged KV-cache scatter
into a single GPU launch:

```python
import torch
from piper_kernels.attention import prepare_attention_qkv
from piper_kernels.ops import Norm

device = torch.device("cuda")
q_gate = torch.randn(1, 1, 16, 2, 256, device=device, dtype=torch.bfloat16)
q = q_gate[:, :, :, 0, :]  # zero-copy strided slice
k = torch.randn(1, 1, 2, 256, device=device, dtype=torch.bfloat16)
v = torch.randn(1, 1, 2, 256, device=device, dtype=torch.bfloat16)
qw = torch.zeros(256, device=device, dtype=torch.bfloat16)
kw = torch.zeros(256, device=device, dtype=torch.bfloat16)
cos = torch.ones(4096, 64, device=device, dtype=torch.float32)
sin = torch.zeros(4096, 64, device=device, dtype=torch.float32)
positions = torch.tensor([[42]], device=device, dtype=torch.int32)
tail_k = torch.zeros(1, 64, 2, 256, device=device, dtype=torch.bfloat16)
tail_v = torch.zeros(1, 64, 2, 256, device=device, dtype=torch.bfloat16)
slot_indices = torch.tensor([[10]], device=device, dtype=torch.int32)

with torch.inference_mode():
    # Decode: returns contiguous q_out and scatters K/V into the live tail buffer.
    q_ready = prepare_attention_qkv(
        q,
        k,
        cos=cos,
        sin=sin,
        value=v,
        q_norm=Norm.rms(qw, weight_offset=1.0),
        k_norm=Norm.rms(kw, weight_offset=1.0),
        positions=positions,
        k_cache=tail_k,
        v_cache=tail_v,
        slot_indices=slot_indices,
    )
    # NoPE + weightless QK-Norm decode (omit cos/sin, pass Norm.rms(eps=...)):
    q_nope = prepare_attention_qkv(
        q,
        k,
        value=v,
        q_norm=Norm.rms(eps=1e-5),
        k_norm=Norm.rms(eps=1e-5),
        k_cache=tail_k,
        v_cache=tail_v,
        slot_indices=slot_indices,
    )
```

Key contracts:

- **Inputs, Q-only & KV-only modes:** Accepts optional strided 4-D token-major `query`
  (`[batch, seq_len, q_heads, head_dim]`, `float16`/`bfloat16`/`float32`,
  `2 <= head_dim <= 1024`), optional `key` (`[batch, seq_len, kv_heads, head_dim]`,
  matching `query.dtype` when `query` is provided), and optional `value` (matching `key`'s
  shape and dtype). At least one of `query` or `key` must be provided; last feature
  dimensions must be contiguous, and outer dimensions may be strided. Omit `key` for Q-only
  norm + optional RoPE (such as cross-attention or sparse-indexer queries), or pass
  `query=None` for KV-only K-norm + optional RoPE + KV-cache scatter (such as MTP KV-only
  catchup and MTP prefill) without allocating a dummy `query` tensor.
- **Optional QK-Norm (`Norm.rms`):** Pass independent ungated `q_norm` and/or `k_norm`
  constructed via `Norm.rms(weight=None, *, eps=None, weight_offset=None)`. `weight` may be
  a 1-D contiguous `[head_dim]` tensor (`float16`/`bfloat16`/`float32`) or `None` for
  weightless FP32 RMSNorm (used by models such as Llama 4 and Muse Glimmer); `eps` is a
  nonnegative finite float (default `1e-6`), and `weight_offset` (`0.0` for standard `w`
  scaling; `1.0` for zero-centered `1 + w` scaling) requires `weight` when nonzero.
  `Norm.layer` and gated `Norm.rms` are rejected.
- **Optional split-half RoPE (or NoPE):** Omit both `cos` and `sin` (and `positions`) for
  NoPE layers—the kernel uses a single coalesced full-width head load/store without reading
  trig tables. Otherwise supply matching `cos` and `sin` (`float16`/`bfloat16`/`float32`,
  even `rope_dim` in `[2, head_dim]`); channels `[rope_dim:head_dim]` pass through
  unrotated:
  - Per-token mode (`positions=None`): 2-D `[seq_len, rope_dim]` or 3-D
    `[1 or batch, seq_len, rope_dim]` (supports mRoPE and dynamic tables).
  - Table-lookup mode (`positions` provided): 2-D `[max_pos, rope_dim]` indexed by
    `int32`/`int64` `positions` (`[seq_len]` or `[1 or batch, seq_len]`), fusing the table
    gather into the same launch. Out-of-bounds or negative positions apply identity
    rotation with zero host readbacks.
- **Flat/ring & paged KV scatter:** Pass `k_cache` (plus optional `v_cache` matching
  `k_cache`'s shape and dtype, paired with `value`) and `int32`/`int64` `slot_indices`:
  - Flat/tail mode (`paged=False`, default): `[batch, cache_cap, kv_heads, head_dim]`
    (strided outer dims allowed, e.g. `[batch, kv_heads, cache_cap, head_dim].transpose(1, 2)`),
    with `slot_indices` of shape `[seq_len]` or `[1 or batch, seq_len]`.
  - Paged mode (`paged=True`): `[num_pages, page_tokens, kv_heads, head_dim]` (`page_tokens >= 1`)
    addressed by flat slot `page = slot // page_tokens`, `offset = slot % page_tokens`
    (`slot_indices` shape `[batch, seq_len]` when `batch != 1`).
  - Mutated caches must have non-overlapping, non-broadcast strides and disjoint storage
    from each other and from all read inputs. Out-of-bounds or negative `slot_indices` are
    safe no-ops (leaving untouched slots unchanged); valid slots within one call must be
    distinct.
- **Outputs & targets:** When `query` is provided, returns contiguous `q_out`
  (`[batch, seq_len, q_heads, head_dim]`), or `(q_out, k_out)` when `return_k=True`. In
  KV-only mode (`query=None`), returns contiguous `k_out`
  (`[batch, seq_len, kv_heads, head_dim]`) when `return_k=True` and `None` when scattering
  into caches with `return_k=False` (`k_cache` or `return_k=True` is required whenever
  `key` is provided). Inference-only on NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`, with `sm120`/`sm121` PDL on small decode
  batches) and AMD RDNA4 (`gfx1200`/`gfx1201`), raising `ValueError` on CPU or unsupported
  GPUs before mutating caches; supports `meta` / CUDA `FakeTensorMode`,
  `torch.compile(fullgraph=True, dynamic=True)`, and CUDA/HIP Graph capture.

## Projected attention

`projected_attention` (exported from `piper_kernels.attention`) runs a
complete stateless attention block—Q/K/V projections, optional per-head Q/K RMSNorm and
split-half RoPE, dense or sparse attention, output projection, and optional gated/indexed
residual updates—behind one format-polymorphic call without FX graph pattern matching:

```python
import torch
from piper_kernels.attention import SparsePiperConfig, projected_attention
from piper_kernels.ops import Norm, prepare_input

# Dense or cross-attention with ConvRotInt8Tensor / ConvRotTrellisTensor / unquantized weights:
prep = prepare_input(hidden, q_weight, norm=Norm.rms(attn_norm_weight, eps=1e-5))
projected_attention(
    prep,  # reuse fused norm+rotation PreparedActivation snapshot directly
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
    sparse=SparsePiperConfig(keep_ratios, routing="minmax"),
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
  - `attention="piper"` (default): runs quantized `piper_attention` across unquantized,
    quantized, and mixed weights (FP16/BF16, `head_dim` 64, 128, or 256, inference-only,
    supported NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`) or AMD RDNA4 GPU; `meta` and CUDA `FakeTensorMode`
    tracing remain supported; CPU and unsupported GPUs/dtypes/head dims raise `ValueError`
    before mutating `out`).
  - `attention="sdpa"`: runs floating-point PyTorch SDPA across unquantized, quantized, or mixed
    weights (CPU or GPU for unquantized weights; FP16/BF16/FP32/FP64; arbitrary `head_dim`).
    Bypasses the fused ConvRot INT8 attention path and cannot be combined with `sparse`.
- **Weight formats & autograd:** Accepts unquantized floating-point `torch.Tensor` weights (with
  autograd when `attention="sdpa"`, `sparse=None`, and `out=None`), `ConvRotInt8Tensor`,
  and `ConvRotTrellisTensor`, including mixed combinations. `attention="piper"`,
  quantized or sparse calls, and `out != None` are inference-only (`RuntimeError` under
  autograd); quantized weights require a supported GPU (`ValueError` on CPU; `meta`
  tracing is supported).
- **Optional attention sinks (`sinks`) & output gating (`attn_gate`):** Accepts strided
  1-D `[q_heads]` natural-log `sinks` and optional strided 4-D `attn_gate`
  (`[batch, seq_q, q_heads, 1]` per-head scalar or `[batch, seq_q, q_heads, head_dim]`
  elementwise, `float16`/`bfloat16`/`float32`, plus `float64` with `attention="sdpa"`).
  `attn_gate` applies `attn_out * sigmoid(attn_gate)` in FP32 (or FP64) immediately before
  `o_proj` (after optional coarse residual), forwarding across dense `"piper"`, `"sdpa"`
  (differentiable), `sparse_piper_attention`, and fused ConvRot INT8 dense/sparse fast paths
  (including bounded `chunk_rows` windows and `head_slices > 1`, with zero extra
  intermediate activation buffers).
- **Direct ConvRot INT8 fast paths:** Homogeneous `ConvRotInt8Tensor` blocks with per-head
  Q/K RMSNorm and split-half RoPE on supported GPUs (`sm89`/`sm120`/`sm121` and AMD RDNA4; MHA/GQA for
  sparse, MHA/GQA and self/cross-attention for dense with `attention="piper"`) dispatch
  directly to fused direct-to-INT8 Q/K/V projection, bounded `chunk_rows` query-window
  attention-to-output projection, optional `head_slices` K/V slicing, and fused residual
  epilogues—eagerly and under `torch.compile(fullgraph=True, dynamic=True)`.
- **Modular KV-cached LLM decode:** Keep stateful KV-cached attention modular with
  `prepare_input`, `linear_projections`, `prepare_attention_qkv`, `ring_kv_attention`,
  `freeze_trellis_kv_pages_`, and `trellis_attention`.

## Compilation

Standalone attention (`piper_attention`, `sparse_piper_attention`) and
`projected_attention` compile directly with `torch.compile(..., fullgraph=True)`
without custom Inductor compiler options. Replacing a `SparsePiperConfig` with
another of the same head count and routing policy reuses compiled graphs. Because
runtime profiles and multi-chunk fused attention disable automatic Inductor CUDA
graph capture around those ops, use explicit CUDA graphs when a profile is fixed
and recapture if it changes.

For in-place gated residual updates without full-size intermediate output
buffers, pass `residual=hidden, residual_gate=..., residual_gate_indices=..., out=hidden`
(and optionally `head_slices=2` to halve active K/V memory; ignored on `ConvRotTrellisTensor`
weights so callers do not need to branch on weight format) directly to
`projected_attention`. ConvRot INT8 fused attention uses fused 16-bit
[residual epilogues](../src/piper_kernels/ops/_linear/convrot/int8/_nvidia/kernels/gemm_tma.py)
on `sm120`/`sm121` and RDNA4; see the
[fusion internals](../src/piper_kernels/attention/_projected/convrot/README.md)
for storage contracts, bounded-window internals, and head slicing.

Return to [README](../README.md), [weights](weights.md), or
[benchmarks](../benchmarks/README.md).
