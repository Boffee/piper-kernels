# Trellis-coded weights (Trellis v4)

Trellis coding stores a ConvRot INT8 weight in 1 to 6 bits per weight (`2` to `6` for
`T = 16`). It can be
executed directly in memory via `ConvRotTrellisTensor` (`F.linear` / `F.embedding`) and
`piper_kernels.ops.moe_ffn` (`"convrot_trellis"` 3-D uniform or 1-D variable-row + `slot_offsets`
expert slabs) or transcoded into `ConvRotInt8Tensor`
via `ConvRotTrellisTensor.empty_active` / `transcode_into`. This README owns the format
and its encoder; the
[weights guide](../../../../docs/weights.md#encode-execute-and-decode-trellis-coded-weights)
shows the API.

Trellis v4 is a **universal single-decoder** 2-D vector trellis (`VECTOR_DIM = 2`,
`STATE_BITS = 18`) using a parallel 24-bit multiplicative hash
(`0x009E3779`, `0x00DA9423`, derived from QTIP's byte-sum codebook,
[Tseng et al., 2024, arXiv:2406.11235](https://arxiv.org/abs/2406.11235)) with signed
`int8` byte sums and an exact 6-bit fixed-point integer block scale (`Fix8+Rnd`). Every
block is tail-biting, guard-free (`WRAP_GUARD_BYTES = 0`), 4-byte-aligned, and supports
variable rates from 1.0 to 6.0 code bits per weight with zero 3-word paths and zero FP32
decode arithmetic.

## Stored tensors

A logical `[out, in]` weight, already rotated for its ConvRot group size, is cut
into blocks of `T = block_size` consecutive weights of a row (`T ∈ {16, 32, 64, 128, 256}`,
giving `num_steps = T / 2` V=2 trellis steps per block). Each block is one circular
tail-biting trellis sequence with its own 1-byte fixed-point block scale and **zero
wrap guard bytes**. `ConvRotTrellisTensor` stores these tensors alongside `block_size`:

| Tensor | Shape | Dtype | Meaning |
|---|---|---|---|
| `bitstreams` | `[out, row_bytes]` or `[num_slots, out, row_bytes]` (uniform) / `[total_bytes]` (variable-row) | uint8 | Guard-free circular little-endian block bitstreams (4-byte-aligned length, `storage_offset`, and `data_ptr`; 3-D uniform outer-strided slabs require 8B-aligned `stride(0)` for `T = 256` and 4B otherwise) |
| `block_scales` | `[out, in / T]` or `[num_slots, out, in / T]` | uint8 | Fixed-point 6-bit block scale `m_b = code & 63` (`0..63`, top 2 bits masked/reserved) |
| `scale` | `[out]` / `[out, 1]` or `[num_slots, out]` / `[num_slots, out, 1]` | float32 | Row scale, the ConvRot INT8 `scale` unchanged |
| `row_offsets` | `None` (uniform) / `[out + 1]` or `[num_slots, out + 1]` (variable-row) | int32 | Optional cumulative per-block stored bytes per row (`width_r = row_offsets[r + 1] - row_offsets[r]`, multiple of `max(4, T / 16)`) |
| `slot_offsets` | `None` (2-D or 3-D uniform) / `[num_slots]` (3-D variable-row) | int64 | Optional per-slot byte base offset into 1-D `bitstreams` (8B-aligned for `T = 256`, 4B otherwise) |

Trellis weights support two self-describing storage layouts with zero extra metadata keys:

- **Uniform (`row_offsets=None`, 3-D `slot_offsets=None`):** `bitstreams` is 2-D `[out, row_bytes]`
  or 3-D `[num_slots, out, row_bytes]` (contiguous or outer-strided 1-DMA slab view), with constant
  per-block byte width `width = row_bytes / (in / T)` derived in O(1) from tensor shape. Addressing
  is 64-bit end-to-end with no 2 GiB `int32` table cap and zero offset buffers allocated or loaded.
  `ConvRotTrellisTensor.from_hp` with scalar `code_bits` produces uniform storage natively.
- **Variable-row (`row_offsets` present):** `bitstreams` is a 1-D `[total_bytes]` row-concatenated
  buffer paired with `int32` `row_offsets` (and `int64` `slot_offsets` for 3-D). Row `r`'s `in / T`
  blocks of `width_r = row_offsets[r + 1] - row_offsets[r]` stored bytes (`B_r = 8 · width_r` code
  bits, `wpb_r = width_r / 4` little-endian `uint32` words) sit back-to-back starting at byte
  `(in / T) · (row_offsets[r] - row_offsets[0])` (plus `slot_offsets[s]` for 3-D). Per-row tensor
  `code_bits` in `from_hp` produces variable-row storage.

In both layouts, each block has 1 byte of `block_scales` (`BLOCK_OVERHEAD_BITS = 8`, `+0.03125 bpw`
at `T = 256`), and a checkpoint needs only the block size `T`, the ConvRot group size, and the
logical dtype alongside its stored tensors.

For variable-row weights, `row_offsets` must be non-negative and non-decreasing, each row width
must be a multiple of `max(4, T / 16)` in `[max(4, T / 8), 3·T / 4]` (constant V=2 step width
`step_bits ∈ [2, 12]`, `0.5 bpw` granularity at `T ∈ {64, 128, 256}`; `step_bits ∈ [4, 12]` for
`T = 16`), and `(in / T) · (row_offsets[out] - row_offsets[0])` must fit within
`bitstreams.numel()` (or `bitstreams.numel() - slot_offsets[s]` per slot); these are caller
preconditions (no host readback or synchronization at decode time). `"convrot_trellis"` MoE slabs
accept both native 3-D uniform `[num_slots, out, row_bytes]` buffers (contiguous or outer-strided
1-DMA swap slabs) and 1-D variable-row `[total_bytes]` buffers paired with `row_offsets` and
`slot_offsets`.

`piper_kernels.weights.trellis` exports `TrellisHessian`, `TrellisLayout`, `resolve_block_size`,
and `supported_code_bits`.

## Decoding a block (frozen wire format)

A block's `B = 8 · bytes` code bits are stored little-endian (`bit 0` is the LSB of
byte `0`) in `wpb = bytes / 4` logical `uint32` words `W[0 .. wpb - 1]` and wrap
circularly modulo `B` (word-wise `fw1 = (fw0 + 1) % wpb`).

1. **Constant V=2 step width.** Let `num_steps = T / 2`. Every trellis step `t`
   (`0 <= t < num_steps`, producing weights `2t` and `2t + 1`) shifts in the exact same
   integer width `step_bits = B / num_steps = 16 · bytes / T ∈ [2, 12]` bits (`0.5 bpw`
   code granularity at `T ∈ {64, 128, 256}`; `step_bits ∈ [4, 12]` at `T = 16`). For example,
   `T = 256` (`num_steps = 128`) at `2.5` code bpw (`bytes = 80`, `B = 640`) has `step_bits = 5`
   on every step, and `1.0` code bpw (`bytes = 32`, `B = 256`) has `step_bits = 2`.
2. **Circular 18-bit states.** Step `t`'s 18-bit state `s_t ∈ [0, 2^18 - 1]` is the
   circular little-endian bit window starting at `o_t = step_bits · t` (bits
   `(o_t + b) mod B` for `b = 0..17`, LSB to MSB).
   - **Single 2-word window across 1.0–6.0 bpw:** For any consecutive pair of states
     `(s_{2g}, s_{2g+1})` (= 4 weights), `d1 = step_bits <= 12`, so
     `d1 + 18 <= 30 <= 32`. Both states ALWAYS fit inside ONE 32-bit funnel shift
     `win = alignbit(W[(fw0 + 1) % wpb], W[fw0], o_{2g} & 31)` where `fw0 = o_{2g} >> 5`:
     `s_{2g} = win & 0x3FFFF`, `s_{2g+1} = (win >> step_bits) & 0x3FFFF`. There is NO 3-word
     (`needs_w2`) path anywhere in Trellis v4.
   - **4-state 1-window fast path (`1.0–2.0 bpw`):** At `step_bits ∈ {2, 3, 4}` (`bytes ∈ {32, 48, 64}`
     at `T = 256`), 4 consecutive states (= 8 weights) satisfy `3 · step_bits <= 12 <= 14`, so all
     4 states extract from ONE 32-bit window (`2` cross-lane shuffles instead of `4`).
   - **4-state 64-bit window fast path (`1.0–3.0 bpw`):** At `step_bits ∈ {2..6}` (`bytes ∈ {32..96}`
     at `T = 256`), 4 consecutive states span at most 36 bits from `o_{4t}`, extracting cleanly from
     one 64-bit `(w1:w0)` pair (`2` cross-lane shuffles).
3. **Parallel 24-bit multiplicative hash.** Each 18-bit state `s_t` emits two signed
   numerators `(n_{2t}, n_{2t+1}) ∈ [-512, +508]^2`:
   ```text
   h0 = (0x009E3779 * s_t) & 0xFFFFFFFF
   h1 = (0x00DA9423 * s_t) & 0xFFFFFFFF
   n0 = signed_int8_byte_sum(h0)
   n1 = signed_int8_byte_sum(h1)
   ```
   Because `h0` and `h1` depend only on `s_t` (not on each other), neither backend needs
   a `0xFFFFFF` mask or a serial multiply dependency: AMD RDNA4 issues parallel
   `v_mul_u32_u24` + `v_dot4_i32_i8`, and NVIDIA issues parallel `mul.lo.u32` +
   `dp4a.s32.s32`.
4. **Canonical Fix8+Rnd INT8 weight.** With `m_b = block_scales[blk] & 63` (`0 <= m_b <= 63`,
   so all 256 `uint8` codes are valid without host scans):
   ```text
   q_i = (n_i * m_b + 128) >> 8    # exact arithmetic right shift (floor div by 256)
   ```
   Since `n_i ∈ [-512, +508]` and `m_b ∈ [0, 63]`, `n_i * m_b + 128 ∈ [-32128, +32132]`,
   so `q_i` is ALWAYS strictly inside `[-126, +125]` and equals **byte 1** of the 32-bit
   two's-complement integer `n_i * m_b + 128` — zero FP32, zero clamp, zero shift, and
   constant rounding offset `128` with zero per-block bias computation (fused directly into
   `v_dot4_i32_i8(mb_x4, h, 128)` on RDNA4 and `dp4a.s32.s32(mb_x4, h, 128)` on NVIDIA).

**One canonical decoded weight everywhere:** `ConvRotTrellisTensor.dequantize()`,
`transcode_into(ConvRotInt8Tensor)`, `linear_w8a8`, MoE, CPU, AMD, and
NVIDIA all decode this exact same canonical `int8` value `q_i` (there is no separate
unrounded FP32 weight path).

## Backend status & implementations

- **Shared Triton (`_decode/kernels.py`, `_decode/dispatch.py`, `ops/_linear/convrot/trellis/dispatch.py`):**
  Single circular 2-word V=2 L=18 Fix8+Rnd decode kernels (`trellis_decode_int8_kernel`,
  `trellis_decode_slots_int8_kernel`).
  Uses `packed32_u24_dot4_2states_4w_int8` on AMD RDNA4,
  `packed32_dp4a_2states_4w_int8` on NVIDIA CUDA, and portable 64-bit extraction
  elsewhere. Handles 4-byte-aligned variable-row 1-D linear bitstreams and 1-D
  `slot_offsets` MoE slabs via direct aligned `uint32` word loads.
- **AMD RDNA4 (`gfx1200`/`gfx1201`) — Complete & verified on RX 9070 XT:**
  - *Zero-LDS Gluon wave32 `ds_bpermute_b32` + `v_dot4_i32_i8` W8A8 GEMV*
    ([`_amd/gemv_int8.py`](_amd/gemv_int8.py)): serves low-`M` linear (`M = 1..8`, or
    `M = 1..4` for `N >= K` projections) and MoE decode/batched (`avg_m <= 8`,
    4-byte-aligned 1-D `slot_offsets`). Uses 2-stage software-prefetched K-block
    pipelining (`unroll_k = 2`), scalar per-row 3-tier dispatch (`block_n = 1`) for
    `T = 256`: fixed-stride `w128` (`4.0 bpw`), `win64` (`1.0–3.0 bpw`) 4-state fast
    paths, and clean 64-bit `b64` loads (`3.5` and `4.5–6.0 bpw`; every `T = 256`
    block width is a multiple of 16 bytes, so `wpb % 4 == 0` is always even with zero
    odd-word wrap or tail-peeling paths).
  - *Fused Gluon LDS W8A8 WMMA* ([`_amd/isa.py`](_amd/isa.py)): serves linear `M = 9..512`
    and MoE prefill `avg_m <= 512` (`block_size ∈ {64, 128, 256}`, 1-D `slot_offsets`)
    with a single circular 2-word Fix8+Rnd decode tier (no `tier=0/1/2` or `needs_w2`
    branches).
- **NVIDIA SM8x & SM12x (`sm80`–`sm89`, `sm120`–`sm121`) — Verified live on RTX 5090 (`sm120`) and offline on `sm80`/`sm86`/`sm89`/`sm121`:**
  - *Persistent FP16×2 V=2 L=18 Viterbi encoder* ([`_nvidia/viterbi_forward.py`](_nvidia/viterbi_forward.py)):
    unified SMEM inner-step engine across all `k ∈ [2..12]` (`1.0–6.0 bpw`) with vectorized
    `u32`/`v2.u32`/`v4.u32` state loads/stores, `i`-outer / `p`-inner decode amortization
    (`1`, `2`, `4`, `8`, or `16` pairs/CTA selected by batch size), 8-op `dp4a`/`prmt` Fix8+Rnd
    decode PTX, bit-exact 2-level chunked argmin on pure SMEM `k >= 9`, deterministic
    tie-breaking fused `fma` argmin and cost-only PTX, and tight backpointers (2-bit packed at
    `k = 2`, 4-bit at `k ∈ {3, 4}`, `uint16` at `k ∈ {5..8}`, `uint32` at `k >= 9`) — running
    in pure SMEM whenever `2 * CAP * PAIRS * 4 <= 64 KiB` (covering `L = 18, k >= 8`,
    small/medium `k ∈ {5, 6, 7}`, and coarse `L ∈ {10, 12}`), or group-parallel SMEM butterfly
    tiles (`M = 1` warp-local for `k ∈ {5, 6, 7}`; coalesced-gather multi-step `M = 2` for
    `k = 4`, `M = 3` for `k = 3`, `M = 4` for `k = 2`) with tile-contiguous backpointers and
    zero-sync GPU `m_b` bucket packing.
  - *Zero-SMEM Gluon `shfl.sync` + `dp4a.s32.s32` W8A8 GEMV*
    ([`_nvidia/gemv_w8a8.py`](_nvidia/gemv_w8a8.py),
    [`ops/_linear/convrot/trellis/_nvidia/kernels/gemv.py`](../../ops/_linear/convrot/trellis/_nvidia/kernels/gemv.py),
    [`ops/_moe/_nvidia/kernels/gemv_w8a8.py`](../../ops/_moe/_nvidia/kernels/gemv_w8a8.py)): serves linear `M = 1..8`
    and MoE decode/batched (`m1` and `batched`, 1-D `slot_offsets` aligned to 8 bytes for
    `block_size = 256` and 4 bytes for `block_size ∈ {64, 128}`). Fuses signed byte-sum and
    Fix8+Rnd scaling into one `dp4a.s32.s32(mb_x4, h, 128)` per weight (zero FP32, zero
    per-block bias, zero clamp), uses `shr.u32` + `and.b32` / `shf.r.wrap.b32` without
    `bfe.u32`, and shares one unified whole-block 2-stage software-prefetched loop for
    `bs ∈ {128, 256}` across all `1.0–6.0 bpw` rungs (loading consecutive `uint32` pairs per
    lane via `ld.global.cs.v2.u32` on 8-byte-aligned linear weights and 8-byte-aligned MoE
    `slot_offsets`, with opt-in grouped `ld.global.cs.u32` (`[$1]`/`[$1+4]`) on the
    `active_m = 4` branch of dynamic-loop (`bpr >= 3`) 4-row/warp non-Split-K `block_m = 4` MoE
    `down_proj` to stay in SM12x's 128-reg occupancy tier, and a straight-line unrolled
    `static_bpr ∈ {1, 2}` short-`K` path inside `_loop_whole` that keeps MoE `bpr ∈ {1, 2}`
    projections in `32–64` regs on full 64-bit `v2.u32` loads; linear hoists a zero-SMEM scalar CTA-uniform `win64` check to
    route `1.0–3.0` and `4.0 bpw` CTAs to 2-shuffle 64-bit window decode and `3.5`/`5.0`/`6.0 bpw`
    CTAs to 4-shuffle decode, while shallow-`K` MoE uses single-path 4-shuffle decode),
    alongside a 2-stage half-warp paired loop for `bs = 64`.
  - *Fused Gluon SMEM `async_copy` + `mma_v2` W8A8*
    ([`_nvidia/gemm_w8a8.py`](_nvidia/gemm_w8a8.py),
    [`ops/_linear/convrot/trellis/_nvidia/kernels/gemm.py`](../../ops/_linear/convrot/trellis/_nvidia/kernels/gemm.py),
    [`ops/_moe/_nvidia/kernels/gemm_w8a8.py`](../../ops/_moe/_nvidia/kernels/gemm_w8a8.py)): serves linear `M = 9..256`
    (`block_size = 256`; `M = 9..128` for `64/128`, with `group_m = 8` L2 tile
    swizzling) and MoE prefill (`avg_m <= 512`, 4-byte-aligned 1-D `slot_offsets`)
    with a single circular 2-word Fix8+Rnd decode tier and Ampere `cp.async` activation
    pipelining feeding `mma.sync.aligned.m16n8k32` (no `needs_w2` tier).

## Layout limits

| Value | Supported | Why |
|---|---|---|
| Block size `T` | Power of two in `{16, 32, 64, 128, 256}` | Matches ConvRot powers of two; eliminates non-pow2 `block_size` subtile/division paths |
| Code bits per block `B` | Multiples of `8 · max(4, T / 16)` in `[max(32, T), 6·T]` (`bytes = B / 8`) | Constant `step_bits ∈ [2, 12]` (`[4, 12]` at `T = 16`) per V=2 step in guard-free 4-byte-aligned blocks (`0.5 bpw` granularity for `T >= 64`) |

Constant V=2 step width gives `0.5 bpw` rate granularity at `T ∈ {64, 128, 256}` (16-byte
multiples at `T = 256`, 8-byte multiples at `T = 128`, 4-byte multiples at `T = 64`) and
eliminates fractional-step bit-offset math, odd-word wrap patching, and non-power-of-two
kernel specializations across all backends.

The block size must divide the weight's input width. `resolve_block_size` chooses the
largest power of two in `{16, 32, 64, 128, 256}` that divides it: 256 for most widths,
128 for 2688.

## Encoding

`ConvRotTrellisTensor.from_hp(weight, group_size=..., code_bits=..., block_size=None)` rotates
the weight in FP32 and encodes each block. `code_bits` specifies the exact payload code bits per
weight (excluding each block's 1-byte fixed-point scale, which adds `8 / T` bits per weight:
`+0.03125 bpw` at `T = 256`) as either a uniform scalar or a per-row tensor (`[out]` for 2-D or
`[num_slots, out]` for 3-D). Every entry must be an exact rung in `supported_code_bits(T)`:
- `T ∈ {64, 128, 256}`: `(1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)` (`0.5` steps;
  on `T = 256`, `bytes_per_block ∈ {32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192}`, e.g.
  `4.5` stores 144 code bytes with `step_bits = 9`, `4.0` stores 128 code bytes with
  `step_bits = 8`, `2.0` stores 64 code bytes with `step_bits = 4`, and `1.0` stores 32 code
  bytes with `step_bits = 2`).
- `T = 32`: `(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)` (`1.0` steps).
- `T = 16`: `(2.0, 4.0, 6.0)` (`2.0` steps; floored at `2.0` to preserve 4-byte block alignment).

When `code_bits` varies across rows, rows are packed into memory-bounded rate-grouped chunks,
encoded concurrently across per-rate CUDA streams (with lockstep per-column GEMMs under
Block-LDLQ), and bit-packed directly into the 1-D `bitstreams` buffer on GPU.

The encoder ([`_encoder/dispatch.py`](_encoder/dispatch.py), [`_encoder/kernels.py`](_encoder/kernels.py)) reverses V=2 step order into the persistent Viterbi solver,
packs guard-free circular little-endian 18-bit bitstreams, and minimizes squared error
against exact Fix8+Rnd INT8 weights in the rotated basis:
1. Stage 1 analytically estimates per-block scales from a Bennett 4-byte-sum + tail-clipping
   proxy and selects each row's scale across 29 multipliers (snapping `m_b ∈ [1..63]`).
2. Stage 2 runs a cost-only coarse Viterbi check (`L = 10` for `k <= 9`, `L = 12` for
   `k >= 10`) over the 5 nearest `m_b` codes (`radius = 2`).
3. Stage 3 runs one tail-biting `L = 18` Viterbi pass (QTIP Algorithm 4 overlap) and
   refits each block's `m_b` across 17 nearby integer codes (`radius = 8`).

When `hessian` is passed (raw unrotated `H [in, in]` or a pre-factored
`TrellisHessian`), `TrellisHessian.from_hessian` symmetrizes `H`, rotates it in FP64
into the ConvRot basis (`M^T H M`), adds `damping * mean(diag_pos) * I` for Cholesky
factor `L`, and sweeps blocks right-to-left with Block-LDLQ error feedback.

### Real-weight SQNR validation

Measured across 8 real BF16 layers from MiniMax-H3 DiT (`to_q`, `down`, `gate`, `to_out`),
Qwen3-0.6B (`q_proj`, `down_proj`, `gate_proj` incl. kurtosis 6.30), and Gemma3-12B
(`v_proj`), with exact circular wrap (`T = 256`, `group_size = 256`, data-free MSE):

| Code bpw (v4 total bpw) | 2.00 (2.03) | 2.25 (2.28) | 3.00 (3.03) | 4.00 (4.03) | 6.00 (6.03) |
|---|---|---|---|---|---|
| v3 V=1 L=16 UE4M4+4B guard (dB) | 11.54 | 13.01 | 17.46 | 23.40 | 35.20 |
| **v4 V=2 L=18 Fix8+Rnd guard-free (dB)** | **11.62** (+0.08) | **13.08** (+0.07) | **17.51** (+0.05) | **23.36** (-0.05) | **34.79** (-0.41) |

Dropping the 4-byte wrap guard saves `0.125 bpw` of VRAM on every block, so v4 matches
or beats v3 across the full 2–6 bpw range at equal VRAM while unifying all paths onto
one guard-free integer decoder.
