# Trellis-coded weights (Trellis v4)

Trellis coding stores a ConvRot INT8 weight in 2 to 6 bits per weight. It can be
executed directly in memory via `ConvRotTrellisTensor` (`F.linear`) and
`piper_kernels.ops.moe_ffn` (`"convrot_trellis"` across uniform 4-D, 2-D variable-row, and
1-D variable-row + `slot_offsets` expert slabs) or transcoded into `ConvRotInt8Tensor`
via `ConvRotTrellisTensor.empty_active` / `transcode_into`. This README owns the format
and its encoder; the
[weights guide](../../../../docs/weights.md#encode-execute-and-decode-trellis-coded-weights)
shows the API.

Trellis v4 is a **universal single-decoder** 2-D vector trellis (`VECTOR_DIM = 2`,
`STATE_BITS = 18`) using a chained 24-bit zero-increment 1MAD hash
(`0x009E3779 -> 0x006B43A9`, derived from QTIP,
[Tseng et al., 2024, arXiv:2406.11235](https://arxiv.org/abs/2406.11235)) and an exact
6-bit fixed-point integer block scale (`Fix8+Rnd`). Every block is tail-biting,
guard-free (`WRAP_GUARD_BYTES = 0`), 4-byte-aligned, and supports variable rates from
2.0 to 6.0 code bits per weight with zero 3-word paths and zero FP32 decode arithmetic.

## Stored tensors

A logical `[out, in]` weight, already rotated for its ConvRot group size, is cut
into blocks of `T = block_size` consecutive weights of a row (even, `16 <= T <= 256`,
giving `num_steps = T / 2` V=2 trellis steps per block). Each block is one circular
tail-biting trellis sequence with its own 1-byte fixed-point block scale and **zero
wrap guard bytes**. `TrellisStorage` holds the tensors and the block size:

| Tensor | Shape | Dtype | Meaning |
|---|---|---|---|
| `bitstreams` | `[out, in / T, bytes]` | uint8 | Guard-free circular little-endian block bitstream (`bytes == code_bytes`, multiple of 4) |
| `block_scales` | `[out, in / T]` | uint8 | Fixed-point 6-bit block scale `m_b = code & 63` (`0..63`, top 2 bits masked/reserved) |
| `scale` | `[out]` or `[out, 1]` | float32 | Row scale, the ConvRot INT8 `scale` unchanged |

The stored bytes per block set the rate: each block stores `bytes = code_bytes`
(a multiple of 4, `B = 8 · bytes` code bits, `wpb = bytes / 4` little-endian `uint32`
words) and 1 byte of `block_scales` (`BLOCK_OVERHEAD_BITS = 8`, `+0.03125 bpw` at
`T = 256` vs. `+0.15625 bpw` in v3). Besides the tensors, a checkpoint needs only the
block size `T`, the ConvRot group size, and the logical dtype. Because each tensor's
rate comes from its own shape, rates can differ between tensors.

`ConvRotTrellisTensor.from_quantized` and `from_storage` also accept a variable-row
layout via `row_offsets` (`int32 [out + 1]`): `bitstreams` becomes 1-D `uint8 [total_bytes]`,
storing each row `r`'s `in / T` blocks of `width_r = row_offsets[r + 1] - row_offsets[r]`
stored bytes back-to-back starting at byte `(in / T) · (row_offsets[r] - row_offsets[0])`.
`row_offsets` must be non-negative and non-decreasing, each row width must be a multiple of
4 in `[⌈2·T / 32⌉·4, ⌊6·T / 32⌋·4]`, and
`(in / T) · (row_offsets[out] - row_offsets[0])` must fit within `bitstreams.numel()`; these
are caller preconditions (no host readback or synchronization at decode time).
`"convrot_trellis"` MoE 2-D and 1-D variable-row slabs follow the same per-slot
`row_offsets` (`int32 [num_slots, out + 1]`) bounds and require non-negative `slot_offsets`
whose per-slot ranges fit within `bitstreams.numel()`.

`piper_kernels.weights.trellis` exports `TrellisHessian`, `TrellisLayout`, `resolve_block_size`,
and `resolve_layout` alongside `TrellisStorage`.

## Decoding a block (frozen wire format)

A block's `B = 8 · bytes` code bits are stored little-endian (`bit 0` is the LSB of
byte `0`) in `wpb = bytes / 4` logical `uint32` words `W[0 .. wpb - 1]` and wrap
circularly modulo `B` (word-wise `fw1 = (fw0 + 1) % wpb`).

1. **V=2 step widths.** Let `num_steps = T / 2`. Trellis step `t` (`0 <= t < num_steps`,
   producing weights `2t` and `2t + 1`) shifts in `k_t ∈ [4, 12]` bits:
   `step_bits = ⌊B / num_steps⌋`, `num_wide_steps = B - step_bits · num_steps`, and
   `k_t = step_bits + ⌊(t + 1) · num_wide_steps / num_steps⌋ - ⌊t · num_wide_steps / num_steps⌋`.
   For example, `T = 256` (`num_steps = 128`) at 2.25 code bpw (`bytes = 72`, `B = 576`)
   has `step_bits = 4`, `num_wide_steps = 64` (alternating 4- and 5-bit steps).
2. **Circular 18-bit states.** Step `t`'s 18-bit state `s_t ∈ [0, 2^18 - 1]` is the
   circular little-endian bit window starting at
   `o_t = step_bits · t + ⌊(t + 1) · num_wide_steps / num_steps⌋` (bits
   `(o_t + b) mod B` for `b = 0..17`, LSB to MSB).
   - **Single 2-word window across 2.0–6.0 bpw:** For any consecutive pair of states
     `(s_{2g}, s_{2g+1})` (= 4 weights), `d1 = o_{2g+1} - o_{2g} <= 12`, so
     `d1 + 18 <= 30 <= 32`. Both states ALWAYS fit inside ONE 32-bit funnel shift
     `win = alignbit(W[(fw0 + 1) % wpb], W[fw0], o_{2g} & 31)` where `fw0 = o_{2g} >> 5`:
     `s_{2g} = win & 0x3FFFF`, `s_{2g+1} = (win >> d1) & 0x3FFFF`. There is NO 3-word
     (`needs_w2`) path anywhere in Trellis v4.
   - **4-state 1-window fast path (`<= 2.25 bpw`):** Whenever `24 · bytes <= 7 · T`
     (e.g., `64, 68, 72` bytes at `T = 256`), 4 consecutive states (= 8 weights) satisfy
     `d3 = o_{4t+3} - o_{4t} <= 14`, so `d3 + 18 <= 32` and all 4 states extract from
     ONE 32-bit window (`2` cross-lane shuffles instead of `4`).
3. **Chained 24-bit 1MAD hash.** Each 18-bit state `s_t` emits two signed numerators
   `(n_{2t}, n_{2t+1}) ∈ [-510, +510]^2`:
   ```text
   h0 = (0x009E3779 * s_t) & 0xFFFFFFFF
   h1 = (0x006B43A9 * (h0 & 0xFFFFFF)) & 0xFFFFFFFF
   n0 = byte_sum(h0) - 510
   n1 = byte_sum(h1) - 510
   ```
   On AMD RDNA4, `v_mul_u32_u24` masks its operand to 24 bits automatically (so `h1`
   needs no explicit `and 0xffffff`). On NVIDIA, PTX executes `and.b32 ..., 0xffffff`
   before `mul.lo.u32` and computes `byte_sum - 510` via `dp4a.s32.u32 ..., 0x01010101, ..., -510`.
4. **Canonical Fix8+Rnd INT8 weight.** With `m_b = block_scales[blk] & 63` (`0 <= m_b <= 63`,
   so all 256 `uint8` codes are valid without host scans):
   ```text
   q_i = (n_i * m_b + 128) >> 8    # exact arithmetic right shift (floor div by 256)
   ```
   Since `n_i ∈ [-510, +510]` and `m_b ∈ [0, 63]`, `n_i * m_b + 128 ∈ [-32002, +32258]`,
   so `q_i` is ALWAYS strictly inside `[-126, +126]` and equals **byte 1** of the 32-bit
   two's-complement integer `n_i * m_b + 128` — zero FP32, zero clamp, zero shift (just
   `v_mad_i32_i24` + `v_perm_b32` on RDNA4; `mad.lo.s32` + `prmt.b32` on NVIDIA).

**One canonical decoded weight everywhere:** `ConvRotTrellisTensor.dequantize()`,
`transcode_into(ConvRotInt8Tensor)`, `linear_a16`, `linear_w8a8`, MoE, CPU, AMD, and
NVIDIA all decode this exact same canonical `int8` value `q_i` (there is no separate
unrounded FP32 weight path).

## Backend status & implementations

- **Shared Triton (`_triton.py`, `ops/_linear/convrot/trellis/triton.py`, `ops/_moe/_trellis_triton.py`):**
  Single circular 2-word V=2 L=18 Fix8+Rnd kernel (`decode_int8_kernel`,
  `decode_slots_int8_kernel`, `trellis_gemv_splitk_kernel`, `trellis_moe_gemv_kernel`).
  Uses `packed32_u24_sad_2states_4_numerators_i32` + `pack_4_fixedpt_int8_u32` on AMD RDNA4,
  `packed32_dp4a_2states_4_numerators_i32` on NVIDIA CUDA, and portable 64-bit extraction
  elsewhere. Handles uniform, variable-row, 2-D `per_slot_2d`, and 1-D unaligned
  `slot_offsets` (assembling logical words before circular wrap so wrap-around never
  bleeds across blocks).
- **AMD RDNA4 (`gfx1200`/`gfx1201`) — Complete & verified on RX 9070 XT:**
  - *Zero-LDS Gluon wave32 `ds_bpermute_b32` + `v_dot4_i32_i8` W8A8 GEMV*
    ([`_amd/gemv_int8.py`](_amd/gemv_int8.py)): serves low-`M` linear (`M = 1..8`, or
    `M = 1..4` for `N >= K` variable-row projections) and MoE decode/batched
    (`avg_m <= 8`, uniform, 2-D, and 1-D `slot_offsets`). Uses 2-stage software-prefetched
    K-block pipelining (`unroll_k = 2`), fused 2-row `ds_bpermute_b32` + 8-weight
    `v_perm_b32` packing on `block_n = 2` `single_b32` / `one_win` tiers, the `one_win`
    4-state fast path at `<= 2.25 bpw`, 4-`bpermute` interleaved `gluon_decode_v2_8w_int8`
    (`V2-ch4s`) above `2.25 bpw`, and mirrors `W[0]` into unused `wo[wpb >> 1]` on odd-word
    `b64` rates (statically specialized via `odd_wpb_mode`) so circular wrap stays
    branchless inside the inner loop.
  - *Fused Gluon LDS W8A8 WMMA* ([`_amd/isa.py`](_amd/isa.py)): serves linear `M = 9..512`
    and MoE prefill `avg_m <= 512` (`block_size % 64 == 0`, uniform and variable-row
    including unaligned 1-D `slot_offsets`) with a single circular 2-word Fix8+Rnd decode
    tier (no `tier=0/1/2` or `needs_w2` branches).
- **NVIDIA SM80+ (`sm80`–`sm121`) — Verified live on RTX 5090 (`sm120`) and offline on `sm80`/`sm86`/`sm89`/`sm90`/`sm121`:**
  - *Persistent FP16×2 V=2 L=18 Viterbi encoder* ([`_nvidia/gluon_forward.py`](_nvidia/gluon_forward.py)):
    unified state-major `[2, CAP, PAIRS]` ping-pong kernel with `v4.u32` (128-bit) state
    loads/stores, `i`-outer / `p`-inner decode amortization (`4` or `12` pairs/CTA selected
    by batch size), 9-op `dp4a`/`prmt` Fix8+Rnd decode PTX, fused `fma` argmin and warm-up
    cost PTX, and tight `uint8`/`uint16`/`uint32` backpointers — running in SMEM
    (`L - min_k <= 10`: `L = 18, min_k >= 8` and coarse `L ∈ {12, 14}`) or zero-SMEM
    persistent L2 (`L - min_k >= 11`: `L = 18, min_k ∈ {4..7}`), bucket-packed directly by
    the 63 non-zero `m_b = code & 63` values.
  - *Zero-SMEM Gluon `shfl.sync` + `dp4a.s32.s32` W8A8 GEMV*
    ([`_nvidia/gemv_w8a8.py`](_nvidia/gemv_w8a8.py),
    [`ops/_linear/convrot/trellis/_nvidia/gemv_w8a8.py`](../../ops/_linear/convrot/trellis/_nvidia/gemv_w8a8.py),
    [`ops/_moe/_nvidia/gemv_w8a8.py`](../../ops/_moe/_nvidia/gemv_w8a8.py)): serves linear `M = 1..8`
    and MoE decode/batched (`m1` and `batched`, uniform, 2-D, and 1-D unaligned
    `slot_offsets`, `block_size ∈ {64, 128, 192, 256}`). Fuses Fix8+Rnd scaling and
    `-510` byte-sum offset into one `dp4a.s32.u32(mb_x4, h, 128 - 510 * m_b)` per weight
    (zero FP32, zero clamp), uses `shr.u32` + `and.b32` / `shf.r.wrap.b32` without
    `bfe.u32`, uses 2-stage whole-block prefetch for `one_win` (`<= 2.25 bpw`),
    `bs = 256 <= 4.0 bpw` (uniform and single-warp `variable_rows` via warp-local
    `max(wpb) <= 32`), `bs = 128`, and `bs = 64`, and mirrors `W[0]` into the free final
    lane of wrapping subtiles above `4.0 bpw`.
  - *Fused Gluon SMEM `async_copy` + `mma_v2` W8A8*
    ([`_nvidia/gluon_w8a8.py`](_nvidia/gluon_w8a8.py),
    [`ops/_linear/convrot/trellis/_nvidia/gluon.py`](../../ops/_linear/convrot/trellis/_nvidia/gluon.py),
    [`ops/_moe/_nvidia/gluon.py`](../../ops/_moe/_nvidia/gluon.py)): serves linear `M = 9..256`
    (`block_size = 256`; `M = 9..128` for `64/128/192`, with `group_m = 8` L2 tile
    swizzling) and MoE prefill (`avg_m <= 512`, uniform, 2-D, and 1-D unaligned
    `slot_offsets`) with a single circular 2-word Fix8+Rnd decode tier and Ampere
    `cp.async` activation pipelining feeding `mma.sync.aligned.m16n8k32` (no `needs_w2`
    tier).

## Layout limits

| Value | Supported | Why |
|---|---|---|
| Block size `T` | Even integer in `16..256` | `num_steps = T / 2` V=2 steps; one decode tile covers a block |
| Code bits per block `B` | Multiples of 32 bits from `⌈2·T/32⌉·32` to `⌊6·T/32⌋·32` (`bytes = B/8`) | `k_t ∈ [4, 12]` bits per V=2 step in guard-free 4-byte-aligned blocks |

Four-byte alignment costs at most `1/8` bit per weight of rate granularity at `T = 256`,
lets the rate come from the tensor shape instead of extra metadata, and keeps uniform
aligned `(w0, w1)` loads unmasked.

The block size must divide the weight's input width. `resolve_block_size` chooses the
largest multiple of 16 up to 256 that divides it: 256 for most widths, 224 for 2688.

## Encoding

`TrellisStorage.from_hp(weight, group_size=..., bits_per_weight=...)` (or a
4-byte-aligned `bytes_per_block=...` in place of `bits_per_weight`) rotates the
weight in FP32 and encodes each block. When using `bits_per_weight`, the rate
counts each block's 1-byte fixed-point scale (8 bits overhead, zero guard bytes):
a block of `T` weights allocates `⌊bits_per_weight · T⌋ - 8` bits, rounded down to
a multiple of 32 bits. On `T = 256`, valid `bits_per_weight` spans `2.03125` to
`6.03125`: at `4.53125` (`bytes_per_block = 144`) a block stores 144 code bytes; at
`4.03125` (`128` bytes) 128 code bytes (`k = 8` bits per V=2 step); at `2.03125`
(`64` bytes) 64 code bytes (`k = 4` bits per V=2 step).

The [encoder](_encoder.py) reverses V=2 step order into the persistent Viterbi solver,
packs guard-free circular little-endian 18-bit bitstreams, and minimizes squared error
against exact Fix8+Rnd INT8 weights in the rotated basis:
1. Stage 1 analytically estimates per-block scales from a Bennett 1MAD + tail-clipping
   proxy and selects each row's scale across 29 multipliers (snapping `m_b ∈ [1..63]`).
2. Stage 2 runs a cost-only coarse Viterbi check (`L = 14` for `k <= 10`, `L = 16` for
   `k ∈ {11, 12}`) over the 5 nearest `m_b` codes (`radius = 2`).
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
