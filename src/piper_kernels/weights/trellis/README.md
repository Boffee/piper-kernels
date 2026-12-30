# Trellis-coded weights (Trellis v4)

Trellis coding stores a ConvRot INT8 weight in 1 to 6 bits per weight (`2` to `6` for
`T = 16`). It can be
executed directly in memory via `ConvRotTrellisTensor` (`F.linear` / `F.embedding`) and
`piper_kernels.ops.moe_ffn` (`"convrot_trellis"` 3-D uniform or 1-D variable-row + `slot_offsets`
expert slabs) or transcoded into `ConvRotInt8Tensor`
via `ConvRotTrellisTensor.empty_active` / `transcode`. This README owns the frozen wire
format and encoder; see `piper_kernels.weights.ConvRotTrellisTensor` docstrings for the Python
API.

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
  buffer paired with `int32` `row_offsets` (and `int64` `slot_offsets` for 3-D, with
  `row_offsets[:, 0] == 0`). Row `r`'s `in / T`
  blocks of `width_r = row_offsets[r + 1] - row_offsets[r]` stored bytes (`B_r = 8 · width_r` code
  bits, `wpb_r = width_r / 4` little-endian `uint32` words) sit back-to-back starting at byte
  `(in / T) · (row_offsets[r] - row_offsets[0])` for 2-D or
  `slot_offsets[s] + (in / T) · row_offsets[s, r]` for 3-D. Per-row tensor
  `code_bits` in `from_hp` produces variable-row storage.

In both layouts, each block has 1 byte of `block_scales` (`BLOCK_OVERHEAD_BITS = 8`, `+0.03125 bpw`
at `T = 256`), and a checkpoint needs only the block size `T`, the ConvRot group size, and the
logical dtype alongside its stored tensors.

For variable-row weights, `row_offsets` must be non-negative and non-decreasing (`row_offsets[:, 0] == 0`
for 3-D), each row width
must be a multiple of `max(4, T / 16)` in `[max(4, T / 8), 3·T / 4]` (constant V=2 step width
`step_bits ∈ [2, 12]`, `0.5 bpw` granularity at `T ∈ {64, 128, 256}`; `step_bits ∈ [4, 12]` for
`T = 16`), and `(in / T) · (row_offsets[out] - row_offsets[0])` (or `(in / T) · row_offsets[s, out]`)
must fit within `bitstreams.numel()` (or `bitstreams.numel() - slot_offsets[s]` per slot); these are caller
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
`transcode(ConvRotInt8Tensor)` / `transcode(torch.Tensor)`, `linear_w8a8`, MoE, CPU, AMD, and
NVIDIA all decode this exact same canonical `int8` value `q_i` (there is no separate
unrounded FP32 weight path).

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
the weight in FP32 and encodes each block. `code_bits` specifies exact payload code bits per
weight (excluding the 1-byte block scale, `+8 / T` bpw) as a uniform scalar or per-row tensor
drawn from `supported_code_bits(T)` (`0.5` steps on `T >= 64`, `1.0` on `T = 32`, `2.0` on
`T = 16`).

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

When `hessian` is passed (raw unrotated `H [in, in]`, a per-slot 3-D stack
`[num_slots, in, in]` for 3-D weights, or a pre-factored `TrellisHessian`),
`TrellisHessian.from_hessian` scale-normalizes each matrix (in FP64 for FP64 inputs, FP32
otherwise), symmetrizes and rotates it in-place in FP32 into the ConvRot basis (`M^T H M`),
adds `damping * mean(diag_pos) * I`, diagonally equilibrates to unit diagonal for FP32
Cholesky factor `L`, and stores both the block feedback matrix `feedback` and diagonal
Cholesky blocks `block_factors` (`L = feedback @ block_diag(block_factors)`). Encoding sweeps right-to-left with
Block-LDLQ error feedback, refitting each block's `m_b` against the exact intra-block Schur
metric `||(w_col - q) L_bb||^2` and updating each row's float32 `scale` to its closed-form
H-optimal value `((w L) · (q L)) / ||q L||^2`.

### Real-weight SQNR validation

Measured across 8 real BF16 layers from MiniMax-H3 DiT (`to_q`, `down`, `gate`, `to_out`),
Qwen3-0.6B (`q_proj`, `down_proj`, `gate_proj` incl. kurtosis 6.30), and Gemma3-12B
(`v_proj`), with exact circular wrap (`T = 256`, `group_size = 256`, data-free MSE):

| Code bpw (v4 total bpw) | 2.00 (2.03) | 3.00 (3.03) | 4.00 (4.03) | 6.00 (6.03) |
|---|---|---|---|---|
| v3 V=1 L=16 UE4M4+4B guard (dB) | 11.54 | 17.46 | 23.40 | 35.20 |
| **v4 V=2 L=18 Fix8+Rnd guard-free (dB)** | **11.62** (+0.08) | **17.51** (+0.05) | **23.36** (-0.05) | **34.79** (-0.41) |

Dropping the 4-byte wrap guard saves `0.125 bpw` of VRAM on every block, so v4 matches
or beats v3 across the full 2–6 bpw range at equal VRAM while unifying all paths onto
one guard-free integer decoder.
