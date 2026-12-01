# Trellis-coded weights

Trellis coding stores a ConvRot INT8 weight in 2 to 6 bits per weight. It can be
executed directly in memory via `ConvRotTrellisTensor` (`F.linear`) and
`piper_kernels.moe` (`"convrot_trellis"` across uniform 4-D, 2-D variable-row, and
1-D variable-row + `slot_offsets` expert slabs) or transcoded into `ConvRotInt8Tensor`
via `ConvRotTrellisTensor.empty_active` / `transcode_into`. This README owns the format
and its encoder; the
[weights guide](../../../docs/weights.md#encode-execute-and-decode-trellis-coded-weights)
shows the API.

The code is a 24-bit zero-increment bitshift trellis (`0x009E3779`, derived from QTIP's
1MAD code, [Tseng et al., 2024, arXiv:2406.11235](https://arxiv.org/abs/2406.11235)). It
is tail-biting, stores one unsigned E4M4 pre-scaled multiplier (`UE4M4`) and four trailing
wrap guard bytes per 4-byte-aligned block, and supports variable rates.

## Stored tensors

A logical `[out, in]` weight, already rotated for its ConvRot group size, is cut
into blocks of `T = block_size` consecutive weights of a row. Each block is one
tail-biting trellis sequence (QTIP's `T`) with its own pre-scaled UE4M4 multiplier
and four trailing wrap guard bytes (copies of bytes `0..3`), the same block unit GGUF
and NVFP4 use. `TrellisStorage` holds the tensors and the block size:

| Tensor | Shape | Dtype | Meaning |
|---|---|---|---|
| `bitstreams` | `[out, in / T, bytes]` | uint8 | Little-endian block bitstream (`code_bytes + 4` guard bytes, 4B-aligned) |
| `block_scales` | `[out, in / T]` | uint8 | One pre-scaled UE4M4 multiplier (`block_scale * R`) per block |
| `scale` | `[out]` or `[out, 1]` | float32 | Row scale, the ConvRot INT8 `scale` unchanged |

The stored bytes per block set the rate: each block stores
`code_bytes = bytes - 4` payload code bytes (a multiple of 4, `B = 8 · (bytes - 4)`
code bits) plus 4 trailing guard bytes. Besides the tensors, a checkpoint needs only the
block size `T`, the ConvRot group size, and the logical dtype; the last two are
stored for ConvRot INT8 already. Because each tensor's rate comes from its own
shape, rates can differ between tensors.

`ConvRotTrellisTensor.from_quantized` and `from_storage` also accept a variable-row
layout via `row_offsets` (`int32 [out + 1]`): `bitstreams` becomes 1-D `uint8 [total_bytes]`,
storing each row `r`'s `in / T` blocks of `width_r = row_offsets[r + 1] - row_offsets[r]`
stored bytes back-to-back starting at byte `(in / T) · (row_offsets[r] - row_offsets[0])`.
`row_offsets` must be non-negative and non-decreasing, each row width must be a multiple of
4 in `[⌈2·T / 32⌉·4 + 4, ⌊6·T / 32⌋·4 + 4]`, and
`(in / T) · (row_offsets[out] - row_offsets[0])` must fit within `bitstreams.numel()`; these
are caller preconditions (no host readback or synchronization at decode time).
`"convrot_trellis"` MoE 2-D and 1-D variable-row slabs follow the same per-slot
`row_offsets` (`int32 [num_slots, out + 1]`) bounds and require non-negative `slot_offsets`
whose per-slot ranges fit within `bitstreams.numel()`.

`piper_kernels.trellis` exports `TrellisHessian`, `TrellisLayout`, `resolve_block_size`,
and `resolve_layout` alongside `TrellisStorage`.

## Decoding a block

A block's `B` code bits are stored little-endian (`bit 0` is the LSB of byte `0`),
and bytes `[code_bytes, code_bytes + 3]` duplicate bytes `[0, 3]` so every
16-bit window and aligned `uint32` pair reads linearly without modulo wrap-around logic.

1. **Step widths.** Weight `t` (from 0) shifts in `k_t` bits: `step_bits`, plus one
   at `w = B - step_bits·T` evenly spaced steps, where `step_bits = ⌊B/T⌋` and
   `k_t = step_bits + ⌊(t+1)·w/T⌋ - ⌊t·w/T⌋`. For example, 140-code-byte
   (144-stored-byte) blocks of 256 weights (`B = 1120`) have 96 5-bit steps among
   160 4-bit ones.
2. **States.** Weight `t`'s 16-bit state `s_t` is the linear little-endian window
   of bits `o_t, o_t + 1, …, o_t + 15` (with `bits 0..15` mapped from LSB to MSB)
   at `o_t = k_1 + … + k_t = step_bits·t + ⌊(t+1)·w/T⌋`. Consecutive states share
   `16 - k_t` bits, which is what makes this a trellis; trailing guard bytes
   handle tail-biting boundary windows seamlessly.
3. **Code.** `x = (0x009E3779 · s_t) mod 2^32`, and the numerator `n_t` is the
   sum of `x`'s four bytes minus 510, an integer in `[-510, 510]`. Because the multiplier
   has 24 bits and increment `0`, AMD RDNA4 computes `x` and `n_t` in two native ISA
   instructions (`v_mul_u32_u24` + `v_sad_u8`).
4. **Dequantization & INT8 decoding.** `block_scales` stores unsigned E4M4 codes
   (bias 15) representing the pre-scaled multiplier `M_b = block_scale · R` directly
   (`0 -> 0.0`, `c ∈ 1..255 -> 2^(e - 15) · (1 + m / 16)`, i.e.
   `bitcast_f32((c << 19) + ((127 - 15) << 23))`, all 256 byte values finite). Execution
   uses one of two exact paths:

   - **Continuous block-scaled accumulation** (`ConvRotTrellisTensor.dequantize()`,
     direct `linear_a16(...)`, small-batch linear A16 with `M <= 4` and MoE A16
     decode on targets other than NVIDIA SM12x and AMD RDNA4, and all batches on
     targets without an optimized ConvRot INT8 W8A8 backend such as CPU or SM70):
     skips per-weight INT8 rounding and accumulates `x_t · n_t` per block before
     multiplying once by `fp32(M_b)` and applying `scale`.
   - **Prescaled rounded INT8** (all batch sizes `M >= 1` for linear and MoE on
     NVIDIA SM12x and AMD RDNA4; large-batch W8A8 linear with `M >= 5` and MoE
     prefill on other INT8-capable GPUs; and
     `ConvRotTrellisTensor.transcode_into(ConvRotInt8Tensor)`):
     `q_t = clamp(round_half_even(fp32(n_t) · fp32(M_b)), -127, 127)` in the rotated
     basis, matching `ConvRotInt8` bit-for-bit across every batch size without an
     `M = 4 -> 5` numerical transition on SM12x or RDNA4.
     - **NVIDIA SM12x (`sm120`/`sm121`):**
       - *Zero-SMEM Gluon `dp4a` W8A8 GEMV* ([`_nvidia/gemv_w8a8.py`](_nvidia/gemv_w8a8.py)):
         serves dense linear `M = 1..8` and MoE `m1`/`batched` decode across
         `fp16`/`bf16`/`fp32`, `block_size` in `(64, 128, 192, 256)` up to 6 bpw,
         and uniform / 2-D variable-row / 1-D variable-row + arbitrary 1-byte
         `slot_offsets` (with warp-cooperative `shfl.sync.idx.b32`, 31-bit
         5-bit-aligned per-row metadata with `shf.r.wrap.b32` on variable-row
         streams consuming `row_offsets` directly, single-FMA `0x4b3ffe02`
         `dp4a.u32.u32` + `prmt.b32` INT8 packing, `dp4a.s32.s32` accumulation,
         compact `bucket_block_m` MoE bucketing, and `int32` Split-K reduction).
       - *Fused Gluon SMEM W8A8 `mma_v2`* ([`_nvidia/gluon_w8a8.py`](_nvidia/gluon_w8a8.py)):
         serves dense linear `M = 9..256` (`block_size == 256`; `M = 9..128` for
         `64, 128, 192`) and MoE prefill (`avg_m <= 512`, gather-free `up_gate`,
         all 4 `avg_m` tiers `16, 32, 64, 128`) across both uniform and
         variable-row weights (including 1-D `slot_offsets` with 1-byte alignment)
         using `cp.async`-pipelined SMEM, `shfl.sync.idx.b32` single-load decode,
         and `mma.sync.aligned.m16n8k32` without scratch INT8 materialization.
         Ineligible shapes (such as `block_size=224`, `M > 256`, or `avg_m > 512`)
         fall back seamlessly to bounded scratch-decoded `ConvRotInt8` GEMM.
     - **AMD RDNA4 (`gfx1200`/`gfx1201`):**
       - *Zero-LDS Gluon wave32 `ds_bpermute_b32` + `v_dot4_i32_i8` W8A8 GEMV*
         ([`_amd/gemv_int8.py`](_amd/gemv_int8.py)): serves low-`M` linear
         (`M = 1..8`, or `M = 1..4` for `N >= K` variable-row projections with
         `block_size % 64 == 0`) and MoE decode/batched (`avg_m <= 8`, uniform
         and variable-row 2-D/1-D `slot_offsets`, `fp16`/`bf16`/`fp32`,
         `block_size >= 16` and `% 4 == 0`) with coalesced block loads
         (`global_load_b32` for `<= 32` words/block, `global_load_b64` above),
         in-register `ds_bpermute_b32` cross-lane routing, `v_sad_u8` (`0x4b3ffe02`)
         + `fma` + `clamp` + `v_perm_b32` packing, zero spills, and scalar-tiered
         zero-divergence variable-row dispatch (`block_n = 1` for variable rows,
         `block_n = 2` for uniform); batched MoE buckets tightly to `block_m = 4`
         (`avg_m <= 3`) or `block_m = 8` (`4 <= avg_m <= 8`), and `prepare_moe_input`
         emits direct INT8 `(int8, float32)` snapshots for aligned RDNA4 Trellis
         MoE weights.
       - *Fused Gluon LDS W8A8 WMMA*: above that threshold up to `M = 512` (linear)
         and `avg_m = 512` (MoE prefill, `block_size % 64 == 0`, uniform and
         4-byte-aligned variable-row), 1-stage VGPR-prefetched Gluon LDS WMMA
         executes directly without scratch INT8 materialization.

Products are single IEEE FP32 multiplies of exactly representable values, so CUDA,
HIP, and the PyTorch reference match by construction (all `256` `UE4M4` byte codes are
finite non-negative multipliers with no NaN or Inf encodings). Tests verify
v3 encoding (Gluon Viterbi forward and Block-LDLQ), little-endian bitstreams,
decoding, `ConvRotTrellisTensor` linear execution (including non-current-device
multi-GPU on dual RX 9070 XT), and `piper_kernels.moe` `"convrot_trellis"`
execution live on NVIDIA RTX 5090 (`sm120`), AMD Radeon RX 9070 XT (`gfx1201`,
decode, linear, and MoE parity including non-current-device multi-GPU), and CPU,
plus offline zero-spill compile and PTX/AMDGCN inspection across NVIDIA `sm70`,
`sm75`, `sm80`, `sm86`, `sm89`, `sm120`, and `sm121` and AMD `gfx942`, `gfx1100`,
`gfx1151`, `gfx1200`, and `gfx1201`. Live `sm121`, live `gfx1200`, non-RDNA4 AMD
GPUs, multi-GPU NCCL, and Windows execution remain unexercised locally.

## Layout limits

| Value | Supported | Why |
|---|---|---|
| Block size `T` | 16 to 256 | A 16-bit window fits well within 4 guard bytes; one decode tile covers a block |
| Code bits per block `B` | Multiples of 32 bits from `⌈2·T/32⌉·32` to `⌊6·T/32⌋·32` (`bytes = B/8 + 4`) | 2- to 6-bit steps in 4-byte-aligned blocks plus 4 trailing wrap guard bytes |

Four-byte alignment costs at most `1/8` bit per weight of rate granularity at `T = 256`,
lets the rate come from the tensor shape instead of extra metadata, and eliminates dynamic
byte alignment and per-word bounds masks on uniform aligned `(w0, w1)` loads.

The block size must divide the weight's input width. The encoder chooses the
largest multiple of 16 up to 256 that divides it: 256 for most widths, 224 for 2688.

## Encoding

`TrellisStorage.from_hp(weight, group_size=..., bits_per_weight=...)` (or a
4-byte-aligned `bytes_per_block=...` in place of `bits_per_weight`) rotates the
weight in FP32 and encodes each block. When using `bits_per_weight`, the rate
counts each block's 4 trailing wrap guard bytes and 1 UE4M4 scale (40 bits overhead):
a block of `T` weights allocates `⌊bits_per_weight · T⌋ - 40` bits, rounded down to
a multiple of 32 bits, plus 4 guard bytes. On `T = 256`, valid `bits_per_weight` spans
`2.15625` to `6.15625`: at `4.53125` bits per weight (`bytes_per_block=144`) a block
stores 140 code bytes + 4 guard bytes (`4.5` allocates 136 code bytes + 4 guard bytes =
`140` stored bytes), 4- and 5-bit steps; at `3.53125` (`112` stored bytes) it stores 108
code bytes + 4 guard bytes, 3- and 4-bit steps; at `2.53125` (`80` stored bytes) it
stores 76 code bytes + 4 guard bytes, 2- and 3-bit steps.

The [encoder](_encoder.py) reverses step order into the Gluon Viterbi solver so
its native left-shift transitions produce exact little-endian walks, then packs
little-endian bitstreams with 4 trailing wrap guard bytes and minimizes squared error
in the rotated basis. Without calibration data, Stage 1 analytically estimates
per-block scales from a Bennett 1MAD + tail-clipping proxy and selects each
row's scale across 29 multipliers. Stage 2 runs a cost-only 12-bit Viterbi check over
the 5 nearest UE4M4 block multipliers (`radius=2`). Stage 3 then runs one tail-biting
16-bit Viterbi pass and refits each block's UE4M4 multiplier in FP32 across 33 nearby
candidates. The module docstring describes each stage.

When `hessian` is passed (raw unrotated `H [in, in]` or a pre-factored
`TrellisHessian`), `TrellisHessian.from_hessian` symmetrizes `H`, rotates it in FP64
into the ConvRot basis (`M^T H M`), adds `damping * mean(diag_pos) * I` (retried up to
`25x` if ill-conditioned) for Cholesky factor `L`, and forms the block unit-lower
triangular FP32 feedback matrix (`feedback[e:, s:e] = L[e:, s:e] @ L[s:e, s:e]^{-1}`).
The encoder fixes `scale` once across each rotated row and sweeps blocks from right
to left, propagating `(W_orig - W_hat_b) @ feedback[s:e, :s]` into earlier blocks
before selecting each block's UE4M4 multiplier and Viterbi walk.

On seeded BF16 Gaussian rows (`48 × 1024`, `group_size=256`) under the prior 1MAD/E4M3
layout (v3 adds 16 bits/block overhead, `+0.0625` bpw at `T = 256`, with 4-bit `UE4M4`
mantissas), reference weight SQNR is:

| Bits per weight (total) | 2.09 | 2.5 | 3.09 | 3.5 | 4.09 | 4.5 | 5.5 | 6.09 |
|---|---|---|---|---|---|---|---|---|
| Prescaled INT8 SQNR (dB) | 11.5 | 13.9 | 17.5 | 19.9 | 23.4 | 25.8 | 31.8 | 35.3 |
| Unrounded A16 SQNR (dB) | 11.5 | 13.9 | 17.5 | 19.9 | 23.4 | 25.7 | 31.4 | 34.4 |

Peak-aware scale selection prevents outlier blocks from clipping, though extreme
post-rotation outliers remain bounded by 1MAD's ~3.2σ tail range.

## Decode implementation

[`triton.py`](triton.py) decodes a tile of 4 blocks per program (2 warps, or 1 warp
on AMD RDNA4) via one unified little-endian kernel (`decode_int8_kernel` /
`decode_slots_int8_kernel`). Each 4-step group aligns to 32-bit little-endian words
(`w0`, `w1`, and `w2` only when `code_bytes > 5 · T / 8` or `variable_rows=True`, with
unmasked aligned `(w0, w1)` loads on uniform aligned streams), extracts 16-bit windows
and computes 1MAD byte sums (`packed32` `shf.r.clamp.b32 + 3× bfe.u32` + `dp4a.s32.u32` via
[`_nvidia/isa.py`](_nvidia/isa.py) on CUDA when `code_bytes <= 5 · T / 8`, `dp4a.s32.u32`
elsewhere on CUDA, 32-bit `v_alignbit_b32 + v_bfe_u32 + v_mul_u32_u24 + v_sad_u8` and
`v_perm_b32` INT8 packing via [`_amd/isa.py`](_amd/isa.py) across both 2-word and 3-word
rates on AMD RDNA4, and pure-Triton byte masking elsewhere), decodes pre-scaled UE4M4 multipliers via 2 portable integer
ops, and either rounds to packed 4x INT8 or writes unrounded block-scaled FP32. Power-of-2 block sizes specialize away
runtime integer division, and one compiled kernel serves uniform rates (and one serves
variable rows).

On an RTX 5090 (`sm120`, cold-L2), standalone decoding runs at **925–956 G weights/s**
on uniform `14336×4096` 256-weight blocks and **538–819 G weights/s** on variable-row
streams (`4096×2688` at 538 Gw/s eager/graph; `4096×4096` at 746 Gw/s eager / 819 Gw/s
CUDA Graph), consuming packed bytes well above pinned PCIe copy bandwidth. Under cold-L2
CUDA Graph replay on RTX 5090 (~4 bpw, `bf16`, `block_size=256`), unified SM12x W8A8
reaches **1,316 GB/s** (`98.3 µs` uniform / `102.4 µs` variable-row, `1.04×` V/U) on
`28672×8192` `M = 1` (`1.56×` faster than `ConvRotInt8` at `153.6 µs`), **114.7 / 125.0 µs**
at `M = 8`, and **221.2 / 206.8 µs** at `M = 128` (`0.94×` V/U, `1.00×` V/U on
`14336×4096` `block_size=128` at `M = 32..64`); on MoE (`E = 16, k = 2, H = 4096, I = 2048`),
unified SM12x W8A8 reaches **41.0 µs** uniform / **43.0 µs** var1d at `M = 1` (`1.90×` faster
than `ConvRotInt8` at `77.8 µs`) and **229–1,540 µs** uniform / **260–1,693 µs** var1d
across prefill `M = 32..4096` (`1.24×–1.82×` faster than scratch-decoded W8A8). Wave64
targets such as `gfx942` have compile coverage only. [`_reference.py`](_reference.py) is
the PyTorch oracle.

## Encode implementation

The [persistent Gluon forward](_nvidia/gluon_forward.py) runs all steps of a batch in one
launch, packing two rows per 32-bit word (`FP16x2`) in registers and shared memory
with normalized weights `(w / row_scale) · 0.03125`. Rows are sorted and bucket-padded
by bitwise UE4M4 block multiplier so every CTA decodes states once for all its rows and
writes coalesced `uint16` backpointer pairs; a Triton traceback kernel reconstructs
walks. It requires an NVIDIA SM80+ GPU with 99 KiB of opt-in shared memory per CTA and
Triton 3.9+, and its inline PTX is NVIDIA-only.

Encoding runs offline on NVIDIA SM80+ GPUs. On an RTX 5090 with PyTorch 2.15 and Triton
3.9, `TrellisStorage.from_hp` encoded a 4096×5120 Gaussian BF16 weight with group size 256
at 89.8 to 113.8 M weights/s across 3.09 to 6.09 bits per weight (108.6 M weights/s at
4.5 bits per weight; 113.8 M weights/s at 4.09 bits per weight) and 56.0 to 56.5 M
weights/s at 2.09 to 2.5 bits per weight (1 pair = 2 rows/CTA in shared memory). Search
batches target 4 GiB of backpointers; peak allocation delta on the Gaussian matrix was
4.4 GiB beyond the input weight. Batches and row chunks give identical results.
