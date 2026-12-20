# Quantized weights

Piper weight tensors hold packed values and quantization metadata while exposing
a logical floating-point shape and dtype. Construct them offline from unquantized
weights, or wrap checkpoint storage, then use them with `F.linear`, supported
`F.conv3d` calls, or an inference module. The application owns checkpoint loading,
calibration, and model quality.

| Format | Stored representation | Execution |
|---|---|---|
| `ConvRotInt8Tensor` | Grouped rotation, INT8 values, FP32 scale per output | Linear, FFN, MoE, Conv3D, and in-place weight updates on supported NVIDIA/AMD GPUs; row-only embedding lookups on CPU (`mmap`) and GPU. |
| `ConvRotTrellisTensor` | Packed 1–6 bpw V=2 L=18 trellis bitstreams, 6-bit fixed-point block scales, FP32 row scale, optional static FP32 activation scale | Linear (`F.linear`), FFN, and MoE via Triton/Gluon kernels on supported NVIDIA/AMD GPUs; row-only embedding lookups on CPU (`mmap`) and GPU; transcodes into `ConvRotInt8Tensor`. |

See [supported accelerators](../README.md#supported-accelerators) and
[installation](../README.md#installation) for hardware targets and platform setup.
Weight construction, CPU storage/offload, `dequantize`, and `F.embedding` are
separate from quantized compute execution: quantized `F.linear`, `ffn`, `moe_ffn`,
`F.conv3d`, and in-place weight updates require **NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`)** or **AMD RDNA4
(`gfx1200`/`gfx1201`)**, and raise `ValueError` on CPU or unsupported GPUs.

## Run a ConvRot INT8 linear

```python
import torch
import torch.nn.functional as F
from piper_kernels.weights import ConvRotInt8Tensor

device = "cuda"
weight = torch.randn(128, 256, device=device, dtype=torch.bfloat16)
x = torch.randn(2, 256, device=device, dtype=torch.bfloat16)
int8_weight = ConvRotInt8Tensor.from_hp(weight, group_size=64)

with torch.inference_mode():
    output = F.linear(x, int8_weight)
assert output.shape == (2, 128)

# Install the same storage in a module without initializing another unquantized weight.
linear_layer = torch.nn.Linear(256, 128, bias=False, device="meta")
linear_layer.weight = torch.nn.Parameter(int8_weight, requires_grad=False)
```

Weights have shape `[out_features, in_features]`; inputs are
`[..., in_features]`. FP16, BF16, and FP32 logical dtypes are supported. Input and
weight must share device and logical dtype, except for supported autocast at the
linear boundary. An optional bias has one floating-point value per output feature
on the same device. Execution is inference-only.

ConvRot group sizes are 16, 64, or 256, and must divide the input width. The exported
`piper_kernels.weights.SUPPORTED_GROUP_SIZES` contains these choices.
Quantization rotates and allocates new storage; `dequantize(output_dtype=...)`
returns the approximate logical weight in its original basis.

To wrap existing **rotated** INT8 storage, use `from_quantized`. Unlike `from_hp`,
it does not quantize the supplied values:

```python
checkpoint_weight = ConvRotInt8Tensor.from_quantized(
    int8_weight.qdata,
    int8_weight.scale,
    group_size=int8_weight.group_size,
    logical_dtype=int8_weight.dtype,
    act_per_tensor_scale=int8_weight.act_per_tensor_scale,
)
```

`qdata` is contiguous INT8 `[out, in]`; `scale` is FP32 `[out, 1]` or `[out]`.
Contiguous storage, including mmap storage, is reused. Noncontiguous inputs are
canonicalized, which can copy. Store the group size, logical dtype, and optional
activation scale with the packed tensors; they are part of the format.

Omitting `act_per_tensor_scale` uses dynamic per-row activation scaling. A static
scale must be a finite positive FP32 scalar tensor on the weight device, calibrated
**after** any activation and rotation for the chosen group size. It moves and
serializes with the weight. Conversion/dequantization alone do not need an
activation scale. Numerical values are caller preconditions, not runtime scans;
see the [validation contract](dev/writing-ops.md#validation-contract).

For explicit activated linears, call `linear_projections` (or `prepare_input` +
`linear`) from `piper_kernels.ops`, passing an `Activation` configuration:
`Activation.gelu_tanh(input_softcap=...)` applies tanh-approximate GELU,
`Activation.relu2(input_softcap=...)` applies Squared-ReLU (`relu(x)^2`), and
both unary activations accept optional pre-activation tanh softcapping
`c * tanh(x / c)` via `input_softcap` (for example,
`Activation.relu2(input_softcap=16.0)` evaluates `relu(16 * tanh(x / 16))^2`).
`Activation.swiglu(...)` consumes `[..., 2 * in_features]` ordered as
`[gate | up]` by default (`up_first=False`) or `[up | gate]` when
`up_first=True`, with optional FP32 hard clipping `gate_bound`
(`gate = min(gate, gate_bound)`), `up_bound`
(`up = clamp(up, -up_bound, up_bound)`), `gate_alpha` (sigmoid slope, default
`1.0`), and `up_bias` (additive up offset, default `0.0`), evaluating
`(up + up_bias) * (gate * sigmoid(gate_alpha * gate))` (for example,
`Activation.swiglu(gate_bound=7.0, up_bound=7.0, gate_alpha=1.702, up_bias=1.0)`
for GPT-OSS / MAGI-2 SwiGLU). Omitting `activation` (`activation=None`) is
ordinary linear. Fused preparation uses FP32 arithmetic and may choose
neighboring INT8 codes compared with separately materialized low-precision
activations.

## Look up embedding rows

A 2-D `ConvRotInt8Tensor` or `ConvRotTrellisTensor` also serves
as an `nn.Embedding` or `F.embedding` table of shape `[num_embeddings, embedding_dim]` on
CPU (including `mmap` or pinned host buffers) and GPU. A lookup gathers and decodes only
the requested rows, then dequantizes them into the logical dtype and original basis; the
table is never decoded whole. The rotation stays within each row, so rows decode
independently.

```python
import torch
from piper_kernels.weights import ConvRotInt8Tensor

table = ConvRotInt8Tensor.from_hp(torch.randn(1000, 256, dtype=torch.bfloat16), group_size=256)
embedding = torch.nn.Embedding(1000, 256, device="meta")
embedding.weight = torch.nn.Parameter(table, requires_grad=False)

with torch.inference_mode():
    vectors = embedding(torch.tensor([[3, 7, 3]]))
assert vectors.shape == (1, 3, 256)
```

`padding_idx` affects only gradients, so it does not change a lookup. `max_norm`
renormalization and transposed weights raise `NotImplementedError`.

## Run a feed-forward network (FFN)

`piper_kernels.ops.ffn` runs a unified feed-forward network across unquantized floating-point
weights, `ConvRotInt8Tensor`, and `ConvRotTrellisTensor`, including mixed `gate_up`/`down`
weight formats on plain local tensors (callers manage sharding and collectives outside
`ffn`).

`activation` takes an `Activation` configuration (default `Activation.swiglu()`).
For `Activation.swiglu(...)`, `gate_up_weight` is a single fused `[2 * I, H]`
matrix ordered as `[gate | up]` when `up_first=False` (default) or `[up | gate]`
when `up_first=True`, with optional FP32 hard clipping and affine parameters
(`gate_bound`, `up_bound`, `gate_alpha`, `up_bias`) evaluating
`(up + up_bias) * (gate * sigmoid(gate_alpha * gate))` (e.g.
`Activation.swiglu(gate_bound=7.0, up_bound=7.0, gate_alpha=1.702, up_bias=1.0)`
for GPT-OSS / MAGI-2). For non-gated activations
(`Activation.gelu_tanh(input_softcap=...)` and
`Activation.relu2(input_softcap=...)`), `gate_up_weight` has shape `[I, H]` and
optional `input_softcap` applies pre-activation `c * tanh(x / c)` in FP32
(e.g. `Activation.relu2(input_softcap=16.0)` for `relu(16 * tanh(x / 16))^2`).

```python
import torch
from piper_kernels.ops import ffn
from piper_kernels.weights import ConvRotInt8Tensor

gate_up = ConvRotInt8Tensor.from_hp(
    torch.randn(1024, 256, dtype=torch.bfloat16), group_size=64
).cuda()
down = ConvRotInt8Tensor.from_hp(torch.randn(256, 512, dtype=torch.bfloat16), group_size=64).cuda()
hidden = torch.randn(1, 128, 256, device="cuda", dtype=torch.bfloat16)
gate = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
indices = torch.randint(0, 4, (128,), device="cuda", dtype=torch.int32)

with torch.inference_mode():
    # Optional in-place gated residual update with bounded workspace chunking:
    ffn(
        hidden,
        gate_up,
        down,
        residual=hidden,
        residual_gate=gate,
        residual_gate_indices=indices,
        out=hidden,
    )
```

On supported GPUs, homogeneous `ConvRotInt8Tensor` pairs run bounded-workspace chunked
FFN kernels (both eagerly and under `torch.compile(fullgraph=True, dynamic=True)` and
CUDA Graphs) with fused residual epilogues; `ConvRotTrellisTensor` and mixed quantized
pairs run through the GPU prepared-linear path with optional `chunk_rows` chunking
(raising `ValueError` on CPU or unsupported GPUs before mutating `out` or `residual`).
Plain unquantized `torch.Tensor` weights run standard PyTorch `F.linear` on CPU, GPU, or `meta`
(with full autograd when `out=None`).

## Run an unquantized or quantized MoE FFN

`piper_kernels.ops.moe_ffn` provides offload-first
single-token (`M = 1`), small-batch, and prefill (`M > 1`) execution across 3-D stacked
`[num_slots, out, in]` weights passed directly as `gate_up_weight` and `down_weight`:
plain floating-point `torch.Tensor` (FP16/BF16/FP32), 3-D `ConvRotInt8Tensor`, or 3-D
`ConvRotTrellisTensor`. Both projections must use the same format, logical dtype, device, and
(when quantized) `group_size`. Each per-slot storage tensor (`qdata`, `scale`, `block_scales`,
`row_offsets`, or plain unquantized weights) may be either contiguous or an outer-strided slab view with
contiguous inner dimensions and `stride(0) >= inner_numel` (such as per-field slices over an
interleaved `[num_slots, record_stride]` 1-DMA offload pool), wrapped zero-copy with
`from_quantized` or `from_storage`.

Plain 3-D floating-point weights (`torch.Tensor` with FP16, BF16, or FP32 dtype and arbitrary
positive `hidden_size` / `intermediate_size`) execute on NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`) or AMD RDNA4
(`gfx1200`/`gfx1201`) via a gather-free grouped Triton GEMM kernel with
`torch.compile(fullgraph=True, dynamic=True)` and CUDA/HIP Graph support (raising `ValueError` on
CPU or unsupported GPUs before mutating `out`, while still supporting CPU staging/wrapping and
`meta` tracing).

3-D `ConvRotInt8Tensor` weights use `int8` `[num_slots, out, in]` `qdata`, `float32` per-row
`scale` (`[num_slots, out, 1]`, with `[num_slots, out]` also accepted by `from_quantized`),
`group_size` in `{16, 64, 256}`, and widths up to `131_071` so INT32 accumulators
never wrap; execution requires NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`) or AMD RDNA4 (`gfx1200`/`gfx1201`) (raising
`ValueError` on CPU or unsupported GPUs).

3-D `ConvRotTrellisTensor` weights store `uint8` fixed-point block scales (`m_b = code & 63`)
`[num_slots, out, in / block_size]`, `float32` per-row scales (`[num_slots, out, 1]`, with
`[num_slots, out]` also accepted by `from_quantized`), `group_size` in `{16, 64, 256}`, and widths
divisible by `block_size` (power of two in `{16, 32, 64, 128, 256}`) and at most `131_071`. Two
bitstream storage layouts are supported with no extra metadata keys:

- **Variable-row storage:** `int32` per-slot `row_offsets` `[num_slots, out + 1]`, `int64` per-slot
  byte offsets `slot_offsets` `[num_slots]`, and a single guard-free 4-byte-aligned 1-D bitstream
  buffer `uint8 [total_bytes]` (`total_bytes % 4 == 0`, with 4-byte-aligned `storage_offset` and
  `data_ptr`). Tightly packed resident mixed-rate pools (`slot_offsets = cumsum(expert_bytes)`),
  1-DMA fixed-stride swap slabs (`bitstreams = slab.reshape(-1)`), and paged size-class byte arenas
  with live mutable `slot_offsets` all wrap zero-copy through `from_storage(...)`.
- **Uniform storage (`row_offsets=None`, `slot_offsets=None`):** `bitstreams` is a 3-D `uint8`
  tensor `[num_slots, out, row_bytes]` (contiguous or slot-contiguous outer-strided 1-DMA slab view
  with 8-byte-aligned `stride(0)` for `block_size == 256` and 4-byte-aligned otherwise). The
  constant per-block byte width `row_bytes / (in / block_size)` is validated in O(1) via
  `TrellisLayout.from_storage`, and both `row_offsets` and `slot_offsets` stay `None` natively in
  storage and MoE kernels (zero synthesized offset allocations and no 2 GiB `int32` table cap).

Caller preconditions (not checked via host readbacks when wrapping or dispatching; validate
untrusted checkpoints once on CPU with `weight.validate_cpu_slots(...)`): all 256 `block_scales`
bytes are safe (`m_b = code & 63`), `row_offsets[:, 0] == 0`, each variable-row width
`row_offsets[s, r + 1] - row_offsets[s, r]` must be a multiple of `max(4, block_size // 16)` in
`[block_size // 4, 3 * block_size // 4]` (guard-free constant-stride circular bitstreams), each
slot's `(in / block_size) · row_offsets[s, out]` must fit within `bitstreams.numel() -
slot_offsets[s]`, and `slot_offsets` must be non-negative, 8-byte aligned for `block_size == 256`
(`slot_offsets[s] % 8 == 0`) or 4-byte aligned for smaller block sizes (`slot_offsets[s] % 4 == 0`),
and within `bitstreams.numel()`. At runtime on NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`) and AMD RDNA4
(`gfx1200`/`gfx1201`), all batch sizes match `ConvRotInt8` W8A8 semantics (decoding directly from
packed 1-D variable-row slabs or native 3-D uniform slabs via fused Gluon W8A8 GEMV for decode/batched and Gluon SMEM/LDS
MMA/WMMA for prefill, falling back to a bounded INT8 scratch workspace for ineligible shapes;
`prepare_input` always emits direct INT8 `(int8, float32)` snapshots matching dynamic
`ConvRotInt8`). Execution on CPU or unsupported GPUs raises `ValueError` (host slabs can still be
constructed, inspected, dequantized, and staged on CPU).

```python
import torch
from piper_kernels.ops import Activation, moe_ffn, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor

device = "cuda"
num_slots, hidden_size, intermediate_size = 4, 128, 128
gate_up_hp = torch.randn(
    num_slots, 2 * intermediate_size, hidden_size, device=device, dtype=torch.bfloat16
)
down_hp = torch.randn(
    num_slots, hidden_size, intermediate_size, device=device, dtype=torch.bfloat16
)
hidden_states = torch.randn(1, hidden_size, device=device, dtype=torch.bfloat16)
topk_ids = torch.tensor([[0, 2, 5]], device=device, dtype=torch.int64)
topk_weights = torch.tensor([[0.5, 0.3, 0.2]], device=device, dtype=torch.bfloat16)
expert_to_slot = torch.tensor([2, -1, 0, -1, 3, 1], device=device, dtype=torch.int64)
residual_out = torch.zeros_like(hidden_states)

# [num_slots, 2 * I, H] ordered [gate | up] by default (up_first=False), and [num_slots, H, I].
gate_up_weight = ConvRotInt8Tensor.from_hp(gate_up_hp, group_size=64)
down_weight = ConvRotInt8Tensor.from_hp(down_hp, group_size=64)
with torch.inference_mode():
    prepared = prepare_input(hidden_states, gate_up_weight)  # reuse across waves/FFN/linear
    output = moe_ffn(
        prepared,
        gate_up_weight,
        down_weight,
        topk_ids,
        topk_weights,
        activation=Activation.swiglu(),
        expert_to_slot=expert_to_slot,  # negative or out-of-range slots skip cleanly on-device
        out=residual_out,
        accumulate=True,  # add weighted slot hits into caller-owned out; all-miss leaves out intact
    )
assert output is residual_out and output.shape == (1, hidden_size)
assert torch.isfinite(output).all()
```

Pass `Activation.swiglu(up_first=True, ...)` when checkpoints pack `[up | gate]`
halves instead of the default `[gate | up]` layout or to configure optional hard
bounds (`gate_bound`, `up_bound`) and affine parameters (`gate_alpha`,
`up_bias`) across all MoE formats (for example,
`Activation.swiglu(gate_bound=7.0, up_bound=7.0, gate_alpha=1.702, up_bias=1.0)`
for GPT-OSS / MAGI-2). Pass `Activation.gelu_tanh(input_softcap=...)` or
`Activation.relu2(input_softcap=...)` for non-gated experts without a paired
gate projection (for example, `Activation.relu2(input_softcap=16.0)` for
softcapped Squared-ReLU). `prepare_input` with
a 3-D weight (`torch.Tensor`, `ConvRotInt8Tensor`, or `ConvRotTrellisTensor`) returns an independent
`PreparedActivation` snapshot safe to reuse across waves even when accumulating into `out=input`
(storing an independent contiguous floating-point snapshot with `format="unquantized"` for plain 3-D
floating-point weights and `(int8, float32)` rotated quantized activations with
`format="convrot_int8"` for both 3-D `ConvRotInt8Tensor` and 3-D `ConvRotTrellisTensor` across
FP16, BF16, and FP32 inputs). Calling `moe_ffn` without `out` returns a freshly allocated
contiguous tensor; multi-row (`M > 1`) calls compact and batch active expert slots on-device across
unquantized, ConvRot INT8, and ConvRot Trellis (chunked under a bounded workspace for large
prompts). Caller-supplied `out` must match input shape/dtype/device, have `stride(-1) == 1` with
disjoint rows (`out.view(rows, H).stride(0) >= H` when `rows > 1`), must not use
negated/conjugated views or alias weight storage, and must be writable in the active
inference/autograd mode (`out is input` is supported zero-copy at `M = 1`).

## Run a Conv3D

ConvRot INT8 represents logical `[out, in, 3, 3, 3]` weights usable with `F.conv3d`
and `nn.Conv3d` for inference. Execution requires a static activation scale, FP16
or FP32 NCTHW inputs with matching optional bias, power-of-two input channels in
`[64, 4096]` divisible by `group_size`, `groups=1`, and `dilation=1`; output is
always FP16. Noncontiguous inputs and bias are supported; channels-last weight
memory formats are not.

```python
import torch
from torch.nn import functional as F
from piper_kernels.weights import ConvRotInt8Tensor

device = "cuda"
kernel = torch.randn(16, 64, 3, 3, 3, device=device, dtype=torch.float16)
# Illustrative scale; use a calibrated value for a real checkpoint.
input_scale = torch.tensor(0.05, device=device, dtype=torch.float32)
conv_weight = ConvRotInt8Tensor.from_hp(kernel, group_size=64, act_per_tensor_scale=input_scale)
video = torch.randn(1, 64, 2, 4, 4, device=device, dtype=torch.float16)
with torch.inference_mode():
    output = F.conv3d(video, conv_weight, padding=1)
assert output.shape == (1, 16, 2, 4, 4)

conv_layer = torch.nn.Conv3d(64, 16, 3, padding=1, bias=False, device="meta")
conv_layer.weight = torch.nn.Parameter(conv_weight, requires_grad=False)
```

For checkpoint loading, `from_quantized` takes `[out, 3, 3, 3, in]` INT8 `qdata`
and `[out]`/`[out, 1]` FP32 `scale`; `act_per_tensor_scale` can be omitted for
conversion/dequantization only. Stride accepts one or three positive integers, and
padding accepts nonnegative symmetric counts, `"valid"`, or `"same"` (stride `1`)
matching PyTorch output shapes (`padding=0` adds no hidden temporal frames).
Unbatched inputs, transposed convolutions, other kernel sizes, and BF16 autocast
are unsupported (FP16 autocast casts eligible FP32 inputs/bias while keeping FP16
output). Results approximate floating-point convolution.

For asymmetric or causal padding, spatial reflection borders, optional fused
framewise GroupNorm + SiLU, or fused residual addition across unquantized floating-point
or static-scale `ConvRotInt8Tensor` weights, call `piper_kernels.ops.conv3d` directly:

```python
from piper_kernels.ops import conv3d

# Causal 3x3x3 convolution with 2 zero-padded past frames and symmetric spatial reflection
output = conv3d(
    activation,
    conv_weight,
    padding=(1, 1, 1, 1, 2, 0),  # F.pad order: (W_l, W_r, H_t, H_b, T_f, T_b)
    spatial_padding_mode="reflect",
    norm_weight=norm_weight,
    norm_bias=norm_bias,
    norm_groups=32,
    norm_eps=1e-6,
    activation="silu",
    residual=residual,
)
```

`padding` accepts an `int`, a symmetric 3-tuple `(T, H, W)`, or an explicit
`F.pad`-order 6-tuple `(W_left, W_right, H_top, H_bottom, T_front, T_back)`.
Temporal borders always zero-pad; spatial borders use `spatial_padding_mode`
(`"zeros"` or `"reflect"`, requiring spatial padding strictly smaller than
`height`/`width`). `ConvRotInt8Tensor` execution retains FP32 input precision
under autocast and returns FP16 on supported GPUs; unquantized `torch.Tensor` weights
run standard PyTorch ops with autograd. Both `F.conv3d` and
`piper_kernels.ops.conv3d` work under `torch.compile` directly. See the
[Conv3D implementation](../src/piper_kernels/ops/_conv3d/convrot/int8/kernels.py).
The sections below (updates, trellis, sharding) cover 2-D weights only.

## Compile a model

All operators work with `torch.compile` directly without custom Inductor
compiler options:

- **Shared linear preparation & fused activations**: call
  `piper_kernels.ops.{prepare_input, linear, linear_projections}`.
- **Fused FFN & residual updates**: call `piper_kernels.ops.ffn(..., residual=h, out=h)`.
- **Fused attention & residual updates**: call
  `piper_kernels.attention.projected_attention(...)` (see
  [projected attention](attention.md#projected-attention)).
- **Fused Conv3D**: call `piper_kernels.ops.conv3d(...)`.

Static INT8 weights bypass AOTAutograd's persistent disk cache (Inductor caching
and graph reuse remain enabled). There is no hidden prepared-weight cache.

## Merge an adapter

2-D `ConvRotInt8Tensor` supports untransposed inference-only in-place updates
(`addmm_` for `beta * weight + alpha * (mat1 @ mat2)`; `add_` for
`beta * weight + alpha * update` where Piper adds optional `beta`). Updates
preserve the wrapper and activation calibration while overwriting existing
`qdata` and `scale` storage in place, so clone a weight first if other
wrappers share those checkpoint tensors and must stay unchanged. Finite real
`alpha` and `beta` default to `1.0` (supporting integers and zero coefficients,
with `alpha=0, beta=1` a no-op); inputs must share the weight's logical dtype and
device, and INT8 `addmm_` factors (`mat1`/`mat2`) aliasing `qdata` or `scale`
storage are preserved across the in-place write (copied before merging on
Triton):

```python
lora_a = torch.randn(4, int8_weight.shape[1], device=int8_weight.device, dtype=int8_weight.dtype)
lora_b = torch.randn(int8_weight.shape[0], 4, device=int8_weight.device, dtype=int8_weight.dtype)
with torch.no_grad():
    int8_weight.addmm_(lora_b, lora_a, alpha=0.1, rounding_seed=42)
```

In-place updates (`add_`, `addmm_`) require a supported CUDA or ROCm GPU and run
via Triton (`addmm_` avoids a full dense update allocation; CPU calls raise
`ValueError` before mutating `qdata` or `scale`).

Pass an unsigned 64-bit `rounding_seed` for stochastic code rounding without
touching global RNG (reproducible per backend/device only; Dynamo compiles
standard signatures without `beta`/`rounding_seed`). Repeated updates are lossy, so
restore pristine weights before unmerging and respect read-only checkpoint
buffers.

## Encode, execute, and decode trellis-coded weights

Trellis coding packs a rotated ConvRot INT8 weight to 1–6 payload code bits per weight
(`2–6` for `block_size = 16`) for offline export (`block_size <= 256`, independent of ConvRot
`group_size`):

```python
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

# Encode directly from high-precision weights (uniform scalar or per-row tensor `code_bits`):
trellis_weight = ConvRotTrellisTensor.from_hp(weight, group_size=256, code_bits=4.5)
output = torch.nn.functional.linear(input, trellis_weight)

# Or transcode into ordinary ConvRot INT8 storage (e.g. for in-place adapter merges):
int8_weight = trellis_weight.empty_active(ConvRotInt8Tensor, device=trellis_weight.device)
trellis_weight.transcode_into(int8_weight)
```

`ConvRotTrellisTensor` wraps checkpoint storage zero-copy via
`ConvRotTrellisTensor.from_quantized(...)`, encodes 2-D `[out, in]` and 3-D
`[num_slots, out, in]` weights directly via `ConvRotTrellisTensor.from_hp(...)`, preserves
an optional FP32 scalar `act_per_tensor_scale` on 2-D weights across storage transport,
transpose, sharding, and `ConvRotInt8Tensor` transcoding (direct `F.linear` continues to
run dynamic W8A8), and supports `dequantize()` (decoding the exact canonical Fix8+Rnd INT8
weights bit-exact with `ConvRotInt8Tensor`) and transposed `mm`/`addmm`/`matmul` on GPU;
all batch sizes on NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`) and AMD RDNA4 (`gfx1200`/`gfx1201`) run dynamic W8A8
matching `ConvRotInt8` (directly from packed bitstreams via fused Gluon W8A8 kernels, with
bounded scratch-decoded INT8 fallback for remaining shapes; CPU and unsupported GPU
execution raises `ValueError`, while CPU storage, sharding, `dequantize()`, and row-only
`F.embedding` remain supported; in-place weight updates are unsupported on
`ConvRotTrellisTensor`).

A `ConvRotTrellisTensor` stores `(bitstreams, block_scales, scale, block_size, group_size)` in
either self-describing layout:

- **Uniform storage (`row_offsets=None`, 3-D `slot_offsets=None`):** `bitstreams` is 2-D
  `uint8 [out, row_bytes]` or 3-D `uint8 [num_slots, out, row_bytes]` (contiguous or outer-strided
  1-DMA slab view) with constant per-block byte width `row_bytes / (in / block_size)` validated in
  O(1) via `TrellisLayout.from_storage`. `row_offsets` and 3-D `slot_offsets` stay `None` natively
  across storage, CPU/GPU `F.embedding`, `dequantize`, `transcode_into`, 2-D linear/multi-projection,
  and 3-D MoE kernels, with 64-bit addressing unblocking >2 GiB and >8.58 GiB uniform tables and
  zero CPU offset reads required for `validate_cpu_slots({})`, `row_slice_plan`, or
  `col_slice_plan`. Scalar `code_bits` in `ConvRotTrellisTensor.from_hp` produces uniform storage
  natively.
- **Variable-row storage (`row_offsets` present):** `bitstreams` is 1-D row-concatenated
  `uint8 [total_bytes]` with 4-byte-aligned length, `storage_offset`, and `data_ptr`, paired
  with `row_offsets` (`int32 [out + 1]` or `[num_slots, out + 1]`) and 3-D `slot_offsets`. Per-row
  tensor `code_bits` in `from_hp` produces variable-row storage.
`ConvRotTrellisTensor.from_hp` separates its three format axes orthogonally:

- `group_size`: ConvRot block-Hadamard rotation width (`16`, `64`, or `256`).
- `block_size`: optional Trellis block width in `{16, 32, 64, 128, 256}` dividing `in`,
  defaulting to `resolve_block_size(in)`.
- `code_bits`: exact payload code bits per weight (excluding the 8-bit block scale), as
  either a uniform scalar or a per-row tensor (`[out]` for 2-D or `[num_slots, out]` for
  3-D) whose entries are exact rungs from `supported_code_bits(block_size)` (no silent
  rounding).

Pass optional `hessian` (`[in, in]` unrotated second-moment matrix or a reusable
`TrellisHessian.from_hessian(hessian, group_size=..., block_size=...)`) and
`hessian_damping` (default `0.1` for raw tensors) for Hessian-aware Block-LDLQ encoding on
both 2-D and 3-D weights. `piper_kernels.weights.trellis` exports `TrellisHessian`,
`TrellisLayout` (with `from_code_bits`, `from_storage`, and `code_bits`),
`resolve_block_size`, and `supported_code_bits`.
For `ConvRotTrellisTensor.from_quantized` and `from_storage`, non-negative cumulative offsets
(`row_offsets[r] - row_offsets[0]`), valid row widths (`row_offsets[r + 1] - row_offsets[r]`,
`1–6` code bits per weight for `block_size >= 32` and `2–6` for `block_size = 16`, guard-free
constant-stride multiples of `max(4, block_size // 16)` in
`[max(4, block_size // 8), 3 * block_size // 4]`), and bitstream capacity are caller
preconditions (validatable offline on CPU via `validate_cpu_slots`).
Non-empty `ConvRotTrellisTensor.from_hp` encoding requires an NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`) GPU (`>= 64 KiB`
opt-in shared memory) and validates finite input weights and raw Hessians. GPU decoding and
execution require a supported Triton GPU and support prescaled INT8 in-place
`ConvRotInt8Tensor` refills via `empty_active` / `transcode_into`;
see [trellis format details](../src/piper_kernels/weights/trellis/README.md).

## Shared input preparation and sibling projections

When multiple sibling projections, dense FFNs, or routed MoE waves read the same activation
(such as Q/K/V, gate/up, or router + shared expert + routed experts in an MoE block), use
`prepare_input` (exported from `piper_kernels.ops`)
to rotate and quantize the activation once and reuse the resulting `PreparedActivation` across
compatible weights:

```python
from piper_kernels.ops import (
    PreparedActivation,
    linear,
    linear_projections,
    prepare_input,
)

# Explicit snapshot reuse across compatible siblings (and ffn / moe_ffn / projected_attention):
prepared: PreparedActivation = prepare_input(x, w_q)
q = linear(prepared, w_q, b_q)
k = linear(prepared, w_k, b_k)
v = linear(prepared, w_v, b_v)

# Or run arbitrary homogeneous or mixed sibling weights in one call:
q, k, v = linear_projections(x, [(w_q, b_q), (w_k, b_k), (w_v, b_v)])
```

- Supported targets for `prepare_input` are unquantized floating-point 2-D or 3-D `torch.Tensor`,
  2-D or 3-D `ConvRotInt8Tensor`, and 2-D or 3-D `ConvRotTrellisTensor`.
- `prepare_input` (for 2-D linear weights) and `linear_projections` also accept
  `activation: Activation | None = None` (`Activation.swiglu(...)`,
  `Activation.gelu_tanh(input_softcap=...)`, or `Activation.relu2(input_softcap=...)`), fusing
  activation, rotation, and quantization into a single preparation pass where supported.
- `prepare_input` (for both 2-D linear and 3-D stacked MoE weights) and `linear_projections` also
  accept optional fused pre-norm (`norm=Norm.rms(...)`, supporting optional `weight`, `eps`,
  `weight_offset`, `gate`, `gate_type`, and `norm_before_gate`), in-place residual-add
  (`residual`), and optional pre-residual sandwich norm (`input_norm=Norm.rms(...)`, ungated 1-D
  weight or weightless, requiring `residual` and mutually exclusive with 2-D grouped `norm`)
  parameters, mutually exclusive with `activation` and `input_gate` (`residual` + `input_norm`
  still composes with `input_gate` when `norm=None`), or optional
  ungated input gating (`input_gate`, `input_gate_type` in `{"sigmoid", "silu"}`, defaulting to
  `"sigmoid"`, mutually exclusive with `norm` and `activation`) as well as optional GPU collective
  parameters (`mailbox`, `collective_timeout_ns`) for single-node tensor parallelism
  (`prepare_input` also accepts `norm_out` to materialize the pre-rotation normalized hidden state
  for MoE routers or Hyper-Connections stream mixing while emitting the rotated INT8 snapshot for
  projections).
  `input_gate` accepts strided `float16`/`bfloat16`/`float32` (plus `float64` for FP64 unquantized
  inputs) tensors matching `input`'s leading shape with last dimension `G` dividing `in_features`
  (`K`)—covering elementwise `[..., K]` (e.g., Qwen3.5 / QSA `o_proj` gating) and per-head/group
  scalar broadcast `[..., G]`—applying `x * sigmoid/silu(input_gate)` in FP32 (or FP64 for FP64
  unquantized inputs, differentiable on unquantized 2-D weights) right before encoding, fused into the single
  `ConvRot + INT8` preparation pass on GPU for both `ConvRotInt8Tensor` and `ConvRotTrellisTensor`.
  The `weight` passed to `Norm.rms` may be 1-D `[H]` or grouped 2-D `[G, H]`; grouped `[G, H]` weights normalize each
  group independently over `H` and compose with both per-group weights `[out, H]` and flattened
  weights `[out, G * H]` (accepting either `[..., G, H]` or flattened `[..., G * H]` inputs). When
  `residual` is provided (inference-only), `residual` is updated in place to
  `(residual.float() + x.float()).to(residual.dtype)`—or
  `(residual.float() + input_norm(x)).to(residual.dtype)` when `input_norm` is supplied (where `x`
  is the all-reduced tensor when `mailbox` is provided)—before normalization and encoding, matching
  `piper_kernels.ops.rms_norm(..., residual=residual, input_norm=input_norm)` (`residual` and
  `norm_out` must have no internal element aliasing and must not overlap weights, biases,
  `input_norm` or `norm` weights/gates, each other, or partially-overlapping views of `input`; an
  identical full alias with `input` is allowed). On supported GPUs, 2-D and 3-D
  `ConvRotInt8Tensor` and `ConvRotTrellisTensor` weights fuse
  `(input_norm + residual_add +) rms_norm (+ gate + norm_out) + ConvRot + INT8 quantize` into a
  single Triton kernel (including grouped `[G, H]` per-group rows and single-pass flattened rows
  where `H % group_size == 0` and `next_pow2(G) * max(group_size, next_pow2(H)) <= 8192`, composing
  grouped `rms_norm` + `prepare_input` for wider or non-divisible grouped rows), and when `mailbox`
  is supplied for decode shapes fitting one mailbox slot (`rows <= mailbox.specs.max_blocks`,
  `K <= 8192`), fuse all stages (`all_reduce` through INT8 quantization) into one 1-CTA-per-row
  kernel with transparent two-kernel fallback for wider/prefill shapes. Heterogeneous
  `linear_projections` apply the collective, input norm, residual update, and RMSNorm once up front
  so `residual` is never double-added. Precompile mailbox-backed decode calls before the startup
  host barrier with `with mailbox.warmup_only():`.
- For multi-stream residuals and Hyper-Connections, `piper_kernels.ops.rms_norm` stays strictly
  single-stream (supporting 1-D `weight: [H]` or grouped 2-D `weight: [G, H]`, `weight_offset`,
  gating, single-stream in-place `residual`, and optional sandwich `input_norm=Norm.rms(...)`), while multi-stream execution lives in:
  - `piper_kernels.ops.stream_combine(streams, h_pre, *, norm=None)`: FP32-accumulated linear
    stream read `sum_g(h_pre[..., g] * streams[..., g, :])` over `[..., G, H]` supporting both
    static `[G]` and per-token `[..., G]` weights with optional fused ungated `Norm.rms(...)`.
  - `piper_kernels.ops.stream_step(streams, branch_out, h_res, h_post, h_pre=None, *, norm=None, h_pre_aux=None, norm_aux=None, out=None)`:
    fused FP32-accumulated stream update `res_term + h_post * branch_out` supporting identity
    (`h_res=None`), static or per-token diagonal retention (`[G]` / `[..., G, 1]`), and static or
    per-token full mixing matrices (`[G, G]` / `[..., G, G]`), with optional zero-extra-VRAM
    in-place `out=streams` updates (eager validates aliasing/overlap while `torch.compile` treats
    non-aliasing as a caller precondition matching `rms_norm`), plus optional 1-or-2 fused post-update
    reads (`h_pre`, `h_pre_aux`) with independent `Norm.rms(...)` (`norm`, `norm_aux`, e.g.
    Mistral 5 Nano Wide Residual and Shortcut MoE).
  - `piper_kernels.ops.hc_gate_mix(gate, input)`: FP32-accumulated
    `(sigmoid(gate) * input).mean(dim=-2)` over `[..., G, H]` streams (accepting `[..., G, H]` or
    flattened `[..., G * H]` gates).
  - `piper_kernels.ops.hc_prepare(input, down_weight, up_weight, *, down_bias=None, up_bias=None, inject_weight=None, inject_bias=None, activation="silu", down_scale=None, residual=None, residual_scale=None, residual_scale_mode="identity", norm=None)`:
    optionally fuses an in-place stream `residual` combine (`residual_scale`,
    `residual_scale_mode` in `{"identity", "hc_sigmoid"}`)
    and per-stream `Norm.rms` (`weight` 1-D `[H]` or grouped 2-D `[G, H]`, `eps`,
    `weight_offset`) prologue into the low-rank bottleneck projection
    (`[R, G * H]` multiplied in FP32 by finite `down_scale` before `down_bias` and optional
    SiLU -> `[G * H, R]`), `sigmoid` gating, stream mean reduction,
    and optional residual write-gate projection (`inject_weight: [G, G * H]`, unscaled by
    `down_scale`) without
    materializing the `[..., G * H]` gate buffer on decode and small-batch paths (returning
    `branch_in` or `(branch_in, inject_logits)` when `inject_weight` is provided). Both
    `down_weight` and `up_weight` may be unquantized floating-point tensors (matching `input.dtype` or `float32`) or both
    standard 2-D untransposed `ConvRotInt8Tensor` weights with logical dtype matching `input.dtype`
    (in quantized mode, `inject_weight` may be `None`, unquantized, or `ConvRotInt8Tensor`; autograd
    is rejected, and `residual` is inference-only across all modes and never mutated if validation
    or device checks fail).
  - `piper_kernels.ops.mhc_prepare(input, weight, bias=None, ...)`: fuses flat `RMSNorm(G * H)`,
    routing projection `[G * (G + 2), G * H]` (with any static `norm_weight` and `alpha_*`
    folded into `weight` once at load time), Sinkhorn-Knopp doubly-stochastic normalization on
    `[..., G, G]`, and stream collapse into `(branch_in, h_res, h_post)` matching `stream_step`
    argument order.
- On NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`) and AMD RDNA4 (`gfx1200`/`gfx1201`), 2-D and 3-D `ConvRotTrellisTensor`
  weights prepare the exact same dynamic rotated INT8 `(int8, float32)` snapshot
  (`format="convrot_int8"`) as dynamic 2-D and 3-D `ConvRotInt8Tensor` weights with matching
  `group_size`. A single `prepare_input` call can be passed directly as `input` to `linear`,
  `linear_projections`, `piper_kernels.ops.ffn`, `piper_kernels.ops.moe_ffn`, and
  `piper_kernels.attention.projected_attention` with bit-exact parity. Quantized
  input preparation and fused `norm` / `input_norm` options raise `ValueError` on CPU without
  mutating `residual`.
- `linear_projections` validates all sibling operands up front, deduplicates preparation
  by `(format, logical_dtype, group_size, input_scale_source)`,
  and supports `meta`, `FakeTensorMode`, `torch.compile(fullgraph=True, dynamic=True)`,
  `torch.autocast`, and CUDA Graph capture/replay.

## Shard a quantized weight

`shard_quantized_weight` copies a contiguous untransposed 2-D shard with its own
packed storage across `ConvRotInt8Tensor` and `ConvRotTrellisTensor` (repacking
`dim=1` bitstreams without dequantizing):

```python
from piper_kernels.weights import shard_quantized_weight

row_shard = shard_quantized_weight(int8_weight, dim=0, start=0, length=64)
```

`dim=0` splits output rows at any nonempty interval (for zero-materialization Direct I/O row or
column reads from disk, use `weight.row_slice_plan(...)` / `weight.col_slice_plan(...)` below).
`dim=1` aligns both `start` and `length` to ConvRot groups and Trellis `block_size`.
Variable-row `ConvRotTrellisTensor` sharding requires materialized `row_offsets` (not
`device="meta"`); uniform `ConvRotTrellisTensor` weights shard on `device="meta"` as well.
Direct narrow/slice views are unsupported. Distributed sharding,
collectives, and multi-device orchestration live outside `piper_kernels`.

## Concatenate and stack quantized weights

Compatible untransposed 2-D weights (`[out, in]`) or 3-D stacked weights (`[num_slots, out, in]`)
of the same concrete subclass can be merged along `dim=0` (`dim=-2` for 2-D, `dim=-3` for 3-D)
using standard `torch.cat`, promoted from 2-D to 1-slot 3-D via `weight.unsqueeze(0)` (`dim=0` or
`dim=-3`), or stacked from 2-D into 3-D via `torch.stack(..., dim=0)` (`dim=0` or `dim=-3`),
without dequantizing or requantizing:

```python
qkv_weight = torch.cat([w_q, w_k, w_v], dim=0)
stacked_experts = torch.stack(expert_weights, dim=0)
experts_with_shared = torch.cat([routed_3d, shared_2d.unsqueeze(0)], dim=0)
```

- `torch.cat` and `torch.stack` return an owning contiguous copy (including for single-element
  lists) with exact quantized parity. On `ConvRotTrellisTensor`, homogeneous uniform inputs sharing
  the same `bytes_per_block` preserve native 2-D/3-D uniform storage (`row_offsets=None`,
  `slot_offsets=None`) with no 2 GiB `int32` cap; variable-row inputs and mixed uniform +
  variable-row (or mixed-bpw uniform) inputs trim trailing slack bytes and outer-stride slab
  padding, rebase `row_offsets` from `0`, and coalesce contiguous per-slot spans while enforcing
  8-byte `slot_offsets` alignment for `block_size == 256`.
- `weight.unsqueeze(0)` shares payload storage zero-copy: uniform 2-D `ConvRotTrellisTensor`
  unsqueezes to native 3-D uniform storage (`row_offsets=None`, `slot_offsets=None`), while
  variable-row 2-D rebases `row_offsets` to start at `0` on-device with zero host sync and
  synthesizes `slot_offsets = [0]`. 2-D → 3-D promotion (`unsqueeze(0)`, `torch.stack`,
  `stack_plan`) rejects `act_per_tensor_scale` since 3-D weights use dynamic per-row activation
  scaling only.
- All `cat` / `stack` inputs must share concrete subclass, `ndim`, `device`, logical `dtype`,
  non-`dim=0` shape, quantization metadata (`group_size`, and Trellis `block_size`), and (for 2-D
  `cat`) optional `act_per_tensor_scale` presence and storage (matching `linear_projections`).
- Non-`dim=0` axes, `out=`, transposed or 5-D weights, and cross-format or mixed unquantized/quantized
  lists raise `NotImplementedError`; mixed `ndim` lists raise `ValueError`.
- Both formats support `device="meta"`, standalone `FakeTensorMode`, and `unsqueeze(0)` inside
  `torch.compile`; `ConvRotInt8Tensor` also supports `torch.cat` and `torch.stack` inside
  `torch.compile`, while `ConvRotTrellisTensor` rejects `torch.cat` and `torch.stack` inside
  `torch.compile` (concatenate/stack weights before compiling).

## Storage and checkpoint compatibility

Both quantized weight formats subclass `piper_kernels.weights.QuantizedWeight`,
which exposes a format-independent zero-copy transport, metadata leaf codec, capability,
row/column/slot-slicing, concatenation, layout-alignment, and transcoding boundary (exporting
`QuantizedWeight`, `WeightCapabilities`, `WeightFormatId`, `WeightMetadataSpec`,
`SUPPORTED_WEIGHT_FORMATS`, `resolve_weight_format`, `encode_weight_metadata`,
`decode_weight_metadata`, `SlotSpan`, `StridedSlotSpan`, `GatherSlotSpan`, `SliceSpan`,
`ConcatSlotSpan`, `StorageSlotSpec`, and `StoragePlan` from `piper_kernels.weights`):

- `tensors, metadata = weight.as_storage()` validates untransposed contiguous
  (or, for 3-D stacked weights, slot-contiguous) storage and returns a dictionary of raw storage
  `torch.Tensor` buffers alongside a dictionary of plain non-tensor metadata (no tensor references
  or transpose state).
- `type(weight).from_storage(gpu_tensors, metadata)` reconstructs the concrete
  quantized weight zero-copy around caller-owned buffers (including outer-strided 3-D byte-slab
  views and shared 1-D variable-byte arenas with live mutable `slot_offsets`) while enforcing
  boundary metadata, alignment, and layout preconditions. Formats with variable-byte 3-D payloads
  declare `cls.variable_storage_slots` as `(payload_slot, offset_slot)` pairs (e.g.
  `ConvRotTrellisTensor`: `(("bitstreams", "slot_offsets"),)`; `ConvRotInt8Tensor`: `()`), so
  offload pools can pack variable payloads into a byte arena and mutate offsets in place without
  re-wrapping or CUDA/HIP Graph recapture.
- `encode_weight_metadata(weight)` and `decode_weight_metadata(leaf)` round-trip a single weight's
  format (`cls.format_id` in `SUPPORTED_WEIGHT_FORMATS`, resolved via `resolve_weight_format`) and
  attributes between plain JSON-serializable dicts (e.g.
  `{"format": "convrot_int8", "group_size": 64, "dtype": "bfloat16"}`) and hashable
  `WeightMetadataSpec` objects whose `.weight_type`, `.metadata`, `.required_slots`,
  `.optional_slots`, `.cpu_validated_slots`, and `.variable_storage_slots` plug directly into
  `from_storage` and `validate_cpu_slots` (checkpoint envelope layout and key naming stay in the
  caller/loader).
- `weight.capabilities` returns a meta-safe `WeightCapabilities` reporting layout-exact
  `direct_execution`, `addmm_update`, `add_update`, and `column_sharding`.
- `weight.cpu_validated_slots` and `weight.validate_cpu_slots(cpu_slots)` validate
  host-resident metadata slots (such as `ConvRotTrellisTensor` `row_offsets` and 3-D
  `slot_offsets`),
  `weight.row_slice_plan(start, end, cpu_slots=...)` computes a contiguous per-slot
  `StoragePlan` (`SlotSpan` / `None`) and `from_storage`-compatible metadata for 2-D untransposed
  row slices (including empty intervals; layouts requiring repacking raise `NotImplementedError`),
  `weight.col_slice_plan(start, end, cpu_slots=...)` computes a per-slot `StoragePlan`
  (`SlotSpan` / `StridedSlotSpan` / `GatherSlotSpan` / `None` shared unmodified)
  for aligned 2-D untransposed input-channel column slices across `ConvRotInt8Tensor`
  and `ConvRotTrellisTensor`, and `weight.slot_slice_plans(indices=None, cpu_slots=...)`
  computes contiguous 3-D→2-D `StoragePlan`s for all slots (`indices=None`) or any requested
  slot-index sequence (validating `cpu_slots` once and omitting 3-D-only offset slots such as
  `slot_offsets`) on contiguous 3-D stacked weights.
- `QuantizedWeight.cat_plan(weights, dim=0, cpu_slots=...)` computes a declarative `StoragePlan`
  (`ConcatSlotSpan` / `SlotSpan` / `None` / synthesized metadata `torch.Tensor` such as merged
  `row_offsets` and 3-D `slot_offsets`) for dim-0 concatenation of 2-D or 3-D `meta` or real
  weights without reading payload slots (auto-aligning mixed uniform + variable-row
  `ConvRotTrellisTensor` inputs), `QuantizedWeight.stack_plan(weights, dim=0, cpu_slots=...)`
  computes a zero-I/O `StoragePlan` stacking one or more 2-D weights into 3-D `[num_slots, out,
  in]` (covering both `E`-expert stacking and 1-slot 2-D→3-D promotion), and
  `weight.align_storage_layout_plan(target)` returns `None` when already aligned or a declarative
  `StoragePlan` (e.g. uniform→variable-row `row_offsets` synthesis for `ConvRotTrellisTensor`) so
  loaders can concatenate, stack, and align disk-backed checkpoints with zero payload I/O.
- `weight.align_storage_layout(target)` validates format, metadata, and storage-layout
  compatibility against another untransposed `QuantizedWeight` (including cross-device `meta`
  targets) and returns a weight sharing `weight`'s underlying storage aligned to `target`'s
  storage layout (`self` when already matching; zero-copy uniform-to-variable-row promotion for
  `ConvRotTrellisTensor`; raising `ValueError` when layouts are incompatible).
- `weight.empty_active(target_type, device=...)` allocates an uninitialized target
  representation from `meta` or real sources (`target_type=torch.Tensor` denotes
  contiguous unquantized in the logical dtype), and `weight.transcode_into(target)` refills
  compatible same-device GPU target storage in place on the active stream while
  retaining no references to source scratch (`ConvRotTrellisTensor → ConvRotInt8Tensor`).

Same-shape `view`/`view_as`, 2-D→3-D `unsqueeze(0)`, transposes, and matching `as_strided` views
share storage, alongside same-layout `copy_` and `is_pinned`/`pin_memory`; slices and other
shape-changing views are unsupported. Transposed weights only support activation
GEMMs (`mm`/`addmm`/`matmul` with linear `alpha=beta=1` and vector bias; no
`.contiguous()`, in-place updates, or `F.linear` reuse).

Floating conversions reuse packed storage while updating the logical dtype (same
contracts under `torch.no_grad()` and `torch.inference_mode()`). Use
`load_state_dict(..., assign=True)` to keep caller-supplied storage, add
`ConvRotInt8Tensor` to `torch.serialization.safe_globals` for `weights_only=True`,
and export checkpoints with current `piper_kernels.weights` class paths (former
piper_kernels.linear aliases are removed; packed layouts are unchanged). See
[CHANGELOG.md](../CHANGELOG.md) when upgrading.
