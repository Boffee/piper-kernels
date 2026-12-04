# Quantized weights

Piper weight tensors hold packed values and quantization metadata while exposing
a logical floating-point shape and dtype. Construct them offline from dense
weights, or wrap checkpoint storage, then use them with `F.linear`, supported
`F.conv3d` calls, or an inference module. The application owns checkpoint loading,
calibration, and model quality.

| Format | Stored representation | Execution |
|---|---|---|
| `ConvRotInt8Tensor` | Grouped rotation, INT8 values, FP32 scale per output | Linear, FFN, MoE, Conv3D, and in-place weight updates on supported NVIDIA/AMD GPUs; row-only embedding lookups on CPU (`mmap`) and GPU. |
| `ConvRotTrellisTensor` | Packed 2–6 bpw V=2 L=18 trellis bitstreams, 6-bit fixed-point block scales, FP32 row scale, optional static FP32 activation scale | Linear (`F.linear`), FFN, and MoE via Triton/Gluon kernels on supported NVIDIA/AMD GPUs; row-only embedding lookups on CPU (`mmap`) and GPU; transcodes into `ConvRotInt8Tensor`. |
| `GgufTensor` | Packed 2-D `uint8` GGUF matrix bytes and normalized `GGUFQuantizationType` | Storage-only wrapper (`direct_execution=False`); transcodes into `ConvRotInt8Tensor` on supported Triton GPUs. |

See [installation](../README.md#installation) for platform setup.
Weight construction, CPU storage/offload, `dequantize`, and `F.embedding` are
separate from quantized compute execution: quantized `F.linear`, `ffn`, `moe_ffn`,
`F.conv3d`, and in-place weight updates require a supported CUDA or ROCm GPU and
raise `ValueError` on CPU or unsupported GPUs.

## Run a ConvRot INT8 linear

```python
import torch
import torch.nn.functional as F
from piper_kernels.weights import ConvRotInt8Tensor

device = "cuda"
dense_weight = torch.randn(128, 256, device=device, dtype=torch.bfloat16)
x = torch.randn(2, 256, device=device, dtype=torch.bfloat16)
int8_weight = ConvRotInt8Tensor.from_hp(dense_weight, group_size=64)

with torch.inference_mode():
    output = F.linear(x, int8_weight)
assert output.shape == (2, 128)

# Install the same storage in a module without initializing another dense weight.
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
`linear_prepared`) from `piper_kernels` / `piper_kernels.ops`. Its
`activation_fn="gelu_tanh"` applies tanh-approximate GELU; `"swiglu"` consumes
`[..., 2 * in_features]` ordered as `[gate | up]` by default (`up_first=False`) or
`[up | gate]` when `up_first=True` and computes `silu(gate) * up`. Omitting the
argument is ordinary linear. Fused preparation uses FP32 arithmetic and may choose
neighboring INT8 codes compared with separately materialized low-precision activations.

## Look up embedding rows

A 2-D `ConvRotInt8Tensor` or `ConvRotTrellisTensor` (uniform or variable-row) also serves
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

`piper_kernels.ffn` (canonically `piper_kernels.ops.ffn`) runs a unified feed-forward network across dense floating-point
weights, `ConvRotInt8Tensor`, and `ConvRotTrellisTensor`, including mixed `gate_up`/`down`
weight formats on plain local tensors (callers manage sharding and collectives outside
`ffn`).

For `activation_fn="swiglu"` (default), `gate_up_weight` is a single fused `[2 * I, H]`
matrix ordered as `[gate | up]` when `up_first=False` (default) or `[up | gate]` when
`up_first=True`. For `activation_fn="gelu_tanh"`, `gate_up_weight` has shape `[I, H]`.

```python
import torch
from piper_kernels import ffn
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
Plain dense `torch.Tensor` weights run standard PyTorch `F.linear` on CPU, GPU, or `meta`
(with full autograd when `out=None`).

## Run an unquantized or quantized MoE FFN

`piper_kernels.ops.moe_ffn` (also re-exported as `piper_kernels.moe_ffn`) with `piper_kernels.ops.MoEWeights` provides offload-first single-token (`M = 1`), small-batch, and prefill
(`M > 1`) execution across expert-major slabs stored as `[num_slots, ...]`:
unquantized floating-point (`"unquantized"`, FP16/BF16/FP32), ConvRot INT8 W8A8 (`"convrot_int8"`),
and ConvRot Trellis (`"convrot_trellis"`). Each slot-major tensor (`gate_up_qdata`,
`gate_up_scale`, `down_qdata`, `down_scale`, plus ConvRot Trellis `block_scales` and
`row_offsets`) may be either contiguous or an outer-strided slab view with contiguous
inner dimensions and `stride(0) >= inner_numel` (such as per-field slices over an
interleaved `[num_slots, record_stride]` 1-DMA offload pool), wrapped zero-copy with
`MoEWeights.from_unquantized` or `MoEWeights.from_quantized`.

Unquantized slabs (`"unquantized"`, `MoEWeights.from_unquantized(gate_up_weight, down_weight, ...)`
or `MoEWeights.from_hp(..., weight_format="unquantized")`) store FP16, BF16, or FP32 `gate_up_qdata`
and `down_qdata` with `gate_up_scale=None`, `down_scale=None`, `group_size=0`, and arbitrary
positive `hidden_size` / `intermediate_size`; they execute on any supported NVIDIA CUDA or AMD
ROCm GPU via a portable gather-free grouped Triton GEMM kernel with
`torch.compile(fullgraph=True, dynamic=True)` and CUDA/HIP Graph support (raising `ValueError` on
CPU before mutating `out`, while still supporting CPU staging/wrapping and `meta` tracing).

ConvRot INT8 slabs use `int8` values, `float32` per-row scales (`[num_slots, out]` or
`[num_slots, out, 1]`), `group_size` in `{16, 64, 256}`, and widths up to `131_071` so
INT32 accumulators never wrap; execution requires NVIDIA SM80+ or a supported AMD
ROCm GPU (raising `ValueError` on CPU or unsupported GPUs).

ConvRot Trellis (`"convrot_trellis"`) slabs store `uint8` fixed-point block scales (`m_b = code & 63`)
`[num_slots, out, in / block_size]`, `float32` per-row scales (`[num_slots, out]` or
`[num_slots, out, 1]`), `group_size` in `{16, 64, 256}`, widths divisible by `block_size` (16..256,
multiple of 16) and at most `131_071`, and three guard-free 4-byte-aligned bitstream layouts independently per projection:

- Uniform 4-D: `uint8 [num_slots, out, in / block_size, bytes_per_block]` (`row_offsets=None`,
  `slot_offsets=None`).
- Variable-row 2-D: `uint8 [num_slots, slot_bytes]` with `row_offsets: int32 [num_slots, out + 1]` and
  `slot_offsets=None` (per-slot uniform stride for CPU-offloaded slot swapping).
- Variable-row 1-D: `uint8 [total_bytes]` with `row_offsets: int32 [num_slots, out + 1]` and
  `slot_offsets: int64 [num_slots]` (packed resident/wave slab with arbitrary per-slot byte offsets).

Caller preconditions (not checked via host readbacks when wrapping or dispatching): all 256
`block_scales` bytes are safe (`m_b = code & 63`), `row_offsets[:, 0] == 0`, each
variable-row width `row_offsets[s, r + 1] - row_offsets[s, r]` must be a multiple of 4 in
`[⌈2·block_size / 32⌉·4, ⌊6·block_size / 32⌋·4]` (guard-free circular bitstreams),
each slot's `(in / block_size) · row_offsets[s, out]` must fit within `slot_bytes` (2-D) or
`qdata.numel() - slot_offsets[s]` (1-D), and `slot_offsets` must be non-negative and within
`qdata.numel()`. At runtime on NVIDIA SM80+ and AMD RDNA4 (`gfx1200`/`gfx1201`), all batch
sizes match `ConvRotInt8` W8A8 semantics (decoding directly from packed uniform, 2-D, and 1-D
`slot_offsets` slabs via fused Gluon W8A8 GEMV for decode/batched and Gluon SMEM/LDS MMA/WMMA
for prefill, falling back to a bounded INT8 scratch workspace for ineligible shapes;
`prepare_input` emits direct INT8 `(int8, float32)` snapshots on NVIDIA SM80+ and for
aligned W8A8-eligible Trellis weights on RDNA4). On other supported GPUs (such as NVIDIA
SM75 or non-RDNA4 ROCm), single-token and small-batch execution keeps high-precision
activations against the same canonical fixed-point INT8 weights, while larger prefill
batches on supported AMD ROCm GPUs skip unrouted slots and stream active slots through a
bounded INT8 scratch workspace matching `ConvRotInt8` W8A8 semantics. Execution on CPU
raises `ValueError` (host slabs can still be constructed, inspected, and staged on CPU).

```python
import torch
from piper_kernels.ops import MoEWeights, moe_ffn, prepare_input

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

weights = MoEWeights.from_hp(
    gate_up_hp,  # [num_slots, 2 * I, H] ordered [gate | up] by default (up_first=False)
    down_hp,  # [num_slots, H, I]
    weight_format="convrot_int8",
    group_size=64,
    activation_fn="swiglu",
    up_first=False,
)
with torch.inference_mode():
    prepared = prepare_input(hidden_states, weights)  # optional reuse across waves/FFN/linear
    output = moe_ffn(
        hidden_states,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=expert_to_slot,  # negative or out-of-range slots skip cleanly on-device
        out=residual_out,
        accumulate=True,  # add weighted slot hits into caller-owned out; all-miss leaves out intact
        prepared_input=prepared,
    )
assert output is residual_out and output.shape == (1, hidden_size)
assert torch.isfinite(output).all()
```

Set `up_first=True` when checkpoints pack `[up | gate]` halves instead of the default
`[gate | up]` layout, pass `activation_fn="gelu_tanh"` for `tanh`-GELU experts without a paired gate
projection, or pass `activation_fn="swiglu_clamped"` with positive finite `gate_bound` and
`up_bound` floats to evaluate `silu(min(gate, gate_bound)) * clamp(up, -up_bound, up_bound)` across
all MoE formats and `up_first` orders (passing bounds with `"swiglu"` or `"gelu_tanh"` raises
`ValueError`). `prepare_input` with `MoEWeights` returns an independent `PreparedInput` snapshot
safe to reuse across waves even when accumulating into `out=input` (storing an independent
contiguous floating-point snapshot with `format="dense"` for `"unquantized"` weights,
`(int8, float32)` rotated quantized activations with `format="convrot_int8"` for `"convrot_int8"`
and W8A8-eligible `"convrot_trellis"`, and FP32 rotated activations with `format="convrot_rotated"`
for non-INT8 `"convrot_trellis"` paths across FP16, BF16, and FP32 inputs). Calling `moe_ffn`
without `out` returns a freshly allocated contiguous tensor; multi-row (`M > 1`) calls compact
and batch active expert slots on-device across unquantized, ConvRot INT8, and ConvRot Trellis
(chunked under a bounded workspace for large prompts).
Caller-supplied `out` must match input
shape/dtype/device, have `stride(-1) == 1` with disjoint rows (`out.view(rows, H).stride(0) >= H`
when `rows > 1`), must not use negated/conjugated views or alias weight storage, and must be
writable in the active inference/autograd mode (`out is input` is supported zero-copy at `M = 1`).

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
framewise GroupNorm + SiLU, or fused residual addition across dense floating-point
or static-scale `ConvRotInt8Tensor` weights, call `piper_kernels.conv3d`
(canonically `piper_kernels.ops.conv3d`) directly:

```python
from piper_kernels import conv3d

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
    activation_fn="silu",
    residual=residual,
)
```

`padding` accepts an `int`, a symmetric 3-tuple `(T, H, W)`, or an explicit
`F.pad`-order 6-tuple `(W_left, W_right, H_top, H_bottom, T_front, T_back)`.
Temporal borders always zero-pad; spatial borders use `spatial_padding_mode`
(`"zeros"` or `"reflect"`, requiring spatial padding strictly smaller than
`height`/`width`). `ConvRotInt8Tensor` execution retains FP32 input precision
under autocast and returns FP16 on supported GPUs; dense `torch.Tensor` weights
run standard PyTorch ops with autograd. Both `F.conv3d` and
`piper_kernels.conv3d` work under `torch.compile` directly. See the
[Conv3D implementation](../src/piper_kernels/ops/_conv3d/convrot/int8/triton.py).
The sections below (updates, GGUF, trellis, sharding) cover 2-D weights only.

## Compile a model

All operators work with `torch.compile` directly without custom Inductor
compiler options:

- **Shared linear preparation & fused activations**: call
  `piper_kernels.{prepare_input, linear_prepared, linear_projections}`
  (canonically in `piper_kernels.ops`).
- **Fused FFN & residual updates**: call `piper_kernels.ffn(..., residual=h, out=h)`.
- **Fused attention & residual updates**: call
  `piper_kernels.projected_attention(...)` (see
  [projected attention](attention.md#projected-attention)).
- **Fused Conv3D**: call `piper_kernels.conv3d(...)`.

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

## Convert packed GGUF storage

`piper_kernels.weights.GgufTensor` wraps contiguous 2-D packed `uint8` GGUF matrix
storage with a normalized `GGUFQuantizationType` (from `piper_kernels.weights.gguf`)
and logical floating-point dtype
(defaulting to `torch.bfloat16`) via `from_quantized` or `from_storage`, and transcodes
into `ConvRotInt8Tensor` in place via `empty_active(ConvRotInt8Tensor, device=...)` and
`transcode_into(target)` on supported Triton GPUs (without allocating a dense weight).
The package does not parse GGUF files. See
[GGUF](../src/piper_kernels/weights/gguf/_tensor.py).

## Encode, execute, and decode trellis-coded weights

Trellis coding packs a rotated ConvRot INT8 weight to 2–6 bits per weight for
offline export (`block_size <= 256`, independent of ConvRot `group_size`):

```python
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from piper_kernels.weights.trellis import TrellisStorage

storage = TrellisStorage.from_hp(weight, group_size=256, bits_per_weight=4.5)

# Keep packed trellis storage in memory for direct F.linear execution:
trellis_weight = ConvRotTrellisTensor.from_trellis_storage(
    storage,
    group_size=256,
    logical_dtype=weight.dtype,
)
output = torch.nn.functional.linear(input, trellis_weight)

# Or transcode into ordinary ConvRot INT8 storage (e.g. for in-place adapter merges):
int8_weight = trellis_weight.empty_active(ConvRotInt8Tensor, device=trellis_weight.device)
trellis_weight.transcode_into(int8_weight)
```

`ConvRotTrellisTensor` also wraps checkpoint storage zero-copy via
`ConvRotTrellisTensor.from_quantized(...)`, accepts `TrellisStorage.from_hp`
arguments directly via `ConvRotTrellisTensor.from_hp(...)`, preserves an optional
FP32 scalar `act_per_tensor_scale` across storage transport, transpose, sharding, and
`ConvRotInt8Tensor` transcoding (direct `F.linear` continues to run A16 / dynamic W8A8),
and supports `dequantize()` (decoding the exact canonical Fix8+Rnd INT8 weights bit-exact
with `ConvRotInt8Tensor`) and transposed `mm`/`addmm`/`matmul` on GPU; on NVIDIA
SM80+ and AMD RDNA4 all batch sizes run dynamic W8A8 matching `ConvRotInt8` (directly from
packed bitstreams via fused Gluon W8A8 kernels, with bounded scratch-decoded INT8 fallback
for ineligible shapes), whereas on other supported GPUs small-batch execution keeps high-precision
activations against the same canonical INT8 weights while larger batches run dynamic W8A8 on
supported backends (CPU linear execution raises `ValueError`, while CPU storage, sharding,
`dequantize()`, and row-only `F.embedding` remain supported; in-place weight updates are
unsupported on `ConvRotTrellisTensor`).

A checkpoint stores `(bitstreams, block_scales, scale, block_size, group_size)`.
`TrellisStorage.from_hp` also accepts a guard-free 4-byte-aligned `bytes_per_block` instead
of `bits_per_weight`, plus optional `hessian` (`[in, in]`
unrotated second-moment matrix or a reusable `TrellisHessian.from_hessian(hessian,
group_size=...)`) and `hessian_damping` (default `0.1` for raw tensors) for
Hessian-aware Block-LDLQ encoding, and `piper_kernels.weights.trellis` exports `TrellisHessian`,
`TrellisLayout`, `resolve_block_size`, and `resolve_layout`.
`ConvRotTrellisTensor.from_quantized` and `from_storage` accept optional `row_offsets`
(`int32 [out + 1]`) with 1-D row-concatenated `bitstreams` (`uint8 [total_bytes]`), where
non-negative cumulative offsets (`row_offsets[r] - row_offsets[0]`), valid row widths
(`row_offsets[r + 1] - row_offsets[r]`, `2–6` code bits per weight, guard-free multiples
of 4 in `[⌈2·block_size / 32⌉·4, ⌊6·block_size / 32⌋·4]`),
and bitstream capacity are caller preconditions (validatable offline on CPU via
`validate_cpu_slots`).
`TrellisStorage.from_hp` requires an NVIDIA SM80+ GPU and validates finite input weights
and raw Hessians. GPU decoding and execution require a supported Triton GPU and support
prescaled INT8 in-place `ConvRotInt8Tensor` refills via `empty_active` / `transcode_into`;
see [trellis format details](../src/piper_kernels/weights/trellis/README.md).

## Shared input preparation and sibling projections

When multiple sibling projections, dense FFNs, or routed MoE waves read the same activation
(such as Q/K/V, gate/up, or router + shared expert + routed experts in an MoE block), use
`prepare_input` (canonically in `piper_kernels.ops` and re-exported at top-level `piper_kernels`)
to rotate and quantize the activation once and reuse the resulting `PreparedInput` across
compatible weights:

```python
from piper_kernels.ops import (
    PreparedInput,
    linear_prepared,
    linear_projections,
    prepare_input,
)

# Explicit snapshot reuse across compatible siblings (and ffn / moe_ffn):
prepared: PreparedInput = prepare_input(x, w_q)
q = linear_prepared(prepared, w_q, b_q)
k = linear_prepared(prepared, w_k, b_k)
v = linear_prepared(prepared, w_v, b_v)

# Or run arbitrary homogeneous or mixed sibling weights in one call:
q, k, v = linear_projections(x, [(w_q, b_q), (w_k, b_k), (w_v, b_v)])
```

- Supported targets for `prepare_input` are dense floating-point 2-D `torch.Tensor`,
  `ConvRotInt8Tensor`, `ConvRotTrellisTensor`, and `MoEWeights`.
- `prepare_input` (for 2-D linear weights) and `linear_projections` also accept `activation_fn`
  (`None`, `"gelu_tanh"`, or `"swiglu"`) and `up_first: bool = False`, fusing
  activation, rotation, and quantization into a single preparation pass where supported.
- `prepare_input` (for both 2-D linear weights and `MoEWeights`) and `linear_projections` also
  accept optional fused pre-norm and in-place residual-add parameters (`residual`, `norm_weight`,
  `norm_eps`, `norm_weight_offset`, `norm_gate`, `norm_gate_type`), mutually exclusive with
  `activation_fn`/`up_first`, as well as optional GPU collective parameters (`mailbox`,
  `collective_timeout_ns`) for single-node tensor parallelism (`prepare_input` also accepts
  `norm_out` to materialize the pre-rotation normalized hidden state for MoE routers or
  Hyper-Connections stream mixing while emitting the rotated INT8 snapshot for projections).
  `norm_weight` may be 1-D `[H]` or grouped 2-D `[G, H]`; grouped `[G, H]` weights normalize each
  group independently over `H` and compose with both per-group weights `[out, H]` and flattened
  weights `[out, G * H]` (accepting either `[..., G, H]` or flattened `[..., G * H]` inputs). When
  `residual` is provided (inference-only), `residual` is updated in place to
  `(residual.float() + x.float()).to(residual.dtype)` (where `x` is the all-reduced tensor when
  `mailbox` is provided) before normalization and encoding, matching
  `piper_kernels.rms_norm(..., residual=residual)` (`residual` and `norm_out` must have no internal
  element aliasing and must not overlap weights, biases, `norm_weight`, `norm_gate`, each other, or
  partially-overlapping views of `input`; an identical full alias with `input` is allowed). On
  supported GPUs, `ConvRotInt8Tensor` and SM80+/RDNA4 `ConvRotTrellisTensor` / ConvRot `MoEWeights`
  fuse `(residual_add +) rms_norm (+ gate + norm_out) + ConvRot + INT8 quantize` into a single
  Triton kernel (including grouped `[G, H]` per-group rows and single-pass flattened rows where
  `H % group_size == 0` and `next_pow2(G) * max(group_size, next_pow2(H)) <= 8192`, composing
  grouped `rms_norm` + `prepare_input` for wider or non-divisible grouped rows), and when `mailbox`
  is supplied for decode shapes fitting one mailbox slot (`rows <= mailbox.specs.max_blocks`,
  `K <= 8192`), fuse all five stages (`all_reduce` through INT8 quantization) into one 1-CTA-per-row
  kernel with transparent two-kernel fallback for wider/prefill shapes. Heterogeneous
  `linear_projections` apply the collective, residual update, and RMSNorm once up front so
  `residual` is never double-added. Precompile mailbox-backed decode calls before the startup host
  barrier with `with mailbox.warmup_only():`.
- For Hyper-Connections multi-stream combine and mixing, `piper_kernels.ops.rms_norm` accepts
  grouped 2-D `weight: [G, H]` and optional multi-stream `residual_scale` (`[..., G]`,
  `residual_scale_mode` in `{"identity", "hc_sigmoid"}`), `residual_aux`, and `residual_aux_gate`
  to fuse in-place stream residual combine + grouped RMSNorm in one kernel, and
  `piper_kernels.ops.hc_gate_mix(gate, x)` computes FP32-accumulated
  `(sigmoid(gate) * x).mean(dim=-2)` over `[..., G, H]` streams (accepting `[..., G, H]` or
  flattened `[..., G * H]` gates).
- On NVIDIA SM80+ and AMD RDNA4 (`gfx1200`/`gfx1201`), `ConvRotTrellisTensor` and aligned
  ConvRot Trellis `MoEWeights` prepare the exact same dynamic rotated INT8 `(int8, float32)`
  snapshot (`format="convrot_int8"`) as dynamic `ConvRotInt8Tensor` / ConvRot INT8 `MoEWeights`
  with matching `group_size`. A single `prepare_input` call can be passed to `linear_prepared`,
  `piper_kernels.ffn(..., prepared_input=prepared)`, and
  `piper_kernels.moe_ffn(..., prepared_input=prepared)` with bit-exact parity. On GPUs
  without Trellis W8A8 support (such as NVIDIA SM75), `ConvRotTrellisTensor` prepares a dense
  activation (`format="dense"`) while ConvRot `MoEWeights` prepare FP32 rotated activations
  (`format="convrot_rotated"`). Quantized input preparation and fused `norm_*` options raise
  `ValueError` on CPU without mutating `residual`.
- `linear_projections` validates all sibling operands up front, deduplicates preparation
  by `(format, logical_dtype, group_size, input_scale_source)`,
  and supports `meta`, `FakeTensorMode`, `torch.compile(fullgraph=True, dynamic=True)`,
  `torch.autocast`, and CUDA Graph capture/replay.

## Shard a quantized weight

`shard_quantized_weight` copies a contiguous untransposed 2-D shard with its own
packed storage across `ConvRotInt8Tensor`, `ConvRotTrellisTensor` (both uniform and
variable-row `row_offsets`, repacking variable-row `dim=1` bitstreams without
dequantizing), and `GgufTensor` (`dim=0` only; `dim=1` raises `NotImplementedError`
because independent column-shard GGUF→INT8 requantization alters row scales and
`group_size`):

```python
from piper_kernels.weights import (
    shard_quantized_weight,
    trellis_row_shard_byte_range,
)

row_shard = shard_quantized_weight(int8_weight, dim=0, start=0, length=64)
byte_span = trellis_row_shard_byte_range(
    row_offsets, blocks_per_row=in_features // block_size, start=0, length=64
)
```

`dim=0` splits output rows at any nonempty interval (`trellis_row_shard_byte_range`
returns `ByteRange(offset, length)` inside 1-D variable-row `bitstreams` from
`row_offsets` alone, enabling zero-materialization Direct I/O `Shard(0)` reads; pass
`block_size` to also validate 2–6 bpw width bounds). `dim=1` aligns both `start`
and `length` to ConvRot groups and Trellis `block_size`.
Variable-row Trellis requires materialized `row_offsets` (not `device="meta"`).
Direct narrow/slice views are unsupported. Distributed sharding,
collectives, and multi-device orchestration live outside `piper_kernels`.

## Storage and checkpoint compatibility

All three quantized weight formats subclass `piper_kernels.weights.QuantizedWeight`,
which exposes a format-independent zero-copy transport, capability, row/column-slicing, and
transcoding boundary (exporting `QuantizedWeight`, `WeightCapabilities`, `SlotSpan`,
`StridedSlotSpan`, `GatherSlotSpan`, `RowSlicePlan`, and `ColSlicePlan` from
`piper_kernels.weights`):

- `tensors, metadata = weight.as_storage()` validates untransposed contiguous
  storage and returns a dictionary of raw storage `torch.Tensor` buffers alongside a
  dictionary of plain non-tensor metadata (no tensor references or transpose state).
- `type(weight).from_storage(gpu_tensors, metadata)` reconstructs the concrete
  quantized weight zero-copy around caller-owned buffers while enforcing boundary
  metadata and layout preconditions.
- `weight.capabilities` returns a meta-safe `WeightCapabilities` reporting layout-exact
  `direct_execution`, `addmm_update`, `add_update`, and `column_sharding`;
  `weight.default_active_type` returns the default active execution class or `None` for
  direct execution as `type(weight)`.
- `weight.cpu_validated_slots` and `weight.validate_cpu_slots(cpu_slots)` validate
  host-resident metadata slots (such as variable-row Trellis `row_offsets`),
  `weight.row_slice_plan(start, end, cpu_slots=...)` computes contiguous per-slot
  `SlotSpan`s and `from_storage`-compatible metadata for 2-D untransposed row slices
  (including empty intervals; layouts requiring repacking raise `NotImplementedError`),
  and `weight.col_slice_plan(start, end, cpu_slots=...)` computes per-slot
  `SlotSpan` / `StridedSlotSpan` / `GatherSlotSpan` / `None` (shared unmodified) plans
  for aligned 2-D untransposed input-channel column slices across `ConvRotInt8Tensor`
  and uniform/variable-row `ConvRotTrellisTensor` (`GgufTensor` raises
  `NotImplementedError`).
- `weight.empty_active(target_type, device=...)` allocates an uninitialized target
  representation from `meta` or real sources (`target_type=torch.Tensor` denotes
  contiguous dense in the logical dtype), and `weight.transcode_into(target)` refills
  compatible same-device GPU target storage in place on the active stream while
  retaining no references to source scratch (`GgufTensor → ConvRotInt8Tensor` and
  `ConvRotTrellisTensor → ConvRotInt8Tensor`).

Same-shape `view`/`view_as`, transposes, and matching `as_strided` views share
storage, alongside same-layout `copy_` and `is_pinned`/`pin_memory`; slices and
shape-changing views are unsupported. Transposed weights only support activation
GEMMs (`mm`/`addmm`/`matmul` with linear `alpha=beta=1` and vector bias; no
`.contiguous()`, in-place updates, or `F.linear` reuse).

Floating conversions reuse packed storage while updating the logical dtype (same
contracts under `torch.no_grad()` and `torch.inference_mode()`). Use
`load_state_dict(..., assign=True)` to keep caller-supplied storage, add
`ConvRotInt8Tensor` to `torch.serialization.safe_globals` for `weights_only=True`,
and export checkpoints with current `piper_kernels.weights` class paths (former
`piper_kernels.linear` aliases are removed; packed layouts are unchanged). See
[CHANGELOG.md](../CHANGELOG.md) when upgrading.
