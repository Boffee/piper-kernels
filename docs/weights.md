# Quantized weights

Piper weight tensors hold packed values and quantization metadata while exposing
a logical floating-point shape and dtype. Construct them offline from dense
weights, or wrap checkpoint storage, then use them with `F.linear`, supported
`F.conv3d` calls, or an inference module. The application owns checkpoint loading,
calibration, and model quality.

| Format | Stored representation | Execution |
|---|---|---|
| `ConvRotInt8Tensor` | Grouped rotation, INT8 values, FP32 scale per output | Linear and Conv3D, with optimized NVIDIA/AMD kernels and portable fallback; embedding lookups. |
| `ConvRotTrellisTensor` | Packed 2–6 bpw V=2 L=18 trellis bitstreams, 6-bit fixed-point block scales, FP32 row scale, optional static FP32 activation scale | Linear (`F.linear`) via Triton/Gluon kernels on supported NVIDIA/AMD GPUs and CPU fallback; row-only embedding lookups; transcodes into `ConvRotInt8Tensor`. |
| `PiperNVFP4Tensor` | Packed FP4 values, FP8 block scales, optional FP32 global scale | Native W4A4 linear and fusions target exact NVIDIA SM120; weight-only W4A16 (`act_quant=None`) targets NVIDIA SM12x on GPU and uses a portable CPU reference fallback (unsupported GPUs raise `ValueError`). |
| `ConvRotNVFP4Tensor` | NVFP4 in a grouped rotated basis | Same SM120 W4A4, SM12x W4A16, and CPU weight-only support (unsupported GPUs raise `ValueError`). |
| `GgufTensor` | Packed 2-D `uint8` GGUF matrix bytes and normalized `GGUFQuantizationType` | Storage-only wrapper (`direct_execution=False`); transcodes into `ConvRotInt8Tensor` on supported Triton GPUs. |

See [installation](../README.md#installation) for platform setup.
Weight construction and storage are separate from execution support: being able
to load a format does not imply a fast kernel on that device.

## Run a ConvRot INT8 linear

```python
import torch
import torch.nn.functional as F
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

device = "cuda" if torch.cuda.is_available() else "cpu"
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
`piper_kernels.weights.convrot.SUPPORTED_GROUP_SIZES` contains these choices.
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
see the [validation contract](development.md#validation-contract).

For explicit activated linears, import `convrot_int8_linear` from
`piper_kernels.linear.convrot`. Its `activation_fn="gelu_tanh"` applies
tanh-approximate GELU; `"swiglu"` consumes `[..., 2 * in_features]` ordered as
`[gate | up]` by default (`up_first=False`) or `[up | gate]` when `up_first=True`
and computes `silu(gate) * up`. Omitting the argument is ordinary
linear. Fused preparation uses FP32 arithmetic and may choose neighboring INT8
codes compared with separately materialized low-precision activations.

## Construct and run NVFP4

This complete example supports both full W4A4 execution (requires an NVIDIA SM120
GPU) and weight-only W4A16 execution (`act_quant=None`, supported on NVIDIA SM12x and
CPU/`meta`; unsupported GPUs raise `ValueError` and should use ConvRot INT8 or ConvRot
Trellis instead). The native path requires 16-value blocks, swizzled
scales, and FP16, BF16, or FP32 activations matching the logical weight dtype.
ConvRot input widths must also divide into rotation groups.

```python
import torch
import torch.nn.functional as F
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor

dense_weight = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
x = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
options = dict(
    compute_per_tensor_scale=True,
    is_swizzled_scales=True,
    act_quant="dynamic",
)
nvfp4_weight = PiperNVFP4Tensor.from_hp(dense_weight, **options)
rotated_weight = ConvRotNVFP4Tensor.from_hp(dense_weight, group_size=64, **options)
with torch.inference_mode():
    output = F.linear(x, nvfp4_weight)
    rotated_output = F.linear(x, rotated_weight)
assert output.shape == rotated_output.shape == (2, 128)
```

For W4A16 weight-only execution on SM12x, CPU, and `meta`, construct
the same tensors with `act_quant=None` and `act_per_tensor_scale=None` (calling GPU
W4A16 on pre-SM12x CUDA or AMD ROCm GPUs raises `ValueError`). Set `act_quant="dynamic"` or `act_quant="static"` on
SM120 when you want W4A4 activations, including compiled FFN and sparse attention fusions.

`compute_per_tensor_scale=True` computes the weight global scale (after rotation
for ConvRot; mutually exclusive with `per_tensor_scale`). For static activation
scaling, pass `act_quant="static"` and a finite positive FP32 scalar
`act_per_tensor_scale` on the weight device calibrated in the stored basis;
omitting it fixes unit global scaling (`1.0`, still computing 16-value block
scales). The same scale contract applies to NVFP4/ConvRot FFN and sparse output
fusions; see [compilation](#compile-a-model) for preparation sharing.

Zero scales decode a block as zero without NaNs, and independent vs fused backends need
not agree bitwise.

To wrap existing packed NVFP4 storage without copying contiguous buffers, use
`from_quantized`:
- `PiperNVFP4Tensor.from_quantized(qdata, scale, logical_dtype=..., is_swizzled_scales=..., act_quant=..., high_first=...)`
- `ConvRotNVFP4Tensor.from_quantized(qdata, scale, group_size=..., logical_dtype=..., ...)`
(see [ordinary NVFP4](../src/piper_kernels/weights/nvfp4/tensor.py) and
[ConvRot NVFP4](../src/piper_kernels/weights/convrot/nvfp4/tensor.py) for fields, and
[NVFP4 reference](../src/piper_kernels/linear/nvfp4/reference.py) for `linear` /
`linear_w4a16` numerical checks). Native W4A4 ConvRot NVFP4 requires SM120, weight-only
W4A16 requires SM12x on GPU (CPU/`meta` remain supported for portable reference and
checkpoint tooling), and unsupported GPUs or unmet constraints raise.

## Look up embedding rows

A 2-D `ConvRotInt8Tensor` or `ConvRotTrellisTensor` (uniform or variable-row) also serves
as an `nn.Embedding` or `F.embedding` table of shape `[num_embeddings, embedding_dim]` on
CPU (including `mmap` or pinned host buffers) and GPU. A lookup gathers and decodes only
the requested rows, then dequantizes them into the logical dtype and original basis; the
table is never decoded whole. The rotation stays within each row, so rows decode
independently.

```python
import torch
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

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

`piper_kernels.ffn.ffn` runs a unified feed-forward network across dense floating-point
weights, `ConvRotInt8Tensor`, `ConvRotTrellisTensor`, `PiperNVFP4Tensor` (W4A4 and
W4A16), and `ConvRotNVFP4Tensor` (W4A4 and W4A16), including mixed `gate_up`/`down`
weight formats on plain local tensors (callers manage sharding and collectives outside
`ffn`).

For `activation_fn="swiglu"` (default), `gate_up_weight` is a single fused `[2 * I, H]`
matrix ordered as `[gate | up]` when `up_first=False` (default) or `[up | gate]` when
`up_first=True`. For `activation_fn="gelu_tanh"`, `gate_up_weight` has shape `[I, H]`.

```python
import torch
from piper_kernels.ffn import ffn
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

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

On supported GPUs, homogeneous `ConvRotInt8Tensor` and SM120 W4A4 NVFP4 / ConvRot NVFP4
pairs run bounded-workspace chunked FFN kernels (both eagerly and under
`torch.compile(fullgraph=True, dynamic=True)` and CUDA Graphs) with fused residual
epilogues; `ConvRotTrellisTensor`, W4A16 NVFP4, mixed pairs, dense weights (with full
autograd when `out=None`), and CPU/`meta` run through the shared prepared-linear or
dense path with optional `chunk_rows` chunking.

## Run a quantized MoE FFN

`piper_kernels.moe` provides offload-first single-token (`M = 1`), small-batch, and prefill
(`M > 1`) execution across expert-major quantized slabs stored as `[num_slots, ...]`: NVFP4 W4A16
(`"nvfp4_w4a16"`), ConvRot NVFP4 W4A16 (`"convrot_nvfp4_w4a16"`), dynamic NVFP4 (`"nvfp4"`,
`"convrot_nvfp4"`, or `act_quant="dynamic"` on `MoEWeights.from_quantized`), ConvRot INT8 W8A8
(`"convrot_int8"`), and ConvRot Trellis (`"convrot_trellis"`). Each contiguous slab holds
`gate_up_qdata`, `gate_up_scale`, `down_qdata`, `down_scale`, optional per-slot `float32` NVFP4
global scales (`[num_slots]`, `[num_slots, 1]`, or `[num_slots, 1, 1]`), and for ConvRot Trellis
the per-block fixed-point scales (`gate_up_block_scales`, `down_block_scales`), independent projection block
sizes (`gate_up_block_size`, `down_block_size`), and optional variable-row metadata (`row_offsets`,
`slot_offsets`), so runtimes can wrap resident slabs or staging buffers zero-copy with
`MoEWeights.from_quantized`.

NVFP4 slabs use packed `uint8` nibbles and finite (`0x7F`/`0xFF` NaN bytes excluded;
non-negative finite required for `act_quant="dynamic"` because Blackwell `.ue4m3` scale operands
ignore the sign bit) `SWIZZLE_32_4_4` `float8_e4m3fn` 16-value block scales on widths divisible
by 16 (and `group_size` for ConvRot). `"nvfp4"` and `"convrot_nvfp4"` share the exact same packed
weight storage as `"nvfp4_w4a16"` / `"convrot_nvfp4_w4a16"`, keeping high-precision W4A16 execution
for single-token (`M = 1`) and small-batch (`M <= 16` and `M * top_k <= 1024`) decode while
switching prefill onto native SM12x Blackwell FP4 (`tl.dot_scaled`) W4A4 grouped GEMMs with
per-row dynamic activation quantization (fusing optional ConvRot rotation and `swiglu`,
`swiglu_clamped`, or `gelu_tanh` activation). GPU NVFP4 MoE execution targets NVIDIA SM12x (`ValueError` on other GPUs), while CPU
and `meta` remain supported (evaluating per-row dynamic W4A4 reference semantics when
`act_quant="dynamic"`). ConvRot INT8 slabs use `int8`
values, `float32` per-row scales (`[num_slots, out]` or `[num_slots, out, 1]`),
`group_size` in `{16, 64, 256}`, and widths up to `131_071` so INT32 accumulators never
wrap; GPU INT8 kernels target NVIDIA SM80+ and supported AMD ROCm GPUs, while earlier
CUDA targets and CPU run the portable reference.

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
`prepare_moe_input` emits direct INT8 `(int8, float32)` snapshots on NVIDIA SM80+ and for
aligned W8A8-eligible Trellis weights on RDNA4). On other GPUs, single-token, small-batch,
and non-INT8 targets (such as NVIDIA SM75 and CPU) keep high-precision activations against
the same canonical fixed-point INT8 weights, while larger prefill batches on other supported
AMD ROCm GPUs skip unrouted slots and stream active slots through a bounded INT8 scratch
workspace matching `ConvRotInt8` W8A8 semantics.

```python
import torch
from piper_kernels.moe import MoEWeights, moe_ffn, prepare_moe_input

device = "cuda" if torch.cuda.is_available() else "cpu"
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
    weight_format="nvfp4_w4a16",
    activation_fn="swiglu",
    up_first=False,
)
with torch.inference_mode():
    prepared = prepare_moe_input(hidden_states, weights)  # optional reuse across waves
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
`ValueError`). `prepare_moe_input` returns an independent snapshot safe to reuse across waves
even when accumulating into `out=input` (storing FP32 rotated activations for
`"convrot_nvfp4"`, `"convrot_nvfp4_w4a16"`, and `"convrot_trellis"` across FP16, BF16, and FP32
inputs, avoiding redundant rotation during both W4A16 decode and W4A4 prefill). Calling
`moe_ffn` without `out` returns a freshly allocated contiguous tensor; multi-row (`M > 1`) calls
compact and batch active expert slots on-device across NVFP4 W4A4/W4A16, ConvRot INT8, and ConvRot
Trellis (chunked under a bounded workspace for large prompts).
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
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

device = "cuda" if torch.cuda.is_available() else "cpu"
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

For causal video convolution, pad two preceding zero frames with `F.pad` and call
`F.conv3d(..., padding=0)` (applying any spatial reflection separately). The
`ConvRotInt8Conv3d` / `conv3d` convenience APIs in `piper_kernels.conv3d.convrot.int8` add two
causal zero frames automatically, accept `padding="none"|"reflect"|"reflect_right"`
(`height, width > 1`), retain FP32 input precision under autocast, and accept an
optional FP16 residual.

Both APIs work under `torch.compile`; `compile_options(conv3d=True)`
additionally fuses explicit zero/spatial-reflection padding chains. See the
[Conv3D implementation](../src/piper_kernels/conv3d/convrot/int8/triton.py),
[padding compiler pass](../src/piper_kernels/conv3d/convrot/int8/_compile.py),
and the [MiniMax-H3 encoder specialization](../src/piper_kernels/specializations/minimax_h3_vae/conv3d/README.md).
The sections below (updates, GGUF, trellis, sharding) cover 2-D weights only.

## Compile a model

Operators work with `torch.compile` directly; for shared linear input preparation and
fused input activations (`gelu_tanh`, `swiglu`), call `piper_kernels.linear.{prepare_linear_input, linear_prepared, linear_projections}`
or `piper_kernels.ffn.ffn` directly. Pass `piper_kernels.compile_options` through
`torch.compile(options=...)` (without `mode`) to enable remaining attention, residual,
or Conv3D graph rewrites while leaving unmatched ops unchanged:

```python
from piper_kernels import compile_options

compiled_block = torch.compile(block, options=compile_options(attention=True))
```

Repeated calls compose by unioning enabled flags into one phase-ordered compiler
pipeline (regardless of call order) while preserving unrelated Inductor options:

- **Attention (`attention=True`, `attention_output=True`)**: see
  [attention](attention.md#compile-and-fuse-projections).
- **Residual updates (`residual_updates=True`)**: folds copy-back gated residual updates
  in place (for FFNs, call `piper_kernels.ffn.ffn(..., residual=h, out=h)` directly).
- **Conv3D (`conv3d=True`)**: fuses explicit zero/spatial-reflection padding
  chains before ConvRot INT8 Conv3D.

Static INT8 weights bypass AOTAutograd's persistent disk cache (Inductor caching
and graph reuse remain enabled). There is no hidden prepared-weight cache.

## Merge an adapter

All three 2-D formats support untransposed inference-only in-place updates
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

Where supported on Triton, `addmm_` avoids a full dense update allocation, falling back
to dense PyTorch elsewhere (lower scratch does not guarantee higher speed).

Pass an unsigned 64-bit `rounding_seed` for stochastic code rounding without
touching global RNG (reproducible per backend/device only; Dynamo compiles
standard signatures without `beta`/`rounding_seed`). Repeated updates are lossy, so
restore pristine weights before unmerging and respect read-only checkpoint
buffers. Custom quantizers can reuse
[`piper_kernels.stochastic_quantization`](../src/piper_kernels/stochastic_quantization/__init__.py)
and its `.triton` module.

## Convert packed GGUF storage

`piper_kernels.weights.gguf.GgufTensor` wraps contiguous 2-D packed `uint8` GGUF matrix
storage with a normalized `GGUFQuantizationType` and logical floating-point dtype
(defaulting to `torch.bfloat16`) via `from_quantized` or `from_storage`, and transcodes
into `ConvRotInt8Tensor` in place via `empty_active(ConvRotInt8Tensor, device=...)` and
`transcode_into(target)` on supported Triton GPUs (without allocating a dense weight).
The package does not parse GGUF files. See
[GGUF](../src/piper_kernels/weights/gguf/tensor.py).

## Encode, execute, and decode trellis-coded weights

Trellis coding packs a rotated ConvRot INT8 weight to 2–6 bits per weight for
offline export (`block_size <= 256`, independent of ConvRot `group_size`):

```python
from piper_kernels.trellis import TrellisStorage
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor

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
with `ConvRotInt8Tensor`), transposed `mm`/`addmm`/`matmul`, and CPU execution; on NVIDIA
SM80+ and AMD RDNA4 all batch sizes run dynamic W8A8 matching `ConvRotInt8` (directly from
packed bitstreams via fused Gluon W8A8 kernels, with bounded scratch-decoded INT8 fallback
for ineligible shapes), whereas on other targets small-batch execution keeps high-precision
activations against the same canonical INT8 weights while larger batches run dynamic W8A8 on
supported backends (FSDP2 and in-place weight updates are unsupported on
`ConvRotTrellisTensor`).

A checkpoint stores `(bitstreams, block_scales, scale, block_size, group_size)`.
`TrellisStorage.from_hp` also accepts a guard-free 4-byte-aligned `bytes_per_block` instead
of `bits_per_weight`, plus optional `hessian` (`[in, in]`
unrotated second-moment matrix or a reusable `TrellisHessian.from_hessian(hessian,
group_size=...)`) and `hessian_damping` (default `0.1` for raw tensors) for
Hessian-aware Block-LDLQ encoding, and `piper_kernels.trellis` exports `TrellisHessian`,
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
see [trellis format details](../src/piper_kernels/trellis/README.md).

## Shared input preparation and sibling projections

When multiple sibling projections read the same activation (such as Q/K/V, gate/up,
or mixed dense and quantized heads), use `piper_kernels.linear` to rotate and quantize
the activation once and reuse the prepared snapshot across compatible weights:

```python
from piper_kernels.linear import (
    PreparedLinearInput,
    linear_prepared,
    linear_projections,
    prepare_linear_input,
)

# Explicit snapshot reuse across compatible siblings:
prepared: PreparedLinearInput = prepare_linear_input(x, w_q)
q = linear_prepared(prepared, w_q, b_q)
k = linear_prepared(prepared, w_k, b_k)
v = linear_prepared(prepared, w_v, b_v)

# Or run arbitrary homogeneous or mixed sibling weights in one call:
q, k, v = linear_projections(x, [(w_q, b_q), (w_k, b_k), (w_v, b_v)])
```

- Supported weight types are dense floating-point `torch.Tensor`, `ConvRotInt8Tensor`,
  `ConvRotTrellisTensor`, `PiperNVFP4Tensor` (W4A4 and W4A16), and
  `ConvRotNVFP4Tensor` (W4A4 and W4A16).
- `prepare_linear_input` and `linear_projections` also accept `activation_fn`
  (`None`, `"gelu_tanh"`, or `"swiglu"`) and `up_first: bool = False`, fusing
  activation, rotation, and quantization into a single preparation pass where supported.
- On NVIDIA SM80+ and AMD RDNA4 (`gfx1200`/`gfx1201`), `ConvRotTrellisTensor` prepares
  the exact same dynamic rotated INT8 `(int8, float32)` snapshot (`format="convrot_int8"`)
  as a dynamic `ConvRotInt8Tensor` with matching `group_size`, so mixed Trellis + INT8
  sibling projections share a single preparation kernel with bit-exact `F.linear` parity.
  On CPU and older GPUs, `ConvRotTrellisTensor` prepares a dense activation (`format="dense"`)
  matching its A16 execution path.
- `linear_projections` validates all sibling operands up front, deduplicates preparation
  by `(format, logical_dtype, group_size, act_quant, high_first, input_scale_source)`,
  and supports `meta`, `FakeTensorMode`, `torch.compile(fullgraph=True, dynamic=True)`,
  `torch.autocast`, and CUDA Graph capture/replay.

## Shard a quantized weight

`shard_quantized_weight` copies a contiguous untransposed 2-D shard with its own
packed storage across `ConvRotInt8Tensor`, `PiperNVFP4Tensor`, `ConvRotNVFP4Tensor`,
`ConvRotTrellisTensor` (both uniform and variable-row `row_offsets`, repacking NVFP4
padding and variable-row `dim=1` bitstreams without dequantizing), and `GgufTensor`
(`dim=0` only; `dim=1` raises `NotImplementedError` because independent column-shard
GGUF→INT8 requantization alters row scales and `group_size`):

```python
from piper_kernels.weights.sharding import (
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
and `length` to ConvRot groups, 16-value NVFP4 blocks, and Trellis `block_size`.
Variable-row Trellis requires materialized `row_offsets` (not `device="meta"`).
NVFP4 accepts flat/canonical and ordinary/swizzled scales, though execution requires its
supported layout. Direct narrow/slice
views and DTensor redistribution are unsupported. For DTensor, install the local
shard **before** `parallelize_module`:

```python
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

dim = 0  # 0: output rows; 1: input channels
assert full_weight.shape[dim] % mesh.size() == 0
length = full_weight.shape[dim] // mesh.size()
local_weight = shard_quantized_weight(
    full_weight, dim=dim, start=mesh.get_local_rank() * length, length=length
).to(mesh.device_type)
distributed_weight = DTensor.from_local(
    local_weight,
    mesh,
    [Shard(dim)],
    run_check=False,
    shape=full_weight.shape,
    stride=full_weight.stride(),
)
out_features, in_features = full_weight.shape
distributed_layer = torch.nn.Linear(in_features, out_features, bias=False, device="meta")
distributed_layer.weight = torch.nn.Parameter(distributed_weight, requires_grad=False)
plan = ColwiseParallel() if dim == 0 else RowwiseParallel()
distributed_layer = parallelize_module(distributed_layer, mesh, plan)
```

Use `Shard(0)` bias for `dim=0` and `Replicate()` for `dim=1`. Sequence-sharded
(`Shard(1)`) ConvRot INT8 linears and dense (`attention_output=True`) or sparse
Piper attention fusions fold `PrepareModuleInput`/`RowwiseParallel(output_layouts=Shard(1))`
collectives automatically (and fold reduce-scatters into two-step in-place residual adds
with `residual_updates=True`); see
[sequence-parallel output collectives](../src/piper_kernels/fusions/convrot_int8_piper/README.md#sequence-parallel-output-collectives)
for alignment and fallback details. For other fused sharded blocks, keep full heads or
FFN intermediate shards local, unwrap activations around fusions, keep collectives
outside, and compare against the local **fused** output.

Contiguous untransposed 2-D `ConvRotInt8Tensor`, `PiperNVFP4Tensor`, and
`ConvRotNVFP4Tensor` weights also work with PyTorch FSDP2 (`torch.distributed.fsdp.fully_shard`)
using even `dim=0` sharding (`out_features % shard_world_size == 0`), including
`set_modules_to_forward_prefetch`, `reshard_after_forward`, `MixedPrecisionPolicy`
(updating the logical floating dtype without requantizing), `CPUOffloadPolicy` (including
`pin_memory=True`), 2-D FSDP + TP, and `compile_options(...)`. All-gather payloads stay
zero-copy for ConvRot INT8, unswizzled NVFP4, and 128-row-aligned swizzled NVFP4
(`local_rows % 128 == 0`); when swizzled `local_rows % 128 != 0`, FSDP2 hooks
unswizzle block scales for the collective and reswizzle into FSDP-managed scale storage.
For `device="meta"` initialization, install `device="meta"` quantized weight wrappers
**before** calling `fully_shard(...)` (FSDP2 detects `fsdp_pre_all_gather` during module
wrapping), then load local shards with `shard_quantized_weight(..., dim=0)`,
`DTensor.from_local(..., [Shard(0)])`, and `load_state_dict(..., assign=True)`. Under `torch.compile(..., options=compile_options(residual_updates=True))`,
`fully_shard` places a graph boundary around its unshard/reshard hooks; wrap the
residual-updating FFN submodule (calling `piper_kernels.ffn.ffn(..., residual=hidden, out=hidden)`)
with `fully_shard` (and commit attention's in-place residual before entering it in hybrid
TP+SP Attention + FSDP2 FFN blocks) so both attention and FFN residual updates execute
without recompiles.

## Storage and checkpoint compatibility

All five quantized weight formats subclass `piper_kernels.weights.QuantizedWeight`,
which exposes a format-independent zero-copy transport, capability, row-slicing, and
transcoding boundary (exporting `QuantizedWeight`, `WeightCapabilities`, `SlotSpan`,
and `RowSlicePlan` from `piper_kernels.weights`):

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
  host-resident metadata slots (such as variable-row Trellis `row_offsets`), and
  `weight.row_slice_plan(start, end, cpu_slots=...)` computes contiguous per-slot
  `SlotSpan`s and `from_storage`-compatible metadata for 2-D untransposed row slices
  (including empty intervals and 128-row-aligned swizzled NVFP4; layouts requiring
  repacking raise `NotImplementedError`).
- `weight.empty_active(target_type, device=...)` allocates an uninitialized target
  representation from `meta` or real sources (`target_type=torch.Tensor` denotes
  contiguous dense in the logical dtype), and `weight.transcode_into(target)` refills
  compatible same-device GPU target storage in place on the active stream while
  retaining no references to source scratch (`GgufTensor → ConvRotInt8Tensor` and
  `ConvRotTrellisTensor → ConvRotInt8Tensor`).

Same-shape `view`/`view_as`, transposes, and matching `as_strided` views share
storage, and FSDP2 setup also uses an opaque 1-D flat view handle (`view(-1)` or
`view_as` to 1-D on untransposed 2-D weights, rejecting compute ops), full-extent
`dim=0` `narrow`/`slice` aliases, even `dim=0` `split`, `new_zeros`, same-layout
`copy_`, and `is_pinned`/`pin_memory`; partial slices and other shape/layout ops
remain unsupported. Transposed weights only support
activation GEMMs (no `.contiguous()`, in-place updates, or `F.linear` reuse).
DTensor `mm`/`addmm` supports linear `alpha=beta=1` with vector bias.

Floating conversions reuse packed storage while updating the logical dtype (same
contracts under `torch.no_grad()` and `torch.inference_mode()`). Use
`load_state_dict(..., assign=True)` to keep caller-supplied storage, add
`ConvRotInt8Tensor` to `torch.serialization.safe_globals` for `weights_only=True`,
and export checkpoints with current `piper_kernels.weights` class paths (former
`piper_kernels.linear` aliases are removed; packed layouts are unchanged). See
[CHANGELOG.md](../CHANGELOG.md) when upgrading.
