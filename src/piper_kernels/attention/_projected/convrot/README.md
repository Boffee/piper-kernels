# ConvRot INT8 projection fusion internals

For public usage, see [projected attention](../../../../../docs/attention.md#projected-attention).
`piper_kernels.projected_attention` dispatches eligible `ConvRotInt8Tensor` blocks directly
to these fused projection and bounded attention-to-output kernels: Q/K/V projection,
per-head RMSNorm, split-half RoPE, signed-Hadamard smoothing, INT8 Q/K/V quantization,
bounded query-window attention, ConvRot INT8 output projection, and optional in-place
gated residual addition.

## Numerical and storage contract

Supported blocks cover FP16/BF16, D64/D128, MHA/GQA (dense), MHA (sparse), ragged
sequences, causal attention, and rectangular non-causal attention. Projection backends
target SM120, SM89, and RDNA4 (plus SM80/SM86 for sparse). RMSNorm can be affine or
non-affine; RoPE can cover part or all of a head; projections may have bias. Output
preparation supports dynamic per-token or supplied static scales.

Projection, RMSNorm, and RoPE use FP32 arithmetic. K uses BF16 temporary
storage, then invokes the shared `K1024` encoder
(`_piper.dispatch.prepare_chunk_centered_key`, which launches
`_kernels.piper._amd.quantization.launch_prepare_key_k1024` on RDNA4 `per_warp`
Gluon paths) to compute rotated per-chunk K centers `[B, H, C, D]` and quantize
INT8 K with K64 group or per-key scales.
Q/V keep FP32 intermediates until quantization. These rounding boundaries differ
from materializing every operation in FP16/BF16 or retaining full FP32 K storage.
Transformed K must remain finite in BF16; execution does not scan for violations.

Both non-causal and causal V project per-1024-token-chunk represented input
means (`project_value_chunk_means`) before per-token quantization, with zero
sequence-wide reductions. Prepared storage has these contracts:

- Q: contiguous Q64-padded INT8 storage and FP32 scales incorporating the
  softmax scale and `log2(e)`.
- K: K64-padded INT8 storage, FP32 scales, and FP32 K1024 rotated chunk centers.
- V: K64-padded storage with FP32 per-token multipliers and FP32 V1024
  chunk means; codes are transposed on NVIDIA and packed WMMA tiles on RDNA4.

Q/K scales use the granularity the target's attention kernels read: per-thread
groups stored as one scale per Q row and K key on NVIDIA (SM89/SM120), and Q32
and K64 group scales on RDNA4. Dispatch selects the granularity for the device;
the K producer op takes it as `qk_quantization` (`per_warp` or `per_thread`),
and the attention boundary reads it from the scale shapes.

The surviving dense custom ops are `convrot_int8_piper_project_key`,
`convrot_int8_piper_project_value`, `convrot_int8_piper_projected_query_attention_output`,
and `convrot_int8_piper_projected_query_attention_residual_add_` in the
`piper_kernels` namespace (with sparse counterparts under `convrot_int8_sparse_piper_*`).
Validation reads host metadata only. Fake execution allocates outputs without
hardware selection or tensor-content checks; see the
[validation contract](../../../../../docs/development.md#validation-contract).

## Shared ownership and bounded storage

Dense and sparse paths share projection storage validation, RMSNorm/RoPE tiles
([`_tiles.py`](_tiles.py)), output projection (`_projected/convrot/_output.py`),
and the attention-to-output pipeline (`_projected/_pipeline.py`); bounded dense output
windows live in [`int8_piper/dispatch.py`](int8_piper/dispatch.py) and dense V1024 chunk-mean
projection helpers live in [`int8_piper/_launch.py`](int8_piper/_launch.py) and
[`int8_piper/kernels.py`](int8_piper/kernels.py).
Dense K shares `_piper.dispatch.prepare_chunk_centered_key` directly
(dispatching RDNA4 `per_warp` Gluon launches to
`_kernels.piper._amd.quantization.launch_prepare_key_k1024`).
Dense V's per-token quantization and `V1024` chunk means remain distinct from
sparse V's `K64` tile scales and `K64` means.
Typed backend methods operate on caller-owned buffers; target launch choices
live in separate NVIDIA/RDNA4 modules. On NVIDIA, D128 projections run Gluon kernels
built from shared [fragments](_nvidia/_fragments.py) using
`cp.async` copies on SM8x and TMA loads on SM120, with declarative JSON-backed
[tuning](int8_piper/_nvidia/tuning.py). On AMD RDNA4, aligned
D64/D128 Q/K/V projections (and Q32-scale Q) run Gluon kernels built from shared
4x2 wave32 [fragments](_amd/_fragments.py) and declarative JSON-backed
[tuning](int8_piper/_amd/tuning.py), falling back to shared Triton
launchers otherwise. [`int8_piper/dispatch.py`](int8_piper/dispatch.py) provides optional selection
for eligibility checks and required selection for validated execution.

K/V remain global. Q uses one reusable buffer with global RoPE positions and
causal coordinates. When output width is at least merged attention width,
chunks can occupy unwritten final-output rows. The ConvRot projector reads a
batch's entire attention chunk into separate INT8 preparation storage before
overwriting those rows. Any other projector must read the entire chunk before
writing into it. Narrower outputs retain up to two attention buffers.

Dense output fusion uses an 8192-row cap, shared with sparse Piper. Dense
[`int8_piper/dispatch.py`](int8_piper/dispatch.py) balances 128-aligned windows under the cap and
can reduce SM120 non-causal scheduling waves using target occupancy metadata.
Causal execution and other targets use balanced windows; sparse uses fixed
windows. `chunk_rows` on `projected_attention` overrides the cap.
Scheduling does not dispatch on model identity or benchmark sequence ranges.

Output, prepared input, and K/V remain full-sized. Only Q and output-preparation
scratch are window-bounded; K preparation still requires a global BF16 temporary
and compact FP32 statistics. Reduced scratch does not guarantee lower peak
allocation or faster execution; measure the complete pipeline, including output
storage and workspace, with the
[pipeline benchmark](../../../../../benchmarks/README.md#run-the-suite).

## In-place residual adds and head slicing

When `projected_attention` receives `residual` and `out=residual`, the dense path calls
`convrot_int8_piper_projected_query_attention_residual_add_`, which uses `base`'s dtype
as the output dtype and adds `gate[gate_indices] * projection` into `base` without
allocating a full-size output. Sparse Piper's projected-Q output does the same with its
counterpart, `convrot_int8_sparse_piper_projected_query_attention_residual_add_`.

Residual rows hold live data, so attention windows never borrow them: attention
uses its separate window buffers (two when several windows overlap projection).
The linear backend owns the residual addition: a native GEMM epilogue adds the
projection directly into the residual, while the fallback first writes a bounded
projection scratch window. Each add rounds `base` once per window row;
see [`LinearBackend.linear_prepared_residual`](../../../ops/_linear/convrot/int8/dispatch.py)
and the [SM120 TMA residual epilogue](../../../ops/_linear/convrot/int8/_nvidia/kernels/gluon_tma.py)
for numerical and backend details.

When `head_slices > 1`, `projected_attention` invokes K projection, V projection, and
the output/residual-add kernel sequentially per slice on head-sliced weights (splitting
coarse gate weights alongside K/V on sparse blocks). Dense slices double their window
cap so attention launches keep their unsliced size; sparse keep budgets are rounded
across all heads so each slice keeps its exact share of the whole profile's budget.
