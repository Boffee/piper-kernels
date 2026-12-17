# ConvRot INT8 projection fusion internals

For public usage, see [projected attention](../../../../../docs/attention.md#projected-attention).
`piper_kernels.projected_attention` dispatches eligible `ConvRotInt8Tensor` blocks directly
to the unified K64 fused projection and bounded attention-to-output kernels in
[`int8_sparse_piper/`](int8_sparse_piper/): Q/K/V projection, per-head RMSNorm, split-half
RoPE, signed-Hadamard smoothing, INT8 Q/K/V quantization, bounded query-window attention
(dense, causal, sliding-window, cross-attention, or block-sparse), ConvRot INT8 output
projection, and optional in-place gated residual addition.

## Numerical and storage contract

Supported blocks cover FP16/BF16, D64/D128, MHA/GQA (dense and sparse), ragged sequences,
short sequences (`S >= 1` for dense), causal and sliding-window dense attention, rectangular
non-causal cross-attention, and block-sparse routing with optional coarse residuals.
Projection backends target NVIDIA `sm80`/`sm86`/`sm89`/`sm120`/`sm121` and AMD RDNA4
(`gfx1200`/`gfx1201`). RMSNorm can be affine or non-affine; RoPE can cover part or all of
a head; projections may have bias. Output preparation supports dynamic per-token or
supplied static scales.

Projection, RMSNorm, RoPE, K64 tile centering, and V64 tile centering all execute in single
fused FP32 passes without sequence-wide reductions or intermediate BF16 K scratch:

- Q: contiguous Q64-padded INT8 storage and per-token FP32 scales (`[B, H, S_pad]`)
  incorporating the softmax scale and `log2(e)`, plus optional FP32 Q64 routing summaries
  when `emit_summaries=True` (omitted in dense mode).
- K: K64-padded INT8 storage, per-token FP32 scales (`[B, H, S_pad]`), 2-term residual INT8
  K64 rotated centers (`[B, H, T, 2, D]`) and FP32 center scales (`[B, H, T, 2]`), plus
  optional FP32 K64 routing summaries when `emit_summaries=True` (omitted in dense mode).
- V: explicit 5-D tile-packed `[B, H, S_pad // 64, D, 64]` INT8 storage with FP32
  per-token multipliers and BF16 V64 tile means; the inner 64-token lane is linear on
  NVIDIA and bit3<->bit4 WMMA-swizzled on RDNA4.

Both dense and sparse ConvRot INT8 `projected_attention` execute through the same four
custom ops in the `piper_kernels` namespace:

- `convrot_int8_sparse_piper_project_key` (with `emit_summaries=False` for dense)
- `convrot_int8_sparse_piper_project_value`
- `convrot_int8_sparse_piper_projected_query_attention_output` (with `is_dense=True`,
  `is_causal`, `window_left`, `window_right` for dense)
- `convrot_int8_sparse_piper_projected_query_attention_residual_add_`

Validation reads host metadata only. Fake execution allocates outputs without hardware
selection or tensor-content checks; see the
[validation contract](../../../../../docs/development.md#validation-contract).

## Shared ownership and bounded storage

The unified K64 path uses shared projection storage validation, RMSNorm/RoPE tiles
([`_tiles.py`](_tiles.py)), output projection (`_projected/convrot/_output.py`), and the
attention-to-output pipeline (`_projected/_pipeline.py`). Typed backend methods operate on
caller-owned buffers; target launch choices live in separate NVIDIA/RDNA4 modules. On
NVIDIA, D128 projections run Gluon kernels built from shared
[fragments](_nvidia/_fragments.py) using `cp.async` copies on SM8x and TMA loads on SM120,
with declarative JSON-backed [tuning](int8_sparse_piper/_nvidia/tuning.py). On AMD RDNA4,
aligned D64/D128 Q/K/V projections run Gluon kernels built from shared 4x2 wave32
[fragments](_amd/_fragments.py) and declarative JSON-backed
[tuning](int8_sparse_piper/_amd/tuning.py), falling back to shared Triton launchers
otherwise. [`int8_sparse_piper/dispatch.py`](int8_sparse_piper/dispatch.py) provides
optional selection for eligibility checks and required selection for validated execution.

K/V remain global. Q is projected window-by-window with global RoPE positions and global
causal/window coordinates. When output width is at least merged attention width, chunks
can occupy unwritten final-output rows. The ConvRot projector reads a batch's entire
attention chunk into separate INT8 preparation storage before overwriting those rows. Any
other projector must read the entire chunk before writing into it. Narrower outputs retain
up to two attention buffers.

Output fusion uses an 8192-row cap (`chunk_rows` on `projected_attention` overrides it),
balancing windows under the workspace budget (128-aligned by default for dense to match
Gluon `block_m=128`, 64-aligned for sparse). Output, prepared input, and K/V remain
full-sized; only Q and output-preparation scratch are window-bounded. Measure the complete
pipeline, including output storage and workspace, with the
[pipeline benchmark](../../../../../benchmarks/README.md#run-the-suite).

## In-place residual adds and head slicing

When `projected_attention` receives `residual` and `out=residual`, both dense and sparse
paths call `convrot_int8_sparse_piper_projected_query_attention_residual_add_`, which uses
`base`'s dtype as the output dtype and adds `gate[gate_indices] * projection` into `base`
without allocating a full-size output.

Residual rows hold live data, so attention windows never borrow them: attention uses its
separate window buffers (two when several windows overlap projection). The linear backend
owns the residual addition: a native GEMM epilogue adds the projection directly into the
residual, while the fallback first writes a bounded projection scratch window. Each add
rounds `base` once per window row; see
[`LinearBackend.linear_prepared_residual`](../../../ops/_linear/convrot/int8/dispatch.py)
and the [SM120 TMA residual epilogue](../../../ops/_linear/convrot/int8/_nvidia/kernels/gemm_tma.py)
for numerical and backend details.

When `head_slices > 1`, `projected_attention` invokes K projection, V projection, and
the output/residual-add kernel sequentially per slice on head-sliced weights (splitting
coarse gate weights alongside K/V on sparse blocks). Dense slices multiply their window
cap by `head_slices` so attention launches keep their unsliced size; sparse keep budgets
are rounded across all heads so each slice keeps its exact share of the whole profile's
budget.
