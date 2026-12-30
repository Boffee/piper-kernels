# Benchmarks

Use the [shared suite](benchmark.py) to compare operators across accelerators or
revisions. Cases have fixed shapes, input recipes, and mathematical options.
Hardware chooses the implementation, never a smaller workload. Synthetic
operator measurements do not establish full-model speed or checkpoint quality.

Run from the repository root using the environment for the accelerator under
test; see [CUDA and ROCm setup](../docs/environments.md).
For an external environment, replace `uv run python` with
`PYTHONPATH=src /path/to/env/bin/python`.

## Run the suite

```shell
# Inspect cases without initializing an accelerator.
uv run python benchmarks/benchmark.py --list

# Exercise every family with small diagnostic workloads.
uv run python benchmarks/benchmark.py --case '*small*' --json artifacts/small.json

# Compare fixed production-shaped attention workloads.
uv run python benchmarks/benchmark.py --family attention --json artifacts/attention.json

# Run the entire standard suite.
uv run python benchmarks/benchmark.py --jsonl artifacts/operators.jsonl

# Cold-DRAM continuous-batching decode/verify microbenchmarks (B=1..96).
uv run python benchmarks/bench_batched_decode.py --cudagraph
```

`--case` accepts an identity or a quoted shell-style pattern. Repeat `--case`,
`--family`, or `--provider` to select a subset. The default suite includes both
endpoints of each production workload. Small and ragged diagnostics require
explicit selection; they are not substitutes for production measurements.
Use `--help` for controls. CUDA and ROCm both use PyTorch's `cuda` device name;
`--device cpu` is available for explicit reference checks.

## Workloads

The [typed catalog](lib/cases.py) is the authoritative case definition. Shapes
are rounded latent-space anchors informed by video, image, and decoder models:

| Workload | Approximate output range | Transformer tokens, low → high |
|---|---|---:|
| Video | 0.5 MP / 5 seconds → 1 MP / 15 seconds, at 24 FPS | 20,480 → 110,592 |
| Image | 768×768 → 2048×2048 | 2,816 → 16,896 |
| Decoder chunk | Chunk-sized work at the video spatial endpoints | 10,240 → 20,480 |

Video anchors use H3-like latent grids (32 output pixels per transformer token
axis and chunked temporal mapping), rounded with conditioning overhead. Image
anchors use a 16-pixel latent grid plus 512 conditioning tokens, informed by
Krea2/Qwen Image-like workloads. These are approximate workloads, not model
executions or exact prompt lengths. Longer videos increase decoder chunk count,
not the size of every decoder invocation. No model checkout is required to run.

Dense and sparse attention, linear, FFN, Conv3D, and projection/attention
pipelines use the matching catalog dimensions. Sparse keep ratios, GQA head
counts, GELU versus SwiGLU, and convolution normalization are explicit cases.
An optimization must execute the same operation as its comparison baseline.

Input tensors are generated on the CPU with a fixed recipe and transferred to
the selected device, so a seed does not depend on vendor RNG behavior. Weight
formats start from the same unquantized weights. Quantization formats are explicit
provider variants, accompanied by quality measurements.

Changing a case's meaning requires a catalog revision. Custom shape experiments
belong in diagnostics or tuning; do not change a standard case for one device.

## Measurements and outcomes

The primary measurement is the **complete warmed operator or pipeline** using
synchronized wall time. It includes host dispatch, output allocation, and all
required per-call activation preparation. Input creation, weight packing,
compilation, and correctness checks are outside timing. The common protocol
uses warm caches, a 100 ms warmup and a 500 ms measurement window; overrides are
recorded. Reports contain the median, p20, p80, and sample count.

Each requested implementation produces an outcome:

- `ok`: output shape, dtype, finiteness, and numerical checks passed; latency is reported.
- `unsupported`: the implementation cannot execute this case on this device.
- `oom`: setup, validation, or measurement exceeded available memory; the stage
  is recorded and the workload is unchanged.
- `failed`: an unexpected error or failed correctness check. The command exits
  unsuccessfully; this is not a skipped measurement.

Native support follows the library. Unsupported providers remain visible
instead of being replaced by portable execution under their name.

Quality checks cover complete outputs for nonfinite values and deterministic
samples for numerical error. Attention samples retain the full key/value
context. Records identify the reference, coverage, tolerance, and any additional
comparison. Error against original floating weights includes quantization loss;
agreement with a matching quantized reference measures implementation correctness.
Pipeline comparisons verify the fused `projected_attention` path and compare
it with the same materialized operation.

Peak extra device allocation includes outputs and workspace, excluding resident
inputs and weights; compilation and validation allocations are excluded. It is
PyTorch allocator memory, not total process or device memory.

Results use the `operator_suite` record type and carry schema/catalog versions,
case identity, full workload, provider configuration, measurement protocol,
quality, outcome, and hardware/software/Git metadata. `--json` and `--jsonl`
save progress after every implementation. Nonfinite scalar metrics such as
infinite SQNR serialize as `null`; inspect the associated error/count fields.

Compare matching case revisions, providers, scopes, and protocols. Confirm a
promising result with repeated fresh-process runs on an otherwise idle device.
Record clock/power settings and validate each architecture independently.

## Offline tuning

Offline GPU schedule tuning lives in the Model C autotuner under
[scripts/autotune/](../scripts/autotune/) (covering dense Piper Attention, ConvRot
INT8, Trellis linear/KV, MoE, and supporting operators across NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`) and
AMD RDNA4):

```shell
# Inspect search spaces on CPU without touching an accelerator.
uv run python -m scripts.autotune piper_attention --describe

# Run a coarse/fine tournament on the active GPU and inspect candidate wins.
uv run python -m scripts.autotune piper_attention --json artifacts/piper-attention-tuning.json
```

Candidate legality, spill checks, and numerical parity gates keep searches explicit;
unexpected failures propagate. Passing `--write` updates the target architecture's
declarative `tuning.json` table in place after full invariant validation; default runs
never modify production policy or enable runtime autotuning. Use nearby shapes when
judging a policy change; see
[performance tuning](../docs/development.md#accelerator-testing--tuning-gotchas).

The [ROCm workflow](../.github/workflows/rocm.yml) runs the same small cases and
saves their records on a provisioned RDNA4 runner. It requires the environment
described in [environments](../docs/environments.md); the workflow alone is not hardware evidence.

Add a workload to the catalog and its operation adapter, reusing the common
input, provider, quality, and reporting utilities in `lib/`. Avoid adding
standalone performance runners for a model or accelerator.
