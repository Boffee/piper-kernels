# Piper Kernels

Quantized attention, linear, and convolution operators for PyTorch inference.
Piper Kernels combines compact weight formats and GPU kernels with direct fused
operators (`projected_attention`, `ffn`, `linear_projections`, `conv3d`) that
avoid intermediate tensors and repeated preparation.
Portable PyTorch references define the corresponding numerical operations.

Use the operators directly or install quantized weights in PyTorch modules.
Applications own model loading, checkpoint naming, and device placement;
[Piper Offload](https://github.com/Boffee/piper-offload) uses these weight formats
for its model runtime.

## Supported accelerators

- **Inference** (all operators, attention, MoE, Conv3D, recurrent/norms):
  **NVIDIA** (`sm80`, `sm86`, `sm89`, `sm120`, `sm121`) and
  **AMD RDNA4** (`gfx1200`, `gfx1201`) on **Linux** and **64-bit Windows**.
  Single-node collectives (`piper_kernels.collectives`) are supported on **Linux**
  across those same GPUs.
- **Checkpoint quantization (`from_hp`):**
  - `ConvRotInt8Tensor.from_hp`: NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`), AMD RDNA4 (`gfx1200`/`gfx1201`), or CPU.
  - `ConvRotTrellisTensor.from_hp`: **NVIDIA** (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`,
    `>= 64 KiB` opt-in shared memory). Checkpoints encoded on NVIDIA run natively on
    both NVIDIA and AMD RDNA4.

CPU and other GPUs are unsupported for quantized compute operators and raise `ValueError`
before mutating caller-owned outputs, KV pools, or state. Hardware validation covers
NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`) on Linux and Windows and AMD RX 9070 XT (`gfx1201`) on Linux; see
[environments](docs/environments.md) for CUDA/ROCm setup details.

## Installation

Requires Python 3.14 or newer, PyTorch 2.15 or newer, and Triton 3.9.

```bash
pip install piper-kernels
```

The package includes all quantized weight formats (ConvRot INT8 and ConvRot Trellis)
and requires Triton unconditionally:

- **Linux:** install the CUDA or ROCm PyTorch build and its matching Triton 3.9
  package first (`triton` on CUDA or `pytorch-triton-rocm` on ROCm).
- **64-bit Windows:** `pip install piper-kernels` installs Triton 3.9 automatically
  through [`triton-windows`](https://github.com/triton-lang/triton-windows).
  Execution needs Windows 10 or 11, a supported GPU with a current driver, and
  the Visual C++ Redistributable for Visual Studio 2015–2022. For NVIDIA,
  `triton-windows` bundles the CUDA toolchain and TinyCC; no separate CUDA toolkit
  or Visual Studio installation is needed. For AMD, use
  [TheRock's ROCm PyTorch build](https://github.com/ROCm/TheRock/blob/main/RELEASES.md)
  and its matching GPU device packages; see
  [AMD validation coverage](docs/environments.md#rocm).

Quantized compute operators (`piper_kernels.attention`, `piper_kernels.ops`,
in-place weight updates), GPU-driven Triton collectives
(`piper_kernels.collectives`), and GPU-driven fixed-slot caches
(`piper_kernels.cache`) require a [supported GPU](#supported-accelerators)
and raise `ValueError` on CPU or unsupported GPUs before mutating caller-owned
outputs, KV pools, or state. Top-level `piper_kernels` exports the five canonical domain
namespaces (`attention`, `cache`, `collectives`, `ops`, `weights`, with `weights.trellis`
under `weights`); import operators, containers, and types directly from their owning domain. CPU
support is retained for weight storage/offload (`ConvRotInt8Tensor.from_hp`,
`from_quantized`, `from_storage`, `as_storage`, `dequantize`, sharding,
row-slice planning, pinning), `TrellisKVPagePool` / `trellis_kv_storage_specs`
host staging, `slot_directory_storage_specs` / `host_mailbox_specs` layout queries,
`merge_attention_lse`, `sparse_piper_coarse_residual`, row-only
quantized `F.embedding` lookups (including `mmap` host tables), plain unquantized
`torch.Tensor` linear/FFN/Conv3D calls, and `meta`/`FakeTensorMode` tracing.

## Quick start

This runs dense Piper Attention on a supported GPU (NVIDIA `sm80`/`sm86`/`sm89`/`sm120`/`sm121` or AMD
RDNA4). Inputs use `[batch, sequence, heads, head_dim]` layout:

```python
import torch
from piper_kernels.attention import piper_attention

device = "cuda"
query, key, value = (
    torch.randn(1, 128, 2, 64, device=device, dtype=torch.bfloat16) for _ in range(3)
)

with torch.inference_mode():
    output = piper_attention(query, key, value, is_causal=False)

print(output.shape)  # torch.Size([1, 128, 2, 64])
```

Quantized attention approximates floating-point attention, and fused
projection/attention operators can change rounding. CPU and unsupported GPUs
raise `ValueError` (`meta` and CUDA `FakeTensorMode` shape tracing remain
supported). Measure numerical quality and full-operator latency on your
workload; see [attention](docs/attention.md) for input and backend support.

## Guides

| Task | Read |
|---|---|
| Choose and use dense, KV-decode, or sparse Piper attention | [Attention](docs/attention.md) |
| Construct, load, run, update, or shard quantized weights; run fused operators | [Weights and quantized operators](docs/weights.md) |
| Offload MoE experts or paged KV blocks between pinned host RAM and VRAM | [GPU slot caches](docs/cache.md) |
| Understand implementation boundaries, extend kernels, or run checks | [Development](docs/development.md) |
| Set up CUDA/ROCm environments, caches, and regressions | [Environments](docs/environments.md) |
| Measure performance and quality, tune, or inspect generated kernels | [Benchmarks](benchmarks/README.md) |

These docs describe the checked-out revision. Use the matching Git tag for an
installed release. [AGENTS.md](AGENTS.md) gives repository instructions for coding agents;
[VERSIONING.md](VERSIONING.md) covers compatibility and releases, and
[CHANGELOG.md](CHANGELOG.md) records changes between releases.

Licensed under the [Apache License, Version 2.0](LICENSE).
