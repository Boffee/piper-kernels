# Piper Kernels

Quantized attention, linear, MoE, convolution, recurrent, sampling, cache, and single-node
collective operators for PyTorch inference. Direct fused operators (`projected_attention`,
`ffn`, `linear_projections`, `conv3d`, `moe_ffn`) avoid intermediate tensors and Inductor FX
passes; portable PyTorch references (`reference.py`) define numerical parity oracles.

Applications own model loading, checkpoint naming, and device placement;
[Piper Loader](https://github.com/Boffee/piper-loader) and
[Piper Engine](https://github.com/Boffee/piper-engine) build on these operators and weight
formats.

## Supported accelerators

- **Inference** (all operators, attention, MoE, Conv3D, recurrent/norms, slot caches):
  **NVIDIA** (`sm80`, `sm86`, `sm89`, `sm120`, `sm121`) and **AMD RDNA4** (`gfx1200`,
  `gfx1201`) on **Linux** and **64-bit Windows**. Single-node collectives
  (`piper_kernels.collectives`) support **Linux** on those same GPUs.
- **Checkpoint quantization (`from_hp`):**
  - `ConvRotInt8Tensor.from_hp`: supported NVIDIA or AMD RDNA4 GPUs, or CPU.
  - `ConvRotTrellisTensor.from_hp`: **NVIDIA** (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`,
    `>= 64 KiB` opt-in shared memory). Checkpoints encoded on NVIDIA run natively on both
    NVIDIA and AMD RDNA4.

CPU and other GPUs are unsupported for GPU compute operators and raise `ValueError` before
mutating caller-owned outputs, KV pools, or state. CPU remains supported for weight
storage/offload (`ConvRotInt8Tensor.from_hp`, `from_quantized`, `from_storage`, `as_storage`,
`dequantize`, sharding, slice/concat planning, pinning, row-only `F.embedding` including
`mmap`), CPU host staging (`TrellisKVPagePool`, `SparseIndexerKeyCache`), layout spec queries
(`slot_directory_storage_specs`, `host_mailbox_specs`), `merge_attention_lse`,
`sparse_piper_coarse_residual`, plain unquantized `torch.Tensor` linear/FFN/Conv3D, and
`meta`/`FakeTensorMode` tracing. Hardware validation covers NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`) on Linux/Windows and AMD RX 9070 XT
(`gfx1201`) on Linux; see [environments](docs/environments.md).

## Installation

Requires Python 3.14+, PyTorch 2.15+, and Triton 3.9:

```bash
pip install piper-kernels
```

- **Linux:** install the CUDA or ROCm PyTorch build and matching Triton 3.9 first (`triton` on
  CUDA or `pytorch-triton-rocm` on ROCm).
- **64-bit Windows:** `pip install piper-kernels` installs Triton 3.9 via
  [`triton-windows`](https://github.com/triton-lang/triton-windows) (requires Windows 10/11, a
  current GPU driver, and the Visual C++ 2015–2022 Redistributable; NVIDIA needs no separate
  CUDA toolkit or Visual Studio). For AMD, use
  [TheRock's ROCm PyTorch build](https://github.com/ROCm/TheRock/blob/main/RELEASES.md); see
  [AMD validation coverage](docs/environments.md#rocm).

Top-level `piper_kernels` exports the five domain namespaces (`attention`, `cache`,
`collectives`, `ops`, `weights`, with `weights.trellis` under `weights`). Import operators and
types directly from their owning domain.

## Quick start

Dense Piper Attention on a supported GPU (`[batch, sequence, heads, head_dim]`):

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

Quantized operators approximate floating-point math, and fused paths can change rounding;
measure numerical quality and end-to-end latency on your workload.

## Guides & references

| Need | Read |
|---|---|
| Public API signatures & `custom_op` schemas | [tests/public_api_snapshot.txt](tests/public_api_snapshot.txt) (detailed contracts live in module & operator docstrings) |
| Offload slot caches & `HostMailbox` wire protocol | [GPU slot caches](docs/cache.md) |
| Trellis v4 packed weight wire format & encoder | [Trellis v4 spec](src/piper_kernels/weights/trellis/README.md) |
| Generated layer DAG, features, `custom_op`s & ratchets | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Templates, validation contract, gotchas & checks | [Development](docs/development.md) |
| CUDA / ROCm environments, caches & regressions | [Environments](docs/environments.md) |
| Benchmarks & offline autotuning | [Benchmarks](benchmarks/README.md) |
| Agent rules, release policy & history | [AGENTS.md](AGENTS.md) · [VERSIONING.md](VERSIONING.md) · [CHANGELOG.md](CHANGELOG.md) |

Licensed under the [Apache License, Version 2.0](LICENSE).
