# Accelerators & Performance Tuning

[Development Hub](../development.md) · [Writing Operators](writing-ops.md) · [Benchmarks](../../benchmarks/README.md)

Open this guide when splitting NVIDIA vs. AMD code, adding a new GPU target, or tuning
kernel performance.

## Supported targets

See [README — Supported accelerators](../../README.md#supported-accelerators) for the
operator-by-operator matrix. Kernels target consumer GPUs: **NVIDIA SM8x/SM12x** and
**AMD RDNA4 (`gfx1200`, `gfx1201`)** on Linux and 64-bit Windows. Do not add legacy fallbacks
for pre-SM80 CUDA (`sm75`) or pre-RDNA4 AMD (`gfx9xx`, `gfx11xx`), and do not advertise
datacenter SM90/SM100 support (though keeping `SM80+` where free is fine).

## The golden rule: share orchestration, split perf-critical compute

Peak kernel performance almost always diverges across GPU architectures (NVIDIA SM8x
async-copy vs. SM120 TMA vs. AMD RDNA4 WMMA/LDS). The clean split is **shared host
control plane, per-accelerator compute & tuning**:

| Always shared (write once) | Split per accelerator (`_nvidia/` & `_amd/`) |
|---|---|
| Public API & `custom_op` (`ops.py`) | **Tuning & schedules (`policy.py`)** — always separate per vendor and importable without Triton (`select_execution_plan` / `default_execution_plan`). |
| Boundary validation (`validation.py`) | **Raw hardware primitives (`isa.py`)** — inline PTX / AMDGCN, bit-packing, LDS/barrier helpers. |
| Portable math spec (`reference.py`) | **Perf-critical compute kernels** (`gluon_tma.py`, `gluon_async_copy.py`, `gemv_w8a8.py`, `attention.py`) — split cleanly by vendor (or GPU generation) whenever memory pipelines, MMA instructions, or register layouts diverge. |
| Host chunking, scratch buffers & target routing (`driver.py`) | *(Exception)* Simple, memory-bound Triton loops whose algorithm is genuinely identical across NVIDIA and AMD (e.g., norms, pointwise ops) stay in one shared `kernels/` file parameterized by vendor `policy.py` knobs (`tl.constexpr`). |

- **Why this matters:** Edge-case, shape, and aliasing fixes land once for every GPU in the
  shared orchestration layer, while NVIDIA and AMD kernels stay clean, fast, and readable
  without tangles of `if nvidia: ... else: ...` branches.
- **No sideways vendor imports:** Never import another feature's `_nvidia/` or `_amd/`
  folder (blocked by `tests/test_architecture.py`).
- **Zero-cost cross-feature fusion:** When two features need the same `@triton.jit` or
  `@gluon.jit` device helper for fusion speed, promote that helper into a Layer 0 shared
  toolbox module (`_triton/`, `_residual/`, `_input_activations/`, etc.). Triton compiles
  it into the exact same GPU machine code with zero runtime overhead.

## Target detection & safety

- Select backends via `AcceleratorTarget` from `piper_kernels._triton.targets`—never raw
  `torch.cuda.get_device_capability()` alone (AMD ROCm RX 9070 XT reports CUDA `(12, 0)`).
- Wrap every native Triton/Gluon launch and `TensorDescriptor` call in `device_context`
  (enforced by `tests/test_architecture.py`).
- Fail fast with `ValueError` on unsupported GPUs before mutating caller storage.

## Performance tuning

- Use real workload shapes as anchors, base dispatch on general hardware and workload
  properties verified across nearby shapes, and validate on-device speed and quality with
  the [benchmark guide](../../benchmarks/README.md) rather than compile coverage alone.
- During kernel prototyping, batch multiple candidate variants into one script on a single
  anchor workload, and inspect generated IR/ISA (vector loads/stores, VGPRs, scratch
  spills, LDS) on a small canary set before sweeping.
- For any performance PR, measure before and after on the same workload and hardware, and
  confirm output quality against `reference.py`.
