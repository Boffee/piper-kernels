# Accelerators & Performance Tuning

[Development Hub](../development.md) · [Writing Operators](writing-ops.md) · [Benchmarks](../../benchmarks/README.md)

Open this guide when splitting NVIDIA vs. AMD code, adding a new GPU target, or tuning
kernel performance.

## Supported targets

See [README — Supported accelerators](../../README.md#supported-accelerators). Kernels target
consumer GPUs: **NVIDIA SM8x/SM12x** and **AMD RDNA4 (`gfx1200`, `gfx1201`)** on Linux and
64-bit Windows. Do not add legacy fallbacks for older GPUs (`sm75`, `gfx9xx`, `gfx11xx`) and
do not advertise datacenter SM90/SM100 support.

## The golden rule: share orchestration, split perf-critical compute

Peak kernel performance almost always diverges across GPU architectures (NVIDIA SM8x
async-copy vs. SM12x TMA vs. AMD RDNA4 WMMA/LDS). The clean split is **shared host
control plane, per-accelerator compute & tuning**:

| Always shared (write once) | Split per accelerator (`_nvidia/` & `_amd/`) |
|---|---|
| Public API & `custom_op` (`ops.py`) | **Vendor entry point (`backend.py`)** — single front door that `dispatch.py` imports; binds tuning + kernels into vendor-neutral stage launchers (may delegate to smaller internal files/subpackages). |
| Boundary validation (`validation.py`) & vendor-neutral protocols (`contracts.py`) | **Tuning & schedules (`tuning.py`, legacy `policy.py`)** — always separate per vendor and strictly Triton-free (enforced by `tests/test_architecture.py`). |
| Portable math spec (`reference.py`) | **Raw hardware primitives (`isa.py`)** — inline PTX / AMDGCN, bit-packing, LDS/barrier helpers. |
| Host chunking, scratch buffers & coarse vendor routing (`dispatch.py`, legacy `driver.py`/`triton.py`) | **Perf-critical compute kernels** (`gluon_tma.py`, `gluon_async_copy.py`, `gemv_w8a8.py`, `attention.py`) — split cleanly by vendor (or GPU generation) whenever memory pipelines, MMA instructions, or register layouts diverge. *(Exception)* Simple, memory-bound Triton loops whose algorithm is genuinely identical across NVIDIA and AMD stay in one shared `kernels/` file parameterized by vendor `tuning.py` knobs (`tl.constexpr`). |

- **Why this matters:** Edge-case, shape, and aliasing fixes land once for every GPU in the
  shared orchestration layer, while NVIDIA and AMD kernels stay clean, fast, and readable
  without tangles of `if nvidia: ... else: ...` branches.
- **Enforced vendor walls (`tests/test_architecture.py`):**
  1. **No architecture predicates in shared code:** keep `is_sm12x`, `is_cuda_capability`,
     `cuda_capability*`, `is_hip_architecture`, `supports_pdl`, etc. inside `_nvidia/`,
     `_amd/`, and Layer 0 `_triton/`. Shared `dispatch.py` does coarse vendor routing only.
  2. **Single front door into `_nvidia/` and `_amd/`:** shared code may only enter a vendor
     folder through `backend.py`, `__init__.py`, or Triton-free `tuning.py` (legacy
     `policy.py`)—never reaching directly into internal kernel or `isa.py` modules.
  3. **No sideways vendor imports:** never import another feature's `_nvidia/` or `_amd/`
     folder, and never import `triton` inside `tuning.py`/`policy.py`.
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
