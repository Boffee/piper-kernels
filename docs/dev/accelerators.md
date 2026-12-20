# Accelerators & Performance Tuning

[Development Hub](../development.md) · [Writing Operators](writing-ops.md) · [Benchmarks](../../benchmarks/README.md)

Open this guide when splitting NVIDIA vs. AMD code, adding a new GPU target, or tuning
kernel performance.

## Supported targets

Canonical consumer targets are defined in `piper_kernels._triton.targets` and documented in
[README — Supported accelerators](../../README.md#supported-accelerators). Do not add legacy
fallbacks for older GPUs (`sm75`, `gfx9xx`, `gfx11xx`), do not wildcard unlisted chips
(`sm87`, `sm122`), and do not advertise datacenter `sm90`/`sm100` support.

## The golden rule: share orchestration, split perf-critical compute

Peak kernel performance diverges across GPU architectures (NVIDIA `sm80`/`sm86`/`sm89`
async-copy vs. `sm120`/`sm121` TMA vs. AMD RDNA4 WMMA/LDS). Keep **host orchestration
shared** so edge-case, shape, and aliasing fixes land once for every GPU, and **split
compute and tuning per accelerator** so kernels stay fast and readable without
`if nvidia: ... else: ...` tangles:

| Always shared (write once) | Split per accelerator (`_nvidia/` & `_amd/`) |
|---|---|
| Public API & `custom_op` (`ops.py`) | **Vendor entry point (`backend.py`)** — single front door imported by `dispatch.py`; pure CPU 1-shot planner binding `tuning.py` into `contracts.py` `*Plan` objects (exports `BACKEND`, `make_backend(arch=None)`, and `[Nvidia\|Amd]*Backend`). |
| Boundary validation (`validation.py`) & vendor-neutral protocols (`contracts.py`) | **Tuning & schedules (`tuning.py` + `tuning.json`)** — strictly Triton/torch-free code-vs-data split. `tuning.py` owns typed `*Config`/`*Rule`/`*Tuning` dataclasses, `ARCH_TUNINGS`, `resolve_arch_tuning` (via `target.resolve_tuning`), and `validate_tuning` (physical/ABI/completeness invariants only); `tuning.json` holds per-GPU tables with `"inherits"` overrides and `"provenance"`. |
| Portable math spec (`reference.py`) | **Launchers (`launch.py`, optional)** — thin mechanical runner allocating vendor scratch, wrapping launches in `device_context`, and invoking `kernels/` (only when vendor scratchpads or launch ABIs diverge from `dispatch.py`). |
| Host chunking, scratch buffers & coarse vendor routing (`dispatch.py`) | **Compute kernels (`kernels/` + `kernels/isa.py`, optional)** — pure `@triton.jit` / `@gluon.jit` / inline PTX or AMDGCN helpers with zero `torch` or `device_context`. Simple memory-bound Triton loops whose algorithm is identical across vendors stay in one shared `kernels.py`/`kernels/` parameterized by vendor `tuning.py` `tl.constexpr` knobs. |

## Enforced vendor walls & 4-role contracts

Exact file allowlists, class suffixes, positive import matrices, `__all__` rules, and
`tuning.json` invariants are machine-enforced by
[`tests/architecture/`](../../tests/architecture/) (`test_archetypes.py`, `test_roles.py`,
`test_containment.py`, `test_kernel_naming.py`, `test_tuning.py`). The core invariants:

- **Single front door & no sideways vendor imports:** shared code enters `_nvidia/` or
  `_amd/` only through `backend.py` or Triton-free `tuning.py`/`tuning/`, and never imports
  another feature's `_nvidia/` or `_amd/`. Vendor `__init__.py` stays docstring-only so
  importing `tuning` never loads Triton or GPU kernels.
- **No architecture predicates in shared code or non-tuning 4-role files:** keep hardware
  capability predicates (`is_known_architecture`, `resolve_tuning`, `supports_tma`,
  `supports_pdl`, `max_shared_mem_bytes`) inside `_nvidia/`, `_amd/`, and Layer 0
  `_triton/` repo-wide, and **strictly inside `tuning.py`/`tuning/`** for 4-role features
  (forbidden in `backend.py`, `launch.py`, and `kernels/`). Shared `dispatch.py` performs
  coarse vendor routing (`is_nvidia_cuda`, `is_amd_hip`, `is_supported`) only.
- **Zero-crossing role walls:** `tuning.py` is torch/Triton-free; `backend.py` has no `@jit`,
  `device_context`, runtime torch/Triton, or `# pyright:`/`# type: ignore` silences;
  `launch.py` has no `@jit`, `tuning`/`backend` imports, `PLR0913`/`PLR0917` `# noqa`
  suppressions, or `*_kernel` re-exports in `__all__`; `kernels/` has no `torch`,
  `device_context`, `tuning`, `backend`, or `launch` imports (no mixed host+JIT files).
- **Contract-owned stage vocabulary:** `contracts.py` owns `SHARED_STAGES` for cross-vendor
  stages; each vendor's `tuning.py` declares disjoint `VENDOR_STAGES` for single-vendor
  knobs. Name stages by compute role (`gemv`, `gemm`, `frozen`, `tail`), not compiler
  dialect.
- **Zero-cost cross-feature fusion:** promote shared `@triton.jit` / `@gluon.jit` device
  helpers into Layer 0 (`_triton/`, `_residual/`, `_input_activations/`, etc.) for zero
  runtime overhead. Keep L0 `@jit` modules 100% pure GPU compute and put vendor-specific L0
  helpers under `_triton/_nvidia/` and `_triton/_amd/`.

## Offline autotuning

Offline GPU schedule tuning lives in the Model C two-phase harness under
[`scripts/autotune/`](../../scripts/autotune/) (see
[Benchmarks — Offline tuning](../../benchmarks/README.md#offline-tuning) and
`uv run python -m scripts.autotune --help` for CLI workflows):

- Register stages with `register_stage(StageDefinition(...))`, separating pure-CPU search
  definitions (`shapes`, declarative `space`, `prod_cfg`, rule/patch builders) from lazy GPU
  `prepare(dev, target) -> StageHarness` runners.
- Physical/ABI legality is filtered automatically through `validate_tuning` (catching
  `ValueError` only); heuristic pruning uses explicit `Guard(reason, predicate)` entries.
- Multi-stage or vendor-divergent ops mirror `src/` as
  `scripts/autotune/<op>/{__init__.py, _harness.py, amd.py, nvidia.py}` with strict
  `amd.py`/`nvidia.py` isolation; single-stage shared-config ops use flat
  `scripts/autotune/<op>.py`.
- CPU CI exhaustively validates search spaces, lossless round-tripping, distinct planned
  execution signatures, and 100% writable stage coverage across every GPU in `ARCH_TUNINGS`
  (`tests/test_autotune_engine.py`, `tests/autotune/`, `tests/architecture/`).

## Target detection & safety

- Select backends via `AcceleratorTarget` from `piper_kernels._triton.targets`—never raw
  `torch.cuda.get_device_capability()` alone (AMD RX 9070 XT reports CUDA `(12, 0)`).
  Gate hardware features on explicit `AcceleratorTarget` capability properties
  (`supports_tma`, `supports_pdl`, `max_shared_mem_bytes`) and chip-exact helpers/flags
  (`gfx1201_int8_accumulator_seed`, or per-arch `tuning.json` `use_int8_accumulator_seed`
  with `int8_accumulator_seed_for_width`) rather than family wildcards.
- Wrap every native Triton/Gluon launch and `TensorDescriptor` call in `device_context`.
- Fail fast with `ValueError` on CPU or unsupported GPUs before mutating caller storage.

## Performance tuning

- Use real workload shapes as anchors, base dispatch on general hardware and workload
  properties verified across nearby shapes, and validate on-device speed and quality with
  the [benchmark guide](../../benchmarks/README.md) rather than compile coverage alone.
- During kernel prototyping, batch multiple candidate variants into one script on a single
  anchor workload, and inspect generated IR/ISA (vector loads/stores, VGPRs, scratch
  spills, LDS) on a small canary set before sweeping.
- For any performance PR, measure before and after on the same workload and hardware, and
  confirm output quality against `reference.py`.
