# Accelerators & Performance Tuning

[Development Hub](../development.md) · [Writing Operators](writing-ops.md) · [Benchmarks](../../benchmarks/README.md)

Open this guide when splitting NVIDIA vs. AMD code, adding a new GPU target, or tuning
kernel performance.

## Supported targets

See [README — Supported accelerators](../../README.md#supported-accelerators). Kernels target
explicit canonical consumer GPU architectures defined in `piper_kernels._triton.targets`:
`SUPPORTED_NVIDIA_ARCHITECTURES = ("sm80", "sm86", "sm89", "sm120", "sm121")` and
`SUPPORTED_AMD_ARCHITECTURES = ("gfx1200", "gfx1201")` on Linux and 64-bit Windows. Do not add
legacy fallbacks for older GPUs (`sm75`, `gfx9xx`, `gfx11xx`), do not wildcard unlisted chips
(`sm87`, `sm122`), and do not advertise datacenter `sm90`/`sm100` support.

## The golden rule: share orchestration, split perf-critical compute

Peak kernel performance almost always diverges across GPU architectures (NVIDIA `sm80`/`sm86`/`sm89`
async-copy vs. `sm120`/`sm121` TMA vs. AMD `gfx1200`/`gfx1201` WMMA/LDS). The clean split is **shared host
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
  1. **No architecture predicates in shared code:** keep `AcceleratorTarget` hardware/capability
     predicates (`is_known_architecture`, `resolve_tuning`, `supports_tma`, `supports_pdl`,
     `supports_uint8_int8_mma`, `max_shared_mem_bytes`, and legacy `is_sm12x`/
     `is_cuda_capability`/`cuda_capability*`/`is_hip_architecture`) inside `_nvidia/`, `_amd/`,
     and Layer 0 `_triton/`. Shared `dispatch.py` does coarse vendor routing (`is_nvidia_cuda`,
     `is_amd_hip`, `is_supported`) only.
  2. **Single front door into `_nvidia/` and `_amd/`:** shared code may only enter a vendor
     folder through `backend.py`, `__init__.py`, or Triton-free `tuning.py` / `tuning/`
     (legacy `policy.py`)—never reaching directly into internal kernel or `isa.py` modules.
  3. **Four-role vendor layout & zero-crossing walls (all zero-allowlist in `tests/test_architecture.py`):**
     - `tuning.py` + `tuning.json` *(or `tuning/<arch>.json` if an op grows large)*: clean
       code-vs-data split. `tuning.py` owns the typed `*Config`/`*Rule`/`*Tuning` dataclasses,
       wave/residency helpers, `validate_tuning(tuning, *, arch=None)` invariant validator,
       `TUNING_DATA_PATH`, and `ARCH_TUNINGS` (loaded once via `piper_kernels._tuning_io`) —
       strictly **zero Triton/torch/kernels/launch/dispatch imports** and **zero `contracts.py`
       `*Plan`/`*Inputs`/`*Backend` imports** (`test_tuning_modules_are_pure_data`).
       `tuning.json` holds purely declarative per-GPU tables with `"inherits"` overrides (no
       copied clones between GPUs) and per-stage `"provenance"`, auto-validated repo-wide by
       `test_all_tuning_tables_satisfy_invariants`. Only real physical, ABI, and completeness
       invariants belong in `validate_tuning` (never historical performance preferences).
     - `backend.py`: pure 1-shot CPU-testable planner bridging `tuning.py` into `contracts.py`
       `*Plan` objects and binding `launch.py`/`kernels/` — strictly **zero `@jit` decorators,
       zero `device_context`/runtime `torch` imports, zero `# pyright:` silences, and zero
       hardware-arch predicates**, exporting `BACKEND` and `make_backend(arch=None)`
       (`test_vendor_backends_are_pure_planners`).
     - `launch.py` *(optional — only when vendor scratchpads or launch ABIs diverge from shared
       `dispatch.py`)*: thin mechanical runner taking already-planned `*Launch` specs and runtime
       operands, allocating vendor scratch buffers, wrapping launches in `device_context`, and
       invoking `kernels/` — strictly **zero `@jit` decorators, zero `tuning`/`backend.py` imports,
       zero hardware-arch predicates, and zero `PLR0913`/`PLR0917` arg-limit `# noqa`
       suppressions** (`test_vendor_launchers_are_thin_runners`).
     - `kernels/` *(optional when all GPU kernels live in shared `kernels.py` or `kernels/`)*: 100%
       pure `@triton.jit` / `@gluon.jit` / ISA GPU compute — strictly **zero
       runtime `torch` imports, zero `device_context`, zero `tuning`/`backend.py`/`launch.py`
       imports, and zero hardware-arch predicates** (`test_vendor_kernels_are_pure_gpu_compute`,
       `test_kernel_packages_do_not_import_tuning`). Every `@triton.jit` / `@gluon.jit` function
       in a migrated 4-role feature must live strictly inside shared `kernels.py` / `kernels/` or
       vendor `_{nvidia,amd}/kernels/` (zero mixed host+JIT files and zero `triton.py` /
       `*_triton.py` / `*_gluon.py` host modules, enforced zero-allowlist by
       `test_four_role_feature_layout`). Shared `kernels.py` / `kernels/` packages export only
       public `*_kernel` functions and `ALL_CAPS` ABI constants and obey the same zero-`torch` /
       zero-`device_context` / zero-`dispatch`/`tuning`/`*Plan` purity wall via
       `test_four_role_shared_kernels_are_pure_gpu_compute`, while `dispatch.py` (and optional
       `_launch.py`) owns shared host buffer allocation, `device_context` launches, and vendor
       routing.
     - `__init__.py` (vendor root): stays docstring-only (no imports, no `__getattr__`) so
       callers use plain direct submodule imports and importing `tuning` never loads Triton or
       GPU kernels (`test_migrated_vendor_inits_are_docstring_only`).
  4. **No sideways vendor imports:** never import another feature's `_nvidia/` or `_amd/`
     folder.
- **Strict framework naming & contract-owned stage vocabulary inside 4-role packages**
  (all zero-allowlist in `tests/test_architecture.py`):
  - **Canonical feature layout, exports & hygiene** (`test_four_role_feature_layout`,
    `test_four_role_features_have_zero_legacy_escapes`): every migrated 4-role feature
    standardizes on `ops.py` + `validation.py` + `contracts.py` + `dispatch.py` (stateless
    functions by default; only wrap in an adapter class when external domains inject it), locks
    feature-root and vendor-folder entries by positive allowlists (public root files strictly in
    `__init__.py`/`ops.py`/`validation.py`/`contracts.py`/`dispatch.py`/`reference.py`/
    `kernels.py`, subdirectories strictly in `_amd/`/`_nvidia/`/`kernels/`, vendor files strictly
    in `__init__.py`/`tuning.py`/`tuning.json`/`backend.py`/`launch.py` plus optional
    `kernels/`/`tuning/`/`launch/`), retires legacy `_ops.py` / `*_ops.py`, `_validation.py`,
    `_functional.py`, `_backend.py`, `_policy.py`, `_schedule.py`, and `_plan.py` files, keeps
    `ops.py` and `validation.py` free of Triton/`@jit`/`device_context`/vendor-internal
    imports (with strict one-way `ops.py -> validation.py` and `ops.py -> dispatch.py`, so
    `validation.py` never imports `ops.py` or `dispatch.py`), and maintains **zero** shared
    arch predicates outside `_nvidia/`/`_amd/`, **zero** non-dispatch inline imports
    (`dispatch.py` may lazy-import `._nvidia.backend` / `._amd.backend` so importing one
    vendor path does not load the other vendor's kernels), and **zero** internal
    `TYPE_CHECKING` imports. All 8 public seam modules (`ops.py`, `validation.py`,
    `contracts.py`, `dispatch.py`, `tuning.py`, `backend.py`, `launch.py`,
    `kernels/__init__.py`, plus optional shared `_tuning.py` and `_launch.py`) declare
    explicit public `__all__` (private helper modules such as `isa.py` or
    `attention_helpers.py` do not). Vendor `kernels/__init__.__all__` exports only public
    `*_kernel` functions (disambiguated so they never collide with shared `kernels.py` /
    `kernels/` kernels in profiler traces) and `ALL_CAPS` ABI constants — never internal
    submodules or `_private` helpers.
  - **Role suffixes, vendor prefixes & entry points** (`test_four_role_role_suffixes`,
    `test_all_tuning_tables_satisfy_invariants`, `test_vendor_launchers_are_thin_runners`):
    - `tuning.py` / `_tuning.py`: public classes end in `*Config` (static leaf knobs), `*Rule`,
      or `*Tuning` (`*ArchTuning` for the per-GPU root table loaded from `tuning.json`, where every
      GPU entry must carry `"provenance"`). Inside `_nvidia/` and `_amd/`, public classes start
      with `Nvidia*` / `Amd*`, and `tuning.py` exports `TUNING_DATA_PATH`, `ARCH_TUNINGS`,
      `VENDOR_STAGES`, `resolve_arch_tuning` (a 1-liner delegating to
      `target.resolve_tuning(ARCH_TUNINGS)` with `"inherits"` in `tuning.json` as the sole
      inheritance mechanism — no Python `if/elif` family wildcard fallbacks and no redundant
      `supports_target` wrapper on `tuning.py`/`backend.py`/`contracts.py`), and
      `validate_tuning`.
    - `launch.py`: public classes match `[Nvidia|Amd]*Launch` (resolved dynamic launch specs),
      public launcher functions omit redundant `nvidia_`/`amd_`/`_nvidia`/`_amd` prefixes/
      suffixes, and `launch.__all__` (plus optional shared `_launch.__all__`) never re-exports
      `*_kernel` symbols (keep `@jit` kernels in `kernels/`).
    - `backend.py`: exports `BACKEND`, `make_backend(arch=None)` (the **only** public top-level
      function), and `[Nvidia|Amd]*Backend`.
    - `contracts.py`: vendor-neutral classes end in `*Inputs` (CPU shapes, zero tensors),
      `*Operands` (runtime GPU tensor bundles), `*Plan`, `*Backend`, or `*Candidate`, with
      statically typed callbacks — zero untyped `Callable[..., ...]`
      (`test_four_role_contracts_are_statically_typed`).
  - **Contract-owned stage vocabulary** (`test_four_role_stage_vocabulary`):
    - `contracts.py` declares `SHARED_STAGES: frozenset[str]` once for all cross-vendor stages
      (e.g. `{"gemv", "gemm", "scratch"}` or `{"encoder", "sparse_union", "frozen", "tail", "reduce"}`).
    - Each vendor's `tuning.py` optionally declares `VENDOR_STAGES: frozenset[str]` for genuine
      single-vendor sections/knobs (e.g. `use_pdl`, `quant`, `pdl_epilogue`).
    - Every field on `*ArchTuning` (and therefore every `tuning.json` section and Model C
      autotune stage) must belong to `SHARED_STAGES | VENDOR_STAGES`; `_amd` and `_nvidia`
      `VENDOR_STAGES` must stay disjoint (when both vendors adopt the same stage, promote it to
      `contracts.SHARED_STAGES`). Name stages by compute role (`gemv`, `gemm`, `frozen`, `tail`),
      not compiler dialect (`gluon`/`triton`).
- **Offline autotuning (`scripts/autotune/`, Model C two-phase stages):** Register stages with
  `register_stage(StageDefinition(...))` separating pure-CPU search definitions (`shapes`,
  declarative `space` of `CandidateFamily` / `FixedCandidate` / `Refine` / `Guard` entries,
  `prod_cfg`, and either `rules_field`/`build_rules`/`candidate_rule` for `.rules` tables or
  `patch_field`/`build_patch`/`candidate_patch` + `compress_crossover_threshold` for scalar
  knobs and regime-crossover cutoffs) from the lazy GPU `prepare(dev, target) -> StageHarness`
  harness. Targets resolve directly to their exact canonical key in `ARCH_TUNINGS`.
  Physical/ABI legality is filtered automatically via `validate_tuning` (catching `ValueError`
  only); heuristic filters use `when` / `where` `Guard(reason, predicate)` rationales. Multi-stage
  or vendor-divergent (`Nvidia*Config` / `Amd*Config`) ops mirror `src/` as
  `scripts/autotune/<op>/{__init__.py, _harness.py, amd.py, nvidia.py}` (docstring-only
  `__init__.py` with strict `amd.py`/`nvidia.py` vendor isolation), while single-stage ops with
  shared vendor-neutral `*Config` classes use a single flat `scripts/autotune/<op>.py` (enforced
  deterministically by `test_autotune_engine.py` and `test_architecture.py`). CPU
  CI exhaustively validates every stage's search space, active families, lossless round-tripping,
  and 100% writable stage coverage against `validate_tuning(...)` across every GPU in
  `ARCH_TUNINGS` (`test_autotune_engine.py`), and verifies that every active candidate in a
  stage's search space produces a distinct planned execution signature across that stage's
  benchmark workloads (via CPU `backend` planner tests). CI also enforces plugin & import hygiene — docstring-only `__init__.py`,
  zero inline imports or `TYPE_CHECKING`, no `*_kernel` re-exports, no `scripts.*` imports from
  operator tests, and no direct `do_bench`/file writes
  (`test_autotune_plugins_follow_model_c_hygiene`, `test_operator_tests_do_not_import_scripts`). Run `python -m scripts.autotune --list` to
  inspect stages + `tuning.json` coverage,
  `python -m scripts.autotune --describe <op> [--arch sm120|gfx1201]` to print resolved bounds and
  production coverage on CPU, or
  `python -m scripts.autotune <op> --require-zero-spill --write --json artifacts/tune.json`
  to tune on hardware (auto pre-compiling uncached Triton/Gluon kernels across pure-CPU worker
  processes via `--workers`, using an auto-cleaned ephemeral `tmpfs`/temp Triton cache unless
  `--persist-cache` or `TRITON_CACHE_DIR` is set, and anchor-first coarse screening unless
  `--exhaustive-coarse` is passed), validate invariants, stamp provenance, and update
  `tuning.json`.
  Standardize new operator tuning here and retire legacy `benchmarks/tune_*.py` scripts as
  those ops migrate.
- **Zero-cost cross-feature fusion:** When two features need the same `@triton.jit` or
  `@gluon.jit` device helper for fusion speed, promote that helper into a Layer 0 shared
  toolbox module (`_triton/`, `_residual/`, `_input_activations/`, etc.). Triton compiles
  it into the exact same GPU machine code with zero runtime overhead. Keep Layer 0
  `@triton.jit` / `@gluon.jit` modules 100% pure GPU compute (zero `torch`, `device_context`,
  or host functions), place standalone L0 launchers in `dispatch.py` + `kernels.py` with
  thin `__init__.py` façades (no kernel launches in `__init__.py`), and put vendor-specific
  L0 helpers inside `_triton/_nvidia/` and `_triton/_amd/`, all enforced by
  `tests/test_architecture.py`.

## Target detection & safety

- Select backends via `AcceleratorTarget` from `piper_kernels._triton.targets`—never raw
  `torch.cuda.get_device_capability()` alone (AMD ROCm RX 9070 XT reports CUDA `(12, 0)`).
  Gate hardware features and physical limits on explicit capability properties
  (`supports_tma`, `supports_pdl`, `supports_uint8_int8_mma`, `max_shared_mem_bytes`, and
  chip-exact `gfx1201_int8_accumulator_seed` / `int8_accumulator_seed_for_width`) rather than
  family wildcards.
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
