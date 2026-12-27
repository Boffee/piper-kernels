# Developing Piper Kernels

[README](../README.md) · [Architecture](../ARCHITECTURE.md) · [AGENTS.md](../AGENTS.md) ·
[Environments](environments.md) · [Benchmarks](../benchmarks/README.md) ·
[Versioning](../VERSIONING.md)

Structural rules (4-layer DAG, closed-world archetypes, 4-role vendor walls, `custom_op`
manifest, `device_context`, zero inference host readbacks, and dead-symbol/passthrough
checks) are machine-enforced by [`tests/architecture/`](../tests/architecture/) and
summarized in [ARCHITECTURE.md](../ARCHITECTURE.md). This guide covers only the conventions,
gotchas, and workflows that tests alone do not encode.

## Templates & layout

- **Copy a canonical 4-role template** rather than inventing layouts:
  - **Vendor-divergent / multi-kernel:** [`ops/_linear/convrot/trellis`](../src/piper_kernels/ops/_linear/convrot/trellis)
    (stateful pool variant: [`attention/_trellis_kv`](../src/piper_kernels/attention/_trellis_kv)) —
    per-vendor `_{nvidia,amd}/{tuning.py, tuning.json, backend.py, launch.py, kernels/}` with
    lazy inline `from ._{nvidia,amd}.backend import BACKEND` in `dispatch.py` so importing one
    vendor never loads the other's Triton/Gluon kernels.
  - **Shared-kernel:** [`attention/_qkv_prepare`](../src/piper_kernels/attention/_qkv_prepare)
    (or [`ops/_conv3d/convrot/int8`](../src/piper_kernels/ops/_conv3d/convrot/int8)) — shared
    `kernels.py`/`kernels/` parameterized by `tl.constexpr`, `dispatch.py` owning launches,
    and Triton-free `_{nvidia,amd}/{tuning.py, tuning.json, backend.py}`.
- **Share orchestration, split perf-critical compute:** keep `ops.py`, `validation.py`,
  `contracts.py`, `reference.py`, and `dispatch.py` shared; split `_nvidia/` and `_amd/`
  tuning, backends, and divergent kernels (`kernels/isa.py` for raw ISA). Promote shared
  `@triton.jit` / `@gluon.jit` fusion helpers to Layer 0 (`_triton/`, `_residual/`,
  `_rms_norm/`, `_input_activations/`, `_stochastic_quantization/`).
- **Parameterize, don't clone:** parameterize orthogonal axes (activation, layout, mode,
  mutation) in one op; split a `custom_op` only when PyTorch's schema forces it (distinct
  `mutates_args` or incompatible packed weight signatures) and register it in
  `REGISTERED_CUSTOM_OPS`. Split multi-concern Python files (~600 lines) and multi-stage
  kernel files (~1000 lines) by role or stage.
- **Documentation ownership:** put operator/storage contracts, preconditions, and aliasing
  rules in the owning `ops.py`/class docstrings (checked signatures live in
  [tests/public_api_snapshot.txt](../tests/public_api_snapshot.txt)). Reserve markdown for
  frozen wire/binary specs ([GPU slot caches](cache.md),
  [Trellis v4](../src/piper_kernels/weights/trellis/README.md)) and environment/benchmark
  protocols.

## Validation contract

Applies across inference, dispatch, compile/fake paths, and weight wrapping (views and device
moves included):

- Validate metadata (`shape`, `dtype`, `device`, strides, flags, Python config) **once** at
  the owning boundary **before** mutating caller storage (`out=`, residuals, KV pools); never
  retry after a launch may have mutated output; wrap every native GPU launch and
  `TensorDescriptor` call in `device_context`; raise `ValueError` on CPU or unsupported GPUs
  before mutating.
- Reuse Layer 0 [`_validation.py`](../src/piper_kernels/_validation.py) (SymFloat-safe scalar
  finiteness checks, `reject_autograd`, `is_fake_or_compiling`, `PrevalidationSlot`) and
  `device_multiprocessor_count` from [`_triton/targets.py`](../src/piper_kernels/_triton/targets.py).
- Tensor contents (finite positive static scales, `block_lengths`, `row_offsets`,
  `slot_offsets`, forced route indices) are caller preconditions: zero host readbacks
  (`.item()`, `.cpu()`, `bool(tensor)`), syncs, scans, or extra allocations on inference,
  compile, or wrap paths. Offline encoders (`from_hp`) may validate inputs; valid-input
  algorithmic guards (e.g. all-zero dynamic scaling) remain required.
- Verify new/changed ops with `torch.library.opcheck`,
  `torch.compile(fullgraph=True, dynamic=True)`, `meta`/`FakeTensorMode`, CUDA/HIP Graph
  replay, and aliasing/untouched-guard-region tests.

## Accelerator, testing & tuning gotchas

- **ROCm vs. SM120:** AMD RX 9070 XT (`gfx1201`) reports CUDA capability `(12, 0)`. Always
  gate on `AcceleratorTarget` capability properties (`supports_tma`, `supports_pdl`,
  `max_shared_mem_bytes`) from `piper_kernels._triton.targets`—and `exact_sm120_available()`
  from [`tests/_accelerators.py`](../tests/_accelerators.py) in tests—never raw
  `get_device_capability()` alone or family wildcards.
- **Offline Gluon compile:** include `[["tt.divisibility", 16]]` on pointer `attrs` in
  `GluonASTSource` tests to match contiguous PyTorch tensors.
- **Kernel debugging & tests:** confirm *which* GPU kernel actually ran (a GPU-side fallback
  can mask a broken fast path), compare math against `reference.py`, and check untouched guard
  regions on mutation bugs. Keep compile matrices tight (canary subset; don't multiply
  identical-ISA targets like `gfx1200`/`gfx1201` across every flag), mark GPU tests
  `@pytest.mark.gpu`, and keep Triton compiler caches enabled.
- **Offline autotuning & perf PRs:** the V2 two-phase tuner lives in
  [`scripts/autotune/`](../scripts/autotune/) (`uv run python -m scripts.autotune --help`).
  Register stages via the V2 builders in `scripts/autotune/_v2.py` (`register_fixed_stage`,
  `register_trait_stage`, `register_wave_schedule_stage`, `register_threshold_stage`), driven
  directly by `TuningSchema` / `StageSpec` legality rules (`ValueError` only). For perf PRs,
  measure before/after on the same workload and hardware via
  [benchmarks](../benchmarks/README.md), verify nearby shapes and IR/ISA (vector loads,
  VGPRs, spills, LDS), and confirm `reference.py` parity.

## Reviews

Non-trivial changes finish with **Pass 1 (build to green) → blind Pass 2
(Simplify-after-Green)** (trigger rules in [AGENTS.md](../AGENTS.md#workflow--validation)).
During Pass 2, **zoom out first**—check whether the overall machinery can be solved in less
code by deleting speculative abstractions, redundant helpers, or boilerplate—verify every
claim against code before editing, tighten real test/guardrail/doc gaps, reject out-of-scope
churn, and re-run validation using these lenses:

1. **Architecture & Simplicity (always):** one-way DAG, feature fire doors, vendor walls,
   concrete ownership over proxy wrappers/speculative abstractions, single-source knobs, no
   quirks pushed into shared core, no dead code or weakened guardrails.
2. **GPU Correctness & Compile Safety (ops, kernels, `custom_op`s, weight storage):**
   validate-before-mutate, zero inference host readbacks or syncs, `device_context` on every
   native launch, `reference.py` parity, `torch.compile(fullgraph=True, dynamic=True)` +
   `opcheck`, aliasing/guard-region safety, fast-path verification, and spill/SMEM budgets.
3. **Cross-Vendor Parity (`_nvidia/`, `_amd/`, tuning, shared `dispatch.py`):** shared
   orchestration stays vendor-agnostic, arch predicates stay inside `_nvidia/`/`_amd/`/L0
   `_triton/`, and `tuning.json` provenance + `validate_tuning` invariants hold across targets.

## Checks, commits & PRs

In the default CUDA environment (verify `triton.__version__` is `3.9.x`):

```shell
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run --no-project --python 3.14 scripts/audit_dependencies.py  # when uv.lock changes
uv build
# Live coupling hotspots, import chains, and test-only src/ symbols:
# uv run python -m tests.architecture --report
# Regenerate ARCHITECTURE.md after architecture, custom_op, or ratchet changes:
# uv run python -m tests.architecture --write-doc
# Regenerate tests/public_api_snapshot.txt after intentional public API or custom_op changes:
# UPDATE_API_SNAPSHOT=1 uv run pytest tests/architecture
```

- **Supply-chain & CI:** commit `uv.lock`, install with `--locked`, keep dev/test tools in
  `[dependency-groups]`, and respect the 7-day cooldown in
  [`dependabot.yml`](../.github/dependabot.yml) unless patching an active advisory.
- **Commits:** Conventional Commits (`<type>(<scope>): <imperative subject>` `<= 72` chars;
  add `!` for breaking changes) with a 72-column body explaining *why*.
- **PRs:** lead with a short plain-English TL;DR (problem, design, caller impact), then list
  checks/hardware used, unvalidated targets/OS, and any `REGISTERED_CUSTOM_OPS` or ratchet
  changes.
- **Changelog:** add a 1–2 sentence caller-impact bullet under `## [Unreleased]` in
  `CHANGELOG.md` for observable API, behavior, numerical, perf, mutation, or storage changes.
