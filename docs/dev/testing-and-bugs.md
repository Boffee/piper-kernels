# Testing & Debugging Kernel Bugs

[Development Hub](../development.md) · [Writing Operators](writing-ops.md) · [Environments](../environments.md)

Open this guide when writing tests or tracking down a kernel bug or compilation failure.

## Fixing kernel bugs

1. **Confirm which GPU kernel actually ran:** Call the public operator with the failing
   inputs on the affected hardware and verify the *intended* fast path executed. A GPU-side
   fallback (e.g., Gluon → Triton or a scratch-buffer path) can mask a broken fast path.
   For compilation failures, reproduce with the affected target and report whether you also
   validated on hardware.
2. **Pinpoint numerical vs. mutation errors:** Compare numerical bugs against the feature's
   `reference.py`. For mutation bugs, check both mutated caller storage and untouched guard
   regions.
3. **Prove the fix:** Trace the bug to its owning code, check sibling variants for the same
   root cause, verify the regression test fails before the fix and passes after, and report
   any target or OS path you could not exercise.

## Writing tests

Keep tests narrow, local, and lazily importing backends; share one parametrized suite
across orthogonal formats and variants instead of cloned test directories.

- **Allowed imports:** Public APIs, canonical feature role seams (`reference.py` as the single
  authoritative math oracle—do not duplicate references in `tests/`—plus `contracts.py`,
  `validation.py`, `dispatch.py`, and `ops.py`), Layer 0 facades (including
  `piper_kernels._triton.targets` and `piper_kernels._triton.amd_compiler_workarounds`), and
  public vendor `tuning.py`/`tuning/` and `backend.py` seams. Offline kernel-compile suites
  (`test_*compile*.py`) may also import public `*.kernels` exports (`*_kernel` and `ALL_CAPS`
  ABI constants) and `*._compile` helpers; regular functional/runtime tests may not.
- **Avoid whitebox coupling:** Do not import private GPU launch/kernel plumbing (outside
  `test_*compile*.py`), monkeypatch private globals, assert hardcoded tile tuples, or inspect
  `src/` ASTs outside `tests/architecture/`. Keep performance timings in `benchmarks/`.
- **Assert observable invariants:** Fused op in `torch.compile(fullgraph=True,
  dynamic=True)` graph, compile/launch counts, spill/stack/shared-memory budgets, storage
  aliasing/guard regions, and numerical parity against `reference.py`.
- **Keep compiler caches enabled:** Never set `always_compile = True` or use throwaway
  cache directories in permanent tests; cache derived compiler metrics alongside
  `TRITON_CACHE_DIR` keyed by compiled kernel hash.

### Hardware & offline-compile gotchas

- **ROCm vs. SM120:** AMD RX 9070 XT (`gfx1201`) reports CUDA capability `(12, 0)`. Always
  use `AcceleratorTarget`, and use `exact_sm120_available()` from
  [`tests/_accelerators.py`](../../tests/_accelerators.py) for NVIDIA SM120.
- **Offline Gluon compile:** Include `[["tt.divisibility", 16]]` on pointer `attrs` in
  `GluonASTSource` tests to match contiguous PyTorch tensors.
- **Keep compile matrices tight:** Gate broad sweeps on a small canary subset across CPU
  workers, and cover distinct codegen paths rather than Cartesian target/flag products
  (don't multiply identical-ISA targets like `gfx1200` and `gfx1201` across every flag).
- **Hardware markers:** Mark GPU tests with `@pytest.mark.gpu`. CI and pre-commit run
  portable checks with `CUDA_VISIBLE_DEVICES=""` and `-m "not gpu"`. Run
  [`scripts/run_rocm_regressions.py`](../../scripts/run_rocm_regressions.py) for RDNA4
  validation (see [ROCm regressions](../environments.md#rocm-regressions)).

## Automated guardrails (`tests/architecture/` & Ruff)

| Check | What it enforces |
|---|---|
| Public surface | Only the 7 declared package `__init__.py` modules are unprefixed; `__all__` is consistent |
| Closed-world archetypes & roles | Every directory under `src/piper_kernels/` belongs to an explicit archetype; every role module satisfies its declarative `ROLE_SPECS` and positive `ROLE_IMPORT_RULES` |
| Domain DAG & fire doors | One-way layers (`L0 → weights/collectives/cache → ops → attention`), no Layer 1 peer edges, zero domain-layer or cross-feature `_nvidia/`/`_amd/` violations |
| Package & doc hygiene | Every package `__init__.py` carries an overview docstring; `ARCHITECTURE.md` matches `tests/architecture/` (`python -m tests.architecture --write-doc`); every Markdown link, heading anchor, fenced Python block, and inline `` `piper_kernels.*` `` reference resolves |
| Symbol graph & abstractions | Zero 0-caller unreachable symbols in `src/`, zero pure pass-through wrappers, concrete behavioral inheritance depth `<= 1`, and zero private `@runtime_checkable` protocols |
| `custom_op` manifest & FX ban | All `custom_op`s listed in `REGISTERED_CUSTOM_OPS`; zero Inductor FX passes |
| Runtime safety | Every native Triton/Gluon launch wrapped in `device_context`; zero inference host readbacks; no raw `math.isfinite`/`isnan`/`isinf` in `src/` |
| Import & lint hygiene | Zero internal `TYPE_CHECKING` imports in `src/` (external `torch`/`triton` guards in pure-CPU planners/contracts allowed; zero `TYPE_CHECKING` in `scripts/` & `benchmarks/`); zero inline imports (`# noqa: PLC0415`) in `src/` outside sanctioned `dispatch.py` lazy `._nvidia.backend`/`._amd.backend` doors and lazy `torch._dynamo.*`/`torch._functorch.*` compile hooks; zero file-level `# ruff: noqa` in `src/` and zero blanket `# type: ignore` / `# pyright: ignore` comments (Ruff `PGH003`) |
| Test & script hygiene | No new private-plumbing test imports (exempting blessed role, Layer 0, vendor `tuning`/`backend`, and compile seams above), private monkeypatches, `always_compile`, AST tests, or broken `scripts/` imports |
