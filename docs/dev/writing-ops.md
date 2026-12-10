# Writing Operators

[Development Hub](../development.md) · [Accelerators](accelerators.md) · [Testing & Debugging](testing-and-bugs.md)

Open this guide when adding a new operator or changing an operator's folder structure,
validation, or `torch.compile` contract.

## Recommended feature folder layout

Split each feature into small, single-purpose files so a human reviewer can tell what a PR
changed from the file list alone:

```text
src/piper_kernels/<domain>/_<feature>/
├── __init__.py          # Short plain-English map docstring + exports to <domain>/__init__.py
├── ops.py               # Thin public API, docstring, @custom_op + register_fake
├── validation.py        # Pure-Python metadata, shape, aliasing, and mutability checks
├── contracts.py         # Optional: vendor-neutral dataclasses & stage protocols
├── dispatch.py          # Optional: shared host orchestration (chunking, buffers, vendor routing)
├── reference.py         # Simple, slow PyTorch math ("the answer key" for parity tests)
├── kernels/             # Or kernels.py if tiny: shared @triton.jit kernels, 1 file per stage
├── _nvidia/             # Single entry point (backend.py), Triton-free tuning.py, isa.py, kernels
├── _amd/                # Single entry point (backend.py), Triton-free tuning.py, isa.py, kernels
└── <domain_file>.py     # Optional: genuinely specialized state (e.g., cache.py, pool.py, layout.py)
```

- **Keep files focused (enforce walls, not mega-files):** Prefer splitting multi-concern
  Python modules (around ~600 lines) and multi-stage GPU kernel files (around ~1000 lines)
  by role or stage rather than stacking unrelated code in one mega-file. `dispatch.py`,
  `backend.py`, and `tuning.py` may delegate to private helpers or subpackages inside their
  own folder whenever a file grows large.
- **Stick to canonical names:** Use `ops.py`, `validation.py`, `contracts.py`,
  `dispatch.py`, `reference.py`, `kernels/`, and `_nvidia`/`_amd` with `backend.py`,
  `tuning.py`, and `isa.py` for new and refactored features instead of inventing synonyms
  (`_functional.py`, `_schedule.py`, `_plan.py`, `driver.py`, `policy.py`). Older features
  using legacy names (`driver.py`, `triton.py`, `_backend.py`, `policy.py`) migrate
  gradually as they are touched.
- **Keep every `__init__.py` documented:** Required by `tests/test_architecture.py`; give
  each feature's `__init__.py` a short plain-English summary of what it does and which file
  owns what.

## Parameterize, don't clone

- Parameterize orthogonal axes (activation, layout, precision/mode, mutation) in one
  operator rather than creating Cartesian `<format>_<variant>_<op>` packages or ops.
- Split a `torch.library.custom_op` **only** when PyTorch's schema forces it (distinct
  `mutates_args` or incompatible packed weight-storage signatures), provide `register_fake`,
  and add its name to `_REGISTERED_CUSTOM_OPS` in
  [`tests/test_architecture.py`](../../tests/test_architecture.py).
- Do not add Inductor FX compiler passes; fused operators dispatch directly through public
  format-polymorphic APIs.

## Validation contract

Applies across inference, dispatch, compiler/fake paths, and weight wrapping (views and
device moves included):

- Validate metadata (`shape`, `dtype`, `device`, strides, flags, Python config) once at
  the owning boundary; internal stages rely on upstream contracts.
- Route scalar float/int finiteness checks through
  [`_validation.py`](../../src/piper_kernels/_validation.py) so `torch.compile` keeps
  `SymFloat`/`SymInt` symbolic (raw `math.isfinite`/`isnan`/`isinf` is blocked in `src/`).
- Numerical tensor contents (such as finite positive static scales) are caller
  preconditions: never add host readbacks (`.item()`, `.cpu()`, `bool(tensor)`),
  synchronizations, scans, validation kernels, or extra allocations on inference,
  compilation, or weight-wrapping paths.
- Offline quantizers/converters (such as `ConvRotTrellisTensor.from_hp(...)`) may validate
  inputs and derived scales as documented, and valid-input algorithmic guards (such as
  all-zero dynamic scaling) are still required.
- Validate metadata **before** mutating caller-owned storage (`out=`, in-place updates,
  fused residuals), never retry after a launch may have mutated output, wrap every native
  GPU launch in `device_context`, and raise `ValueError` on CPU or unsupported GPUs
  before mutating (no CPU compute fallbacks).

## Operator PR checklist

1. **Public surface:** Export via `__all__` in the canonical domain (`attention`, `cache`,
   `collectives`, `ops`, `weights`); re-export at top-level `piper_kernels` only for primary
   forward-pass operators. Everything else starts with `_`.
2. **Containment:** Obey the one-way dependency layers and feature fire doors (zero sideways
   imports into another feature's private files).
3. **Compile & safety:** Pass `torch.library.opcheck`, `torch.compile(fullgraph=True,
   dynamic=True)`, `meta`/`FakeTensorMode` tracing, CUDA/HIP Graph replay, and
   aliasing/untouched-guard-region tests.
4. **Docs & style:** Use canonical names with explicit units (`bytes`, `elements`, `tokens`,
   `blocks`) and explain any `Any` boundary. Keep `docs/*.md` to caller contracts (no
   internal tiling thresholds), put hardware *why* in code comments, and reserve
   source-local `README.md` for binary/math specs (like
   [`weights/trellis/README.md`](../../src/piper_kernels/weights/trellis/README.md)).
