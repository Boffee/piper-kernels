# piper-kernels

Reusable GPU inference operators, quantized weight formats (`from_hp`/storage), and
single-node Triton collectives for **Python 3.14**, **PyTorch 2.15**, and **Triton 3.9**
(verify `triton.__version__`), targeting consumer GPUs: **NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`)** and
**AMD RDNA4 (`gfx1200`/`gfx1201`)** on Linux and 64-bit Windows.

## Communication

- Default to a **short, conversational, plain-English TL;DR** with key highlights
  (what changed, why it matters, risks/decisions)—no walls of low-level detail upfront.
- Unpack deep kernel/compiler specifics only when asked or when diagnosing a concrete bug.

## Containment tiers

Match rigor to blast radius, following the one-way layer graph and fire doors enforced by
[`tests/test_architecture.py`](tests/test_architecture.py) (`L0` shared toolbox →
`L1 weights` / `collectives` / `cache` → `L2 ops` → `L3 attention`; no Layer 1 peer edges):

- **Tier 1 — Public & runtime safety boundaries** (the 7 public `__init__.py` surfaces via
  `__all__`, `QuantizedWeight` storage/ABI, `custom_op` schemas, `_validation.py`,
  `device_context`): everything else under `src/piper_kernels/` starts with `_`. Validate
  metadata once before mutating (route scalar finiteness checks through `_validation.py`;
  zero host readbacks or syncs on inference/wrap paths), wrap every native GPU launch in
  `device_context`, raise `ValueError` on CPU or unsupported GPUs before mutating, and
  never add Inductor FX passes.
- **Tier 2 — Shared core seams** (`L0` toolbox `_triton/`, `_validation.py`, `_residual/`,
  `_rms_norm/`, `_input_activations/`, `_stochastic_quantization/`, `L1 weights/`,
  `L1 collectives/`, `L1 cache/`, shared host orchestration): keep interfaces narrow and single-owner.
  Move shared `@triton.jit` / `@gluon.jit` fusion helpers to `L0` (zero runtime speed
  cost); never push one op's or vendor's quirk downward into shared core.
- **Tier 3 — Leaf features & accelerator compute** (`<domain>/_<feature>/`, `_nvidia/`,
  `_amd/`): physically isolated behind feature fire doors and vendor walls (never import
  sideways into another feature's private/`_nvidia`/`_amd` files, never bypass a vendor
  folder's `backend.py`/`tuning.py` seam, and keep hardware-arch predicates inside
  `_nvidia/`/`_amd/`). Share API (`ops.py`), validation, `reference.py`, and host
  orchestration (`dispatch.py`) once; freely split vendor entry points (`backend.py`),
  Triton-free tuning (`tuning.py`), raw ISA (`isa.py`), and
  perf-critical compute kernels into `_nvidia/` and `_amd/`.

## Stop and ask before inventing machinery

Pause and discuss tradeoffs with the user before:

- widening a public or shared `L0`/core interface to accommodate one operator's quirk,
- adding a new `custom_op` (when parameterizing an existing one might work) or a dual
  runtime fallback path,
- expanding a legacy allowlist in `tests/test_architecture.py`, or
- folding an opportunistic cross-feature refactor into a focused task.

## Scope and simplifications

- Keep each change focused on one concern; core owns reusable ops, generic formats, and
  collectives—no model-specific configs or calibration. Pre-1.0: delete superseded code in
  the same PR; do not add legacy shims or CPU compute fallbacks.
- Actively look for simplifications during diff review. When a cleaner design goes beyond
  the current task, present options in tiers (**small local cleanup** vs. **deeper/breaking
  contract simplification**) with their payoffs for the user to decide.

## Open the guide you need

| Task | Read |
|---|---|
| Understand how the repo is laid out (start here) | [docs/development.md](docs/development.md) |
| Add or modify an operator / validation contract | [docs/dev/writing-ops.md](docs/dev/writing-ops.md) |
| Split or optimize NVIDIA / AMD kernels | [docs/dev/accelerators.md](docs/dev/accelerators.md) |
| Write tests or debug a kernel bug | [docs/dev/testing-and-bugs.md](docs/dev/testing-and-bugs.md) |
| Public API contracts | [docs/attention.md](docs/attention.md), [docs/weights.md](docs/weights.md) |
| CUDA / ROCm environment setup & caches | [docs/environments.md](docs/environments.md) |

## Validation

- Verify public contracts, `reference.py` parity, `torch.compile(fullgraph=True, dynamic=True)`,
  and *which* GPU kernel actually ran (watch for GPU-side fallbacks); tighten
  `tests/test_architecture.py` allowlists whenever cleanup lands.
- Iterate on targeted `pytest` files, then run `uv run ruff check .`,
  `uv run ruff format --check .`, `uv run pyright`, `uv run pytest`, and `uv build` once
  before finishing (skip runtime suites for doc-only changes; verify links and heading
  anchors instead). Report exact checks, hardware used, and any unvalidated target or OS.
