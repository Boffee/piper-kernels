# piper-kernels

Reusable GPU inference operators, quantized weight formats (`from_hp`/storage), and
single-node Triton collectives for **Python 3.14**, **PyTorch 2.15**, and **Triton 3.9**
(verify `triton.__version__`), targeting consumer GPUs: **NVIDIA (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`)**
and **AMD RDNA4 (`gfx1200`/`gfx1201`)** on Linux and 64-bit Windows.

## Communication

- Default to a **short, conversational, plain-English TL;DR** with key highlights
  (what changed, why it matters, risks/decisions)—no walls of low-level detail upfront.
- Unpack deep kernel/compiler specifics only when asked or when diagnosing a concrete bug.

## Scope & non-goals

- Core owns reusable ops, generic formats, and collectives—no model-specific configs or
  calibration.
- No datacenter (`sm90`/`sm100`) or legacy (`sm75`/`gfx9xx`/`gfx11xx`) targets, no CPU
  compute fallbacks (raise `ValueError` before mutating), and no Inductor FX passes.
- **Zero status-quo bias (end-state clarity > small diffs):** Existing code has zero
  presumption of being right. Unless a constraint (such as a Triton/PTX/ROCm quirk) is
  explicitly documented, if code you touch isn't immediately, obviously clean at a glance,
  treat it as broken design—never rationalize or patch around it. Rewriting is near-free
  and verified by CI; tear out and replace weak designs cleanly within your task's scope
  rather than settling for minimal diffs.
- Pre-1.0: delete superseded code in the same PR; prefer concrete single-owner interfaces
  and one canonical knob per concept—no legacy shims, proxy wrappers, or redundant fallbacks.
- Structural boundaries (4-layer DAG, 7 public `__init__.py` surfaces, feature fire doors,
  vendor walls, `custom_op` manifest, `device_context`, zero inference host readbacks) are
  enforced by [`tests/architecture/`](tests/architecture/).

## Stop and ask before inventing machinery

Pause and discuss tradeoffs with the user before:

- breaking public API signatures, `custom_op` schemas, or quantized weight storage formats,
- widening a public or shared `L0`/core interface to accommodate one op's or vendor's quirk,
- adding a new `custom_op` (when parameterizing an existing one might work) or a dual
  runtime fallback path,
- expanding a legacy allowlist in `tests/architecture/`, or
- folding an opportunistic cross-feature refactor into a focused task.

## Workflow & validation

- **Bugs & review findings:** Reproduce/verify before editing and fix root cause at its
  owner by simplifying, generalizing, or deleting the faulty mechanism (additive guards are
  the rare exception). Prove fixes with a red-first regression test, check sibling variants,
  and verify *which* GPU kernel actually ran (watch for GPU-side fallbacks).
- **Reviews (Pass 1 → blind Pass 2):** Once Pass 1 is green on any non-trivial change, run a
  **blind fresh-context Pass 2 (Simplify-after-Green)** subagent given only the task goal,
  `git diff`, and validation commands—never Pass 1's conversation or rationale—using the
  [Reviews](docs/development.md#reviews) lenses. Skip Pass 2 only for tiny local edits (do
  one brief diff self-check). Surface broader out-of-scope cleanups in tiers (**small local**
  vs. **deeper/breaking**) with payoffs.
- **Validation:** Verify public contracts, `reference.py` parity, and
  `torch.compile(fullgraph=True, dynamic=True)`; tighten `tests/architecture/` ratchets
  whenever cleanup lands. Iterate on targeted `pytest`, then run `uv run ruff check .`,
  `uv run ruff format --check .`, `uv run pyright`, `uv run pytest`, and `uv build` once
  before finishing (plus `uv run --no-project --python 3.14 scripts/audit_dependencies.py` if
  `uv.lock` changed; for doc-only changes, run
  `uv run pytest tests/architecture/test_public_api_and_docs.py` instead). Report exact
  checks, hardware used, and any unvalidated target or OS.

## Pointers

| Need | Open |
|---|---|
| Generated layer DAG, features, `custom_op`s & ratchets | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Exact public API signatures & `custom_op` schemas | [tests/public_api_snapshot.txt](tests/public_api_snapshot.txt) (contracts live in owning docstrings) |
| Templates, validation contract, gotchas, review lenses & commands | [docs/development.md](docs/development.md) |
| CUDA / ROCm setup, compiler caches & ROCm regression runner | [docs/environments.md](docs/environments.md) |
