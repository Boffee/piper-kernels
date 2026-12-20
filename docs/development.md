# Developing Piper Kernels

[README](../README.md) · [Architecture](../ARCHITECTURE.md) · [AGENTS.md](../AGENTS.md) ·
[Environments](environments.md) · [Benchmarks](../benchmarks/README.md) ·
[Versioning](../VERSIONING.md)

Start here for the 2-minute mental model of the repo, then open only the focused guide
for the task you're working on.

## How the repo fits together

Everything under [`src/piper_kernels`](../src/piper_kernels) is organized into four
one-way layers (enforced by [`tests/architecture/`](../tests/architecture/)):

```text
Layer 3:  attention/          (dense, sparse, paged KV decode, sparse indexer, projected_attention)
              │
Layer 2:  ops/                (linear, FFN, MoE, Conv3D, norms, recurrent ops, sampling)
            │   │
Layer 1:  weights/   collectives/   cache/   (independent; no Layer 1 peer edges)
              │          │            │
Layer 0:  _triton/  _validation.py  _residual/  _rms_norm/  _input_activations/  _stochastic_quantization/
```

Only seven package `__init__.py` modules are public (`piper_kernels`, `attention`, `cache`,
`collectives`, `ops`, `weights`, `weights.trellis`). Every other file and folder
starts with `_`. Fused operators dispatch directly through public format-polymorphic APIs
without Inductor FX passes.

### One operator call, top to bottom

1. **Front door (`ops.py`):** Public signature, docstring, and `custom_op` / `register_fake`.
2. **Bouncer (`validation.py`) & contracts (`contracts.py`):** Validates shapes, dtypes, devices, and aliasing once in Python against vendor-neutral input/plan types.
3. **Orchestration (`dispatch.py`):** Shared Python chunking, scratch buffers, and coarse vendor routing.
4. **Vendor backend (`_nvidia/backend.py`, `_amd/backend.py`) & tuning (`tuning.py`/`tuning.json`):** Single vendor entry point plus Triton-free GPU schedule selection.
5. **Launch & compute (`launch.py`, `kernels/`, `_nvidia/kernels/`, `_amd/kernels/`):** Thin `device_context` launchers invoking pure Triton/Gluon kernels.

### Where things live today

| Area | Owns | Notes |
|---|---|---|
| `attention/` | `piper_attention`, `projected_attention`, `prepare_attention_qkv`, `ring_kv_attention`, `SparsePiperConfig` / `sparse_piper_attention`, `TrellisKVPagePool` / `trellis_attention`, `SparseIndexerKeyCache` / `sparse_indexer_topk`, `merge_attention_lse`, coarse residual | Standalone 4-role features (`_piper/`, `_qkv_prepare/`, `_sparse_indexer/`, `_trellis_kv/`), 3-role `_lse_merge/` & `_ring_kv/`, plus `_projected/` orchestrating dense/sparse ConvRot projections. |
| `ops/` | `prepare_input`, `linear_*`, `ffn`, `moe_ffn`, `moe_router`, `conv3d`, `rms_norm`, `hc_gate_mix`, `hc_prepare`, `mhc_prepare`, `stream_combine`, `stream_step`, `causal_conv1d`, `grouped_dynamic_conv1d`, `gated_delta_net`, `softplus_decay_gates`, `vocab_topk`, `top_k_top_p_sample`, `speculative_verify`, `candidate_selector` | All tuned ops follow the 4-role layout; Hyper-Connections and multi-stream residual ops live in `_hyper_connections/` (keep `_recurrent/` focused on recurrent/sequence ops). |
| `weights/` | `ConvRotInt8Tensor`, `ConvRotTrellisTensor`, `QuantizedWeight`, sharding, `weights.trellis` codec | Generic `from_hp` encoding lives here; calibration capture and model planners live outside this repo. |
| `collectives/` | Single-node (2–4 GPU) Triton collectives (`all_reduce`, `reduce_scatter`, `all_gather`, `barrier`) over `CollectiveMailbox` | Self-contained Layer 1 domain (depends only on Layer 0). |
| `cache/` | Host-less GPU slot directories (`SlotDirectory` with `policy="ewma"` / `"s3_fifo"`, `slot_directory_storage_specs`, unified `ExchangePlan`, `cache_plan_fetch_`, `cache_plan_put_`, `cache_plan_waves_`, `cache_build_wave_map_`) and GPU↔CPU `HostMailbox` bidirectional slab exchange (`HostMailbox`, `HostMailboxSpecs`, `host_mailbox_specs`, `cache_exchange_slabs_`) | Self-contained Layer 1 domain (depends only on Layer 0). |
| Layer 0 (`_*`) | Triton runtime/targets & collective primitives, SymFloat-safe `_validation.py`, residual add, generalized RMSNorm, input activations, stochastic rounding | Put shared boundary helpers and cross-feature `@triton.jit` fusion primitives here. |

## Guides and documentation ownership

Edit in place with one owner per explanation; keep implementation plans, branch names, and
review logs out of docs.

| Document | Owns |
|---|---|
| [README.md](../README.md) | Package overview, supported accelerators, quick start, doc map |
| [ARCHITECTURE.md](../ARCHITECTURE.md) | Auto-generated layer DAG, closed-world features, `custom_op` manifest, and active ratchets |
| [AGENTS.md](../AGENTS.md) | Containment tiers, stop-and-ask tripwires, review & validation policy |
| `docs/development.md` | Repo mental model, doc ownership, review lenses, commands, commit/PR format |
| [Writing operators](dev/writing-ops.md) | Feature folder layout, parameterization, validation contract, operator PR checklist |
| [Accelerators & tuning](dev/accelerators.md) | NVIDIA vs. AMD split, 4-role vendor layout, Model C autotuning, target detection |
| [Testing & debugging](dev/testing-and-bugs.md) | Kernel bug triage, test seams, offline compile gotchas, automated guardrails |
| [Environments](environments.md) | CUDA/ROCm environment setup, compiler caches, ROCm regression runner |
| [Benchmarks](../benchmarks/README.md) | Benchmark suite, measurement protocol, offline autotuner CLI |
| [VERSIONING.md](../VERSIONING.md) | Release policy and public package compatibility boundaries |
| Other `docs/*.md` | Strictly caller-facing API contracts ([attention](attention.md), [cache](cache.md), [weights](weights.md)) |
| Module `__init__.py` & symbol docstrings | Internal package maps and operator/storage contracts |

## Reviews

Non-trivial changes finish with a **Pass 1 → blind Pass 2 (Simplify-after-Green)** pass
(policy and trigger rules in [AGENTS.md](../AGENTS.md#workflow-and-validation)):

1. **Pass 1 (build to green):** implement the change cleanly and pass all relevant checks.
2. **Blind Pass 2 (Simplify-after-Green):** **zoom out first**—check whether the overall
   size and machinery fit the Containment Tier and can be solved in less code by deleting
   speculative abstractions, redundant helpers, or defensive boilerplate. Verify every
   claim against code before editing; tighten real gaps in tests, guardrails, and doc/link
   consistency; reject out-of-scope churn; and re-run validation.

Apply these review lenses during Pass 2:

1. **Architecture & Simplicity (always):** verify one-way layer DAG, feature fire doors,
   vendor walls, concrete ownership over proxy wrappers/speculative abstractions,
   single-source knobs, and zero quirks pushed into shared core, dead code, or weakened
   guardrails/tests.
2. **GPU Correctness & Compile Safety (ops, kernels, `custom_op`s, weight storage):**
   metadata validated once before mutating caller storage, zero host readbacks or stream
   syncs on inference/wrap paths, `device_context` on every native launch, `reference.py`
   parity, `torch.compile(fullgraph=True, dynamic=True)` + `opcheck`, aliasing/guard-region
   safety, fast-path verification (no silent fallback), and register-spill/SMEM budgets.
3. **Cross-Vendor Parity (`_nvidia/`, `_amd/`, tuning, shared `dispatch.py`):** shared
   orchestration stays vendor-agnostic, hardware predicates stay inside
   `_nvidia/`/`_amd/`/`_triton/`, and `tuning.json` provenance + `validate_tuning`
   invariants hold across supported NVIDIA and RDNA4 targets.

## Checks, commits & PRs

In the default CUDA environment (verify `triton.__version__` is `3.9.x`):

```shell
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run --no-project --python 3.14 scripts/audit_dependencies.py  # when uv.lock changes
uv build
# Inspect live coupling hotspots, import chains, and test-only src/ symbols:
# uv run python -m tests.architecture --report
# Regenerate ARCHITECTURE.md after architecture, custom_op, or ratchet changes:
# uv run python -m tests.architecture --write-doc
# Regenerate tests/public_api_snapshot.txt after intentional public API or custom_op changes:
# UPDATE_API_SNAPSHOT=1 uv run pytest tests/architecture
```

- **Supply-chain & CI:** Commit `uv.lock`, install with `--locked`, keep dev/test tools in
  `[dependency-groups]`, and respect the 7-day cooldown in
  [`dependabot.yml`](../.github/dependabot.yml) unless patching an active advisory. Run
  `scripts/audit_dependencies.py` whenever `uv.lock` changes.
- **Commits:** Conventional Commits (`<type>(<scope>): <imperative subject>` `<= 72` chars, e.g. `feat(ops): ...`, `fix(amd): ...`, `perf(cache): ...`, `refactor(autotune): ...`; add `!` for breaking changes) with a 72-column body explaining *why*.
- **PRs:** Lead with a short plain-English TL;DR (problem, design, caller impact), then list checks/hardware used, any unvalidated target/OS, and any change to `REGISTERED_CUSTOM_OPS` or legacy allowlists.
- **Changelog:** Add a 1–2 sentence caller-impact bullet under `## [Unreleased]` in `CHANGELOG.md` for observable API, behavior, numerical, perf, mutation, or storage changes. See [VERSIONING.md](../VERSIONING.md) for releases.
