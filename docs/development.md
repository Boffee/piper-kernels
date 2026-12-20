# Developing Piper Kernels

[README](../README.md) · [AGENTS.md](../AGENTS.md) · [Environments](environments.md) ·
[Benchmarks](../benchmarks/README.md) · [Versioning](../VERSIONING.md)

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
2. **Bouncer (`validation.py`):** Validates shapes, dtypes, devices, and aliasing once in Python.
3. **Orchestration (`dispatch.py`):** Shared Python chunking, scratch buffers, and coarse vendor routing.
4. **Vendor backend (`_nvidia/backend.py`, `_amd/backend.py`) & tuning (`tuning.py`):** Single vendor entry point plus Triton-free GPU schedule selection.
5. **Compute kernels (`kernels/`, `_nvidia/`, `_amd/`):** Triton/Gluon kernels wrapped in `device_context`.

### Where things live today

| Area | Owns | Notes |
|---|---|---|
| `attention/` | `piper_attention`, `projected_attention`, `prepare_attention_qkv`, `SparsePiperConfig` / `sparse_piper_attention`, `TrellisKVPagePool` / `trellis_attention`, `SparseIndexerKeyCache` / `sparse_indexer_topk`, `merge_attention_lse`, coarse residual | Standalone 4-role features (`_piper/`, `_qkv_prepare/`, `_sparse_indexer/`, `_trellis_kv/`), 3-role `_lse_merge/`, plus `_projected/` orchestrating dense/sparse ConvRot projections. |
| `ops/` | `prepare_input`, `linear_*`, `ffn`, `moe_ffn`, `moe_router`, `conv3d`, `rms_norm`, `hc_gate_mix`, `hc_prepare`, `mhc_prepare`, `stream_combine`, `stream_step`, `causal_conv1d`, `grouped_dynamic_conv1d`, `gated_delta_net`, `softplus_decay_gates`, `vocab_topk`, `top_k_top_p_sample`, `speculative_verify`, `candidate_selector` | All tuned ops follow the 4-role layout; Hyper-Connections and multi-stream residual ops live in `_hyper_connections/` (keep `_recurrent/` focused on recurrent/sequence ops). |
| `weights/` | `ConvRotInt8Tensor`, `ConvRotTrellisTensor`, `QuantizedWeight`, sharding, `weights.trellis` codec | Generic `from_hp` encoding lives here; calibration capture and model planners live outside this repo. |
| `collectives/` | Single-node (2–4 GPU) Triton collectives (`all_reduce`, `reduce_scatter`, `all_gather`, `barrier`) over `CollectiveMailbox` | Self-contained Layer 1 domain (depends only on Layer 0). |
| `cache/` | Host-less GPU slot directories (`SlotDirectory` with `policy="ewma"` / `"s3_fifo"`, `slot_directory_storage_specs`, unified `ExchangePlan`, `cache_plan_fetch_`, `cache_plan_put_`, `cache_plan_waves_`, `cache_build_wave_map_`) and GPU↔CPU `HostMailbox` bidirectional slab exchange (`HostMailbox`, `HostMailboxSpecs`, `host_mailbox_specs`, `cache_exchange_slabs_`) | Self-contained Layer 1 domain (depends only on Layer 0). |
| Layer 0 (`_*`) | Triton runtime/targets & collective primitives, SymFloat-safe `_validation.py`, residual add, generalized RMSNorm, input activations, stochastic rounding | Put shared boundary helpers and cross-feature `@triton.jit` fusion primitives here. |

## Task guides (open only what you need)

| When you are… | Open |
|---|---|
| Adding or changing an operator, layout, or validation | [Writing operators](dev/writing-ops.md) |
| Splitting or tuning NVIDIA vs. AMD kernels | [Accelerators & tuning](dev/accelerators.md) |
| Writing tests or debugging a kernel failure | [Testing & debugging](dev/testing-and-bugs.md) |
| Setting up CUDA, ROCm, or compiler caches | [Environments](environments.md) |
| Measuring speed/quality or running offline tuners | [Benchmarks](../benchmarks/README.md) |

## Checks, commits & PRs

In the default CUDA environment (verify `triton.__version__` is `3.9.x`):

```shell
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv build
# Regenerate tests/public_api_snapshot.txt after intentional public API or custom_op changes:
# UPDATE_API_SNAPSHOT=1 uv run pytest tests/architecture
```

- **Commits:** Imperative subject `<= 72` chars (no `feat:` prefix), 72-column body explaining why.
- **PRs:** Lead with a short plain-English TL;DR (problem, design, caller impact), then list checks/hardware used, any unvalidated target/OS, and any change to `_REGISTERED_CUSTOM_OPS` or legacy allowlists.
- **Changelog:** Add a 1–2 sentence caller-impact bullet under `## [Unreleased]` in `CHANGELOG.md` for observable API, behavior, numerical, perf, mutation, or storage changes. See [VERSIONING.md](../VERSIONING.md) for releases.
