<!-- AUTO-GENERATED from tests/architecture/ by uv run python -m tests.architecture --write-doc -->
<!-- Do not edit by hand; run: uv run python -m tests.architecture --write-doc -->

# Architecture

Piper Kernels enforces a closed-world, strictly acyclic module DAG defined in [`tests/architecture/`](tests/architecture/). See [`docs/development.md`](docs/development.md) for templates, validation contracts, gotchas, and commands, or run `uv run python -m tests.architecture --report` for the live Restructuring X-Ray.

## Layered Dependency DAG

Dependencies flow strictly top-to-bottom across layers with zero Layer 1 peer edges (transitive shortcuts omitted in the diagram; exact direct dependencies are listed in the table below).

```mermaid
flowchart TD
    subgraph layer_3["Layer 3 — Attention"]
        attention["attention/"]
    end
    subgraph layer_2["Layer 2 — Operators"]
        ops["ops/"]
    end
    subgraph layer_1["Layer 1 — Storage, Collectives & Cache"]
        weights["weights/"]
        collectives["collectives/"]
        cache["cache/"]
    end
    subgraph layer_0["Layer 0 — Shared Toolboxes"]
        l0_shared["L0 shared (_input_activations, _norm, _residual, _source_hash, _stochastic_quantization)"]
        l0_zero["L0 zero-dep (_triton, _tuning, _validation)"]
    end
    attention --> ops
    ops --> collectives
    ops --> weights
    cache --> l0_zero
    collectives --> l0_shared
    weights --> l0_shared
    l0_shared --> l0_zero
```

## Domains & Public Packages

| Layer | Area | Public packages | Direct layer deps |
|---:|---|---|---|
| L3 | `attention/` | `piper_kernels.attention` | `ops`, `weights`, `l0_shared`, `l0_zero` |
| L2 | `ops/` | `piper_kernels.ops` | `collectives`, `weights`, `l0_shared`, `l0_zero` |
| L1 | `weights/` | `piper_kernels.weights`, `piper_kernels.weights.trellis` | `l0_shared`, `l0_zero` |
| L1 | `collectives/` | `piper_kernels.collectives` | `l0_shared`, `l0_zero` |
| L1 | `cache/` | `piper_kernels.cache` | `l0_zero` |
| L0 | `_input_activations`, `_norm`, `_residual`, `_source_hash`, `_stochastic_quantization` | internal only | `l0_zero` |
| L0 | `_triton`, `_tuning`, `_validation` | internal only | — |

- **Public entry packages (7):** `piper_kernels`, `piper_kernels.attention`, `piper_kernels.cache`, `piper_kernels.collectives`, `piper_kernels.ops`, `piper_kernels.weights`, `piper_kernels.weights.trellis`

## Closed-World Features & Containment

Every directory under [`src/piper_kernels/`](src/piper_kernels/) belongs to an explicit archetype in [`test_archetypes.py`](tests/architecture/test_archetypes.py) and obeys feature fire doors and vendor walls in [`test_containment.py`](tests/architecture/test_containment.py):

- **4-role tuned features (15):** `attention/_piper` (+ `_budget.py`, `_coarse.py`, `_prepared.py`, `_routing.py`), `attention/_projected/convrot/int8_piper` (+ `_config.py`, `_pipeline.py`, `_projection_validation.py`), `attention/_qkv_prepare`, `attention/_ring_kv`, `attention/_sparse_indexer` (+ `_cache.py`), `attention/_trellis_kv` (+ `_overlap.py`, `_pool.py`), `cache/_slot_cache`, `ops/_conv3d/convrot/int8`, `ops/_hyper_connections` (+ `_hc_int8_dispatch.py`, `_stream_dispatch.py`), `ops/_linear/convrot/int8`, `ops/_linear/convrot/trellis`, `ops/_moe` (+ `_decode_dispatch.py`, `_prefill_dispatch.py`), `ops/_moe_router`, `ops/_recurrent` (+ `_conv1d_dispatch.py`, `_gdn_chunk_dispatch.py`), `ops/_sampling`
- **3-role features & format routers (8):** `attention/_lse_merge`, `attention/_projected`, `collectives/_collectives`, `ops/_candidate_selector`, `ops/_conv3d`, `ops/_dynamic_conv`, `ops/_ffn`, `ops/_linear`
- **Allowed composite feature edges (5):** `piper_kernels.attention._projected` → `piper_kernels.attention._piper`, `piper_kernels.attention._projected` → `piper_kernels.attention._qkv_prepare`, `piper_kernels.attention._projected` → `piper_kernels.ops._linear`, `piper_kernels.ops._ffn` → `piper_kernels.ops._linear`, `piper_kernels.ops._moe` → `piper_kernels.ops._linear`
- **Shared internal toolboxes (17):** `piper_kernels._input_activations`, `piper_kernels._norm`, `piper_kernels._residual`, `piper_kernels._source_hash`, `piper_kernels._stochastic_quantization`, `piper_kernels._triton`, `piper_kernels._tuning`, `piper_kernels._validation`, `piper_kernels.attention._kernels`, `piper_kernels.attention._validation`, `piper_kernels.weights._convrot`, `piper_kernels.weights._dispatch`, `piper_kernels.weights._matmul`, `piper_kernels.weights._storage`, `piper_kernels.weights._update`, `piper_kernels.weights._views`, `piper_kernels.weights.trellis`

## Registered Custom Ops (41)

Exact manifest enforced by `REGISTERED_CUSTOM_OPS` in [`test_containment.py`](tests/architecture/test_containment.py) (Inductor FX passes are banned):

`piper_kernels::cache_build_wave_map_`, `piper_kernels::cache_exchange_slabs_`, `piper_kernels::cache_plan_fetch_`, `piper_kernels::cache_plan_s3_fifo_fetch_`, `piper_kernels::cache_plan_s3_fifo_put_`, `piper_kernels::cache_plan_waves_`, `piper_kernels::candidate_selector`, `piper_kernels::causal_conv1d`, `piper_kernels::convrot_int8_add_`, `piper_kernels::convrot_int8_addmm_`, `piper_kernels::convrot_int8_conv3d`, `piper_kernels::convrot_int8_ffn`, `piper_kernels::convrot_int8_ffn_update_`, `piper_kernels::convrot_int8_linear`, `piper_kernels::convrot_int8_linear_prepared`, `piper_kernels::convrot_int8_linear_projections`, `piper_kernels::convrot_int8_piper_project_key`, `piper_kernels::convrot_int8_piper_project_value`, `piper_kernels::convrot_int8_piper_projected_query_attention_output`, `piper_kernels::convrot_int8_piper_projected_query_attention_residual_add_`, `piper_kernels::convrot_int8_prepare_input`, `piper_kernels::convrot_trellis_linear`, `piper_kernels::convrot_trellis_linear_projections`, `piper_kernels::gated_delta_net`, `piper_kernels::grouped_dynamic_conv1d`, `piper_kernels::grouped_dynamic_conv1d_residual_`, `piper_kernels::hc_prepare`, `piper_kernels::linear_projections`, `piper_kernels::moe_ffn`, `piper_kernels::moe_ffn_`, `piper_kernels::moe_router`, `piper_kernels::piper_attention`, `piper_kernels::prepare_attention_qkv`, `piper_kernels::ring_kv_attention`, `piper_kernels::sparse_indexer_topk`, `piper_kernels::sparse_piper_attention`, `piper_kernels::speculative_verify`, `piper_kernels::top_k_top_p_sample`, `piper_kernels::trellis_attention`, `piper_kernels::trellis_kv_freeze_pages_`, `piper_kernels::vocab_topk`

## Enforced Guardrails & Positive Manifests

Zero-allowlist CI checks (enforced in [`tests/architecture/`](tests/architecture/)): 0 internal import cycles, 0 unreachable symbols, 0 pure pass-through callables, 0 function/class definitions in `__init__.py`, concrete behavioral inheritance depth ≤ 1, 0 private `@runtime_checkable` protocols, 0 unblessed private-plumbing imports in `tests/` or `benchmarks/`, and 0 private-global monkeypatches in `tests/`.

Exact positive manifests in [`test_containment.py`](tests/architecture/test_containment.py) (stale or undocumented entries fail CI):

- **Constructor host-readback helpers (2):** `src/piper_kernels/attention/_piper/_budget.py:_normalize_head_keep_ratios`, `src/piper_kernels/cache/_cache.py:_validate_initial_ids`
- **Triton `always_compile` allowlist (1):** `tests/_nvidia_resources.py`
