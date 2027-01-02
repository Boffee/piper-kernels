# Changelog

All notable changes to Piper Kernels are documented here. Versions follow the policy in
[VERSIONING.md](VERSIONING.md).

## [Unreleased]

## [0.15.0] - 2027-01-02

### Added

- `piper_kernels.ops`: added `projected_gated_delta_net` to execute optional `input_norm`,
  optional `input_mask`, sibling input projections (`qkv_weight`, optional `z_weight`,
  optional `a_weight`, `b_weight`), optional causal depthwise 1-D convolution, Gated
  DeltaNet / Gated DeltaProduct recurrence, optional per-head `out_norm` and gating,
  `o_weight` output projection, and optional gated/indexed `residual` / `out` in aligned
  64-token time windows bounded by `workspace_bytes` — supporting unquantized,
  `ConvRotInt8Tensor`, `ConvRotTrellisTensor`, and mixed weights, cached LLM `state` /
  `conv_state` / `pending_*`, `unfused_linear_inputs()`, `torch.compile(fullgraph=True,
  dynamic=True)`, and CUDA graphs without adding new `custom_op`s or GPU kernels.
- `piper_kernels.attention`: added `AttentionStream` and `joint_projected_attention` for
  multi-stream (MMDiT) dense and block-sparse projected attention on top of the unified
  streaming GPU engine — supporting per-stream weights (unquantized, `ConvRotInt8Tensor`,
  `ConvRotTrellisTensor`, or mixed across streams), pre-attention `norm`, `q_norm`/`k_norm`,
  RoPE, `attn_gate` / `attn_gate_weight`, partial-stream sparse coarse gates, residuals,
  empty streams (`S_i == 0`), zero-copy unaligned dense streams via K64 `block_lengths`,
  `torch.compile(fullgraph=True, dynamic=True)`, and CUDA graphs without adding new
  `custom_op`s or GPU kernels.
- `piper_kernels.weights`: added zero-copy 3-D `dim=0` slot indexing (`w[i]` / `select(0, i)`,
  `w[a:b]` / `narrow(0, ...)` with `step=1`, and `torch.unbind(w, 0)` / iteration) across
  untransposed `ConvRotInt8Tensor`, uniform `ConvRotTrellisTensor` (`row_offsets=None`),
  per-slot/per-row/blockwise `Fp8Tensor`, `Mxfp4Tensor`, and `Mxfp8Tensor` (including
  outer-strided 3-D slabs, `meta`/`FakeTensor`, and intermediate views inside
  `torch.compile(fullgraph=True, dynamic=True)`); variable-row 3-D `ConvRotTrellisTensor`
  (`row_offsets is not None`), shared global-scalar 3-D `Fp8Tensor`, non-`dim=0`, `step != 1`,
  transposed, and 2-D/5-D indexing raise `NotImplementedError` (with zero host readbacks).
- `piper_kernels.ops`: added the opt-in eager context manager `unfused_linear_inputs(enabled=True)`
  so linear-bearing operators (`prepare_input`, `linear`, `linear_projections`, `ffn`, `moe_ffn`,
  `projected_attention`, and all `prepare_for=` producers `moe_router`, `ring_kv_attention`,
  `trellis_attention`, and `grouped_dynamic_conv1d`) materialize pre-linear transforms (`norm`,
  `input_gate`, `activation`) in floating point and route 2-D projections through
  `torch.nn.functional.linear` while executing natively on unquantized, `ConvRotInt8Tensor`, and
  `ConvRotTrellisTensor` weights without dequantizing weights.

### Changed

- `piper_kernels.ops`: retired AMD's separate `int8_residual_gemm_amd_kernel` stack
  (`_amd/kernels/residual.py`, `AmdResidualLaunch`, `_supports_residual_tile`, and the
  `LDS_ONLY_FENCE_SCHEDULING_BARRIER_ALLOWLIST` entry) and NVIDIA's duplicate
  `_nvidia/kernels/residual.py` / `launch_triton_residual_gemm` wrappers in favor of the
  single shared Triton `int8_residual_gemm_kernel` / `int8_dynamic_m_residual_gemm_kernel`
  (adding `accumulator_seed` support and `do_not_specialize` on residual row metadata) and
  shared `launch_int8_residual_gemm` in `ops/_linear/convrot/int8/_launch.py` — fixing
  fused residual GEMM dispatch on AMD for unaligned / small-`K` shapes (including
  `projected_gated_delta_net`'s 2-D residual gate), delivering up to **1.14×** faster RDNA4
  fused residual projections with zero VGPR/SGPR/scratch spills across all 16-aligned RDNA4
  production tiles (and non-16-aligned `N` non-reusable updates), and refreshing unchanged
  `convrot_int8_linear` / `moe` `gfx1201` and `sm120` autotune provenance hashes.
- NVIDIA `sm120` tuning tables: refreshed all 66 stale NVIDIA Blackwell (`sm120`) autotune
  stages on RTX 5090 (Triton 3.9, PyTorch 2.15) to 72/72 `FRESH` with zero register/scratch
  spills across all 12 updated operator tables — eliminating a 4B register spill in
  `sparse_indexer.score_hist` (`head_dim=128`) and picking up speedups and refreshed Pareto
  cost models in `trellis_linear.gemm`, `moe.trellis_gemm`, `hyper_connections.int8_*`,
  `convrot_int8_conv3d.preparation`, `convrot_int8_linear.gemm`, and `ring_kv.attn_d64`.
- `piper_kernels.attention`: unified INT8 `sparse_indexer_topk` decode `score_hist` head cap at
  `FUSED_SCORE_HIST_MAX_H = 64` across AMD RDNA4 and NVIDIA (removing the per-vendor
  `fused_score_hist_max_h` field from `RadixVendorPolicy` and `SparseIndexerRadixPlan`, lifting
  AMD from `H <= 16` to `H <= 64` with zero spills for **1.04×–1.44×** faster `H=32/64` decode
  on RX 9070 XT, expanding offline `gfx1200`/`gfx1201` compile and autotune harness coverage to
  `H=64`, and refreshing `sparse_indexer` `gfx1201` tuning).
- `piper_kernels.weights.trellis`, `tests/weights`: split immutable Trellis v4 format constants
  into `weights/trellis/_constants.py` so GPU kernel modules no longer pull host-side
  `weights/trellis/_layout.py` validation edits into autotune source-hash closures (refreshing
  the 16 unchanged-kernel `gfx1201` `moe` / `trellis_linear` provenance hashes to 70/70
  `FRESH`), and gated the NVIDIA-only `ConvRotTrellisTensor.from_hp` assertion in
  `tests/weights/test_slot_indexing.py` behind `supports_encoder_device` for ROCm parity.
- `scripts/autotune`, AMD `gfx1201` tuning tables: refreshed all 65 stale AMD RDNA4 (`gfx1201`)
  autotune stages on RX 9070 XT to 70/70 `FRESH` with zero register/scratch spills across all
  12 updated operator tables (picking up speedups in `hyper_connections.mhc_proj` / `tc_down` /
  `tc_max_rows`, `moe.weighted_reduce` / `trellis_gemm`, `moe_router.topk`,
  `convrot_int8_conv3d`, `trellis_kv.tail_d128`, and `trellis_linear.gemv` / `gemm_max_rows`),
  removed the `_WARM_GRAPH_LIGHT_KERNEL_MS` warmup-floor discontinuity in `bench_cudagraph_ms`
  so multi-launch cold-weight/page-table rings always get full 40 ms boost-clock warmup, and
  switched `tune_stage` to lazy rank-ordered spill precompilation/verification for top-K
  finalists.
- `piper_kernels.weights`: accepted any untransposed `QuantizedWeight` (`ConvRotInt8Tensor`,
  `Fp8Tensor`, `Mxfp4Tensor`, `Mxfp8Tensor`, and `ConvRotTrellisTensor`) directly in
  `ConvRotTrellisTensor.from_hp` and `ConvRotInt8Tensor.from_hp` via bounded-VRAM chunked FP32
  streaming (including a zero-rotation rotated-space fast path when ConvRot sources match
  `group_size`), avoiding full BF16/FP32 weight materialization in VRAM and host RAM; aligned
  `ConvRotInt8Tensor.from_hp` finiteness checks to fail closed on 2-D, 3-D, and 5-D materialized
  inputs alike.
- `piper_kernels.attention`, `piper_kernels._residual`, `piper_kernels.ops`: eliminated eager
  VRAM regressions in streaming `projected_attention` by upgrading `apply_optional_residual` to
  zero-scratch Triton updates on eager GPU, adding fused `residual_add=` epilogue dispatch to
  `execute_validated_linear_prepared` (fusing `o_proj` + residual into one kernel for ConvRot
  INT8 with zero `proj_chunk` allocation and zero FP32 scratch across ConvRot Trellis and
  unquantized weights), permitting aligned in-place `out=x` / `residual=x, out=x` /
  `residual=r, out=x` via shared `is_aligned_inplace_pair`, and streaming K and V in bounded
  K64-aligned chunks via `out=` + `global_block_offset` across both NVIDIA Triton and AMD RDNA4
  Gluon preparation kernels (cutting peak extra VRAM by 32%–65% across 16K–110K contexts while
  speeding up in-place residual attention by 5%–13%).
- `piper_kernels.attention`: retired and removed the superseded `convrot/int8_piper` fused
  projection stack and its four internal `piper_kernels::convrot_int8_piper_*` `custom_op`s,
  routing all `projected_attention` weight formats and head dimensions (`64`, `128`, `256`)
  through the single unified streaming + fused-prep GPU path and updating
  `tests/public_api_snapshot.txt` and `ARCHITECTURE.md`.
- `piper_kernels.attention`: extended streaming K/V-once, Q-chunked INT8 execution on the general
  `projected_attention` GPU path to block-sparse attention (both `routing="minmax"` and
  `routing="mean"` with fused QK-RMSNorm+RoPE and fused block summaries directly in NVIDIA
  Triton and AMD RDNA4 Gluon preparation kernels, per-chunk projected `coarse_gate_weight` /
  sliced `coarse_gate` fused inside `piper_attention`, `block_lengths`, `force_block_indices`
  including zero-ratio routes, and direct `out` reuse), enabled fused `routing="mean"`
  preparation in `sparse_piper_attention`, trimmed single-projection `PreparedActivation` host
  overhead, added per-operand summary emission to `prepare_key` / `prepare_query`, and subtiled
  `head_dim=128` NVIDIA prep kernels for zero-spill `num_warps=2` execution with re-tuned
  `sm120` `piper_attention.prep` configs.
- `piper_kernels.attention`: fused optional per-head FP32 RMSNorm (weighted, `weight_offset`,
  or weightless) and full/partial split-half RoPE directly into NVIDIA Triton and AMD RDNA4
  Gluon unified Piper Q/K preparation kernels (`0 B` register spills across `sm80`–`sm121` and
  `gfx1200`/`gfx1201`), and wired streaming dense and eager sparse `projected_attention`
  general paths to skip separate `prepare_attention_qkv` launches and intermediate BF16/FP16
  Q/K buffers.
- `piper_kernels.attention`: unified NVIDIA Piper Q/K/V preparation kernels with symmetric
  per-operand preparation across NVIDIA and AMD RDNA4, removed legacy `qk_quantization`
  internals, and upgraded the general `projected_attention` dense GPU path to stream K and V
  once into Piper INT8 with an 8,192-row query-chunk cap and direct output-buffer reuse—cutting
  long-context `head_dim=256` and BF16 peak extra VRAM by ~2.3–3.4x and reducing tight-workspace
  overhead.
- **AMD RDNA4 wave-cliff & LDS-only fence unification:** collapsed `rdna4_wave32_grid_x`,
  `dodge_rdna4_wave_cliff`, and five ad-hoc `pad_ctas` overrides into one silicon-verified,
  SymInt-safe `dodge_rdna4_wave_cliff(grid_x, waves_per_cta, *, grid_other=1, target=None,
  num_wgps=0)` helper (decoupled from ConvRot `use_warp32`), extending wave-cliff dodging to
  `_norm` (up to 3.6× faster at cliff row counts on RX 9070 XT), `_hyper_connections` stream
  ops, `_dynamic_conv`, and `_moe_router`. Removed static `lds_only_fences` plan-field
  plumbing from 10 feature contracts/planners, added `extra_attrs` and `torch.device` support
  to `lds_only_fence_options`, enabled LDS-only fences across all remaining safe multi-warp
  barrier kernels, and added permanent AST guardrails in `tests/architecture/` enforcing
  coverage and blocking unconditional opt-ins on `tl.debug_barrier()` / `scope="sys"` kernels.
- **Unified weight dequantization, FP8 decode & autotune hash decoupling:** unified ConvRot
  INT8, FP8, and MXFP4/MXFP8 dequantization and ConvRot input rotation onto shared
  `select_row_tile_config`, single-launch 1-D `(total_tiles,)` grids (no 65,535 `gridDim.y`/`z`
  ceiling on wide rows or high-slot 3-D weights), masked `warp32` Hadamard rotation, and 0-LDS
  vector/packed stores (2.2×–3.8× faster dequantization and up to 6.4× faster small-width
  rotation on RX 9070 XT `gfx1201`, with naturally aligned scalar fallback for unaligned MXFP4
  outputs); simplified `_triton/fp8.py`
  to use native `tl.float8e5` everywhere, native `tl.float8e4nv` on Ada/Blackwell
  (`AcceleratorTarget.supports_native_fp8_cvt`), and a compact bit-exact E4M3FN decode
  otherwise; deleted dead ConvRot plumbing (`_addmm_batched_`, `fused_preparation_warps`,
  unused `LinearExecutionPlan.*_num_warps` fields) and pre-rotated LoRA `mat2` once on host
  (2.75× faster `addmm_` on RX 9070 XT); split overloaded `_input_activations` and
  `weights/_convrot` kernel modules to break the 37-stage autotune source-hash cascade.
- **AMD RDNA4 ConvRot INT8 linear & SwiGLU scheduling:** generalized RDNA4 paired and fused
  SwiGLU projections to execute at the exact selected `WaveSchedule` tile (removing the hardcoded
  `128x(128*2)x64` override and small-M `block_k`/`num_stages` heuristics), unbundled partial-M
  and N/K alignment in shared INT8 GEMM, and re-tuned `gfx1201` on RX 9070 XT—eliminating the
  ~2.1× `M=96..128` SwiGLU FFN cliff (1.57–1.67× faster at `M=96..128`, 1.15–1.20× at
  `M=192..256`, and 1.04–1.05× at `M=1024..2048` with fused SwiGLU down to `M=1..32`).

### Fixed

- `piper_kernels.weights`: hardened `QuantizedWeight.copy_` to validate destination mutability
  (including mixed inference-mode buffers) and multi-buffer storage overlap before mutating any
  storage tensor, preventing partial or cross-tensor corruption on overlapping byte-slab copies
  while skipping redundant identical self-copies; removed redundant `unsupported_operation_dispatch`
  registrations on `ConvRotTrellisTensor`.

## [0.14.2] - 2027-01-01

### Changed

- **Breaking (`HostMailbox`):** unified `HostMailbox` fault signaling onto a dedicated 64-byte
  ring-trailer cacheline (`HostMailboxSpecs.off_fault = num_slots * slot_bytes`,
  `ring_bytes = off_fault + 64`, packed `(seq << 8) | fault_code`) so host workers and
  zero-sync status checks immediately observe all GPU timeouts, host NACKs, and split-phase
  misuse faults; collapsed GPU `HostMailbox.state` from `int64[4]` to `int64[3]`
  (`[seq, arrive, active_seq]` with `-2` as the poison sentinel) and removed the VRAM-only
  `HostMailbox.status` property, saving one VRAM state load per doorbell and copy CTA; updated
  `tests/public_api_snapshot.txt`.
- **Breaking (`projected_attention`):** removed `attention` (`"piper"` / `"sdpa"`) and
  `ProjectedAttentionBackend` from `piper_kernels.attention.projected_attention`; the operator is
  now strictly GPU FP16/BF16 inference-only Piper Attention (`head_dim` 64, 128, or 256 on
  supported NVIDIA SM8x/SM12x and AMD RDNA4 GPUs, plus `meta`/`FakeTensorMode` tracing) matching
  `piper_attention`, `ffn`, and `moe_ffn`, updated `tests/public_api_snapshot.txt` and
  `ARCHITECTURE.md`.

### Added

- `piper_kernels.attention`: modernized `projected_attention` with optional pre-attention
  `norm: Norm | None` (RMSNorm/LayerNorm, `weight_offset`, 2-D grouped `[G, D]`, `.gated()`, and
  `.modulated()` AdaLN/FiLM fused directly into ConvRot INT8 input preparation), projected
  attention gate (`attn_gate_weight` and `attn_gate_bias`, per-head or elementwise, fused into
  ConvRot `o_proj` prep), fused `prepare_attention_qkv` QK-Norm+RoPE on the general GPU path,
  and K/V-once, Q-chunked `workspace_bytes` execution across `head_dim=64/128/256`, unquantized,
  `ConvRotInt8Tensor`, `ConvRotTrellisTensor`, and mixed weights.

### Fixed

- `piper_kernels.weights`: bounded `TrellisHessian.from_hessian` small-`K` (`K <= 2048`)
  factorization chunks to at most 32,768 batched rows (preserving 16 slots / 256 MiB at
  `K = 2048` while capping `K = 1024` at 32 slots and `K = 512` at 64 slots), preventing
  ROCm `hipblasStrsmBatched` workspace crashes on large MoE expert batches.
- `piper_kernels.ops`: preserved global memory barrier waits in `gdn_recurrent_kernel` on
  AMD RDNA4 when single-CTA (`gqa_ratio == 1`, `grid_v == 1`) `pending_*` writeback runs
  (`update_pending=True`).
- `piper_kernels.ops`: kept `use_warp32` enabled on fused `all_reduce` + `prepare_input`
  across RDNA4 wave-cliff row counts, enabled RDNA4 128-row paired/SwiGLU and fused
  residual ConvRot INT8 fast paths uniformly across `gfx1200` and `gfx1201` (fixing a
  latent 3-VGPR spill in `int8_paired_gemm_amd_kernel` when `accumulator_seed == 0`), and
  removed the drifted hardcoded test list from `scripts/run_rocm_regressions.py` so ROCm
  regressions automatically run the full GPU suite.

## [0.14.1] - 2026-12-31

### Added

- `piper_kernels.ops`: added exact `erf`-based `Activation.gelu(*, input_softcap=None)`
  (matching `F.gelu(..., approximate="none")`) across `Activation`, `ffn`, `moe_ffn`,
  `prepare_input`, and `linear_projections`, and added optional pre-FFN `norm: Norm | None`
  to `ffn` (supporting `Norm.rms`, `Norm.layer`, 2-D grouped `[G, D]` norms with `[..., G, D]`
  or flattened `[..., G * D]` inputs, `.gated()`, and `.modulated()` AdaLN/FiLM) fusing
  normalization directly into per-chunk `ConvRot + INT8` preparation without materializing a
  full-sequence normalized activation buffer; updated `tests/public_api_snapshot.txt`.

### Changed

- **Breaking (`projected_attention`):** removed `head_slices` from
  `piper_kernels.attention.projected_attention` (split head-group weights and call
  `projected_attention` per group with shared `prepare_input` and `residual=out, out=out`
  instead), removed unused internal `head_slice_index`/`num_head_slices` and partial
  row-block plumbing from `convrot_int8_piper`, and updated `tests/public_api_snapshot.txt`.
- `piper_kernels.attention`: enabled non-zero `weight_offset` on per-head `q_norm` /
  `k_norm` `Norm.rms` specs (e.g., `Norm.rms(w, weight_offset=1.0)`) on the fused ConvRot
  INT8 `projected_attention` fast path by folding `weight.to(float32) + weight_offset`
  (preserving exact FP32 parity, single-frame dynamic `torch.compile` for captured `Norm`
  specs, and CUDA Graph replay).
- `piper_kernels.weights`: accelerated Hessian-calibrated Trellis v4 encoding with zero
  quality loss by fusing intra-block Schur `m_b` refitting (and Block-LDLQ delta emission)
  into a lower-triangular `tf32x3` Triton kernel (`trellis_encode_refit_scale_schur_kernel`,
  0 register spills across SM80–SM120, ~2.7–11x faster across `block_size=16..256`),
  simplifying `_refit_row_scale_hessian` via the exact Block-LDLQ residual identity
  (halving `K x K` feedback GEMMs with batched block matmuls and zero-allocation FP64
  reductions, ~2–2.9x faster), eliminating `[num_blocks, 29]` scale-scoring intermediates
  in `trellis_encode_score_multipliers_kernel`, and optimizing `TrellisHessian.from_hessian`
  with L2-aware chunking (up to 256 MiB for `K <= 2048`), zero-copy joint `amin`/`amax`
  scaling, and streamlined out-of-place rotation/symmetrization (~1.85x faster on batched
  `K=2048` MoE Hessians).
- `piper_kernels.attention`: simplified internal `convrot_int8_piper` `custom_op` schemas
  with constant opaque config dataclasses (`KeyProjectionConfig`, `AttentionOutputConfig`)
  in `tests/public_api_snapshot.txt`, unified dense/sparse ConvRot INT8 fast paths and
  live/fake key/value projection validation (closing a missing fake-kernel validation check
  on `convrot_int8_piper_project_value`), and removed unused internal wrapper layers.

## [0.14.0] - 2026-12-31

### Changed

- `piper_kernels.weights`: accelerated high-rate Trellis v4 encoding (`3.0–6.0 bpw`, ~2.7–4.2×
  faster on uniform 4.0–6.0 bpw and ~1.3–2.0× faster on mixed-rate 3-D MoE workloads with
  `<= 0.03 dB` output SQNR delta and zero wire-format or decode changes) via a single-launch
  persistent Gluon SMEM Uniform-2D CSR tail-biting Viterbi kernel backed by a cached 1.03 MiB
  spatial index and integral image over all `2^18` codewords.
- `piper_kernels.weights`: accelerated Trellis v4 encoding across `1.0–6.0 bpw` (~1.2–1.3x
  faster on uniform and variable-rate 3-D MoE workloads) by scaling Stage 3a wrap-overlap
  spans to `ceil(48 / step_bits)` clamped to `[6, 18]` steps, sharing `m_b`-bucket packing
  across the tail-biting overlap and constrained passes, switching the NVIDIA Viterbi
  scheduler to a wave-cost model (avoiding multi-wave cliffs and unlocking `pairs = 8/16`
  in LDLQ), keeping backpointer launches unsplit when they fit in the 512 MiB budget, and
  raising LDLQ chunk / feedback residency budgets (`16,384` rows / `256 MiB` weights /
  `1 GiB` per-slot feedback).
- `piper_kernels.ops`, `piper_kernels.attention`: standardized workspace-bounded prefill
  chunking on a single optional `workspace_bytes: int | None = None` soft scratch cap
  (default 512 MiB) across `gated_delta_net`, `ffn`, `projected_attention`, and `moe_ffn`
  (replacing `chunk_rows` on `ffn` and `projected_attention` and `chunk_rows` /
  `query_chunk_rows` on their `custom_op` schemas). Added balanced 64-token windowed
  execution with FP32 carry-state handoff, windowed fused `causal_conv1d`, and per-window
  unfused output-norm fallback to `gated_delta_net` so long-context prefill bounds scratch
  VRAM with bitwise-identical outputs, updated `tests/public_api_snapshot.txt`.
- `piper_kernels.weights`: decoupled 3-D Block-LDLQ Trellis encoding's per-slot FP32 feedback
  residency budget (512 MiB) from Cholesky factorization's 64 MiB temporary scratch cap and
  removed the `slot_chunk = 1` throttle on strided 3-D weights with shared 2-D Hessians
  (e.g., sliced `gate_up` views), unlocking 2–3x faster 3-D MoE encoding at wide `in_features`.
- `piper_kernels.attention`: made per-head Q/K RMSNorm (`q_norm` / `k_norm`) and split-half
  RoPE (`cos`/`sin`, `kv_cos`/`kv_sin`) independently optional on the fused ConvRot INT8
  `projected_attention` fast path (NVIDIA SM8x/SM12x Gluon, AMD RDNA4 Gluon, and shared
  Triton kernels), keeping no-norm, single-side norm, no-RoPE, and one-sided cross-attention
  RoPE calls on the fused direct-to-INT8 path instead of falling back to the general path;
  widened the internal `convrot_int8_piper` `custom_op` `cos`, `sin`, and `norm_epsilon`
  arguments to nullable types in `tests/public_api_snapshot.txt`.

## [0.13.0] - 2026-12-30

### Changed

- `piper_kernels.weights`: added read-only / transcode-on-load `Fp8Tensor` (`float8_e4m3fn` /
  `float8_e5m2` with global scalar, per-slot scalar, per-row, 1-D column-block, and 2-D
  blockwise `float16`/`bfloat16`/`float32` scales) supporting 2-D and 3-D (including
  outer-strided slab) storage, zero-scratch GPU Triton dequantization
  (`fp8_dequantize_kernel` sharing L0 `decode_fp8_f32` with MXFP8), zero-sync CUDA/HIP
  Graph-safe `transcode(out=...)`, 1-sync finiteness checks on eager `dequantize()`, zero-I/O
  `StoragePlan` operations including misaligned tiled `row_slice_plan` (`GatherSlotSpan`),
  mixed-granularity `cat_plan`/`stack_plan`/`align_storage_layout_plan`, `shard_quantized_weight`,
  `torch.cat`/`torch.stack`, and single-frame dynamic `torch.compile(fullgraph=True, dynamic=True)`.
- `piper_kernels.weights`: added optional `device: torch.device | str | None = None` to
  `ConvRotInt8Tensor.from_hp` and `ConvRotTrellisTensor.from_hp` (matching
  `TrellisHessian.from_hessian`) so CPU and disk mmap-backed high-precision weights stream
  in bounded single-pass chunks directly onto a target GPU without holding the full
  high-precision weight in VRAM, updated `tests/public_api_snapshot.txt`.
- `piper_kernels.weights`: bounded peak quantization and update VRAM across ConvRot INT8 and
  ConvRot Trellis while preserving throughput:
  - Row/slot/channel-chunked `ConvRotInt8Tensor.from_hp` (2-D, 3-D, and 5-D at 16 MiB FP32 per
    chunk, rotating BF16/FP16 directly into FP32 via `rotate_groups(..., dtype=torch.float32)`
    with single-pass `aminmax` scaling, in-place quantization, and zero-alloc `all_finite`
    checks) and row-batched `ConvRotInt8Tensor.add_` (32 MiB workspace, matching `addmm_`),
    reducing `from_hp` peak scratch on large weights by >200x and speeding up GPU quantization
    by >2x via L2 locality and eliminated FP32 pre-casts.
  - Bounded `ConvRotTrellisTensor.from_hp` peak allocated and reserved VRAM (3-7x lower) by
    capping NVIDIA Viterbi geometry to <= 8 MiB/CTA (`viterbi_geometry`), lowering default
    multi-wave backpointer batching to 512 MiB (and honoring explicit `max_backpointer_bytes`
    caps below one wave), switching Viterbi walk states to `int32`, streaming
    `_refit_row_scale_hessian` in 16 MiB FP32 row chunks, lowering LDLQ chunk budgets, and
    capping concurrent multi-rate worker-stream backpointers (<= 512 MiB total, accounting for
    ``m_b``-bucket CTA padding) while preserving worker-stream overlap for small tail buckets.
- `piper_kernels.weights`: added read-only / transcode-on-load OCP MXFP4 (`Mxfp4Tensor`) and
  OCP MXFP8 (`Mxfp8Tensor`) `QuantizedWeight` subclasses supporting 2-D and 3-D (including
  outer-strided slab) storage, zero-scratch GPU Triton dequantization
  (`mxfp_dequantize_kernel`), zero-sync CUDA/HIP Graph-safe `transcode(out=...)`, strict
  finiteness checks on eager `dequantize()`, zero-I/O `StoragePlan` operations
  (`row_slice_plan`, `col_slice_plan`, `slot_slice_plans`, `cat_plan`, `stack_plan`,
  `align_storage_layout_plan`), `shard_quantized_weight`, `torch.cat`/`torch.stack`, and
  single-frame dynamic `torch.compile(fullgraph=True, dynamic=True)`, and generalized
  fixed-layout `QuantizedWeight` defaults (`SlotGrid`-driven slicing/sharding/dim-0 merges,
  `_make_wrapper`, `_transpose`, `_unsqueeze_slot`, `_slot_slice_plans`).
- **Breaking (`projected_attention` `Norm` migration & generalized `all_reduce` / norm cleanup):**
  - Replaced `projected_attention`'s loose `q_norm_weight`, `k_norm_weight`, `qk_norm`, and
    `norm_eps` keyword arguments with `q_norm: Norm | None = None` and
    `k_norm: Norm | None = None` (matching `prepare_attention_qkv`), supporting ungated,
    unmodulated `Norm.rms` (including `weight_offset`) and `Norm.layer` on the general path while
    preserving the fused ConvRot INT8 Q/K projection fast path for `Norm.rms` (`weight_offset=0`,
    `eps > 0`).
  - Generalized `piper_kernels.collectives.all_reduce` and `all_reduce_reference` to fuse
    `Norm.layer`, `.modulated(...)` (AdaLN / FiLM / AdaRMSNorm), and sandwich
    `input_norm=Norm.layer(...)` via shared `_norm` device helpers, removing the RMS-only
    epilogue duplication in `collectives` and the LayerNorm/AdaLN bypass in `ops/_linear`.
  - Shared `apply_core_norm` from `_norm/reference.py` across `qkv_prepare`, `sparse_indexer`,
    `hyper_connections`, and `projected_attention` references, and dropped the redundant
    `has_weight_offset` constexpr from `apply_norm_weight`, `hyper_connections`, and
    `collectives` kernels (refreshing `src_hash` entries in
    `ops/_hyper_connections/_{nvidia,amd}/tuning.json` and
    `ops/_recurrent/_{nvidia,amd}/tuning.json`).
- `piper_kernels.weights`: replaced `QuantizedWeight.transcode_into(target)` with polymorphic
  `QuantizedWeight.transcode(target_type=..., *, out=None)` (supporting both allocating
  `w.transcode(TargetType)` and zero-alloc, zero-sync in-place `w.transcode(out=target)`),
  shared `empty_active(torch.Tensor)` / `dequantize()` on `QuantizedWeight`, and added
  dense `torch.Tensor` transcoding with bounded scratch VRAM on `ConvRotInt8Tensor` (2-D, 3-D
  including outer-strided slabs, and 5-D Conv3D via zero-scratch fused Triton kernel
  `convrot_int8_dequantize_groups_kernel`) and `ConvRotTrellisTensor` (2-D and 3-D, uniform and
  variable-row, <=16 MiB INT8 scratch on GPU) while preserving 2-D
  `ConvRotTrellisTensor -> ConvRotInt8Tensor` transcoding.
- **Breaking (`piper_kernels.ops` normalization redesign & LayerNorm/AdaLN fusion):**
  - Generalized `Norm` into orthogonal core constructors and chainable post-normalization
    modifiers:
    - `Norm.rms(weight=None, *, eps=None, weight_offset=None)` (removed `gate`, `gate_type`,
      `norm_before_gate` kwargs) and new `Norm.layer(weight=None, bias=None, *, eps=None,
      weight_offset=None)` (supporting 1-D LayerNorm, weightless/bias-only LayerNorm, and 2-D
      grouped LayerNorm / token GroupNorm).
    - Chainable, mutually exclusive modifiers: `.gated(gate, *, gate_type="silu",
      norm_before_gate=True)` and `.modulated(scale=None, shift=None, *, indices=None,
      scale_offset=None, python_indexing=True)` supporting AdaLN / AdaLN-Zero (`scale_offset=1.0`,
      including MiniMax-H3 indexed `[N_cond, H] + indices`), FiLM (`scale_offset=0.0`), and
      AdaRMSNorm.
    - Added `Norm.is_gated` and `Norm.is_modulated` properties.
  - Replaced `piper_kernels.ops.rms_norm(...)` with `piper_kernels.ops.norm(input, spec, *,
    residual=None, input_norm=None)` supporting RMSNorm, LayerNorm (1-pass `H <= 8192` and
    numerically stable centered 3-pass `H > 8192`), Token GroupNorm, gated norms, AdaLN / FiLM /
    AdaRMSNorm, and sandwich `input_norm` (both `Norm.rms` and `Norm.layer`).
  - Fused `Norm.layer`, `.gated(...)`, `.modulated(...)` (constant, broadcast, per-row, and
    indexed `[N_cond, H] + indices`), 2-D grouped LayerNorm, and `input_norm=Norm.layer(...)`
    into single-pass ConvRot INT8 / Trellis activation preparation (`prepare_input` and
    `linear_projections`, including mailbox-fused `all_reduce`), with wide `H > 8192` LayerNorm /
    AdaLN routing cleanly through 3-pass `norm_kernel` + ConvRot quantization.
  - Renamed private L0 package `piper_kernels._rms_norm/` → `piper_kernels._norm/` and ConvRot
    norm kernels to `convrot_int8_norm_rotate_quantize_rows_kernel` /
    `convrot_int8_all_reduce_norm_rotate_quantize_rows_kernel`, regenerated
    `tests/public_api_snapshot.txt` and `ARCHITECTURE.md`, and refreshed unchanged-kernel
    `src_hash` provenance entries in `ops/_hyper_connections/_{nvidia,amd}/tuning.json`,
    `attention/_qkv_prepare/_{nvidia,amd}/tuning.json`, and
    `ops/_recurrent/_{nvidia,amd}/tuning.json`.
- `ring_kv_attention` & `trellis_attention`: eliminated `m_pad` / `m_pad_tail` padding from
  Split-KV partial workspaces (`[B, H_eff, split_k, m_real, D]` with masked epilogue stores):
  - `ring_kv_attention`: removed `RingKVPlan.m_pad`, the per-tile `_max_splits` closure in
    `_ring_kv/_planning.py`, and `m_pad` from `ring_kv_split_reduce_kernel` (up to `16x` smaller
    Split-KV workspace at `m_real=1, block_m=16`), updated the manual `sm80` `attn_d256` seed in
    `attention/_ring_kv/_nvidia/tuning.json` (`bm=16` `block_k: 32 -> 16`, `bm=32` `num_warps:
    4 -> 8`), and refreshed all 4 `gfx1201` `ring_kv.*` stages.
  - `trellis_attention`: removed `AttentionPlan.m_pad_tail` and `PreparedStages.m_pad_tail`,
    switched `trellis_kv_live_tail_attn_kernel` to masked compact partial stores with an
    epilogue-only `m_real_tail` parameter (also clearing a pre-existing `4B` `sm120` `d256` unpack
    spill), dropped `m_pad_tail` from `trellis_kv_split_reduce_unrotate_kernel` (`1.016–1.024x`
    faster on unaligned small-`M` RX 9070 XT tail+reduce with up to `16x` smaller workspace), and
    refreshed `gfx1201` `trellis_kv.*` stages (`tail_d128` `bm=32` unlocked zero-spill
    `block_k=32, num_warps=4`, `1.47x`; `fused_tail_max_cap: 64 -> 80`; `73/73` `FRESH`,
    zero-spill).
- Removed dead legacy CU-vs-WGP (`eff_mps` vs `eff_cus`) wave-planner toggles in
  `ops/_hyper_connections/_planning.py` and `ops/_moe_router/_planning.py`, deleted unused
  `WaveSchedule.has_two_term_costs` from `piper_kernels._tuning`, replaced stale `"Model C"`
  terminology across `scripts/autotune/`, `tests/`, and `benchmarks/README.md`, and refreshed
  unchanged-kernel `src_hash` provenance entries for `hyper_connections` (`sm120`/`gfx1201`)
  and `moe_router` (`sm120`/`gfx1201`) tables.
- AMD RDNA4 (`gfx1201` / RX 9070 XT) `ring_kv` V2 calibration + `hyper_connections` & `moe_router`
  autotune refresh (`73/73` stages `FRESH`, zero-spill):
  - `ring_kv_attention`: capped `src/piper_kernels/attention/_ring_kv/_amd/tuning.py` `attn_d256`
    to `block_m_values=(16, 32)` (all `block_m=64` candidates spill on RDNA4) and natively
    autotuned + 2-term calibrated all 4 `ring_kv.*` stages (`reduce` `num_warps: 4 -> 2`,
    `1.07-1.22x`; `attn_d64` `1.43-1.50x` on `bm=32/64`; `attn_d128` `1.30x` on `bm=64`;
    `attn_d256` pruned wave-dominated `bm=32`, `k_ref=6144`, `split_fixed=0.032`).
  - `hyper_connections`: refreshed all 11 stale stages after `#920` (`tc_max_rows: 640 -> null`,
    `1.03x` at `M=2048` and `1.17x` at `M=4096`; `int8_m1_up` `num_stages: 1 -> 2`, `1.06x`).
  - `moe_router`: re-tuned all 6 stages against `#922`'s updated workloads (`tc (32, 16)`
    `block_k: 128 -> 64` `1.03x`, `simt` `block_size: 512 -> 256` `1.03x`, `tc_max_rows:
    448 -> 512` `1.02x`).
- Architecture & host dispatch cleanup:
  - Eliminated the last 6 non-compile/non-reference test-only `src/` symbols (now enforced at `0`
    by `tests/architecture/test_symbol_graph.py::test_no_uncategorized_test_only_symbols_in_src`):
    routed `attention._projected.convrot.int8_piper._{nvidia,amd}.backend._resolve_plan` directly
    through `plan_projection` (dropping redundant `_plan_for_arch` / `_resolve_target_and_arch` /
    `_arch_for_device` helpers), delegated `ops._moe._launch.compile_gluon` to
    `build_kernel_source` (inlining `_with_trellis_offset_overrides`), and renamed
    `_triton/philox.py` to `_triton/philox_reference.py`.
  - Split `ops/_moe/dispatch.py` (`1,350` LOC) into `dispatch.py` (`351` LOC),
    `_decode_dispatch.py` (`485` LOC), and `_prefill_dispatch.py` (`507` LOC) with
    `MoERunOperands` / `Int8InputPreparer` in `contracts.py` and `is_trellis_qdata_aligned` in
    `validation.py`.
  - Split `ops/_linear/dispatch.py` (`1,341` LOC) into `dispatch.py` (`374` LOC),
    `_prepare_dispatch.py` (`714` LOC), and `_norm_dispatch.py` (`331` LOC) with zero
    cross-imports back from `dispatch.py` into preparation helpers.
  - Tightened `tests/architecture/test_roles.py` so `*_dispatch.py` split modules satisfy
    `ROLE_SPECS["dispatch"]` (adding `__all__` to `ops/_recurrent/_{conv1d,gdn_chunk}_dispatch.py`),
    regenerated `ARCHITECTURE.md`, and refreshed unchanged-kernel `src_hash` provenance entries in
    `ops/_moe/_{nvidia,amd}/tuning.json` and `int8_piper/_{nvidia,amd}/tuning.json`.

## [0.12.0] - 2026-12-30

### Added

- `piper_kernels.ops.Activation`: made `Activation` instances directly callable
  (`activation(input)`) to evaluate SwiGLU (including `up_first`, bounds, and affine terms),
  `gelu_tanh`, and `relu2` (including `input_softcap`) with autocast-disabled FP32 intermediates
  (`float64` for `float64` inputs) matching `ffn`, `moe_ffn`, and `prepare_input` while returning
  `input.dtype`. Moved `_input_activations` and `_stochastic_quantization` implementations out of
  `__init__.py` into dedicated submodules (`activations.py`, `rounding.py`) and added a
  zero-allowlist architecture guardrail blocking function/class definitions in `__init__.py`.

### Fixed

- `piper_kernels.ops.vocab_topk` (fallback intra-CTA global-scratch race): eliminated the
  unsynchronized multi-warp global-memory round-trip through `cand_keys` in
  `sampling_topk_fallback_kernel` (which scattered keys with `st.global` and immediately reloaded
  them via `ld.global` without a CTA barrier or cross-wave memory fence, causing intermittent
  stale/unsorted fallback outputs on `2 <= k <= 64`, `28/32` reproductions on RTX 5090 -> `0/32`);
  fallback now extracts the `<= 64` winning keys directly in registers with zero spills across
  NVIDIA (`sm80`/`sm89`/`sm120`) and AMD RDNA4 (`gfx1201`), dropping `cand_keys_ptr` and
  `compact_cap` from the fallback kernel.
- `scripts.autotune.engine` (`bench_cudagraph_ms`): unified cold-L2 and warm CUDA/HIP Graph
  benchmarking into a single `bench_cudagraph_ms(..., cold_l2=...)` helper (replacing
  `bench_cudagraph_cold_ms` and `triton.testing.do_bench_cudagraph`). For `cold_l2=False`,
  calibrates true in-graph GPU latency on the explicit capture stream (1- or 5-launch graph) to
  unroll ~2 ms/replay (amortizing HIP/CUDA Graph dispatch overhead without `do_bench_cudagraph`'s
  10x `rep_ms` continuous burn that triggered RDNA4 sustained-TDP clock throttling and falsely
  pruned `trellis_kv.frozen_d128` `block_m=64`), applying a 40 ms boost-clock warmup floor only on
  light `<0.3 ms` kernels.
- `piper_kernels.ops.hc_prepare` (Blackwell primary-only PDL data race & repo-wide PDL guardrail):
  removed `launch_pdl=True` from all four Stage-1 primary-only entry kernels
  (`hc_down_m1_kernel`, `hc_down_tc_kernel`, `hc_down_int8_m1_nvidia_kernel`, and
  `hc_prep_int8_streams_kernel`) while preserving `use_pdl=True` so internal Stage-1-to-Stage-2
  PDL overlap stays intact without racing ahead of unrelated preceding PDL producers in eager
  execution or CUDA Graphs (`39/40` corrupted reproductions on RTX 5090 -> `0/40`); added a
  permanent static guardrail in `tests/architecture/test_containment.py` verifying that no
  primary-only PDL producer across `src/` passes `launch_pdl=True`.
- `piper_kernels.attention.sparse_indexer_topk` (Blackwell primary-only PDL data race): removed
  `launch_pdl=True` from all four entry kernels (`sparse_indexer_quantize_q_int8_kernel`,
  `sparse_indexer_zero_hist_kernel`, `sparse_indexer_score_hist_kernel` when not preceded by
  `zero_hist`, and `sparse_indexer_score_kernel` when not preceded by `quantize_q_int8`) while
  preserving `use_pdl=True` so internal score-to-radix PDL overlap remains intact without racing
  against unrelated preceding PDL producers in eager execution or CUDA Graphs (`40/40` corrupted
  reproductions on RTX 5090 -> `0/40`).

### Changed

- `piper_kernels.attention.ring_kv_attention` (V2 4-role `WaveSchedule` / `TraitTable` tuning &
  batched decode microbenchmarks): migrated `ring_kv_attention` planning and tuning to V2
  per-architecture `WaveSchedule` (`attn_d64`, `attn_d128`, `attn_d256`) and `TraitTable`
  (`reduce`) schemas with native `sm120` 2-term calibration and zero-spill `gfx1200`/`gfx1201`
  RDNA4 seeds, added `benchmarks/bench_batched_decode.py` covering `ring_kv`, `dynamic_conv`,
  `candidate_selector`, `trellis_attention`, and `gated_delta_net` (`B=1..96`), and refreshed
  `sm120` `hyper_connections` and `moe_router` tuning (`simt_max_rows: 32 -> 24`).
- **Breaking (`piper_kernels.ops.mhc_prepare`):** replaced the global-max `exp` Sinkhorn-Knopp
  path with per-row `softmax(res_logits, dim=-1) + sinkhorn_eps` initialization and added
  `sinkhorn_mode: SinkhornMode = "softmax_row_col"` (exported from `piper_kernels.ops`):
  `"softmax_row_col"` (default, `2 * sinkhorn_iters` half-steps ending on column normalization,
  matching DeepSeek-V4 / GLM-5-Next / ERNIE-5.5 / Xing-4.0) and `"softmax_col_row"`
  (`2 * sinkhorn_iters + 1` half-steps ending on row normalization, matching MAGI-2).
- AMD RDNA4 (`gfx1201`) `sampling` autotune refresh, dense block-verify spill probe, & MoE
  fallback test coverage: added an unaligned-vocab (`PIPELINE_VOCAB_SIZE + 1`) dense
  `block_verification=True` (`draft_probs="dense"`) probe and unaligned `_SampleSpec` probe to
  `scripts/autotune/sampling/_harness.py` so `sampling.fallback` catches real VGPR /
  private-scratch spills (`40B` scratch / `9` VGPR spills at `block_size=4096, num_warps=8` on
  `gfx1201` and `sample_fallback` spills on `sm120` when `divisible_by_16` load vectorization is
  unavailable, matching `tests/sampling/test_compile.py`), refreshed provenance across all 4
  `sampling.*` stages after `#913` (retaining the existing zero-spill `gfx1201` configs and
  bringing `gfx1201` back to 69/69 `FRESH`), and updated `tests/moe/test_trellis_amd.py`,
  `tests/moe/test_trellis.py`, and `tests/moe/test_compile.py` to exercise the AMD
  `trellis_gemm_max_avg_m` decoded-scratch fallback via an explicit backend threshold override.
- NVIDIA Blackwell (`sm120` / RTX 5090) autotune refresh (`71/71` stages `FRESH`, zero-spill):
  re-tuned all 10 stale stages across `recurrent` (6 stages) and `sampling` (4 stages) on idle
  RTX 5090 hardware; `recurrent.gdn_recurrent[head_dim=64]` improved from `num_warps=8` to
  `num_warps=4` (`11.7 -> 11.4 us`, `1.03x`), while all remaining 9 stages confirmed existing
  zero-spill configs (`[SAME]`).
- `scripts.autotune` (`PrecompilePool.submit_batches` / `PrecompileBatch`): overlapped per-shape
  pure-CPU Triton/Gluon precompilation with GPU benchmarking inside `tune_stage`, ordering each
  shape's compile jobs heaviest-first (`num_warps`, constexpr tile magnitude, `num_stages`) and
  cancelling pending tail batches in reverse order on failure. Cold-cache autotuning on RX 9070
  XT sped up 1.43x on `hyper_connections.int8_tc_down` (`56.0s -> 39.1s`, blocked precompile
  `23.1s -> 4.5s`) and 1.54x on `hyper_connections.int8_tc_up` (`84.3s -> 54.7s`, blocked
  precompile `55.7s -> 24.1s`) — 1.49x combined (`141.8s -> 95.4s`) with identical zero-spill
  winners.
- AMD RDNA4 (`gfx1201` / RX 9070 XT) autotune refresh (69/69 stages `FRESH`, zero-spill):
  re-tuned all 38 stale/manual stages across `recurrent`, `hyper_connections`, `trellis_kv`,
  `sparse_indexer`, `moe`, `moe_router`, and `trellis_linear` on idle RX 9070 XT hardware:
  - `recurrent.gdn_recurrent[head_dim=128]` upgraded from `MANUAL` `(64, 8)` to autotuned
    `BlockConfig(128, 16)` (1.24x at `B=1`, 1.11x at `B=64`).
  - `hyper_connections` adopted widened BF16 TC tiles (`64x16`/`64x32` `tc_down`, `64x32`/`64x64`
    `tc_up`) and INT8 TC tiles (up to `128x128`), raising `tc_max_rows` (`256 -> 640`) and
    `int8_tc_max_rows` (`256 -> null`) (BF16: 1.04-1.31x across `M=32..512`; INT8: 1.05-1.33x
    across `M=16..4096`).
  - `trellis_kv` re-calibrated all D=128/D=256 frozen/tail WaveSchedules (1.20x on D=128 decode
    `B=64 8K`, parity on MTP `B=1 Q=4 128K` with `block_m=64` preserved, and 1.82x on
    `tail_d128 (16, 128)` with `num_warps=2`).
  - `moe.trellis_gemm_max_avg_m` (`768 -> null`, 1.08-1.16x at `avg_m=1024..2048`), `moe_router`
    thresholds (`tc_max_rows: 256 -> 448`, `simt_max_rows: 32 -> 48`,
    `fused_simt_max_rows: 4 -> 6`, 1.09-1.18x across `M=6..448`), and
    `trellis_linear.gemv_max_rows` (`6 -> 7`).
- AMD RDNA4 (`gfx1200`/`gfx1201`) parity & ROCm CI follow-up: widened `hc_prepare` BF16/FP16
  `tc_down`/`tc_up` tuning schemas (`block_m` up to `64`, `tc_up` `block_n` up to `128` with
  `block_m * block_n <= 4096`, `num_warps` in `(2, 4, 8)`), shared `resolve_score_block_k` in
  AMD `sparse_indexer_topk` fallthrough to clamp `block_k <= 64` for `k_blocks <= 64` and
  multi-H (`H > 64`), enabled 3-D `TrellisHessian.to()` round-trip testing on ROCm, and added 9
  vendor-neutral GPU test suites (`test_last_cta_gpu.py`, `test_rms_norm.py`,
  `test_stochastic_quantization.py`, attention gate/sinks/QK quantization, linear input-gate /
  sandwich-norm, and ConvRot rotation) to `scripts/run_rocm_regressions.py`.
- `piper_kernels.weights` (`_storage.py` / `trellis/_plans.py` / `int8/_backend.py` decomposition):
  extracted Triton-free `select_vendor_backend` and `use_convrot_pdl` from
  `weights/_convrot/int8/dispatch.py` into `weights/_convrot/int8/_backend.py` (severing
  `int8/dispatch.py` from `ConvRotInt8Tensor`, `ConvRotTrellisTensor`, and `ops/_dynamic_conv`,
  dropping top hub scores `630 -> 558` and `392 -> 371` and propagation cost `3.60% -> 3.57%`);
  split declarative storage-plan types (`SlotSpan`, `StridedSlotSpan`, `GatherSlotSpan`,
  `ConcatSlotSpan`, `StoragePlan`, `WeightCapabilities`) and pure layout/slice/slot/merge-plan
  validators from `weights/_dispatch.py` (`1,485 -> 947` LOC) into Triton-free `weights/_storage.py`
  (reusing `validate_mapping_keys` across `_storage` and `_metadata` and dropping 5
  `cast(QuantizedWeight)` calls); consolidated all zero-I/O Trellis storage planning (row/col/slot
  slices, layout alignment, uniform offset materialization, and 2-D/3-D merge plans) from
  `weights/_convrot/trellis/tensor.py` (`1,080 -> 796` LOC), `weights/_convrot/trellis/_structural.py`
  (`890 -> 426` LOC), and `weights/_convrot/trellis/validation.py` (`764 -> 701` LOC) into
  Triton-free `weights/_convrot/trellis/_plans.py` (`882` LOC), with `TrellisWeightLike`
  inheriting `WeightStorageLike`; tightened `_TRITON_FREE_SEAM_MODULES` in
  `tests/architecture/test_containment.py` across `weights._dispatch`, `weights._storage`,
  `int8._backend`, and `trellis._plans` and refreshed `ARCHITECTURE.md` (zero public API or tuning
  changes).
- AMD RDNA4 (`gfx1200`/`gfx1201`) backend & ROCm CI parity: unlocked `block_v=16` in
  `gated_delta_net` recurrent planning/tuning (`block_size_values=(16, 32, 64, 128)`, unifying
  the shared `16`-column floor across NVIDIA and AMD), widened `hc_prepare` INT8 TC tuning search
  spaces to match NVIDIA (`int8_tc_down` up to `128x32`/`64x64` with `block_k` in `(64, 128, 256)`
  and `block_m * block_n <= 4096`; `int8_tc_up` up to `128x128`), generalized `sparse_indexer_topk`
  INT8 single-D-tile K-reuse (`q_subs` up to 4) to all `block_q * block_h == 64` shapes
  (`H<=64`, including partial MTP windows), enabled the two GPU `TrellisHessian.from_hessian`
  retry/VRAM-cap tests on ROCm, and added `tests/recurrent` and
  `tests/trellis_format/test_encode.py` to `scripts/run_rocm_regressions.py`.
- `scripts/autotune` (`_v2.py` Split-K occupancy alignment & `trellis_kv` cold-DRAM ring harness):
  added empirical multiple-of-3 occupancy detection in `scripts/autotune/_v2.py` (comparing
  per-wave body cost at `w_3 = step // 2` vs `w_2 = (step * 2) // 3` before enabling `{6, 12, 24}`
  / `{24, 48}` Split-K probing when `ref_k_tiles % 6 == 0 and ref_k_tiles >= 48`, so 3/6/12-CTA/SM
  kernels avoid `ceil(8/6)` quantization without misaligning 4-CTA/SM kernels that land on rung
  `(12, 24)`) and recorded `split_max_s` on `WaveTileCalibration`; updated `trellis_kv` `frozen`
  and `tail` WaveSchedule harnesses to use a `>2x`-LLC cold-DRAM page-table ring on `frozen`
  `decode_m0` (`FROZEN_CALIB_K = 6144`, `cold_l2=False`, keeping single-sequence
  `prefill_m1`/`prefill_m1_ws` and `tail` L2-resident), saturated Stage-1 tournament runners
  (eliminating uncalibrated `split_k` warp-count bias and V1 page-count sweeps), and production
  `_launch.py` Stage-1 launches; promoted `llc_eviction_bytes` to the public
  `scripts/autotune/engine.py` surface; re-tuned `sm120` `trellis_kv`
  `frozen_d128`/`frozen_d256`/`tail_d128`/`tail_d256` (71/71 `FRESH`), yielding **1.20x** cold
  (`1.09x` warm) on `D=128 B=64 8K` decode (`186.3 -> 155.7 us`), **1.06x** warm on `D=256 B=64
  8K`, and **1.21–1.33x** on batched `D=256` live-tail (`B=16 Q=8`: `21.0 -> 17.3 us`, `B=64 Q=4`:
  `38.9 -> 29.3 us`) while keeping `B=1` decode and `h32` sparse-union at parity.
- `piper_kernels.attention.trellis_attention` (batched-MTP live-tail routing, `dispatch.py` →
  `_launch.py` split, & `_trellis_kv` simplification): routed batched MTP (`batch > 1`, `seq_q > 1`,
  `tail_cap >= 16`) filling `>= 0.5` SM waves of packed 2-D tiles to the separate Tensor-Core
  `trellis_kv_live_tail_attn_kernel` instead of 1-D SIMT `fused_small_tail` (**1.03–1.11x** on
  RTX 5090 across `B=8..64, Q=2..8, cap=16`, e.g. `D=128 B=16 Q=8`: `32.4 -> 29.3 us`, `D=256 B=64
  Q=8`: `211.9 -> 198.6 us`, preserving `B=1` / `Q=1` fused-tail wins); extracted shared mechanical
  kernel launchers and route/mask descriptors from `attention/_trellis_kv/dispatch.py` (`1,232 ->
  352` LOC, now Triton-free) into standard 4-role `_launch.py`, removed vendor `tuning.py` bypass
  imports from `_resolve_backend`, added `AttentionVendorPolicy` in `_planning.py`, decomposed
  monolithic `trellis_kv_attention_reference` and `_validate_trellis_pool_tensors` (eliminating 8
  `# noqa` suppressions across `_trellis_kv`), re-tuned `sm120` `trellis_kv.fused_tail_max_cap`,
  and restamped `src_hash` on unchanged-kernel `sm120` stages (71/71 `FRESH`).
- `piper_kernels.weights.trellis.TrellisHessian.from_hessian`: switched Block-LDLQ Hessian
  factorization from multi-copy FP64 to in-place tiled, diagonally equilibrated FP32 (preserving
  FP64 scale normalization for FP64 inputs) and added zero-allocation finiteness/pivot checks
  (catching CUDA `B == 1` negative last-pivot `info == 0` NaNs). Cuts width-19,968 factorization
  on RTX 5090 from **2,290 ms / 22.3 GB extra VRAM** to **~116 ms / ~3.2 GB extra VRAM** (~20x
  faster, ~7x less VRAM) while matching FP64 accuracy on outlier-heavy Hessians.
- `piper_kernels.attention.sparse_indexer_topk` (non-multiple MTP chunking, `M=32` tiling,
  partial-tile `q_subs`, batched decode wave-fill, `dispatch.py` decomposition, & `sm120` autotune):
  fixed `q_chunk_size` floor alignment so single-chunk `seq_q` (e.g. `V=5, 6, 7`) never splits into
  two scoring/radix passes; generalized `resolve_qh_tiling` to a closed-form `M in {16, 32, 64}`
  formula (`block_q=8, block_h=4` for QSA `V=5..8`); switched `resolve_int8_q_subs` to ceiling
  `q_tiles` so partial MTP windows unlock `q_subs=2` K-reuse; unified `fused_score_hist_splits`
  onto `resolve_score_hist_splits(..., target_waves=2)` to eliminate SM under-utilization on batched
  `V=1` decode; decomposed the monolithic `sparse_indexer_topk_dispatch` into cohesive stage
  helpers (dropping `PLR0912`/`PLR0915` `# noqa` suppressions); and expanded
  `scripts/autotune/sparse_indexer` with batched `B=16/64` workloads and refreshed all 4 `sm120`
  stages (71/71 `FRESH`). RTX 5090 CUDA Graph full-context INT8 speedups: **1.31x** on `QSA_16k B=64
  V=1` (`16.9 -> 12.9 us`), **1.14–1.23x** on `QSA_16k B=64 V=5..8`, **1.62–1.82x** on `DSA_64k
  B=1/64 V=5..6` (`B=1 V=5`: `24.9 -> 13.7 us`; `B=64 V=5`: `210.4 -> 120.4 us`), and
  **1.71–2.00x** on `DSA_256k B=1/16 V=5..6` (`B=1 V=5`: `47.9 -> 23.9 us`).
- `piper_kernels.ops.gated_delta_net` & `piper_kernels.ops.causal_conv1d` (cross-vendor wave32 Gluon
  recurrent kernel, 2D tiled `conv1d_step`, conv→GDN PDL, low-occupancy `maxnreg`, & `ops/_recurrent`
  simplification): replaced pure-Triton `gdn_recurrent_kernel` with a cross-vendor wave32 Gluon
  kernel (`warps_per_cta = [1, num_warps]`) eliminating inner-loop cross-warp barriers on K-reductions;
  unified `causal_conv1d_step_kernel` onto the 2D `[block_t, block_c]` tiled engine with pure-state
  fast loading and vectorized ring commits; wired Blackwell PDL (`gdc_launch_dependents` / `gdc_wait`)
  between `causal_conv1d_step_kernel` and `gdn_recurrent_kernel` so `conv1d` overlaps with cold-DRAM
  state loads; lifted NVIDIA `ptxas` register throttling (`nvidia_single_cta_maxnreg`) whenever the
  entire launched grid fits concurrently at 128 regs/thread; removed inline `conv1d` (always routing
  `conv_weight` through `launch_causal_conv1d`) and `fuse_norm_split_v` /
  `recurrent.split_v_norm_max_seq_len` across NVIDIA and AMD with zero public API or `custom_op`
  schema changes; decomposed `ops/_recurrent` into `kernels/gates.py`, `_conv1d_dispatch.py`, and
  `_gdn_chunk_dispatch.py` (~475 net production LOC removed); and refreshed all 6 `sm120` `recurrent.*`
  stages (71/71 `FRESH`; `gfx1201` `gdn_recurrent` updated to zero-spill `head_dim=256 -> (32, 8)`
  and marked `manual` pending ROCm autotuning). Cold-L2 CUDA Graph RTX 5090 speedups with `conv_weight`:
  **1.03–1.65x** on `B=1` `V=4..15` (`B=1 V=4` FP32 GDN: `8.95 -> 8.71 us`, `B=1 V=8` FP32 GDN:
  `12.91 -> 10.89 us`, `B=1 V=15` FP16 GDN: `23.60 -> 14.48 us`, `B=1 V=4..15` FP32 GDP:
  `14.10 -> 10.00 us` / `45.17 -> 27.31 us`; no-conv `B=1`: **0.99–1.58x**), **1.21–1.84x** on
  `B=2..16` FP16 GDN, and **1.51–1.71x** on batched `B=64/96` (`B=64 V=4`: `167.9 -> 102.8 us`,
  `B=64 V=8`: `256.0 -> 149.4 us`, `B=64 V=16`: `430.1 -> 269.6 us`, `B=96 V=4`: `247.8 -> 163.8 us`).
- `piper_kernels._tuning` & `scripts/autotune` (adaptive threshold boundary discovery &
  `DispatchThreshold(limit: int | None)`): removed manual `ThresholdSpec.candidate_limits` probe
  grids and artificial `max_limit` ceilings on pure performance crossovers (keeping `max_limit`
  only for physical/regime caps such as `dp4a_gemv_max_rows=4`, `trellis_linear.gemv_max_rows=8`,
  `moe.*_gemv_max_avg_m=16`, and `recurrent.split_v_norm_max_seq_len=19`), added `.enabled` /
  `.allows()` and unbounded `limit=None` (`{"limit": null}`) support to `DispatchThreshold`,
  replaced static threshold sweeps in `scripts/autotune/` with adaptive exponential doubling +
  bounded bisection, and refreshed all 14 `sm120` threshold stages on RTX 5090 (72/72 `FRESH`:
  lifting `hyper_connections.int8_tc_max_rows` to unbounded `null`, `tc_max_rows` `512 -> 896`,
  `trellis_linear.gemm_max_rows` `512 -> 640`, `moe.trellis_gemm_max_avg_m` `768 -> 1024`,
  `moe_router.tc_max_rows` `256 -> 320`, and `moe_router.fused_simt_max_rows` `2 -> 1`).
- `piper_kernels.ops.hc_prepare` (ConvRot INT8 & BF16/FP16 small/medium-batch TC kernels,
  `sm120` autotune, and `ops/_hyper_connections` dispatch split): moved unquantized
  `inject_weight` projection out of `hc_down_int8_tc_kernel` into Stage 1
  (`hc_prep_int8_streams_kernel` -> `hc_reduce_rot_quant_kernel`) so Stage 2 stays purely INT8;
  unified both `hc_down_tc_kernel` and `hc_down_int8_tc_kernel` onto single-loop dedicated
  `pid_n` inject tiles (restoring `cp.async` pipelining and eliminating mixed-pointer register
  bloat and spills), fixed `r_i64 < rank_i64` divisibility propagation and PDL cold-weight
  prefetching in `hc_up_mix_int8_tc_kernel` / `hc_down_int8_tc_kernel`, unified `M=1` prologue
  dispatch onto the dedicated vendor GEMV path across all GPUs (**1.15x** faster `M=1 + norm`
  on RTX 5090), unlocked wider TC tiles and `num_stages=3`, and refreshed `sm120` (72/72 `FRESH`,
  lifting `int8_tc_max_rows` from `256` to `512`) for **1.15–1.44x** faster 81-layer cold-DRAM
  RTX 5090 `hc_prepare` across `M=128..512` (up to **1.88x** with quantized `inject_weight`,
  **1.17x** on BF16 at `M=32`); split `stream_combine` / `stream_step` dispatch into
  `_stream_dispatch.py` and moved standalone prologue orchestration into `dispatch.py`.
- `piper_kernels.attention.freeze_trellis_kv_pages_` (CUDA & ROCm): added unified scalar
  pre-Viterbi sentinel `-1` and out-of-bounds (`>= num_pool_pages`) page early-exit across all
  encoder tiers (`groups_per_cta` 1–4, `page_tokens` 4/16/32/64, fused and unfused K/V) on both
  NVIDIA SM80–SM121 and AMD RDNA4 (`gfx1200`/`gfx1201`), eliminating 45–170× wasted work on
  all-sentinel CUDA Graph steps and speeding up 1-valid/63-sentinel decode-padded freezes by
  1.9–3.0× on RTX 5090 with zero host readbacks and zero all-valid regression; simplified both
  vendor Viterbi encoders and deduplicated NVIDIA `bp_step_u32` / shared Gluon store helpers.
- `cache._slot_cache`, `ops._linear.convrot.int8`, `ops._linear.convrot.trellis`,
  `ops._moe_router`, and `scripts/autotune` (AMD `gfx1201` autotune refresh & Split-K fixed-cost
  aggregation fix): fixed `scripts/autotune/_v2.py:build_wave_schedule` so NNLS `0.0`
  boundary-clamped `split_fixed_ms` fits on large cache-spilling tiles do not collapse the
  schedule-level `split_fixed` median; retuned the final 14 stale RX 9070 XT (`gfx1201`) stages
  with zero-spill enforcement, bringing `gfx1201` to 70/70 `FRESH` (matching `sm120` 72/72
  `FRESH`); `slot_cache.ewma` improved **1.83x** (`84.4 us -> 46.0 us`,
  `block_size=64, num_warps=4`) and `trellis_linear.gemm` `(16, 64)` improved **1.07x**
  (`310.3 us -> 290.2 us`, `num_stages=2`) with refreshed 2-term Little's-Law roofline and
  Split-K reduction calibration.
- `piper_kernels._tuning`, `piper_kernels._triton`, `piper_kernels._rms_norm`, `collectives`,
  `weights`, `ops`, and `attention` (deduplication & live RDNA4 WGP threading): added
  `row_reduction_num_warps` in `_tuning/schedule.py` replacing 5 duplicated single-pass row-warp
  ladders across `_rms_norm`, `collectives._collectives`, `weights._convrot.int8`,
  `ops._dynamic_conv`, and `ops._hyper_connections` (retiring `_select_fused_norm_warps` and
  `row_norm_warps`); consolidated NVIDIA SM80–SM121 resident-CTA occupancy calculation into
  `nvidia_max_active_ctas_per_sm` in `_triton/targets.py` (with 128 B SMEM granularity,
  4-subpartition register rounding, and `max_blocks_per_cu` capping) for both
  `attention/_trellis_kv/_nvidia/launch.py` and `weights/trellis/_nvidia/viterbi_forward.py`;
  made `device_multiprocessor_count` and `device_last_level_cache_bytes` safe under
  `torch.compile(fullgraph=True, dynamic=True)` without cache-dict recompiles; deduplicated
  Trellis linear Split-K partial-buffer budgets and `gemm_max_split_k` into
  `ops/_linear/convrot/trellis/contracts.py`; and threaded live `device_multiprocessor_count`
  into remaining `warp32_launch_config` runtime callers (`ops/_dynamic_conv`,
  `ops/_hyper_connections`, `ops/_moe`, and `weights/_convrot/int8`) while simplifying
  grid-discarding checks to `supports_warp32_rotation`.
- `piper_kernels._triton`, `cache._slot_cache`, `weights.trellis`, `ops`, and `attention`
  (hardware-derivation cleanup & `gfx1200` correctness fixes): consolidated NVIDIA SM register-file
  constants (`NVIDIA_SM_REGFILE_WORDS`, `NVIDIA_MAX_REGS_PER_THREAD`,
  `NVIDIA_WARP_REG_ALLOC_GRANULARITY`, `NVIDIA_CTA_RESERVED_SMEM_BYTES`,
  `nvidia_single_cta_maxnreg`), grid ceilings (`MAX_GRID_DIM_Y`, `CUDA_MAX_GRID_X`,
  `HIP_MAX_WORKITEMS_X`, `hip_max_grid_x`), and fail-closed hardware resolvers
  (`AcceleratorTarget.max_blocks_per_cu`, `resolve_max_blocks_per_cu`, `resolve_max_warps_per_mp`,
  `resolve_shared_mem_bytes_per_mp`) into `_triton/targets.py` (retiring duplicates across
  `_triton/grid.py`, `cache/_slot_cache`, `weights/trellis/_nvidia/viterbi_forward.py`,
  `attention/_trellis_kv/_nvidia/launch.py`, `attention/_qkv_prepare/dispatch.py`, and
  `ops/_moe`); generalized RDNA4 wave-cliff padding in `_triton/_amd/grid.py` to scale by
  target/live WGP count (`gfx1200` 1024-wave vs `gfx1201` 2048-wave period); replaced hardcoded
  `0x155555` accumulator seeding in `attention/_projected/convrot/_amd/_fragments.py` with
  host-resolved `gfx1201_int8_accumulator_seed` so `gfx1200`, small grids, and overflow widths
  stay unseeded; derived remaining hardcoded warp/CTA occupancy targets across
  `ops/_linear/convrot/trellis`, `ops/_moe`, `ops/_moe_router`, `ops/_sampling`,
  `attention/_trellis_kv`, and `attention/_qkv_prepare` from L0 hardware facts; and locked
  `max_blocks_per_cu` into `SHARED_ARCH_PREDICATE_ATTRS` in `tests/architecture/`.
- `piper_kernels._triton`, `weights._convrot.int8`, `attention._ring_kv`, `ops._dynamic_conv`,
  and `tests/architecture` (vendor-wall & L0 leftovers): relocated `GFX1201_INT8_ACCUMULATOR_SEED*`
  and `gfx1201_int8_accumulator_seed` from `_triton/targets.py` into
  `_triton/_amd/accumulator_seed.py` (inlining unused `int8_accumulator_seed_for_width`); made
  `lds_only_fence_options` accept `bool | AcceleratorTarget` (fail-closed `TypeError` on invalid
  types) plus `allow=`, retiring `attention/_ring_kv/dispatch.py` and
  `ops/_dynamic_conv/dispatch.py` from `_SHARED_VENDOR_DISPATCH_MODULES`; consolidated all 14
  inline vendor checks in `weights/_convrot/int8/dispatch.py` behind frozen
  `NvidiaBackend`/`AmdBackend` singletons (`BACKEND`) and one `_select_vendor_backend` door
  (shrinking `_SHARED_VENDOR_DISPATCH_MODULES` from 5 → 2); and tightened CI containment rules
  (banning AMD-only accumulator-seed helpers/constants outside `_amd/` everywhere including
  `_triton/`, and adding `weights/_convrot/int8/_{amd,nvidia}/backend.py` to Triton-free seams).
- `piper_kernels.cache` (`cache_exchange_slabs_`): auto-derive `SlotCacheTransferPlan.max_grid`
  from live GPU multiprocessor count, transfer mode, and effective tile bytes instead of
  hardcoding `32` CTAs across all GPUs—capping large host-backed slabs to `<= 25%` of live
  SMs/WGPs (e.g., `8` WGPs on 32-WGP RX 9070 XT, `4` on 16-WGP RX 9060 XT, `6–7` on 24–30-SM
  NVIDIA GPUs, `32` unchanged on 170-SM RTX 5090) to prevent concurrent compute starvation while
  scaling up to `50%` of MPs for sub-16 KiB pages (preserving small KV-page PCIe saturation) and
  keeping full MP width (up to `32`) for VRAM-only `put_sources` copies (#885).
- `weights._convrot`, `_input_activations`, and `tests/architecture` (de-hub `_prepare` & enforce
  Triton-free validation seams): replaced concrete `ConvRotInt8Tensor`/`ConvRotTrellisTensor`
  imports in `weights/_convrot/_prepare.py` with a private polymorphic
  `QuantizedWeight._convrot_prepare_spec` hook; split pure ConvRot validation/reference helpers into
  `weights/_convrot/validation.py`, `weights/_convrot/int8/validation.py`, and
  `weights/_convrot/reference.py`; made `weights/_convrot/{int8,trellis}/__init__.py`
  docstring-only and dropped the unused `GELU_TANH_*` kernel re-export from
  `_input_activations/__init__.py` (cutting `_prepare` transitive reach 54 → 6 and repo propagation
  cost `4.05%` → `3.77%`); and locked in CI guardrails (`test_triton_free_convrot_and_activation_seams`
  plus exact `ROLE_IMPORT_RULES` for `validation`/`ops`).
- `piper_kernels._tuning`, `ops._linear`, and `ops._moe`: capped L0 `plan_split_k` to the
  `num_multiprocessors * target_waves` CTA budget in closed-form `O(1)` / `O(log max_splits)`
  arithmetic (eliminating multi-wave Split-K spillover across uncalibrated callers and removing the
  duplicated manual wave caps from `ops/_linear/convrot/int8/_planning.py` and
  `ops/_moe/dispatch.py`; verified `+6.8%–175%` on RX 9070 XT `trellis_linear` wave GEMV,
  `+3.3%–8.1%` on `moe_router` SIMT, and `+0.4%–1.9%` on `hyper_connections` M=1 under HIP Graphs).
- `ops._linear`, `ops._moe`, `attention._sparse_indexer`, and `tests/architecture` (follow-up
  cleanup): deduplicated Trellis 32/64 MiB W8A8 scratch budget constants and helper onto
  `ops._linear.convrot.trellis.contracts.default_w8a8_scratch_budget(rows=0, ...)` (deleting the
  duplicate copy in `ops/_moe/contracts.py`); derived `sparse_indexer` parallel radix
  `target_warps_per_cu` from `resolve_max_warps_per_cu` (`64` on `sm80`, `48` on `sm86..sm121`,
  `32 // 2 = 16` on RDNA4) instead of hardcoded vendor constants; and added `max_warps_per_cu` to
  `SHARED_ARCH_PREDICATE_ATTRS` in `tests/architecture/`.
- `piper_kernels._triton.targets`, `ops._linear`, `ops._moe`, `ops._hyper_connections`, and
  `attention._sparse_indexer` (Tier 3 behavioral & Split-K cleanup): deleted legacy
  `ops/_linear/_splitk.py` (moving `INT8_MAX_REDUCTION_WIDTH` to `_triton.targets`, tightening
  `tests/architecture/` role/archetype rules, unifying `select_int8_split_k` onto L0
  `_tuning.plan_split_k` via `LinearExecutionPlan.gemm_split_k` so
  `ops/_linear/convrot/int8/_launch.py` is purely mechanical, and unifying MoE
  `select_decode_split_k` onto L0 `_tuning.plan_split_k` in `ops/_moe/dispatch.py`); added
  `AcceleratorTarget.max_warps_per_cu` and fail-closed `resolve_max_warps_per_cu` to target
  50% physical CU warp occupancy in `ops/_hyper_connections` Split-K (16 wave32/CU on RDNA4's
  32-wave CUs vs 24 warps/SM on NVIDIA's 48–64-warp SMs; `+2.3%–5.3%` on `gfx1201` M=1
  `hc_prepare`); unified `TRELLIS_LARGE_LLC_MIN_BYTES` to `96 MiB` in Trellis linear (matching
  MoE and eliminating 64 MiB Infinity Cache thrashing on `gfx1201`, `+1.5%–8.6%` on
  `M=600..900` Trellis prefill); and tightened `sparse_indexer` INT8 K-reuse inside
  `resolve_int8_q_subs` to require `k_tiles >= 2` (`k_blocks > block_k`, skipping single-K-tile
  K-reuse when `block_k=128`).
- `piper_kernels` (vendor-boundary wall & CI enforcement): retired remaining leaky vendor checks
  outside L0 `_triton/`, `_nvidia/`, `_amd/`, and `dispatch.py` backend routers—lifting
  `lds_only_fences` onto `SparseIndexerRadixPlan`, `overlap_streams` onto `SparseProjectionBackend`
  (removing `AcceleratorTarget` from `attention/_projected/_pipeline.py`), `packed_value_layout`
  onto `SparseProjectionPlan`, `accelerator_backend` + `accumulator_seed_fn` onto
  `ops/_linear/convrot/int8/_launch.py` (moving `gfx1201_int8_accumulator_seed` strictly into
  `_amd/`), and removing redundant checks in `ops/_moe/dispatch.py`, `weights/trellis/_encode.py`,
  and `attention/_ring_kv/dispatch.py`. Added permanent CI AST containment rules in
  `tests/architecture/test_containment.py` enforcing vendor-predicate and AMD-only helper walls
  (zero kernel changes; refreshed affected previously-`FRESH` `tuning.json` hashes).
- `piper_kernels._tuning`, `piper_kernels._triton.targets`, and vendor `tuning.py`/`backend.py`
  (behavior-preserving Tier 2 cleanup): removed dead L0 tuning fields (`waves_per_eu`, `warps_k`),
  unused `ALLOWED_TRAIT_NAMES` (`gqa_group_size`, `group_size`, `is_causal`), and dead
  `_tuning/__init__.py` re-exports; added `TuningSchema.table_check` to run cross-stage invariants
  automatically during `SCHEMA.load` and `SCHEMA.validate` (deleting all 6 manual import-time loops);
  allowed vendor `backend.py` modules to read `AcceleratorTarget` hardware capabilities directly
  (deleting copy-pasted `target_supports_pdl`/`target_lds_bytes`/`target_smem_bytes`/TMA proxy
  wrappers while keeping hardware predicates banned outside `_nvidia/` and `_amd/`); consolidated
  inline LDS/SMEM/warp magic numbers and stale CDNA `_HIP_MAX_WARP_SIZE` onto canonical
  `WARP_SIZE`, `resolve_max_shared_mem_bytes`, `resolve_warp_size`, `resolve_compute_unit_count`,
  and `cdiv` helpers; and restamped `src_hash` only on already-`FRESH` entries.
- `piper_kernels.ops._moe`, `piper_kernels.ops._linear.convrot.int8` (internal cleanup): removed
  leaky `is_amd_hip` plumbing across MoE contracts, planning, launch, and autotune harnesses
  (replacing `MoEBackend.is_amd_hip` with `MoEBackend.max_grid_x(num_warps)`, moving vendor grid
  caps into `_nvidia`/`_amd`, lifting `lds_only_fences`/`use_iterative_ilp` and
  `Int8GemvTilePlan.batch_x_loads` onto explicit backend-owned plan fields), aligned the shared
  MoE Gluon INT8 GEMV kernels to repo-standard `accelerator_backend` (`"cuda" | "hip"`) with
  compile-time `gl.static_assert` guards and L0 `dot4_i8_s32` (deleting duplicated inline ASM),
  and replaced ConvRot INT8 linear's `is_amd_hip` streaming heuristic and redundant seed guards
  with `resolve_compute_unit_count` and direct `gfx1201_int8_accumulator_seed` calls (zero
  compiled PTX/AMDGCN instruction or register diffs; refreshed affected `tuning.json` hashes).
- `scripts/autotune`: closed remaining `compute_source_hash` gaps (adding `source_hash_files` and
  tracking locally-defined `__init__.py` GPU launch/compiler options & constants, non-host
  `_triton/` launch/compiler helpers, same-vendor GPU toolboxes, and multi-hop device constants
  while skipping `TYPE_CHECKING` and unrelated siblings), and updated AMD Trellis linear GEMM
  calibration to `_GEMM_CALIB_WAVES = 12` with per-shape `out_features = 12 * bn * num_sms`
  (matching NVIDIA and eliminating 3-CTA/CU tail-wave bias).
- `scripts/autotune`, AMD RDNA4 (`gfx1200`) tuning tables: switched all 14 AMD `tuning.json`
  files to canonical `gfx1200 -> gfx1201` inheritance (upgrading `gfx1200` on 11 operators from
  stale manual placeholders, including ConvRot INT8 linear's single-tile schedule, to calibrated
  RDNA4 schedules), pruned dead `"inherits"` and synced arch-level `provenance.source` across all
  28 `tuning.json` files (enforced in CI), upgraded `compute_source_hash` to vendor-scoped
  kernel-closure hashing with cross-host and inheritance-aware `--status`, deleted obsolete V1
  autotune machinery (`_space.py`, `leaf_coverage_summary`, unused knobs), and unified cold-cache
  eviction sizing onto `AcceleratorTarget` LLC queries.
- `piper_kernels` (internal cleanup & hardening): unified all autocast-disabling sites onto one
  Triton-free `piper_kernels._validation.autocast_disabled` helper, deleted dead pre-1.0 shims
  (`inverse_sqrt_group` on `convrot_rotate_groups_kernel` and `ProjectionExecutionPlan`), tightened
  `bs=256` minimum row width validation in NVIDIA Trellis Gluon decode (`16 → 32` bytes), and moved
  grid/Split-K helpers to their canonical owners (`TEST_PRIVATE_IMPORT_MAX` reduced from 5 → 3).
- `piper_kernels.weights.trellis`, `piper_kernels.ops.linear`, `piper_kernels.ops.moe_ffn` (NVIDIA
  SM80+ Gluon W8A8 Trellis GEMM): replaced the 32-lane / 4-weights-per-lane `bs=256, bk=128`
  two-subtile loop in `weights/trellis/_nvidia/gemm_w8a8.py` with a 16-lane half-warp /
  8-weights-per-lane `ld.global.cs.v2.u32` engine (`2` rows/warp, single live `(we, wo)` pair,
  packed `aux` row metadata with OOB-safe step pinning and native hardware `shf.r.wrap` shift
  masking, 2-MMA load-latency overlap, and CTA-wide `win64` 2-shuffle vs. 4-shuffle selection with
  zero host readbacks; unified `bs=256` metadata packing and deleted dead 2-subtile machinery in
  `isa.py`), enforced 8-byte `bs=256` bitstream alignment on NVIDIA linear GEMM and MoE Gluon
  prefill (matching decode GEMV), expanded linear/MoE GEMM tuning schemas (`warps_n in {2, 4}`,
  `maxnreg in {None, 64, 80, 96, 128}`, `(16, 64)` MoE tile shape, `bs=256`-gated `maxnreg` on
  MoE, multi-GEMM `maxnreg` drop matching multi-GEMV), fixed 3-CTA/SM tail-wave quantization bias
  in linear/MoE wave runners (`12 = lcm(1, 2, 3, 4)` waves), and re-autotuned `sm120` (72/72
  `FRESH`, zero spills across `sm80`–`sm121`). On RTX 5090 cold-DRAM CUDA Graphs (`bs=256`,
  `var4`), dense linear improves up to `1.26×` (`QKV 12288×2048` `M=32/64/128/384/512`:
  `16.2→12.9 µs`, `23.6→20.5 µs`, `32.8→28.7 µs`, `68.4→59.7 µs`, `87.7→76.3 µs`;
  `lm_head 131072×2048` `M=32/64/128/384`: `117.5→105.9 µs`, `146.8→122.1 µs`, `204.2→176.8 µs`
  beating INT8, `609.6→519.2 µs`) and 40-layer Zipf MoE (`E=256, k=8, H=2048, I=512`) improves
  `1.13–1.18×` across `M=128..512` (`11.56→10.17 ms` at `M=128`, `12.62→11.15 ms` at `M=192`,
  `13.58→11.84 ms` at `M=256`, `14.16→12.29 ms` at `M=384`, `15.42→13.09 ms` at `M=512`,
  `0.48–0.62×` of INT8).
- `piper_kernels.ops.moe_ffn`, `scripts/autotune`: autotuned all 11 AMD RDNA4 (`gfx1201`) `moe.*`
  V2 tuning stages on RX 9070 XT with `--require-zero-spill`, switched `gfx1200` to inherit
  `gfx1201`'s calibrated RDNA4 schedules, derived the AMD MoE LDS legality cap from
  `AcceleratorTarget.max_shared_mem_bytes`, and fixed the `bs in (16, 32)` batched Trellis GEMV
  autotune spill probe (`num_slots=16`) plus Split-K `arrive_last_cta` `global_inv` compile
  verification (`11/11 FRESH` on `gfx1201`, `11/11 INHERITED` on `gfx1200`, `sm120` preserved at
  `72/72 FRESH`; `1.018×` overall cold-L2 HIP-Graph geomean across 40 MoE shapes vs. `main`, with
  `trellis_prefill` `1.055×` up to `1.704×` at `avg_m=768`, `trellis_batched` `1.013×` up to
  `1.143×`, and `int8_prefill` up to `1.195×`).
- `piper_kernels.ops.linear_projections` (ConvRot Trellis): added fused multi-projection W8A8
  GEMM kernels (`trellis_w8a8_multi_gemm_nvidia_kernel` on NVIDIA SM80+ and
  `trellis_w8a8_multi_gemm_amd_kernel` on AMD RDNA4) with full Split-K, mixed-bias, and
  uniform/variable-row support, reusing the calibrated `gemm` `WaveSchedule` and shared
  split-phase `gemm_w8a8_tile_accumulate` / `gemm_w8a8_tile_epilogue` engines (removing the
  redundant `gemm_w8a8_tile_matmul` wrapper across linear and MoE callers) with zero register
  or SGPR spills. Eliminates the `M = 9..32+` Trellis sibling projection cliff (`#842`, e.g.,
  RTX 5090 CUDA-graphed `Attn QKV (4096, 512, 512) × 2048` drops from `26.4–26.8 µs` to
  `14.2 µs` — 1.85–1.89× faster, `Shared gate+up (1024, 1024) × 2048` from `16.4 µs` to
  `10.0 µs` — 1.63× faster, and `GDN qkv+z (4096, 4096) × 2048` from `26.5–26.7 µs` to
  `19.1–20.0 µs` — 1.33–1.39× faster).
- `piper_kernels.attention`, `scripts/autotune`: fixed an intermittent multi-wave LDS write-after-read
  race in the AMD RDNA4 Trellis KV Viterbi encoder (`trellis_kv_encode_amd_kernel`, Pass-0
  cross-wave argmin now stages `st_min` in unused Phase-1 scratch at `ws_addr + phase_bytes + 64`
  with zero extra barriers or LDS), capped AMD live-tail `WaveSchedule` tiles at RDNA4's 16 KB
  FP32-accumulator ceiling (`block_m * head_dim <= 4096`), extended `make_wave_calibrator`
  (`(24, 48)`/`(32, 64)` rungs with off-grid skipping, `sat = 1.6`, and `s=32` Split-K probing for
  high-occupancy 1-warp tiles) and AMD encoder parity (`<= 0.1%` 1-ULP tie-break diffs across
  `rht_num_warps`), and autotuned all 9 `trellis_kv.*` stages for `gfx1201` (RX 9070 XT) with
  `--require-zero-spill` (with `gfx1200` inheriting `gfx1201`'s calibrated RDNA4 schedules and
  `AmdBackend` deriving LDS capacity from `target.max_shared_mem_bytes`; 9/9 `FRESH` on `gfx1201`
  while keeping `sm120` 72/72 `FRESH`; `1.037×` overall cold-L2 HIP-Graph geomean across 55 Trellis
  KV shapes vs. `main`: `tail` `1.152×` up to `3.02×`, `epilogue` `1.079×`, `frozen_tail` `1.066×`,
  `sparse_pq` `1.035×`, `encoder` `1.003×`, `frozen` `0.993×` up to `1.26×`).
- `piper_kernels.ops.linear_projections`: replaced the flat `M <= 8` / `total_n <= 512` unquantized
  narrow sibling cutoff with a padded-MAC hardware work budget (`padded_rows * total_n * max(K, 512)`
  capped at `2^22 * chunk_len` for 2–4 siblings with `K <= 8192` and `< 2^21` on CUDA / `<= 2^21` on
  ROCm for single narrow `N <= 256, K <= 4096` projections, plus the wide memory-bound `M <= 2` CUDA
  / `M <= 4` ROCm fast path and lazy BLAS fast-exit). Eliminates the 5.2–6.2× `M = 9..16` cuBLAS
  BF16 cliff on narrow sibling projections (`#842`, e.g., `2× [32, 2048]` 30-layer CUDA-graphed
  time drops from `0.517–0.533 ms` to `0.084–0.100 ms`, and `0.193–0.238 ms` to `0.111–0.119 ms` at
  `M = 24..32`) without regressing large-`K` (`K = 5120..8192`) or small-`K` high-`M` workloads.
- `piper_kernels._tuning`, `piper_kernels.attention`, `scripts/autotune`, `tests/architecture`:
  completed post-V2 tuning framework and hygiene cleanup. Removed dead `Refine` secondary-pass
  machinery (`Refine`, `expand_refine_space`, `_run_refine_pass`, `AxisValues`), renamed
  `expand_coarse_space` to `expand_space`, removed dead `coarse_anchor_only` / `--exhaustive-coarse`
  anchor-screening and `build_stage_patch` wrapper boilerplate, removed dead report-only /
  `is_writable` branches by making `tuning`, `patch_field`, `build_patch`, and `validate_candidate`
  required on `StageDefinition`, and consolidated on single-file `tuning.json` + `tuning.py`
  (deleting directory-backed `tuning/<arch>.json` / `tuning/__init__.py` branches across `_tuning.io`,
  `scripts/autotune`, and `tests/architecture`, plus empty `_EXPECTED_SUBSET_ARCHS`). Exported L0
  `splitk_tile_cost` and `WAVE_COST_SCALE` from `piper_kernels._tuning` (sharing
  `_splitk_tile_geometry` with `select_splitk_tile` and enforcing non-splittable tile guards) so
  `attention/_trellis_kv/_planning.py` drops duplicated fixed-point roofline math and private
  `WaveSchedule._scaled_*` accesses, refreshed `trellis_kv` `sm120` provenance (72/72 `FRESH`),
  cleaned stale `_tuning.py` / `tuning/` docstrings across 7 feature modules, and added offline
  `gfx1201` zero-spill compile coverage (including reachable `n_pad=8192` per-query and shared
  variants) for `trellis_kv_sparse_block_union_kernel`.
- `piper_kernels._tuning`, `piper_kernels.attention`, `scripts/autotune`: completed the V2
  closed-vocabulary tuning migration by moving the final legacy feature (`attention/_trellis_kv`,
  NVIDIA SM80–SM121 + AMD RDNA4 `gfx1200`/`gfx1201`) onto `TuningSchema` (`WaveSchedule`
  `frozen_d128`/`frozen_d256`/`tail_d128`/`tail_d256`, `TraitTable`/`BlockConfig` `encoder`,
  `BlockConfig` `sparse_union`/`reduce`, and 2 allowlisted `DispatchThreshold`s:
  `fused_tail_max_cap` and AMD `last_cta_quant_max_tokens`), retiring `attention/_trellis_kv/_tuning.py`,
  `piper_kernels._tuning_io`, `_LEGACY_TUNING_FEATURES`, and all V1 rule-compression / `VendorPlugin`
  autotune scaffolding (−2,343 net LOC; 100% of 4-role features enforced by the two-sided V2 CI wall
  with exact `_ALLOWED_DISPATCH_THRESHOLDS` and `ArchTuning`-only class ratchets). Added depth-1
  `torch.compile(dynamic=True)`-safe quotient-bucket Split-K stepping in `piper_kernels._tuning.schedule`
  (scaling cleanly to `max_splits=512`), derived NVIDIA PDL chains from `target.supports_pdl` +
  SM-wave math, enforced TMA-only `prefill_m1_ws` on `sm120`/`sm121`, aligned `reduce` schema bounds
  with `resolve_reduce_config`, fixed NVIDIA persistent encoder SMEM occupancy (`* pairs` + 1 KB/CTA
  driver reservation) and cold-start double compilation (`do_not_specialize=["grid_slots",
  "num_grps_per_side", "total_tokens"]`), wired full-regime zero-spill probes + `default_int8_parity`
  for AMD `last_cta_quant_max_tokens`, and re-autotuned RTX 5090 (`sm120`) with
  `--require-zero-spill` (all 72/72 V2 stages `FRESH`; `1.028×` overall cold-DRAM CUDA-Graph geomean
  across 321 Trellis KV shapes vs. `main`: `encoder` `0.999×`, `epilogue` `1.025×`, `frozen`
  `1.002×`, `sparse_pq` `1.089×` up to `2.78×`, `sparse_sh` `0.993×`, `tail` `0.986×`).
- `piper_kernels.weights.trellis`, `piper_kernels.weights.ConvRotTrellisTensor.from_hp`: added
  batched 3-D per-slot Hessian support (`[num_slots, in, in]`) alongside 2-D shared Hessians in
  `TrellisHessian.from_hessian` and `ConvRotTrellisTensor.from_hp`, storing diagonal Cholesky
  `block_factors` (`L = feedback @ block_diag(block_factors)`) so Hessian-calibrated encoding
  automatically runs exact intra-block Schur-metric `block_scales` refitting and closed-form
  H-optimal float32 `scale` refitting with zero format or decode changes.
- `piper_kernels._tuning`, `piper_kernels.ops`: migrated `ops/_moe` (NVIDIA SM80–SM121 + AMD
  RDNA4 `gfx1200`/`gfx1201`) onto V2 closed-vocabulary tuning schemas (`TileConfig`,
  `WarpTileConfig`, `BlockConfig`, `TraitTable`, `WaveSchedule`, and allowlisted
  `DispatchThreshold`), shrinking `_LEGACY_TUNING_FEATURES` (2 → 1, leaving only
  `attention/_trellis_kv`), retiring `ops/_moe/_tuning.py` in favor of Triton-free `_planning.py`,
  exporting L0 `select_paired_tiles` with K-weighted asymmetric projection pairing, deleting the
  dead 0-DOF `activate_quant` stage / `EpiloguePlan` (replacing it with a single
  `MoEBackend.weighted_reduce_warps` across decode and prefill), applying NVIDIA Gluon
  `tile.maxnreg` uniformly across `block_size in (64, 128, 256)`, deriving Trellis scratch capacity
  from live target LLC bytes (`96 MiB` threshold), unifying INT8 GEMV fused-down routing
  (`use_fused_down = not eff_batched`), and removing dead `block_k=64` from AMD `trellis_gemm`. Fixed a cross-stream race
  in `scripts/autotune/engine.py` (`bench_cudagraph_cold_ms` / `do_bench_cudagraph`), fixed
  Trellis variable-row `row_offsets` unit scaling in `scripts/autotune/moe/_harness.py`, wired
  stage-owned `spill_kernels` and full compile-mode spill probes across all 12 NVIDIA + 12 AMD MoE
  stages, and re-autotuned RTX 5090 (`sm120`) with `--require-zero-spill` (eliminating `main`'s
  88 B `int8_gemm` `128x128`, 20 B `int8_gemv` Split-K, and 4 B `int8_down_fused` spills; all 64
  V2 stages `FRESH`; `0.997×` cold-DRAM CUDA-Graph geomean parity across 50 MoE shapes vs. `main`,
  up to `1.108×` on `trellis_e8_k2_bs256_m256`, `1.073×` on `int8_e64_k8_zipf_m4`, and `1.20×` on
  `int8_e8_k2_m1024`).
- `piper_kernels._tuning`, `piper_kernels.ops`, `piper_kernels.attention`, `piper_kernels.cache`:
  moved `split_fixed` from `WaveTile` onto `WaveSchedule` (reflecting schedule-wide Split-K
  launch/barrier latency and eliminating per-tile intercept pooling), simplified
  `make_wave_calibrator` / `build_wave_schedule` with launch y-intercept stripping, a 3-pair
  `(4, 8) -> (12, 24) -> (16, 32)` occupancy-residency ladder, 60 µs effective timer-span gating,
  supremum `cta_ms` lower-bounding across Stage-1 y-intercept and `w=1` K-depth difference, and
  N-point saturated NNLS Split-K fitting (plus `ColdWeightRing` on NVIDIA `trellis_linear.gemm`,
  balanced 2-D `piper_attention` / zero-tail `hc_down` / N-scaled `hc_up` calibration probes, and
  `tc_down` `split_k=32` spill coverage). Migrated existing AMD `gfx1201` Split-K tables
  (`trellis_linear`, `moe_router`, `hyper_connections`) to schedule-level `split_fixed` and
  re-autotuned RTX 5090 (`sm120`) across all 6 `WaveSchedule` operators and `slot_cache` so all 52
  V2 stages on `sm120` are `FRESH` with zero spills (`1.027×` overall cold-L2 CUDA-Graph geomean
  across 78 benchmark shapes vs. `main`, including `1.085×` on `trellis_linear` up to `1.620×`,
  `1.026×` on `hyper_connections` up to `1.142×`, and `1.026×` on `piper_attention` up to
  `1.125×`).
- `piper_kernels._tuning`, `piper_kernels.ops`, `piper_kernels.attention`: wired the L0 2-term
  hardware roofline + Split-K calibrator (`make_wave_calibrator` with `ColdWeightRing`) across all
  4 `hyper_connections` `WaveSchedule` stages (`tc_down`, `tc_up`, `int8_tc_down`, `int8_tc_up`),
  added Dynamo-safe `WaveSchedule.has_two_term_costs` so planners use physical WGPs for 2-term
  schedules without `SymFloat` graph restarts, fixed AMD RDNA4 spill-probe coverage in `recurrent`
  (scoping M=1 SGPR checks to `head_dim <= 128`, skipping FP32 IEEE 64×64 matmuls on both CUDA and
  HIP, and enabling unaligned-stride VGPR/scratch probes on HIP), and autotuned all 22 Wave 4A/4B
  `gfx1201` stages (`sparse_indexer.*`, `recurrent.*`, `hyper_connections.*`) on RX 9070 XT with
  zero spills (`1.043×` cold-L2 HIP-Graph geomean across 41 benchmark shapes: `hc_tc` `1.119×` up
  to `2.10×`, `mhc_proj` `1.057×` up to `1.10×`, `rec_gdn` `1.039×` up to `1.29×`,
  `sparse_indexer` `1.038×` up to `1.12×`, `rec_conv1d` `1.016×`, `hc_m1` `1.012×`, `hc_int8_tc`
  `1.010×` up to `1.09×`, and `hc_int8_m1` `1.008×`).
- `piper_kernels._tuning`, `piper_kernels.ops`, `piper_kernels.attention`: replaced the 1-term
  `WaveSchedule` wave-cost heuristic and hardcoded target-wave / Split-K constants with a measured
  2-term Little's-Law roofline (`wave_cost` + `cta_cost`) and 2-point NNLS Split-K reduction model
  (`split_fixed` + `split_slope` + `k_ref`) evaluated in pure fixed-point integer arithmetic so
  `torch.compile(fullgraph=True, dynamic=True)` stays single-frame (`frame_count == 1`). Wired
  empirical self-stepping wave calibration (`make_wave_calibrator`) across all 5 `WaveSchedule`
  stages (`trellis_linear.gemm`, `convrot_int8_linear.gemm`, `moe_router.tc`,
  `convrot_int8_conv3d.convolution`, `piper_attention.minmax_score`) and re-autotuned `gfx1201` on
  RX 9070 XT with zero spills (`1.028×` geomean across 54 benchmark shapes, including `1.066×` on
  `trellis_gemm` up to `1.76×`, `1.069×` on `conv3d` up to `1.31×`, and `1.006×` on `moe_router`
  up to `1.30×`).
- `piper_kernels._tuning`, `piper_kernels.ops`: migrated Wave 4B (`ops/_hyper_connections`,
  NVIDIA + AMD in tandem) onto V2 closed-vocabulary tuning schemas (`TileConfig`, `BlockConfig`,
  `WaveSchedule[TileConfig]`, `TraitTable[TileConfig]`, and two allowlisted `DispatchThreshold`
  stages `tc_max_rows` and `int8_tc_max_rows`), shrinking `_LEGACY_TUNING_FEATURES` (3 → 2),
  retiring `ops/_hyper_connections/_tuning.py` in favor of Triton-free `_planning.py`, and
  deleting per-feature `VENDOR_STAGES` (replacing NVIDIA's `use_pdl` stage with
  `target_supports_pdl`). Switched `WaveSchedule` runtime selection (`select_tile`, `plan_split_k`,
  `select_splitk_tile`) to precomputed scaled-integer costs (`_scaled_costs`) to eliminate
  `SymFloat` `TensorifyScalarRestartAnalysis` frame restarts under
  `torch.compile(fullgraph=True, dynamic=True)`. Added unaligned-spill probing and fused-inject
  calibration (`has_inj=True` / `inject_mode=1`) to `hyper_connections` WaveSchedule harnesses,
  automatically pruning low-occupancy/spilling tiles and encoding SM8x/SM12x's `tc_up`
  `block_m * block_n <= 1024` register-budget invariant (`1.024×` cold-L2 CUDA-Graph geomean
  across 31 RTX 5090 benchmarks up to `1.35×` on `tc` `M=64 R=512` and `1.30×` on `tc` `M=512`,
  `1.09×` on `int8_tc` `M=64 R=512`, `1.10×` on `m1` `H=2048`, and `1.05×` on `mhc_proj` BF16
  `G=4`; 0 B spills across offline `sm80`–`sm121`/`gfx1200`–`gfx1201` compile matrices).

## [0.11.1] - 2026-12-25

### Added

- `piper_kernels.cache`: added non-blocking single-stream `HostMailbox` support via
  `cache_exchange_slabs_(..., non_blocking=True)` returning an opaque `PendingExchange` handle
  with `.complete_()` (backed by a defaulted `phase=0` parameter on
  `piper_kernels::cache_exchange_slabs_`) so host RAM/NVMe preparation overlaps GPU compute on
  one stream (including captured CUDA/HIP Graphs and `torch.compile`) with zero wire-ABI
  changes, strict single-in-flight misuse latching, and unchanged 2-launch sync performance.

### Fixed

- `piper_kernels.cache`: removed spurious `launch_pdl=True` attributes from primary-only
  `HostMailbox` doorbell and S3-FIFO planner launches so they cannot start ahead of a
  preceding SM120+ PDL producer's global writes while preserving primary-to-copy PDL overlap.

### Changed

- `piper_kernels.ops`: validated and autotuned all 5 Wave 3B AMD RDNA4 (`gfx1201` / RX 9070 XT)
  V2 Trellis linear stages (`trellis_linear.{gemv,gemv_lds,gemm,gemv_max_rows,gemm_max_rows}`) on
  ROCm 10.2.0 / PyTorch 2.15 / Triton 3.9 with zero spills and HIP Graph timing on `gemv`,
  `gemv_lds`, `gemm`, and `gemv_max_rows` (`1.023×` geomean across 51 benchmarks vs. `v0.11.0`,
  including `1.10–1.16×` on single-projection `M=8` via `gemv_max_rows=6`, `1.13×` on
  multi-projection QKV `M=8`, and `1.22–1.51×` on `M=768..1024` via `gemm_max_rows=1024`).
  Replaced AMD's mixed-variant GEMV `WaveSchedule` with NVIDIA's `TraitTable` pattern (`gemv`
  tuning 1-warp `wave` `unroll_k` per `block_size`) plus AMD-only `gemv_lds` (`WarpTileConfig`
  for `bs=256` multi-warp LDS) driven by a direct WGP-occupancy cascade (stepping `rows_per_warp`
  down at RDNA4's 16-warp/WGP latency knee and scaling narrow-`N` Split-K `warps_k` analytically
  to 32 warps/WGP), kept LDS multi-projection GEMV fused through `M=8` while letting non-LDS
  multi-projection `M=7..8` yield to WMMA GEMM, widened `gemm_max_rows` search to `1536`, and
  added cold-DRAM `ColdWeightRing` rotation plus 4-projection `multi_lds`/`multi_gemv` spill
  probes to AMD GEMV calibration.
- `piper_kernels.attention`, `piper_kernels.ops`: migrated Wave 4A (`attention/_sparse_indexer`
  and `ops/_recurrent`, NVIDIA + AMD in tandem) onto V2 closed-vocabulary tuning schemas
  (`TraitTable[TileConfig]`, `TraitTable[BlockConfig]`, `BlockConfig`, `TileConfig`, and one
  allowlisted `DispatchThreshold` `split_v_norm_max_seq_len`), shrinking `_LEGACY_TUNING_FEATURES`
  (5 → 3) and retiring `ops/_recurrent/_tuning.py` plus per-feature `VENDOR_STAGES`. Replaced
  `sparse_indexer`'s NVIDIA K-reuse and PDL tuning knobs with analytical SM-occupancy `q_subs`,
  hardware `target_supports_pdl`, and LLC-derived AMD grid-swap sizing, and narrowed index offsets
  from `int64` to `int32` in `gdn_chunk_output_kernel` to eliminate the 16 B `sm120` register
  spill for `n_h > 1, block_v = 128` BF16 chunked GDN (`1.005×` cold-L2 CUDA-Graph geomean on
  `sparse_indexer` up to `1.21×` on `H=64` prefill, `1.04×` geomean on `recurrent` up to `1.57×`
  at `B=32 d_k=64` and `1.04×` on `n_h=3` chunked BF16 on RTX 5090; 0 B spills across offline
  `sm80`–`sm121`/`gfx1200`–`gfx1201` compile matrices).
- `piper_kernels.attention`, `piper_kernels.ops`: validated and autotuned all 5 Wave 3A AMD RDNA4
  (`gfx1201` / RX 9070 XT) V2 stages (`convrot_int8_piper.{query,key,value}` and
  `convrot_int8_linear.{gemm,multi_gemm}`) on ROCm 10.2.0 / PyTorch 2.15 / Triton 3.9 with zero
  spills (`1.009×` geomean across 51 Wave 3A benchmarks vs. `v0.11.0`, including `1.02×` on
  `int8_piper` key D=128 Triton, `1.04–1.09×` at `M=1` Split-K / `M=32`, `1.42×` at `M=128`, and
  `1.03–1.12×` on `M=512..4096` GEMM and fused residual). Switched AMD ConvRot INT8 linear planning
  and exact-wave calibration from WGP count (32) to CU count (64), removed the ad-hoc `if swiglu:`
  128-row override, restricted AMD `int8_piper` Triton schedules to pipelined `num_stages=(2, 3)`
  to eliminate a 5-VGPR dynamic-ABI spill on `value` D=128, and encoded RDNA4's two-regime GEMM
  tile invariants (`block_m < 128`: unswizzled `block_k=256`, `num_stages=3`, `<= 64 KiB` LDS;
  `block_m >= 128`: swizzled `group_size_m=8`, `<= 32 KiB` LDS for 2 CTAs/WGP occupancy).
- `piper_kernels._tuning`, `piper_kernels._triton`, `piper_kernels.ops`,
  `piper_kernels.weights`: migrated Wave 3B (`ops/_linear/convrot/trellis`, NVIDIA + AMD in
  tandem) onto V2 closed-vocabulary tuning schemas (`TraitTable[WarpTileConfig]` for NVIDIA
  GEMV, `WaveSchedule[WarpTileConfig]` for NVIDIA/AMD GEMM and AMD GEMV, plus two shared
  allowlisted `DispatchThreshold` stages `gemv_max_rows` and `gemm_max_rows`), shrinking
  `_LEGACY_TUNING_FEATURES` (6 → 5) and pruning `boundaries`/`use_int8_accumulator_seed` from
  `_INVARIANT_LEAF_FIELDS`. Replaced `NvidiaScratchTuning`/`AmdScratchTuning`/`PreparedLinearPlan`
  with hardware Last-Level Cache sizing (`AcceleratorTarget.default_last_level_cache_bytes` /
  `device_last_level_cache_bytes` / `resolve_last_level_cache_bytes`), fixed `select_splitk_tile`'s
  `wave_cost` unit scaling across mixed `num_warps` tiles, and fixed NVIDIA `dp4a` GEMV's
  `x_rows` broadcast in `weights/trellis/_nvidia/gemv_w8a8.py` to share warp-level `x` loads
  instead of duplicating them per `rows_per_warp` (cutting `x` global loads 2×–3× and saving
  20–52 regs/thread so all 42 legacy NVIDIA GEMV rules collapse to a 3-entry `TraitTable` plus
  analytical SM warp-occupancy scaling: `1.013×` cold-L2 CUDA-Graph geomean across 72 GEMV
  shapes, `1.000×` across 42 GEMM shapes up to `1.42×` at `M=512`, `1.000×` across scratch
  fallback on RTX 5090, 0 B spills across offline `sm80`–`sm121`/`gfx1200`–`gfx1201` compile
  matrices).
- `piper_kernels.ops`, `piper_kernels.attention`, `piper_kernels.cache`: validated and autotuned
  all 18 AMD RDNA4 (`gfx1201` / RX 9070 XT) V2 tuning stages across Waves 1–2B (`convrot_int8_conv3d`,
  `qkv_prepare`, `piper_attention`, `sampling`, `slot_cache`, `moe_router`) on ROCm 10.2.0 /
  PyTorch 2.15 / Triton 3.9 with zero spills and HIP Graph timing on all 12 graph-enabled stages
  (`sampling.fallback` `1.17×`, `moe_router` `M=8..256` `1.04–1.16×`, and parity or faster across
  all 6 features vs. `v0.11.0`); added CU-scaled occupancy clamping to `attention/_qkv_prepare`'s
  AMD planner, added RDNA4's `<= 32` paired FP32 accumulator-VGPR/lane invariant to
  `attention/_piper` `minmax_score` validation, and added kernel-scoped spill filtering to
  `scripts/autotune`.
- `piper_kernels._tuning`, `piper_kernels.ops`, `piper_kernels.attention`: introduced the Layer 0
  closed-vocabulary V2 tuning foundation (`BlockConfig`, `TileConfig`, `WarpTileConfig`,
  `TraitTable`, `WaveSchedule`/`WaveTile`, `DispatchThreshold`, single-source `TuningSchema`,
  universal `select_tile`/`clamp_pow2_block_size`, generic `scripts/autotune/_v2.py` stage
  builders, and a two-sided Side-A/Side-B CI tuning wall in `tests/architecture/test_tuning.py`),
  standardized `AcceleratorTarget.default_multiprocessor_count`/`warp_size`/`device_multiprocessor_count`,
  and migrated Wave 1 proving operators (`ops/_conv3d/convrot/int8`, `attention/_qkv_prepare`, and
  `attention/_piper`) onto V2—replacing 70+ ad-hoc rules and hidden launch dicts with closed types,
  landing 2-D channel-tiled Conv3D preparation and broadened zero-spill `split_n` (`1.11×`
  end-to-end RTX 5090 geomean, zero regressions), eliminating `attention/_qkv_prepare` token rule
  tables (`1.01×` geomean), replacing `attention/_piper` `minmax_score` rules with a zero-spill
  Pareto-pruned `WaveSchedule` (`1.15×` geomean, zero spills on non-div16 grids), and tuning
  `attention/_piper` fused Q/K preparation warps (`+22%` faster at `D=256`, `seq=16384`).
- `piper_kernels.ops`, `piper_kernels.cache`, `piper_kernels._triton`: migrated Wave 2 operators
  (`ops/_sampling` and `cache/_slot_cache`, NVIDIA + AMD in tandem) onto V2 closed-vocabulary
  `BlockConfig` schemas and removed both from `_LEGACY_TUNING_FEATURES` (11 → 9). Added
  `AcceleratorTarget.cus_per_multiprocessor` (1 per NVIDIA SM, 2 per RDNA4 WGP) to replace
  `sampling`'s tuned `ctas_per_sm` with the analytical `4 * num_cus` occupancy law while
  decoupling `stats`/`compact`/`reduce`/`fallback` into 4 independent `BlockConfig` stages;
  collapsed `slot_cache`'s 4-knob `EwmaConfig`, 5-knob `TransferConfig`, and `use_pdl` boolean
  into 3 pure `BlockConfig` stages plus `target.supports_pdl` and NVIDIA's single-CTA
  `maxnreg=255` register ceiling (eliminating `ptxas` occupancy-driven spilling at 56–72 regs on
  `grid=(1,)` planners: `slot_cache.ewma` 17.1 µs vs 17.6 µs, `slot_cache.s3_fifo` 19.6 µs vs
  25.8 µs, `slot_cache.transfer` 7.7 µs vs 9.4 µs on RTX 5090, 0 B spills across all offline
  `sm80`/`sm120`/`gfx1201` compile matrices).
- `piper_kernels.attention`, `piper_kernels.ops`: migrated Wave 3A operators
  (`attention/_projected/convrot/int8_piper` and `ops/_linear/convrot/int8`, NVIDIA + AMD in
  tandem) onto V2 closed-vocabulary tuning schemas, shrinking `_LEGACY_TUNING_FEATURES` (8 → 6)
  and pruning 4 retired invariant fields (`enable_128m_fast_path`, `fallback`, `residual_kernels`,
  `swiglu_kernels`) from `scripts/autotune/_registry.py`. Simplified `int8_piper` to three
  `TraitTable[TileConfig]` Triton fallback stages (`query`, `key`, `value` over `head_dim`) with
  unconditional fixed-tile vendor Gluon fast paths (eliminating an 8 B spill on RTX 5090 `key`
  D128 Triton fallback and gaining up to `1.18×` on `value` D128 TMA); migrated both NVIDIA and
  AMD `convrot/int8` GEMM onto `WaveSchedule[TileConfig]` (removing NVIDIA's `gemm.fallback`,
  `use_pdl`, and static capability flags plus AMD's `AmdGemmRule`/`wide_k_8192` rules and
  `int8_multi_gemv_kernel`'s conditional warp heuristic), and replaced 3-knob `NvidiaGemvTuning`
  with one allowlisted `DispatchThreshold` (`dp4a_gemv_max_rows=3` on `sm120`) plus analytical
  Split-K occupancy yielding (`1.033×` geomean across 35 RTX 5090 benchmarks vs. `main`, with
  `1.63×` on narrow `M=1` GEMV, `1.27×` on `M=4` single GEMM, and `1.13×–1.42×` on `M=4..16`
  multi-projections, 0 B spills across offline `sm80`/`sm89`/`sm120`/`gfx1201` compile matrices).
- `piper_kernels._tuning`, `piper_kernels.ops`: added Layer 0 analytical Split-K planners
  (`plan_split_k` and joint `select_splitk_tile` using a unified `block_k`-invariant wave-time
  cost model with warp-scaled occupancy and SM-wave tail quantization) and migrated Wave 2B
  (`ops/_moe_router`, NVIDIA + AMD in tandem) onto V2 closed-vocabulary schemas
  (`WaveSchedule[TileConfig]` for Stage-1 TC/WMMA, `BlockConfig` for SIMT and Stage-2
  `block_sg_k`/warps, and three allowlisted `DispatchThreshold` stages `tc_max_rows`,
  `simt_max_rows`, `fused_simt_max_rows`), shrinking `_LEGACY_TUNING_FEATURES` (9 → 8) and
  removing `moe_router.use_pdl` in favor of `target.supports_pdl` plus shared Triton-free
  `ops/_moe_router/_planning.py` (with 128-bit vector-width single-row SIMT `block_k` derivation
  and post-PDL-peel `num_stages` capping). Joint Split-K + `WaveSchedule` selection unlocks wider
  `32×32×64` tiles at larger `M` on RTX 5090 (`M=64, E=256` `1.07×`, `M=128, E=256` `1.20×`,
  `M=128, E=512` `1.04×`, `1.01×` cold / `1.02×` graph geomean across 20 workloads, 0 B spills
  across offline `sm80`/`sm120`/`gfx1201` compile matrices).

## [0.11.0] - 2026-12-23

### Fixed

- `piper_kernels.attention`: fixed an NVIDIA SM120/SM121 (`sm120`/`sm121`) Programmatic Dependent
  Launch (PDL) data-corruption race in `trellis_attention` decode with a separate live tail
  (`tail_cap > 16`) by keeping `q_int8`/`q_scale` alive past downstream stage allocations so
  PyTorch's CUDA caching allocator and CUDA Graph pools cannot alias `tail_lse`/`tail_out` onto
  live `decode_m0` inputs while preserving full PDL overlap latency.

### Added

- `piper_kernels.cache` (#840): added optional `max_ops: int | None = None` to
  `cache_plan_fetch_` (`piper_kernels::cache_plan_fetch_` and
  `piper_kernels::cache_plan_s3_fifo_fetch_` gain defaulted `SymInt max_ops=-1`) to cap total
  planned promotions plus scratch spills across both EWMA and S3-FIFO directories (leaving
  excess misses unmapped `-1` without mutating residency) so callers with duplicate-heavy ID
  tensors can safely reuse bounded `[max_active]` plan buffers; also tightened default fetch
  plan capacities by `num_resident`.
- `piper_kernels.ops`: added optional sparse candidate probability support to `speculative_verify`
  (`piper_kernels::speculative_verify`) via `draft_prob_indices` (`int32`/`int64[B, K, C]`,
  `C >= 1`) paired with compact `draft_probs` (`[B, K, C]`), enabling zero-glue handoff from
  `candidate_selector(..., return_probs=True)` or `vocab_topk` across both Leviathan/Chen and
  Block Verification (fast top-64 and exact radix fallback paths) without materializing a dense
  `[B, K, V]` probability buffer.
- `piper_kernels.ops`: added optional `prepare_for=` to `grouped_dynamic_conv1d`
  (`piper_kernels::grouped_dynamic_conv1d` and `piper_kernels::grouped_dynamic_conv1d_residual_`,
  whose low-level `custom_op` schemas now return `(out, scale)` while public
  `grouped_dynamic_conv1d` stays backward-compatible when `prepare_for=None`), fusing ConvRot
  Hadamard rotation and dynamic/static INT8 activation quantization directly into the conv
  (+ optional residual + RMSNorm) row kernel (including a 0 B rotation LDS/SMEM 2-chunk warp32
  single-pass path for `4096 < channels <= 8192` such as Muse Glimmer 1.5's `H = 6656`, and a
  1-pass streaming / single-reduction 2-pass wide path) and returning a `PreparedActivation` for
  2-D/3-D ConvRot or unquantized downstream weights.

### Changed

- `piper_kernels.weights` / `piper_kernels.ops`: added zero-division golden-ratio top-bit K-block
  staggering (`8`/`16`/`32` buckets at `K >= 2048`/`4096`/`8192`) to the shared AMD RDNA4
  (`gfx1200`/`gfx1201`) Gluon LDS W8A8 WMMA tile kernel (`gemm_w8a8_tile_matmul`) serving both
  dense `ConvRotTrellisTensor` GEMM and Trellis MoE prefill, spreading concurrent CTAs across
  RDNA4's 4096-B GDDR6 channel interleave cycle with bit-exact parity, 0 VGPR/SGPR spills across
  all dense and MoE specializations (also folding duplicate `d1_1d` and dead loop-carried `b_sc`
  state and removing the `4.5-bpw` autotune workaround in `scripts/autotune/trellis_linear/amd.py`).
  Measured on RX 9070 XT (`gfx1201`): `1.20×–1.57×` faster dense `4.0-bpw`/`6.0-bpw` GEMM,
  `1.63×` faster Split-K `4.0-bpw` (`1.21×` variable-row), `1.14×` geomean on `bs=128`,
  `1.10×–1.21×` faster end-to-end `4.0-bpw` MoE FFN (`1.06×–1.08×` at `6.0-bpw`), and `+23%` on
  wide `N=16384, K=8192` (`408 GB/s`).
- `piper_kernels.cache` (**breaking pre-1.0**): removed duplicate `SlotDirectory.storage_specs`
  (use top-level `slot_directory_storage_specs`) and simplified `cache_exchange_slabs_` to
  require `plan: ExchangePlan` (dropping duplicate raw `num_ops`/`fetch_items`/`evict_items`/
  `slots`/`src_indices`/`num_resident` keyword overrides).
- `piper_kernels.cache` (**breaking pre-1.0**, #840): raised `HostMailbox` `max_items` limit
  from `256` to `2048` by moving per-item promotion flags out of Cacheline 0 into a 64B-aligned
  `promoted_flags: uint8[max_items]` payload array (`HostMailboxSpecs.off_promoted_flags`
  replacing `off_promoted_mask`), tiled `slot_cache_mailbox_doorbell_kernel` in
  `min(max_items, 256)` loops at 4 warps with early-exit scans and fused pointer caching (0
  spills on NVIDIA and AMD RDNA4, eliminating 8-chunk serialization on 2,048-item small-page
  fetches), and raised AMD `gfx1201` `exchange_max_grid` from `16` to `32` (1.5×–5.2× faster
  HIP Graph fetches on RX 9070 XT).
- `piper_kernels.ops`: replaced NVIDIA MoE `trellis_gluon` `(is_bs256, max_avg_m)` rule tables
  with a compact zero-spill 6-tile palette (`trellis_gluon.tiles` with inline autotuned `cta_cost`
  and `bs256_maxnreg`) paired with a pure expected-tile wave-occupancy selector scaling with live
  GPU SM count and selecting per-projection `block_n` under a shared `bucket_block_m`; fixes
  the `sm120` `M=384` `bm=16` cliff on Zipf-routed `E=257, k=9` MoE (`+7–13%` faster at `M=384`,
  removing a hidden `bs=128`/`bs=64` uniform-weight register spill in `128x64`), and re-autotuned
  `sm120` under exact-wave cold-L2 CUDA Graphs with 0 B spills across `bs=64/128/256`,
  variable-row/uniform, and gather-free/gathered specializations.
- `piper_kernels.ops`: replaced AMD RDNA4 (`gfx1200`/`gfx1201`) `ConvRotTrellisTensor` W8A8 GEMM's
  14-rule table and per-rule `block_k`/`evict_b`/`group_m`/Split-K fields with a compact
  zero-spill 8-tile palette (`gemm.tiles` with inline autotuned `cta_cost`), mechanical `block_k`
  derivation, hardcoded `_GROUP_M = 4`, unified `(tiles, split_k)` Split-K launch grids, and a
  per-WGP occupancy-cost selector (`128 KiB` Split-K floor, `GEMM_SPLITK_MAX_BLOCK_M = 32`);
  re-autotuned `gfx1201` in one pass on RX 9070 XT under cold-DRAM HIP Graphs with 0 VGPR/SGPR
  spills across variable-row and uniform weights (`1.095×` geomean across 90 workloads: up to
  `1.61×` faster narrow-`N`, `1.05×–1.27×` faster `square`/`down`/`bs128`/`bs64` at `M=16..128`,
  and `1.09×–1.12×` faster `lm_head` at `M=48..128`).
- `piper_kernels.ops`: replaced NVIDIA `ConvRotInt8Tensor` W8A8 GEMM's 24-rule 2-D
  `(max_rows, max_out_features)` lookup table and post-hoc tier smoother with a compact zero-spill
  7-tile palette (`gemm.tiles` with inline autotuned `cta_cost`) paired with a pure wave-occupancy
  selector (`waves * tile.cta_cost`, scaling with live GPU SM count while keeping fused dual-accumulator
  Gluon SwiGLU active whenever its grid fills at least half the GPU's SMs), and re-autotuned
  `sm120` on RTX 5090 in a single ~15 s exact-wave cold-L2 CUDA Graph sweep (`1.11×` faster geomean
  across 46 core shapes, up to `2.38×` on narrow `N=256` and `1.76×` on `N=2048`, while preserving
  `gluon_tma` SwiGLU fusion and `lm_head` throughput).
- `piper_kernels.ops`: replaced NVIDIA `ConvRotTrellisTensor` W8A8 GEMM's per-regime Split-K rule
  table (`M=9..256`) with a compact zero-spill 6-tile palette (`gemm.tiles` with inline autotuned
  `cta_cost`) paired with a pure wave-occupancy tile and Split-K selector (single `256 KiB` floor,
  zero hardcoded roofline constants), ordered Split-K GEMM launches as `(tiles, split_k)` so
  `tiles > 65535` stays within CUDA grid limits, and re-autotuned `sm120` in one 10 s pass on
  RTX 5090 under cold-L2 CUDA Graphs with 0 B spills across variable-row and uniform weights
  (fixing `#674`: `1.21×–1.58×` faster `out_proj`, `1.03×–1.33×` faster `QKV`, and `1.72×–4.00×`
  faster narrow-`N` while preserving `lm_head` and decode GEMV throughput).
- `piper_kernels.attention`: replaced `sparse_indexer_topk`'s parallel radix histogram and
  single-tile 8-bit paths in place with portable LDS-atomic Gluon kernels
  (`sparse_indexer_radix_hist_kernel` with hoisted pre-loop barrier and 1-tile/2-half
  `sparse_indexer_radix_single_tile_kernel` up to `K=16384`, 0 spills across `sm80`–`sm121`
  and `gfx1200`/`gfx1201`), deleted `sparse_indexer_radix_1cta_kernel` (routing `top_k > 2048`
  to zero-workspace `sparse_indexer_radix_finalize_kernel`), switched fused
  `sparse_indexer_score_hist_kernel` global histogram updates to `sem="relaxed"`, added the
  missing `zero_bin` fast exit to `sparse_indexer_radix_finalize_kernel` (fixing signed-weight
  `0.0` tie stalls), padded transient `u_buf` row strides to 16 elements (eliminating
  non-div16 `k_blocks` SGPR spills), and simplified NVIDIA & AMD RDNA4 radix planning (unified
  `SINGLE_TILE_MAX_K=8192` plus 2-half `16K` single-tile on both vendors — 16 warps on NVIDIA,
  32 warps on RDNA4 — AMD 11-bit parallel radix for `K>16384`, `finalize_block_n=1024` for 0
  SGPR/CUDA spills, derived AMD INT8 `H=4, D=128` K-reuse `q_subs`/`block_d=128`, and HIP
  `lds_only_fence_options`; re-autotuned `gfx1201` under HIP Graphs for 1.12×–3.63× speedups on
  RX 9070 XT and `sm120` under CUDA Graphs on RTX 5090).
- `piper_kernels.attention`: raised AMD RDNA4 (`gfx1200`/`gfx1201`) `trellis_attention`
  `decode_m0` `max_splits` to `512`, widened 1-stage `trellis_kv_split_reduce_unrotate_kernel`
  to `block_s=64, warps=16` for `split_k > 32` with 0 VGPR/SGPR spills across `D=128`/`D=256`,
  unified AMD/NVIDIA `ReduceConfig` (deriving AMD's `last_cta_quant` 4-warp floor), fixed a
  `D=256 bm=256 bpw=6` `prefill_m1` register spill (`q_in_reg`), and unlocked `D=128`
  `bm=64`/`128` `prefill_m1` tiers (re-autotuned `gfx1201` on RX 9070 XT under HIP Graphs for
  up to 1.52×–2.00× faster 128K decode/MTP and 1.24× faster 32K decode).
- `piper_kernels.ops`: fixed the AMD RDNA4 (`gfx1200`/`gfx1201`) Trellis W8A8 WMMA `block_n`
  warp-grid invariant (`block_n >= max(16 * (num_warps // warps_m), 4 * num_warps)`) and
  partial-tile sub-level narrowing (`_partial_tile_levels` / `_wmma_warp_bases` + compile-time
  `gl.static_assert`s) across dense `linear` and `moe_ffn`, lowered dense GEMM
  `splitk_min_in_features` from `8192` to `4096`, tightened multi-warp Split-K GEMV to
  `max_n_per_sm <= 8`, and removed the slower single-launch `gemv_fused` / `plan_unprepared`
  path and dead `M > 4` K-tiled LDS path (re-autotuned `gfx1201` on RX 9070 XT with HIP graphs
  and 0 VGPR/SGPR spills for up to 1.69× faster `M = 16..128` Trellis W8A8 linear and up to
  1.15×–1.19× faster MoE prefill).

## [0.10.1] - 2026-12-20

### Added

- `piper_kernels.cache` (#821): added `SlotDirectory.invalidate_(items)` for step-boundary,
  zero-host-readback per-item invalidation and VRAM slot reclamation across both
  `policy="s3_fifo"` (reclaiming vacated slots onto `free_stack`, compacting Small/Main rings,
  clearing matching Ghost entries, and honoring Ghost-to-Main promotion while clearing Ghost
  entries on free-slot admission) and `policy="ewma"` (clearing mappings, lowering
  `empty_cursor`, and zeroing `ewma[items]`).
- `piper_kernels.ops`: added `allow_neg_eigval: bool = False` to `gated_delta_net`
  (`piper_kernels::gated_delta_net`) and `softplus_decay_gates`, fusing `2 * sigmoid(b)` (or
  `2 * beta` when precomputed) in FP32 across recurrent decode/verify, pending replay, and
  chunked WY prefill so Householder state transitions `I - beta * k k^T` span negative
  eigenvalues in `(-1, 1)` for Gated DeltaNet / DeltaProduct without an extra pass.
- `piper_kernels.attention`: added `ring_kv_attention` (`piper_kernels::ring_kv_attention`), an
  unquantized BF16/FP16 FlashAttention operator over fixed-capacity circular ring KV caches
  (`slot = pos % cache_cap`, arbitrary `cache_cap >= 1`, `head_dim in {64, 128, 256}`) with
  optional ephemeral suffix KV (`k_extra`/`v_extra`) fused into one softmax, bottom-right causal
  and sliding-window bounds, query-major GQA packing, Split-KV saturation, optional `sinks`,
  post-sink `attn_gate`, fused `prepare_for=` ConvRot INT8 activation preparation (sharing the
  generalized head-split ConvRot epilogue with `trellis_attention`), and CUDA/HIP-Graph-safe
  zero-host-readback execution across NVIDIA (`sm80`–`sm121`) and AMD RDNA4
  (`gfx1200`/`gfx1201`).
- `piper_kernels.ops`: added `candidate_selector` (`piper_kernels::candidate_selector`), a
  single-launch fused GPU pairwise path selector over top-k (`1 <= K <= 64`) draft candidates
  supporting FP32-accumulated bilinear codebook scoring, CUDA/HIP-Graph-safe mixed greedy and
  Philox4x32-10 temperature sampling, and optional `return_probs=True` candidate probabilities
  across NVIDIA (`sm80`–`sm121`) and AMD RDNA4 (`gfx1200`/`gfx1201`).

### Changed

- `piper_kernels.attention`: widened AMD RDNA4 (`gfx1200`/`gfx1201`) `sparse_indexer_topk`
  parallel radix finalize for large `top_k > 512` (e.g. DSA `top_k = 2048`) to
  `finalize_reg_cap=4096`, `finalize_block_n=2048`, and `finalize_warps=16` (0 VGPR/SGPR
  spills, keeping `hist_bits=10`), enabling the single-load in-register finalize path on
  large-`top_k` workloads (~11–13% faster HIP Graph decode on RX 9070 XT at 32K–262K).

## [0.10.0] - 2026-12-20

First stable `0.10.0` release graduating the `0.10.0rc1`–`0.10.0rc11` series across NVIDIA
(`sm80`–`sm121`) and AMD RDNA4 (`gfx1200`/`gfx1201`), finalizing unified `Norm`/`Activation`
configs, `stream_combine`/`stream_step` multi-stream residuals, `grouped_dynamic_conv1d`,
multi-step Gated DeltaProduct, native `row_offsets=None` uniform `ConvRotTrellisTensor` storage,
the unified K64+V64 Piper Attention engine, generalized `trellis_attention` / `SparseIndexerKeyCache`,
`vocab_topk` + lossless block verification, and host-less `SlotDirectory` + bidirectional
`HostMailbox` GPU caching.

### Added

- `piper_kernels.cache` (#805): added `SlotDirectory.copy_scores_from_(other)` (`policy="ewma"`
  only) to copy inverse-scaled EWMA scores and internal scale state (`ewma_state[1:2]`) onto a
  rebuilt directory (e.g. after shifting multi-tier `tier_resident_counts` or `num_resident`)
  with zero host readbacks while keeping residency, cursor, and pin metadata intact and
  validating autograd, mutability, and storage disjointness before mutating.
- `piper_kernels.ops` (#803): added `grouped_dynamic_conv1d` (`piper_kernels::grouped_dynamic_conv1d`
  and `piper_kernels::grouped_dynamic_conv1d_residual_`) for FP32-accumulated block-local grouped
  dynamic causal 1-D convolution over 2-D packed and 3-D+ batched inputs with optional
  `base_kernel`, zero-copy strided `delta_kernel` views, and optional fused in-place `residual`
  update + ungated `Norm.rms` epilogue across NVIDIA (`sm80`–`sm121`) and AMD RDNA4
  (`gfx1200`/`gfx1201`).
- `piper_kernels.cache` (#800): packed a 256-bit `promoted_mask: uint64[4]` into Cacheline 0
  padding (`HostMailboxSpecs.off_promoted_mask == 32`, zero extra `slot_bytes` or PCIe traffic)
  and carried `num_resident` on `ExchangePlan` / `cache_exchange_slabs_` so exclusive host
  stores can release promoted items (including empty-slot warmup/resume promotions) on
  `done_seq` while retaining temporary scratch loads; documented single-stream `HostMailbox`
  ownership.
- `piper_kernels.ops`, `piper_kernels.collectives`: added optional ungated
  `input_norm: Norm | None = None` (`Norm.rms`, requiring `residual`) to `rms_norm`,
  `prepare_input`, `linear_projections`, and `all_reduce`, fusing sandwich post-norm + in-place
  FP32 residual add + pre-norm (and optional `all_reduce`, `norm_out`, ConvRot H4, and INT8
  quantization) into a single GPU pass across NVIDIA (`sm80`–`sm121`) and AMD RDNA4
  (`gfx1200`/`gfx1201`).
- `piper_kernels.ops`: added optional FP32 `logit_scale: float | None = None` (`z * logit_scale`)
  and `logit_softcap: float | None = None` (`c * tanh(z / c)`) fusion on logit load to
  `top_k_top_p_sample`, `vocab_topk`, and `speculative_verify` (applied before bitmask, penalties,
  temperature, and ranking) across NVIDIA (`sm80`–`sm121`) and AMD RDNA4 (`gfx1200`/`gfx1201`).
- `piper_kernels.ops`: added `vocab_topk(logits, k)` (`piper_kernels::vocab_topk`) for fast,
  deterministic lowest-ID tie-breaking top-k selection (`1 <= k <= min(vocab_size, 64)`) over
  large vocabularies (1-pass argmax for `k == 1`, 2-pass histogram-pruned fast path + exact radix
  fallback for `2 <= k <= 64`), and added lossless Block Verification (`block_verification=True`,
  Sun et al. NeurIPS 2024 Algorithm 2) to `speculative_verify`.

### Changed

- `piper_kernels.cache` (**breaking pre-1.0**, #795): unified GPU caching onto host-less
  `SlotDirectory` (now supporting both `policy="ewma"` and `policy="s3_fifo"`, optional 1-to-1
  aligned `evict_items` on `cache_plan_fetch_`, new `cache_plan_put_`, and unified `ExchangePlan`
  replacing `FetchPlan`/`PutPlan`/`WavePlan`) plus caller-owned `HostMailbox` /
  `host_mailbox_specs` (up to `max_slabs <= 16` in 1 doorbell RTT) and 128-bit vectorized
  bidirectional `cache_exchange_slabs_(..., plan=...)` (supporting H2D fetch, zero-copy D2H
  `dst_ptrs` save, 1-RTT full-duplex in-place evict+fetch swap, and GPU-source `put` swap with
  `timeout_ns` poison safety across NVIDIA `sm80`–`sm121` and AMD RDNA4 `gfx1200`/`gfx1201`);
  removed inclusive UVA `SlotCache`, `SlotCacheSpecs`, `slot_cache_storage_specs`, `TieredSlab`,
  `cache_fetch_`, `cache_put_`, and standalone `cache_scatter_slabs_`.
- `piper_kernels.attention` (**breaking pre-1.0**): unified `prepare_attention_qkv`
  (`piper_kernels::prepare_attention_qkv`) QK-Norm behind independent ungated
  `q_norm: Norm | None = None` and `k_norm: Norm | None = None` (`Norm.rms`, supporting both
  weighted `weight_offset + w` and weightless `Norm.rms(None, eps=...)` FP32 RMSNorm, replacing
  `q_norm_weight`, `k_norm_weight`, `norm_eps`, and `norm_weight_offset`) and made `cos`/`sin`
  optional for native NoPE layers via a coalesced full-width head path across NVIDIA
  (`sm80`–`sm121`) and AMD RDNA4 (`gfx1200`/`gfx1201`).
- `piper_kernels.ops` (**breaking pre-1.0**, #772): generalized `gated_delta_net`
  (`piper_kernels::gated_delta_net`) to multi-step Gated DeltaProduct (`n_h >= 1` via 5-D
  `[B, T, H, n_h, D]` `key`/`value` and 4-D `[B, T, H_v, n_h]` `beta` + pending buffers, with
  asymmetric fused `causal_conv1d` over `(1 + n_h) * H_k * D_k + n_h * H_v * D_v` channels) across
  the unified chunked WY prefill and recurrent kernels, and added optional
  `decay_lower_bound: float | None = None` (`<= 0`) log-decay clamping to `gated_delta_net` and
  `softplus_decay_gates` (`piper_kernels::softplus_decay_gates`) on NVIDIA (`sm80`–`sm121`) and AMD
  RDNA4 (`gfx1200`/`gfx1201`).
- `piper_kernels.attention` (**breaking pre-1.0**, #772): renamed `trellis_attention_decode`
  (`piper_kernels::trellis_attention_decode`) to `trellis_attention`
  (`piper_kernels::trellis_attention`), generalized sparse block size from hardcoded `4` to
  `block_tokens: int = 1` (power of 2 in `{1, 2, 4, 8, 16, 32}` dividing `pool.page_tokens`),
  cleaned up the sparse routing contract to 3-D `[B, Q_or_1, K]` (head-shared, direct output of
  `sparse_indexer_topk`) or 4-D `[B, Q_or_1, Hkv_or_1, K]` `block_indices` with optional 2-D
  `[B, Q_or_1]` `num_blocks` (`None` scans all `K` entries skipping `-1`), removed
  `active_pages_hint`, and lifted the 128-token single-word live-tail mask cap across NVIDIA
  (`sm80`–`sm121`) and AMD RDNA4 (`gfx1200`/`gfx1201`).
- `piper_kernels.ops` (**breaking pre-1.0**, #772): unified multi-stream residual execution behind
  model-agnostic `stream_combine(streams, h_pre, *, norm=None)` and
  `stream_step(streams, branch_out, h_res, h_post, h_pre=None, *, norm=None, h_pre_aux=None, norm_aux=None, out=None)`
  (replacing `mhc_combine`), supporting identity, static/per-token diagonal retention (`[G]` /
  `[..., G, 1]`), and static/per-token full mixing matrices (`[G, G]` / `[..., G, G]`) plus fused
  single- or dual-read RMSNorm(s); stripped Hyper-Connections-specific kwargs (`residual_scale`,
  `residual_scale_mode`, `residual_aux`, `residual_aux_gate`) out of `rms_norm` so Layer 0
  `_rms_norm` stays strictly single-stream while keeping `hc_prepare`'s prologue self-contained in
  `ops/_hyper_connections/`, and removed unused `residual_aux` / `residual_aux_gate` kwargs from
  `hc_prepare`.
- `piper_kernels.attention` (**breaking pre-1.0**, #772): added `Norm.layer(...)` (mean-subtracting
  LayerNorm with optional `weight`, `bias`, `eps`, and `weight_offset`) support to
  `update_sparse_indexer_keys_`, and renamed `k_group` → `block_tokens` across
  `SparseIndexerKeyCache`, `sparse_indexer_storage_specs`, `update_sparse_indexer_keys_`, and
  `sparse_indexer_topk` (`piper_kernels::sparse_indexer_topk`).
- `piper_kernels.ops`, `piper_kernels.collectives`, `piper_kernels.attention` (**breaking pre-1.0**,
  #772): added frozen `Norm` configuration (`Norm.rms(...)`, `Norm.layer(...)`) exported from
  `piper_kernels.ops` and replaced flat `norm_*` kwargs with `norm: Norm | None = None` across
  `prepare_input`, `linear_projections`, `gated_delta_net`, `all_reduce`, `hc_prepare`, and
  `update_sparse_indexer_keys_` (including weightless `Norm.rms()` support); added Mamba2-style
  gate-before-norm (`norm_before_gate: bool = True`, computing `RMSNorm(x * act(gate))` when
  `False` while keeping residual buffers ungated) across `rms_norm`, fused `prepare_input` /
  `linear_projections`, fused `all_reduce`, and `gated_delta_net` (`piper_kernels::gated_delta_net`
  adds `bool norm_before_gate=True`).
- `piper_kernels.ops` (**breaking pre-1.0**, #772): replaced `InputActivation` and the 6 flat
  activation kwargs (`activation`, `up_first`, `gate_bound`, `up_bound`, `gate_alpha`, `up_bias`)
  on `prepare_input`, `linear_projections`, `ffn`, and `moe_ffn` with a single frozen `Activation`
  object (`Activation.swiglu(...)`, `Activation.gelu_tanh(input_softcap=None)`,
  `Activation.relu2(input_softcap=None)`), adding Squared-ReLU (`relu2`) and shared pre-activation
  tanh softcapping (`c * tanh(x / c)` via `input_softcap`) across unquantized, `ConvRotInt8Tensor`,
  and `ConvRotTrellisTensor` linear/FFN/MoE paths on NVIDIA and AMD RDNA4; packed activation float
  modifiers into `act_params: float[]?` on `convrot_int8_prepare_input`, `convrot_int8_ffn*`, and
  `moe_ffn*`, and removed unused activation arguments from `piper_kernels::convrot_int8_linear`.
- `piper_kernels.attention`: unified dense `piper_attention` and `sparse_piper_attention` onto
  the single Unified K64+V64 engine inside `attention/_piper/` (retiring `attention/_sparse_piper/`
  and the separate K1024/V1024 dense kernels) across NVIDIA (`sm80`–`sm121`) and AMD RDNA4
  (`gfx1200`/`gfx1201`), extracted `merge_attention_lse` into standalone 3-role
  `attention/_lse_merge/`, and renamed the unified ConvRot INT8 projection `custom_op` schemas
  (`piper_kernels::convrot_int8_piper_{project_key,project_value,projected_query_attention_output,projected_query_attention_residual_add_}`)
  and unified `piper_attention_{nvidia,amd}_kernel` symbols while preserving all public Python
  APIs, giving dense `piper_attention` tighter 64-token causal/block centering, and fixing
  winner-frame precision in paired-K128 softmax under large key-center biases.
- `piper_kernels.weights`, `piper_kernels.ops` (**breaking pre-1.0**, #766): made
  `row_offsets=None` (and 3-D `slot_offsets=None`) native end-to-end for uniform-rate
  `ConvRotTrellisTensor` weights across 2-D and 3-D storage, CPU/GPU decode and `F.embedding`,
  `piper_kernels::convrot_trellis_linear` / `piper_kernels::convrot_trellis_linear_projections`
  (`row_offsets: Tensor?` / `Tensor?[]`), and `piper_kernels::moe_ffn` / `piper_kernels::moe_ffn_`
  (native 3-D `[num_slots, out, row_bytes]` contiguous and outer-strided 1-DMA slabs) on NVIDIA
  (`sm80`–`sm121`) and AMD RDNA4 (`gfx1200`/`gfx1201`). Uniform weights store 2-D `[out, row_bytes]`
  or 3-D `[num_slots, out, row_bytes]` `bitstreams` directly without synthesizing `int32`
  `row_offsets` or `int64` `slot_offsets`, removing the 2 GiB `int32` offset cap and adding 64-bit
  decode/linear/MoE addressing (unblocking >2 GiB and >8.58 GiB uniform embedding/weight tables)
  while preserving zero-spill compile-time specialization (`has_row_offsets: constexpr`) for both
  uniform and variable-row checkpoints.
- `piper_kernels.cache` (#804): enabled 128-bit (`v4`/`b128`) vectorized transfers in
  `cache_exchange_slabs_` for 16-byte-aligned `slot_offsets`-indexed slabs on both NVIDIA and
  AMD RDNA4.
- `piper_kernels.ops`, `piper_kernels.attention` (#802): optimized `seq_q=8..16` speculative
  verification by raising `GDN_CHUNK_MIN_SEQ_LEN` to 20 with fused inline `causal_conv1d` across
  recurrent GDN/GDP paths, extending `trellis_kv.sparse_union` autotuning to `seq_q=8..16` with
  explicit `block_tokens` rule bounds, and refreshing RX 9070 XT `gfx1201` tuning rules.
- `piper_kernels.ops`, `piper_kernels.attention`, `scripts/autotune` (#785, #787, #788, #789,
  #790, #791, #794, #796): generalized AMD RDNA4 multi-warp Trellis GEMV to arbitrary `K` and
  `N > 16384`, unified RDNA4 Trellis MoE LDS decode across SwiGLU and 1-input activations for
  all `bpr`, widened RDNA4 `trellis_kv.sparse_union` to 64 KB LDS, generalized interval-rule
  compression/pruning and NVIDIA PDL/arch guardrails, enabled cold-L2 HIP Graph decode timing,
  and refreshed `gfx1201` and `sm120` autotuned rules with zero spills.

### Fixed

- `piper_kernels.ops` (#799): preserved AMD RDNA4 WGP global memory fences and inter-pass
  barriers in two-pass residual kernels.
- `piper_kernels.attention` (#802): fixed signed `int64` wraparound in
  `_compute_sparse_window_bounds` when query offsets approach `INT64_MAX`.

## [0.10.0rc11] - 2026-12-16

Eleventh release candidate for `0.10.0` adding dense `piper_attention` v2 with first-class
`head_dim=256` support across NVIDIA and AMD RDNA4, replacing `SparseIndexerKeyCache`'s open tail
with a counter-free circular ring buffer (single-launch, zero replay/rollback buffers), retiring
legacy shift-buffer `causal_conv1d`, replacing `SparsePiperAttention` with functional
`sparse_piper_attention` + `SparsePiperConfig`, and refreshing 23 RTX 5090 `sm120` LLM stages
under cold-L2 CUDA Graph autotuning.

### Added

- `scripts/autotune`: added read-only L2-flushed single-replay CUDA Graph benchmarking
  (`bench_cudagraph_cold_ms`, `cold_l2=True` default on `use_cuda_graph` stages, with
  `cold_l2=False` opt-out for `ColdWeightRing` linear GEMVs and `moe.{trellis_gemv,int8_gemv}`
  enabled), enabled zero-spill enforcement by default on the CLI (`--allow-spills` opt-out),
  upgraded `Refine` screening under `coarse_anchor_only` to evaluate seeds and neighbors across
  all workload runners apples-to-apples, and added recursive `leaf_coverage_summary()` reporting
  (`writable` / `invariant` / `untuned`) in `--list`.
- `scripts/autotune`: added `all_launched_spills` (zero-launch single-pass spill inspection across
  every Triton/Gluon kernel launched by a workload probe, automatically setting AMDGPU SGPR checks
  on HIP targets) and `build_shaped_workload_harness` (multi-shape workload/spill/runner harness
  builder).

### Changed

- `piper_kernels.attention` (**breaking pre-1.0**): replaced the `SparsePiperAttention`
  `torch.nn.Module` wrapper with the functional `sparse_piper_attention(query, key, value, config, ...)`
  operator paired with the immutable `SparsePiperConfig(head_keep_ratios, *, routing="minmax")`
  value object (and updated `projected_attention(..., sparse=...)` to accept `SparsePiperConfig`),
  keeping ratio normalization off the inference path while preserving single-graph
  `torch.compile(fullgraph=True, dynamic=True)` reuse across layers with different keep ratios.
- `piper_kernels.attention` (**breaking pre-1.0**, #752): rewrote dense `piper_attention` and
  dense ConvRot INT8 `projected_attention` across NVIDIA (`sm80`–`sm121`) and AMD RDNA4
  (`gfx1200`/`gfx1201`) to add first-class `head_dim=256` support alongside `64`/`128`, unify
  dense Q/K quantization onto per-token FP32 scales and dense V onto explicit 5-D tile-packed
  `[B, H_kv, S_pad // 64, D, 64]` INT8, upgrade NVIDIA to a fixed double-buffered `cp.async`
  direct-MMA kernel with parallel 2-pass K1024/V1024 prep (`block_m=128` D=256, zero-spill
  RTX 5090 tuned), upgrade AMD RDNA4 to a pinned-VOPD Gluon kernel with register-resident
  `D=256` Q and zero-spill RX 9070 XT WGP tuning, and flatten dense Piper plans and launchers.
- `piper_kernels.ops` (**breaking pre-1.0**): retired `causal_conv1d`'s legacy shift-buffer
  `conv_state` layout (`conv_state_pos=None`) so both `causal_conv1d` and `gated_delta_net`
  share a single circular ring-buffer contract (`conv_state` of shape
  `[num_slots, ring_size >= state_len + 1, channels]` paired with read-only `conv_state_pos`).
- `piper_kernels.attention` (**breaking pre-1.0**, #758): replaced `SparseIndexerKeyCache`'s
  fixed `[k_group - 1]` open tail, `num_tokens`/`num_blocks`/`tail_lengths`/`reset_()`, and
  `update_sparse_indexer_keys_(..., valid_tokens=..., commit=...)` with a counter-free circular
  tail ring (`tail_ring_size`, defaulting to `k_group`; 3-D `[B, tail_ring_size // k_group,
  rope_dim]` group-start RoPE ring) driven by a read-only `start_pos: int | torch.Tensor = 0`
  cursor, unifying block compression and tail-ring updates into a single GPU launch across
  decode, speculative MTP verification, dynamic `torch.compile`, and long prefill with zero
  replay or rollback buffers.
- `scripts/autotune`: migrated all NVIDIA and AMD autotune plugins onto `all_launched_spills` and
  `build_shaped_workload_harness` / `build_workload_stage_harness(..., spill_workloads=...)`,
  removing manual kernel-list spill wiring, duplicate multi-kernel probe passes, and superseded
  `max_kernel_spills` / `spill_pairs` machinery.
- `piper_kernels` (NVIDIA `sm120` RTX 5090): refreshed the remaining 23 LLM stages under the
  upgraded cold-L2 CUDA Graph + full-runner `Refine` engine (0 B spills): `trellis_kv.sparse_union`
  (+12–20% on D=256 sparse prefill), `hyper_connections.int8_m1` (+14% on 20480-wide hidden),
  `convrot_int8_linear.gemm` (+2–8% across 8 regimes), `trellis_linear.{gemv,gemm}` (+2–7%),
  `trellis_kv.frozen` (+3% on D=128 M<=8 and D=256 M<=32), and `moe_router.simt` (+2%, enabling
  1-launch fused SIMT at M=2 on SM12x).
- `piper_kernels` (NVIDIA `sm120` RTX 5090): refreshed `moe.trellis_gemv`, `moe.int8_gemv`, and
  `trellis_linear.scratch` under the upgraded cold-L2 CUDA Graph + full-runner `Refine` engine
  (+4–6% on 3 `moe.trellis_gemv` buckets, 0 B spills).

### Fixed

- `scripts/autotune`: recovered pre-warp-specialization `num_warps` from `glir`/`ttgir` in
  `cuda_spill_stores` so standalone spill checks on `gl.warp_specialize` Gluon kernels (such as
  `trellis_kv.frozen`) do not fail recompilation with expanded consumer+producer warp counts.
- `scripts/autotune`: added `bs=32` small-batch (`rows=64/128/256`) workloads to
  `trellis_linear.scratch` so `tma_large_weight_max_small_batch` is exercised during tuning.

## [0.10.0rc10] - 2026-12-16

Tenth release candidate for `0.10.0` adding fused GDN speculative verify (`update_pending=True`)
and wait-free split-V RMSNorm, optimizing `trellis_kv` (zero-LDS warp32 WHT, zero-page fast-skip,
4096-wide last-CTA quant), extending AMD RDNA4 batched Trellis MoE GEMV to `block_m<=8`, closing
NVIDIA `sm120` Blackwell kernel gaps and autotuning all 48 LLM stages on RTX 5090, and allowing
large uniform 2-D `ConvRotTrellisTensor` meta/FakeTensor shells and `cat_plan` descriptors above
`int32` `row_offsets`.

### Added

- `piper_kernels.ops`: added `update_pending=True` to `gated_delta_net` to fuse speculative
  verify `causal_conv1d`, pending-prefix replay, recurrence, and pending-buffer updates into a
  single kernel launch, alongside wait-free split-V output RMSNorm (#750).
- `scripts/autotune`: added CUDA Graph + `GraphWorkspace` benchmarking (`use_cuda_graph`,
  `--cuda-graph` / `--no-cuda-graph`), per-stage `max_spill_bytes`, strict CUDA `ptxas` spill
  parsing, `src_hash` provenance freshness checks (`--status`), cold-weight rotating ring +
  L2-hot activation harnesses for `convrot_int8_linear.gemv` and `trellis_linear.gemv`, and
  unaligned / multi-head-dim spill probes (`mhc_proj`, `gdn_chunk`, `trellis_kv.encoder`) (#753).

### Changed

- `piper_kernels.attention`: optimized `trellis_kv` with zero-LDS warp32 WHT, zero-page
  fast-skip, and 4096-wide last-CTA page quantization (#751).
- `piper_kernels` (AMD RDNA4 `gfx1201`): extended batched Trellis MoE GEMV schedules to
  `block_m<=8` with zero register spills (#749).
- `piper_kernels` (NVIDIA `sm120` / Blackwell): closed cross-vendor kernel gaps across
  `recurrent` (wait-free split-V RMSNorm on M=1 decode), `hyper_connections` (PDL across BF16/INT8
  paths, wider SM120 tiling, raised `max_fused_rows=256`), `moe` & `moe_router` (Trellis MoE
  `cta_win64` + wider batched decode gate, INT8 MoE PDL + `batched_warps_n=8`, single-launch fused
  SIMT router decoupled from 8-warp standalone top-k + TMA TC `large_block_m=32` up to `M=128`), `trellis_kv` (`l2_budget_mb=512`,
  `min_tiles_per_split=2` on WS prefill, `pdl_epilogue=True`), `convrot_int8_linear` & `weights`
  (DP4A GEMV + PDL, `use_warp32`, `evict_first` Trellis decode), and `slot_cache` (unmasked
  interior-tile fast path + PDL `plan_waves -> build_wave_map`) (#753).
- `piper_kernels` (NVIDIA `sm120` RTX 5090): autotuned all 48 LLM inference stages across 11
  operator families with zero register spills enforced (`sampling`, `slot_cache`, `qkv_prepare`,
  `moe_router`, `recurrent`, `hyper_connections`, `sparse_indexer`, `trellis_kv`,
  `convrot_int8_linear`, `trellis_linear`, `moe`) (#753).

### Fixed

- `piper_kernels.weights`: allowed uniform 2-D `ConvRotTrellisTensor` `meta`/`FakeTensor` shells
  and `cat_plan` descriptors whose logical byte span exceeds `int32` `row_offsets` (e.g. 160M-row
  PLE tables loaded via `RowTable`), while keeping concrete CPU/GPU bounds fail-closed (#754).
- `scripts/autotune`: fixed `trellis_linear.use_pdl` passing Trellis `block_size=128` as ConvRot
  `group_size`, added `d=256` spill probing to `trellis_kv.encoder`, and aligned
  `trellis_kv.sparse_union` search-space guards with `test_policy.py` full-tile invariants (#753).

## [0.10.0rc9] - 2026-12-15

Ninth release candidate for `0.10.0` adding host-less `SlotDirectory` and `cache_scatter_slabs_`
for 4-tier `HostStore` weight offload (retiring pinned-host EWMA `SlotCache` and exclusive UVA
swap paths), fusing single-launch Split-K reductions across MoE up-projection, MoE router top-k,
and BF16 `hc_down_tc` via `arrive_last_cta`, unifying `hc_prepare` onto a custom-op TC path,
extending RDNA4 (`gfx1201`) autotuning and multi-warp / fused Trellis GEMV to `M<=8`, and
standardizing `unquantized` float-path naming.

### Added

- `piper_kernels.cache`: added pure host-less `SlotDirectory` (`policy="ewma"`, with
  `SlotDirectorySpecs`, `slot_directory_storage_specs`, optional multi-tier `item_tier` /
  `tier_resident_counts`, read-only `ewma` / `slot_to_item` accessors, and zero-readback
  `commit_resident_()`), GPU-only directory planners (`cache_plan_fetch_` returning `FetchPlan`,
  `cache_plan_waves_` with bounds-checked `(item_offset, item_count)` and caller-owned output
  buffers, and single-CTA `cache_build_wave_map_`), and pure predicated pinned-host → VRAM
  scatter `cache_scatter_slabs_` with optional per-item `item_bytes` and vendor-tuned bounded CTA
  grid caps (`scatter_max_grid`) for 4-tier `HostStore` offload (#739, #747).

### Changed

- `piper_kernels.ops`: fused Split-K final reductions via Layer 0 `arrive_last_cta` across MoE
  up-projection (retiring `moe_splitk_reduce_kernel`), single-launch SIMT `moe_router` top-k, and
  BF16 `hc_down_tc`; unified `hc_prepare` onto a 2-kernel TC path registered as a `custom_op`
  (#733, #737, #743, #744).
- `piper_kernels` (AMD RDNA4 `gfx1201`): autotuned RX 9070 XT tuning tables (including
  `sparse_indexer` and `slot_cache`) and extended multi-warp and fused Trellis GEMV schedules to
  `M<=8` (#738, #741, #746).
- `piper_kernels`: reserved `dense` for dense-vs-sparse paths and renamed float paths to
  `unquantized` across internal kernels/docs (#745).

### Fixed

- `piper_kernels`: fixed precompile capture order, sparse Piper tuning, and PyTorch 2.15
  compatibility checks across autotune, AMD, and sampling paths (#740).

### Removed

- `piper_kernels.cache`: removed the superseded pinned-host EWMA `SlotCache` and exclusive
  full-duplex UVA swap paths (`CacheMode`, `cache_rebalance_`, `cache_stage_wave_`,
  `SlotCache(..., mode=..., tier_resident_counts=..., tier_host_counts=...)`,
  `TieredSlab.tier_slot_bytes`, and `waves` tuning stage). `SlotCache` is now strictly an
  inclusive S3-FIFO write-through UVA cache (`cache_fetch_` / `cache_put_`), while EWMA weight
  offload lives cleanly on `SlotDirectory` + `cache_scatter_slabs_` (#739, #747).

## [0.10.0rc8] - 2026-12-14

Eighth release candidate for `0.10.0` adding zero-payload-I/O 3-D quantized slot stacking and
concatenation (`stack_plan`, 3-D `cat_plan`, `torch.stack`, `unsqueeze(0)`), fusing unconditional
scratch clearing into `cache_plan_waves_` for race-free continuous-batching wave overlap across
CUDA/HIP Graph replays, exposing `piper_kernels.ops.GraphWorkspace` for zero-memset graph lanes,
and fusing single-launch Split-K reductions across ConvRot INT8 and Trellis linear operators with
retuned SM120 GEMV schedules.

### Added

- `piper_kernels.weights`: extended `QuantizedWeight.cat_plan` and `torch.cat(..., dim=0)` to 3-D
  `[num_slots, out, in]` weights and added 2-D→3-D slot promotion via `weight.unsqueeze(0)`,
  `torch.stack(..., dim=0)`, and zero-payload-I/O `QuantizedWeight.stack_plan(weights, dim=0,
  cpu_slots=...)` across `ConvRotInt8Tensor` and `ConvRotTrellisTensor`, including automatic
  uniform + variable-row Trellis layout alignment, per-slot run coalescing, and 8-byte
  `slot_offsets` alignment for `block_size == 256` (#726, #730).
- `piper_kernels.ops`: exposed `GraphWorkspace` context manager backed by Layer 0 self-resetting
  arrival counters (`arrive_last_cta`) so serialized CUDA/HIP Graph captures draw pre-zeroed
  scratch lanes without recording per-launch `torch.zeros` memsets (#720, #724).

### Changed

- `piper_kernels.cache`: `cache_plan_waves_` now unconditionally clears stale persistent scratch
  mappings (e.g., left by `cache_fetch_`) in a fused prologue inside
  `slot_cache_plan_waves_kernel` before scanning `requested_ids` (zero extra kernel launches, zero
  writes when scratch is already clear, and zero host syncs), keeping Wave 0 strictly resident-only
  and 2-stream `Wave 0 || Stage 0` overlap race-free across eager calls and CUDA/HIP Graph replays
  (#726, #729).
- `piper_kernels.ops`: fused Split-K final reduction into ConvRot INT8 (`int8_gemm_splitk_kernel`)
  and Trellis linear (`trellis_w8a8_gemm_*` / `trellis_dp4a_w8a8_gemv_*` /
  `trellis_int8_dot4_gemv_*`) kernels using Layer 0 self-resetting arrival counters, retiring the
  separate `int8_splitk_reduce_kernel` launch and retuning SM120 zero-spill GEMV schedules
  (#720, #721, #725).

## [0.10.0rc7] - 2026-12-14

Seventh release candidate for `0.10.0` adding zero-payload-I/O quantized weight planning
(`slot_slice_plans`, `cat_plan`, `align_storage_layout`, `align_storage_layout_plan`, and unified
`StoragePlan`), slab-backed `SparseIndexerKeyCache` specs/slicing and `hc_prepare(down_scale=...)`,
completing the 4-role kernel package migration and closed-world architecture guardrails across all
operators with zero-spill autotuned SM89, SM120, and RDNA4 (`gfx1201`) schedules, and unifying
INT8 attention quantization onto Layer 0 IEEE-754 round-to-nearest-even.

### Added

- `piper_kernels.attention`: added `sparse_indexer_storage_specs` /
  `SparseIndexerKeyCache.storage_specs`, `SparseIndexerKeyCache.slice(start, end)`, and
  `SparseIndexerKeyCache.tensors()`, plus strided `num_tokens` and interleaved per-slot
  arena support so `SparseIndexerKeyCache` can be backed directly by caller-managed slabs
  such as `piper_loader.PageCache` (#706, #711).
- `piper_kernels.ops`: added optional `down_scale: float | None = None` (default `1.0`)
  to `hc_prepare` across all dense and `ConvRotInt8Tensor` paths (scaling
  `x @ down_weight.T` in FP32 before `down_bias` and `activation` without scaling
  `inject_logits`) so callers can pass `1.0 / num_streams` without pre-scaling weights on
  CPU (#706, #711).
- `piper_kernels.weights`: added format-agnostic `QuantizedWeight.slot_slice_plans(indices=None, cpu_slots=...)`
  for contiguous 3-D→2-D slot slicing/unbinding and `QuantizedWeight.align_storage_layout(target)`
  for cross-device `meta`-safe layout compatibility and zero-copy uniform→variable-row Trellis
  promotion across `ConvRotInt8Tensor` and `ConvRotTrellisTensor`, and expanded
  `ConvRotTrellisTensor.cpu_validated_slots` to `("row_offsets", "slot_offsets")` (#710, #713).
- `piper_kernels.weights`: added declarative `ConcatSlotSpan`, `StorageSlotSpec`,
  `QuantizedWeight.cat_plan(weights, dim=0, cpu_slots=...)`, and
  `QuantizedWeight.align_storage_layout_plan(target)` returning unified `StoragePlan`s so
  disk-native loaders can concatenate and align quantized weights lazily without reading payload
  bytes into RAM (#716).

### Changed

- `piper_kernels.attention`: unified INT8 Q/K/V, projected ConvRot epilogue, sparse-indexer
  key/query, and Trellis KV query quantization onto Layer 0 hardware IEEE-754 round-to-nearest-even
  (matching `torch.round()`) via `_triton/primitives.py` instead of hand-rolled half-away-from-zero
  or floor rounding, reducing Gluon epilogue instruction counts and spill stores with zero public
  API or storage changes (#714).
- `piper_kernels.weights`: unified `RowSlicePlan`, `ColSlicePlan`, and `ColSliceSlot` into
  `StoragePlan` and `SliceSpan` (`SlotSpan | StridedSlotSpan | GatherSlotSpan | None`) across
  `row_slice_plan`, `col_slice_plan`, `slot_slice_plans`, `cat_plan`, and
  `align_storage_layout_plan` (#710, #713, #716).

## [0.10.0rc6] - 2026-12-11

Sixth release candidate for `0.10.0` standardizing public APIs, domain namespaces, and zero-`Any`
static typing across all seven public packages, adding uniform Trellis storage without
`row_offsets` on `ConvRotTrellisTensor`, KV-only `prepare_attention_qkv` (`query=None`), and
full-prefix circular ring commits across `causal_conv1d` and `gated_delta_net`, optimizing small-`N`
`freeze_trellis_kv_pages_`, GPU sampling/verification, and single-launch `cache_plan_waves_`, and
migrating `trellis_kv`, `trellis_linear`, and `convrot_int8` linear to the 4-role vendor layout
with zero-spill autotuned SM89, SM120, and RDNA4 (`gfx1201`) schedules.

### Added

- `piper_kernels.weights`: added uniform Trellis storage support on `ConvRotTrellisTensor`
  (omitting `row_offsets` and 3-D `slot_offsets`, storing 2-D `[out, row_bytes]` or 3-D
  `[num_slots, out, row_bytes]` `bitstreams` including zero-copy outer-strided 1-DMA slabs) with
  O(1) `TrellisLayout.from_storage` rate derivation, zero-CPU-I/O `validate_cpu_slots` /
  `row_slice_plan` / `col_slice_plan` / `shard_quantized_weight`, automatic uniform export from
  scalar `from_hp(..., code_bits=float)`, and zero GPU kernel or metadata schema changes (#642).
- `piper_kernels.attention`: added KV-only mode (`query=None`) to `prepare_attention_qkv`
  so MTP KV-only catchup and MTP prefill can run fused K-norm, partial split-half RoPE,
  and flat/paged K/V scatter (returning `None` or `k_out` when `return_k=True`) without
  allocating a dummy `query` tensor (#607, #630).
- Exported missing public typing aliases used in public signatures (`SparseRouting` in
  `piper_kernels.attention`, `InputActivation` in `piper_kernels.ops`, and `ColSliceSlot` in
  `piper_kernels.weights`), replaced private `_SymInt` return annotations on `TrellisKVPagePool`
  properties with `int | torch.SymInt`, updated `VERSIONING.md` to cover all seven public
  packages (adding `piper_kernels.cache`), and added an architecture guardrail enforcing
  self-contained public signatures (#660).
- Tightened public typing to eliminate all `Any` from the seven public packages: added and exported
  `WeightFormatId` in `piper_kernels.weights` (with overloaded `resolve_weight_format` narrowing
  literal format IDs) and `PreparedActivationFormat` in `piper_kernels.ops`, parameterized
  `QuantizedWeight.empty_active` / `ConvRotTrellisTensor.empty_active` generically over
  `target_type`, tightened public storage/metadata mappings to `Mapping[str, object]` /
  `dict[str, object]`, and banned `Any` in the public API guardrail (#661).

### Changed

- **Breaking (`piper_kernels`):** top-level `piper_kernels.__all__` now exports only the five
  canonical domain namespaces (`attention`, `cache`, `collectives`, `ops`, `weights`); removed
  the 15 legacy top-level op re-exports (`SparsePiperAttention`, `piper_attention`,
  `projected_attention`, `sparse_piper_coarse_residual`, `causal_conv1d`, `conv3d`, `ffn`,
  `gated_delta_net`, `linear`, `linear_projections`, `moe_ffn`, `moe_router`, `prepare_input`,
  `rms_norm`, `softplus_decay_gates`) so every symbol has one canonical domain import path (#660).
- **Breaking (`piper_kernels.ops`):** unified activation parameters and sentinels across all
  operators and `torch.library` custom-op schemas:
  - renamed `activation_fn` to `activation` on `conv3d`, `ffn`, `linear_projections`,
    `moe_ffn`, `prepare_input`, and the corresponding `piper_kernels::*` schemas (clear any
    persistent `TORCHINDUCTOR_CACHE_DIR` when upgrading across custom-op schema renames);
  - replaced string `"none"` with `None` on `causal_conv1d`, `gated_delta_net`
    (`conv_activation`), and `hc_prepare` (`Literal["silu"] | None`), removing the duplicate
    `ConvActivation` and `HCActivation` aliases;
  - standardized the primary tensor argument name from `x` to `input` across `causal_conv1d`,
    `hc_gate_mix`, `hc_prepare`, `mhc_combine`, `mhc_prepare`, and `rms_norm` (#660).
- **Breaking (`piper_kernels.attention`):** changed `update_sparse_indexer_keys_`
  `norm_weight_offset` default from `1.0` to `0.0` (matching every other RMSNorm operator; pass
  `norm_weight_offset=1.0` explicitly for zero-centered `1 + weight` models), and standardized
  `SparseIndexerKeyCache.empty(..., device=None)` to default to CPU (matching
  `TrellisKVPagePool.empty` and `torch.empty`) (#660).
- **Breaking (`piper_kernels.cache`, `piper_kernels.weights`):** hid internal `_`-prefixed
  constructor parameters from `SlotCache.__init__` (construct via `SlotCache.empty()` or
  `SlotCache.from_tensors()`) and `ConvRotTrellisTensor.__new__` (#660).
- **Breaking (`piper_kernels.ops`):** replaced `causal_conv1d`'s `pending_x` / `pending_len`
  deferred-replay arguments with full-prefix circular ring commits across `causal_conv1d`
  (GDN `dilation=1` and PLE `dilation=3`) and fused `gated_delta_net`: whenever
  `ring_size >= state_len + seq_len`, `commit=True` writes every token into disjoint free
  ring slots without overwriting prior history so speculative MTP callers commit any
  accepted prefix `0..V` via `conv_state_pos += n_acc` with zero pending conv buffers or
  replay (#607, #636).

### Performance

- `piper_kernels.attention`: optimized small-to-medium page-count `freeze_trellis_kv_pages_`
  latency by fusing K+V RHT and Viterbi launches when `key_bpw == value_bpw` (across NVIDIA
  SM8x/SM12x and AMD RDNA4), eliminating intermediate `torch.zeros` memsets, and adding
  SM-scaled 1-pair (2-token/group) in-SMEM-BP (with preloaded `x_rot_t` traceback) and L2-BP
  NVIDIA encoder tiers — cutting 10-layer `bpw=4, D=256, H_kv=2, PT=64` RTX 5090 latency
  from `6.00 ms` to `0.73 ms` (`8.2x`) at `N=1`, `0.75 ms` (`8.0x`) at `N=2`, `1.33 ms`
  (`4.5x`) at `N=4`, `2.84 ms` (`2.1x`) at `N=16`, and `9.35 ms` (`1.21x`) at `N=64` with
  bit-exact parity and zero spills across all 7 targets (#607, #633).
- `piper_kernels.ops`: added a 1-pass / partial-compaction fast path and radix/4-way fallback
  to `top_k_top_p_sample` and `speculative_verify` (#625, #626, #632).
- `piper_kernels.cache`: fused `cache_plan_waves_` into a single-launch `O(K)` Triton kernel
  (#629).
- `piper_kernels.ops`: added multi-warp batched RDNA4 Trellis MoE decode kernels (#621) and
  NVIDIA short-K unroll + tuple-simplified Trellis W8A8 MoE GEMV (#628).
- Migrated `trellis_kv`, `trellis_linear`, and `convrot_int8` linear to the 4-role vendor layout
  with declarative JSON tuning tables and autotuned SM89, SM120, and RDNA4 (`gfx1201`) schedules
  with zero register spills (#641, #643, #648, #649, #653, #654, #655, #656, #657, #659).

## [0.10.0rc5] - 2026-12-09

Fifth release candidate for `0.10.0` adding ping-pong double-buffered transient scratch in
`cache_stage_wave_`, O(K) EWMA `SlotCache` fetch with fused multi-slab transfers, stateless GPU
`top_k_top_p_sample` and `speculative_verify`, 1.0/1.5 bpw Trellis v4 with a unified 64 KiB SMEM
Viterbi engine, native `torch.cat` / polymorphic weight sharding, fused `moe_router` `prepare_for`
and Split-K routing, exact 4-token sparse live-tail masking with fused trellis decode reduction,
and SM8x/SM12x/RDNA4 schedule optimizations.

### Added

- `piper_kernels.cache`: added `double_buffer: bool = False` ping-pong scratch staging to
  `cache_stage_wave_` (requiring even `num_scratch >= 2`) for async compute/transfer overlap and
  made wave scratch fully transient so `cache.item_to_slot` remains read-only across waves
  (safe for Wave 0 / Stage 0 overlap) (#620).
- `piper_kernels.ops`: added stateless, CUDA/HIP-Graph-safe `top_k_top_p_sample` and
  `speculative_verify` GPU operators (`piper_kernels::top_k_top_p_sample` and
  `piper_kernels::speculative_verify`) with histogram-pruned compaction + exact binary-search
  fallback, optional XGrammar int32 `token_bitmask`, read-only `seen_mask`/`token_counts`
  penalties (`state_indices` with `<0` skip + intra-round draft penalty tracking), per-row or
  scalar GPU controls (zero host syncs), stateless Philox4x32-10 `(seed, pos)` RNG, and
  continuous-batching `valid_len` + padded/ragged verify support across NVIDIA SM8x/SM12x and AMD
  RDNA4 (`gfx1200`/`gfx1201`) with `0` register spills across all 7 targets (#616).
- `piper_kernels.weights`: added 1.0 and 1.5 bpw Trellis v4 support (`step_bits` in `[2, 12]`,
  all 11 rungs `1.0..6.0` in 0.5-bpw steps for `block_size >= 64`) and unified the Viterbi
  forward encoder onto a `<= 64 KiB` SMEM butterfly engine across `k=2..12` (#595).
- `piper_kernels.weights`: added native `torch.cat(..., dim=0)` and polymorphic sharding support
  across quantized weight tensors (#588).
- `piper_kernels.ops`: added `prepare_for` fused warp32 ConvRot INT8 activation preparation in
  `moe_router` and shared the `prepare_for` contract and `L0` `PreparedActivation` across `ops`
  and `attention` (#596, #597).
- `piper_kernels.ops`: fused `M=1..15` speculative ring `conv1d` directly into the unified
  `gated_delta_net` recurrent kernel (#593) and fused residual + RMSNorm into `hc_prepare` with
  promoted `L0` warp32 INT8 primitives (#587).
- `piper_kernels.attention`: added exact 4-token sparse live-tail masking across frozen
  `TrellisKVPagePool` pages and live BF16/FP16 tails in `trellis_attention_decode` (requiring
  `num_pages` to define the frozen/tail boundary in sparse live-tail mode) (#586).

### Changed

- `piper_kernels.weights`, `piper_kernels.ops`: **Breaking:** tightened `block_size=256` 3-D
  `ConvRotTrellisTensor` `slot_offsets` alignment from 4 bytes to 8 bytes so NVIDIA MoE shares
  the 64-bit `ld.global.cs.v2.u32` load path with linear (#604).
- `piper_kernels.cache`: replaced `O(N)` EWMA decay and `O(M*R)` full-resident victim scans in
  `cache_fetch_` with `O(1)` global inverse-scale decay (`ewma_state[0]`), deterministic
  power-of-32 sampled victims (`ewma_state[1]` warmup cursor), step-stamped pinning
  (`ewma_state[2:]`), fast 0-miss exit, and fused 1..3-slab UVA transfers with SM100+ PDL overlap
  (#617).
- `piper_kernels.attention`: fused sparse live-tail mask packing into `_prep_query_int8_kernel`
  (#592), unified RDNA4 MODE 0 trellis decode with branchless Split-D (#608), and fused small
  live-tail attention into a unified cross-vendor trellis decode reduce kernel while preserving
  NVIDIA SM12x PDL overlap and parallel ConvRot quantization (#614).
- `piper_kernels.ops`: unified `moe_router` (including `M=1`) onto a stateless 2-stage Split-K
  TC/WMMA & SIMT router with fused `tl.topk` (#589), tuned RDNA4 WMMA with Stage-2 fused
  shared-gate dot (#594), tuned NVIDIA SM8x small-batch Split-K schedules (#601), and capped SM8x
  `block_m=8` SIMT `block_k=256` when piggybacking `prepare_for=` (#610).
- `piper_kernels.ops`: unified NVIDIA `bs=256` W8A8 `dp4a` GEMV across `1..6` bpw (#598) and
  `M=1` MoE across `SM80..SM121` (#611), simplified batched Trellis MoE GEMV with 5-stage PDL
  and warp32 activations (#600), recovered SM12x `bm=4` `down_proj` occupancy via split `u32.cs`
  loads (#606), and consolidated `L0` Gluon SwiGLU helpers (#613).
- `piper_kernels.ops`: tuned RDNA4 `hc_prepare` WMMA schedules with fused residual-only prologue
  (#591) and NVIDIA SM8x ConvRot INT8 Tensor-Core one-shot schedules (#602).
- `piper_kernels.ops`: unified shift-register `conv1d` and tuned RDNA4 multi-token
  `gated_delta_net` schedules (#603), and widened SM8x recurrent V tiles (`block_v=32`) with
  `GdnRecurrentWorkload` (#609).
- `piper_kernels.weights`: unified standalone ConvRot INT8 row preparation across NVIDIA and AMD
  into a single-pass in-register multi-chunk kernel covering widths up to `K=32768` (#599).

### Fixed

- `tests`: fixed RDNA4 parity test failures across 6 test suites (#605) and updated the mocked
  CUDA capability `prepare_input` test to run under `FakeTensorMode` (#612).

## [0.10.0rc4] - 2026-12-07

Fourth release candidate for `0.10.0` adding multi-tier mixed-bitrate `SlotCache` and prefill wave
streaming, fused `prepare_attention_qkv`, circular guard-free `TrellisKVPagePool` with
`page_tokens=4` and fused decode gating/ConvRot handoff, token-major `[B, S, H, D]` attention
unification, the unified `PreparedActivation` handoff API, and SM100+/SM12x PDL and AMD RDNA4
kernel optimizations.

### Added

- `piper_kernels.cache`: added multi-tier mixed-bitrate `SlotCache` (`tier_slot_bytes` on
  `TieredSlab`, `item_tiers`, `tier_resident_counts`, and `tier_host_counts` for shared-scratch
  EWMA caches) and prefill wave streaming (`WavePlan`, `cache_plan_waves_`, `cache_stage_wave_`,
  and `SlotCache.clear_scratch_()`) so prefill can stream arbitrarily many missed experts through a
  small fixed scratch pool without host syncs or directory churn (#582).
- `piper_kernels.attention`: added `prepare_attention_qkv`, a single-launch cross-accelerator
  Triton operator fusing strided Q/K/V unpacking, optional per-head QK-Norm (`norm_weight_offset`
  for `w` and `1 + w`), full/partial split-half RoPE (per-token or fused `positions` table
  lookup), and optional flat/ring or paged KV-cache scatter across NVIDIA SM8x/SM12x (with
  SM12x PDL on decode and work-per-CTA prefill grouping) and AMD RDNA4 (`gfx1200`/`gfx1201`)
  (#577, #578).
- `piper_kernels.attention`: fused optional `attn_gate` and ConvRot `prepare_for` handoff directly
  into `trellis_attention_decode` with SM12x PDL overlap and a parallel ConvRot epilogue (#576,
  #581).

### Changed

- `piper_kernels.ops`, `piper_kernels.attention`: **Breaking:** unified pre-prepared activation
  handoff onto `PreparedActivation` (replacing `PreparedInput` / `PreparedInputFormat` /
  `MoEActivation`, renaming `linear_prepared` to `linear`, and passing `PreparedActivation`
  directly as the input tensor across `linear`, `linear_projections`, `ffn`, `moe_ffn`,
  `conv3d`, and attention operators) (#583).
- `piper_kernels.attention`: **Breaking:** unified `piper_attention`, `SparsePiperAttention`,
  `sparse_piper_coarse_residual`, and `TrellisKVPagePool` active tensors onto token-major
  `[B, S, H, D]` layout (retiring contiguous-output NVIDIA branches and vectorizing aligned strided
  stores on SM89/SM120) (#570, #573).
- `piper_kernels.attention`: **Breaking:** switched `TrellisKVPagePool` to a guard-free circular
  tail-biting `V=1, L=11` format (removing `key_seeds` and `value_seeds` to shrink pool storage
  from 6 to 4 tensors across `trellis_kv_storage_specs`, `TrellisKVPagePool.from_tensors`, and
  custom-op schemas), added `page_tokens=4` support alongside `{16, 32, 64}` across dense/sparse
  decode, prefill, S3-FIFO offload, and encoder kernels, and fused paged traceback + scale scatter
  directly into the persistent RDNA4 Gluon Viterbi encoder (removing the separate traceback
  kernel and unfused driver path; zero register spills across `sm_80..sm_121` and
  `gfx1200`/`gfx1201`) (#568).
- `piper_kernels.attention`: unified all NVIDIA dense Piper Attention targets (SM8x/SM12x) onto the
  `cp.async` Gluon kernel, retired `value_log_scale` storage/compute across dense Piper and
  `convrot_int8_piper`, and clamped tiny-value-scale `exp2` overflow in `safe_softmax` (#575).
- `piper_kernels.cache`: batch-vectorized `policy="s3_fifo"` `cache_fetch_` and `cache_put_`
  GPU kernels across hit pinning, zero-sort duplicate detection, closed-form warmup, full-ring
  Small/Main/Ghost batch admission/eviction, and CLOCK `min_f` fast-forward; packed
  `(stamp << 2) | freq` into `s3_stamp` (shrinking opaque `s3_flags` to `(num_items,)` and
  tracking `scratch_used` in `s3_state[10]` for O(1) empty-scratch skips), enabled SM100+ PDL
  into UVA transport, and added RDNA4 `.cg` intra-CTA coherency with zero register spills across
  SM120 and `gfx1201` (#572, #574).
- `piper_kernels.ops`, `piper_kernels.attention`: enabled SM100+/SM12x native PDL across linear,
  MoE decode, quantized ConvRot INT8 `hc_prepare` (with NVIDIA M=1 `dp4a`), and
  `sparse_indexer_topk` (#564, #567, #571); fused `causal_conv1d` into M=1 `gated_delta_net`
  decode (#565); added RDNA4 M=1 `v_dot4_i32_i8` and tuned WMMA for INT8 `hc_prepare` (#580);
  optimized `sparse_indexer_topk` across 4K-1M decode, D=256, 32K single-tile radix, 11-bit DSA,
  and unified single-launch compression for MTP and RoPE (#566, #571, #584); and tuned NVIDIA
  `SM8x` `M=1` `moe_router` Split-K (`block_k=1024/512`, dedicated shared-gate CTA) (#569).

## [0.10.0rc3] - 2026-12-06

Third release candidate for `0.10.0` adding the GPU-driven `piper_kernels.cache` offload domain
(`SlotCache`, `TieredSlab`, EWMA with persistent inclusive scratch, and O(K) S3-FIFO), fused
Hyper-Connections (`mhc_prepare`, `mhc_combine`, `hc_prepare`), exact Trellis `code_bits`
quantization, head-major sparse attention standardization, and broad NVIDIA SM8x/SM12x and AMD
RDNA4 kernel optimizations.

### Added

- `piper_kernels.cache`: added `policy="s3_fifo"` (O(K) Small/Main/Ghost GPU directory with
  2-bit saturating frequencies and per-step active pinning), `cache_put_` (single-pass
  write-through from GPU staging sources to VRAM and pinned host RAM for `inclusive` caches),
  and [docs/cache.md](docs/cache.md) (#557).
- `piper_kernels.cache`: added Layer 1 pinned-host <-> device fixed-slot cache domain with
  `TieredSlab`, `SlotCache`, `slot_cache_storage_specs`, `cache_fetch_`, and `cache_rebalance_`
  (`policy="ewma"`, `mode="exclusive"` in-place full-duplex UVA swaps and `mode="inclusive"`
  1-way gathers, multi-slab 1-D arena offsets, `torch.compile`, and CUDA/HIP Graph support)
  (#552).
- `piper_kernels.ops`: added fused Hyper-Connections operators `mhc_prepare`, `mhc_combine`,
  and low-rank `hc_prepare` (plus `HCActivation`) for Manifold-Constrained and low-rank
  multi-stream residual routing (#522, #533).
- `piper_kernels.attention`: added zero-keep caller block routes and scalar `keep_ratio`
  support to `SparsePiperAttention` (#535).
- `piper_kernels.weights.trellis`: added `supported_code_bits(block_size)`,
  `TrellisLayout.from_code_bits(block_size, code_bits)`, and `TrellisLayout.code_bits` for
  exact payload code-bit rungs independent of block-scale overhead (#536).
- `piper_kernels.weights`: added batched variable-row `code_bits` tensor support (`[out]` for
  2-D and `[num_slots, out]` for 3-D), optional `block_size`, and shared 2-D `hessian`
  Block-LDLQ support on 3-D weights to `ConvRotTrellisTensor.from_hp` (#536).

### Changed

- `piper_kernels.cache`: made `policy="ewma"` scratch slots a persistent inclusive EWMA-evicted
  cache across `cache_fetch_` and `cache_rebalance_` (delivering zero-PCIe hits on bursty
  unpromoted items, pinning active scratch hits, and freeing scratch slots when promoted to
  resident without changing directory schemas or `exclusive` 1-copy invariants) (#562).
- `piper_kernels.attention`: **Breaking:** standardized `SparsePiperAttention` and
  `sparse_piper_coarse_residual` to head-major `[batch, heads, sequence, features]` layout
  (preserving `query`'s stride order), renamed `force_tile_ids` / `force_tile_counts` to
  `force_block_indices` / `force_block_counts`, and renamed `weight_offset` to
  `norm_weight_offset` on `update_sparse_indexer_keys_` (#527).
- `piper_kernels.ops`, `piper_kernels.weights`, `piper_kernels.attention`: optimized AMD RDNA4
  kernels with wave32 `ds_bpermute` ConvRot rotation (#554), fused ConvRot H4(256)+INT8 Trellis
  GEMV (#542), multi-warp Split-K and LDS Trellis prepared GEMV (#561), fused Trellis MoE
  `up_proj` + SwiGLU (#558), cooperative 4-warp `down_fused` (#550), tuned `moe_router` (#539)
  and `hc_prepare` (#534) policies, and zero-spill Trellis KV MODE 0 compact `M_out` decode
  (#528).
- `piper_kernels.ops`, `piper_kernels.weights`, `piper_kernels.attention`: accelerated NVIDIA
  variable-rate Trellis quantization and Viterbi kernels (#549, #551), fused multi-projection
  decode GEMV and `norm_out` (#521, #523, #532), fused shared-expert routing in `moe_router`
  (#530), fused softplus decay gates and gated RMSNorm in `gated_delta_net` (#526), fused INT8
  decode score+hist and 2-pass 1-CTA radix top-k in `sparse_indexer` (#529), optimized
  NVIDIA/SM12x Trellis KV decode/prefill schedules (#520, #524), and added workspace-budget
  chunking for `projected_attention` and sparse routing (#538, #541).
- `piper_kernels.ops`: added intra-CTA Split-K (`warps_k` in `{2, 4, 8, 16}` as an exact
  power-of-2 divisor of `blocks_per_row` with exact `int32` cross-warp SMEM reduction) and SM12x
  medium-N `warps_n=2` (`maxnreg=64`) scheduling to the NVIDIA SM80+ variable-row Trellis W8A8
  `dp4a` GEMV and multi-projection GEMV kernels (`trellis_dp4a_w8a8_gemv_kernel`,
  `trellis_dp4a_w8a8_multi_gemv_kernel`), eliminating global `int8_splitk_reduce_kernel` launches
  on low-N shapes with zero register spills across `sm_80..sm_121` (#543).
- `piper_kernels.weights`, `piper_kernels.ops`: added NVIDIA SM80+ warp32 `shfl.sync.bfly.b32`
  ConvRot rotation and unified NVIDIA (`_nvidia/triton.py`) and AMD RDNA4 (`_amd/triton.py`) onto
  one shared 5-round direct H4 butterfly (`weights/_convrot/_warp32_triton.py`, 36 shuffles, zero
  rotation SMEM/LDS, zero register spills across `sm_80..sm_121` and `gfx1200`/`gfx1201`,
  bit-exact IEEE-754 parity) across `rotate_quantize_rows_kernel`,
  `rms_norm_rotate_quantize_rows_kernel`, `rotate_quantize_split_k_kernel`, and
  `rotate_quantize_streaming_rows_kernel` (#543).
- `piper_kernels.ops`: tuned the NVIDIA `SM12x` `M=1` `moe_router` Split-K policy to widen
  `block_k` (`1024` for 16-bit weights, `512` for FP32 weights) and pair `block_n=2` experts per
  CTA on piggybacked single shared-expert gates when `split_k == 2` and `num_experts >= num_sms`
  (#543).
- `piper_kernels.ops`: added a zero-SMEM NVIDIA SM80+ `M=1` ConvRot Trellis `moe_ffn` fused
  `up_proj` + SwiGLU Gluon `dp4a` kernel (`trellis_moe_dp4a_w8a8_up_swiglu_kernel`) pairing
  variable-row `gate` and `up` rows per warp (`4` warps/CTA, 3-D CUDA grid, bit-exact ConvRot
  INT8 parity, zero register spills across `sm_80..sm_121`), added a 2-step ping-pong mode to the
  shared L1 `bs=256` unified 2-stage loop, and added pre-activated pass-through support in
  `int8_moe_activate_quant_kernel` (#543).
- `piper_kernels.ops`: optimized NVIDIA SM80+ `M=1` ConvRot Trellis `moe_ffn` fused `down_proj`
  for non-multiple-of-4 `top_k` (`top_k % 4 in (1, 2)`) and variable-row bitrates via a
  1-row-per-warp cooperative remainder-expert tail (split-K on `rem=1`, 2-expert parallel on
  `rem=2`) and a per-row predicated unified 2-stage `block_size=256` decode loop with zero
  register spills across `sm_80..sm_121` (#543).
- `piper_kernels.ops`: fused `M=1` `moe_router` into a single Split-K Triton kernel with
  finishing-CTA exact `tl.topk` selection and piggybacked single shared-expert gating,
  eliminating `_moe_router_topk_kernel` launches for single-token decode (#543).
- `piper_kernels.ops`: optimized NVIDIA SM8x ConvRot INT8 linear, multi-projection, and FFN
  execution with zero-SMEM Gluon `dp4a` decode GEMV (`M = 1..4`), `128x128`/`128x256`
  `gluon_async_copy` prefill and `128x128` fused SwiGLU tiles, and SM8x fused 16-bit residual
  epilogues on `gluon_async_copy`.
- `piper_kernels.ops`, `piper_kernels.weights`: tuned NVIDIA SM89 (Ada) ConvRot Trellis MoE and
  linear schedules—enabling `maxnreg=128` for `block_size=256` Gluon W8A8 prefill, 1-warp
  `rows_per_warp=2`/`4` GEMV/sparse-MoE tiles for 24 CTAs/SM occupancy, and L2-aware SM89
  Trellis linear `max_rows` (`128` for `<= 32 MiB` weights, `256` for larger dense FFN weights).
- `piper_kernels.attention`: optimized NVIDIA SM8x Trellis KV MODE 1 `D=256` prefill and MTP
  decode with full warp-private SMEM Q staging (`BLOCK_M=128`), staggered KV prefetch up to
  `bpw=5` (including union-mask sparse prefill and Split-D), and unspecialized `split_k` to
  prevent `split_k=1` constant-folding spills on both synchronous SM8x and SM12x kernels.
- `piper_kernels.ops`, `piper_kernels.weights`: optimized NVIDIA SM80+ low-N ConvRot Trellis W8A8
  GEMV (shrinking `rows_per_warp` `4 → 2 → 1` to saturate SMs before Split-K) and extended
  single-pass grouped-in-row RMSNorm + gate + ConvRot + INT8 fusion to sub-`group_size` power-of-2
  head widths (`group_size % group_dim == 0`, `block_g * group_dim <= 4096`), eliminating separate
  `rms_norm` and `int8_splitk_reduce` launches on GDN/attention `out_proj` decode paths.
- `piper_kernels.ops`: fused NVIDIA SM80+ `M=1` ConvRot Trellis `moe_ffn` `down_proj` with weighted
  reduction (4 → 3 launches with `prepared_input`) and enabled adaptive `block_m=4` tile-fill
  dispatch for `M=3..32` MTP / small-batch decode (#537).
- `piper_kernels.weights`: **Breaking:** replaced `bits_per_weight` / `bytes_per_block` on
  `ConvRotTrellisTensor.from_hp` with orthogonal `code_bits: float | torch.Tensor` and
  `block_size: int | None = None` (exact rungs, no silent rounding) (#536).

### Removed

- `piper_kernels.weights`, `piper_kernels.weights.trellis`: **Breaking:** removed
  `TrellisStorage`, `ConvRotTrellisTensor.from_trellis_storage`, and `resolve_layout`
  (superseded by `ConvRotTrellisTensor.from_hp` and `TrellisLayout.from_code_bits`) (#536).

## [0.10.0rc2] - 2026-12-05

Second release candidate for `0.10.0` simplifying the quantized weight storage boundary onto
`from_storage` + `variable_storage_slots`, adding fused `moe_router`, attention/linear gating,
sparse GQA, and NVIDIA Trellis KV / RDNA4 MoE & GDN performance improvements.

### Added

- `piper_kernels.ops`: added fused `moe_router` operator (#516).
- `piper_kernels.weights`: added immutable `QuantizedWeight.variable_storage_slots`
  (`(("bitstreams", "slot_offsets"),)` on `ConvRotTrellisTensor`, `()` on `ConvRotInt8Tensor`) and
  `WeightMetadataSpec.variable_storage_slots` so offload pools can manage variable-byte arenas
  with live mutable `slot_offsets` through `from_storage` (#515).
- `piper_kernels.ops`, `piper_kernels.attention`: added optional `attn_gate` output gating in
  `projected_attention` (#505), fused optional `input_gate` into `prepare_input` and
  `linear_projections` (#507), and added GQA support to fused sparse `projected_attention` and
  `sparse_piper_coarse_residual` (#511).

### Changed

- `piper_kernels.weights`: converted `QuantizedWeight` slot/attribute `ClassVar` declarations
  (`tensor_data_names`, `tensor_attribute_names`, `optional_tensor_data_names`,
  `optional_tensor_attribute_names`) to immutable `tuple[str, ...]` (#515).
- `piper_kernels.ops`: optimized MoE prefill bucketing, workspace-byte chunking, and RDNA4
  adaptive M-tiles (#508, #514), and added RDNA4 GDN schedules (#510).
- `piper_kernels.attention`: optimized NVIDIA Trellis KV prefill and decode with `ldmatrix.x4` /
  64-tok PV / staggered KV prefetch (#502), SM12x warp-specialized ping-pong MODE 1 prefill
  (#509), unified K2..K6 lane-local decode + `STS.128` + SM12x WS prefetch (#512), fused Viterbi
  forward and paged traceback with shared codebook (#513), and non-Split-D `BLOCK_M=128` hybrid-Q
  `D=256` prefill (#517).

### Fixed

- `piper_kernels.ops`: fixed `causal_conv1d` prefill launch grid (#510).

### Removed

- `piper_kernels.weights`: **Breaking:** removed `QuantizedWeight.from_slab` (superseded by
  zero-copy `from_storage` + `variable_storage_slots`) and unused `trellis_row_shard_byte_range`
  and `ByteRange` exports (superseded by `weight.row_slice_plan`) (#515).

## [0.10.0rc1] - 2026-12-05

First release candidate for `0.10.0` unifying stacked 3-D MoE weights under `QuantizedWeight`,
adding the single-weight JSON metadata leaf codec, adding attention sinks, and unifying
parameterized SwiGLU.

### Added

- `piper_kernels.weights`: added 3-D stacked `[num_slots, out, in]` weight support (`from_hp`,
  `from_quantized`, `as_storage` / `from_storage`, `dequantize`, `capabilities`, 3-D
  `validate_cpu_slots`) and zero-copy 1-DMA byte-slab wrapping (`QuantizedWeight.from_slab`) to
  `ConvRotInt8Tensor` and `ConvRotTrellisTensor` (#500).
- `piper_kernels.weights`: added `QuantizedWeight.format_id` (`"convrot_int8"`,
  `"convrot_trellis"`), `SUPPORTED_WEIGHT_FORMATS`, `resolve_weight_format`, immutable hashable
  `WeightMetadataSpec`, `encode_weight_metadata`, and `decode_weight_metadata` for single-weight
  JSON metadata serialization (#501).
- `piper_kernels.attention`: added optional attention sinks across dense and sparse Piper
  attention, projected attention, and quantized dispatch (#499).

### Changed

- `piper_kernels.ops`: **Breaking:** updated `moe_ffn` to take 3-D `gate_up_weight` and
  `down_weight` directly (`torch.Tensor`, `ConvRotInt8Tensor`, or `ConvRotTrellisTensor`) plus
  activation controls mirroring `ffn`, unified 2-D and 3-D `prepare_input`, and tightened
  architecture cross-feature fire doors (#500).
- `piper_kernels.ops`: **Breaking:** unified parameterized SwiGLU (`gate_bound`, `up_bound`,
  `gate_alpha`, `up_bias` under `activation_fn="swiglu"`) across linear, FFN, and MoE (#491).
- `piper_kernels.ops`, `piper_kernels.attention`: optimized NVIDIA W8A8 Trellis/MoE Gluon prefill
  (`mma_k=32`) and `dp4a` GEMV policies (#492, #493, #496), AMD RDNA4 Trellis linear decode grid
  cliffs and GEMV/WMMA boundaries (#495), and NVIDIA SMEM hash sparse union for Trellis KV
  prefill (#497).

### Fixed

- `piper_kernels.ops`: resolved lazy negative and conjugate views before ConvRot INT8 input
  preparation across 2-D linear and 3-D MoE paths (#500), and fixed ConvRot INT8 fused SwiGLU
  test shape and target guards (#498).

### Removed

- `piper_kernels.ops`: **Breaking:** removed `MoEWeights` and `MoEWeightFormat` (superseded by
  3-D `QuantizedWeight` and plain 3-D floating-point tensors) (#500), and removed the
  `"swiglu_clamped"` activation alias (superseded by parameterized `"swiglu"`) (#491).

## [0.9.0] - 2026-12-04

First stable `0.9.0` release graduating the `0.9.0rc1`–`0.9.0rc6` series with finalized Trellis v4
storage/codebook contracts and unified W8A8 MoE/linear kernels across NVIDIA SM8x/SM12x and AMD
RDNA4.

### Added

- `piper_kernels.ops`: added shared zero-SMEM Gluon ConvRot INT8 MoE GEMV across NVIDIA SM80+
  (`dp4a`) and AMD RDNA4 (`global_load_b128` + `v_dot4_i32_i8`), including fused `M=1` and sparse
  multi-row `down_proj` + weighted reduction under a unified 2-tier decode/prefill execution plan
  (#476, #483, #486).
- `piper_kernels.attention`, `piper_kernels.ops`: enabled uniform NVIDIA `SM12x` (`SM120` +
  `SM121`) support across dense and sparse Piper attention, fused projections, ConvRot INT8 linear,
  and quantized Conv3D (#475).

### Changed

- `piper_kernels.weights.trellis`, `piper_kernels.ops`: **Breaking:** finalized the Trellis v4
  (`V=2`, `L=18`, `Fix8+Rnd`) wire format and codebook across CPU reference, Triton, AMD RDNA4,
  NVIDIA SM80+/SM12x, and the persistent Viterbi encoder:
  - Required 1-D 4-byte-aligned variable-row `bitstreams` with explicit `row_offsets` (and
    required 4-byte-aligned `slot_offsets` on MoE slabs), retiring uniform 3-D/4-D and 2-D per-slot
    Trellis weight storage (#468).
  - Restricted `block_size` to power-of-two ConvRot sizes (`{16, 32, 64, 128, 256}`) and required
    constant-stride V=2 widths (`step_bits` in `4..12`, width multiples of
    `max(4, block_size // 16)` bytes), simplifying all decoders and the persistent Viterbi encoder
    (#479, #482).
  - Upgraded the V=2 codebook hash to parallel 24-bit multipliers (`0x009E3779`, `0x00DA9423`)
    with signed `int8` byte sums (`v_dot4_i32_i8` / `dp4a.s32.s32`, canonical INT8 weights in
    `[-126, +125]`), eliminating `CODE_OFFSET`, per-block bias arithmetic/registers, and `0xFFFFFF`
    masks while fusing scaling and byte-1 packing directly into standalone Triton decode (#489).
- `piper_kernels.ops`, `piper_kernels.collectives`, `piper_kernels.attention`: **Breaking:**
  aligned supported accelerator targets across ConvRot INT8/Trellis linear, MoE (unquantized,
  INT8, Trellis), collectives, and sparse indexer onto NVIDIA SM8x/SM12x (SM80+) and AMD RDNA4
  (`gfx1200`/`gfx1201`), removing `sm75` and legacy AMD (`gfx942`/`gfx1100`/`gfx1151`) policy
  branches and documenting the supported target matrix up front (#473, #474, #478).
- `piper_kernels.ops`: optimized MoE decode and prefill across NVIDIA and AMD:
  - NVIDIA SM80+/SM12x: vectorized 2-D weighted reduce, aligned `var1d` slot-offset hoist,
    single-warp sparse batched GEMV, inline `-1` bucket initialization (#467), sparse mid-batch
    bucketed `dp4a` GEMV routing avoiding `M=17..64` prefill cliffs (#470), and 3-tier zero-spill
    ConvRot INT8 prefill schedules (#486).
  - AMD RDNA4: specialized `block_size=256` Trellis unpack tiers (`w128`/`win64`), fused `M=1`
    and sparse multi-row `down_proj` + weighted reduction (#476, #484), and shared MoE GEMV/prefill
    policy and compile plumbing deduplication (#488).
- `piper_kernels.attention`: optimized Trellis KV sparse prefill with grouped block union, a
  120+ TOPS RDNA4 kernel, LDS hash union, and overflow-safe `int64` window bounds (#469).
- Eliminated all remaining domain-layer and cross-feature vendor import violations enforced by
  `tests/test_architecture.py` (#480).

### Fixed

- `piper_kernels.ops`: preserved 16-element vector alignment in fused RMSNorm + ConvRot + INT8
  under `torch.compile(dynamic=True)`, preventing scalar load/store fallback and 1-ULP reduction
  drift (#477).
- `piper_kernels.ops`: released temporary W8A8 MoE split-K and activation workspaces promptly
  between stages to reduce peak VRAM (#481), and fixed the RDNA4 Gluon prefill pool-size guard to
  check per-slot bounds so `> 8 GiB` 1-D MoE pools stay eligible (#468).

### Removed

- `piper_kernels.ops`, `piper_kernels.weights`: **Breaking:** removed the unused A16 Trellis
  linear and MoE paths (`linear_a16`, `convrot_rotated` MoE format), unifying
  `ConvRotTrellisTensor` and Trellis MoE on dynamic W8A8 (#471, #472), and retired the superseded
  `int8_moe_m1_matmul_kernel` and `int8_moe_batched_matmul_kernel` (#486).

## [0.9.0rc6] - 2026-12-04

### Added

- `piper_kernels.ops`: added unquantized FP16/BF16/FP32 weight support
  (`weight_format="unquantized"`, `MoEWeights.from_unquantized(...)`,
  `MoEWeights.from_hp(..., weight_format="unquantized")`, and `prepare_input` `"dense"`
  snapshots) to `MoEWeights`, `moe_ffn`, and `compile_moe_kernels` with zero new
  `custom_op`s (reusing `piper_kernels::moe_ffn` / `piper_kernels::moe_ffn_` with optional
  `gate_up_scale`/`down_scale`). Unquantized MoE executes on any supported NVIDIA CUDA or
  AMD ROCm GPU via a single portable gather-free grouped Triton GEMM kernel across aligned
  and unaligned widths, outer `stride(0)` slab views, `swiglu` / `swiglu_clamped` /
  `gelu_tanh`, `up_first`, `expert_to_slot` misses, `out` / `accumulate`,
  `torch.compile(fullgraph=True, dynamic=True)`, and CUDA/HIP Graph replay (raising
  `ValueError` on CPU without mutating `out`, while supporting CPU staging/wrapping and
  `meta` tracing). Validated live on NVIDIA RTX 5090 (`sm120`) and via offline zero-spill
  compilation across `sm75`/`sm80`/`sm86`/`sm89`/`sm120` and
  `gfx942`/`gfx1100`/`gfx1151`/`gfx1201` (live SM75/SM8x, AMD ROCm hardware, and Windows
  remain unexercised locally).
- `piper_kernels.attention`: extended `trellis_attention_decode` (zero new `custom_op`s)
  with per-query 4-token sparse routing (2-D `num_blocks: [B, Q]` paired with 3-D
  `[B, Q, max_blocks]` — consuming `sparse_indexer_topk` output directly — or 4-D
  `[B, Hkv, Q, max_blocks]` `block_indices`, unambiguous when `Q == Hkv`) and optional
  `query_offset` (`int`/`SymInt` or contiguous `int32[B]` device tensor, sparse mode only)
  for logical-position causal/sliding-window masking inside selected 4-token blocks
  (`k_pos = block_id * 4 + offset` vs `q_pos = query_offset + q`), enabling Qwen4 QSA
  chunked sparse prefill and multi-token MTP verification directly over `TrellisKVPagePool`
  with full `torch.compile(fullgraph=True, dynamic=True)` and CUDA/HIP Graph replay. Also
  added `_trellis_kv/_amd/policy.py` (residency-aware WGP Split-KV scheduling and
  vectorized Split-KV reduction) and optimized RDNA4 `MODE 0` register scheduling and
  2-FMA biased PV accumulation (`<= 190 VGPRs` across `2..6 bpw` at `D=256`, 4 CTAs/CU,
  -5% to -18% latency on RX 9070 XT Qwen4 sparse decode/MTP/prefill and -36% on 128K
  dense decode), plus skipped out-of-window `page_table` loads on both AMD and NVIDIA
  (verified live on dual AMD Radeon RX 9070 XT `gfx1201` and via 220-case offline
  zero-spill compilation across `gfx1201`/`sm80`/`sm89`/`sm120`/`sm121`; live NVIDIA
  SM8x/SM12x, non-RDNA4 AMD GPUs, and Windows remain unexercised locally).

### Changed

- `piper_kernels.ops`: `MoEWeights` and all quantized MoE kernels (`"convrot_int8"`,
  uniform and 2-D variable-row `"convrot_trellis"`, and `decode_slots_int8_out`) now accept
  outer-strided slot-major slab views (`stride(0) >= inner_numel` with contiguous inner
  dimensions) zero-copy, enabling runtimes to slice per-field views directly over
  interleaved `[num_slots, record_stride]` 1-DMA expert offload pools with zero overhead
  (1-D `qdata` and `slot_offsets` remain strictly contiguous). Validated live on NVIDIA
  RTX 5090 (`sm120`) and via offline zero-spill compilation across
  `sm80`/`sm86`/`sm89`/`sm120` and `gfx942`/`gfx1100`/`gfx1151`/`gfx1201` (live SM8x,
  AMD ROCm hardware, and Windows remain unexercised locally).

### Removed

- `piper_kernels.weights`: **Breaking:** removed GGUF support and its leftovers completely
  (`GgufTensor`, the `piper_kernels.weights.gguf` package, GGUF sharding,
  `QuantizedWeight.default_active_type`, and the fused/tiled GGUF-to-ConvRot-INT8 Triton
  conversion kernels).

## [0.9.0rc5] - 2026-12-04

### Added

- `piper_kernels.weights`: added `QuantizedWeight.col_slice_plan(start, end, cpu_slots=...)`
  along with `ColSlicePlan`, `StridedSlotSpan`, and `GatherSlotSpan` for metadata-only
  `dim=1` column-shard planning across `ConvRotInt8Tensor` and uniform/variable-row
  `ConvRotTrellisTensor` weights (enabling zero-dequantization RowParallel tensor-parallel
  loading directly from checkpoints).
- `piper_kernels.ops`: added grouped 2-D `weight: [G, H]` per-stream RMSNorm support across
  `rms_norm`, `prepare_input`, and `linear_projections`, multi-stream Hyper-Connections
  residual combine (`residual_scale`, `residual_scale_mode` in `{"identity", "hc_sigmoid"}`,
  `residual_aux`, `residual_aux_gate`) on `rms_norm`, and fused `hc_gate_mix`
  (`(sigmoid(gate) * x).mean(dim=-2)`) + `ResidualScaleMode` exported from
  `piper_kernels.ops` with zero new `custom_op`s. Grouped `[G, H]` `norm_weight` normalizes
  each stream independently over `H` and composes with per-group `[out, H]` and flattened
  `[out, G * H]` weights across `ConvRotInt8Tensor`, `ConvRotTrellisTensor`, `MoEWeights`,
  and dense weights (single-pass fused Triton for per-group rows and flattened rows up to
  `8192` tile elements, clean two-op composition for wider/non-divisible grouped rows, with
  `norm_out`, `meta`/`FakeTensorMode`, `torch.compile(fullgraph=True, dynamic=True)`, and
  CUDA/HIP Graph replay). Verified live on AMD Radeon RX 9070 XT (`gfx1201`) and offline
  zero-spill compilation (`cuda` `sm75`/`sm80`/`sm89`/`sm120`, `hip` `gfx942`/`gfx1201`);
  live NVIDIA CUDA and Windows remain unexercised locally.

- `piper_kernels.attention`: optimized `sparse_indexer_topk` for AMD ROCm / RDNA4 and added
  opt-in symmetric per-block `int8` pooled indexer keys (`SparseIndexerKeyCache`
  `dtype=torch.int8` / `tail_dtype` / `key_scales`, fused INT8 quantization in
  `update_sparse_indexer_keys_`, and `key_scales` on `sparse_indexer_topk` with zero new
  `custom_op`s). Added `_amd/policy.py` with L2-friendly swapped-grid score scheduling,
  10-bit parallel histogram + 128-bit aligned radix top-k, and zero-spill INT8 W8A8 scoring
  (`v_wmma_i32_16x16x16_iu8` on AMD RDNA4, `s8.s8` MMA on NVIDIA `sm80`/`sm89`/`sm120`/`sm121`),
  halving pooled indexer VRAM and accelerating 64K–1M decode, MTP, and prefill on RX 9070 XT
  and RTX 5090 (1.9×–3.6× faster than BF16 at 1M context on `sm120`).

- `piper_kernels.attention`: added block-pooled sparse indexer scoring, deterministic
  `topk_per_row`, and persistent key compression (`SparseIndexerKeyCache`,
  `update_sparse_indexer_keys_`, `sparse_indexer_topk`) covering Qwen4 QSA (`k_group=4`,
  raw-mean -> `1+w` RMSNorm -> group-start split-half M-RoPE, open-group tail & MTP
  verify/rollback via `commit=False` / `valid_tokens`, `D_idx in {128, 256}`,
  `H_idx in {4, 16}`) and weighted DeepSeek DSA / Hy4 Flash (`k_group=1`, signed
  `head_weights`, `H_idx in {32, 64}`). Single-source Triton kernels support prefill,
  decode, MTP verification, `torch.compile(fullgraph=True, dynamic=True)`, and CUDA/HIP
  Graph capture without materializing full `[B, Q, K_blocks]` score matrices (validated
  live on dual AMD Radeon RX 9070 XT `gfx1201` and NVIDIA RTX 5090 `sm120`, and via
  offline zero-spill compilation across `gfx1201`/`sm80`/`sm89`/`sm120`/`sm121`; live
  SM8x and Windows remain unexercised locally).
- `piper_kernels.attention`: added uncentered token-major paged and 4-token sparse
  `TrellisKVPagePool` (`2..6 bpw` independent K/V rates, `page_tokens` in `{16, 32, 64}`,
  `head_dim` in `{128, 256}`, `trellis_kv_storage_specs`, strided `stride(0)` arena
  views) along with `freeze_trellis_kv_pages_` and `trellis_attention_decode` supporting
  dense paged and physical/logical 4-token sparse decode (`[B, K]` and `[B, Hkv, K]`),
  live BF16/FP16 tails, learned attention `sinks`, causal/sliding windows, natural-log
  `return_lse=True` / `merge_attention_lse`, `torch.compile(fullgraph=True, dynamic=True)`,
  and CUDA/HIP Graph capture. Native Gluon compute kernels target NVIDIA SM8x/SM12x
  (`sm80`/`sm86`/`sm89`/`sm120`/`sm121`) and AMD RDNA4 (`gfx1200`/`gfx1201`), raising
  `ValueError` on CPU or unsupported GPUs before mutating storage (CPU staging, `meta`,
  and CUDA `FakeTensorMode` tracing are supported; AMD RDNA4 verified live on dual RX 9070
  XT `gfx1201` and NVIDIA verified live on RTX 5090 `sm120` reaching ~89%–94% of practical
  GDDR7 streaming bandwidth at 4–6 bpw decode with offline zero-spill compilation across
  SM80/SM89/SM120; live physical SM8x, non-RDNA4 AMD GPUs, and Windows remain unexercised).

### Changed

- `piper_kernels.attention`: `projected_attention(..., head_slices=...)` now ignores
  `head_slices > 1` on `ConvRotTrellisTensor` weights (executing as a single slice after
  validating head divisibility) instead of raising `ValueError`, so callers can pass a
  uniform memory-slicing hint across dense, ConvRot INT8, and Trellis checkpoints.
- `piper_kernels.attention`: optimized `sparse_indexer_topk` for NVIDIA SM8x and SM12x
  GPUs with target-aware L2-preserving score scheduling (BF16/FP16 and INT8 W8A8), 3-pass
  11-bit 1-CTA radix selection, and 2-pass parallel 11-bit global-histogram filtering
  (4-warp filter/finalize and `max(16384, 8 * top_k)` candidate headroom to prevent signed
  DSA overflows), speeding up BF16 long-context prefill by ~1.5–2.7× and CUDA-graphed
  long-context decode by ~1.3–3.8× on RTX 5090 (`sm120`) with zero-spill compilation across
  SM80/SM89/SM120/SM121 and RDNA4.
- `piper_kernels.recurrent`: optimized `gated_delta_net` for NVIDIA SM8x and SM12x GPUs
  with portable chunked-prefill improvements, speeding up BF16 prefill by ~1.8–2.1× and
  cold-L2 decode by ~18–20% on RTX 5090 (`sm120`) while maintaining zero-spill compilation
  across NVIDIA SM80/SM89/SM120 and AMD CDNA3/RDNA4 (verified live on RTX 5090 `sm120`,
  CPU/`meta`, and offline SM80/SM89/SM120/CDNA3/RDNA4 compilation; live SM8x, AMD ROCm,
  and Windows remain unexercised locally).

### Removed

- `piper_kernels.attention` / `piper_kernels`: **Breaking:** retired the 1024-token
  chunk-centered INT8 KV cache (`PiperKVChunkPool`, `kv_chunk_storage_specs`,
  `freeze_kv_chunks_`, `piper_attention_decode`, and the
  `piper_kernels::freeze_kv_chunks_` / `piper_kernels::piper_attention_decode` custom
  ops), superseded by `TrellisKVPagePool` (`freeze_trellis_kv_pages_` and
  `trellis_attention_decode`). `merge_attention_lse` remains exported from
  `piper_kernels.attention` with its fused Triton GPU path intact.

### Fixed

- `piper_kernels.attention` / `piper_kernels.weights`: fixed four `torch.compile(...,
  fullgraph=True, dynamic=True)` / TorchInductor bugs affecting `projected_attention`
  and `sparse_piper_coarse_residual` on Python 3.14 — quantized `out=` overlap checking
  now inspects `QuantizedWeight` storage tensors directly instead of calling
  `__tensor_flatten__()`, `ConvRotInt8Tensor` / `ConvRotTrellisTensor` concretize
  `group_size` via `validate_group_size` so `head_slices > 1` slicing does not leak
  `SymInt` attributes into Dynamo's `SourcelessBuilder`, ConvRot INT8 input prep caches
  match activations by object identity (`is`) instead of `id(...)` dict keys (eliminating
  per-call Dynamo recompiles), and `sparse_piper_coarse_residual` routes non-grad block
  scoring through `sparse_piper_attention(..., coarse_only=True)` with autocast disabled
  for FP32 block scoring/coarse attention and invalid `torch.Tensor` pointer annotations
  removed across `_sparse_piper` `@triton.jit` kernels
  (verified live on RTX 5090 `sm120` and CPU; live SM8x, AMD ROCm, and Windows remain
  unexercised locally).

## [0.9.0rc4] - 2026-12-03

### Changed

- `piper_kernels.attention`: **Breaking:** added explicit `attention: ProjectedAttentionBackend = "piper"`
  (`Literal["piper", "sdpa"]`, exported from `piper_kernels.attention`) to
  `projected_attention`, removing the implicit weight-format dispatch heuristic so dense,
  quantized, and mixed weights all default to `piper_attention` (FP16/BF16, `head_dim`
  64/128, inference-only, supported GPU / `meta` / CUDA `FakeTensorMode`). Pass
  `attention="sdpa"` explicitly for floating-point PyTorch SDPA (CPU/GPU, FP32/FP64,
  arbitrary `head_dim`, dense autograd with `out=None`, or quantized projections without
  the fused Piper fast path); combining `sparse` with `attention="sdpa"` raises
  `ValueError`.

## [0.9.0rc3] - 2026-12-03

### Added

- `piper_kernels.collectives`: added pure-Triton GPU-driven low-latency single-node
  collectives (`all_reduce`, `reduce_scatter`, `all_gather`, `barrier`), symmetric
  mailbox specs and validated per-rank handle (`collective_mailbox_specs`,
  `CollectiveMailbox` with `.warmup(...)` and `.warmup_only()` precompilation), and runtime capability probing
  (`collective_capabilities`) without adding custom operators or runtime FFI. Supports
  canonical rank-order FP32-accumulated SUM reductions (`fp16`/`bf16`/`fp32`) and
  byte-level `all_gather` (arbitrary non-complex strided dtypes with element sizes 1–8
  bytes, arbitrary `dim`) for `world_size` 2–4 over peer-VRAM push (`"p2p_push"`) and
  mapped pinned host RAM (`"host_mapped"`) mailboxes with automatic multi-chunk
  streaming, rank-agnostic/shape-invariant compiled modules (`do_not_specialize`),
  per-device cold module-load serialization, CUDA/HIP Graph-capturable device-side
  monotonic stepping, and timeout poison-latching. `all_reduce` also supports optional
  fused in-place `residual` addition and FP32-accumulated `rms_norm` (`norm_weight`,
  `norm_eps`, `norm_weight_offset`, `norm_gate`, `norm_gate_type`) via a 1-CTA-per-row
  decode kernel (`rows <= max_blocks`, `hidden_dim <= 8192`, single-slot payload) with
  chunked fallback for prefill/large shapes, and `prepare_input` / `linear_projections`
  accept `mailbox`, `collective_timeout_ns`, and (`prepare_input`) `norm_out` to fuse
  `all_reduce + residual_add + rms_norm (+ norm_out) + ConvRot + INT8 quantize` into
  one kernel for ConvRot INT8 / SM80+ & RDNA4 ConvRot Trellis / `MoEWeights` decode
  shapes. Verified live on NVIDIA GeForce RTX 5090 (`sm120`, single-GPU concurrent
  streams including fresh-process cold launches, warmup zero-recompile invariants,
  fused `all_reduce` / `prepare_input` / `linear_projections`, and CUDA Graph capture)
  and offline zero-spill compilation (`cuda` `sm75`/`sm80`/`sm89`/`sm120`, `hip`
  `gfx942`/`gfx1201`); multi-GPU live NVIDIA/AMD and Windows WDDM remain unexercised
  locally in this revision.

- `piper_kernels.attention`: added unified direct `projected_attention(input, q_weight, k_weight, v_weight, o_weight, *, head_dim, ...)` operator (also re-exported from root `piper_kernels`) covering dense (self/cross, MHA/GQA, causal, sliding-window) and `SparsePiperAttention` (with `block_lengths`, `force_tile_ids`/`force_tile_counts`, and materialized or fused `coarse_gate_weight` coarse residual) stateless attention blocks without adding custom operators or requiring FX graph pattern matching. Supports dense floating-point weights (with autograd when `sparse=None` and `out=None`), `ConvRotInt8Tensor`, `ConvRotTrellisTensor`, mixed weight combinations, optional per-head Q/K RMSNorm and split-half RoPE (full or partial `rotary_dim`), `prepared_input` reuse, explicit DiT VRAM controls (`chunk_rows`, `head_slices`), and `ffn`-style residual updates (`residual`, `residual_gate`, `residual_gate_indices`, `out=residual` in-place). Eligible `ConvRotInt8Tensor` blocks dispatch directly to fused direct-to-INT8 Q/K/V projection, bounded query-window attention-to-output projection, head-sliced K/V projection, and fused residual epilogues eagerly and under `torch.compile(fullgraph=True, dynamic=True)`. Verified live on NVIDIA GeForce RTX 5090 (`sm120`, including parity against the existing FX-compiled dense and sparse paths), CPU/`meta`, and architecture checks; live NVIDIA SM8x, AMD ROCm, multi-GPU, and Windows remain unexercised locally.

- `piper_kernels.recurrent` & `piper_kernels.linear` / `piper_kernels.moe`: added optional
  in-place FP32-accumulated residual addition (`residual`) to `rms_norm`, and optional fused
  `(residual_add +) rms_norm (+ gate)` (`residual`, `norm_weight`, `norm_eps`,
  `norm_weight_offset`, `norm_gate`, `norm_gate_type`) to `prepare_input` (2-D weights and
  `MoEWeights`) and `linear_projections` without adding custom operators. On supported GPUs,
  `ConvRotInt8Tensor` and SM80+/RDNA4 `ConvRotTrellisTensor` / ConvRot `MoEWeights` execute
  `(residual_add +) rms_norm (+ gate) + ConvRot + INT8 quantize` in a single zero-spill Triton
  kernel (`rms_norm_rotate_quantize_rows_kernel`, single-pass up to `K = 8192` and two-pass
  streaming for wider rows), while heterogeneous `linear_projections` apply the residual update
  and RMSNorm once up front so `residual` is never double-added. Verified live on AMD Radeon
  RX 9070 XT (`gfx1201`, single-GPU and non-current-device multi-GPU, `torch.compile`, CUDA
  Graph capture/replay), CPU/`meta`, `FakeTensorMode`, Triton-free environments, and offline
  zero-spill compilation (`cuda` `sm75`/`sm80`/`sm89`/`sm120`, `hip` `gfx942`/`gfx1201`); live
  NVIDIA CUDA, non-RDNA4 AMD GPUs, and Windows remain unexercised locally.

- `piper_kernels.recurrent`: added pure-Triton `gated_delta_net` (`piper_kernels::gated_delta_net`,
  unifying fused recurrent decode / MTP speculative verify with pending-token replay and chunked
  WY parallel prefill across native GQA `H_v % H_k == 0`, independent `D_k`/`D_v`, optional
  `g=None` plain DeltaNet, optional Q/K L2 normalization, `fp32`/`bf16`/`fp16` state pools with
  optional 1-D `state_indices`, and zero-copy strided packed-QKV views) and zero-`custom_op`
  fused `softplus_decay_gates` (`g = -exp(a_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)`
  in FP32 across strided split/interleaved views). Verified live on AMD Radeon RX 9070 XT
  (`gfx1201`, multi-GPU, `torch.compile`, CUDA Graph capture/replay), CPU/`meta`, and offline
  zero-spill compilation (`cuda` `sm80`/`sm89`/`sm120`, `hip` `gfx942`/`gfx1201`); live NVIDIA
  CUDA, non-RDNA4 AMD GPUs, and Windows remain unexercised locally.

- `piper_kernels.ffn`: added unified direct `ffn(input, gate_up_weight, down_weight, ...)`
  operator supporting dense floating-point weights (with autograd), `ConvRotInt8Tensor`,
  `ConvRotTrellisTensor` (uniform and variable-row), `PiperNVFP4Tensor` (W4A4 and W4A16),
  and `ConvRotNVFP4Tensor` (W4A4 and W4A16), including mixed `gate_up`/`down` pairs,
  single fused `gate_up_weight` (`[gate | up]` by default or `[up | gate]` via
  `up_first=True` for `"swiglu"`, `[I, H]` for `"gelu_tanh"`), optional bounded-workspace
  chunking (`chunk_rows`), and optional gated/indexed residual updates (`residual`,
  `residual_gate`, `residual_gate_indices`, `out=residual` in-place). Dispatches
  homogeneous `ConvRotInt8Tensor` and SM120 W4A4 NVFP4/ConvRot NVFP4 pairs onto
  bounded-workspace chunked FFN kernels eagerly and under
  `torch.compile(fullgraph=True, dynamic=True)` / CUDA Graphs without adding custom
  operators. Verified live on NVIDIA GeForce RTX 5090 (`sm120`), CPU/`meta`,
  `FakeTensorMode`, and Triton-free environments; live SM70/SM80–SM90, SM121, AMD ROCm,
  multi-GPU NCCL/FSDP2, and Windows remain unexercised locally.

- `piper_kernels.recurrent`: added pure-Triton parameterized causal depthwise `causal_conv1d`
  (`dilation >= 1`, `kernel_size >= 1`, optional bias and `silu`, strided `[B, T, C]` inputs,
  caller-owned shift-buffer `conv_state` with optional 1-D `state_indices`, and single-pass
  speculative verify / pending-token replay) and zero-`custom_op` generalized `rms_norm`
  (optional scale weight, `weight_offset`, and `"silu"` / `"sigmoid"` output gating across
  arbitrary leading strides). Verified live on AMD Radeon RX 9070 XT (`gfx1201`, multi-GPU,
  `torch.compile`, CUDA Graph capture/replay), CPU/`meta`, and offline zero-spill compilation
  (`cuda` `sm75`/`sm80`/`sm120`, `hip` `gfx942`/`gfx1201`); live NVIDIA CUDA, non-RDNA4 AMD
  GPUs, and Windows remain unexercised locally.

- `piper_kernels.linear`: added unified format-polymorphic input preparation and shared
  sibling projection APIs (`PreparedLinearInput`, `prepare_linear_input`,
  `linear_prepared`, `linear_projections`, `PreparedLinearFormat`, `LinearProjectionSpec`)
  supporting dense `torch.Tensor`, `ConvRotInt8Tensor`, `ConvRotTrellisTensor`,
  `PiperNVFP4Tensor` (W4A4 and W4A16), and `ConvRotNVFP4Tensor` (W4A4 and W4A16), plus
  prepared INT8 execution on `piper_kernels::convrot_trellis_linear` without adding new
  custom operators. On NVIDIA SM80+ and AMD RDNA4, `ConvRotTrellisTensor` shares the
  exact dynamic rotated INT8 snapshot with matching `ConvRotInt8Tensor` weights across
  mixed sibling projections, optional fused input activations (`gelu_tanh`, `swiglu` with
  `up_first`), `torch.compile(fullgraph=True, dynamic=True)`, and CUDA Graphs. Verified
  live on NVIDIA GeForce RTX 5090 (`sm120`), CPU/`meta`, `FakeTensorMode`, and
  Triton-free environments; live SM80–SM90, SM121, AMD ROCm, and Windows remain
  unexercised locally.

- `piper_kernels.weights.convrot.trellis`: added row-only quantized `F.embedding` /
  `nn.Embedding` lookup (`aten.embedding.default`) for untransposed uniform and
  variable-row `ConvRotTrellisTensor` tables across CPU (including `mmap` host buffers),
  GPU, `meta`, and `torch.compile(fullgraph=True)` without decoding unselected rows or
  adding custom operators. Verified live on AMD Radeon RX 9070 XT (`gfx1201`, multi-GPU),
  CPU/`meta`, and offline zero-spill compilation (`cuda` `sm70`/`sm75`/`sm80`/`sm120`,
  `hip` `gfx942`/`gfx1201`); live NVIDIA CUDA, non-RDNA4 AMD GPUs, and Windows remain
  unexercised locally.

- `piper_kernels.linear.convrot.trellis` and `piper_kernels.moe` (AMD RDNA4): unified and
  extended fused Gluon LDS W8A8 WMMA execution (`gfx1200`/`gfx1201`) across both uniform
  and variable-rate Trellis weights up to `M = 512` (linear) and `avg_m = 512` (MoE
  prefill, 2-D and 1-D `slot_offsets`) with zero-spill 1-stage VGPR-prefetched pipelining,
  `global_load_b64` / `global_load_b128` vectorization, CTA-level 3-tier rate dispatch,
  upgraded variable-rate FP16×2 A16 GEMV, and 32-bit 3-word RDNA4 standalone decode while
  keeping bit-exact `ConvRotInt8` W8A8 parity. Verified live on dual AMD Radeon RX 9070 XT
  (`gfx1201`, single-GPU and non-current-device multi-GPU, `torch.compile`, and CUDA Graph
  capture/replay), CPU/`meta`, and offline zero-spill compilation (`gfx1200`/`gfx1201`,
  `sm120`/`sm121`); live NVIDIA CUDA, live `gfx1200`, non-RDNA4 AMD GPUs, multi-GPU NCCL,
  and Windows remain unexercised locally.

### Changed

- **Breaking:** Redesigned the public package surface around four flat domain namespaces
  (`piper_kernels.attention`, `piper_kernels.ops`, `piper_kernels.weights` with
  `weights.trellis` and `weights.gguf`, and `piper_kernels.collectives`) plus curated
  forward-pass operator re-exports on top-level `piper_kernels`, absorbed the remaining
  `piper_kernels.fusions.*` packages as private internals under `attention/`, and
  enforced strict `_` prefixes on every internal module and directory across
  `src/piper_kernels/`. Removed the superseded `convrot_int8_linear`,
  `convrot_trellis_linear`, `mean_pool_block_values`, `coarse_attention`,
  `apply_coarse_attention_residual`, and `coarse_attention_residual` public wrappers,
  removed `weights.gguf.validate_storage` from public exports, and moved
  `stochastic_quantization` to private `_stochastic_quantization`.

- **Breaking:** Removed the Inductor post-grad FX compiler pipeline
  (`piper_kernels.compile_options`, `piper_kernels.compiler`,
  `piper_kernels._inductor_options`, `piper_kernels._fx`,
  `piper_kernels.fusions.residual_updates`, and all FX attention/linear rewrite passes)
  along with 9 FX-only internal custom operators. Call `piper_kernels.projected_attention`,
  `piper_kernels.ffn.ffn`, `piper_kernels.linear.{prepare_input, linear_prepared, linear_projections}`,
  and `piper_kernels.conv3d.conv3d` directly (eagerly or under plain `torch.compile`) for
  fused projections, bounded attention-to-output execution, and in-place residual updates.
  Migrated the attention-pipeline benchmark suite to `projected_attention`.

- **Breaking:** Removed `sage_attention_2pp` (`piper_kernels.attention.sage_attention_2pp`,
  `piper_kernels::sage_attention_2pp`, `benchmarks/tune_sage_attention_2pp.py`, and
  `AcceleratorTarget.supports_fp8_fp16_mma`). Shared INT8 Q/K quantization kernels under
  `piper_kernels.attention.kernels.qk_quantization` remain intact for dense and sparse Piper
  Attention.

- **Breaking:** Unified 3-D convolution behind top-level `piper_kernels.conv3d.conv3d(input, weight, bias=None, *, stride=(1, 1, 1), padding=(0, 0, 0), spatial_padding_mode="zeros", norm_weight=None, norm_bias=None, norm_groups=None, norm_eps=1e-5, activation_fn=None, residual=None)`
  across dense floating-point `torch.Tensor` weights (with autograd) and static-scale 5-D
  `ConvRotInt8Tensor` weights (`F.conv3d` / `nn.Conv3d` tensor-subclass dispatch remains
  supported), accepting PyTorch `int`, 3-tuple `(T, H, W)`, or `F.pad`-order 6-tuple
  `(W_left, W_right, H_top, H_bottom, T_front, T_back)` padding with `"zeros"` / `"reflect"`
  spatial borders and optional fused framewise GroupNorm + SiLU + residual addition.
  Merged `piper_kernels::convrot_int8_group_norm_silu_conv3d` into
  `piper_kernels::convrot_int8_conv3d`, and removed the legacy `ConvRotInt8Conv3d` module
  wrapper, `piper_kernels.conv3d.convrot.int8.{conv3d, group_norm_silu_conv3d, SpatialPadding}`,
  `piper_kernels.specializations.minimax_h3_vae`, the Conv3D pre-grad FX pass
  (`compile_options(conv3d=True)`, `piper_kernels.conv3d.convrot.int8._compile`), and
  pre-grad compiler hook plumbing (`_PiperPreGradPass`, `GraphPassHook`,
  `add_pre_grad_hook`).

- **Breaking:** Removed runtime CPU and unsupported-GPU `reference.py` compute fallbacks and
  remaining optional-Triton import guards across `piper_kernels.attention` (`piper_attention`,
  `sage_attention_2pp`, `SparsePiperAttention`, `freeze_kv_chunks_`, `piper_attention_decode`)
  and `piper_kernels.fusions` (`convrot_int8_piper`, `convrot_int8_sparse_piper`,
  `residual_updates`). Attention compute operators and `piper_kernels::residual_add_` now
  validate operand metadata, aliasing, and autograd/InferenceMode constraints up front and
  raise `ValueError` on CPU or unsupported GPUs before mutating caller-owned outputs or KV
  pools. CPU remains supported for `PiperKVChunkPool` / `kv_chunk_storage_specs` host staging,
  `merge_attention_lse`, `sparse_piper_coarse_residual` (`coarse.py`), `meta` and CUDA
  `FakeTensorMode` shape tracing, offline `triton.compile` checks, and `reference.py` parity
  oracles.

- **Breaking:** Made Triton 3.9 an unconditional runtime dependency (removed the optional
  `[triton]` packaging extra; `triton-windows>=3.9,<3.10` is now a core Windows dependency while
  Linux uses the matching Triton bundled with CUDA/ROCm PyTorch) and removed runtime CPU and
  unsupported-GPU `reference.py` compute fallbacks across core compute operators
  (`weights.convrot.int8` `add_`/`addmm_`, `linear`, `ffn`, `moe`, `conv3d`, and `recurrent`).
  Quantized compute operators and Triton recurrent kernels now validate operand metadata,
  aliasing, and autograd constraints up front and raise `ValueError` on CPU or unsupported GPUs
  before mutating caller-owned outputs or state. CPU remains supported for weight construction,
  storage/offload, sharding, row-slice planning, `dequantize()`, row-only quantized
  `F.embedding` lookups (including `mmap` host tables), plain dense `torch.Tensor` linear/FFN
  execution, `meta`/`FakeTensorMode` tracing, offline `triton.compile` checks, and `reference.py`
  parity oracles.

- **Breaking:** Removed NVFP4 and ConvRot NVFP4 across `piper_kernels` (`piper_kernels.weights.nvfp4`,
  `piper_kernels.weights.convrot.nvfp4`, `piper_kernels.linear.nvfp4`,
  `piper_kernels.linear.convrot.nvfp4`, `piper_kernels.fusions.nvfp4_sparse_piper`,
  `piper_kernels.ffn._nvfp4`, `piper_kernels.moe._nvfp4_triton`, `MoEActQuant`, NVFP4 MoE
  formats/fields/schema parameters, and all 13 `piper_kernels::nvfp4_*` custom ops). Core
  quantized formats now focus strictly on `ConvRotInt8Tensor`, `ConvRotTrellisTensor`, and
  storage-only `GgufTensor`.

- **Breaking:** Unified `piper_kernels.linear.{PreparedLinearInput, PreparedLinearFormat, prepare_linear_input}`
  and `piper_kernels.moe.{PreparedMoEInput, prepare_moe_input}` into a single `PreparedInput`,
  `PreparedInputFormat`, and `prepare_input(input, weight, ...)` contract (exported identically
  from both `piper_kernels.linear` and `piper_kernels.moe`), and added `prepared_input: PreparedInput | None = None`
  reuse to `piper_kernels.ffn.ffn` across dense, ConvRot INT8, ConvRot Trellis, NVFP4, ConvRot NVFP4,
  and mixed pairs without adding custom operators. One `prepare_input` snapshot can now feed
  `linear_prepared`, `ffn`, and `moe_ffn` (including 3-D+ leading shapes and shared ConvRot INT8 /
  ConvRot Trellis W8A8 snapshots across router, shared expert, and routed MoE experts). Verified
  live on AMD Radeon RX 9070 XT (`gfx1201`, eager, `torch.compile`, CUDA Graph capture/replay),
  CPU/`meta`, `FakeTensorMode`, and Triton-free environments; live NVIDIA CUDA, non-RDNA4 AMD GPUs,
  and Windows remain unexercised locally.

- **Breaking:** Removed PyTorch `DTensor`/`FSDP2` weight hooks and distributed collective
  plumbing (`piper_kernels.weights._fsdp`, opaque 1-D flat views, full-extent `dim=0`
  slices, `piper_kernels._distributed`, `piper_kernels.fusions.attention._distributed_fold`,
  `piper_kernels.fusions.convrot_int8_piper.distributed_output`,
  `piper_kernels.fusions.convrot_int8_sparse_piper.{_distributed_compile,distributed_output,kv_gather}`,
  `piper_kernels::convrot_int8_sparse_piper_gather_project_kv`, and `comm_group_size` /
  `comm_group_name` parameters on attention-output custom ops). `piper_kernels` stays
  strictly single-device while retaining local weight-slicing helpers in
  `piper_kernels.weights.sharding` (`shard_quantized_weight`, `trellis_row_shard_byte_range`,
  `ByteRange`).

- **Breaking:** Removed the legacy FX linear compiler pass (`linear` flag from
  `piper_kernels.compile_options(...)`, `piper_kernels.linear.{_preparation_sharing,_input_activation_compile}`,
  `piper_kernels.linear.convrot.int8.{_compile,_distributed_compile}`, and
  `piper_kernels.linear.nvfp4._compile`). Call `piper_kernels.linear.{prepare_linear_input, linear_prepared, linear_projections}`
  directly for shared linear input preparation and fused input activations; `compile_options()`
  with no flags enabled no longer installs a post-grad pass.

- **Breaking:** Renamed `piper_kernels.moe` weight storage fields, constructor arguments,
  and `piper_kernels::moe_ffn` / `piper_kernels::moe_ffn_` schema parameters from
  `up_gate_*` (`up_gate_qdata`, `up_gate_scale`, `up_gate_global_scale`,
  `up_gate_block_scales`, `up_gate_row_offsets`, `up_gate_slot_offsets`,
  `up_gate_block_size`, `up_gate_hp`) to `gate_up_*` to match the default `[gate | up]`
  layout (`up_first=False`) shared with `piper_kernels.ffn` and `piper_kernels.linear`.

- **Breaking:** Removed the legacy FX FFN rewrite package `piper_kernels.fusions.ffn` and
  the `ffn` flag from `piper_kernels.compile_options(...)`. Call `piper_kernels.ffn.ffn`
  directly with fused `gate_up_weight` (and optional `residual`/`out=residual` arguments)
  instead of relying on post-grad FX FFN pattern matching.

- `piper_kernels.moe.prepare_moe_input` (NVIDIA SM80+): extended direct W8A8 INT8
  `(int8, float32)` snapshot preparation for `convrot_trellis` weights from AMD RDNA4 to
  all NVIDIA SM80+ GPUs (`sm80`–`sm121`), eliminating redundant per-wave quantization and
  4x larger FP32 prepared buffers across decode, batched, prefill, multi-wave reuse, and
  `torch.compile`.

- `piper_kernels.linear.convrot.trellis` and `piper_kernels.moe` (NVIDIA SM80+): extended
  the fused zero-SMEM Gluon `dp4a` W8A8 GEMV (`M = 1..8` linear; `m1`/`batched` MoE) and
  Ampere `async_copy` + `mma_v2` Gluon SMEM W8A8 kernels (`M = 9..256` linear; `avg_m <= 512`
  MoE prefill, uniform/2-D/1-D `slot_offsets`) from SM12x to all NVIDIA SM80+ GPUs
  (`sm80`/`sm86`/`sm89`/`sm90`/`sm120`/`sm121`), gated SM12x-specific `maxnreg` caps and
  selected 2-warp `m1` MoE decode on consumer SM8x (`sm86`/`sm89`, 16 CTAs/SM cap) so
  SM80–SM90 compile cleanly without register spills, and added `group_m = 8` L2 tile
  swizzling to dense Trellis Gluon W8A8. Verified live on NVIDIA GeForce RTX 5090 (`sm120`),
  CPU/`meta`, and offline CUBIN compilation across `sm80`/`sm86`/`sm89`/`sm90`/`sm120`/`sm121`;
  live `sm80`–`sm90` and `sm121` GPUs were not exercised locally.

- `piper_kernels.linear.convrot.int8`, `piper_kernels.linear.convrot.trellis`, and
  `piper_kernels.fusions.ffn`: accelerated wide-`K` ConvRot INT8 input preparation beyond
  the fused whole-row cutoff (`in_features > 16384` on AMD, `> 49152` on NVIDIA) with
  fused activation + rotation Split-`K` tiling (single-pass with zero workspace for static
  scales; 32 MiB bounded workspace for small dynamic batches) and zero-workspace
  Streaming-`K` row tiling for large dynamic batches (`M` scaled by device SM/WGP count).
  Verified live on dual AMD Radeon RX 9070 XT (`gfx1201`), CPU/`meta`, and offline
  zero-spill compilation (`gfx942`/`gfx1100`/`gfx1151`/`gfx1200`/`gfx1201`,
  `sm75`/`sm80`/`sm89`/`sm120`/`sm121`); live NVIDIA CUDA, non-RDNA4 AMD GPUs, and Windows
  remain unexercised locally.

- `piper_kernels.trellis` (NVIDIA CUDA): accelerated Trellis v4 (`V = 2, L = 18`) encoding
  (`TrellisStorage.from_hp`) by 1.4×–2.2× on SM120 across both data-free and Block-LDLQ
  workloads with zero register spills and negligible SQNR delta (`<= 0.01 dB`), using a
  unified state-major `v4.u32` SMEM / zero-SMEM persistent L2 FP16×2 Viterbi forward with
  9-op `dp4a`/`prmt` Fix8+Rnd decode PTX, batch-adaptive CTA packing, tighter backpointer
  widths, `L_coarse ∈ {12, 14}` coarse scale search, rate-adaptive wrap overlap, and larger
  Block-LDLQ row chunks. Verified live on NVIDIA GeForce RTX 5090 (`sm120`) and CPU/`meta`;
  non-SM120 CUDA GPUs (`sm80`–`sm90`) were not exercised locally.

- **Breaking:** `piper_kernels.trellis`, `piper_kernels.weights`,
  `piper_kernels.linear.convrot.trellis`, and `piper_kernels.moe`: redesigned the Trellis
  wire format to v4 (`V = 2, L = 18`, chained 24-bit zero-increment hash, guard-free
  circular blocks with `WRAP_GUARD_BYTES = 0`, 6-bit fixed-point integer `block_scales`
  `m_b = code & 63`, and one canonical INT8 weight representation across decode,
  dequantize, linear, and MoE—requiring even `block_size` in `[16, 256]`). Updated shared
  Triton, AMD RDNA4 (`gfx1200`/`gfx1201`, with 2-stage prefetched and fused 2-row
  `ds_bpermute_b32` W8A8 GEMV and single-tier LDS WMMA), and NVIDIA SM12x (`sm120`/`sm121`,
  including persistent V=2 L=18 FP16×2 Viterbi, zero-SMEM `dp4a` W8A8 GEMV with `one_win`
  and 2-stage whole-block prefetch, and single-tier SMEM `mma_v2`) linear and MoE kernels
  to the unified v4 decoder, and parallelized wide-`I` (`intermediate_size > 4096`) MoE
  INT8 activation and quantization in two stages across `K` tiles.

- `piper_kernels.linear.convrot.trellis` and `piper_kernels.moe` (NVIDIA SM12x): replaced
  the SM12x `FP16×2` continuous A16 GEMV path with a shared zero-SMEM Gluon `dp4a.s32.s32`
  W8A8 GEMV (`M = 1..8` linear; `m1`/`batched` MoE) and extended fused Gluon SMEM W8A8
  `mma_v2` to variable-row linear (`M = 9..256` at `block_size=256`, `M = 9..128` at
  `64/128/192`) and MoE prefill (`avg_m <= 512`, uniform, 2-D, and 1-D `slot_offsets`)
  across `fp16`/`bf16`/`fp32`, unifying SM12x ConvRot Trellis linear and MoE on bit-exact
  `ConvRotInt8` W8A8 semantics across all batch sizes and removing all remaining `FP16×2`
  GEMV scaffolding. Verified live on NVIDIA GeForce RTX 5090 (`sm120`, eager,
  `torch.compile`, and CUDA Graph capture/replay), CPU/`meta`, and offline zero-spill
  compilation (`sm120`/`sm121`, `gfx1200`/`gfx1201`); live `sm121`, non-SM12x CUDA, live
  AMD ROCm, multi-GPU, and Windows remain unexercised locally.

- `piper_kernels.linear.convrot.trellis` and `piper_kernels.moe` (AMD RDNA4): replaced
  the RDNA4 `FP16x2` (`v_dot2_f32_f16`) continuous A16 GEMV paths with a shared fused
  INT8 `v_dot4_i32_i8` W8A8 GEMV (`M = 1..8` linear, or `M = 1..4` for `N >= K`
  variable-rate projections with `block_size % 64 == 0`; `avg_m <= 8` MoE;
  `fp16`/`bf16`/`fp32`; uniform and variable-rate 2-D/1-D `slot_offsets`, matching
  `ConvRotInt8` bit-exact) and routed larger low-batch shapes directly to fused Gluon
  W8A8 WMMA, removing the superseded RDNA4 `FP16x2` GEMV modules and ISA helpers.
  Verified live on dual AMD Radeon RX 9070 XT (`gfx1201`), CPU/`meta`, and offline
  zero-spill compilation (`gfx1200`/`gfx1201`, `sm120`/`sm121`); live NVIDIA CUDA, live
  `gfx1200`, non-RDNA4 AMD GPUs, multi-GPU NCCL, and Windows remain unexercised locally.

- **Breaking:** `piper_kernels.trellis`, `piper_kernels.weights`,
  `piper_kernels.linear.convrot.trellis`, and `piper_kernels.moe`: replaced variable-row
  Trellis `row_widths` (`uint8 [out]` / `[num_slots, out]`) with slice-invariant cumulative
  `row_offsets` (`int32 [out + 1]` / `[num_slots, out + 1]`), eliminating runtime prefix-sum
  kernel launches across linear, MoE, and standalone decode while preserving zero-copy
  `row_slice_plan` slicing.

### Fixed

- `piper_kernels.weights`: routed GPU ConvRot Hadamard rotation through the factorized H4
  butterfly (Triton `rotate_input` for eager FP32 on supported GPUs, portable H4 butterfly
  for `torch.compile`, autograd, and other dtypes) instead of dense `torch.matmul`,
  eliminating batch-size-dependent cuBLAS FP32 rounding drift so `F.embedding` matches
  `dequantize()[ids]` bit-exact on both `ConvRotInt8Tensor` and `ConvRotTrellisTensor`.

- `piper_kernels.linear`: replaced `__mro__` iteration in lazy weight-type checks with
  `sys.modules.get` + `isinstance`, fixing `torch.compile(fullgraph=True)` graph breaks
  (`missing tp_iter`) when passing dense `nn.Parameter` weights to `prepare_linear_input`,
  `linear_prepared`, or `linear_projections`.

## [0.9.0rc2] - 2026-11-29

### Added

- `piper_kernels.weights`: extended `QuantizedWeight` with format-agnostic capability,
  CPU-slot validation, contiguous row-slicing, and in-place transcoding contracts
  (`WeightCapabilities`, `SlotSpan`, `RowSlicePlan`, `default_active_type`,
  `capabilities`, `cpu_validated_slots`, `validate_cpu_slots`, `row_slice_plan`,
  `empty_active`, `transcode_into`), added `piper_kernels.weights.gguf.GgufTensor`
  (with `ConvRotInt8Tensor` transcoding and `dim=0` sharding), and added optional
  `act_per_tensor_scale` preservation and `ConvRotInt8Tensor` transcoding to
  `ConvRotTrellisTensor`. **Breaking:** removed the superseded `ConvRotInt8Tensor`
  `from_gguf`, `copy_from_gguf_`, `from_trellis`, and `copy_from_trellis_` methods (in
  favor of source-owned `empty_active` / `transcode_into` on `GgufTensor` and
  `ConvRotTrellisTensor`) and removed unused `ConvRotNVFP4Tensor.from_gguf` /
  `copy_from_gguf_` GGUF-to-NVFP4 transcoding.

- `piper_kernels.linear.convrot.trellis` (NVIDIA SM12x): added a zero-SMEM Gluon
  `FP16×2` continuous A16 GEMV path for uniform `ConvRotTrellisTensor` linear
  (`M = 1..4`, `fp16`/`bf16`, `block_size` in `(64, 128, 192, 256)` up to 6 bpw) using
  warp-cooperative `shfl.sync.idx.b32` decoding, `dp4a.u32.u32` (`0x6400`) byte-pair
  unbiasing, packed `x64` `fma.rn.f16x2` accumulation, 32-lane single-row
  two-blocks-per-warp loops for `block_size` `64` and `192`, 1-subtile/pair bitstream
  prefetch, and Split-K reduction via shared `triton.py` A16 dispatch; verified live
  on RTX 5090 (`sm120`, eager, `torch.compile`, and CUDA Graph capture/replay),
  CPU/`meta`, and offline zero-spill compilation across `sm120`/`sm121` (`0` spills, `0`
  stack bytes, `0` SMEM). Live `sm121`, non-SM12x CUDA runtime, live AMD ROCm/RDNA4
  runtime after shared dispatch refactoring, multi-GPU, and Windows remain unexercised
  locally.

- `piper_kernels.linear.convrot.trellis` (NVIDIA SM12x): added a fused Gluon SMEM W8A8
  `mma_v2` execution path for uniform `ConvRotTrellisTensor` linear (`M = 5..256` with
  `block_size = 256` and `M = 5..128` with `block_size` in `(64, 128, 192)`) that
  uses warp-cooperative `shfl.sync` single-load `dp4a` decoding, 1-subtile bitstream
  prefetch, 2-stage pipelining across all supported block sizes (64, 128, 192, 256) up
  to 6 bpw, and L2-bounded Split-K without intermediate INT8 scratch materialization
  while keeping bit-exact `torch.equal` parity with `ConvRotInt8`. Verified live on RTX
  5090 (`sm120`), CPU/`meta`, and offline zero-spill compilation across `sm120`/`sm121`;
  live `sm121`, non-SM12x CUDA, live AMD ROCm, multi-GPU NCCL, and Windows remain
  unexercised locally.

- `piper_kernels.moe`: extended AMD RDNA4 (`gfx1200`/`gfx1201`) `"convrot_trellis"`
  acceleration across A16 decode (`m1` and `batched`, uniform and variable-row) and
  uniform W8A8 prefill (bit-exact with `ConvRotInt8` without intermediate decoded INT8
  scratch). Verified live on dual AMD Radeon RX 9070 XT (`gfx1201`, single-GPU and
  non-current-device multi-GPU, `torch.compile`, and CUDA Graph capture/replay),
  CPU/`meta`, and offline zero-spill compilation (`gfx1200`/`gfx1201`); live NVIDIA CUDA,
  live `gfx1200`, non-RDNA4 AMD GPUs, multi-GPU NCCL, and Windows remain unexercised
  locally.

- `piper_kernels.linear.convrot.trellis` (AMD RDNA4): added a fused `FP16×2` (`0x6400` +
  `v_pk_add_f16` + `v_dot2_f32_f16`) continuous A16 GEMV path (`gfx1200`/`gfx1201`) for
  `M <= 4` `F.linear` and `float16`/`bfloat16` `linear_a16` calls with `block_size >= 16`
  and `block_size % 4 == 0` (covering uniform and variable-row bitstreams, both `needs_w2`
  modes, non-power-of-two `block_size`, Split-K, lossless power-of-two per-block activation
  scaling with in-register unbiased weight decoding prior to scale restoration, single-launch
  fused ConvRot Hadamard + FP16 packing when `exact_pow2` and `block_size >= group_size`,
  and `0` LDS / `num_warps=1` execution; measured `0.90x–1.66x` cold-L2 end-to-end across
  tested `M = 1..4` shapes and up to `483 GB/s` / `1.66x` on LLM projections vs pre-PR FP32
  GEMV on RX 9070 XT). Verified live on dual AMD Radeon RX 9070 XT (`gfx1201`, including
  multi-GPU, `torch.compile`, and CUDA Graph capture/replay), CPU/`meta`, and offline
  zero-spill compilation across `gfx1200`/`gfx1201`; live NVIDIA v3 execution, `gfx1200`
  hardware, non-RDNA4 AMD GPUs, `tests/moe/`, multi-GPU NCCL, and Windows remain
  unexercised locally.
- `piper_kernels.compiler`: exposed generic FX schema-binding and metadata helpers
  (`schema_name`, `bind_arguments`, `bind_call`, `call_in_schema_order`,
  `argument_metadata`, `node_tensor_metadata`) alongside lazy `compile_options`,
  `GraphPassHook`, and `add_pre_grad_hook` exports as one Triton-free root compiler API
  shared by core passes and `specializations.minimax_h3_vae`. Verified on CPU/`meta` and
  live RTX 5090 (`sm120`); live non-SM120 CUDA, live AMD ROCm, multi-GPU NCCL, and Windows
  execution remain unexercised locally.
- `piper_kernels.linear.convrot.trellis` (AMD RDNA4): added a 1-stage Gluon LDS W8A8
  WMMA kernel (`gfx1200`/`gfx1201`, `(16, 64)`/4-warp for `M = 5..16`, `(32, 64)`/4-warp
  for `M = 17..32`, and `(64, 128)`/8-warp for `M = 33..64`) that decodes uniform
  `block_size % 64 == 0` Trellis v3 bitstreams directly into shared memory using
  `packed32` + `v_mul_u32_u24` + `v_sad_u8` + UE4M4 scales + exact `v_perm_b32` byte
  packing with `lds_only_fence_options`, keeping bit-exact `torch.equal` parity with
  `ConvRotInt8` while eliminating scratch INT8 materialization and aligning RDNA4's small-batch
  A16 cutoff from `M <= 8` down to `M <= 4` (measured `1.14x–1.80x` faster cold-L2 end-to-end
  vs 2-step `_linear_w8a8` on RX 9070 XT). Verified live on dual AMD Radeon RX 9070 XT
  (`gfx1201`, including multi-GPU, `torch.compile`, and CUDA Graph capture/replay),
  CPU/`meta`, and offline zero-spill compilation across `gfx1200`/`gfx1201`; live NVIDIA
  v3 execution, `gfx1200` hardware, non-RDNA4 AMD GPUs, and Windows remain unexercised
  locally.
- `piper_kernels.linear.convrot.trellis`: promoted ConvRot Trellis linear to a dedicated
  public package exporting `convrot_trellis_linear` with CPU, CUDA, ROCm, and `FakeTensor`
  support while keeping `F.linear` on `ConvRotTrellisTensor` and
  `convrot_int8_linear(x, trellis_weight)` compatible. Verified live on RTX 5090 (`sm120`),
  CPU/`meta`, and offline compilation across `sm75`/`sm80`/`sm86`/`sm89`/`sm120` and
  `gfx942`/`gfx1100`/`gfx1151`/`gfx1200`/`gfx1201`; live non-SM120 CUDA, live AMD ROCm,
  multi-GPU NCCL, and Windows execution remain unexercised locally.
- Position-based sliding windows (`window_left`, `window_right`) and dense
  `return_lse=True` output in `piper_attention`, matching cache-tail position windows in
  `piper_attention_decode` with Split-KV chunk/subtile clipping (returning zero output and
  `-inf` LSE for queries with empty key intersections), a single-launch fused Triton GPU
  `merge_attention_lse` reduction across up to 8 waves (chunked across 7-wave groups
  above 8), and `convrot_int8_piper` FX fusion guards requiring default unlimited/causal
  windows and `return_lse=False`. Verified live on RTX 5090 (`sm120`), CPU/`meta`, and
  offline compilation across `sm75`/`sm80`/`sm86`/`sm89`/`sm120` and
  `gfx942`/`gfx1100`/`gfx1151`/`gfx1200`/`gfx1201` (allowing the documented SGPR spills
  on `gfx1201` windowed prefill/decode and strided 8-wave HIP `merge_attention_lse`); live
  non-SM120 CUDA, ROCm, multi-GPU, and Windows execution remain unexercised locally.
- Hard-clamped SwiGLU (`activation_fn="swiglu_clamped"`, requiring positive finite
  `gate_bound` and `up_bound` floats to evaluate
  `silu(min(gate, gate_bound)) * clamp(up, -up_bound, up_bound)`) in `MoEWeights` and
  `moe_ffn` across all MoE weight formats and `up_first` orders, along with a fused
  ConvRot INT8 MoE activate-rotate-quantize path replacing dense linear input-preparation
  reuse. Verified live on RTX 5090 (`sm120`), CPU/`meta`, and offline compilation across
  `sm75`/`sm80`/`sm120`/`sm121` and `gfx942`/`gfx1100`/`gfx1151`/`gfx1201`; live
  non-SM120 CUDA, ROCm, multi-GPU, and Windows execution remain unexercised locally.
- Native NVIDIA Blackwell SM12x (`sm120`/`sm121`) NVFP4 W4A4 grouped-GEMM prefill in
  `piper_kernels.moe` via `MoEWeights.from_hp(..., weight_format="nvfp4" | "convrot_nvfp4")`
  and `MoEWeights.from_quantized(..., act_quant="dynamic")` without adding custom ops. Shares
  the existing packed NVFP4 slabs, keeps weight-only W4A16 execution on single-token (`M = 1`)
  and small-batch (`M <= 16` and `M * top_k <= 512`) decode, and routes prefill batches onto
  Triton 3.9 `tl.dot_scaled` (`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X`)
  with per-row dynamic activation quantization (fusing optional ConvRot Hadamard rotation and
  `swiglu`/`gelu_tanh`), delivering up to `3.69x` over NVFP4 W4A16 (`462.5` E2E TFLOPS at
  `E=8, rows=1024`) and `1.32x`–`2.03x` over ConvRot INT8 on `H=5120, I=2304, top_k=6`
  prefill. Verified live on RTX 5090 (`sm120`), CPU/`meta`, and with zero register spills offline
  across `sm120` and `sm121`; live `sm121`, multi-GPU, non-SM12x CUDA, ROCm, and Windows
  execution remain unexercised locally (non-SM12x/ROCm targets are offline-compile and mock-tested
  to fail fast with `ValueError` without mutating `out`).
- Offset-causal chunked prefill in `piper_attention_decode` (`seq_q >= 64` on NVIDIA
  SM8x/SM12x and AMD RDNA4 `gfx1200`/`gfx1201`), reading finalized `PiperKVChunkPool`
  slots zero-copy via `chunk_to_slot` plus K1024/V1024 chunk-centered live BF16/FP16
  tails with arbitrary non-64-aligned causal offsets (`active_tail - seq_q`),
  `seq_q > active_tail` support, ragged per-batch chunk/tail counts, normalized
  two-wave FP32 LSE merging, `torch.compile(fullgraph=True, dynamic=True)`, and CUDA
  Graph capture without new custom ops. At `seq_q >= 64`, quantized INT8-Q/UINT8-P
  execution replaces FP32-Q/P Split-KV semantics (approximating FP32 SDPA within Piper
  quantization error and sharing per-1024-token tail centering statistics across causal
  queries within a chunk). Verified with zero register/stack spills offline across
  `sm80`, `sm86`, `sm89`, and `sm120`, and zero VGPR/SGPR/scratch spills across
  attention, wave merge, and tail quantization live and offline on AMD RX 9070 XT
  (`gfx1201`), with offline `gfx1200` attention smoke coverage. Live NVIDIA hardware
  execution remains unexercised locally.

### Changed

- **Breaking:** standardized SwiGLU packed half ordering to `[gate | up]` by default
  across linear activation preparation (`convrot_int8_linear`,
  `piper_kernels.linear.convrot.nvfp4` preparation helpers) and `piper_kernels.moe`, with
  an optional `up_first: bool = False` flag to select `[up | gate]` (replacing
  `MoEWeights.gate_first`). Verified live on RTX 5090 (`sm120`), CPU/`meta`, and offline
  compilation across NVIDIA and AMD targets; live non-SM120 CUDA, ROCm, multi-GPU, and
  Windows execution remain unexercised locally.
- `piper_kernels.moe` (AMD RDNA4 `ConvRotInt8` and 2-step `ConvRotTrellis` prefill): switched
  prefill chunking to a `512 MiB` peak-live workspace budget, added zero-spill 3-tier RDNA4
  grouped-GEMM scheduling (`gfx1200`/`gfx1201`), and eliminated redundant up/gate token
  gathers when running the shared INT8 grouped GEMM. Measured `1.01x–2.96x` faster cold-L2
  `ConvRotInt8` prefill (up to `168.6 TF` end-to-end across uniform and skewed routing) and
  `1.05x–2.09x` faster `ConvRotTrellis` uniform high-batch (`M = 2048, 4096`) and variable-row
  (`M = 1024..4096`, `0.99x` noise-neutral at `M = 512`) prefill on RX 9070 XT while keeping
  bit-exact (`torch.equal`) Trellis/INT8 parity. Verified live on dual AMD Radeon RX 9070 XT
  (`gfx1201`), CPU/`meta`, and offline zero-spill compilation across
  `gfx942`/`gfx1100`/`gfx1151`/`gfx1201` and `sm80`/`sm86`/`sm89`/`sm120`/`sm121`; live NVIDIA
  CUDA, live `gfx1200`, non-RDNA4 AMD GPUs, multi-GPU NCCL, and Windows remain unexercised
  locally.
- `piper_kernels.linear.convrot.trellis` and `piper_kernels.moe` (AMD RDNA4 Gluon W8A8):
  vectorized activation loads in shared `gluon_w8a8_tile_matmul` to `global_load_b64`, split
  INT8 decoding to IEEE-754 `0x4b400000` rounding for RDNA4 VOPD dual-issue while keeping exact
  `v_perm_b32` byte packing and Infinity Cache reuse, and added 8-warp `warps_m=4` schedules
  (`(64, 64)` at `M = 33..64` and `(128, 64)` up to `M <= 256` for linear; `(128, 128)` up to
  `avg_m <= 192` for MoE prefill), delivering `1.07x–2.12x` faster cold-L2 linear prefill
  (`M = 8..256`, up to `95.7 TF`) and `1.06x–2.48x` faster MoE prefill (`avg_m <= 192`, up to
  `72.3 TF`) vs. 2-step INT8 fallback on RX 9070 XT while remaining bit-exact (`torch.equal`) with
  `ConvRotInt8`. Verified live on dual AMD Radeon RX 9070 XT (`gfx1201`, single-GPU and
  non-current-device multi-GPU, `torch.compile`, and CUDA Graph capture/replay), CPU/`meta`,
  and offline zero-spill compilation (`gfx1200`/`gfx1201`); live NVIDIA CUDA, live `gfx1200`,
  non-RDNA4 AMD GPUs, multi-GPU NCCL, and Windows remain unexercised locally.
- Optimized NVIDIA ConvRot Trellis v3 decoding, dense linear, and MoE execution: added a
  PTX `packed32` 4-step decode primitive (`shf.r.clamp.b32 + 3× bfe.u32` with
  `dp4a.s32.u32` for up to 5 bits/weight), tuned SM12x (`sm120`/`sm121`) dense A16 GEMV
  and MoE A16 launch schedules (including Split-K tiling on `sm12x` MoE projections), and
  raised the dense W8A8 and MoE prefill scratch budget to `64 MiB` on `sm120` where it
  avoids extra decode chunks or unlocks `sm120` TMA tensor-core execution. Verified live
  cold-L2 on RTX 5090 (`sm120`), CPU/`meta`, and offline zero-spill across `sm70`–`sm121`
  and `gfx942`/`gfx1100`/`gfx1151`/`gfx1200`/`gfx1201`; live `sm121`, non-SM120 NVIDIA,
  live AMD ROCm, multi-GPU NCCL, and Windows execution remain unexercised locally.
- Replaced Triton K1024/V1024 preparation on AMD RDNA4 (`gfx1200`/`gfx1201`) with vectorized
  eight-warp Gluon kernels across dense `piper_attention`, chunked prefill tail
  quantization, `freeze_kv_chunks_`, and grouped `convrot_int8_piper` key projection,
  eliminating value-quantization SGPR spills and accelerating end-to-end context
  preparation and chunk freezing (`1.13x–1.86x` measured on RX 9070 XT). Verified live on
  AMD RX 9070 XT (`gfx1201`), CPU/`meta`, and offline across `gfx1200` and `gfx1201`; live
  `gfx1200`, NVIDIA CUDA, non-RDNA4 AMD, and Windows execution remain unexercised locally.
- `TrellisHessian`, `TrellisStorage.from_hp`, and `ConvRotTrellisTensor.from_hp`: changed
  the default relative diagonal damping (`damping` / `hessian_damping`) from `0.01` to
  `0.1` when factorizing raw unrotated Hessians while keeping explicit damping
  configurable, preventing severe blind-prompt regressions on wide, under-sampled
  projections. Validated on CPU/`meta` and live NVIDIA RTX 5090 (`sm120`); non-SM120
  CUDA, live AMD ROCm, multi-GPU, and Windows execution remain unexercised locally.
- Optimized AMD RDNA4 (`gfx1200`/`gfx1201`) dense `piper_attention` and frozen-pool
  `piper_attention_decode` with fused-FMA probability byte packing, per-chunk LDS value-scale
  staging (replacing materialized AMD value log-scale buffers with a 1-element placeholder
  matching NVIDIA), and peeled D128 interior/boundary tile loops, while restoring
  `(+inf) + (-inf) -> NaN` propagation in non-windowed frozen-pool decode. Verified live on
  AMD RX 9070 XT (`gfx1201`), CPU/`meta`, and with zero VGPR/SGPR/scratch spills offline
  across `gfx1200` and `gfx1201`; live `gfx1200`, NVIDIA CUDA, non-RDNA4 AMD, and Windows
  execution remain unexercised locally.
- `nvfp4_linear` and `convrot_nvfp4_linear`: consolidated ConvRot NVFP4 linear onto
  `nvfp4_linear(..., group_size=...)` (preserving
  `piper_kernels.linear.convrot.nvfp4.convrot_nvfp4_linear`), adding direct CPU W4A16
  execution and enabling `gelu_tanh` Inductor folding for ConvRot NVFP4 linear under
  `compile_options(linear=True)`. Verified live on RTX 5090 (`sm120`), CPU/`meta`, and
  offline `sm120`/`sm121` compilation; live `sm121`, non-SM12x CUDA, live AMD ROCm,
  multi-GPU NCCL, and Windows execution remain unexercised locally.
- `ConvRotInt8Tensor` and `PiperNVFP4Tensor` in-place updates (`add_`, `addmm_`): moved
  update custom-op registration and `FakeTensor` dispatch out of Triton modules into
  `_update.py` with lazy Triton loading and portable fallback so CPU/`FakeTensor` tracing
  and `opcheck` run without Triton. Verified live on RTX 5090 (`sm120`) and CPU/`meta`;
  live non-SM120 CUDA, live AMD ROCm, multi-GPU NCCL, and Windows execution remain
  unexercised locally.
- Unified `piper_attention_decode` on NVIDIA SM8x/SM12x and AMD RDNA4
  (`gfx1200`/`gfx1201`) so finalized `PiperKVChunkPool` slots always execute native
  INT8-Q/UINT8-P tensor-core attention across all `seq_q >= 1`: for `seq_q < 64`,
  queries are GQA-packed (`gqa_group * seq_q`) with exact per-row query quantization,
  dispatched with subtile-granular Split-KV over frozen slots (`v_wmma_i32_16x16x16_iu8`
  on RDNA4, native `.s32.s8.s8.s32`/`.s32.u8.s8.s32` MMA on NVIDIA) and merged in a
  single `_piper_decode_splitkv_reduce_kernel` wave with the direct BF16/FP16 Split-KV
  live tail (`_piper_decode_tail_split_kernel` with WGP `-cumode` and
  `LDS_ONLY_FENCE_ATTRS` on RDNA4); for `seq_q >= 64`, prefill pairs quantized INT8/UINT8 frozen slots with
  K1024/V1024 chunk-centered live tails and LDS-precomputed value scales. Optimized
  `_piper_decode_splitkv_reduce_kernel` with row-tiled (`seq_q > 8`) and chunked
  split-vectorized (`seq_q <= 8`, `LDS_ONLY_FENCE_ATTRS` on RDNA4) reductions plus
  reduce-aware short-context RDNA4 split guards. Verified with
  zero VGPR/SGPR/scratch spills offline and live on AMD RX 9070 XT (`gfx1201`),
  offline on `gfx1200`, and offline compile checks on `gfx942`/`sm8x`/`sm120`; live
  NVIDIA, non-RDNA4 AMD, and Windows execution remain unexercised locally.
- **Breaking:** Upgraded ConvRot Trellis storage and kernels to the little-endian
  **Trellis v3** layout: a 24-bit zero-increment LCG (`0x009E3779`, increment `0`),
  4-byte-aligned code blocks with 4 trailing wrap guard bytes (`stored_bytes =
  code_bytes + 4`, 40-bit per-block overhead, variable-row bounds
  `[⌈2·T/32⌉·4 + 4, ⌊6·T/32⌋·4 + 4]`), and `uint8` pre-scaled `UE4M4` (bias 15)
  `block_scales` storing `block_scale * R` directly with all 256 byte values finite.
  Uses continuous block-scaled FP32 accumulation (no per-weight INT8 rounding) for
  small-batch linear A16 (`M <= 4` across targets, plus targets without an
  optimized INT8 backend), MoE A16, and `ConvRotTrellisTensor.dequantize()` while
  retaining prescaled INT8 decoding for larger batches with an INT8 backend (`M >= 5`,
  with `32`/`64 MiB` decode scratch scaling on large prefill and
  `gfx1201`), MoE prefill, `ConvRotInt8Tensor.from_trellis`, and
  `copy_from_trellis_`. Unmasked aligned `(w0, w1)` loads and native AMD RDNA4
  (`gfx1200`/`gfx1201`) `packed32` + `v_mul_u32_u24` + `v_sad_u8` decode accelerate
  execution while preserving NVIDIA and non-RDNA4 AMD schedules. Verified live on AMD
  RX 9070 XT (`gfx1201`) and CPU, with offline zero-spill compile coverage across
  `sm70`/`sm75`/`sm80`/`sm86`/`sm89`/`sm120` and
  `gfx942`/`gfx1100`/`gfx1151`/`gfx1200`/`gfx1201`; live NVIDIA (on the v3 format),
  non-RDNA4 AMD, multi-GPU, and Windows execution remain unexercised locally.
- Improved NVIDIA SM120 (`sm120`) weight-only NVFP4 W4A16 execution across small-batch
  and large-batch workloads via hardware `e2m1x2` decoding (using `f16x2` decode for
  `M=1` GEMV and FP16/FP32 dequantization), reduced `M=1` Split-K launch overhead on
  multi-wave shallow-K projections, and 2D L2-swizzled fused GEMV/GEMM scheduling.
  Verified on RTX 5090 (`sm120`) and offline on `sm120`; live `sm121` and Windows
  execution remain unexercised locally.
- Accelerated NVIDIA SM120 (`sm120`) NVFP4 MoE execution across single-token GEMV,
  small-batch bucketed GEMV, and grouped prefill GEMM by sharing hardware `e2m1x2` and
  native E4M3FN block-scale decoding with weight-only NVFP4 linear kernels, vectorizing
  128-bit packed weight loads, deferring single-token per-block K-reductions until after
  the K-loop, fusing even/odd nibble half-products into single tensor-core dots on
  batched/prefill paths, and tuning SM120 block tiling and single-token Split-K thresholds.
  Verified live on RTX 5090 (`sm120`) and offline on `sm120`; live `sm121`, multi-GPU,
  and Windows execution remain unexercised locally.
- Tuned NVIDIA SM120 (`sm120`) execution schedules for `piper_attention_decode`:
  Split-KV decode now uses 64-token K64-aligned blocks, 4 warps, 2 pipeline stages,
  exact two-pass TF32 Q decomposition against INT8 keys (three-pass TF32 for BF16/FP16
  tails, TF32 PV), and SM-scaled split counts; NVIDIA chunked prefill now enables
  conservative bit-derived V log-scale bounds, SM120 `block_m=64` 4-warp pipelined
  execution, and multi-split frozen chunk reduction in low-CTA regimes (`Q=64`),
  preserving existing zero-spill schedules across SM75/SM8x and AMD RDNA4. Verified on
  RTX 5090 (`sm120`) and offline across `sm75`/`sm80`/`sm86`/`sm89`/`sm120` and
  `gfx1200`/`gfx1201`; live SM75/SM8x, RDNA4/ROCm, and Windows execution remain
  unexercised locally.

### Removed

- Removed unused dequantized-mean linear operators (`convrot_int8_dequantized_input_mean`
  and `nvfp4_linear_mean`) and their obsolete mean-projection kernels. Verified on
  CPU/`meta` and live RTX 5090 (`sm120`); live non-SM120 CUDA, live AMD ROCm, multi-GPU
  NCCL, and Windows execution remain unexercised locally.
- **Breaking:** Removed NVIDIA SM75/SM8x/SM90/SM100 and AMD ROCm GPU execution support
  for weight-only NVFP4 W4A16 linear (`nvfp4_linear`, `convrot_nvfp4_linear`,
  `PiperNVFP4Tensor`, `ConvRotNVFP4Tensor` with `act_quant=None`) and NVFP4 MoE
  (`"nvfp4_w4a16"`, `"convrot_nvfp4_w4a16"` in `moe_ffn` / `moe_ffn_` /
  `compile_moe_kernels`), along with non-SM12x software FP4 decode and vendor policy
  fallbacks. GPU NVFP4 now requires NVIDIA Blackwell SM12x (`SM120` for W4A4, `SM12x`
  for W4A16/MoE) and fails fast with `ValueError` on unsupported GPUs (directing users
  to ConvRot INT8 or ConvRot Trellis), while keeping CPU/`meta` reference, encoding, and
  checkpoint tooling as well as ConvRot INT8 and ConvRot Trellis GPU support intact.

### Fixed

- `QuantizedWeight` (`torch.compile` persistent cache): included the package source digest
  in `QuantizedWeight._stable_hash_for_caching()` so `AOTAutogradCache` invalidates stale
  compiled graphs when quantized linear dispatch or schemas change across upgrades
  (callers upgrading across the `convrot_int8_linear` schema narrowing on GPU without
  `compile_options(...)` should clear pre-existing `TORCHINDUCTOR_CACHE_DIR` entries
  once). Verified on CPU/`meta` and live RTX 5090 (`sm120`); live non-SM120 CUDA, live
  AMD ROCm, multi-GPU NCCL, and Windows execution remain unexercised locally.
- MiniMax-H3 VAE Conv3D fusion (`specializations.minimax_h3_vae`): replaced positional FX
  argument matching with schema/signature argument binding so keyword and defaulted calls
  to `convrot_int8_conv3d`, `group_norm`, `silu`, and `torch.add` fuse under
  `torch.compile`. Verified live on RTX 5090 (`sm120`) and CPU/`meta`; live non-SM120
  CUDA, live AMD ROCm, multi-GPU NCCL, and Windows execution remain unexercised locally.
- `ConvRotTrellisTensor`: stopped exposing FSDP2 (`fsdp_pre_all_gather` /
  `fsdp_post_all_gather`) and in-place update methods via `hasattr` by moving those
  protocols onto opt-in mixins for supported weight formats. Verified on CPU/`meta` and
  live RTX 5090 (`sm120`); multi-GPU NCCL and Windows execution remain unexercised
  locally.
- `piper_attention` (NVIDIA): clamped `score_delta` in dense `safe_softmax` identically
  to chunked prefill to prevent `exp2` overflow (`NaN` / `inf` LSE) on rows with tiny
  `value_scale` values. Verified live on RTX 5090 (`sm120`), CPU/`meta`, and offline
  NVIDIA/AMD compilation targets; live non-SM120 CUDA, live AMD ROCm/RDNA4, and Windows
  execution remain unexercised locally.
- Distributed attention fusions (NVIDIA): enabled partial row-block launches in NVIDIA
  Gluon sparse K/V projections so K/V projection overlaps with sequence `all_gather`,
  and marked dense multi-chunk `convrot_int8_piper` attention output ops
  `cudagraph_unsafe` so `torch.compile` does not capture dynamic chunk-stream or
  collective paths. Verified live on RTX 5090 (`sm120`), CPU/`meta`, and offline
  NVIDIA/AMD compilation targets; live non-SM120 CUDA, live AMD ROCm/RDNA4, multi-GPU
  NCCL, and Windows execution remain unexercised locally.
- `piper_attention_decode` (AMD RDNA4 `gfx1200`/`gfx1201`): pre-scaled FP32 QK scores via
  unfused `v_mul_f32` before `block_max` and `exp2` subtraction in `_frozen_pool_piper_kernel`
  and the `safe_softmax` chunked-prefill tail path of `_dense_piper_kernel`, preventing
  `fma(scores, scale, -block_max)` overflow (`NaN`) when `|scores * scale| >= 2^31` while
  keeping zero VGPR/SGPR/scratch spills and leaving dense `safe_softmax=False` unchanged.
  Verified live on AMD RX 9070 XT (`gfx1201`) and offline on `gfx1200`/`gfx1201`; live NVIDIA,
  non-`gfx1201` AMD, multi-GPU, and Windows execution remain unexercised locally.
- `moe_ffn`: packed single-token and flattened-tile M1/Split-K/activation kernels
  (`nvfp4_moe_m1_gemv_kernel`, `int8_moe_m1_matmul_kernel`, `trellis_moe_gemv_kernel`,
  `moe_splitk_reduce_kernel`, and `moe_m1_activate_rotate_kernel`) across 2D `(grid_x, grid_y)`
  with `split_k` on `grid_z`, staying within both CUDA's `gridDim.y <= 65,535` /
  `gridDim.x <= 2^31 - 1` bounds and HIP's 32-bit `grid_size_x` total work-item limit on
  high-`top_k` wide-`H` workloads. Verified on CPU, live AMD RX 9070 XT (`gfx1201`), and
  offline compilation targets; live NVIDIA, non-`gfx1201` AMD, multi-GPU, and Windows execution
  remain unexercised locally.
- `piper_attention`, `freeze_kv_chunks_`, and `piper_attention_decode`: guarded causal
  masked `+inf` `k_bias` tiles in NVIDIA Triton and AMD Gluon chunked prefill so
  masked-out future key tiles cannot poison active rows with `(-inf) + (+inf) = NaN`,
  fixed normalized two-wave FP32 LSE merging when one wave has `+inf` LSE and the
  other is finite (preserving `NaN` when both waves are `+inf`), and parenthesized
  `(query_scale * key_scale)` on SM8x `grouped_qk=False` score scaling in both dense
  attention and chunked prefill. Tightened `freeze_kv_chunks_` and
  `piper_attention_decode` boundary validation with operand-`id`-keyed single-use
  tokens (preventing `TorchFunctionMode`/`TorchDispatchMode` bypass while preserving
  `meta`/zero-pool/non-overlapping contracts under `torch.compile`) and expanded
  offline zero-spill compile coverage to `sm86`, `gfx1200`, and wide-pool `i64` slot
  strides. Verified live on SM120 and CPU and offline across
  `sm75`/`sm80`/`sm86`/`sm89`/`sm120` and `gfx1200`/`gfx1201`; live `sm75`/`sm8x`,
  RDNA4/ROCm, and Windows remain unexercised locally.
- `moe_ffn` and `MoEWeights`: flattened M1 and Split-K CUDA launch grids to support
  `top_k > 65,535`, gated `convrot_trellis` GPU dispatch on SM75+ and supported AMD
  targets (falling back to the portable reference on pre-SM75 CUDA), and aligned
  `gfx1200` with `gfx1201` on RDNA4. Rejected eager `moe_ffn(..., out=out)` calls
  (including `device="meta"` and `torch.inference_mode()`) now validate once without
  bumping `out._version`, and `MoEWeights` preserves `torch.SymInt` shapes and
  `active_slots_hint` under `torch.compile(dynamic=True)`.
- Linear and Trellis weight boundaries: validated `ConvRotInt8Tensor.from_trellis`
  inputs before allocating storage, preserved autocast precision/range and rejected
  scalar `meta` inputs in NVFP4 W4A16 linear, rejected non-contiguous 3-D `out`
  buffers before empty-output setup, and fixed non-foldable 3-D activation views on
  CUDA.

## [0.9.0rc1] - 2026-11-26

### Added

- GQA-grouped Split-KV chunked KV decode and natural-log LSE wave merging
  (`piper_kernels`: `piper_attention_decode` and `merge_attention_lse`), combining
  indirect `chunk_to_slot` lookups against finalized `PiperKVChunkPool` chunks with an
  optional unfrozen BF16/FP16 tail, multi-token MTP causal verification
  (`seq_q > 1`), zero-host-readback miss skipping, `torch.compile(fullgraph=True,
  dynamic=True)`, and CUDA Graph capture across NVIDIA and AMD GPUs. Validated on CPU
  and AMD RX 9070 XT (`gfx1201`), with NVIDIA `sm75`/`sm80`/`sm89`/`sm120` and AMD
  `gfx942`/`gfx1100`/`gfx1151` targets validated via zero-spill offline compilation.
- Unified TorchAO-free `piper_kernels.weights.QuantizedWeight` base class with a
  format-independent zero-copy transport boundary (`weight.as_storage()` and
  `cls.from_storage(tensors, metadata)`) across `ConvRotInt8Tensor` (2-D and 5-D),
  `PiperNVFP4Tensor` (2-D and 3-D), `ConvRotNVFP4Tensor`, and `ConvRotTrellisTensor`.
- `PiperNVFP4Tensor.from_quantized` and `ConvRotNVFP4Tensor.from_quantized` zero-copy
  packed-storage constructors.
- `Shard(0)` and `Shard(1)` sharding support for both uniform and variable-row
  (`row_widths`) 2–6 bpw `ConvRotTrellisTensor` weights in
  `piper_kernels.weights.sharding.shard_quantized_weight`, plus
  `trellis_row_shard_byte_range` (`ByteRange(offset, length)`) for zero-materialization
  row-shard bitstream offset calculations.

### Changed

- **Breaking:** Decoupled all quantized weight classes from `torchao` and removed the
  `torchao`/`numpy` dependencies and obsolete `convrot`/`nvfp4` extras; replaced
  `orig_dtype`, `use_triton_kernel`, `act_quant_kwargs`, and `from_torchao` on NVFP4
  tensors with `dtype`, `act_quant: Literal["static", "dynamic"] | None`, and
  `from_quantized`, and renamed `ConvRotTrellisTensor.from_storage` to
  `ConvRotTrellisTensor.from_trellis_storage`. Preserved `high_first` packed nibble order,
  W4A16 weight-only execution, and non-foldable 3-D activation view dispatch.

## [0.8.0rc8] - 2026-11-25

### Added

- Global chunk-major persistent KV cache pool and chunk freeze operator
  (`piper_kernels`: `PiperKVChunkPool`, `kv_chunk_storage_specs`, and
  `freeze_kv_chunks_`) storing K1024/V1024 centered
  INT8 chunks across layer-shared `[num_slots, kv_heads, ...]` slabs with strided
  `stride(0)` and `uint8 | int8` storage support for shared dynamic `uint8` byte arenas,
  zero-host-readback `int32` slot-scatter / miss-skipping, `torch.compile(fullgraph=True,
  dynamic=True)`, and CUDA Graph capture. Validated on CPU and AMD RX 9070 XT (`gfx1201`),
  with NVIDIA `sm75`/`sm80`/`sm89`/`sm120` and AMD `gfx942`/`gfx1100`/`gfx1151` targets
  validated via offline compilation.
- Optional Block-LDLQ Hessian-aware trellis encoding via
  `piper_kernels.trellis.TrellisHessian` and optional `hessian` / `hessian_damping`
  arguments on `TrellisStorage.from_hp` and `ConvRotTrellisTensor.from_hp` (preserving
  per-row `scale` across correlated blocks while reusing pre-factored feedback matrices
  across weights sharing an input covariance). Validated on CPU and NVIDIA RTX 5090
  (`sm120`).
- 2-bit trellis-coded weight storage (`2` to `6` code bits per weight across
  `TrellisLayout`, `TrellisStorage.from_hp`, `ConvRotInt8Tensor.from_trellis`/
  `copy_from_trellis_`, and `ConvRotTrellisTensor` direct `F.linear` execution,
  including mixed-rate `row_widths` down to 2 bits per weight), enabling cross-weight
  and per-row allocations targeting 3.0–3.5 average bits per weight. Validated on CPU and
  NVIDIA RTX 5090 (`sm120`), with offline compilation across `sm80`/`sm120` and AMD
  targets.
- Direct `F.linear` execution for packed ConvRot trellis weights via
  `piper_kernels.weights.convrot.trellis.ConvRotTrellisTensor` (supporting both
  uniform and variable-row bitstreams, `dequantize()`, and `torch.compile`), using
  fused in-register high-precision decode at small batches and bounded-scratch W8A8
  execution at larger batches. Validated on CPU and AMD RX 9070 XT (`gfx1201`);
  NVIDIA `sm75`/`sm80`/`sm89`/`sm120` and AMD `gfx942`/`gfx1100`/`gfx1151` targets
  validated via offline compilation.
- Offload-first single-token (`M = 1`), small-batch, and prefill (`M > 1`) quantized MoE
  FFN execution (`piper_kernels.moe`: `MoEWeights`, `PreparedMoEInput`, `prepare_moe_input`,
  and `moe_ffn`) across expert-major `[num_slots, ...]` slabs for NVFP4 W4A16, ConvRot NVFP4
  W4A16, ConvRot INT8 W8A8, and ConvRot Trellis (`"convrot_trellis"` supporting uniform 4-D,
  slot-swappable 2-D variable-row, and packed 1-D variable-row + `slot_offsets` layouts per
  projection, hybrid fused in-register A16 Split-K GEMV at small batches / SM75 and bounded
  active-slot scratch decode + ConvRot INT8 W8A8 grouped GEMM at prefill on SM80+ / ROCm),
  with on-device slot bucketing/compaction, grouped matrix execution, and `expert_to_slot` miss
  skipping in native GPU kernels (and graph-safe masked fallback elsewhere), SwiGLU
  (`gate_first` configurable) and `tanh`-GELU activations, reusable input preparation, and
  optional caller-owned `out=` accumulation. Validated on CPU and AMD RX 9070 XT (`gfx1201`)
  across eager execution, `torch.compile(fullgraph=True, dynamic=True)`, and CUDA Graph
  replay; NVIDIA `sm75`/`sm80`/`sm89`/`sm120` and AMD `gfx942`/`gfx1100`/`gfx1151` targets
  validated via offline compilation.

### Changed

- Breaking: `piper_kernels.trellis.TrellisStorage.from_hp` now requires an NVIDIA
  SM80+ GPU with Triton 3.9+ (dropping SM70/SM75 offline encoding) and encodes
  ~2.3–2.5× faster across 3–6 bits per weight on RTX 5090; trellis decoding in
  `ConvRotInt8Tensor.from_trellis` and `copy_from_trellis_` is ~1.3–2.2× faster while
  keeping stored checkpoints unchanged.

### Fixed

- Shared scalar validation (`validate_finite_float` and `validate_positive_finite_float`)
  now enforces a strict real-scalar allowlist, rejecting all `torch.Tensor` inputs
  without `.item()` / `.cpu()` host readbacks along with `str`, `bytes`, `bytearray`,
  `memoryview`, and non-real NumPy scalars/arrays (`np.complex*`, `np.bool_`,
  `np.ndarray`), and maps overflowing integers to `ValueError` (or `None` in
  `static_positive_finite_float`).
- Avoided wide-FP16 overflow during unfused ConvRot INT8 input preparation using FP32
  rotated scratch, reduced intermediate overflow in `rotate_groups_kernel` via
  per-stage `0.5` butterfly scaling, and preserved zero and tiny global scales across
  NVFP4 W4A16 linear and MoE execution.

## [0.8.0rc7] - 2026-11-24

### Added

- Variable-row trellis decoding in `ConvRotInt8Tensor.from_trellis` and
  `copy_from_trellis_` (`row_widths` `uint8 [out]` with 1-D concatenated `bitstreams`),
  exact `bytes_per_block` encoding on `piper_kernels.trellis.TrellisStorage.from_hp`, and
  public `TrellisLayout`, `resolve_block_size`, and `resolve_layout` exports in
  `piper_kernels.trellis`.
- Weight-only W4A16 `F.linear` and `torch.compile` support for `PiperNVFP4Tensor` and
  `ConvRotNVFP4Tensor` (`act_quant_kwargs=None`) on NVIDIA SM75+, Linux/Windows AMD
  `gfx942`, `gfx1100`, `gfx1151`, `gfx1200`, and `gfx1201`, and CPU (ConvRot fallback
  via `reference.linear_w4a16`).
- Native PyTorch FSDP2 (`torch.distributed.fsdp.fully_shard`) support for contiguous
  untransposed 2-D `ConvRotInt8Tensor`, `PiperNVFP4Tensor`, and `ConvRotNVFP4Tensor`
  weights with even `dim=0` sharding, including `set_modules_to_forward_prefetch`,
  `reshard_after_forward`, `MixedPrecisionPolicy`, `CPUOffloadPolicy(pin_memory=True)`,
  2-D FSDP + TP, `device="meta"` + `load_state_dict(..., assign=True)` shard loading,
  zero-copy all-gathers (with automatic block-scale reswizzling for NVFP4 when
  `local_rows % 128 != 0`), and `torch.compile(..., options=compile_options(...))`.
  Validated across CPU/Gloo (all three weight formats) and 2× RX 9070 XT (including
  inner/outer FFN fusion compilation and hybrid TP+SP Attention + FSDP2 FFN blocks;
  multi-GPU NVIDIA SM120 NVFP4 runtime remains unvalidated here).
- `compile_options(attention=True, residual_updates=True)` now folds Q-projected
  NVFP4 and ConvRot NVFP4 sparse Piper attention outputs into exclusive copy-back
  gated residual updates on SM120, eliminating the full-sequence attention-output
  allocation and trailing residual-add pass while preserving bounded chunk
  workspaces across static and dynamic scaling (`-96.0 MiB` at `S=16384` and
  `-384.0 MiB` at `S=65536` peak activation memory with static `D=3072` BF16
  output on RTX 5090, `-3.2%` to `+0.2%` latency).
- Sequence-sharded (`Shard(1)`) ConvRot INT8 linears and fused dense
  (`compile_options(attention_output=True)`) or sparse Piper attention blocks now fold
  PyTorch TP+SP collective boundaries automatically, including two-step in-place residual
  add folding when paired with `residual_updates=True`, with balanced peer-exchange
  chunking under a 256 MiB communication scratch cap and a single reused receive buffer.
  Measured faster with lower peak memory across 2× RX 9070 XT dense and sparse attention
  blocks. ConvRot INT8 input preparation also folds across the all-gather when a graph
  uses keyword arguments or omits optional ones.

### Changed

- Accelerated small-batch (`1..16` rows) `ConvRotInt8Tensor` linear projections via
  deterministic INT32 Split-K execution on supported NVIDIA SM8x/SM120 and AMD ROCm
  targets, paired with single-M-tile RDNA4 (`gfx1201`) short-batch schedules that
  preserve `17..32`-row performance (up to `6.5×` faster on tall-narrow `M=1`
  prepared decode projections on RX 9070 XT; NVIDIA `sm80`/`sm86`/`sm89`/`sm120` and
  AMD `gfx942`/`gfx1100`/`gfx1151`/`gfx1200` validated via offline compilation only).
- `piper_kernels.trellis.TrellisStorage.from_hp` now pairs its RMS block-scale seed with
  peak-anchored (`amax`-derived) candidates and unclamped least-squares float scale
  refitting, improving SQNR on outlier-bearing and heterogeneous-variance rows. The
  offline encoder searches each distinct float scale once per block and preserves the
  stored format and size.
- Fused ConvRot INT8 sparse Piper attention validates prepared query metadata once
  across all query windows.
- Updated ConvRot INT8 3D convolution dispatch on NVIDIA SM120 to select full-grid tiles
  and weight descriptors by grid tile count (`channels` 128/256 descriptors, updated
  NVIDIA preparation schedules for 64 and 512 channels) and coalesced the
  contiguous-residual epilogue across targets (`-0.9%` to `-9.4%` across standard
  RTX 5090 catalog cases and `-7.2%` to `-33.2%` on `C=64`, `C=512`, `C=1024`, and
  fused-residual layers; SM8x and RDNA4 verified by offline compilation only).
- Unified ConvRot NVFP4 activation preparation (`dynamic_scale`, `prepare_static`,
  `prepare_static_out`, `prepare_dynamic` with optional `activation_fn`) across
  ordinary, `gelu_tanh`, and `swiglu` inputs, lifting the 49,152-feature limit on
  dense activation preparation and removing the 32 MiB temporary SwiGLU FP32 rotated
  workspace (~3–11% faster GELU FFNs, ~0.3–1.6% faster SwiGLU FFNs, and ~1–7% faster
  high-resolution standalone linears on RTX 5090; direct GGUF weight conversion is
  unchanged).
- Fused 16-bit ConvRot INT8 SwiGLU into the SM120 TMA, SM8x/SM120 async-copy, and RDNA4
  (`gfx1201`) paired up/gate projection epilogues, reducing ConvRot INT8 SwiGLU FFN
  workspace (~40% on RTX 5090; `-88` to `-204 MiB` peak VRAM on RX 9070 XT) and
  preserving the unfused fallback for FP32, unaligned, non-SM8x/SM120/gfx1201, and
  distinct-input-scale paths (improving end-to-end SwiGLU FFN latency by ~3–7% on
  RTX 5090 and `-1.0%` to `-5.1%` on RX 9070 XT; SM8x async-copy fused SwiGLU is verified
  spill-free on `sm_80`/`sm_86`/`sm_89`/`sm_120` and via RTX 5090 proxy runs pending
  on-device SM8x speed tuning). Fused SwiGLU epilogues round the activated intermediate to
  the 16-bit logical dtype before down-projection preparation (matching eager 16-bit
  SwiGLU).
- Unified FFN chunk sizing (`default_chunk_rows` in `piper_kernels.fusions.ffn`) across both
  `swiglu` and `gelu_tanh` under shared workspace caps (`512 MiB` for ConvRot INT8 and
  `256 MiB` for NVFP4/ConvRot NVFP4, accounting for activation projection width and shared
  NVFP4 source/activated storage, with fixed `128`-row granularity and `DEFAULT_CHUNK_ROWS`
  only for symbolic widths). Dynamic NVFP4 SwiGLU per-chunk `per_tensor_scale` boundaries now
  follow the computed chunk size while static NVFP4 and ConvRot INT8 stay numerically
  equivalent.
- Replaced the `torch.compile` dynamic activation-scale paths in standard NVFP4 linear
  preparation (`piper_kernels.linear.nvfp4.triton.prepare_dynamic` / `dynamic_scale`) and
  FFNs with native Triton amax/quantization kernels (`ffn-video-high-swiglu` `338.7 ms` ->
  `48.6 ms`, `ffn-decoder-high-swiglu` `28.8 ms` -> `2.6 ms` on RTX 5090), and shared one
  preallocated NVFP4 activation-preparation workspace across chunks (`ffn-video-high-gelu`
  scratch `~615 MiB` -> `473 MiB`).
- **Breaking:** Unified all post-grad and pre-grad Inductor rewrites into a single
  phase-ordered compiler pipeline exposed through `piper_kernels.compile_options(options=None, *, linear=True, ffn=False, attention=False, attention_output=False, residual_updates=False, conv3d=False)`
  with feature-flag-hashed FX cache keys, replacing all individual
  `*_compile_options` helpers (`convrot_int8_compile_options`, `nvfp4_compile_options`,
  `convrot_nvfp4_compile_options`, `ffn_compile_options`,
  `convrot_int8_piper_compile_options`, `convrot_int8_sparse_piper_compile_options`,
  `nvfp4_sparse_piper_compile_options`, `residual_updates_compile_options`,
  `convrot_int8_conv3d_compile_options`, and
  `minimax_h3_vae_convrot_int8_compile_options`—retiring the SM120 and RDNA4 H3 VAE
  decoder linear schedule overrides in favor of `piper_kernels.compile_options(...)`).
  The MiniMax-H3 encoder Conv3D helper
  `minimax_h3_vae_convrot_int8_conv3d_compile_options` remains in
  `piper_kernels.specializations.minimax_h3_vae` and enables the shared Conv3D padding
  phase. Combining it with `conv3d=True` now runs padding fusion once.
  NVFP4 / ConvRot NVFP4 sparse-Piper attention fusion now also matches semantic linears
  (such as cross-attention query projections or `linear=False`).
  Compiling mixed-format linears now normalizes projection views and shares input
  casts in one pass each across all active formats.
- **Breaking:** Consolidated all format- and activation-specific FFN fusion packages
  under `piper_kernels.fusions` into `piper_kernels.fusions.ffn`, covering ConvRot INT8,
  NVFP4, and ConvRot NVFP4 SwiGLU and `tanh`-GELU FFNs (including indexed gated updates
  and in-place residual adds), and removed the legacy
  `{convrot_int8,nvfp4,convrot_nvfp4}_{gelu,swiglu}_ffn` subpackages.
- **Breaking:** `piper_kernels.fusions.nvfp4_sparse_piper` now folds both plain NVFP4 and
  ConvRot NVFP4 sparse-Piper attention blocks, and the separate
  `piper_kernels.fusions.convrot_nvfp4_sparse_piper` package has been removed.
- **Breaking:** Require Python 3.14+, PyTorch 2.15+, and Triton 3.9+ across all
  platforms, dropping Python 3.13, PyTorch 2.14, and Triton 3.8 support.
- **Breaking (numerical):** `piper_attention` (and dense ConvRot INT8 Piper attention
  fusions) now center keys and values independently per `1024`-token KV chunk
  (`K1024 + V1024`) for both non-causal and causal attention instead of sequence-wide
  reductions. Outputs differ from prior releases, so callers should revalidate end-to-end
  quality.
- **Breaking (numerical):** `SparsePiperAttention` / `sparse_piper_attention` and
  sparse-Piper compiler fusions now center keys and values independently per `64`-token
  tile (`K64 + V64`) instead of using sequence-wide global mean reductions. Numerical
  outputs differ across all keep ratios (including full keep), so callers should
  revalidate end-to-end quality.
- Improved RX 9070 XT (RDNA4) execution speed across ConvRot INT8 linears, FFNs, Conv3D,
  dense/sparse Piper attention, standalone `SparsePiperAttention`
  preparation/routing/scoring/coarse residuals, and RDNA4 Gluon fused ConvRot INT8
  dense and sparse Q/K/V projections, and reduced peak VRAM on RDNA4 chunked dense and
  sparse attention-output pipelines via single-stream single-slot execution (with minor
  FP32 differences within `1e-6` / INT8 tolerances and a one-time ROCm Triton kernel
  recompile).
- Replaced standalone RDNA4 Triton operand preparation for `SparsePiperAttention` (Q/K/V)
  and dense `piper_attention` (Q) with vectorized 8-warp Gluon kernels using coalesced
  128-bit loads and wave32 lane-swizzled signed Hadamard rotations. Measured 1.63-2.15x
  faster standalone `SparsePiperAttention` operand preparation and 1.20-1.24x faster
  dense `piper_attention` query preparation on RX 9070 XT across BF16 and FP16 sequence
  configurations (with minor 1-LSB INT8 rounding differences on sparse keys).
- Improved RTX 5090 (SM120) execution speed and reduced scratch memory across sparse Piper
  routing/attention, D128 Q/K/V projections, and large ConvRot INT8 linear, FFN, and
  fused residual projections (with minor rounding differences within INT8 tolerances).

### Fixed

- Preserved autograd gradients and compact sequence support below 64 tokens for native GPU
  `sparse_piper_coarse_residual` and `sequence_block_summaries` (`D64`/`D128`) calls.
- Made runtime float-scalar validation (`scale`, `coarse_scale`, `norm_epsilon`,
  `softmax_scale`, and quantized weight update coefficients) safe for `SymFloat` inputs
  under `torch.compile(..., dynamic=True)` and automatic-dynamic compilation.
- Coalesced identical input dtype casts (such as `torch.autocast` conversions) across
  ConvRot INT8, NVFP4, and ConvRot NVFP4 semantic linears so mixed-precision autocast
  graphs still share input preparation and fold SwiGLU/QKV fusions.

## [0.8.0rc6] - 2026-11-12

### Added

- A 2-D `ConvRotInt8Tensor` works as an `nn.Embedding` or `F.embedding` table. A lookup
  selects the requested rows' INT8 values and scales and dequantizes only those rows, so
  a ConvRot INT8 token embedding no longer needs a wrapper module, whether it comes from
  a ConvRot checkpoint or is decoded from GGUF or trellis storage. Lookups previously
  raised `NotImplementedError`. `max_norm` renormalization and transposed weights remain
  unsupported.

## [0.8.0rc5] - 2026-11-09

### Added

- The ConvRot INT8 dense-Piper fusion (`convrot_int8_piper_compile_options`) now applies
  on NVIDIA SM89, as on SM120 and RDNA4. On an RTX 4070 Ti SUPER with Triton 3.9, the
  compiled H3 attention block runs 1.01-1.14x faster than without the fusion at 16K-100K
  tokens and needs 56-57% less peak memory. At 1K-8K tokens its attention error against
  FP64 is 3-6% lower than without it.
- Sparse Piper attention and the ConvRot INT8 sparse-Piper fusion run natively on NVIDIA
  SM80, SM86, and SM87 with SM89's `cp.async` kernels and launch choices. Sparse attention
  previously ran the portable quantized reference on these GPUs, and the fusion did not
  apply. These schedules were measured on SM89 only.

### Changed

- On NVIDIA SM120, the ConvRot INT8 dense- and sparse-Piper fusions project D128 Q/K/V
  heads with the Gluon kernels that SM89 uses, when the input width is a multiple of 64,
  the rotary width a multiple of 32, and operands are 16-byte aligned. Other shapes keep
  SM120's Triton kernels. On an RTX 5090 at 1K-32K tokens, dense Q/K/V projections run
  1.15-1.42x faster; sparse Q runs 1.3-1.4x faster, V 1.0-1.3x, and K between 5% slower
  and 1.2x faster. The compiled attention blocks of the benchmark suite's cases (Q/K/V
  projections, attention, and the output projection) run 1.02-1.07x faster for dense
  video and image attention at 2.8K-110K tokens, and 1.02-1.10x faster for sparse video
  attention at 20K-110K tokens. INT8 codes can differ by one at rounding boundaries,
  which changes those blocks' output by 0.3-0.4% relative L2.
- On NVIDIA SM89, the sparse-Piper fusion's full Q/K projection tiles use the same
  narrower operand slices as its masked tiles, so every target shares one kernel. Those
  tiles run up to 2.3% slower, an estimated 0.1-0.6% of the compiled attention block;
  outputs are unchanged.

### Fixed

- On NVIDIA SM89, the ConvRot INT8 sparse-Piper fusion's Q/K/V projections no longer spill
  registers inside their K loop on masked tiles: a sequence's partial last tile, and every
  tile when `block_lengths` is passed. On an RTX 4070 Ti SUPER at 32K tokens with 56 D128
  heads and `block_lengths`, V runs 1.4x faster, and Q 1.08x faster with mean routing,
  which Triton 3.9 had made 9% slower than Triton 3.8; Q with min-max routing is 1.3%
  slower. Without `block_lengths`, Q and K are unchanged and V is 1-2% faster. V block
  means, and Q mean-routing summaries from masked tiles, differ by FP32 summation
  rounding; INT8 codes and scales are unchanged.

## [0.8.0rc4] - 2026-11-08

### Changed

- Breaking: `SparsePiperAttention` takes `sparse_key_blocks=n` again, as in 0.8.0rc2.
  `key_layout`, `SparsePiperKeyLayout`, `SparsePiperKeyRegion`, and
  `resolve_keep_blocks()` from 0.8.0rc3 are removed. The first `n` complete K64 blocks
  share each head's keep budget, and later keys, including a compact partial final
  block, are attended densely. Replace a layout of `SparsePiperKeyRegion(n)` and a
  dense remainder with `sparse_key_blocks=n`; layouts with several sparse regions have
  no equivalent. `resolve_head_keep_blocks(n)` returns per-head budgets, and forced
  tile IDs lie in `[0, n)`. A changed `sparse_key_blocks` integer can recompile a
  compiled graph unless it comes from a dynamic tensor shape. Fused coarse branches
  whose scope covers the sparse prefix, but not every key block, fuse again.
- Sparse attention rounds keep budgets once per ratio profile and prefix size instead
  of on every call. With 56 heads on an RTX 5090, this removes about 10 µs of host work
  per call; kernel time is unchanged.

## [0.8.0rc3] - 2026-11-07

### Changed

- Breaking: `SparsePiperAttention` partitions keys with a required
  `key_layout=SparsePiperKeyLayout(...)` of ordered `SparsePiperKeyRegion` values
  instead of `sparse_key_blocks`. Each sparse region keeps its own per-head budget,
  so several videos no longer compete for one pooled budget; dense regions may sit
  between them, within one softmax. Replace `sparse_key_blocks=n` with a layout of
  `SparsePiperKeyRegion(n)` followed, when blocks remain, by a dense region over the
  rest of the sequence's `sequence_length // 64` complete blocks; it attends the same
  keys. `resolve_keep_blocks(layout)` replaces
  `resolve_head_keep_blocks()` and returns per-region budgets. Construct layouts
  outside compiled forwards: changing a layout, including its block count, reuses
  the compiled graph, where a changed `sparse_key_blocks` integer could recompile.
  Forced tile IDs are absolute block indices in `[0, layout.num_blocks)`. ConvRot
  INT8, NVFP4, and ConvRot NVFP4 projection/output fusions accept any layout; a
  coarse branch now fuses only when its scope covers every complete key block, as
  the default scope does.

- Breaking: `piper_kernels.fusions.residual_updates.triton` is removed. Its residual-add
  epilogue (`ResidualAdd`, `ReusableUpdate`, `apply_residual_add`, and
  `validate_residual_add`) is now internal, and `ResidualAddLayout` is gone. Built-in
  operators and `residual_updates_compile_options()` are unchanged.

- On NVIDIA SM120, fused FP16/BF16 ConvRot INT8 dense/sparse attention output
  projections and GELU/SwiGLU FFN down projections add gated residuals in the GEMM
  epilogue, including the FFN case with a previously computed gated update. This avoids
  materializing the projection and launching a separate residual kernel, while
  preserving the projection's logical-dtype rounding before FP32 residual
  arithmetic. On an RTX 5090 in BF16, the attention output-projection step ran
  15–26% faster and the FFN residual operators 1.5–8% faster at the benchmark
  catalog's video, image, and decoder shapes. FP32 outputs and other backends retain
  their materialized projection and separate residual add.

- `residual_updates_compile_options()` now rewrites each gated sum
  `base + gate[indices] * update`, with `gate` rows selected per input row, that
  builds a copy-back block's result from its input on a device Triton supports,
  whatever produced the update. It previously required a ConvRot INT8 SwiGLU FFN
  update, with the attention update before it. Blocks with another FFN fusion, more
  than two updates, or no fused FFN now add their updates into the input in place;
  blocks on other devices, or whose gates broadcast across rows, are unchanged. An
  output of any FFN fusion (ConvRot INT8, NVFP4, or ConvRot NVFP4; SwiGLU or GELU)
  is computed inside its add, as a fused ConvRot INT8 Piper attention output already
  was; the NVFP4 and ConvRot NVFP4 cases are not yet validated on NVIDIA hardware.
  The rewrite now runs ahead of every other post-grad pass, so the helper can be
  applied before or after the fusion helpers. Blocks it rewrote before compute the
  same results.
- A fused dense ConvRot INT8 Piper attention computed inside a residual add runs in two
  head slices, one after another, when its query and K/V head counts are even and half
  the output projection's input is a whole number of ConvRot groups. Only half the
  attention's K and V then exist at a time: with 104k tokens and 56 heads, its peak extra
  memory falls from 2.13 to 1.18 GiB at the same speed. Results differ slightly, because
  each slice quantizes its own share of the output projection's input and the residual
  rounds once per slice.
- A fused ConvRot INT8 sparse Piper attention computed inside a residual add also runs in
  two head slices, when its query and K/V head counts are even, half the output
  projection's input is a whole number of ConvRot groups, and its coarse gate, if any, is
  a ConvRot INT8 projection of the attention's input. Each head keeps the blocks it keeps
  unsliced. With 104k tokens and 56 heads on an RX 9070 XT, its peak extra memory falls
  from 2.17 to 1.09 GiB, and it runs 1.4% slower. Results differ slightly, as with dense
  head slices.

### Fixed

- Inductor's FX graph cache no longer reuses a graph that an earlier Piper Kernels
  source compiled. Each compiler pass's cache key now hashes the whole package, so a
  change to any module, such as the accelerator targets that decide whether a fusion
  applies, invalidates cached graphs. Keys previously covered only a hand-listed subset.

## [0.8.0rc2] - 2026-11-05

### Added

- `residual_updates_compile_options()` in `piper_kernels.fusions.residual_updates`
  lets a compiled block that copies its result back into its input
  (`hidden.copy_(block(hidden, ...))`) add its gated updates into that input.
  A gated ConvRot INT8 SwiGLU FFN update and the attention update before it no
  longer allocate the block's new output buffer, and a fused ConvRot INT8 Piper
  output, dense or sparse with fused Q projection, also drops its full-size output.
  If the block still reads its input's original values after an update, Inductor
  copies the input first instead. Other graphs are unchanged. Results can differ
  slightly because each update rounds the residual. The returned options also
  disable Inductor buffer reuse.

### Changed

- The indexed gated-update epilogue moved from `piper_kernels.fusions.ffn.triton` to
  `piper_kernels.fusions.residual_updates.triton` and is named for what it does.
  `IndexedGatedUpdates` is now `ResidualAdd`: it adds one gated projection (`gate`) to
  `base` and, with an optional `ReusableUpdate`, also adds that computed update and
  stores the sum over it. This replaces the fixed `reusable_update`, `update_gate`, and
  `ffn_gate` fields. `IndexedGatedUpdateLayout` is now `ResidualAddLayout`, and
  `apply_indexed_gated_updates` and `validate_indexed_gated_updates` are now
  `apply_residual_add` and `validate_residual_add`. Built-in operators are unchanged.

## [0.8.0rc1] - 2026-11-04

### Added

- Trellis-coded weights store a ConvRot INT8 linear weight at 3 to 6 bits per
  weight. `piper_kernels.trellis.TrellisStorage.from_hp` rotates and encodes a
  weight at a chosen rate per tensor, counting each block's FP8 scale; it requires
  an NVIDIA CUDA GPU and runs at about 45 M weights/s at 4.5 bits per weight on an
  RTX 5090. `ConvRotInt8Tensor.from_trellis` and `copy_from_trellis_` decode the
  storage into ConvRot INT8, so execution is unchanged. Decoding needs a supported
  Triton accelerator and is exact across CUDA and ROCm; it was validated on NVIDIA
  hardware only.

### Changed

- On Windows, the `triton` extra now requires PyTorch 2.15 and selects its matching
  Triton 3.9 through `triton-windows`. A Triton 3.8 build does not match PyTorch 2.15's
  compiler. Linux still supports PyTorch 2.14.

### Fixed

- Long-sequence attention centering bounds each FP32 mean-reduction tile to
  avoid register spills and excessive CUDA memory use. Reduction scheduling
  can change last-bit FP32 rounding; attention algorithms and APIs are unchanged.

- PyTorch 2.15 with Triton 3.9 no longer fails to compile NVFP4 kernels or the
  NVIDIA SM120 sparse Piper attention kernel. FP16 sparse Piper output fusions
  also apply again under PyTorch 2.15 instead of silently running unfused.
  Behavior on PyTorch 2.14 with Triton 3.8 is unchanged.
- Compiled ConvRot INT8 `add_` no longer fails on PyTorch 2.14 with a
  `rounding_seed` type error; existing calls remain valid. If an earlier compile
  failed this way, clear the TorchInductor cache, which can retain the failing call.
- SageAttention2++ on NVIDIA SM120 avoids the slowdown of up to 36% with Triton
  3.9. SM89 causal schedules receive the same fix, but its timing was validated
  only on SM120. On SM120, Triton 3.8 timings change by between 1% slower and
  4% faster.
- Piper attention on AMD RDNA4 avoids the slowdown with Triton 3.9 of 12–17% for
  dense and about 3% for sparse attention. On RX 9070 XT, dense attention now
  stays within about 2% (head dimension 128) to 4% (64) of Triton 3.8 and sparse
  attention within about 1%. ConvRot INT8 linear and FFN remain 2–5% slower with
  Triton 3.9. Behavior with Triton 3.8 is unchanged.

## [0.7.10] - 2026-10-31

### Added

- Experimental caller-forced tiles in `SparsePiperAttention`, included within
  each head's existing keep budget. Per-query ID lists and counts can change at
  fixed tensor shapes without recompiling, including compatible ConvRot INT8,
  NVFP4, and ConvRot NVFP4 projection/output fusions.
- `SparsePiperAttention.resolve_head_keep_blocks` reports per-head physical
  budgets without device access, so callers can determine valid force counts.

### Changed

- ConvRot INT8 LoRA merges on NVIDIA SM80+ and HIP fuse rotation, multiplication,
  merging, and packing in tiles using one shared conservative schedule,
  retaining only tile maxima and row scales instead of a dense update.
  Other supported Triton GPUs use bounded 32 MiB product batches with a shared
  row-update schedule. Both preserve in-place storage, autocast, and seeded
  rounding, and snapshot aliased factors before mutation.

## [0.7.9] - 2026-10-30

### Added

- ConvRot INT8, NVFP4, and ConvRot NVFP4 `add_` accept an optional `beta`
  coefficient, computing `beta * weight + alpha * update` with one final
  requantization. The default `beta=1` preserves ordinary addition; CPU and
  accelerator paths retain packed storage, calibration, and seeded rounding.

### Changed

- Sparse Piper attention writes INT8 V directly in the selected backend's storage
  format, removing AMD's extra V copy and repacking pass. Prepared contexts bind
  backend state once, including NVIDIA K/V descriptors, for reuse across query
  windows. Quantization and attention semantics are unchanged.
- Weight-update `alpha` and `beta` annotations consistently use `float`, which
  also accepts integer arguments. Shared boundary validation still rejects
  complex, `None`, and non-finite coefficients before mutating storage.

## [0.7.8] - 2026-10-24

### Fixed

- H3 VAE ConvRot INT8 encoder compilation retains framewise GroupNorm/SiLU,
  padding, and residual fusions with symbolic activation shapes, preserving the
  static fused numerical path while reusing graphs across compatible sizes and
  tile-view strides. Shared Conv3D padding fusion also supports symbolic shapes.

- Changing sparse attention keep ratios reuses compiled graphs instead of creating
  a specialization for each profile and exhausting Dynamo's recompilation limit.
  ConvRot INT8, NVFP4, and ConvRot NVFP4 sparse projection/output fusions retain
  their existing numerical paths and bounded workspaces. Automatic CUDA graph
  capture excludes runtime-profile operations to avoid replaying stale ratios;
  without graph partitioning, the containing compiled graph is excluded. Explicit
  capture with a fixed profile remains supported.

## [0.7.7] - 2026-10-23

### Fixed

- Sage INT8 Q/K quantization and ConvRot INT8 prepared-input means use 64-bit
  address arithmetic before multiplying row, head, and batch indices by strides.
  Large tensors could otherwise overflow signed 32-bit offsets and cause illegal
  memory accesses or corrupt results.

## [0.7.6] - 2026-10-21

### Added

- Standard `F.conv3d` and `nn.Conv3d` dispatch for ConvRot INT8 3×3×3 weights,
  with PyTorch stride/padding geometry and no implicit causal padding. Shared
  kernels accept explicit padding; the existing causal APIs preserve their
  behavior. Optional `convrot_int8_conv3d_compile_options` folds explicit padding,
  and H3 compiler options retain normalization/SiLU/residual fusion around original
  convolution modules. Convolution bias now also accepts FP32.

- Native NVIDIA SM89 (Ada) sparse Piper attention, using asynchronous operand copies and
  the shared NVIDIA recurrence. D64 and D128 support ragged/padded inputs, GQA/MQA, dense
  suffixes, and coarse residuals. SM89 reuses the shared operand preparation and routing.
- Native NVIDIA SM8x (SM80, SM86, SM87, SM89) ConvRot INT8 Conv3D, which previously used the
  FP32 portable reference. SM8x runs the shared Triton kernels with its own tiles, since
  SM120's spill registers there. On an RTX 4070 Ti SUPER, one MiniMax-H3 encoder tile's 29
  convolutions take 49.6 ms (reference 721 ms, cuDNN FP16 182 ms), bitwise equal to SM120 tiles.
- ConvRot INT8 sparse-Piper fusion (`convrot_int8_sparse_piper_compile_options`) on NVIDIA
  SM89, matching the native SM89 sparse Piper attention. D128 heads use Gluon Q/K/V
  projections that share the SM8x ConvRot INT8 GEMM's pipeline and apply RMSNorm, RoPE, and
  the signed Hadamard in registers. On an RTX 4070 Ti SUPER, Q and V reach 268-276 and 267-294
  TOPS at 2K-100K tokens, 1.25-1.32x the shared Triton kernels, within one INT8 code of them.
  K, which stores BF16 rows for the shared centered encoder, reaches 216-236 TOPS including
  that encoder, 1.14-1.23x. Other shapes and unaligned operands use the Triton kernels with SM89 tiles. The compiled
  H3 attention block (Q/K/V projections, 25%-keep routing and attention, and the output
  projection) runs 1.04-1.20x faster than without the fusion at 8K-100K tokens and needs
  28-58% less peak memory. SM120's compiled kernels are unchanged.

### Changed

- NVFP4 static activation preparation initializes scale padding and copies the global
  scale in its quantization kernel. Disabling dynamic scaling with no activation-scale
  tensor declares unit scaling, allowing compiled QKV and FFN projections to share
  quantization after independent weight transfers. Identical input autocasts used
  only by NVFP4 linears are coalesced before preparation sharing. Ordinary and ConvRot
  FFNs and sparse-attention output projections accept the same unit-scale metadata.
- NVFP4 activation preparation, portable weight construction, and weight updates
  retain E4M3 subnormal block scales, matching FlashInfer's scale handling instead
  of clamping to `1/64`. Blocks whose scales underflow reconstruct to zero, and
  all-zero dynamic activations remain finite. This changes quantized outputs for
  small blocks, including checkpoints with unit global activation scales.
- Tests run directly through pytest, using Triton and Inductor's persistent compiler
  caches and honoring their environment overrides. The test cache supervisor and
  its automatic cleanup are removed. Pytest uses work stealing to balance work
  across its bounded worker pool.
- Shared ConvRot projection plans live in `_plan.py`. NVIDIA sparse projections use one
  dispatcher and flat plans selected from target, operation, and operand metadata. Dense
  and sparse projection settings live in policy modules.
- Operator benchmarks use a [shared runner](benchmarks/benchmark.py) and versioned
  workload catalog across accelerators, with common complete-call timings, numerical checks, and explicit
  unsupported/OOM outcomes. Six superseded runners are removed; focused diagnostics
  and offline tuners can select the same cases.
- Execution-plan and schedule types follow shared naming and module ownership conventions.
  Attention and AMD INT8 linear plan types live in `_plan.py`; sparse Piper uses a named
  `AttentionSchedule`. Benchmark records distinguish `execution_plan` from `schedule`.
- ConvRot INT8 benchmarks share CUDA/ROCm linear and Conv3D runners, production policy
  selection, and device timing records. Linear phase measurements use `--phases`; sparse
  QKV projection shares the timing and JSON/JSONL reporting helpers.
- RDNA4 D128 sparse Piper uses WGP scheduling and prioritizes matrix stages in the
  stock Gluon kernel, preserving dynamic-length reuse and numerical operations.
- RDNA4 D128 min/max routing uses tiled FP32 scoring for standalone query chunks as well
  as fused projection windows, avoiding a second global score matrix for larger chunks.
- SM8x NVIDIA GPUs (SM80, SM86, SM87, SM89) now select ConvRot INT8 GEMM tiles from the row
  count and output width, using thresholds measured on SM89. Previously these GPUs used the
  fixed 128x256 tile for every shape, which spills registers on SM8x. Short and narrow
  projections use 64-column Triton tiles. Wider projections run a new NVIDIA Gluon GEMM that
  follows the CUTLASS SM80 INT8 schedule, with 128x128 tiles up to 1,024 output columns and
  256x128 tiles beyond. A layer compiles at most three GEMMs as its row count changes. On an RTX
  4070 Ti SUPER, whole linears including preparation run MiniMax H3 transformer blocks at
  8K-131K rows at 279-283 effective TOPS, 5.4-5.5x faster than before and 3.1x faster than BF16
  cuBLAS. The H3 VAE linears run 4.9-5.1x faster, and short-M projections 5-22x faster. GEMM
  outputs are bitwise identical to the previous schedule. SM8x prepares rows of at most 1,024
  columns with one warp: plain inputs keep identical bits, and GELU/SwiGLU codes may differ from
  other NVIDIA targets by one INT8 code. SM120 and AMD schedules and compiled code are
  unchanged.
  NVIDIA policy, dispatch, and implementation launchers are separated; one plan type names
  the kernel, grouping, row specialization, and bias rounding explicitly. The async-copy
  kernel is also covered on SM120. The tuner supports explicit implementation/grouping axes
  and 256-row tiles, reporting unsupported combinations without aborting valid candidates.
- Dense Piper attention on SM89 runs a new Gluon kernel that stages Q/K/V tiles through
  `cp.async` and keeps dense Piper's per-token scales and K64 recurrence. On an RTX 4070 Ti
  SUPER at 16K tokens and 16 heads, whole calls take 5.9/11.0/3.2/5.9 ms instead of
  10.4/25.6/8.7/17.3 ms (D64/D128 non-causal, D64/D128 causal). Error against exact FP64
  attention changes by at most 1.4% of its previous value. Query windows and strided outputs
  keep the Triton kernel's contract.
- SM89 dense Piper compiles fewer kernel specializations than SM120 for the same workload
  (52 vs 86 on a mixed workload; SM89 previously compiled 86): ragged query and key lengths
  reuse one kernel, and Q/K/V quantization no longer specializes on length-dependent strides.
  SM120 kernels are unchanged.
- `benchmarks/tune_piper_attention.py` gains `--attention-kernel` to compare the
  Triton and Gluon async-copy implementations.

### Fixed

- Sparse query projection windows intersect their end with valid-prefix block lengths.
  Partial final blocks keep neutral padding, zero unused Q32 scales, and routing summaries
  limited to the requested rows.
- Quantized weights convert and view under `torch.inference_mode()` as they do under
  `torch.no_grad()`. Inference mode skips the autograd dispatch that decomposes composite ops
  such as `Tensor.to`, so `to`, `half`, `type_as`, and `reshape` raised `NotImplementedError`.
  An autocast linear in an inference-mode region therefore failed for ConvRot INT8, ConvRot
  NVFP4, and Piper NVFP4 weights, even when the weight already had the autocast dtype. In
  inference mode, an unindexed same-device `to("cuda")` also copied the weight, and
  `non_blocking` device moves raised `AssertionError`. Views of a weight created outside
  inference mode (`t`, `transpose`, `view`, `detach`, `as_strided`, `nn.Parameter`, and
  `x @ w.t()`) raised `Cannot set version_counter for inference tensor` inside it, eager and
  compiled.

## [0.7.6rc1] - 2026-09-25

### Changed

- Allow native Windows HIP dispatch for AMD dense Piper attention, ConvRot INT8 linear
  and Conv3D, and ConvRot INT8 sparse-attention fusions using `triton-windows`. Existing
  architecture limits remain unchanged. The ROCm hardware regression runner now accepts
  Windows; on-device correctness and performance coverage is still Linux-only.

## [0.7.5] - 2026-09-25

### Changed

- Dense NVIDIA Piper attention handles full query tiles and ragged tails in one launch.
  On SM120, causal D128 attention uses K/V tensor descriptors from 1,024 query tokens.
- Sparse Piper attention on SM120 and RDNA4 shares Q/K quantization with min/max routing
  summaries, limits key summaries to the sparse prefix, and reduces padded preparation
  copies and peak memory.
- ConvRot INT8 combines full and tail matrix tiles in one NVIDIA/AMD launch. SM120 selects
  smaller tiles for short inputs using the output dimensions.
- ConvRot INT8 CPU linears use PyTorch's INT8 matrix multiplication with INT32 accumulation,
  avoiding full INT32 copies of the input and weight before each multiplication.

### Fixed

- Register the NVIDIA mixed-sign INT8 compiler hook before Piper kernels compile, avoiding
  redundant compilation of preparation kernels on the second attention call.

## [0.7.4] - 2026-09-22

### Changed

- Restore the minimum supported PyTorch version to 2.14.

## [0.7.3] - 2026-09-22

### Changed

- Lower the base PyTorch requirement to 2.13 for the production kernels and ROCm
  backends. The experimental native NVIDIA NVFP4 affine path still requires
  PyTorch 2.14 for its upstream concurrent-scaling fix.

## [0.7.2] - 2026-09-20

### Added

- Native Linux RDNA4 (`gfx1200`/`gfx1201`) dense Piper attention, for FP16 and BF16, D64 and
  D128, causal and non-causal attention, ragged and rectangular inputs, and GQA/MQA. ROCm
  previously lowered dense Piper through the slow portable quantized reference, which the
  README recorded as future work. The backend shares the AMD signed-QK and mixed-sign-PV
  WMMA fragments with sparse Piper while keeping dense Piper's per-token V scales and K64
  recurrence. On an RX 9070 XT at the documented MiniMax-H3-shaped B1/H56/D128/BF16
  non-causal workload, 16,384 tokens take 58.5 ms against 111.3 ms for ROCm Flash SDPA, and
  53.6 ms for sparse Piper at full keep.
- Native Linux RDNA4 (`gfx1200`/`gfx1201`) ConvRot INT8 Conv3D, for both plain convolution
  and the fused framewise GroupNorm/SiLU path, using HIP quantization and measured AMD launch
  settings. Against standard ROCm FP16 on an RX 9070 XT, plain Conv3D runs 2.4x to 3.0x
  faster and the GroupNorm/SiLU path 2.6x to 3.3x, across the shapes in the Conv3D README.
  Packed weights, the static activation-scale contract, and the portable fallback are
  unchanged, and the new backend sources are included in the H3 compiler cache keys.
- A ROCm hardware regression suite, `scripts/run_rocm_regressions.py`, plus an opt-in
  `rocm.yml` workflow. The script runs against an existing Linux ROCm environment rather than
  the repository's CUDA-default `uv sync`, and requires the native RDNA4 backends to be
  present before collecting, so a missing GPU or backend fails the run instead of quietly
  reducing it to a skip.
- A repeatable standard-FP16 Conv3D benchmark with correctness and timing measured
  separately, and RDNA4 dense attention benchmarking.
- `piper_kernels.stochastic_quantization` is public. It holds the unbiased rounding that
  quantized weight updates apply, `stochastic_round_to_int` and
  `stochastic_codebook_indices`, plus a `triton` submodule carrying the same rounding for
  callers writing their own kernels: `stochastic_round_to_int`, `random_uniform`, and
  `seed_argument`. These were internal, which left `piper-offload` maintaining its own copy
  of the same primitives; two implementations of one seeded draw cannot be kept in
  agreement by review alone.

### Changed

- Dense Piper attention and ConvRot INT8 Conv3D each split into shared dispatch plus separate
  `_nvidia` and `_amd` backend packages. NVIDIA kernel math and the SM120 launch policy carry
  over unchanged; Conv3D dispatch no longer hardcodes an SM120 capability test and asks the
  backend for a native implementation instead. No public export or signature changed.
- Dense Piper attention treats sequence lengths and exact head counts as runtime metadata and
  specializes only on structural choices: GQA ratio, head dimension, causal mode, launch
  policy, and address width. Head count was a `tl.constexpr`, so each distinct one compiled
  its own kernel.
- Moved `_stochastic_quantization` and `_triton.stochastic_quantization` into that package
  and renamed the Triton draw `_random` to `random_uniform`. Both modules were internal, so
  no supported import path changed.
- A rounding seed is narrowed to its signed 64-bit form exactly once, by
  `stochastic_quantization.signed_seed`. The NVFP4 and ConvRot INT8 update paths each had a
  private copy of that arithmetic, applied before the operator schema, whose `SymInt?` seed
  cannot carry a value at or above `2**63`; the Triton launch helper then applied a third
  copy to the result. The second narrowing was idempotent, so results are unchanged, but it
  left `seed_argument` having to accept a signed value it documents as unsigned. It now
  takes only the seed a caller was given.

### Fixed

- Rounding seeds at or above `2**63` are covered by tests. Every existing case used a small
  seed, so nothing exercised the narrowing that lets one cross the operator schema, and
  removing it failed only on the native backends at runtime.

## [0.7.1] - 2026-09-18

### Fixed

- Fixed the fused sparse-Piper Q/K projection kernels recompiling in every new process. Their
  rsqrt rounding mode was passed as a function-valued compile-time constant, which Triton keys
  by a repr that includes a per-process memory address, so no process could reuse another's
  on-disk cache entries and each wrote new ones. A boolean compile-time flag now selects
  correctly rounded rsqrt, making the cache key stable across processes.

## [0.7.0] - 2026-09-17

### Added

- Added shared-KV grouped-query and multi-query attention to the dense and sparse Piper
  attention cores. Both infer `Hq = groups * Hkv` from tensor shapes without an enable flag, and
  each query head reads its shared K/V head directly. K/V means, quantization, routing summaries,
  and prepared storage keep the KV-head count, while sparse budgets and routes stay per query
  head across mean/minmax routing, dense suffixes, padded blocks, and ragged tails. Projection
  fusions, the coarse-residual API, and SageAttention2++ are outside this change.
- Added bounded standard and ConvRot NVFP4 tanh-GELU FFN execution and compiler folding for
  independently static or dynamic up/down input scales. GELU stays in FP32 through direct NVFP4
  preparation, and a feature-width-aware row policy keeps long-sequence scratch near 512 MiB.
- Added bounded ConvRot INT8 tanh-GELU FFN execution and compiler folding for up/down
  projections, including static and dynamic input scales and indexed gated updates.
- Added a PEP 561 `py.typed` marker so downstream type checkers use the package's inline
  annotations instead of resolving every `piper_kernels` import to `Any`.

### Fixed

- Stopped AMD sparse Piper attention from compiling a separate device kernel for every sequence
  length and sparse route capacity under `torch.compile(dynamic=True)`. Numerical launch metadata
  resolves once and shares the NVIDIA `do_not_specialize` policy; head width, feature modes, and
  query/context address width remain structural specializations.

## [0.7.0rc7] - 2026-09-13

### Added

- Added optional calibrated static input scales to 2-D ConvRot INT8 linears and their
  SwiGLU FFN and sparse-Piper projection fusions. Static preparation uses the stored
  scalar without dynamic row-maximum reductions and preserves scale storage through
  tensor moves, serialization, updates, sharding, and compiler paths.

### Changed

- Documented the low-level validation contract: callers own tensor-content preconditions,
  while kernels retain structural checks and guards required by their numerical algorithms.

## [0.7.0rc6] - 2026-09-11

### Added

- Add static-scale causal ConvRot INT8 Conv3D operators, a thin convolution layer,
  and H3 encoder graph fusion. Shared `ConvRotInt8Tensor` weights support offline
  quantization, FP32 dequantization, and mmap-preserving loading of convolution
  storage and its optional activation scale. FP16 and FP32 activations feed INT8
  preparation directly, including GroupNorm under CUDA autocast; outputs remain FP16.
- Added FP16 and FP32 activation support to sparse Piper attention and its full ConvRot INT8,
  NVFP4, and ConvRot NVFP4 fusions. Attention, coarse gates, and output projections preserve
  the activation dtype; BF16 remains the default for internal operators. ConvRot NVFP4
  preparation, linears, and GGUF loading also accept FP32 logical weights and activations.
- Added weightless Q/K RMSNorm (`weight=None`) to the full ConvRot INT8, NVFP4, and
  ConvRot NVFP4 sparse-Piper fusions. Q and K may independently omit the affine weight;
  normalization and RoPE remain fused in FP32 without allocating unit-weight tensors.
- Added optional FP16/BF16/FP32 Q/K/V projection bias to the full ConvRot INT8 sparse-Piper
  fusion, including centered V/global means and coarse block means. Bias is applied in
  the existing kernels on NVIDIA SM120 and AMD RDNA4.
- Added `shard_quantized_weight` for aligned, owning row and input-channel partitions of
  already quantized ConvRot INT8, NVFP4, and ConvRot NVFP4 weights. CPU/CUDA storage
  slicing preserves quantization metadata and repacks NVFP4 scales without requantizing
  weights, with a documented integration path for standard DTensor parallel plans.
- Enabled the shared ConvRot INT8 SwiGLU FFN on supported Linux ROCm devices, including
  indexed gated updates and compiler folding. Fusion eligibility now uses the INT8 backend
  contract instead of NVIDIA capability checks; RX 9070 XT has on-device validation.
- Enabled direct GGUF-to-ConvRot-INT8 conversion and in-place refills on ROCm through
  the shared fused Triton converter formerly owned by NVIDIA. Wider rows use tiled
  conversion with bounded maxima storage; neither path allocates a dense weight or
  requires a tuned INT8 GEMM target.
- Added `add_` and `addmm_` adapter merges to plain `PiperNVFP4Tensor`, sharing validation,
  rounding, and packed-storage mutation behavior with ConvRot NVFP4.
- Added fused Triton updates for plain and ConvRot NVFP4 on NVIDIA compute capability 10.0+.
  Rotation, dequantization, FP32 matrix-product accumulation, merging, scale selection, and
  stochastic E2M1 packing run in tiles without full-size weight or product intermediates.
  Two-level scaling recomputes tiles after reducing their maxima; stochastic rounding adds no
  per-element workspace. Existing storage identities and activation calibration are preserved.
- Added independent PyTorch-only NVFP4 activation preparation and FP32 affine projection
  references, also used by the ordinary and ConvRot NVFP4 FFN correctness tests.

- Added a modular Linux ROCm backend for base ConvRot INT8 preparation, linear and
  prepared/paired projections, dense and low-rank updates, and compiler preparation sharing.
  RX 9070 XT (`gfx1201`) has on-device validation; `gfx942`, `gfx1100`, `gfx1151`, and
  `gfx1200` have offline compiler coverage only. Unknown AMD architectures use the reference.
  Prepared-input means, specialized attention fusions, attention, and
  NVFP4 remain outside this ROCm integration.

### Changed

- Require PyTorch 2.14 or newer for its NVFP4 GEMM concurrency fix and select matching
  Triton 3.8 on Windows.
- Make Triton compile-time arguments explicit and keep remaining typing workarounds
  scoped to individual expressions for compatibility with Triton 3.8.
- Keep sparse attention's fused coarse-residual epilogue in FP32 until its final BF16
  store. Accumulating paired integer PV products in one INT32 tile removes a temporary
  and eliminates register spills in the aligned SM120 kernel.
- Keep AMD chunked ConvRot INT8 rotations in FP32 until INT8 quantization, removing
  intermediate BF16 casts without changing launch policy. Numerical tests check
  reconstruction accuracy against the FP32 reference instead of identical INT8 codes.
- Removed unused dtype-code arguments from ConvRot kernels and the obsolete INT8
  `triton` and `_policy` re-export modules. Internal callers and benchmarks now import
  the owning backend, kernel, or custom-op module directly.
- Removed intermediate FP16/BF16 rounding from fused ConvRot activation preparation,
  INT8 normalization, GGUF conversion, and NVFP4 weight merges. Arithmetic retains FP32
  values across these stages, preserving compact storage and tensor-core operands where
  they serve performance. References use FP32 arithmetic instead of eager PyTorch rounding;
  quantized codes and scales can change. CUDA INT8 encoding also combines rounding and
  float-to-integer conversion into one instruction.
- Use eight packing warps for selected wide group-16 ConvRot NVFP4 layouts, reducing
  synthetic H3-shape fused FFN latency by approximately 1–4% on RTX 5090 without changing
  outputs, peak tensor allocation, or the fixed 1,536-row FFN chunk size.
- Unified supported eager/compiled NVFP4, ConvRot NVFP4, FFN and sparse-attention affine
  projections. Compatible scale/bias epilogues run inside GEMM; mixed bias retains its precision
  through FP32 accumulation and addition in bounded row workspaces before the final output cast.
  This removes early BF16 rounding and changes results relative to the former TorchAO eager path.
  Mixed-bias workspaces are bounded by 32 MiB or one 128-row scale block; small mixed-bias
  projections can trade latency for the improved precision.
- Shared base INT8 preparation and weight updates independently of tuned matrix support.
  AMD and NVIDIA use the same update launchers; standalone preparation and updates can
  use a generic Triton path or PyTorch fallback without an architecture allowlist.

- Separated base ConvRot INT8 custom-op registration from NVIDIA kernels and launch policy.
  Eager and compiler-emitted operations resolve implementations through the same boundary;
  weight updates, GGUF conversion, and prepared-input means select support independently.
  NVIDIA launch constraints are separate from shared plan values. Existing custom-op names,
  NVIDIA schedules, and portable fallbacks are preserved. Portable INT8 arithmetic is shared
  by accelerator-owned launchers; AMD retains its own preparation and group-8 RDNA4 policy.
- Use the Linux PyTorch distribution's matching CUDA or ROCm Triton instead of pinning a
  competing Linux Triton version in Piper's extra. Windows uses `triton-windows` 3.8.

- Renamed INT8-only fusion packages, compiler helpers, and custom-op prefixes from
  `convrot_swiglu_ffn`, `convrot_sparse_piper`, and `convrot_sage_qk` to their explicit
  `convrot_int8_*` counterparts without compatibility aliases. INT8 benchmark entry points now
  use `benchmark_convrot_int8.py` and `benchmark_convrot_int8_preparation.py`. Shared rotation
  infrastructure and existing ConvRot INT8 linear/NVFP4 APIs are unchanged. Downstream callers
  must update fusion imports, helper names, and direct custom-op references.

- Redesigned ConvRot INT8, NVFP4, and ConvRot NVFP4 SwiGLU FFN fusion around separate
  gate and value projections followed by `silu(gate) * value` and a down projection.
  Compiler matching is architecture-independent and retains bounded workspaces and compatible
  indexed gated updates. Compatible standard/ConvRot NVFP4 source and down projections can mix.
- Replaced the old packed-projection FFN schemas and compiler patterns without backward
  compatibility. Callers must expose separate gate/value linears to use the new fusion;
  ordinary SwiGLU activation preparation remains supported. Removed unused packed-projection
  affine preparation helpers.
- Shared one INT8 GEMM launch between independent gate/value weights without packing or copying
  them. NVFP4 source projections reuse affine GEMMs where bias precision permits, and dynamic
  SwiGLU scale reduction runs as a compiled FP32 operation.

### Fixed

- Prevent concurrent NVFP4 affine projections from sharing a device alpha buffer through
  PyTorch 2.14's upstream fix. Preserve native fused scale/bias epilogues and allow sparse
  attention's gate and output projections to run on separate streams.
- Allow plain NVFP4 SwiGLU FFN compilation in fresh processes without prior ConvRot
  operator registration. Shared projection validation reads the graph operator's schema.
- Preserve batched SwiGLU FFN and sparse-attention projection fusion across DTensor
  boundaries for ConvRot INT8, Piper NVFP4, and ConvRot NVFP4. Shared projection-view
  normalization handles feature-preserving row reshapes, including symbolic leading
  dimensions, while preserving external consumers and local shard boundaries.
- Preserve ConvRot INT8, Piper NVFP4, and ConvRot NVFP4 weight semantics through matrix
  transpose and DTensor `linear`. Transposes share quantized storage and retain rotation and
  packing metadata; `mm`/`addmm` use Piper's local linear implementation in eager and compiled
  execution. Unsupported quantized slicing and transposed updates raise explicitly.
- Return correctly shaped empty outputs for plain and ConvRot NVFP4 linears, including
  static/dynamic activation scales and compiled preparation/projection paths.
- Avoid a second full-size NVFP4 output allocation for scaling/bias, including supported eager
  linears that previously delegated to TorchAO. FP16 projections no longer need a full BF16
  intermediate, and FFN gate/value/down projections share the same mixed-bias behavior.
- Compute NVFP4 projection epilogue offsets in 64 bits before multiplication so outputs larger
  than 2^31 elements do not overflow their indices.
- Honor noncontiguous bias strides in both native NVFP4 GEMM and mixed-bias addition.
- Match NVFP4 FFN projections by their complete operands so shared weights do not conflate
  distinct biases or quantization scales.

## [0.7.0rc5] - 2026-09-04

### Added

- Added FP16, BF16, and FP32 bias support across ConvRot INT8, NVFP4, and ConvRot NVFP4
  semantic linears and compatible SwiGLU and sparse-Piper compiler fusions. Mixed NVFP4 biases
  use the projection epilogue when the backend GEMM cannot fuse them, preserving logical output
  dtype and bounded workspaces.

## [0.7.0rc4] - 2026-09-04

### Fixed

- Made ConvRot INT8, NVFP4, and ConvRot NVFP4 semantic linears honor autocast without changing
  packed weight storage. FP16 NVFP4 execution now retains a BF16 pre-rescale result to avoid
  overflow before applying the global scale.

## [0.7.0rc3] - 2026-09-03

### Added

- Added parser-independent GGUF layout metadata and register decoding for F32, F16, BF16, Q4_0,
  Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, and IQ4_XS. ConvRot
  INT8 and NVFP4 tensors can convert or refill directly from packed GGUF rows; CUDA conversion
  decodes into the existing rotation and terminal quantization kernels without a dense weight
  allocation. Computed NVFP4 global scales use a bounded row-amax pass before packing.

## [0.7.0rc2] - 2026-09-03

### Changed

- Lifetime-chunked compatible Q projections in complete ConvRot INT8, NVFP4, and ConvRot NVFP4
  sparse-attention compiler fusions. The output fusion now projects, routes, attends, and consumes
  one bounded query window at a time instead of retaining full-sequence quantized Q, scale,
  summary, and route storage. Materialized Q remains available as the standalone and fail-closed
  fallback path, and the bounded path composes with mean/minmax routing, valid-front padding,
  sparse query boundaries, coarse residuals, and projected coarse gates.
- Lifetime-chunked learned coarse-gate projections in complete ConvRot INT8, NVFP4, and
  ConvRot NVFP4 sparse-attention compiler fusions. Compatible gates project only the active query
  window into reusable bounded storage instead of materializing the full token/head BF16 tensor.
  Long sequences pipeline the next gate window alongside the current attention launch; existing
  materialized gates remain supported as the reference and fallback path.
- Replaced the pooling-specific Sparse Piper coarse-residual helpers with the routing-selectable
  `sparse_piper_coarse_residual`. The new helper returns an independent gated branch for callers
  to compose with fine attention, while compatible compiler rewrites continue to fuse it.
- Standardized `dequantize(output_dtype=None)` across ConvRot INT8, NVFP4, and ConvRot NVFP4
  tensor wrappers. Callers can request an explicit output dtype while omission preserves each
  wrapper's existing logical-dtype behavior.

## [0.7.0rc1] - 2026-09-02

### Added

- Added exact-shape in-place `add_` updates to ConvRot INT8 and NVFP4 tensors for full-rank
  adapter merges. Dense logical updates are rotated into the packed storage basis and reuse the
  existing seeded requantization paths while preserving wrapper and storage identities.
- Extended standard and ConvRot NVFP4 sparse-Piper projection fusion to valid-front padded K64
  storage and fused coarse residuals. NVFP4 Q/K/V projection epilogues now consume
  `block_lengths`, represented-input means exclude padded rows, and the compiler recognizes every
  padding, coarse-residual, and sparse-query-boundary combination.
- Added an optional `sparse_query_blocks` boundary to Sparse Piper attention. Leading K64 query
  blocks retain routed sparse-prefix attention while the remaining query blocks attend every key
  block densely. The boundary composes with valid-front padding, coarse residuals, ranged launches,
  and bounded ConvRot INT8, NVFP4, and ConvRot NVFP4 output fusion without a per-block mask tensor.
- Extended bounded sparse-attention output projection fusion to valid-front padded K64 storage and
  fused coarse residuals. ConvRot INT8, standard NVFP4, and ConvRot NVFP4 now share ranged
  attention launches that pass `block_lengths`, block-level coarse output, and the token-level
  coarse gate directly into each projection chunk instead of materializing the full BF16
  attention result.
- Added a policy-independent Sparse Piper coarse-attention residual. Caller-provided FP32 block
  scores from mean pooling, min/max pooling, or learned policies attend over padding-aware pooled
  V, expand over physical K64 query blocks, and apply a token-level coarse gate before the
  residual add. The `mean_pool_coarse_residual` and `minmax_pool_coarse_residual` convenience paths
  derive bounded-workspace scores directly from Q/K/V, including valid-front padded block
  summaries. Their optional `coarse_key_blocks` scope can extend beyond the sparse-routing prefix
  and is preserved by the compatible ConvRot INT8 compiler fusion.
- Added high-precision constructors for ordinary and ConvRot NVFP4 weights. They can derive a
  finite global scale in the stored basis, including well-defined all-zero storage, while ConvRot
  owns rotation before quantization.
- Exported the supported ConvRot group sizes for checkpoint producers and policy validation.
- Added opt-in `routing="mean"` block selection to `SparsePiperAttention`, using FP32 Q64/K64 mean
  summaries with the existing per-head budgets and packed UINT16 route layout. Min/max pooling
  remains the default through `routing="minmax"`. Standalone and quantized dispatch, plus
  compatible ConvRot INT8, NVFP4, and ConvRot NVFP4 compiler fusions, preserve the selected routing
  policy.

## [0.6.1] - 2026-09-01

### Added

- Added rotation-aware in-place `addmm_` updates to `ConvRotNVFP4Tensor`. LoRA-style
  updates rotate only the right-hand factor, recompute weight-side NVFP4 scales, and refill
  existing packed storage while preserving activation calibration metadata. Optional seeded
  stochastic E2M1 rounding is reproducible without consuming the process-global RNG.

## [0.6.0] - 2026-09-01

### Added

- Added a bounded-workspace compiler rewrite for compatible static NVFP4 output projections
  following quantized sparse Piper attention on exact SM120. The fused operator pipelines 8,192
  query rows through reusable attention and activation-preparation buffers and writes each
  projection chunk directly to the final output. Dynamic output projections and attention values
  with additional users fail closed to the ordinary graph.
- Added the TorchAO-compatible `ConvRotNVFP4Tensor`, `convrot_nvfp4_linear`, and
  `convrot_nvfp4_compile_options` APIs. Static and exact dynamic activation preparation rotate and
  pack W4A4 input in one pass, while compiled compatible projections share preparation without a
  runtime cache. Group size is explicit serialized tensor metadata and is included in persistent
  compiler-cache keys.
- Added `convrot_nvfp4_swiglu_ffn_compile_options` for compatible ConvRot NVFP4 SwiGLU
  feed-forward graphs on exact SM120. The fused operator shares the format-neutral NVFP4 FFN core,
  prepares projected SwiGLU activations directly, and bounds up/gate, packed activation, and down
  projection workspaces to 1,536 rows.
- Added `convrot_nvfp4_sparse_piper_compile_options` for compatible ConvRot NVFP4 Q/K/V
  projections and static output projections around sparse Piper attention on exact SM120. Dynamic
  Q/K/V projections share one exact activation preparation; Q/K/V encoding reuses the standard
  NVFP4 sparse-Piper kernels, and the output path uses bounded 8,192-row chunks.

### Changed

- Centralized canonical NVFP4 packed-data and swizzled-scale layout helpers, input preparation,
  projection epilogues, SwiGLU FFN execution, and sparse-attention output orchestration so standard
  and ConvRot NVFP4 paths share the same validation and execution machinery.
- Kept fused NVFP4 projection, normalization, RoPE, and sparse-attention preparation in their
  highest available intermediate precision instead of reproducing unobservable lower-precision
  conversion round trips.

## [0.5.0] - 2026-08-31

### Added

- Added the TorchAO-compatible `PiperNVFP4Tensor` wrapper and `nvfp4_compile_options` for exact
  SM120. Compiled `F.linear` calls retain a stable semantic NVFP4 operator, share prepared
  activations across compatible projections, and can fold SwiGLU or tanh-GELU input activations
  into preparation without changing eager TorchAO fallback behavior.
- Added inference-only `nvfp4_sparse_piper_compile_options` folding for compatible BF16 NVFP4
  Q/K/V projections feeding sparse Piper attention on exact SM120. Projection output is consumed
  in double-buffered chunks of at most 4,096 rows by RMSNorm, RoPE, DSA summaries, and Q/K/V
  encoding, avoiding full projected BF16 Q/K/V intermediates.
- Added inference-only `nvfp4_swiglu_ffn_compile_options` folding for compatible BF16 NVFP4
  SwiGLU feed-forward graphs on exact SM120. The fused operator keeps the up-projection input in
  compact prepared NVFP4 storage and bounds the materialized up/gate, activated NVFP4, and down
  projection workspaces to 1,536 rows. It also composes with the shared H3 indexed-gated-update
  epilogue. Static activation scales remain bit-equivalent to the materialized graph; dynamic down
  activation scales are calculated independently per chunk, retaining dense-reference accuracy
  without a second up projection or a full BF16 intermediate.

### Changed

- Optimized dynamic-scale NVFP4 SwiGLU FFNs by compiling unrelated activation layouts
  independently, deriving each chunk scale directly from the raw up projection, and sharing the
  static bounded-workspace packing and affine down-projection path. Dynamic execution retains its
  per-chunk scale semantics without materializing projection epilogues. The default 1,536-row
  chunk improves both throughput and workspace size at the full MiniMax-H3 width.
- Extended ConvRot INT8 fused input preparation to one, two, or three equal power-of-two chunks,
  covering rows through 49,152 features while keeping rotation, activation, and quantization in
  one launch without a global-memory intermediate. Production policy selects the least-padded
  supported layout and retains the split fallback above that bound.
- Separated projection-independent RMSNorm and RoPE from the ConvRot adapter, moved grouped Q/K
  tile encoding into the existing Sage quantization layer shared with dense Piper, and shared the
  sparse-only V encoder with standalone sparse-Piper preparation. Future projection backends can
  compose these pieces without coupling attention to their weight format.

## [0.4.1] - 2026-08-29

### Changed

- Reduced cold compilation for chunked sparse-Piper attention and ConvRot projections by sharing
  one Gluon attention specialization across query-block offsets and deriving grouped matmul row
  counts from the launch grid.

## [0.4.0] - 2026-08-29

### Added

- Added inference-only `convrot_swiglu_ffn_compile_options` folding for compatible packed
  ConvRot SwiGLU feed-forward graphs. The fused operator bounds intermediate storage to 4,096
  rows, shares caller-owned preparation and projection buffers, and can fold the H3-style pair of
  indexed residual gates into one FP32 epilogue that reuses a schema-proven fresh attention-update
  allocation as output. Unsupported layouts and aliasing patterns fail closed to the ordinary
  ConvRot graph.
- Added the standalone `SparsePiperAttention` MVP for pre-tiled BF16 `[B,S,H,128]` self-attention
  on exact SM120. It combines exact FP32 DSA, packed UINT16 per-head routes, logical Q64/K64
  sparsity, physical M64/K128 execution, tile-scaled INT8 V, a pre-rounding FP32 denominator, and
  an optional always-dense K/V suffix in one softmax. The immutable per-head ratio profile and
  current sparse-prefix length resolve temporary per-head counts, offsets, and exact packed capacity
  inside each call. Unsupported devices use a portable quantized reference matching the SM120
  algorithm, while an exact-BF16 sparse oracle remains separate for quality measurement. Every
  supplied row participates in attention. Arbitrary logical sequence lengths use internally padded
  quantized storage and masked final Q/K64 tiles; public padding metadata is unnecessary. Budget
  calibration, spatial packing, and model policy remain Engine responsibilities.
- Added an inference-only compiled rewrite for compatible H3-style ConvRot Q/K/V projections,
  D128 RMSNorm, split-half RoPE, and `sparse_piper_attention` on exact SM120. It shares input
  preparation, emits quantized Q/K/V plus DSA summaries directly, and avoids materializing
  the three BF16 projection outputs. Ragged sequences project directly from logical rows into
  K64-padded attention storage; masked tail reductions exclude padding without Engine-visible
  masks or copies. Reusable projection, RMSNorm, RoPE, and Sage-style Q/K
  quantization primitives live under `piper_kernels.fusions.convrot_sage_qk`; the explicit
  `piper_kernels.fusions.convrot_sparse_piper` integration adds sparse DSA summaries and V
  preparation, and installs its pass before the independent ConvRot compiler pass. Unsupported
  graphs remain on the ordinary public operators. Fused projection, RMSNorm, and RoPE remain
  FP32 through the final INT8 encoding instead of reproducing unobservable BF16 round trips.
- Added a bounded-workspace compiler rewrite for compatible quantized sparse-Piper attention
  followed by a ConvRot output projection on exact SM120. It pipelines 4,096-row query chunks
  through two BF16 attention buffers and one reusable INT8 preparation workspace, writes each
  projection directly into its final output slice, and uses a single-stream fast path when the
  query fits one chunk. Unsupported or shared attention outputs remain on the ordinary operators.

## [0.3.0] - 2026-08-17

### Changed

- Piper Attention and SageAttention2++ now apply a fixed signed, normalized Hadamard transform
  across D64 and D128 Q/K heads before INT8 quantization. Applying the same orthogonal transform
  to Q and centered K preserves their exact dot products before quantization while smoothing
  outliers. On a real BF16 LTX-2.3 D128 attention capture, SageAttention2++ improved from 32.44
  to 33.01 dB global SQNR and from 28.18 to 29.04 dB on the worst head. SM120 D128 uses the
  standalone query quantizer so the transform does not inflate the already register-heavy
  attention recurrence; at the 8K anchor this added 1.8% complete-operator latency and was
  neutral within measurement noise at 32K and 128K. The obsolete fused-query recurrence and
  tuning axis have been removed.

## [0.3.0rc1] - 2026-08-17

### Added

- Quality-gated offline ConvRot INT8 forward-linear execution-plan tuning across dynamic
  preparation and GEMM schedules, with stratified large-shape output validation.
- `convrot_int8_compile_options` for automatically sharing input preparation and folding
  tanh-approximate GELU or packed `[up | gate]` SwiGLU into activated input preparation plus a
  prepared ConvRot linear in compiled inference graphs. This lets the source input die before
  output allocation. The inference-only post-AOT rewrites preserve operation order and use
  explicit graph values and operators instead of an identity-based runtime cache.

### Changed

- The explicit `convrot_int8_linear` now defaults to an ordinary linear and accepts
  `activation_fn="gelu_tanh"` or `"swiglu"` for activation-aware input preparation. Portable
  activation semantics and optimized Triton activation primitives are shared independently of
  the ConvRot backend. The NVIDIA GELU path uses native approximate tanh. Optimized Triton targets
  select fused preparation across every supported ConvRot group size, logical dtype, and row count
  while retaining the 16,384 power-of-two preparation-extent cap; this is measured on exact SM120
  and selected optimistically elsewhere.
- ConvRot tensors and linear operators now live under `piper_kernels.linear.convrot`, mirroring
  the `piper_kernels.attention` package hierarchy. The former `piper_kernels.convrot` import path
  and `ConvRotInt8Tensor.from_packed` compatibility factory have been removed.
- Large-M dense forward-linear tuning guidance now standardizes a BF16, bias-free Cartesian
  matrix over `M=8K/32K`, `N=4K/16K`, and non-power-of-two `K=6144/14336` as model-neutral
  measurement anchors rather than dispatch keys. ConvRot INT8 applies group size 256 to this matrix.
  Its benchmark accepts Cartesian M/N/K axes, and its benchmark and tuner defaults now start from
  the lower-width anchor instead of power-of-two toy dimensions. `M=131073` is reserved for final
  long, ragged, and 64-bit-indexing validation.
- ConvRot INT8 linears use one target- and shape-independent GEMM schedule with
  `128x256x128` tiles, eight warps, fixed `GROUP_M=16` launch ordering, and separate full-M and
  ragged-M-tail launches. Across the full BF16 `M=8K/32K`, `N=4K/16K`, `K=6144/14336` matrix,
  this delivered a 2.20-5.56x complete-operator speedup on exact SM120 over the former generic
  schedule without a quality change and is selected optimistically on other targets; both
  `M=131073` expansion and contraction guards pass the same quality checks.
- SM120 Piper causal attention now traverses its mask-free prefix separately from the masked
  diagonal boundary and launches query blocks in reverse order. D128 uniformly uses split PV,
  with two FP32 accumulators for causal and non-causal attention at every sequence length. The
  scaled-FP16 outer recurrence and its 128K precision boundary have been removed after real
  MiniMax-H3 activations showed strongly layer-dependent quality loss. Non-causal D128 keeps
  uniform M128 tensor-descriptor tiling. All non-causal SM120 shapes derive the V-log bound, so the
  policy has no short-context or square/rectangular metadata boundary. The shared FP32 numerator
  recurrence keeps numerators in UINT8 probability-code units for D64 and D128 in both causal and
  non-causal attention,
  deferring the common normalization to the output epilogue. Aligned rectangular key tiles also
  use mask-free traversal without requiring square attention.
  Production attention plans now start from 128-row query tiles and use explicit target policy for
  the few smaller-tile paths instead of a runtime CTA-count heuristic. Attention tuning guidance
  standardizes H16/H48 and 8K/32K/128K as measurement anchors rather than exact dispatch shapes.
  Piper's never-selected fused Q/K/V preparation candidate has been removed, and its coupled causal
  prefix partition and reverse launch order are now represented by one traversal choice. Causal and
  non-causal key tiles now share one online-softmax recurrence implementation without changing
  generated kernel resources or instructions. Exact SM89 and SM120 execution plans are now
  constructed directly instead of first building and then mostly overwriting a generic plan. The
  measured SM89 non-causal D128 schedule is applied uniformly instead of retaining an 8K policy
  threshold. The ragged-tail launch also derives its block offset at runtime rather than compiling
  a distinct specialization for every query length. The unreachable unsplit-FP16 recurrence,
  scaled-FP16 recurrence, and benchmark-only affine Triton
  attention mode have been removed; unsupported accelerators continue to use the portable
  reference implementation.
- SM120 SageAttention2++ now uses uniform 128-row query tiles, matching the pinned canonical CUDA
  implementation at every sequence length. Grouped-scale tiles now make raw-score reduction
  intrinsic across D64 and D128, eliminating causal and non-causal sequence-length crossovers.
  D64 uses separate query quantization while D128 retains fused Q; K and V use one uniform pair of
  standalone quantizers instead of a neutral role-dispatch specialization. Stock probability
  conversion is uniform across SM120 shapes, and the unused M32 execution-plan specialization has
  been removed; attention tuning uses 2K only as a short-context sanity guard below the
  8K/32K/128K performance anchors. The measured SM89 D128 schedules are likewise applied uniformly
  rather than selected by an 8K query-length threshold.
- Shared Sage-style Q/K reference and Triton preparation now have one implementation across
  Piper Attention and SageAttention2++. Benchmark tooling now verifies the pinned canonical
  SageAttention installation before recording provenance, participates in the standard type and
  formatting checks, and shares common attention-tuner CLI and result-reporting paths.
- Centralized ConvRot INT8 preparation and GEMM launch policy in one flat immutable execution
  plan shared by production, benchmark metadata, and offline tuning, with injectable preparation
  and launch boundaries for development measurements. Supported CUDA SwiGLU dispatch now leaves
  fused-versus-split preparation exclusively to that plan. ConvRot benchmarking and tuning now
  share one reproducible workload, sampled-reference, metadata, and provider-adapter harness;
  benchmark timing, offline tuning, and profiling also share one provider-phase launch contract.
  Benchmark support consumers now import helpers from their owning `lib.*` modules instead of a
  flattened package export surface. Offline tuners also share their common CLI controls, search
  axes, quality gate, result rendering, and record construction, while ConvRot tuning consumes
  legal schedule values directly from production policy. Attention benchmarks and tuners now
  share workload dtype and seed metadata, the SDPA quality reference, legal execution-plan values,
  candidate-budget validation, independently reproducible inputs, fixed-layout metadata, and
  smaller provider-construction orchestration boundaries. Piper Attention and SageAttention2++
  also share their input-validation contract and keep backend-independent execution policy outside
  their Triton launch modules. ConvRot CLIs now represent an absent input activation by omitting
  `--input-activation` rather than accepting a string sentinel.

## [0.2.1] - 2026-08-10

### Added

- Reproducible stochastic INT8 terminal-code selection for ConvRot `addmm_` LoRA merges,
  using deterministic row scales and the same unbiased probability formulation as Piper
  Offload.

## [0.2.0] - 2026-08-10

### Added

- Native Windows Triton setup through the platform-selected `triton-windows` package,
  including dependency/import CI and correct Windows benchmark version reporting.
- Piper Attention forward inference for NVIDIA SM8x and consumer Blackwell SM12x with
  Sage-style INT8 QK, per-key signed-INT8 V scales, FP32 probability multipliers,
  native UINT8 probability MMA, exact affine fallback, non-causal sequence-centered V,
  portable reference, and `torch.compile` support.
- Pure-Triton canonical SageAttention2++ 8+8 forward inference on NVIDIA GPUs with FP8
  tensor cores and FP16 accumulation, including a portable quantized reference,
  explicit `sage_attention_2pp` API, `torch.compile` support, and revision-pinned
  canonical CUDA benchmarks.
- Reusable Triton specialization, resource, PTX/SASS, and profiler-capture tooling for
  development benchmarks, with versioned compiler-report JSON and JSONL output.
- Stock-Triton native `UINT8 x INT8 -> INT32` support on NVIDIA SM8x and consumer
  Blackwell SM12x through a packaged, fail-closed `m16n8k32` MMAv2 compiler extension
  with exactness and generated-code validation.
- Reusable offline kernel-configuration tuning with quality gates, recorded candidate
  failures, deterministic winner selection, and executable Piper Attention and
  SageAttention2++ adapters.
- Explicit opt-in `convrot_linear(..., input_activation="swiglu")` with a portable
  `[up | gate]` reference, exact-SM120 fused preparation, and fake/meta plus
  `torch.compile` support.
- Canonical `ConvRotInt8Tensor.from_quantized(..., logical_dtype=...)` construction while
  retaining the `from_packed(..., dtype=...)` compatibility API.

### Changed

- Lowered the minimum supported Python version from 3.14 to 3.13.
- Centralized Piper Attention specialization and launch policy in an immutable execution plan
  shared by production, benchmark metadata, and quality-gated offline tuning. Triton loop
  pipelining, loop invariant code motion, and causal query-block ordering are explicit tuning
  dimensions while production schedules remain unchanged; in particular, SM89 does not inherit
  SageAttention2++ tuning without Piper-specific measurements.
- Selected packed four-code UINT8 probability conversion for measured SM120 Piper D64
  and non-causal D128 paths, while retaining stock conversion for causal D128.
- Raised the minimum supported PyTorch version from 2.12 to 2.13.
- Tuned the pure-Triton SageAttention2++ path on SM89 with native packed
  FP32-to-E4M3 conversion, 128-row two-stage reverse-order long-causal launches,
  and loop-invariant hoisting with a three-stage loop pipeline for long
  non-causal D128. SM120 keeps its stock fused-V and D128-causal probability
  conversion where local paired benchmarks found packed conversion neutral or slower.
- Consolidated the Piper Attention, SageAttention2++, canonical CUDA, and SDPA
  comparisons into the hardware-aware `benchmarks/benchmark_attention.py` development CLI.
- Standardized implementation packages, benchmark provider IDs, and tuner identifiers on
  `piper_attention` and `sage_attention_2pp`, with both public operators exported directly
  from `piper_kernels`.
- Optimized SageAttention2++ recurrence and causal scheduling across supported GPUs,
  with measured SM120 specializations for fused K/V quantization, fused query
  quantization, and long-sequence raw-score reduction before scaling.
- Reduced ConvRot H4 rotation work through factorized quartets, added 64-bit-safe tensor
  addressing, and fused H256 rotation with rowwise INT8 quantization on measured SM120
  shapes while retaining the split preparation fallback everywhere else.
- Moved the format-neutral ConvRot functional API out of the INT8 storage module and
  separated semantic custom operators from their optional Triton implementations.

### Fixed

- Kept causal Piper Attention V uncentered so sequence-wide mean statistics and per-row
  INT8 rounding cannot make earlier outputs depend on future V rows.
- Honored positional, keyword, and mixed `torch.nn.functional.linear` calls for ConvRot
  weights, including keyword bias instead of silently dropping it.
- Enforced consistent ConvRot linear shape, device, logical-dtype, storage-layout, and
  inference-only contracts across reference, meta, and optimized execution.
- Made synthetic fake-CUDA dispatch independent of physical device availability and
  revalidated canonical storage after tensor-attribute replacement.
- Made zero-width ConvRot weights consistent across quantization, dequantization, ordinary
  and SwiGLU linear calls, in-place updates, CUDA execution, and `torch.compile`.

## [0.1.0] - 2026-08-03

### Added

- Initial ConvRot INT8 tensor, reference implementation, Triton backend, and in-place
  low-rank update support.

[Unreleased]: https://github.com/Boffee/piper-kernels/compare/v0.15.0...HEAD
[0.15.0]: https://github.com/Boffee/piper-kernels/compare/v0.14.2...v0.15.0
[0.14.2]: https://github.com/Boffee/piper-kernels/compare/v0.14.1...v0.14.2
[0.14.1]: https://github.com/Boffee/piper-kernels/compare/v0.14.0...v0.14.1
[0.14.0]: https://github.com/Boffee/piper-kernels/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/Boffee/piper-kernels/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/Boffee/piper-kernels/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/Boffee/piper-kernels/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/Boffee/piper-kernels/compare/v0.10.1...v0.11.0
[0.10.1]: https://github.com/Boffee/piper-kernels/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/Boffee/piper-kernels/compare/v0.10.0rc11...v0.10.0
[0.10.0rc11]: https://github.com/Boffee/piper-kernels/compare/v0.10.0rc10...v0.10.0rc11
[0.10.0rc10]: https://github.com/Boffee/piper-kernels/compare/v0.10.0rc9...v0.10.0rc10
[0.10.0rc9]: https://github.com/Boffee/piper-kernels/compare/v0.10.0rc8...v0.10.0rc9
[0.10.0rc8]: https://github.com/Boffee/piper-kernels/compare/v0.10.0rc7...v0.10.0rc8
[0.10.0rc7]: https://github.com/Boffee/piper-kernels/compare/v0.10.0rc6...v0.10.0rc7
[0.10.0rc6]: https://github.com/Boffee/piper-kernels/compare/v0.10.0rc5...v0.10.0rc6
[0.10.0rc5]: https://github.com/Boffee/piper-kernels/compare/v0.10.0rc4...v0.10.0rc5
[0.10.0rc4]: https://github.com/Boffee/piper-kernels/compare/v0.10.0rc3...v0.10.0rc4
[0.10.0rc3]: https://github.com/Boffee/piper-kernels/compare/v0.10.0rc2...v0.10.0rc3
[0.10.0rc2]: https://github.com/Boffee/piper-kernels/compare/v0.10.0rc1...v0.10.0rc2
[0.10.0rc1]: https://github.com/Boffee/piper-kernels/compare/v0.9.0...v0.10.0rc1
[0.9.0]: https://github.com/Boffee/piper-kernels/compare/v0.9.0rc6...v0.9.0
[0.9.0rc6]: https://github.com/Boffee/piper-kernels/compare/v0.9.0rc5...v0.9.0rc6
[0.9.0rc5]: https://github.com/Boffee/piper-kernels/compare/v0.9.0rc4...v0.9.0rc5
[0.9.0rc4]: https://github.com/Boffee/piper-kernels/compare/v0.9.0rc3...v0.9.0rc4
[0.9.0rc3]: https://github.com/Boffee/piper-kernels/compare/v0.9.0rc2...v0.9.0rc3
[0.9.0rc2]: https://github.com/Boffee/piper-kernels/compare/v0.9.0rc1...v0.9.0rc2
[0.9.0rc1]: https://github.com/Boffee/piper-kernels/compare/v0.8.0rc8...v0.9.0rc1
[0.8.0rc8]: https://github.com/Boffee/piper-kernels/compare/v0.8.0rc7...v0.8.0rc8
[0.8.0rc7]: https://github.com/Boffee/piper-kernels/compare/v0.8.0rc6...v0.8.0rc7
[0.8.0rc6]: https://github.com/Boffee/piper-kernels/compare/v0.8.0rc5...v0.8.0rc6
[0.8.0rc5]: https://github.com/Boffee/piper-kernels/compare/v0.8.0rc4...v0.8.0rc5
[0.8.0rc4]: https://github.com/Boffee/piper-kernels/compare/v0.8.0rc3...v0.8.0rc4
[0.8.0rc3]: https://github.com/Boffee/piper-kernels/compare/v0.8.0rc2...v0.8.0rc3
[0.8.0rc2]: https://github.com/Boffee/piper-kernels/compare/v0.8.0rc1...v0.8.0rc2
[0.8.0rc1]: https://github.com/Boffee/piper-kernels/compare/v0.7.10...v0.8.0rc1
[0.7.10]: https://github.com/Boffee/piper-kernels/compare/v0.7.9...v0.7.10
[0.7.9]: https://github.com/Boffee/piper-kernels/compare/v0.7.8...v0.7.9
[0.7.8]: https://github.com/Boffee/piper-kernels/compare/v0.7.7...v0.7.8
[0.7.7]: https://github.com/Boffee/piper-kernels/compare/v0.7.6...v0.7.7
[0.7.6]: https://github.com/Boffee/piper-kernels/compare/v0.7.6rc1...v0.7.6
[0.7.6rc1]: https://github.com/Boffee/piper-kernels/compare/v0.7.5...v0.7.6rc1
[0.7.5]: https://github.com/Boffee/piper-kernels/compare/v0.7.4...v0.7.5
[0.7.4]: https://github.com/Boffee/piper-kernels/compare/v0.7.3...v0.7.4
[0.7.3]: https://github.com/Boffee/piper-kernels/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/Boffee/piper-kernels/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/Boffee/piper-kernels/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/Boffee/piper-kernels/compare/v0.7.0rc1...v0.7.0
[0.7.0rc7]: https://github.com/Boffee/piper-kernels/compare/v0.7.0rc6...v0.7.0rc7
[0.7.0rc6]: https://github.com/Boffee/piper-kernels/compare/v0.7.0rc5...v0.7.0rc6
[0.7.0rc5]: https://github.com/Boffee/piper-kernels/compare/v0.7.0rc4...v0.7.0rc5
[0.7.0rc4]: https://github.com/Boffee/piper-kernels/compare/v0.7.0rc3...v0.7.0rc4
[0.7.0rc3]: https://github.com/Boffee/piper-kernels/compare/v0.7.0rc2...v0.7.0rc3
[0.7.0rc2]: https://github.com/Boffee/piper-kernels/compare/v0.7.0rc1...v0.7.0rc2
[0.7.0rc1]: https://github.com/Boffee/piper-kernels/compare/v0.6.1...v0.7.0rc1
[0.6.1]: https://github.com/Boffee/piper-kernels/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/Boffee/piper-kernels/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/Boffee/piper-kernels/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/Boffee/piper-kernels/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/Boffee/piper-kernels/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Boffee/piper-kernels/compare/v0.3.0rc1...v0.3.0
[0.3.0rc1]: https://github.com/Boffee/piper-kernels/compare/v0.2.1...v0.3.0rc1
[0.2.1]: https://github.com/Boffee/piper-kernels/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/Boffee/piper-kernels/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Boffee/piper-kernels/releases/tag/v0.1.0
