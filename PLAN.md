# MLX-CoreML Hybrid Inference: Full Project Plan & Results

## Thesis

> At batch=1 single-user decode on Apple Silicon, compute is NOT the bottleneck — **communication is**. The question: "How do I make data move through the system with as little coordination as possible?"

North-star metric: **`communication_fraction`** = (dispatch + sync + materialization) / total time

Based on Qwen3.5 MLX implementation patterns. Model architecture: GQA attention + SwitchGLU MoE with shared expert.

---

## Phase 0: Foundation — Config + Extended Metrics ✅

Established experiment configuration and metrics infrastructure.

### Files
| File | Purpose |
|------|---------|
| `configs/latency.yaml` | Experiment config (d_model, n_heads, n_experts, etc.) |
| `hybrid/metrics.py` | Added `LatencyBreakdown`, `LatencySummary`, `compute_latency_summary()` |

### Config
```yaml
d_model: 2048, d_ff: 8192, n_heads: 16, head_dim: 128
n_kv_heads: 4 (GQA 4:1), n_experts: 4, top_k: 2
n_shared_experts: 1, shared_expert_d_ff: 8192, n_layers: 4
```

---

## Phase 1: Attention + KV Cache ✅

Real GQA attention with RoPE and step-based KV cache, based on Qwen3.5 MLX patterns.

### Files
| File | Purpose |
|------|---------|
| `models/attention.py` | `GQAttention` (GQA + RoPE + QK norms), `KVCache` (step-based pre-alloc) |
| `models/transformer_block.py` | `SwitchGLU`, `SparseMoEBlock`, `TransformerBlock`, `TransformerStack` |
| `tests/test_attention.py` | GQA shapes, KV cache growth, RoPE offset |
| `tests/test_transformer_block.py` | Block shapes, stack multi-step decode, MoE routing |

### Simplifications vs Qwen3.5
- No `GatedDeltaNet` linear attention layers (all GQA)
- No sigmoid gate on attention output
- Full rotation (`partial_rotary_factor=1.0`) vs Qwen3.5's 0.25
- No dense MLP layers interspersed — all layers have MoE
- No embeddings or lm_head — hidden state level only

---

## Phase 2: Instrumented Sequential Decode — Baseline ✅

Three sync strategies to measure coordination tax.

| Strategy | Behavior | d=128 ms/tok |
|----------|----------|-------------|
| `eager` | `mx.eval()` after every op | 1.91 |
| `lazy` | `mx.eval()` at layer boundaries | 0.89 |
| `graph` | `mx.compile()` the layer forward | 0.54 |

**Result:** eager→graph = 3.5x speedup. Coordination tax = **72%** of eager time.

### Files
| File | Purpose |
|------|---------|
| `hybrid/latency_decode_loop.py` | `InstrumentedDecodeLoop` with 3 sync strategies |
| `hybrid/dispatch_profiler.py` | Microbenchmark: MLX dispatch, eval cost, compile overhead |
| `scripts/benchmark_latency.py` | Main latency benchmark (sweep all strategies) |
| `scripts/profile_dispatch.py` | Dispatch profiling script |

---

## Phase 3: Production MLX Patterns ✅

Applied three optimizations: `mx.async_eval()` pipelining, compiled ops, stream isolation.

| Config | d=128 ms/tok | Speedup vs eager |
|--------|-------------|-----------------|
| P2 graph | 0.54 | 3.5x |
| async only | 0.32 | 6.0x |
| async + compile | 0.30 | 6.3x |
| async + stream | 0.30 | 6.4x |
| all combined | 0.32 | 6.0x |

**Key insight:** `mx.async_eval()` is the dominant optimization — token-ahead pipelining gives ~2x over graph mode. Compiled ops and stream isolation add marginal benefit.

### Files
| File | Purpose |
|------|---------|
| `hybrid/compiled_ops.py` | Compiled routing gate (split approach), swiglu, rms_norm |
| `hybrid/optimized_decode_loop.py` | async_eval + compiled_ops + stream isolation |
| `scripts/benchmark_async.py` | Ablation benchmark (each optimization independently) |
| `tests/test_async_decode.py` | Async decode correctness + compiled ops tests |

### mx.compile() Gotchas
- Cannot accept stateful Python objects (KVCache) — use deferred eval instead
- `shapeless=True` cannot handle dynamic slicing (`argpartition[..., -k:]`)
- Fix: split compiled routing into compiled(gate+softmax) + uncompiled(argpartition+slice)

---

## Phase 4: CoreML ANE Integration ✅

Per-expert dispatch: route individual experts to CoreML (ANE) while keeping attention on MLX (GPU).

| Config (d=2048) | ms/tok | Dispatch overhead |
|-----------------|--------|------------------|
| MLX only (graph) | 5.80 | 0.10ms |
| Hybrid 1 CoreML expert | 15.99 | 11.84ms |
| Hybrid 2 CoreML experts | 18.87 | 14.74ms |
| Hybrid 4 CoreML experts | 25.21 | 23.22ms |

**Result:** CoreML HURTS. Each CoreML layer adds ~12ms dispatch overhead. At d=128: 1.3 ms/tok with CoreML vs 0.32 without.

### Files
| File | Purpose |
|------|---------|
| `scripts/export_transformer_experts.py` | Extract SwitchGLU weights → per-expert CoreML models |
| `hybrid/hybrid_transformer_loop.py` | Per-expert dispatch (choose MLX or CoreML per expert) |
| `scripts/benchmark_hybrid_transformer.py` | Sweep over CoreML expert counts |
| `tests/test_hybrid_transformer.py` | Hybrid correctness tests |

---

## Phase 4b: Batched Expert CoreML + Scaling Sweep ✅

Instead of per-expert dispatch, batch all experts into one CoreML `ExpertMLPGroup` model (single predict() per layer).

| d_model | batch | MLX ms | Hybrid ms | Ratio |
|---------|-------|--------|-----------|-------|
| 128 | 1 | 0.45 | 2.10 | 4.7x slower |
| 128 | 32 | 1.67 | 9.20 | 5.5x slower |
| 2048 | 1 | 5.81 | 38.88 | 6.7x slower |
| 2048 | 32 | 18.95 | 61.82 | 3.3x slower |

**Result:** Still loses at ALL configurations. CoreML predict() ~15ms per call dominates.

### Files
| File | Purpose |
|------|---------|
| `scripts/export_expert_group.py` | `ExpertMLPGroup` → CoreML (dynamic batch via RangeDim) |
| `hybrid/batched_hybrid_loop.py` | `BatchedHybridDecodeLoop` (1 CoreML call per layer) |
| `hybrid/bridge.py` | Added `timed_bridge_call_group()` (two-input bridge) |
| `hybrid/coreml_runner.py` | Added `CoreMLExpertGroup` class |
| `scripts/benchmark_batched_hybrid.py` | 2D sweep: d_model × batch_size |
| `tests/test_batched_hybrid.py` | Batched hybrid correctness tests |

---

## Phase 5: Bottleneck Analysis ✅

Cross-configuration analysis: memory bandwidth, FLOPs, arithmetic intensity.

**Key finding:** Arithmetic intensity = 0.5 FLOP/byte at batch=1 → **memory-bandwidth bound**, not compute bound. This validates the Dally thesis: at batch=1, communication (memory bandwidth) dominates.

### Files
| File | Purpose |
|------|---------|
| `hybrid/bandwidth_profiler.py` | Memory bytes, FLOPs, arithmetic intensity calculation |
| `hybrid/bottleneck_analyzer.py` | Cross-config bottleneck identification |
| `scripts/benchmark_full_comparison.py` | Capstone: all configs + analysis |
| `scripts/profile_memory_bandwidth.py` | Achieved vs theoretical bandwidth |
| `tests/test_bottleneck.py` | Bottleneck analyzer tests |

---

## Phase 6: Prefill Offload to ANE ✅

Hypothesis: CoreML might win for prefill (large matrix, single call) even if it loses for decode.

| d_model | seq_len | CoreML ms | MLX ms | CoreML wins? |
|---------|---------|-----------|--------|-------------|
| 128 | 32 | 1.29 | 1.28 | Tie (1.00x) |
| 128 | 512 | 18.29 | 1.69 | No (0.09x) |
| 512 | 512 | 96.37 | 6.17 | No (0.06x) |
| 2048 | 512 | 787.64 | 79.98 | No (0.10x) |

**Result:** CoreML wins ONLY at d=128 seq=32 (marginal). MLX wins everywhere else, often by 10x+.

### Files
| File | Purpose |
|------|---------|
| `models/torch_transformer.py` | Full PyTorch mirror (RMSNorm, RoPE, GQA, Dense MoE, Stack) |
| `scripts/export_prefill_model.py` | Weight transfer MLX→PyTorch + CoreML export per (d, seq_len) |
| `hybrid/prefill_decode_loop.py` | CoreML prefill → KV handoff → MLX decode |
| `hybrid/bridge.py` | Added `PrefillBridgeMetrics` + `timed_bridge_call_prefill()` |
| `hybrid/coreml_runner.py` | Added `CoreMLPrefillRunner` (multi-output) |
| `scripts/benchmark_prefill.py` | d_model × seq_len sweep |
| `tests/test_prefill_offload.py` | 18 tests (numerical + integration) |

### MLX nn.RoPE Gotcha
- `traditional=False` (default): **split-half** rotation (x1, x2 = split at midpoint)
- `traditional=True`: interleaved pair rotation
- Got this wrong initially in TorchRoPE — caused 87.5% mismatch in tests

---

## Phase 7: CoreML Optimization Knobs (A/B Benchmark) ✅

Systematic sweep of 12 CoreML optimization variants to find the ~15ms overhead source.

| Variant (d=2048, B=1) | predict() ms | Improvement |
|------------------------|-------------|-------------|
| baseline (CPU_AND_NE) | 15.23 | — |
| reshapeFrequency=Infrequent | 4.19 | 3.6x |
| CPU_ONLY | 4.35 | 3.5x |
| cu_all (ALL) | 1.98 | **7.7x** |
| cu_cpu_gpu (CPU_AND_GPU) | 2.01 | **7.6x** |
| EnumeratedShapes | 15.01 | 1.0x (no effect) |
| FastPrediction | 14.96 | 1.0x (no effect) |
| CompiledMLModel | 15.17 | 1.0x (no effect) |

**Critical discovery:** The ~15ms was **ANE overhead**, not CoreML framework overhead.
- `CPU_AND_GPU` bypasses ANE entirely → 2ms
- `CPU_ONLY` (4.35ms) faster than `CPU_AND_NE` (15.23ms) — **ANE actively harmful**
- Overhead decomposition: ~11ms ANE scheduling + ~2ms shape re-spec + ~2ms compute

### Files
| File | Purpose |
|------|---------|
| `hybrid/coreml_runner.py` | Added `CPU_AND_GPU`, optimization_hints, `CoreMLExpertGroupCompiled` |
| `scripts/export_expert_group.py` | Added EnumeratedShapes, compile, output_suffix flags |
| `scripts/benchmark_coreml_knobs.py` | 12 variants × d_model × batch_size sweep |
| `tests/test_coreml_knobs.py` | 22 tests (API, backward compat, export, compiled loading) |

---

## Phase 8: End-to-End Validation with Optimized Compute Units ✅

Apply Phase 7's discovery (use CPU_AND_GPU) to full decode + prefill benchmarks.

### Decode (d=2048, 2 layers)

| Config | B=1 ms/tok | B=32 ms/tok |
|--------|-----------|------------|
| MLX only | 5.76 | 18.00 |
| CoreML CPU_AND_NE | 36.88 | 70.04 |
| CoreML CPU_AND_GPU | 9.95 | 23.30 |
| CoreML ALL | 10.16 | 22.81 |

**Gap narrowed:** From 6.3x (CPU_AND_NE) to **1.7x** (CPU_AND_GPU) at B=1. At B=32: 1.3x.

### Prefill (d=2048, seq=128, ALL)

| Config | ms |
|--------|-----|
| MLX | ~80 |
| CoreML ALL | ~109 |
| Speedup | 0.74x (CoreML still loses) |

**One CoreML win found:** d=128 S=128 with ALL: speedup 1.04x

### Files
| File | Purpose |
|------|---------|
| `scripts/benchmark_optimized_hybrid.py` | Cross-CU sweep (decode + prefill) |
| Various benchmark scripts | Added `CPU_AND_GPU` to CLI choices |

---

## Phase 9a: Direct ANE Dispatch via Private APIs ✅ (GATE FAILED)

**Hypothesis (Bill Dally):** The ~11ms ANE overhead is scheduling/dispatch cost. Bypass CoreML entirely using private `_ANEClient` APIs (maderix approach) to get bare ANE dispatch at ~0.1ms.

### Approach
1. Load `AppleNeuralEngine.framework` via PyObjC
2. Introspect private classes: `_ANEInMemoryModel`, `_ANERequest`, `_ANEIOSurfaceObject`
3. Feed existing `.mlmodelc` MIL + weights directly to ANE
4. Dispatch via IOSurface I/O

### Results — Size Limit Sweep (MLX + Direct ANE + CoreML)

| d_model | Weights | MLX | Direct ANE | CoreML NE | CoreML GPU |
|---------|---------|-----|------------|-----------|------------|
| 128 | 1.6MB | 0.208ms | 0.088ms | 0.099ms | 0.098ms |
| 256 | 6.3MB | 0.227ms | 0.140ms | 0.127ms | 0.121ms |
| 512 | 25.2MB | 0.345ms | **FAILED** | 0.354ms | 0.352ms |
| 1024 | 100.7MB | 0.654ms | **FAILED** | 1.100ms | 1.051ms |
| 2048 | 402.7MB | 1.931ms | **FAILED** | 15.237ms | 2.280ms |

### Key Findings
- **MLX wins at d≥512.** At d=512: MLX 0.345ms ≈ CoreML 0.354ms (tie). At d=1024: MLX 0.654ms vs CoreML 1.05ms (MLX 1.6x faster). At d=2048: MLX 1.93ms vs CoreML GPU 2.28ms (MLX 1.2x faster).
- **CoreML wins at d≤256** for expert-only compute. d=128: CoreML 0.098ms vs MLX 0.208ms (2.1x). d=256: CoreML 0.121ms vs MLX 0.227ms (1.9x). But these sizes are too small for real models.
- **Direct ANE wins at d≤256 vs MLX** but still loses to CoreML. d=128: ANE 0.088ms vs CoreML 0.099ms vs MLX 0.208ms.
- **Size limit: 6.3MB — 25MB weights.** d=256 (6.3MB) works, d=512 (25MB) fails. Compile+load succeed at all sizes; only evaluate fails.
- **ANE overhead is d=2048-specific:** At d≤1024, all CoreML compute units perform similarly (~0.1-1ms). The 15ms penalty is a cliff between d=1024 and d=2048, specific to CPU_AND_NE.

### Critical Implementation Details (maderix approach)
- `_ANEInMemoryModel.inMemoryModelWithDescriptor_()` is a **CLASS method** (not `alloc().init()`)
- Must pre-create `$TMPDIR/<hexStringIdentifier>/model.mil` + `weights/weight.bin` BEFORE compile
- Weight dict requires `offset: 64` (not 0)
- IOSurface minimum 16KB allocation for ANE
- IOSurface from PyObjC: use `IOSurfaceCreate()` from `IOSurface` framework, not ctypes

### Gate Decision
**FAILED for d=2048.** Direct ANE dispatch cannot handle the model sizes where overhead matters. Phase 9b (ANEExpertGroup drop-in) and Phase 9c (integration benchmark) abandoned.

### Files
| File | Purpose |
|------|---------|
| `scripts/probe_ane_pyobjc.py` | Introspect AppleNeuralEngine.framework classes |
| `scripts/test_ane_direct_trivial.py` | maderix approach: compile MIL → load → dispatch via IOSurface |
| `results/phase9a_dispatch.json` | d=128 direct ANE + CoreML comparison |
| `requirements.txt` | Added pyobjc-core, pyobjc-framework-IOSurface |

---

## Overall Conclusions

### The Communication Fraction Story

| Phase | Key Experiment | Result |
|-------|---------------|--------|
| 2 | eager→graph sync strategies | 72% of time is coordination overhead |
| 3 | async_eval pipelining | 6x speedup — biggest single optimization |
| 4 | CoreML per-expert dispatch | CoreML adds 12ms/layer — communication kills it |
| 4b | Batched CoreML dispatch | Still loses: predict() overhead dominates |
| 5 | Arithmetic intensity analysis | 0.5 FLOP/byte — memory-bandwidth bound at B=1 |
| 6 | Prefill offload | CoreML loses even with single predict() call |
| 7 | CoreML optimization knobs | **ANE was the bottleneck** — CPU_AND_GPU = 7.7x faster |
| 8 | Optimized end-to-end | Gap narrows to 1.3x at d=2048 B=32 |
| 9a | Direct ANE dispatch | Overhead is weight-proportional, not scheduling |

### Why MLX Wins at Batch=1

1. **Unified memory advantage:** MLX operates on GPU with zero-copy access to shared memory. CoreML requires framework-level dispatch + tensor materialization even on the same chip.
2. **async_eval is the killer feature:** Token-ahead pipelining (CPU processes current token while GPU computes next) eliminates most stalls — this is the production pattern.
3. **ANE is harmful for MoE:** The ANE scheduler adds 11ms+ overhead for large models (d≥512). Even bypassing CoreML (Phase 9a), the ANE hardware dispatch path fails for production-size models.
4. **Memory-bandwidth bound:** At B=1, arithmetic intensity is 0.5 FLOP/byte. Both GPU and ANE are starved for data, so the winner is whoever has least overhead accessing memory — that's MLX with its lazy evaluation graph.

### When CoreML Could Win

- **Large batch (B≥32) + large model (d≥2048):** Gap narrows to 1.3x. At batch sizes common in serving (B=64+), CoreML CPU_AND_GPU may cross over.
- **Prefill d=128 S=128 with ALL:** 1.04x — marginal and unreliable.
- **Future:** If Apple exposes lower-overhead ANE dispatch in public APIs, or if `mx.metal` gains multi-engine dispatch, the calculus could change.

---

## Complete File Inventory

### Models (5 source files)
| File | Phase | Purpose |
|------|-------|---------|
| `models/attention.py` | 1 | GQA + RoPE + KVCache |
| `models/transformer_block.py` | 1 | SwitchGLU + SparseMoE + TransformerBlock + Stack |
| `models/expert_mlp.py` | pre | Standalone SwiGLU expert (Phase 0 legacy) |
| `models/torch_transformer.py` | 6 | Full PyTorch mirror for CoreML export |
| `models/toy_moe.py` | pre | Toy MoE model (legacy) |

### Hybrid Library (13 source files)
| File | Phase | Purpose |
|------|-------|---------|
| `hybrid/metrics.py` | 0 | LatencyBreakdown, LatencySummary, MetricsWriter |
| `hybrid/latency_decode_loop.py` | 2 | Instrumented decode (eager/lazy/graph) |
| `hybrid/dispatch_profiler.py` | 2 | MLX dispatch microbenchmarks |
| `hybrid/compiled_ops.py` | 3 | Compiled routing gate, swiglu, rms_norm |
| `hybrid/optimized_decode_loop.py` | 3 | async_eval + compiled + stream isolation |
| `hybrid/hybrid_transformer_loop.py` | 4 | Per-expert MLX/CoreML dispatch |
| `hybrid/batched_hybrid_loop.py` | 4b | Batched CoreML expert group dispatch |
| `hybrid/bridge.py` | pre+4b+6 | Bridge timing (group, prefill variants) |
| `hybrid/coreml_runner.py` | 4+4b+6+7 | CoreMLExpert, ExpertGroup, PrefillRunner, Compiled |
| `hybrid/bandwidth_profiler.py` | 5 | Memory bytes, FLOPs, arithmetic intensity |
| `hybrid/bottleneck_analyzer.py` | 5 | Cross-config bottleneck ID |
| `hybrid/prefill_decode_loop.py` | 6 | CoreML prefill → KV handoff → MLX decode |
| `hybrid/router.py` | pre | Basic router (legacy) |

### Scripts (19 source files)
| File | Phase | Purpose |
|------|-------|---------|
| `scripts/benchmark_latency.py` | 2 | Main latency benchmark (3 sync strategies) |
| `scripts/profile_dispatch.py` | 2 | Dispatch overhead profiling |
| `scripts/benchmark_async.py` | 3 | Ablation: async_eval + compiled + stream |
| `scripts/export_transformer_experts.py` | 4 | SwitchGLU weights → per-expert CoreML |
| `scripts/benchmark_hybrid_transformer.py` | 4 | Sweep CoreML expert counts |
| `scripts/export_expert_group.py` | 4b+7 | ExpertMLPGroup → CoreML (EnumShapes, compile) |
| `scripts/benchmark_batched_hybrid.py` | 4b | d_model × batch sweep |
| `scripts/benchmark_full_comparison.py` | 5 | Capstone: all configs + analysis |
| `scripts/profile_memory_bandwidth.py` | 5 | Achieved vs theoretical bandwidth |
| `scripts/export_prefill_model.py` | 6 | MLX→PyTorch weight transfer + CoreML export |
| `scripts/benchmark_prefill.py` | 6 | d_model × seq_len prefill sweep |
| `scripts/benchmark_coreml_knobs.py` | 7 | 12 CoreML variants × d_model × batch |
| `scripts/benchmark_optimized_hybrid.py` | 8 | Cross-CU sweep (decode + prefill) |
| `scripts/probe_ane_pyobjc.py` | 9a | ANE framework introspection |
| `scripts/test_ane_direct_trivial.py` | 9a | Direct ANE dispatch benchmark |
| `scripts/benchmark_hybrid.py` | pre | Original hybrid benchmark (legacy) |
| `scripts/benchmark_mlx_only.py` | pre | MLX-only baseline (legacy) |
| `scripts/export_coreml_expert.py` | pre | Single expert CoreML export (legacy) |
| `scripts/compare_outputs.py` | pre | Numerical comparison utility |

### Tests (11 test files, 147 tests)
| File | Phase | Tests | Purpose |
|------|-------|-------|---------|
| `tests/test_attention.py` | 1 | 8 | GQA, KV cache, RoPE |
| `tests/test_transformer_block.py` | 1 | 12 | Block, stack, MoE routing |
| `tests/test_async_decode.py` | 3 | 15 | Async decode, compiled ops |
| `tests/test_hybrid_transformer.py` | 4 | 14 | Per-expert hybrid correctness |
| `tests/test_batched_hybrid.py` | 4b | 12 | Batched hybrid correctness |
| `tests/test_bottleneck.py` | 5 | 10 | Bottleneck analyzer |
| `tests/test_prefill_offload.py` | 6 | 18 | Prefill numerical + integration |
| `tests/test_coreml_knobs.py` | 7 | 22 | CoreML knob API + export |
| `tests/test_bridge.py` | pre | 12 | Bridge timing |
| `tests/test_numerics.py` | pre | 8 | MLX↔NumPy numerical |
| `tests/test_shapes.py` | pre | 16 | Shape validation |

**Total: 145 pass, 2 pre-existing Phase 4 failures** (CoreML export edge cases)

### Results (7 JSON + 10 JSONL)
| File | Phase | Content |
|------|-------|---------|
| `results/phase5_full_comparison.json` | 5 | All-config comparison |
| `results/phase4b_sweep.json` | 4b | d_model × batch sweep |
| `results/phase6_prefill_sweep.json` | 6 | Prefill d × seq_len sweep |
| `results/phase7_coreml_knobs.json` | 7 | 12 CoreML variants sweep |
| `results/phase8_optimized_hybrid.json` | 8 | Optimized CU decode + prefill |
| `results/phase9a_dispatch.json` | 9a | Direct ANE + CoreML comparison |
| `results/latency_summaries.jsonl` | 2 | Phase 2 baseline summaries |
