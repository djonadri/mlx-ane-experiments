# Phases 3-5 Summary: Optimize, Hybridize, Analyze

## Phase 3: Production MLX Patterns

Applied three proven optimization patterns from mlx-lm's production codebase.

### What We Built
- **`hybrid/compiled_ops.py`** — `@mx.compile(shapeless=True)` wrappers for routing gate (matmul+softmax fused) and SwiGLU activation
- **`hybrid/optimized_decode_loop.py`** — `OptimizedDecodeLoop` with feature flags for ablation: `use_async`, `use_compiled_ops`, `use_stream`
- **`scripts/benchmark_async.py`** — ablation benchmark
- **`tests/test_async_decode.py`** — 12 tests

### Key Fix: mx.compile + argpartition
`mx.compile(shapeless=True)` cannot handle `argpartition(...)[..., -top_k:]` because the slice shape depends on the runtime value of `top_k`. Solution: split into compiled(gate matmul + softmax) + uncompiled(argpartition + slice).

### Results (d=128, 2 layers)

| Configuration | ms/tok | TPS | vs Phase 2 graph |
|---|---|---|---|
| Phase 2: lazy | 1.211 | 826 | — |
| Phase 2: graph | 0.642 | 1,558 | baseline |
| **async only** | **0.323** | **3,099** | **-49.7%** |
| compile only | 0.544 | 1,838 | -15.3% |
| stream only | 0.532 | 1,881 | -17.1% |
| async+stream | 0.298 | 3,356 | -53.6% |
| all combined | 0.316 | 3,160 | -50.7% |

**Finding:** `mx.async_eval()` (token-ahead pipelining) is the dominant optimization — ~2x over graph mode alone. Compiled ops and stream isolation provide marginal additional benefit.

---

## Phase 4: CoreML ANE Integration

### What We Built
- **`scripts/export_transformer_experts.py`** — Extracts SwitchGLU weights from TransformerStack, loads into PyTorch `ExpertMLP`, exports as `.mlpackage` via coremltools
- **`hybrid/hybrid_transformer_loop.py`** — `HybridTransformerDecodeLoop` that selectively routes MoE experts to CoreML/ANE
- **`scripts/benchmark_hybrid_transformer.py`** — sweep over CoreML expert counts
- **`tests/test_hybrid_transformer.py`** — 10 tests (8 always-run + 2 CoreML-dependent)

### Architecture
- **Attention**: always MLX (KVCache stateful, SDPA already fused)
- **Routing gate**: always MLX (tiny matmul, not worth bridge cost)
- **Shared expert**: always MLX (runs every token)
- **Routed experts**: selectively MLX or CoreML via bridge

### Results (d=128, 2 layers)

| Config | ms/tok | TPS | materialization_ms |
|---|---|---|---|
| Phase 3 all (baseline) | 0.316 | 3,168 | 0.000 |
| Hybrid: 0 CoreML | 0.446 | 2,241 | 0.000 |
| Hybrid: 1 CoreML | 1.133 | 882 | 0.004 |
| Hybrid: 2 CoreML | 1.047 | 955 | 0.005 |
| Hybrid: 4 CoreML | 1.384 | 722 | 0.020 |

**Finding:** At d=128, CoreML/ANE **hurts** — every additional CoreML expert makes things slower. The materialization overhead is tiny (0.004-0.020ms), but the CoreML runtime overhead is ~1ms per call. The crossover point where ANE helps likely requires much larger dimensions.

---

## Phase 5: Bottleneck Analysis

### What We Built
- **`hybrid/bandwidth_profiler.py`** — Estimates memory bytes, FLOPs, arithmetic intensity, and theoretical minimum decode time per step
- **`hybrid/bottleneck_analyzer.py`** — Cross-configuration bottleneck identification with labels: `coordination_overhead`, `bridge_materialization`, `memory_bandwidth`, `software_overhead`, `near_optimal`
- **`scripts/benchmark_full_comparison.py`** — Capstone benchmark running all configurations + analysis
- **`scripts/profile_memory_bandwidth.py`** — Achieved vs theoretical bandwidth across decode steps
- **`tests/test_bottleneck.py`** — 13 tests

### Key Results

| Config | ms/tok | Theory | Efficiency | BW GB/s | Bottleneck |
|---|---|---|---|---|---|
| P2: eager | 1.913 | 0.2394 | 12.5% | 15.0 | coordination_overhead |
| P2: lazy | 0.889 | 0.2394 | 26.9% | 32.3 | coordination_overhead |
| P2: graph | 0.542 | 0.2394 | 44.1% | 53.0 | coordination_overhead |
| P3: async only | 0.321 | 0.2394 | 74.5% | 89.4 | coordination_overhead |
| **P3: all combined** | **0.316** | **0.2394** | **75.8%** | **90.9** | **coordination_overhead** |
| P4: 0 CoreML | 0.450 | 0.2394 | 53.2% | 63.9 | coordination_overhead |
| P4: 1 CoreML | 1.310 | 0.2394 | 18.3% | 21.9 | coordination_overhead |
| P4: 4 CoreML | 1.317 | 0.2394 | 18.2% | 21.8 | coordination_overhead |

### Key Insights

1. **Arithmetic intensity = 0.5 FLOP/byte** → batch=1 decode is extremely memory-bandwidth bound
2. **6.1x total speedup** from Phase 2 eager to Phase 3 all combined
3. **Phase 3 reaches 75.8% of theoretical minimum** (90.9 GB/s of 120 GB/s peak) — the remaining 24% is coordination overhead that production MLX patterns cannot eliminate
4. **Coordination overhead dominates every configuration** — this confirms the Dally insight: at batch=1, the bottleneck is not compute, not bandwidth, but the software overhead of asking hardware to do things
5. **CoreML bridge adds overhead that scales with call count** — per-expert dispatch breaks the batched gather_mm pattern

---

## Test Coverage
- **95 tests total**, all passing
- Phase 3: 12 tests (compiled ops, optimized decode loop)
- Phase 4: 10 tests (hybrid loop, per-expert forward, CoreML integration)
- Phase 5: 13 tests (bandwidth profiler, bottleneck analyzer)

## Files Created (Phases 3-5)

| File | Phase | Purpose |
|------|-------|---------|
| `hybrid/compiled_ops.py` | 3 | mx.compile wrappers for routing, SwiGLU |
| `hybrid/optimized_decode_loop.py` | 3 | OptimizedDecodeLoop with ablation flags |
| `scripts/benchmark_async.py` | 3 | Phase 3 ablation benchmark |
| `tests/test_async_decode.py` | 3 | Phase 3 tests |
| `scripts/export_transformer_experts.py` | 4 | SwitchGLU weights → CoreML export |
| `hybrid/hybrid_transformer_loop.py` | 4 | HybridTransformerDecodeLoop |
| `scripts/benchmark_hybrid_transformer.py` | 4 | Phase 4 hybrid sweep benchmark |
| `tests/test_hybrid_transformer.py` | 4 | Phase 4 tests |
| `hybrid/bandwidth_profiler.py` | 5 | Memory bandwidth + arithmetic intensity |
| `hybrid/bottleneck_analyzer.py` | 5 | Cross-config bottleneck identification |
| `scripts/benchmark_full_comparison.py` | 5 | Capstone: all configs + analysis |
| `scripts/profile_memory_bandwidth.py` | 5 | Achieved vs theoretical bandwidth |
| `tests/test_bottleneck.py` | 5 | Phase 5 tests |

## Modified Files

| File | Change | Phase |
|------|--------|-------|
| `configs/latency.yaml` | Added Phase 3 flags + Phase 4 hybrid section | 3, 4 |
