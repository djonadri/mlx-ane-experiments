# Phases 0-2 Summary: Communication-Aware Decode Baseline

## What We Built

Pivoted the project from "can ANE offload beat bridge overhead?" to the Dally-inspired question: "where does coordination overhead live during single-user decode?"

### Phase 0: Foundation
- **`configs/latency.yaml`** — experiment config (d_model=2048, 4 layers, 4 experts top-2)
- **`hybrid/metrics.py`** (extended) — added `LatencyBreakdown`, `LatencySummary`, `compute_latency_summary()` with north-star metric `communication_fraction`

### Phase 1: Attention + KV Cache + Transformer Stack
All based on Qwen3.5 MLX implementation patterns (`~/Documents/projects/mlx-lm/`).

- **`models/attention.py`** — GQAttention (GQA with QK norms, RoPE via `nn.RoPE`, `mx.fast.scaled_dot_product_attention`), KVCache (step-based pre-allocation), causal mask utilities. Simplified from Qwen3.5: no sigmoid gate, full RoPE rotation.
- **`models/transformer_block.py`** — SwitchLinear + SwitchGLU (batched expert dispatch via `mx.gather_mm`), MLP (shared expert), SparseMoEBlock (gate + softmax + argpartition top-k + SwitchGLU + shared expert with sigmoid gate), TransformerBlock (attention + MoE with pre-norm residuals), TransformerStack (layer list + final RMSNorm + cache management).
- **`tests/test_attention.py`** — 17 tests (KVCache, masks, GQAttention)
- **`tests/test_transformer_block.py`** — 23 tests (SwiGLU, SwitchLinear, SwitchGLU, MLP, SparseMoEBlock, TransformerBlock, TransformerStack)

### Phase 2: Instrumented Decode Loop + Profiling
- **`hybrid/latency_decode_loop.py`** — `InstrumentedDecodeLoop` with 3 sync strategies:
  - `eager`: `mx.eval()` after every op — per-op timing, maximum sync stalls
  - `lazy`: `mx.eval()` at layer boundaries — realistic overhead
  - `graph`: single `mx.eval()` at the end — minimum overhead
- **`hybrid/dispatch_profiler.py`** — microbenchmarks for MLX dispatch, eval cost vs graph depth, mx.compile() overhead, CoreML dispatch
- **`scripts/benchmark_latency.py`** — main benchmark (single strategy or sweep mode)
- **`scripts/profile_dispatch.py`** — dispatch profiling script

## Key Results (Small Config: d=128, 2 layers)

| Strategy | Mean ms/tok | TPS    | Coordination Tax |
|----------|-------------|--------|------------------|
| eager    | 2.32        | 431    | baseline         |
| lazy     | 0.94        | 1,062  | 59% reduction    |
| graph    | 0.55        | 1,825  | 76% reduction    |

**Coordination tax = 76.4% of eager time.** At batch=1 decode, communication dominates compute — exactly the Dally insight.

### Dispatch Profiler Findings
- `mx.eval()` cost scales **sublinearly** with graph depth (16x time for 50x depth) — deeper graphs amortize dispatch
- `mx.compile()` has a ~10ms one-time compilation tax, then steady-state is very fast (~0.13ms at d=512)
- MLX matmul dispatch at d=2048: ~2.9ms (significant — fusing ops matters)

## What We Did NOT Use Yet
- **CoreML / ANE** — not used at all. Everything runs on MLX (GPU/CPU). The bridge infrastructure exists but Phases 0-2 establish the MLX-only baseline first.
- **TTFT / prefill** — we measure decode latency (per-token generation), not time-to-first-token

## Learnings
1. `mx.compile()` cannot accept stateful Python objects (KVCache) as arguments — graph mode uses deferred evaluation instead
2. YAML `rms_norm_eps` needs explicit `float()` conversion to avoid string type errors with `nn.RMSNorm`
3. When CLI overrides change `d_model`/`n_heads`, must also allow overriding `head_dim` to avoid mismatch

## Test Coverage
- **60 tests total** (40 new + 20 existing), all passing
- Covers: KVCache, masks, GQAttention, SwitchGLU, SparseMoEBlock, TransformerBlock, TransformerStack, bridge, numerics, shapes

## Files Created/Modified

| File | Status |
|------|--------|
| `configs/latency.yaml` | NEW |
| `models/attention.py` | NEW |
| `models/transformer_block.py` | NEW |
| `hybrid/latency_decode_loop.py` | NEW |
| `hybrid/dispatch_profiler.py` | NEW |
| `hybrid/metrics.py` | MODIFIED (added latency dataclasses) |
| `scripts/benchmark_latency.py` | NEW |
| `scripts/profile_dispatch.py` | NEW |
| `tests/test_attention.py` | NEW |
| `tests/test_transformer_block.py` | NEW |

## Next Steps (Phases 3-5)
- Phase 3: Static execution graphs — `mx.compile()` on pure-array functions, fused CoreML
- Phase 4: Pipeline architecture — overlap attention + experts across layers
- Phase 5: Apple Silicon bottleneck identification — fabric contention, memory bandwidth
