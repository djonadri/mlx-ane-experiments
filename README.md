# MLX-ANE Experiments

Measuring coordination overhead when offloading MoE expert computation to Apple's Neural Engine (ANE) during single-token decode on Apple Silicon.

## Question

> Can the ANE absorb MoE expert MLP compute cheaply enough to free the GPU for attention, improving total decode throughput?

**Answer: No, at production scale.** MLX's unified GPU path wins due to a ~15ms ANE scheduling cliff at d=2048. CoreML's CPU_AND_GPU path comes within 1.3x but never beats MLX-only. Direct ANE dispatch via private APIs fails for models >6MB weights.

## Key Results

Expert-only dispatch latency (4 SwiGLU experts, fp16, median ms):

| d_model | Weights | MLX (GPU) | Direct ANE | CoreML ANE | CoreML GPU | Winner |
|---------|---------|-----------|------------|------------|------------|--------|
| 128     | 1.6 MB  | 0.208     | 0.088      | 0.099      | 0.098      | Direct ANE |
| 256     | 6.3 MB  | 0.227     | 0.140      | 0.127      | 0.121      | CoreML GPU |
| 512     | 25 MB   | 0.345     | FAILED     | 0.354      | 0.352      | MLX |
| 1024    | 101 MB  | 0.654     | FAILED     | 1.100      | 1.051      | MLX |
| 2048    | 403 MB  | 1.931     | FAILED     | 15.237     | 2.280      | MLX |

Key findings:
- **CoreML beats MLX at d<=256** (2.1x faster at d=128) but loses at production scale
- **ANE scheduling cliff**: CoreML CPU_AND_NE jumps from 1.1ms (d=1024) to 15.2ms (d=2048)
- **Direct ANE dispatch** via private `_ANEClient` APIs: sub-0.1ms at d=128 but fails for models >6.3MB weights
- **Memory-bandwidth bound**: arithmetic intensity = 0.5 FLOP/byte at batch=1
- **`mx.async_eval()`** is the single biggest optimization (6x over eager mode)

## Phases

| Phase | Focus | Key Finding |
|-------|-------|-------------|
| 0-1   | Model + baseline | Qwen3-MoE architecture, eager decode loop |
| 2     | Graph mode | 3.5x speedup via `mx.compile()` |
| 3     | Async eval | 6x speedup via token-ahead pipelining |
| 4     | CoreML per-expert | ANE hurts: 15ms predict() at d=2048 |
| 4b    | Batched experts | Single CoreML call/layer, still 15ms |
| 5     | Bottleneck analysis | 0.5 FLOP/byte, memory-bandwidth bound |
| 6     | Prefill offload | CoreML wins only at d=128 S=32 |
| 7     | CoreML knobs | CPU_AND_GPU = 2ms (bypassing ANE = 7.5x faster) |
| 8     | End-to-end validation | Gap narrows to 1.3x decode at d=2048 B=32 |
| 9a    | Direct ANE dispatch | Private API works at d<=256, fails at d>=512 |

See [PLAN.md](PLAN.md) for detailed phase-by-phase writeup with full results.

## Repo Structure

```
models/           MLX model definitions (attention, MoE, transformer)
hybrid/           Decode loops, bridge, profilers, CoreML runners
scripts/          Benchmarks, export scripts, ANE probes
tests/            147 tests (pytest)
configs/          YAML configurations
results/          Benchmark JSON outputs
```

## Quick Start

```bash
pip install -r requirements.txt

# Run the full Phase 9a sweep (MLX vs CoreML vs Direct ANE)
python scripts/test_ane_direct_trivial.py

# Run tests
pytest tests/ -v

# Export CoreML models (generates exported/ directory)
python scripts/export_expert_group.py --d_model 128 --use_enumerated_shapes --compile

# Run Phase 3 async eval benchmark
python scripts/benchmark_async.py

# Run Phase 7 CoreML knobs benchmark
python scripts/benchmark_coreml_knobs.py
```

## Hardware

All benchmarks run on M4 Pro (48GB unified memory, 273 GB/s bandwidth).

## Target Model Profile

Based on Qwen3.5-35B-A3B: 256 experts, 8 routed + 1 shared per layer, d=2048, d_ff=8192.
