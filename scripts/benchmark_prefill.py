#!/usr/bin/env python3
"""
Phase 6: Prefill offload benchmark — seq_len x d_model sweep.

Compares MLX prefill (standard TransformerStack) vs CoreML prefill
(full model on ANE, single predict() call) across a grid of sequence
lengths and model dimensions.

Usage:
    # Single point
    python scripts/benchmark_prefill.py --d_model 128 --seq_len 32

    # Full sweep
    python scripts/benchmark_prefill.py --sweep
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlx.core as mx

from models.transformer_block import TransformerConfig, TransformerStack
from hybrid.prefill_decode_loop import PrefillDecodeLoop
from hybrid.bandwidth_profiler import BandwidthProfiler


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_config(d_model, d_ff=None, n_heads=None, n_kv_heads=None,
                head_dim=32, n_experts=4, top_k=2, n_layers=2,
                shared_expert_d_ff=None):
    if d_ff is None:
        d_ff = d_model * 4
    if n_heads is None:
        n_heads = max(4, d_model // head_dim)
    if n_kv_heads is None:
        n_kv_heads = max(2, n_heads // 4)
    if shared_expert_d_ff is None:
        shared_expert_d_ff = d_ff
    return TransformerConfig(
        d_model=d_model, d_ff=d_ff, n_heads=n_heads, head_dim=head_dim,
        n_kv_heads=n_kv_heads, n_experts=n_experts, top_k=top_k,
        shared_expert_d_ff=shared_expert_d_ff, n_layers=n_layers,
    )


def export_if_needed(config, seq_len, output_dir):
    """Export CoreML prefill model if not already cached."""
    model_path = Path(output_dir) / f"prefill_d{config.d_model}_s{seq_len}.mlpackage"
    if model_path.exists():
        return str(model_path)

    from scripts.export_prefill_model import export_prefill_model
    _, path = export_prefill_model(config, seq_len, output_dir)
    return path


def benchmark_mlx_prefill(config, seq_len, batch_size=1,
                          n_warmup=5, n_iterations=20):
    """Benchmark MLX-only prefill."""
    mx.random.seed(42)
    stack = TransformerStack(config)
    mx.eval(stack.parameters())

    x = mx.random.normal((batch_size, seq_len, config.d_model))
    mx.eval(x)

    # Warmup
    for _ in range(n_warmup):
        caches = stack.make_caches()
        out = stack(x, caches=caches)
        mx.eval(out)

    # Measure
    times = []
    for _ in range(n_iterations):
        caches = stack.make_caches()
        t0 = time.perf_counter()
        out = stack(x, caches=caches)
        mx.eval(out)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e3)

    times.sort()
    n = len(times)
    mean_ms = sum(times) / n
    return {
        "mean_ms": mean_ms,
        "p50_ms": times[n // 2],
        "p95_ms": times[int(n * 0.95)],
        "ms_per_token": mean_ms / seq_len,
    }


def benchmark_coreml_prefill(config, seq_len, model_path, batch_size=1,
                             n_warmup=5, n_iterations=20,
                             compute_units="CPU_AND_NE", weights_path=None):
    """Benchmark CoreML prefill."""
    loop = PrefillDecodeLoop(
        config,
        model_path=model_path,
        weights_path=weights_path,
        compute_units=compute_units,
    )

    x = mx.random.normal((batch_size, seq_len, config.d_model))
    mx.eval(x)

    # Warmup
    for _ in range(n_warmup):
        loop.reset()
        loop.prefill_coreml(x)

    # Measure
    times = []
    last_metrics = None
    for _ in range(n_iterations):
        loop.reset()
        t0 = time.perf_counter()
        _, metrics = loop.prefill_coreml(x)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e3)
        last_metrics = metrics

    times.sort()
    n = len(times)
    mean_ms = sum(times) / n
    return {
        "mean_ms": mean_ms,
        "p50_ms": times[n // 2],
        "p95_ms": times[int(n * 0.95)],
        "ms_per_token": mean_ms / seq_len,
        "bridge_overhead_ms": last_metrics.overhead_ms if last_metrics else 0,
        "predict_ms": last_metrics.coreml_predict_ms if last_metrics else 0,
    }


# ---------------------------------------------------------------------------
# Single-point benchmark
# ---------------------------------------------------------------------------

def run_single(args):
    config = make_config(
        d_model=args.d_model, n_layers=args.n_layers,
        head_dim=args.head_dim,
    )

    print("=" * 70)
    print("PHASE 6: PREFILL BENCHMARK")
    print("=" * 70)
    print(f"  d_model:    {config.d_model}")
    print(f"  d_ff:       {config.d_ff}")
    print(f"  n_layers:   {config.n_layers}")
    print(f"  n_experts:  {config.n_experts}")
    print(f"  seq_len:    {args.seq_len}")
    print(f"  batch_size: {args.batch_size}")
    print()

    # Arithmetic intensity estimate
    profiler = BandwidthProfiler(config, peak_bandwidth_gbps=args.peak_bandwidth)
    est = profiler.compute_estimates(cache_len=0)
    ai = est.arithmetic_intensity * args.seq_len
    regime = "COMPUTE-BOUND" if ai > 10 else "MEMORY-BOUND"
    print(f"  Arithmetic intensity (seq={args.seq_len}): ~{ai:.1f} FLOP/byte — {regime}")
    print()

    # MLX baseline
    print("--- MLX Prefill ---")
    mlx_result = benchmark_mlx_prefill(
        config, args.seq_len, args.batch_size,
        args.n_warmup, args.n_iterations,
    )
    print(f"  {mlx_result['mean_ms']:.3f} ms total "
          f"({mlx_result['ms_per_token']:.4f} ms/tok)")

    # CoreML prefill
    output_dir = Path(args.output_dir) / f"d{config.d_model}"
    weights_path = output_dir / f"prefill_d{config.d_model}_weights.safetensors"

    print("\n--- CoreML Prefill ---")
    try:
        model_path = export_if_needed(config, args.seq_len, str(output_dir))
        wp = str(weights_path) if weights_path.exists() else None
        coreml_result = benchmark_coreml_prefill(
            config, args.seq_len, model_path, args.batch_size,
            args.n_warmup, args.n_iterations,
            args.compute_units, wp,
        )
        print(f"  {coreml_result['mean_ms']:.3f} ms total "
              f"({coreml_result['ms_per_token']:.4f} ms/tok)")
        print(f"  predict: {coreml_result['predict_ms']:.3f} ms, "
              f"bridge overhead: {coreml_result['bridge_overhead_ms']:.3f} ms")

        # Comparison
        speedup = mlx_result["mean_ms"] / coreml_result["mean_ms"]
        winner = "CoreML" if speedup > 1 else "MLX"
        print(f"\n  Speedup: {speedup:.2f}x — {winner} wins")
    except Exception as e:
        print(f"  FAILED: {e}")
        coreml_result = None

    result = {
        "d_model": config.d_model,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "n_layers": config.n_layers,
        "arithmetic_intensity": ai,
        "mlx": mlx_result,
    }
    if coreml_result:
        result["coreml"] = coreml_result
        result["speedup"] = mlx_result["mean_ms"] / coreml_result["mean_ms"]
        result["winner"] = "CoreML" if result["speedup"] > 1 else "MLX"

    return result


# ---------------------------------------------------------------------------
# 2D sweep
# ---------------------------------------------------------------------------

def run_sweep(args):
    d_models = [128, 512, 2048]
    seq_lens = [32, 64, 128, 256, 512, 1024]

    print("=" * 70)
    print("PHASE 6: PREFILL SWEEP (seq_len x d_model)")
    print("=" * 70)
    print(f"  d_models:   {d_models}")
    print(f"  seq_lens:   {seq_lens}")
    print(f"  n_layers:   {args.n_layers}")
    print(f"  n_warmup:   {args.n_warmup}")
    print(f"  n_iters:    {args.n_iterations}")
    print()

    results = []
    for d_model in d_models:
        config = make_config(d_model=d_model, n_layers=args.n_layers,
                             head_dim=args.head_dim)
        output_dir = Path(args.output_dir) / f"d{d_model}"
        weights_path = output_dir / f"prefill_d{d_model}_weights.safetensors"

        for seq_len in seq_lens:
            print(f"  d={d_model:>5d}  seq={seq_len:>5d} ... ", end="", flush=True)

            try:
                # MLX
                mlx_r = benchmark_mlx_prefill(
                    config, seq_len, args.batch_size,
                    args.n_warmup, args.n_iterations,
                )

                # CoreML
                model_path = export_if_needed(config, seq_len, str(output_dir))
                wp = str(weights_path) if weights_path.exists() else None
                coreml_r = benchmark_coreml_prefill(
                    config, seq_len, model_path, args.batch_size,
                    args.n_warmup, args.n_iterations,
                    args.compute_units, wp,
                )

                speedup = mlx_r["mean_ms"] / coreml_r["mean_ms"]
                winner = "CoreML" if speedup > 1 else "MLX"
                marker = "<-" if winner == "CoreML" else ""

                print(f"MLX={mlx_r['mean_ms']:>8.2f}ms  "
                      f"CoreML={coreml_r['mean_ms']:>8.2f}ms  "
                      f"speedup={speedup:.2f}x  {marker}")

                record = {
                    "d_model": d_model,
                    "seq_len": seq_len,
                    "mlx_ms": round(mlx_r["mean_ms"], 3),
                    "coreml_ms": round(coreml_r["mean_ms"], 3),
                    "predict_ms": round(coreml_r["predict_ms"], 3),
                    "bridge_ms": round(coreml_r["bridge_overhead_ms"], 3),
                    "speedup": round(speedup, 3),
                    "winner": winner,
                }
                results.append(record)

            except Exception as e:
                print(f"FAILED: {e}")
                results.append({
                    "d_model": d_model,
                    "seq_len": seq_len,
                    "error": str(e),
                })

    # Summary table
    print(f"\n{'=' * 70}")
    print("RESULTS SUMMARY (MLX ms / CoreML ms)")
    print(f"{'=' * 70}")

    header = f"  {'d_model':>7s}"
    for sl in seq_lens:
        header += f"  {'S=' + str(sl):>14s}"
    print(header)
    print(f"  {'─' * (8 + 16 * len(seq_lens))}")

    for d_model in d_models:
        row = f"  {d_model:>7d}"
        for sl in seq_lens:
            r = next((r for r in results
                       if r.get("d_model") == d_model and r.get("seq_len") == sl
                       and "error" not in r), None)
            if r:
                row += f"  {r['mlx_ms']:>6.1f}/{r['coreml_ms']:>6.1f}"
            else:
                row += f"  {'---':>14s}"
        print(row)

    # Crossover
    crossovers = [r for r in results if r.get("winner") == "CoreML"]
    if crossovers:
        print(f"\n  CROSSOVER FOUND:")
        for c in crossovers:
            print(f"    d={c['d_model']}, seq={c['seq_len']}: "
                  f"CoreML {c['speedup']:.2f}x faster")
    else:
        print(f"\n  No crossover found — MLX wins at all tested configurations.")

    # Save
    out_path = Path(args.output_dir) / "phase6_prefill_sweep.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "sweep_config": {
                "d_models": d_models,
                "seq_lens": seq_lens,
                "n_layers": args.n_layers,
                "n_warmup": args.n_warmup,
                "n_iterations": args.n_iterations,
                "batch_size": args.batch_size,
            },
            "results": results,
        }, f, indent=2)
    print(f"\n  Results saved to {out_path}")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 6: Prefill offload benchmark",
    )
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--head_dim", type=int, default=32)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--n_warmup", type=int, default=5)
    parser.add_argument("--n_iterations", type=int, default=20)
    parser.add_argument("--peak_bandwidth", type=float, default=120.0)
    parser.add_argument("--compute_units", type=str, default="CPU_AND_NE",
                        choices=["CPU_AND_NE", "ALL", "CPU_ONLY", "CPU_AND_GPU"])
    parser.add_argument("--output_dir", type=str, default="exported")
    args = parser.parse_args()

    if args.sweep:
        run_sweep(args)
    else:
        result = run_single(args)
        out_path = Path(args.output_dir) / "phase6_single.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n  Result saved to {out_path}")


if __name__ == "__main__":
    main()
