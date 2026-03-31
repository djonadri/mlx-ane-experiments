#!/usr/bin/env python3
"""
Handoff microbenchmark — THE MOST IMPORTANT SCRIPT IN THIS REPO.

This measures the pure bridge overhead (MLX <-> NumPy conversion)
at various tensor sizes, WITHOUT any Core ML compute. If the bridge
alone costs more than a few ms, then fine-grained offload is dead
on arrival.

Run this FIRST before anything else.

Usage:
    python scripts/profile_handoff.py
    python scripts/profile_handoff.py --include_coreml --model_path exported/expert_0.mlpackage
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlx.core as mx
import numpy as np

from hybrid.bridge import benchmark_bridge_overhead


def profile_coreml_roundtrip(
    model_path: str,
    shapes: list[tuple[int, ...]],
    n_warmup: int = 5,
    n_iterations: int = 50,
) -> list[dict]:
    """Benchmark the full MLX -> CoreML -> MLX round-trip."""
    from hybrid.coreml_runner import CoreMLExpert
    from hybrid.bridge import timed_bridge_call

    runner = CoreMLExpert(model_path)
    results = []

    for shape in shapes:
        x = mx.random.normal(shape)
        mx.eval(x)

        # Warmup
        for _ in range(n_warmup):
            _, _ = timed_bridge_call(x, runner)

        # Measure
        timings = []
        for _ in range(n_iterations):
            _, metrics = timed_bridge_call(x, runner)
            timings.append(metrics.to_dict())

        # Aggregate
        keys = ["mlx_to_numpy_ms", "coreml_predict_ms", "numpy_to_mlx_ms", "total_bridge_ms", "overhead_ms"]
        agg = {"shape": list(shape)}
        for k in keys:
            vals = sorted([t[k] for t in timings])
            n = len(vals)
            agg[f"{k}_mean"] = sum(vals) / n
            agg[f"{k}_p50"] = vals[n // 2]
            agg[f"{k}_p95"] = vals[int(n * 0.95)]
            agg[f"{k}_min"] = vals[0]

        results.append(agg)
    return results


def main():
    parser = argparse.ArgumentParser(description="Profile bridge overhead")
    parser.add_argument("--n_warmup", type=int, default=10)
    parser.add_argument("--n_iterations", type=int, default=100)
    parser.add_argument("--include_coreml", action="store_true",
                        help="Also profile full CoreML round-trip")
    parser.add_argument("--model_path", type=str, default="exported/expert_0.mlpackage")
    parser.add_argument("--output", type=str, default="results/handoff_profile.jsonl")
    args = parser.parse_args()

    shapes = [
        (1, 1, 512),
        (1, 1, 1024),
        (1, 1, 2048),
        (1, 1, 4096),
        (1, 1, 8192),
    ]

    print("=" * 60)
    print("BRIDGE OVERHEAD MICROBENCHMARK")
    print("=" * 60)
    print(f"  Warmup: {args.n_warmup}")
    print(f"  Iterations: {args.n_iterations}")
    print()

    # Pure bridge overhead (no compute)
    print("--- MLX <-> NumPy conversion only (no CoreML) ---")
    print()
    bridge_results = []
    for shape in shapes:
        result = benchmark_bridge_overhead(
            shape,
            n_warmup=args.n_warmup,
            n_iterations=args.n_iterations,
        )
        result["type"] = "bridge_only"
        bridge_results.append(result)
        print(f"  Shape {str(shape):>20s}  |  mean={result['mean_ms']:.3f}ms  "
              f"p50={result['p50_ms']:.3f}ms  p95={result['p95_ms']:.3f}ms")

    print()

    # Full round-trip (with CoreML)
    coreml_results = []
    if args.include_coreml:
        if not Path(args.model_path).exists():
            print(f"WARNING: {args.model_path} not found. Run export_coreml_expert.py first.")
        else:
            print("--- Full MLX -> CoreML -> MLX round-trip ---")
            print()
            coreml_results = profile_coreml_roundtrip(
                args.model_path,
                shapes=[(1, 1, 2048)],  # match exported model dim
                n_warmup=args.n_warmup,
                n_iterations=args.n_iterations,
            )
            for r in coreml_results:
                r["type"] = "coreml_roundtrip"
                print(f"  Shape {str(r['shape']):>20s}")
                print(f"    MLX->NumPy:  mean={r['mlx_to_numpy_ms_mean']:.3f}ms")
                print(f"    CoreML:      mean={r['coreml_predict_ms_mean']:.3f}ms")
                print(f"    NumPy->MLX:  mean={r['numpy_to_mlx_ms_mean']:.3f}ms")
                print(f"    Total:       mean={r['total_bridge_ms_mean']:.3f}ms")
                print(f"    Overhead:    mean={r['overhead_ms_mean']:.3f}ms")
            print()

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in bridge_results + coreml_results:
            f.write(json.dumps(r) + "\n")
    print(f"Results saved to {output_path}")

    # Interpretation
    print()
    print("--- INTERPRETATION ---")
    overhead_2048 = next(
        (r for r in bridge_results if r["shape"] == [1, 1, 2048]), None
    )
    if overhead_2048:
        overhead_ms = overhead_2048["mean_ms"]
        print(f"  Bridge overhead at d=2048: {overhead_ms:.3f}ms")
        if overhead_ms < 0.1:
            print("  -> Excellent: bridge is nearly free. Fine-grained offload viable.")
        elif overhead_ms < 0.5:
            print("  -> Good: bridge is cheap. Coarse offload should work.")
        elif overhead_ms < 2.0:
            print("  -> Marginal: bridge is noticeable. Only large blocks worth offloading.")
        else:
            print("  -> Expensive: bridge dominates. Offload unlikely to help.")


if __name__ == "__main__":
    main()
