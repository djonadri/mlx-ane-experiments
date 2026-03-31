#!/usr/bin/env python3
"""
Dispatch overhead microbenchmark.

Measures the cost of individual coordination operations:
    - MLX matmul dispatch overhead at various dimensions
    - mx.eval() cost at varying graph depths
    - mx.compile() first-call vs steady-state
    - CoreML predict() call overhead (if model available)

This helps isolate WHERE the coordination tax comes from, complementing
the per-token breakdown from benchmark_latency.py.

Follows the structure of scripts/profile_handoff.py.

Usage:
    python scripts/profile_dispatch.py
    python scripts/profile_dispatch.py --n_iters 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from hybrid.dispatch_profiler import (
    measure_mlx_dispatch,
    measure_eval_cost,
    measure_compile_overhead,
    measure_coreml_dispatch,
)


def main():
    parser = argparse.ArgumentParser(description="Dispatch overhead profiler")
    parser.add_argument("--n_warmup", type=int, default=10)
    parser.add_argument("--n_iters", type=int, default=100)
    parser.add_argument("--coreml_model", type=str, default="exported/expert_0.mlpackage",
                        help="Path to CoreML model for dispatch testing")
    parser.add_argument("--output", type=str, default="results/dispatch_profile.jsonl")
    args = parser.parse_args()

    all_results = []

    print("=" * 60)
    print("DISPATCH OVERHEAD PROFILER")
    print("=" * 60)
    print(f"  Warmup: {args.n_warmup}")
    print(f"  Iterations: {args.n_iters}")
    print()

    # --- 1. MLX matmul dispatch overhead ---
    print("--- MLX matmul dispatch + eval ---")
    print()
    dims = [512, 1024, 2048, 4096]
    for dim in dims:
        result = measure_mlx_dispatch(dim, args.n_warmup, args.n_iters)
        all_results.append(result)
        print(f"  dim={dim:5d}  |  mean={result['mean_ms']:.3f}ms  "
              f"p50={result['p50_ms']:.3f}ms  p95={result['p95_ms']:.3f}ms")
    print()

    # --- 2. mx.eval() cost vs graph depth ---
    print("--- mx.eval() cost vs graph depth ---")
    print()
    depths = [1, 5, 10, 20, 50]
    for depth in depths:
        result = measure_eval_cost(depth, dim=512, n_warmup=args.n_warmup, n_iters=args.n_iters)
        all_results.append(result)
        print(f"  depth={depth:3d}  |  mean={result['mean_ms']:.3f}ms  "
              f"p50={result['p50_ms']:.3f}ms  p95={result['p95_ms']:.3f}ms")

    # Check if eval cost scales linearly or sublinearly
    if len(depths) >= 2:
        first = next(r for r in all_results if r.get("graph_depth") == depths[0])
        last = next(r for r in all_results if r.get("graph_depth") == depths[-1])
        depth_ratio = depths[-1] / depths[0]
        time_ratio = last["mean_ms"] / first["mean_ms"] if first["mean_ms"] > 0 else 0
        print()
        if time_ratio < depth_ratio * 0.5:
            print(f"  -> Sublinear scaling ({time_ratio:.1f}x time for {depth_ratio:.0f}x depth)")
            print("     Suggests batch submission (good — deeper graphs amortize dispatch)")
        else:
            print(f"  -> Near-linear scaling ({time_ratio:.1f}x time for {depth_ratio:.0f}x depth)")
            print("     Suggests per-node overhead (fusing operations would help)")
    print()

    # --- 3. mx.compile() first-call vs steady-state ---
    print("--- mx.compile() overhead ---")
    print()
    for dim in [512, 2048]:
        result = measure_compile_overhead(dim, args.n_warmup, args.n_iters)
        all_results.append(result)
        print(f"  dim={dim:5d}")
        print(f"    First call:    {result['first_call_ms']:.3f}ms")
        print(f"    Steady-state:  mean={result['mean_ms']:.3f}ms  p50={result['p50_ms']:.3f}ms")
        print(f"    Compile tax:   {result['compilation_tax_ms']:.3f}ms (one-time)")
    print()

    # --- 4. CoreML dispatch (if available) ---
    print("--- CoreML predict() dispatch ---")
    print()
    coreml_result = measure_coreml_dispatch(
        args.coreml_model, dim=2048, n_warmup=args.n_warmup, n_iters=args.n_iters,
    )
    if coreml_result is not None:
        all_results.append(coreml_result)
        print(f"  Total:    mean={coreml_result['mean_ms']:.3f}ms  "
              f"p50={coreml_result['p50_ms']:.3f}ms")
        print(f"  Predict:  mean={coreml_result['predict']['mean_ms']:.3f}ms")
        print(f"  Overhead: mean={coreml_result['overhead']['mean_ms']:.3f}ms")
    else:
        print(f"  Skipped — model not found at {args.coreml_model}")
        print("  Run: python scripts/export_coreml_expert.py first")
    print()

    # --- Save results ---
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in all_results:
            f.write(json.dumps(r) + "\n")
    print(f"Results saved to {output_path}")

    # --- Summary interpretation ---
    print()
    print("--- INTERPRETATION ---")
    dispatch_2048 = next(
        (r for r in all_results if r.get("type") == "mlx_dispatch" and r.get("dim") == 2048),
        None,
    )
    if dispatch_2048:
        ms = dispatch_2048["mean_ms"]
        print(f"  MLX matmul dispatch at d=2048: {ms:.3f}ms")
        if ms < 0.1:
            print("    -> Dispatch is nearly free at this size")
        elif ms < 1.0:
            print("    -> Dispatch is noticeable but not dominant")
        else:
            print("    -> Dispatch is significant — consider fusing ops")


if __name__ == "__main__":
    main()
