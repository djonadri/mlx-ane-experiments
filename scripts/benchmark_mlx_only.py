#!/usr/bin/env python3
"""
MLX-only baseline benchmark.

Runs the toy MoE block entirely on MLX (GPU/CPU) to establish
the baseline tok/s that the hybrid approach needs to beat.

Usage:
    python scripts/benchmark_mlx_only.py
    python scripts/benchmark_mlx_only.py --d_model 2048 --d_ff 8192 --n_tokens 100
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlx.core as mx

from models.toy_moe import ToyMoEBlock, ToyDecodeLoop
from hybrid.metrics import generate_run_id, compute_summary, MetricsWriter


def main():
    parser = argparse.ArgumentParser(description="MLX-only MoE benchmark")
    parser.add_argument("--d_model", type=int, default=2048)
    parser.add_argument("--d_ff", type=int, default=8192)
    parser.add_argument("--n_experts", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--n_shared", type=int, default=1)
    parser.add_argument("--n_warmup", type=int, default=10)
    parser.add_argument("--n_tokens", type=int, default=100)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    run_id = generate_run_id("mlx_only")

    print("=" * 60)
    print("MLX-ONLY BASELINE BENCHMARK")
    print("=" * 60)
    print(f"  Run ID:    {run_id}")
    print(f"  d_model:   {args.d_model}")
    print(f"  d_ff:      {args.d_ff}")
    print(f"  n_experts: {args.n_experts}")
    print(f"  top_k:     {args.top_k}")
    print(f"  n_shared:  {args.n_shared}")
    print(f"  n_warmup:  {args.n_warmup}")
    print(f"  n_tokens:  {args.n_tokens}")
    print()

    # Build model
    block = ToyMoEBlock(
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_experts=args.n_experts,
        top_k=args.top_k,
        n_shared=args.n_shared,
    )
    loop = ToyDecodeLoop(block)

    # Initial hidden state (batch=1, seq=1)
    x = mx.random.normal((1, 1, args.d_model))
    mx.eval(x)

    # Warmup
    print("Warming up...")
    warmup_x = x
    for _ in range(args.n_warmup):
        warmup_x = loop.step(warmup_x)
        mx.eval(warmup_x)

    # Benchmark
    print("Running benchmark...")
    step_times = []
    current_x = x
    for i in range(args.n_tokens):
        t0 = time.perf_counter()
        current_x = loop.step(current_x)
        mx.eval(current_x)
        t1 = time.perf_counter()
        step_times.append((t1 - t0) * 1e3)

        if (i + 1) % 20 == 0:
            recent = step_times[-20:]
            avg = sum(recent) / len(recent)
            tps = 1000.0 / avg if avg > 0 else 0
            print(f"  Step {i+1:4d}/{args.n_tokens}: {avg:.2f} ms/token ({tps:.1f} tok/s)")

    # Summary
    summary = compute_summary(
        run_id=run_id,
        backend="mlx_only",
        d_model=args.d_model,
        d_ff=args.d_ff,
        step_times_ms=step_times,
        bridge_overheads_ms=[],
        coreml_compute_ms=[],
        mlx_compute_ms=step_times,
    )

    print()
    print("--- RESULTS ---")
    print(f"  Mean:   {summary.mean_ms_per_token:.2f} ms/token")
    print(f"  P50:    {summary.p50_ms_per_token:.2f} ms/token")
    print(f"  P95:    {summary.p95_ms_per_token:.2f} ms/token")
    print(f"  TPS:    {summary.tokens_per_second:.1f} tok/s")

    # Save
    writer = MetricsWriter(args.output_dir)
    writer.write_summary(summary)

    # Also save raw step times
    output_path = Path(args.output_dir) / f"{run_id}_steps.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for i, t in enumerate(step_times):
            f.write(json.dumps({"step": i, "ms": t}) + "\n")

    print(f"\n  Results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
