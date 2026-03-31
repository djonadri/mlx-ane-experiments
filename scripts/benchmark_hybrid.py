#!/usr/bin/env python3
"""
Hybrid MLX + Core ML benchmark.

Runs the MoE block with some experts on MLX and others on Core ML/ANE.
Compares against the MLX-only baseline to measure net gain or loss.

Prerequisites:
    python scripts/export_coreml_expert.py

Usage:
    python scripts/benchmark_hybrid.py
    python scripts/benchmark_hybrid.py --coreml_experts 0,1
    python scripts/benchmark_hybrid.py --compute_units ALL
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlx.core as mx
import mlx.nn as nn

from models.toy_moe import ToyMoEBlock, MLXExpertMLP, TopKRouter
from hybrid.coreml_runner import CoreMLExpert
from hybrid.router import HybridRouter
from hybrid.decode_loop import HybridMoEBlock, run_hybrid_decode
from hybrid.metrics import generate_run_id, compute_summary, MetricsWriter


def main():
    parser = argparse.ArgumentParser(description="Hybrid MLX+CoreML benchmark")
    parser.add_argument("--d_model", type=int, default=2048)
    parser.add_argument("--d_ff", type=int, default=8192)
    parser.add_argument("--n_experts", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--n_shared", type=int, default=1)
    parser.add_argument("--coreml_experts", type=str, default="0,1",
                        help="Comma-separated expert IDs to run on Core ML")
    parser.add_argument("--compute_units", type=str, default="CPU_AND_NE",
                        choices=["CPU_AND_NE", "ALL", "CPU_ONLY"])
    parser.add_argument("--model_dir", type=str, default="exported")
    parser.add_argument("--n_warmup", type=int, default=10)
    parser.add_argument("--n_tokens", type=int, default=100)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    coreml_ids = set(int(x) for x in args.coreml_experts.split(","))
    run_id = generate_run_id("hybrid")

    print("=" * 60)
    print("HYBRID MLX + CORE ML BENCHMARK")
    print("=" * 60)
    print(f"  Run ID:          {run_id}")
    print(f"  d_model:         {args.d_model}")
    print(f"  d_ff:            {args.d_ff}")
    print(f"  n_experts:       {args.n_experts}")
    print(f"  top_k:           {args.top_k}")
    print(f"  CoreML experts:  {coreml_ids}")
    print(f"  Compute units:   {args.compute_units}")
    print(f"  n_warmup:        {args.n_warmup}")
    print(f"  n_tokens:        {args.n_tokens}")
    print()

    # Load Core ML experts
    print("Loading Core ML experts...")
    coreml_experts = {}
    for eid in coreml_ids:
        model_path = Path(args.model_dir) / f"expert_{eid}.mlpackage"
        if not model_path.exists():
            print(f"  WARNING: {model_path} not found, skipping expert {eid}")
            continue
        coreml_experts[eid] = CoreMLExpert(
            model_path,
            compute_units=args.compute_units,
        )
        print(f"  Loaded expert_{eid}: {coreml_experts[eid]}")

    if not coreml_experts:
        print("ERROR: No Core ML experts loaded. Run export_coreml_expert.py first.")
        sys.exit(1)

    # Build MLX components
    print("Building MLX model components...")
    norm = nn.RMSNorm(args.d_model)
    router = TopKRouter(args.d_model, args.n_experts, args.top_k)
    mlx_experts = [MLXExpertMLP(args.d_model, args.d_ff) for _ in range(args.n_experts)]
    shared_experts = [MLXExpertMLP(args.d_model, args.d_ff) for _ in range(args.n_shared)]

    # Build hybrid router
    hybrid_router = HybridRouter(
        n_experts=args.n_experts,
        top_k=args.top_k,
        coreml_expert_ids=set(coreml_experts.keys()),
    )

    # Build hybrid block
    hybrid_block = HybridMoEBlock(
        norm=norm,
        router_module=router,
        mlx_experts=mlx_experts,
        shared_experts=shared_experts,
        hybrid_router=hybrid_router,
        coreml_experts=coreml_experts,
        top_k=args.top_k,
    )

    # Initial hidden state
    x = mx.random.normal((1, 1, args.d_model))
    mx.eval(x)

    # Run
    print()
    print("Running hybrid decode...")
    final_x, all_metrics = run_hybrid_decode(
        hybrid_block, x, n_tokens=args.n_tokens, n_warmup=args.n_warmup
    )

    # Extract timing
    step_times = [m.total_ms for m in all_metrics]
    bridge_overheads = [m.bridge_overhead_ms for m in all_metrics]
    coreml_times = [m.coreml_expert_ms for m in all_metrics]
    mlx_times = [m.mlx_expert_ms for m in all_metrics]

    # Summary
    summary = compute_summary(
        run_id=run_id,
        backend="hybrid",
        d_model=args.d_model,
        d_ff=args.d_ff,
        step_times_ms=step_times,
        bridge_overheads_ms=bridge_overheads,
        coreml_compute_ms=coreml_times,
        mlx_compute_ms=mlx_times,
    )

    print()
    print("--- RESULTS ---")
    print(f"  Mean:             {summary.mean_ms_per_token:.2f} ms/token")
    print(f"  P50:              {summary.p50_ms_per_token:.2f} ms/token")
    print(f"  P95:              {summary.p95_ms_per_token:.2f} ms/token")
    print(f"  TPS:              {summary.tokens_per_second:.1f} tok/s")
    print(f"  Bridge overhead:  {summary.mean_bridge_overhead_ms:.2f} ms/token")
    print(f"  CoreML compute:   {summary.mean_coreml_compute_ms:.2f} ms/token")
    print(f"  MLX compute:      {summary.mean_mlx_compute_ms:.2f} ms/token")

    # Backend distribution
    backend_counts = {}
    for m in all_metrics:
        backend_counts[m.backend_used] = backend_counts.get(m.backend_used, 0) + 1
    print(f"  Backend usage:    {backend_counts}")

    # Save
    writer = MetricsWriter(args.output_dir)
    writer.write_summary(summary)

    output_path = Path(args.output_dir) / f"{run_id}_steps.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for m in all_metrics:
            f.write(json.dumps(m.to_dict()) + "\n")

    print(f"\n  Results saved to {args.output_dir}/")

    # Quick comparison hint
    print()
    print("--- NEXT STEP ---")
    print("  Compare with MLX-only baseline:")
    print("    python scripts/benchmark_mlx_only.py")
    print("  Then check results/summaries.jsonl for side-by-side numbers.")


if __name__ == "__main__":
    main()
