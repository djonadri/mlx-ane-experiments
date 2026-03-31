#!/usr/bin/env python3
"""
Phase 4b: 2D scaling sweep — d_model x batch_size.

Compares pure MLX (Phase 3 all optimizations) vs batched CoreML hybrid
(1 ExpertMLPGroup call per layer) across a grid of model dimensions
and batch sizes to find where ANE overtakes MLX.

Usage:
    # Single point
    python scripts/benchmark_batched_hybrid.py --d_model 2048 --batch_size 16

    # Full 2D sweep
    python scripts/benchmark_batched_hybrid.py --sweep

    # Quick smoke test
    python scripts/benchmark_batched_hybrid.py --d_model 128 --d_ff 512 \
        --n_layers 2 --n_heads 4 --n_kv_heads 2 --head_dim 32 --n_tokens 10
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlx.core as mx

from models.transformer_block import TransformerConfig
from hybrid.optimized_decode_loop import OptimizedDecodeLoop
from hybrid.batched_hybrid_loop import BatchedHybridDecodeLoop
from hybrid.bandwidth_profiler import BandwidthProfiler
from hybrid.metrics import compute_latency_summary, generate_run_id


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_config(d_model, d_ff=None, n_heads=None, n_kv_heads=None,
                head_dim=32, n_experts=4, top_k=2, n_layers=2,
                shared_expert_d_ff=None):
    """Build TransformerConfig with sensible defaults scaled from d_model."""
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


def export_group_models(config, output_dir):
    """Export ExpertMLPGroup CoreML models for this config."""
    from scripts.export_expert_group import export_expert_groups
    export_expert_groups(config, output_dir)


def run_mlx_baseline(config, batch_size, n_tokens, n_warmup):
    """Run pure MLX with all Phase 3 optimizations."""
    loop = OptimizedDecodeLoop(
        config, use_async=True, use_compiled_ops=True, use_stream=True,
    )
    x = mx.random.normal((batch_size, 1, config.d_model))
    mx.eval(x)
    _, breakdowns = loop.run(x, n_tokens=n_tokens, n_warmup=n_warmup)
    return compute_latency_summary(
        run_id=generate_run_id("mlx"),
        sync_strategy="mlx_all",
        n_layers=config.n_layers,
        d_model=config.d_model,
        d_ff=config.d_ff,
        breakdowns=breakdowns,
    )


def run_batched_hybrid(config, batch_size, n_tokens, n_warmup,
                       model_dir, compute_units, weights_path=None):
    """Run batched hybrid (1 CoreML call/layer)."""
    loop = BatchedHybridDecodeLoop(
        config, use_coreml=True,
        model_dir=model_dir, compute_units=compute_units,
        weights_path=weights_path,
    )
    x = mx.random.normal((batch_size, 1, config.d_model))
    mx.eval(x)
    _, breakdowns = loop.run(x, n_tokens=n_tokens, n_warmup=n_warmup)
    n_groups = loop.n_coreml_groups_loaded
    summary = compute_latency_summary(
        run_id=generate_run_id("hybrid_batched"),
        sync_strategy=f"batched_{n_groups}grp",
        n_layers=config.n_layers,
        d_model=config.d_model,
        d_ff=config.d_ff,
        breakdowns=breakdowns,
    )
    return summary, n_groups


# ---------------------------------------------------------------------------
# Single-point benchmark
# ---------------------------------------------------------------------------

def run_single(args):
    """Run a single (d_model, batch_size) benchmark point."""
    config = make_config(
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        head_dim=args.head_dim,
        n_experts=args.n_experts,
        top_k=args.top_k,
        n_layers=args.n_layers,
        shared_expert_d_ff=args.shared_expert_d_ff,
    )

    output_dir = Path(args.output_dir) / f"d{config.d_model}"
    weights_path = output_dir / "model_weights.safetensors"

    print("=" * 70)
    print("PHASE 4b: BATCHED HYBRID BENCHMARK")
    print("=" * 70)
    print(f"  d_model:     {config.d_model}")
    print(f"  d_ff:        {config.d_ff}")
    print(f"  n_layers:    {config.n_layers}")
    print(f"  n_experts:   {config.n_experts} (top-{config.top_k})")
    print(f"  batch_size:  {args.batch_size}")
    print(f"  n_tokens:    {args.n_tokens}")
    print()

    # Bandwidth estimate
    profiler = BandwidthProfiler(config, peak_bandwidth_gbps=args.peak_bandwidth)
    est = profiler.compute_estimates(cache_len=args.n_tokens // 2)
    ai = est.arithmetic_intensity * args.batch_size  # scales with batch
    print(f"  Arithmetic intensity (batch={args.batch_size}): ~{ai:.1f} FLOP/byte")
    regime = "COMPUTE-BOUND" if ai > 10 else "MEMORY-BOUND"
    print(f"  Regime: {regime}")
    print()

    # Export if needed
    group_model = output_dir / "layer_0_expert_group.mlpackage"
    if not group_model.exists():
        print("--- Exporting ExpertMLPGroup models ---")
        export_group_models(config, str(output_dir))
        print()

    # Run MLX baseline
    print("--- Pure MLX (Phase 3 all) ---")
    mlx_summary = run_mlx_baseline(
        config, args.batch_size, args.n_tokens, args.n_warmup,
    )
    print(f"  {mlx_summary.mean_ms_per_token:.3f} ms/tok "
          f"({mlx_summary.tokens_per_second:.0f} TPS)")

    # Run batched hybrid
    print("\n--- Batched Hybrid (1 CoreML call/layer) ---")
    wp = str(weights_path) if weights_path.exists() else None
    hybrid_summary, n_groups = run_batched_hybrid(
        config, args.batch_size, args.n_tokens, args.n_warmup,
        str(output_dir), args.compute_units, wp,
    )
    print(f"  {hybrid_summary.mean_ms_per_token:.3f} ms/tok "
          f"({hybrid_summary.tokens_per_second:.0f} TPS) "
          f"[{n_groups} CoreML groups]")
    print(f"  materialization: {hybrid_summary.mean_materialization_ms:.3f} ms")

    # Comparison
    delta = hybrid_summary.mean_ms_per_token - mlx_summary.mean_ms_per_token
    pct = delta / mlx_summary.mean_ms_per_token * 100 if mlx_summary.mean_ms_per_token > 0 else 0
    winner = "CoreML" if delta < 0 else "MLX"
    print(f"\n  Delta: {delta:+.3f} ms/tok ({pct:+.1f}%) — {winner} wins")

    return {
        "d_model": config.d_model,
        "d_ff": config.d_ff,
        "batch_size": args.batch_size,
        "n_layers": config.n_layers,
        "n_experts": config.n_experts,
        "arithmetic_intensity_estimated": ai,
        "mlx_ms_per_token": mlx_summary.mean_ms_per_token,
        "hybrid_ms_per_token": hybrid_summary.mean_ms_per_token,
        "hybrid_materialization_ms": hybrid_summary.mean_materialization_ms,
        "delta_ms": delta,
        "delta_pct": pct,
        "winner": winner,
        "n_coreml_groups": n_groups,
    }


# ---------------------------------------------------------------------------
# 2D sweep
# ---------------------------------------------------------------------------

def run_sweep(args):
    """Run the full d_model x batch_size sweep."""
    d_models = [128, 512, 1024, 2048, 4096]
    batch_sizes = [1, 4, 8, 16, 32]

    print("=" * 70)
    print("PHASE 4b: 2D SCALING SWEEP (d_model x batch_size)")
    print("=" * 70)
    print(f"  d_models:     {d_models}")
    print(f"  batch_sizes:  {batch_sizes}")
    print(f"  n_tokens:     {args.n_tokens}")
    print(f"  n_warmup:     {args.n_warmup}")
    print()

    results = []
    for d_model in d_models:
        config = make_config(d_model=d_model, n_layers=args.n_layers)
        output_dir = Path(args.output_dir) / f"d{d_model}"
        weights_path = output_dir / "model_weights.safetensors"

        # Export once per d_model
        group_model = output_dir / "layer_0_expert_group.mlpackage"
        if not group_model.exists():
            print(f"--- Exporting d={d_model} ---")
            try:
                export_group_models(config, str(output_dir))
            except Exception as e:
                print(f"  Export failed: {e}")
                print(f"  Skipping d={d_model}")
                continue
            print()

        wp = str(weights_path) if weights_path.exists() else None

        for batch_size in batch_sizes:
            print(f"  d={d_model:>5d}  batch={batch_size:>3d} ... ", end="", flush=True)

            try:
                # MLX baseline
                mlx_s = run_mlx_baseline(
                    config, batch_size, args.n_tokens, args.n_warmup,
                )

                # Batched hybrid
                hybrid_s, n_groups = run_batched_hybrid(
                    config, batch_size, args.n_tokens, args.n_warmup,
                    str(output_dir), args.compute_units, wp,
                )

                delta = hybrid_s.mean_ms_per_token - mlx_s.mean_ms_per_token
                pct = delta / mlx_s.mean_ms_per_token * 100 if mlx_s.mean_ms_per_token > 0 else 0
                winner = "CoreML" if delta < 0 else "MLX"

                # Per-token bridge cost
                per_tok_bridge = hybrid_s.mean_materialization_ms

                record = {
                    "d_model": d_model,
                    "d_ff": config.d_ff,
                    "batch_size": batch_size,
                    "mlx_ms": mlx_s.mean_ms_per_token,
                    "hybrid_ms": hybrid_s.mean_ms_per_token,
                    "bridge_ms": per_tok_bridge,
                    "delta_ms": delta,
                    "delta_pct": pct,
                    "winner": winner,
                }
                results.append(record)

                marker = "<-" if winner == "CoreML" else ""
                print(f"MLX={mlx_s.mean_ms_per_token:>7.3f}  "
                      f"Hybrid={hybrid_s.mean_ms_per_token:>7.3f}  "
                      f"delta={delta:>+7.3f} ({pct:>+5.1f}%)  {marker}")

            except Exception as e:
                print(f"FAILED: {e}")
                results.append({
                    "d_model": d_model,
                    "batch_size": batch_size,
                    "error": str(e),
                })

    # Print summary table
    print(f"\n{'=' * 70}")
    print("RESULTS SUMMARY")
    print(f"{'=' * 70}")

    # Header
    header = f"  {'d_model':>7s}"
    for bs in batch_sizes:
        header += f"  {'B=' + str(bs):>12s}"
    print(header)
    print(f"  {'─' * (8 + 14 * len(batch_sizes))}")

    # MLX row
    for d_model in d_models:
        row = f"  {d_model:>7d}"
        for bs in batch_sizes:
            r = next((r for r in results
                       if r.get("d_model") == d_model and r.get("batch_size") == bs
                       and "error" not in r), None)
            if r:
                row += f"  {r['mlx_ms']:>5.2f}/{r['hybrid_ms']:>5.2f}"
            else:
                row += f"  {'---':>12s}"
        print(row)

    # Crossover identification
    crossovers = [r for r in results if r.get("winner") == "CoreML"]
    if crossovers:
        print(f"\n  CROSSOVER FOUND at:")
        for c in crossovers:
            print(f"    d={c['d_model']}, batch={c['batch_size']}: "
                  f"CoreML wins by {-c['delta_ms']:.3f} ms ({-c['delta_pct']:.1f}%)")
    else:
        print(f"\n  No crossover found — MLX wins at all tested configurations.")

    # Save results
    out_path = Path(args.output_dir) / "phase4b_sweep.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"sweep_config": {
            "d_models": d_models,
            "batch_sizes": batch_sizes,
            "n_tokens": args.n_tokens,
            "n_warmup": args.n_warmup,
        }, "results": results}, f, indent=2)
    print(f"\n  Results saved to {out_path}")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 4b: Batched hybrid benchmark (d_model x batch_size)",
    )
    parser.add_argument("--sweep", action="store_true",
                        help="Run full 2D sweep across d_model and batch_size")
    parser.add_argument("--d_model", type=int, default=2048)
    parser.add_argument("--d_ff", type=int, default=None)
    parser.add_argument("--n_heads", type=int, default=None)
    parser.add_argument("--head_dim", type=int, default=32)
    parser.add_argument("--n_kv_heads", type=int, default=None)
    parser.add_argument("--n_experts", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--shared_expert_d_ff", type=int, default=None)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--n_warmup", type=int, default=10)
    parser.add_argument("--n_tokens", type=int, default=50)
    parser.add_argument("--peak_bandwidth", type=float, default=120.0)
    parser.add_argument("--compute_units", type=str, default="CPU_AND_NE",
                        choices=["CPU_AND_NE", "ALL", "CPU_ONLY", "CPU_AND_GPU"])
    parser.add_argument("--output_dir", type=str, default="exported")
    args = parser.parse_args()

    if args.sweep:
        run_sweep(args)
    else:
        result = run_single(args)
        # Save single result
        out_path = Path(args.output_dir) / "phase4b_single.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n  Result saved to {out_path}")


if __name__ == "__main__":
    main()
