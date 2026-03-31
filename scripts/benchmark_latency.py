#!/usr/bin/env python3
"""
Latency-focused decode benchmark — the primary experiment for Phase 2.

Measures WHERE TIME GOES during single-user decode on Apple Silicon.
The north-star metric is communication_fraction — what % of decode time
is coordination overhead (dispatch, sync, materialization) vs compute.

Three sync strategies expose the coordination tax:
    eager — mx.eval() after every op → per-op breakdown, max stalls
    lazy  — mx.eval() at layer boundaries → realistic overhead
    graph — mx.compile() each layer → minimum overhead

The difference between eager and graph total = total coordination tax.

Usage:
    python scripts/benchmark_latency.py
    python scripts/benchmark_latency.py --sync_strategy eager
    python scripts/benchmark_latency.py --sync_strategy lazy --n_layers 8
    python scripts/benchmark_latency.py --mode sweep   # all 3 strategies
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlx.core as mx

from models.transformer_block import TransformerConfig
from hybrid.latency_decode_loop import InstrumentedDecodeLoop
from hybrid.metrics import (
    LatencyBreakdown,
    LatencySummary,
    MetricsWriter,
    compute_latency_summary,
    generate_run_id,
)


def load_config(args) -> TransformerConfig:
    """Build TransformerConfig from CLI args (with yaml defaults if available)."""
    config_kwargs = {}

    # Try loading yaml defaults
    config_path = Path(__file__).parent.parent / "configs" / "latency.yaml"
    if config_path.exists():
        try:
            import yaml
            with open(config_path) as f:
                yaml_cfg = yaml.safe_load(f)
            model_cfg = yaml_cfg.get("model", {})
            config_kwargs = {
                "d_model": model_cfg.get("d_model", 2048),
                "d_ff": model_cfg.get("d_ff", 8192),
                "n_heads": model_cfg.get("n_heads", 16),
                "head_dim": model_cfg.get("head_dim", 128),
                "n_kv_heads": model_cfg.get("n_kv_heads", 4),
                "n_experts": model_cfg.get("n_experts", 4),
                "top_k": model_cfg.get("top_k", 2),
                "shared_expert_d_ff": model_cfg.get("shared_expert_d_ff", 8192),
                "n_layers": model_cfg.get("n_layers", 4),
                "max_seq_len": model_cfg.get("max_seq_len", 2048),
                "rope_theta": float(model_cfg.get("rope_theta", 10000.0)),
                "rms_norm_eps": float(model_cfg.get("rms_norm_eps", 1e-6)),
                "norm_topk_prob": model_cfg.get("norm_topk_prob", True),
            }
        except ImportError:
            pass  # yaml not installed, use defaults

    # CLI overrides
    if args.d_model is not None:
        config_kwargs["d_model"] = args.d_model
    if args.d_ff is not None:
        config_kwargs["d_ff"] = args.d_ff
    if args.n_layers is not None:
        config_kwargs["n_layers"] = args.n_layers
    if args.n_heads is not None:
        config_kwargs["n_heads"] = args.n_heads
    if args.n_kv_heads is not None:
        config_kwargs["n_kv_heads"] = args.n_kv_heads
    if args.n_experts is not None:
        config_kwargs["n_experts"] = args.n_experts
    if args.head_dim is not None:
        config_kwargs["head_dim"] = args.head_dim

    return TransformerConfig(**config_kwargs)


def run_benchmark(
    config: TransformerConfig,
    sync_strategy: str,
    n_warmup: int,
    n_tokens: int,
    output_dir: str,
) -> LatencySummary:
    """Run one benchmark pass and return the summary."""
    run_id = generate_run_id(f"latency_{sync_strategy}")

    print(f"\n{'=' * 60}")
    print(f"LATENCY BENCHMARK — {sync_strategy.upper()} mode")
    print(f"{'=' * 60}")
    print(f"  Run ID:         {run_id}")
    print(f"  Sync strategy:  {sync_strategy}")
    print(f"  d_model:        {config.d_model}")
    print(f"  d_ff:           {config.d_ff}")
    print(f"  n_heads:        {config.n_heads} (kv: {config.n_kv_heads})")
    print(f"  n_experts:      {config.n_experts} (top-{config.top_k})")
    print(f"  n_layers:       {config.n_layers}")
    print(f"  n_warmup:       {n_warmup}")
    print(f"  n_tokens:       {n_tokens}")
    print()

    # Build model + loop
    print("Building model...")
    loop = InstrumentedDecodeLoop(config, sync_strategy=sync_strategy)

    # Initial hidden state (batch=1, seq=1)
    x = mx.random.normal((1, 1, config.d_model))
    mx.eval(x)

    # Run
    print("Running benchmark...")
    x, breakdowns = loop.run(x, n_tokens=n_tokens, n_warmup=n_warmup)

    # Progress report
    for i, bd in enumerate(breakdowns):
        if (i + 1) % 20 == 0 or i == 0:
            tps = 1000.0 / bd.total_ms if bd.total_ms > 0 else 0
            print(f"  Step {i+1:4d}/{n_tokens}: {bd.total_ms:.2f} ms/token "
                  f"({tps:.1f} tok/s) comm_frac={bd.communication_fraction:.3f}")

    # Summary
    summary = compute_latency_summary(
        run_id=run_id,
        sync_strategy=sync_strategy,
        n_layers=config.n_layers,
        d_model=config.d_model,
        d_ff=config.d_ff,
        breakdowns=breakdowns,
    )

    # Print results
    print(f"\n{'─' * 60}")
    print("RESULTS")
    print(f"{'─' * 60}")
    print(f"  Mean:        {summary.mean_ms_per_token:.2f} ms/token")
    print(f"  P50:         {summary.p50_ms_per_token:.2f} ms/token")
    print(f"  P95:         {summary.p95_ms_per_token:.2f} ms/token")
    print(f"  P99:         {summary.p99_ms_per_token:.2f} ms/token")
    print(f"  TPS:         {summary.tokens_per_second:.1f} tok/s")
    print()
    print("  Communication breakdown:")
    print(f"    Dispatch overhead:  {summary.mean_dispatch_overhead_ms:.3f} ms")
    print(f"    Sync stalls:        {summary.mean_sync_stall_ms:.3f} ms")
    print(f"    Materialization:    {summary.mean_materialization_ms:.3f} ms")
    print()

    if sync_strategy == "eager":
        print("  Compute breakdown:")
        print(f"    Attention:          {summary.mean_attention_ms:.3f} ms")
        print(f"    Experts (MoE):      {summary.mean_expert_ms:.3f} ms")
        print(f"    Routing:            {summary.mean_routing_ms:.3f} ms")
        print(f"    KV cache:           {summary.mean_kv_cache_ms:.3f} ms")
        print()

    print(f"  COMMUNICATION FRACTION: {summary.communication_fraction:.3f}")
    print()

    # Interpretation
    _print_interpretation(summary)

    # Save results
    writer = MetricsWriter(output_dir)

    # Save summary
    summary_path = Path(output_dir) / "latency_summaries.jsonl"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "a") as f:
        f.write(json.dumps(asdict(summary)) + "\n")

    # Save per-step breakdowns
    steps_path = Path(output_dir) / f"{run_id}_latency_steps.jsonl"
    with open(steps_path, "w") as f:
        for bd in breakdowns:
            f.write(json.dumps(bd.to_dict()) + "\n")

    print(f"  Results saved to {output_dir}/")

    return summary


def _print_interpretation(summary: LatencySummary):
    """Print human-readable interpretation of the results."""
    cf = summary.communication_fraction
    print("  Interpretation:")
    if cf > 0.5:
        print(f"    Communication-dominated ({cf:.0%} overhead)")
        print("    -> Optimizing compute won't help much.")
        print("    -> Focus on reducing sync points and dispatch overhead.")
    elif cf > 0.3:
        print(f"    Mixed regime ({cf:.0%} overhead)")
        print("    -> Both communication and compute matter.")
        print("    -> Try 'graph' mode to reduce dispatch overhead.")
    else:
        print(f"    Compute-dominated ({cf:.0%} overhead)")
        print("    -> Standard compute optimization applies.")
        print("    -> Communication is not the bottleneck.")

    if summary.mean_sync_stall_ms > summary.mean_dispatch_overhead_ms * 2:
        print("    Sync-bound: reduce mx.eval() frequency.")
    elif summary.mean_dispatch_overhead_ms > summary.mean_sync_stall_ms * 2:
        print("    Dispatch-bound: fuse operations or use mx.compile().")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Latency-focused decode benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/benchmark_latency.py                          # default (lazy)
  python scripts/benchmark_latency.py --sync_strategy eager    # per-op timing
  python scripts/benchmark_latency.py --sync_strategy graph    # minimum overhead
  python scripts/benchmark_latency.py --mode sweep             # all 3 strategies
""",
    )
    parser.add_argument("--sync_strategy", type=str, default="lazy",
                        choices=["eager", "lazy", "graph"],
                        help="Synchronization strategy")
    parser.add_argument("--mode", type=str, default="single",
                        choices=["single", "sweep"],
                        help="Run single strategy or sweep all three")
    parser.add_argument("--d_model", type=int, default=None)
    parser.add_argument("--d_ff", type=int, default=None)
    parser.add_argument("--n_layers", type=int, default=None)
    parser.add_argument("--n_heads", type=int, default=None)
    parser.add_argument("--n_kv_heads", type=int, default=None)
    parser.add_argument("--head_dim", type=int, default=None)
    parser.add_argument("--n_experts", type=int, default=None)
    parser.add_argument("--n_warmup", type=int, default=10)
    parser.add_argument("--n_tokens", type=int, default=100)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    config = load_config(args)

    if args.mode == "sweep":
        summaries = []
        for strategy in ["eager", "lazy", "graph"]:
            summary = run_benchmark(
                config, strategy, args.n_warmup, args.n_tokens, args.output_dir,
            )
            summaries.append(summary)

        # Comparison
        print(f"\n{'=' * 60}")
        print("SWEEP COMPARISON")
        print(f"{'=' * 60}")
        print(f"  {'Strategy':<10s} {'Mean ms':>10s} {'TPS':>10s} {'Comm%':>10s}")
        print(f"  {'─' * 40}")
        for s in summaries:
            print(f"  {s.sync_strategy:<10s} {s.mean_ms_per_token:>10.2f} "
                  f"{s.tokens_per_second:>10.1f} {s.communication_fraction:>10.1%}")

        if len(summaries) >= 2:
            eager_ms = next((s.mean_ms_per_token for s in summaries if s.sync_strategy == "eager"), None)
            graph_ms = next((s.mean_ms_per_token for s in summaries if s.sync_strategy == "graph"), None)
            if eager_ms and graph_ms and eager_ms > 0:
                tax = eager_ms - graph_ms
                tax_pct = tax / eager_ms
                print(f"\n  Coordination tax (eager - graph): {tax:.2f} ms ({tax_pct:.1%} of eager time)")
                if tax_pct > 0.3:
                    print("  -> Heavy coordination overhead. Graph mode recommended.")
                elif tax_pct > 0.1:
                    print("  -> Moderate coordination overhead. Consider lazy or graph mode.")
                else:
                    print("  -> Low coordination overhead. Sync strategy matters less.")
        print()

    else:
        run_benchmark(
            config, args.sync_strategy, args.n_warmup, args.n_tokens, args.output_dir,
        )


if __name__ == "__main__":
    main()
