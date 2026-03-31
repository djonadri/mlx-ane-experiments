#!/usr/bin/env python3
"""
Phase 3 benchmark: production MLX optimization patterns.

Tests the impact of three mlx-lm optimization patterns on decode latency:
  1. mx.async_eval() — token-ahead pipelining
  2. mx.compile() — compiled routing gate and SwiGLU activation
  3. mx.new_stream() — stream isolation

The ablation mode tests each pattern individually and combined,
including Phase 2 baselines (lazy, graph) for fair comparison.

Usage:
    python scripts/benchmark_async.py                           # all optimizations
    python scripts/benchmark_async.py --mode ablation           # test each individually
    python scripts/benchmark_async.py --no-async --no-compile   # stream only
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
from hybrid.optimized_decode_loop import OptimizedDecodeLoop
from hybrid.metrics import compute_latency_summary, generate_run_id, LatencySummary


def load_config(args) -> TransformerConfig:
    """Build TransformerConfig from CLI args (with yaml defaults if available)."""
    config_kwargs = {}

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
            pass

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
    if args.head_dim is not None:
        config_kwargs["head_dim"] = args.head_dim
    if args.n_experts is not None:
        config_kwargs["n_experts"] = args.n_experts

    return TransformerConfig(**config_kwargs)


def run_one(
    label: str,
    loop,
    x: mx.array,
    n_tokens: int,
    n_warmup: int,
    config: TransformerConfig,
) -> LatencySummary:
    """Run one benchmark configuration and print results."""
    run_id = generate_run_id(f"phase3_{label}")
    _, breakdowns = loop.run(x, n_tokens=n_tokens, n_warmup=n_warmup)

    summary = compute_latency_summary(
        run_id=run_id,
        sync_strategy=label,
        n_layers=config.n_layers,
        d_model=config.d_model,
        d_ff=config.d_ff,
        breakdowns=breakdowns,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Phase 3 optimization benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mode", type=str, default="single",
                        choices=["single", "ablation"],
                        help="Run single (all flags) or ablation (each individually)")
    parser.add_argument("--no-async", action="store_true", help="Disable async_eval")
    parser.add_argument("--no-compile", action="store_true", help="Disable compiled ops")
    parser.add_argument("--no-stream", action="store_true", help="Disable stream isolation")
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

    print("=" * 60)
    print("PHASE 3: PRODUCTION MLX OPTIMIZATION BENCHMARK")
    print("=" * 60)
    print(f"  d_model:   {config.d_model}")
    print(f"  d_ff:      {config.d_ff}")
    print(f"  n_layers:  {config.n_layers}")
    print(f"  n_experts: {config.n_experts} (top-{config.top_k})")
    print(f"  n_warmup:  {args.n_warmup}")
    print(f"  n_tokens:  {args.n_tokens}")
    print()

    x = mx.random.normal((1, 1, config.d_model))
    mx.eval(x)

    summaries = []

    if args.mode == "ablation":
        # Run Phase 2 baselines first
        print("--- Phase 2 Baselines ---")
        for strategy in ["lazy", "graph"]:
            loop = InstrumentedDecodeLoop(config, sync_strategy=strategy)
            summary = run_one(f"p2_{strategy}", loop, x, args.n_tokens, args.n_warmup, config)
            summaries.append((f"Phase 2: {strategy}", summary))
            print(f"  {strategy:>10s}: {summary.mean_ms_per_token:.3f} ms/tok "
                  f"({summary.tokens_per_second:.0f} TPS)")

        print()
        print("--- Phase 3 Ablation ---")

        # Individual optimizations
        ablation_configs = [
            ("async only", True, False, False),
            ("compile only", False, True, False),
            ("stream only", False, False, True),
            ("async+compile", True, True, False),
            ("async+stream", True, False, True),
            ("compile+stream", False, True, True),
            ("all combined", True, True, True),
        ]

        for label, use_async, use_compile, use_stream in ablation_configs:
            loop = OptimizedDecodeLoop(
                config,
                use_async=use_async,
                use_compiled_ops=use_compile,
                use_stream=use_stream,
            )
            summary = run_one(label, loop, x, args.n_tokens, args.n_warmup, config)
            summaries.append((f"Phase 3: {label}", summary))
            print(f"  {label:>20s}: {summary.mean_ms_per_token:.3f} ms/tok "
                  f"({summary.tokens_per_second:.0f} TPS) "
                  f"comm={summary.communication_fraction:.3f}")

    else:
        # Single mode — run with specified flags
        loop = OptimizedDecodeLoop(
            config,
            use_async=not args.no_async,
            use_compiled_ops=not args.no_compile,
            use_stream=not args.no_stream,
        )
        summary = run_one(loop.flags_str, loop, x, args.n_tokens, args.n_warmup, config)
        summaries.append((f"Phase 3: {loop.flags_str}", summary))
        print(f"  {loop.flags_str}: {summary.mean_ms_per_token:.3f} ms/tok "
              f"({summary.tokens_per_second:.0f} TPS)")

    # Print comparison table
    print(f"\n{'=' * 60}")
    print("COMPARISON")
    print(f"{'=' * 60}")
    print(f"  {'Configuration':<30s} {'ms/tok':>10s} {'TPS':>10s} {'Comm%':>10s}")
    print(f"  {'─' * 60}")
    for label, s in summaries:
        print(f"  {label:<30s} {s.mean_ms_per_token:>10.3f} {s.tokens_per_second:>10.0f} "
              f"{s.communication_fraction:>10.1%}")

    # Compute Phase 3 vs Phase 2 improvement
    if args.mode == "ablation":
        p2_graph = next((s for l, s in summaries if "graph" in l), None)
        p3_all = next((s for l, s in summaries if "all combined" in l), None)
        if p2_graph and p3_all:
            delta = (p3_all.mean_ms_per_token - p2_graph.mean_ms_per_token) / p2_graph.mean_ms_per_token
            print(f"\n  Phase 3 combined vs Phase 2 graph: {delta:+.1%}")
            if delta < -0.05:
                print("  -> Phase 3 optimizations provide additional improvement!")
            elif delta < 0.05:
                print("  -> Similar performance — Phase 2 graph was already near-optimal.")
            else:
                print("  -> Phase 3 is slower — optimization overhead exceeds benefit at this scale.")
    print()

    # Save results
    output_path = Path(args.output_dir) / "phase3_comparison.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for label, s in summaries:
            d = asdict(s)
            d["label"] = label
            f.write(json.dumps(d) + "\n")
    print(f"  Results saved to {output_path}")


if __name__ == "__main__":
    main()
