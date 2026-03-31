#!/usr/bin/env python3
"""
Phase 5 capstone: full comparison across all configurations with bottleneck analysis.

Runs Phase 2 baselines, Phase 3 optimizations, Phase 4 hybrid configs,
and applies bandwidth/bottleneck analysis to identify the actual limiting
factor for each configuration.

Usage:
    python scripts/benchmark_full_comparison.py
    python scripts/benchmark_full_comparison.py --peak_bandwidth 120
    python scripts/benchmark_full_comparison.py --d_model 128 --d_ff 512 --n_layers 2 --n_heads 4 --n_kv_heads 2 --head_dim 32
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
from hybrid.hybrid_transformer_loop import HybridTransformerDecodeLoop
from hybrid.bandwidth_profiler import BandwidthProfiler
from hybrid.bottleneck_analyzer import BottleneckAnalyzer
from hybrid.metrics import compute_latency_summary, generate_run_id, LatencySummary


def load_config(args) -> TransformerConfig:
    """Build TransformerConfig from CLI args with yaml defaults."""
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

    for key in ["d_model", "d_ff", "n_layers", "n_heads", "n_kv_heads", "head_dim", "n_experts"]:
        val = getattr(args, key, None)
        if val is not None:
            config_kwargs[key] = val

    return TransformerConfig(**config_kwargs)


def run_one(label, loop, x, n_tokens, n_warmup, config) -> LatencySummary:
    """Run one benchmark configuration."""
    run_id = generate_run_id(f"phase5_{label}")
    _, breakdowns = loop.run(x, n_tokens=n_tokens, n_warmup=n_warmup)
    return compute_latency_summary(
        run_id=run_id, sync_strategy=label,
        n_layers=config.n_layers, d_model=config.d_model,
        d_ff=config.d_ff, breakdowns=breakdowns,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Phase 5: Full comparison with bottleneck analysis",
    )
    parser.add_argument("--peak_bandwidth", type=float, default=120.0,
                        help="Peak memory bandwidth in GB/s (default: 120 for M4)")
    parser.add_argument("--model_dir", default="exported")
    parser.add_argument("--compute_units", default="CPU_AND_NE")
    parser.add_argument("--d_model", type=int, default=None)
    parser.add_argument("--d_ff", type=int, default=None)
    parser.add_argument("--n_layers", type=int, default=None)
    parser.add_argument("--n_heads", type=int, default=None)
    parser.add_argument("--n_kv_heads", type=int, default=None)
    parser.add_argument("--head_dim", type=int, default=None)
    parser.add_argument("--n_experts", type=int, default=None)
    parser.add_argument("--n_warmup", type=int, default=10)
    parser.add_argument("--n_tokens", type=int, default=50)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    config = load_config(args)
    weights_path = Path(args.model_dir) / "model_weights.safetensors"
    wp = str(weights_path) if weights_path.exists() else None

    print("=" * 70)
    print("PHASE 5: FULL COMPARISON WITH BOTTLENECK ANALYSIS")
    print("=" * 70)
    print(f"  d_model:         {config.d_model}")
    print(f"  d_ff:            {config.d_ff}")
    print(f"  n_layers:        {config.n_layers}")
    print(f"  n_experts:       {config.n_experts} (top-{config.top_k})")
    print(f"  peak_bandwidth:  {args.peak_bandwidth} GB/s")
    print()

    # --- Bandwidth estimate ---
    profiler = BandwidthProfiler(
        config,
        peak_bandwidth_gbps=args.peak_bandwidth,
    )
    est = profiler.compute_estimates(cache_len=args.n_tokens // 2)
    print("--- Bandwidth Estimates (mid-sequence) ---")
    print(f"  Total weight bytes:     {est.total_bytes / 1e6:.2f} MB")
    print(f"  Attention weights:      {est.attention_weight_bytes / 1e6:.2f} MB")
    print(f"  Expert weights (top-k): {est.expert_weight_bytes / 1e6:.2f} MB")
    print(f"  Shared expert weights:  {est.shared_expert_weight_bytes / 1e6:.2f} MB")
    print(f"  KV cache:               {est.kv_cache_bytes / 1e6:.2f} MB")
    print(f"  Arithmetic intensity:   {est.arithmetic_intensity:.1f} FLOP/byte")
    print(f"  Theoretical minimum:    {est.theoretical_min_ms:.4f} ms/token")
    if est.arithmetic_intensity < 10:
        print("  -> Memory-bandwidth bound (as expected for batch=1 decode)")
    print()

    # --- Run all configurations ---
    x = mx.random.normal((1, 1, config.d_model))
    mx.eval(x)

    summaries = {}

    # Phase 2: sync strategies
    print("--- Phase 2: Sync Strategies ---")
    for strategy in ["eager", "lazy", "graph"]:
        loop = InstrumentedDecodeLoop(config, sync_strategy=strategy)
        s = run_one(f"p2_{strategy}", loop, x, args.n_tokens, args.n_warmup, config)
        summaries[f"P2: {strategy}"] = s
        print(f"  {strategy:>8s}: {s.mean_ms_per_token:.3f} ms/tok ({s.tokens_per_second:.0f} TPS)")

    # Phase 3: optimizations
    print("\n--- Phase 3: MLX Optimizations ---")
    for label, async_, compile_, stream_ in [
        ("async only", True, False, False),
        ("all combined", True, True, True),
    ]:
        loop = OptimizedDecodeLoop(
            config, use_async=async_, use_compiled_ops=compile_, use_stream=stream_,
        )
        s = run_one(f"p3_{label}", loop, x, args.n_tokens, args.n_warmup, config)
        summaries[f"P3: {label}"] = s
        print(f"  {label:>15s}: {s.mean_ms_per_token:.3f} ms/tok ({s.tokens_per_second:.0f} TPS)")

    # Phase 4: hybrid (if models available)
    print("\n--- Phase 4: Hybrid MLX + CoreML ---")
    # All-MLX baseline via hybrid path
    loop = HybridTransformerDecodeLoop(config, coreml_expert_ids=[], weights_path=wp)
    s = run_one("p4_0cml", loop, x, args.n_tokens, args.n_warmup, config)
    summaries["P4: 0 CoreML"] = s
    print(f"  0 CoreML:       {s.mean_ms_per_token:.3f} ms/tok "
          f"mat={s.mean_materialization_ms:.3f}ms ({s.tokens_per_second:.0f} TPS)")

    # Try CoreML configs if models exist
    model_dir = Path(args.model_dir)
    if (model_dir / "layer_0_expert_0.mlpackage").exists():
        for n_cml in [1, config.n_experts]:
            eids = list(range(n_cml))
            loop = HybridTransformerDecodeLoop(
                config, coreml_expert_ids=eids,
                model_dir=args.model_dir, compute_units=args.compute_units,
                weights_path=wp,
            )
            s = run_one(f"p4_{n_cml}cml", loop, x, args.n_tokens, args.n_warmup, config)
            summaries[f"P4: {n_cml} CoreML"] = s
            print(f"  {n_cml} CoreML:       {s.mean_ms_per_token:.3f} ms/tok "
                  f"mat={s.mean_materialization_ms:.3f}ms ({s.tokens_per_second:.0f} TPS)")
    else:
        print("  (CoreML models not found, skipping hybrid configs)")

    # --- Bottleneck Analysis ---
    print(f"\n{'=' * 70}")
    print("BOTTLENECK ANALYSIS")
    print(f"{'=' * 70}")

    analyzer = BottleneckAnalyzer(
        config,
        peak_bandwidth_gbps=args.peak_bandwidth,
        cache_len=args.n_tokens // 2,
    )
    results = analyzer.analyze(summaries)

    print(f"\n  {'Config':<25s} {'ms/tok':>8s} {'Theory':>8s} {'Eff%':>6s} "
          f"{'BW GB/s':>8s} {'BW%':>6s} {'Bottleneck':<25s}")
    print(f"  {'─' * 90}")
    for r in results:
        print(f"  {r.label:<25s} {r.actual_ms:>8.3f} {r.theoretical_min_ms:>8.4f} "
              f"{r.efficiency:>5.1%} {r.achieved_bandwidth_gbps:>8.1f} "
              f"{r.bandwidth_utilization:>5.1%} {r.bottleneck:<25s}")

    # --- Summary insights ---
    print(f"\n{'=' * 70}")
    print("KEY INSIGHTS")
    print(f"{'=' * 70}")

    fastest = min(results, key=lambda r: r.actual_ms)
    slowest = max(results, key=lambda r: r.actual_ms)
    print(f"  Fastest:  {fastest.label} ({fastest.actual_ms:.3f} ms/tok)")
    print(f"  Slowest:  {slowest.label} ({slowest.actual_ms:.3f} ms/tok)")
    print(f"  Speedup:  {slowest.actual_ms / fastest.actual_ms:.1f}x")
    print(f"  Theoretical minimum:  {results[0].theoretical_min_ms:.4f} ms/tok")
    print(f"  Best efficiency:  {fastest.efficiency:.1%} of theoretical")

    ai = est.arithmetic_intensity
    print(f"\n  Arithmetic intensity: {ai:.1f} FLOP/byte")
    if ai < 10:
        print("  -> Decode is MEMORY-BANDWIDTH BOUND")
        print("  -> But coordination overhead still dominates actual time")
        print("  -> Both reducing sync overhead AND improving bandwidth utilization matter")
    print()

    # --- Save results ---
    out_path = Path(args.output_dir) / "phase5_full_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "config": {
            "d_model": config.d_model,
            "d_ff": config.d_ff,
            "n_layers": config.n_layers,
            "n_experts": config.n_experts,
            "peak_bandwidth_gbps": args.peak_bandwidth,
        },
        "bandwidth_estimate": {
            "total_bytes": est.total_bytes,
            "total_flops": est.total_flops,
            "arithmetic_intensity": est.arithmetic_intensity,
            "theoretical_min_ms": est.theoretical_min_ms,
        },
        "results": [
            {
                "label": r.label,
                "actual_ms": r.actual_ms,
                "theoretical_min_ms": r.theoretical_min_ms,
                "efficiency": r.efficiency,
                "achieved_bandwidth_gbps": r.achieved_bandwidth_gbps,
                "bandwidth_utilization": r.bandwidth_utilization,
                "bottleneck": r.bottleneck,
            }
            for r in results
        ],
        "summaries": {
            label: asdict(s) for label, s in summaries.items()
        },
    }
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Results saved to {out_path}")


if __name__ == "__main__":
    main()
