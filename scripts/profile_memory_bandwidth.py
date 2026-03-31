#!/usr/bin/env python3
"""
Memory bandwidth profiling: achieved vs theoretical across decode steps.

Measures how bandwidth utilization changes as the KV cache grows.
At the start of decode, weights dominate → low bandwidth utilization.
As the cache grows, cache reads add to the data footprint, potentially
improving bandwidth utilization (more useful data per read cycle).

Usage:
    python scripts/profile_memory_bandwidth.py
    python scripts/profile_memory_bandwidth.py --peak_bandwidth 120 --n_tokens 100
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
from models.attention import KVCache, create_attention_mask
from hybrid.bandwidth_profiler import BandwidthProfiler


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


def main():
    parser = argparse.ArgumentParser(
        description="Profile memory bandwidth across decode steps",
    )
    parser.add_argument("--peak_bandwidth", type=float, default=120.0)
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
    print("MEMORY BANDWIDTH PROFILE")
    print("=" * 60)
    print(f"  d_model:         {config.d_model}")
    print(f"  d_ff:            {config.d_ff}")
    print(f"  n_layers:        {config.n_layers}")
    print(f"  peak_bandwidth:  {args.peak_bandwidth} GB/s")
    print()

    profiler = BandwidthProfiler(
        config, peak_bandwidth_gbps=args.peak_bandwidth,
    )

    # Build model
    stack = TransformerStack(config)
    mx.eval(stack.parameters())
    caches = stack.make_caches()

    x = mx.random.normal((1, 1, config.d_model))
    mx.eval(x)

    # Warmup
    for _ in range(args.n_warmup):
        mask = create_attention_mask(x, caches[0])
        x = stack(x, caches=caches, mask=mask)
        mx.eval(x)

    # Reset
    caches = stack.make_caches()
    x = mx.random.normal((1, 1, config.d_model))
    mx.eval(x)

    # Profile
    records = []
    print(f"  {'Step':>5s} {'ms/tok':>8s} {'Bytes MB':>10s} {'Theory ms':>10s} "
          f"{'BW GB/s':>8s} {'BW%':>6s} {'AI':>6s}")
    print(f"  {'─' * 56}")

    for i in range(args.n_tokens):
        cache_len = caches[0].offset

        t0 = time.perf_counter()
        mask = create_attention_mask(x, caches[0])
        x = stack(x, caches=caches, mask=mask)
        mx.eval(x)
        actual_ms = (time.perf_counter() - t0) * 1e3

        est = profiler.compute_estimates(cache_len)
        actual_s = actual_ms / 1e3
        achieved_gbps = (est.total_bytes / 1e9) / actual_s if actual_s > 0 else 0
        bw_util = achieved_gbps / args.peak_bandwidth if args.peak_bandwidth > 0 else 0

        record = {
            "step": i,
            "cache_len": cache_len,
            "actual_ms": actual_ms,
            "total_bytes": est.total_bytes,
            "theoretical_min_ms": est.theoretical_min_ms,
            "achieved_bandwidth_gbps": achieved_gbps,
            "bandwidth_utilization": bw_util,
            "arithmetic_intensity": est.arithmetic_intensity,
        }
        records.append(record)

        if i % 10 == 0 or i == args.n_tokens - 1:
            print(f"  {i:>5d} {actual_ms:>8.3f} {est.total_bytes/1e6:>10.2f} "
                  f"{est.theoretical_min_ms:>10.4f} {achieved_gbps:>8.1f} "
                  f"{bw_util:>5.1%} {est.arithmetic_intensity:>6.1f}")

    # Summary
    avg_bw = sum(r["achieved_bandwidth_gbps"] for r in records) / len(records)
    avg_util = sum(r["bandwidth_utilization"] for r in records) / len(records)
    print(f"\n  Average achieved bandwidth: {avg_bw:.1f} GB/s ({avg_util:.1%} of peak)")

    # Save
    out_path = Path(args.output_dir) / "bandwidth_profile.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"  Results saved to {out_path}")


if __name__ == "__main__":
    main()
