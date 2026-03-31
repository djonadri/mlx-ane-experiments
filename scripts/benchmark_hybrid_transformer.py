#!/usr/bin/env python3
"""
Phase 4 benchmark: hybrid MLX + CoreML/ANE expert dispatch.

Sweeps over different numbers of CoreML experts to find the crossover
point where ANE offloading helps vs hurts at batch=1 decode.

Includes Phase 2/3 baselines for fair comparison.

Usage:
    python scripts/benchmark_hybrid_transformer.py                         # single config
    python scripts/benchmark_hybrid_transformer.py --mode sweep            # full sweep
    python scripts/benchmark_hybrid_transformer.py --coreml_experts 0 1    # specific experts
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
from hybrid.hybrid_transformer_loop import HybridTransformerDecodeLoop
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

    for key in ["d_model", "d_ff", "n_layers", "n_heads", "n_kv_heads", "head_dim", "n_experts"]:
        val = getattr(args, key, None)
        if val is not None:
            config_kwargs[key] = val

    return TransformerConfig(**config_kwargs)


def run_one(label, loop, x, n_tokens, n_warmup, config) -> LatencySummary:
    """Run one benchmark configuration and return summary."""
    run_id = generate_run_id(f"phase4_{label}")
    _, breakdowns = loop.run(x, n_tokens=n_tokens, n_warmup=n_warmup)
    return compute_latency_summary(
        run_id=run_id,
        sync_strategy=label,
        n_layers=config.n_layers,
        d_model=config.d_model,
        d_ff=config.d_ff,
        breakdowns=breakdowns,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Phase 4 hybrid MLX + CoreML benchmark",
    )
    parser.add_argument("--mode", default="single", choices=["single", "sweep"])
    parser.add_argument("--coreml_experts", type=int, nargs="*", default=[0, 1])
    parser.add_argument("--model_dir", default="exported")
    parser.add_argument("--compute_units", default="CPU_AND_NE",
                        choices=["CPU_AND_NE", "ALL", "CPU_ONLY"])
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

    print("=" * 60)
    print("PHASE 4: HYBRID MLX + COREML BENCHMARK")
    print("=" * 60)
    print(f"  d_model:        {config.d_model}")
    print(f"  d_ff:           {config.d_ff}")
    print(f"  n_layers:       {config.n_layers}")
    print(f"  n_experts:      {config.n_experts} (top-{config.top_k})")
    print(f"  model_dir:      {args.model_dir}")
    print(f"  compute_units:  {args.compute_units}")
    print()

    x = mx.random.normal((1, 1, config.d_model))
    mx.eval(x)

    summaries = []

    if args.mode == "sweep":
        # Phase 2/3 baselines
        print("--- Baselines ---")

        loop = InstrumentedDecodeLoop(config, sync_strategy="graph")
        s = run_one("p2_graph", loop, x, args.n_tokens, args.n_warmup, config)
        summaries.append(("Phase 2: graph", s))
        print(f"  Phase 2 graph:  {s.mean_ms_per_token:.3f} ms/tok "
              f"({s.tokens_per_second:.0f} TPS)")

        loop = OptimizedDecodeLoop(
            config, use_async=True, use_compiled_ops=True, use_stream=True,
        )
        s = run_one("p3_all", loop, x, args.n_tokens, args.n_warmup, config)
        summaries.append(("Phase 3: all", s))
        print(f"  Phase 3 all:    {s.mean_ms_per_token:.3f} ms/tok "
              f"({s.tokens_per_second:.0f} TPS)")

        # Phase 4: hybrid with varying CoreML expert counts
        print()
        print("--- Hybrid Sweep ---")

        # 0 CoreML experts (all MLX, uses standard SparseMoEBlock path)
        loop = HybridTransformerDecodeLoop(
            config, coreml_expert_ids=[], weights_path=wp,
        )
        s = run_one("hybrid_0cml", loop, x, args.n_tokens, args.n_warmup, config)
        summaries.append(("Hybrid: 0 CoreML", s))
        print(f"  0 CoreML:       {s.mean_ms_per_token:.3f} ms/tok "
              f"mat={s.mean_materialization_ms:.3f}ms ({s.tokens_per_second:.0f} TPS)")

        # Incremental CoreML expert configs
        for n_cml in range(1, config.n_experts + 1):
            eids = list(range(n_cml))
            loop = HybridTransformerDecodeLoop(
                config,
                coreml_expert_ids=eids,
                model_dir=args.model_dir,
                compute_units=args.compute_units,
                weights_path=wp,
            )
            n_loaded = loop.n_coreml_experts_loaded
            s = run_one(f"hybrid_{n_cml}cml", loop, x, args.n_tokens, args.n_warmup, config)
            summaries.append((f"Hybrid: {n_cml} CoreML ({n_loaded} loaded)", s))
            print(f"  {n_cml} CoreML ({n_loaded} loaded): "
                  f"{s.mean_ms_per_token:.3f} ms/tok "
                  f"mat={s.mean_materialization_ms:.3f}ms ({s.tokens_per_second:.0f} TPS)")

    else:
        # Single configuration
        loop = HybridTransformerDecodeLoop(
            config,
            coreml_expert_ids=args.coreml_experts,
            model_dir=args.model_dir,
            compute_units=args.compute_units,
            weights_path=wp,
        )
        eids = args.coreml_experts
        n_loaded = loop.n_coreml_experts_loaded
        s = run_one(f"hybrid_{len(eids)}cml", loop, x, args.n_tokens, args.n_warmup, config)
        summaries.append((f"Hybrid: experts={eids} ({n_loaded} loaded)", s))
        print(f"  experts={eids} ({n_loaded} loaded): "
              f"{s.mean_ms_per_token:.3f} ms/tok ({s.tokens_per_second:.0f} TPS)")

    # Comparison table
    print(f"\n{'=' * 60}")
    print("COMPARISON")
    print(f"{'=' * 60}")
    print(f"  {'Config':<35s} {'ms/tok':>8s} {'TPS':>8s} {'Mat ms':>8s} {'Comm%':>8s}")
    print(f"  {'─' * 67}")
    for label, s in summaries:
        print(f"  {label:<35s} {s.mean_ms_per_token:>8.3f} "
              f"{s.tokens_per_second:>8.0f} "
              f"{s.mean_materialization_ms:>8.3f} "
              f"{s.communication_fraction:>8.1%}")

    # Save
    out_path = Path(args.output_dir) / "phase4_comparison.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for label, s in summaries:
            d = asdict(s)
            d["label"] = label
            f.write(json.dumps(d) + "\n")
    print(f"\n  Results saved to {out_path}")


if __name__ == "__main__":
    main()
