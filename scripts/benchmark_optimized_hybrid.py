#!/usr/bin/env python3
"""
Phase 8: Optimized Compute Units Validation.

Re-runs Phase 4b (decode) and Phase 6 (prefill) benchmarks with ALL and
CPU_AND_GPU compute units to validate whether Phase 7's cu_all optimization
(which reduced raw predict() from 15ms to 2ms) translates to the full
decode/prefill pipeline.

Uses existing .mlpackage models (exported with CPU_AND_NE) and overrides
compute_units at load time — CoreML handles runtime placement.

Usage:
    python scripts/benchmark_optimized_hybrid.py --quick    # d=128, decode only
    python scripts/benchmark_optimized_hybrid.py --sweep    # full d×b×cu matrix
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
from hybrid.optimized_decode_loop import OptimizedDecodeLoop
from hybrid.batched_hybrid_loop import BatchedHybridDecodeLoop
from hybrid.metrics import compute_latency_summary, generate_run_id


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_config(d_model, n_layers=2, head_dim=32, n_experts=4, top_k=2):
    """Build TransformerConfig with sensible defaults scaled from d_model."""
    d_ff = d_model * 4
    n_heads = max(4, d_model // head_dim)
    n_kv_heads = max(2, n_heads // 4)
    return TransformerConfig(
        d_model=d_model, d_ff=d_ff, n_heads=n_heads, head_dim=head_dim,
        n_kv_heads=n_kv_heads, n_experts=n_experts, top_k=top_k,
        shared_expert_d_ff=d_ff, n_layers=n_layers,
    )


# ---------------------------------------------------------------------------
# Decode benchmark (Phase 4b style)
# ---------------------------------------------------------------------------

def benchmark_decode(config, batch_size, n_tokens, n_warmup,
                     model_dir, compute_units, weights_path=None):
    """Run batched hybrid decode and return summary dict."""
    # MLX baseline
    loop_mlx = OptimizedDecodeLoop(
        config, use_async=True, use_compiled_ops=True, use_stream=True,
    )
    x = mx.random.normal((batch_size, 1, config.d_model))
    mx.eval(x)
    _, bd_mlx = loop_mlx.run(x, n_tokens=n_tokens, n_warmup=n_warmup)
    mlx_summary = compute_latency_summary(
        run_id=generate_run_id("mlx"),
        sync_strategy="mlx_all",
        n_layers=config.n_layers,
        d_model=config.d_model,
        d_ff=config.d_ff,
        breakdowns=bd_mlx,
    )

    # Hybrid with specified compute_units
    wp = str(weights_path) if weights_path and Path(weights_path).exists() else None
    loop_hybrid = BatchedHybridDecodeLoop(
        config, use_coreml=True,
        model_dir=model_dir, compute_units=compute_units,
        weights_path=wp,
    )
    x2 = mx.random.normal((batch_size, 1, config.d_model))
    mx.eval(x2)
    _, bd_hybrid = loop_hybrid.run(x2, n_tokens=n_tokens, n_warmup=n_warmup)
    hybrid_summary = compute_latency_summary(
        run_id=generate_run_id("hybrid"),
        sync_strategy=f"batched_{compute_units}",
        n_layers=config.n_layers,
        d_model=config.d_model,
        d_ff=config.d_ff,
        breakdowns=bd_hybrid,
    )

    return {
        "mlx_ms": round(mlx_summary.mean_ms_per_token, 3),
        "hybrid_ms": round(hybrid_summary.mean_ms_per_token, 3),
        "bridge_ms": round(hybrid_summary.mean_materialization_ms, 3),
        "n_groups": loop_hybrid.n_coreml_groups_loaded,
    }


# ---------------------------------------------------------------------------
# Prefill benchmark (Phase 6 style)
# ---------------------------------------------------------------------------

def benchmark_prefill(config, seq_len, model_path, compute_units,
                      weights_path=None, batch_size=1,
                      n_warmup=5, n_iterations=20):
    """Run CoreML prefill with specified compute_units and compare to MLX."""
    from hybrid.prefill_decode_loop import PrefillDecodeLoop

    # MLX baseline
    mx.random.seed(42)
    stack = TransformerStack(config)
    mx.eval(stack.parameters())
    x = mx.random.normal((batch_size, seq_len, config.d_model))
    mx.eval(x)

    for _ in range(n_warmup):
        caches = stack.make_caches()
        out = stack(x, caches=caches)
        mx.eval(out)

    mlx_times = []
    for _ in range(n_iterations):
        caches = stack.make_caches()
        t0 = time.perf_counter()
        out = stack(x, caches=caches)
        mx.eval(out)
        t1 = time.perf_counter()
        mlx_times.append((t1 - t0) * 1e3)
    mlx_times.sort()
    mlx_mean = sum(mlx_times) / len(mlx_times)

    # CoreML with specified compute_units
    wp = str(weights_path) if weights_path and Path(weights_path).exists() else None
    loop = PrefillDecodeLoop(
        config, model_path=model_path, weights_path=wp,
        compute_units=compute_units,
    )

    for _ in range(n_warmup):
        loop.reset()
        loop.prefill_coreml(x)

    coreml_times = []
    last_metrics = None
    for _ in range(n_iterations):
        loop.reset()
        t0 = time.perf_counter()
        _, metrics = loop.prefill_coreml(x)
        t1 = time.perf_counter()
        coreml_times.append((t1 - t0) * 1e3)
        last_metrics = metrics
    coreml_times.sort()
    coreml_mean = sum(coreml_times) / len(coreml_times)

    speedup = mlx_mean / coreml_mean if coreml_mean > 0 else 0

    return {
        "mlx_ms": round(mlx_mean, 3),
        "coreml_ms": round(coreml_mean, 3),
        "predict_ms": round(last_metrics.coreml_predict_ms, 3) if last_metrics else 0,
        "bridge_ms": round(last_metrics.overhead_ms, 3) if last_metrics else 0,
        "speedup": round(speedup, 3),
    }


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def ensure_expert_group_exported(config, output_dir):
    """Export expert group models if not already cached."""
    model_dir = Path(output_dir) / f"d{config.d_model}"
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / "layer_0_expert_group.mlpackage"
    if not path.exists():
        from scripts.export_expert_group import export_expert_groups
        export_expert_groups(config, str(model_dir))
    return str(model_dir)


def ensure_prefill_exported(config, seq_len, output_dir):
    """Export prefill model if not already cached."""
    model_dir = Path(output_dir) / f"d{config.d_model}"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"prefill_d{config.d_model}_s{seq_len}.mlpackage"
    if not model_path.exists():
        from scripts.export_prefill_model import export_prefill_model
        export_prefill_model(config, seq_len, str(model_dir))
    return str(model_path)


# ---------------------------------------------------------------------------
# Sweep runners
# ---------------------------------------------------------------------------

CU_VARIANTS = ["CPU_AND_NE", "ALL", "CPU_AND_GPU"]


def run_decode_sweep(d_models, batch_sizes, n_tokens, n_warmup, output_dir):
    """Run Phase 4b-style decode across d_model × batch × compute_units."""
    results = []

    for d_model in d_models:
        config = make_config(d_model)
        model_dir = ensure_expert_group_exported(config, output_dir)
        weights_path = Path(model_dir) / "model_weights.safetensors"

        for batch_size in batch_sizes:
            for cu in CU_VARIANTS:
                label = f"d={d_model:>5d} B={batch_size:>3d} cu={cu:<12s}"
                print(f"  {label} ... ", end="", flush=True)

                try:
                    r = benchmark_decode(
                        config, batch_size, n_tokens, n_warmup,
                        model_dir, cu, weights_path,
                    )
                    delta = r["hybrid_ms"] - r["mlx_ms"]
                    pct = delta / r["mlx_ms"] * 100 if r["mlx_ms"] > 0 else 0
                    winner = "CoreML" if delta < 0 else "MLX"
                    marker = "<-" if winner == "CoreML" else ""

                    print(f"MLX={r['mlx_ms']:>7.3f}  "
                          f"Hybrid={r['hybrid_ms']:>7.3f}  "
                          f"delta={delta:>+7.3f} ({pct:>+5.1f}%)  {marker}")

                    results.append({
                        "type": "decode",
                        "d_model": d_model,
                        "batch_size": batch_size,
                        "compute_units": cu,
                        **r,
                        "delta_ms": round(delta, 3),
                        "delta_pct": round(pct, 1),
                        "winner": winner,
                    })
                except Exception as e:
                    print(f"FAILED: {e}")
                    results.append({
                        "type": "decode",
                        "d_model": d_model,
                        "batch_size": batch_size,
                        "compute_units": cu,
                        "error": str(e),
                    })

    return results


def run_prefill_sweep(d_models, seq_lens, n_warmup, n_iterations, output_dir):
    """Run Phase 6-style prefill across d_model × seq_len × compute_units."""
    results = []

    for d_model in d_models:
        config = make_config(d_model)
        model_dir = Path(output_dir) / f"d{d_model}"
        weights_path = model_dir / f"prefill_d{d_model}_weights.safetensors"

        for seq_len in seq_lens:
            # Export once (models are CU-agnostic at load time)
            model_path = ensure_prefill_exported(config, seq_len, output_dir)

            for cu in CU_VARIANTS:
                label = f"d={d_model:>5d} S={seq_len:>5d} cu={cu:<12s}"
                print(f"  {label} ... ", end="", flush=True)

                try:
                    r = benchmark_prefill(
                        config, seq_len, model_path, cu,
                        weights_path, n_warmup=n_warmup,
                        n_iterations=n_iterations,
                    )
                    winner = "CoreML" if r["speedup"] > 1 else "MLX"
                    marker = "<-" if winner == "CoreML" else ""

                    print(f"MLX={r['mlx_ms']:>8.2f}ms  "
                          f"CoreML={r['coreml_ms']:>8.2f}ms  "
                          f"speedup={r['speedup']:.2f}x  {marker}")

                    results.append({
                        "type": "prefill",
                        "d_model": d_model,
                        "seq_len": seq_len,
                        "compute_units": cu,
                        **r,
                        "winner": winner,
                    })
                except Exception as e:
                    print(f"FAILED: {e}")
                    results.append({
                        "type": "prefill",
                        "d_model": d_model,
                        "seq_len": seq_len,
                        "compute_units": cu,
                        "error": str(e),
                    })

    return results


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def compute_analysis(results):
    """Compare CU variants against CPU_AND_NE baseline for each config."""
    analysis = {"decode": {}, "prefill": {}}

    # Group decode results
    decode = [r for r in results if r.get("type") == "decode" and "error" not in r]
    for r in decode:
        key = f"d{r['d_model']}_B{r['batch_size']}"
        if key not in analysis["decode"]:
            analysis["decode"][key] = {}
        analysis["decode"][key][r["compute_units"]] = {
            "hybrid_ms": r["hybrid_ms"],
            "mlx_ms": r["mlx_ms"],
        }

    # Group prefill results
    prefill = [r for r in results if r.get("type") == "prefill" and "error" not in r]
    for r in prefill:
        key = f"d{r['d_model']}_S{r['seq_len']}"
        if key not in analysis["prefill"]:
            analysis["prefill"][key] = {}
        analysis["prefill"][key][r["compute_units"]] = {
            "coreml_ms": r["coreml_ms"],
            "predict_ms": r["predict_ms"],
            "mlx_ms": r["mlx_ms"],
            "speedup": r["speedup"],
        }

    # Compute improvements vs CPU_AND_NE
    improvements = []
    for config_key, cus in analysis["decode"].items():
        baseline = cus.get("CPU_AND_NE", {}).get("hybrid_ms")
        if baseline:
            for cu_name, vals in cus.items():
                if cu_name != "CPU_AND_NE":
                    delta = vals["hybrid_ms"] - baseline
                    pct = delta / baseline * 100
                    improvements.append({
                        "type": "decode",
                        "config": config_key,
                        "compute_units": cu_name,
                        "baseline_ms": baseline,
                        "optimized_ms": vals["hybrid_ms"],
                        "mlx_ms": vals["mlx_ms"],
                        "improvement_pct": round(pct, 1),
                    })

    for config_key, cus in analysis["prefill"].items():
        baseline = cus.get("CPU_AND_NE", {}).get("coreml_ms")
        if baseline:
            for cu_name, vals in cus.items():
                if cu_name != "CPU_AND_NE":
                    delta = vals["coreml_ms"] - baseline
                    pct = delta / baseline * 100
                    improvements.append({
                        "type": "prefill",
                        "config": config_key,
                        "compute_units": cu_name,
                        "baseline_coreml_ms": baseline,
                        "optimized_coreml_ms": vals["coreml_ms"],
                        "mlx_ms": vals["mlx_ms"],
                        "improvement_pct": round(pct, 1),
                        "optimized_speedup": vals["speedup"],
                    })

    return {"per_config": analysis, "improvements": improvements}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 8: Optimized compute units validation",
    )
    parser.add_argument("--quick", action="store_true",
                        help="Quick smoke test: d=128 decode only")
    parser.add_argument("--sweep", action="store_true",
                        help="Full sweep: decode + prefill across all configs")
    parser.add_argument("--decode_only", action="store_true",
                        help="Run decode sweep only")
    parser.add_argument("--prefill_only", action="store_true",
                        help="Run prefill sweep only")
    parser.add_argument("--n_tokens", type=int, default=30)
    parser.add_argument("--n_warmup", type=int, default=5)
    parser.add_argument("--n_iterations", type=int, default=20)
    parser.add_argument("--output_dir", type=str, default="exported")
    args = parser.parse_args()

    print("=" * 70)
    print("PHASE 8: OPTIMIZED COMPUTE UNITS VALIDATION")
    print("=" * 70)
    print(f"  Compute unit variants: {CU_VARIANTS}")
    print()

    all_results = []

    if args.quick:
        # Quick: d=128, B=1, decode only
        d_models = [128]
        batch_sizes = [1]
        print("--- DECODE (d=128, B=1) ---")
        decode_results = run_decode_sweep(
            d_models, batch_sizes, args.n_tokens, args.n_warmup, args.output_dir,
        )
        all_results.extend(decode_results)

    elif args.sweep:
        decode_d_models = [128, 512, 2048]
        decode_batch_sizes = [1, 8, 32]
        prefill_d_models = [128, 512, 2048]
        prefill_seq_lens = [32, 128, 512]

        if not args.prefill_only:
            print("--- DECODE SWEEP ---")
            decode_results = run_decode_sweep(
                decode_d_models, decode_batch_sizes,
                args.n_tokens, args.n_warmup, args.output_dir,
            )
            all_results.extend(decode_results)
            print()

        if not args.decode_only:
            print("--- PREFILL SWEEP ---")
            prefill_results = run_prefill_sweep(
                prefill_d_models, prefill_seq_lens,
                args.n_warmup, args.n_iterations, args.output_dir,
            )
            all_results.extend(prefill_results)

    else:
        parser.print_help()
        return

    # Analysis
    analysis = compute_analysis(all_results)

    # Print improvement summary
    print(f"\n{'=' * 70}")
    print("IMPROVEMENT vs CPU_AND_NE BASELINE")
    print(f"{'=' * 70}")

    for imp in analysis["improvements"]:
        if imp["type"] == "decode":
            print(f"  {imp['config']:>12s}  {imp['compute_units']:<12s}  "
                  f"hybrid: {imp['baseline_ms']:.3f} → {imp['optimized_ms']:.3f}ms  "
                  f"({imp['improvement_pct']:>+5.1f}%)  "
                  f"MLX={imp['mlx_ms']:.3f}")
        else:
            print(f"  {imp['config']:>12s}  {imp['compute_units']:<12s}  "
                  f"coreml: {imp['baseline_coreml_ms']:.2f} → {imp['optimized_coreml_ms']:.2f}ms  "
                  f"({imp['improvement_pct']:>+5.1f}%)  "
                  f"speedup={imp['optimized_speedup']:.2f}x")

    # Save results
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / "phase8_optimized_hybrid.json"
    output = {
        "sweep_config": {
            "compute_unit_variants": CU_VARIANTS,
            "n_tokens": args.n_tokens,
            "n_warmup": args.n_warmup,
            "n_iterations": args.n_iterations,
            "note": "Load-time CU override on models exported with CPU_AND_NE",
        },
        "results": all_results,
        "analysis": analysis,
    }
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to {out_path}")


if __name__ == "__main__":
    main()
