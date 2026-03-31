#!/usr/bin/env python3
"""
Phase 7: CoreML optimization knobs A/B benchmark.

Tests whether the ~10ms predict() overhead is caused by:
  (a) RangeDim shape re-specialization → EnumeratedShapes
  (b) Missing load-time hints → FastPrediction / Infrequent
  (c) ANE not being used → compute_units sweep
  (d) Structural CoreML runtime cost → nothing can fix it

Isolates raw predict() time from the full decode loop to measure
each knob's effect independently.

Usage:
    python scripts/benchmark_coreml_knobs.py --quick           # d=128, batch=1
    python scripts/benchmark_coreml_knobs.py --d_model 128     # all batches+variants
    python scripts/benchmark_coreml_knobs.py --sweep           # full 3x3x12 matrix
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

try:
    import coremltools as ct
    HAS_COREML = True
except ImportError:
    HAS_COREML = False

from models.transformer_block import TransformerConfig
from hybrid.coreml_runner import (
    CoreMLExpertGroup,
    CoreMLExpertGroupCompiled,
    COMPUTE_UNIT_MAP,
)


# ---------------------------------------------------------------------------
# Variant definitions
# ---------------------------------------------------------------------------

def build_optimization_hints(strategy: str | None) -> dict | None:
    """Build optimization_hints dict from strategy name."""
    if not HAS_COREML or strategy is None:
        return None

    if strategy == "fast_predict":
        return {
            "specializationStrategy": ct.SpecializationStrategy.FastPrediction,
        }
    elif strategy == "infrequent":
        return {
            "reshapeFrequency": ct.ReshapeFrequency.Infrequent,
        }
    elif strategy == "all_hints":
        return {
            "specializationStrategy": ct.SpecializationStrategy.FastPrediction,
            "reshapeFrequency": ct.ReshapeFrequency.Infrequent,
        }
    return None


@dataclass
class VariantConfig:
    """Configuration for a single benchmark variant."""
    name: str
    shape_type: str   # "range" or "enum"
    hints: str | None  # None, "fast_predict", "infrequent", "all_hints"
    model_type: str   # "MLModel" or "Compiled"
    compute_units: str  # "CPU_AND_NE", "ALL", "CPU_AND_GPU", "CPU_ONLY"
    hypothesis: str   # which hypothesis this tests


VARIANTS = [
    VariantConfig("baseline", "range", None, "MLModel", "CPU_AND_NE", "—"),
    VariantConfig("enum_shapes", "enum", None, "MLModel", "CPU_AND_NE", "(a) shape re-specialization"),
    VariantConfig("fast_predict", "range", "fast_predict", "MLModel", "CPU_AND_NE", "(b) specialization strategy"),
    VariantConfig("infrequent", "range", "infrequent", "MLModel", "CPU_AND_NE", "(b) reshape frequency"),
    VariantConfig("all_hints", "range", "all_hints", "MLModel", "CPU_AND_NE", "(b) combined hints"),
    VariantConfig("enum_hints", "enum", "all_hints", "MLModel", "CPU_AND_NE", "(a)+(b) combined"),
    VariantConfig("compiled", "enum", None, "Compiled", "CPU_AND_NE", "compile overhead"),
    VariantConfig("compiled_hints", "enum", "all_hints", "Compiled", "CPU_AND_NE", "all load-time opts"),
    VariantConfig("cu_all", "range", None, "MLModel", "ALL", "(c) let CoreML choose"),
    VariantConfig("cu_cpu_gpu", "range", None, "MLModel", "CPU_AND_GPU", "(c) GPU without ANE"),
    VariantConfig("cu_cpu_only", "range", None, "MLModel", "CPU_ONLY", "(c) CPU-only baseline"),
    VariantConfig("full_optimized", "enum", "all_hints", "Compiled", "ALL", "best possible"),
]


# ---------------------------------------------------------------------------
# Config / export helpers
# ---------------------------------------------------------------------------

def make_config(d_model, n_experts=4, top_k=2, n_layers=2, head_dim=32):
    """Build TransformerConfig with sensible defaults."""
    d_ff = d_model * 4
    n_heads = max(4, d_model // head_dim)
    n_kv_heads = max(2, n_heads // 4)
    return TransformerConfig(
        d_model=d_model, d_ff=d_ff, n_heads=n_heads, head_dim=head_dim,
        n_kv_heads=n_kv_heads, n_experts=n_experts, top_k=top_k,
        shared_expert_d_ff=d_ff, n_layers=n_layers,
    )


def ensure_models_exported(config, output_dir):
    """Export both RangeDim and EnumeratedShapes model variants."""
    from scripts.export_expert_group import export_expert_groups

    output_dir = Path(output_dir)

    # RangeDim variant (baseline)
    range_path = output_dir / "layer_0_expert_group.mlpackage"
    if not range_path.exists():
        print(f"\n--- Exporting RangeDim models (d={config.d_model}) ---")
        export_expert_groups(config, output_dir)

    # EnumeratedShapes variant
    enum_path = output_dir / "layer_0_expert_group_enum.mlpackage"
    if not enum_path.exists():
        print(f"\n--- Exporting EnumeratedShapes models (d={config.d_model}) ---")
        export_expert_groups(
            config, output_dir,
            use_enumerated_shapes=True,
            compile_model=True,
            output_suffix="_enum",
        )

    # Discover output name from the RangeDim model (needed for CompiledMLModel)
    output_name = None
    if HAS_COREML:
        m = ct.models.MLModel(str(range_path))
        spec = m.get_spec()
        output_name = spec.description.output[0].name
        del m

    return output_name


def load_runner(variant: VariantConfig, output_dir: Path, output_name: str):
    """Load the appropriate runner for a variant."""
    suffix = "_enum" if variant.shape_type == "enum" else ""
    hints = build_optimization_hints(variant.hints)

    if variant.model_type == "Compiled":
        model_path = output_dir / f"layer_0_expert_group{suffix}.mlmodelc"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Compiled model not found: {model_path}. "
                f"Re-export with --compile flag."
            )
        return CoreMLExpertGroupCompiled(
            model_path,
            compute_units=variant.compute_units,
            output_name=output_name,
            optimization_hints=hints,
        )
    else:
        model_path = output_dir / f"layer_0_expert_group{suffix}.mlpackage"
        return CoreMLExpertGroup(
            model_path,
            compute_units=variant.compute_units,
            optimization_hints=hints,
        )


# ---------------------------------------------------------------------------
# Microbenchmark
# ---------------------------------------------------------------------------

def benchmark_predict(
    runner,
    batch_size: int,
    d_model: int,
    n_experts: int,
    n_warmup: int = 10,
    n_iterations: int = 50,
) -> dict:
    """Benchmark raw predict() call, bypassing MLX bridge."""
    np.random.seed(42)
    x_np = np.random.randn(batch_size, 1, d_model).astype(np.float32)
    w_np = np.random.randn(batch_size, 1, n_experts).astype(np.float32)
    # Normalize expert weights to valid softmax-like distribution
    w_np = np.abs(w_np)
    w_np = w_np / w_np.sum(axis=-1, keepdims=True)

    # Warmup
    for _ in range(n_warmup):
        _ = runner(x_np, w_np)

    # Measure
    times = []
    for _ in range(n_iterations):
        t0 = time.perf_counter()
        _ = runner(x_np, w_np)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e3)

    return {
        "predict_ms_mean": statistics.mean(times),
        "predict_ms_p50": statistics.median(times),
        "predict_ms_p95": sorted(times)[int(0.95 * len(times))],
        "predict_ms_min": min(times),
        "predict_ms_max": max(times),
    }


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def run_benchmark(
    d_models: list[int],
    batch_sizes: list[int],
    variants: list[VariantConfig],
    n_layers: int,
    n_experts: int,
    n_warmup: int,
    n_iterations: int,
    output_dir: str,
    results_dir: str,
):
    """Run the full benchmark matrix."""
    results = []
    output_dir = Path(output_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    for d_model in d_models:
        config = make_config(d_model, n_experts=n_experts, n_layers=n_layers)
        model_dir = output_dir / f"d{d_model}"

        # Export all model variants
        print(f"\n{'='*70}")
        print(f"d_model = {d_model}")
        print(f"{'='*70}")
        output_name = ensure_models_exported(config, model_dir)

        for batch_size in batch_sizes:
            print(f"\n  batch_size = {batch_size}")
            print(f"  {'-'*50}")

            for variant in variants:
                try:
                    runner = load_runner(variant, model_dir, output_name)
                except (FileNotFoundError, Exception) as e:
                    print(f"    {variant.name:20s}  SKIP ({e})")
                    results.append({
                        "d_model": d_model,
                        "batch_size": batch_size,
                        "variant": variant.name,
                        "shape_type": variant.shape_type,
                        "hints": variant.hints,
                        "model_type": variant.model_type,
                        "compute_units": variant.compute_units,
                        "error": str(e),
                    })
                    continue

                timing = benchmark_predict(
                    runner,
                    batch_size=batch_size,
                    d_model=d_model,
                    n_experts=n_experts,
                    n_warmup=n_warmup,
                    n_iterations=n_iterations,
                )

                result = {
                    "d_model": d_model,
                    "batch_size": batch_size,
                    "variant": variant.name,
                    "shape_type": variant.shape_type,
                    "hints": variant.hints,
                    "model_type": variant.model_type,
                    "compute_units": variant.compute_units,
                    **timing,
                }
                results.append(result)

                ms = timing["predict_ms_mean"]
                print(f"    {variant.name:20s}  {ms:8.3f} ms")

                # Free runner to release CoreML model resources
                del runner

    # Analysis: compute improvement vs baseline
    analysis = compute_analysis(results)

    # Save results
    output = {
        "sweep_config": {
            "d_models": d_models,
            "batch_sizes": batch_sizes,
            "variants": [v.name for v in variants],
            "n_layers": n_layers,
            "n_experts": n_experts,
            "n_warmup": n_warmup,
            "n_iterations": n_iterations,
            "phase": "7_coreml_knobs",
        },
        "results": results,
        "analysis": analysis,
    }

    out_path = results_dir / "phase7_coreml_knobs.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved results to {out_path}")

    # Print summary table
    print_summary(results, d_models, batch_sizes)

    return results


def compute_analysis(results):
    """Compute per-config improvement vs baseline."""
    analysis = {}

    # Group by (d_model, batch_size)
    configs = set()
    for r in results:
        if "error" not in r:
            configs.add((r["d_model"], r["batch_size"]))

    for d, b in sorted(configs):
        key = f"d{d}_b{b}"
        baseline_ms = None
        best_ms = float("inf")
        best_variant = None

        for r in results:
            if r["d_model"] == d and r["batch_size"] == b and "error" not in r:
                ms = r["predict_ms_mean"]
                if r["variant"] == "baseline":
                    baseline_ms = ms
                if ms < best_ms:
                    best_ms = ms
                    best_variant = r["variant"]

        if baseline_ms is not None:
            analysis[key] = {
                "baseline_ms": round(baseline_ms, 3),
                "best_variant": best_variant,
                "best_ms": round(best_ms, 3),
                "improvement_pct": round((1 - best_ms / baseline_ms) * 100, 1)
                if baseline_ms > 0 else 0,
            }

    return analysis


def print_summary(results, d_models, batch_sizes):
    """Print a human-readable summary table."""
    print("\n" + "=" * 70)
    print("PHASE 7 SUMMARY: CoreML Optimization Knobs")
    print("=" * 70)

    for d in d_models:
        for b in batch_sizes:
            matching = [r for r in results
                        if r["d_model"] == d and r["batch_size"] == b
                        and "error" not in r]
            if not matching:
                continue

            baseline_ms = None
            for r in matching:
                if r["variant"] == "baseline":
                    baseline_ms = r["predict_ms_mean"]
                    break

            print(f"\nd={d}, batch={b}")
            print(f"  {'Variant':20s} {'predict_ms':>10s} {'vs baseline':>12s}")
            print(f"  {'-'*20} {'-'*10} {'-'*12}")

            for r in matching:
                ms = r["predict_ms_mean"]
                if baseline_ms and r["variant"] != "baseline":
                    delta = (ms / baseline_ms - 1) * 100
                    delta_str = f"{delta:+.1f}%"
                else:
                    delta_str = "---"
                print(f"  {r['variant']:20s} {ms:10.3f} {delta_str:>12s}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 7: CoreML optimization knobs A/B benchmark",
    )
    parser.add_argument("--d_model", type=int, default=None,
                        help="Single d_model (default: sweep mode)")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Single batch_size (default: sweep mode)")
    parser.add_argument("--sweep", action="store_true",
                        help="Full 3x3x12 sweep")
    parser.add_argument("--quick", action="store_true",
                        help="Quick: d=128, batch=1 only")
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--n_experts", type=int, default=4)
    parser.add_argument("--n_warmup", type=int, default=10)
    parser.add_argument("--n_iterations", type=int, default=50)
    parser.add_argument("--output_dir", type=str, default="exported",
                        help="Directory with exported models")
    parser.add_argument("--results_dir", type=str, default="results",
                        help="Directory for results output")
    args = parser.parse_args()

    if not HAS_COREML:
        print("ERROR: coremltools not installed")
        sys.exit(1)

    # Determine sweep dimensions
    if args.quick:
        d_models = [128]
        batch_sizes = [1]
    elif args.sweep:
        d_models = [128, 512, 2048]
        batch_sizes = [1, 8, 32]
    elif args.d_model:
        d_models = [args.d_model]
        batch_sizes = [args.batch_size] if args.batch_size else [1, 8, 32]
    else:
        d_models = [128]
        batch_sizes = [1]

    print("=" * 70)
    print("PHASE 7: CoreML OPTIMIZATION KNOBS A/B BENCHMARK")
    print("=" * 70)
    print(f"  d_models:      {d_models}")
    print(f"  batch_sizes:   {batch_sizes}")
    print(f"  variants:      {len(VARIANTS)}")
    print(f"  n_warmup:      {args.n_warmup}")
    print(f"  n_iterations:  {args.n_iterations}")
    print(f"  total points:  {len(d_models) * len(batch_sizes) * len(VARIANTS)}")

    run_benchmark(
        d_models=d_models,
        batch_sizes=batch_sizes,
        variants=VARIANTS,
        n_layers=args.n_layers,
        n_experts=args.n_experts,
        n_warmup=args.n_warmup,
        n_iterations=args.n_iterations,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
