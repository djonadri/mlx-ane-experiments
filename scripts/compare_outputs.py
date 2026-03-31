#!/usr/bin/env python3
"""
Numerical comparison: MLX-only vs Core ML expert outputs.

Verifies that the Core ML exported expert produces outputs close
to the original PyTorch / MLX version. Important because:
- Core ML conversion can introduce small numerical differences
- ANE may use different precision internally
- Drift compounds over many decode steps

Usage:
    python scripts/compare_outputs.py
    python scripts/compare_outputs.py --n_samples 100 --model_path exported/expert_0.mlpackage
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch

try:
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    HAS_MLX = False

from models.expert_mlp import ExpertMLP


def compare_torch_vs_coreml(
    d_model: int,
    d_ff: int,
    model_path: str,
    n_samples: int = 50,
    seed: int = 42,
):
    """Compare PyTorch expert output vs Core ML export."""
    from hybrid.coreml_runner import CoreMLExpert

    torch.manual_seed(seed)
    torch_model = ExpertMLP(d_model=d_model, d_ff=d_ff).eval()
    coreml_model = CoreMLExpert(model_path)

    max_abs_errors = []
    mean_abs_errors = []
    cosine_sims = []

    for i in range(n_samples):
        x = torch.randn(1, 1, d_model)
        x_np = x.numpy()

        # PyTorch
        with torch.no_grad():
            y_torch = torch_model(x).numpy().flatten()

        # Core ML
        y_coreml = coreml_model(x_np).flatten()

        # Metrics
        diff = np.abs(y_torch - y_coreml)
        max_abs_errors.append(float(diff.max()))
        mean_abs_errors.append(float(diff.mean()))

        dot = np.dot(y_torch, y_coreml)
        norm_a = np.linalg.norm(y_torch)
        norm_b = np.linalg.norm(y_coreml)
        cos_sim = dot / (norm_a * norm_b + 1e-8)
        cosine_sims.append(float(cos_sim))

    return {
        "n_samples": n_samples,
        "max_abs_error_mean": np.mean(max_abs_errors),
        "max_abs_error_max": np.max(max_abs_errors),
        "mean_abs_error_mean": np.mean(mean_abs_errors),
        "cosine_similarity_mean": np.mean(cosine_sims),
        "cosine_similarity_min": np.min(cosine_sims),
    }


def compare_drift_over_steps(
    d_model: int,
    d_ff: int,
    model_path: str,
    n_steps: int = 50,
    seed: int = 42,
):
    """
    Check how numerical differences accumulate when the output of
    one step feeds into the next (simulating decode chain).
    """
    from hybrid.coreml_runner import CoreMLExpert

    torch.manual_seed(seed)
    torch_model = ExpertMLP(d_model=d_model, d_ff=d_ff).eval()
    coreml_model = CoreMLExpert(model_path)

    x_torch = torch.randn(1, 1, d_model)
    x_coreml = x_torch.numpy().copy()

    drift_log = []

    for step in range(n_steps):
        with torch.no_grad():
            y_torch = torch_model(x_torch)
        y_coreml = coreml_model(x_coreml)

        diff = np.abs(y_torch.numpy().flatten() - y_coreml.flatten())
        drift_log.append({
            "step": step,
            "max_abs_error": float(diff.max()),
            "mean_abs_error": float(diff.mean()),
        })

        # Feed forward (residual-style)
        x_torch = x_torch + y_torch
        x_coreml = x_coreml + y_coreml

    return drift_log


def main():
    parser = argparse.ArgumentParser(description="Compare MLX vs CoreML outputs")
    parser.add_argument("--d_model", type=int, default=2048)
    parser.add_argument("--d_ff", type=int, default=8192)
    parser.add_argument("--model_path", type=str, default="exported/expert_0.mlpackage")
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--n_drift_steps", type=int, default=50)
    args = parser.parse_args()

    if not Path(args.model_path).exists():
        print(f"ERROR: {args.model_path} not found. Run export_coreml_expert.py first.")
        sys.exit(1)

    print("=" * 60)
    print("NUMERICAL COMPARISON: PyTorch vs Core ML")
    print("=" * 60)
    print()

    # Independent samples
    print("--- Independent sample comparison ---")
    results = compare_torch_vs_coreml(
        args.d_model, args.d_ff, args.model_path, args.n_samples
    )
    for k, v in results.items():
        print(f"  {k}: {v:.8f}")

    print()

    # Drift
    print(f"--- Drift over {args.n_drift_steps} chained steps ---")
    drift = compare_drift_over_steps(
        args.d_model, args.d_ff, args.model_path, args.n_drift_steps
    )

    checkpoints = [0, 9, 24, 49] if args.n_drift_steps >= 50 else list(range(min(5, args.n_drift_steps)))
    for i in checkpoints:
        if i < len(drift):
            d = drift[i]
            print(f"  Step {d['step']:3d}: max_abs={d['max_abs_error']:.6f}  "
                  f"mean_abs={d['mean_abs_error']:.6f}")

    # Verdict
    print()
    final = drift[-1] if drift else {"max_abs_error": 0}
    if final["max_abs_error"] < 1e-3:
        print("VERDICT: Excellent numerical agreement. Safe for chained decode.")
    elif final["max_abs_error"] < 1e-1:
        print("VERDICT: Moderate drift. Acceptable for short sequences, "
              "may need monitoring for long context.")
    else:
        print("VERDICT: Significant drift. Investigate precision settings "
              "in Core ML conversion.")


if __name__ == "__main__":
    main()
