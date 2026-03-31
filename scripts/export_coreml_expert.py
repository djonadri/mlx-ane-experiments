#!/usr/bin/env python3
"""
Export a PyTorch expert MLP to Core ML .mlpackage format.

This is Step 1 of the experiment. Run this before any benchmarks.

Usage:
    python scripts/export_coreml_expert.py
    python scripts/export_coreml_expert.py --d_model 2048 --d_ff 8192 --n_experts 4
    python scripts/export_coreml_expert.py --compute_units ALL
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import coremltools as ct

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from models.expert_mlp import ExpertMLP


def export_expert(
    expert_id: int,
    d_model: int,
    d_ff: int,
    output_dir: Path,
    compute_units: str = "CPU_AND_NE",
    seed: int = 42,
) -> Path:
    """Export one expert MLP to Core ML."""
    torch.manual_seed(seed + expert_id)

    model = ExpertMLP(d_model=d_model, d_ff=d_ff).eval()
    example_input = torch.randn(1, 1, d_model)

    # Trace
    traced = torch.jit.trace(model, example_input)

    # Convert
    cu_map = {
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "ALL": ct.ComputeUnit.ALL,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    cu = cu_map.get(compute_units, ct.ComputeUnit.CPU_AND_NE)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=(1, 1, d_model))],
        compute_units=cu,
    )

    # Save
    output_path = output_dir / f"expert_{expert_id}.mlpackage"
    mlmodel.save(str(output_path))
    print(f"  Exported expert_{expert_id} -> {output_path}")
    print(f"    d_model={d_model}, d_ff={d_ff}, compute_units={compute_units}")

    # Quick validation
    import numpy as np
    test_input = example_input.numpy()
    prediction = mlmodel.predict({"x": test_input})
    output_key = list(prediction.keys())[0]
    output = prediction[output_key]
    print(f"    Output shape: {output.shape}, range: [{output.min():.4f}, {output.max():.4f}]")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Export expert MLPs to Core ML")
    parser.add_argument("--d_model", type=int, default=2048)
    parser.add_argument("--d_ff", type=int, default=8192)
    parser.add_argument("--n_experts", type=int, default=4)
    parser.add_argument("--compute_units", type=str, default="CPU_AND_NE",
                        choices=["CPU_AND_NE", "ALL", "CPU_ONLY"])
    parser.add_argument("--output_dir", type=str, default="exported")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Exporting {args.n_experts} expert MLPs to Core ML")
    print(f"  d_model={args.d_model}, d_ff={args.d_ff}")
    print(f"  compute_units={args.compute_units}")
    print(f"  output_dir={output_dir}")
    print()

    paths = []
    for i in range(args.n_experts):
        path = export_expert(
            expert_id=i,
            d_model=args.d_model,
            d_ff=args.d_ff,
            output_dir=output_dir,
            compute_units=args.compute_units,
            seed=args.seed,
        )
        paths.append(path)

    print(f"\nDone. Exported {len(paths)} models to {output_dir}/")


if __name__ == "__main__":
    main()
