#!/usr/bin/env python3
"""
Export transformer MoE expert weights to CoreML .mlpackage format.

Extracts individual expert weights from the TransformerStack's SwitchGLU
batched tensors and exports each as a standalone CoreML model for ANE
execution. Also saves the full MLX model weights so the hybrid benchmark
can load the exact same model state for fair comparison.

Usage:
    python scripts/export_transformer_experts.py
    python scripts/export_transformer_experts.py --d_model 128 --d_ff 512 --n_experts 4 --n_layers 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import mlx.core as mx
import mlx.utils
import torch
import coremltools as ct

from models.transformer_block import TransformerConfig, TransformerStack
from models.expert_mlp import ExpertMLP


def export_experts(
    config: TransformerConfig,
    output_dir: str | Path,
    compute_units: str = "CPU_AND_NE",
    seed: int = 42,
) -> tuple[TransformerStack, list[str]]:
    """Build TransformerStack, export experts to CoreML, save MLX weights.

    Returns:
        (stack, list_of_exported_paths)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build model with deterministic weights
    mx.random.seed(seed)
    stack = TransformerStack(config)
    mx.eval(stack.parameters())

    # Save MLX weights for hybrid loop consistency
    weights_path = output_dir / "model_weights.safetensors"
    flat_params = dict(mlx.utils.tree_flatten(stack.parameters()))
    mx.save_safetensors(str(weights_path), flat_params)
    print(f"Saved MLX weights to {weights_path}")

    # CoreML compute unit mapping
    cu_map = {
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "ALL": ct.ComputeUnit.ALL,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    cu = cu_map.get(compute_units, ct.ComputeUnit.CPU_AND_NE)

    exported = []
    for layer_idx, layer in enumerate(stack.layers):
        switch_mlp = layer.mlp.switch_mlp
        for expert_idx in range(config.n_experts):
            # Extract weights: MLX → numpy → PyTorch
            gate_w = np.array(switch_mlp.gate_proj.weight[expert_idx])
            up_w = np.array(switch_mlp.up_proj.weight[expert_idx])
            down_w = np.array(switch_mlp.down_proj.weight[expert_idx])

            # Build PyTorch ExpertMLP with extracted weights
            pt_expert = ExpertMLP(d_model=config.d_model, d_ff=config.d_ff).eval()
            with torch.no_grad():
                pt_expert.gate.weight.copy_(torch.from_numpy(gate_w))
                pt_expert.up.weight.copy_(torch.from_numpy(up_w))
                pt_expert.down.weight.copy_(torch.from_numpy(down_w))

            # Trace and convert to CoreML
            example_input = torch.randn(1, 1, config.d_model)
            traced = torch.jit.trace(pt_expert, example_input)
            mlmodel = ct.convert(
                traced,
                inputs=[ct.TensorType(name="x", shape=(1, 1, config.d_model))],
                compute_units=cu,
            )

            # Save
            model_path = output_dir / f"layer_{layer_idx}_expert_{expert_idx}.mlpackage"
            mlmodel.save(str(model_path))
            exported.append(str(model_path))
            print(f"  Exported layer {layer_idx} expert {expert_idx} -> {model_path.name}")

    # Save metadata
    meta = {
        "d_model": config.d_model,
        "d_ff": config.d_ff,
        "n_experts": config.n_experts,
        "n_layers": config.n_layers,
        "compute_units": compute_units,
        "seed": seed,
        "models": [str(p) for p in exported],
    }
    with open(output_dir / "export_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nExported {len(exported)} expert models to {output_dir}/")
    return stack, exported


def main():
    parser = argparse.ArgumentParser(
        description="Export transformer MoE experts to CoreML",
    )
    parser.add_argument("--d_model", type=int, default=2048)
    parser.add_argument("--d_ff", type=int, default=8192)
    parser.add_argument("--n_heads", type=int, default=16)
    parser.add_argument("--head_dim", type=int, default=128)
    parser.add_argument("--n_kv_heads", type=int, default=4)
    parser.add_argument("--n_experts", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--shared_expert_d_ff", type=int, default=8192)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--compute_units", type=str, default="CPU_AND_NE",
                        choices=["CPU_AND_NE", "ALL", "CPU_ONLY"])
    parser.add_argument("--output_dir", type=str, default="exported")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = TransformerConfig(
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_heads=args.n_heads,
        head_dim=args.head_dim,
        n_kv_heads=args.n_kv_heads,
        n_experts=args.n_experts,
        top_k=args.top_k,
        shared_expert_d_ff=args.shared_expert_d_ff,
        n_layers=args.n_layers,
    )

    print("=" * 60)
    print("EXPORT TRANSFORMER EXPERTS TO COREML")
    print("=" * 60)
    print(f"  d_model:        {config.d_model}")
    print(f"  d_ff:           {config.d_ff}")
    print(f"  n_experts:      {config.n_experts}")
    print(f"  n_layers:       {config.n_layers}")
    print(f"  compute_units:  {args.compute_units}")
    print(f"  output_dir:     {args.output_dir}")
    print()

    export_experts(config, args.output_dir, args.compute_units, args.seed)


if __name__ == "__main__":
    main()
