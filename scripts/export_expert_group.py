#!/usr/bin/env python3
"""
Export batched ExpertMLPGroup to CoreML .mlpackage format.

Instead of one CoreML model per expert (Phase 4), this exports one
ExpertMLPGroup per layer — all experts batched into a single model.
The model takes (x, expert_weights) and returns the weighted sum of
expert outputs, reducing bridge calls from top_k to 1 per layer.

Phase 7 additions:
  --use_enumerated_shapes   Use EnumeratedShapes instead of RangeDim
  --compile                 Also compile to .mlmodelc for CompiledMLModel
  --output_suffix           Append suffix to model names (avoid overwriting)
  --batch_sizes             Specific batch sizes for EnumeratedShapes

Usage:
    python scripts/export_expert_group.py
    python scripts/export_expert_group.py --d_model 128 --d_ff 512 --n_experts 4 --n_layers 2
    python scripts/export_expert_group.py --d_model 128 --use_enumerated_shapes --compile
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import mlx.core as mx
import mlx.utils
import torch
import coremltools as ct

from models.transformer_block import TransformerConfig, TransformerStack
from models.expert_mlp import ExpertMLP, ExpertMLPGroup


def export_expert_groups(
    config: TransformerConfig,
    output_dir: str | Path,
    compute_units: str = "CPU_AND_NE",
    seed: int = 42,
    use_enumerated_shapes: bool = False,
    batch_sizes: list[int] | None = None,
    compile_model: bool = False,
    output_suffix: str = "",
) -> tuple[TransformerStack, list[str]]:
    """Build TransformerStack, export per-layer ExpertMLPGroup to CoreML.

    Args:
        config: transformer config
        output_dir: directory to save models
        compute_units: CoreML compute units
        seed: random seed
        use_enumerated_shapes: use EnumeratedShapes instead of RangeDim
        batch_sizes: batch sizes for EnumeratedShapes (default: [1, 4, 8, 16, 32])
        compile_model: also compile to .mlmodelc
        output_suffix: suffix for model filenames (e.g. "_enum")

    Returns:
        (stack, list_of_exported_paths)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if batch_sizes is None:
        batch_sizes = [1, 4, 8, 16, 32]

    # Build model with deterministic weights
    mx.random.seed(seed)
    stack = TransformerStack(config)
    mx.eval(stack.parameters())

    # Save MLX weights for hybrid loop consistency
    weights_path = output_dir / "model_weights.safetensors"
    if not weights_path.exists():
        flat_params = dict(mlx.utils.tree_flatten(stack.parameters()))
        mx.save_safetensors(str(weights_path), flat_params)
        print(f"Saved MLX weights to {weights_path}")

    # CoreML compute unit mapping
    cu_map = {
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "ALL": ct.ComputeUnit.ALL,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
    }
    cu = cu_map.get(compute_units, ct.ComputeUnit.CPU_AND_NE)

    exported = []
    for layer_idx, layer in enumerate(stack.layers):
        switch_mlp = layer.mlp.switch_mlp

        # Build PyTorch ExpertMLPGroup with extracted weights
        pt_group = ExpertMLPGroup(
            d_model=config.d_model,
            d_ff=config.d_ff,
            n_experts=config.n_experts,
        ).eval()

        with torch.no_grad():
            for expert_idx in range(config.n_experts):
                gate_w = np.array(switch_mlp.gate_proj.weight[expert_idx])
                up_w = np.array(switch_mlp.up_proj.weight[expert_idx])
                down_w = np.array(switch_mlp.down_proj.weight[expert_idx])

                pt_group.experts[expert_idx].gate.weight.copy_(
                    torch.from_numpy(gate_w)
                )
                pt_group.experts[expert_idx].up.weight.copy_(
                    torch.from_numpy(up_w)
                )
                pt_group.experts[expert_idx].down.weight.copy_(
                    torch.from_numpy(down_w)
                )

        # Trace with example inputs
        example_x = torch.randn(1, 1, config.d_model)
        example_weights = torch.zeros(1, 1, config.n_experts)
        example_weights[0, 0, 0] = 0.6
        example_weights[0, 0, 1] = 0.4
        traced = torch.jit.trace(pt_group, (example_x, example_weights))

        # Build input specs
        if use_enumerated_shapes:
            x_shapes = ct.EnumeratedShapes(
                shapes=[(b, 1, config.d_model) for b in batch_sizes],
                default=(batch_sizes[0], 1, config.d_model),
            )
            w_shapes = ct.EnumeratedShapes(
                shapes=[(b, 1, config.n_experts) for b in batch_sizes],
                default=(batch_sizes[0], 1, config.n_experts),
            )
            inputs = [
                ct.TensorType(name="x", shape=x_shapes),
                ct.TensorType(name="expert_weights", shape=w_shapes),
            ]
            shape_desc = f"EnumeratedShapes({batch_sizes})"
        else:
            batch_dim = ct.RangeDim(lower_bound=1, upper_bound=64, default=1)
            inputs = [
                ct.TensorType(
                    name="x",
                    shape=(batch_dim, 1, config.d_model),
                ),
                ct.TensorType(
                    name="expert_weights",
                    shape=(batch_dim, 1, config.n_experts),
                ),
            ]
            shape_desc = "RangeDim(1, 64)"

        convert_kwargs = dict(
            inputs=inputs,
            compute_units=cu,
        )
        # Multiple EnumeratedShapes inputs require iOS 18+ deployment target
        if use_enumerated_shapes:
            convert_kwargs["minimum_deployment_target"] = ct.target.iOS18
        mlmodel = ct.convert(traced, **convert_kwargs)

        # Save .mlpackage
        model_name = f"layer_{layer_idx}_expert_group{output_suffix}"
        model_path = output_dir / f"{model_name}.mlpackage"
        mlmodel.save(str(model_path))
        exported.append(str(model_path))
        print(f"  Exported layer {layer_idx} expert group -> {model_path.name} ({shape_desc})")

        # Optionally compile to .mlmodelc
        if compile_model:
            import shutil
            from coremltools.models.utils import compile_model as ct_compile
            compiled_path = output_dir / f"{model_name}.mlmodelc"
            if compiled_path.exists():
                shutil.rmtree(compiled_path)
            # compile_model returns path to a temp .mlmodelc; copy to output_dir
            temp_compiled = ct_compile(str(model_path))
            shutil.copytree(temp_compiled, str(compiled_path))
            print(f"  Compiled -> {compiled_path.name}")

    # Save metadata
    meta = {
        "d_model": config.d_model,
        "d_ff": config.d_ff,
        "n_experts": config.n_experts,
        "n_layers": config.n_layers,
        "compute_units": compute_units,
        "seed": seed,
        "batch_mode": "group",
        "shape_mode": "enumerated" if use_enumerated_shapes else "range",
        "batch_sizes": batch_sizes if use_enumerated_shapes else None,
        "compiled": compile_model,
        "output_suffix": output_suffix,
        "models": [str(p) for p in exported],
    }
    meta_name = f"export_group{output_suffix}_metadata.json"
    with open(output_dir / meta_name, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nExported {len(exported)} expert group models to {output_dir}/")
    return stack, exported


def main():
    parser = argparse.ArgumentParser(
        description="Export batched ExpertMLPGroup to CoreML",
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
                        choices=["CPU_AND_NE", "ALL", "CPU_ONLY", "CPU_AND_GPU"])
    parser.add_argument("--output_dir", type=str, default="exported")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_enumerated_shapes", action="store_true",
                        help="Use EnumeratedShapes instead of RangeDim")
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=None,
                        help="Batch sizes for EnumeratedShapes (default: 1 4 8 16 32)")
    parser.add_argument("--compile", action="store_true",
                        help="Also compile to .mlmodelc for CompiledMLModel")
    parser.add_argument("--output_suffix", type=str, default="",
                        help="Suffix for output filenames (e.g. '_enum')")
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
    print("EXPORT BATCHED EXPERT GROUPS TO COREML")
    print("=" * 60)
    print(f"  d_model:        {config.d_model}")
    print(f"  d_ff:           {config.d_ff}")
    print(f"  n_experts:      {config.n_experts}")
    print(f"  n_layers:       {config.n_layers}")
    print(f"  compute_units:  {args.compute_units}")
    print(f"  output_dir:     {args.output_dir}")
    print(f"  shape_mode:     {'enumerated' if args.use_enumerated_shapes else 'range'}")
    if args.use_enumerated_shapes:
        print(f"  batch_sizes:    {args.batch_sizes or [1, 4, 8, 16, 32]}")
    print(f"  compile:        {args.compile}")
    if args.output_suffix:
        print(f"  suffix:         {args.output_suffix}")
    print()

    export_expert_groups(
        config, args.output_dir, args.compute_units, args.seed,
        use_enumerated_shapes=args.use_enumerated_shapes,
        batch_sizes=args.batch_sizes,
        compile_model=args.compile,
        output_suffix=args.output_suffix,
    )


if __name__ == "__main__":
    main()
