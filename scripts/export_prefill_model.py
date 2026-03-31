#!/usr/bin/env python3
"""
Export full TransformerStack to CoreML for prefill offload (Phase 6).

Builds the MLX TransformerStack, transfers weights to a PyTorch mirror
(TorchTransformerStack), traces it, and converts to CoreML. The exported
model takes x [B, seq_len, d_model] and returns hidden_states plus
per-layer (K, V) pairs for KV cache handoff to MLX decode.

One model is exported per (d_model, seq_len) pair — fixed seq_len avoids
dynamic shape issues with torch.jit.trace.

Usage:
    python scripts/export_prefill_model.py --d_model 128 --seq_len 32 --n_layers 2
    python scripts/export_prefill_model.py --d_model 2048 --seq_len 512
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
from models.torch_transformer import TorchTransformerStack, transfer_weights


def export_prefill_model(
    config: TransformerConfig,
    seq_len: int,
    output_dir: str | Path,
    compute_units: str = "CPU_AND_NE",
    seed: int = 42,
    verify: bool = False,
) -> tuple[TransformerStack, str]:
    """Build MLX stack, transfer to PyTorch, export to CoreML.

    Returns:
        (mlx_stack, exported_model_path)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build MLX model with deterministic weights
    mx.random.seed(seed)
    mlx_stack = TransformerStack(config)
    mx.eval(mlx_stack.parameters())

    # Save MLX weights
    weights_path = output_dir / f"prefill_d{config.d_model}_weights.safetensors"
    if not weights_path.exists():
        flat_params = dict(mlx.utils.tree_flatten(mlx_stack.parameters()))
        mx.save_safetensors(str(weights_path), flat_params)
        print(f"  Saved MLX weights to {weights_path}")

    # Build PyTorch mirror and transfer weights
    torch_stack = TorchTransformerStack(config, seq_len).eval()
    transfer_weights(mlx_stack, torch_stack)
    print(f"  Transferred weights to PyTorch mirror")

    # Optional: verify numerical match
    if verify:
        x_np = np.random.randn(1, seq_len, config.d_model).astype(np.float32)
        x_mlx = mx.array(x_np)
        x_torch = torch.from_numpy(x_np)

        # MLX forward (no cache for prefill comparison)
        mlx_out = mlx_stack(x_mlx)
        mx.eval(mlx_out)
        mlx_hidden = np.array(mlx_out)

        # PyTorch forward
        with torch.no_grad():
            torch_outputs = torch_stack(x_torch)
        torch_hidden = torch_outputs[0].numpy()

        # Note: dense vs sparse MoE means outputs won't match exactly
        # but attention + layernorm outputs should be close
        diff = np.abs(mlx_hidden - torch_hidden).max()
        print(f"  Numerical verification: max |MLX - PyTorch| = {diff:.6f}")
        print(f"  (Difference expected due to dense vs sparse MoE)")

    # Trace
    example_x = torch.randn(1, seq_len, config.d_model)
    with torch.no_grad():
        traced = torch.jit.trace(torch_stack, example_x)
    print(f"  Traced PyTorch model (seq_len={seq_len})")

    # CoreML compute units
    cu_map = {
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "ALL": ct.ComputeUnit.ALL,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
    }
    cu = cu_map.get(compute_units, ct.ComputeUnit.CPU_AND_NE)

    # Define outputs: hidden_states + per-layer K, V
    output_types = [ct.TensorType(name="hidden_states")]
    for i in range(config.n_layers):
        output_types.append(ct.TensorType(name=f"k_{i}"))
        output_types.append(ct.TensorType(name=f"v_{i}"))

    # Convert to CoreML with dynamic batch
    batch_dim = ct.RangeDim(lower_bound=1, upper_bound=64, default=1)
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(
                name="x",
                shape=(batch_dim, seq_len, config.d_model),
            ),
        ],
        outputs=output_types,
        compute_units=cu,
    )

    # Save
    model_path = output_dir / f"prefill_d{config.d_model}_s{seq_len}.mlpackage"
    mlmodel.save(str(model_path))
    print(f"  Exported -> {model_path}")

    # Save metadata
    meta = {
        "d_model": config.d_model,
        "d_ff": config.d_ff,
        "n_heads": config.n_heads,
        "head_dim": config.head_dim,
        "n_kv_heads": config.n_kv_heads,
        "n_experts": config.n_experts,
        "n_layers": config.n_layers,
        "seq_len": seq_len,
        "compute_units": compute_units,
        "seed": seed,
        "moe_mode": "dense",
        "outputs": ["hidden_states"] + [
            f"{t}_{i}" for i in range(config.n_layers) for t in ("k", "v")
        ],
    }
    meta_path = output_dir / f"prefill_d{config.d_model}_s{seq_len}_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return mlx_stack, str(model_path)


def main():
    parser = argparse.ArgumentParser(
        description="Export full TransformerStack to CoreML for prefill",
    )
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--d_ff", type=int, default=None)
    parser.add_argument("--n_heads", type=int, default=None)
    parser.add_argument("--head_dim", type=int, default=32)
    parser.add_argument("--n_kv_heads", type=int, default=None)
    parser.add_argument("--n_experts", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--shared_expert_d_ff", type=int, default=None)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--compute_units", type=str, default="CPU_AND_NE",
                        choices=["CPU_AND_NE", "ALL", "CPU_ONLY", "CPU_AND_GPU"])
    parser.add_argument("--output_dir", type=str, default="exported")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify", action="store_true",
                        help="Run numerical verification after export")
    args = parser.parse_args()

    d_ff = args.d_ff or args.d_model * 4
    n_heads = args.n_heads or max(4, args.d_model // args.head_dim)
    n_kv_heads = args.n_kv_heads or max(2, n_heads // 4)
    shared_expert_d_ff = args.shared_expert_d_ff or d_ff

    config = TransformerConfig(
        d_model=args.d_model,
        d_ff=d_ff,
        n_heads=n_heads,
        head_dim=args.head_dim,
        n_kv_heads=n_kv_heads,
        n_experts=args.n_experts,
        top_k=args.top_k,
        shared_expert_d_ff=shared_expert_d_ff,
        n_layers=args.n_layers,
    )

    print("=" * 60)
    print("EXPORT PREFILL MODEL TO COREML (Phase 6)")
    print("=" * 60)
    print(f"  d_model:        {config.d_model}")
    print(f"  d_ff:           {config.d_ff}")
    print(f"  n_heads:        {config.n_heads}")
    print(f"  n_kv_heads:     {config.n_kv_heads}")
    print(f"  head_dim:       {config.head_dim}")
    print(f"  n_experts:      {config.n_experts}")
    print(f"  n_layers:       {config.n_layers}")
    print(f"  seq_len:        {args.seq_len}")
    print(f"  compute_units:  {args.compute_units}")
    print()

    export_prefill_model(
        config, args.seq_len, args.output_dir,
        args.compute_units, args.seed, args.verify,
    )


if __name__ == "__main__":
    main()
