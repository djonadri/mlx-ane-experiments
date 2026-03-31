"""
PyTorch mirror of the MLX TransformerStack for CoreML export (Phase 6).

Mirrors models/transformer_block.py and models/attention.py with:
- Fixed seq_len (causal mask + RoPE buffers pre-computed at init)
- Dense MoE (all experts computed, weighted by full softmax scores)
- Returns KV cache tensors as explicit outputs for handoff to MLX decode

Weight transfer function maps MLX SwitchGLU batched tensors to per-expert
PyTorch modules. All other weights copy directly (same shapes/naming).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# RMSNorm — mirrors mlx.nn.RMSNorm
# ---------------------------------------------------------------------------

class TorchRMSNorm(nn.Module):
    """RMS normalization matching MLX nn.RMSNorm."""

    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dims))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x * norm


# ---------------------------------------------------------------------------
# RoPE — mirrors mlx.nn.RoPE (non-traditional / interleaved mode)
# ---------------------------------------------------------------------------

class TorchRoPE(nn.Module):
    """
    Rotary Position Embedding matching MLX nn.RoPE with traditional=False.

    MLX default (traditional=False) uses split-half rotation:
      x1 = x[..., :dims//2], x2 = x[..., dims//2:]
      result = cat(x1*cos - x2*sin, x1*sin + x2*cos)

    Pre-computes cos/sin buffers for a fixed seq_len.
    """

    def __init__(self, head_dim: int, seq_len: int, base: float = 10000.0):
        super().__init__()
        freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        positions = torch.arange(seq_len).float()
        theta = positions[:, None] * freqs[None, :]  # (seq_len, head_dim/2)
        self.register_buffer("cos_cached", torch.cos(theta))
        self.register_buffer("sin_cached", torch.sin(theta))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_heads, seq_len, head_dim)
        seq_len = x.shape[2]
        half_dim = x.shape[-1] // 2
        cos_v = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        sin_v = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        # Split-half rotation (MLX non-traditional default)
        x1 = x[..., :half_dim]
        x2 = x[..., half_dim:]
        rx1 = x1 * cos_v - x2 * sin_v
        rx2 = x1 * sin_v + x2 * cos_v
        return torch.cat([rx1, rx2], dim=-1)


# ---------------------------------------------------------------------------
# GQA Attention — mirrors models/attention.py:GQAttention
# ---------------------------------------------------------------------------

class TorchGQAttention(nn.Module):
    """
    Grouped Query Attention with QK norms, RoPE, and causal mask.

    Returns (output, keys_after_rope, values) where K/V are for KV cache.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        seq_len: int,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_rep = n_heads // n_kv_heads
        self.scale = head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)

        self.q_norm = TorchRMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = TorchRMSNorm(head_dim, eps=rms_norm_eps)

        self.rope = TorchRoPE(head_dim, seq_len, base=rope_theta)

        # Additive causal mask: 0 for attend, -1e9 for blocked
        causal = torch.tril(torch.ones(seq_len, seq_len))
        self.register_buffer(
            "causal_mask",
            torch.where(causal == 1, torch.zeros_like(causal), torch.full_like(causal, -1e9)),
        )

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """Repeat KV heads for GQA: (B, n_kv, S, D) -> (B, n_heads, S, D)."""
        if self.n_rep == 1:
            return x
        B, n_kv, S, D = x.shape
        x = x[:, :, None, :, :].expand(B, n_kv, self.n_rep, S, D)
        return x.reshape(B, n_kv * self.n_rep, S, D)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape

        queries = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
        keys = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
        values = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)

        # QK norms (applied per-head, last dim = head_dim)
        queries = self.q_norm(queries)
        keys = self.k_norm(keys)

        # Transpose to (B, heads, L, head_dim)
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        # RoPE
        queries = self.rope(queries)
        keys = self.rope(keys)

        # Save K, V after RoPE for KV cache output
        keys_for_cache = keys
        values_for_cache = values

        # GQA: expand K/V to match Q head count
        keys_expanded = self._repeat_kv(keys)
        values_expanded = self._repeat_kv(values)

        # Manual SDPA with causal mask
        attn_weights = torch.matmul(queries, keys_expanded.transpose(-2, -1)) * self.scale
        attn_weights = attn_weights + self.causal_mask[:L, :L]
        attn_weights = F.softmax(attn_weights, dim=-1)
        output = torch.matmul(attn_weights, values_expanded)

        output = output.transpose(1, 2).reshape(B, L, -1)
        output = self.o_proj(output)

        return output, keys_for_cache, values_for_cache


# ---------------------------------------------------------------------------
# SwiGLU MLP — mirrors models/transformer_block.py:MLP
# ---------------------------------------------------------------------------

class TorchMLP(nn.Module):
    """SwiGLU MLP matching MLX MLP (used for both experts and shared expert)."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------------------
# Dense MoE — mirrors models/transformer_block.py:SparseMoEBlock
# ---------------------------------------------------------------------------

class TorchDenseMoEBlock(nn.Module):
    """
    Dense Mixture of Experts: all experts computed, weighted by softmax scores.

    Unlike MLX's SparseMoEBlock (argpartition + gather_mm), this computes ALL
    expert outputs and weights them by full routing scores. Required for CoreML
    traceability (argpartition/gather_mm don't export). ~2x expert FLOPs vs
    sparse top_k=2, acceptable for prefill where seq_len dominates cost.
    """

    def __init__(self, d_model: int, d_ff: int, n_experts: int,
                 shared_expert_d_ff: int):
        super().__init__()
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([
            TorchMLP(d_model, d_ff) for _ in range(n_experts)
        ])
        self.shared_expert = TorchMLP(d_model, shared_expert_d_ff)
        self.shared_expert_gate = nn.Linear(d_model, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dense routing: all experts, weighted by softmax
        routing_weights = F.softmax(self.gate(x), dim=-1)  # (B, S, n_experts)
        expert_outputs = torch.stack(
            [expert(x) for expert in self.experts], dim=-1,
        )  # (B, S, d_model, n_experts)
        routed = (expert_outputs * routing_weights.unsqueeze(-2)).sum(dim=-1)

        # Shared expert with sigmoid gate
        shared = self.shared_expert(x)
        shared = torch.sigmoid(self.shared_expert_gate(x)) * shared

        return routed + shared


# ---------------------------------------------------------------------------
# TransformerBlock — mirrors models/transformer_block.py:TransformerBlock
# ---------------------------------------------------------------------------

class TorchTransformerBlock(nn.Module):
    """Pre-norm transformer block: attention + dense MoE with residuals."""

    def __init__(self, config, seq_len: int):
        super().__init__()
        self.self_attn = TorchGQAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            seq_len=seq_len,
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
        )
        self.mlp = TorchDenseMoEBlock(
            d_model=config.d_model,
            d_ff=config.d_ff,
            n_experts=config.n_experts,
            shared_expert_d_ff=config.shared_expert_d_ff,
        )
        self.input_layernorm = TorchRMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.post_attention_layernorm = TorchRMSNorm(config.d_model, eps=config.rms_norm_eps)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, keys, values = self.self_attn(self.input_layernorm(x))
        h = x + attn_out
        out = h + self.mlp(self.post_attention_layernorm(h))
        return out, keys, values


# ---------------------------------------------------------------------------
# TransformerStack — mirrors models/transformer_block.py:TransformerStack
# ---------------------------------------------------------------------------

class TorchTransformerStack(nn.Module):
    """
    Full transformer stack for CoreML export.

    Returns (hidden_states, k_0, v_0, k_1, v_1, ...) where K/V tensors
    are after RoPE application, ready for loading into MLX KVCache.
    """

    def __init__(self, config, seq_len: int):
        super().__init__()
        self.config = config
        self.seq_len = seq_len
        self.layers = nn.ModuleList([
            TorchTransformerBlock(config, seq_len)
            for _ in range(config.n_layers)
        ])
        self.norm = TorchRMSNorm(config.d_model, eps=config.rms_norm_eps)

    def forward(self, x: torch.Tensor):
        kv_outputs = []
        for layer in self.layers:
            x, keys, values = layer(x)
            kv_outputs.extend([keys, values])
        x = self.norm(x)
        return (x, *kv_outputs)


# ---------------------------------------------------------------------------
# Weight transfer: MLX TransformerStack -> TorchTransformerStack
# ---------------------------------------------------------------------------

def transfer_weights(mlx_stack, torch_stack: TorchTransformerStack):
    """
    Transfer weights from MLX TransformerStack to TorchTransformerStack.

    Handles the SwitchGLU batched tensor -> per-expert extraction.
    All other weights copy directly (same shapes and naming).
    """
    with torch.no_grad():
        # Final norm
        torch_stack.norm.weight.copy_(
            torch.from_numpy(np.array(mlx_stack.norm.weight))
        )

        for mlx_layer, torch_block in zip(mlx_stack.layers, torch_stack.layers):
            # Layer norms
            torch_block.input_layernorm.weight.copy_(
                torch.from_numpy(np.array(mlx_layer.input_layernorm.weight))
            )
            torch_block.post_attention_layernorm.weight.copy_(
                torch.from_numpy(np.array(mlx_layer.post_attention_layernorm.weight))
            )

            # Attention projections
            mlx_attn = mlx_layer.self_attn
            torch_attn = torch_block.self_attn
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(torch_attn, name).weight.copy_(
                    torch.from_numpy(np.array(getattr(mlx_attn, name).weight))
                )
            # QK norms
            torch_attn.q_norm.weight.copy_(
                torch.from_numpy(np.array(mlx_attn.q_norm.weight))
            )
            torch_attn.k_norm.weight.copy_(
                torch.from_numpy(np.array(mlx_attn.k_norm.weight))
            )

            # MoE: routing gate
            mlx_moe = mlx_layer.mlp
            torch_moe = torch_block.mlp
            torch_moe.gate.weight.copy_(
                torch.from_numpy(np.array(mlx_moe.gate.weight))
            )

            # MoE: experts (SwitchGLU batched -> per-expert)
            switch = mlx_moe.switch_mlp
            for ei in range(mlx_moe.num_experts):
                torch_moe.experts[ei].gate_proj.weight.copy_(
                    torch.from_numpy(np.array(switch.gate_proj.weight[ei]))
                )
                torch_moe.experts[ei].up_proj.weight.copy_(
                    torch.from_numpy(np.array(switch.up_proj.weight[ei]))
                )
                torch_moe.experts[ei].down_proj.weight.copy_(
                    torch.from_numpy(np.array(switch.down_proj.weight[ei]))
                )

            # Shared expert
            torch_moe.shared_expert.gate_proj.weight.copy_(
                torch.from_numpy(np.array(mlx_moe.shared_expert.gate_proj.weight))
            )
            torch_moe.shared_expert.up_proj.weight.copy_(
                torch.from_numpy(np.array(mlx_moe.shared_expert.up_proj.weight))
            )
            torch_moe.shared_expert.down_proj.weight.copy_(
                torch.from_numpy(np.array(mlx_moe.shared_expert.down_proj.weight))
            )

            # Shared expert gate
            torch_moe.shared_expert_gate.weight.copy_(
                torch.from_numpy(np.array(mlx_moe.shared_expert_gate.weight))
            )
