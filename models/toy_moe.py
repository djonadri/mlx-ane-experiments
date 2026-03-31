"""
Toy MoE decoder block in MLX.

This is the MLX-native version of a single MoE transformer sub-block.
It contains:
    - A simple router (top-k expert selection)
    - Multiple expert MLPs (MLX-native)
    - Optional shared expert
    - RMSNorm + residual

This is NOT a full transformer layer — no attention, no KV cache.
The point is to isolate the MoE expert path so we can benchmark
MLX-only vs hybrid (some experts on Core ML/ANE).
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


class MLXExpertMLP(nn.Module):
    """Single expert MLP in MLX (SwiGLU pattern)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down(nn.silu(self.gate(x)) * self.up(x))


class TopKRouter(nn.Module):
    """Simple top-k router for expert selection."""

    def __init__(self, d_model: int, n_experts: int, top_k: int = 2):
        super().__init__()
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.top_k = top_k
        self.n_experts = n_experts

    def __call__(self, x: mx.array):
        """
        Args:
            x: [B, S, D]
        Returns:
            expert_indices: [B, S, top_k] — which experts to activate
            expert_weights: [B, S, top_k] — normalized routing weights
        """
        logits = self.gate(x)  # [B, S, n_experts]
        # Top-k selection
        top_k_indices = mx.argpartition(logits, kth=self.n_experts - self.top_k, axis=-1)
        top_k_indices = top_k_indices[..., -self.top_k:]

        # Gather logits for selected experts and softmax
        # For toy purposes, use a simpler approach
        scores = mx.softmax(logits, axis=-1)
        return top_k_indices, scores


class ToyMoEBlock(nn.Module):
    """
    Single MoE sub-block with routing, experts, and residual.

    This is the unit we benchmark. In the hybrid version, some experts
    are replaced with Core ML / ANE calls.
    """

    def __init__(
        self,
        d_model: int = 2048,
        d_ff: int = 8192,
        n_experts: int = 4,
        top_k: int = 2,
        n_shared: int = 1,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.n_shared = n_shared

        self.norm = nn.RMSNorm(d_model)
        self.router = TopKRouter(d_model, n_experts, top_k)
        self.experts = [MLXExpertMLP(d_model, d_ff) for _ in range(n_experts)]
        self.shared_experts = [MLXExpertMLP(d_model, d_ff) for _ in range(n_shared)]

    def __call__(self, x: mx.array) -> mx.array:
        """
        Args:
            x: [B, S, D]
        Returns:
            [B, S, D] with residual
        """
        residual = x
        x = self.norm(x)

        # Route
        expert_indices, scores = self.router(x)

        # For batch=1, seq=1 decode (the common case), simplify:
        B, S, D = x.shape
        output = mx.zeros_like(x)

        # Shared experts always run
        for shared in self.shared_experts:
            output = output + shared(x)

        # Routed experts — simplified for toy benchmark
        # In real code you'd do proper gather/scatter
        for b in range(B):
            for s in range(S):
                token = x[b : b + 1, s : s + 1, :]  # [1, 1, D]
                for k in range(self.top_k):
                    eidx = int(expert_indices[b, s, k].item())
                    weight = float(scores[b, s, eidx].item())
                    expert_out = self.experts[eidx](token)
                    output = output.at[b : b + 1, s : s + 1, :].add(
                        expert_out * weight
                    )

        return residual + output


class ToyDecodeLoop:
    """
    Minimal decode loop for benchmarking.

    Runs N steps of: hidden -> MoE block -> next hidden.
    No real attention, no KV cache — just the MoE path.
    """

    def __init__(self, moe_block: ToyMoEBlock):
        self.block = moe_block

    def step(self, x: mx.array) -> mx.array:
        """One decode step."""
        return self.block(x)

    def run(self, x: mx.array, n_tokens: int) -> mx.array:
        """Generate n_tokens by repeated application."""
        for _ in range(n_tokens):
            x = self.step(x)
            mx.eval(x)  # force synchronous execution for timing
        return x
