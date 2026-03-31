"""
Expert MLP block in PyTorch — the unit we export to Core ML / ANE.

This is a gated FFN (SwiGLU-style) matching the general pattern used in
Qwen-family MoE models. Each expert applies:

    output = down_proj( silu(gate_proj(x)) * up_proj(x) )

The weights are fixed after training, making this a prime ANE target:
dense matmuls, no branching, no sequence-length dependence.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExpertMLP(nn.Module):
    """Single expert MLP block with SwiGLU activation."""

    def __init__(self, d_model: int = 2048, d_ff: int = 8192):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq, d_model]
        Returns:
            [batch, seq, d_model]
        """
        return self.down(F.silu(self.gate(x)) * self.up(x))


class ExpertMLPGroup(nn.Module):
    """
    A group of experts executed as a single Core ML block.

    Instead of calling Core ML once per expert (expensive due to bridge overhead),
    this packs multiple experts into one forward pass. The caller provides a
    one-hot or weighted expert mask.

    For V2+ experiments.
    """

    def __init__(self, d_model: int = 2048, d_ff: int = 8192, n_experts: int = 4):
        super().__init__()
        self.experts = nn.ModuleList(
            [ExpertMLP(d_model, d_ff) for _ in range(n_experts)]
        )
        self.n_experts = n_experts

    def forward(self, x: torch.Tensor, expert_weights: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq, d_model]
            expert_weights: [batch, seq, n_experts] — soft or hard routing weights
        Returns:
            [batch, seq, d_model] — weighted sum of expert outputs
        """
        outputs = torch.stack([expert(x) for expert in self.experts], dim=-1)
        # outputs: [batch, seq, d_model, n_experts]
        weights = expert_weights.unsqueeze(2)  # [batch, seq, 1, n_experts]
        return (outputs * weights).sum(dim=-1)
