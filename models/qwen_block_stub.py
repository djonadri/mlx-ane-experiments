"""
Qwen3.5-35B-A3B block stub for Milestone 3.

This approximates the dimensions and structure described in the model card:
- 40 layers
- Hidden size 2048
- 256 experts, 8 routed + 1 shared per token
- Repeated pattern: 3x (GatedDeltaNet -> MoE) + 1x (GatedAttention -> MoE)

We stub the attention/DeltaNet as identity or simple linear ops,
since the experiment focuses on the MoE expert path.
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from models.toy_moe import MLXExpertMLP, TopKRouter


# --- Qwen-scale constants ---
QWEN_D_MODEL = 2048
QWEN_D_FF = 8192       # approximate; real value may differ per expert
QWEN_N_EXPERTS = 256
QWEN_TOP_K = 8
QWEN_N_SHARED = 1
QWEN_N_LAYERS = 40


class AttentionStub(nn.Module):
    """
    Placeholder for attention / GatedDeltaNet / GatedAttention.

    NOT a real attention implementation. Just a linear transform
    that gives the MoE block something to work with, so we can
    benchmark the expert path at realistic dimensions.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return x + self.proj(self.norm(x))


class QwenMoEBlockStub(nn.Module):
    """
    One MoE sub-block at Qwen-like dimensions.

    For the full experiment you'd have 256 experts, but for
    practical testing on a single machine, you might want to
    reduce n_experts and scale the dimensions instead.
    """

    def __init__(
        self,
        d_model: int = QWEN_D_MODEL,
        d_ff: int = QWEN_D_FF,
        n_experts: int = 16,       # reduced from 256 for memory
        top_k: int = 2,            # reduced from 8 for memory
        n_shared: int = QWEN_N_SHARED,
    ):
        super().__init__()
        self.attn_stub = AttentionStub(d_model)
        self.moe_norm = nn.RMSNorm(d_model)
        self.router = TopKRouter(d_model, n_experts, top_k)
        self.experts = [MLXExpertMLP(d_model, d_ff) for _ in range(n_experts)]
        self.shared_experts = [MLXExpertMLP(d_model, d_ff) for _ in range(n_shared)]
        self.n_experts = n_experts
        self.top_k = top_k

    def __call__(self, x: mx.array) -> mx.array:
        # Attention stub
        x = self.attn_stub(x)

        # MoE
        residual = x
        x = self.moe_norm(x)
        expert_indices, scores = self.router(x)

        B, S, D = x.shape
        output = mx.zeros_like(x)

        for shared in self.shared_experts:
            output = output + shared(x)

        for b in range(B):
            for s in range(S):
                token = x[b : b + 1, s : s + 1, :]
                for k in range(self.top_k):
                    eidx = int(expert_indices[b, s, k].item())
                    weight = float(scores[b, s, eidx].item())
                    output = output.at[b : b + 1, s : s + 1, :].add(
                        self.experts[eidx](token) * weight
                    )

        return residual + output


def make_qwen_stub(
    n_layers: int = 4,
    n_experts: int = 16,
    top_k: int = 2,
) -> list[QwenMoEBlockStub]:
    """Create a stack of Qwen-like MoE blocks for benchmarking."""
    return [
        QwenMoEBlockStub(
            n_experts=n_experts,
            top_k=top_k,
        )
        for _ in range(n_layers)
    ]
