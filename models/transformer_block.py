"""
Transformer decoder block with Sparse MoE for latency-focused inference.

Based on the Qwen3.5 MLX implementation:
    ~/Documents/projects/mlx-lm/mlx_lm/models/qwen3_next.py   (DecoderLayer, SparseMoeBlock, MLP)
    ~/Documents/projects/mlx-lm/mlx_lm/models/switch_layers.py (SwitchLinear, SwitchGLU)
    ~/Documents/projects/mlx-lm/mlx_lm/models/activations.py   (swiglu)

Simplified vs Qwen3.5:
    - No GatedDeltaNet linear attention layers (all layers use GQA)
    - No decoder_sparse_step or mlp_only_layers (all layers have MoE)
    - No embeddings or lm_head (work at hidden state level)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from .attention import GQAttention, KVCache, create_attention_mask


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TransformerConfig:
    """Configuration for the transformer stack."""
    d_model: int = 2048
    d_ff: int = 8192
    n_heads: int = 16
    head_dim: int = 128
    n_kv_heads: int = 4
    n_experts: int = 4
    top_k: int = 2
    shared_expert_d_ff: int = 8192
    n_layers: int = 4
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    norm_topk_prob: bool = True


# ---------------------------------------------------------------------------
# SwiGLU activation — from activations.py:10-11
# ---------------------------------------------------------------------------

def swiglu(gate: mx.array, x: mx.array) -> mx.array:
    """SwiGLU activation: silu(gate) * x."""
    return nn.silu(gate) * x


# ---------------------------------------------------------------------------
# Helper functions for SwitchGLU — from switch_layers.py:12-24
# ---------------------------------------------------------------------------

def _gather_sort(x: mx.array, indices: mx.array):
    """Sort tokens by expert index for efficient gather_mm."""
    *_, M = indices.shape
    indices = indices.flatten()
    order = mx.argsort(indices)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // M], indices[order], inv_order


def _scatter_unsort(x: mx.array, inv_order: mx.array, shape=None):
    """Undo the sort to restore original token order."""
    x = x[inv_order]
    if shape is not None:
        x = mx.unflatten(x, 0, shape)
    return x


# ---------------------------------------------------------------------------
# SwitchLinear — from switch_layers.py:93-129
# ---------------------------------------------------------------------------

class SwitchLinear(nn.Module):
    """
    Batched linear using mx.gather_mm for expert-parallel matmul.

    Instead of looping over experts in Python, this packs all expert
    weights into a single (num_experts, output_dims, input_dims) tensor
    and uses mx.gather_mm to select the right weight matrix per token.
    """

    def __init__(
        self, input_dims: int, output_dims: int, num_experts: int, bias: bool = False
    ):
        super().__init__()
        # switch_layers.py:96-106
        scale = math.sqrt(1 / input_dims)
        self.weight = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(num_experts, output_dims, input_dims),
        )
        if bias:
            self.bias = mx.zeros((num_experts, output_dims))

    @property
    def input_dims(self):
        return self.weight.shape[2]

    @property
    def output_dims(self):
        return self.weight.shape[1]

    @property
    def num_experts(self):
        return self.weight.shape[0]

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False):
        # switch_layers.py:120-129 — key operation: mx.gather_mm
        x = mx.gather_mm(
            x,
            self["weight"].swapaxes(-1, -2),
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )
        if "bias" in self:
            x = x + mx.expand_dims(self["bias"][indices], -2)
        return x


# ---------------------------------------------------------------------------
# SwitchGLU — from switch_layers.py:160-199
# ---------------------------------------------------------------------------

class SwitchGLU(nn.Module):
    """
    Batched expert MLP using mx.gather_mm — NO per-expert Python loop.

    This is the key difference from the toy_moe.py approach: instead of
    calling each expert separately (expensive dispatch per expert), this
    uses gather_mm to run all selected experts in one fused operation.
    """

    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        bias: bool = False,
    ):
        super().__init__()
        # switch_layers.py:170-174
        self.gate_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.up_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.down_proj = SwitchLinear(hidden_dims, input_dims, num_experts, bias=bias)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # switch_layers.py:176-199
        x = mx.expand_dims(x, (-2, -3))  # :177

        # Sort for efficient gather_mm — switch_layers.py:181-185
        do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)

        x_up = self.up_proj(x, idx, sorted_indices=do_sort)       # :188
        x_gate = self.gate_proj(x, idx, sorted_indices=do_sort)    # :189
        x = self.down_proj(                                         # :190-194
            swiglu(x_gate, x_up),
            idx,
            sorted_indices=do_sort,
        )

        if do_sort:
            x = _scatter_unsort(x, inv_order, indices.shape)        # :196-197

        return x.squeeze(-2)  # :199


# ---------------------------------------------------------------------------
# MLP — from qwen3_next.py:151-159 (for shared expert)
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """SwiGLU MLP (used as the shared expert)."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        # qwen3_next.py:152-156
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        # qwen3_next.py:158-159
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


# ---------------------------------------------------------------------------
# SparseMoEBlock — from qwen3_next.py:298-334
# ---------------------------------------------------------------------------

class SparseMoEBlock(nn.Module):
    """
    Sparse Mixture of Experts block with shared expert.

    Uses SwitchGLU for efficient batched expert dispatch (mx.gather_mm)
    instead of per-expert Python loops. This is the production-quality
    pattern from mlx-lm, replacing the toy loop in toy_moe.py.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        dim = config.d_model
        # qwen3_next.py:300-313
        self.norm_topk_prob = config.norm_topk_prob
        self.num_experts = config.n_experts
        self.top_k = config.top_k

        self.gate = nn.Linear(dim, config.n_experts, bias=False)          # :309
        self.switch_mlp = SwitchGLU(dim, config.d_ff, config.n_experts)   # :310
        self.shared_expert = MLP(dim, config.shared_expert_d_ff)          # :312
        self.shared_expert_gate = nn.Linear(dim, 1, bias=False)           # :313

    def __call__(self, x: mx.array) -> mx.array:
        # qwen3_next.py:316-334
        gates = self.gate(x)                                                # :319
        gates = mx.softmax(gates, axis=-1, precise=True)                   # :320

        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]          # :323
        scores = mx.take_along_axis(gates, inds, axis=-1)                  # :324
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)           # :325-326

        y = self.switch_mlp(x, inds)                                       # :328
        y = (y * scores[..., None]).sum(axis=-2)                           # :329

        shared_y = self.shared_expert(x)                                   # :331
        shared_y = mx.sigmoid(self.shared_expert_gate(x)) * shared_y      # :332

        return y + shared_y                                                 # :334


# ---------------------------------------------------------------------------
# TransformerBlock — from qwen3_next.py:337-369
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """
    Single transformer decoder layer: attention + MoE.

    This is the unit of pipelining — in future phases, each block
    becomes one pipeline stage.

    Follows exact residual pattern from qwen3_next.py:362-369:
        r = attention(norm(x))
        h = x + r
        out = h + moe(norm(h))
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        # qwen3_next.py:339-355
        self.self_attn = GQAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
        )
        self.mlp = SparseMoEBlock(config)
        self.input_layernorm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[KVCache] = None,
    ) -> mx.array:
        # qwen3_next.py:362-369 — exact same residual pattern
        r = self.self_attn(self.input_layernorm(x), mask, cache)   # :364
        h = x + r                                                   # :366
        out = h + self.mlp(self.post_attention_layernorm(h))        # :368
        return out                                                   # :369


# ---------------------------------------------------------------------------
# TransformerStack — combines qwen3_next.py:372-401 + :429-430
# ---------------------------------------------------------------------------

class TransformerStack(nn.Module):
    """
    Stack of TransformerBlocks with per-layer KV caches.

    This is the top-level model object that the decode loop drives.
    No embeddings or lm_head — works at hidden state level for latency
    measurement.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        # qwen3_next.py:376-380
        self.layers = [TransformerBlock(config) for _ in range(config.n_layers)]
        self.norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)

    def make_caches(self) -> list[KVCache]:
        """Create fresh KV caches. — qwen3_next.py:429-430"""
        return [KVCache() for _ in self.layers]

    def __call__(
        self,
        x: mx.array,
        caches: Optional[list[KVCache]] = None,
        mask: Optional[mx.array] = None,
    ) -> mx.array:
        """
        Forward pass through all layers.

        For decode, call with caches from make_caches().
        Mask is auto-generated if not provided.
        """
        if caches is None:
            caches = [None] * len(self.layers)

        if mask is None:
            mask = create_attention_mask(x, caches[0] if caches[0] else None)

        # qwen3_next.py:397-399
        for layer, cache in zip(self.layers, caches):
            x = layer(x, mask=mask, cache=cache)

        return self.norm(x)  # qwen3_next.py:401
