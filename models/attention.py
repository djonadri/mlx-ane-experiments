"""
GQA attention with RoPE and KV cache for latency-focused inference.

Based on the Qwen3.5 MLX implementation:
    ~/Documents/projects/mlx-lm/mlx_lm/models/qwen3_next.py  (Qwen3NextAttention)
    ~/Documents/projects/mlx-lm/mlx_lm/models/cache.py        (KVCache)
    ~/Documents/projects/mlx-lm/mlx_lm/models/base.py         (create_attention_mask)

Simplified vs Qwen3.5:
    - No sigmoid gate on attention output (Q proj outputs 1x, not 2x)
    - No partial_rotary_factor (full rotation)
    - No GatedDeltaNet linear attention layers
    - No window_size or padding in masks
"""
from __future__ import annotations

from typing import Optional

import mlx.core as mx
import mlx.nn as nn


# ---------------------------------------------------------------------------
# KV Cache — adapted from cache.py:323-406
# ---------------------------------------------------------------------------

class KVCache:
    """
    Stateful KV cache for one attention layer.

    Uses step-based pre-allocation (same pattern as mlx-lm KVCache).
    Pre-allocates in chunks of `step` entries to avoid frequent reallocation.

    This is a critical data structure for the "keep data hot" principle.
    The cache lives in MLX-managed memory (unified memory fabric).
    """
    step = 256  # cache.py:324

    def __init__(self):
        self.keys: Optional[mx.array] = None    # cache.py:327
        self.values: Optional[mx.array] = None   # cache.py:328
        self.offset: int = 0                      # cache.py:329

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        """
        Append new K/V and return the full cache.

        Adapted from cache.py:331-353.
        """
        prev = self.offset

        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            # Allocate or grow — cache.py:333-348
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + keys.shape[2] - 1) // self.step
            k_shape = (B, n_kv_heads, n_steps * self.step, k_head_dim)
            v_shape = (B, n_kv_heads, n_steps * self.step, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        self.offset += keys.shape[2]
        self.keys[..., prev:self.offset, :] = keys
        self.values[..., prev:self.offset, :] = values
        return self.keys[..., :self.offset, :], self.values[..., :self.offset, :]

    @property
    def memory_bytes(self) -> int:
        """Track memory for 'keep data hot' monitoring."""
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes  # cache.py:403-405

    def reset(self):
        """Clear the cache for a new sequence."""
        self.keys = None
        self.values = None
        self.offset = 0


# ---------------------------------------------------------------------------
# Attention mask — simplified from base.py:24-55
# ---------------------------------------------------------------------------

def create_causal_mask(N: int, offset: int = 0) -> mx.array:
    """
    Create a causal attention mask.

    Simplified from base.py:24-42 (no window_size, no padding).
    """
    rinds = mx.arange(offset + N)
    linds = mx.arange(offset, offset + N) if offset else rinds
    linds = linds[:, None]
    rinds = rinds[None]
    mask = linds >= rinds
    return mask


def create_attention_mask(h: mx.array, cache: Optional[KVCache] = None):
    """
    Create mask for attention.

    Simplified from base.py:45-55.
    For decode (N=1 with cache), returns None (no mask needed).
    For prefill (N>1), returns causal mask.
    """
    N = h.shape[1]
    if cache is not None and cache.offset > 0 and N == 1:
        return None
    if N > 1:
        offset = cache.offset - N if cache is not None else 0
        return create_causal_mask(N, offset=max(offset, 0))
    return None


# ---------------------------------------------------------------------------
# GQA Attention — adapted from qwen3_next.py:71-148
# ---------------------------------------------------------------------------

class GQAttention(nn.Module):
    """
    Grouped Query Attention with RoPE and KV cache.

    Based on Qwen3NextAttention (qwen3_next.py:71-148).

    Simplified:
        - No sigmoid gate on output (Qwen3.5 Q proj outputs 2x, splits into
          queries + gate, applies mx.sigmoid(gate) at output. We skip this.)
        - Full rotation (no partial_rotary_factor).
        - Uses nn.RoPE directly (not initialize_rope() factory).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        # Projections — qwen3_next.py:79-98
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)

        # QK norms — qwen3_next.py:100-101
        self.q_norm = nn.RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=rms_norm_eps)

        # RoPE — simplified from qwen3_next.py:103-109
        # Qwen3.5 uses initialize_rope() with partial_rotary_factor=0.25
        # We use full rotation via nn.RoPE (equivalent to rope_utils.py:214
        # with default type and scale=1.0)
        self.rope = nn.RoPE(head_dim, base=rope_theta)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[KVCache] = None,
    ) -> mx.array:
        B, L, D = x.shape  # qwen3_next.py:117

        # QKV projections — qwen3_next.py:119-133
        queries = self.q_proj(x).reshape(B, L, self.n_heads, -1)
        keys = self.k_proj(x).reshape(B, L, self.n_kv_heads, -1)
        values = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1)

        # QK norms + transpose to (B, H, L, D) — qwen3_next.py:127-133
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys).transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        # RoPE + cache — qwen3_next.py:135-141
        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)

        # Scaled dot-product attention — qwen3_next.py:143-144, base.py:130
        output = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )

        # Output projection — qwen3_next.py:146-148
        # NOTE: Qwen3.5 applies `self.o_proj(output * mx.sigmoid(gate))`.
        # We drop the gate for simplicity.
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)
