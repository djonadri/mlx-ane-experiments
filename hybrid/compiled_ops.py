"""
Compiled wrappers for stateless hot operations.

Following the mlx-lm pattern: use @mx.compile on specific pure functions,
NOT entire layers. This avoids the KVCache statefulness problem while
still reducing dispatch overhead for hot inner-loop operations.

Reference patterns:
    ~/Documents/projects/mlx-lm/mlx_lm/models/rwkv7.py — @partial(mx.compile, shapeless=True)
    ~/Documents/projects/mlx-lm/mlx_lm/models/minimax.py — sharded compiled norms
"""
from __future__ import annotations

from functools import partial

import mlx.core as mx
import mlx.nn as nn


# ---------------------------------------------------------------------------
# Compiled routing gate — fuses gate matmul + softmax
# From models/transformer_block.py:SparseMoEBlock.__call__ lines 228-235
#
# Note: argpartition + slice are NOT compiled because the slice [.., -top_k:]
# has a shape that depends on the runtime value of top_k, which mx.compile
# cannot infer (ValueError: Slice cannot infer output shapes).
# ---------------------------------------------------------------------------

@partial(mx.compile, shapeless=True)
def _compiled_gate_softmax(
    x: mx.array,
    gate_weight: mx.array,
) -> mx.array:
    """Compiled gate matmul + softmax. Fuses 2 ops into 1 kernel."""
    return mx.softmax(x @ gate_weight.T, axis=-1, precise=True)


def compiled_routing_gate(
    x: mx.array,
    gate_weight: mx.array,
    top_k: int,
    norm_topk_prob: bool,
) -> tuple[mx.array, mx.array]:
    """
    Routing: compiled(gate + softmax) -> argpartition -> score normalization.

    The gate matmul + softmax are fused via mx.compile. The argpartition
    and slicing run outside the compiled region because the output shape
    depends on top_k (a runtime value).

    Args:
        x: hidden state [B, S, D]
        gate_weight: [n_experts, D] gate projection weights
        top_k: number of experts to select
        norm_topk_prob: whether to normalize scores

    Returns:
        (indices, scores) — indices [B, S, top_k], scores [B, S, top_k]
    """
    gates = _compiled_gate_softmax(x, gate_weight)
    inds = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    return inds, scores


# ---------------------------------------------------------------------------
# Compiled SwiGLU — fuses silu + multiply
# From models/transformer_block.py:swiglu (line 52-54)
# ---------------------------------------------------------------------------

@partial(mx.compile, shapeless=True)
def compiled_swiglu(gate: mx.array, x: mx.array) -> mx.array:
    """Compiled SwiGLU: silu(gate) * x. Fuses 2 ops."""
    return nn.silu(gate) * x


# ---------------------------------------------------------------------------
# Compiled RMSNorm — for use in compiled attention pre-projection
# ---------------------------------------------------------------------------

@partial(mx.compile, shapeless=True)
def compiled_rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """Compiled RMSNorm without nn.Module wrapper."""
    return mx.fast.rms_norm(x, weight, eps)
