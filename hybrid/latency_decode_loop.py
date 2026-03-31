"""
Instrumented decode loop for latency decomposition.

This is the core experiment driver for the Dally-inspired research question:
"Where does coordination overhead live during single-user decode?"

Three sync strategies expose the coordination tax:

    eager — mx.eval() after every op (attention, norm, routing, experts,
            cache update). Maximum sync stalls, but per-op timing possible.

    lazy  — mx.eval() only at layer boundaries. Fewer sync points,
            realistic for production code.

    graph — mx.compile() the layer forward pass. Minimum overhead,
            black-box timing (per-op breakdown unavailable).

The difference between eager and graph total time = total coordination tax.

Uses TransformerStack from models/transformer_block.py (Phase 1).
Uses LatencyBreakdown/LatencySummary from hybrid/metrics.py (Phase 0).
"""
from __future__ import annotations

import time
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from models.attention import KVCache, create_attention_mask
from models.transformer_block import TransformerConfig, TransformerStack
from hybrid.metrics import LatencyBreakdown


# ---------------------------------------------------------------------------
# Instrumented decode loop
# ---------------------------------------------------------------------------

class InstrumentedDecodeLoop:
    """
    Decode loop that measures where time goes at each step.

    Each call to step() produces a LatencyBreakdown showing the split
    between communication costs (dispatch, sync, materialization) and
    compute costs (attention, experts, routing, norms, KV cache).

    The sync_strategy parameter controls how aggressively we synchronize:
      - "eager":  mx.eval() after every op → per-op timing, max stalls
      - "lazy":   mx.eval() at layer boundaries → realistic overhead
      - "graph":  mx.compile() each layer → minimum overhead
    """

    def __init__(
        self,
        config: TransformerConfig,
        sync_strategy: str = "lazy",
    ):
        self.config = config
        self.sync_strategy = sync_strategy
        self.stack = TransformerStack(config)
        self.caches: list[KVCache] = self.stack.make_caches()

        # For graph mode, we use a single mx.eval() at the end of all layers
        # instead of per-layer evals. mx.compile() cannot accept stateful
        # KVCache objects as arguments, so we approximate minimum-overhead
        # execution by deferring all evaluation to the end. The key insight
        # remains: eager vs graph total time difference = coordination tax.

    def reset(self):
        """Reset caches for a new sequence."""
        self.caches = self.stack.make_caches()

    # -------------------------------------------------------------------
    # Per-strategy step implementations
    # -------------------------------------------------------------------

    def _step_eager(self, x: mx.array, step_idx: int) -> tuple[mx.array, LatencyBreakdown]:
        """
        Eager mode: mx.eval() after every operation.

        This gives per-op timing at the cost of maximum sync stalls.
        The sync_stall_ms accumulates all time spent inside mx.eval().
        """
        bd = LatencyBreakdown(step=step_idx)
        t_total_start = time.perf_counter()
        total_sync_ms = 0.0
        total_attention_ms = 0.0
        total_expert_ms = 0.0
        total_routing_ms = 0.0
        total_norm_ms = 0.0
        total_kv_ms = 0.0

        mask = create_attention_mask(x, self.caches[0])

        for i, (layer, cache) in enumerate(zip(self.stack.layers, self.caches)):
            t_layer_start = time.perf_counter()

            # Input layernorm
            t0 = time.perf_counter()
            normed = layer.input_layernorm(x)
            t_sync_start = time.perf_counter()
            mx.eval(normed)
            total_sync_ms += (time.perf_counter() - t_sync_start) * 1e3
            total_norm_ms += (time.perf_counter() - t0) * 1e3

            # Attention (includes RoPE, QKV proj, SDPA, output proj)
            t0 = time.perf_counter()
            attn_out = layer.self_attn(normed, mask, cache)
            t_sync_start = time.perf_counter()
            mx.eval(attn_out)
            total_sync_ms += (time.perf_counter() - t_sync_start) * 1e3
            total_attention_ms += (time.perf_counter() - t0) * 1e3

            # Residual + post-attention norm
            h = x + attn_out
            t0 = time.perf_counter()
            normed_h = layer.post_attention_layernorm(h)
            t_sync_start = time.perf_counter()
            mx.eval(normed_h)
            total_sync_ms += (time.perf_counter() - t_sync_start) * 1e3
            total_norm_ms += (time.perf_counter() - t0) * 1e3

            # MoE: routing
            t0 = time.perf_counter()
            gates = layer.mlp.gate(normed_h)
            gates = mx.softmax(gates, axis=-1, precise=True)
            k = layer.mlp.top_k
            inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if layer.mlp.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            t_sync_start = time.perf_counter()
            mx.eval(inds, scores)
            total_sync_ms += (time.perf_counter() - t_sync_start) * 1e3
            total_routing_ms += (time.perf_counter() - t0) * 1e3

            # MoE: expert compute (SwitchGLU + shared expert)
            t0 = time.perf_counter()
            y = layer.mlp.switch_mlp(normed_h, inds)
            y = (y * scores[..., None]).sum(axis=-2)
            shared_y = layer.mlp.shared_expert(normed_h)
            shared_y = mx.sigmoid(layer.mlp.shared_expert_gate(normed_h)) * shared_y
            moe_out = y + shared_y
            t_sync_start = time.perf_counter()
            mx.eval(moe_out)
            total_sync_ms += (time.perf_counter() - t_sync_start) * 1e3
            total_expert_ms += (time.perf_counter() - t0) * 1e3

            # Residual
            x = h + moe_out

            layer_ms = (time.perf_counter() - t_layer_start) * 1e3
            bd.per_layer_ms.append({"layer": i, "total_ms": layer_ms})

        # Final norm
        t0 = time.perf_counter()
        x = self.stack.norm(x)
        t_sync_start = time.perf_counter()
        mx.eval(x)
        total_sync_ms += (time.perf_counter() - t_sync_start) * 1e3
        total_norm_ms += (time.perf_counter() - t0) * 1e3

        bd.total_ms = (time.perf_counter() - t_total_start) * 1e3
        bd.sync_stall_ms = total_sync_ms
        bd.attention_ms = total_attention_ms
        bd.expert_ms = total_expert_ms
        bd.routing_ms = total_routing_ms
        bd.norm_ms = total_norm_ms
        bd.kv_cache_update_ms = total_kv_ms
        # dispatch_overhead = total - (compute + sync) — the residual
        bd.dispatch_overhead_ms = max(0.0, bd.total_ms - (bd.compute_ms + bd.sync_stall_ms))

        return x, bd

    def _step_lazy(self, x: mx.array, step_idx: int) -> tuple[mx.array, LatencyBreakdown]:
        """
        Lazy mode: mx.eval() only at layer boundaries.

        Per-op breakdown is approximate (overlapped with lazy evaluation).
        sync_stall_ms captures the per-layer eval cost.
        """
        bd = LatencyBreakdown(step=step_idx)
        t_total_start = time.perf_counter()
        total_sync_ms = 0.0

        mask = create_attention_mask(x, self.caches[0])

        for i, (layer, cache) in enumerate(zip(self.stack.layers, self.caches)):
            t_layer_start = time.perf_counter()

            # Full layer forward (builds lazy graph)
            x = layer(x, mask=mask, cache=cache)

            # Single eval at layer boundary
            t_sync_start = time.perf_counter()
            mx.eval(x)
            sync_ms = (time.perf_counter() - t_sync_start) * 1e3
            total_sync_ms += sync_ms

            layer_ms = (time.perf_counter() - t_layer_start) * 1e3
            bd.per_layer_ms.append({
                "layer": i,
                "total_ms": layer_ms,
                "sync_ms": sync_ms,
            })

        # Final norm
        t0 = time.perf_counter()
        x = self.stack.norm(x)
        t_sync_start = time.perf_counter()
        mx.eval(x)
        total_sync_ms += (time.perf_counter() - t_sync_start) * 1e3

        bd.total_ms = (time.perf_counter() - t_total_start) * 1e3
        bd.sync_stall_ms = total_sync_ms
        # In lazy mode, per-op breakdown is not available — only total and sync
        bd.dispatch_overhead_ms = max(0.0, bd.total_ms - bd.sync_stall_ms)

        return x, bd

    def _step_graph(self, x: mx.array, step_idx: int) -> tuple[mx.array, LatencyBreakdown]:
        """
        Graph mode: single mx.eval() at the end of all layers.

        No per-op or per-layer sync — the entire forward pass builds a lazy
        computation graph, then a single eval drains it. This represents the
        minimum achievable sync overhead. The difference between eager and
        graph total time = total coordination tax.

        Note: mx.compile() cannot accept stateful KVCache objects, so we
        approximate compiled execution by deferring all evaluation.
        """
        bd = LatencyBreakdown(step=step_idx)
        t_total_start = time.perf_counter()

        mask = create_attention_mask(x, self.caches[0])

        # Run all layers without intermediate evals (lazy graph builds up)
        for i, (layer, cache) in enumerate(zip(self.stack.layers, self.caches)):
            x = layer(x, mask=mask, cache=cache)

        # Final norm
        x = self.stack.norm(x)

        # Single eval for entire forward pass
        t_sync_start = time.perf_counter()
        mx.eval(x)
        sync_ms = (time.perf_counter() - t_sync_start) * 1e3

        bd.total_ms = (time.perf_counter() - t_total_start) * 1e3
        bd.sync_stall_ms = sync_ms
        bd.dispatch_overhead_ms = max(0.0, bd.total_ms - bd.sync_stall_ms)

        return x, bd

    # -------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------

    def step(self, x: mx.array, step_idx: int = 0) -> tuple[mx.array, LatencyBreakdown]:
        """
        One decode step with timing instrumentation.

        Args:
            x: hidden state [B, 1, d_model]
            step_idx: step number for the breakdown

        Returns:
            (output, LatencyBreakdown)
        """
        if self.sync_strategy == "eager":
            return self._step_eager(x, step_idx)
        elif self.sync_strategy == "lazy":
            return self._step_lazy(x, step_idx)
        elif self.sync_strategy == "graph":
            return self._step_graph(x, step_idx)
        else:
            raise ValueError(f"Unknown sync_strategy: {self.sync_strategy}")

    def run(
        self,
        x: mx.array,
        n_tokens: int,
        n_warmup: int = 10,
    ) -> tuple[mx.array, list[LatencyBreakdown]]:
        """
        Run n_tokens decode steps, collecting per-step breakdowns.

        Follows the same warmup/measure pattern as run_hybrid_decode()
        in hybrid/decode_loop.py.

        Args:
            x: initial hidden state [B, 1, d_model]
            n_tokens: number of measured decode steps
            n_warmup: warmup steps (not included in results)

        Returns:
            (final_hidden_state, list[LatencyBreakdown])
        """
        # Warmup (with separate caches to avoid polluting measurements)
        warmup_caches = self.caches
        self.caches = self.stack.make_caches()
        warmup_x = x
        for i in range(n_warmup):
            warmup_x, _ = self.step(warmup_x, step_idx=i)
        del warmup_x

        # Reset caches for measured run
        self.caches = self.stack.make_caches()

        # Measured run
        breakdowns = []
        for i in range(n_tokens):
            x, bd = self.step(x, step_idx=i)
            breakdowns.append(bd)

        return x, breakdowns
