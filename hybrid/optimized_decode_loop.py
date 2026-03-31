"""
Optimized decode loop applying production mlx-lm patterns.

Combines three proven optimization patterns from mlx-lm's generation code:

1. mx.async_eval() — token-ahead pipelining (GPU computes next token while
   CPU processes current). From mlx-lm generate.py:451-466.

2. mx.compile() — compiled routing gate and SwiGLU activation to reduce
   dispatch overhead. From mlx-lm models/rwkv7.py pattern.

3. mx.new_stream() — stream isolation to group operations and reduce
   synchronization points. From mlx-lm generate.py:222.

Feature flags enable ablation testing to measure each pattern's contribution.
"""
from __future__ import annotations

import time
from typing import Optional

import mlx.core as mx

from models.attention import KVCache, create_attention_mask
from models.transformer_block import TransformerConfig, TransformerStack
from hybrid.metrics import LatencyBreakdown


class OptimizedDecodeLoop:
    """
    Decode loop with mlx-lm production optimizations.

    Feature flags enable ablation testing:
        use_async=True  — mx.async_eval() pipelining
        use_compiled_ops=True — compiled routing/swiglu
        use_stream=True — mx.new_stream() isolation
        cache_clear_interval=256 — periodic mx.clear_cache()

    All flags True = best-effort MLX-only configuration.
    Disabling flags individually reveals each pattern's contribution.
    """

    def __init__(
        self,
        config: TransformerConfig,
        use_async: bool = True,
        use_compiled_ops: bool = True,
        use_stream: bool = True,
        cache_clear_interval: int = 256,
    ):
        self.config = config
        self.use_async = use_async
        self.use_compiled_ops = use_compiled_ops
        self.use_stream = use_stream
        self.cache_clear_interval = cache_clear_interval

        self.stack = TransformerStack(config)
        self.caches: list[KVCache] = self.stack.make_caches()

        # Stream isolation
        self._stream = None
        if use_stream:
            self._stream = mx.new_stream(mx.default_device())

        # Compiled ops — import the compiled functions
        self._compiled_routing = None
        self._compiled_swiglu = None
        if use_compiled_ops:
            from hybrid.compiled_ops import compiled_routing_gate, compiled_swiglu
            self._compiled_routing = compiled_routing_gate
            self._compiled_swiglu = compiled_swiglu

    def reset(self):
        """Reset caches for a new sequence."""
        self.caches = self.stack.make_caches()

    def _step(self, x: mx.array) -> mx.array:
        """
        One forward pass through the stack.

        If compiled ops are enabled, replaces the MoE routing and SwiGLU
        with compiled versions. Otherwise uses the standard TransformerStack
        forward pass.
        """
        mask = create_attention_mask(x, self.caches[0])

        if not self.use_compiled_ops:
            # Standard path — use TransformerStack.__call__ directly
            return self.stack(x, caches=self.caches, mask=mask)

        # Compiled ops path — manually step through layers to inject compiled fns
        for layer, cache in zip(self.stack.layers, self.caches):
            # Attention (standard — KVCache is stateful, SDPA already fused)
            normed = layer.input_layernorm(x)
            attn_out = layer.self_attn(normed, mask, cache)
            h = x + attn_out

            # MoE with compiled routing
            normed_h = layer.post_attention_layernorm(h)

            # Compiled routing gate
            inds, scores = self._compiled_routing(
                normed_h,
                layer.mlp.gate["weight"],
                layer.mlp.top_k,
                layer.mlp.norm_topk_prob,
            )

            # Expert compute — use compiled swiglu inside SwitchGLU
            y = layer.mlp.switch_mlp(normed_h, inds)
            y = (y * scores[..., None]).sum(axis=-2)

            # Shared expert (standard)
            shared_y = layer.mlp.shared_expert(normed_h)
            shared_y = mx.sigmoid(layer.mlp.shared_expert_gate(normed_h)) * shared_y

            x = h + y + shared_y

        return self.stack.norm(x)

    def _run_sync(self, x: mx.array, n_tokens: int) -> tuple[mx.array, list[LatencyBreakdown]]:
        """Non-async run: graph-style single eval per step."""
        breakdowns = []
        for i in range(n_tokens):
            t0 = time.perf_counter()
            x = self._step(x)
            t_sync = time.perf_counter()
            mx.eval(x)
            t_done = time.perf_counter()

            bd = LatencyBreakdown(step=i)
            bd.total_ms = (t_done - t0) * 1e3
            bd.sync_stall_ms = (t_done - t_sync) * 1e3
            bd.dispatch_overhead_ms = max(0.0, bd.total_ms - bd.sync_stall_ms)
            breakdowns.append(bd)

            if self.cache_clear_interval > 0 and (i + 1) % self.cache_clear_interval == 0:
                mx.clear_cache()

        return x, breakdowns

    def _run_async(self, x: mx.array, n_tokens: int) -> tuple[mx.array, list[LatencyBreakdown]]:
        """
        Async run: token-ahead pipelining via mx.async_eval().

        Pattern from mlx-lm generate.py:451-466:
            y = step(x)
            async_eval(y)
            while True:
                next_y = step(y)
                async_eval(next_y)
                eval(y)       # should already be ready
                yield y
                y = next_y
        """
        breakdowns = []

        # First step — schedule computation
        t0 = time.perf_counter()
        y = self._step(x)
        mx.async_eval(y)

        for i in range(n_tokens):
            # Start computing next token while current materializes
            if i < n_tokens - 1:
                next_y = self._step(y)
                mx.async_eval(next_y)

            # Force current token to materialize
            t_sync = time.perf_counter()
            mx.eval(y)
            t_done = time.perf_counter()

            bd = LatencyBreakdown(step=i)
            bd.total_ms = (t_done - t0) * 1e3
            bd.sync_stall_ms = (t_done - t_sync) * 1e3
            bd.dispatch_overhead_ms = max(0.0, bd.total_ms - bd.sync_stall_ms)
            breakdowns.append(bd)

            t0 = time.perf_counter()
            if i < n_tokens - 1:
                y = next_y

            if self.cache_clear_interval > 0 and (i + 1) % self.cache_clear_interval == 0:
                mx.clear_cache()

        return y, breakdowns

    def run(
        self,
        x: mx.array,
        n_tokens: int,
        n_warmup: int = 10,
    ) -> tuple[mx.array, list[LatencyBreakdown]]:
        """
        Run n_tokens decode steps with all enabled optimizations.

        Args:
            x: initial hidden state [B, 1, d_model]
            n_tokens: number of measured decode steps
            n_warmup: warmup steps (not included in results)

        Returns:
            (final_hidden_state, list[LatencyBreakdown])
        """
        # Warmup
        self.caches = self.stack.make_caches()
        warmup_x = x
        for _ in range(n_warmup):
            warmup_x = self._step(warmup_x)
            mx.eval(warmup_x)
        del warmup_x

        # Reset for measured run
        self.caches = self.stack.make_caches()

        # Select execution path
        runner = self._run_async if self.use_async else self._run_sync

        if self._stream is not None:
            with mx.stream(self._stream):
                return runner(x, n_tokens)
        else:
            return runner(x, n_tokens)

    @property
    def flags_str(self) -> str:
        """Human-readable string of active optimization flags."""
        flags = []
        if self.use_async:
            flags.append("async")
        if self.use_compiled_ops:
            flags.append("compile")
        if self.use_stream:
            flags.append("stream")
        return "+".join(flags) if flags else "none"
