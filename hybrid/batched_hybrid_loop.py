"""
Batched hybrid decode loop: 1 CoreML call per layer instead of top_k.

Uses ExpertMLPGroup to batch all experts into a single CoreML model.
The routing gate runs on MLX, builds a full expert_weights vector
(zeros for non-selected experts), and sends one batched call to CoreML.

This reduces bridge calls from top_k * n_layers to n_layers per step,
halving overhead for top_k=2. Combined with batch>1 decode (which
amortizes bridge cost across tokens), this tests whether ANE can
overtake pure MLX at large enough d_model and batch_size.

Architecture (same as Phase 4, but with batched expert dispatch):
    - Attention:      always MLX (KVCache stateful, SDPA fused)
    - Routing gate:   always MLX (tiny matmul)
    - Shared expert:  always MLX (runs every token)
    - Routed experts: single batched CoreML call per layer
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from models.attention import KVCache, create_attention_mask
from models.transformer_block import TransformerConfig, TransformerStack
from hybrid.metrics import LatencyBreakdown
from hybrid.bridge import timed_bridge_call_group

try:
    from hybrid.coreml_runner import CoreMLExpertGroup
    HAS_COREML = True
except ImportError:
    HAS_COREML = False


class BatchedHybridDecodeLoop:
    """
    Decode loop with batched CoreML expert group dispatch.

    Instead of calling CoreML once per selected expert (Phase 4),
    calls it once per layer with all expert weights packed into a
    single ExpertMLPGroup model.

    Args:
        config: transformer configuration
        use_coreml: whether to use CoreML for routed experts
        model_dir: directory containing exported .mlpackage files
        compute_units: CoreML compute units (CPU_AND_NE, ALL, CPU_ONLY)
        weights_path: optional path to saved MLX weights for consistency
    """

    def __init__(
        self,
        config: TransformerConfig,
        use_coreml: bool = False,
        model_dir: str | Path = "exported",
        compute_units: str = "CPU_AND_NE",
        weights_path: Optional[str | Path] = None,
    ):
        self.config = config
        self.use_coreml = use_coreml

        # Build MLX model
        self.stack = TransformerStack(config)
        if weights_path and Path(weights_path).exists():
            self.stack.load_weights(str(weights_path), strict=False)
        else:
            mx.eval(self.stack.parameters())
        self.caches: list[KVCache] = self.stack.make_caches()

        # Load CoreML expert groups (one per layer)
        self.coreml_groups: dict[int, CoreMLExpertGroup] = {}
        if self.use_coreml and HAS_COREML:
            model_dir = Path(model_dir)
            for layer_idx in range(config.n_layers):
                path = model_dir / f"layer_{layer_idx}_expert_group.mlpackage"
                if path.exists():
                    self.coreml_groups[layer_idx] = CoreMLExpertGroup(
                        str(path), compute_units=compute_units,
                    )

    @property
    def n_coreml_groups_loaded(self) -> int:
        return len(self.coreml_groups)

    def reset(self):
        self.caches = self.stack.make_caches()

    def _build_expert_weights(
        self,
        inds: mx.array,
        scores: mx.array,
        batch_size: int,
    ) -> mx.array:
        """Build full expert_weights vector from top-k routing results.

        Args:
            inds: [B, 1, top_k] — selected expert indices
            scores: [B, 1, top_k] — normalized routing scores
            batch_size: B

        Returns:
            [B, 1, n_experts] — full routing weights (zeros for non-selected)
        """
        n_experts = self.config.n_experts
        # Must materialize inds to iterate over selected experts
        mx.eval(inds, scores)

        full_weights = mx.zeros((batch_size, 1, n_experts))
        for ki in range(self.config.top_k):
            # Build a one-hot-like update for this top-k slot
            ki_scores = scores[..., ki:ki + 1]  # (B, 1, 1)
            ki_inds = inds[..., ki]  # (B, 1)

            # For each batch element, scatter the score into the right position
            for b in range(batch_size):
                eid = ki_inds[b, 0].item()
                # Use numpy-style indexing to build the array
                full_weights = full_weights.at[b, 0, eid].add(ki_scores[b, 0, 0])

        mx.eval(full_weights)
        return full_weights

    def _moe_forward_mlx(
        self,
        layer,
        normed_h: mx.array,
    ) -> mx.array:
        """Standard MLX MoE forward (batched gather_mm via SparseMoEBlock)."""
        return layer.mlp(normed_h)

    def _moe_forward_coreml(
        self,
        layer,
        layer_idx: int,
        normed_h: mx.array,
        batch_size: int,
    ) -> tuple[mx.array, float]:
        """Hybrid MoE forward: routing on MLX, batched experts on CoreML.

        Returns:
            (moe_output, materialization_ms)
        """
        # Routing gate (always MLX — tiny matmul)
        gates = layer.mlp.gate(normed_h)
        gates = mx.softmax(gates, axis=-1, precise=True)
        k = layer.mlp.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if layer.mlp.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)

        # Build full expert_weights vector
        expert_weights = self._build_expert_weights(inds, scores, batch_size)

        # Single batched CoreML call for all routed experts
        routed_out, metrics = timed_bridge_call_group(
            normed_h,
            expert_weights,
            self.coreml_groups[layer_idx],
        )

        # Shared expert (always MLX)
        shared_y = layer.mlp.shared_expert(normed_h)
        shared_y = mx.sigmoid(layer.mlp.shared_expert_gate(normed_h)) * shared_y

        return routed_out + shared_y, metrics.overhead_ms

    def _step(self, x: mx.array) -> tuple[mx.array, float]:
        """
        One forward pass through the stack with batched hybrid dispatch.

        Returns:
            (output, total_materialization_ms)
        """
        mask = create_attention_mask(x, self.caches[0])
        total_materialization_ms = 0.0
        batch_size = x.shape[0]

        for layer_idx, (layer, cache) in enumerate(
            zip(self.stack.layers, self.caches)
        ):
            # Attention (always MLX)
            normed = layer.input_layernorm(x)
            attn_out = layer.self_attn(normed, mask, cache)
            h = x + attn_out

            # MoE
            normed_h = layer.post_attention_layernorm(h)

            if layer_idx in self.coreml_groups:
                moe_out, mat_ms = self._moe_forward_coreml(
                    layer, layer_idx, normed_h, batch_size,
                )
                total_materialization_ms += mat_ms
            else:
                moe_out = self._moe_forward_mlx(layer, normed_h)

            x = h + moe_out

        return self.stack.norm(x), total_materialization_ms

    def run(
        self,
        x: mx.array,
        n_tokens: int,
        n_warmup: int = 10,
    ) -> tuple[mx.array, list[LatencyBreakdown]]:
        """
        Run n_tokens decode steps with batched hybrid dispatch.

        Returns:
            (final_hidden_state, list[LatencyBreakdown])
        """
        # Warmup
        self.caches = self.stack.make_caches()
        warmup_x = x
        for _ in range(n_warmup):
            warmup_x, _ = self._step(warmup_x)
            mx.eval(warmup_x)
        del warmup_x

        # Reset for measured run
        self.caches = self.stack.make_caches()

        breakdowns = []
        for i in range(n_tokens):
            t0 = time.perf_counter()
            x, mat_ms = self._step(x)
            t_sync = time.perf_counter()
            mx.eval(x)
            t_done = time.perf_counter()

            bd = LatencyBreakdown(step=i)
            bd.total_ms = (t_done - t0) * 1e3
            bd.sync_stall_ms = (t_done - t_sync) * 1e3
            bd.materialization_ms = mat_ms
            bd.dispatch_overhead_ms = max(
                0.0, bd.total_ms - bd.sync_stall_ms - bd.materialization_ms,
            )
            breakdowns.append(bd)

        return x, breakdowns
