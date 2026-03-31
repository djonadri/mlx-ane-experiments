"""
Hybrid decode loop: MLX attention + CoreML/ANE expert dispatch.

Routes selected MoE experts to CoreML for ANE execution while keeping
attention, routing, shared expert, and norms on MLX. This measures
whether ANE offloading helps or hurts at batch=1 decode.

Architecture:
    - Attention:     always MLX (KVCache is stateful, SDPA already fused)
    - Routing gate:  always MLX (tiny matmul, not worth bridge cost)
    - Shared expert: always MLX (runs every token, benefits from lazy eval)
    - Routed experts: selectively MLX or CoreML based on coreml_expert_ids

The materialization_ms field in LatencyBreakdown tracks the bridge
overhead (MLX<->NumPy conversion) for each CoreML expert call.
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
from hybrid.bridge import timed_bridge_call

try:
    from hybrid.coreml_runner import CoreMLExpert
    HAS_COREML = True
except ImportError:
    HAS_COREML = False


class HybridTransformerDecodeLoop:
    """
    Decode loop with selective CoreML expert offloading.

    Attention, routing, shared expert, and norms stay on MLX.
    Selected routed experts are dispatched to CoreML/ANE via the bridge.

    Args:
        config: transformer configuration
        coreml_expert_ids: which expert indices to route to CoreML (e.g. [0, 1])
        model_dir: directory containing exported .mlpackage files
        compute_units: CoreML compute units (CPU_AND_NE, ALL, CPU_ONLY)
        weights_path: optional path to saved MLX weights for consistency
    """

    def __init__(
        self,
        config: TransformerConfig,
        coreml_expert_ids: Optional[list[int]] = None,
        model_dir: str | Path = "exported",
        compute_units: str = "CPU_AND_NE",
        weights_path: Optional[str | Path] = None,
    ):
        self.config = config
        self.coreml_expert_ids = set(coreml_expert_ids or [])

        # Build MLX model
        self.stack = TransformerStack(config)
        if weights_path and Path(weights_path).exists():
            self.stack.load_weights(str(weights_path), strict=False)
        else:
            mx.eval(self.stack.parameters())
        self.caches: list[KVCache] = self.stack.make_caches()

        # Load CoreML experts per (layer, expert_id)
        self.coreml_experts: dict[tuple[int, int], CoreMLExpert] = {}
        if self.coreml_expert_ids and HAS_COREML:
            model_dir = Path(model_dir)
            for layer_idx in range(config.n_layers):
                for eid in self.coreml_expert_ids:
                    path = model_dir / f"layer_{layer_idx}_expert_{eid}.mlpackage"
                    if path.exists():
                        self.coreml_experts[(layer_idx, eid)] = CoreMLExpert(
                            str(path), compute_units=compute_units,
                        )

    @property
    def n_coreml_experts_loaded(self) -> int:
        """Number of CoreML expert models successfully loaded."""
        return len(self.coreml_experts)

    def reset(self):
        """Reset caches for a new sequence."""
        self.caches = self.stack.make_caches()

    def _expert_forward_mlx(
        self, layer_mlp, normed_h: mx.array, expert_id: int,
    ) -> mx.array:
        """Run a single expert on MLX using individual weight slices.

        Instead of batched gather_mm, directly index into the SwitchGLU
        weight tensors for the selected expert.
        """
        gate_w = layer_mlp.switch_mlp.gate_proj.weight[expert_id]
        up_w = layer_mlp.switch_mlp.up_proj.weight[expert_id]
        down_w = layer_mlp.switch_mlp.down_proj.weight[expert_id]
        gate_out = normed_h @ gate_w.T
        up_out = normed_h @ up_w.T
        return (nn.silu(gate_out) * up_out) @ down_w.T

    def _step(self, x: mx.array) -> tuple[mx.array, float]:
        """
        One forward pass through the stack with hybrid expert dispatch.

        Returns:
            (output, materialization_ms) — output tensor and total bridge overhead
        """
        mask = create_attention_mask(x, self.caches[0])
        total_materialization_ms = 0.0

        for layer_idx, (layer, cache) in enumerate(
            zip(self.stack.layers, self.caches)
        ):
            # Attention (always MLX — KVCache stateful, SDPA already fused)
            normed = layer.input_layernorm(x)
            attn_out = layer.self_attn(normed, mask, cache)
            h = x + attn_out

            # MoE
            normed_h = layer.post_attention_layernorm(h)

            # Check if any expert in this layer is on CoreML
            layer_has_coreml = any(
                (layer_idx, eid) in self.coreml_experts
                for eid in range(self.config.n_experts)
            )

            if not layer_has_coreml:
                # Standard SparseMoEBlock path (batched gather_mm)
                moe_out = layer.mlp(normed_h)
            else:
                # Hybrid path: routing on MLX, experts dispatched individually
                gates = layer.mlp.gate(normed_h)
                gates = mx.softmax(gates, axis=-1, precise=True)
                k = layer.mlp.top_k
                inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
                scores = mx.take_along_axis(gates, inds, axis=-1)
                if layer.mlp.norm_topk_prob:
                    scores = scores / scores.sum(axis=-1, keepdims=True)
                # Must materialize routing decision before dispatching
                mx.eval(inds, scores)

                # Per-expert dispatch
                expert_sum = None
                for ki in range(k):
                    eid = inds[0, 0, ki].item()
                    score = scores[..., ki:ki + 1]  # (B, S, 1) for broadcast

                    if (layer_idx, eid) in self.coreml_experts:
                        y_e, metrics = timed_bridge_call(
                            normed_h,
                            self.coreml_experts[(layer_idx, eid)],
                        )
                        total_materialization_ms += metrics.overhead_ms
                    else:
                        y_e = self._expert_forward_mlx(
                            layer.mlp, normed_h, eid,
                        )

                    weighted = y_e * score
                    expert_sum = (
                        weighted if expert_sum is None else expert_sum + weighted
                    )

                # Shared expert (always MLX)
                shared_y = layer.mlp.shared_expert(normed_h)
                shared_y = (
                    mx.sigmoid(layer.mlp.shared_expert_gate(normed_h)) * shared_y
                )
                moe_out = expert_sum + shared_y

            x = h + moe_out

        return self.stack.norm(x), total_materialization_ms

    def run(
        self,
        x: mx.array,
        n_tokens: int,
        n_warmup: int = 10,
    ) -> tuple[mx.array, list[LatencyBreakdown]]:
        """
        Run n_tokens decode steps with hybrid expert dispatch.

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
