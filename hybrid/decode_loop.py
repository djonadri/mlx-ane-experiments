"""
Hybrid decode loop.

This is the main experiment driver. It runs token-by-token decode
using a mix of MLX and Core ML expert backends, collecting detailed
timing metrics at each step.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from hybrid.bridge import timed_bridge_call, BridgeMetrics
from hybrid.router import HybridRouter, RoutingDecision
from hybrid.coreml_runner import CoreMLExpert


@dataclass
class StepMetrics:
    """Metrics for one decode step."""
    step: int = 0
    total_ms: float = 0.0
    routing_ms: float = 0.0
    mlx_expert_ms: float = 0.0
    coreml_expert_ms: float = 0.0
    bridge_overhead_ms: float = 0.0
    n_mlx_experts: int = 0
    n_coreml_experts: int = 0
    backend_used: str = ""  # "mlx_only", "coreml_only", "hybrid"

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "total_ms": self.total_ms,
            "routing_ms": self.routing_ms,
            "mlx_expert_ms": self.mlx_expert_ms,
            "coreml_expert_ms": self.coreml_expert_ms,
            "bridge_overhead_ms": self.bridge_overhead_ms,
            "n_mlx_experts": self.n_mlx_experts,
            "n_coreml_experts": self.n_coreml_experts,
            "backend_used": self.backend_used,
        }


class HybridMoEBlock:
    """
    MoE block that can dispatch experts to either MLX or Core ML.

    This is the core experimental unit. It wraps:
    - An MLX-native router
    - A set of MLX experts
    - A set of Core ML experts (loaded from .mlpackage)
    - A hybrid router that decides which backend handles each expert
    """

    def __init__(
        self,
        norm: nn.RMSNorm,
        router_module: nn.Module,
        mlx_experts: list,
        shared_experts: list,
        hybrid_router: HybridRouter,
        coreml_experts: dict[int, CoreMLExpert],
        top_k: int = 2,
    ):
        self.norm = norm
        self.router_module = router_module
        self.mlx_experts = mlx_experts
        self.shared_experts = shared_experts
        self.hybrid_router = hybrid_router
        self.coreml_experts = coreml_experts
        self.top_k = top_k

    def step(self, x: mx.array) -> tuple[mx.array, StepMetrics]:
        """
        One forward pass through the hybrid MoE block.

        Args:
            x: [B, S, D] input hidden state
        Returns:
            (output, metrics)
        """
        metrics = StepMetrics()
        t_start = time.perf_counter()

        residual = x
        x = self.norm(x)

        # Route
        t_route = time.perf_counter()
        expert_indices, scores = self.router_module(x)
        mx.eval(expert_indices, scores)
        metrics.routing_ms = (time.perf_counter() - t_route) * 1e3

        B, S, D = x.shape
        output = mx.zeros_like(x)

        # Shared experts (always MLX)
        for shared in self.shared_experts:
            output = output + shared(x)

        # Routed experts — hybrid dispatch
        total_mlx_ms = 0.0
        total_coreml_ms = 0.0
        total_bridge_overhead = 0.0

        for b in range(B):
            for s in range(S):
                token = x[b : b + 1, s : s + 1, :]
                decision = self.hybrid_router.route(
                    expert_indices, scores, b, s
                )

                # MLX experts
                for eidx in decision.mlx_expert_ids:
                    t0 = time.perf_counter()
                    expert_out = self.mlx_experts[eidx](token)
                    mx.eval(expert_out)
                    t1 = time.perf_counter()
                    output = output.at[b : b + 1, s : s + 1, :].add(
                        expert_out * decision.weights[eidx]
                    )
                    total_mlx_ms += (t1 - t0) * 1e3
                    metrics.n_mlx_experts += 1

                # Core ML experts
                for eidx in decision.coreml_expert_ids:
                    runner = self.coreml_experts[eidx]
                    expert_out, bridge_stats = timed_bridge_call(token, runner)
                    output = output.at[b : b + 1, s : s + 1, :].add(
                        expert_out * decision.weights[eidx]
                    )
                    total_coreml_ms += bridge_stats.coreml_predict_ms
                    total_bridge_overhead += bridge_stats.overhead_ms
                    metrics.n_coreml_experts += 1

        mx.eval(output)

        metrics.mlx_expert_ms = total_mlx_ms
        metrics.coreml_expert_ms = total_coreml_ms
        metrics.bridge_overhead_ms = total_bridge_overhead
        metrics.total_ms = (time.perf_counter() - t_start) * 1e3

        if metrics.n_coreml_experts == 0:
            metrics.backend_used = "mlx_only"
        elif metrics.n_mlx_experts == 0:
            metrics.backend_used = "coreml_only"
        else:
            metrics.backend_used = "hybrid"

        return residual + output, metrics


def run_hybrid_decode(
    block: HybridMoEBlock,
    x: mx.array,
    n_tokens: int,
    n_warmup: int = 5,
) -> tuple[mx.array, list[StepMetrics]]:
    """
    Run n_tokens decode steps, collecting metrics.

    Args:
        block: the hybrid MoE block
        x: initial hidden state [B, S, D]
        n_tokens: number of decode steps
        n_warmup: warmup steps (not included in metrics)

    Returns:
        (final_hidden_state, list_of_step_metrics)
    """
    # Warmup
    warmup_x = x
    for _ in range(n_warmup):
        warmup_x, _ = block.step(warmup_x)

    # Measured run
    all_metrics = []
    for i in range(n_tokens):
        x, metrics = block.step(x)
        metrics.step = i
        all_metrics.append(metrics)

    return x, all_metrics
