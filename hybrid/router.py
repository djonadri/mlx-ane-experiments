"""
Routing logic for hybrid execution.

Decides which experts run on MLX (GPU) vs Core ML (ANE).
This is the policy layer — it doesn't do compute, it just
decides where compute happens.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import mlx.core as mx


@dataclass
class RoutingDecision:
    """Which experts to run where."""
    mlx_expert_ids: list[int]
    coreml_expert_ids: list[int]
    weights: dict[int, float]  # expert_id -> routing weight


class HybridRouter:
    """
    Routes experts to MLX or Core ML based on a static assignment.

    For V1, the assignment is fixed at init time:
    - Experts in `coreml_expert_ids` go to ANE
    - Everything else stays on MLX

    For V2+, you could make this dynamic based on load or latency.
    """

    def __init__(
        self,
        n_experts: int,
        top_k: int,
        coreml_expert_ids: Optional[set[int]] = None,
    ):
        self.n_experts = n_experts
        self.top_k = top_k
        self.coreml_expert_ids = coreml_expert_ids or set()

    def route(
        self,
        expert_indices: mx.array,
        scores: mx.array,
        batch_idx: int = 0,
        seq_idx: int = 0,
    ) -> RoutingDecision:
        """
        Given router output, split experts into MLX vs Core ML lists.

        Args:
            expert_indices: [B, S, top_k] from the router
            scores: [B, S, n_experts] softmax scores
            batch_idx: which batch element
            seq_idx: which sequence position

        Returns:
            RoutingDecision with per-backend expert lists and weights
        """
        mlx_ids = []
        coreml_ids = []
        weights = {}

        for k in range(self.top_k):
            eidx = int(expert_indices[batch_idx, seq_idx, k].item())
            weight = float(scores[batch_idx, seq_idx, eidx].item())
            weights[eidx] = weight

            if eidx in self.coreml_expert_ids:
                coreml_ids.append(eidx)
            else:
                mlx_ids.append(eidx)

        return RoutingDecision(
            mlx_expert_ids=mlx_ids,
            coreml_expert_ids=coreml_ids,
            weights=weights,
        )
