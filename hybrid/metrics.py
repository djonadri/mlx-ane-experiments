"""
Metrics collection and reporting utilities.

Outputs JSONL or CSV for analysis. Originally designed to answer:
"At what block size does ANE offload beat the bridge overhead?"

Extended with latency-focused metrics (LatencyBreakdown, LatencySummary)
to answer the Dally-inspired question:
"Where does coordination overhead dominate during single-user decode?"

The north-star metric is communication_fraction — what percentage of decode
time is spent on coordination (dispatch, sync, materialization) vs compute.
"""
from __future__ import annotations

import json
import csv
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class RunConfig:
    """Configuration for one benchmark run."""
    run_id: str
    backend: str            # "mlx_only", "coreml_only", "hybrid"
    d_model: int
    d_ff: int
    n_experts: int
    top_k: int
    batch_size: int
    seq_len: int
    compute_units: str      # "CPU_AND_NE", "ALL", "CPU_ONLY"
    n_warmup: int
    n_iterations: int


@dataclass
class TokenMetric:
    """Per-token metrics."""
    run_id: str
    step: int
    backend_used: str
    total_ms: float
    routing_ms: float
    mlx_expert_ms: float
    coreml_expert_ms: float
    bridge_overhead_ms: float
    n_mlx_experts: int
    n_coreml_experts: int


@dataclass
class SummaryMetric:
    """Aggregate metrics for a full run."""
    run_id: str
    backend: str
    d_model: int
    d_ff: int
    n_tokens: int
    mean_ms_per_token: float
    p50_ms_per_token: float
    p95_ms_per_token: float
    p99_ms_per_token: float
    tokens_per_second: float
    mean_bridge_overhead_ms: float
    mean_coreml_compute_ms: float
    mean_mlx_compute_ms: float


class MetricsWriter:
    """Writes metrics to JSONL files."""

    def __init__(self, output_dir: str | Path = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_token_metrics(
        self,
        config: RunConfig,
        token_metrics: list[TokenMetric],
    ) -> Path:
        """Write per-token metrics to JSONL."""
        path = self.output_dir / f"{config.run_id}_tokens.jsonl"
        with open(path, "w") as f:
            for m in token_metrics:
                f.write(json.dumps(asdict(m)) + "\n")
        return path

    def write_summary(
        self,
        summary: SummaryMetric,
    ) -> Path:
        """Append summary to a shared JSONL file."""
        path = self.output_dir / "summaries.jsonl"
        with open(path, "a") as f:
            f.write(json.dumps(asdict(summary)) + "\n")
        return path

    def write_config(self, config: RunConfig) -> Path:
        """Write run config."""
        path = self.output_dir / f"{config.run_id}_config.json"
        with open(path, "w") as f:
            json.dump(asdict(config), f, indent=2)
        return path


def compute_summary(
    run_id: str,
    backend: str,
    d_model: int,
    d_ff: int,
    step_times_ms: list[float],
    bridge_overheads_ms: list[float],
    coreml_compute_ms: list[float],
    mlx_compute_ms: list[float],
) -> SummaryMetric:
    """Compute aggregate statistics from per-step measurements."""
    n = len(step_times_ms)
    if n == 0:
        raise ValueError("No measurements to summarize")

    sorted_times = sorted(step_times_ms)
    mean_ms = sum(sorted_times) / n
    tps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    return SummaryMetric(
        run_id=run_id,
        backend=backend,
        d_model=d_model,
        d_ff=d_ff,
        n_tokens=n,
        mean_ms_per_token=mean_ms,
        p50_ms_per_token=sorted_times[n // 2],
        p95_ms_per_token=sorted_times[int(n * 0.95)],
        p99_ms_per_token=sorted_times[int(n * 0.99)],
        tokens_per_second=tps,
        mean_bridge_overhead_ms=sum(bridge_overheads_ms) / n if bridge_overheads_ms else 0.0,
        mean_coreml_compute_ms=sum(coreml_compute_ms) / n if coreml_compute_ms else 0.0,
        mean_mlx_compute_ms=sum(mlx_compute_ms) / n if mlx_compute_ms else 0.0,
    )


def generate_run_id(prefix: str = "run") -> str:
    """Generate a unique run ID."""
    ts = int(time.time())
    return f"{prefix}_{ts}"


# ---------------------------------------------------------------------------
# Latency-focused metrics (Phases 0-2)
#
# These answer the Dally-inspired question: at batch=1 single-user decode,
# compute is NOT the bottleneck — communication is. The key metric is
# communication_fraction = (dispatch + sync + materialization) / total.
# ---------------------------------------------------------------------------


@dataclass
class LatencyBreakdown:
    """
    Fine-grained latency decomposition for one decode step.

    Splits time into communication costs (the coordination tax) and
    compute costs. The ratio tells you whether you're communication-bound.
    """
    step: int = 0
    total_ms: float = 0.0

    # Communication costs (the Dally insight — these dominate at batch=1)
    dispatch_overhead_ms: float = 0.0   # framework call overhead
    sync_stall_ms: float = 0.0         # wall-clock time in mx.eval()
    materialization_ms: float = 0.0     # cross-runtime tensor copies (MLX<->CoreML)

    # Compute costs
    attention_ms: float = 0.0
    expert_ms: float = 0.0
    routing_ms: float = 0.0
    kv_cache_update_ms: float = 0.0
    norm_ms: float = 0.0

    # Per-layer detail (list of dicts, one per layer)
    per_layer_ms: list = field(default_factory=list)

    @property
    def compute_ms(self) -> float:
        """Total time spent on actual compute."""
        return (self.attention_ms + self.expert_ms + self.routing_ms
                + self.kv_cache_update_ms + self.norm_ms)

    @property
    def communication_ms(self) -> float:
        """Total coordination overhead."""
        return self.dispatch_overhead_ms + self.sync_stall_ms + self.materialization_ms

    @property
    def communication_fraction(self) -> float:
        """North-star metric: what fraction of time is coordination overhead."""
        if self.total_ms <= 0:
            return 0.0
        return self.communication_ms / self.total_ms

    def to_dict(self) -> dict:
        d = asdict(self)
        d["compute_ms"] = self.compute_ms
        d["communication_ms"] = self.communication_ms
        d["communication_fraction"] = self.communication_fraction
        return d


@dataclass
class LatencySummary:
    """
    Aggregate latency metrics for a full run.

    The communication_fraction is the single number that connects this
    project to the Dally insight. If it's 0.7, then 70% of your time
    is coordination, not compute — no amount of faster hardware helps
    until you reduce that fraction.
    """
    run_id: str = ""
    sync_strategy: str = ""     # "eager" | "lazy" | "graph"
    n_layers: int = 0
    d_model: int = 0
    d_ff: int = 0
    n_tokens: int = 0

    # Overall timing
    mean_ms_per_token: float = 0.0
    p50_ms_per_token: float = 0.0
    p95_ms_per_token: float = 0.0
    p99_ms_per_token: float = 0.0
    tokens_per_second: float = 0.0

    # Communication breakdown averages
    mean_dispatch_overhead_ms: float = 0.0
    mean_sync_stall_ms: float = 0.0
    mean_materialization_ms: float = 0.0

    # Compute breakdown averages
    mean_attention_ms: float = 0.0
    mean_expert_ms: float = 0.0
    mean_routing_ms: float = 0.0
    mean_kv_cache_ms: float = 0.0

    # North-star
    communication_fraction: float = 0.0


def compute_latency_summary(
    run_id: str,
    sync_strategy: str,
    n_layers: int,
    d_model: int,
    d_ff: int,
    breakdowns: list,  # list[LatencyBreakdown]
) -> LatencySummary:
    """
    Compute aggregate statistics from per-step LatencyBreakdown measurements.

    Follows the same pattern as compute_summary() above.
    """
    n = len(breakdowns)
    if n == 0:
        raise ValueError("No measurements to summarize")

    step_times = sorted(b.total_ms for b in breakdowns)
    mean_ms = sum(step_times) / n
    tps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    def _mean(vals):
        return sum(vals) / len(vals) if vals else 0.0

    mean_comm_frac = _mean([b.communication_fraction for b in breakdowns])

    return LatencySummary(
        run_id=run_id,
        sync_strategy=sync_strategy,
        n_layers=n_layers,
        d_model=d_model,
        d_ff=d_ff,
        n_tokens=n,
        mean_ms_per_token=mean_ms,
        p50_ms_per_token=step_times[n // 2],
        p95_ms_per_token=step_times[int(n * 0.95)],
        p99_ms_per_token=step_times[int(n * 0.99)],
        tokens_per_second=tps,
        mean_dispatch_overhead_ms=_mean([b.dispatch_overhead_ms for b in breakdowns]),
        mean_sync_stall_ms=_mean([b.sync_stall_ms for b in breakdowns]),
        mean_materialization_ms=_mean([b.materialization_ms for b in breakdowns]),
        mean_attention_ms=_mean([b.attention_ms for b in breakdowns]),
        mean_expert_ms=_mean([b.expert_ms for b in breakdowns]),
        mean_routing_ms=_mean([b.routing_ms for b in breakdowns]),
        mean_kv_cache_ms=_mean([b.kv_cache_update_ms for b in breakdowns]),
        communication_fraction=mean_comm_frac,
    )
