"""
Cross-configuration bottleneck analysis.

Takes LatencySummary objects from all phases + bandwidth estimates to
identify what limits each configuration: coordination overhead, bridge
materialization, memory bandwidth, or software overhead.

Bottleneck labels:
    coordination_overhead — dispatch + sync dominate (>50% of time)
    bridge_materialization — CoreML bridge overhead dominates
    memory_bandwidth — achieved bandwidth near peak (>60%)
    software_overhead — actual time much higher than theoretical min
    near_optimal — within 2x of theoretical minimum
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from hybrid.metrics import LatencySummary
from hybrid.bandwidth_profiler import BandwidthProfiler, BandwidthEstimate
from models.transformer_block import TransformerConfig


@dataclass
class BottleneckResult:
    """Analysis result for one configuration."""
    label: str                          # configuration name
    actual_ms: float                    # measured ms/token
    theoretical_min_ms: float           # memory bandwidth floor
    efficiency: float                   # theoretical_min / actual (0-1)
    achieved_bandwidth_gbps: float      # actual throughput
    peak_bandwidth_gbps: float          # hardware peak
    bandwidth_utilization: float        # achieved / peak (0-1)
    communication_fraction: float       # from LatencySummary
    materialization_fraction: float     # materialization / total
    bottleneck: str                     # bottleneck label
    arithmetic_intensity: float         # FLOP/byte


class BottleneckAnalyzer:
    """Analyze bottlenecks across configurations.

    Args:
        config: transformer configuration
        peak_bandwidth_gbps: peak memory bandwidth in GB/s
        bytes_per_param: bytes per parameter
        cache_len: KV cache length for bandwidth estimates
    """

    def __init__(
        self,
        config: TransformerConfig,
        peak_bandwidth_gbps: float = 120.0,
        bytes_per_param: int = 4,
        cache_len: int = 50,
    ):
        self.config = config
        self.peak_bandwidth_gbps = peak_bandwidth_gbps
        self.profiler = BandwidthProfiler(
            config,
            bytes_per_param=bytes_per_param,
            peak_bandwidth_gbps=peak_bandwidth_gbps,
        )
        self.cache_len = cache_len

    def theoretical_minimum_ms(self, cache_len: Optional[int] = None) -> float:
        """Compute theoretical minimum decode time (memory bandwidth floor)."""
        cl = cache_len if cache_len is not None else self.cache_len
        est = self.profiler.compute_estimates(cl)
        return est.theoretical_min_ms

    def analyze_one(
        self,
        label: str,
        summary: LatencySummary,
        cache_len: Optional[int] = None,
    ) -> BottleneckResult:
        """Analyze a single configuration's bottleneck.

        Args:
            label: human-readable configuration name
            summary: latency summary from benchmark
            cache_len: KV cache length for bandwidth estimate

        Returns:
            BottleneckResult with bottleneck identification
        """
        cl = cache_len if cache_len is not None else self.cache_len
        est = self.profiler.compute_estimates(cl)

        actual_ms = summary.mean_ms_per_token
        theoretical_ms = est.theoretical_min_ms

        # Efficiency: how close to the theoretical minimum
        efficiency = theoretical_ms / actual_ms if actual_ms > 0 else 0.0

        # Achieved bandwidth: bytes / actual_time
        actual_seconds = actual_ms / 1e3
        achieved_gbps = (
            (est.total_bytes / 1e9) / actual_seconds if actual_seconds > 0 else 0.0
        )
        bw_utilization = (
            achieved_gbps / self.peak_bandwidth_gbps
            if self.peak_bandwidth_gbps > 0
            else 0.0
        )

        # Materialization fraction
        mat_frac = (
            summary.mean_materialization_ms / actual_ms if actual_ms > 0 else 0.0
        )

        # Identify bottleneck
        bottleneck = self._classify_bottleneck(
            efficiency=efficiency,
            bw_utilization=bw_utilization,
            communication_fraction=summary.communication_fraction,
            materialization_fraction=mat_frac,
        )

        return BottleneckResult(
            label=label,
            actual_ms=actual_ms,
            theoretical_min_ms=theoretical_ms,
            efficiency=efficiency,
            achieved_bandwidth_gbps=achieved_gbps,
            peak_bandwidth_gbps=self.peak_bandwidth_gbps,
            bandwidth_utilization=bw_utilization,
            communication_fraction=summary.communication_fraction,
            materialization_fraction=mat_frac,
            bottleneck=bottleneck,
            arithmetic_intensity=est.arithmetic_intensity,
        )

    def analyze(
        self,
        summaries: dict[str, LatencySummary],
        cache_len: Optional[int] = None,
    ) -> list[BottleneckResult]:
        """Analyze all configurations.

        Args:
            summaries: {label: LatencySummary} mapping
            cache_len: KV cache length for bandwidth estimate

        Returns:
            list of BottleneckResult, one per configuration
        """
        return [
            self.analyze_one(label, summary, cache_len)
            for label, summary in summaries.items()
        ]

    @staticmethod
    def _classify_bottleneck(
        efficiency: float,
        bw_utilization: float,
        communication_fraction: float,
        materialization_fraction: float,
    ) -> str:
        """Classify the primary bottleneck based on metrics."""
        # Check materialization first (CoreML bridge)
        if materialization_fraction > 0.3:
            return "bridge_materialization"

        # Check coordination overhead
        if communication_fraction > 0.5:
            return "coordination_overhead"

        # Check if near memory bandwidth limit
        if bw_utilization > 0.6:
            return "memory_bandwidth"

        # Check if near optimal
        if efficiency > 0.5:
            return "near_optimal"

        # Generic software overhead
        return "software_overhead"
