"""Tests for bandwidth profiler and bottleneck analyzer (Phase 5)."""
from __future__ import annotations

import mlx.core as mx
import pytest

from models.transformer_block import TransformerConfig
from hybrid.bandwidth_profiler import BandwidthProfiler, BandwidthEstimate
from hybrid.bottleneck_analyzer import BottleneckAnalyzer, BottleneckResult
from hybrid.metrics import LatencySummary


# ---------------------------------------------------------------------------
# Small config for fast tests
# ---------------------------------------------------------------------------

@pytest.fixture
def config():
    return TransformerConfig(
        d_model=128, d_ff=512, n_heads=4, head_dim=32,
        n_kv_heads=2, n_experts=4, top_k=2,
        shared_expert_d_ff=512, n_layers=2,
    )


@pytest.fixture
def profiler(config):
    return BandwidthProfiler(config, peak_bandwidth_gbps=120.0)


@pytest.fixture
def analyzer(config):
    return BottleneckAnalyzer(config, peak_bandwidth_gbps=120.0, cache_len=50)


# ---------------------------------------------------------------------------
# BandwidthProfiler tests
# ---------------------------------------------------------------------------

class TestBandwidthProfiler:
    def test_bytes_positive(self, profiler):
        est = profiler.estimate_bytes_per_step(cache_len=0)
        assert est.total_bytes > 0
        assert est.attention_weight_bytes > 0
        assert est.expert_weight_bytes > 0
        assert est.shared_expert_weight_bytes > 0

    def test_bytes_scale_with_model_size(self):
        """Bigger model should have more bytes."""
        small = BandwidthProfiler(
            TransformerConfig(d_model=128, d_ff=512, n_layers=2,
                              n_heads=4, head_dim=32, n_kv_heads=2,
                              shared_expert_d_ff=512),
        )
        large = BandwidthProfiler(
            TransformerConfig(d_model=256, d_ff=1024, n_layers=4,
                              n_heads=8, head_dim=32, n_kv_heads=4,
                              shared_expert_d_ff=1024),
        )
        small_est = small.estimate_bytes_per_step()
        large_est = large.estimate_bytes_per_step()
        assert large_est.total_bytes > small_est.total_bytes

    def test_bytes_increase_with_cache_len(self, profiler):
        est0 = profiler.estimate_bytes_per_step(cache_len=0)
        est100 = profiler.estimate_bytes_per_step(cache_len=100)
        assert est100.total_bytes > est0.total_bytes
        assert est100.kv_cache_bytes > est0.kv_cache_bytes

    def test_flops_positive(self, profiler):
        est = profiler.estimate_flops_per_step(cache_len=10)
        assert est.total_flops > 0
        assert est.attention_flops > 0
        assert est.expert_flops > 0

    def test_arithmetic_intensity_low_at_batch1(self, profiler):
        """At batch=1 decode, arithmetic intensity should be low (<10)."""
        est = profiler.compute_estimates(cache_len=50)
        assert est.arithmetic_intensity < 10, (
            f"Expected AI < 10 for batch=1, got {est.arithmetic_intensity}"
        )

    def test_theoretical_min_positive(self, profiler):
        est = profiler.compute_estimates(cache_len=50)
        assert est.theoretical_min_ms > 0


# ---------------------------------------------------------------------------
# BottleneckAnalyzer tests
# ---------------------------------------------------------------------------

class TestBottleneckAnalyzer:
    def test_theoretical_minimum(self, analyzer):
        assert analyzer.theoretical_minimum_ms() > 0

    def test_valid_bottleneck_labels(self, analyzer):
        valid_labels = {
            "coordination_overhead",
            "bridge_materialization",
            "memory_bandwidth",
            "software_overhead",
            "near_optimal",
        }
        # Create a dummy summary
        summary = LatencySummary(
            mean_ms_per_token=1.0,
            communication_fraction=0.8,
            mean_materialization_ms=0.0,
        )
        result = analyzer.analyze_one("test", summary)
        assert result.bottleneck in valid_labels

    def test_coordination_overhead_detected(self, analyzer):
        """High communication_fraction should flag coordination_overhead."""
        summary = LatencySummary(
            mean_ms_per_token=2.0,
            communication_fraction=0.8,
            mean_materialization_ms=0.0,
        )
        result = analyzer.analyze_one("test", summary)
        assert result.bottleneck == "coordination_overhead"

    def test_bridge_materialization_detected(self, analyzer):
        """High materialization should flag bridge_materialization."""
        summary = LatencySummary(
            mean_ms_per_token=2.0,
            communication_fraction=0.5,
            mean_materialization_ms=1.0,  # 50% of total
        )
        result = analyzer.analyze_one("test", summary)
        assert result.bottleneck == "bridge_materialization"

    def test_analyze_multiple(self, analyzer):
        summaries = {
            "fast": LatencySummary(
                mean_ms_per_token=0.5,
                communication_fraction=0.3,
            ),
            "slow": LatencySummary(
                mean_ms_per_token=3.0,
                communication_fraction=0.8,
            ),
        }
        results = analyzer.analyze(summaries)
        assert len(results) == 2
        labels = {r.label for r in results}
        assert labels == {"fast", "slow"}

    def test_efficiency_positive(self, analyzer):
        summary = LatencySummary(mean_ms_per_token=1.0)
        result = analyzer.analyze_one("test", summary)
        assert result.efficiency > 0
        assert result.efficiency <= 1.0  # should not exceed 100%

    def test_achieved_bandwidth_positive(self, analyzer):
        summary = LatencySummary(mean_ms_per_token=1.0)
        result = analyzer.analyze_one("test", summary)
        assert result.achieved_bandwidth_gbps > 0
