"""Tests for batched hybrid decode loop (Phase 4b)."""
from __future__ import annotations

import numpy as np
import mlx.core as mx
import pytest

from models.transformer_block import TransformerConfig, TransformerStack
from hybrid.batched_hybrid_loop import BatchedHybridDecodeLoop
from hybrid.bridge import timed_bridge_call_group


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


# ---------------------------------------------------------------------------
# BatchedHybridDecodeLoop tests (MLX-only path, no CoreML required)
# ---------------------------------------------------------------------------

class TestBatchedHybridDecodeLoop:
    def test_output_shape_batch1(self, config):
        loop = BatchedHybridDecodeLoop(config, use_coreml=False)
        x = mx.random.normal((1, 1, config.d_model))
        mx.eval(x)
        out, breakdowns = loop.run(x, n_tokens=5, n_warmup=2)
        assert out.shape == (1, 1, config.d_model)
        assert len(breakdowns) == 5

    def test_output_shape_batch4(self, config):
        loop = BatchedHybridDecodeLoop(config, use_coreml=False)
        x = mx.random.normal((4, 1, config.d_model))
        mx.eval(x)
        out, breakdowns = loop.run(x, n_tokens=5, n_warmup=2)
        assert out.shape == (4, 1, config.d_model)
        assert len(breakdowns) == 5

    def test_materialization_zero_without_coreml(self, config):
        loop = BatchedHybridDecodeLoop(config, use_coreml=False)
        x = mx.random.normal((1, 1, config.d_model))
        mx.eval(x)
        _, breakdowns = loop.run(x, n_tokens=5, n_warmup=2)
        for bd in breakdowns:
            assert bd.materialization_ms == 0.0

    def test_cache_grows(self, config):
        loop = BatchedHybridDecodeLoop(config, use_coreml=False)
        x = mx.random.normal((1, 1, config.d_model))
        mx.eval(x)
        loop.run(x, n_tokens=5, n_warmup=2)
        assert loop.caches[0].offset == 5

    def test_cache_grows_batch4(self, config):
        loop = BatchedHybridDecodeLoop(config, use_coreml=False)
        x = mx.random.normal((4, 1, config.d_model))
        mx.eval(x)
        loop.run(x, n_tokens=5, n_warmup=2)
        assert loop.caches[0].offset == 5

    def test_reset_clears_cache(self, config):
        loop = BatchedHybridDecodeLoop(config, use_coreml=False)
        x = mx.random.normal((1, 1, config.d_model))
        mx.eval(x)
        loop.run(x, n_tokens=3, n_warmup=1)
        loop.reset()
        assert loop.caches[0].offset == 0

    def test_breakdown_fields(self, config):
        loop = BatchedHybridDecodeLoop(config, use_coreml=False)
        x = mx.random.normal((1, 1, config.d_model))
        mx.eval(x)
        _, breakdowns = loop.run(x, n_tokens=3, n_warmup=1)
        for bd in breakdowns:
            assert bd.total_ms > 0
            assert bd.total_ms >= bd.sync_stall_ms

    def test_no_coreml_groups_loaded_when_disabled(self, config):
        loop = BatchedHybridDecodeLoop(config, use_coreml=False)
        assert loop.n_coreml_groups_loaded == 0


# ---------------------------------------------------------------------------
# Expert weight vector construction
# ---------------------------------------------------------------------------

class TestBuildExpertWeights:
    def test_weight_vector_shape(self, config):
        loop = BatchedHybridDecodeLoop(config, use_coreml=False)
        # Simulate routing: top_k=2, experts 1 and 3 selected
        inds = mx.array([[[1, 3]]])     # (1, 1, 2)
        scores = mx.array([[[0.6, 0.4]]])  # (1, 1, 2)
        mx.eval(inds, scores)
        weights = loop._build_expert_weights(inds, scores, batch_size=1)
        assert weights.shape == (1, 1, config.n_experts)

    def test_weight_vector_sparsity(self, config):
        loop = BatchedHybridDecodeLoop(config, use_coreml=False)
        inds = mx.array([[[0, 2]]])
        scores = mx.array([[[0.7, 0.3]]])
        mx.eval(inds, scores)
        weights = loop._build_expert_weights(inds, scores, batch_size=1)
        mx.eval(weights)
        w = np.array(weights[0, 0])
        # Only top_k=2 entries should be nonzero
        assert (w > 0).sum() == config.top_k
        assert abs(w[0] - 0.7) < 1e-5
        assert abs(w[2] - 0.3) < 1e-5
        assert w[1] == 0.0
        assert w[3] == 0.0

    def test_weight_vector_batch(self, config):
        loop = BatchedHybridDecodeLoop(config, use_coreml=False)
        # Batch of 2: different routing per token
        inds = mx.array([[[0, 1]], [[2, 3]]])       # (2, 1, 2)
        scores = mx.array([[[0.6, 0.4]], [[0.5, 0.5]]])  # (2, 1, 2)
        mx.eval(inds, scores)
        weights = loop._build_expert_weights(inds, scores, batch_size=2)
        mx.eval(weights)
        w = np.array(weights)
        # First token: experts 0,1
        assert abs(w[0, 0, 0] - 0.6) < 1e-5
        assert abs(w[0, 0, 1] - 0.4) < 1e-5
        # Second token: experts 2,3
        assert abs(w[1, 0, 2] - 0.5) < 1e-5
        assert abs(w[1, 0, 3] - 0.5) < 1e-5

    def test_weight_vector_sums_to_one(self, config):
        loop = BatchedHybridDecodeLoop(config, use_coreml=False)
        inds = mx.array([[[1, 3]]])
        scores = mx.array([[[0.6, 0.4]]])
        mx.eval(inds, scores)
        weights = loop._build_expert_weights(inds, scores, batch_size=1)
        mx.eval(weights)
        total = np.array(weights).sum()
        assert abs(total - 1.0) < 1e-5


# ---------------------------------------------------------------------------
# Bridge call group (mock runner)
# ---------------------------------------------------------------------------

class TestTimedBridgeCallGroup:
    def test_returns_correct_shape(self):
        """timed_bridge_call_group should pass both inputs to runner."""
        d_model = 64
        n_experts = 4

        def mock_runner(x_np, expert_weights_np):
            # Just return x unchanged (identity)
            return x_np

        x = mx.random.normal((1, 1, d_model))
        w = mx.zeros((1, 1, n_experts))
        mx.eval(x, w)

        out, metrics = timed_bridge_call_group(x, w, mock_runner)
        assert out.shape == (1, 1, d_model)
        assert metrics.total_bridge_ms > 0
        assert metrics.mlx_to_numpy_ms >= 0
        assert metrics.numpy_to_mlx_ms >= 0

    def test_batch_shape(self):
        d_model = 64
        n_experts = 4
        batch = 8

        def mock_runner(x_np, w_np):
            return x_np

        x = mx.random.normal((batch, 1, d_model))
        w = mx.zeros((batch, 1, n_experts))
        mx.eval(x, w)

        out, metrics = timed_bridge_call_group(x, w, mock_runner)
        assert out.shape == (batch, 1, d_model)
