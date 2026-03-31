"""
Numerical correctness tests.

These verify that the MLX model and the bridge produce
consistent outputs, independent of Core ML availability.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlx.core as mx
from models.toy_moe import MLXExpertMLP, ToyMoEBlock


class TestMLXExpert:
    """Test MLX expert MLP correctness."""

    def test_output_shape(self):
        expert = MLXExpertMLP(d_model=128, d_ff=512)
        x = mx.random.normal((1, 1, 128))
        y = expert(x)
        assert y.shape == (1, 1, 128)

    def test_deterministic(self):
        expert = MLXExpertMLP(d_model=128, d_ff=512)
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        y1 = expert(x)
        y2 = expert(x)
        mx.eval(y1, y2)
        np.testing.assert_allclose(
            np.array(y1), np.array(y2), atol=1e-6
        )

    def test_nonzero_output(self):
        expert = MLXExpertMLP(d_model=128, d_ff=512)
        x = mx.ones((1, 1, 128))
        y = expert(x)
        mx.eval(y)
        assert np.abs(np.array(y)).max() > 0


class TestToyMoEBlock:
    """Test the full MoE block."""

    def test_output_shape(self):
        block = ToyMoEBlock(d_model=128, d_ff=512, n_experts=4, top_k=2)
        x = mx.random.normal((1, 1, 128))
        y = block(x)
        mx.eval(y)
        assert y.shape == (1, 1, 128)

    def test_residual_connection(self):
        """Output should differ from input (residual + expert output)."""
        block = ToyMoEBlock(d_model=128, d_ff=512, n_experts=4, top_k=2)
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        y = block(x)
        mx.eval(y)
        # Should not be identical due to expert computation
        assert not np.allclose(np.array(x), np.array(y), atol=1e-6)

    def test_batch_size_one(self):
        """Verify decode-like batch=1, seq=1 works."""
        block = ToyMoEBlock(d_model=128, d_ff=512, n_experts=4, top_k=2)
        x = mx.random.normal((1, 1, 128))
        y = block(x)
        mx.eval(y)
        assert y.shape == (1, 1, 128)
