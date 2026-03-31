"""
Bridge tests — verify MLX <-> NumPy conversion integrity.

These tests run without Core ML, so they work on any platform.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlx.core as mx
from hybrid.bridge import mlx_to_numpy, numpy_to_mlx, benchmark_bridge_overhead


class TestBridgeConversions:
    """Test MLX <-> NumPy round-trips."""

    def test_mlx_to_numpy_preserves_values(self):
        x = mx.array([1.0, 2.0, 3.0])
        mx.eval(x)
        x_np = mlx_to_numpy(x)
        np.testing.assert_allclose(x_np, [1.0, 2.0, 3.0])

    def test_numpy_to_mlx_preserves_values(self):
        x_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        x = numpy_to_mlx(x_np)
        mx.eval(x)
        np.testing.assert_allclose(np.array(x), [1.0, 2.0, 3.0])

    def test_round_trip(self):
        original = mx.random.normal((1, 1, 2048))
        mx.eval(original)
        restored = numpy_to_mlx(mlx_to_numpy(original))
        mx.eval(restored)
        np.testing.assert_allclose(
            np.array(original), np.array(restored), atol=1e-7
        )

    def test_shape_preservation(self):
        shapes = [(1, 1, 512), (1, 1, 2048), (2, 4, 1024)]
        for shape in shapes:
            x = mx.random.normal(shape)
            mx.eval(x)
            x_np = mlx_to_numpy(x)
            assert x_np.shape == shape
            x_back = numpy_to_mlx(x_np)
            mx.eval(x_back)
            assert x_back.shape == shape


class TestBridgeBenchmark:
    """Test the benchmark utility."""

    def test_benchmark_returns_dict(self):
        result = benchmark_bridge_overhead(
            (1, 1, 512), n_warmup=2, n_iterations=5
        )
        assert "mean_ms" in result
        assert "p50_ms" in result
        assert "shape" in result

    def test_benchmark_positive_times(self):
        result = benchmark_bridge_overhead(
            (1, 1, 512), n_warmup=2, n_iterations=5
        )
        assert result["mean_ms"] >= 0
        assert result["p50_ms"] >= 0
