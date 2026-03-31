"""
Shape compatibility tests.

Verify that tensor shapes flow correctly through the model at
various dimensions, including Qwen-like sizes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlx.core as mx
from models.toy_moe import MLXExpertMLP, ToyMoEBlock, TopKRouter


class TestExpertShapes:
    """Expert MLP shape tests at various dimensions."""

    @pytest.mark.parametrize("d_model,d_ff", [
        (128, 512),
        (512, 2048),
        (2048, 8192),
    ])
    def test_expert_shapes(self, d_model, d_ff):
        expert = MLXExpertMLP(d_model, d_ff)
        x = mx.random.normal((1, 1, d_model))
        y = expert(x)
        mx.eval(y)
        assert y.shape == (1, 1, d_model)


class TestRouterShapes:
    """Router output shape tests."""

    @pytest.mark.parametrize("n_experts,top_k", [
        (4, 2),
        (8, 2),
        (16, 4),
    ])
    def test_router_shapes(self, n_experts, top_k):
        router = TopKRouter(d_model=128, n_experts=n_experts, top_k=top_k)
        x = mx.random.normal((1, 1, 128))
        indices, scores = router(x)
        mx.eval(indices, scores)
        assert indices.shape == (1, 1, top_k)
        assert scores.shape == (1, 1, n_experts)


class TestMoEBlockShapes:
    """Full block shape tests."""

    def test_small_block(self):
        block = ToyMoEBlock(d_model=64, d_ff=256, n_experts=2, top_k=1)
        x = mx.random.normal((1, 1, 64))
        y = block(x)
        mx.eval(y)
        assert y.shape == (1, 1, 64)

    def test_qwen_like_dimensions(self):
        """Test at Qwen-approximate dimensions (reduced experts for speed)."""
        block = ToyMoEBlock(d_model=2048, d_ff=8192, n_experts=4, top_k=2)
        x = mx.random.normal((1, 1, 2048))
        y = block(x)
        mx.eval(y)
        assert y.shape == (1, 1, 2048)
