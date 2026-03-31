"""Tests for transformer block, MoE, and full stack."""
from __future__ import annotations

import mlx.core as mx
import pytest

from models.attention import KVCache
from models.transformer_block import (
    MLP,
    SparseMoEBlock,
    SwitchGLU,
    SwitchLinear,
    TransformerBlock,
    TransformerConfig,
    TransformerStack,
    swiglu,
)


# ---------------------------------------------------------------------------
# SwiGLU activation
# ---------------------------------------------------------------------------

class TestSwiGLU:
    def test_swiglu_shape(self):
        gate = mx.random.normal((2, 4, 128))
        x = mx.random.normal((2, 4, 128))
        out = swiglu(gate, x)
        mx.eval(out)
        assert out.shape == (2, 4, 128)

    def test_swiglu_zero_gate(self):
        gate = mx.zeros((1, 1, 64))
        x = mx.ones((1, 1, 64))
        out = swiglu(gate, x)
        mx.eval(out)
        # silu(0) = 0, so output should be all zeros
        assert mx.abs(out).max().item() == 0.0


# ---------------------------------------------------------------------------
# SwitchLinear tests
# ---------------------------------------------------------------------------

class TestSwitchLinear:
    def test_output_shape(self):
        sl = SwitchLinear(input_dims=64, output_dims=128, num_experts=4)
        # Single token, single expert index
        x = mx.random.normal((1, 1, 1, 64))
        indices = mx.array([0])
        out = sl(x, indices)
        mx.eval(out)
        assert out.shape == (1, 1, 1, 128)

    def test_properties(self):
        sl = SwitchLinear(input_dims=64, output_dims=128, num_experts=4)
        assert sl.input_dims == 64
        assert sl.output_dims == 128
        assert sl.num_experts == 4


# ---------------------------------------------------------------------------
# SwitchGLU tests
# ---------------------------------------------------------------------------

class TestSwitchGLU:
    def test_output_shape(self):
        sgl = SwitchGLU(input_dims=64, hidden_dims=128, num_experts=4)
        x = mx.random.normal((1, 1, 64))
        indices = mx.array([[[0, 1]]])  # top-2
        out = sgl(x, indices)
        mx.eval(out)
        assert out.shape == (1, 1, 2, 64)

    def test_non_zero_output(self):
        sgl = SwitchGLU(input_dims=64, hidden_dims=128, num_experts=4)
        x = mx.random.normal((1, 1, 64))
        indices = mx.array([[[0, 1]]])
        out = sgl(x, indices)
        mx.eval(out)
        assert mx.abs(out).max().item() > 0


# ---------------------------------------------------------------------------
# MLP tests (shared expert)
# ---------------------------------------------------------------------------

class TestMLP:
    def test_output_shape(self):
        mlp = MLP(dim=128, hidden_dim=512)
        x = mx.random.normal((1, 1, 128))
        out = mlp(x)
        mx.eval(out)
        assert out.shape == (1, 1, 128)

    def test_non_zero(self):
        mlp = MLP(dim=128, hidden_dim=512)
        x = mx.random.normal((1, 1, 128))
        out = mlp(x)
        mx.eval(out)
        assert mx.abs(out).max().item() > 0


# ---------------------------------------------------------------------------
# SparseMoEBlock tests — from qwen3_next.py:298-334
# ---------------------------------------------------------------------------

class TestSparseMoEBlock:
    @pytest.fixture
    def config(self):
        return TransformerConfig(
            d_model=128, d_ff=512, n_experts=4, top_k=2,
            shared_expert_d_ff=512, norm_topk_prob=True,
        )

    def test_output_shape(self, config):
        block = SparseMoEBlock(config)
        x = mx.random.normal((1, 1, 128))
        out = block(x)
        mx.eval(out)
        assert out.shape == (1, 1, 128)

    def test_output_shape_multi_token(self, config):
        block = SparseMoEBlock(config)
        x = mx.random.normal((1, 4, 128))
        out = block(x)
        mx.eval(out)
        assert out.shape == (1, 4, 128)

    def test_non_zero_output(self, config):
        block = SparseMoEBlock(config)
        x = mx.random.normal((1, 1, 128))
        out = block(x)
        mx.eval(out)
        assert mx.abs(out).max().item() > 0


# ---------------------------------------------------------------------------
# TransformerBlock tests — from qwen3_next.py:337-369
# ---------------------------------------------------------------------------

class TestTransformerBlock:
    @pytest.fixture
    def config(self):
        return TransformerConfig(
            d_model=128, d_ff=512, n_heads=4, head_dim=32,
            n_kv_heads=2, n_experts=4, top_k=2,
            shared_expert_d_ff=512, n_layers=1,
        )

    def test_output_shape_no_cache(self, config):
        block = TransformerBlock(config)
        x = mx.random.normal((1, 4, 128))
        out = block(x)
        mx.eval(out)
        assert out.shape == (1, 4, 128)

    def test_output_shape_decode(self, config):
        block = TransformerBlock(config)
        cache = KVCache()
        x = mx.random.normal((1, 1, 128))
        out = block(x, cache=cache)
        mx.eval(out)
        assert out.shape == (1, 1, 128)
        assert cache.offset == 1

    def test_residual_changes_output(self, config):
        """Output should differ from input (non-trivial transform)."""
        block = TransformerBlock(config)
        x = mx.random.normal((1, 1, 128))
        out = block(x)
        mx.eval(out)
        # output should not be identical to input
        diff = mx.abs(out - x).max().item()
        assert diff > 0

    def test_multi_step_decode(self, config):
        block = TransformerBlock(config)
        cache = KVCache()
        for step in range(5):
            x = mx.random.normal((1, 1, 128))
            out = block(x, cache=cache)
            mx.eval(out)
        assert cache.offset == 5


# ---------------------------------------------------------------------------
# TransformerStack tests — from qwen3_next.py:372-401
# ---------------------------------------------------------------------------

class TestTransformerStack:
    @pytest.fixture
    def config(self):
        return TransformerConfig(
            d_model=128, d_ff=512, n_heads=4, head_dim=32,
            n_kv_heads=2, n_experts=4, top_k=2,
            shared_expert_d_ff=512, n_layers=4,
        )

    def test_layer_count(self, config):
        stack = TransformerStack(config)
        assert len(stack.layers) == 4

    def test_make_caches(self, config):
        stack = TransformerStack(config)
        caches = stack.make_caches()
        assert len(caches) == 4
        assert all(isinstance(c, KVCache) for c in caches)

    def test_output_shape_no_cache(self, config):
        stack = TransformerStack(config)
        x = mx.random.normal((1, 4, 128))
        out = stack(x)
        mx.eval(out)
        assert out.shape == (1, 4, 128)

    def test_output_shape_decode(self, config):
        stack = TransformerStack(config)
        caches = stack.make_caches()
        x = mx.random.normal((1, 1, 128))
        out = stack(x, caches=caches)
        mx.eval(out)
        assert out.shape == (1, 1, 128)
        assert all(c.offset == 1 for c in caches)

    def test_multi_step_decode(self, config):
        """Multi-step decode: caches grow across all layers."""
        stack = TransformerStack(config)
        caches = stack.make_caches()
        for step in range(10):
            x = mx.random.normal((1, 1, 128))
            out = stack(x, caches=caches)
            mx.eval(out)
        assert all(c.offset == 10 for c in caches)
        assert out.shape == (1, 1, 128)

    def test_prefill_then_decode(self, config):
        """Prefill with multiple tokens, then single-token decode steps."""
        stack = TransformerStack(config)
        caches = stack.make_caches()

        # Prefill with 8 tokens
        x = mx.random.normal((1, 8, 128))
        out = stack(x, caches=caches)
        mx.eval(out)
        assert out.shape == (1, 8, 128)
        assert all(c.offset == 8 for c in caches)

        # Decode 5 more tokens
        for step in range(5):
            x = mx.random.normal((1, 1, 128))
            out = stack(x, caches=caches)
            mx.eval(out)
        assert all(c.offset == 13 for c in caches)

    def test_non_zero_output(self, config):
        stack = TransformerStack(config)
        x = mx.random.normal((1, 1, 128))
        out = stack(x)
        mx.eval(out)
        assert mx.abs(out).max().item() > 0

    def test_qwen_scale_dimensions(self):
        """Test at Qwen3.5-like dimensions (d_model=2048)."""
        config = TransformerConfig(
            d_model=2048, d_ff=8192, n_heads=16, head_dim=128,
            n_kv_heads=4, n_experts=4, top_k=2,
            shared_expert_d_ff=8192, n_layers=2,
        )
        stack = TransformerStack(config)
        caches = stack.make_caches()
        x = mx.random.normal((1, 1, 2048))
        out = stack(x, caches=caches)
        mx.eval(out)
        assert out.shape == (1, 1, 2048)
