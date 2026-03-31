"""Tests for optimized decode loop (Phase 3)."""
from __future__ import annotations

import mlx.core as mx
import pytest

from models.transformer_block import TransformerConfig
from hybrid.optimized_decode_loop import OptimizedDecodeLoop
from hybrid.compiled_ops import compiled_routing_gate, compiled_swiglu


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
# Compiled ops tests
# ---------------------------------------------------------------------------

class TestCompiledOps:
    def test_compiled_swiglu_shape(self):
        gate = mx.random.normal((1, 1, 64))
        x = mx.random.normal((1, 1, 64))
        out = compiled_swiglu(gate, x)
        mx.eval(out)
        assert out.shape == (1, 1, 64)

    def test_compiled_routing_gate_shape(self, config):
        from models.transformer_block import SparseMoEBlock
        block = SparseMoEBlock(config)
        mx.eval(block.parameters())
        x = mx.random.normal((1, 1, 128))

        inds, scores = compiled_routing_gate(
            x, block.gate["weight"], config.top_k, config.norm_topk_prob,
        )
        mx.eval(inds, scores)
        assert inds.shape == (1, 1, 2)  # top-2
        assert scores.shape == (1, 1, 2)

    def test_compiled_routing_matches_uncompiled(self, config):
        """Compiled routing should produce same top-k indices as uncompiled."""
        from models.transformer_block import SparseMoEBlock
        block = SparseMoEBlock(config)
        mx.eval(block.parameters())
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)

        # Uncompiled path (from SparseMoEBlock)
        gates = block.gate(x)
        gates = mx.softmax(gates, axis=-1, precise=True)
        k = config.top_k
        ref_inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        ref_scores = mx.take_along_axis(gates, ref_inds, axis=-1)
        if config.norm_topk_prob:
            ref_scores = ref_scores / ref_scores.sum(axis=-1, keepdims=True)
        mx.eval(ref_inds, ref_scores)

        # Compiled path
        comp_inds, comp_scores = compiled_routing_gate(
            x, block.gate["weight"], config.top_k, config.norm_topk_prob,
        )
        mx.eval(comp_inds, comp_scores)

        # Same selected experts (order may differ in argpartition)
        ref_set = set(ref_inds[0, 0].tolist())
        comp_set = set(comp_inds[0, 0].tolist())
        assert ref_set == comp_set


# ---------------------------------------------------------------------------
# OptimizedDecodeLoop tests
# ---------------------------------------------------------------------------

class TestOptimizedDecodeLoop:
    def test_output_shape_all_flags(self, config):
        loop = OptimizedDecodeLoop(
            config, use_async=True, use_compiled_ops=True, use_stream=True,
        )
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        out, breakdowns = loop.run(x, n_tokens=5, n_warmup=2)
        mx.eval(out)
        assert out.shape == (1, 1, 128)
        assert len(breakdowns) == 5

    def test_output_shape_no_flags(self, config):
        loop = OptimizedDecodeLoop(
            config, use_async=False, use_compiled_ops=False, use_stream=False,
        )
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        out, breakdowns = loop.run(x, n_tokens=5, n_warmup=2)
        mx.eval(out)
        assert out.shape == (1, 1, 128)
        assert len(breakdowns) == 5

    def test_async_only(self, config):
        loop = OptimizedDecodeLoop(
            config, use_async=True, use_compiled_ops=False, use_stream=False,
        )
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        out, breakdowns = loop.run(x, n_tokens=5, n_warmup=2)
        mx.eval(out)
        assert out.shape == (1, 1, 128)

    def test_compiled_only(self, config):
        loop = OptimizedDecodeLoop(
            config, use_async=False, use_compiled_ops=True, use_stream=False,
        )
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        out, breakdowns = loop.run(x, n_tokens=5, n_warmup=2)
        mx.eval(out)
        assert out.shape == (1, 1, 128)

    def test_stream_only(self, config):
        loop = OptimizedDecodeLoop(
            config, use_async=False, use_compiled_ops=False, use_stream=True,
        )
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        out, breakdowns = loop.run(x, n_tokens=5, n_warmup=2)
        mx.eval(out)
        assert out.shape == (1, 1, 128)

    def test_breakdowns_have_timing(self, config):
        loop = OptimizedDecodeLoop(config)
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        _, breakdowns = loop.run(x, n_tokens=5, n_warmup=2)
        for bd in breakdowns:
            assert bd.total_ms > 0
            assert bd.step >= 0

    def test_cache_grows(self, config):
        loop = OptimizedDecodeLoop(config, use_async=False)
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        loop.run(x, n_tokens=5, n_warmup=0)
        for cache in loop.caches:
            assert cache.offset == 5

    def test_flags_str(self, config):
        loop = OptimizedDecodeLoop(
            config, use_async=True, use_compiled_ops=True, use_stream=True,
        )
        assert loop.flags_str == "async+compile+stream"

        loop2 = OptimizedDecodeLoop(
            config, use_async=False, use_compiled_ops=False, use_stream=False,
        )
        assert loop2.flags_str == "none"

    def test_non_zero_output(self, config):
        loop = OptimizedDecodeLoop(config)
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        out, _ = loop.run(x, n_tokens=3, n_warmup=2)
        mx.eval(out)
        assert mx.abs(out).max().item() > 0
