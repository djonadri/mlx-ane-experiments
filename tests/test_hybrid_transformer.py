"""Tests for hybrid transformer decode loop (Phase 4)."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest
from pathlib import Path

from models.transformer_block import TransformerConfig, SparseMoEBlock
from hybrid.hybrid_transformer_loop import HybridTransformerDecodeLoop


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


EXPORTED_DIR = Path("exported")
WEIGHTS_PATH = EXPORTED_DIR / "model_weights.safetensors"
MODELS_EXIST = (EXPORTED_DIR / "layer_0_expert_0.mlpackage").exists()


# ---------------------------------------------------------------------------
# Tests that work without CoreML exports
# ---------------------------------------------------------------------------

class TestHybridNoCoreML:
    """All tests here run with 0 CoreML experts (pure MLX hybrid path)."""

    def test_output_shape_zero_coreml(self, config):
        loop = HybridTransformerDecodeLoop(config, coreml_expert_ids=[])
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        out, breakdowns = loop.run(x, n_tokens=5, n_warmup=2)
        mx.eval(out)
        assert out.shape == (1, 1, 128)
        assert len(breakdowns) == 5

    def test_materialization_zero_when_no_coreml(self, config):
        loop = HybridTransformerDecodeLoop(config, coreml_expert_ids=[])
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        _, breakdowns = loop.run(x, n_tokens=5, n_warmup=2)
        for bd in breakdowns:
            assert bd.materialization_ms == 0.0

    def test_breakdowns_have_timing(self, config):
        loop = HybridTransformerDecodeLoop(config, coreml_expert_ids=[])
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        _, breakdowns = loop.run(x, n_tokens=5, n_warmup=2)
        for bd in breakdowns:
            assert bd.total_ms > 0
            assert bd.step >= 0

    def test_cache_grows(self, config):
        loop = HybridTransformerDecodeLoop(config, coreml_expert_ids=[])
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        loop.run(x, n_tokens=5, n_warmup=0)
        for cache in loop.caches:
            assert cache.offset == 5

    def test_non_zero_output(self, config):
        loop = HybridTransformerDecodeLoop(config, coreml_expert_ids=[])
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        out, _ = loop.run(x, n_tokens=3, n_warmup=2)
        mx.eval(out)
        assert mx.abs(out).max().item() > 0

    def test_n_coreml_experts_loaded(self, config):
        loop = HybridTransformerDecodeLoop(config, coreml_expert_ids=[])
        assert loop.n_coreml_experts_loaded == 0

    def test_reset_clears_caches(self, config):
        loop = HybridTransformerDecodeLoop(config, coreml_expert_ids=[])
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        loop.run(x, n_tokens=3, n_warmup=0)
        assert loop.caches[0].offset == 3
        loop.reset()
        assert loop.caches[0].offset == 0


class TestPerExpertMLXForward:
    """Test that per-expert MLX forward matches SparseMoEBlock output."""

    def test_expert_forward_matches_moe(self, config):
        """Individual expert calls should match the batched MoE output."""
        block = SparseMoEBlock(config)
        mx.eval(block.parameters())
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)

        # Full MoE output (batched SwitchGLU path)
        ref_out = block(x)
        mx.eval(ref_out)

        # Replicate using per-expert calls (the hybrid path)
        gates = block.gate(x)
        gates = mx.softmax(gates, axis=-1, precise=True)
        k = config.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if config.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        mx.eval(inds, scores)

        # Per-expert computation using the hybrid loop's method
        loop = HybridTransformerDecodeLoop(config, coreml_expert_ids=[])
        expert_sum = None
        for ki in range(k):
            eid = inds[0, 0, ki].item()
            y_e = loop._expert_forward_mlx(block, x, eid)
            weighted = y_e * scores[..., ki:ki + 1]
            expert_sum = weighted if expert_sum is None else expert_sum + weighted

        # Shared expert
        shared_y = block.shared_expert(x)
        shared_y = mx.sigmoid(block.shared_expert_gate(x)) * shared_y
        manual_out = expert_sum + shared_y
        mx.eval(manual_out)

        # Compare — small tolerance for float differences (gather_mm vs manual)
        diff = mx.abs(ref_out - manual_out).max().item()
        assert diff < 1e-4, f"Per-expert forward differs from MoE by {diff}"


# ---------------------------------------------------------------------------
# Tests requiring exported CoreML models
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not MODELS_EXIST,
    reason="CoreML models not exported (run scripts/export_transformer_experts.py first)",
)
class TestHybridWithCoreML:
    """Tests that require exported CoreML .mlpackage files."""

    def test_output_shape_with_coreml(self, config):
        loop = HybridTransformerDecodeLoop(
            config,
            coreml_expert_ids=[0, 1],
            model_dir=str(EXPORTED_DIR),
            weights_path=str(WEIGHTS_PATH),
        )
        assert loop.n_coreml_experts_loaded > 0
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        out, breakdowns = loop.run(x, n_tokens=3, n_warmup=2)
        mx.eval(out)
        assert out.shape == (1, 1, 128)
        assert len(breakdowns) == 3

    def test_materialization_positive_with_coreml(self, config):
        loop = HybridTransformerDecodeLoop(
            config,
            coreml_expert_ids=[0, 1],
            model_dir=str(EXPORTED_DIR),
            weights_path=str(WEIGHTS_PATH),
        )
        x = mx.random.normal((1, 1, 128))
        mx.eval(x)
        _, breakdowns = loop.run(x, n_tokens=3, n_warmup=2)
        mat_total = sum(bd.materialization_ms for bd in breakdowns)
        assert mat_total > 0, "Expected positive materialization overhead with CoreML"
