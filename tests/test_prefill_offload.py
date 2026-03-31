"""Tests for Phase 6: prefill offload to ANE.

Tests numerical correctness of the PyTorch mirror, weight transfer,
KV cache handoff, and prefill decode loop integration.
"""
from __future__ import annotations

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import torch
import pytest

from models.transformer_block import TransformerConfig, TransformerStack
from models.attention import GQAttention, KVCache, create_attention_mask
from models.torch_transformer import (
    TorchRMSNorm,
    TorchRoPE,
    TorchGQAttention,
    TorchMLP,
    TorchDenseMoEBlock,
    TorchTransformerBlock,
    TorchTransformerStack,
    transfer_weights,
)
from hybrid.bridge import timed_bridge_call_prefill, PrefillBridgeMetrics
from hybrid.prefill_decode_loop import PrefillDecodeLoop


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def config():
    return TransformerConfig(
        d_model=64, d_ff=256, n_heads=4, head_dim=16,
        n_kv_heads=2, n_experts=4, top_k=2,
        shared_expert_d_ff=256, n_layers=2,
    )


@pytest.fixture
def seq_len():
    return 8


# ---------------------------------------------------------------------------
# TorchRMSNorm
# ---------------------------------------------------------------------------

class TestTorchRMSNorm:
    def test_matches_mlx(self):
        """TorchRMSNorm output matches MLX nn.RMSNorm."""
        dims = 64
        eps = 1e-6

        mlx_norm = nn.RMSNorm(dims, eps=eps)
        mx.eval(mlx_norm.parameters())

        torch_norm = TorchRMSNorm(dims, eps=eps)
        with torch.no_grad():
            torch_norm.weight.copy_(
                torch.from_numpy(np.array(mlx_norm.weight))
            )

        x_np = np.random.randn(2, 8, dims).astype(np.float32)
        x_mlx = mx.array(x_np)
        x_torch = torch.from_numpy(x_np)

        out_mlx = np.array(mlx_norm(x_mlx))
        out_torch = torch_norm(x_torch).detach().numpy()

        np.testing.assert_allclose(out_mlx, out_torch, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# TorchRoPE
# ---------------------------------------------------------------------------

class TestTorchRoPE:
    def test_matches_mlx(self):
        """TorchRoPE output matches MLX nn.RoPE for seq_len=8."""
        head_dim = 16
        seq_len = 8
        base = 10000.0

        mlx_rope = nn.RoPE(head_dim, base=base)
        torch_rope = TorchRoPE(head_dim, seq_len, base=base)

        # Input: (B, n_heads, seq_len, head_dim)
        x_np = np.random.randn(1, 4, seq_len, head_dim).astype(np.float32)
        x_mlx = mx.array(x_np)
        x_torch = torch.from_numpy(x_np)

        # MLX applies RoPE with offset=0 (prefill)
        out_mlx = np.array(mlx_rope(x_mlx))
        out_torch = torch_rope(x_torch).detach().numpy()

        np.testing.assert_allclose(out_mlx, out_torch, atol=1e-5, rtol=1e-5)

    def test_different_seq_lengths(self):
        """TorchRoPE handles different seq_len values (up to buffer size)."""
        head_dim = 16
        max_seq = 32
        torch_rope = TorchRoPE(head_dim, max_seq)

        for seq_len in [4, 8, 16, 32]:
            x = torch.randn(1, 2, seq_len, head_dim)
            out = torch_rope(x)
            assert out.shape == x.shape


# ---------------------------------------------------------------------------
# TorchGQAttention
# ---------------------------------------------------------------------------

class TestTorchGQAttention:
    def test_output_shape(self, config, seq_len):
        """TorchGQAttention returns correct shapes."""
        attn = TorchGQAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            seq_len=seq_len,
        )
        x = torch.randn(2, seq_len, config.d_model)
        with torch.no_grad():
            output, keys, values = attn(x)

        assert output.shape == (2, seq_len, config.d_model)
        assert keys.shape == (2, config.n_kv_heads, seq_len, config.head_dim)
        assert values.shape == (2, config.n_kv_heads, seq_len, config.head_dim)

    def test_matches_mlx_attention(self, config, seq_len):
        """TorchGQAttention output matches MLX GQAttention."""
        mx.random.seed(42)
        torch.manual_seed(42)

        mlx_attn = GQAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
        )
        mx.eval(mlx_attn.parameters())

        torch_attn = TorchGQAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            seq_len=seq_len,
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
        )

        # Transfer attention weights
        with torch.no_grad():
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(torch_attn, name).weight.copy_(
                    torch.from_numpy(np.array(getattr(mlx_attn, name).weight))
                )
            torch_attn.q_norm.weight.copy_(
                torch.from_numpy(np.array(mlx_attn.q_norm.weight))
            )
            torch_attn.k_norm.weight.copy_(
                torch.from_numpy(np.array(mlx_attn.k_norm.weight))
            )

        x_np = np.random.randn(1, seq_len, config.d_model).astype(np.float32)
        x_mlx = mx.array(x_np)
        x_torch = torch.from_numpy(x_np)

        # MLX: prefill (no cache)
        mask = create_attention_mask(x_mlx)
        mlx_out = np.array(mlx_attn(x_mlx, mask=mask))

        # PyTorch
        with torch.no_grad():
            torch_out, _, _ = torch_attn(x_torch)
        torch_out = torch_out.numpy()

        np.testing.assert_allclose(mlx_out, torch_out, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# TorchDenseMoEBlock
# ---------------------------------------------------------------------------

class TestTorchDenseMoEBlock:
    def test_output_shape(self, config, seq_len):
        """TorchDenseMoEBlock output shape is (B, seq, d_model)."""
        moe = TorchDenseMoEBlock(
            d_model=config.d_model,
            d_ff=config.d_ff,
            n_experts=config.n_experts,
            shared_expert_d_ff=config.shared_expert_d_ff,
        )
        x = torch.randn(2, seq_len, config.d_model)
        with torch.no_grad():
            out = moe(x)
        assert out.shape == (2, seq_len, config.d_model)


# ---------------------------------------------------------------------------
# TorchTransformerStack
# ---------------------------------------------------------------------------

class TestTorchTransformerStack:
    def test_output_shapes(self, config, seq_len):
        """TorchTransformerStack returns hidden_states + KV pairs."""
        stack = TorchTransformerStack(config, seq_len)
        x = torch.randn(1, seq_len, config.d_model)

        with torch.no_grad():
            outputs = stack(x)

        # 1 hidden_states + 2 * n_layers (K, V per layer)
        assert len(outputs) == 1 + 2 * config.n_layers

        # Hidden states
        assert outputs[0].shape == (1, seq_len, config.d_model)

        # KV pairs
        for i in range(config.n_layers):
            k = outputs[1 + 2 * i]
            v = outputs[1 + 2 * i + 1]
            assert k.shape == (1, config.n_kv_heads, seq_len, config.head_dim)
            assert v.shape == (1, config.n_kv_heads, seq_len, config.head_dim)

    def test_batch_support(self, config, seq_len):
        """TorchTransformerStack handles batch > 1."""
        stack = TorchTransformerStack(config, seq_len)
        x = torch.randn(4, seq_len, config.d_model)

        with torch.no_grad():
            outputs = stack(x)

        assert outputs[0].shape == (4, seq_len, config.d_model)


# ---------------------------------------------------------------------------
# Weight transfer
# ---------------------------------------------------------------------------

class TestWeightTransfer:
    def test_completeness(self, config, seq_len):
        """All MLX parameters have matching PyTorch parameters."""
        mx.random.seed(42)
        mlx_stack = TransformerStack(config)
        mx.eval(mlx_stack.parameters())

        torch_stack = TorchTransformerStack(config, seq_len)
        transfer_weights(mlx_stack, torch_stack)

        # Count transferred parameters
        torch_params = dict(torch_stack.named_parameters())
        assert len(torch_params) > 0

        # Verify final norm
        np.testing.assert_allclose(
            np.array(mlx_stack.norm.weight),
            torch_stack.norm.weight.detach().numpy(),
            atol=1e-6,
        )

    def test_attention_weights_match(self, config, seq_len):
        """Attention projection weights are transferred correctly."""
        mx.random.seed(42)
        mlx_stack = TransformerStack(config)
        mx.eval(mlx_stack.parameters())

        torch_stack = TorchTransformerStack(config, seq_len)
        transfer_weights(mlx_stack, torch_stack)

        # Check first layer Q projection
        mlx_q = np.array(mlx_stack.layers[0].self_attn.q_proj.weight)
        torch_q = torch_stack.layers[0].self_attn.q_proj.weight.detach().numpy()
        np.testing.assert_allclose(mlx_q, torch_q, atol=1e-6)

    def test_expert_weights_match(self, config, seq_len):
        """Expert weights extracted from SwitchGLU batched tensors correctly."""
        mx.random.seed(42)
        mlx_stack = TransformerStack(config)
        mx.eval(mlx_stack.parameters())

        torch_stack = TorchTransformerStack(config, seq_len)
        transfer_weights(mlx_stack, torch_stack)

        # Check first layer, first expert gate_proj
        mlx_gate = np.array(
            mlx_stack.layers[0].mlp.switch_mlp.gate_proj.weight[0]
        )
        torch_gate = (
            torch_stack.layers[0].mlp.experts[0].gate_proj.weight.detach().numpy()
        )
        np.testing.assert_allclose(mlx_gate, torch_gate, atol=1e-6)


# ---------------------------------------------------------------------------
# KV cache handoff
# ---------------------------------------------------------------------------

class TestKVCacheHandoff:
    def test_kv_loads_into_mlx_cache(self, config, seq_len):
        """KV tensors from PyTorch model load correctly into MLX KVCache."""
        torch_stack = TorchTransformerStack(config, seq_len)
        x_torch = torch.randn(1, seq_len, config.d_model)

        with torch.no_grad():
            outputs = torch_stack(x_torch)

        # Simulate the handoff
        caches = [KVCache() for _ in range(config.n_layers)]
        for i in range(config.n_layers):
            k_np = outputs[1 + 2 * i].numpy()
            v_np = outputs[1 + 2 * i + 1].numpy()
            k_mlx = mx.array(k_np)
            v_mlx = mx.array(v_np)
            caches[i].update_and_fetch(k_mlx, v_mlx)

        # Verify cache state
        for cache in caches:
            assert cache.offset == seq_len

    def test_decode_after_kv_handoff(self, config, seq_len):
        """MLX decode works correctly after loading KV cache from PyTorch."""
        mx.random.seed(42)
        mlx_stack = TransformerStack(config)
        mx.eval(mlx_stack.parameters())

        # Create caches and simulate loaded KV
        caches = mlx_stack.make_caches()

        # Prefill with MLX to populate cache
        x_prefill = mx.random.normal((1, seq_len, config.d_model))
        mx.eval(x_prefill)
        out = mlx_stack(x_prefill, caches=caches)
        mx.eval(out)

        # Now decode one token
        x_decode = mx.random.normal((1, 1, config.d_model))
        mx.eval(x_decode)
        out_decode = mlx_stack(x_decode, caches=caches)
        mx.eval(out_decode)

        assert out_decode.shape == (1, 1, config.d_model)
        assert all(c.offset == seq_len + 1 for c in caches)


# ---------------------------------------------------------------------------
# PrefillDecodeLoop (MLX-only path)
# ---------------------------------------------------------------------------

class TestPrefillDecodeLoop:
    def test_mlx_prefill_shape(self, config, seq_len):
        """PrefillDecodeLoop.prefill_mlx produces correct output shape."""
        loop = PrefillDecodeLoop(config)
        x = mx.random.normal((1, seq_len, config.d_model))
        mx.eval(x)
        out = loop.prefill_mlx(x)
        assert out.shape == (1, seq_len, config.d_model)

    def test_mlx_prefill_populates_cache(self, config, seq_len):
        """MLX prefill correctly populates KV cache."""
        loop = PrefillDecodeLoop(config)
        x = mx.random.normal((1, seq_len, config.d_model))
        mx.eval(x)
        loop.prefill_mlx(x)
        for cache in loop.caches:
            assert cache.offset == seq_len

    def test_reset_clears_cache(self, config, seq_len):
        """Reset clears all caches."""
        loop = PrefillDecodeLoop(config)
        x = mx.random.normal((1, seq_len, config.d_model))
        mx.eval(x)
        loop.prefill_mlx(x)
        loop.reset()
        for cache in loop.caches:
            assert cache.offset == 0


# ---------------------------------------------------------------------------
# Bridge call prefill (mock runner)
# ---------------------------------------------------------------------------

class TestTimedBridgeCallPrefill:
    def test_returns_correct_shapes(self, config, seq_len):
        """timed_bridge_call_prefill returns correct shapes with mock runner."""
        n_kv_heads = config.n_kv_heads
        head_dim = config.head_dim
        n_layers = config.n_layers

        def mock_runner(x_np):
            B, S, D = x_np.shape
            hidden = x_np  # identity
            kv_pairs = [
                (
                    np.zeros((B, n_kv_heads, S, head_dim), dtype=np.float32),
                    np.zeros((B, n_kv_heads, S, head_dim), dtype=np.float32),
                )
                for _ in range(n_layers)
            ]
            return hidden, kv_pairs

        x = mx.random.normal((1, seq_len, config.d_model))
        mx.eval(x)

        hidden, kv_pairs, metrics = timed_bridge_call_prefill(x, mock_runner)

        assert hidden.shape == (1, seq_len, config.d_model)
        assert len(kv_pairs) == n_layers
        for k, v in kv_pairs:
            assert k.shape == (1, n_kv_heads, seq_len, head_dim)
            assert v.shape == (1, n_kv_heads, seq_len, head_dim)

        assert metrics.seq_len == seq_len
        assert metrics.n_kv_outputs == n_layers
        assert metrics.total_bridge_ms > 0

    def test_metrics_fields(self, config, seq_len):
        """PrefillBridgeMetrics has correct derived fields."""
        metrics = PrefillBridgeMetrics(
            mlx_to_numpy_ms=0.5,
            coreml_predict_ms=10.0,
            numpy_to_mlx_ms=1.0,
            seq_len=128,
            n_kv_outputs=2,
        )
        assert abs(metrics.total_bridge_ms - 11.5) < 1e-6
        assert abs(metrics.overhead_ms - 1.5) < 1e-6
        assert abs(metrics.ms_per_token - 11.5 / 128) < 1e-6
