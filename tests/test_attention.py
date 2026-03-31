"""Tests for GQA attention and KV cache."""
from __future__ import annotations

import mlx.core as mx
import pytest

from models.attention import GQAttention, KVCache, create_attention_mask, create_causal_mask


# ---------------------------------------------------------------------------
# KVCache tests
# ---------------------------------------------------------------------------

class TestKVCache:
    def test_initial_state(self):
        cache = KVCache()
        assert cache.keys is None
        assert cache.values is None
        assert cache.offset == 0
        assert cache.memory_bytes == 0

    def test_single_update(self):
        cache = KVCache()
        B, H, S, D = 1, 4, 1, 128
        k = mx.random.normal((B, H, S, D))
        v = mx.random.normal((B, H, S, D))
        keys, values = cache.update_and_fetch(k, v)
        mx.eval(keys, values)
        assert keys.shape == (B, H, 1, D)
        assert values.shape == (B, H, 1, D)
        assert cache.offset == 1

    def test_multi_step_growth(self):
        cache = KVCache()
        B, H, D = 1, 4, 128
        for step in range(10):
            k = mx.random.normal((B, H, 1, D))
            v = mx.random.normal((B, H, 1, D))
            keys, values = cache.update_and_fetch(k, v)
            mx.eval(keys, values)
            assert keys.shape == (B, H, step + 1, D)
            assert values.shape == (B, H, step + 1, D)
            assert cache.offset == step + 1

    def test_offset_advances(self):
        cache = KVCache()
        B, H, D = 1, 4, 128
        for i in range(5):
            k = mx.random.normal((B, H, 1, D))
            v = mx.random.normal((B, H, 1, D))
            cache.update_and_fetch(k, v)
        assert cache.offset == 5

    def test_memory_bytes(self):
        cache = KVCache()
        B, H, D = 1, 4, 128
        k = mx.random.normal((B, H, 1, D))
        v = mx.random.normal((B, H, 1, D))
        cache.update_and_fetch(k, v)
        mx.eval(cache.keys, cache.values)
        assert cache.memory_bytes > 0

    def test_reset(self):
        cache = KVCache()
        B, H, D = 1, 4, 128
        k = mx.random.normal((B, H, 1, D))
        v = mx.random.normal((B, H, 1, D))
        cache.update_and_fetch(k, v)
        cache.reset()
        assert cache.keys is None
        assert cache.values is None
        assert cache.offset == 0

    def test_prefill_multi_token(self):
        cache = KVCache()
        B, H, S, D = 1, 4, 8, 128
        k = mx.random.normal((B, H, S, D))
        v = mx.random.normal((B, H, S, D))
        keys, values = cache.update_and_fetch(k, v)
        mx.eval(keys, values)
        assert keys.shape == (B, H, 8, D)
        assert cache.offset == 8


# ---------------------------------------------------------------------------
# Mask tests
# ---------------------------------------------------------------------------

class TestMasks:
    def test_causal_mask_shape(self):
        mask = create_causal_mask(4)
        mx.eval(mask)
        assert mask.shape == (4, 4)

    def test_causal_mask_is_lower_triangular(self):
        mask = create_causal_mask(4)
        mx.eval(mask)
        # Row i should be True for columns 0..i, False for i+1..
        for i in range(4):
            for j in range(4):
                expected = j <= i
                assert bool(mask[i, j].item()) == expected

    def test_causal_mask_with_offset(self):
        mask = create_causal_mask(2, offset=3)
        mx.eval(mask)
        # With offset=3, we're at positions 3,4 looking back at 0,1,2,3,4
        assert mask.shape == (2, 5)

    def test_attention_mask_decode(self):
        """For decode (seq_len=1 with cache), should return None."""
        cache = KVCache()
        B, H, D = 1, 4, 128
        k = mx.random.normal((B, H, 1, D))
        v = mx.random.normal((B, H, 1, D))
        cache.update_and_fetch(k, v)
        h = mx.random.normal((1, 1, 512))
        mask = create_attention_mask(h, cache)
        assert mask is None

    def test_attention_mask_prefill(self):
        """For prefill (seq_len>1), should return causal mask."""
        h = mx.random.normal((1, 4, 512))
        mask = create_attention_mask(h)
        assert mask is not None
        mx.eval(mask)
        assert mask.shape[0] == 4


# ---------------------------------------------------------------------------
# GQAttention tests
# ---------------------------------------------------------------------------

class TestGQAttention:
    @pytest.fixture
    def attn(self):
        return GQAttention(
            d_model=256, n_heads=4, n_kv_heads=2, head_dim=64,
            rope_theta=10000.0, rms_norm_eps=1e-6,
        )

    def test_output_shape_no_cache(self, attn):
        x = mx.random.normal((1, 4, 256))
        out = attn(x)
        mx.eval(out)
        assert out.shape == (1, 4, 256)

    def test_output_shape_decode_with_cache(self, attn):
        cache = KVCache()
        x = mx.random.normal((1, 1, 256))
        out = attn(x, cache=cache)
        mx.eval(out)
        assert out.shape == (1, 1, 256)
        assert cache.offset == 1

    def test_cache_grows_across_steps(self, attn):
        cache = KVCache()
        for step in range(5):
            x = mx.random.normal((1, 1, 256))
            out = attn(x, cache=cache)
            mx.eval(out)
        assert cache.offset == 5

    def test_output_non_zero(self, attn):
        x = mx.random.normal((1, 1, 256))
        out = attn(x)
        mx.eval(out)
        assert mx.abs(out).max().item() > 0

    def test_qwen_scale_dimensions(self):
        """Test at Qwen3.5-like dimensions."""
        attn = GQAttention(
            d_model=2048, n_heads=16, n_kv_heads=4, head_dim=128,
        )
        x = mx.random.normal((1, 1, 2048))
        cache = KVCache()
        out = attn(x, cache=cache)
        mx.eval(out)
        assert out.shape == (1, 1, 2048)
