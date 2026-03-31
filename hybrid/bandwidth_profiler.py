"""
Memory bandwidth and arithmetic intensity estimation for decode steps.

At batch=1 decode, transformer inference is typically memory-bandwidth bound
(arithmetic intensity < 10 FLOP/byte). This module estimates how close we
are to the hardware limit and confirms the Dally insight: coordination
overhead — not compute or bandwidth — is the actual bottleneck when
software overheads dominate.

Apple Silicon memory bandwidth reference:
    M1:       68.25 GB/s
    M1 Pro:   200 GB/s
    M1 Max:   400 GB/s
    M2:       100 GB/s
    M2 Pro:   200 GB/s
    M2 Max:   400 GB/s
    M3:       100 GB/s
    M3 Pro:   150 GB/s
    M3 Max:   400 GB/s
    M4:       120 GB/s
    M4 Pro:   273 GB/s
    M4 Max:   546 GB/s
"""
from __future__ import annotations

from dataclasses import dataclass

from models.transformer_block import TransformerConfig


@dataclass
class BandwidthEstimate:
    """Estimated memory and compute requirements for one decode step."""
    # Byte counts
    attention_weight_bytes: int = 0
    expert_weight_bytes: int = 0
    shared_expert_weight_bytes: int = 0
    kv_cache_bytes: int = 0      # grows with sequence length
    other_bytes: int = 0         # norms, gate, embeddings
    total_bytes: int = 0

    # FLOP counts
    attention_flops: int = 0
    expert_flops: int = 0
    shared_expert_flops: int = 0
    total_flops: int = 0

    # Derived metrics
    arithmetic_intensity: float = 0.0   # FLOP/byte
    theoretical_min_ms: float = 0.0     # total_bytes / peak_bandwidth


class BandwidthProfiler:
    """Estimates memory bandwidth utilization per decode step.

    All estimates assume batch=1, seq_len=1 (autoregressive decode).
    Each weight matrix is read once per step from memory.

    Args:
        config: transformer configuration
        bytes_per_param: bytes per parameter (2 for float16, 4 for float32)
        peak_bandwidth_gbps: peak memory bandwidth in GB/s
    """

    def __init__(
        self,
        config: TransformerConfig,
        bytes_per_param: int = 4,
        peak_bandwidth_gbps: float = 120.0,
    ):
        self.config = config
        self.bytes_per_param = bytes_per_param
        self.peak_bandwidth_gbps = peak_bandwidth_gbps

    def estimate_bytes_per_step(self, cache_len: int = 0) -> BandwidthEstimate:
        """Estimate total bytes read from memory for one decode step.

        At batch=1 decode, every weight matrix is read once and the KV cache
        is read once for attention. The dominant cost is weight reads.

        Args:
            cache_len: current KV cache sequence length

        Returns:
            BandwidthEstimate with per-component byte counts
        """
        c = self.config
        bpp = self.bytes_per_param

        est = BandwidthEstimate()

        # --- Per layer, repeated n_layers times ---

        # Attention: Q, K, V, O projections
        # Q: d_model * (n_heads * head_dim)
        # K: d_model * (n_kv_heads * head_dim)
        # V: d_model * (n_kv_heads * head_dim)
        # O: (n_heads * head_dim) * d_model
        q_params = c.d_model * c.n_heads * c.head_dim
        k_params = c.d_model * c.n_kv_heads * c.head_dim
        v_params = c.d_model * c.n_kv_heads * c.head_dim
        o_params = c.n_heads * c.head_dim * c.d_model
        # QK norms: 2 * head_dim
        qk_norm_params = 2 * c.head_dim
        attn_params_per_layer = q_params + k_params + v_params + o_params + qk_norm_params
        est.attention_weight_bytes = attn_params_per_layer * c.n_layers * bpp

        # KV cache read for attention: read all cached K and V
        # K cache: (n_kv_heads, cache_len, head_dim)
        # V cache: (n_kv_heads, cache_len, head_dim)
        kv_per_layer = 2 * c.n_kv_heads * cache_len * c.head_dim
        est.kv_cache_bytes = kv_per_layer * c.n_layers * bpp

        # Routed experts: top_k experts activated, each with gate, up, down
        # gate: d_model * d_ff
        # up:   d_model * d_ff
        # down: d_ff * d_model
        expert_params_each = 3 * c.d_model * c.d_ff
        est.expert_weight_bytes = c.top_k * expert_params_each * c.n_layers * bpp

        # Shared expert: gate, up, down (same structure, different d_ff)
        shared_d_ff = c.shared_expert_d_ff
        shared_params_each = 3 * c.d_model * shared_d_ff
        est.shared_expert_weight_bytes = shared_params_each * c.n_layers * bpp

        # Other: norms (2 RMSNorm per layer + 1 final), routing gate, shared expert gate
        norm_params_per_layer = 2 * c.d_model  # 2 RMSNorm
        gate_params_per_layer = c.d_model * c.n_experts  # routing gate
        shared_gate_per_layer = c.d_model * 1  # shared expert gate
        final_norm_params = c.d_model
        other_params = (
            (norm_params_per_layer + gate_params_per_layer + shared_gate_per_layer)
            * c.n_layers
            + final_norm_params
        )
        est.other_bytes = other_params * bpp

        est.total_bytes = (
            est.attention_weight_bytes
            + est.kv_cache_bytes
            + est.expert_weight_bytes
            + est.shared_expert_weight_bytes
            + est.other_bytes
        )

        return est

    def estimate_flops_per_step(self, cache_len: int = 0) -> BandwidthEstimate:
        """Estimate total FLOPs for one decode step (batch=1, seq=1).

        Each matmul of shape (1, M) @ (M, N) costs 2*M*N FLOPs.
        Attention QKV costs: for existing KV cache of length L,
        the SDPA costs 2*n_heads*L*head_dim FLOPs.

        Args:
            cache_len: current KV cache sequence length

        Returns:
            BandwidthEstimate with per-component FLOP counts
        """
        c = self.config
        est = BandwidthEstimate()

        # Attention projections (per layer)
        q_flops = 2 * c.d_model * c.n_heads * c.head_dim
        k_flops = 2 * c.d_model * c.n_kv_heads * c.head_dim
        v_flops = 2 * c.d_model * c.n_kv_heads * c.head_dim
        o_flops = 2 * c.n_heads * c.head_dim * c.d_model
        # SDPA: Q@K^T (n_heads * 1 * head_dim * cache_len) + softmax@V (n_heads * 1 * cache_len * head_dim)
        sdpa_flops = 2 * c.n_heads * (cache_len + 1) * c.head_dim * 2
        attn_flops_per_layer = q_flops + k_flops + v_flops + o_flops + sdpa_flops
        est.attention_flops = attn_flops_per_layer * c.n_layers

        # Routed experts: top_k experts, each with gate+up+down projections
        expert_flops_each = (
            2 * c.d_model * c.d_ff    # gate_proj
            + 2 * c.d_model * c.d_ff  # up_proj
            + 2 * c.d_ff * c.d_model  # down_proj
        )
        est.expert_flops = c.top_k * expert_flops_each * c.n_layers

        # Shared expert
        shared_d_ff = c.shared_expert_d_ff
        shared_flops_each = (
            2 * c.d_model * shared_d_ff
            + 2 * c.d_model * shared_d_ff
            + 2 * shared_d_ff * c.d_model
        )
        est.shared_expert_flops = shared_flops_each * c.n_layers

        est.total_flops = (
            est.attention_flops + est.expert_flops + est.shared_expert_flops
        )

        return est

    def compute_estimates(self, cache_len: int = 0) -> BandwidthEstimate:
        """Combined bandwidth estimate with arithmetic intensity and theoretical min.

        Args:
            cache_len: current KV cache sequence length

        Returns:
            BandwidthEstimate with all fields populated
        """
        bytes_est = self.estimate_bytes_per_step(cache_len)
        flops_est = self.estimate_flops_per_step(cache_len)

        # Merge into single estimate
        est = bytes_est
        est.attention_flops = flops_est.attention_flops
        est.expert_flops = flops_est.expert_flops
        est.shared_expert_flops = flops_est.shared_expert_flops
        est.total_flops = flops_est.total_flops

        # Arithmetic intensity: FLOP / byte
        if est.total_bytes > 0:
            est.arithmetic_intensity = est.total_flops / est.total_bytes
        else:
            est.arithmetic_intensity = 0.0

        # Theoretical minimum: time to read all bytes at peak bandwidth
        if self.peak_bandwidth_gbps > 0:
            total_gb = est.total_bytes / 1e9
            est.theoretical_min_ms = (total_gb / self.peak_bandwidth_gbps) * 1e3
        else:
            est.theoretical_min_ms = 0.0

        return est
