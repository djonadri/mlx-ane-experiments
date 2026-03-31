"""
Prefill-decode loop: CoreML prefill -> KV cache handoff -> MLX decode (Phase 6).

The prefill phase processes the full prompt in a single CoreML predict() call,
extracting KV cache tensors as explicit model outputs. These are loaded into
MLX KVCache objects, then decode continues with the optimized MLX pipeline
(Phase 3: async_eval + compiled_ops + stream isolation).

This tests whether ANE can outperform MLX GPU for the compute-bound prefill
phase, where arithmetic intensity scales with seq_len.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import mlx.core as mx

from models.attention import KVCache
from models.transformer_block import TransformerConfig, TransformerStack
from hybrid.bridge import timed_bridge_call_prefill, PrefillBridgeMetrics

try:
    from hybrid.coreml_runner import CoreMLPrefillRunner
    HAS_COREML = True
except ImportError:
    HAS_COREML = False


class PrefillDecodeLoop:
    """
    Two-phase inference: CoreML prefill + MLX decode.

    The prefill phase runs the full TransformerStack on CoreML/ANE in a
    single predict() call. The KV cache outputs are loaded into MLX
    KVCache objects, then decode proceeds with the standard MLX pipeline.

    Args:
        config: transformer configuration
        model_path: path to exported .mlpackage for prefill
        weights_path: path to MLX weights for the decode model
        compute_units: CoreML compute units
    """

    def __init__(
        self,
        config: TransformerConfig,
        model_path: Optional[str | Path] = None,
        weights_path: Optional[str | Path] = None,
        compute_units: str = "CPU_AND_NE",
    ):
        self.config = config

        # MLX model for decode (and MLX-only prefill baseline)
        self.stack = TransformerStack(config)
        if weights_path and Path(weights_path).exists():
            self.stack.load_weights(str(weights_path), strict=False)
        else:
            mx.eval(self.stack.parameters())
        self.caches: list[KVCache] = self.stack.make_caches()

        # CoreML prefill runner
        self.runner: Optional[CoreMLPrefillRunner] = None
        if model_path and HAS_COREML:
            self.runner = CoreMLPrefillRunner(
                str(model_path),
                n_layers=config.n_layers,
                compute_units=compute_units,
            )

    def reset(self):
        """Reset KV caches for a new sequence."""
        self.caches = self.stack.make_caches()

    def prefill_coreml(
        self, x: mx.array,
    ) -> tuple[mx.array, PrefillBridgeMetrics]:
        """
        Run prefill on CoreML, load KV cache into MLX caches.

        Args:
            x: input hidden states [B, seq_len, d_model]

        Returns:
            (hidden_states, PrefillBridgeMetrics)
        """
        if self.runner is None:
            raise RuntimeError("CoreML prefill runner not loaded")

        hidden, kv_pairs, metrics = timed_bridge_call_prefill(x, self.runner)

        # Load KV cache into MLX KVCache objects
        for i, (k, v) in enumerate(kv_pairs):
            # k: (B, n_kv_heads, seq_len, head_dim)
            # v: (B, n_kv_heads, seq_len, head_dim)
            self.caches[i].update_and_fetch(k, v)

        return hidden, metrics

    def prefill_mlx(self, x: mx.array) -> mx.array:
        """
        Run prefill on MLX (baseline).

        Args:
            x: input hidden states [B, seq_len, d_model]

        Returns:
            hidden_states [B, seq_len, d_model]
        """
        out = self.stack(x, caches=self.caches)
        mx.eval(out)
        return out

    def benchmark_prefill(
        self,
        x: mx.array,
        n_warmup: int = 3,
        n_iterations: int = 10,
    ) -> dict:
        """
        Benchmark both MLX and CoreML prefill, return comparison.

        Args:
            x: input hidden states [B, seq_len, d_model]
            n_warmup: warmup iterations
            n_iterations: measured iterations

        Returns:
            dict with mlx_ms, coreml_ms, speedup, bridge_metrics, etc.
        """
        seq_len = x.shape[1]
        mx.eval(x)

        # --- MLX baseline ---
        mlx_times = []
        for i in range(n_warmup + n_iterations):
            self.reset()
            t0 = time.perf_counter()
            out = self.stack(x, caches=self.caches)
            mx.eval(out)
            t1 = time.perf_counter()
            if i >= n_warmup:
                mlx_times.append((t1 - t0) * 1e3)

        mlx_ms = sum(mlx_times) / len(mlx_times)

        # --- CoreML prefill ---
        coreml_ms = None
        bridge_metrics = None
        if self.runner is not None:
            coreml_times = []
            last_metrics = None
            for i in range(n_warmup + n_iterations):
                self.reset()
                t0 = time.perf_counter()
                _, metrics = self.prefill_coreml(x)
                t1 = time.perf_counter()
                if i >= n_warmup:
                    coreml_times.append((t1 - t0) * 1e3)
                    last_metrics = metrics

            coreml_ms = sum(coreml_times) / len(coreml_times)
            bridge_metrics = last_metrics

        result = {
            "seq_len": seq_len,
            "batch_size": x.shape[0],
            "d_model": self.config.d_model,
            "mlx_ms": mlx_ms,
            "mlx_ms_per_token": mlx_ms / seq_len,
        }

        if coreml_ms is not None:
            result.update({
                "coreml_ms": coreml_ms,
                "coreml_ms_per_token": coreml_ms / seq_len,
                "speedup": mlx_ms / coreml_ms if coreml_ms > 0 else 0,
                "winner": "CoreML" if coreml_ms < mlx_ms else "MLX",
                "bridge_overhead_ms": bridge_metrics.overhead_ms if bridge_metrics else 0,
                "predict_ms": bridge_metrics.coreml_predict_ms if bridge_metrics else 0,
            })

        return result
