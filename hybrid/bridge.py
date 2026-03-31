"""
MLX <-> Core ML bridge.

This is the critical path. Every tensor that crosses from MLX to Core ML
and back pays a materialization cost. The entire experiment succeeds or
fails based on whether this overhead is small enough relative to ANE
compute savings.

The bridge provides:
    1. mlx_to_numpy  — materialize MLX array to NumPy
    2. numpy_to_mlx  — wrap NumPy array back into MLX
    3. timed_bridge   — instrument the full round-trip with per-phase timing
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    HAS_MLX = False


@dataclass
class BridgeMetrics:
    """Timing breakdown for one bridge round-trip."""
    mlx_to_numpy_ms: float = 0.0
    coreml_predict_ms: float = 0.0
    numpy_to_mlx_ms: float = 0.0

    @property
    def total_bridge_ms(self) -> float:
        return self.mlx_to_numpy_ms + self.coreml_predict_ms + self.numpy_to_mlx_ms

    @property
    def overhead_ms(self) -> float:
        """Non-compute overhead (the tax you pay for crossing runtimes)."""
        return self.mlx_to_numpy_ms + self.numpy_to_mlx_ms

    def to_dict(self) -> dict[str, float]:
        return {
            "mlx_to_numpy_ms": self.mlx_to_numpy_ms,
            "coreml_predict_ms": self.coreml_predict_ms,
            "numpy_to_mlx_ms": self.numpy_to_mlx_ms,
            "total_bridge_ms": self.total_bridge_ms,
            "overhead_ms": self.overhead_ms,
        }


def mlx_to_numpy(x: mx.array) -> np.ndarray:
    """
    Materialize an MLX array to a NumPy array.

    This forces evaluation if the MLX array is lazy, then copies
    to a NumPy-visible buffer. On unified memory this should be
    relatively cheap, but it's still a synchronization point.
    """
    mx.eval(x)
    return np.array(x)


def numpy_to_mlx(x: np.ndarray) -> mx.array:
    """Wrap a NumPy array as an MLX array."""
    return mx.array(x)


def timed_bridge_call(
    x: mx.array,
    runner: Any,  # CoreMLExpert.__call__
) -> tuple[mx.array, BridgeMetrics]:
    """
    Execute a Core ML expert with full timing instrumentation.

    Args:
        x: MLX input tensor
        runner: callable that takes np.ndarray and returns np.ndarray

    Returns:
        (output_mlx, metrics)
    """
    metrics = BridgeMetrics()

    # Phase 1: MLX -> NumPy
    t0 = time.perf_counter()
    x_np = mlx_to_numpy(x)
    t1 = time.perf_counter()
    metrics.mlx_to_numpy_ms = (t1 - t0) * 1e3

    # Phase 2: Core ML predict
    y_np = runner(x_np)
    t2 = time.perf_counter()
    metrics.coreml_predict_ms = (t2 - t1) * 1e3

    # Phase 3: NumPy -> MLX
    y = numpy_to_mlx(y_np)
    t3 = time.perf_counter()
    metrics.numpy_to_mlx_ms = (t3 - t2) * 1e3

    return y, metrics


def timed_bridge_call_group(
    x: mx.array,
    expert_weights: mx.array,
    runner: Any,  # CoreMLExpertGroup.__call__
) -> tuple[mx.array, BridgeMetrics]:
    """
    Execute a batched Core ML expert group with full timing instrumentation.

    Instead of calling Core ML once per expert, this sends all experts'
    inputs in a single call. The runner expects two numpy arrays.

    Args:
        x: MLX input tensor [B, 1, d_model]
        expert_weights: MLX routing weights [B, 1, n_experts]
        runner: callable(x_np, expert_weights_np) -> y_np

    Returns:
        (output_mlx, metrics)
    """
    metrics = BridgeMetrics()

    # Phase 1: MLX -> NumPy (two tensors)
    t0 = time.perf_counter()
    x_np = mlx_to_numpy(x)
    w_np = mlx_to_numpy(expert_weights)
    t1 = time.perf_counter()
    metrics.mlx_to_numpy_ms = (t1 - t0) * 1e3

    # Phase 2: Core ML predict (single call for all experts)
    y_np = runner(x_np, w_np)
    t2 = time.perf_counter()
    metrics.coreml_predict_ms = (t2 - t1) * 1e3

    # Phase 3: NumPy -> MLX
    y = numpy_to_mlx(y_np)
    t3 = time.perf_counter()
    metrics.numpy_to_mlx_ms = (t3 - t2) * 1e3

    return y, metrics


@dataclass
class PrefillBridgeMetrics:
    """Timing breakdown for one prefill bridge round-trip (multi-output)."""
    mlx_to_numpy_ms: float = 0.0
    coreml_predict_ms: float = 0.0
    numpy_to_mlx_ms: float = 0.0
    seq_len: int = 0
    n_kv_outputs: int = 0

    @property
    def total_bridge_ms(self) -> float:
        return self.mlx_to_numpy_ms + self.coreml_predict_ms + self.numpy_to_mlx_ms

    @property
    def overhead_ms(self) -> float:
        return self.mlx_to_numpy_ms + self.numpy_to_mlx_ms

    @property
    def ms_per_token(self) -> float:
        if self.seq_len <= 0:
            return 0.0
        return self.total_bridge_ms / self.seq_len

    def to_dict(self) -> dict[str, float]:
        return {
            "mlx_to_numpy_ms": self.mlx_to_numpy_ms,
            "coreml_predict_ms": self.coreml_predict_ms,
            "numpy_to_mlx_ms": self.numpy_to_mlx_ms,
            "total_bridge_ms": self.total_bridge_ms,
            "overhead_ms": self.overhead_ms,
            "seq_len": self.seq_len,
            "n_kv_outputs": self.n_kv_outputs,
            "ms_per_token": self.ms_per_token,
        }


def timed_bridge_call_prefill(
    x: mx.array,
    runner: Any,  # CoreMLPrefillRunner.__call__
) -> tuple[mx.array, list[tuple[mx.array, mx.array]], PrefillBridgeMetrics]:
    """
    Execute a Core ML prefill model with full timing instrumentation.

    The runner returns (hidden_states, [(k_0, v_0), (k_1, v_1), ...]).
    All outputs are converted from numpy back to MLX arrays.

    Args:
        x: MLX input tensor [B, seq_len, d_model]
        runner: callable that takes np.ndarray, returns (hidden_np, kv_pairs_np)

    Returns:
        (hidden_states_mlx, [(k0_mlx, v0_mlx), ...], PrefillBridgeMetrics)
    """
    metrics = PrefillBridgeMetrics()
    metrics.seq_len = x.shape[1]

    # Phase 1: MLX -> NumPy
    t0 = time.perf_counter()
    x_np = mlx_to_numpy(x)
    t1 = time.perf_counter()
    metrics.mlx_to_numpy_ms = (t1 - t0) * 1e3

    # Phase 2: Core ML predict (single call for full prefill)
    hidden_np, kv_pairs_np = runner(x_np)
    t2 = time.perf_counter()
    metrics.coreml_predict_ms = (t2 - t1) * 1e3
    metrics.n_kv_outputs = len(kv_pairs_np)

    # Phase 3: NumPy -> MLX (hidden + all KV pairs)
    hidden = numpy_to_mlx(hidden_np)
    kv_pairs = [(numpy_to_mlx(k), numpy_to_mlx(v)) for k, v in kv_pairs_np]
    t3 = time.perf_counter()
    metrics.numpy_to_mlx_ms = (t3 - t2) * 1e3

    return hidden, kv_pairs, metrics


def benchmark_bridge_overhead(
    shape: tuple[int, ...],
    n_warmup: int = 5,
    n_iterations: int = 50,
) -> dict[str, float]:
    """
    Microbenchmark just the MLX <-> NumPy conversion overhead
    (no Core ML, no compute). This tells you the floor cost
    of crossing runtimes.

    Returns dict with mean/p50/p95/p99 in ms.
    """
    x = mx.random.normal(shape)
    mx.eval(x)

    # Warmup
    for _ in range(n_warmup):
        x_np = mlx_to_numpy(x)
        _ = numpy_to_mlx(x_np)

    # Measure
    times = []
    for _ in range(n_iterations):
        t0 = time.perf_counter()
        x_np = mlx_to_numpy(x)
        _ = numpy_to_mlx(x_np)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e3)

    times.sort()
    n = len(times)
    return {
        "shape": list(shape),
        "mean_ms": sum(times) / n,
        "p50_ms": times[n // 2],
        "p95_ms": times[int(n * 0.95)],
        "p99_ms": times[int(n * 0.99)],
        "min_ms": times[0],
        "max_ms": times[-1],
    }
