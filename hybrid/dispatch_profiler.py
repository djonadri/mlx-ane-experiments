"""
Dispatch overhead microbenchmarks.

Standalone utilities for measuring the cost of individual coordination
operations on Apple Silicon. These answer: "How much does it cost to
*ask* the hardware to do something, separate from the compute itself?"

Each function returns a dict with {mean_ms, p50_ms, p95_ms, p99_ms} —
same pattern as benchmark_bridge_overhead() in hybrid/bridge.py:107-146.

Measurements:
    - measure_mlx_dispatch: cost of a single MLX matmul dispatch + eval
    - measure_eval_cost: mx.eval() drain time vs computation graph depth
    - measure_compile_overhead: mx.compile() first-call vs steady-state
    - measure_coreml_dispatch: CoreML predict() call overhead
"""
from __future__ import annotations

import time
from typing import Optional

import mlx.core as mx
import mlx.nn as nn


def _percentiles(times_ms: list[float]) -> dict[str, float]:
    """Compute summary statistics from a list of timing measurements."""
    times = sorted(times_ms)
    n = len(times)
    return {
        "mean_ms": sum(times) / n,
        "p50_ms": times[n // 2],
        "p95_ms": times[int(n * 0.95)],
        "p99_ms": times[int(n * 0.99)],
        "min_ms": times[0],
        "max_ms": times[-1],
    }


def measure_mlx_dispatch(
    dim: int,
    n_warmup: int = 10,
    n_iters: int = 100,
) -> dict:
    """
    Measure cost of a single MLX matmul dispatch + mx.eval().

    This captures the combined cost of:
      - Building the lazy graph node (the "dispatch")
      - Submitting to the Metal command buffer
      - Waiting for completion (the "sync stall")

    Args:
        dim: matrix dimension (will do dim x dim matmul)
        n_warmup: warmup iterations
        n_iters: measured iterations

    Returns:
        dict with mean_ms, p50_ms, p95_ms, p99_ms, dim
    """
    a = mx.random.normal((dim, dim))
    b = mx.random.normal((dim, dim))
    mx.eval(a, b)

    # Warmup
    for _ in range(n_warmup):
        c = a @ b
        mx.eval(c)

    # Measure
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        c = a @ b
        mx.eval(c)
        times.append((time.perf_counter() - t0) * 1e3)

    result = _percentiles(times)
    result["dim"] = dim
    result["type"] = "mlx_dispatch"
    return result


def measure_eval_cost(
    graph_depth: int,
    dim: int = 512,
    n_warmup: int = 10,
    n_iters: int = 100,
) -> dict:
    """
    Measure mx.eval() drain time for computation graphs of varying depth.

    Builds a chain of `graph_depth` matmuls before calling mx.eval(),
    then measures how long the eval takes. This shows whether eval cost
    scales with graph complexity (suggesting per-node overhead) or is
    roughly constant (suggesting batch submission).

    Args:
        graph_depth: number of chained operations before eval
        dim: matrix dimension
        n_warmup: warmup iterations
        n_iters: measured iterations

    Returns:
        dict with mean_ms, p50_ms, p95_ms, p99_ms, graph_depth, dim
    """
    x = mx.random.normal((dim, dim))
    w = mx.random.normal((dim, dim))
    mx.eval(x, w)

    def _build_and_eval():
        y = x
        for _ in range(graph_depth):
            y = y @ w
        mx.eval(y)
        return y

    # Warmup
    for _ in range(n_warmup):
        _build_and_eval()

    # Measure
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        _build_and_eval()
        times.append((time.perf_counter() - t0) * 1e3)

    result = _percentiles(times)
    result["graph_depth"] = graph_depth
    result["dim"] = dim
    result["type"] = "eval_cost"
    return result


def measure_compile_overhead(
    dim: int = 512,
    n_warmup: int = 5,
    n_iters: int = 50,
) -> dict:
    """
    Measure mx.compile() first-call vs steady-state cost.

    The first call to a compiled function includes JIT compilation time.
    Subsequent calls should be faster. The difference tells you the
    one-time compilation tax.

    Args:
        dim: matrix dimension for the test function
        n_warmup: warmup iterations (after first call)
        n_iters: measured steady-state iterations

    Returns:
        dict with first_call_ms, steady_state (mean_ms, p50, etc.), dim
    """
    x = mx.random.normal((1, 1, dim))
    w = mx.random.normal((dim, dim))
    mx.eval(x, w)

    def fn(x):
        return nn.silu(x @ w) @ w

    compiled_fn = mx.compile(fn)

    # First call (includes compilation)
    t0 = time.perf_counter()
    y = compiled_fn(x)
    mx.eval(y)
    first_call_ms = (time.perf_counter() - t0) * 1e3

    # Warmup (steady state)
    for _ in range(n_warmup):
        y = compiled_fn(x)
        mx.eval(y)

    # Measure steady-state
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        y = compiled_fn(x)
        mx.eval(y)
        times.append((time.perf_counter() - t0) * 1e3)

    result = _percentiles(times)
    result["first_call_ms"] = first_call_ms
    result["compilation_tax_ms"] = first_call_ms - result["mean_ms"]
    result["dim"] = dim
    result["type"] = "compile_overhead"
    return result


def measure_coreml_dispatch(
    model_path: str,
    dim: int = 2048,
    n_warmup: int = 10,
    n_iters: int = 50,
) -> Optional[dict]:
    """
    Measure CoreML predict() call overhead.

    Uses existing CoreMLExpert from hybrid/coreml_runner.py.
    Returns None if the model path doesn't exist or CoreML is unavailable.

    Args:
        model_path: path to .mlpackage
        dim: input dimension
        n_warmup: warmup iterations
        n_iters: measured iterations

    Returns:
        dict with mean_ms, p50_ms, etc. or None if unavailable
    """
    import os
    if not os.path.exists(model_path):
        return None

    try:
        import numpy as np
        from hybrid.coreml_runner import CoreMLExpert
        from hybrid.bridge import timed_bridge_call

        runner = CoreMLExpert(model_path)
        x = mx.random.normal((1, 1, dim))
        mx.eval(x)

        # Warmup
        for _ in range(n_warmup):
            _, _ = timed_bridge_call(x, runner)

        # Measure
        times_total = []
        times_predict = []
        times_overhead = []
        for _ in range(n_iters):
            _, metrics = timed_bridge_call(x, runner)
            times_total.append(metrics.total_bridge_ms)
            times_predict.append(metrics.coreml_predict_ms)
            times_overhead.append(metrics.overhead_ms)

        result = _percentiles(times_total)
        result["predict"] = _percentiles(times_predict)
        result["overhead"] = _percentiles(times_overhead)
        result["dim"] = dim
        result["type"] = "coreml_dispatch"
        return result

    except Exception:
        return None
