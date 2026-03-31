"""
Core ML model runner with compute-unit selection and optimization hints.

This wraps Core ML's MLModel to target ANE (Neural Engine), CPU, GPU, or
combinations. Supports optimization_hints for predict() latency tuning
and CompiledMLModel for pre-compiled .mlmodelc loading.

Compute unit options:
    CPU_AND_NE  — prefer Neural Engine, fall back to CPU (no GPU)
    ALL         — let Core ML decide across CPU, GPU, and NE
    CPU_ONLY    — CPU only (useful as a comparison baseline)
    CPU_AND_GPU — CPU + GPU, no Neural Engine

Usage:
    runner = CoreMLExpert("exported/expert_0.mlpackage")
    output_np = runner(input_np)

    # With optimization hints (Phase 7):
    hints = {
        "specializationStrategy": ct.SpecializationStrategy.FastPrediction,
        "reshapeFrequency": ct.ReshapeFrequency.Infrequent,
    }
    runner = CoreMLExpertGroup("model.mlpackage", optimization_hints=hints)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

try:
    import coremltools as ct
    HAS_COREML = True
except ImportError:
    HAS_COREML = False


COMPUTE_UNIT_MAP = {
    "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE if HAS_COREML else None,
    "ALL": ct.ComputeUnit.ALL if HAS_COREML else None,
    "CPU_ONLY": ct.ComputeUnit.CPU_ONLY if HAS_COREML else None,
    "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU if HAS_COREML else None,
}


def _resolve_compute_units(compute_units: str):
    """Resolve compute_units string to ct.ComputeUnit enum."""
    cu = COMPUTE_UNIT_MAP.get(compute_units)
    if cu is None:
        raise ValueError(
            f"Unknown compute_units={compute_units!r}. "
            f"Options: {list(COMPUTE_UNIT_MAP.keys())}"
        )
    return cu


class CoreMLExpert:
    """Wraps a Core ML .mlpackage for use as an expert block."""

    def __init__(
        self,
        model_path: str | Path,
        compute_units: str = "CPU_AND_NE",
        input_name: str = "x",
        optimization_hints: Optional[dict] = None,
    ):
        if not HAS_COREML:
            raise ImportError(
                "coremltools is required. Install with: pip install coremltools"
            )

        self.model_path = Path(model_path)
        self.input_name = input_name

        cu = _resolve_compute_units(compute_units)

        self.model = ct.models.MLModel(
            str(self.model_path),
            compute_units=cu,
            optimization_hints=optimization_hints,
        )

        # Cache the output key name
        spec = self.model.get_spec()
        self._output_name = spec.description.output[0].name

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """
        Run the expert block.

        Args:
            x: numpy array, typically [1, 1, d_model] for decode
        Returns:
            numpy array of same shape
        """
        prediction = self.model.predict({self.input_name: x})
        return prediction[self._output_name]

    def __repr__(self) -> str:
        return (
            f"CoreMLExpert(path={self.model_path.name}, "
            f"input={self.input_name}, output={self._output_name})"
        )


class CoreMLExpertGroup:
    """
    Wraps a Core ML .mlpackage that contains a batched expert group.

    Unlike CoreMLExpert (single expert, single input), this takes two inputs:
    x and expert_weights. The model runs all experts and returns a weighted sum.
    This reduces bridge calls from top_k per layer to 1 per layer.
    """

    def __init__(
        self,
        model_path: str | Path,
        compute_units: str = "CPU_AND_NE",
        input_name: str = "x",
        weights_name: str = "expert_weights",
        optimization_hints: Optional[dict] = None,
    ):
        if not HAS_COREML:
            raise ImportError(
                "coremltools is required. Install with: pip install coremltools"
            )

        self.model_path = Path(model_path)
        self.input_name = input_name
        self.weights_name = weights_name

        cu = _resolve_compute_units(compute_units)

        self.model = ct.models.MLModel(
            str(self.model_path),
            compute_units=cu,
            optimization_hints=optimization_hints,
        )

        spec = self.model.get_spec()
        self._output_name = spec.description.output[0].name

    def __call__(self, x: np.ndarray, expert_weights: np.ndarray) -> np.ndarray:
        """
        Run the batched expert group.

        Args:
            x: numpy array [B, 1, d_model]
            expert_weights: numpy array [B, 1, n_experts] — routing weights
        Returns:
            numpy array [B, 1, d_model] — weighted sum of expert outputs
        """
        prediction = self.model.predict({
            self.input_name: x,
            self.weights_name: expert_weights,
        })
        return prediction[self._output_name]

    def __repr__(self) -> str:
        return (
            f"CoreMLExpertGroup(path={self.model_path.name}, "
            f"input={self.input_name}, weights={self.weights_name}, "
            f"output={self._output_name})"
        )


class CoreMLExpertGroupCompiled:
    """
    Wraps a pre-compiled Core ML .mlmodelc for batched expert group (Phase 7).

    Same interface as CoreMLExpertGroup but loads via ct.models.CompiledMLModel,
    which skips load-time compilation and may improve predict() latency by
    enabling OS-level caching at a stable path.

    Note: CompiledMLModel doesn't expose get_spec(), so the output_name must
    be provided (discover it from the .mlpackage before compiling).
    """

    def __init__(
        self,
        model_path: str | Path,
        compute_units: str = "CPU_AND_NE",
        input_name: str = "x",
        weights_name: str = "expert_weights",
        output_name: str = "var_69",
        optimization_hints: Optional[dict] = None,
    ):
        if not HAS_COREML:
            raise ImportError(
                "coremltools is required. Install with: pip install coremltools"
            )

        self.model_path = Path(model_path)
        self.input_name = input_name
        self.weights_name = weights_name
        self._output_name = output_name

        cu = _resolve_compute_units(compute_units)

        self.model = ct.models.CompiledMLModel(
            str(self.model_path),
            compute_units=cu,
            optimization_hints=optimization_hints,
        )

    def __call__(self, x: np.ndarray, expert_weights: np.ndarray) -> np.ndarray:
        """
        Run the batched expert group.

        Args:
            x: numpy array [B, 1, d_model]
            expert_weights: numpy array [B, 1, n_experts] — routing weights
        Returns:
            numpy array [B, 1, d_model] — weighted sum of expert outputs
        """
        prediction = self.model.predict({
            self.input_name: x,
            self.weights_name: expert_weights,
        })
        return prediction[self._output_name]

    def __repr__(self) -> str:
        return (
            f"CoreMLExpertGroupCompiled(path={self.model_path.name}, "
            f"input={self.input_name}, weights={self.weights_name})"
        )


class CoreMLPrefillRunner:
    """
    Wraps a Core ML .mlpackage for full-model prefill (Phase 6).

    The model takes a single input x and returns multiple outputs:
    hidden_states plus per-layer (K, V) pairs for KV cache handoff.
    """

    def __init__(
        self,
        model_path: str | Path,
        n_layers: int,
        compute_units: str = "CPU_AND_NE",
        optimization_hints: Optional[dict] = None,
    ):
        if not HAS_COREML:
            raise ImportError(
                "coremltools is required. Install with: pip install coremltools"
            )

        self.model_path = Path(model_path)
        self.n_layers = n_layers

        cu = _resolve_compute_units(compute_units)

        self.model = ct.models.MLModel(
            str(self.model_path),
            compute_units=cu,
            optimization_hints=optimization_hints,
        )

    def __call__(
        self, x: np.ndarray,
    ) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """
        Run prefill and return hidden states + KV cache tensors.

        Args:
            x: numpy array [B, seq_len, d_model]

        Returns:
            (hidden_states, [(k_0, v_0), (k_1, v_1), ...])
            hidden_states: [B, seq_len, d_model]
            k_i: [B, n_kv_heads, seq_len, head_dim]
            v_i: [B, n_kv_heads, seq_len, head_dim]
        """
        prediction = self.model.predict({"x": x})

        hidden = prediction["hidden_states"]
        kv_pairs = []
        for i in range(self.n_layers):
            k = prediction[f"k_{i}"]
            v = prediction[f"v_{i}"]
            kv_pairs.append((k, v))

        return hidden, kv_pairs

    def __repr__(self) -> str:
        return (
            f"CoreMLPrefillRunner(path={self.model_path.name}, "
            f"n_layers={self.n_layers})"
        )


class CoreMLExpertPool:
    """
    Pool of Core ML expert models.

    Loads multiple expert .mlpackage files and provides index-based access.
    For Milestone 2+ where multiple experts are offloaded.
    """

    def __init__(
        self,
        model_dir: str | Path,
        n_experts: int,
        compute_units: str = "CPU_AND_NE",
        name_pattern: str = "expert_{i}.mlpackage",
    ):
        self.model_dir = Path(model_dir)
        self.experts: dict[int, CoreMLExpert] = {}

        for i in range(n_experts):
            path = self.model_dir / name_pattern.format(i=i)
            if path.exists():
                self.experts[i] = CoreMLExpert(path, compute_units=compute_units)

    def __getitem__(self, idx: int) -> CoreMLExpert:
        return self.experts[idx]

    def __contains__(self, idx: int) -> bool:
        return idx in self.experts

    def __len__(self) -> int:
        return len(self.experts)
