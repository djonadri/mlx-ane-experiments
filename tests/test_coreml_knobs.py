"""
Tests for Phase 7 CoreML optimization knobs.

Tests the new optimization APIs:
- COMPUTE_UNIT_MAP includes CPU_AND_GPU
- optimization_hints parameter accepted by runner classes
- Backward compatibility (no optimization_hints = same as before)
- Variant config definitions are consistent
- EnumeratedShapes export (requires coremltools)
- CompiledMLModel loading (requires coremltools + exported models)
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import coremltools as ct
    HAS_COREML = True
except ImportError:
    HAS_COREML = False

from hybrid.coreml_runner import (
    COMPUTE_UNIT_MAP,
    CoreMLExpertGroup,
    CoreMLExpertGroupCompiled,
    CoreMLExpert,
    CoreMLPrefillRunner,
    _resolve_compute_units,
    HAS_COREML as RUNNER_HAS_COREML,
)


# ---------------------------------------------------------------------------
# COMPUTE_UNIT_MAP tests
# ---------------------------------------------------------------------------

class TestComputeUnitMap:
    """Test that the compute unit map is complete."""

    def test_has_four_entries(self):
        """COMPUTE_UNIT_MAP should have CPU_AND_NE, ALL, CPU_ONLY, CPU_AND_GPU."""
        assert "CPU_AND_NE" in COMPUTE_UNIT_MAP
        assert "ALL" in COMPUTE_UNIT_MAP
        assert "CPU_ONLY" in COMPUTE_UNIT_MAP
        assert "CPU_AND_GPU" in COMPUTE_UNIT_MAP
        assert len(COMPUTE_UNIT_MAP) == 4

    @pytest.mark.skipif(not HAS_COREML, reason="coremltools not installed")
    def test_values_are_compute_unit_enums(self):
        """All values should be ct.ComputeUnit enums."""
        for key, val in COMPUTE_UNIT_MAP.items():
            assert isinstance(val, ct.ComputeUnit), f"{key} -> {type(val)}"

    def test_resolve_valid(self):
        """_resolve_compute_units should work for all keys."""
        if not HAS_COREML:
            pytest.skip("coremltools not installed")
        for key in COMPUTE_UNIT_MAP:
            cu = _resolve_compute_units(key)
            assert cu is not None

    def test_resolve_invalid_raises(self):
        """_resolve_compute_units should raise ValueError for unknown keys."""
        with pytest.raises(ValueError, match="Unknown compute_units"):
            _resolve_compute_units("INVALID")


# ---------------------------------------------------------------------------
# optimization_hints parameter tests
# ---------------------------------------------------------------------------

class TestOptimizationHintsParameter:
    """Test that runner classes accept optimization_hints kwarg."""

    @pytest.mark.skipif(not HAS_COREML, reason="coremltools not installed")
    def test_expert_group_accepts_hints(self):
        """CoreMLExpertGroup.__init__ should accept optimization_hints."""
        import inspect
        sig = inspect.signature(CoreMLExpertGroup.__init__)
        assert "optimization_hints" in sig.parameters

    @pytest.mark.skipif(not HAS_COREML, reason="coremltools not installed")
    def test_expert_accepts_hints(self):
        """CoreMLExpert.__init__ should accept optimization_hints."""
        import inspect
        sig = inspect.signature(CoreMLExpert.__init__)
        assert "optimization_hints" in sig.parameters

    @pytest.mark.skipif(not HAS_COREML, reason="coremltools not installed")
    def test_prefill_runner_accepts_hints(self):
        """CoreMLPrefillRunner.__init__ should accept optimization_hints."""
        import inspect
        sig = inspect.signature(CoreMLPrefillRunner.__init__)
        assert "optimization_hints" in sig.parameters

    @pytest.mark.skipif(not HAS_COREML, reason="coremltools not installed")
    def test_compiled_group_accepts_hints(self):
        """CoreMLExpertGroupCompiled.__init__ should accept optimization_hints."""
        import inspect
        sig = inspect.signature(CoreMLExpertGroupCompiled.__init__)
        assert "optimization_hints" in sig.parameters

    @pytest.mark.skipif(not HAS_COREML, reason="coremltools not installed")
    def test_compiled_group_accepts_output_name(self):
        """CoreMLExpertGroupCompiled should accept output_name for spec-less loading."""
        import inspect
        sig = inspect.signature(CoreMLExpertGroupCompiled.__init__)
        assert "output_name" in sig.parameters


# ---------------------------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------------------------

class TestBackwardCompatibility:
    """Verify existing code patterns still work without optimization_hints."""

    @pytest.mark.skipif(not HAS_COREML, reason="coremltools not installed")
    def test_expert_group_no_hints(self):
        """CoreMLExpertGroup should work without optimization_hints (regression test)."""
        # Find an existing model to test with
        model_path = Path("exported/d128/layer_0_expert_group.mlpackage")
        if not model_path.exists():
            pytest.skip("No exported model found for regression test")

        # This should NOT raise — same call pattern as Phase 4b
        runner = CoreMLExpertGroup(str(model_path), compute_units="CPU_AND_NE")
        x = np.random.randn(1, 1, 128).astype(np.float32)
        w = np.random.randn(1, 1, 4).astype(np.float32)
        out = runner(x, w)
        assert out.shape == (1, 1, 128)

    @pytest.mark.skipif(not HAS_COREML, reason="coremltools not installed")
    def test_expert_group_with_hints(self):
        """CoreMLExpertGroup should work WITH optimization_hints."""
        model_path = Path("exported/d128/layer_0_expert_group.mlpackage")
        if not model_path.exists():
            pytest.skip("No exported model found")

        hints = {
            "specializationStrategy": ct.SpecializationStrategy.FastPrediction,
            "reshapeFrequency": ct.ReshapeFrequency.Infrequent,
        }
        runner = CoreMLExpertGroup(
            str(model_path),
            compute_units="CPU_AND_NE",
            optimization_hints=hints,
        )
        x = np.random.randn(1, 1, 128).astype(np.float32)
        w = np.random.randn(1, 1, 4).astype(np.float32)
        out = runner(x, w)
        assert out.shape == (1, 1, 128)


# ---------------------------------------------------------------------------
# Variant config tests
# ---------------------------------------------------------------------------

class TestVariantConfigs:
    """Test the benchmark variant definitions are consistent."""

    def test_variant_names_unique(self):
        """All variant names should be unique."""
        from scripts.benchmark_coreml_knobs import VARIANTS
        names = [v.name for v in VARIANTS]
        assert len(names) == len(set(names)), f"Duplicate names: {names}"

    def test_variant_count(self):
        """Should have 12 variants."""
        from scripts.benchmark_coreml_knobs import VARIANTS
        assert len(VARIANTS) == 12

    def test_baseline_exists(self):
        """A 'baseline' variant must exist."""
        from scripts.benchmark_coreml_knobs import VARIANTS
        names = [v.name for v in VARIANTS]
        assert "baseline" in names

    def test_all_compute_units_valid(self):
        """All variant compute_units should be in COMPUTE_UNIT_MAP."""
        from scripts.benchmark_coreml_knobs import VARIANTS
        for v in VARIANTS:
            assert v.compute_units in COMPUTE_UNIT_MAP, \
                f"Variant {v.name} has invalid compute_units={v.compute_units}"

    def test_all_shape_types_valid(self):
        """All variant shape_types should be 'range' or 'enum'."""
        from scripts.benchmark_coreml_knobs import VARIANTS
        for v in VARIANTS:
            assert v.shape_type in ("range", "enum"), \
                f"Variant {v.name} has invalid shape_type={v.shape_type}"

    def test_all_model_types_valid(self):
        """All variant model_types should be 'MLModel' or 'Compiled'."""
        from scripts.benchmark_coreml_knobs import VARIANTS
        for v in VARIANTS:
            assert v.model_type in ("MLModel", "Compiled"), \
                f"Variant {v.name} has invalid model_type={v.model_type}"

    def test_compiled_variants_use_enum_shapes(self):
        """Compiled variants should use enum shapes (compiled from enum export)."""
        from scripts.benchmark_coreml_knobs import VARIANTS
        for v in VARIANTS:
            if v.model_type == "Compiled":
                assert v.shape_type == "enum", \
                    f"Compiled variant {v.name} should use enum shapes"

    def test_build_optimization_hints(self):
        """build_optimization_hints should return correct dicts."""
        from scripts.benchmark_coreml_knobs import build_optimization_hints
        assert build_optimization_hints(None) is None

        if not HAS_COREML:
            pytest.skip("coremltools not installed")

        fp = build_optimization_hints("fast_predict")
        assert "specializationStrategy" in fp
        assert fp["specializationStrategy"] == ct.SpecializationStrategy.FastPrediction

        inf = build_optimization_hints("infrequent")
        assert "reshapeFrequency" in inf
        assert inf["reshapeFrequency"] == ct.ReshapeFrequency.Infrequent

        both = build_optimization_hints("all_hints")
        assert "specializationStrategy" in both
        assert "reshapeFrequency" in both


# ---------------------------------------------------------------------------
# EnumeratedShapes export test
# ---------------------------------------------------------------------------

class TestEnumeratedShapesExport:
    """Test exporting models with EnumeratedShapes."""

    @pytest.mark.skipif(not HAS_COREML, reason="coremltools not installed")
    def test_export_with_enumerated_shapes(self, tmp_path):
        """Export with EnumeratedShapes should produce a valid .mlpackage."""
        from scripts.export_expert_group import export_expert_groups
        from models.transformer_block import TransformerConfig

        config = TransformerConfig(
            d_model=32, d_ff=64, n_heads=2, head_dim=16,
            n_kv_heads=1, n_experts=2, top_k=1,
            shared_expert_d_ff=64, n_layers=1,
        )

        _, paths = export_expert_groups(
            config, tmp_path,
            use_enumerated_shapes=True,
            batch_sizes=[1, 2],
            output_suffix="_test_enum",
        )

        # Verify model was created and loads
        assert len(paths) == 1
        model_path = Path(paths[0])
        assert model_path.exists()

        runner = CoreMLExpertGroup(str(model_path))
        x = np.random.randn(1, 1, 32).astype(np.float32)
        w = np.random.randn(1, 1, 2).astype(np.float32)
        out = runner(x, w)
        assert out.shape == (1, 1, 32)

    @pytest.mark.skipif(not HAS_COREML, reason="coremltools not installed")
    def test_export_with_compile(self, tmp_path):
        """Export with --compile should produce .mlmodelc alongside .mlpackage."""
        from scripts.export_expert_group import export_expert_groups
        from models.transformer_block import TransformerConfig

        config = TransformerConfig(
            d_model=32, d_ff=64, n_heads=2, head_dim=16,
            n_kv_heads=1, n_experts=2, top_k=1,
            shared_expert_d_ff=64, n_layers=1,
        )

        _, paths = export_expert_groups(
            config, tmp_path,
            use_enumerated_shapes=True,
            batch_sizes=[1, 2],
            compile_model=True,
            output_suffix="_test_compiled",
        )

        model_path = Path(paths[0])
        compiled_path = model_path.with_suffix(".mlmodelc")
        assert compiled_path.exists(), f"Expected {compiled_path} to exist"


# ---------------------------------------------------------------------------
# CompiledMLModel loading test
# ---------------------------------------------------------------------------

class TestCompiledModelLoading:
    """Test loading pre-compiled .mlmodelc models."""

    @pytest.mark.skipif(not HAS_COREML, reason="coremltools not installed")
    def test_compiled_model_loads_and_predicts(self, tmp_path):
        """CompiledMLModel should load .mlmodelc and produce correct output."""
        from scripts.export_expert_group import export_expert_groups
        from models.transformer_block import TransformerConfig

        config = TransformerConfig(
            d_model=32, d_ff=64, n_heads=2, head_dim=16,
            n_kv_heads=1, n_experts=2, top_k=1,
            shared_expert_d_ff=64, n_layers=1,
        )

        _, paths = export_expert_groups(
            config, tmp_path,
            use_enumerated_shapes=True,
            batch_sizes=[1, 2],
            compile_model=True,
            output_suffix="_test_comp",
        )

        # Get output name from the .mlpackage
        model_path = Path(paths[0])
        m = ct.models.MLModel(str(model_path))
        output_name = m.get_spec().description.output[0].name
        del m

        # Load compiled
        compiled_path = model_path.with_suffix(".mlmodelc")
        runner = CoreMLExpertGroupCompiled(
            str(compiled_path),
            compute_units="CPU_AND_NE",
            output_name=output_name,
        )

        x = np.random.randn(1, 1, 32).astype(np.float32)
        w = np.random.randn(1, 1, 2).astype(np.float32)
        out = runner(x, w)
        assert out.shape == (1, 1, 32)
