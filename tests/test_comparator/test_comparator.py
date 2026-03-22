"""Tests for the Comparator module."""

import pytest

from inferx.comparator.comparator import Comparator
from inferx.core.types import DeploymentProfile, OptimizationStrategy


def test_compare_single_variant(dummy_variant_result, tmp_path):
    """Comparator works with a single variant — it becomes the winner."""
    comparator = Comparator()
    matrix = comparator.compare(
        model_id="microsoft/phi-2",
        results=[dummy_variant_result],
        profile=DeploymentProfile.INTERACTIVE,
        output_dir=tmp_path,
    )

    assert matrix.winner is not None
    assert matrix.winner.rank == 1
    assert matrix.winner.is_winner is True
    assert len(matrix.variants) == 1


def test_compare_saves_matrix(dummy_variant_result, tmp_path):
    comparator = Comparator()
    comparator.compare(
        model_id="microsoft/phi-2",
        results=[dummy_variant_result],
        output_dir=tmp_path,
    )
    assert (tmp_path / "comparison_matrix.json").exists()


def test_compare_excludes_failed_from_top(dummy_variant_result, tmp_path):
    """Failed variants should be ranked last."""
    from inferx.core.types import VariantResult, OptimizedModel

    failed = VariantResult(
        strategy=OptimizationStrategy.GPTQ,
        optimized_model=OptimizedModel(strategy=OptimizationStrategy.GPTQ),
        memory=dummy_variant_result.memory,
        latency=dummy_variant_result.latency,
        throughput=dummy_variant_result.throughput,
        accuracy=dummy_variant_result.accuracy,
        quality=dummy_variant_result.quality,
        error="OOM error",
        skipped=True,
        skip_reason="OOM",
    )

    comparator = Comparator()
    matrix = comparator.compare(
        model_id="test",
        results=[dummy_variant_result, failed],
        output_dir=tmp_path,
    )

    # Winner should be the successful variant
    assert matrix.winner.strategy == OptimizationStrategy.BNB_NF4
    # Failed variant should be ranked last
    assert matrix.variants[-1].result.error is not None


def test_comparison_matrix_round_trip(dummy_comparison_matrix, tmp_path):
    """ComparisonMatrix serializes and deserializes correctly."""
    from inferx.core.types import ComparisonMatrix

    path = tmp_path / "matrix.json"
    dummy_comparison_matrix.save(path)

    loaded = ComparisonMatrix.load(path)
    assert loaded.model_id == dummy_comparison_matrix.model_id
    assert loaded.winner.strategy == dummy_comparison_matrix.winner.strategy
