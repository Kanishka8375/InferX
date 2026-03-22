"""Tests for metric normalization and deployment scoring."""

import pytest

from inferx.comparator.metrics import DEPLOYMENT_PROFILES, DeploymentScorer, MetricsNormalizer
from inferx.core.types import DeploymentProfile, OptimizationStrategy


def test_profile_weights_sum_to_one():
    """All deployment profiles must have weights summing to 1.0."""
    for profile, weights in DEPLOYMENT_PROFILES.items():
        total = sum(weights.values())
        assert abs(total - 1.0) < 1e-9, f"Profile {profile} weights sum to {total}"


def test_normalize_two_variants(dummy_variant_result):
    """Normalization should give 1.0 to better and 0.0 to worse variant."""
    from inferx.core.types import MemoryReport, OptimizationStrategy, VariantResult, OptimizedModel

    # Create a worse variant with higher latency and VRAM
    import copy
    worse = copy.deepcopy(dummy_variant_result)
    worse.strategy = OptimizationStrategy.GPTQ
    worse.optimized_model = OptimizedModel(strategy=OptimizationStrategy.GPTQ, model_id="test")
    worse.memory.vram_peak_gb = 10.0  # much higher VRAM
    worse.latency.medium_prompt.p95_ms = 200.0  # much higher latency

    results = [dummy_variant_result, worse]
    normalizer = MetricsNormalizer()
    normalized = normalizer.normalize(results)

    assert len(normalized) == 2
    # dummy_variant_result has lower VRAM (better) → higher normalized memory
    assert normalized[0]["memory"] > normalized[1]["memory"]
    # dummy_variant_result has lower latency (better) → higher normalized latency
    assert normalized[0]["latency"] > normalized[1]["latency"]


def test_normalize_identical_variants_returns_ones(dummy_variant_result):
    """When all variants are identical, normalization returns 1.0 for all."""
    results = [dummy_variant_result, dummy_variant_result]
    normalizer = MetricsNormalizer()
    normalized = normalizer.normalize(results)

    for norm in normalized:
        assert norm["latency"] == 1.0
        assert norm["memory"] == 1.0


def test_scorer_interactive_profile():
    scorer = DeploymentScorer()
    perfect = {"latency": 1.0, "throughput": 1.0, "memory": 1.0, "accuracy": 1.0}
    score = scorer.score(perfect, DeploymentProfile.INTERACTIVE)
    assert abs(score - 1.0) < 1e-9


def test_scorer_zero_scores():
    scorer = DeploymentScorer()
    worst = {"latency": 0.0, "throughput": 0.0, "memory": 0.0, "accuracy": 0.0}
    score = scorer.score(worst, DeploymentProfile.INTERACTIVE)
    assert score == 0.0


def test_scorer_quality_first_weights_accuracy():
    """Quality-first profile should score accuracy-dominant variants highest."""
    scorer = DeploymentScorer()

    high_accuracy = {"latency": 0.3, "throughput": 0.3, "memory": 0.3, "accuracy": 1.0}
    high_speed = {"latency": 1.0, "throughput": 1.0, "memory": 1.0, "accuracy": 0.1}

    score_acc = scorer.score(high_accuracy, DeploymentProfile.QUALITY_FIRST)
    score_speed = scorer.score(high_speed, DeploymentProfile.QUALITY_FIRST)

    assert score_acc > score_speed
