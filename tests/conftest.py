"""
Shared test fixtures for InferX test suite.

GPU strategy:
  - All tests that touch CUDA are mocked (safe for CI with no GPU)
  - Real GPU tests are marked @pytest.mark.gpu and run locally only
  - Tiny test models (~500KB) are used for fast unit tests
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from inferx.core.config import InferXConfig, set_config
from inferx.core.types import (
    AccuracyReport,
    BaselineReport,
    ComparisonMatrix,
    DeploymentConfig,
    DeploymentProfile,
    LatencyReport,
    LatencyStats,
    MemoryReport,
    ModelArchitecture,
    ModelInfo,
    NormalizedMetrics,
    OptimizationStrategy,
    OptimizedModel,
    QualityReport,
    QualityResult,
    RankedVariant,
    ThroughputReport,
    ThroughputResult,
    VariantResult,
)


# ── Config fixture ────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def test_config(tmp_path):
    """Use a test config with tmp output dir for every test."""
    cfg = InferXConfig(
        vram_limit_gb=12,
        device="cpu",
        output_dir=tmp_path,
        benchmark_runs=3,
        warmup_runs=1,
        benchmark_batch_sizes=[1],
        max_new_tokens=8,
        accuracy_sample_limit=5,
    )
    set_config(cfg)
    return cfg


# ── Tiny model fixtures (no GPU, fast) ────────────────────────────────────────

@pytest.fixture
def tiny_model_id() -> str:
    """HF model ID for a tiny test model (~500KB). Used in CI-safe tests."""
    return "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture
def mock_tokenizer():
    """Mock tokenizer that returns predictable tensors."""
    import torch

    tok = MagicMock()
    tok.eos_token_id = 2
    tok.pad_token = "</s>"
    tok.pad_token_id = 2
    tok.encode.return_value = [1, 2, 3, 4, 5]
    tok.decode.return_value = "Mock generated text output for testing purposes."

    def tokenize(text, *args, **kwargs):
        result = MagicMock()
        result.__getitem__ = lambda self, key: torch.zeros(1, 32, dtype=torch.long) if key == "input_ids" else torch.ones(1, 32, dtype=torch.long)
        result.items.return_value = [("input_ids", torch.zeros(1, 32, dtype=torch.long))]
        return result

    tok.side_effect = None
    tok.__call__ = tokenize
    return tok


@pytest.fixture
def mock_model():
    """Mock model that returns plausible generate() output."""
    import torch

    model = MagicMock()
    model.device = torch.device("cpu")
    model.parameters.return_value = iter([torch.zeros(1)])
    model.generate.return_value = torch.zeros(1, 40, dtype=torch.long)
    model.num_parameters.return_value = 1_000_000

    # Make model.parameters() work for device detection (torch.zeros already on cpu)
    def fake_params():
        yield torch.zeros(1)

    model.parameters.side_effect = fake_params
    return model


# ── Benchmark data fixtures ───────────────────────────────────────────────────

@pytest.fixture
def dummy_latency_stats() -> LatencyStats:
    return LatencyStats(
        mean_ms=50.0, median_ms=48.0, p50_ms=48.0,
        p95_ms=65.0, p99_ms=80.0, std_ms=8.0,
        min_ms=35.0, max_ms=90.0, num_runs=50,
        time_to_first_token_ms=12.0,
    )


@pytest.fixture
def dummy_latency_report(dummy_latency_stats) -> LatencyReport:
    return LatencyReport(
        short_prompt=dummy_latency_stats,
        medium_prompt=dummy_latency_stats,
        long_prompt=dummy_latency_stats,
    )


@pytest.fixture
def dummy_memory_report() -> MemoryReport:
    return MemoryReport(
        vram_used_gb=4.0,
        vram_peak_gb=4.5,
        model_size_gb=3.8,
        parameter_count=2_700_000_000,
        dtype="float16",
    )


@pytest.fixture
def dummy_throughput_report() -> ThroughputReport:
    return ThroughputReport(
        results=[ThroughputResult(batch_size=1, tokens_per_second=45.0, total_time_s=2.1, total_tokens=96)],
        optimal_batch_size=1,
        peak_tokens_per_second=45.0,
    )


@pytest.fixture
def dummy_accuracy_report() -> AccuracyReport:
    return AccuracyReport(
        benchmark="hellaswag",
        metric_name="acc_norm",
        score=0.563,
        num_samples=200,
    )


@pytest.fixture
def dummy_quality_report() -> QualityReport:
    return QualityReport(
        results=[QualityResult(prompt="Test prompt", output="Test output", issues=[])],
        passed=True,
    )


@pytest.fixture
def dummy_model_info() -> ModelInfo:
    return ModelInfo(
        model_id="microsoft/phi-2",
        architecture=ModelArchitecture.CAUSAL_LM,
        parameter_count=2_700_000_000,
        dtype="float16",
    )


@pytest.fixture
def dummy_baseline_report(
    dummy_model_info,
    dummy_memory_report,
    dummy_latency_report,
    dummy_throughput_report,
    dummy_accuracy_report,
    dummy_quality_report,
) -> BaselineReport:
    return BaselineReport(
        model_info=dummy_model_info,
        memory=dummy_memory_report,
        latency=dummy_latency_report,
        throughput=dummy_throughput_report,
        accuracy=dummy_accuracy_report,
        quality=dummy_quality_report,
    )


@pytest.fixture
def dummy_variant_result(
    dummy_memory_report,
    dummy_latency_report,
    dummy_throughput_report,
    dummy_accuracy_report,
    dummy_quality_report,
) -> VariantResult:
    return VariantResult(
        strategy=OptimizationStrategy.BNB_NF4,
        optimized_model=OptimizedModel(strategy=OptimizationStrategy.BNB_NF4, model_id="microsoft/phi-2"),
        memory=dummy_memory_report,
        latency=dummy_latency_report,
        throughput=dummy_throughput_report,
        accuracy=dummy_accuracy_report,
        quality=dummy_quality_report,
    )


@pytest.fixture
def dummy_comparison_matrix(dummy_variant_result) -> ComparisonMatrix:
    variant = RankedVariant(
        rank=1,
        strategy=OptimizationStrategy.BNB_NF4,
        result=dummy_variant_result,
        normalized=NormalizedMetrics(latency=0.8, throughput=0.7, memory=0.9, accuracy=0.6, composite_score=0.76),
        composite_score=0.76,
        is_winner=True,
    )
    return ComparisonMatrix(
        model_id="microsoft/phi-2",
        profile=DeploymentProfile.INTERACTIVE,
        variants=[variant],
        winner=variant,
    )


@pytest.fixture
def dummy_deploy_config() -> DeploymentConfig:
    return DeploymentConfig(
        model_id="microsoft/phi-2",
        strategy=OptimizationStrategy.BNB_NF4,
        image_name="inferx/phi-2",
        image_tag="bnb_nf4",
    )
