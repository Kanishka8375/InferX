"""Tests for core Pydantic types and models."""

import json
from pathlib import Path

import pytest

from inferx.core.types import (
    BaselineReport,
    CheckStatus,
    DeploymentProfile,
    ModelArchitecture,
    OptimizationStrategy,
    PreflightReport,
    Check,
    QualityIssue,
    QualityReport,
    QualityResult,
)


def test_model_architecture_enum():
    assert ModelArchitecture("causal_lm") == ModelArchitecture.CAUSAL_LM
    assert ModelArchitecture("seq2seq") == ModelArchitecture.SEQ2SEQ
    assert ModelArchitecture("encoder_only") == ModelArchitecture.ENCODER_ONLY


def test_deployment_profile_enum():
    assert DeploymentProfile("interactive") == DeploymentProfile.INTERACTIVE
    assert DeploymentProfile("batch") == DeploymentProfile.BATCH


def test_preflight_report_has_blockers():
    report = PreflightReport(checks=[
        Check(name="Python", status=CheckStatus.PASS, message="ok"),
        Check(name="CUDA", status=CheckStatus.FAIL, message="not found"),
    ])
    assert report.has_blockers is True
    assert report.has_warnings is False


def test_preflight_report_has_warnings():
    report = PreflightReport(checks=[
        Check(name="Python", status=CheckStatus.PASS, message="ok"),
        Check(name="CUDA", status=CheckStatus.WARN, message="optional"),
    ])
    assert report.has_blockers is False
    assert report.has_warnings is True


def test_quality_report_passed():
    report = QualityReport(
        results=[QualityResult(prompt="test", output="good output", issues=[])],
        passed=True,
    )
    assert report.passed is True
    assert report.num_issues == 0


def test_quality_report_fails_with_issues():
    report = QualityReport(
        results=[QualityResult(prompt="test", output="bad bad bad bad bad bad bad bad bad bad", issues=[QualityIssue.REPETITION])],
        passed=False,
        num_issues=1,
    )
    assert report.passed is False


def test_baseline_report_save_load(tmp_path, dummy_baseline_report):
    """BaselineReport round-trips through JSON correctly."""
    path = tmp_path / "baseline.json"
    dummy_baseline_report.save(path)

    loaded = BaselineReport.load(path)
    assert loaded.model_info.model_id == dummy_baseline_report.model_info.model_id
    assert loaded.memory.vram_peak_gb == dummy_baseline_report.memory.vram_peak_gb
    assert loaded.latency.medium_prompt.p95_ms == dummy_baseline_report.latency.medium_prompt.p95_ms
