"""Tests for the report generator."""

import pytest

from inferx.reporter.reporter import Reporter


def test_reporter_generates_file(dummy_baseline_report, dummy_comparison_matrix, tmp_path):
    reporter = Reporter()
    out = reporter.generate(dummy_baseline_report, dummy_comparison_matrix, tmp_path)
    assert out.exists()
    assert out.suffix == ".md"


def test_report_contains_model_id(dummy_baseline_report, dummy_comparison_matrix, tmp_path):
    reporter = Reporter()
    out = reporter.generate(dummy_baseline_report, dummy_comparison_matrix, tmp_path)
    content = out.read_text()
    assert "microsoft/phi-2" in content


def test_report_contains_winner(dummy_baseline_report, dummy_comparison_matrix, tmp_path):
    reporter = Reporter()
    out = reporter.generate(dummy_baseline_report, dummy_comparison_matrix, tmp_path)
    content = out.read_text()
    assert "bnb_nf4" in content


def test_report_contains_quick_start(dummy_baseline_report, dummy_comparison_matrix, tmp_path):
    reporter = Reporter()
    out = reporter.generate(dummy_baseline_report, dummy_comparison_matrix, tmp_path)
    content = out.read_text()
    assert "docker compose" in content.lower() or "Docker Compose" in content


def test_report_contains_cost_estimate(dummy_baseline_report, dummy_comparison_matrix, tmp_path):
    reporter = Reporter()
    out = reporter.generate(dummy_baseline_report, dummy_comparison_matrix, tmp_path)
    content = out.read_text()
    assert "Cost" in content or "USD" in content or "$" in content


def test_report_contains_mermaid(dummy_baseline_report, dummy_comparison_matrix, tmp_path):
    reporter = Reporter()
    out = reporter.generate(dummy_baseline_report, dummy_comparison_matrix, tmp_path)
    content = out.read_text()
    assert "mermaid" in content


def test_executive_summary_shows_reduction(dummy_baseline_report, dummy_comparison_matrix, tmp_path):
    """Executive summary should mention latency/VRAM reduction percentages."""
    reporter = Reporter()
    out = reporter.generate(dummy_baseline_report, dummy_comparison_matrix, tmp_path)
    content = out.read_text()
    # Should contain a percentage
    import re
    assert re.search(r"\d+%", content) is not None
