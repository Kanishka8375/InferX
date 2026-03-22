"""Tests for quality validation (repetition/degeneration detection)."""

import pytest

from inferx.profiler.quality_validator import QualityValidator


@pytest.fixture
def validator():
    return QualityValidator()


def test_detect_repetition_positive(validator):
    repeated = "the the the the the the the the the the the the the the the "
    assert validator._detect_repetition(repeated) is True


def test_detect_repetition_negative(validator):
    normal = "Machine learning is a method of data analysis that automates model building."
    assert validator._detect_repetition(normal) is False


def test_detect_degeneration_ascii_ok(validator):
    text = "This is a perfectly normal English sentence with proper characters."
    assert validator._detect_degeneration(text) is False


def test_detect_degeneration_empty(validator):
    assert validator._detect_degeneration("") is True


def test_detect_degeneration_non_ascii(validator):
    # Mostly non-ASCII text
    text = "日本語テキスト。これはテストです。機械学習とは何ですか？" * 5
    assert validator._detect_degeneration(text) is True


def test_validate_with_mock_model(mock_model, mock_tokenizer):
    """Full validation run with mocked model — verifies no crash."""
    import torch
    from inferx.core.types import ModelArchitecture

    mock_model.generate.return_value = torch.zeros(1, 40, dtype=torch.long)
    mock_tokenizer.decode.return_value = "This is a good quality response about machine learning."

    validator = QualityValidator()
    report = validator.validate(
        model=mock_model,
        tokenizer=mock_tokenizer,
        arch=ModelArchitecture.CAUSAL_LM,
        max_new_tokens=8,
    )

    assert report is not None
    assert len(report.results) == 3  # 3 sanity prompts
