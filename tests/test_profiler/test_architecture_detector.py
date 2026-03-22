"""Tests for architecture detection from HF config."""

import pytest

from inferx.core.types import ModelArchitecture
from inferx.profiler.architecture_detector import ArchitectureDetector


@pytest.fixture
def detector():
    return ArchitectureDetector()


def test_detects_causal_lm_from_architectures(detector):
    config = {"architectures": ["LlamaForCausalLM"]}
    assert detector.detect(config) == ModelArchitecture.CAUSAL_LM


def test_detects_mistral(detector):
    config = {"architectures": ["MistralForCausalLM"]}
    assert detector.detect(config) == ModelArchitecture.CAUSAL_LM


def test_detects_phi(detector):
    config = {"architectures": ["PhiForCausalLM"]}
    assert detector.detect(config) == ModelArchitecture.CAUSAL_LM


def test_detects_seq2seq_t5(detector):
    config = {"architectures": ["T5ForConditionalGeneration"]}
    assert detector.detect(config) == ModelArchitecture.SEQ2SEQ


def test_detects_encoder_bert(detector):
    config = {"architectures": ["BertForMaskedLM"]}
    assert detector.detect(config) == ModelArchitecture.ENCODER_ONLY


def test_fallback_to_model_type(detector):
    config = {"model_type": "llama"}
    assert detector.detect(config) == ModelArchitecture.CAUSAL_LM


def test_fallback_gpt_model_type(detector):
    config = {"model_type": "gpt2"}
    assert detector.detect(config) == ModelArchitecture.CAUSAL_LM


def test_fallback_bert_model_type(detector):
    config = {"model_type": "bert"}
    assert detector.detect(config) == ModelArchitecture.ENCODER_ONLY


def test_unknown_architecture_defaults_to_causal(detector):
    """Unknown architectures default to CAUSAL_LM with a warning."""
    config = {"architectures": ["CompletelyNewModelForCausalLM"]}
    # Should not raise, should return CAUSAL_LM as fallback
    result = detector.detect(config)
    assert result == ModelArchitecture.CAUSAL_LM


def test_empty_config(detector):
    """Empty config should not crash."""
    result = detector.detect({})
    assert result == ModelArchitecture.CAUSAL_LM


def test_multimodal_detection(detector):
    config = {"architectures": ["LlavaForConditionalGeneration"]}
    assert detector.detect(config) == ModelArchitecture.MULTIMODAL
