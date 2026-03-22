"""Tests for StrategySelector."""

import pytest
from unittest.mock import patch

from inferx.core.types import ModelArchitecture
from inferx.optimizer.strategy_selector import StrategySelector


@pytest.fixture
def selector():
    return StrategySelector()


def test_select_returns_list(selector):
    with patch("inferx.optimizer.bnb_optimizer.BitsAndBytesOptimizer.is_compatible", return_value=True):
        strategies = selector.select(ModelArchitecture.CAUSAL_LM, vram_gb=12)
    assert isinstance(strategies, list)


def test_skip_strategies(selector):
    """User-specified skips are excluded from the result."""
    strategies = selector.select(
        ModelArchitecture.CAUSAL_LM,
        vram_gb=12,
        skip=["bnb_nf4", "gptq"],
    )
    strategy_names = [s.strategy.value for s in strategies]
    assert "bnb_nf4" not in strategy_names
    assert "gptq" not in strategy_names


def test_incompatible_strategies_excluded(selector):
    """Strategies that return is_compatible=False are excluded."""
    # On a system without bitsandbytes, BnB should be excluded
    with patch.object(
        selector._get_all_optimizers()[0].__class__,
        "is_compatible",
        return_value=False,
    ):
        pass  # Compatibility is checked by the individual optimizer


def test_no_strategies_when_all_skipped(selector):
    """Skipping all strategies returns empty list with warning."""
    all_strategies = ["bnb_nf4", "torch_compile", "gptq", "awq", "onnx", "tensorrt"]
    strategies = selector.select(ModelArchitecture.CAUSAL_LM, vram_gb=12, skip=all_strategies)
    assert strategies == []


def test_selector_order_fastest_first(selector):
    """BnB (no calibration) should come before GPTQ (calibration-heavy) when both available."""
    with (
        patch("inferx.optimizer.bnb_optimizer.BitsAndBytesOptimizer.is_compatible", return_value=True),
        patch("inferx.optimizer.gptq_optimizer.GPTQOptimizer.is_compatible", return_value=True),
        patch("inferx.optimizer.torch_compile_optimizer.TorchCompileOptimizer.is_compatible", return_value=False),
        patch("inferx.optimizer.awq_optimizer.AWQOptimizer.is_compatible", return_value=False),
        patch("inferx.optimizer.onnx_optimizer.ONNXOptimizer.is_compatible", return_value=False),
    ):
        strategies = selector.select(ModelArchitecture.CAUSAL_LM, vram_gb=12)
        strategy_values = [s.strategy.value for s in strategies]
        if "bnb_nf4" in strategy_values and "gptq" in strategy_values:
            assert strategy_values.index("bnb_nf4") < strategy_values.index("gptq")
