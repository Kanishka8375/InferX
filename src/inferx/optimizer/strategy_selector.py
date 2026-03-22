"""
StrategySelector — decides which optimization strategies to run.

Rules:
  1. Start with all registered optimizers.
  2. Filter by is_compatible(arch, vram_gb).
  3. Filter out user-requested skips.
  4. Order: BnB → torch.compile → GPTQ → AWQ → ONNX
     (fastest/no-calibration first — user gets quick wins if they cancel early)
"""

from __future__ import annotations

from inferx.core.logger import get_logger
from inferx.core.types import ModelArchitecture
from inferx.optimizer.awq_optimizer import AWQOptimizer
from inferx.optimizer.base import BaseOptimizer
from inferx.optimizer.bnb_optimizer import BitsAndBytesOptimizer
from inferx.optimizer.gptq_optimizer import GPTQOptimizer
from inferx.optimizer.onnx_optimizer import ONNXOptimizer
from inferx.optimizer.torch_compile_optimizer import TorchCompileOptimizer

logger = get_logger("strategy_selector")

# Ordered list — FASTEST first
_ALL_OPTIMIZERS: list[BaseOptimizer] = [
    BitsAndBytesOptimizer(),
    TorchCompileOptimizer(),
    GPTQOptimizer(),
    AWQOptimizer(),
    ONNXOptimizer(),
]


class StrategySelector:
    """Selects compatible and user-approved optimization strategies."""

    @staticmethod
    def _get_all_optimizers() -> list[BaseOptimizer]:
        """Return the full ordered optimizer list."""
        return list(_ALL_OPTIMIZERS)

    def select(
        self,
        arch: ModelArchitecture,
        vram_gb: int,
        skip: list[str] | None = None,
    ) -> list[BaseOptimizer]:
        """
        Return ordered list of optimizers to run.

        Args:
            arch: Detected model architecture.
            vram_gb: Available VRAM in GB.
            skip: List of strategy names to skip (e.g., ['gptq', 'onnx']).

        Returns:
            List of compatible BaseOptimizer instances in execution order.
        """
        skip_set = {s.lower().replace("-", "_") for s in (skip or [])}
        selected: list[BaseOptimizer] = []

        for optimizer in _ALL_OPTIMIZERS:
            strategy_name = optimizer.strategy.value.lower()

            # Check user skip list
            if strategy_name in skip_set or optimizer.name.lower().replace(" ", "_") in skip_set:
                logger.info("⏭  Skipping %s (user requested)", optimizer.name)
                continue

            # Check compatibility
            if not optimizer.is_compatible(arch, vram_gb):
                logger.debug(
                    "⏭  Skipping %s (not compatible: arch=%s, vram=%dGB)",
                    optimizer.name, arch.value, vram_gb,
                )
                continue

            selected.append(optimizer)
            logger.info("✅ Selected strategy: %s", optimizer.name)

        if not selected:
            logger.warning(
                "No compatible optimization strategies found for arch=%s, vram=%dGB. "
                "Check installed optional dependencies.",
                arch.value, vram_gb,
            )

        return selected
