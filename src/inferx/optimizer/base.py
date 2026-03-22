"""Abstract base class for all InferX optimization strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from inferx.core.types import ModelArchitecture, OptimizedModel, OptimizationStrategy


class BaseOptimizer(ABC):
    """
    Abstract base for all optimization strategies.

    Every optimizer must implement:
      - name(): strategy identifier string
      - strategy(): OptimizationStrategy enum value
      - is_compatible(): hardware + architecture compatibility check
      - optimize(): run the optimization, save artifacts, return OptimizedModel
      - load_optimized(): load the saved artifacts for benchmarking
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for display (e.g., 'GPTQ 4-bit')."""

    @property
    @abstractmethod
    def strategy(self) -> "OptimizationStrategy":
        """OptimizationStrategy enum value."""

    @abstractmethod
    def is_compatible(self, arch: "ModelArchitecture", vram_gb: int) -> bool:
        """
        Return True if this optimizer can run for the given architecture + hardware.
        Called by StrategySelector to build the run list.
        """

    @abstractmethod
    def optimize(self, model_id: str, output_dir: Path) -> "OptimizedModel":
        """
        Run the optimization. Save any artifacts to output_dir.

        Args:
            model_id: HuggingFace model ID (or local path).
            output_dir: Directory to save optimized model artifacts.

        Returns:
            OptimizedModel descriptor (path to artifacts + metadata).

        Raises:
            OptimizationError: If optimization fails unrecoverably.
            OOMError: If GPU/CPU runs out of memory.
        """

    @abstractmethod
    def load_optimized(self, optimized: "OptimizedModel") -> Any:
        """
        Load the optimized model for benchmarking.

        Returns a (model, tokenizer) tuple compatible with benchmark suite.
        """

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
