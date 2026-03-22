"""
OptimizerEngine — orchestrates all optimization strategies sequentially.

Critical design choices:
  - Sequential only (12GB VRAM — cannot run multiple optimizations in parallel)
  - VRAMGuard between each run (Addendum CF16)
  - Error isolation: if one strategy fails, continue to the next
  - Standardized benchmark suite run on every variant for fair comparison
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from inferx.core.config import get_config
from inferx.core.exceptions import OptimizationError
from inferx.core.logger import console, get_logger
from inferx.core.types import (
    ModelArchitecture,
    OptimizationStrategy,
    OptimizedModel,
    VariantResult,
)
from inferx.optimizer.base import BaseOptimizer
from inferx.optimizer.vram_guard import VRAMGuard
from inferx.profiler.accuracy_benchmark import AccuracyBenchmark
from inferx.profiler.latency_benchmark import LatencyBenchmark
from inferx.profiler.memory_profiler import MemoryProfiler
from inferx.profiler.quality_validator import QualityValidator
from inferx.profiler.throughput_benchmark import ThroughputBenchmark

logger = get_logger("optimizer_engine")


class OptimizerEngine:
    """
    Runs all selected optimization strategies sequentially and benchmarks each.

    VRAM is cleared between runs. Errors are caught and logged; the pipeline
    continues to the next strategy.
    """

    def __init__(self) -> None:
        self.latency_bench = LatencyBenchmark()
        self.throughput_bench = ThroughputBenchmark()
        self.memory_profiler = MemoryProfiler()
        self.accuracy_bench = AccuracyBenchmark()
        self.quality_validator = QualityValidator()

    def run(
        self,
        model_id: str,
        strategies: list[BaseOptimizer],
        arch: ModelArchitecture,
        output_dir: Path,
        on_result: Callable[[VariantResult], None] | None = None,
    ) -> list[VariantResult]:
        """
        Run all strategies and return VariantResult list.

        Args:
            model_id: HuggingFace model ID.
            strategies: Ordered list from StrategySelector.
            arch: Detected model architecture.
            output_dir: Root output directory. Each strategy gets a subdirectory.
            on_result: Optional callback called after each strategy completes.

        Returns:
            List of VariantResult (one per strategy, including failed ones).
        """
        cfg = get_config()
        results: list[VariantResult] = []

        console.print(f"\n[stage]━━ Stage 2: Optimization Engine ━━[/stage]")
        console.print(f"[dim]Running {len(strategies)} strategies sequentially...[/dim]\n")

        for i, optimizer in enumerate(strategies):
            console.print(
                f"[cyan]▶ [{i + 1}/{len(strategies)}] {optimizer.name}[/cyan]"
            )

            strategy_dir = output_dir / optimizer.strategy.value
            strategy_dir.mkdir(parents=True, exist_ok=True)

            with VRAMGuard() as guard:
                result = self._run_single(optimizer, model_id, arch, strategy_dir, cfg)

            results.append(result)

            if result.error:
                console.print(f"  [red]✗ {optimizer.name} failed: {result.error}[/red]")
            else:
                console.print(
                    f"  [green]✓ {optimizer.name} → "
                    f"p95={result.latency.p95_ms:.1f}ms, "
                    f"VRAM={result.memory.vram_peak_gb:.2f}GB, "
                    f"acc={result.accuracy.score:.3f}[/green]"
                )

            if on_result:
                on_result(result)

        return results

    def _run_single(
        self,
        optimizer: BaseOptimizer,
        model_id: str,
        arch: ModelArchitecture,
        strategy_dir: Path,
        cfg,
    ) -> VariantResult:
        """Run a single optimizer and benchmark. Catches all errors."""

        # ── Optimize ─────────────────────────────────────────────────────────
        try:
            optimized_model: OptimizedModel = optimizer.optimize(model_id, strategy_dir)
        except Exception as e:
            logger.error("Optimization failed for %s: %s", optimizer.name, e, exc_info=True)
            return self._failed_result(optimizer.strategy, str(e))

        # ── Load optimized model ─────────────────────────────────────────────
        try:
            model, tokenizer = optimizer.load_optimized(optimized_model)
        except Exception as e:
            logger.error("Load failed for %s: %s", optimizer.name, e, exc_info=True)
            return self._failed_result(optimizer.strategy, f"Load failed: {e}")

        # ── Benchmark ────────────────────────────────────────────────────────
        try:
            memory = self.memory_profiler.profile(model, tokenizer, model_id)
            latency = self.latency_bench.run(model, tokenizer)
            throughput = self.throughput_bench.run(model, tokenizer)
            accuracy = self.accuracy_bench.run(model, tokenizer, arch, model_id)
            quality = self.quality_validator.validate(model, tokenizer, arch, cfg.max_new_tokens)
        except Exception as e:
            logger.error("Benchmark failed for %s: %s", optimizer.name, e, exc_info=True)
            return self._failed_result(optimizer.strategy, f"Benchmark failed: {e}")

        # ── Explicit cleanup ─────────────────────────────────────────────────
        del model
        del tokenizer

        return VariantResult(
            strategy=optimizer.strategy,
            optimized_model=optimized_model,
            memory=memory,
            latency=latency,
            throughput=throughput,
            accuracy=accuracy,
            quality=quality,
        )

    def _failed_result(self, strategy: OptimizationStrategy, error: str) -> VariantResult:
        """Build a placeholder VariantResult for a failed optimization."""
        from inferx.core.types import (
            AccuracyReport,
            LatencyReport,
            LatencyStats,
            MemoryReport,
            QualityReport,
            ThroughputReport,
            ThroughputResult,
        )

        dummy_stats = LatencyStats(
            mean_ms=0, median_ms=0, p50_ms=0, p95_ms=0, p99_ms=0,
            std_ms=0, min_ms=0, max_ms=0, num_runs=0,
        )
        return VariantResult(
            strategy=strategy,
            optimized_model=OptimizedModel(strategy=strategy, notes=error),
            memory=MemoryReport(vram_used_gb=0, vram_peak_gb=0, model_size_gb=0, parameter_count=0, dtype="n/a"),
            latency=LatencyReport(short_prompt=dummy_stats, medium_prompt=dummy_stats, long_prompt=dummy_stats),
            throughput=ThroughputReport(results=[ThroughputResult(batch_size=1, tokens_per_second=0, total_time_s=0, total_tokens=0)], optimal_batch_size=1, peak_tokens_per_second=0),
            accuracy=AccuracyReport(benchmark="n/a", metric_name="acc", score=0, num_samples=0, error=error),
            quality=QualityReport(results=[], passed=False),
            error=error,
            skipped=True,
            skip_reason=error,
        )
