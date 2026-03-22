"""
Profiler orchestrator — Stage 1 of the InferX pipeline.
Coordinates all sub-benchmarks and produces a BaselineReport.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from inferx.core.config import get_config
from inferx.core.logger import console, get_logger
from inferx.core.types import BaselineReport, ModelArchitecture, ModelInfo
from inferx.profiler.accuracy_benchmark import AccuracyBenchmark
from inferx.profiler.architecture_detector import ArchitectureDetector
from inferx.profiler.latency_benchmark import LatencyBenchmark
from inferx.profiler.memory_profiler import MemoryProfiler
from inferx.profiler.model_loader import ModelLoader
from inferx.profiler.quality_validator import QualityValidator
from inferx.profiler.throughput_benchmark import ThroughputBenchmark

logger = get_logger("profiler")


class Profiler:
    """
    Stage 1: Profile a HuggingFace model.

    Runs all sub-benchmarks sequentially (VRAM constraint prevents parallelism)
    and returns a BaselineReport.
    """

    def __init__(self) -> None:
        self.loader = ModelLoader()
        self.arch_detector = ArchitectureDetector()
        self.memory_profiler = MemoryProfiler()
        self.latency_bench = LatencyBenchmark()
        self.throughput_bench = ThroughputBenchmark()
        self.accuracy_bench = AccuracyBenchmark()
        self.quality_validator = QualityValidator()

    def run(
        self,
        model_id: str,
        arch_override: Optional[ModelArchitecture] = None,
        output_dir: Optional[Path] = None,
    ) -> BaselineReport:
        """
        Profile model and return BaselineReport.

        Args:
            model_id: HuggingFace model identifier.
            arch_override: Force a specific architecture (skips auto-detection).
            output_dir: Where to save baseline_report.json. None = don't save.

        Returns:
            BaselineReport with all benchmark results.
        """
        cfg = get_config()

        console.print(f"\n[stage]━━ Stage 1: Profiling {model_id} ━━[/stage]\n")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TimeElapsedColumn(),
            console=console,
            transient=False,
        ) as progress:
            # ── Load model ───────────────────────────────────────────────────
            task = progress.add_task("[cyan]Loading model...", total=None)
            loaded = self.loader.load(model_id)
            progress.update(task, description="[green]✅ Model loaded")

            # ── Detect architecture ──────────────────────────────────────────
            task2 = progress.add_task("[cyan]Detecting architecture...", total=None)
            arch = arch_override or self.arch_detector.detect(loaded.config)
            progress.update(task2, description=f"[green]✅ Architecture: {arch.value}")

            # ── Memory profile ───────────────────────────────────────────────
            task3 = progress.add_task("[cyan]Profiling memory...", total=None)
            memory = self.memory_profiler.profile(loaded.model, loaded.tokenizer, model_id)
            progress.update(task3, description=f"[green]✅ VRAM: {memory.vram_peak_gb:.2f}GB")

            # ── Latency benchmark ────────────────────────────────────────────
            task4 = progress.add_task("[cyan]Benchmarking latency...", total=None)
            latency = self.latency_bench.run(loaded.model, loaded.tokenizer)
            progress.update(task4, description=f"[green]✅ Latency p95: {latency.p95_ms:.1f}ms")

            # ── Throughput benchmark ─────────────────────────────────────────
            task5 = progress.add_task("[cyan]Benchmarking throughput...", total=None)
            throughput = self.throughput_bench.run(loaded.model, loaded.tokenizer)
            progress.update(task5, description=f"[green]✅ Peak throughput: {throughput.peak_tokens_per_second:.1f} tok/s")

            # ── Accuracy benchmark ───────────────────────────────────────────
            task6 = progress.add_task("[cyan]Running accuracy benchmark...", total=None)
            accuracy = self.accuracy_bench.run(loaded.model, loaded.tokenizer, arch, model_id)
            score_str = f"{accuracy.score:.3f}" if not accuracy.error else "skipped"
            progress.update(task6, description=f"[green]✅ Accuracy ({accuracy.benchmark}): {score_str}")

            # ── Quality validation ───────────────────────────────────────────
            task7 = progress.add_task("[cyan]Validating output quality...", total=None)
            quality = self.quality_validator.validate(loaded.model, loaded.tokenizer, arch)
            status = "✅" if quality.passed else "⚠️ "
            progress.update(task7, description=f"[green]{status} Quality: {'PASS' if quality.passed else 'WARN'}")

        # ── Build report ─────────────────────────────────────────────────────
        model_info = ModelInfo(
            model_id=model_id,
            architecture=arch,
            parameter_count=memory.parameter_count,
            dtype=memory.dtype,
            config=loaded.config,
        )

        report = BaselineReport(
            model_info=model_info,
            memory=memory,
            latency=latency,
            throughput=throughput,
            accuracy=accuracy,
            quality=quality,
        )

        # ── Save report ──────────────────────────────────────────────────────
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            out_path = output_dir / "baseline_report.json"
            report.save(out_path)
            logger.info("Baseline report saved → %s", out_path)

        self._print_summary(report)

        return report

    def _print_summary(self, report: BaselineReport) -> None:
        """Print a Rich table summary of the baseline report."""
        from rich.table import Table

        table = Table(title=f"Baseline Profile — {report.model_info.model_id}", title_style="bold blue")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="bold")

        table.add_row("Architecture", report.model_info.architecture.value)
        table.add_row("Parameters", f"{report.model_info.parameter_count / 1e9:.2f}B")
        table.add_row("dtype", report.model_info.dtype)
        table.add_row("VRAM Peak", f"{report.memory.vram_peak_gb:.2f} GB")
        table.add_row("Model Size (disk)", f"{report.memory.model_size_gb:.2f} GB")
        table.add_row("Latency p50 (medium)", f"{report.latency.medium_prompt.p50_ms:.1f} ms")
        table.add_row("Latency p95 (medium)", f"{report.latency.medium_prompt.p95_ms:.1f} ms")
        table.add_row("Throughput (peak)", f"{report.throughput.peak_tokens_per_second:.1f} tok/s")
        table.add_row("Accuracy", f"{report.accuracy.score:.3f} ({report.accuracy.benchmark})")
        table.add_row("Quality Check", "✅ PASS" if report.quality.passed else f"⚠️  {report.quality.num_issues} issues")

        console.print(table)
        console.print()
