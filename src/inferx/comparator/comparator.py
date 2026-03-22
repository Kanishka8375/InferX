"""
Comparator — Stage 3 of the InferX pipeline.
Normalizes metrics, ranks optimization variants, and selects the winner.
"""

from __future__ import annotations

from pathlib import Path

from rich.table import Table

from inferx.core.logger import console, get_logger
from inferx.core.types import (
    BaselineReport,
    ComparisonMatrix,
    DeploymentProfile,
    NormalizedMetrics,
    RankedVariant,
    VariantResult,
)
from inferx.comparator.metrics import DeploymentScorer, MetricsNormalizer

logger = get_logger("comparator")


class Comparator:
    """Builds the comparison matrix and selects the recommended optimization."""

    def __init__(self) -> None:
        self.normalizer = MetricsNormalizer()
        self.scorer = DeploymentScorer()

    def compare(
        self,
        model_id: str,
        results: list[VariantResult],
        profile: DeploymentProfile = DeploymentProfile.INTERACTIVE,
        output_dir: Path | None = None,
    ) -> ComparisonMatrix:
        """
        Rank all variants and produce a ComparisonMatrix.

        Args:
            model_id: HuggingFace model ID.
            results: List of VariantResult from OptimizerEngine.
            profile: Deployment profile for scoring weights.
            output_dir: Where to save comparison_matrix.json.

        Returns:
            ComparisonMatrix with ranked variants and winner.
        """
        console.print(f"\n[stage]━━ Stage 3: Comparison Engine ━━[/stage]\n")

        # Normalize metrics across all variants
        normalized_dicts = self.normalizer.normalize(results)

        # Score each variant
        ranked: list[RankedVariant] = []
        for i, (result, norm_dict) in enumerate(zip(results, normalized_dicts)):
            composite = self.scorer.score(norm_dict, profile)
            norm_metrics = NormalizedMetrics(
                latency=norm_dict["latency"],
                throughput=norm_dict["throughput"],
                memory=norm_dict["memory"],
                accuracy=norm_dict["accuracy"],
                composite_score=composite,
            )
            ranked.append(
                RankedVariant(
                    rank=0,       # assigned after sorting
                    strategy=result.strategy,
                    result=result,
                    normalized=norm_metrics,
                    composite_score=composite,
                )
            )

        # Sort by composite score (descending) — failed variants go last
        ranked.sort(key=lambda v: -v.composite_score if not v.result.error else float("inf"))

        # Assign ranks and mark winner
        for i, variant in enumerate(ranked):
            variant.rank = i + 1
        if ranked:
            ranked[0].is_winner = True

        winner = ranked[0]
        matrix = ComparisonMatrix(
            model_id=model_id,
            profile=profile,
            variants=ranked,
            winner=winner,
        )

        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            out_path = output_dir / "comparison_matrix.json"
            matrix.save(out_path)
            logger.info("Comparison matrix saved → %s", out_path)

        self._print_comparison_table(matrix)
        return matrix

    def _print_comparison_table(self, matrix: ComparisonMatrix) -> None:
        """Print a Rich comparison table to the terminal."""
        table = Table(
            title=f"Optimization Comparison — {matrix.model_id} [{matrix.profile.value}]",
            title_style="bold blue",
        )
        table.add_column("#", style="dim", width=3)
        table.add_column("Strategy", style="cyan", min_width=22)
        table.add_column("VRAM (GB)", justify="right")
        table.add_column("Latency p95", justify="right")
        table.add_column("Throughput", justify="right")
        table.add_column("Accuracy", justify="right")
        table.add_column("Score", justify="right", style="bold")
        table.add_column("Status")

        for v in matrix.variants:
            r = v.result
            if r.error:
                table.add_row(
                    str(v.rank), v.strategy.value, "—", "—", "—", "—", "—",
                    f"[red]✗ FAILED[/red]",
                )
            else:
                winner_mark = " 🏆" if v.is_winner else ""
                quality_warn = " ⚠️" if not r.quality.passed else ""
                table.add_row(
                    str(v.rank),
                    f"{v.strategy.value}{winner_mark}",
                    f"{r.memory.vram_peak_gb:.2f}",
                    f"{r.latency.medium_prompt.p95_ms:.1f}ms",
                    f"{r.throughput.peak_tokens_per_second:.1f} tok/s",
                    f"{r.accuracy.score:.3f}{quality_warn}",
                    f"{v.composite_score:.3f}",
                    "[green]✓[/green]" if r.quality.passed else "[yellow]⚠️ quality[/yellow]",
                )

        console.print(table)
        console.print(
            f"\n[bold green]Winner:[/bold green] [cyan]{matrix.winner.strategy.value}[/cyan] "
            f"(score={matrix.winner.composite_score:.3f}, profile={matrix.profile.value})\n"
        )
