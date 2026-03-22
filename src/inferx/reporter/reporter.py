"""
Reporter — Stage 7 (final stage) of the InferX pipeline.
Generates a comprehensive Markdown deployment report from all pipeline data.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader

from inferx.comparator.cost_estimator import CloudCostEstimator
from inferx.core.logger import console, get_logger
from inferx.core.types import BaselineReport, ComparisonMatrix, DeploymentProfile

logger = get_logger("reporter")

_TEMPLATES_DIR = Path(__file__).parent / "templates"

_WINNER_ANALYSIS: dict[str, str] = {
    "bnb_nf4": (
        "BitsAndBytes NF4 requires no calibration data and loads directly in 4-bit, "
        "making it the fastest to deploy. For this profile, its combination of memory "
        "efficiency and acceptable latency scored highest."
    ),
    "torch_compile": (
        "torch.compile with the inductor backend delivers kernel fusion and graph "
        "optimization with zero quality loss. No calibration, no quantization artifacts. "
        "Ideal when latency matters more than VRAM reduction."
    ),
    "gptq": (
        "GPTQ 4-bit quantization with group_size=128 and desc_act=True delivered the "
        "best balance of VRAM reduction and accuracy retention. Calibration on 128 "
        "wikitext-2 samples preserved model quality."
    ),
    "awq": (
        "AWQ's activation-aware weight preservation scored higher accuracy than GPTQ "
        "at the same bit-width — a known advantage of AWQ's salient weight protection. "
        "Recommended for quality-sensitive deployments."
    ),
    "onnx": (
        "ONNX Runtime with graph optimization provided a robust, hardware-agnostic "
        "serving path. The FP16 conversion and operator fusion improved throughput "
        "while maintaining compatibility with CPU fallback."
    ),
    "baseline": (
        "The baseline fp16 model scored highest — quantization did not provide "
        "sufficient gains for this model's size/architecture. Consider this if VRAM "
        "is sufficient and accuracy is paramount."
    ),
}


class Reporter:
    """Generates the final deployment report from all pipeline stage outputs."""

    def __init__(self) -> None:
        self.cost_estimator = CloudCostEstimator()
        self.env = Environment(
            loader=FileSystemLoader(str(_TEMPLATES_DIR)),
            autoescape=False,
        )

    def generate(
        self,
        baseline: BaselineReport,
        matrix: ComparisonMatrix,
        output_dir: Path,
        avg_rps: float = 1.0,
    ) -> Path:
        """
        Render the deployment report Markdown.

        Args:
            baseline: Stage 1 baseline profiling report.
            matrix: Stage 3 comparison matrix.
            output_dir: Root pipeline output directory.
            avg_rps: Average requests per second (for cost estimation).

        Returns:
            Path to generated report.
        """
        console.print(f"\n[stage]━━ Stage 7: Report Generator ━━[/stage]\n")

        winner = matrix.winner
        cost = self.cost_estimator.estimate(
            vram_required_gb=winner.result.memory.vram_peak_gb,
            avg_rps=avg_rps,
        )

        quality_warning = any(
            not v.result.quality.passed for v in matrix.variants if not v.result.error
        )

        winner_strategy = winner.strategy.value
        winner_analysis = _WINNER_ANALYSIS.get(
            winner_strategy,
            f"The {winner_strategy} optimization achieved the best composite score "
            f"under the {matrix.profile.value} deployment profile.",
        )

        template_vars = {
            "model_id": baseline.model_info.model_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M UTC"),
            "profile": matrix.profile.value,
            "executive_summary": self._executive_summary(baseline, matrix),
            "winner_strategy": winner_strategy,
            "winner_score": f"{winner.composite_score:.3f}",
            "quality_warning": quality_warning,
            "arch": baseline.model_info.architecture.value,
            "param_count": f"{baseline.model_info.parameter_count / 1e9:.2f}B",
            "dtype": baseline.model_info.dtype,
            "vram_gb": f"{baseline.memory.vram_peak_gb:.2f}",
            "disk_size_gb": f"{baseline.memory.model_size_gb:.2f}",
            "baseline_accuracy": f"{baseline.accuracy.score:.3f}",
            "accuracy_benchmark": baseline.accuracy.benchmark,
            "baseline": baseline,
            "variants": matrix.variants,
            "winner_analysis": winner_analysis,
            "output_dir": str(output_dir),
            "namespace": "inferx",
            "cost_instances": cost.instances[:5],
            "cheapest_instance": cost.cheapest.instance_type,
            "cheapest_monthly": f"{cost.cheapest.monthly_usd:.2f}",
            "pricing_date": cost.pricing_date,
            "pricing_disclaimer": cost.disclaimer,
            "recommendations": self._recommendations(baseline, matrix),
        }

        template = self.env.get_template("report.md.j2")
        report_content = template.render(**template_vars)

        reports_dir = output_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_path = reports_dir / "deployment_report.md"
        report_path.write_text(report_content)

        logger.info("[success]Deployment report generated → %s[/success]", report_path)
        console.print(f"[green]✅ Report saved to:[/green] {report_path}\n")

        return report_path

    def _executive_summary(self, baseline: BaselineReport, matrix: ComparisonMatrix) -> str:
        winner = matrix.winner
        if winner.result.error:
            return "No successful optimization was found. Manual tuning recommended."

        baseline_p95 = baseline.latency.medium_prompt.p95_ms
        opt_p95 = winner.result.latency.medium_prompt.p95_ms
        latency_reduction = ((baseline_p95 - opt_p95) / baseline_p95 * 100) if baseline_p95 > 0 else 0

        baseline_vram = baseline.memory.vram_peak_gb
        opt_vram = winner.result.memory.vram_peak_gb
        vram_reduction = ((baseline_vram - opt_vram) / baseline_vram * 100) if baseline_vram > 0 else 0

        return (
            f"InferX profiled **{baseline.model_info.model_id}** and evaluated "
            f"{len(matrix.variants)} optimization strategies. "
            f"The recommended strategy **{winner.strategy.value}** achieves:\n\n"
            f"- **{latency_reduction:.0f}% latency reduction** "
            f"(p95: {baseline_p95:.0f}ms → {opt_p95:.0f}ms)\n"
            f"- **{vram_reduction:.0f}% VRAM savings** "
            f"({baseline_vram:.1f}GB → {opt_vram:.1f}GB)\n"
            f"- **Accuracy retention:** {winner.result.accuracy.score:.3f} "
            f"(baseline: {baseline.accuracy.score:.3f})"
        )

    def _recommendations(self, baseline: BaselineReport, matrix: ComparisonMatrix) -> str:
        recs = []
        winner = matrix.winner

        if not winner.result.quality.passed:
            recs.append(
                "⚠️ **Manual quality review required** — the winning variant showed "
                "output degeneration. Test thoroughly before production deployment."
            )

        recs.append(
            "✅ **Start with Docker Compose** for local testing before moving to Kubernetes. "
            "Run `docker compose up -d` from the generated `docker/` directory."
        )
        recs.append(
            "📊 **Monitor the Grafana dashboard** at http://localhost:3000 after deployment. "
            "Watch p95 latency and GPU utilization for the first 30 minutes under load."
        )
        recs.append(
            "🔄 **Load test** before production: use `locust` or `k6` to simulate "
            "expected traffic and verify HPA scaling behavior."
        )
        recs.append(
            "💰 **Consider spot/preemptible instances** for 50-80% cost savings. "
            "Add a readiness probe with proper model warm-up to handle restarts gracefully."
        )

        return "\n".join(f"{i+1}. {r}" for i, r in enumerate(recs))
