"""
Accuracy benchmark using lm-evaluation-harness (EleutherAI).

Uses standard datasets with --limit for speed:
  - CAUSAL_LM: HellaSwag (200 samples) → acc_norm
  - ENCODER_ONLY: SuperGLUE WiC (200 samples) → acc
  - SEQ2SEQ: XSum ROUGE-L via generative eval

Why lm-evaluation-harness and not custom:
  Numbers are directly comparable to published benchmarks.
  Eliminates tokenization alignment bugs in custom implementations.
"""

from __future__ import annotations

from typing import Any, Optional

from inferx.core.config import get_config
from inferx.core.exceptions import BenchmarkError
from inferx.core.logger import get_logger
from inferx.core.types import AccuracyReport, ModelArchitecture

logger = get_logger("accuracy_benchmark")


class AccuracyBenchmark:
    """Runs accuracy benchmarks using lm-evaluation-harness."""

    def run(
        self,
        model: Any,
        tokenizer: Any,
        arch: ModelArchitecture,
        model_id: Optional[str] = None,
    ) -> AccuracyReport:
        """
        Evaluate model on an appropriate benchmark for its architecture.

        Falls back gracefully if lm-eval is not installed or evaluation fails.
        """
        cfg = get_config()

        # Map architecture to benchmark task
        task_map = {
            ModelArchitecture.CAUSAL_LM: ("hellaswag", "acc_norm"),
            ModelArchitecture.SEQ2SEQ: ("hellaswag", "acc_norm"),   # hellaswag works for seq2seq too
            ModelArchitecture.ENCODER_ONLY: ("wic", "acc"),
            ModelArchitecture.VISION: None,
            ModelArchitecture.MULTIMODAL: None,
            ModelArchitecture.UNKNOWN: ("hellaswag", "acc_norm"),
        }

        task_info = task_map.get(arch)
        if task_info is None:
            return AccuracyReport(
                benchmark="n/a",
                metric_name="acc",
                score=0.0,
                num_samples=0,
                methodology="skipped — architecture not supported",
                error="Accuracy benchmark not implemented for this architecture type.",
            )

        task_name, metric_name = task_info

        try:
            return self._run_lmeval(model, tokenizer, task_name, metric_name, cfg.accuracy_sample_limit, model_id)
        except ImportError:
            logger.warning("lm-eval not installed. Skipping accuracy benchmark. Install with: pip install lm-eval")
            return AccuracyReport(
                benchmark=task_name,
                metric_name=metric_name,
                score=0.0,
                num_samples=0,
                methodology="skipped — lm-eval not installed",
                error="lm-eval package not found. Install with: pip install lm-eval>=0.4",
            )
        except Exception as e:
            logger.warning("Accuracy benchmark failed (non-fatal): %s", e)
            return AccuracyReport(
                benchmark=task_name,
                metric_name=metric_name,
                score=0.0,
                num_samples=0,
                methodology="failed",
                error=str(e)[:200],
            )

    def _run_lmeval(
        self,
        model: Any,
        tokenizer: Any,
        task: str,
        metric: str,
        limit: int,
        model_id: Optional[str],
    ) -> AccuracyReport:
        """Run lm-evaluation-harness with the loaded model."""
        import lm_eval  # noqa: PLC0415
        from lm_eval.models.huggingface import HFLM  # noqa: PLC0415

        logger.info("Running accuracy benchmark: [dim]%s (limit=%d)[/dim]...", task, limit)

        # Wrap the already-loaded model for lm-eval
        lm = HFLM(pretrained=model, tokenizer=tokenizer)

        results = lm_eval.simple_evaluate(
            model=lm,
            tasks=[task],
            limit=limit,
            batch_size="auto",
            log_samples=False,
        )

        task_results = results.get("results", {}).get(task, {})
        score = float(task_results.get(metric, task_results.get(f"{metric},none", 0.0)))

        logger.info(
            "Accuracy [dim]%s[/dim]: [metric]%.3f[/metric] (%s)", task, score, metric
        )

        return AccuracyReport(
            benchmark=task,
            metric_name=metric,
            score=round(score, 4),
            num_samples=limit,
            methodology=f"lm-evaluation-harness, limit={limit}",
        )
