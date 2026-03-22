"""
Throughput benchmark: measures tokens/second at multiple batch sizes.
Finds optimal batch size for the current hardware configuration.
"""

from __future__ import annotations

import time
from typing import Any

from inferx.core.config import get_config
from inferx.core.logger import get_logger
from inferx.core.types import ThroughputReport, ThroughputResult

logger = get_logger("throughput_benchmark")

_BENCHMARK_PROMPT = (
    "Explain the concept of machine learning in simple terms. "
    "Focus on how models learn from data and make predictions."
)


class ThroughputBenchmark:
    """Measures tokens/second throughput at various batch sizes."""

    def run(self, model: Any, tokenizer: Any) -> ThroughputReport:
        """
        Test batch_sizes from config and measure tokens/sec for each.
        Skips batch sizes that would cause OOM (catches and logs gracefully).

        Returns:
            ThroughputReport with per-batch-size results and optimal batch size.
        """
        import torch

        cfg = get_config()
        results: list[ThroughputResult] = []
        device = next(model.parameters()).device

        for batch_size in cfg.benchmark_batch_sizes:
            logger.info("Throughput: batch_size=[metric]%d[/metric]...", batch_size)
            try:
                result = self._benchmark_batch(
                    model, tokenizer, batch_size, cfg.max_new_tokens, device
                )
                results.append(result)
                logger.info(
                    "  batch=%d → [metric]%.1f tok/s[/metric]",
                    batch_size, result.tokens_per_second,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    logger.warning("OOM at batch_size=%d — stopping throughput sweep.", batch_size)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    break
                logger.warning("Throughput benchmark failed at batch_size=%d: %s", batch_size, e)

        if not results:
            # Fallback: batch_size=1 minimal result
            results = [ThroughputResult(
                batch_size=1, tokens_per_second=0.0, total_time_s=0.0, total_tokens=0
            )]

        optimal = max(results, key=lambda r: r.tokens_per_second)

        return ThroughputReport(
            results=results,
            optimal_batch_size=optimal.batch_size,
            peak_tokens_per_second=optimal.tokens_per_second,
        )

    def _benchmark_batch(
        self,
        model: Any,
        tokenizer: Any,
        batch_size: int,
        max_new_tokens: int,
        device: Any,
    ) -> ThroughputResult:
        """Run a batched inference and measure tokens/sec."""
        import torch

        prompts = [_BENCHMARK_PROMPT] * batch_size
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Warmup
        with torch.no_grad():
            _ = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        # Count generated tokens (outputs minus input prompt tokens)
        input_len = inputs["input_ids"].shape[1]
        total_tokens = (outputs.shape[1] - input_len) * batch_size

        return ThroughputResult(
            batch_size=batch_size,
            tokens_per_second=round(total_tokens / elapsed, 2),
            total_time_s=round(elapsed, 3),
            total_tokens=total_tokens,
        )
