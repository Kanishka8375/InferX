"""
Inference latency benchmark using CUDA event timing.
Measures p50/p95/p99 latency at multiple prompt lengths with proper warmup.
"""

from __future__ import annotations

import statistics
from typing import Any

from inferx.core.config import get_config
from inferx.core.exceptions import BenchmarkError
from inferx.core.logger import get_logger
from inferx.core.types import LatencyReport, LatencyStats

logger = get_logger("latency_benchmark")

# Standard prompt lengths (number of input tokens)
PROMPT_CONFIGS = {
    "short_prompt": 32,
    "medium_prompt": 128,
    "long_prompt": 512,
}

# Template prompt for filling to target token length
_FILLER = (
    "The field of machine learning has advanced rapidly in recent years. "
    "Models are being trained on increasingly large datasets, and researchers "
    "are exploring new architectures and optimization techniques. "
)


class LatencyBenchmark:
    """Measures inference latency with CUDA event-based timing and statistical rigor."""

    def run(self, model: Any, tokenizer: Any) -> LatencyReport:
        """
        Benchmark latency at three prompt lengths (short/medium/long).
        Each prompt length: warmup runs → timed runs → compute statistics.

        Returns:
            LatencyReport with LatencyStats per prompt length.
        """
        cfg = get_config()
        results = {}

        for label, target_tokens in PROMPT_CONFIGS.items():
            logger.info("Benchmarking latency: [dim]%s (%d tokens)[/dim]...", label, target_tokens)
            prompt = self._build_prompt(tokenizer, target_tokens)
            stats = self._benchmark_single(model, tokenizer, prompt, cfg.warmup_runs, cfg.benchmark_runs, cfg.max_new_tokens)
            results[label] = stats
            logger.info(
                "  %s → p50=[metric]%.1fms[/metric], p95=[metric]%.1fms[/metric], p99=[metric]%.1fms[/metric]",
                label, stats.p50_ms, stats.p95_ms, stats.p99_ms,
            )

        return LatencyReport(**results)

    def _benchmark_single(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        num_warmup: int,
        num_runs: int,
        max_new_tokens: int,
    ) -> LatencyStats:
        import torch

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        use_cuda = torch.cuda.is_available() and device.type == "cuda"

        # ── Warmup ───────────────────────────────────────────────────────────
        for _ in range(num_warmup):
            with torch.no_grad():
                model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
        if use_cuda:
            torch.cuda.synchronize()

        # ── Timed runs ────────────────────────────────────────────────────────
        latencies_ms: list[float] = []
        ttft_ms_list: list[float] = []

        for _ in range(num_runs):
            if use_cuda:
                start_event = torch.cuda.Event(enable_timing=True)
                ttft_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                start_event.record()

                with torch.no_grad():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=1,                  # TTFT: only first token
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                ttft_event.record()

                with torch.no_grad():
                    _ = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                end_event.record()
                torch.cuda.synchronize()

                latencies_ms.append(start_event.elapsed_time(end_event))
                ttft_ms_list.append(start_event.elapsed_time(ttft_event))
                del out
            else:
                import time

                t0 = time.perf_counter()
                with torch.no_grad():
                    _ = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                latencies_ms.append((time.perf_counter() - t0) * 1000)

        latencies_ms.sort()
        n = len(latencies_ms)

        return LatencyStats(
            mean_ms=round(statistics.mean(latencies_ms), 2),
            median_ms=round(statistics.median(latencies_ms), 2),
            p50_ms=round(latencies_ms[n // 2], 2),
            p95_ms=round(latencies_ms[int(n * 0.95)], 2),
            p99_ms=round(latencies_ms[int(n * 0.99)], 2),
            std_ms=round(statistics.stdev(latencies_ms) if n > 1 else 0.0, 2),
            min_ms=round(min(latencies_ms), 2),
            max_ms=round(max(latencies_ms), 2),
            num_runs=n,
            time_to_first_token_ms=round(statistics.mean(ttft_ms_list), 2) if ttft_ms_list else None,
        )

    def _build_prompt(self, tokenizer: Any, target_tokens: int) -> str:
        """Build a prompt of approximately `target_tokens` tokens."""
        # Repeat filler text until we exceed target length
        prompt = _FILLER
        while True:
            tokens = tokenizer.encode(prompt)
            if len(tokens) >= target_tokens:
                # Truncate to exact length
                return tokenizer.decode(tokens[:target_tokens], skip_special_tokens=True)
            prompt += _FILLER
