"""
Metric normalization and deployment scoring.

Deployment profiles (Addendum CF12) replace fixed weights with
context-appropriate weight sets. Each profile has documented rationale.
"""

from __future__ import annotations

from inferx.core.types import (
    DeploymentProfile,
    NormalizedMetrics,
    VariantResult,
)

# ── Deployment profiles ────────────────────────────────────────────────────────
# Weights must sum to 1.0. Rationale documented for each.

DEPLOYMENT_PROFILES: dict[DeploymentProfile, dict[str, float]] = {
    DeploymentProfile.INTERACTIVE: {
        # Chatbot / real-time API — user is waiting for each response.
        # Latency dominates: every 100ms matters for UX.
        "latency": 0.45,
        "throughput": 0.15,
        "memory": 0.20,
        "accuracy": 0.20,
    },
    DeploymentProfile.BATCH: {
        # Offline processing pipelines (document summarization, embeddings).
        # Throughput dominates: total time to process 10K documents matters.
        "latency": 0.10,
        "throughput": 0.45,
        "memory": 0.25,
        "accuracy": 0.20,
    },
    DeploymentProfile.COST_OPTIMIZED: {
        # Budget-constrained deployments. Smaller VRAM → cheaper GPU tier.
        # Memory dominates: go from A100 to L4 = 60% cost reduction.
        "latency": 0.20,
        "throughput": 0.15,
        "memory": 0.45,
        "accuracy": 0.20,
    },
    DeploymentProfile.QUALITY_FIRST: {
        # Medical, legal, financial — accuracy cannot degrade.
        # Accuracy dominates: 1% drop is unacceptable in these domains.
        "latency": 0.15,
        "throughput": 0.15,
        "memory": 0.15,
        "accuracy": 0.55,
    },
}


class MetricsNormalizer:
    """
    Normalizes raw metrics to [0, 1] range for fair cross-variant comparison.
    Convention: 1.0 = best, 0.0 = worst for all metrics.
    """

    def normalize(self, results: list[VariantResult]) -> list[dict[str, float]]:
        """
        Normalize latency, throughput, memory, accuracy across all variants.
        Skipped/failed variants are excluded from normalization.

        Returns:
            List of normalized metric dicts, one per input result.
            Failed results get 0.0 for all metrics.
        """
        valid = [r for r in results if not r.error]

        if not valid:
            return [{"latency": 0.0, "throughput": 0.0, "memory": 0.0, "accuracy": 0.0}
                    for _ in results]

        # Extract raw values (using medium prompt latency as representative)
        latencies = [r.latency.medium_prompt.p95_ms for r in valid]
        throughputs = [r.throughput.peak_tokens_per_second for r in valid]
        memories = [r.memory.vram_peak_gb for r in valid]
        accuracies = [r.accuracy.score for r in valid]

        def _normalize_lower_better(values: list[float]) -> list[float]:
            vmin, vmax = min(values), max(values)
            if vmax == vmin:
                return [1.0] * len(values)
            return [(vmax - v) / (vmax - vmin) for v in values]

        def _normalize_higher_better(values: list[float]) -> list[float]:
            vmin, vmax = min(values), max(values)
            if vmax == vmin:
                return [1.0] * len(values)
            return [(v - vmin) / (vmax - vmin) for v in values]

        norm_latency = _normalize_lower_better(latencies)
        norm_throughput = _normalize_higher_better(throughputs)
        norm_memory = _normalize_lower_better(memories)
        norm_accuracy = _normalize_higher_better(accuracies)

        # Build result list: map valid indices back to full results list
        valid_idx = [i for i, r in enumerate(results) if not r.error]
        normalized_list: list[dict[str, float]] = []
        vi = 0
        for i, result in enumerate(results):
            if result.error:
                normalized_list.append({"latency": 0.0, "throughput": 0.0, "memory": 0.0, "accuracy": 0.0})
            else:
                normalized_list.append({
                    "latency": round(norm_latency[vi], 4),
                    "throughput": round(norm_throughput[vi], 4),
                    "memory": round(norm_memory[vi], 4),
                    "accuracy": round(norm_accuracy[vi], 4),
                })
                vi += 1

        return normalized_list


class DeploymentScorer:
    """Computes composite deployment score using profile weights."""

    def score(
        self,
        normalized: dict[str, float],
        profile: DeploymentProfile = DeploymentProfile.INTERACTIVE,
    ) -> float:
        """
        Compute weighted composite score in [0, 1] range.
        Higher = better deployment candidate.
        """
        weights = DEPLOYMENT_PROFILES[profile]
        score = sum(weights[k] * normalized.get(k, 0.0) for k in weights)
        return round(score, 4)
