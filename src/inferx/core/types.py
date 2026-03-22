"""
Pydantic data models for all InferX pipeline data structures.
These are the canonical types passed between pipeline stages.
"""

from __future__ import annotations

import json
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field


# ── Enums ─────────────────────────────────────────────────────────────────────

class ModelArchitecture(str, Enum):
    CAUSAL_LM = "causal_lm"
    SEQ2SEQ = "seq2seq"
    ENCODER_ONLY = "encoder_only"
    VISION = "vision"
    MULTIMODAL = "multimodal"
    UNKNOWN = "unknown"


class OptimizationStrategy(str, Enum):
    BASELINE = "baseline"
    BNB_NF4 = "bnb_nf4"
    TORCH_COMPILE = "torch_compile"
    GPTQ = "gptq"
    AWQ = "awq"
    ONNX = "onnx"
    TENSORRT = "tensorrt"


class DeploymentProfile(str, Enum):
    INTERACTIVE = "interactive"
    BATCH = "batch"
    COST_OPTIMIZED = "cost_optimized"
    QUALITY_FIRST = "quality_first"


# ── Benchmark result models ───────────────────────────────────────────────────

class LatencyStats(BaseModel):
    mean_ms: float
    median_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    num_runs: int
    time_to_first_token_ms: Optional[float] = None


class LatencyReport(BaseModel):
    short_prompt: LatencyStats   # 32 input tokens
    medium_prompt: LatencyStats  # 128 input tokens
    long_prompt: LatencyStats    # 512 input tokens

    @property
    def p95_ms(self) -> float:
        """Representative p95 latency (medium prompt)."""
        return self.medium_prompt.p95_ms


class ThroughputResult(BaseModel):
    batch_size: int
    tokens_per_second: float
    total_time_s: float
    total_tokens: int


class ThroughputReport(BaseModel):
    results: list[ThroughputResult]
    optimal_batch_size: int
    peak_tokens_per_second: float


class AccuracyReport(BaseModel):
    benchmark: str
    metric_name: str
    score: float                # 0.0 – 1.0
    num_samples: int
    methodology: str = "lm-evaluation-harness"
    error: Optional[str] = None  # Non-None if benchmark failed/skipped


class MemoryReport(BaseModel):
    vram_used_gb: float
    vram_peak_gb: float
    model_size_gb: float
    parameter_count: int
    dtype: str


class QualityIssue(str, Enum):
    REPETITION = "repetition_detected"
    TOO_SHORT = "output_too_short"
    DEGENERATION = "degeneration_detected"


class QualityResult(BaseModel):
    prompt: str
    output: str
    issues: list[QualityIssue] = Field(default_factory=list)


class QualityReport(BaseModel):
    results: list[QualityResult]
    passed: bool
    num_issues: int = 0

    def model_post_init(self, __context: Any) -> None:
        self.num_issues = sum(len(r.issues) for r in self.results)
        self.passed = self.num_issues == 0


# ── Top-level stage output models ─────────────────────────────────────────────

class ModelInfo(BaseModel):
    model_id: str
    architecture: ModelArchitecture
    parameter_count: int
    dtype: str
    config: dict[str, Any] = Field(default_factory=dict)


class BaselineReport(BaseModel):
    model_info: ModelInfo
    memory: MemoryReport
    latency: LatencyReport
    throughput: ThroughputReport
    accuracy: AccuracyReport
    quality: QualityReport
    timestamp: datetime = Field(default_factory=datetime.now)

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> "BaselineReport":
        return cls.model_validate_json(path.read_text())


class OptimizedModel(BaseModel):
    strategy: OptimizationStrategy
    model_path: Optional[Path] = None      # None for runtime-only opts (BnB, torch.compile)
    model_id: Optional[str] = None         # For pre-quantized downloaded models
    config: dict[str, Any] = Field(default_factory=dict)
    size_gb: Optional[float] = None
    notes: str = ""


class VariantResult(BaseModel):
    strategy: OptimizationStrategy
    optimized_model: OptimizedModel
    memory: MemoryReport
    latency: LatencyReport
    throughput: ThroughputReport
    accuracy: AccuracyReport
    quality: QualityReport
    error: Optional[str] = None            # Non-None if optimization failed
    skipped: bool = False
    skip_reason: str = ""


class NormalizedMetrics(BaseModel):
    latency: float       # 0=worst, 1=best
    throughput: float    # 0=worst, 1=best
    memory: float        # 0=worst, 1=best
    accuracy: float      # 0=worst, 1=best
    composite_score: float


class RankedVariant(BaseModel):
    rank: int
    strategy: OptimizationStrategy
    result: VariantResult
    normalized: NormalizedMetrics
    composite_score: float
    is_winner: bool = False


class ComparisonMatrix(BaseModel):
    model_id: str
    profile: DeploymentProfile
    variants: list[RankedVariant]
    winner: RankedVariant
    timestamp: datetime = Field(default_factory=datetime.now)

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> "ComparisonMatrix":
        return cls.model_validate_json(path.read_text())


# ── Cost estimation ───────────────────────────────────────────────────────────

class InstanceCost(BaseModel):
    provider: str
    instance_type: str
    gpu: str
    vram_gb: int
    hourly_usd: float
    monthly_usd: float
    instances_needed: int
    total_monthly_usd: float


class CostEstimate(BaseModel):
    vram_required_gb: float
    avg_rps: float
    instances: list[InstanceCost]
    cheapest: InstanceCost
    pricing_date: str
    disclaimer: str


# ── Deployment config ─────────────────────────────────────────────────────────

class DeploymentConfig(BaseModel):
    model_id: str
    strategy: OptimizationStrategy
    image_name: str
    image_tag: str
    port: int = 8080
    namespace: str = "inferx"
    min_replicas: int = 1
    max_replicas: int = 4
    gpu_memory_limit: str = "12Gi"
    cpu_request: str = "2"
    cpu_limit: str = "4"
    memory_request: str = "8Gi"
    memory_limit: str = "12Gi"
    model_volume_path: str = "/models/current"
    env_vars: dict[str, str] = Field(default_factory=dict)


# ── Pre-flight check ──────────────────────────────────────────────────────────

class CheckStatus(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class Check(BaseModel):
    name: str
    status: CheckStatus
    message: str


class PreflightReport(BaseModel):
    checks: list[Check]

    @property
    def has_blockers(self) -> bool:
        return any(c.status == CheckStatus.FAIL for c in self.checks)

    @property
    def has_warnings(self) -> bool:
        return any(c.status == CheckStatus.WARN for c in self.checks)

    @property
    def available_strategies(self) -> list[str]:
        """Return list of available optimization strategies based on checks."""
        strategies = ["bnb", "torch_compile"]  # always available if torch is present
        for check in self.checks:
            if check.status == CheckStatus.PASS:
                if "gptq" in check.name.lower():
                    strategies.append("gptq")
                elif "awq" in check.name.lower():
                    strategies.append("awq")
                elif "onnx" in check.name.lower():
                    strategies.append("onnx")
                elif "tensorrt" in check.name.lower():
                    strategies.append("tensorrt")
        return strategies
