"""Global configuration for InferX using Pydantic Settings."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class InferXConfig(BaseSettings):
    """
    Global configuration loaded from env vars, YAML, or CLI flags.
    Env var prefix: INFERX_
    Example: INFERX_VRAM_LIMIT=8 overrides vram_limit.
    """

    model_config = SettingsConfigDict(env_prefix="INFERX_", env_file=".env", extra="ignore")

    # Hardware
    vram_limit_gb: int = Field(
        default=12,
        description="Maximum VRAM in GB available (auto-detected from GPU if not set).",
    )
    device: str = Field(
        default="auto",
        description="Target device: 'cuda:0', 'cpu', or 'auto' (auto-selects CUDA if available).",
    )

    # Output
    output_dir: Path = Field(
        default=Path("./inferx-output"),
        description="Directory where all pipeline outputs are written.",
    )

    # Model loading
    trust_remote_code: bool = Field(
        default=False,
        description="Allow trust_remote_code for models that require it.",
    )
    hf_cache_dir: Optional[Path] = Field(
        default=None,
        description="Override HuggingFace cache directory.",
    )

    # Benchmark parameters
    warmup_runs: int = Field(default=5, description="Number of warmup inference runs before benchmarking.")
    benchmark_runs: int = Field(default=50, description="Number of timed benchmark runs.")
    benchmark_batch_sizes: list[int] = Field(
        default=[1, 2, 4, 8],
        description="Batch sizes to test during throughput benchmarking.",
    )
    max_new_tokens: int = Field(
        default=64,
        description="Fixed number of tokens to generate during benchmarks (for fair comparison).",
    )
    accuracy_sample_limit: int = Field(
        default=200,
        description="Number of samples to use from accuracy benchmark datasets (subset for speed).",
    )

    # Optimization
    skip_strategies: list[str] = Field(
        default=[],
        description="Optimization strategies to skip (e.g., ['gptq', 'tensorrt']).",
    )
    deployment_profile: str = Field(
        default="interactive",
        description="Scoring profile: interactive, batch, cost_optimized, quality_first.",
    )

    # Docker
    docker_registry: str = Field(
        default="inferx",
        description="Docker image registry prefix.",
    )
    cuda_base_image: str = Field(
        default="nvidia/cuda:12.4.1-runtime-ubuntu22.04",
        description="CUDA base image for Dockerfile.",
    )
    cuda_devel_image: str = Field(
        default="nvidia/cuda:12.4.1-devel-ubuntu22.04",
        description="CUDA devel image for multi-stage Dockerfile builder stage.",
    )

    # Kubernetes
    k8s_namespace: str = Field(default="inferx", description="Kubernetes namespace for deployments.")
    k8s_min_replicas: int = Field(default=1)
    k8s_max_replicas: int = Field(default=4)

    # Logging
    verbose: bool = Field(default=False)
    quiet: bool = Field(default=False)

    @field_validator("device")
    @classmethod
    def resolve_device(cls, v: str) -> str:
        if v == "auto":
            try:
                import torch

                return "cuda:0" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return v

    @field_validator("vram_limit_gb", mode="before")
    @classmethod
    def auto_detect_vram(cls, v) -> int:
        if v is not None and v != 0:
            return int(v)
        try:
            import torch

            if torch.cuda.is_available():
                return int(torch.cuda.get_device_properties(0).total_memory / 1024**3)
        except Exception:
            pass
        return 12  # default

    @property
    def output_path(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir


# Module-level default config instance — can be overridden by CLI
_config: Optional[InferXConfig] = None


def get_config() -> InferXConfig:
    global _config
    if _config is None:
        _config = InferXConfig()
    return _config


def set_config(cfg: InferXConfig) -> None:
    global _config
    _config = cfg
