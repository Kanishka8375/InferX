"""Custom exception hierarchy for InferX."""


class InferXError(Exception):
    """Base exception for all InferX errors."""


class PreflightError(InferXError):
    """Raised when pre-flight checks fail (missing deps, insufficient resources)."""


class ModelLoadError(InferXError):
    """Raised when a model cannot be loaded from HuggingFace Hub."""


class ArchitectureError(InferXError):
    """Raised when model architecture cannot be detected or is unsupported."""


class OptimizationError(InferXError):
    """Raised when an optimization strategy fails."""


class OOMError(OptimizationError):
    """Raised when GPU/CPU runs out of memory during optimization."""


class BenchmarkError(InferXError):
    """Raised when a benchmark fails to complete."""


class ContainerizationError(InferXError):
    """Raised when Docker image generation or build fails."""


class DeploymentError(InferXError):
    """Raised when Kubernetes/Docker Compose deployment fails."""


class ReportError(InferXError):
    """Raised when report generation fails."""


class ConfigError(InferXError):
    """Raised when configuration is invalid."""


class PipelineStateError(InferXError):
    """Raised when pipeline state cannot be read or written."""
