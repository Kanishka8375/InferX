"""
VRAMGuard — ensures clean VRAM state between optimizer runs.

Critical for sequential optimization: if optimizer A leaks 2GB,
optimizer B may OOM or produce incorrect benchmark results.
"""

from __future__ import annotations

import gc

from inferx.core.logger import get_logger

logger = get_logger("vram_guard")


class VRAMGuard:
    """Snapshots, cleans, and verifies GPU memory state between optimizer runs."""

    def __init__(self, max_acceptable_leak_mb: float = 200.0) -> None:
        self.max_leak_mb = max_acceptable_leak_mb
        self._before_mb: float = 0.0

    def snapshot(self) -> float:
        """Return current GPU memory allocation in MB."""
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                return torch.cuda.memory_allocated() / 1024**2
        except ImportError:
            pass
        return 0.0

    def capture_before(self) -> float:
        """Capture baseline VRAM before an optimizer run."""
        self._before_mb = self.snapshot()
        return self._before_mb

    def clean(self) -> None:
        """Aggressive VRAM cleanup: Python GC + CUDA cache clear."""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except ImportError:
            pass

    def verify_clean(self) -> bool:
        """
        Check that VRAM returned to near-baseline after cleanup.

        Returns:
            True if leak is within acceptable threshold.
            False + warning logged if leak exceeds max_acceptable_leak_mb.
        """
        after_mb = self.snapshot()
        leak_mb = after_mb - self._before_mb

        if leak_mb > self.max_leak_mb:
            logger.warning(
                "VRAM leak detected after optimizer run: %.0f MB still allocated "
                "(before=%.0f MB, after=%.0f MB, threshold=%.0f MB). "
                "Subsequent benchmarks may be affected.",
                leak_mb, self._before_mb, after_mb, self.max_leak_mb,
            )
            return False

        logger.debug(
            "VRAM clean: before=%.0f MB, after=%.0f MB, delta=%.0f MB",
            self._before_mb, after_mb, leak_mb,
        )
        return True

    def __enter__(self) -> "VRAMGuard":
        self.capture_before()
        return self

    def __exit__(self, *args) -> None:
        self.clean()
        self.verify_clean()
