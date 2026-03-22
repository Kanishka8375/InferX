"""
Measures VRAM usage, model size on disk, and parameter count.
Uses torch.cuda VRAM tracking for accurate GPU memory measurement.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from inferx.core.logger import get_logger
from inferx.core.types import MemoryReport

logger = get_logger("memory_profiler")


class MemoryProfiler:
    """Measures GPU/CPU memory and model storage characteristics."""

    def profile(self, model: Any, tokenizer: Any, model_id: str) -> MemoryReport:
        """
        Run a brief inference pass and measure peak VRAM allocation.

        Args:
            model: Loaded HuggingFace model.
            tokenizer: Associated tokenizer.
            model_id: Model identifier (used for display).

        Returns:
            MemoryReport with VRAM stats, param count, and dtype.
        """
        import torch

        # Reset memory stats before measurement
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            before_gb = torch.cuda.memory_allocated() / 1024**3
        else:
            before_gb = 0.0

        # Run a brief inference to capture peak VRAM
        try:
            dummy = tokenizer("Hello, world!", return_tensors="pt")
            device = next(model.parameters()).device
            dummy = {k: v.to(device) for k, v in dummy.items()}
            with torch.no_grad():
                model(**dummy)
        except Exception as e:
            logger.debug("Memory profiling inference failed (non-fatal): %s", e)

        if torch.cuda.is_available():
            vram_used_gb = (torch.cuda.memory_allocated() - before_gb * 1024**3) / 1024**3
            vram_peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        else:
            vram_used_gb = 0.0
            vram_peak_gb = 0.0

        # Param count and dtype
        param_count = sum(p.numel() for p in model.parameters())
        first_param = next(model.parameters(), None)
        dtype_str = str(first_param.dtype).replace("torch.", "") if first_param is not None else "unknown"

        # Model size on disk (if cached)
        model_size_gb = self._estimate_disk_size(model_id, param_count, dtype_str)

        report = MemoryReport(
            vram_used_gb=round(vram_used_gb, 2),
            vram_peak_gb=round(vram_peak_gb, 2),
            model_size_gb=round(model_size_gb, 2),
            parameter_count=param_count,
            dtype=dtype_str,
        )

        logger.info(
            "Memory: VRAM used [metric]%.2f GB[/metric], peak [metric]%.2f GB[/metric], "
            "disk [metric]%.2f GB[/metric], params [metric]%.2fB[/metric], dtype %s",
            report.vram_used_gb,
            report.vram_peak_gb,
            report.model_size_gb,
            report.parameter_count / 1e9,
            report.dtype,
        )

        return report

    def _estimate_disk_size(self, model_id: str, param_count: int, dtype_str: str) -> float:
        """Estimate model size in GB. Checks HF cache; falls back to param-based estimate."""
        # Check if model is cached locally
        import huggingface_hub

        try:
            cache_info = huggingface_hub.scan_cache_dir()
            for repo in cache_info.repos:
                if repo.repo_id == model_id:
                    size_bytes = sum(f.size_on_disk for rev in repo.revisions for f in rev.files)
                    return size_bytes / 1024**3
        except Exception:
            pass

        # Fallback: estimate from param count
        bytes_per_param = 2 if "float16" in dtype_str or "bfloat16" in dtype_str else 4
        return (param_count * bytes_per_param) / 1024**3
