"""
Pipeline state persistence for checkpoint/resume capability.

If a 3-hour optimization pipeline crashes at Stage 4 (Docker build),
you can resume from Stage 4 without re-running the optimization.
Use --resume (default) or --force-restart on the CLI.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from inferx.core.exceptions import PipelineStateError
from inferx.core.logger import get_logger

logger = get_logger("pipeline_state")

STATE_FILE = ".inferx_state.json"


class PipelineState:
    """Persists pipeline stage completion state to disk."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.state_file = output_dir / STATE_FILE
        self._state: dict[str, Any] = self._load()

    # ── Public API ────────────────────────────────────────────────────────────

    def mark_complete(self, stage: str, result_path: Path | None = None) -> None:
        """Mark a stage as successfully completed."""
        self._state[stage] = {
            "status": "complete",
            "result_path": str(result_path) if result_path else None,
            "completed_at": datetime.now().isoformat(),
        }
        self._save()
        logger.debug("Stage '%s' marked complete.", stage)

    def mark_failed(self, stage: str, error: str) -> None:
        """Mark a stage as failed (will be retried on next run)."""
        self._state[stage] = {
            "status": "failed",
            "error": error,
            "failed_at": datetime.now().isoformat(),
        }
        self._save()
        logger.debug("Stage '%s' marked failed: %s", stage, error)

    def is_complete(self, stage: str) -> bool:
        """Return True if the stage completed successfully."""
        return self._state.get(stage, {}).get("status") == "complete"

    def get_result(self, stage: str) -> Path | None:
        """Return the result path for a completed stage, or None."""
        entry = self._state.get(stage, {})
        if entry.get("status") != "complete":
            return None
        rp = entry.get("result_path")
        return Path(rp) if rp else None

    def clear(self) -> None:
        """Remove all state (force restart from Stage 1)."""
        self._state = {}
        if self.state_file.exists():
            self.state_file.unlink()
        logger.info("Pipeline state cleared — starting fresh.")

    def summary(self) -> dict[str, str]:
        """Return a {stage: status} dict for display."""
        return {stage: data.get("status", "unknown") for stage, data in self._state.items()}

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load(self) -> dict[str, Any]:
        if not self.state_file.exists():
            return {}
        try:
            return json.loads(self.state_file.read_text())
        except (json.JSONDecodeError, OSError) as e:
            raise PipelineStateError(f"Cannot read pipeline state file: {e}") from e

    def _save(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.state_file.write_text(json.dumps(self._state, indent=2))
        except OSError as e:
            raise PipelineStateError(f"Cannot write pipeline state file: {e}") from e
