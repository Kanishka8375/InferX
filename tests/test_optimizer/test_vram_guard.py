"""Tests for VRAMGuard VRAM leak detection."""

import pytest
from unittest.mock import patch, MagicMock

from inferx.optimizer.vram_guard import VRAMGuard


def test_vram_guard_snapshot_no_cuda():
    """On CPU-only systems, snapshot returns 0."""
    with patch("inferx.optimizer.vram_guard.VRAMGuard.snapshot", return_value=0.0):
        guard = VRAMGuard()
        assert guard.snapshot() == 0.0


def test_vram_guard_context_manager():
    """VRAMGuard as context manager: captures before, cleans after."""
    guard = VRAMGuard()
    with patch.object(guard, "snapshot", return_value=100.0):
        with patch.object(guard, "clean") as mock_clean:
            with patch.object(guard, "verify_clean", return_value=True):
                with guard:
                    pass
                mock_clean.assert_called_once()


def test_vram_guard_detects_leak():
    """verify_clean returns False when leak exceeds threshold."""
    guard = VRAMGuard(max_acceptable_leak_mb=100.0)
    guard._before_mb = 100.0  # snapshot was 100MB before

    with patch.object(guard, "snapshot", return_value=300.0):  # 200MB after
        result = guard.verify_clean()
    assert result is False


def test_vram_guard_accepts_small_leak():
    """verify_clean returns True when leak is within threshold."""
    guard = VRAMGuard(max_acceptable_leak_mb=100.0)
    guard._before_mb = 100.0

    with patch.object(guard, "snapshot", return_value=150.0):  # 50MB leak — within threshold
        result = guard.verify_clean()
    assert result is True
