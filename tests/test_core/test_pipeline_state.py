"""Tests for pipeline state checkpointing."""

from pathlib import Path

import pytest

from inferx.core.pipeline_state import PipelineState


def test_initial_state_empty(tmp_path):
    state = PipelineState(tmp_path)
    assert not state.is_complete("profile")
    assert state.get_result("profile") is None


def test_mark_complete(tmp_path):
    state = PipelineState(tmp_path)
    result_path = tmp_path / "baseline_report.json"
    result_path.touch()

    state.mark_complete("profile", result_path)

    assert state.is_complete("profile")
    assert state.get_result("profile") == result_path


def test_mark_failed_not_complete(tmp_path):
    state = PipelineState(tmp_path)
    state.mark_failed("optimize", "OOM error")

    assert not state.is_complete("optimize")
    assert state.get_result("optimize") is None


def test_state_persists_across_instances(tmp_path):
    """State is written to disk and read by a new PipelineState instance."""
    state1 = PipelineState(tmp_path)
    state1.mark_complete("profile", tmp_path / "report.json")

    state2 = PipelineState(tmp_path)
    assert state2.is_complete("profile")


def test_clear_resets_state(tmp_path):
    state = PipelineState(tmp_path)
    state.mark_complete("profile")
    state.clear()

    assert not state.is_complete("profile")


def test_summary(tmp_path):
    state = PipelineState(tmp_path)
    state.mark_complete("profile")
    state.mark_failed("optimize", "error")

    summary = state.summary()
    assert summary["profile"] == "complete"
    assert summary["optimize"] == "failed"
