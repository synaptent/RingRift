"""Regression tests for scripts/policy_selfplay_worker.py CLI exit codes."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from scripts import policy_selfplay_worker as worker


def _base_argv(tmp_path: Path) -> list[str]:
    return [
        "policy_selfplay_worker.py",
        "--config-key",
        "hex8_2p",
        "--board-type",
        "hex8",
        "--num-players",
        "2",
        "--model",
        "models/canonical_hex8_2p.pth",
        "--raw-output-dir",
        str(tmp_path / "raw"),
        "--supplemental-output-dir",
        str(tmp_path / "supplemental"),
        "--state-dir",
        str(tmp_path / "state"),
        "--once",
    ]


def test_once_returns_nonzero_when_batch_raises(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """--once must return a non-zero exit code when run_batch raises."""
    monkeypatch.setattr(sys, "argv", _base_argv(tmp_path))

    def fail_batch(_args) -> bool:
        raise RuntimeError("selfplay crashed")

    monkeypatch.setattr(worker, "run_batch", fail_batch)

    assert worker.main() == 1


def test_once_returns_nonzero_when_batch_produces_no_games(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """--once must return a non-zero exit code when run_batch returns False."""
    monkeypatch.setattr(sys, "argv", _base_argv(tmp_path))
    monkeypatch.setattr(worker, "run_batch", lambda _args: False)

    assert worker.main() == 1


def test_once_returns_zero_when_batch_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Positive control: --once returns 0 when run_batch succeeds."""
    monkeypatch.setattr(sys, "argv", _base_argv(tmp_path))
    monkeypatch.setattr(worker, "run_batch", lambda _args: True)

    assert worker.main() == 0
