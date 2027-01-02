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


@pytest.mark.parametrize(
    ("flag", "bad_value"),
    [
        ("--batch-games", "0"),
        ("--batch-games", "-4"),
        ("--simulation-budget", "0"),
        ("--sleep-seconds", "-1"),
        ("--remote-port", "0"),
        ("--remote-port", "70000"),
        ("--policy-entropy-threshold", "nan"),
        ("--policy-entropy-threshold", "-0.1"),
        ("--completion-rate-threshold", "1.5"),
        ("--completion-rate-threshold", "nan"),
        ("--min-value-std", "-1e-6"),
        ("--min-value-std", "inf"),
    ],
)
def test_main_rejects_invalid_numeric_flags_before_running_batch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    flag: str,
    bad_value: str,
) -> None:
    """Invalid counts, ports, or quality thresholds must fail CLI validation before selfplay runs."""
    called = False

    def fail_if_called(_args) -> bool:
        nonlocal called
        called = True
        return True

    monkeypatch.setattr(sys, "argv", [*_base_argv(tmp_path), f"{flag}={bad_value}"])
    monkeypatch.setattr(worker, "run_batch", fail_if_called)

    with pytest.raises(SystemExit) as exc:
        worker.main()

    assert exc.value.code == 2
    assert called is False
    assert not (tmp_path / "raw").exists()


@pytest.mark.parametrize("bad_key", ["../escape", "a/b", "..", ".hidden", ""])
def test_main_rejects_unsafe_config_key_before_creating_dirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bad_key: str,
) -> None:
    """--config-key is embedded in the JSONL filename and must not allow path traversal."""
    argv = _base_argv(tmp_path)
    idx = argv.index("--config-key") + 1
    argv[idx] = bad_key
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(worker, "run_batch", lambda _args: True)

    with pytest.raises(SystemExit) as exc:
        worker.main()

    assert exc.value.code == 2
    assert not (tmp_path / "raw").exists()


def test_run_batch_validates_args_before_creating_directories(tmp_path: Path) -> None:
    """Direct run_batch() callers must fail with ValueError before mkdir or selfplay."""
    import argparse

    args = argparse.Namespace(
        config_key="../bad",
        board_type="hex8",
        num_players=2,
        model="models/canonical_hex8_2p.pth",
        batch_games=8,
        simulation_budget=100,
        raw_output_dir=str(tmp_path / "raw"),
        supplemental_output_dir=str(tmp_path / "supplemental"),
        state_dir=str(tmp_path / "state"),
        sleep_seconds=10,
        once=True,
        disable_gpu_tree=True,
        allow_fresh_weights=False,
        opponent_type="selfplay",
        policy_entropy_threshold=0.5,
        completion_rate_threshold=0.95,
        min_value_std=1e-6,
        remote_host="",
        remote_dir="",
        remote_user="ubuntu",
        remote_key="",
        remote_port=22,
    )

    with pytest.raises(ValueError, match=r"config-key|config_key"):
        worker.run_batch(args)

    assert not (tmp_path / "raw").exists()
