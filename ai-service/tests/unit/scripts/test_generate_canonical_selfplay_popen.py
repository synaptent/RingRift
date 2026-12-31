"""Regression tests for subprocess cleanup in generate_canonical_selfplay._run_cmd_tee."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import patch

import pytest

from scripts.generate_canonical_selfplay import _run_cmd_tee


def test_run_cmd_tee_kills_reaps_and_closes_pipe_on_interrupt() -> None:
    """An interrupt while streaming stdout must kill/reap the child process and close stdout."""
    spawned: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    def _recording_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    def _interrupt_on_first_line(*args, **kwargs):
        raise KeyboardInterrupt("user cancelled")

    try:
        with (
            patch("scripts.generate_canonical_selfplay.subprocess.Popen", side_effect=_recording_popen),
            patch("builtins.print", side_effect=_interrupt_on_first_line),
            pytest.raises(KeyboardInterrupt),
        ):
            _run_cmd_tee(
                [sys.executable, "-u", "-c", "import time; print('ready', flush=True); time.sleep(30)"]
            )

        assert len(spawned) == 1
        proc = spawned[0]
        assert proc.poll() is not None, "Child process was left running after interrupt"
        assert proc.stdout is not None and proc.stdout.closed
    finally:
        for proc in spawned:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stdout is not None and not proc.stdout.closed:
                proc.stdout.close()


def test_run_cmd_tee_normal_completion_closes_pipe_and_caps_lines() -> None:
    """Normal completion returns exit code, keeps last max_output_lines, and closes stdout."""
    spawned: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    def _recording_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    with patch("scripts.generate_canonical_selfplay.subprocess.Popen", side_effect=_recording_popen):
        res = _run_cmd_tee(
            [sys.executable, "-c", "print('line1'); print('line2')"],
            max_output_lines=1,
        )

    assert res.returncode == 0
    assert res.stdout == "line2\n"
    assert len(spawned) == 1
    assert spawned[0].stdout is not None and spawned[0].stdout.closed
