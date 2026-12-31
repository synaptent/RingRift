"""Regression tests for TS replay subprocess pipe draining and child cleanup."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from app.db import parity_validator
from scripts import check_ts_python_replay_parity as parity


def _python_child_popen(
    real_popen: Any,
    code: str,
    created: list[subprocess.Popen[str]],
    *,
    short_communicate_timeout: float | None = None,
):
    """Return a Popen replacement that runs a small Python snippet instead of npx."""

    def _spawn(cmd: list[str], **kwargs: Any) -> subprocess.Popen[str]:
        proc = real_popen([sys.executable, "-c", code], **kwargs)
        created.append(proc)
        if short_communicate_timeout is not None:
            orig_communicate = proc.communicate

            def _fast_communicate(input: str | None = None, timeout: float | None = None):
                effective = (
                    min(timeout, short_communicate_timeout)
                    if timeout is not None
                    else None
                )
                return orig_communicate(input=input, timeout=effective)

            proc.communicate = _fast_communicate  # type: ignore[method-assign]
        return proc

    return _spawn


def _cleanup_procs(procs: list[subprocess.Popen[str]]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None and not stream.closed:
                stream.close()


def test_run_ts_replay_drains_large_stderr_without_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Large stderr output before stdout closes must not deadlock run_ts_replay."""
    payload = json.dumps(
        {
            "kind": "ts-replay-initial",
            "totalRecordedMoves": 3,
            "summary": {
                "currentPlayer": 1,
                "currentPhase": "ring_placement",
                "gameStatus": "active",
                "stateHash": "abc123",
            },
        }
    )
    child_code = (
        "import sys\n"
        "sys.stderr.write('w' * (256 * 1024))\n"
        "sys.stderr.flush()\n"
        f"sys.stdout.write({payload!r} + '\\n')\n"
        "sys.stdout.flush()\n"
    )
    created: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen
    monkeypatch.setattr(parity, "_find_npx", lambda: "npx")
    monkeypatch.setattr(
        parity.subprocess,
        "Popen",
        _python_child_popen(real_popen, child_code, created),
    )

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(parity.run_ts_replay, tmp_path / "games.db", "g1")
    try:
        try:
            total_moves, summaries, _meta = future.result(timeout=2.0)
        except concurrent.futures.TimeoutError:
            pytest.fail("run_ts_replay deadlocked while child wrote to stderr")
        assert total_moves == 3
        assert summaries[0].state_hash == "abc123"
    finally:
        _cleanup_procs(created)
        executor.shutdown(wait=True)


def test_run_ts_replay_preserves_stderr_on_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-zero exit still reports captured stderr in the RuntimeError."""
    child_code = (
        "import sys\n"
        "sys.stderr.write('ts-replay diagnostic failure\\n')\n"
        "sys.stderr.flush()\n"
        "sys.exit(2)\n"
    )
    created: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen
    monkeypatch.setattr(parity, "_find_npx", lambda: "npx")
    monkeypatch.setattr(
        parity.subprocess,
        "Popen",
        _python_child_popen(real_popen, child_code, created),
    )

    try:
        with pytest.raises(RuntimeError, match="code 2") as exc_info:
            parity.run_ts_replay(tmp_path / "games.db", "g1")
        assert "ts-replay diagnostic failure" in str(exc_info.value)
    finally:
        _cleanup_procs(created)


def test_run_ts_replay_kills_and_reaps_child_on_parse_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception while reading stdout must terminate and reap the child process."""
    bad_line = json.dumps(
        {
            "kind": "ts-replay-initial",
            "totalRecordedMoves": "not-an-int",
        }
    )
    child_code = (
        "import sys, time\n"
        f"sys.stdout.write({bad_line!r} + '\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(30)\n"
    )
    created: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen
    monkeypatch.setattr(parity, "_find_npx", lambda: "npx")
    monkeypatch.setattr(
        parity.subprocess,
        "Popen",
        _python_child_popen(real_popen, child_code, created),
    )

    try:
        with pytest.raises(ValueError):
            parity.run_ts_replay(tmp_path / "games.db", "g1")
        assert len(created) == 1
        proc = created[0]
        assert proc.poll() is not None, "run_ts_replay leaked a running child process"
        assert proc.stdout is None or proc.stdout.closed
        assert proc.stderr is None or proc.stderr.closed
    finally:
        _cleanup_procs(created)


def test_parity_validator_run_ts_replay_kills_child_on_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A communicate() timeout in parity_validator._run_ts_replay must kill and reap the child."""
    child_code = "import time; time.sleep(30)\n"
    created: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen
    monkeypatch.setattr(parity_validator, "_find_npx", lambda: "npx")
    monkeypatch.setattr(
        parity_validator.subprocess,
        "Popen",
        _python_child_popen(
            real_popen,
            child_code,
            created,
            short_communicate_timeout=0.1,
        ),
    )

    try:
        with pytest.raises(subprocess.TimeoutExpired):
            parity_validator._run_ts_replay(tmp_path / "games.db", "g1")
        assert len(created) == 1
        proc = created[0]
        assert proc.poll() is not None, "_run_ts_replay leaked a running child after timeout"
    finally:
        _cleanup_procs(created)


def _cleanup_pid_file(pid_file: Path) -> None:
    """Terminate a single test grandchild process by recorded PID without touching process groups."""
    if not pid_file.exists():
        return
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


def test_parity_validator_run_ts_replay_does_not_hang_on_grandchild_pipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Timeout cleanup must not hang when a grandchild keeps stdout/stderr open."""
    grandchild_pid_file = tmp_path / "grandchild.pid"
    child_code = (
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "grandchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(4)'])\n"
        f"Path({str(grandchild_pid_file)!r}).write_text(str(grandchild.pid), encoding='utf-8')\n"
        "time.sleep(4)\n"
    )
    created: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen
    monkeypatch.setattr(parity_validator, "_find_npx", lambda: "npx")
    monkeypatch.setattr(
        parity_validator.subprocess,
        "Popen",
        _python_child_popen(
            real_popen,
            child_code,
            created,
            short_communicate_timeout=0.1,
        ),
    )

    try:
        started = time.monotonic()
        with pytest.raises(subprocess.TimeoutExpired):
            parity_validator._run_ts_replay(tmp_path / "games.db", "g1")
        elapsed = time.monotonic() - started
        assert len(created) == 1
        assert created[0].poll() is not None
        assert elapsed < 1.5, f"_run_ts_replay blocked {elapsed:.2f}s waiting on grandchild pipes"
    finally:
        _cleanup_pid_file(grandchild_pid_file)
        _cleanup_procs(created)


def test_run_ts_replay_does_not_hang_closing_stderr_with_grandchild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Error cleanup must not block in proc.stderr.close() when a grandchild keeps stderr open."""
    grandchild_pid_file = tmp_path / "grandchild_parity.pid"
    bad_line = json.dumps(
        {
            "kind": "ts-replay-initial",
            "totalRecordedMoves": "not-an-int",
        }
    )
    child_code = (
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "grandchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(4)'])\n"
        f"Path({str(grandchild_pid_file)!r}).write_text(str(grandchild.pid), encoding='utf-8')\n"
        f"sys.stdout.write({bad_line!r} + '\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(4)\n"
    )
    created: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen
    monkeypatch.setattr(parity, "_find_npx", lambda: "npx")
    if hasattr(parity, "_CLEANUP_JOIN_TIMEOUT_SECONDS"):
        monkeypatch.setattr(parity, "_CLEANUP_JOIN_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(
        parity.subprocess,
        "Popen",
        _python_child_popen(real_popen, child_code, created),
    )

    try:
        started = time.monotonic()
        with pytest.raises(ValueError):
            parity.run_ts_replay(tmp_path / "games.db", "g1")
        elapsed = time.monotonic() - started
        assert len(created) == 1
        assert created[0].poll() is not None
        assert elapsed < 1.5, f"run_ts_replay blocked {elapsed:.2f}s waiting on grandchild pipes"
    finally:
        _cleanup_pid_file(grandchild_pid_file)
        _cleanup_procs(created)
