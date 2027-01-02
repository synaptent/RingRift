"""Regression tests for SQLite closing and subprocess cancellation cleanup in async_utils."""

from __future__ import annotations

import asyncio
import os
import signal
import sqlite3
import sys
import time
from contextlib import suppress
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.utils.async_utils import (
    SubprocessTimeoutError,
    async_sqlite_execute,
    async_sqlite_executemany,
    async_subprocess_run,
    async_subprocess_shell,
    communicate_or_kill,
)


@pytest.mark.asyncio
async def test_async_sqlite_execute_and_executemany_close_connections(tmp_path: Path) -> None:
    """async_sqlite_execute and async_sqlite_executemany must close SQLite connections on exit."""
    db_path = tmp_path / "test.db"
    opened_conns: list[MagicMock] = []
    real_connect = sqlite3.connect

    def tracking_connect(*args, **kwargs):
        real_conn = real_connect(*args, **kwargs)
        wrapper = MagicMock(wraps=real_conn)
        wrapper.__enter__.side_effect = lambda: real_conn.__enter__()
        wrapper.__exit__.side_effect = lambda *exc: real_conn.__exit__(*exc)
        wrapper.closed = False

        def _close() -> None:
            wrapper.closed = True
            real_conn.close()

        wrapper.close.side_effect = _close
        opened_conns.append(wrapper)
        return wrapper

    with patch("app.utils.async_utils.sqlite3.connect", side_effect=tracking_connect):
        await async_sqlite_execute(
            db_path, "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)"
        )
        await async_sqlite_executemany(
            db_path,
            "INSERT INTO items (name) VALUES (?)",
            [("a",), ("b",)],
        )
        res = await async_sqlite_execute(db_path, "SELECT COUNT(*) FROM items")

    assert res.scalar == 2
    assert len(opened_conns) == 3
    assert all(c.closed for c in opened_conns), "Leaked open SQLite connection(s)"


@pytest.mark.asyncio
async def test_async_subprocess_run_kills_and_reaps_on_cancellation() -> None:
    """Cancelling async_subprocess_run must kill and reap the running child process."""
    proc = MagicMock()
    proc.returncode = None
    proc.kill = MagicMock()
    proc.wait = AsyncMock(return_value=-9)
    proc.communicate = AsyncMock(side_effect=asyncio.CancelledError)

    with (
        patch("app.utils.async_utils.asyncio.create_subprocess_exec", AsyncMock(return_value=proc)),
        pytest.raises(asyncio.CancelledError),
    ):
        await async_subprocess_run(["sleep", "60"], timeout=30.0)

    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_async_subprocess_shell_kills_and_reaps_on_cancellation() -> None:
    """Cancelling async_subprocess_shell must kill and reap the running child process."""
    proc = MagicMock()
    proc.returncode = None
    proc.kill = MagicMock()
    proc.wait = AsyncMock(return_value=-9)
    proc.communicate = AsyncMock(side_effect=asyncio.CancelledError)

    with (
        patch("app.utils.async_utils.asyncio.create_subprocess_shell", AsyncMock(return_value=proc)),
        pytest.raises(asyncio.CancelledError),
    ):
        await async_subprocess_shell("sleep 60", timeout=30.0)

    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_async_subprocess_run_handles_process_lookup_error_on_timeout() -> None:
    """A race where the child exits before kill() on timeout must still raise SubprocessTimeoutError."""
    proc = MagicMock()
    proc.returncode = None
    proc.kill = MagicMock(side_effect=ProcessLookupError)
    proc.wait = AsyncMock(return_value=0)
    proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError)

    with (
        patch("app.utils.async_utils.asyncio.create_subprocess_exec", AsyncMock(return_value=proc)),
        pytest.raises(SubprocessTimeoutError),
    ):
        await async_subprocess_run(["sleep", "60"], timeout=0.01)

    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def _start(code: str) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        sys.executable, "-c", code, stdin=-1, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )


@pytest.mark.asyncio
async def test_communicate_or_kill_returns_the_output() -> None:
    proc = await _start("import sys; print(sys.stdin.read()); print('note', file=sys.stderr)")
    assert await communicate_or_kill(proc, b"hello", timeout=30.0) == (b"hello\n", b"note\n")
    assert proc.returncode == 0


@pytest.mark.asyncio
async def test_communicate_or_kill_ends_the_process_after_the_timeout() -> None:
    proc = await _start("import time; time.sleep(60)")
    with pytest.raises(asyncio.TimeoutError):
        await communicate_or_kill(proc, timeout=0.05)
    assert proc.returncode is not None
    assert not _is_running(proc.pid)


@pytest.mark.asyncio
async def test_communicate_or_kill_ends_the_process_when_cancelled() -> None:
    proc = await _start("import time; time.sleep(60)")
    task = asyncio.create_task(communicate_or_kill(proc, timeout=60.0))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not _is_running(proc.pid)


@pytest.mark.asyncio
@pytest.mark.parametrize("own_group", [True, False])
async def test_only_a_process_with_its_own_group_takes_its_commands_along(monkeypatch, own_group) -> None:
    monkeypatch.setattr("app.utils.async_utils._REAP_TIMEOUT_SECONDS", 0.1)
    proc = await asyncio.create_subprocess_shell(
        "sleep 60 & echo $!; wait", stdout=asyncio.subprocess.PIPE, start_new_session=own_group
    )
    background = int(await proc.stdout.readline())
    try:
        with pytest.raises(asyncio.TimeoutError):
            await communicate_or_kill(proc, timeout=0.05)
        deadline = time.monotonic() + 5
        while own_group and _is_running(background) and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert _is_running(background) is not own_group
    finally:
        with suppress(ProcessLookupError):
            os.kill(background, signal.SIGKILL)
        await proc.wait()


@pytest.mark.asyncio
async def test_a_grandchild_with_the_pipe_does_not_extend_the_timeout(monkeypatch) -> None:
    """Process.wait() also waits for the pipes, so a shell pipeline used to block until its last command ended."""
    monkeypatch.setattr("app.utils.async_utils._REAP_TIMEOUT_SECONDS", 0.1)
    started = time.monotonic()
    with pytest.raises(SubprocessTimeoutError):
        await async_subprocess_shell("sleep 15 & sleep 16; true", timeout=0.1)
    assert time.monotonic() - started < 8


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["ssh helper", "provider", "connectivity recovery"])
async def test_ssh_that_does_not_answer_is_ended(monkeypatch, caller) -> None:
    from app.coordination.connectivity_recovery_coordinator import (
        RecoveryConfig,
        create_connectivity_recovery_coordinator,
    )
    from app.providers.vast_manager import VastManager
    from scripts.lib.ssh import run_ssh_command_async

    started = []
    real_exec = asyncio.create_subprocess_exec

    async def no_answer(*_command, **options):
        started.append(await real_exec(sys.executable, "-c", "import time; time.sleep(60)", **options))
        return started[-1]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", no_answer)
    if caller == "ssh helper":
        assert await run_ssh_command_async(["ssh", "host"], "true", timeout=0.05) == (False, "SSH timeout")
    elif caller == "provider":
        instance = MagicMock(ip_address="192.0.2.1", ssh_port=22, ssh_user="root", ssh_host="192.0.2.1")
        code, _, _ = await VastManager().run_ssh_command(instance, "true", timeout=0.05)
        assert code != 0
    else:
        recovery = create_connectivity_recovery_coordinator(RecoveryConfig(ssh_timeout_seconds=0.05))
        assert await recovery._execute_ssh_command("host", 22, "root", None, "true") is False
    assert started
    assert not any(_is_running(proc.pid) for proc in started)
