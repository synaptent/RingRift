"""Focused parity, security, and edge-case tests for app.distributed.sync_utils."""

from __future__ import annotations

import asyncio
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.distributed import sync_utils


def _make_host(ssh_key: str | None = None, ssh_port: int = 22):
    return SimpleNamespace(
        name="worker-1",
        ssh_key=ssh_key,
        ssh_port=ssh_port,
        ssh_target="ubuntu@10.0.0.2",
    )


def test_fetch_remote_checksum_uses_shlex_quote_and_validates_hex():
    host = _make_host()
    malicious_path = "/tmp/o'reilly; rm -rf / #"
    good_hex = "A" * 64

    captured_cmd: list[str] = []

    def fake_run(cmd, **kwargs):
        captured_cmd.extend(cmd)
        return SimpleNamespace(returncode=0, stdout=f"{good_hex}\n", stderr="")

    with patch("subprocess.run", side_effect=fake_run):
        res = sync_utils._fetch_remote_checksum(host, malicious_path)

    assert res == good_hex.lower()
    remote_cmd = captured_cmd[-1]
    assert shlex.quote(malicious_path) in remote_cmd

    # Non-hex 64-char garbage must be rejected
    with patch(
        "subprocess.run",
        return_value=SimpleNamespace(returncode=0, stdout="z" * 64 + "\n", stderr=""),
    ):
        assert sync_utils._fetch_remote_checksum(host, "/tmp/ok.db") is None


def test_build_ssh_command_for_rsync_quotes_key_path_with_spaces():
    host = _make_host(ssh_key="/tmp/my keys/id rsa", ssh_port=2222)
    cmd = sync_utils.build_ssh_command_for_rsync(host)
    parsed = shlex.split(cmd)
    assert "-i" in parsed
    idx = parsed.index("-i")
    assert parsed[idx + 1] == "/tmp/my keys/id rsa"
    assert "-p" in parsed
    assert parsed[parsed.index("-p") + 1] == "2222"


def test_quarantine_file_sanitizes_reason_and_avoids_same_second_collision(tmp_path: Path, monkeypatch):
    qdir = tmp_path / "quarantine"
    monkeypatch.setattr(sync_utils, "QUARANTINE_DIR", qdir)

    f1 = tmp_path / "a" / "game.db"
    f2 = tmp_path / "b" / "game.db"
    f1.parent.mkdir()
    f2.parent.mkdir()
    f1.write_text("first")
    f2.write_text("second")

    with patch("app.distributed.sync_utils.time.time", return_value=1700000000.0):
        q1 = sync_utils._quarantine_file(f1, reason="../../escape/reason")
        q2 = sync_utils._quarantine_file(f2, reason="../../escape/reason")

    assert q1 is not None and q2 is not None
    assert q1.resolve().parent == qdir.resolve()
    assert q2.resolve().parent == qdir.resolve()
    assert q1 != q2
    assert q1.read_text() == "first"
    assert q2.read_text() == "second"


def test_cleanup_quarantine_rejects_negative_days_and_handles_toctou(tmp_path: Path, monkeypatch):
    qdir = tmp_path / "quarantine"
    qdir.mkdir()
    monkeypatch.setattr(sync_utils, "QUARANTINE_DIR", qdir)

    with pytest.raises(ValueError, match="max_age_days"):
        sync_utils.cleanup_quarantine(max_age_days=-1)

    # Simulate FileNotFoundError during stat() (concurrent deletion)
    f = qdir / "vanished.db"
    f.write_text("x")
    orig_stat = Path.stat

    def racing_stat(self, *args, **kwargs):
        if self.name == "vanished.db":
            raise FileNotFoundError("already removed")
        return orig_stat(self, *args, **kwargs)

    with patch.object(Path, "stat", racing_stat):
        assert sync_utils.cleanup_quarantine(max_age_days=30) == 0


def test_rsync_file_verified_case_insensitive_checksum_and_str_path(tmp_path: Path):
    host = _make_host()
    local_file = tmp_path / "sub" / "model.pth"
    expected_upper = "a1b2c3d4" * 8
    expected_upper = expected_upper.upper()

    def fake_run(cmd, **kwargs):
        local_file.write_bytes(b"weights")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    with (
        patch("subprocess.run", side_effect=fake_run),
        patch("app.distributed.sync_utils._compute_checksum", return_value=expected_upper.lower()),
    ):
        # Pass str path + uppercase expected checksum
        res = sync_utils.rsync_file_verified(
            host,
            "/remote/model.pth",
            str(local_file),  # type: ignore[arg-type]
            expected_checksum=expected_upper,
        )

    assert res.success is True
    assert res.verified is True
    assert res.checksum_matched is True
    assert res.quarantined is False


def test_rsync_file_and_directory_accept_str_paths_and_reject_non_positive_timeout(tmp_path: Path):
    host = _make_host()
    with pytest.raises(ValueError, match="timeout"):
        sync_utils.rsync_file(host, "/r/f", tmp_path / "f", timeout=0)
    with pytest.raises(ValueError, match="timeout"):
        sync_utils.rsync_directory(host, "/r/d", tmp_path / "d", timeout=-5)

    with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=b"", stderr=b"")):
        assert sync_utils.rsync_file(host, "/r/f", str(tmp_path / "dir1" / "f")) is True  # type: ignore[arg-type]
        assert sync_utils.rsync_directory(host, "/r/d", str(tmp_path / "dir2")) is True  # type: ignore[arg-type]


def test_rsync_push_file_accepts_str_path_and_verified_normalizes_checksum_case(tmp_path: Path):
    host = _make_host()
    local_file = tmp_path / "push.db"
    local_file.write_bytes(b"db-data")
    hex_hash = "deadbeef" * 8

    with (
        patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=b"", stderr=b"")),
        patch("app.distributed.sync_utils._compute_checksum", return_value=hex_hash.lower()),
        patch("app.distributed.sync_utils._fetch_remote_checksum", return_value=hex_hash.upper()),
    ):
        assert sync_utils.rsync_push_file(host, str(local_file), "/r/push.db") is True  # type: ignore[arg-type]
        res = sync_utils.rsync_push_file_verified(host, str(local_file), "/r/push.db")  # type: ignore[arg-type]

    assert res.success is True
    assert res.verified is True
    assert res.checksum_matched is True


def test_async_rsync_kills_and_reaps_subprocess_on_cancellation(tmp_path: Path):
    host = _make_host()
    mock_proc = MagicMock()
    mock_proc.returncode = None
    mock_proc.kill = MagicMock()
    mock_proc.wait = AsyncMock(return_value=-9)

    async def slow_communicate():
        await asyncio.sleep(10)
        return (b"", b"")

    mock_proc.communicate = slow_communicate

    async def _run():
        with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=mock_proc)):
            task = asyncio.create_task(
                sync_utils.rsync_file_async(host, "/r/f", tmp_path / "f", timeout=10)
            )
            await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(_run())
    mock_proc.kill.assert_called_once()
    mock_proc.wait.assert_awaited_once()


def test_async_fetch_remote_checksum_quotes_path_and_reaps_on_cancel():
    host = _make_host()
    mock_proc = MagicMock()
    mock_proc.returncode = None
    mock_proc.kill = MagicMock()
    mock_proc.wait = AsyncMock(return_value=-9)

    async def slow_communicate():
        await asyncio.sleep(10)
        return (b"", b"")

    mock_proc.communicate = slow_communicate
    captured_args: list[str] = []

    async def fake_exec(*args, **kwargs):
        captured_args.extend(args)
        return mock_proc

    async def _run():
        with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
            task = asyncio.create_task(
                sync_utils._fetch_remote_checksum_async(host, "/tmp/bad'path;id", timeout=10)
            )
            await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(_run())
    assert shlex.quote("/tmp/bad'path;id") in captured_args[-1]
    mock_proc.kill.assert_called_once()
    mock_proc.wait.assert_awaited_once()


def test_rsync_directory_verified_counts_modified_files_not_just_new(tmp_path: Path):
    host = _make_host()
    local_dir = tmp_path / "syncdir"
    local_dir.mkdir()
    existing = local_dir / "games.db"
    existing.write_bytes(b"old")

    def fake_run(cmd, **kwargs):
        # Overwrite existing file with larger payload
        existing.write_bytes(b"updated-much-larger-payload")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    with patch("subprocess.run", side_effect=fake_run):
        res = sync_utils.rsync_directory_verified(host, "/remote/syncdir", local_dir)

    assert res.success is True
    assert res.bytes_transferred == len(b"updated-much-larger-payload")


def test_rsync_file_verified_empty_whitespace_checksum_treated_as_missing(tmp_path: Path):
    host = _make_host()
    local_file = tmp_path / "f.bin"

    def fake_run(cmd, **kwargs):
        local_file.write_bytes(b"ok")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    with (
        patch("subprocess.run", side_effect=fake_run),
        patch("app.distributed.sync_utils._fetch_remote_checksum", return_value=None),
    ):
        res = sync_utils.rsync_file_verified(
            host, "/r/f.bin", local_file, expected_checksum="   "
        )

    assert res.success is True
    assert res.verified is False
    assert res.quarantined is False
    assert local_file.exists()


def test_rsync_file_verified_timeout_reports_clean_error(tmp_path: Path):
    host = _make_host()
    with (
        patch("app.distributed.sync_utils._fetch_remote_checksum", return_value="a" * 64),
        patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="rsync", timeout=5)),
    ):
        res = sync_utils.rsync_file_verified(host, "/r/f", str(tmp_path / "f"), timeout=5)  # type: ignore[arg-type]

    assert res.success is False
    assert "timed out" in res.error.lower()
