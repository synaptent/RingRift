"""Tests for atomic local backup staging & quoted remote commands in OWCPushDaemon,
and bounded timeout + subprocess reaping on timeout/cancellation in
ExternalDriveSyncDaemon.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config.cluster_config import ExternalStorageConfig
from app.coordination.external_drive_sync import (
    ExternalDriveSyncConfig,
    ExternalDriveSyncDaemon,
)
from app.coordination.owc_push_daemon import OWCPushConfig, OWCPushDaemon


@pytest.mark.asyncio
async def test_owc_push_local_stages_atomically_preserves_mode_fsyncs_and_keeps_existing_on_error(
    tmp_path: Path,
) -> None:
    src = tmp_path / "src" / "hex8_2p.npz"
    src.parent.mkdir()
    src.write_bytes(b"FRESH_NPZ_BYTES")
    os.chmod(src, 0o600)

    dest = tmp_path / "owc" / "hex8_2p.npz"
    dest.parent.mkdir()
    dest.write_bytes(b"EXISTING_GOOD_BACKUP")
    os.chmod(dest, 0o644)

    daemon = OWCPushDaemon(OWCPushConfig(enabled=True, owc_base_path=str(tmp_path / "owc")))

    # 1. Mid-copy failure must NOT truncate EXISTING_GOOD_BACKUP
    def failing_copy(s, d, *args, **kwargs):
        Path(d).write_bytes(b"PARTIAL_GARBAGE")
        raise OSError("external drive disconnected")

    with patch.object(shutil, "copy2", side_effect=failing_copy):
        ok_fail = await daemon._push_local(src, str(dest))

    assert ok_fail is False
    assert dest.read_bytes() == b"EXISTING_GOOD_BACKUP"
    assert list(dest.parent.iterdir()) == [dest]

    # 2. Successful copy fsyncs, preserves 0644 mode, and leaves no temp dirs
    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def track_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    with patch("os.fsync", side_effect=track_fsync):
        ok_good = await daemon._push_local(src, str(dest))

    assert ok_good is True
    assert dest.read_bytes() == b"FRESH_NPZ_BYTES"
    assert (dest.stat().st_mode & 0o777) == 0o644
    assert len(fsync_calls) >= 1
    assert list(dest.parent.iterdir()) == [dest]

    # 3. Same-file copy succeeds cleanly without raising SameFileError
    assert await daemon._push_local(dest, str(dest)) is True


@pytest.mark.asyncio
async def test_owc_push_remote_quotes_dest_dir_and_ssh_key_and_omits_s_flag(
    tmp_path: Path,
) -> None:
    src = tmp_path / "hex8_2p.npz"
    src.write_bytes(b"payload")
    key_path = tmp_path / "my keys" / "id ed25519"
    dest_path = "/Volumes/Bob's Drive/training/hex8_2p.npz"

    daemon = OWCPushDaemon(
        OWCPushConfig(
            enabled=True,
            owc_host="mac-studio",
            owc_user="backup",
            owc_ssh_key=str(key_path),
        )
    )

    seen_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs):
        seen_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    with patch("app.coordination.owc_push_daemon.subprocess.run", side_effect=fake_run):
        ok = await daemon._push_remote(src, dest_path)

    assert ok is True
    assert len(seen_cmds) == 2

    # 1. mkdir remote command must be valid POSIX shell even with apostrophe in path
    mkdir_remote_cmd = seen_cmds[0][-1]
    syntax_check = subprocess.run(["/bin/sh", "-n", "-c", mkdir_remote_cmd], capture_output=True)
    assert syntax_check.returncode == 0, syntax_check.stderr.decode(errors="replace")

    # 2. rsync must NOT pass -s/--protect-args (macOS openrsync rejects -s), and must quote ssh key
    rsync_cmd = seen_cmds[1]
    assert "-s" not in rsync_cmd
    assert "--protect-args" not in rsync_cmd
    e_idx = rsync_cmd.index("-e")
    assert f"'{key_path}'" in rsync_cmd[e_idx + 1]


@pytest.mark.asyncio
async def test_external_drive_sync_s3_methods_reap_on_timeout_and_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")

    storage = ExternalStorageConfig(
        host="local",
        path=str(tmp_path),
        receive_games=True,
        receive_npz=True,
        receive_models=True,
    )
    default_cfg = ExternalDriveSyncConfig()
    assert default_cfg.s3_sync_timeout == 21600
    assert default_cfg.s3_sync_timeout > default_cfg.rsync_timeout

    daemon = ExternalDriveSyncDaemon(
        config=ExternalDriveSyncConfig(rsync_timeout=5, s3_sync_timeout=21600),
        storage_config=storage,
    )

    for method in (daemon._sync_npz_from_s3, daemon._sync_models_from_s3):
        # Verify the generous s3_sync_timeout (not rsync_timeout) is passed
        seen_timeouts: list[float | None] = []
        ok_proc = AsyncMock()
        ok_proc.returncode = 0
        ok_proc.communicate = AsyncMock(return_value=(b"", b""))

        async def record_timeout(proc, *, timeout=None, _seen=seen_timeouts, **_kwargs):
            _seen.append(timeout)
            return await proc.communicate()

        with (
            patch("asyncio.create_subprocess_exec", return_value=ok_proc),
            patch(
                "app.coordination.external_drive_sync.communicate_or_kill",
                side_effect=record_timeout,
            ),
        ):
            await method()
        assert seen_timeouts == [21600]

        # Timeout must kill, await wait(), and increment sync_errors
        errors_before = daemon._sync_stats["sync_errors"]
        t_proc = AsyncMock()
        t_proc.returncode = None
        t_proc.kill = MagicMock()
        t_proc.wait = AsyncMock(return_value=-9)
        t_proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError())
        with patch("asyncio.create_subprocess_exec", return_value=t_proc):
            await method()
        assert daemon._sync_stats["sync_errors"] == errors_before + 1
        t_proc.kill.assert_called_once()
        t_proc.wait.assert_awaited_once()

        # Cancellation must kill, await wait(), and propagate CancelledError
        c_proc = AsyncMock()
        c_proc.returncode = None
        c_proc.kill = MagicMock()
        c_proc.wait = AsyncMock(return_value=-9)
        c_proc.communicate = AsyncMock(side_effect=asyncio.CancelledError())
        with (
            patch("asyncio.create_subprocess_exec", return_value=c_proc),
            pytest.raises(asyncio.CancelledError),
        ):
            await method()
        c_proc.kill.assert_called_once()
        c_proc.wait.assert_awaited_once()
