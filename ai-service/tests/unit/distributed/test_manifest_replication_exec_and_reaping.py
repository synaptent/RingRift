"""Tests for create_subprocess_exec with safe quoting, macOS+Linux checksum fallback,
subprocess reaping on timeout/cancellation, and fsync + mode preservation in
app.distributed.manifest_replication.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.distributed.manifest_replication import ManifestReplicator, ReplicaHost


def _make_manifest_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute("CREATE TABLE synced_games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO synced_games VALUES ('g1')")
        conn.commit()


@pytest.mark.asyncio
async def test_replicate_to_host_uses_exec_with_quoted_paths_and_macos_checksum_fallback(
    tmp_path: Path,
) -> None:
    local_db = tmp_path / "cluster_manifest.db"
    _make_manifest_db(local_db)
    host = ReplicaHost(
        name="mac-replica",
        ssh_host="10.0.0.5",
        ssh_user="ubuntu",
        remote_path="/data/my manifests/cluster_manifest.db",
    )
    replicator = ManifestReplicator(local_db, [host])

    exec_calls: list[tuple[str, ...]] = []
    shipped_digest: dict[str, str] = {}

    async def fake_exec(*cmd: str, **_kwargs):
        exec_calls.append(cmd)
        proc = AsyncMock()
        proc.returncode = 0
        if cmd[0] == "rsync":
            src_snapshot = Path(cmd[-2])
            shipped_digest["sha"] = hashlib.sha256(src_snapshot.read_bytes()).hexdigest()
            proc.communicate = AsyncMock(return_value=(b"", b""))
        elif cmd[0] == "ssh" and "shasum" in cmd[-1]:
            proc.communicate = AsyncMock(
                return_value=((shipped_digest["sha"] + "\n").encode(), b"")
            )
        else:
            proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    def forbid_shell(*_args, **_kwargs):
        raise AssertionError("create_subprocess_shell must not be used")

    with (
        patch("asyncio.create_subprocess_shell", side_effect=forbid_shell),
        patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
    ):
        ok = await replicator._replicate_to_host(host)

    assert ok is True
    assert len(exec_calls) == 3
    # 1. mkdir via ssh exec with quoted remote path
    assert exec_calls[0][0] == "ssh"
    assert "'/data/my manifests/cluster_manifest.db'" in exec_calls[0][-1]
    # 2. rsync via exec (no shell, and no -s/--protect-args for macOS openrsync & ~/ compatibility)
    assert exec_calls[1][0] == "rsync"
    assert "-s" not in exec_calls[1]
    assert "--protect-args" not in exec_calls[1]
    # 3. checksum via ssh exec supporting both sha256sum and shasum -a 256
    assert exec_calls[2][0] == "ssh"
    assert "sha256sum" in exec_calls[2][-1]
    assert "shasum -a 256" in exec_calls[2][-1]


@pytest.mark.asyncio
async def test_manifest_replication_kills_and_reaps_on_timeout_and_cancellation(
    tmp_path: Path,
) -> None:
    local_db = tmp_path / "cluster_manifest.db"
    _make_manifest_db(local_db)
    host = ReplicaHost(
        name="node1",
        ssh_host="10.0.0.6",
        ssh_user="ubuntu",
        remote_path="/data/cluster_manifest.db",
    )
    replicator = ManifestReplicator(local_db, [host])

    def forbid_shell(*_args, **_kwargs):
        raise AssertionError("create_subprocess_shell must not be used")

    for method in (
        replicator._get_remote_manifest_info,
        replicator._recover_from_host,
        replicator._replicate_to_host,
    ):
        # Timeout must kill and await wait()
        t_proc = AsyncMock()
        t_proc.returncode = None
        t_proc.kill = MagicMock()
        t_proc.wait = AsyncMock(return_value=-9)
        t_proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError())
        with (
            patch("asyncio.create_subprocess_shell", side_effect=forbid_shell),
            patch("asyncio.create_subprocess_exec", return_value=t_proc),
        ):
            res = await method(host)
        assert not res
        t_proc.kill.assert_called_once()
        t_proc.wait.assert_awaited_once()

        # Cancellation must kill, await wait(), and re-raise CancelledError
        c_proc = AsyncMock()
        c_proc.returncode = None
        c_proc.kill = MagicMock()
        c_proc.wait = AsyncMock(return_value=-9)
        c_proc.communicate = AsyncMock(side_effect=asyncio.CancelledError())
        with (
            patch("asyncio.create_subprocess_shell", side_effect=forbid_shell),
            patch("asyncio.create_subprocess_exec", return_value=c_proc),
            pytest.raises(asyncio.CancelledError),
        ):
            await method(host)
        c_proc.kill.assert_called_once()
        c_proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_backup_to_external_drive_and_install_manifest_preserve_mode_and_fsync(
    tmp_path: Path,
) -> None:
    local_db = tmp_path / "local" / "cluster_manifest.db"
    _make_manifest_db(local_db)
    os.chmod(local_db, 0o644)

    ext_db = tmp_path / "ext" / "cluster_manifest.db"
    _make_manifest_db(ext_db)
    os.chmod(ext_db, 0o644)

    replicator = ManifestReplicator(local_db, [], external_backup_path=ext_db)

    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def track_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    with patch("os.fsync", side_effect=track_fsync):
        ok = await replicator._backup_to_external_drive()

    assert ok is True
    assert (ext_db.stat().st_mode & 0o777) == 0o644
    assert len(fsync_calls) >= 1

    # Installing a staged DB over local_db must also fsync and preserve 0644
    fsync_calls.clear()
    staged = tmp_path / "local" / "staged.db"
    _make_manifest_db(staged)
    os.chmod(staged, 0o600)

    with patch("os.fsync", side_effect=track_fsync):
        replicator._install_validated_local_manifest(staged)

    assert (local_db.stat().st_mode & 0o777) == 0o644
    assert len(fsync_calls) >= 1
