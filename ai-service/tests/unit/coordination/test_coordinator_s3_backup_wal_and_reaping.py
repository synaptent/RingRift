"""Tests for WAL-complete SQLite snapshots, WAL-inclusive size/mtime checks,
fail-closed temp-space/0-byte guards, and subprocess reaping in scripts/coordinator_s3_backup.py.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
import time
from collections import namedtuple
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from scripts import coordinator_s3_backup
from scripts.coordinator_s3_backup import CoordinatorS3Backup, S3BackupConfig

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


def _make_small_main_wal_db(db_path: Path, row_count: int = 40) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, payload TEXT)")
    conn.executemany(
        "INSERT INTO games VALUES (?, ?)",
        [(f"g{i}", "x" * 600) for i in range(row_count)],
    )
    conn.commit()
    assert db_path.stat().st_size < 10000
    assert db_path.with_name(f"{db_path.name}-wal").stat().st_size > 0
    return conn


@pytest.mark.asyncio
async def test_backup_databases_snapshots_wal_db_even_when_main_file_under_10kb(
    tmp_path: Path,
) -> None:
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    db_path = games_dir / "canonical_hex8_2p.db"
    writer = _make_small_main_wal_db(db_path, row_count=40)

    cfg = S3BackupConfig(
        s3_bucket="test-bucket",
        owc_base=tmp_path / "no_owc",
        local_games=games_dir,
    )
    backup = CoordinatorS3Backup(cfg)
    uploaded_payloads: list[bytes] = []

    async def fake_exec(*cmd, **_kwargs):
        proc = MagicMock()
        if cmd[:3] == ("aws", "s3api", "head-object"):
            proc.returncode = 1
            proc.communicate = AsyncMock(return_value=(b"", b"Not Found"))
        elif cmd[:3] == ("aws", "s3", "cp"):
            uploaded_payloads.append(Path(cmd[3]).read_bytes())
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
        else:
            raise AssertionError(f"Unexpected cmd: {cmd}")
        return proc

    try:
        with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
            res = await backup._backup_databases(dry_run=False)

        assert res["uploaded"] == 1
        assert res["errors"] == []
        assert len(uploaded_payloads) == 1
        assert res["bytes"] == len(uploaded_payloads[0])

        restored = tmp_path / "restored.db"
        restored.write_bytes(uploaded_payloads[0])
        with closing(sqlite3.connect(restored)) as conn:
            ids = {row[0] for row in conn.execute("SELECT game_id FROM games").fetchall()}
        assert ids == {f"g{i}" for i in range(40)}

        # Same size AND newer S3 LastModified -> skip upload
        snap_size = len(uploaded_payloads[0])

        async def fake_exec_unchanged(*cmd, **_kwargs):
            proc = MagicMock()
            if cmd[:3] == ("aws", "s3api", "head-object"):
                proc.returncode = 0
                payload = json.dumps(
                    {
                        "ContentLength": snap_size,
                        "LastModified": "2099-01-01T00:00:00+00:00",
                    }
                ).encode()
                proc.communicate = AsyncMock(return_value=(payload, b""))
            else:
                raise AssertionError(f"Should not upload unchanged DB: {cmd}")
            return proc

        with patch("asyncio.create_subprocess_exec", side_effect=fake_exec_unchanged):
            assert await backup._s3_sync_file(db_path, "consolidated/databases/canonical_hex8_2p.db", False) is False

        # Same size BUT older S3 LastModified (WAL updated in-place) -> must re-upload
        async def fake_exec_stale_remote(*cmd, **_kwargs):
            proc = MagicMock()
            if cmd[:3] == ("aws", "s3api", "head-object"):
                proc.returncode = 0
                payload = json.dumps(
                    {
                        "ContentLength": snap_size,
                        "LastModified": "2020-01-01T00:00:00+00:00",
                    }
                ).encode()
                proc.communicate = AsyncMock(return_value=(payload, b""))
            elif cmd[:3] == ("aws", "s3", "cp"):
                uploaded_payloads.append(Path(cmd[3]).read_bytes())
                proc.returncode = 0
                proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        with patch("asyncio.create_subprocess_exec", side_effect=fake_exec_stale_remote):
            assert await backup._s3_sync_file(db_path, "consolidated/databases/canonical_hex8_2p.db", False) is True
        assert len(uploaded_payloads) == 2
    finally:
        writer.close()


@pytest.mark.asyncio
async def test_backup_databases_fails_closed_on_zero_byte_db_beside_wal_and_low_temp_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    broken_db = games_dir / "canonical_broken.db"
    broken_wal = games_dir / "canonical_broken.db-wal"
    wal_bytes = b"coord-wal-bytes" * 1024
    broken_db.write_bytes(b"")
    broken_wal.write_bytes(wal_bytes)

    cfg = S3BackupConfig(
        s3_bucket="test-bucket",
        owc_base=tmp_path / "no_owc",
        local_games=games_dir,
    )
    backup = CoordinatorS3Backup(cfg)
    cp_calls: list[tuple[str, ...]] = []

    async def fake_exec(*cmd, **_kwargs):
        proc = MagicMock()
        if cmd[:3] == ("aws", "s3api", "head-object"):
            proc.returncode = 1
            proc.communicate = AsyncMock(return_value=(b"", b"404"))
        else:
            cp_calls.append(cmd)
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
        res = await backup._backup_databases(dry_run=False)

    assert cp_calls == []
    assert res["uploaded"] == 0
    assert any("canonical_broken.db" in e for e in res["errors"])
    assert broken_wal.read_bytes() == wal_bytes

    # Low temp space on a valid WAL DB must also fail closed without aws s3 cp
    broken_db.unlink()
    broken_wal.unlink()
    live_db = games_dir / "canonical_live.db"
    writer = _make_small_main_wal_db(live_db, row_count=40)
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: _DiskUsage(total=1024 * 1024, used=1024 * 1024 - 1024, free=1024),
    )
    try:
        with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
            res2 = await backup._backup_databases(dry_run=False)
    finally:
        writer.close()

    assert cp_calls == []
    assert res2["uploaded"] == 0
    assert any("canonical_live.db" in e for e in res2["errors"])


@pytest.mark.asyncio
async def test_s3_sync_file_reaps_subprocess_on_timeout_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "canonical_hex8_2p.pth"
    f.write_bytes(b"MODEL" * 100)
    backup = CoordinatorS3Backup(S3BackupConfig(s3_bucket="test-bucket"))

    def _make_hanging(*, cancel: bool = False) -> MagicMock:
        proc = MagicMock()
        proc.returncode = None
        proc.kill = MagicMock()
        proc.wait = AsyncMock(return_value=-9)

        async def comm():
            if cancel:
                raise asyncio.CancelledError()
            await asyncio.sleep(10)
            return b"", b""

        proc.communicate = comm
        return proc

    real_wait_for = asyncio.wait_for

    async def fast_wait_for(coro, timeout=None):
        return await real_wait_for(coro, timeout=0.02)

    monkeypatch.setattr(coordinator_s3_backup.asyncio, "wait_for", fast_wait_for)

    timeout_proc = _make_hanging()

    async def exec_timeout(*cmd, **_kwargs):
        if cmd[:3] == ("aws", "s3api", "head-object"):
            p = MagicMock()
            p.returncode = 1
            p.communicate = AsyncMock(return_value=(b"", b"404"))
            return p
        return timeout_proc

    with (
        patch("asyncio.create_subprocess_exec", side_effect=exec_timeout),
        pytest.raises(asyncio.TimeoutError),
    ):
        await backup._s3_sync_file(f, "consolidated/models/canonical_hex8_2p.pth", False)
    timeout_proc.kill.assert_called_once()
    timeout_proc.wait.assert_awaited_once()

    cancel_proc = _make_hanging(cancel=True)

    async def exec_cancel(*cmd, **_kwargs):
        if cmd[:3] == ("aws", "s3api", "head-object"):
            p = MagicMock()
            p.returncode = 1
            p.communicate = AsyncMock(return_value=(b"", b"404"))
            return p
        return cancel_proc

    with (
        patch("asyncio.create_subprocess_exec", side_effect=exec_cancel),
        pytest.raises(asyncio.CancelledError),
    ):
        await backup._s3_sync_file(f, "consolidated/models/canonical_hex8_2p.pth", False)
    cancel_proc.kill.assert_called_once()
    cancel_proc.wait.assert_awaited_once()
