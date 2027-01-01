"""Tests for WAL-complete SQLite snapshots, error propagation, subprocess reaping,
and failed-backup promotion retention in scripts/s3_backup.py and S3BackupDaemon.
"""

from __future__ import annotations

import asyncio
import shutil
import sqlite3
import subprocess
from collections import namedtuple
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.s3_backup_daemon import BackupResult, S3BackupConfig, S3BackupDaemon
from scripts import s3_backup

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


def _make_wal_db(
    db_path: Path,
    base_rows: list[tuple[str, str]],
    wal_rows: list[tuple[str, str]],
) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, winner TEXT)")
    conn.executemany("INSERT INTO games VALUES (?, ?)", base_rows)
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.executemany("INSERT INTO games VALUES (?, ?)", wal_rows)
    conn.commit()
    assert db_path.with_name(f"{db_path.name}-wal").stat().st_size > 0
    return conn


def test_backup_databases_snapshots_wal_db_and_does_not_upload_raw_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(s3_backup, "AI_SERVICE_ROOT", tmp_path)
    games_dir = tmp_path / "data" / "games"
    db_path = games_dir / "canonical_hex8_2p.db"
    writer = _make_wal_db(db_path, [("g1", "p1")], [("g2", "p2"), ("g3", "p3")])

    uploaded: list[tuple[list[str], bytes]] = []

    def fake_run(cmd: list[str], dry_run: bool = False) -> tuple[bool, str]:
        assert not dry_run
        assert cmd[:3] == ["aws", "s3", "cp"]
        uploaded.append((cmd, Path(cmd[3]).read_bytes()))
        return True, f"upload: {cmd[3]} to {cmd[4]}\n"

    try:
        with (
            patch.object(s3_backup, "list_s3_objects", return_value={}),
            patch.object(s3_backup, "run_command", side_effect=fake_run),
        ):
            stats = s3_backup.backup_databases(dry_run=False)
    finally:
        writer.close()

    assert stats["uploaded"] == 1
    assert stats.get("failed", 0) == 0
    assert len(uploaded) == 1
    assert uploaded[0][0][4].endswith("/data/games/canonical_hex8_2p.db")

    restored = tmp_path / "restored.db"
    restored.write_bytes(uploaded[0][1])
    with closing(sqlite3.connect(restored)) as conn:
        ids = {row[0] for row in conn.execute("SELECT game_id FROM games").fetchall()}
    assert ids == {"g1", "g2", "g3"}


def test_backup_databases_fails_closed_on_zero_byte_db_beside_wal_and_low_temp_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(s3_backup, "AI_SERVICE_ROOT", tmp_path)
    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)

    broken_db = games_dir / "broken.db"
    broken_wal = games_dir / "broken.db-wal"
    wal_bytes = b"untouched-s3-backup-wal" * 32
    broken_db.write_bytes(b"")
    broken_wal.write_bytes(wal_bytes)

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], dry_run: bool = False) -> tuple[bool, str]:
        calls.append(cmd)
        return True, ""

    with (
        patch.object(s3_backup, "list_s3_objects", return_value={}),
        patch.object(s3_backup, "run_command", side_effect=fake_run),
    ):
        stats = s3_backup.backup_databases(dry_run=False)

    assert calls == []
    assert stats["uploaded"] == 0
    assert stats["failed"] == 1
    assert broken_wal.read_bytes() == wal_bytes

    # Low temp space on a valid WAL DB must also fail closed
    broken_db.unlink()
    broken_wal.unlink()
    live_db = games_dir / "live.db"
    writer = _make_wal_db(live_db, [("g1", "p1")], [("g2", "p2")])
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: _DiskUsage(total=1024 * 1024, used=1024 * 1024 - 1024, free=1024),
    )
    try:
        with (
            patch.object(s3_backup, "list_s3_objects", return_value={}),
            patch.object(s3_backup, "run_command", side_effect=fake_run),
        ):
            stats2 = s3_backup.backup_databases(dry_run=False)
    finally:
        writer.close()

    assert calls == []
    assert stats2["uploaded"] == 0
    assert stats2["failed"] == 1


def test_main_returns_nonzero_when_s3_sync_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(s3_backup, "AI_SERVICE_ROOT", tmp_path)
    (tmp_path / "models").mkdir(parents=True)
    monkeypatch.setattr(s3_backup, "s3_enabled", lambda: True)
    monkeypatch.setattr("sys.argv", ["s3_backup.py", "--models-only"])

    with patch.object(s3_backup, "run_command", return_value=(False, "AccessDenied")):
        rc = s3_backup.main()

    assert rc == 1


@pytest.mark.asyncio
async def test_s3_backup_daemon_reaps_subprocess_on_timeout_and_cancel() -> None:
    daemon = S3BackupDaemon(S3BackupConfig(backup_timeout_seconds=0.05))

    def _make_hanging_proc() -> MagicMock:
        proc = MagicMock()
        proc.returncode = None
        proc.kill = MagicMock()
        proc.wait = AsyncMock(return_value=-9)

        async def slow_comm():
            await asyncio.sleep(10)
            return (b"", b"")

        proc.communicate = slow_comm
        return proc

    timeout_proc = _make_hanging_proc()
    with patch("asyncio.create_subprocess_exec", return_value=timeout_proc):
        res = await daemon._run_backup_inner()

    assert res.success is False
    timeout_proc.kill.assert_called_once()
    timeout_proc.wait.assert_awaited_once()

    cancel_proc = MagicMock()
    cancel_proc.returncode = None
    cancel_proc.kill = MagicMock()
    cancel_proc.wait = AsyncMock(return_value=-9)
    cancel_proc.communicate = AsyncMock(side_effect=asyncio.CancelledError())

    with (
        patch("asyncio.create_subprocess_exec", return_value=cancel_proc),
        pytest.raises(asyncio.CancelledError),
    ):
        await daemon._run_backup_inner()

    cancel_proc.kill.assert_called_once()
    cancel_proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_s3_backup_daemon_requeues_promotions_and_backs_off_when_all_retries_fail() -> None:
    daemon = S3BackupDaemon(
        S3BackupConfig(debounce_seconds=60.0, retry_count=2, retry_delay_seconds=0.01)
    )
    promo = {"model_path": "/models/canonical_hex8_2p.pth", "timestamp": 100.0}
    daemon._pending_promotions = [promo]

    failed = BackupResult(success=False, uploaded_count=0, deleted_count=0, error_message="boom")
    with patch.object(daemon, "_run_backup", new=AsyncMock(return_value=failed)):
        await daemon._process_pending_backups()

    assert daemon._failed_backups == 1
    assert promo in daemon._pending_promotions
    assert daemon._next_retry_after > 0

    # Immediate next check_pending_backups cycle must wait for backoff cooldown
    with patch.object(daemon, "_process_pending_backups", new=AsyncMock()) as mock_process:
        await daemon._check_pending_backups()
        mock_process.assert_not_awaited()


def test_backup_databases_skips_unchanged_and_follows_linked_subfolders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(s3_backup, "AI_SERVICE_ROOT", tmp_path)
    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)

    # Unchanged DB in root
    unchanged_db = games_dir / "unchanged.db"
    with closing(sqlite3.connect(unchanged_db)) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('g1')")
        conn.commit()

    # Changed DB inside a symlinked subfolder
    external_dir = tmp_path / "external_drive"
    external_dir.mkdir()
    linked_db = external_dir / "linked.db"
    with closing(sqlite3.connect(linked_db)) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('g2')")
        conn.commit()
    (games_dir / "owc_link").symlink_to(external_dir)

    remote_objects = {
        "data/games/unchanged.db": {
            "Key": "data/games/unchanged.db",
            "Size": unchanged_db.stat().st_size,
            "LastModified": "2099-01-01T00:00:00+00:00",
        }
    }
    uploaded_keys: list[str] = []

    def fake_run(cmd: list[str], dry_run: bool = False) -> tuple[bool, str]:
        uploaded_keys.append(cmd[4])
        return True, f"upload: {cmd[3]} to {cmd[4]}\n"

    with (
        patch.object(s3_backup, "list_s3_objects", return_value=remote_objects),
        patch.object(s3_backup, "run_command", side_effect=fake_run),
    ):
        stats = s3_backup.backup_databases(dry_run=False)

    assert stats == {"uploaded": 1, "deleted": 0, "failed": 0}
    assert len(uploaded_keys) == 1
    assert uploaded_keys[0].endswith("/data/games/owc_link/linked.db")


def test_restore_from_s3_leaves_out_stale_sidecars_without_deleting_backup(
    tmp_path: Path,
) -> None:
    restore_dir = tmp_path / "restored"
    remote_objects = {
        "data/games/canonical.db": {
            "Key": "data/games/canonical.db",
            "Size": 8192,
            "LastModified": "2027-01-01T12:00:00+00:00",
        },
        "data/games/canonical.db-wal": {
            "Key": "data/games/canonical.db-wal",
            "Size": 4096,
            "LastModified": "2026-12-31T12:00:00+00:00",
        },
        "data/games/canonical.db-shm": {
            "Key": "data/games/canonical.db-shm",
            "Size": 32768,
            "LastModified": "2026-12-31T12:00:00+00:00",
        },
        "data/games/legacy_wal.db": {
            "Key": "data/games/legacy_wal.db",
            "Size": 4096,
            "LastModified": "2026-12-01T00:00:00+00:00",
        },
        "data/games/legacy_wal.db-wal": {
            "Key": "data/games/legacy_wal.db-wal",
            "Size": 4096,
            "LastModified": "2026-12-01T00:00:05+00:00",
        },
    }
    captured_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], dry_run: bool = False) -> tuple[bool, str]:
        captured_cmds.append(cmd)
        restore_dir.mkdir(parents=True, exist_ok=True)
        # Simulate standalone DELETE-mode DB with a stale -wal that somehow arrived
        standalone = restore_dir / "canonical.db"
        with closing(sqlite3.connect(standalone)) as conn:
            conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
            conn.execute("INSERT INTO games VALUES ('fresh')")
            conn.commit()
        (restore_dir / "canonical.db-wal").write_bytes(b"stale-wal-bytes")
        # Simulate legacy WAL-mode DB + matching WAL sidecar that should be kept
        legacy = restore_dir / "legacy_wal.db"
        w = _make_wal_db(legacy, [("old", "p1")], [("wal_row", "p2")])
        w.close()
        (restore_dir / "legacy_wal.db-wal").write_bytes(b"legacy-matching-wal")
        return True, "download: s3://b/data/games/canonical.db to canonical.db\n"

    with (
        patch.object(s3_backup, "list_s3_objects", return_value=remote_objects),
        patch.object(s3_backup, "run_command", side_effect=fake_run),
    ):
        downloaded, _ = s3_backup.restore_from_s3("data/games", restore_dir)

    assert downloaded == 1
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--delete" not in cmd
    # Older sidecars beside newer canonical.db must be excluded; matching legacy_wal.db-wal must NOT
    assert "--exclude" in cmd
    assert "canonical.db-wal" in cmd
    assert "canonical.db-shm" in cmd
    assert "legacy_wal.db-wal" not in cmd
    # Post-restore local prune removes mismatched -wal beside DELETE-mode canonical.db, keeps legacy
    assert not (restore_dir / "canonical.db-wal").exists()
    assert (restore_dir / "legacy_wal.db-wal").exists()
