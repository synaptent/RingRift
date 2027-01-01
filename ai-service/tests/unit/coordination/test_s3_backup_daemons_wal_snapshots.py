"""Tests for WAL-complete SQLite snapshots and fail-closed temp-space guards
in S3PushDaemon, UnifiedBackupDaemon, and SelfplayUploadDaemon.
"""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import time
from collections import namedtuple
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination.s3_push_daemon import S3PushConfig, S3PushDaemon
from app.coordination.selfplay_upload_daemon import (
    SelfplayUploadConfig,
    SelfplayUploadDaemon,
)
from app.coordination.unified_backup_daemon import BackupConfig, UnifiedBackupDaemon

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


def _make_wal_db(
    db_path: Path,
    base_rows: list[tuple[str, str]],
    wal_rows: list[tuple[str, str]],
) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, winner TEXT)")
    conn.executemany("INSERT INTO games VALUES (?, ?)", base_rows)
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.executemany("INSERT INTO games VALUES (?, ?)", wal_rows)
    conn.commit()
    wal = db_path.with_name(f"{db_path.name}-wal")
    assert wal.exists() and wal.stat().st_size > 0
    return conn


def _read_game_ids_from_bytes(tmp_path: Path, name: str, payload: bytes) -> set[str]:
    out = tmp_path / name
    out.write_bytes(payload)
    with closing(sqlite3.connect(out)) as conn:
        return {row[0] for row in conn.execute("SELECT game_id FROM games").fetchall()}


@pytest.mark.asyncio
async def test_s3_push_daemon_snapshots_wal_db_and_detects_wal_only_mtime_updates(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "canonical_hex8_2p.db"
    writer = _make_wal_db(
        db_path,
        base_rows=[("g1", "p1")],
        wal_rows=[("g2", "p2"), ("g3", "p3")],
    )
    daemon = S3PushDaemon(S3PushConfig(bucket="test-bucket", region="us-east-1", enabled=True))
    uploaded_payloads: list[bytes] = []

    def fake_run(cmd: list[str], **_kwargs):
        uploaded_payloads.append(Path(cmd[3]).read_bytes())
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    try:
        with patch("app.coordination.s3_push_daemon.subprocess.run", side_effect=fake_run):
            ok1 = await daemon._push_if_modified(db_path, "consolidated/games/canonical_hex8_2p.db")
            assert ok1 is True
            assert _read_game_ids_from_bytes(tmp_path, "snap1.db", uploaded_payloads[-1]) == {
                "g1",
                "g2",
                "g3",
            }

            # Commit another WAL-only row (main .db mtime unchanged; -wal mtime advances)
            time.sleep(0.02)
            writer.execute("INSERT INTO games VALUES (?, ?)", ("g4", "p4"))
            writer.commit()

            ok2 = await daemon._push_if_modified(db_path, "consolidated/games/canonical_hex8_2p.db")
            assert ok2 is True
            assert _read_game_ids_from_bytes(tmp_path, "snap2.db", uploaded_payloads[-1]) == {
                "g1",
                "g2",
                "g3",
                "g4",
            }
    finally:
        writer.close()


@pytest.mark.asyncio
async def test_s3_push_daemon_fails_closed_on_zero_byte_db_beside_wal_and_low_temp_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon = S3PushDaemon(S3PushConfig(bucket="test-bucket", region="us-east-1", enabled=True))

    broken_db = tmp_path / "broken.db"
    broken_wal = tmp_path / "broken.db-wal"
    wal_bytes = b"preserved-wal-payload" * 32
    broken_db.write_bytes(b"")
    broken_wal.write_bytes(wal_bytes)

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    with patch("app.coordination.s3_push_daemon.subprocess.run", side_effect=fake_run):
        assert await daemon._push_if_modified(broken_db, "consolidated/games/broken.db") is False
    assert calls == []
    assert daemon._push_stats.push_errors == 1
    assert broken_wal.read_bytes() == wal_bytes

    live_db = tmp_path / "live.db"
    writer = _make_wal_db(live_db, [("g1", "p1")], [("g2", "p2")])
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: _DiskUsage(total=1024 * 1024, used=1024 * 1024 - 1024, free=1024),
    )
    try:
        with patch("app.coordination.s3_push_daemon.subprocess.run", side_effect=fake_run):
            assert await daemon._push_if_modified(live_db, "consolidated/games/live.db") is False
    finally:
        writer.close()

    assert calls == []
    assert daemon._push_stats.push_errors == 2


@pytest.mark.asyncio
async def test_unified_backup_daemon_push_to_s3_snapshots_wal_db_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon = UnifiedBackupDaemon(BackupConfig(enable_s3_backup=True, enable_owc_backup=False))

    db_path = tmp_path / "canonical_hex8_2p.db"
    writer = _make_wal_db(db_path, [("g1", "p1")], [("g2", "p2"), ("g3", "p3")])
    uploaded_payloads: list[bytes] = []

    def fake_run(cmd: list[str], **_kwargs):
        uploaded_payloads.append(Path(cmd[3]).read_bytes())
        return subprocess.CompletedProcess(cmd, returncode=0, stdout=b"", stderr=b"")

    try:
        with patch("app.coordination.unified_backup_daemon.subprocess.run", side_effect=fake_run):
            s3_key = await daemon._push_to_s3(db_path)
        assert s3_key == "consolidated/games/canonical_hex8_2p.db"
        assert _read_game_ids_from_bytes(tmp_path, "ub_snap.db", uploaded_payloads[0]) == {
            "g1",
            "g2",
            "g3",
        }
        assert daemon._backup_stats.total_bytes_synced == len(uploaded_payloads[0])

        # Low temp space fails closed without invoking aws s3 cp
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _path: _DiskUsage(total=1024 * 1024, used=1024 * 1024 - 1024, free=1024),
        )
        with patch("app.coordination.unified_backup_daemon.subprocess.run", side_effect=fake_run):
            assert await daemon._push_to_s3(db_path) is None
        assert len(uploaded_payloads) == 1
    finally:
        writer.close()

    # 0-byte DB beside non-empty -wal fails closed and preserves -wal
    monkeypatch.undo()
    broken_db = tmp_path / "broken_ub.db"
    broken_wal = tmp_path / "broken_ub.db-wal"
    wal_bytes = b"ub-wal-data" * 32
    broken_db.write_bytes(b"")
    broken_wal.write_bytes(wal_bytes)
    with patch("app.coordination.unified_backup_daemon.subprocess.run", side_effect=fake_run):
        assert await daemon._push_to_s3(broken_db) is None
    assert len(uploaded_payloads) == 1
    assert broken_wal.read_bytes() == wal_bytes


@pytest.mark.asyncio
async def test_selfplay_upload_daemon_upload_to_s3_snapshots_wal_db_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon = SelfplayUploadDaemon(
        SelfplayUploadConfig(
            upload_to_s3=True,
            upload_to_owc=False,
            s3_bucket="test-bucket",
        )
    )
    db_path = tmp_path / "selfplay_hex8_2p.db"
    writer = _make_wal_db(db_path, [("g1", "p1")], [("g2", "p2"), ("g3", "p3")])
    db_info = {"config_key": "hex8_2p", "game_count": 3, "checksum": "abc"}
    uploaded_payloads: list[bytes] = []

    def fake_run(cmd: list[str], **_kwargs):
        uploaded_payloads.append(Path(cmd[3]).read_bytes())
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    try:
        with (
            patch("app.coordination.selfplay_upload_daemon.subprocess.run", side_effect=fake_run),
            patch.object(daemon, "_emit_upload_event"),
        ):
            assert await daemon._upload_to_s3(db_path, db_info) is True
        assert _read_game_ids_from_bytes(tmp_path, "su_snap.db", uploaded_payloads[0]) == {
            "g1",
            "g2",
            "g3",
        }

        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _path: _DiskUsage(total=1024 * 1024, used=1024 * 1024 - 1024, free=1024),
        )
        with (
            patch("app.coordination.selfplay_upload_daemon.subprocess.run", side_effect=fake_run),
            patch.object(daemon, "_emit_upload_event"),
        ):
            assert await daemon._upload_to_s3(db_path, db_info) is False
        assert len(uploaded_payloads) == 1
    finally:
        writer.close()

    monkeypatch.undo()
    broken_db = tmp_path / "broken_su.db"
    broken_wal = tmp_path / "broken_su.db-wal"
    wal_bytes = b"su-wal-data" * 32
    broken_db.write_bytes(b"")
    broken_wal.write_bytes(wal_bytes)
    with (
        patch("app.coordination.selfplay_upload_daemon.subprocess.run", side_effect=fake_run),
        patch.object(daemon, "_emit_upload_event"),
    ):
        assert await daemon._upload_to_s3(broken_db, db_info) is False
    assert len(uploaded_payloads) == 1
    assert broken_wal.read_bytes() == wal_bytes
