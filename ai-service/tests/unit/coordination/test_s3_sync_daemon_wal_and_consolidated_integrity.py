"""Tests for SQLite WAL snapshot uploads, WAL-aware mtime tracking, 0-byte-beside-WAL
fail-closed handling, and per-(path, s3_key) push tracking in S3SyncDaemon.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination.s3_sync_daemon import S3SyncConfig, S3SyncDaemon


def _create_wal_db_with_uncheckpointed_row(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, label TEXT)")
    conn.execute("INSERT INTO games VALUES ('g1', 'base_row')")
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("INSERT INTO games VALUES ('g2', 'uncheckpointed_wal_row')")
    conn.commit()
    return conn


@pytest.mark.asyncio
async def test_s3_sync_daemon_snapshots_wal_db_before_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    monkeypatch.setenv("RINGRIFT_S3_SYNC_ENABLED", "true")
    monkeypatch.setenv("RINGRIFT_BASE_PATH", str(tmp_path))

    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)
    db_path = games_dir / "canonical_hex8_2p.db"
    conn = _create_wal_db_with_uncheckpointed_row(db_path)

    uploaded_copy = tmp_path / "uploaded.db"
    uploaded_modes: list[int] = []
    uploaded_sources: list[Path] = []

    def fake_run(cmd: list[str], **_kwargs):
        src = Path(cmd[3])
        uploaded_sources.append(src)
        uploaded_modes.append(src.stat().st_mode & 0o777)
        shutil.copy2(src, uploaded_copy)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    try:
        daemon = S3SyncDaemon(S3SyncConfig(enabled=True, s3_bucket="test-bucket"))
        with patch("app.coordination.s3_sync_daemon.subprocess.run", side_effect=fake_run):
            ok = await daemon._push_if_modified(db_path, "nodes/n1/games/canonical_hex8_2p.db")
    finally:
        conn.close()

    assert ok is True
    assert uploaded_copy.exists()
    assert uploaded_sources[0] != db_path
    assert uploaded_modes == [0o600]
    assert not uploaded_sources[0].exists()

    with sqlite3.connect(str(uploaded_copy)) as check:
        assert check.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        rows = dict(check.execute("SELECT game_id, label FROM games").fetchall())
    assert rows == {"g1": "base_row", "g2": "uncheckpointed_wal_row"}


@pytest.mark.asyncio
async def test_s3_sync_daemon_detects_wal_only_mtime_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    monkeypatch.setenv("RINGRIFT_S3_SYNC_ENABLED", "true")
    monkeypatch.setenv("RINGRIFT_BASE_PATH", str(tmp_path))

    db_path = tmp_path / "data" / "games" / "canonical_square8_2p.db"
    db_path.parent.mkdir(parents=True)
    conn = _create_wal_db_with_uncheckpointed_row(db_path)

    uploads: list[Path] = []

    def fake_run(cmd: list[str], **_kwargs):
        dest = tmp_path / f"upload_{len(uploads)}.db"
        shutil.copy2(Path(cmd[3]), dest)
        uploads.append(dest)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    try:
        daemon = S3SyncDaemon(S3SyncConfig(enabled=True, s3_bucket="test-bucket"))
        s3_key = "nodes/n1/games/canonical_square8_2p.db"
        with patch("app.coordination.s3_sync_daemon.subprocess.run", side_effect=fake_run):
            assert await daemon._push_if_modified(db_path, s3_key) is True
            assert len(uploads) == 1

            # Second write lives only in -wal while main .db mtime stays old
            old_main_mtime = db_path.stat().st_mtime - 50.0
            conn.execute("INSERT INTO games VALUES ('g3', 'second_wal_row')")
            conn.commit()
            os.utime(db_path, (old_main_mtime, old_main_mtime))
            wal_path = Path(f"{db_path}-wal")
            newer_mtime = old_main_mtime + 100.0
            os.utime(wal_path, (newer_mtime, newer_mtime))

            assert await daemon._push_if_modified(db_path, s3_key) is True
            assert len(uploads) == 2
    finally:
        conn.close()

    with sqlite3.connect(str(uploads[1])) as check:
        rows = dict(check.execute("SELECT game_id, label FROM games").fetchall())
    assert rows["g3"] == "second_wal_row"


@pytest.mark.asyncio
async def test_s3_sync_daemon_fails_closed_on_zero_byte_db_beside_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    monkeypatch.setenv("RINGRIFT_S3_SYNC_ENABLED", "true")
    monkeypatch.setenv("RINGRIFT_BASE_PATH", str(tmp_path))

    db_path = tmp_path / "logs" / "unified_elo.db"
    db_path.parent.mkdir(parents=True)
    db_path.write_bytes(b"")
    wal_path = Path(f"{db_path}-wal")
    wal_bytes = b"pending-wal-data" * 32
    wal_path.write_bytes(wal_bytes)

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    daemon = S3SyncDaemon(S3SyncConfig(enabled=True, s3_bucket="test-bucket"))
    with patch("app.coordination.s3_sync_daemon.subprocess.run", side_effect=fake_run):
        ok = await daemon._push_file(db_path, "nodes/n1/metadata/unified_elo.db")

    assert ok is False
    assert calls == []
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


@pytest.mark.asyncio
async def test_s3_sync_daemon_pushes_both_node_and_consolidated_npz_and_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RINGRIFT_S3_ENABLED", "1")
    monkeypatch.setenv("RINGRIFT_S3_SYNC_ENABLED", "true")
    monkeypatch.setenv("RINGRIFT_BASE_PATH", str(tmp_path))

    npz_path = tmp_path / "data" / "training" / "hex8_2p.npz"
    npz_path.parent.mkdir(parents=True)
    npz_path.write_bytes(b"npz-bytes")

    model_path = tmp_path / "models" / "canonical_hex8_2p.pth"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"model-bytes")

    pushed_uris: list[str] = []

    def fake_run(cmd: list[str], **_kwargs):
        pushed_uris.append(cmd[4])
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    daemon = S3SyncDaemon(
        S3SyncConfig(enabled=True, s3_bucket="test-bucket", use_node_namespacing=True)
    )
    daemon.node_id = "worker-a"

    with patch("app.coordination.s3_sync_daemon.subprocess.run", side_effect=fake_run):
        await daemon._sync_npz()
        await daemon._sync_models()
        # Second pass with unchanged files should push nothing
        await daemon._sync_npz()
        await daemon._sync_models()

    assert pushed_uris == [
        "s3://test-bucket/nodes/worker-a/training/hex8_2p.npz",
        "s3://test-bucket/consolidated/training/hex8_2p.npz",
        "s3://test-bucket/nodes/worker-a/models/canonical_hex8_2p.pth",
        "s3://test-bucket/consolidated/models/canonical_hex8_2p.pth",
    ]
