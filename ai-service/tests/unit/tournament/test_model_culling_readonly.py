"""Regression tests for read-only SQLite handling in ModelCullingController."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from app.tournament.model_culling import ModelCullingController


def _create_closed_wal_elo_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                rating REAL NOT NULL,
                games_played INTEGER NOT NULL,
                archived_at REAL,
                archive_reason TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO elo_ratings VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("active_model", "square8", 2, 1650.0, 30, None, None),
        )
        conn.execute(
            "INSERT INTO elo_ratings VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("archived_model", "square8", 2, 1400.0, 25, 1700000000.0, "culled"),
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    Path(f"{db_path}-wal").unlink(missing_ok=True)
    Path(f"{db_path}-shm").unlink(missing_ok=True)


def test_readonly_methods_do_not_create_missing_db(tmp_path: Path) -> None:
    """Read-only Elo queries must return empty without creating a missing DB file."""
    missing_db = tmp_path / "missing_elo.db"
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    culler = ModelCullingController(missing_db, model_dir)

    assert culler.get_models_for_config("square8_2p") == []
    assert not missing_db.exists()

    assert culler.get_archive_stats() == {"total_archived": 0, "by_config": {}}
    assert not missing_db.exists()

    manifest_path = culler.export_cull_manifest()
    assert not missing_db.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["archived_ids"] == []
    assert manifest["total_count"] == 0


def test_readonly_methods_preserve_wal_beside_empty_db(tmp_path: Path) -> None:
    """Opening a 0-byte DB beside a pending -wal sidecar must fail without deleting -wal."""
    db_path = tmp_path / "elo.db"
    wal_path = Path(f"{db_path}-wal")
    db_path.write_bytes(b"")
    wal_bytes = b"pending-wal-frames-do-not-delete"
    wal_path.write_bytes(wal_bytes)

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    culler = ModelCullingController(db_path, model_dir)

    with pytest.raises(sqlite3.OperationalError):
        culler.get_models_for_config("square8_2p")
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    with pytest.raises(sqlite3.OperationalError):
        culler.get_archive_stats()
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    with pytest.raises(sqlite3.OperationalError):
        culler.export_cull_manifest()
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


def test_readonly_methods_read_closed_wal_db_with_query_only(
    tmp_path: Path,
) -> None:
    """Read-only queries must read a closed WAL DB and enforce PRAGMA query_only."""
    db_path = tmp_path / "elo.db"
    _create_closed_wal_elo_db(db_path)

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    culler = ModelCullingController(db_path, model_dir)

    conn = culler._get_readonly_db_connection()
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM elo_ratings")
    finally:
        conn.close()

    models = culler.get_models_for_config("square8_2p")
    assert [m.model_id for m in models] == ["active_model"]
    assert models[0].elo == 1650.0

    stats = culler.get_archive_stats()
    assert stats == {"total_archived": 1, "by_config": {"square8_2p": 1}}

    manifest_path = culler.export_cull_manifest()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["archived_ids"] == ["archived_model"]
    assert manifest["total_count"] == 1


def test_get_models_for_config_recovers_delete_mode_hot_journal(tmp_path: Path) -> None:
    """Read-only queries must still read a DELETE-mode DB left with a crashed hot -journal."""
    db_path = tmp_path / "hot.db"
    journal_path = Path(f"{db_path}-journal")

    helper = (
        "import os, sqlite3, sys\n"
        "conn = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
        "conn.execute('PRAGMA journal_mode=DELETE')\n"
        "conn.execute('CREATE TABLE elo_ratings ("
        "participant_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, "
        "rating REAL, games_played INTEGER)')\n"
        "conn.execute(\"INSERT INTO elo_ratings VALUES ('committed', 'square8', 2, 1600.0, 25)\")\n"
        "conn.execute('BEGIN IMMEDIATE')\n"
        "conn.execute(\"INSERT INTO elo_ratings VALUES ('uncommitted', 'square8', 2, 1700.0, 30)\")\n"
        "os._exit(0)\n"
    )
    proc = subprocess.run([sys.executable, "-c", helper, str(db_path)], check=False)
    assert proc.returncode == 0
    assert journal_path.exists() and journal_path.stat().st_size > 0

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    culler = ModelCullingController(db_path, model_dir)
    models = culler.get_models_for_config("square8_2p")
    assert [m.model_id for m in models] == ["committed"]
    assert models[0].elo == 1600.0
