"""Regression tests for read-only SQLite access in app.distributed.health_checks."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from app.distributed.health_checks import HealthChecker


def _create_db(db_path: Path, statements: list[str], *, wal: bool = False) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        if wal:
            conn.execute("PRAGMA journal_mode=WAL")
        for stmt in statements:
            conn.execute(stmt)
        conn.commit()
        if wal:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    if wal:
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{db_path}{suffix}")
            if sidecar.exists():
                sidecar.unlink()


def test_health_checks_preserve_pending_wal_beside_empty_db(tmp_path: Path) -> None:
    """Health probes must never unlink a pending -wal sidecar next to an empty DB."""
    merged_db = tmp_path / "merged.db"
    elo_db = tmp_path / "unified_elo.db"
    coord_db = tmp_path / "coordination.db"
    wal_payload = b"pending-wal-frame-bytes" * 4

    for db_path in (merged_db, elo_db, coord_db):
        db_path.write_bytes(b"")
        Path(f"{db_path}-wal").write_bytes(wal_payload)

    checker = HealthChecker(merged_db_path=merged_db)
    checker.elo_db_path = elo_db
    checker.coordinator_db_path = coord_db

    sync_health = checker.check_data_sync()
    eval_health = checker.check_evaluation()
    coord_health = checker.check_coordinator()

    assert sync_health.status == "error"
    assert eval_health.status == "error"
    assert coord_health.status == "error"

    for db_path in (merged_db, elo_db, coord_db):
        wal_path = Path(f"{db_path}-wal")
        assert wal_path.exists(), f"{wal_path.name} was deleted by health probe"
        assert wal_path.read_bytes() == wal_payload


def test_health_checks_read_closed_wal_dbs(tmp_path: Path) -> None:
    """Health probes must read closed WAL DBs cleanly via open_readonly_sqlite."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    merged_db = tmp_path / "merged.db"
    _create_db(
        merged_db,
        [
            "CREATE TABLE games (game_id TEXT PRIMARY KEY)",
            "INSERT INTO games VALUES ('g1'), ('g2')",
        ],
        wal=True,
    )

    elo_db = tmp_path / "unified_elo.db"
    _create_db(
        elo_db,
        [
            "CREATE TABLE match_history (id INTEGER PRIMARY KEY, timestamp TEXT)",
            f"INSERT INTO match_history (timestamp) VALUES ('{now_iso}')",
        ],
        wal=True,
    )

    coord_db = tmp_path / "coordination.db"
    _create_db(
        coord_db,
        [
            "CREATE TABLE tasks (id INTEGER PRIMARY KEY, last_heartbeat TEXT)",
            f"INSERT INTO tasks (last_heartbeat) VALUES ('{now_iso}')",
        ],
        wal=True,
    )

    checker = HealthChecker(merged_db_path=merged_db)
    checker.elo_db_path = elo_db
    checker.coordinator_db_path = coord_db

    sync_health = checker.check_data_sync()
    eval_health = checker.check_evaluation()
    coord_health = checker.check_coordinator()

    assert sync_health.healthy is True
    assert sync_health.status == "ok"
    assert sync_health.details["game_count"] == 2

    assert eval_health.healthy is True
    assert eval_health.status == "ok"
    assert eval_health.details["match_count"] == 1

    assert coord_health.healthy is True
    assert coord_health.status == "ok"
    assert coord_health.details["task_count"] == 1


def test_health_checks_read_readonly_dir_without_sidecars(tmp_path: Path) -> None:
    """Health probes must read DBs in a read-only directory without creating sidecars."""
    ro_dir = tmp_path / "readonly_dbs"
    ro_dir.mkdir()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    merged_db = ro_dir / "merged.db"
    _create_db(
        merged_db,
        [
            "CREATE TABLE games (game_id TEXT PRIMARY KEY)",
            "INSERT INTO games VALUES ('g1')",
        ],
    )

    elo_db = ro_dir / "unified_elo.db"
    _create_db(
        elo_db,
        [
            "CREATE TABLE match_history (id INTEGER PRIMARY KEY, timestamp TEXT)",
            f"INSERT INTO match_history (timestamp) VALUES ('{now_iso}')",
        ],
    )

    coord_db = ro_dir / "coordination.db"
    _create_db(
        coord_db,
        [
            "CREATE TABLE tasks (id INTEGER PRIMARY KEY, last_heartbeat TEXT)",
            f"INSERT INTO tasks (last_heartbeat) VALUES ('{now_iso}')",
        ],
    )

    for db_path in (merged_db, elo_db, coord_db):
        os.chmod(db_path, 0o444)
    os.chmod(ro_dir, 0o555)
    try:
        checker = HealthChecker(merged_db_path=merged_db)
        checker.elo_db_path = elo_db
        checker.coordinator_db_path = coord_db

        assert checker.check_data_sync().healthy is True
        assert checker.check_evaluation().healthy is True
        assert checker.check_coordinator().healthy is True
    finally:
        os.chmod(ro_dir, 0o755)
        for db_path in (merged_db, elo_db, coord_db):
            os.chmod(db_path, 0o644)

    for db_path in (merged_db, elo_db, coord_db):
        assert not Path(f"{db_path}-wal").exists()
        assert not Path(f"{db_path}-shm").exists()
