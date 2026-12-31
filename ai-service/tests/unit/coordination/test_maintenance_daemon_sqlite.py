"""Regression tests for SQLite safety and connection closing in MaintenanceDaemon."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.maintenance_daemon import MaintenanceConfig, MaintenanceDaemon


class _TrackingConnection(sqlite3.Connection):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _create_games_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('g1')")
        conn.execute("INSERT INTO games VALUES ('g2')")
        conn.commit()
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_vacuum_databases_skips_empty_db_with_wal_and_closes_connections(
    tmp_path: Path,
) -> None:
    """_vacuum_databases must preserve -wal beside a 0-byte DB and close SQLite connections."""
    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)

    empty_db = games_dir / "pending.db"
    wal_path = Path(f"{empty_db}-wal")
    empty_db.write_bytes(b"")
    wal_bytes = b"pending-maintenance-wal-frames"
    wal_path.write_bytes(wal_bytes)

    real_db = games_dir / "real.db"
    _create_games_db(real_db)

    daemon = MaintenanceDaemon(config=MaintenanceConfig(dry_run=False))
    daemon._ai_service_dir = tmp_path

    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    with patch("sqlite3.connect", side_effect=_recording_connect):
        await daemon._vacuum_databases()

    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes
    assert daemon._maintenance_stats.databases_vacuumed == 1
    assert len(opened) == 1
    assert opened[0].closed_by_caller


@pytest.mark.asyncio
async def test_recover_orphan_databases_preserves_wal_and_closes_connections(
    tmp_path: Path,
) -> None:
    """_recover_orphan_databases must preserve -wal beside a 0-byte DB and close connections."""
    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)

    empty_db = games_dir / "canonical_hex8_2p.db"
    wal_path = Path(f"{empty_db}-wal")
    empty_db.write_bytes(b"")
    wal_bytes = b"pending-orphan-maintenance-wal"
    wal_path.write_bytes(wal_bytes)

    real_db = games_dir / "canonical_square8_2p.db"
    _create_games_db(real_db)

    daemon = MaintenanceDaemon(config=MaintenanceConfig(dry_run=False))
    daemon._ai_service_dir = tmp_path

    manifest = MagicMock()
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    with (
        patch("sqlite3.connect", side_effect=_recording_connect),
        patch(
            "app.coordination.event_emission_helpers.safe_emit_event_async",
            new=AsyncMock(),
        ),
    ):
        recovered = await daemon._recover_orphan_databases(manifest, [empty_db, real_db])

    assert recovered == 1
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes
    assert opened
    assert all(conn.closed_by_caller for conn in opened)
