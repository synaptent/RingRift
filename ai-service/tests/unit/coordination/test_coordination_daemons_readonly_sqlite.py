"""Regression tests for read-only SQLite reads in coordination daemons and ImportDaemonMixin."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination.mixins.import_mixin import ImportDaemonMixin
from app.coordination.orphan_detection_daemon import OrphanDetectionDaemon
from app.coordination.owc_import_daemon import OWCImportDaemon
from app.coordination.progress_watchdog_daemon import ProgressWatchdogDaemon


class _DummyImporter(ImportDaemonMixin):
    IMPORT_LOG_PREFIX = "[TestImport]"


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
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, winner INTEGER)")
        conn.execute("INSERT INTO games VALUES ('g1', 1)")
        conn.execute("INSERT INTO games VALUES ('g2', 2)")
        conn.commit()
    finally:
        conn.close()


def test_import_mixin_validate_sqlite_preserves_wal_and_does_not_create_missing_db(
    tmp_path: Path,
) -> None:
    """_validate_sqlite_db must reject missing DBs without creating files and preserve -wal."""
    importer = _DummyImporter()

    missing_db = tmp_path / "missing.db"
    res_missing = importer._validate_sqlite_db(missing_db)
    assert not res_missing.valid
    assert not missing_db.exists()

    empty_db = tmp_path / "pending.db"
    wal_path = Path(f"{empty_db}-wal")
    empty_db.write_bytes(b"")
    wal_bytes = b"pending-import-wal-frames"
    wal_path.write_bytes(wal_bytes)

    res_empty = importer._validate_sqlite_db(empty_db)
    assert not res_empty.valid
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


@pytest.mark.asyncio
async def test_orphan_detection_analyze_preserves_wal_and_closes_connection(
    tmp_path: Path,
) -> None:
    """_analyze_database must preserve pending -wal beside 0-byte DB and close SQLite connections."""
    daemon = OrphanDetectionDaemon()

    empty_db = tmp_path / "canonical_hex8_2p.db"
    wal_path = Path(f"{empty_db}-wal")
    empty_db.write_bytes(b"")
    wal_bytes = b"pending-orphan-wal-frames"
    wal_path.write_bytes(wal_bytes)

    assert await daemon._analyze_database(empty_db) is None
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    valid_db = tmp_path / "canonical_square8_2p.db"
    _create_games_db(valid_db)

    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    with patch("sqlite3.connect", side_effect=_recording_connect):
        info = await daemon._analyze_database(valid_db)

    assert info is not None
    assert info.game_count == 2
    assert opened
    assert all(conn.closed_by_caller for conn in opened)


def test_owc_import_get_local_game_count_preserves_wal_and_closes_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_get_local_game_count must preserve pending -wal beside 0-byte DB and close connections."""
    monkeypatch.chdir(tmp_path)
    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)

    daemon = OWCImportDaemon()

    empty_db = games_dir / "canonical_hex8_2p.db"
    wal_path = Path(f"{empty_db}-wal")
    empty_db.write_bytes(b"")
    wal_bytes = b"pending-owc-wal-frames"
    wal_path.write_bytes(wal_bytes)

    assert daemon._get_local_game_count("hex8_2p") == 0
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    valid_db = games_dir / "canonical_square8_2p.db"
    _create_games_db(valid_db)

    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    with patch("sqlite3.connect", side_effect=_recording_connect):
        assert daemon._get_local_game_count("square8_2p") == 2

    assert opened
    assert all(conn.closed_by_caller for conn in opened)


@pytest.mark.asyncio
async def test_progress_watchdog_preserves_wal_beside_empty_elo_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ProgressWatchdogDaemon Elo reads must preserve a pending -wal beside a 0-byte DB."""
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)

    elo_db = data_dir / "elo_ratings.db"
    wal_path = Path(f"{elo_db}-wal")
    elo_db.write_bytes(b"")
    wal_bytes = b"pending-watchdog-wal-frames"
    wal_path.write_bytes(wal_bytes)

    daemon = ProgressWatchdogDaemon()
    assert await daemon._calculate_elo_velocity_from_db("hex8_2p") == 0.0
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    assert await daemon._get_current_elo("hex8_2p") is None
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes
