"""Regression tests for read-only SQLite reads in quality_extractor and data_catalog."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from app.distributed.data_catalog import DataCatalog
from app.distributed.quality_extractor import extract_batch_quality


def _create_games_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                game_status TEXT NOT NULL,
                winner INTEGER,
                total_moves INTEGER,
                termination_reason TEXT,
                source TEXT,
                created_at TEXT,
                metadata_json TEXT,
                excluded_from_training INTEGER DEFAULT 0
            )
            """
        )
        conn.execute(
            "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("g1", "square8", 2, "completed", 1, 40, "territory", "selfplay", "2026-12-31T00:00:00Z", "{}", 0),
        )
        conn.commit()
    finally:
        conn.close()


def test_quality_extractor_preserves_wal_beside_empty_db(tmp_path: Path) -> None:
    """extract_batch_quality must not delete a pending -wal beside a 0-byte DB."""
    empty_db = tmp_path / "pending.db"
    wal_path = Path(f"{empty_db}-wal")
    empty_db.write_bytes(b"")
    wal_bytes = b"pending-quality-extractor-wal"
    wal_path.write_bytes(wal_bytes)

    assert extract_batch_quality(empty_db) == []
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    real_db = tmp_path / "real.db"
    _create_games_db(real_db)
    results = extract_batch_quality(real_db)
    assert len(results) == 1
    assert results[0].game_id == "g1"


def test_data_catalog_analyze_preserves_wal_and_does_not_create_missing_db(
    tmp_path: Path,
) -> None:
    """DataCatalog._analyze_database must not create missing DBs and must preserve -wal."""
    catalog = DataCatalog(local_game_dirs=[tmp_path])

    missing_db = tmp_path / "missing.db"
    assert catalog._analyze_database(missing_db, source_type="local", host_origin="local") is None
    assert not missing_db.exists()

    empty_db = tmp_path / "pending.db"
    wal_path = Path(f"{empty_db}-wal")
    empty_db.write_bytes(b"")
    wal_bytes = b"pending-data-catalog-wal"
    wal_path.write_bytes(wal_bytes)

    assert catalog._analyze_database(empty_db, source_type="local", host_origin="local") is None
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    real_db = tmp_path / "real.db"
    _create_games_db(real_db)
    source = catalog._analyze_database(real_db, source_type="local", host_origin="local")
    assert source is not None
    assert source.game_count == 1
