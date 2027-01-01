"""Tests that DistributedNNGauntlet read-only queries use open_readonly_sqlite safely."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.tournament.distributed_gauntlet import DistributedNNGauntlet


def _create_elo_db(db_path: Path, *, journal_mode: str = "DELETE") -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(f"PRAGMA journal_mode={journal_mode}")
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                rating REAL NOT NULL,
                games_played INTEGER NOT NULL,
                archived_at REAL
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO elo_ratings (participant_id, board_type, num_players, rating, games_played, archived_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                ("m_unrated", "hex8", 2, 1500.0, 2, None),
                ("m_rated", "hex8", 2, 1725.5, 40, None),
                ("m_archived", "hex8", 2, 1800.0, 0, 1700000000.0),
            ],
        )
        conn.commit()
    finally:
        conn.close()


def test_readonly_queries_return_empty_without_creating_missing_db(tmp_path: Path) -> None:
    """Missing Elo DB must return [] without creating parent directories or an empty DB file."""
    missing_db = tmp_path / "nonexistent_dir" / "elo.db"
    gauntlet = DistributedNNGauntlet(elo_db_path=missing_db, model_dir=tmp_path / "models")

    assert gauntlet.get_unrated_models("hex8_2p") == []
    assert gauntlet.get_models_by_elo("hex8_2p") == []
    assert gauntlet.count_models("hex8_2p") == 0
    assert not missing_db.exists()
    assert not missing_db.parent.exists()


def test_readonly_queries_succeed_on_readonly_dir_and_file(tmp_path: Path) -> None:
    """Read-only queries must succeed on a read-only DB inside a read-only directory."""
    ro_dir = tmp_path / "ro_elo"
    ro_dir.mkdir()
    db_path = ro_dir / "elo.db"
    _create_elo_db(db_path, journal_mode="DELETE")

    db_path.chmod(0o444)
    ro_dir.chmod(0o555)
    try:
        gauntlet = DistributedNNGauntlet(elo_db_path=db_path, model_dir=tmp_path / "models")
        assert gauntlet.get_unrated_models("hex8_2p") == ["m_unrated"]
        assert gauntlet.get_models_by_elo("hex8_2p") == [
            ("m_rated", 1725.5),
            ("m_unrated", 1500.0),
        ]
        assert gauntlet.count_models("hex8_2p") == 2
    finally:
        ro_dir.chmod(0o755)
        db_path.chmod(0o644)


def test_readonly_queries_refuse_empty_db_beside_wal_without_deleting_wal(tmp_path: Path) -> None:
    """Opening an empty DB beside a -wal file must fail safely without deleting the -wal file."""
    db_path = tmp_path / "elo.db"
    wal_path = tmp_path / "elo.db-wal"
    db_path.write_bytes(b"")
    wal_bytes = b"UNCHECKPOINTED_WAL_DATA"
    wal_path.write_bytes(wal_bytes)

    gauntlet = DistributedNNGauntlet(elo_db_path=db_path, model_dir=tmp_path / "models")

    with pytest.raises(sqlite3.OperationalError):
        gauntlet.get_unrated_models("hex8_2p")

    with pytest.raises(sqlite3.OperationalError):
        gauntlet.get_models_by_elo("hex8_2p")

    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes
