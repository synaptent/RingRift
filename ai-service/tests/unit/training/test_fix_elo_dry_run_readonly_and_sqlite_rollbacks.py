"""Tests for read-only dry-runs in fix_elo_database and SQLite rollbacks in registry_sync_manager and cleanup_corrupt_games."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.training import registry_sync_manager
from scripts import cleanup_corrupt_games, fix_elo_database


class _TrackingConnection(sqlite3.Connection):
    """Real SQLite connection that records whether a transaction was still open at close()."""

    in_transaction_at_close: bool = False

    def close(self) -> None:
        self.in_transaction_at_close = self.in_transaction
        super().close()


def test_fix_elo_deduplicate_dry_run_preserves_wal_beside_empty_db(tmp_path: Path) -> None:
    """deduplicate_matches(..., dry_run=True) must not delete a non-empty -wal beside a 0-byte DB."""
    db_path = tmp_path / "elo.db"
    wal_path = tmp_path / "elo.db-wal"
    db_path.write_bytes(b"")
    wal_bytes = b"WAL-PAYLOAD-DO-NOT-DELETE" * 4
    wal_path.write_bytes(wal_bytes)

    with pytest.raises(sqlite3.OperationalError):
        fix_elo_database.deduplicate_matches(db_path, dry_run=True)

    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


def test_fix_elo_add_game_ids_dry_run_preserves_wal_beside_empty_db(tmp_path: Path) -> None:
    """add_game_ids(..., dry_run=True) must not delete a non-empty -wal beside a 0-byte DB."""
    db_path = tmp_path / "elo.db"
    wal_path = tmp_path / "elo.db-wal"
    db_path.write_bytes(b"")
    wal_bytes = b"WAL-PAYLOAD-DO-NOT-DELETE" * 4
    wal_path.write_bytes(wal_bytes)

    with pytest.raises(sqlite3.OperationalError):
        fix_elo_database.add_game_ids(db_path, dry_run=True)

    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


def test_fix_elo_dry_runs_work_on_readonly_db_in_readonly_dir(tmp_path: Path) -> None:
    """deduplicate_matches and add_game_ids dry runs must succeed on a 0o444 DB in a 0o555 dir."""
    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    db_path = ro_dir / "elo.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute(
            """
            CREATE TABLE match_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id TEXT,
                participant_a TEXT,
                participant_b TEXT,
                winner TEXT,
                board_type TEXT,
                num_players INTEGER,
                timestamp REAL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO match_history (game_id, participant_a, participant_b, winner, board_type, num_players, timestamp)
            VALUES (NULL, 'm1', 'm2', 'm1', 'square8', 2, 1000.0),
                   (NULL, 'm1', 'm2', 'm1', 'square8', 2, 1000.0)
            """
        )
        conn.commit()

    db_path.chmod(0o444)
    ro_dir.chmod(0o555)
    try:
        assert fix_elo_database.deduplicate_matches(db_path, dry_run=True) == 1
        assert fix_elo_database.add_game_ids(db_path, dry_run=True) == 1
    finally:
        ro_dir.chmod(0o755)
        db_path.chmod(0o644)


def test_registry_sync_merge_registry_data_rolls_back_on_partial_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_merge_registry_data must roll back its transaction explicitly if versions insert fails."""
    db_path = tmp_path / "registry.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE models (
                model_id TEXT PRIMARY KEY,
                name TEXT,
                description TEXT,
                model_type TEXT,
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                stage TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                metrics_json TEXT,
                training_config_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()

    created: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args, **kwargs):
        kwargs["factory"] = _TrackingConnection
        conn = real_connect(*args, **kwargs)
        created.append(conn)
        return conn

    mgr = object.__new__(registry_sync_manager.RegistrySyncManager)
    mgr.db_path = db_path
    mgr._update_local_stats = lambda: None

    monkeypatch.setattr(registry_sync_manager.sqlite3, "connect", _tracking_connect)

    # First model inserts fine; version is missing required 'created_at' key so it raises KeyError mid-transaction.
    payload = {
        "models": [
            {
                "model_id": "m-new",
                "name": "New",
                "description": "",
                "model_type": "nnue",
                "created_at": "2027-01-01T00:00:00Z",
                "updated_at": "2027-01-01T00:00:00Z",
            }
        ],
        "versions": [
            {
                "model_id": "m-new",
                "version": 1,
                "stage": "staging",
                "file_path": "m.pt",
                "file_hash": "abc",
                "file_size_bytes": 10,
                # missing created_at -> KeyError after INSERT INTO models
            }
        ],
    }

    ok = asyncio.run(mgr._merge_registry_data(payload, source="peer-1"))

    assert ok is False
    assert len(created) == 1
    assert created[0].in_transaction_at_close is False
    with sqlite3.connect(db_path) as check:
        assert check.execute("SELECT COUNT(*) FROM models").fetchone()[0] == 0


def test_cleanup_corrupt_games_delete_rolls_back_batch_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """delete_corrupt_games must roll back the multi-table delete batch explicitly on error."""
    db_path = tmp_path / "games.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER)")
        conn.execute("INSERT INTO games (game_id) VALUES ('bad-1')")
        conn.execute("INSERT INTO game_moves (game_id, move_number) VALUES ('bad-1', 0)")
        # Trigger fails on DELETE FROM games AFTER DELETE FROM game_moves already ran in the batch.
        conn.execute(
            """
            CREATE TRIGGER abort_games_delete
            BEFORE DELETE ON games
            BEGIN
                SELECT RAISE(ABORT, 'simulated delete failure');
            END
            """
        )
        conn.commit()

    class _FakeReplayDB:
        def __init__(self, _path: str) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def iterate_games(self, board_type, num_players, **_kw):
            if board_type.value == "square8" and num_players == 2:
                yield (
                    {"game_id": "bad-1"},
                    None,
                    [SimpleNamespace(type="place_ring", to=None)],
                )

    created: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args, **kwargs):
        kwargs["factory"] = _TrackingConnection
        conn = real_connect(*args, **kwargs)
        created.append(conn)
        return conn

    import app.db as app_db

    monkeypatch.setattr(app_db, "GameReplayDB", _FakeReplayDB)
    monkeypatch.setattr(cleanup_corrupt_games.sqlite3, "connect", _tracking_connect)

    with pytest.raises(sqlite3.IntegrityError, match="simulated delete failure"):
        cleanup_corrupt_games.delete_corrupt_games(str(db_path), dry_run=False)

    assert len(created) == 1
    assert created[0].in_transaction_at_close is False
    with sqlite3.connect(db_path) as check:
        assert check.execute("SELECT COUNT(*) FROM game_moves").fetchone()[0] == 1
        assert check.execute("SELECT COUNT(*) FROM games").fetchone()[0] == 1
