"""Regression tests for read-only/closing SQLite handles in Elo/model maintenance scripts."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import (
    fix_elo_database,
    migrate_elo_to_unified,
    model_promotion_manager,
    prune_models,
)


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(monkeypatch: pytest.MonkeyPatch, *modules: Any) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    for mod in (*modules, sqlite_utils):
        if hasattr(mod, "sqlite3"):
            monkeypatch.setattr(mod.sqlite3, "connect", _tracking_connect)
    return opened


def test_fix_elo_database_analyze_and_verify_close_handles_and_preserve_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Positive control: balanced DB
    valid_db = tmp_path / "valid.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        """
        CREATE TABLE match_history (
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
        CREATE TABLE elo_ratings (
            participant_id TEXT,
            num_players INTEGER,
            rating REAL,
            wins INTEGER,
            losses INTEGER,
            games_played INTEGER,
            archived_at REAL
        )
        """
    )
    conn.execute(
        "INSERT INTO match_history VALUES ('g1', 'm1', 'm2', 'm1', 'hex8', 2, 1700000000.0)"
    )
    conn.executemany(
        "INSERT INTO elo_ratings VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("m1", 2, 1520.0, 1, 0, 1, None),
            ("m2", 2, 1480.0, 0, 1, 1, None),
        ],
    )
    conn.commit()
    conn.close()

    # Imbalanced DB triggering early return False in verify_integrity()
    imbalanced_db = tmp_path / "imbalanced.db"
    conn = sqlite3.connect(imbalanced_db)
    conn.execute("CREATE TABLE match_history (game_id TEXT)")
    conn.execute("CREATE TABLE elo_ratings (participant_id TEXT, num_players INTEGER, rating REAL, wins INTEGER, losses INTEGER)")
    conn.execute("INSERT INTO elo_ratings VALUES ('m1', 2, 1550.0, 3, 1)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, fix_elo_database)
    issues = fix_elo_database.analyze_database(valid_db)
    assert issues["total_matches"] == 1
    assert issues["win_loss_imbalance"] == 0
    assert fix_elo_database.verify_integrity(valid_db) is True
    assert fix_elo_database.verify_integrity(imbalanced_db) is False
    assert len(opened) == 3
    assert all(c.closed_by_caller for c in opened), "Leaked SQLite connection on early return in verify_integrity"

    # Negative control: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-fix-elo-wal")

    with pytest.raises(sqlite3.OperationalError):
        fix_elo_database.analyze_database(empty_db)
    with pytest.raises(sqlite3.OperationalError):
        fix_elo_database.verify_integrity(empty_db)
    assert wal.exists() and wal.read_bytes() == b"pending-fix-elo-wal"


def test_migrate_elo_to_unified_reads_legacy_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_db)
    conn.execute("CREATE TABLE models (model_id TEXT)")
    conn.execute("CREATE TABLE elo_ratings (model_id TEXT)")
    conn.execute("CREATE TABLE match_history (id INTEGER)")
    conn.execute("CREATE TABLE rating_history (id INTEGER)")
    conn.execute("INSERT INTO models VALUES ('m1')")
    conn.execute("INSERT INTO elo_ratings VALUES ('m1')")
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, migrate_elo_to_unified)
    monkeypatch.setattr(migrate_elo_to_unified, "LEGACY_DB_PATH", legacy_db)
    counts = migrate_elo_to_unified.count_legacy_records()
    assert counts == {"models": 1, "elo_ratings": 1, "match_history": 0, "rating_history": 0}
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: schema error closes connection
    opened.clear()
    monkeypatch.setattr(migrate_elo_to_unified, "LEGACY_DB_PATH", broken_db)
    with pytest.raises(sqlite3.Error):
        migrate_elo_to_unified.count_legacy_records()
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-migrate-elo-wal")

    monkeypatch.setattr(migrate_elo_to_unified, "LEGACY_DB_PATH", empty_db)
    with pytest.raises(sqlite3.OperationalError):
        migrate_elo_to_unified.count_legacy_records()
    assert wal.exists() and wal.read_bytes() == b"pending-migrate-elo-wal"


def test_model_promotion_manager_reads_best_model_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_db = tmp_path / "elo.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE participants (participant_id TEXT, model_path TEXT, use_neural_net INTEGER)"
    )
    conn.execute(
        "CREATE TABLE elo_ratings (participant_id TEXT, board_type TEXT, num_players INTEGER, rating REAL, games_played INTEGER, wins INTEGER, losses INTEGER, draws INTEGER)"
    )
    conn.execute("INSERT INTO participants VALUES ('p1', 'models/best_hex8.pth', 1)")
    conn.execute("INSERT INTO elo_ratings VALUES ('p1', 'hex8', 2, 1725.0, 30, 22, 8, 0)")
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE elo_ratings (wrong_col TEXT)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, model_promotion_manager)
    monkeypatch.setattr(model_promotion_manager, "ELO_DB_PATH", valid_db)
    best = model_promotion_manager.get_best_model_from_elo("hex8", 2)
    assert best == {
        "model_id": "best_hex8",
        "elo_rating": 1725.0,
        "games_played": 30,
        "wins": 22,
        "losses": 8,
        "draws": 0,
    }
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: schema error returns None and closes connection
    opened.clear()
    monkeypatch.setattr(model_promotion_manager, "ELO_DB_PATH", broken_db)
    assert model_promotion_manager.get_best_model_from_elo("hex8", 2) is None
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-promote-elo-wal")

    monkeypatch.setattr(model_promotion_manager, "ELO_DB_PATH", empty_db)
    assert model_promotion_manager.get_best_model_from_elo("hex8", 2) is None
    assert wal.exists() and wal.read_bytes() == b"pending-promote-elo-wal"


def test_prune_models_reads_stats_and_canonical_and_preserves_pending_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "hex8_v1.pth").write_bytes(b"model-bytes")

    valid_db = tmp_path / "elo.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        """
        CREATE TABLE elo_ratings (
            participant_id TEXT,
            model_id TEXT,
            board_type TEXT,
            num_players INTEGER,
            rating REAL,
            games_played INTEGER,
            wins INTEGER,
            losses INTEGER,
            draws INTEGER,
            last_update REAL
        )
        """
    )
    conn.execute(
        "INSERT INTO elo_ratings VALUES ('nn:models/hex8_v1.pth', 'nn:models/hex8_v1.pth', 'hex8', 2, 1680.0, 20, 14, 6, 0, 1700000000.0)"
    )
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, prune_models)
    monkeypatch.setattr(prune_models, "MODELS_DIR", models_dir)
    monkeypatch.setattr(prune_models, "ELO_DB_PATH", valid_db)

    stats = prune_models.get_model_elo_stats(valid_db)
    assert "hex8_v1.pth" in stats
    assert stats["hex8_v1.pth"].elo == 1680.0
    canonical = prune_models.get_canonical_models()
    assert "hex8_v1.pth" in canonical
    assert len(opened) == 2 and all(c.closed_by_caller for c in opened)

    # Negative control: empty DB beside pending -wal preserves -wal in both functions
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-prune-models-wal")

    monkeypatch.setattr(prune_models, "ELO_DB_PATH", empty_db)
    assert prune_models.get_model_elo_stats(empty_db) == {}
    assert prune_models.get_canonical_models() == set()
    assert wal.exists() and wal.read_bytes() == b"pending-prune-models-wal"
