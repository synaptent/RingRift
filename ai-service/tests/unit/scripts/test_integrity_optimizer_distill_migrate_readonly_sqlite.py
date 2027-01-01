"""Regression tests for read-only/closing SQLite handles in integrity, optimizer, distill daemon, and migration scripts."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import (
    distillation_daemon,
    fix_database_integrity,
    migrate_jsonl_moves,
    multi_objective_optimizer,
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


def test_fix_database_integrity_readonly_dry_run_closes_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    elo_db = tmp_path / "elo.db"
    conn = sqlite3.connect(elo_db)
    conn.execute(
        """
        CREATE TABLE match_history (
            id INTEGER PRIMARY KEY,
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
            board_type TEXT,
            num_players INTEGER,
            rating REAL,
            games_played INTEGER,
            wins INTEGER,
            losses INTEGER,
            draws INTEGER
        )
        """
    )
    conn.execute("INSERT INTO match_history VALUES (1, 'g1', 'a', 'b', 'a', 'hex8', 2, 1700000000.0)")
    conn.execute("INSERT INTO elo_ratings VALUES ('a', 'hex8', 2, 1520.0, 2, 1, 0, 0)")
    conn.execute("INSERT INTO elo_ratings VALUES ('b', 'hex8', 2, 1480.0, 1, 0, 1, 0)")
    conn.commit()
    conn.close()

    data_dir = tmp_path / "data"
    games_dir = data_dir / "games"
    games_dir.mkdir(parents=True)
    game_db = games_dir / "sample.db"
    conn = sqlite3.connect(game_db)
    conn.execute("CREATE TABLE games (game_id TEXT, game_status TEXT, termination_reason TEXT)")
    conn.execute("INSERT INTO games VALUES ('g1', 'active', 'ring_elimination')")
    conn.commit()
    conn.close()

    # Empty game DB beside pending -wal in data_dir
    empty_game_db = games_dir / "pending_game.db"
    empty_game_db.write_bytes(b"")
    empty_game_wal = games_dir / "pending_game.db-wal"
    empty_game_wal.write_bytes(b"pending-game-integrity-wal")

    opened = _install_tracker(monkeypatch, fix_database_integrity)

    dup_res = fix_database_integrity.check_elo_duplicates(elo_db)
    assert dup_res["total_matches"] == 1
    assert dup_res["total_duplicate_matches"] == 0

    fix_dup_res = fix_database_integrity.fix_elo_duplicates(elo_db, dry_run=True)
    assert fix_dup_res["removed"] == 0

    recalc_res = fix_database_integrity.recalculate_stats_from_history(elo_db, dry_run=True)
    assert recalc_res["total_discrepancies"] == 1

    game_check = fix_database_integrity.check_game_databases(data_dir)
    assert game_check["total_inconsistent"] == 1
    assert empty_game_wal.exists() and empty_game_wal.read_bytes() == b"pending-game-integrity-wal"

    game_fix_dry = fix_database_integrity.fix_game_status(data_dir, dry_run=True)
    assert game_fix_dry["games_fixed"] == 0
    assert empty_game_wal.exists() and empty_game_wal.read_bytes() == b"pending-game-integrity-wal"
    assert all(c.closed_by_caller for c in opened)

    # Negative control 1: schema error closes connection
    broken_elo = tmp_path / "broken_elo.db"
    conn = sqlite3.connect(broken_elo)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()
    opened.clear()
    with pytest.raises(sqlite3.Error):
        fix_database_integrity.check_elo_duplicates(broken_elo)
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty Elo DB beside pending -wal preserves -wal
    empty_elo = tmp_path / "pending_elo.db"
    empty_elo.write_bytes(b"")
    empty_elo_wal = tmp_path / "pending_elo.db-wal"
    empty_elo_wal.write_bytes(b"pending-elo-integrity-wal")

    for fn in (
        fix_database_integrity.check_elo_duplicates,
        lambda p: fix_database_integrity.fix_elo_duplicates(p, dry_run=True),
        lambda p: fix_database_integrity.recalculate_stats_from_history(p, dry_run=True),
    ):
        with pytest.raises(sqlite3.OperationalError):
            fn(empty_elo)
    assert empty_elo_wal.exists() and empty_elo_wal.read_bytes() == b"pending-elo-integrity-wal"


def test_multi_objective_optimizer_load_training_history_closes_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_db = tmp_path / "history.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        """
        CREATE TABLE training_history (
            board_type TEXT,
            num_players INTEGER,
            initial_elo REAL,
            final_elo REAL,
            gpu_hours REAL,
            games_generated INTEGER,
            training_samples INTEGER,
            completed_at TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO training_history VALUES ('hex8', 2, 1500.0, 1620.0, 1.5, 200, 12000, '2026-12-30T00:00:00')"
    )
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, multi_objective_optimizer)
    metrics = multi_objective_optimizer.load_training_history(valid_db)
    assert len(metrics) == 1
    assert metrics[0].config == "hex8_2p"
    assert metrics[0].elo_end == 1620.0
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: schema error returns [] and closes connection
    opened.clear()
    assert multi_objective_optimizer.load_training_history(broken_db) == []
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal returns [] and preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-moo-wal")

    assert multi_objective_optimizer.load_training_history(empty_db) == []
    assert wal.exists() and wal.read_bytes() == b"pending-moo-wal"


def test_distillation_daemon_find_best_database_closes_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)

    # Priority 1 candidate: empty DB beside pending -wal (must skip & preserve -wal)
    empty_db = games_dir / "cluster_synced.db"
    empty_db.write_bytes(b"")
    wal = games_dir / "cluster_synced.db-wal"
    wal.write_bytes(b"pending-distill-daemon-wal")

    # Priority 2 candidate: broken schema (must close handle & skip)
    broken_db = games_dir / "selfplay.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    # Priority 3 candidate: valid DB with matching board_type
    valid_db = games_dir / "cluster_merged.db"
    conn = sqlite3.connect(valid_db)
    conn.execute("CREATE TABLE games (game_id TEXT, board_type TEXT)")
    conn.execute("INSERT INTO games VALUES ('g1', 'hex8')")
    conn.commit()
    conn.close()

    monkeypatch.setattr(distillation_daemon, "AI_SERVICE_ROOT", tmp_path)
    opened = _install_tracker(monkeypatch, distillation_daemon)

    chosen = distillation_daemon.find_best_database("hex8")
    assert chosen == valid_db
    assert wal.exists() and wal.read_bytes() == b"pending-distill-daemon-wal"
    assert len(opened) == 2
    assert all(c.closed_by_caller for c in opened)


def test_migrate_jsonl_moves_dry_run_closes_preserves_wal_and_main_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)

    # Sorted before good DB: empty DB beside pending -wal
    empty_db = games_dir / "canonical_a_empty.db"
    empty_db.write_bytes(b"")
    wal = games_dir / "canonical_a_empty.db-wal"
    wal.write_bytes(b"pending-migrate-jsonl-wal")

    good_db = games_dir / "canonical_b_good.db"
    conn = sqlite3.connect(good_db)
    conn.execute("CREATE TABLE games (game_id TEXT, total_moves INTEGER, metadata_json TEXT)")
    conn.execute(
        """
        CREATE TABLE game_moves (
            game_id TEXT,
            move_number INTEGER,
            turn_number INTEGER,
            player INTEGER,
            phase TEXT,
            move_type TEXT,
            move_json TEXT,
            timestamp TEXT,
            think_time_ms INTEGER
        )
        """
    )
    metadata = {
        "moves": [
            {"moveNumber": 1, "turnNumber": 1, "player": 1, "phase": "RING_PLACEMENT", "type": "PLACE_RING", "to": [0, 0]}
        ]
    }
    conn.execute("INSERT INTO games VALUES ('g1', 6, ?)", (json.dumps(metadata),))
    conn.commit()
    conn.close()

    monkeypatch.chdir(tmp_path)
    opened = _install_tracker(monkeypatch, migrate_jsonl_moves)

    # Multi-DB --all --dry-run continues past empty-with-wal DB, preserves -wal, reports error, exits 1
    monkeypatch.setattr(sys, "argv", ["migrate_jsonl_moves.py", "--all", "--dry-run"])
    with pytest.raises(SystemExit) as excinfo:
        migrate_jsonl_moves.main()
    captured = capsys.readouterr()
    assert excinfo.value.code == 1
    assert "canonical_a_empty.db" in captured.err
    assert "1 moves migrated from 1 games" in captured.out
    assert wal.exists() and wal.read_bytes() == b"pending-migrate-jsonl-wal"
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Dry-run must not have inserted any row into game_moves
    with sqlite3.connect(good_db) as check_conn:
        assert check_conn.execute("SELECT COUNT(*) FROM game_moves").fetchone()[0] == 0

    # Real run inserts the 1 migrated move and closes cleanly
    opened.clear()
    games, moves = migrate_jsonl_moves.process_database(str(good_db), dry_run=False)
    assert (games, moves) == (1, 1)
    assert len(opened) == 1 and opened[0].closed_by_caller
    with sqlite3.connect(good_db) as check_conn:
        assert check_conn.execute("SELECT COUNT(*) FROM game_moves").fetchone()[0] == 1
