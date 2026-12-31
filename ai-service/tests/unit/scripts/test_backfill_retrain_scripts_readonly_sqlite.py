"""Regression tests for dry-run safety and read-only/closing SQLite handles in backfill/retrain scripts."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.utils import sqlite_utils
from scripts import (
    auto_retrain,
    backfill_generation_tracking,
    backfill_snapshots,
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


def test_backfill_snapshots_dry_run_is_readonly_and_closes_when_no_games(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.game_engine import GameEngine
    from app.models import BoardType
    from app.training.initial_state import create_initial_state

    # Positive control 1: DB without game_state_snapshots table and with 0 qualifying games
    db_path = tmp_path / "games_none.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
    conn.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER)")
    conn.execute("INSERT INTO games VALUES ('g1')")
    conn.execute("INSERT INTO game_moves VALUES ('g1', 1)")
    conn.commit()
    conn.close()

    # Positive control 2: DB without game_state_snapshots table with a real qualifying game
    qual_db = tmp_path / "games_qualifying.db"
    init_state = create_initial_state(board_type=BoardType.HEX8, num_players=2)
    state = init_state
    recorded_moves: list[str] = []
    for _ in range(4):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            assert req is not None
            move = GameEngine.synthesize_bookkeeping_move(req, state)
        recorded_moves.append(move.model_dump_json())
        state = GameEngine.apply_move(state, move, trace_mode=True, recorded_replay=True)

    conn = sqlite3.connect(qual_db)
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
    conn.execute("CREATE TABLE game_initial_state (game_id TEXT PRIMARY KEY, initial_state_json TEXT)")
    conn.execute("CREATE TABLE game_moves (game_id TEXT, turn_number INTEGER, move_json TEXT)")
    conn.execute("INSERT INTO games VALUES ('g_qual')")
    conn.execute("INSERT INTO game_initial_state VALUES ('g_qual', ?)", (init_state.model_dump_json(),))
    conn.executemany(
        "INSERT INTO game_moves VALUES (?, ?, ?)",
        [("g_qual", idx, mv) for idx, mv in enumerate(recorded_moves)],
    )
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, backfill_snapshots)
    processed, created = backfill_snapshots.backfill_database(
        str(db_path),
        snapshot_interval=20,
        dry_run=True,
    )
    assert (processed, created) == (0, 0)
    assert len(opened) == 1
    assert opened[0].closed_by_caller, "Leaked SQLite connection on early return in backfill_database"

    # Dry-run on qualifying game without game_state_snapshots table succeeds without mutating DB
    dry_processed, dry_created = backfill_snapshots.backfill_database(
        str(qual_db),
        snapshot_interval=2,
        dry_run=True,
    )
    assert (dry_processed, dry_created) == (1, 2)
    assert len(opened) == 2 and opened[1].closed_by_caller

    # Dry-run MUST NOT create game_state_snapshots table in either DB
    for check_db in (db_path, qual_db):
        check_conn = sqlite3.connect(check_db)
        tables = {
            r[0]
            for r in check_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        check_conn.close()
        assert "game_state_snapshots" not in tables

    # Real run creates the exact same number of snapshots reported by dry-run
    real_processed, real_created = backfill_snapshots.backfill_database(
        str(qual_db),
        snapshot_interval=2,
        dry_run=False,
    )
    assert (real_processed, real_created) == (dry_processed, dry_created) == (1, 2)
    assert len(opened) >= 3 and all(c.closed_by_caller for c in opened)

    check_conn = sqlite3.connect(qual_db)
    stored_count = check_conn.execute(
        "SELECT COUNT(*) FROM game_state_snapshots WHERE game_id = 'g_qual'"
    ).fetchone()[0]
    check_conn.close()
    assert stored_count == 2

    # Negative control: empty DB beside pending -wal preserves -wal on dry_run=True
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-backfill-snap-wal")

    with pytest.raises(sqlite3.OperationalError):
        backfill_snapshots.backfill_database(str(empty_db), dry_run=True)
    assert wal.exists() and wal.read_bytes() == b"pending-backfill-snap-wal"


def test_backfill_generation_tracking_dry_run_and_apply_close_and_preserve_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    training_dir = tmp_path / "training"
    training_dir.mkdir()
    np.savez(training_dir / "hex8_2p.npz", features=np.ones((70, 2), dtype=np.float32))

    valid_db = tmp_path / "gen.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        """
        CREATE TABLE model_generations (
            generation_id INTEGER PRIMARY KEY,
            model_path TEXT,
            board_type TEXT,
            num_players INTEGER,
            training_games INTEGER,
            training_samples INTEGER,
            created_at REAL
        )
        """
    )
    conn.execute(
        "INSERT INTO model_generations VALUES (1, 'models/m1.pth', 'hex8', 2, 0, 0, 1700000000.0)"
    )
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, backfill_generation_tracking)

    # Dry-run: reads NPZ, prints planned update, closes conn, leaves DB unchanged
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backfill_generation_tracking.py",
            "--db-path",
            str(valid_db),
            "--training-dir",
            str(training_dir),
            "--dry-run",
        ],
    )
    backfill_generation_tracking.main()
    out = capsys.readouterr().out
    assert "would set training_samples=70, training_games=2" in out
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Apply: updates exact values and closes conn
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backfill_generation_tracking.py",
            "--db-path",
            str(valid_db),
            "--training-dir",
            str(training_dir),
        ],
    )
    backfill_generation_tracking.main()
    assert len(opened) == 2 and opened[1].closed_by_caller

    check_conn = sqlite3.connect(valid_db)
    row = check_conn.execute(
        "SELECT training_samples, training_games FROM model_generations WHERE generation_id = 1"
    ).fetchone()
    check_conn.close()
    assert row == (70, 2)

    # Negative control: empty DB beside pending -wal preserves -wal on --dry-run
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-backfill-gen-wal")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backfill_generation_tracking.py",
            "--db-path",
            str(empty_db),
            "--training-dir",
            str(training_dir),
            "--dry-run",
        ],
    )
    with pytest.raises(sqlite3.OperationalError):
        backfill_generation_tracking.main()
    assert wal.exists() and wal.read_bytes() == b"pending-backfill-gen-wal"


def test_auto_retrain_reads_valid_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_db = tmp_path / "canonical_hex8_2p.db"
    conn = sqlite3.connect(valid_db)
    conn.execute("CREATE TABLE games (game_id TEXT, game_status TEXT)")
    conn.executemany(
        "INSERT INTO games VALUES (?, ?)",
        [("g1", "completed"), ("g2", "completed"), ("g3", "in_progress")],
    )
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, auto_retrain)
    assert auto_retrain.count_games(valid_db) == 3
    assert auto_retrain.check_canonical_gate(valid_db) is True
    assert len(opened) == 2 and all(c.closed_by_caller for c in opened)

    # Negative control 1: schema errors close connections instead of leaking
    opened.clear()
    assert auto_retrain.count_games(broken_db) == 0
    assert auto_retrain.check_canonical_gate(broken_db) is False
    assert len(opened) == 2 and all(c.closed_by_caller for c in opened)

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-auto-retrain-wal")

    assert auto_retrain.count_games(empty_db) == 0
    assert auto_retrain.check_canonical_gate(empty_db) is False
    assert wal.exists() and wal.read_bytes() == b"pending-auto-retrain-wal"
