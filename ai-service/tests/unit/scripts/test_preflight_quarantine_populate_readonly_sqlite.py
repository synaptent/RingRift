"""Regression tests for read-only/closing SQLite handles in preflight, quarantine, and populate scripts."""

from __future__ import annotations

import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import (
    populate_initial_states,
    preflight_48h,
    quarantine_bad_games,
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


def test_preflight_48h_reads_valid_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    data_dir = tmp_path / "data"
    coord_dir = data_dir / "coordination"
    coord_dir.mkdir(parents=True)

    # Positive control DBs
    valid_game_db = games_dir / "canonical_hex8_2p.db"
    conn = sqlite3.connect(valid_game_db)
    conn.execute("CREATE TABLE games (game_status TEXT, end_time TEXT)")
    conn.execute("INSERT INTO games VALUES ('completed', ?)", (datetime.now().isoformat(),))
    conn.commit()
    conn.close()

    # Empty DB beside pending -wal in same games dir
    empty_game_db = games_dir / "canonical_a_empty.db"
    empty_game_db.write_bytes(b"")
    game_wal = games_dir / "canonical_a_empty.db-wal"
    game_wal.write_bytes(b"pending-preflight-game-wal")

    # Broken Elo DB (schema error) + valid DLQ DB
    elo_db = data_dir / "elo_ratings.db"
    conn = sqlite3.connect(elo_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    dlq_db = coord_dir / "dead_letter_queue.db"
    conn = sqlite3.connect(dlq_db)
    conn.execute("CREATE TABLE events (status TEXT)")
    conn.execute("INSERT INTO events VALUES ('pending')")
    conn.commit()
    conn.close()

    monkeypatch.setattr(preflight_48h, "GAMES_DIR", games_dir)
    monkeypatch.setattr(preflight_48h, "DATA_DIR", data_dir)
    opened = _install_tracker(monkeypatch, preflight_48h)

    sp_res = preflight_48h.check_recent_selfplay()
    assert sp_res.passed is True
    assert sp_res.details["config"] == "canonical_hex8_2p"
    assert game_wal.exists() and game_wal.read_bytes() == b"pending-preflight-game-wal"

    elo_res = preflight_48h.check_elo_baseline()
    assert elo_res.passed is False

    dlq_res = preflight_48h.check_dlq_size()
    assert dlq_res.passed is True
    assert dlq_res.details["pending_count"] == 1

    assert len(opened) == 3
    assert all(c.closed_by_caller for c in opened), "Leaked SQLite connection in preflight_48h"


def test_quarantine_bad_games_closes_on_missing_table_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Positive control: valid DB with 1 bad game (winner=0) and 1 good game
    valid_db = tmp_path / "valid.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE games (game_id TEXT, board_type TEXT, winner INTEGER, termination_reason TEXT, total_moves INTEGER)"
    )
    conn.executemany(
        "INSERT INTO games VALUES (?, ?, ?, ?, ?)",
        [
            ("bad1", "hex8", 0, "timeout", 50),
            ("good1", "hex8", 1, "completed_territory", 40),
        ],
    )
    conn.commit()
    conn.close()

    no_games_db = tmp_path / "no_games.db"
    conn = sqlite3.connect(no_games_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, quarantine_bad_games)

    # Dry-run finds exact 1 bad game without mutating DB
    dry = quarantine_bad_games.quarantine_games(valid_db, dry_run=True)
    assert dry["total_games"] == 2
    assert dry["quarantined"] == 1
    assert dry["errors"] == []

    # Apply marks exact 1 bad game excluded_from_training=1
    applied = quarantine_bad_games.quarantine_games(valid_db, dry_run=False)
    assert applied["quarantined"] == 1
    assert applied["errors"] == []

    # Missing games table MUST close connection (used to leak on early return)
    missing = quarantine_bad_games.quarantine_games(no_games_db, dry_run=True)
    assert missing["total_games"] == 0
    assert len(opened) == 3
    assert all(c.closed_by_caller for c in opened), "Leaked SQLite connection on missing games table"

    # Negative control: empty DB beside pending -wal preserves -wal on dry_run=True
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-quarantine-bad-wal")

    err_q = quarantine_bad_games.quarantine_games(empty_db, dry_run=True)
    err_u = quarantine_bad_games.unquarantine_valid_games(empty_db, dry_run=True)
    assert err_q["errors"] and err_u["errors"]
    assert wal.exists() and wal.read_bytes() == b"pending-quarantine-bad-wal"


def test_populate_initial_states_dry_run_is_readonly_and_continues_past_empty_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_db = tmp_path / "a_empty.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "a_empty.db-wal"
    wal.write_bytes(b"pending-populate-wal")

    valid_db = tmp_path / "b_good.db"
    conn = sqlite3.connect(valid_db)
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER)")
    conn.execute("CREATE TABLE game_initial_state (game_id TEXT PRIMARY KEY, initial_state_json TEXT)")
    conn.execute("INSERT INTO games VALUES ('g1', 'hex8', 2)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, populate_initial_states)
    monkeypatch.setattr(
        populate_initial_states,
        "find_canonical_databases",
        lambda: [str(empty_db), str(valid_db)],
    )
    monkeypatch.setattr(sys, "argv", ["populate_initial_states.py", "--all", "--dry-run"])

    with pytest.raises(SystemExit) as exc:
        populate_initial_states.main()
    assert exc.value.code != 0
    captured = capsys.readouterr()
    assert str(empty_db) in captured.err
    assert "Total: 1 entries created for 1 games" in captured.out
    assert wal.exists() and wal.read_bytes() == b"pending-populate-wal"
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Real run populates exact 1 initial_state row
    found, created = populate_initial_states.process_database(str(valid_db), dry_run=False)
    assert (found, created) == (1, 1)
    check_conn = sqlite3.connect(valid_db)
    assert check_conn.execute("SELECT COUNT(*) FROM game_initial_state").fetchone()[0] == 1
    check_conn.close()
