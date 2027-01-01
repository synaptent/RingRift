"""Regression tests for game_analysis.py sqlite3.Row fix and read-only SQLite handling."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import game_analysis


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(monkeypatch: pytest.MonkeyPatch) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    monkeypatch.setattr(game_analysis.sqlite3, "connect", _tracking_connect)
    monkeypatch.setattr(sqlite_utils.sqlite3, "connect", _tracking_connect)
    return opened


def _create_game_analysis_db(db_path: Path, *, include_victory_type: bool = True) -> None:
    moves_p1 = json.dumps(
        [
            {"type": "place_ring", "playerNumber": 1, "to": {"x": 2, "y": 3}},
            {"type": "place_ring", "playerNumber": 2, "to": {"x": 4, "y": 4}},
            {"type": "move_stack", "playerNumber": 1, "to": {"x": 3, "y": 3}},
        ]
    )
    conn = sqlite3.connect(db_path)
    if include_victory_type:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT,
                board_type TEXT,
                num_players INTEGER,
                status TEXT,
                winner INTEGER,
                victory_type TEXT,
                move_history TEXT
            )
            """
        )
        rows = [
            (f"g{i}", "hex8", 2, "completed", 1 if i < 4 else 2, "territory", moves_p1)
            for i in range(5)
        ]
        rows.append(("g_draw", "hex8", 2, "completed", None, "draw", moves_p1))
        rows.append(("g_active", "hex8", 2, "in_progress", None, None, moves_p1))
        conn.executemany("INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    else:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT,
                board_type TEXT,
                num_players INTEGER,
                status TEXT,
                winner INTEGER,
                move_history TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?)",
            ("g1", "hex8", 2, "completed", 1, moves_p1),
        )
    conn.commit()
    conn.close()


def test_game_analysis_reads_completed_games_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Positive control 1: DB with victory_type column (used to crash with sqlite3.Row.get AttributeError)
    valid_db = tmp_path / "games.db"
    _create_game_analysis_db(valid_db, include_victory_type=True)
    # Positive control 2: DB without optional victory_type column
    no_vt_db = tmp_path / "no_vt.db"
    _create_game_analysis_db(no_vt_db, include_victory_type=False)
    # Negative control 1 fixture
    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch)
    stats = game_analysis.analyze_game_database(valid_db, board_type="hex8", num_players=2)
    assert stats.total_games == 7
    assert stats.completed_games == 6
    assert stats.draw_games == 1
    assert stats.victory_types == {"territory": 5, "draw": 1}
    assert stats.win_rates_by_player[1] == pytest.approx(4 / 6)
    assert stats.win_rates_by_player[2] == pytest.approx(1 / 6)

    openings = game_analysis.analyze_opening_patterns(valid_db, board_type="hex8", num_players=2)
    assert len(openings) == 1
    assert openings[0]["count"] == 6
    assert openings[0]["win_rate"] == pytest.approx(4 / 6)

    losses = game_analysis.analyze_losses(valid_db, board_type="hex8", num_players=2, model_player=1)
    assert len(losses) == 1
    assert losses[0].game_id == "g4"

    blunder_stats, _ = game_analysis.find_blunders(valid_db, board_type="hex8", num_players=2)
    assert blunder_stats.total_positions == 18

    no_vt_stats = game_analysis.analyze_game_database(no_vt_db)
    assert no_vt_stats.completed_games == 1
    assert no_vt_stats.victory_types == {}

    assert len(opened) == 5
    assert all(c.closed_by_caller for c in opened)

    # Negative control 1: broken schema closes connection instead of leaking
    opened.clear()
    with pytest.raises(sqlite3.Error):
        game_analysis.analyze_game_database(broken_db)
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-game-analysis-wal")

    with pytest.raises(sqlite3.OperationalError):
        game_analysis.analyze_game_database(empty_db)
    assert wal.exists() and wal.read_bytes() == b"pending-game-analysis-wal"
