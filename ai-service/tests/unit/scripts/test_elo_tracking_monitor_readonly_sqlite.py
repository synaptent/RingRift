"""Regression tests for read-only/closing SQLite handles in Elo & curriculum monitoring scripts."""

from __future__ import annotations

import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import (
    monitor_curriculum_allocation,
    monitor_improvement,
    track_elo_improvement,
    track_elo_progress,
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


def test_track_elo_improvement_export_closes_conn_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Positive control: valid DB exported via main() --export closes connection and writes exact CSV
    valid_db = tmp_path / "elo.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE elo_ratings (model_id TEXT, board_type TEXT, num_players INTEGER, rating REAL, games_played INTEGER, wins INTEGER, losses INTEGER, last_update REAL)"
    )
    conn.execute(
        "CREATE TABLE rating_history (model_id TEXT, rating REAL, games_played INTEGER, timestamp REAL)"
    )
    conn.execute(
        "INSERT INTO elo_ratings VALUES ('m1', 'hex8', 2, 1650.0, 20, 14, 6, 1700000000.0)"
    )
    conn.execute("INSERT INTO rating_history VALUES ('m1', 1650.0, 20, 1700000000.0)")
    conn.commit()
    conn.close()

    out_csv = tmp_path / "out.csv"
    opened = _install_tracker(monkeypatch, track_elo_improvement)
    monkeypatch.setattr(track_elo_improvement, "AI_SERVICE_ROOT", tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["track_elo_improvement.py", "--db", "elo.db", "--export", str(out_csv)],
    )
    track_elo_improvement.main()

    assert out_csv.exists()
    csv_text = out_csv.read_text(encoding="utf-8")
    assert "m1,1650.0,20," in csv_text
    assert len(opened) == 1
    assert opened[0].closed_by_caller, "Leaked SQLite connection on track_elo_improvement --export"

    # Negative control: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-track-elo-imp-wal")

    with pytest.raises(sqlite3.OperationalError):
        track_elo_improvement.get_db_connection(str(empty_db))
    assert wal.exists() and wal.read_bytes() == b"pending-track-elo-imp-wal"


def test_track_elo_progress_reads_valid_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_db = tmp_path / "elo.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE elo_ratings (participant_id TEXT, rating REAL, games_played INTEGER, archived_at REAL)"
    )
    conn.executemany(
        "INSERT INTO elo_ratings VALUES (?, ?, ?, ?)",
        [
            ("ringrift_hex8_2p_v1", 1580.5, 40, None),
            ("ringrift_hex8_2p_old", 1400.0, 50, 1700000000.0),
        ],
    )
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, track_elo_progress)
    monkeypatch.setattr(track_elo_progress, "ELO_DB", valid_db)
    elos = track_elo_progress.get_current_elos()
    assert elos["hex8_2p"] == {"elo": 1580.5, "games": 40}
    assert elos["square8_2p"] == {"elo": None, "games": 0}
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: schema error closes connection
    opened.clear()
    monkeypatch.setattr(track_elo_progress, "ELO_DB", broken_db)
    with pytest.raises(sqlite3.Error):
        track_elo_progress.get_current_elos()
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-track-elo-prog-wal")

    monkeypatch.setattr(track_elo_progress, "ELO_DB", empty_db)
    with pytest.raises(sqlite3.OperationalError):
        track_elo_progress.get_current_elos()
    assert wal.exists() and wal.read_bytes() == b"pending-track-elo-prog-wal"


def test_monitor_improvement_reads_valid_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_db = tmp_path / "elo.db"
    conn = sqlite3.connect(valid_db)
    conn.execute("CREATE TABLE match_history (id INTEGER)")
    conn.executemany("INSERT INTO match_history VALUES (?)", [(1,), (2,), (3,)])
    conn.execute(
        "CREATE TABLE elo_ratings (participant_id TEXT, rating REAL, games_played INTEGER, archived_at REAL)"
    )
    min_games = monitor_improvement.MIN_GAMES_SIGNIFICANT + 10
    conn.executemany(
        "INSERT INTO elo_ratings VALUES (?, ?, ?, ?)",
        [
            ("ringrift_hex8_2p_best", 1800.0, min_games, None),
            ("ringrift_hex8_2p_weak", 900.0, min_games, None),
            ("ringrift_hex8_2p_arch", 1500.0, min_games, 1700000000.0),
        ],
    )
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, monitor_improvement)
    monkeypatch.setattr(monitor_improvement, "ELO_DB_PATH", valid_db)
    stats = monitor_improvement.get_elo_stats()
    assert stats["total_matches"] == 3
    assert stats["active_models"] == 2
    assert stats["archived_models"] == 1
    assert stats["top_model"]["name"] == "ringrift_hex8_2p_best"
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: schema error closes connection
    opened.clear()
    monkeypatch.setattr(monitor_improvement, "ELO_DB_PATH", broken_db)
    with pytest.raises(sqlite3.Error):
        monitor_improvement.get_elo_stats()
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-monitor-imp-wal")

    monkeypatch.setattr(monitor_improvement, "ELO_DB_PATH", empty_db)
    with pytest.raises(sqlite3.OperationalError):
        monitor_improvement.get_elo_stats()
    assert wal.exists() and wal.read_bytes() == b"pending-monitor-imp-wal"


def test_monitor_curriculum_allocation_reads_valid_warns_unreadable_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Empty DB sorted alongside valid DB
    empty_db = tmp_path / "selfplay_a_empty.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "selfplay_a_empty.db-wal"
    wal.write_bytes(b"pending-curriculum-wal")

    valid_db = tmp_path / "canonical_hex8_2p.db"
    now_iso = datetime.now().isoformat()
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE games (board_type TEXT, num_players INTEGER, status TEXT, created_at TEXT)"
    )
    conn.executemany(
        "INSERT INTO games VALUES (?, ?, ?, ?)",
        [
            ("hex8", 2, "complete", now_iso),
            ("hex8", 2, "complete", now_iso),
            ("hex8", 2, "in_progress", now_iso),
        ],
    )
    conn.commit()
    conn.close()

    broken_db = tmp_path / "selfplay_broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE games (wrong_col INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, monitor_curriculum_allocation)
    monkeypatch.setattr(monitor_curriculum_allocation, "GAMES_DIR", tmp_path)

    stats = monitor_curriculum_allocation.get_game_counts_from_dbs()
    assert stats["hex8_2p"].total_games == 2
    assert stats["hex8_2p"].games_24h == 2
    assert wal.exists() and wal.read_bytes() == b"pending-curriculum-wal"
    out = capsys.readouterr().out
    assert "Warning: Could not read" in out
    assert len(opened) >= 2
    assert all(c.closed_by_caller for c in opened), "Leaked SQLite connection in monitor_curriculum_allocation"
