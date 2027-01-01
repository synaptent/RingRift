"""Regression tests for read-only/closing SQLite & NPZ handles in pipeline monitoring scripts."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.utils import sqlite_utils
from scripts import pipeline_dashboard, pipeline_health, pipeline_watchdog


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_sqlite_tracker(monkeypatch: pytest.MonkeyPatch, *modules: Any) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    for mod in (*modules, sqlite_utils):
        monkeypatch.setattr(mod.sqlite3, "connect", _tracking_connect)
    return opened


def test_pipeline_dashboard_closes_on_error_preserves_wal_and_returns_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)
    empty_games = games_dir / "selfplay.db"
    empty_games.write_bytes(b"")
    games_wal = games_dir / "selfplay.db-wal"
    games_wal.write_bytes(b"pending-dash-games-wal")

    empty_elo = tmp_path / "data" / "unified_elo.db"
    empty_elo.write_bytes(b"")
    elo_wal = tmp_path / "data" / "unified_elo.db-wal"
    elo_wal.write_bytes(b"pending-dash-elo-wal")

    monkeypatch.setattr(pipeline_dashboard, "AI_SERVICE_ROOT", tmp_path)

    with pytest.raises(sqlite3.OperationalError):
        pipeline_dashboard.get_game_counts()
    assert games_wal.exists() and games_wal.read_bytes() == b"pending-dash-games-wal"

    assert pipeline_dashboard.get_top_elo() == []
    assert elo_wal.exists() and elo_wal.read_bytes() == b"pending-dash-elo-wal"

    # Positive controls on valid DBs
    games_wal.unlink()
    elo_wal.unlink()
    conn = sqlite3.connect(empty_games)
    conn.execute("CREATE TABLE games (board_type TEXT, num_players INTEGER)")
    conn.execute("INSERT INTO games VALUES ('hex8', 2)")
    conn.execute("INSERT INTO games VALUES ('hex8', 2)")
    conn.commit()
    conn.close()

    conn = sqlite3.connect(empty_elo)
    conn.execute("CREATE TABLE participants (participant_id TEXT, model_path TEXT)")
    conn.execute(
        "CREATE TABLE elo_ratings (participant_id TEXT, board_type TEXT, num_players INTEGER, rating REAL, games_played INTEGER, archived_at REAL)"
    )
    conn.execute("INSERT INTO participants VALUES ('m1', '/models/canonical_hex8_2p.pth')")
    conn.execute("INSERT INTO elo_ratings VALUES ('m1', 'hex8', 2, 1650.0, 20, NULL)")
    conn.commit()
    conn.close()

    opened = _install_sqlite_tracker(monkeypatch, pipeline_dashboard)
    assert pipeline_dashboard.get_game_counts() == {"hex8_2p": 2}
    assert pipeline_dashboard.get_top_elo() == [("canonical_hex8_2p.pth", "hex8_2p", 1650.0, 20)]
    assert len(opened) == 2 and all(c.closed_by_caller for c in opened)


def test_pipeline_health_closes_on_error_preserves_wal_and_returns_stats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_sqlite_tracker(monkeypatch, pipeline_health)
    pipeline_health.query_generation_stats(broken_db, "hex8_2p")
    pipeline_health.query_elo_stats(broken_db, "hex8_2p")
    assert len(opened) == 2
    assert all(c.closed_by_caller for c in opened), "Leaked SQLite connections in pipeline_health"

    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-health-wal")

    pipeline_health.query_generation_stats(empty_db, "hex8_2p")
    pipeline_health.query_elo_stats(empty_db, "hex8_2p")
    assert wal.exists() and wal.read_bytes() == b"pending-health-wal"

    # Positive controls
    valid_db = tmp_path / "valid.db"
    now = time.time()
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE model_generations (board_type TEXT, num_players INTEGER, training_samples INTEGER, created_at REAL)"
    )
    conn.execute("INSERT INTO model_generations VALUES ('hex8', 2, 1000, ?)", (now,))
    conn.execute(
        "CREATE TABLE elo_progress (config_key TEXT, best_elo REAL, games_played INTEGER, vs_random_win_rate REAL, vs_heuristic_win_rate REAL, best_model_id TEXT, timestamp REAL)"
    )
    conn.execute("INSERT INTO elo_progress VALUES ('hex8_2p', 1610.0, 25, 0.9, 0.7, 'm1', ?)", (now,))
    conn.commit()
    conn.close()

    opened.clear()
    gen = pipeline_health.query_generation_stats(valid_db, "hex8_2p")
    elo = pipeline_health.query_elo_stats(valid_db, "hex8_2p")
    assert gen["total_generations"] == 1 and gen["generations_with_data"] == 1
    assert elo["current_elo"] == 1610.0 and elo["best_model_id"] == "m1"
    assert len(opened) == 2 and all(c.closed_by_caller for c in opened)


def test_pipeline_watchdog_closes_sqlite_and_npz_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_sqlite_tracker(monkeypatch, pipeline_watchdog)
    assert pipeline_watchdog._query_db(str(broken_db), "SELECT * FROM missing") == []
    assert len(opened) == 1 and opened[0].closed_by_caller

    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-watchdog-wal")

    assert pipeline_watchdog._query_db(str(empty_db), "SELECT 1") == []
    assert wal.exists() and wal.read_bytes() == b"pending-watchdog-wal"

    # NPZ checksum must close NpzFile handle and return exact sum
    npz_path = tmp_path / "sample.npz"
    np.savez(npz_path, features=np.array([1.5, 2.5, 3.0], dtype=np.float32))

    npz_opened: list[np.lib.npyio.NpzFile] = []
    closed_ids: set[int] = set()
    real_load = np.load
    real_close = np.lib.npyio.NpzFile.close

    def _track_load(*args: Any, **kwargs: Any) -> Any:
        loaded = real_load(*args, **kwargs)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            npz_opened.append(loaded)
        return loaded

    def _track_close(self: np.lib.npyio.NpzFile) -> None:
        closed_ids.add(id(self))
        real_close(self)

    monkeypatch.setattr(np, "load", _track_load)
    monkeypatch.setattr(np.lib.npyio.NpzFile, "close", _track_close)

    checksum = pipeline_watchdog._npz_checksum(npz_path)
    assert checksum == pytest.approx(7.0)
    assert len(npz_opened) == 1 and id(npz_opened[0]) in closed_ids
