"""Regression tests for read-only/closing SQLite handles in Elo reporting scripts."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import elo_metrics_exporter, elo_status_dashboard, elo_velocity_report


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
        monkeypatch.setattr(mod.sqlite3, "connect", _tracking_connect)
    return opened


def test_elo_status_dashboard_preserves_wal_and_returns_expected_ratings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-status-wal")

    with pytest.raises(sqlite3.OperationalError):
        elo_status_dashboard.get_config_status(empty_db)
    assert wal.exists() and wal.read_bytes() == b"pending-status-wal"

    valid_db = tmp_path / "valid.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE elo_ratings (board_type TEXT, num_players INTEGER, rating REAL, games_played INTEGER)"
    )
    conn.execute("INSERT INTO elo_ratings VALUES ('hex8', 2, 1725.5, 42)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, elo_status_dashboard)
    statuses = elo_status_dashboard.get_config_status(valid_db)
    hex8_2p = next(s for s in statuses if s.config_key == "hex8_2p")
    assert hex8_2p.current_elo == 1725.5
    assert hex8_2p.games_played == 42
    assert len(opened) == 1 and opened[0].closed_by_caller


def test_elo_velocity_report_closes_on_error_preserves_wal_and_returns_velocity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, elo_velocity_report)
    with pytest.raises(sqlite3.Error):
        elo_velocity_report.get_elo_velocity(broken_db)
    assert len(opened) == 1 and opened[0].closed_by_caller

    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-velocity-wal")

    with pytest.raises(sqlite3.OperationalError):
        elo_velocity_report.get_elo_velocity(empty_db)
    assert wal.exists() and wal.read_bytes() == b"pending-velocity-wal"

    valid_db = tmp_path / "valid.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE elo_ratings (participant_id TEXT, board_type TEXT, num_players INTEGER, rating REAL, games_played INTEGER)"
    )
    conn.execute(
        "CREATE TABLE rating_history (participant_id TEXT, board_type TEXT, num_players INTEGER, rating REAL, timestamp REAL)"
    )
    conn.execute("INSERT INTO elo_ratings VALUES ('canonical_hex8_2p', 'hex8', 2, 1620.0, 50)")
    conn.execute(
        "INSERT INTO rating_history VALUES ('canonical_hex8_2p', 'hex8', 2, 1500.0, ?)",
        (time.time() - 48 * 3600,),
    )
    conn.commit()
    conn.close()

    opened.clear()
    report = elo_velocity_report.get_elo_velocity(valid_db, hours=24)
    assert "hex8_2p" in report
    assert report["hex8_2p"]["rating"] == 1620.0
    assert report["hex8_2p"]["velocity"] == pytest.approx(5.0)
    assert len(opened) == 1 and opened[0].closed_by_caller


def test_elo_metrics_exporter_closes_on_error_preserves_wal_and_returns_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    monkeypatch.setattr(elo_metrics_exporter, "ELO_DB_PATH", broken_db)
    opened = _install_tracker(monkeypatch, elo_metrics_exporter)
    with pytest.raises(sqlite3.Error):
        elo_metrics_exporter.get_current_elo_ratings()
    assert len(opened) == 1 and opened[0].closed_by_caller

    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-metrics-wal")

    monkeypatch.setattr(elo_metrics_exporter, "ELO_DB_PATH", empty_db)
    with pytest.raises(sqlite3.OperationalError):
        elo_metrics_exporter.get_current_elo_ratings()
    with pytest.raises(sqlite3.OperationalError):
        elo_metrics_exporter.get_elo_history()
    assert wal.exists() and wal.read_bytes() == b"pending-metrics-wal"

    valid_db = tmp_path / "valid.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE elo_ratings (participant_id TEXT, board_type TEXT, num_players INTEGER, rating REAL, games_played INTEGER, wins INTEGER, losses INTEGER, draws INTEGER, last_update REAL)"
    )
    conn.execute(
        "CREATE TABLE participants (participant_id TEXT, participant_type TEXT, model_version TEXT)"
    )
    conn.execute(
        "CREATE TABLE rating_history (participant_id TEXT, board_type TEXT, num_players INTEGER, rating REAL, games_played INTEGER, timestamp REAL)"
    )
    now = time.time()
    conn.execute(
        "INSERT INTO elo_ratings VALUES ('nn:hex8_2p', 'hex8', 2, 1650.0, 20, 12, 6, 2, ?)",
        (now,),
    )
    conn.execute("INSERT INTO participants VALUES ('nn:hex8_2p', 'neural', 'v2')")
    conn.execute(
        "INSERT INTO rating_history VALUES ('nn:hex8_2p', 'hex8', 2, 1650.0, 20, ?)",
        (now,),
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(elo_metrics_exporter, "ELO_DB_PATH", valid_db)
    opened.clear()
    rows = elo_metrics_exporter.get_current_elo_ratings()
    history = elo_metrics_exporter.get_elo_history(hours=24)
    assert len(rows) == 1 and rows[0][0] == "nn:hex8_2p"
    assert "hex8_2p" in history and len(history["hex8_2p"]) == 1
    assert len(opened) == 2 and all(c.closed_by_caller for c in opened)
