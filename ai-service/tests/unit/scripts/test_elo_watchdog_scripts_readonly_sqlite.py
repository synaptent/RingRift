"""Regression tests for read-only/closing SQLite handles in Elo & watchdog scripts."""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import (
    elo_progress_monitor,
    master_loop_watchdog,
    reconcile_elo_ids,
    refresh_stale_elo,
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


def test_elo_progress_monitor_reads_valid_and_preserves_pending_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    valid_db = tmp_path / "unified_elo.db"
    conn = sqlite3.connect(valid_db)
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
            peak_rating REAL
        )
        """
    )
    conn.execute(
        "INSERT INTO elo_ratings VALUES ('best_hex8', 'hex8', 2, 1850.0, 50, 35, 15, 1860.0)"
    )
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, elo_progress_monitor)
    monkeypatch.setattr(elo_progress_monitor, "get_elo_db_path", lambda: valid_db)
    monkeypatch.setattr(sys, "argv", ["elo_progress_monitor.py"])
    rc = elo_progress_monitor.main()
    assert rc == 0
    out = capsys.readouterr().out
    assert "hex8_2p" in out and "1850.0" in out
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-elo-prog-mon-wal")

    monkeypatch.setattr(elo_progress_monitor, "get_elo_db_path", lambda: empty_db)
    with pytest.raises(sqlite3.OperationalError):
        elo_progress_monitor.main()
    assert wal.exists() and wal.read_bytes() == b"pending-elo-prog-mon-wal"


def test_refresh_stale_elo_reads_valid_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    valid_db = tmp_path / "unified_elo.db"
    old_ts = time.time() - (45 * 86400)
    conn = sqlite3.connect(valid_db)
    conn.execute("CREATE TABLE match_history (harness_type TEXT)")
    conn.execute("INSERT INTO match_history VALUES ('gumbel_mcts')")
    conn.execute(
        """
        CREATE TABLE elo_ratings (
            participant_id TEXT,
            board_type TEXT,
            num_players INTEGER,
            rating REAL,
            last_update REAL,
            archived_at REAL
        )
        """
    )
    conn.execute(
        "INSERT INTO elo_ratings VALUES ('stale_m1', 'hex8', 2, 1600.0, ?, NULL)",
        (old_ts,),
    )
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, refresh_stale_elo)
    monkeypatch.setattr(refresh_stale_elo, "get_db_path", lambda: valid_db)
    monkeypatch.setattr(sys, "argv", ["refresh_stale_elo.py", "--age-days", "30", "--dry-run"])
    refresh_stale_elo.main()
    out = capsys.readouterr().out
    assert "Found 1 entries older than 30 days" in out
    assert "stale_m1" in out
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: schema error closes connection
    opened.clear()
    monkeypatch.setattr(refresh_stale_elo, "get_db_path", lambda: broken_db)
    with pytest.raises(sqlite3.Error):
        refresh_stale_elo.main()
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-refresh-elo-wal")

    monkeypatch.setattr(refresh_stale_elo, "get_db_path", lambda: empty_db)
    with pytest.raises(sqlite3.OperationalError):
        refresh_stale_elo.main()
    assert wal.exists() and wal.read_bytes() == b"pending-refresh-elo-wal"


def test_reconcile_elo_ids_dry_run_is_readonly_and_preserves_pending_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_db = tmp_path / "unified_elo.db"
    conn = sqlite3.connect(valid_db)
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
            draws INTEGER,
            peak_rating REAL
        )
        """
    )
    conn.execute("CREATE TABLE match_history (participant_ids TEXT)")
    conn.execute(
        "INSERT INTO elo_ratings VALUES ('canonical_hex8_2p', 'hex8', 2, 1620.0, 20, 12, 8, 0, 1650.0)"
    )
    conn.execute(
        "INSERT INTO match_history VALUES (?)",
        (json.dumps(["canonical_hex8_2p", "heuristic_v1"]),),
    )
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, reconcile_elo_ids)
    monkeypatch.setattr(sys, "argv", ["reconcile_elo_ids.py", "--db", str(valid_db), "--dry-run"])
    reconcile_elo_ids.main()
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Dry-run must leave DB unmodified
    check_conn = sqlite3.connect(valid_db)
    pid = check_conn.execute("SELECT participant_id FROM elo_ratings").fetchone()[0]
    check_conn.close()
    assert pid == "canonical_hex8_2p"

    # Negative control: empty DB beside pending -wal preserves -wal on --dry-run
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-reconcile-ids-wal")

    monkeypatch.setattr(sys, "argv", ["reconcile_elo_ids.py", "--db", str(empty_db), "--dry-run"])
    with pytest.raises(sqlite3.OperationalError):
        reconcile_elo_ids.main()
    assert wal.exists() and wal.read_bytes() == b"pending-reconcile-ids-wal"


def test_master_loop_watchdog_reads_heartbeat_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_db = tmp_path / "state.db"
    conn = sqlite3.connect(valid_db)
    conn.execute("CREATE TABLE heartbeat (id INTEGER PRIMARY KEY, last_beat REAL, loop_iteration INTEGER, status TEXT)")
    conn.execute("INSERT INTO heartbeat VALUES (1, 1700000123.5, 42, 'running')")
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    watchdog = master_loop_watchdog.MasterLoopWatchdog()
    opened = _install_tracker(monkeypatch, master_loop_watchdog)

    monkeypatch.setattr(master_loop_watchdog, "STATE_DB_PATH", valid_db)
    assert watchdog._get_heartbeat_info() == (1700000123.5, 42, "running")
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: schema error returns (None, None, None) and closes connection
    opened.clear()
    monkeypatch.setattr(master_loop_watchdog, "STATE_DB_PATH", broken_db)
    assert watchdog._get_heartbeat_info() == (None, None, None)
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-watchdog-wal")

    monkeypatch.setattr(master_loop_watchdog, "STATE_DB_PATH", empty_db)
    assert watchdog._get_heartbeat_info() == (None, None, None)
    assert wal.exists() and wal.read_bytes() == b"pending-watchdog-wal"
