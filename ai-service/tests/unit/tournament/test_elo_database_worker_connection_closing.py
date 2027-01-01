"""Tests that EloDatabase.close() cleans up finished worker-thread SQLite connections."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest


def _assert_closed(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")


def test_elo_database_close_closes_finished_worker_thread_connection(tmp_path: Path) -> None:
    """EloDatabase.close() closes connections left behind by exited worker threads."""
    from app.tournament.unified_elo_db import EloDatabase

    db = EloDatabase(db_path=tmp_path / "unified_elo.db")
    worker_conns: list[sqlite3.Connection] = []

    def _worker() -> None:
        conn = db._get_connection()
        conn.execute("SELECT 1").fetchone()
        worker_conns.append(conn)

    t = threading.Thread(target=_worker)
    t.start()
    t.join()

    assert len(worker_conns) == 1
    db.close()
    _assert_closed(worker_conns[0])


def test_elo_database_close_preserves_live_other_thread_connection(tmp_path: Path) -> None:
    """EloDatabase.close() must not close a connection owned by a still-running thread."""
    from app.tournament.unified_elo_db import EloDatabase

    db = EloDatabase(db_path=tmp_path / "live_elo.db")
    opened = threading.Event()
    release = threading.Event()
    worker_conns: list[sqlite3.Connection] = []
    still_usable: list[bool] = []

    def _worker() -> None:
        conn = db._get_connection()
        conn.execute("SELECT 1").fetchone()
        worker_conns.append(conn)
        opened.set()
        release.wait(timeout=5.0)
        try:
            still_usable.append(db._get_connection().execute("SELECT 1").fetchone()[0] == 1)
        except sqlite3.Error:
            still_usable.append(False)

    t = threading.Thread(target=_worker)
    t.start()
    assert opened.wait(timeout=5.0)

    db.close()
    release.set()
    t.join()

    assert still_usable == [True]
    db.close()
    _assert_closed(worker_conns[0])
