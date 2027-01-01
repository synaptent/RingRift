"""Tests that thread-local SQLite training DBs close finished worker-thread connections."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest


def _assert_closed(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")


def test_registry_database_close_closes_finished_worker_thread_connection(tmp_path: Path) -> None:
    """RegistryDatabase.close() closes connections left behind by exited worker threads."""
    from app.training.model_registry import ModelRegistry

    registry = ModelRegistry(registry_dir=tmp_path / "registry")
    worker_conns: list[sqlite3.Connection] = []

    def _worker() -> None:
        conn = registry.db.conn
        conn.execute("SELECT 1").fetchone()
        worker_conns.append(conn)

    t = threading.Thread(target=_worker)
    t.start()
    t.join()

    assert len(worker_conns) == 1
    registry.close()
    _assert_closed(worker_conns[0])


def test_gauntlet_results_db_close_closes_finished_worker_thread_connection(tmp_path: Path) -> None:
    """GauntletResultsDB.close() closes connections left behind by exited worker threads."""
    from app.training.gauntlet_results_db import GauntletResultsDB

    db = GauntletResultsDB(db_path=tmp_path / "gauntlet.db")
    worker_conns: list[sqlite3.Connection] = []

    def _worker() -> None:
        with db._get_conn() as conn:
            conn.execute("SELECT 1").fetchone()
            worker_conns.append(conn)

    t = threading.Thread(target=_worker)
    t.start()
    t.join()

    assert len(worker_conns) == 1
    db.close()
    _assert_closed(worker_conns[0])


def test_evaluation_status_tracker_close_closes_finished_worker_thread_connection(
    tmp_path: Path,
) -> None:
    """EvaluationStatusTracker.close() closes connections left behind by exited worker threads."""
    from app.training.evaluation_status import EvaluationStatusTracker

    tracker = EvaluationStatusTracker(db_path=tmp_path / "eval_status.db")
    worker_conns: list[sqlite3.Connection] = []

    def _worker() -> None:
        conn = tracker._get_connection()
        conn.execute("SELECT 1").fetchone()
        worker_conns.append(conn)

    t = threading.Thread(target=_worker)
    t.start()
    t.join()

    assert len(worker_conns) == 1
    tracker.close()
    _assert_closed(worker_conns[0])


def test_elo_service_close_closes_finished_worker_thread_connection(tmp_path: Path) -> None:
    """EloService.close() closes connections left behind by exited worker threads."""
    from app.training.elo_service import EloService

    service = EloService(db_path=tmp_path / "elo.db", enforce_single_writer=False, use_raft=False)
    worker_conns: list[sqlite3.Connection] = []

    def _worker() -> None:
        conn = service._get_connection()
        conn.execute("SELECT 1").fetchone()
        worker_conns.append(conn)

    t = threading.Thread(target=_worker)
    t.start()
    t.join()

    assert len(worker_conns) == 1
    service.close()
    _assert_closed(worker_conns[0])


def test_close_does_not_close_live_other_thread_connection(tmp_path: Path) -> None:
    """close() must not close a SQLite connection owned by a thread that is still running."""
    from app.training.gauntlet_results_db import GauntletResultsDB

    db = GauntletResultsDB(db_path=tmp_path / "live_gauntlet.db")
    opened = threading.Event()
    release = threading.Event()
    worker_conns: list[sqlite3.Connection] = []
    still_usable: list[bool] = []

    def _worker() -> None:
        with db._get_conn() as conn:
            conn.execute("SELECT 1").fetchone()
            worker_conns.append(conn)
        opened.set()
        release.wait(timeout=5.0)
        try:
            with db._get_conn() as conn:
                still_usable.append(conn.execute("SELECT 1").fetchone()[0] == 1)
        except sqlite3.Error:
            still_usable.append(False)

    t = threading.Thread(target=_worker)
    t.start()
    assert opened.wait(timeout=5.0)

    # Calling close() from main thread while worker is still alive must leave worker's conn open.
    db.close()
    release.set()
    t.join()

    assert still_usable == [True]
    # Once the worker has exited, a subsequent close() cleans up its connection.
    db.close()
    _assert_closed(worker_conns[0])
