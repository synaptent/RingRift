"""Regression tests for thread-local SQLite connection close and setup leaks."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest


class _FailingHealthCheckConn:
    """Fake SQLite connection whose SELECT 1 check fails while still open."""

    def __init__(self) -> None:
        self.closed = False

    def execute(self, sql: str, *_args, **_kwargs):
        if sql.strip().upper() == "SELECT 1":
            raise sqlite3.OperationalError("disk I/O error")
        return None

    def close(self) -> None:
        self.closed = True


class _FailRowFactoryConn:
    """Fake SQLite connection whose row_factory assignment fails during setup."""

    def __init__(self) -> None:
        self.closed = False

    @property
    def row_factory(self):
        return None

    @row_factory.setter
    def row_factory(self, _value) -> None:
        raise RuntimeError("row_factory setup failed")

    def close(self) -> None:
        self.closed = True


class _PragmaFailingConn:
    """Fake SQLite connection that fails during PRAGMA setup."""

    def __init__(self, exc: Exception | None = None) -> None:
        self.exc = exc
        self.closed = False
        self.row_factory = None
        self.pragmas: list[str] = []

    def execute(self, sql: str, *_args, **_kwargs):
        self.pragmas.append(sql)
        if self.exc is not None and sql.strip().upper().startswith("PRAGMA"):
            raise self.exc
        return None

    def close(self) -> None:
        self.closed = True


def test_elo_service_closes_stale_connection_when_health_check_fails(tmp_path: Path):
    from app.training.elo_service import EloService

    service = EloService(db_path=tmp_path / "elo.db")
    try:
        stale = _FailingHealthCheckConn()
        service._local.connection = stale

        fresh = service._get_connection()
        assert fresh is not stale
        assert stale.closed is True
    finally:
        conn = getattr(service._local, "connection", None)
        if conn is not None:
            conn.close()


def test_elo_service_closes_and_does_not_cache_connection_on_setup_error(
    monkeypatch, tmp_path: Path
):
    from app.training import elo_service as mod

    service = mod.EloService(db_path=tmp_path / "elo_setup.db")
    old_conn = getattr(service._local, "connection", None)
    if old_conn is not None:
        old_conn.close()
    service._local.connection = None

    broken = _FailRowFactoryConn()
    monkeypatch.setattr(mod.sqlite3, "connect", lambda *_a, **_kw: broken)

    with pytest.raises(RuntimeError, match="row_factory setup failed"):
        service._get_connection()

    assert broken.closed is True
    assert getattr(service._local, "connection", None) is None


def test_evaluation_status_tracker_closes_stale_connection_on_health_check_failure(
    tmp_path: Path,
):
    from app.training.evaluation_status import EvaluationStatusTracker

    tracker = EvaluationStatusTracker(db_path=tmp_path / "eval_status.db")
    try:
        stale = _FailingHealthCheckConn()
        tracker._local.conn = stale

        fresh = tracker._get_connection()
        assert fresh is not stale
        assert stale.closed is True
    finally:
        conn = getattr(tracker._local, "conn", None)
        if conn is not None:
            conn.close()


def test_cross_process_events_closes_connection_on_pragma_retry(
    monkeypatch, tmp_path: Path
):
    from app.coordination import cross_process_events as mod

    queue = mod.CrossProcessEventQueue.__new__(mod.CrossProcessEventQueue)
    queue.db_path = tmp_path / "events.db"
    queue._local = threading.local()
    queue._connections_lock = threading.Lock()
    queue._connections_by_thread = {}

    first = _PragmaFailingConn(sqlite3.OperationalError("database is locked"))
    second = _PragmaFailingConn(None)
    created = iter([first, second])

    monkeypatch.setattr(mod.sqlite3, "connect", lambda *_a, **_kw: next(created))
    monkeypatch.setattr(mod.time, "sleep", lambda *_a, **_kw: None)

    conn = queue._get_connection(_from_init=True)
    assert conn is second
    assert first.closed is True
    assert second.closed is False


def test_cross_process_events_closes_and_unsets_connection_on_fatal_pragma_error(
    monkeypatch, tmp_path: Path
):
    from app.coordination import cross_process_events as mod

    queue = mod.CrossProcessEventQueue.__new__(mod.CrossProcessEventQueue)
    queue.db_path = tmp_path / "events_corrupt.db"
    queue._local = threading.local()
    queue._connections_lock = threading.Lock()
    queue._connections_by_thread = {}

    broken = _PragmaFailingConn(sqlite3.DatabaseError("file is not a database"))
    monkeypatch.setattr(mod.sqlite3, "connect", lambda *_a, **_kw: broken)

    with pytest.raises(sqlite3.DatabaseError, match="not a database"):
        queue._get_connection(_from_init=True)

    assert broken.closed is True
    assert getattr(queue._local, "conn", None) is None
    assert queue._connections_by_thread == {}
