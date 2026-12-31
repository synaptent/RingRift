"""Regression tests for SQLite connection leaks in Elo, evaluation, registry, and lifecycle modules.

Verifies that:
- EloDatabase._get_connection() and EvaluationStatusTracker._get_connection() close
  the newly opened connection and do not cache a half-configured handle in thread-local
  storage if PRAGMA setup raises.
- OrchestratorRegistry._get_conn() closes its connection if PRAGMA busy_timeout raises.
- ModelLifecycleCoordinator._on_training_completed() closes its SQLite connection after
  updating model_generations rather than relying on Connection.__exit__ alone.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.coordination import model_lifecycle_coordinator as mlc_mod
from app.coordination.orchestrator_registry import OrchestratorRegistry
from app.tournament.unified_elo_db import EloDatabase
from app.training.evaluation_status import EvaluationStatusTracker


class _TrackedConnection:
    """Proxy over a real sqlite3.Connection that records close() calls."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        fail_on_sql: str | None = None,
        fail_exc: Exception | None = None,
    ) -> None:
        self._conn = conn
        self._fail_on_sql = fail_on_sql
        self._fail_exc = fail_exc
        self.closed = False

    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    def __enter__(self):
        self._conn.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return self._conn.__exit__(exc_type, exc_val, exc_tb)

    @property
    def row_factory(self):
        return self._conn.row_factory

    @row_factory.setter
    def row_factory(self, value) -> None:
        self._conn.row_factory = value

    def execute(self, sql: str, *args, **kwargs):
        if self._fail_on_sql and self._fail_on_sql in sql:
            assert self._fail_exc is not None
            raise self._fail_exc
        return self._conn.execute(sql, *args, **kwargs)

    def close(self) -> None:
        self.closed = True
        self._conn.close()


def test_unified_elo_db_closes_and_clears_connection_when_pragma_fails(tmp_path: Path) -> None:
    db = EloDatabase.__new__(EloDatabase)
    db.db_path = tmp_path / "unified_elo.db"
    db._local = threading.local()

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(
            real_connect(*args, **kwargs),
            fail_on_sql="PRAGMA journal_mode=WAL",
            fail_exc=sqlite3.OperationalError("database is locked"),
        )
        opened.append(wrapped)
        return wrapped

    with (
        patch("app.tournament.unified_elo_db.sqlite3.connect", side_effect=tracking_connect),
        pytest.raises(sqlite3.OperationalError, match="database is locked"),
    ):
        db._get_connection()

    assert len(opened) == 1
    assert opened[0].closed
    assert getattr(db._local, "conn", None) is None


def test_evaluation_status_tracker_closes_and_clears_connection_when_pragma_fails(tmp_path: Path) -> None:
    tracker = EvaluationStatusTracker.__new__(EvaluationStatusTracker)
    tracker.db_path = tmp_path / "eval_status.db"
    tracker._local = threading.local()

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(
            real_connect(*args, **kwargs),
            fail_on_sql="PRAGMA journal_mode=WAL",
            fail_exc=sqlite3.OperationalError("database is locked"),
        )
        opened.append(wrapped)
        return wrapped

    with (
        patch("app.training.evaluation_status.sqlite3.connect", side_effect=tracking_connect),
        pytest.raises(sqlite3.OperationalError, match="database is locked"),
    ):
        tracker._get_connection()

    assert len(opened) == 1
    assert opened[0].closed
    assert getattr(tracker._local, "conn", None) is None


def test_orchestrator_registry_closes_connection_when_busy_timeout_pragma_fails(tmp_path: Path) -> None:
    registry = OrchestratorRegistry.__new__(OrchestratorRegistry)
    registry._db_path = tmp_path / "orchestrator_registry.db"

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(
            real_connect(*args, **kwargs),
            fail_on_sql="PRAGMA busy_timeout=",
            fail_exc=sqlite3.OperationalError("database is locked"),
        )
        opened.append(wrapped)
        return wrapped

    with (
        patch("app.coordination.orchestrator_registry.sqlite3.connect", side_effect=tracking_connect),
        pytest.raises(sqlite3.OperationalError, match="database is locked"),
        registry._get_conn(),
    ):
        pass

    assert len(opened) == 1
    assert opened[0].closed


def test_model_lifecycle_coordinator_closes_generation_update_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gen_db = tmp_path / "generations.db"
    with sqlite3.connect(str(gen_db)) as seed:
        seed.execute(
            "CREATE TABLE model_generations ("
            "generation_id INTEGER PRIMARY KEY, "
            "training_samples INTEGER, "
            "training_games INTEGER)"
        )
        seed.execute(
            "INSERT INTO model_generations (generation_id, training_samples, training_games) "
            "VALUES (7, 0, 0)"
        )
        seed.commit()
    seed.close()

    class _FakeTracker:
        db_path = gen_db

        def get_latest_generation(self, board_type: str, num_players: int):
            return SimpleNamespace(
                generation_id=7,
                created_at=time.time(),
                training_samples=0,
            )

        def record_generation(self, **kwargs):
            raise AssertionError("Should update existing generation instead of recording duplicate")

    coord = mlc_mod.ModelLifecycleCoordinator()
    monkeypatch.setattr(mlc_mod, "HAS_GENERATION_TRACKER", True)
    monkeypatch.setattr(mlc_mod, "get_generation_tracker", lambda: _FakeTracker())

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    event = SimpleNamespace(
        payload={
            "model_id": "hex8_2p_gen7",
            "config_key": "hex8_2p",
            "training_samples": 1200,
            "training_games": 30,
            "duration_seconds": 0.0,
        }
    )

    with patch("sqlite3.connect", side_effect=tracking_connect):
        asyncio.run(coord._on_training_completed(event))

    assert len(opened) == 1
    assert opened[0].closed

    verify = sqlite3.connect(str(gen_db))
    try:
        row = verify.execute(
            "SELECT training_samples, training_games FROM model_generations WHERE generation_id = 7"
        ).fetchone()
    finally:
        verify.close()
    assert row == (1200, 30)
