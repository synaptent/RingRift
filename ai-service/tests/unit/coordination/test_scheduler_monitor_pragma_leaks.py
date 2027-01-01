"""Regression tests for SQLite PRAGMA setup leaks in scheduler/monitor coordinators.

Verifies that DurationScheduler, QueueMonitor, LoadForecaster, and TrainingCoordinator
close their newly opened SQLite connection and leave self._local.conn unset if PRAGMA
setup raises (e.g. on a corrupt or locked database).
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination.duration_scheduler import DurationScheduler
from app.coordination.load_forecaster import LoadForecaster
from app.coordination.queue_monitor import QueueMonitor
from app.coordination.training_coordinator import TrainingCoordinator


class _TrackedConnection:
    """Proxy over a real sqlite3.Connection that records close() calls."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.closed = False

    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    @property
    def row_factory(self):
        return self._conn.row_factory

    @row_factory.setter
    def row_factory(self, value) -> None:
        self._conn.row_factory = value

    def close(self) -> None:
        self.closed = True
        self._conn.close()


def _make_corrupt_db(path: Path) -> Path:
    path.write_bytes(b"not a valid sqlite database file" * 16)
    return path


@pytest.mark.parametrize(
    ("cls", "path_attr", "patch_target"),
    [
        (DurationScheduler, "db_path", "app.coordination.duration_scheduler.sqlite3.connect"),
        (QueueMonitor, "db_path", "app.coordination.queue_monitor.sqlite3.connect"),
        (LoadForecaster, "_db_path", "app.coordination.load_forecaster.sqlite3.connect"),
        (TrainingCoordinator, "_db_path", "app.coordination.training_coordinator.sqlite3.connect"),
    ],
)
def test_coordinator_closes_and_clears_connection_on_corrupt_db_pragma_error(
    tmp_path: Path,
    cls: type,
    path_attr: str,
    patch_target: str,
) -> None:
    corrupt_db = _make_corrupt_db(tmp_path / f"{cls.__name__.lower()}.db")
    instance = cls.__new__(cls)
    setattr(instance, path_attr, corrupt_db)
    instance._local = threading.local()

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with (
        patch(patch_target, side_effect=tracking_connect),
        pytest.raises(sqlite3.DatabaseError, match="not a database"),
    ):
        instance._get_connection()

    assert len(opened) == 1
    assert opened[0].closed
    assert getattr(instance._local, "conn", None) is None
