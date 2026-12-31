"""Regression tests for SQLite connection leaks in scripts/distributed_nas.py."""

from __future__ import annotations

import importlib
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest


class _TrackedConnection:
    """Proxy over a real sqlite3.Connection that records close() calls."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.closed = False

    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    def close(self) -> None:
        self.closed = True
        self._conn.close()


def test_nas_database_closes_connections_on_sql_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripts_dir = Path(__file__).resolve().parents[3] / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))
    distributed_nas = importlib.import_module("scripts.distributed_nas")

    db_path = tmp_path / "nas.db"
    db = distributed_nas.NASDatabase(db_path)

    # Drop tables to force sqlite3.OperationalError on subsequent read/write calls.
    with sqlite3.connect(str(db_path)) as conn:
        for table in ("architectures", "eval_tasks", "nas_state", "worker_stats"):
            conn.execute(f"DROP TABLE {table}")
        conn.commit()
    conn.close()

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with patch.object(distributed_nas.sqlite3, "connect", side_effect=tracking_connect):
        for fn in (
            lambda: db.load_architecture("arch-1"),
            lambda: db.get_unevaluated_architectures(limit=5),
            lambda: db.update_evaluation_result("arch-1", 0.5, 100, 1000, 1.0, "worker-1"),
            lambda: db.get_pending_tasks(),
            lambda: db.update_worker_stats("worker-1", 1.2, True),
            lambda: db.load_nas_state("run-1"),
        ):
            with pytest.raises(sqlite3.OperationalError):
                fn()

    assert len(opened) == 6
    assert all(c.closed for c in opened)
