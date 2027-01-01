"""Regression tests for read-only/closing SQLite handles in tables abtest handler and hyperparameter A/B testing."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import hyperparameter_ab_testing
from scripts.p2p.handlers.tables import TableHandlersMixin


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


def test_p2p_tables_handle_abtest_table_reads_readonly_db(tmp_path: Path) -> None:
    db_path = tmp_path / "p2p.db"
    now = time.time()
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE ab_tests (
                test_id TEXT PRIMARY KEY,
                name TEXT,
                board_type TEXT,
                num_players INTEGER,
                model_a TEXT,
                model_b TEXT,
                status TEXT,
                winner TEXT,
                created_at REAL
            )
            """
        )
        conn.execute(
            "INSERT INTO ab_tests VALUES ('test-12345678', 'hex8_ab', 'hex8', 2, 'm_a', 'm_b', 'running', NULL, ?)",
            (now,),
        )
        conn.commit()
    finally:
        conn.close()

    class _DummyTables(TableHandlersMixin):
        def __init__(self, path: Path) -> None:
            self.db_path = path

        def _calculate_ab_test_stats(self, test_id: str) -> dict[str, object]:
            return {"games_played": 6, "model_a_winrate": 0.5, "model_b_winrate": 0.5, "confidence": 0.2}

    db_path.chmod(0o444)
    try:
        resp = asyncio.run(_DummyTables(db_path).handle_abtest_table(SimpleNamespace(query={"status": "running"})))
    finally:
        db_path.chmod(0o644)

    payload = json.loads(resp.text)
    assert isinstance(payload, list) and len(payload) == 1
    assert payload[0]["Name"] == "hex8_ab"
    assert payload[0]["Status"] == "running"


def test_hyperparameter_ab_testing_reads_readonly_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Missing DB on read-only queries must not create a new database file
    missing_db = tmp_path / "missing_experiments.db"
    monkeypatch.setattr(hyperparameter_ab_testing, "EXPERIMENTS_DB", missing_db)
    assert hyperparameter_ab_testing.list_experiments() == []
    assert hyperparameter_ab_testing.check_experiment_status("exp-1") is None
    recs = hyperparameter_ab_testing.get_experiment_recommendations("square8", 2)
    assert len(recs) == len(hyperparameter_ab_testing.EXPERIMENT_DEFINITIONS)
    assert all(r["source"] == "default" for r in recs)
    assert not missing_db.exists()

    # Positive control: create an experiment, chmod 0444, and read via all read-only helpers
    exp_db = tmp_path / "experiments.db"
    monkeypatch.setattr(hyperparameter_ab_testing, "EXPERIMENTS_DB", exp_db)
    opened = _install_tracker(monkeypatch, hyperparameter_ab_testing)

    created = hyperparameter_ab_testing.create_experiment("learning_rate", "square8", 2)
    assert created is not None
    assert len(opened) == 1 and opened[0].closed_by_caller

    opened.clear()
    exp_db.chmod(0o444)
    try:
        listed = hyperparameter_ab_testing.list_experiments(status="pending")
        status = hyperparameter_ab_testing.check_experiment_status(created.id)
        recs_existing = hyperparameter_ab_testing.get_experiment_recommendations("square8", 2)
    finally:
        exp_db.chmod(0o644)

    assert len(listed) == 1 and listed[0]["id"] == created.id
    assert status == {"status": "pending", "ab_test": None}
    assert len(recs_existing) == len(hyperparameter_ab_testing.EXPERIMENT_DEFINITIONS)
    assert len(opened) == 3 and all(c.closed_by_caller for c in opened)

    # Negative control: empty DB beside pending -wal preserves -wal on read-only queries
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-hyperparam-wal")
    monkeypatch.setattr(hyperparameter_ab_testing, "EXPERIMENTS_DB", empty_db)

    with pytest.raises(sqlite3.OperationalError):
        hyperparameter_ab_testing.list_experiments()
    assert wal.exists() and wal.read_bytes() == b"pending-hyperparam-wal"
