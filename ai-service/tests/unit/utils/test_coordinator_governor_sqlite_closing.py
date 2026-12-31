"""Regression tests for SQLite connection closure in CoordinatorGovernor."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.utils import coordinator_governor


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_execute: bool = False,
) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    class _FailingExecuteConnection(_TrackingConnection):
        def execute(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
            raise sqlite3.OperationalError("database is locked")

    factory = _FailingExecuteConnection if fail_execute else _TrackingConnection

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", factory)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    monkeypatch.setattr(coordinator_governor.sqlite3, "connect", _tracking_connect)
    return opened


def test_coordinator_governor_closes_connections_on_sqlite_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _install_tracker(monkeypatch, fail_execute=True)

    gov = coordinator_governor.CoordinatorGovernor(db_path=tmp_path / "governor.db")
    slot = gov.try_acquire(coordinator_governor.OperationType.EXPORT, estimated_ram_gb=0.5)
    assert slot is not None and slot.slot_id == -1

    real_slot = coordinator_governor.Slot(
        slot_id=42,
        operation=coordinator_governor.OperationType.EXPORT,
        pid=12345,
        acquired_at=0.0,
        estimated_ram_gb=0.5,
    )
    gov.release(real_slot)
    status = gov.get_status()
    assert "error" in status

    assert len(opened) == 4
    leaked = [conn for conn in opened if not conn.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} CoordinatorGovernor SQLite connections on error"


def test_coordinator_governor_acquire_status_and_release_close_connections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _install_tracker(monkeypatch, fail_execute=False)
    monkeypatch.setattr(coordinator_governor, "_get_free_ram_gb", lambda: 64.0)
    monkeypatch.setattr(coordinator_governor, "_count_descendant_processes", lambda: 1)

    gov = coordinator_governor.CoordinatorGovernor(db_path=tmp_path / "governor_ok.db")
    slot = gov.try_acquire(coordinator_governor.OperationType.EXPORT, estimated_ram_gb=0.5)
    assert slot is not None and slot.slot_id > 0

    status = gov.get_status()
    assert status["active_slots"] == 1

    gov.release(slot)
    status_after = gov.get_status()
    assert status_after["active_slots"] == 0

    assert len(opened) == 5
    assert all(conn.closed_by_caller for conn in opened)
