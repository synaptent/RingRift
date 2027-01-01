"""Regression tests for SQLite connection closure in scheduler/reaper/resource target modules."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from app.coordination import job_reaper, resource_targets, unified_scheduler


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(monkeypatch: pytest.MonkeyPatch, module: Any) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    monkeypatch.setattr(module.sqlite3, "connect", _tracking_connect)
    return opened


def test_job_reaper_closes_blacklist_sqlite_connections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _install_tracker(monkeypatch, job_reaper)
    monkeypatch.setattr(
        job_reaper.JobReaperDaemon,
        "_BLACKLIST_DB_PATH",
        tmp_path / "blacklist.db",
    )

    reaper = job_reaper.JobReaperDaemon(work_queue=None)
    entry = job_reaper.BlacklistedNode(
        node_id="host-1",
        reason="test",
        blacklisted_at=time.time(),
        expires_at=time.time() + 600.0,
        failure_count=3,
    )
    reaper._persist_blacklist_entry(entry)
    reaper._load_blacklist_from_db()
    reaper._remove_blacklist_entry("host-1")

    assert len(opened) >= 4
    leaked = [conn for conn in opened if not conn.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} JobReaperDaemon SQLite connections"


def test_resource_target_manager_closes_sqlite_connections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _install_tracker(monkeypatch, resource_targets)
    db_path = tmp_path / "resource_targets.db"

    manager = resource_targets.ResourceTargetManager(
        db_path=db_path,
        config_path=tmp_path / "missing.yaml",
    )
    manager._get_node_hardware("host-1")
    manager._flush_history_to_db()

    assert len(opened) >= 3
    leaked = [conn for conn in opened if not conn.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} ResourceTargetManager SQLite connections"


def test_unified_scheduler_closes_sqlite_connections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _install_tracker(monkeypatch, unified_scheduler)
    db_path = str(tmp_path / "unified_scheduler.db")

    scheduler = unified_scheduler.UnifiedScheduler(db_path=db_path)
    job = unified_scheduler.UnifiedJob(
        id="job-1",
        name="test-job",
        job_type=unified_scheduler.JobType.SELFPLAY,
        target_node="host-1",
        config={},
    )
    scheduler._record_job(job, unified_scheduler.Backend.P2P)
    scheduler._update_job("job-1", state=unified_scheduler.JobState.RUNNING)
    status = asyncio.run(scheduler.get_status("job-1"))
    assert status is not None
    jobs = asyncio.run(scheduler.list_jobs())
    assert len(jobs) == 1
    health = scheduler.health_check()
    assert health is not None

    assert len(opened) >= 5
    leaked = [conn for conn in opened if not conn.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} UnifiedScheduler SQLite connections"
