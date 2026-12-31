"""Regression tests ensuring read-only /admin/* GET endpoints start nothing and stay off the event loop."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app import main
from app.coordination.sync_bandwidth import BandwidthManager
from app.coordination.sync_facade import SyncFacade
from app.coordination.unified_health_manager import UnifiedHealthManager
from app.distributed.sync_coordinator import SyncCoordinator
from app.metrics import coordinator as coord_metrics


@pytest.fixture(autouse=True)
def _isolate_singletons():
    saved_sc = SyncCoordinator._instance
    saved_uhm = dict(UnifiedHealthManager._instances)
    saved_bm = BandwidthManager._instance
    saved_sf = getattr(SyncFacade, "_instance", None)
    has_sf = hasattr(SyncFacade, "_instance")

    SyncCoordinator._instance = None
    UnifiedHealthManager._instances.clear()
    BandwidthManager._instance = None
    if hasattr(SyncFacade, "_instance"):
        delattr(SyncFacade, "_instance")
    try:
        yield
    finally:
        SyncCoordinator._instance = saved_sc
        UnifiedHealthManager._instances.clear()
        UnifiedHealthManager._instances.update(saved_uhm)
        BandwidthManager._instance = saved_bm
        if has_sf:
            SyncFacade._instance = saved_sf
        elif hasattr(SyncFacade, "_instance"):
            delattr(SyncFacade, "_instance")


def test_admin_sync_status_does_not_create_sync_coordinator_and_offloads_when_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[str] = []

    def _forbid_init(self, *args, **kwargs):
        created.append("SyncCoordinator")
        raise AssertionError("SyncCoordinator must not be instantiated by GET /admin/sync/status")

    monkeypatch.setattr(SyncCoordinator, "__init__", _forbid_init)

    # 1. When not running, returns not_running without instantiating SyncCoordinator.
    res_idle = asyncio.run(main.admin_sync_status(True))
    assert created == []
    assert SyncCoordinator._instance is None
    assert res_idle["status"] == "not_running"
    assert res_idle["sync"] is None

    # 2. When already running, get_status runs off the event-loop thread.
    loop_thread = threading.current_thread()
    worker_threads: list[threading.Thread] = []

    running = MagicMock()

    def _get_status():
        worker_threads.append(threading.current_thread())
        return {"running": True}

    running.get_status.side_effect = _get_status
    SyncCoordinator._instance = running

    res_running = asyncio.run(main.admin_sync_status(True))
    assert res_running["status"] == "ok"
    assert res_running["sync"] == {"running": True}
    assert len(worker_threads) == 1
    assert worker_threads[0] is not loop_thread


def test_admin_health_coordinators_starts_nothing_and_reports_real_bandwidth_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[str] = []

    def _forbid(name: str):
        def _init(self, *args, **kwargs):
            created.append(name)
            raise AssertionError(f"{name} must not be instantiated by GET /admin/health/coordinators")

        return _init

    monkeypatch.setattr(UnifiedHealthManager, "__init__", _forbid("UnifiedHealthManager"))
    monkeypatch.setattr(BandwidthManager, "__init__", _forbid("BandwidthManager"))
    monkeypatch.setattr(SyncFacade, "__init__", _forbid("SyncFacade"))

    # 1. When nothing is running, GET /admin/health/coordinators creates nothing.
    result = asyncio.run(main.admin_health_coordinators(True))
    assert created == []
    assert result["coordinator_count"] == 0
    assert result["coordinators"] == {}

    # 2. When a real BandwidthManager is running, both the route (on event loop)
    # and collect_all_coordinator_metrics_sync() in a worker thread (used by
    # /admin/health/full) report it without losing it to a missing async get_stats().
    monkeypatch.undo()
    bm = BandwidthManager.get_instance()
    assert bm is BandwidthManager._instance

    loop_thread = threading.current_thread()
    observed_threads: list[threading.Thread] = []
    real_collect = coord_metrics.collect_all_coordinator_metrics_sync

    def _record_thread():
        observed_threads.append(threading.current_thread())
        return real_collect()

    monkeypatch.setattr(coord_metrics, "collect_all_coordinator_metrics_sync", _record_thread)

    route_res = asyncio.run(main.admin_health_coordinators(True))
    assert observed_threads == [loop_thread]
    assert "BandwidthManager" in route_res["coordinators"]
    assert route_res["coordinator_count"] >= 1

    worker_res = asyncio.run(asyncio.to_thread(real_collect))
    assert "BandwidthManager" in worker_res["coordinators"]


def test_admin_health_full_runs_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_thread = threading.current_thread()
    observed_threads: list[threading.Thread] = []

    def _fake_summary():
        observed_threads.append(threading.current_thread())
        return SimpleNamespace(
            healthy=True,
            timestamp=1234.5,
            components=[],
            issues=[],
            warnings=[],
        )

    monkeypatch.setattr("app.distributed.health_checks.get_health_summary", _fake_summary)

    result = asyncio.run(main.admin_health_full(True))
    assert result["healthy"] is True
    assert len(observed_threads) == 1
    assert observed_threads[0] is not loop_thread


def test_collect_all_coordinator_metrics_reads_running_instances() -> None:
    uhm = MagicMock()
    uhm.uptime_seconds = 12.5
    uhm.get_status.return_value = {"status": "running", "total_errors": 0}
    uhm.get_stats = AsyncMock(return_value={"status": "running", "total_errors": 0, "uptime_seconds": 12.5})
    UnifiedHealthManager._instances[UnifiedHealthManager] = uhm

    bm = MagicMock()
    bm.get_stats_sync.return_value = {"status": "running"}
    bm.get_stats = AsyncMock(return_value={"status": "running"})
    BandwidthManager._instance = bm

    sf = MagicMock()
    sf.get_stats.return_value = {"status": "ready"}
    SyncFacade._instance = sf

    sync_res = coord_metrics._collect_sync()
    assert set(sync_res["coordinators"]) == {"UnifiedHealthManager", "BandwidthManager", "SyncFacade"}

    async_res = asyncio.run(coord_metrics.collect_all_coordinator_metrics())
    assert set(async_res["coordinators"]) == {"UnifiedHealthManager", "BandwidthManager", "SyncFacade"}
