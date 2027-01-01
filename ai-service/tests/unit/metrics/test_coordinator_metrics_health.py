"""Regression tests for live coordinator metrics and /admin/health/coordinators."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from app import main
from app.coordination.sync_bandwidth import BandwidthManager, TransferPriority
from app.coordination.sync_facade import SyncFacade
from app.coordination.unified_health_manager import UnifiedHealthManager
from app.metrics import coordinator as cm


@pytest.fixture(autouse=True)
def _isolate_coordinator_singletons():
    saved_uhm = dict(UnifiedHealthManager._instances)
    saved_bm = BandwidthManager._instance
    saved_sf = getattr(SyncFacade, "_instance", None)
    has_sf = hasattr(SyncFacade, "_instance")

    UnifiedHealthManager._instances.clear()
    BandwidthManager._instance = None
    if hasattr(SyncFacade, "_instance"):
        delattr(SyncFacade, "_instance")
    if hasattr(cm, "_reset_snapshot_baselines"):
        cm._reset_snapshot_baselines()

    try:
        yield
    finally:
        UnifiedHealthManager._instances.clear()
        UnifiedHealthManager._instances.update(saved_uhm)
        BandwidthManager._instance = saved_bm
        if has_sf:
            SyncFacade._instance = saved_sf
        elif hasattr(SyncFacade, "_instance"):
            delattr(SyncFacade, "_instance")
        if hasattr(cm, "_reset_snapshot_baselines"):
            cm._reset_snapshot_baselines()


def test_update_bandwidth_stats_handles_real_bandwidth_manager_and_updates_gauge() -> None:
    async def _run() -> tuple[dict, float, float]:
        bm = BandwidthManager.get_instance()
        alloc = await bm.request_allocation(
            host="node-bw-test",
            priority=TransferPriority.NORMAL,
        )
        assert alloc is not None
        try:
            stats = bm.get_stats_sync()
            assert isinstance(stats["active_allocations"], list)
            assert isinstance(stats["history_24h"], dict)
            cm.update_bandwidth_stats(stats)
            active_val = cm.BANDWIDTH_ALLOCATIONS_ACTIVE.labels(host="node-bw-test")._value.get()
        finally:
            await bm.release_allocation(alloc)
        released_stats = bm.get_stats_sync()
        cm.update_bandwidth_stats(released_stats)
        released_val = cm.BANDWIDTH_ALLOCATIONS_ACTIVE.labels(host="node-bw-test")._value.get()
        return stats, active_val, released_val

    stats, active_val, released_val = asyncio.run(_run())
    assert stats["per_host"]["node-bw-test"]["transfers"] == 1
    assert active_val == 1.0
    assert released_val == 0.0


def test_collect_all_coordinator_metrics_async_includes_real_bandwidth_manager() -> None:
    bm = BandwidthManager.get_instance()
    assert bm is BandwidthManager._instance

    result = asyncio.run(cm.collect_all_coordinator_metrics())

    assert "BandwidthManager" in result["coordinators"]
    assert result["coordinators"]["BandwidthManager"]["status"] == "running"


def test_live_admin_health_coordinators_reports_real_sync_facade_healthy_and_preserves_sync_gauges() -> None:
    sf = SyncFacade.get_instance()
    assert sf is SyncFacade._instance

    cm.SYNC_HOSTS_TOTAL.set(7)
    cm.SYNC_HOSTS_HEALTHY.set(6)
    cm.SYNC_HOSTS_STALE.set(1)
    cm.SYNC_HOSTS_CRITICAL.set(0)
    cm.SYNC_GAMES_UNSYNCED.set(42)
    cm.SYNC_CLUSTER_HEALTH.set(95)

    client = TestClient(main.app)
    resp = client.get(
        "/admin/health/coordinators",
        headers={"X-Admin-Key": main.ADMIN_API_KEY},
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["healthy"] is True
    assert body["coordinator_count"] == 1
    assert body["coordinators"]["SyncFacade"]["status"] == "running"
    assert body["coordinators"]["SyncFacade"]["healthy"] is True

    # Polling SyncFacade (which lacks SyncCoordinator host keys) must not clobber
    # SyncCoordinator gauges back to 0.
    assert cm.SYNC_HOSTS_TOTAL._value.get() == 7.0
    assert cm.SYNC_HOSTS_HEALTHY._value.get() == 6.0
    assert cm.SYNC_HOSTS_STALE._value.get() == 1.0
    assert cm.SYNC_GAMES_UNSYNCED._value.get() == 42.0
    assert cm.SYNC_CLUSTER_HEALTH._value.get() == 95.0


def test_live_admin_health_coordinators_surfaces_degraded_sync_facade() -> None:
    sf = SyncFacade.get_instance()
    sf._stats["total_syncs"] = 10
    sf._stats["total_errors"] = 3  # 30% error rate -> CoordinatorStatus.DEGRADED
    sf._backends_loaded = {}

    client = TestClient(main.app)
    resp = client.get(
        "/admin/health/coordinators",
        headers={"X-Admin-Key": main.ADMIN_API_KEY},
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["coordinators"]["SyncFacade"]["status"] == "degraded"
    assert body["coordinators"]["SyncFacade"]["healthy"] is False
    assert body["healthy"] is False


def test_rolling_window_counters_do_not_double_count_on_repeated_polls() -> None:
    rec_counter = cm.RECOVERY_ATTEMPTS.labels(
        target_type="mixed",
        action="recover",
        result="success",
    )
    rec_before = rec_counter._value.get()

    cm.update_recovery_stats({"nodes_tracked": 2, "jobs_tracked": 1, "recoveries_last_hour": {"success": 3}})
    assert rec_counter._value.get() == rec_before + 3.0

    # Repeated poll with unchanged rolling-window total must add 0, not 3 again.
    cm.update_recovery_stats({"nodes_tracked": 2, "jobs_tracked": 1, "recoveries_last_hour": {"success": 3}})
    assert rec_counter._value.get() == rec_before + 3.0

    # An additional recovery in the window adds only the delta (+1).
    cm.update_recovery_stats({"nodes_tracked": 2, "jobs_tracked": 1, "recoveries_last_hour": {"success": 4}})
    assert rec_counter._value.get() == rec_before + 4.0

    # If the rolling window ages out (4 -> 2) and then a new recovery occurs (2 -> 3),
    # only the new recovery (+1) is counted.
    cm.update_recovery_stats({"nodes_tracked": 2, "jobs_tracked": 1, "recoveries_last_hour": {"success": 2}})
    assert rec_counter._value.get() == rec_before + 4.0
    cm.update_recovery_stats({"nodes_tracked": 2, "jobs_tracked": 1, "recoveries_last_hour": {"success": 3}})
    assert rec_counter._value.get() == rec_before + 5.0

    bw_counter = cm.BANDWIDTH_TRANSFERS_TOTAL.labels(host="host-delta-test", priority="mixed")
    bw_before = bw_counter._value.get()

    cm.update_bandwidth_stats({"history_24h": {"host-delta-test": {"transfers": 5}}})
    assert bw_counter._value.get() == bw_before + 5.0

    cm.update_bandwidth_stats({"history_24h": {"host-delta-test": {"transfers": 5}}})
    assert bw_counter._value.get() == bw_before + 5.0

    cm.update_bandwidth_stats({"history_24h": {"host-delta-test": {"transfers": 7}}})
    assert bw_counter._value.get() == bw_before + 7.0
