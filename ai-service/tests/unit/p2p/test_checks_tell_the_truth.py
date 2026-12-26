"""Checks of the P2P program must not say that all is well because an import failed."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from scripts.p2p.loops.evaluation_worker_loop import EvaluationWorkerLoop
from scripts.p2p.managers import work_discovery_manager
from scripts.p2p.managers.sync_planner import SyncPlanner
from scripts.p2p.managers.work_discovery_manager import DiscoveryChannel, WorkDiscoveryManager
from scripts.p2p.mixins.status_monitoring_mixin import StatusMonitoringMixin


def test_nothing_is_pulled_onto_a_full_disk(tmp_path):
    planner = SyncPlanner(
        "node", tmp_path / "data", dict, MagicMock(), threading.Lock(), lambda: False, check_disk_capacity=lambda: (False, 97.0)
    )
    session = MagicMock()
    with patch("scripts.p2p.network.get_client_session", return_value=session):
        result = asyncio.run(planner.handle_sync_pull_request(
            "192.0.2.10", 8770, "other", ["games/a.db"], data_dir=tmp_path / "data", auth_headers_fn=lambda _url: {}
        ))

    assert result["success"] is False
    assert result["error"].startswith("Disk full (97.0%")
    session.get.assert_not_called()


@pytest.mark.parametrize(
    ("failures_in_a_row", "completed", "failed", "status", "healthy"),
    [(0, 9, 1, "running", True), (0, 1, 9, "degraded", False), (99, 9, 1, "error", False)],
)
def test_an_evaluation_worker_that_fails_is_not_healthy(failures_in_a_row, completed, failed, status, healthy):
    worker = EvaluationWorkerLoop("node", claim_evaluation_callback=AsyncMock())
    worker._running = True
    worker._consecutive_failures = failures_in_a_row
    worker._jobs_completed, worker._jobs_failed = completed, failed

    answer = worker.health_check()

    assert (answer["status"], answer["healthy"]) == (status, healthy)
    assert answer["details"]["jobs_failed"] == failed


def test_the_status_shows_where_work_was_found(monkeypatch):
    manager = WorkDiscoveryManager(get_leader_id=lambda: "leader", claim_from_leader=AsyncMock())
    manager._stats.record_attempt(DiscoveryChannel.LEADER, success=True)
    monkeypatch.setattr(work_discovery_manager, "_work_discovery_manager", manager)

    status = StatusMonitoringMixin._get_fallback_status(SimpleNamespace(leader_id="leader"))["work_discovery"]

    assert status["enabled"] is True
    assert "leader" in status["active_channels"]
    assert (status["claims_via_leader"], status["claims_via_peer"], status["claims_via_local"]) == (1, 0, 0)
    assert status["last_work_time"] > 0
