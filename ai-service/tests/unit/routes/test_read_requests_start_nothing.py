"""A status request must only look: no thread, no event, no database, no file.

Every GET route of the cluster and training API is asked while nothing runs, and again
while everything runs. The usual ways to create a part are replaced by ones that record
the attempt and refuse it, so nothing real starts even when a route gets it wrong.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

import app.config.cluster_config
import app.coordination.auto_sync_daemon as auto_sync_daemon
import app.coordination.backpressure as backpressure
import app.coordination.cross_process_events as cross_process_events
import app.coordination.daemon_manager as daemon_manager
import app.coordination.event_router as event_router
import app.coordination.queue_monitor as queue_monitor
import app.coordination.sync_router as sync_router
import app.core.component_registry as component_registry
import app.distributed.cluster_manifest as cluster_manifest
import app.training.feedback_accelerator as feedback_accelerator
from app.coordination.daemon_types import DaemonInfo, DaemonState, DaemonType
from app.coordination.singleton_mixin import SingletonMixin
from app.coordination.sync_strategies import SyncStats
from app.routes import cluster, running_parts, training

READ_ROUTES = {
    "/cluster/status": lambda: cluster.get_cluster_status(),
    "/cluster/sync/status": lambda: cluster.get_sync_status(),
    "/cluster/manifest": lambda: cluster.get_manifest_summary(),
    "/cluster/nodes": lambda: cluster.list_nodes(),
    "/cluster/nodes/{node_id}": lambda: cluster.get_node_details("node-a"),
    "/cluster/health": lambda: cluster.cluster_health_check(),
    "/cluster/config": lambda: cluster.get_cluster_config(),
    "/cluster/health/aggregated": lambda: cluster.get_aggregated_health(),
    "/training/{config_key}/velocity": lambda: training.get_elo_velocity("hex8_2p", 24.0),
    "/training/{config_key}/momentum": lambda: training.get_momentum("hex8_2p"),
    "/training/status": lambda: training.get_training_status(),
    "/training/feedback": lambda: training.get_feedback_status(),
}

# Creating one of these, or calling one of these methods, starts or changes something
FORBIDDEN = [
    (event_router.UnifiedEventRouter, "__init__"),
    (event_router.UnifiedEventRouter, "publish"),
    (event_router.UnifiedEventRouter, "publish_sync"),
    (event_router.UnifiedEventRouter, "subscribe"),
    (cross_process_events.CrossProcessEventPoller, "start"),
    (cross_process_events.CrossProcessEventQueue, "publish"),
    (cross_process_events.CrossProcessEventQueue, "subscribe"),
    (cross_process_events.CrossProcessEventQueue, "poll"),
    (cross_process_events.CrossProcessEventQueue, "ack"),
    (cluster_manifest.ClusterManifest, "__init__"),
    (auto_sync_daemon.AutoSyncDaemon, "__init__"),
    (auto_sync_daemon.AutoSyncDaemon, "start"),
    (daemon_manager.DaemonManager, "__init__"),
    (daemon_manager.DaemonManager, "start"),
    (backpressure.BackpressureMonitor, "__init__"),
    (backpressure.BackpressureMonitor, "_collect_metrics"),
    (component_registry.ComponentRegistry, "__init__"),
    (feedback_accelerator.FeedbackAccelerator, "__init__"),
    (queue_monitor.QueueMonitor, "__init__"),
    (sync_router.SyncRouter, "__init__"),
]

_changes: list[str] | None = None


def _note_file_changes(event: str, args: tuple) -> None:
    if _changes is None:
        return
    if event == "open":
        if isinstance(args[2], int) and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            _changes.append(f"open {args[0]}")
    elif event in ("sqlite3.connect", "os.remove", "os.rename", "os.mkdir", "os.truncate"):
        _changes.append(f"{event} {args[0]}")


sys.addaudithook(_note_file_changes)


@pytest.fixture
def nothing_runs(monkeypatch):
    monkeypatch.setattr(event_router, "_router", None)
    monkeypatch.setattr(cluster_manifest, "_cluster_manifest", None)
    monkeypatch.setattr(auto_sync_daemon, "_auto_sync_daemon", None)
    monkeypatch.setattr(backpressure, "_backpressure_monitor", None)
    monkeypatch.setattr(component_registry, "_registry", None)
    monkeypatch.setattr(feedback_accelerator, "_accelerator", None)
    monkeypatch.setattr(feedback_accelerator.FeedbackAccelerator, "_instance", None)
    monkeypatch.delitem(SingletonMixin._instances, daemon_manager.DaemonManager, raising=False)
    monkeypatch.setattr(cluster, "_get_p2p_status", lambda: None)


@pytest.fixture
def everything_runs(nothing_runs, monkeypatch, tmp_path):
    """Real parts where creating one is harmless, simple stand-ins for the others."""
    manifest = cluster_manifest.ClusterManifest(db_path=tmp_path / "manifest.db")
    manifest.update_local_capacity()
    monkeypatch.setattr(cluster_manifest, "_cluster_manifest", manifest)

    monitor = backpressure.BackpressureMonitor()
    monitor._cached_signal = backpressure.BackpressureSignal(queue_pressure=0.4, timestamp=123.0)
    monkeypatch.setattr(backpressure, "_backpressure_monitor", monitor)

    registry = component_registry.ComponentRegistry()
    registry.register("evaluator", instance=object())
    monkeypatch.setattr(component_registry, "_registry", registry)

    monkeypatch.setattr(event_router, "_router", SimpleNamespace(get_stats=lambda: {"total_processed": 7, "queue_depth": 0}))
    sync_status = {"node_id": "node-a", "running": True, "pending_games": 3, "stats": {"games_synced": 9}}
    monkeypatch.setattr(auto_sync_daemon, "_auto_sync_daemon", SimpleNamespace(get_status=lambda: sync_status))
    monkeypatch.setitem(
        SingletonMixin._instances,
        daemon_manager.DaemonManager,
        SimpleNamespace(get_status=lambda: {"daemons": {"auto_sync": {"state": "running"}}}),
    )
    momentum = feedback_accelerator.ConfigMomentum(config_key="hex8_2p")
    accelerator = SimpleNamespace(
        get_config_momentum=lambda key: momentum,
        get_status_summary=lambda: {"total_configs": 1},
        get_improving_configs=lambda: ["hex8_2p"],
        get_plateau_configs=lambda: [],
        get_aggregate_selfplay_recommendation=lambda: {},
    )
    monkeypatch.setattr(feedback_accelerator, "_accelerator", accelerator)
    peers = {"node-a": {"node_id": "node-a", "is_alive": True, "last_heartbeat": 5.0}}
    p2p_status = {"node_id": "node-a", "leader_id": "node-a", "all_peers": peers}
    monkeypatch.setattr(cluster, "_get_p2p_status", lambda: p2p_status)
    yield
    manifest.close()


@pytest.fixture
def ask(monkeypatch):
    """Ask a route and return its answer, plus everything it tried to start or change."""

    def _ask(path: str):
        attempts: list[str] = []

        def refuse(name):
            def refused(*args, **kwargs):
                attempts.append(name)
                raise RuntimeError(f"{name} during a read request")

            return refused

        async def call():
            loop_thread = threading.current_thread()
            original_start = threading.Thread.start

            def non_asyncio_threads() -> int:
                return sum(1 for t in threading.enumerate() if not t.name.startswith("asyncio_"))

            def checked_start(thread: threading.Thread, *args, **kwargs):
                if thread.name.startswith("asyncio_") and threading.current_thread() is loop_thread:
                    return original_start(thread, *args, **kwargs)
                return refuse("Thread.start")(thread, *args, **kwargs)

            threads = non_asyncio_threads()
            tasks = len(asyncio.all_tasks())
            with monkeypatch.context() as patched:
                for owner, name in FORBIDDEN:
                    patched.setattr(owner, name, refuse(f"{owner.__name__}.{name}"))
                patched.setattr(threading.Thread, "start", checked_start)
                try:
                    answer = await READ_ROUTES[path]()
                except HTTPException as error:
                    answer = error
            assert non_asyncio_threads() == threads
            assert len(asyncio.all_tasks()) == tasks
            return answer

        async def record():
            global _changes
            _changes = attempts
            try:
                return await call()
            finally:
                _changes = None

        return asyncio.run(record()), attempts

    return _ask


def test_every_read_route_is_checked():
    read_routes = {
        route.path for router in (cluster.router, training.router) for route in router.routes if "GET" in route.methods
    }
    assert set(READ_ROUTES) == read_routes


@pytest.mark.parametrize("path", READ_ROUTES)
def test_starts_nothing_when_nothing_runs(path, nothing_runs, ask):
    _, attempts = ask(path)
    assert attempts == []


@pytest.mark.parametrize("path", READ_ROUTES)
def test_starts_nothing_when_everything_runs(path, everything_runs, ask):
    answer, attempts = ask(path)
    assert attempts == []
    assert not isinstance(answer, HTTPException)


def test_the_check_notices_a_route_that_starts_something(nothing_runs, ask, monkeypatch, tmp_path):
    async def bad_route():
        sqlite3.connect(tmp_path / "new.db").close()
        event_router.get_router()

    monkeypatch.setitem(READ_ROUTES, "/bad", bad_route)
    with pytest.raises(RuntimeError, match=r"UnifiedEventRouter\.__init__ during a read request"):
        ask("/bad")


def test_the_check_refuses_a_thread_started_inside_an_asyncio_worker(nothing_runs, ask, monkeypatch):
    async def bad_worker_route():
        def start_other_thread():
            threading.Thread(target=lambda: None, name="worker-child").start()

        await asyncio.to_thread(start_other_thread)

    monkeypatch.setitem(READ_ROUTES, "/bad-worker-thread", bad_worker_route)
    with pytest.raises(RuntimeError, match=r"Thread\.start during a read request"):
        ask("/bad-worker-thread")


@pytest.mark.parametrize(
    "path",
    [
        "/cluster/manifest",
        "/cluster/nodes",
        "/cluster/nodes/{node_id}",
        "/training/{config_key}/velocity",
        "/training/{config_key}/momentum",
        "/training/status",
        "/training/feedback",
    ],
)
def test_says_not_running(path, nothing_runs, ask):
    answer, _ = ask(path)
    assert answer.status_code == 503
    assert answer.detail.endswith("not running")


def test_sync_status_says_not_running(nothing_runs, ask):
    answer, _ = ask("/cluster/sync/status")
    assert answer.running is False
    assert (answer.pending_syncs, answer.games_synced, answer.last_sync_time) == (None, None, None)


def test_sync_status_knows_the_daemon_of_the_daemon_manager(nothing_runs, ask, monkeypatch):
    status = {"daemons": {"auto_sync": {"state": "running"}}}
    monkeypatch.setitem(
        SingletonMixin._instances, daemon_manager.DaemonManager, SimpleNamespace(get_status=lambda: status)
    )
    answer, _ = ask("/cluster/sync/status")
    assert answer.running is True
    assert answer.games_synced is None


def _sync_daemon_answer(**stats):
    """The answer that the real sync daemon builds, without creating one."""
    parts = MagicMock(
        node_id="node-a",
        _running=True,
        _gossip_daemon=None,
        _cluster_manifest=None,
        _sync_stats=SyncStats(**stats),
    )
    return auto_sync_daemon.AutoSyncDaemon.get_status(parts)


# A TimeoutError has no text
@pytest.mark.parametrize("last_error", ["/secret: full", ""])
def test_sync_status_leaves_out_what_the_daemon_does_not_send(last_error, nothing_runs, ask, monkeypatch):
    status = _sync_daemon_answer(
        games_synced=9, last_check_time=5.0, bytes_synced=12345, syncs_failed=1, last_error=last_error
    )
    monkeypatch.setattr(auto_sync_daemon, "_auto_sync_daemon", SimpleNamespace(get_status=lambda: status))
    answer, _ = ask("/cluster/sync/status")
    assert (answer.running, answer.games_synced, answer.last_sync_time) == (True, 9, 5.0)
    assert (answer.pending_syncs, answer.models_synced, answer.bytes_transferred) == (None, None, None)
    assert answer.errors == ["A sync has failed. The details are in the log"]


def test_sync_status_before_the_first_sync(nothing_runs, ask, monkeypatch):
    status = _sync_daemon_answer()
    monkeypatch.setattr(auto_sync_daemon, "_auto_sync_daemon", SimpleNamespace(get_status=lambda: status))
    answer, _ = ask("/cluster/sync/status")
    assert (answer.games_synced, answer.last_sync_time, answer.errors) == (0, None, [])


def test_health_of_parts_that_do_not_run_is_neither_healthy_nor_zero(nothing_runs, ask, monkeypatch):
    p2p_status = {"leader_id": "node-a", "all_peers": {"node-a": {"node_id": "node-a", "is_alive": True}}}
    monkeypatch.setattr(cluster, "_get_p2p_status", lambda: p2p_status)
    answer, _ = ask("/cluster/health/aggregated")

    assert answer.not_running == ["daemons", "components", "backpressure", "events", "sync"]
    assert answer.overall_status == "not_running"
    assert answer.overall_healthy is False
    for name in (
        "daemon_healthy",
        "daemon_running_count",
        "daemon_total_count",
        "components_healthy",
        "components_registered",
        "backpressure_ok",
        "backpressure_overall",
        "spawn_rate_multiplier",
        "should_pause",
        "events_healthy",
        "events_total_processed",
        "sync_pending",
    ):
        assert getattr(answer, name) is None, name


def test_health_without_p2p_has_no_peer_numbers(nothing_runs, ask):
    answer, _ = ask("/cluster/health/aggregated")
    assert answer.not_running[0] == "p2p"
    assert (answer.p2p_healthy, answer.p2p_alive_peers, answer.p2p_total_peers) == (None, None, None)
    assert answer.overall_status == "unhealthy"


def test_health_reads_the_parts_that_run(everything_runs, ask):
    answer, _ = ask("/cluster/health/aggregated")
    assert answer.not_running == []
    assert answer.errors == []
    assert answer.overall_status == "healthy"
    assert answer.daemon_total_count == 1
    assert answer.components_registered == 1
    assert answer.backpressure_overall == pytest.approx(0.1)
    assert answer.backpressure_measured_at == 123.0
    assert (answer.events_queue_depth, answer.events_total_processed) == (0, 7)
    assert (answer.sync_running, answer.sync_pending) == (True, 3)


@pytest.mark.parametrize("state", list(DaemonState))
def test_health_knows_the_states_of_the_daemon_manager(state, everything_runs, ask, monkeypatch):
    running, other = DaemonType.AUTO_SYNC, DaemonType.EVENT_ROUTER
    parts = MagicMock(
        _daemons={
            running: DaemonInfo(daemon_type=running, state=DaemonState.RUNNING),
            other: DaemonInfo(daemon_type=other, state=state),
        }
    )
    # The answer that the real daemon manager builds, without creating one
    status = daemon_manager.DaemonManager.get_status(parts)
    monkeypatch.setitem(
        SingletonMixin._instances, daemon_manager.DaemonManager, SimpleNamespace(get_status=lambda: status)
    )
    answer, _ = ask("/cluster/health/aggregated")

    failed = state in (DaemonState.FAILED, DaemonState.IMPORT_FAILED, DaemonState.DEGRADED)
    assert answer.daemon_total_count == 2
    assert answer.daemon_running_count == (2 if state is DaemonState.RUNNING else 1)
    assert answer.daemon_unhealthy == ([other.value] if failed else [])
    assert answer.daemon_healthy is not failed
    assert answer.overall_status == ("unhealthy" if failed else "healthy")


def test_health_leaves_out_event_values_the_router_does_not_send(everything_runs, ask, monkeypatch):
    # The answer that the real event router builds, without creating one
    stats = event_router.UnifiedEventRouter.get_stats(MagicMock())
    monkeypatch.setattr(event_router, "_router", SimpleNamespace(get_stats=lambda: stats))
    answer, _ = ask("/cluster/health/aggregated")
    assert (answer.events_healthy, answer.events_queue_depth, answer.events_total_processed) == (None, None, None)
    # Unknown does not count for or against the overall health
    assert (answer.errors, answer.not_running, answer.overall_status) == ([], [], "healthy")


def test_health_reports_a_router_that_says_it_is_unhealthy(everything_runs, ask, monkeypatch):
    monkeypatch.setattr(event_router, "_router", SimpleNamespace(get_stats=lambda: {"healthy": False}))
    answer, _ = ask("/cluster/health/aggregated")
    assert answer.events_healthy is False
    assert answer.errors == ["Events: Router unhealthy"]
    assert answer.overall_status == "degraded"


def test_health_does_not_call_an_unmeasured_load_healthy(everything_runs, ask, monkeypatch):
    monkeypatch.setattr(backpressure, "_backpressure_monitor", backpressure.BackpressureMonitor())
    answer, _ = ask("/cluster/health/aggregated")
    assert answer.backpressure_ok is None
    assert answer.overall_status == "degraded"


def test_health_reports_a_part_that_cannot_be_read(everything_runs, ask, monkeypatch):
    monkeypatch.setattr(event_router, "_router", object())
    answer, _ = ask("/cluster/health/aggregated")
    assert answer.events_healthy is None
    assert answer.errors == ["Events: Status unavailable"]
    assert answer.overall_status == "degraded"


def test_health_survives_a_sync_daemon_that_cannot_be_read(everything_runs, ask, monkeypatch):
    def locked():
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(auto_sync_daemon, "_auto_sync_daemon", SimpleNamespace(get_status=locked))
    answer, _ = ask("/cluster/health/aggregated")
    assert (answer.sync_running, answer.sync_pending) == (None, None)
    assert answer.errors == ["Sync: Status unavailable"]


@pytest.mark.parametrize(
    ("module", "class_name", "create", "find"),
    [
        (event_router, "UnifiedEventRouter", "get_router", "running_event_router"),
        (cluster_manifest, "ClusterManifest", "get_cluster_manifest", "running_cluster_manifest"),
        (auto_sync_daemon, "AutoSyncDaemon", "get_auto_sync_daemon", "running_sync_daemon"),
        (backpressure, "BackpressureMonitor", "get_backpressure_monitor", "running_backpressure_monitor"),
        (component_registry, "ComponentRegistry", "get_registry", "running_component_registry"),
        (feedback_accelerator, "FeedbackAccelerator", "get_feedback_accelerator", "running_feedback_accelerator"),
    ],
)
def test_finds_what_the_usual_function_created(module, class_name, create, find, nothing_runs, monkeypatch):
    class StandIn:
        def __init__(self, **_kwargs):
            pass

        def subscribe_to_events(self):
            pass

    monkeypatch.setattr(module, class_name, StandIn)
    find_part = getattr(running_parts, find)
    assert find_part() is None
    created = getattr(module, create)()
    assert isinstance(created, StandIn)
    assert find_part() is created


def test_finds_the_daemon_manager(nothing_runs, monkeypatch):
    monkeypatch.setattr(daemon_manager.DaemonManager, "__init__", lambda self, config=None: None)
    assert running_parts.running_daemon_manager() is None
    created = daemon_manager.get_daemon_manager()
    try:
        assert running_parts.running_daemon_manager() is created
    finally:
        SingletonMixin._instances.pop(daemon_manager.DaemonManager)


def test_a_module_that_was_never_loaded_is_not_loaded(monkeypatch):
    monkeypatch.delitem(sys.modules, "app.coordination.event_router")
    assert running_parts.running_event_router() is None
    assert "app.coordination.event_router" not in sys.modules
