"""Tests that cluster FastAPI routes offload blocking probes off the event loop."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.routes import cluster


def _run_with_concurrent_loop_check(
    coro_factory,
    entered: threading.Event,
    release: threading.Event,
) -> tuple[object, int]:
    """Run an async route handler and unblock it from a concurrent event-loop task."""

    async def _driver() -> tuple[object, int]:
        loop_thread_id = threading.get_ident()
        task = asyncio.create_task(coro_factory())

        async def _unblock_from_event_loop() -> None:
            for _ in range(200):
                if entered.is_set():
                    release.set()
                    return
                await asyncio.sleep(0.002)

        unblocker = asyncio.create_task(_unblock_from_event_loop())
        try:
            result = await task
        finally:
            release.set()
            await unblocker
        return result, loop_thread_id

    return asyncio.run(_driver())


@pytest.mark.parametrize(
    "endpoint",
    [
        "status",
        "health",
        "aggregated",
        "nodes",
        "node_details",
    ],
)
def test_p2p_status_routes_do_not_block_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
) -> None:
    """Routes probing P2P HTTP status must not block the uvicorn asyncio event loop."""
    entered = threading.Event()
    release = threading.Event()
    observed: dict[str, object] = {}

    def slow_p2p_status() -> dict[str, object]:
        observed["thread_id"] = threading.get_ident()
        entered.set()
        observed["unblocked_by_event_loop"] = release.wait(timeout=0.15)
        return {
            "node_id": "node-1",
            "is_leader": True,
            "leader_id": "node-1",
            "peers": {"node-1": {"node_id": "node-1", "is_alive": True}},
        }

    fake_inventory = SimpleNamespace(
        game_count=1,
        model_count=1,
        npz_count=1,
        capacity=None,
    )
    fake_manifest = SimpleNamespace(
        node_id="node-1",
        get_all_nodes=lambda: ["node-1"],
        get_node_inventory=lambda _nid: fake_inventory,
    )

    monkeypatch.setattr(cluster, "_get_p2p_status", slow_p2p_status)
    monkeypatch.setattr(cluster, "running_cluster_manifest", lambda: fake_manifest)
    monkeypatch.setattr(cluster, "running_daemon_manager", lambda: None)
    monkeypatch.setattr(cluster, "running_component_registry", lambda: None)
    monkeypatch.setattr(cluster, "running_backpressure_monitor", lambda: None)
    monkeypatch.setattr(cluster, "running_event_router", lambda: None)
    monkeypatch.setattr(cluster, "running_sync_daemon", lambda: None)

    handlers = {
        "status": cluster.get_cluster_status,
        "health": cluster.cluster_health_check,
        "aggregated": cluster.get_aggregated_health,
        "nodes": cluster.list_nodes,
        "node_details": lambda: cluster.get_node_details("node-1"),
    }

    result, loop_thread_id = _run_with_concurrent_loop_check(
        handlers[endpoint],
        entered,
        release,
    )
    assert observed["unblocked_by_event_loop"] is True
    assert observed["thread_id"] != loop_thread_id
    assert result is not None


def test_cluster_config_route_does_not_block_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /cluster/config must offload disk YAML reload off the event loop."""
    import app.config.cluster_config as cluster_config_mod

    entered = threading.Event()
    release = threading.Event()
    observed: dict[str, object] = {}

    def slow_load_config(*, force_reload: bool = False) -> SimpleNamespace:
        assert force_reload is True
        observed["thread_id"] = threading.get_ident()
        entered.set()
        observed["unblocked_by_event_loop"] = release.wait(timeout=0.15)
        return SimpleNamespace(
            hosts_raw={"node-1": {}},
            sync_routing=SimpleNamespace(priority_hosts=[], max_disk_usage_percent=85),
        )

    monkeypatch.setattr(cluster_config_mod, "load_cluster_config", slow_load_config)

    result, loop_thread_id = _run_with_concurrent_loop_check(
        cluster.get_cluster_config,
        entered,
        release,
    )
    assert observed["unblocked_by_event_loop"] is True
    assert observed["thread_id"] != loop_thread_id
    assert result == {
        "configured": True,
        "host_count": 1,
        "hosts": ["node-1"],
        "priority_hosts": [],
        "max_disk_usage_percent": 85,
    }


def test_cluster_health_returns_503_when_p2p_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control: offloading _get_p2p_status preserves 503 when P2P is down."""
    monkeypatch.setattr(cluster, "_get_p2p_status", lambda: None)

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(cluster.cluster_health_check())
    assert exc_info.value.status_code == 503


@pytest.mark.parametrize("endpoint", ["manifest", "nodes", "node_details"])
def test_manifest_sqlite_routes_do_not_block_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
) -> None:
    """GET /cluster/manifest, /nodes, and /nodes/{id} must offload SQLite manifest reads."""
    entered = threading.Event()
    release = threading.Event()
    observed: dict[str, object] = {}

    def _record_blocking_call() -> None:
        observed["thread_id"] = threading.get_ident()
        entered.set()
        observed["unblocked_by_event_loop"] = release.wait(timeout=0.15)

    fake_inventory = SimpleNamespace(
        game_count=1,
        model_count=1,
        npz_count=1,
        capacity=None,
    )

    def slow_get_cluster_stats() -> dict[str, object]:
        _record_blocking_call()
        return {"total_games": 1, "total_models": 1, "total_npz_files": 1}

    def slow_get_all_nodes() -> list[str]:
        if endpoint == "nodes":
            _record_blocking_call()
        return ["node-1"]

    def slow_get_node_inventory(_node_id: str) -> SimpleNamespace:
        if endpoint == "node_details":
            _record_blocking_call()
        return fake_inventory

    fake_manifest = SimpleNamespace(
        node_id="node-1",
        get_cluster_stats=slow_get_cluster_stats,
        get_all_nodes=slow_get_all_nodes,
        get_node_inventory=slow_get_node_inventory,
    )

    monkeypatch.setattr(cluster, "_get_p2p_status", lambda: None)
    monkeypatch.setattr(cluster, "running_cluster_manifest", lambda: fake_manifest)

    handlers = {
        "manifest": cluster.get_manifest_summary,
        "nodes": cluster.list_nodes,
        "node_details": lambda: cluster.get_node_details("node-1"),
    }

    result, loop_thread_id = _run_with_concurrent_loop_check(
        handlers[endpoint],
        entered,
        release,
    )
    assert observed["unblocked_by_event_loop"] is True
    assert observed["thread_id"] != loop_thread_id
    assert result is not None
