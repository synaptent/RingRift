"""The cluster routes, given the answer that the P2P code itself builds."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import app.coordination.work_queue
import scripts.p2p.managers.status_metrics_collector as status_metrics_collector
from app.distributed.cluster_manifest import ClusterManifest
from app.routes import cluster
from scripts.p2p.mixins import status_monitoring_mixin
from scripts.p2p.models import NodeInfo
from scripts.p2p.types import NodeRole

NOW = time.time()


def _node(node_id: str, role: NodeRole, last_heartbeat: float) -> NodeInfo:
    return NodeInfo(node_id=node_id, host="127.0.0.1", port=8770, role=role, last_heartbeat=last_heartbeat)


@pytest.fixture
def p2p_answer(monkeypatch):
    """P2P's /status for a node with a living leader and a dead peer, after its trip as JSON."""
    peers = {
        "leader": _node("leader", NodeRole.LEADER, NOW),
        "gone": _node("gone", NodeRole.FOLLOWER, NOW - 86400),
    }
    orchestrator = MagicMock()
    orchestrator.node_id = "node-a"
    orchestrator.leader_id = "leader"
    orchestrator._peer_snapshot.get_snapshot.return_value = peers
    orchestrator._job_snapshot.get_snapshot.return_value = {}
    orchestrator._endpoint_conflict_keys.return_value = set()

    collector = MagicMock(collect_all_metrics=AsyncMock(return_value=SimpleNamespace(metrics={})))
    monkeypatch.setattr(status_metrics_collector, "create_status_metrics_collector", lambda _self: collector)
    monkeypatch.setattr(status_monitoring_mixin, "fire_and_forget", lambda *_args, **_kwargs: None, raising=False)
    monkeypatch.setattr(app.coordination.work_queue, "get_work_queue", lambda: None)

    compute = status_monitoring_mixin.StatusMonitoringMixin._compute_status
    answer = asyncio.run(compute(orchestrator, SimpleNamespace(query={})))
    return json.loads(json.dumps(answer, default=str))


@pytest.fixture
def client(p2p_answer, monkeypatch):
    monkeypatch.setattr(cluster, "_get_p2p_status", lambda: p2p_answer)
    api = FastAPI()
    api.include_router(cluster.router)
    return TestClient(api)


def test_p2p_leaves_dead_peers_out_of_peers(p2p_answer):
    assert set(p2p_answer["peers"]) == {"leader"}
    assert {name: peer["is_alive"] for name, peer in p2p_answer["all_peers"].items()} == {"leader": True, "gone": False}


def test_status_counts_the_peers(client):
    data = client.get("/cluster/status").json()
    assert (data["node_id"], data["leader_id"]) == ("node-a", "leader")
    assert (data["alive_peers"], data["total_peers"]) == (1, 2)
    assert data["cluster_healthy"] is True
    # P2P does not send these, so they are unknown and not 0
    assert (data["uptime_seconds"], data["job_count"]) == (None, None)


def test_health_counts_the_living_peers(client):
    response = client.get("/cluster/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "leader": "leader", "alive_peers": 1}


def test_aggregated_health_counts_the_peers(client):
    data = client.get("/cluster/health/aggregated").json()
    assert data["p2p_healthy"] is True
    assert (data["p2p_alive_peers"], data["p2p_total_peers"]) == (1, 2)


@pytest.fixture
def manifest(monkeypatch, tmp_path):
    manifest = ClusterManifest(db_path=tmp_path / "manifest.db")
    monkeypatch.setattr(manifest._capacity_manager, "_hosts_config", {"leader": {}, "unknown": {}})
    monkeypatch.setattr(cluster, "running_cluster_manifest", lambda: manifest)
    yield manifest
    manifest.close()


def test_nodes_know_when_a_peer_was_last_seen(client, manifest):
    nodes = client.get("/cluster/nodes").json()
    assert {node["node_id"]: node["last_seen"] for node in nodes} == {
        "leader": pytest.approx(NOW),
        "unknown": None,
    }


@pytest.mark.parametrize(
    ("node_id", "last_seen"),
    [("leader", NOW), ("gone", NOW - 86400), ("unknown", None), ("node-a", None)],
)
def test_one_node_knows_when_it_was_last_seen(node_id, last_seen, client, manifest):
    response = client.get(f"/cluster/nodes/{node_id}")
    assert response.status_code == 200
    assert response.json()["last_seen"] == (None if last_seen is None else pytest.approx(last_seen))


def test_a_node_that_only_has_data_is_known(client, manifest):
    manifest.register_game("game-1", "only-data", "games.db")
    data = client.get("/cluster/nodes/only-data").json()
    assert (data["game_count"], data["last_seen"]) == (1, None)


def test_a_node_whose_disk_was_measured_long_ago_is_known(client, manifest):
    manifest.update_node_capacity("quiet", total_bytes=4 * 1024**3, used_bytes=1024**3, free_bytes=3 * 1024**3)
    with manifest._connection() as conn:
        conn.execute("UPDATE node_capacity SET last_updated = ? WHERE node_id = 'quiet'", (NOW - 7200,))
        conn.commit()
    assert "quiet" not in manifest.get_all_nodes()
    response = client.get("/cluster/nodes/quiet")
    assert response.status_code == 200
    assert response.json()["disk_free_gb"] == 3.0


def test_a_made_up_node_is_not_found(client, manifest):
    response = client.get("/cluster/nodes/no-such-machine")
    assert response.status_code == 404
    assert response.json()["detail"] == "Node not found: no-such-machine"


@pytest.mark.parametrize("peers", [None, [], "text", {"leader": "text"}])
def test_unusable_peers_count_as_none(client, p2p_answer, peers):
    p2p_answer["all_peers"] = peers
    data = client.get("/cluster/status").json()
    assert (data["alive_peers"], data["total_peers"]) == (0, 0)
    assert client.get("/cluster/health").status_code == 503
