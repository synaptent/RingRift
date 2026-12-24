"""The cluster actions as the service mounts them. No real daemon is started."""

from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import main
from app.routes import cluster, include_all_routes

ADMIN = {"X-Admin-Key": "only-for-this-fixture"}
ACTIONS = sorted(
    (method, "/api" + route.path)
    for route in (*cluster.router.routes, *cluster.admin_router.routes)
    for method in route.methods - {"GET", "HEAD"}
)


@pytest.fixture
def daemon(monkeypatch):
    daemon = Mock(_running=False, start=AsyncMock(), trigger_sync=AsyncMock())
    monkeypatch.setattr(cluster, "_get_sync_daemon", Mock(return_value=daemon))
    monkeypatch.setattr(main, "ADMIN_API_KEY", ADMIN["X-Admin-Key"])
    return daemon


def test_the_actions_are_known():
    assert ACTIONS == [("POST", "/api/cluster/sync/trigger")]


@pytest.mark.parametrize("method, url", ACTIONS)
@pytest.mark.parametrize("headers, status", [({}, 401), ({"X-Admin-Key": ""}, 401), ({"X-Admin-Key": "wrong"}, 403)])
def test_actions_need_the_admin_key(daemon, method, url, headers, status):
    for body in (None, {"board_type": "hex8"}, {"num_players": "not a number"}):
        assert TestClient(main.app).request(method, url, headers=headers, json=body).status_code == status
    cluster._get_sync_daemon.assert_not_called()


def test_an_administrator_can_start_a_sync(daemon):
    answer = TestClient(main.app).post("/api/cluster/sync/trigger", headers=ADMIN)
    assert (answer.status_code, answer.json()["triggered"]) == (200, True)
    daemon.start.assert_awaited_once()
    daemon.trigger_sync.assert_awaited_once()


@pytest.mark.parametrize("method, url", ACTIONS)
def test_actions_are_refused_in_an_app_without_an_admin_check(daemon, method, url):
    app = FastAPI()
    include_all_routes(app)
    assert TestClient(app).request(method, url, headers=ADMIN).status_code == 403
    cluster._get_sync_daemon.assert_not_called()


def test_only_the_actions_ask_for_the_key():
    # The API description of the service: asking the reports would contact the P2P daemon.
    guarded = {
        (method.upper(), url): any(p["name"].lower() == "x-admin-key" for p in operation.get("parameters", []))
        for url, operations in main.app.openapi()["paths"].items()
        if url.startswith("/api/cluster")
        for method, operation in operations.items()
    }
    assert {action for action, admin in guarded.items() if admin} == set(ACTIONS)
    assert len(guarded) == len(cluster.router.routes) + len(ACTIONS)
