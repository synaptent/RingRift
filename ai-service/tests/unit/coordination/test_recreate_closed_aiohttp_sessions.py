"""Regression tests ensuring closed aiohttp sessions are cleared and recreated."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace


class _FakeResponse:
    def __init__(self, status: int = 200, payload: dict | None = None) -> None:
        self.status = status
        self._payload = payload or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    async def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, *, closed: bool = False, response: _FakeResponse | None = None) -> None:
        self.closed = closed
        self._response = response or _FakeResponse()

    def get(self, *_args, **_kwargs):
        if self.closed:
            raise RuntimeError("Session is closed")
        return self._response

    def post(self, *_args, **_kwargs):
        if self.closed:
            raise RuntimeError("Session is closed")
        return self._response

    async def close(self) -> None:
        self.closed = True


def test_node_recovery_daemon_clears_and_recreates_closed_session(monkeypatch) -> None:
    import aiohttp

    from app.coordination.node_recovery_daemon import NodeRecoveryConfig, NodeRecoveryDaemon

    daemon = NodeRecoveryDaemon(config=NodeRecoveryConfig(lambda_api_key="test-key"))

    old_session = _FakeSession(closed=False)
    daemon._http_session = old_session

    async def noop_stop(_self) -> None:
        pass

    monkeypatch.setattr("app.coordination.handler_base.HandlerBase.stop", noop_stop)
    monkeypatch.setattr(
        "app.coordination.event_emission_helpers.safe_emit_event_async",
        lambda *_a, **_kw: asyncio.sleep(0),
    )

    asyncio.run(daemon.stop())
    assert old_session.closed is True
    assert daemon._http_session is None

    # Also verify _restart_lambda_node recreates if session was closed externally
    daemon._http_session = _FakeSession(closed=True)
    fresh = _FakeSession(
        closed=False,
        response=_FakeResponse(200, {"restarted_instances": [{"id": "inst-1"}]}),
    )
    monkeypatch.setattr(aiohttp, "ClientSession", lambda **_kw: fresh)

    node = SimpleNamespace(node_id="node-1", instance_id="inst-1")
    ok = asyncio.run(daemon._restart_lambda_node(node))
    assert ok is True
    assert daemon._http_session is fresh


def test_standby_coordinator_recreates_closed_http_client(monkeypatch) -> None:
    import aiohttp

    from app.coordination.standby_coordinator import StandbyCoordinator

    coord = StandbyCoordinator.__new__(StandbyCoordinator)
    coord._primary_host = "192.0.2.10"
    coord._standby_config = SimpleNamespace(primary_port=8770)
    coord._http_client = _FakeSession(closed=True)

    fresh = _FakeSession(closed=False, response=_FakeResponse(200))
    monkeypatch.setattr(aiohttp, "ClientSession", lambda **_kw: fresh)

    assert asyncio.run(coord._check_primary_health()) is True
    assert coord._http_client is fresh


def test_leader_health_probe_recreates_closed_session_across_all_http_probes(
    monkeypatch,
) -> None:
    import aiohttp

    from scripts.p2p.leader_health import LeaderHealthProbe

    probe = LeaderHealthProbe.__new__(LeaderHealthProbe)
    probe._node_id = "node-1"
    probe._config = SimpleNamespace(probe_timeout=5.0)
    probe._work_acceptance_failures = 0
    probe._last_work_acceptance_success = 0.0

    created: list[_FakeSession] = []

    def make_session(**_kw):
        sess = _FakeSession(closed=False, response=_FakeResponse(200))
        created.append(sess)
        return sess

    monkeypatch.setattr(aiohttp, "ClientSession", make_session)
    monkeypatch.setattr("scripts.p2p.leader_health.cluster_auth_headers", lambda _url: {})

    async def _run() -> None:
        probe._http_session = _FakeSession(closed=True)
        res_http = await probe._probe_http("192.0.2.10:8770")
        assert res_http.success is True

        probe._http_session = _FakeSession(closed=True)
        res_ts = await probe._probe_tailscale("192.0.2.10")
        assert res_ts.success is True

        probe._http_session = _FakeSession(closed=True)
        res_work = await probe._probe_work_acceptance("192.0.2.10:8770")
        assert res_work.success is True

    asyncio.run(_run())
    assert len(created) == 3


def test_cloud_checkers_and_runpod_provider_recreate_closed_sessions(monkeypatch) -> None:
    import aiohttp

    from app.coordination.node_availability.providers.lambda_checker import LambdaChecker
    from app.coordination.node_availability.providers.runpod_checker import RunPodChecker
    from app.coordination.providers.runpod_provider import RunPodProvider

    created: list[_FakeSession] = []

    def make_session(**_kw):
        sess = _FakeSession(closed=False)
        created.append(sess)
        return sess

    monkeypatch.setattr(aiohttp, "ClientSession", make_session)

    lam = LambdaChecker.__new__(LambdaChecker)
    lam._api_key = "k1"
    lam._http_session = _FakeSession(closed=True)

    rp_chk = RunPodChecker.__new__(RunPodChecker)
    rp_chk._api_key = "k2"
    rp_chk._http_session = _FakeSession(closed=True)

    rp_prov = RunPodProvider.__new__(RunPodProvider)
    rp_prov.config = SimpleNamespace(api_key="k3", timeout_seconds=10.0)
    rp_prov._session = _FakeSession(closed=True)

    async def _run() -> None:
        s1 = await lam._get_session()
        s2 = await rp_chk._get_session()
        s3 = await rp_prov._get_session()
        assert s1 is created[0]
        assert s2 is created[1]
        assert s3 is created[2]

    asyncio.run(_run())
    assert len(created) == 3
