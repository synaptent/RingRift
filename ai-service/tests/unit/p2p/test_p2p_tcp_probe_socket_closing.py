"""Regression tests ensuring TCP probe/bind sockets close on OSError/gaierror."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import urllib.error
from types import SimpleNamespace


class _FailingSocket:
    """Fake socket that raises on connect_ex/bind and tracks close()."""

    def __init__(self, *, fail_connect: bool = False, fail_bind: bool = False) -> None:
        self.fail_connect = fail_connect
        self.fail_bind = fail_bind
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False

    def settimeout(self, _timeout: float) -> None:
        pass

    def setsockopt(self, *_args) -> None:
        pass

    def connect_ex(self, _addr) -> int:
        if self.fail_connect:
            raise socket.gaierror("name resolution failed")
        return 0

    def bind(self, _addr) -> None:
        if self.fail_bind:
            raise OSError("address already in use")

    def close(self) -> None:
        self.closed = True


def test_peer_recovery_loop_tcp_checks_close_socket_on_error(monkeypatch) -> None:
    from scripts.p2p.loops import peer_recovery_loop as mod

    created: list[_FailingSocket] = []

    def fake_socket(*_args, **_kwargs):
        sock = _FailingSocket(fail_connect=True)
        created.append(sock)
        return sock

    monkeypatch.setattr(mod.socket, "socket", fake_socket)

    assert mod.check_tcp_connectivity("192.0.2.10:8770", timeout=0.5) is False

    loop = mod.PeerRecoveryLoop.__new__(mod.PeerRecoveryLoop)
    assert loop._check_tcp_connectivity("192.0.2.10:8770", timeout=0.5) is False

    assert len(created) == 2
    assert all(sock.closed for sock in created)


def test_quorum_crisis_discovery_loop_closes_socket_on_error(monkeypatch) -> None:
    from scripts.p2p.loops import quorum_crisis_discovery_loop as mod

    created: list[_FailingSocket] = []

    def fake_socket(*_args, **_kwargs):
        sock = _FailingSocket(fail_connect=True)
        created.append(sock)
        return sock

    monkeypatch.setattr(mod.socket, "socket", fake_socket)

    loop = mod.QuorumCrisisDiscoveryLoop.__new__(mod.QuorumCrisisDiscoveryLoop)
    loop.config = SimpleNamespace(tcp_probe_timeout=0.5)

    assert loop._sync_tcp_check("192.0.2.11", 8770) is False
    assert len(created) == 1
    assert created[0].closed is True


def test_remote_p2p_recovery_loop_closes_socket_on_error(monkeypatch) -> None:
    from scripts.p2p.loops import remote_p2p_recovery_loop as mod

    created: list[_FailingSocket] = []

    def fake_socket(*_args, **_kwargs):
        sock = _FailingSocket(fail_connect=True)
        created.append(sock)
        return sock

    monkeypatch.setattr(mod.socket, "socket", fake_socket)

    loop = mod.RemoteP2PRecoveryLoop.__new__(mod.RemoteP2PRecoveryLoop)
    assert loop._tcp_probe("192.0.2.12", 8770, timeout=0.5) is False
    assert len(created) == 1
    assert created[0].closed is True


def test_monitoring_orchestrator_voter_probe_closes_socket_on_error(monkeypatch) -> None:
    from app.config import cluster_config
    from scripts.p2p.orchestrators import monitoring_orchestrator as mod

    created: list[_FailingSocket] = []

    def fake_socket(*_args, **_kwargs):
        sock = _FailingSocket(fail_connect=True)
        created.append(sock)
        return sock

    monkeypatch.setattr(mod.socket, "socket", fake_socket)
    monkeypatch.setattr(
        cluster_config,
        "get_cluster_nodes",
        lambda: {"voter-1": SimpleNamespace(best_ip="192.0.2.13")},
    )

    orch = mod.MonitoringOrchestrator(
        p2p=SimpleNamespace(
            node_id="node-1",
            voter_node_ids=["voter-1"],
            voter_quorum_size=1,
            port=8770,
            ringrift_path="/nonexistent",
            peers={},
            peers_lock=None,
        )
    )

    status = orch.validate_critical_subsystems()
    assert "voter-1" in status["voters"]["unreachable"]
    assert len(created) == 1
    assert created[0].closed is True


def test_p2p_entrypoint_port_check_closes_socket_when_bind_fails(monkeypatch) -> None:
    from scripts.p2p import entrypoint as mod

    created: list[_FailingSocket] = []
    real_socket = socket.socket

    def fake_socket(family=socket.AF_INET, *args, **kwargs):
        if family != socket.AF_INET:
            return real_socket(family, *args, **kwargs)
        sock = _FailingSocket(fail_bind=True)
        created.append(sock)
        return sock

    monkeypatch.setattr(socket, "socket", fake_socket)
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(urllib.error.URLError("Connection refused")),
    )

    should_continue, reason = mod._check_port_available_and_responsive(8770, timeout=0.5)
    assert should_continue is True
    assert reason == "port_check_failed"
    assert len(created) == 1
    assert created[0].closed is True


def test_sync_runners_create_gossip_sync_closes_probe_socket_when_port_in_use(
    monkeypatch,
) -> None:
    from app.config import env as env_mod
    from app.coordination.runners import sync_runners as mod

    created: list[_FailingSocket] = []
    real_socket = socket.socket

    def fake_socket(family=socket.AF_INET, *args, **kwargs):
        if family != socket.AF_INET:
            return real_socket(family, *args, **kwargs)
        sock = _FailingSocket(fail_bind=True)
        created.append(sock)
        return sock

    monkeypatch.setattr(env_mod, "env", SimpleNamespace(is_coordinator=False))
    monkeypatch.setattr(socket, "socket", fake_socket)

    class _StopLoop(BaseException):
        pass

    async def fake_sleep(_seconds: float):
        raise _StopLoop()

    monkeypatch.setattr(mod.asyncio, "sleep", fake_sleep)

    with contextlib.suppress(_StopLoop):
        asyncio.run(mod.create_gossip_sync())

    assert len(created) == 1
    assert created[0].closed is True
