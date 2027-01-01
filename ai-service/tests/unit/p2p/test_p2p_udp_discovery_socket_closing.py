"""Regression tests ensuring P2P UDP discovery and local-IP sockets close on OSError."""

from __future__ import annotations

import asyncio
import builtins
import socket
from types import SimpleNamespace


class _FailingUDPSocket:
    """Fake UDP socket that fails on connect/setsockopt and tracks close()."""

    def __init__(self, *, fail_connect: bool = False, fail_setsockopt: bool = False) -> None:
        self.fail_connect = fail_connect
        self.fail_setsockopt = fail_setsockopt
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False

    def connect(self, _addr) -> None:
        if self.fail_connect:
            raise OSError("network is unreachable")

    def setsockopt(self, *_args) -> None:
        if self.fail_setsockopt:
            raise OSError("broadcast not permitted")

    def settimeout(self, _timeout: float) -> None:
        pass

    def getsockname(self) -> tuple[str, int]:
        return ("192.0.2.10", 0)

    def close(self) -> None:
        self.closed = True


def _block_netifaces_import(monkeypatch) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "netifaces":
            raise ImportError("netifaces unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_network_discovery_mixin_closes_udp_socket_on_error(monkeypatch) -> None:
    from scripts.p2p.handlers import network_discovery as mod

    created: list[_FailingUDPSocket] = []

    def fake_socket(*_args, **_kwargs):
        sock = _FailingUDPSocket(fail_connect=True)
        created.append(sock)
        return sock

    monkeypatch.setattr(mod.socket, "socket", fake_socket)

    mixin = mod.NetworkDiscoveryMixin()
    assert mixin._get_local_ip() == "127.0.0.1"
    assert len(created) == 1
    assert created[0].closed is True


def test_initialization_manager_closes_udp_socket_on_error(monkeypatch) -> None:
    from scripts.p2p.managers.initialization_manager import InitializationManager

    created: list[_FailingUDPSocket] = []
    real_socket = socket.socket

    def fake_socket(family=socket.AF_INET, *args, **kwargs):
        if family != socket.AF_INET:
            return real_socket(family, *args, **kwargs)
        sock = _FailingUDPSocket(fail_connect=True)
        created.append(sock)
        return sock

    monkeypatch.setattr(socket, "socket", fake_socket)

    mgr = InitializationManager.__new__(InitializationManager)
    assert mgr._get_local_ip() == "127.0.0.1"
    assert len(created) == 1
    assert created[0].closed is True


def test_network_config_manager_closes_udp_socket_on_error(monkeypatch) -> None:
    from scripts.p2p.managers import network_config_manager as mod

    _block_netifaces_import(monkeypatch)
    created: list[_FailingUDPSocket] = []
    real_socket = socket.socket

    def fake_socket(family=socket.AF_INET, *args, **kwargs):
        if family != socket.AF_INET:
            return real_socket(family, *args, **kwargs)
        sock = _FailingUDPSocket(fail_connect=True)
        created.append(sock)
        return sock

    monkeypatch.setattr(socket, "socket", fake_socket)

    mgr = mod.NetworkConfigManager.__new__(mod.NetworkConfigManager)
    assert mgr._discover_interface_ips() == set()
    assert len(created) == 1
    assert created[0].closed is True


def test_advertise_validation_mixin_closes_udp_socket_on_error(monkeypatch) -> None:
    from scripts.p2p.mixins import advertise_validation_mixin as mod

    _block_netifaces_import(monkeypatch)
    created: list[_FailingUDPSocket] = []
    real_socket = socket.socket

    def fake_socket(family=socket.AF_INET, *args, **kwargs):
        if family != socket.AF_INET:
            return real_socket(family, *args, **kwargs)
        sock = _FailingUDPSocket(fail_connect=True)
        created.append(sock)
        return sock

    monkeypatch.setattr(socket, "socket", fake_socket)

    class _DummyHost(mod.AdvertiseValidationMixin):
        node_id = "node-1"
        advertise_host = ""

        def _get_tailscale_ip(self) -> str:
            return ""

    host = _DummyHost()
    host._discover_all_ips()
    assert len(created) == 1
    assert created[0].closed is True


def test_p2p_orchestrator_discovery_loop_closes_udp_socket_on_error(monkeypatch) -> None:
    from scripts import p2p_orchestrator as mod

    created: list[_FailingUDPSocket] = []
    real_socket = socket.socket

    def fake_socket(family=socket.AF_INET, *args, **kwargs):
        if family != socket.AF_INET:
            return real_socket(family, *args, **kwargs)
        sock = _FailingUDPSocket(fail_setsockopt=True)
        created.append(sock)
        return sock

    monkeypatch.setattr(mod.socket, "socket", fake_socket)

    orch = mod.P2POrchestrator.__new__(mod.P2POrchestrator)
    orch.running = True
    orch.node_id = "node-1"
    orch.port = 8770
    orch.self_info = SimpleNamespace(host="192.0.2.10")

    async def stop_after_one_cycle(_seconds: float) -> None:
        orch.running = False

    monkeypatch.setattr(mod.asyncio, "sleep", stop_after_one_cycle)

    asyncio.run(orch._discovery_loop())
    assert len(created) == 1
    assert created[0].closed is True
