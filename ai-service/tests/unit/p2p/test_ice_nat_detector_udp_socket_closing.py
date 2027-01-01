"""Regression tests ensuring ICE, NAT, resource detector, and register_node UDP sockets close on OSError."""

from __future__ import annotations

import asyncio
import importlib.util
import socket
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"


class _FailingUDPSocket:
    """Fake UDP socket that raises OSError on connect and tracks close()."""

    def __init__(self) -> None:
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False

    def connect(self, _addr) -> None:
        raise OSError("network is unreachable")

    def getsockname(self) -> tuple[str, int]:
        return ("192.0.2.10", 0)

    def close(self) -> None:
        self.closed = True


def _load_script_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def test_ice_connection_gatherer_closes_udp_sockets_on_error(monkeypatch) -> None:
    from scripts.p2p import ice_connection as mod

    created: list[_FailingUDPSocket] = []
    real_socket = socket.socket

    def fake_socket(family=socket.AF_INET, *args, **kwargs):
        if family != socket.AF_INET:
            return real_socket(family, *args, **kwargs)
        sock = _FailingUDPSocket()
        created.append(sock)
        return sock

    monkeypatch.setattr(mod.socket, "socket", fake_socket)
    monkeypatch.setattr(mod.socket, "getaddrinfo", lambda *_a, **_kw: [])

    gatherer = mod.ICEGatherer.__new__(mod.ICEGatherer)
    gatherer._http_port = 8770
    gatherer._candidates = []

    asyncio.run(gatherer._gather_host_candidates())
    assert gatherer._get_local_ip() == "0.0.0.0"

    assert len(created) == 2
    assert all(sock.closed for sock in created)


def test_nat_detector_closes_udp_socket_on_error(monkeypatch) -> None:
    from scripts.p2p import nat_detection as mod

    created: list[_FailingUDPSocket] = []

    def fake_socket(*_args, **_kwargs):
        sock = _FailingUDPSocket()
        created.append(sock)
        return sock

    monkeypatch.setattr(mod.socket, "socket", fake_socket)

    detector = mod.NATDetector.__new__(mod.NATDetector)
    assert detector._get_local_ip() == "127.0.0.1"
    assert len(created) == 1
    assert created[0].closed is True


def test_resource_detector_closes_udp_socket_on_error(monkeypatch) -> None:
    from scripts.p2p import resource_detector as mod

    created: list[_FailingUDPSocket] = []

    def fake_socket(*_args, **_kwargs):
        sock = _FailingUDPSocket()
        created.append(sock)
        return sock

    monkeypatch.setattr(mod.socket, "socket", fake_socket)

    detector = mod.ResourceDetector.__new__(mod.ResourceDetector)
    assert detector.get_local_ip() == "127.0.0.1"
    assert len(created) == 1
    assert created[0].closed is True


def test_register_node_closes_udp_socket_on_error(monkeypatch) -> None:
    mod = _load_script_module("test_register_node_udp_mod", "register_node.py")

    created: list[_FailingUDPSocket] = []

    def fake_socket(*_args, **_kwargs):
        sock = _FailingUDPSocket()
        created.append(sock)
        return sock

    monkeypatch.setattr(mod.socket, "socket", fake_socket)

    assert mod.get_local_ip() is None
    assert len(created) == 1
    assert created[0].closed is True
