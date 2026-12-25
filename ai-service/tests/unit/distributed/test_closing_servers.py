"""The set-up in conftest.py closes servers and hides real addresses."""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from app.config import cluster_listener
from app.config.cluster_listener import ClusterTokenHandler

AI_SERVICE = Path(__file__).resolve().parents[3]
LOOPBACK = "127.0.0.1"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind((LOOPBACK, 0))
        return sock.getsockname()[1]


def _accepts(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex((LOOPBACK, port)) == 0


def _serve_http(port: int) -> None:
    cluster_listener.asyncio.run(
        cluster_listener.serve_private_http("test", port, ClusterTokenHandler)
    )


def _serve_asgi(port: int) -> None:
    async def app(scope, receive, send):
        raise AssertionError("not called")

    cluster_listener.run_private_asgi("test", port, app, log_level="warning")


@pytest.mark.parametrize("serve", [_serve_http, _serve_asgi])
def test_servers_stop_when_their_test_ends(close_servers, serve):
    port = _free_port()
    thread = threading.Thread(target=serve, args=(port,), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not _accepts(port) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _accepts(port)
    close_servers()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert not _accepts(port)


def test_a_child_process_does_not_find_a_tailscale_address(child_env):
    code = (
        "import psutil; from collections import namedtuple;"
        "address = namedtuple('Address', 'address')('100.64.1.1');"
        "psutil.net_if_addrs = lambda: {'tailscale0': [address]};"
        "from app.config.cluster_listener import private_bind_hosts;"
        "print(private_bind_hosts())"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=AI_SERVICE, env=child_env, capture_output=True, text=True, timeout=60,
    )
    # Importing the app may print other lines first
    assert done.stdout.strip().endswith(str([LOOPBACK])), done.stdout + done.stderr
