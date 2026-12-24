"""The three smaller cluster listeners must stay closed to strangers.

They are the daemon manager's health server, the unified data sync API and the
gossip server. Until December 2026 each accepted requests from anyone, on every
interface. Everything here runs over real sockets.
"""

from __future__ import annotations

import asyncio
import json
import socket
import struct
from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from aiohttp import web

from app.config import cluster_auth
from app.config.cluster_listener import PrivateListener, private_bind_hosts
from app.coordination.daemon_manager_lifecycle import DaemonManagerLifecycleMixin
from app.distributed import gossip_channel
from app.distributed.gossip_channel import MAGIC, GossipAuthError, GossipChannel
from app.distributed.gossip_sync import GossipSyncDaemon
from app.distributed.unified_data_sync import UnifiedDataSyncService
from scripts.p2p import p2p_event_bridge
from scripts.p2p.network_utils import NetworkUtils

TOKEN = "test-cluster-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOOPBACK = "127.0.0.1"


@pytest.fixture(autouse=True)
def clean_token(monkeypatch):
    monkeypatch.delenv(cluster_auth.AUTH_TOKEN_ENV, raising=False)
    monkeypatch.delenv(cluster_auth.AUTH_TOKEN_FILE_ENV, raising=False)
    monkeypatch.setattr(cluster_auth, "_process_token", "")
    monkeypatch.setattr(cluster_auth, "DEFAULT_NODE_TOKEN_FILE", "/nonexistent/token")


@pytest.fixture
def token(monkeypatch):
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)


@pytest.fixture(autouse=True)
def tailscale():
    """No Tailscale, so tests never listen beyond this machine."""
    with patch(
        "app.config.cluster_listener.get_local_tailscale_ips", return_value=("", "")
    ) as ips:
        yield ips


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind((LOOPBACK, 0))
        return sock.getsockname()[1]


# --- Where they listen --------------------------------------------------------


def test_bind_hosts_are_loopback_and_tailscale(tailscale):
    tailscale.return_value = ("100.64.1.1", "fd7a:115c:a1e0::1")
    assert private_bind_hosts() == [LOOPBACK, "100.64.1.1", "fd7a:115c:a1e0::1"]


def test_bind_hosts_without_tailscale_are_loopback_only():
    assert private_bind_hosts() == [LOOPBACK]


def test_public_bind_override_does_not_apply(monkeypatch):
    monkeypatch.setenv("RINGRIFT_P2P_ALLOW_PUBLIC_BIND", "1")
    assert private_bind_hosts() == [LOOPBACK]


@pytest.mark.asyncio
async def test_listener_picks_up_tailscale_later_and_skips_unusable_addresses(tailscale):
    started = []

    async def start_on(host):
        if host == "fd7a:115c:a1e0::1":
            raise OSError("cannot assign requested address")
        started.append(host)

    listener = PrivateListener("test", start_on)
    await listener.bind()
    assert started == [LOOPBACK]

    tailscale.return_value = ("100.64.1.1", "fd7a:115c:a1e0::1")
    await listener.bind()
    await listener.bind()
    assert started == listener.hosts == [LOOPBACK, "100.64.1.1"]


@pytest.mark.asyncio
async def test_listener_fails_if_loopback_is_taken():
    listener = PrivateListener("test", AsyncMock(side_effect=OSError("address already in use")))
    with pytest.raises(OSError, match="already in use"):
        await listener.bind()


Address = namedtuple("Address", "address")


@pytest.mark.parametrize(
    ("interface", "expected"),
    [("tailscale0", "100.64.1.1"), ("utun9", "100.64.1.1"), ("eth0", "")],
)
def test_tailscale_address_is_read_from_the_interface(interface, expected):
    """The macOS app has no ``tailscale`` command on PATH."""
    interfaces = {
        "lo": [Address("127.0.0.1")],
        interface: [Address("aa:bb:cc"), Address("fe80::1%utun9"), Address("100.64.1.1")],
    }
    with (
        patch("psutil.net_if_addrs", return_value=interfaces),
        patch("socket.getaddrinfo", side_effect=OSError),
        patch("subprocess.run", side_effect=FileNotFoundError),
    ):
        assert NetworkUtils.get_local_tailscale_ipv4() == expected
        assert NetworkUtils.get_local_tailscale_ipv6() == ""


# --- The two HTTP services ----------------------------------------------------


class _DaemonManager:
    """Runs the real daemon manager health server."""

    open_paths = ("/health", "/ready")
    protected = (("GET", "/status"), ("GET", "/metrics"), ("POST", "/event"))

    def __init__(self, port, monkeypatch):
        monkeypatch.setenv("RINGRIFT_HEALTH_PORT", str(port))
        self.manager = SimpleNamespace(_running=True, _daemons={})

    async def start(self):
        self.task = asyncio.create_task(
            DaemonManagerLifecycleMixin._create_health_server(self.manager)
        )

    async def stop(self):
        self.manager._running = False
        self.task.cancel()
        await asyncio.sleep(1.2)  # The server thread checks once a second


class _DataSync:
    """Runs the real unified data sync API."""

    open_paths = ("/health",)
    protected = (("GET", "/status"), ("GET", "/hosts"), ("POST", "/trigger"))

    def __init__(self, port, monkeypatch):
        service = MagicMock(spec=UnifiedDataSyncService)
        service.http_port = port
        service._running = True
        service.hosts = {}
        service.host_states = {}
        service._http_runner = None
        service.config = SimpleNamespace(poll_interval_seconds=60)
        service.manifest = MagicMock()
        service.manifest.get_synced_count.return_value = 0
        service.manifest.get_dead_letter_count.return_value = 0
        service._last_cycle_time = 0
        service._last_cycle_games = 0
        service._sync_stats = {}
        service._ephemeral_hosts = set()
        service._manifest_replicator = None
        service._p2p_fallback = None
        service._aria2_transport = None
        service._content_deduplicator = None
        service._ingestion_wal = None
        service._gossip_daemon = None
        service.run_collection_cycle = AsyncMock()
        self.service = service

    async def start(self):
        await UnifiedDataSyncService._setup_http(self.service)

    async def stop(self):
        await UnifiedDataSyncService._cleanup_http(self.service)


@pytest.fixture(params=[_DaemonManager, _DataSync])
async def http_service(request, monkeypatch):
    port = _free_port()
    service = request.param(port, monkeypatch)
    real_start = web.TCPSite.start
    service.bound = []

    async def record(site):
        service.bound.append(site._host)
        await real_start(site)

    monkeypatch.setattr(web.TCPSite, "start", record)
    await service.start()
    service.url = f"http://{LOOPBACK}:{port}"
    async with aiohttp.ClientSession() as session:
        for _ in range(100):
            try:
                async with session.get(f"{service.url}/health"):
                    break
            except aiohttp.ClientConnectionError:
                await asyncio.sleep(0.05)
        service.session = session
        yield service
    await service.stop()


async def _status(service, method, path, headers=None):
    body = {"json": {"event_type": "test"}} if method == "POST" else {}
    async with service.session.request(
        method, service.url + path, headers=headers, **body
    ) as resp:
        return resp.status


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "Bearer "},
        {"Authorization": TOKEN},
        {"Authorization": "Bearer t\u00f6ken"},
        {"X-Forwarded-For": LOOPBACK},
    ],
)
async def test_http_refuses_missing_or_wrong_token(http_service, token, headers):
    with patch("app.coordination.event_router.publish_sync") as publish:
        for method, path in (*http_service.protected, ("GET", "/no/such/route")):
            assert await _status(http_service, method, path, headers) == 401, path
        # A health check path does not open other methods
        assert await _status(http_service, "POST", "/health", headers) == 401
    publish.assert_not_called()
    if isinstance(http_service, _DataSync):
        http_service.service.run_collection_cycle.assert_not_called()


@pytest.mark.asyncio
async def test_http_accepts_the_token_and_open_health_checks(http_service, token):
    with patch("app.coordination.event_router.publish_sync"):
        for method, path in http_service.protected:
            assert await _status(http_service, method, path, AUTH) == 200, path
    for path in http_service.open_paths:
        assert await _status(http_service, "GET", path) in (200, 503), path


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [{}, AUTH, {"Authorization": "Bearer "}])
async def test_http_without_a_configured_token_refuses_everything_protected(http_service, headers):
    for method, path in http_service.protected:
        assert await _status(http_service, method, path, headers) == 401, path
    assert await _status(http_service, "GET", "/health") == 200


@pytest.mark.asyncio
async def test_http_listens_on_loopback_only_without_tailscale(http_service):
    assert http_service.bound == [LOOPBACK]


@pytest.mark.asyncio
@pytest.mark.parametrize("http_service", [_DaemonManager], indirect=True)
async def test_event_bridge_reaches_the_coordinator(http_service, token):
    """The only caller of POST /event, against the real server."""
    with (
        patch.object(p2p_event_bridge, "_COORDINATOR_EVENT_URL", f"{http_service.url}/event"),
        patch("app.coordination.event_router.publish_sync") as publish,
    ):
        assert await p2p_event_bridge._forward_event_to_coordinator("TEST", {"a": 1})
        for _ in range(100):
            if publish.called:
                break
            await asyncio.sleep(0.02)
    publish.assert_called_once_with("TEST", {"a": 1}, source="p2p_remote")


# --- Gossip -------------------------------------------------------------------


def _daemon(tmp_path, name, peers=None):
    data_dir = tmp_path / name
    data_dir.mkdir()
    daemon = GossipSyncDaemon(name, data_dir, peers or {}, listen_port=0)
    daemon._sync_loop = AsyncMock()
    return daemon


@pytest.fixture
async def server(tmp_path, token):
    daemon = _daemon(tmp_path, "server")
    daemon.state.known_game_ids = {"secret-game"}
    daemon._store_games = MagicMock(return_value=1)
    daemon._get_games_data = MagicMock(return_value=[{"game_id": "secret-game"}])
    await daemon.start()
    daemon.port = daemon._servers[0].sockets[0].getsockname()[1]
    yield daemon
    await daemon.stop()


@pytest.mark.asyncio
async def test_gossip_listens_on_loopback_only_without_tailscale(server):
    assert [s.getsockname()[0] for srv in server._servers for s in srv.sockets] == [LOOPBACK]


@pytest.mark.asyncio
async def test_gossip_does_not_start_without_a_token(tmp_path):
    daemon = _daemon(tmp_path, "node")
    with pytest.raises(RuntimeError, match="no cluster auth token"):
        await daemon.start()
    assert not daemon._running and not daemon._servers


def _old_frame(message) -> bytes:
    data = json.dumps(message).encode()
    return struct.pack(">I", len(data)) + data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sent",
    [
        # The protocol from before December 2026
        _old_frame({"type": "push_games", "games": [{"game_id": "x"}]}),
        _old_frame({"type": "pull_games", "game_ids": ["secret-game"]}),
        # The right greeting with a made-up proof, then a message
        MAGIC + bytes(32) + bytes(32) + _old_frame({"type": "bloom_filter"}),
        # A length that would once have made the server wait for 4 GB
        b"\xff" * 80,
    ],
)
async def test_gossip_refuses_a_peer_without_the_token(server, sent):
    with patch.object(gossip_channel.json, "loads") as loads:
        reader, writer = await asyncio.open_connection(LOOPBACK, server.port)
        writer.write(sent)
        try:
            received = await asyncio.wait_for(reader.read(), 5)
        except ConnectionResetError:
            received = b""
        writer.close()

    # Only the server's greeting: no proof, no data
    assert len(received) in (0, len(MAGIC) + 32)
    loads.assert_not_called()
    server._store_games.assert_not_called()
    server._get_games_data.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("wrong", ["wrong", ""])
async def test_gossip_refuses_a_wrong_token(server, wrong):
    reader, writer = await asyncio.open_connection(LOOPBACK, server.port)
    with pytest.raises((GossipAuthError, asyncio.IncompleteReadError, ConnectionResetError)):
        await GossipChannel.connect(reader, writer, wrong)
    writer.close()
    server._store_games.assert_not_called()


@pytest.mark.asyncio
async def test_gossip_client_refuses_a_server_without_the_token(tmp_path, token):
    """A node must not push its games to whoever answers on the port."""
    received = bytearray()

    async def impostor(reader, writer):
        writer.write(MAGIC + bytes(32) + bytes(32))
        while chunk := await reader.read(4096):
            received.extend(chunk)
        writer.close()

    fake = await asyncio.start_server(impostor, LOOPBACK, 0)
    port = fake.sockets[0].getsockname()[1]
    client = _daemon(tmp_path, "client", {"peer": {"gossip_host": LOOPBACK, "gossip_port": port}})
    with pytest.raises(GossipAuthError):
        await client._sync_with_peer(client.state.peers["peer"])
    await asyncio.sleep(0.05)
    fake.close()

    assert len(received) == len(MAGIC) + 32 + 32  # Greeting and proof, no message
    assert TOKEN.encode() not in received


@pytest.mark.asyncio
async def test_gossip_sync_between_two_nodes_with_the_token(server, tmp_path):
    client = _daemon(
        tmp_path, "client", {"server": {"gossip_host": LOOPBACK, "gossip_port": server.port}}
    )
    client.state.known_game_ids = {"client-game"}
    client._get_games_data = MagicMock(return_value=[{"game_id": "client-game"}])
    client._store_games = MagicMock(return_value=1)

    await client._sync_with_peer(client.state.peers["server"])

    server._store_games.assert_called_once_with([{"game_id": "client-game"}])
    client._store_games.assert_called_once_with([{"game_id": "secret-game"}])


class _Pipe:
    """Two connected channels, with everything the client sends recorded."""

    async def __aenter__(self):
        accepted = asyncio.get_running_loop().create_future()

        async def handler(reader, writer):
            self.server_writer = writer
            accepted.set_result(await GossipChannel.accept(reader, writer, TOKEN))

        self._server = await asyncio.start_server(handler, LOOPBACK, 0)
        port = self._server.sockets[0].getsockname()[1]
        reader, self.writer = await asyncio.open_connection(LOOPBACK, port)
        self.client = await GossipChannel.connect(reader, self.writer, TOKEN)
        self.server = await accepted
        self.sent = []
        real_write = self.writer.write
        self.raw_write = real_write
        self.writer.write = lambda data: (self.sent.append(bytes(data)), real_write(data))
        return self

    async def __aexit__(self, *exc):
        self.writer.close()
        self.server_writer.close()
        self._server.close()


@pytest.mark.asyncio
async def test_gossip_message_cannot_be_replayed_or_altered():
    async with _Pipe() as pipe:
        await pipe.client.send({"type": "push_games", "games": []})
        assert (await pipe.server.recv())["type"] == "push_games"
        pipe.raw_write(b"".join(pipe.sent))  # The same bytes again
        with pytest.raises(GossipAuthError):
            await pipe.server.recv()

    async with _Pipe() as pipe, _Pipe() as other:
        await pipe.client.send({"type": "push_games", "games": []})
        other.raw_write(b"".join(pipe.sent))  # Into another connection
        with pytest.raises(GossipAuthError):
            await other.server.recv()

    async with _Pipe() as pipe:
        await pipe.client.send({"type": "push_games", "games": []})
        await pipe.server.recv()
        header, data = pipe.sent
        pipe.raw_write(header + data.replace(b"push", b"pull"))
        with (
            patch.object(gossip_channel.json, "loads") as loads,
            pytest.raises(GossipAuthError),
        ):
            await pipe.server.recv()
        loads.assert_not_called()


@pytest.mark.asyncio
async def test_gossip_message_cannot_be_reflected():
    async with _Pipe() as pipe:
        await pipe.client.send({"type": "bloom_filter"})
        pipe.server_writer.write(b"".join(pipe.sent))
        with pytest.raises(GossipAuthError):
            await pipe.client.recv()


@pytest.mark.asyncio
async def test_gossip_oversized_message_is_refused_before_it_is_read(monkeypatch):
    monkeypatch.setattr(gossip_channel, "MAX_MESSAGE_BYTES", 10)
    async with _Pipe() as pipe:
        with pytest.raises(ValueError, match="too large"):
            await pipe.client.send({"type": "bloom_filter"})
        pipe.raw_write(struct.pack(">I", 11) + bytes(32))
        with pytest.raises(GossipAuthError, match="too large"):
            await pipe.server.recv()
