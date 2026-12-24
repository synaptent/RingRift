"""Private, token-protected listeners for the smaller cluster services.

The daemon manager's health server, the unified data sync API, the gossip server,
the data server, the Elo sync coordinator, the model server and the CMA-ES workers
share these rules, which match the P2P orchestrator's (scripts/p2p/access_policy.py):

1. Listen on loopback and this node's Tailscale addresses, nowhere else. The one
   exception is a service in a container: see container_bind_hosts().
2. Everything except a plain health check needs the cluster token.
3. If no token is configured, protected requests are refused.

The source address is never used as proof of anything: tunnels, and peers when
Tailscale runs in userspace mode, arrive from 127.0.0.1.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import http.server
import ipaddress
import logging
import signal
import socket
import socketserver
import sys
import threading
from collections.abc import Awaitable, Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any

from app.config.cluster_auth import load_cluster_auth_token
from app.p2p.tailscale_address import get_local_tailscale_ips

if TYPE_CHECKING:
    from aiohttp import web

logger = logging.getLogger(__name__)

LOOPBACK_HOST = "127.0.0.1"

# Liveness only. Open to anyone who can connect.
HEALTH_PATHS = frozenset({"/health", "/ready"})


def private_bind_hosts() -> list[str]:
    """Return loopback plus this node's Tailscale addresses.

    Without Tailscale this is loopback alone, so that local health checks still
    work. It never returns a wildcard or public address.
    """
    return [LOOPBACK_HOST, *(ip for ip in get_local_tailscale_ips() if ip)]


def container_bind_hosts() -> list[str]:
    """Return this container's own addresses on its container networks.

    A container usually has no Tailscale address, and neither a published port nor
    another container can reach its loopback. Only for containers on a private
    container network: with ``--network host`` these are the host's addresses, and
    the host's Tailscale address is found without this.

    Raises:
        OSError: if there is no such address
    """
    entries = socket.getaddrinfo(socket.gethostname(), None, type=socket.SOCK_STREAM)
    found = {str(entry[4][0]): ipaddress.ip_address(entry[4][0].split("%")[0]) for entry in entries}
    hosts = [
        host
        for host, ip in found.items()
        if ip.is_private and not (ip.is_loopback or ip.is_link_local or ip.is_unspecified)
    ]
    if not hosts:
        raise OSError(f"no private address for this container, only {', '.join(found)}")
    return hosts


class PrivateListener:
    """Keeps a service listening on loopback and Tailscale, and nowhere else.

    Args:
        name: service name for log messages
        start_on: starts one listening socket on the given address
        container_hosts: addresses from container_bind_hosts(), for a service in a container
    """

    def __init__(
        self,
        name: str,
        start_on: Callable[[str], Awaitable[Any]],
        container_hosts: Iterable[str] = (),
    ):
        self._name = name
        self._start_on = start_on
        self._container_hosts = tuple(container_hosts)
        self._skipped: set[str] = set()
        self.hosts: list[str] = []

    async def bind(self) -> None:
        """Listen on every private address that is not in use yet.

        Call this again now and then: Tailscale can take a minute to come up
        after a reboot, and its address does not exist until then.

        Raises:
            OSError: if the loopback address cannot be bound. Tailscale
                addresses are best effort, because in userspace mode they exist
                but cannot be bound, and peers arrive through loopback instead.
        """
        loopback, *others = await asyncio.to_thread(private_bind_hosts)
        others += self._container_hosts
        first_time = not self.hosts

        if loopback not in self.hosts:
            await self._start_on(loopback)
            self.hosts.append(loopback)

        for host in others:
            if host in self.hosts:
                continue
            try:
                await self._start_on(host)
            except OSError as exc:
                if host not in self._skipped:
                    logger.warning(f"{self._name} is not listening on {host}: {exc}")
                    self._skipped.add(host)
                continue
            self.hosts.append(host)
            logger.info(f"{self._name} is listening on {host}")

        if first_time and not others:
            logger.warning(
                f"{self._name}: no Tailscale address found, so only this machine can reach it"
            )


def is_cluster_authorization(header: str) -> bool:
    """True if an Authorization header holds the cluster token. False if none is configured."""
    expected = load_cluster_auth_token()
    scheme, _, given = header.partition(" ")
    if not expected or scheme.lower() != "bearer":
        return False
    return hmac.compare_digest(
        given.strip().encode("utf-8", "surrogateescape"), expected.encode()
    )


def has_cluster_token(request: web.Request) -> bool:
    """True if the request carries the cluster token. False if none is configured."""
    return is_cluster_authorization(request.headers.get("Authorization", ""))


def cluster_token_middleware() -> Any:
    """Build aiohttp middleware that refuses anything but a health check without the token."""
    from aiohttp import web

    @web.middleware
    async def require_token(request: web.Request, handler: Any) -> web.StreamResponse:
        is_health_check = request.method in ("GET", "HEAD") and request.path in HEALTH_PATHS
        if not is_health_check and not has_cluster_token(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        return await handler(request)

    return require_token


class ClusterTokenHandler(http.server.BaseHTTPRequestHandler):
    """Request handler that refuses anything but ``GET /health`` without the token."""

    timeout = 60  # Seconds a silent client may hold a connection

    def parse_request(self) -> bool:
        """Refuse a request without the token before any do_* method sees it."""
        if not super().parse_request():
            return False
        is_health_check = self.command == "GET" and self.path == "/health"
        if is_health_check or is_cluster_authorization(self.headers.get("Authorization", "")):
            return True
        self.close_connection = True
        self.send_error(401)
        self._discard_body()
        return False

    def _discard_body(self) -> None:
        """Read a body that is still arriving, within limits.

        Closing a connection with unread data resets it, and the client would
        report a broken connection instead of the refusal.
        """
        try:
            left = min(int(self.headers.get("Content-Length") or 0), 1024 * 1024)
            self.connection.settimeout(2)
            while left > 0 and (chunk := self.rfile.read1(min(left, 65536))):
                left -= len(chunk)
        except (OSError, ValueError):
            pass


class _PrivateHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    """One listening socket. Threads keep a slow download from blocking health checks."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, host: str, port: int, handler: Callable[..., ClusterTokenHandler]):
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        super().__init__((host, port), handler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        # A client that hangs up is normal. The default prints a traceback to
        # stderr, which is a pipe nobody reads when the coordinator started us.
        logger.debug(f"Request from {client_address} failed: {sys.exc_info()[1]}")


async def _listen_until_cancelled(
    listener: PrivateListener, name: str, on_ready: Callable[[list[str]], None] | None = None
) -> None:
    await listener.bind()
    if not load_cluster_auth_token():
        logger.warning(f"{name}: no cluster auth token configured, only /health will answer")
    if on_ready:
        await asyncio.to_thread(on_ready, list(listener.hosts))
    while True:
        await asyncio.sleep(60)
        await listener.bind()  # Tailscale may come up after this process


async def serve_private_http(
    name: str,
    port: int,
    handler: Callable[..., ClusterTokenHandler],
    on_ready: Callable[[list[str]], None] | None = None,
) -> None:
    """Serve HTTP on loopback and this node's Tailscale addresses until cancelled.

    Args:
        name: service name for log messages
        port: port to listen on
        handler: ClusterTokenHandler subclass, or a partial of one
        on_ready: called once, in a thread, with the addresses it listens on

    Raises:
        OSError: if the port is taken on loopback
    """
    servers: list[_PrivateHTTPServer] = []

    async def start_on(host: str) -> None:
        server = _PrivateHTTPServer(host, port, handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)

    try:
        await _listen_until_cancelled(PrivateListener(name, start_on), name, on_ready)
    finally:
        for server in servers:
            await asyncio.to_thread(server.shutdown)
            server.server_close()


def _require_token_asgi(app: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
    """Wrap an ASGI app so that it only sees ``GET /health`` and requests with the token."""

    async def discard_body(receive: Callable[[], Awaitable[Any]]) -> None:
        left = 1024 * 1024
        while left > 0:
            message = await receive()
            if not message.get("more_body"):
                return
            left -= len(message.get("body", b""))

    async def guarded(scope: Any, receive: Any, send: Any) -> None:
        is_health_check = (
            scope["method"] == "GET"
            and scope["raw_path"] == b"/health"  # As sent, before decoding
            and not scope["query_string"]
        )
        given = next((v for k, v in scope["headers"] if k == b"authorization"), b"")
        if is_health_check or is_cluster_authorization(given.decode("latin-1")):
            await app(scope, receive, send)
            return
        # Take what is still arriving, within limits. Closing a connection with
        # unread data resets it, and the client would not see the refusal.
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(discard_body(receive), timeout=2)
        headers = [(b"content-type", b"application/json"), (b"connection", b"close")]
        await send({"type": "http.response.start", "status": 401, "headers": headers})
        await send({"type": "http.response.body", "body": b'{"error": "unauthorized"}'})

    return guarded


async def _serve_private_asgi(
    name: str, port: int, app: Any, log_level: str, container_hosts: Iterable[str]
) -> None:
    import uvicorn

    class Server(uvicorn.Server):
        """One listening socket. The process has several, so none may take over its signals."""

        @contextlib.contextmanager
        def capture_signals(self) -> Iterator[None]:
            yield

    if threading.current_thread() is threading.main_thread():
        # In a container this may be process 1, which ignores SIGTERM by default
        this_task = asyncio.current_task()
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, this_task.cancel)

    guarded = _require_token_asgi(app)
    running: list[tuple[Server, asyncio.Task[None]]] = []

    async def start_on(host: str) -> None:
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        sock = socket.create_server((host, port), family=family)
        # Without lifespan and websockets, every call to the app is an HTTP request
        config = uvicorn.Config(guarded, log_level=log_level, lifespan="off", ws="none")
        server = Server(config)
        running.append((server, asyncio.create_task(server.serve(sockets=[sock]))))

    try:
        await _listen_until_cancelled(PrivateListener(name, start_on, container_hosts), name)
    finally:
        for server, _ in running:
            server.should_exit = True
        await asyncio.gather(*(task for _, task in running))


def run_private_asgi(
    name: str,
    port: int,
    app: Any,
    log_level: str = "info",
    container_hosts: Iterable[str] = (),
) -> None:
    """Serve an ASGI app on loopback and Tailscale until Ctrl-C or SIGTERM.

    Takes the place of ``uvicorn.run``. Requests that are being answered finish first.

    Args:
        name: service name for log messages
        port: port to listen on
        app: FastAPI or other ASGI app. It gets no lifespan events or websockets.
        log_level: uvicorn's log level
        container_hosts: addresses from container_bind_hosts(), for a service in a container

    Raises:
        OSError: if the port is taken on loopback
    """
    with contextlib.suppress(KeyboardInterrupt, asyncio.CancelledError):
        asyncio.run(_serve_private_asgi(name, port, app, log_level, container_hosts))
