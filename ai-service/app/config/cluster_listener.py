"""Private, token-protected listeners for the smaller cluster services.

The daemon manager's health server, the unified data sync API, the gossip server
and the data server share these rules, which match the P2P orchestrator's
(scripts/p2p/access_policy.py):

1. Listen on loopback and this node's Tailscale addresses, nowhere else.
2. Everything except a plain health check needs the cluster token.
3. If no token is configured, protected requests are refused.

The source address is never used as proof of anything: tunnels, and peers when
Tailscale runs in userspace mode, arrive from 127.0.0.1.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
from collections.abc import Awaitable, Callable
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


class PrivateListener:
    """Keeps a service listening on loopback and Tailscale, and nowhere else.

    Args:
        name: service name for log messages
        start_on: starts one listening socket on the given address
    """

    def __init__(self, name: str, start_on: Callable[[str], Awaitable[Any]]):
        self._name = name
        self._start_on = start_on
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
