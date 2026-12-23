"""Who may reach the P2P orchestrator, and where it listens.

December 2026: written after the Hetzner incident. The orchestrator can run
jobs, accept files and update code, yet it listened on every interface and
accepted unauthenticated requests whenever no token was set.

The rules, enforced in one place by the HTTP middleware:

1. No token configured: the service does not start.
2. Every request needs the token, except GETs for the read-only status pages in
   OPEN_GET_PATHS, which peers and monitors poll. A route added later is
   therefore closed until someone lists it here.
3. A request that came through a reverse proxy or tunnel may only see the health
   check without the token.

The source address is never used as proof of anything. Traffic from Cloudflare
tunnels, and from every peer when Tailscale runs in userspace mode, arrives from
127.0.0.1.
"""

from __future__ import annotations

import ipaddress
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aiohttp import web

ALLOW_PUBLIC_BIND_ENV = "RINGRIFT_P2P_ALLOW_PUBLIC_BIND"

AUTO_HOST = "auto"
WILDCARD_HOSTS = frozenset({"", "0.0.0.0", "::", "*"})
LOOPBACK_HOST = "127.0.0.1"

# Liveness only. Open to anyone who can connect.
HEALTH_PATHS = frozenset({"/health", "/ready"})

# Read-only status that peers and monitors poll without the token. Never list a
# route that changes state, claims work or returns file contents.
OPEN_GET_PATHS = HEALTH_PATHS | frozenset(
    {
        "/",
        "/api/cluster/status",
        "/api/elo/leaderboard",
        "/cluster/health",
        "/dashboard",
        "/election/grant",
        "/game_counts",
        "/metrics",
        "/metrics/prometheus",
        "/models/inventory",
        "/network/health",
        "/network/status",
        "/peer-health",
        "/pipeline/status",
        "/raft/status",
        "/relay/health",
        "/relay/peers",
        "/relay/status",
        "/status",
        "/swim/members",
        "/swim/status",
        "/tournament/status",
        "/work/history",
        "/work/status",
    }
)

_PROXY_HEADERS = (
    "Forwarded",
    "X-Forwarded-For",
    "X-Forwarded-Host",
    "X-Real-IP",
    "CF-Connecting-IP",
    "CF-Ray",
    "Via",
)


def is_proxied(request: "web.Request") -> bool:
    """True if a reverse proxy or tunnel passed this request on."""
    return any(header in request.headers for header in _PROXY_HEADERS)


def requires_token(request: "web.Request") -> bool:
    """Decide whether this request must carry the cluster token."""
    if request.method not in ("GET", "HEAD"):
        return True
    if request.path in HEALTH_PATHS:
        return False
    return request.path not in OPEN_GET_PATHS or is_proxied(request)


def public_bind_allowed() -> bool:
    value = os.environ.get(ALLOW_PUBLIC_BIND_ENV, "")
    return value.strip().lower() in ("1", "true", "yes", "on")


def _is_private_address(host: str) -> bool:
    """True for loopback and Tailscale addresses."""
    from scripts.p2p.network_utils import (
        TAILSCALE_CGNAT_NETWORK,
        TAILSCALE_IPV6_NETWORK,
    )

    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip.is_loopback:
        return True
    network = TAILSCALE_CGNAT_NETWORK if ip.version == 4 else TAILSCALE_IPV6_NETWORK
    return ip in network


def resolve_bind_hosts(host: str | None) -> list[str]:
    """Turn the --host value into the addresses to listen on.

    "auto" (the default) is this machine plus its Tailscale addresses. Local
    tools and the watchdog need the loopback address, so it is always included.

    Raises:
        ValueError: if there is no Tailscale address, or the host would expose
            the service beyond Tailscale without the explicit override.
    """
    host = (host or AUTO_HOST).strip()

    if host == AUTO_HOST:
        from scripts.p2p.network_utils import NetworkUtils

        addresses = [ip for ip in NetworkUtils.get_local_tailscale_ips() if ip]
        if not addresses:
            raise ValueError(
                "no Tailscale address found, so there is no private address to "
                "listen on. Start Tailscale, or pass --host 127.0.0.1 to run "
                "for this machine only."
            )
        return [LOOPBACK_HOST, *addresses]

    if not _is_private_address(host) and not public_bind_allowed():
        raise ValueError(
            f"--host {host} would accept connections from outside Tailscale. "
            f"Leave --host out to listen on Tailscale only, or set "
            f"{ALLOW_PUBLIC_BIND_ENV}=1 if a firewall protects this address."
        )

    if host in WILDCARD_HOSTS:
        return ["0.0.0.0", "::"]
    if host in (LOOPBACK_HOST, "localhost"):
        return [LOOPBACK_HOST]
    return [LOOPBACK_HOST, host]
