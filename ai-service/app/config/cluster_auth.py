"""Shared cluster password (bearer token) for calls to the P2P orchestrator.

The orchestrator refuses to start without this token and rejects any request
that changes state or reads files without it, so every caller must send it.
This module is dependency-free so that scripts and daemons can both use it.

Only add these headers to requests that go to a cluster node. Never add them to
a request for an outside service (Slack, Telegram, cloud provider APIs, ...).

Peers tell each other their addresses, so a node's address can be wrong, old or
taken over by somebody else. cluster_auth_headers() therefore needs the address
of each request, and returns nothing for a public one, unless it is https to a
host that the operator has named.
"""

from __future__ import annotations

import functools
import ipaddress
import logging
import os
import re
import shlex
from pathlib import Path
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

AUTH_TOKEN_ENV = "RINGRIFT_CLUSTER_AUTH_TOKEN"
AUTH_TOKEN_FILE_ENV = "RINGRIFT_CLUSTER_AUTH_TOKEN_FILE"
# Public hosts, separated by commas, that may receive the token over https.
HTTPS_HOSTS_ENV = "RINGRIFT_CLUSTER_HTTPS_HOSTS"
# Where deploy/setup_node_resilience.sh writes the token on a cluster node.
DEFAULT_NODE_TOKEN_FILE = "/etc/ringrift/cluster_auth_token"

# A list of our own, because Python's is_global calls some addresses that lead to
# the internet not global, such as IPv6 ones with an IPv4 address inside.
_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(network)
    for network in (
        "127.0.0.0/8",
        "::1/128",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "100.64.0.0/10",  # Tailscale
        "fc00::/7",  # Private IPv6, Tailscale included
    )
)

_process_token: str = ""


def set_process_cluster_auth_token(token: str | None) -> None:
    """Record a token given on the command line, for callers in this process."""
    global _process_token
    _process_token = (token or "").strip()


def load_cluster_auth_token() -> str:
    """Return the cluster token, or "" if none is configured.

    Order: the token this process was started with, the environment variable,
    then the file named by the file variable, or the installer's file if that
    variable is not set. Many launchers pass neither variable.
    """
    if _process_token:
        return _process_token
    token = (os.environ.get(AUTH_TOKEN_ENV) or "").strip()
    if token:
        return token
    token_file = (os.environ.get(AUTH_TOKEN_FILE_ENV) or "").strip()
    try:
        return Path(token_file or DEFAULT_NODE_TOKEN_FILE).read_text().strip()
    except OSError:
        return ""


def may_receive_cluster_token(url: str) -> bool:
    """Whether the token can be sent to this URL.

    Cluster services listen on loopback and Tailscale only, so a public address is
    either a mistake or not one of ours. https alone doesn't change that: it hides
    the token on the way, but the address may still come from a peer's answer. The
    operator names the public https hosts that are ours.
    """
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").rstrip(".")
    except ValueError:
        return False
    # HTTP clients turn some other characters into dots or slashes, so they could
    # connect to a host other than the one checked here.
    if not parsed.netloc.isascii() or "\\" in parsed.netloc:
        return False
    if parsed.scheme == "https" and host in _named_https_hosts():
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # A machine name alone. The first letter rules out other ways to write an IP
        # address, such as a single number.
        if re.fullmatch(r"[a-z][a-z0-9_-]*", host):
            return True
        # A full Tailscale name. Over https it could be anybody's, because Tailscale
        # Funnel can publish one on the internet, but only over https.
        is_tailscale_name = re.fullmatch(r"[a-z0-9.-]+\.ts\.net", host)
        return is_tailscale_name is not None and parsed.scheme == "http"
    # An IPv4 address can be written as an IPv6 one, ::ffff:a.b.c.d
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return any(ip in network for network in _PRIVATE_NETWORKS)


def _named_https_hosts() -> set[str]:
    hosts = (os.environ.get(HTTPS_HOSTS_ENV) or "").lower().split(",")
    return {host.strip() for host in hosts} - {""}


@functools.lru_cache(maxsize=256)
def _warn_token_withheld(host: str) -> None:
    """Say it once per host. Without this, the peer's 401 would be the only sign."""
    logger.warning(
        f"Not sending the cluster token to {host}: not a private address. Use the node's "
        f"Tailscale address, or https to a host named in {HTTPS_HOSTS_ENV}."
    )


def cluster_auth_headers(url: str, token: str | None = None) -> dict[str, str]:
    """Return the Authorization header for a request to a cluster node.

    Args:
        url: the address of the request, or any address on the same server
        token: the token, if the caller has its own ("" for none). By default
            the configured one.

    Returns:
        The header, or {} if there is no token or the URL must not receive it
    """
    if token is None:
        token = load_cluster_auth_token()
    if not token:
        return {}
    if not may_receive_cluster_token(url):
        _warn_token_withheld(url.partition("://")[2].partition("/")[0].rpartition("@")[2])
        return {}
    return {"Authorization": f"Bearer {token}"}


def require_cluster_auth_token() -> str:
    """Return the cluster token, or raise ValueError if none is configured."""
    token = load_cluster_auth_token()
    if not token:
        raise ValueError(
            f"no cluster auth token: set {AUTH_TOKEN_FILE_ENV} (preferred) or {AUTH_TOKEN_ENV}"
        )
    return token


_REMOTE_LOAD_TOKEN = (
    f'RR_TOKEN="${{{AUTH_TOKEN_ENV}:-$(cat "${{{AUTH_TOKEN_FILE_ENV}:-{DEFAULT_NODE_TOKEN_FILE}}}" 2>/dev/null)}}"'
)


def remote_curl_command(arguments: str, url: str = "http://localhost") -> str:
    """Build a shell command that runs curl on a cluster node with its token.

    For commands sent over SSH. The node reads its own copy of the token and
    hands it to curl on file descriptor 3, so the token appears neither in the
    SSH command nor in the process list. Standard input stays free for a body.

    Args:
        arguments: curl arguments, already quoted for the shell
        url: the address that curl calls, unless that is the node itself. One that
            must not receive the token is called without it.
    """
    if not may_receive_cluster_token(url):
        return f"curl {arguments}\n"
    return (
        f"{_REMOTE_LOAD_TOKEN}; curl -K /dev/fd/3 {arguments} 3<<RR_CURL_CONFIG\n"
        'header = "Authorization: Bearer $RR_TOKEN"\n'
        "RR_CURL_CONFIG\n"
    )


def remote_aria2_command(options: str, url: str | list[str], directory: str, filename: str) -> str:
    """Build a shell command that downloads with aria2c and the node's token.

    Like remote_curl_command(), but the token goes through aria2c's input list
    on standard input. printf is a shell builtin, so the token does not reach
    the process list.

    Args:
        options: aria2c options, already quoted for the shell
        url, directory, filename: plain values; this function quotes them.
            url can be a list of mirrors, which must all be cluster nodes. If one
            of them must not receive the token, none does.

    Raises:
        ValueError: if a value has a control character. The input list is
            line-based, so a newline could add options.
    """
    urls = [url] if isinstance(url, str) else url
    for value in (*urls, directory, filename):
        if not value.isprintable():
            raise ValueError(f"control character in {value!r}")
    entry = " ".join(shlex.quote(v) for v in ("\t".join(urls), f"  dir={directory}", f"  out={filename}"))
    if not all(map(may_receive_cluster_token, urls)):
        return f"printf '%s\\n' {entry} | aria2c {options} --input-file=-\n"
    return (
        f"{_REMOTE_LOAD_TOKEN}; {{ printf '%s\\n' {entry}; "
        "printf '  header=Authorization: Bearer %s\\n' \"$RR_TOKEN\"; } | "
        f"aria2c {options} --input-file=-\n"
    )
