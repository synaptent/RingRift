"""Shared cluster password (bearer token) for calls to the P2P orchestrator.

The orchestrator refuses to start without this token and rejects any request
that changes state or reads files without it, so every caller must send it.
This module is dependency-free so that scripts and daemons can both use it.

Only add these headers to requests that go to a cluster node. Never add them to
a request for an outside service (Slack, Telegram, cloud provider APIs, ...).
"""

from __future__ import annotations

import os
import shlex
from pathlib import Path

AUTH_TOKEN_ENV = "RINGRIFT_CLUSTER_AUTH_TOKEN"
AUTH_TOKEN_FILE_ENV = "RINGRIFT_CLUSTER_AUTH_TOKEN_FILE"
# Where deploy/setup_node_resilience.sh writes the token on a cluster node.
DEFAULT_NODE_TOKEN_FILE = "/etc/ringrift/cluster_auth_token"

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


def cluster_auth_headers() -> dict[str, str]:
    """Return the Authorization header for a cluster node ({} if no token)."""
    token = load_cluster_auth_token()
    return {"Authorization": f"Bearer {token}"} if token else {}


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


def remote_curl_command(arguments: str) -> str:
    """Build a shell command that runs curl on a cluster node with its token.

    For commands sent over SSH. The node reads its own copy of the token and
    hands it to curl on file descriptor 3, so the token appears neither in the
    SSH command nor in the process list. Standard input stays free for a body.

    Args:
        arguments: curl arguments, already quoted for the shell
    """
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
            url can be a list of mirrors, which must all be cluster nodes.

    Raises:
        ValueError: if a value has a control character. The input list is
            line-based, so a newline could add options.
    """
    urls = [url] if isinstance(url, str) else url
    for value in (*urls, directory, filename):
        if not value.isprintable():
            raise ValueError(f"control character in {value!r}")
    entry = " ".join(shlex.quote(v) for v in ("\t".join(urls), f"  dir={directory}", f"  out={filename}"))
    return (
        f"{_REMOTE_LOAD_TOKEN}; {{ printf '%s\\n' {entry}; "
        "printf '  header=Authorization: Bearer %s\\n' \"$RR_TOKEN\"; } | "
        f"aria2c {options} --input-file=-\n"
    )
