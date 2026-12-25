"""The P2P orchestrator must stay closed to anyone without the cluster token.

Written after the December 2026 incident, in which an orchestrator listening on
every interface without a token was used to take over cluster nodes.
"""

from __future__ import annotations

import re
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

from app.config import cluster_auth
from scripts.p2p.access_policy import (
    ALLOW_PUBLIC_BIND_ENV,
    OPEN_GET_PATHS,
    requires_token,
    resolve_bind_hosts,
)
from scripts.p2p.mixins.http_session_mixin import HttpSessionMixin
from scripts.p2p.mixins.initialization_phases_mixin import InitializationPhasesMixin
from scripts.p2p.mixins.runtime_lifecycle_mixin import RuntimeLifecycleMixin
from scripts.p2p.network_utils import NetworkUtils

TOKEN = "test-cluster-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
TAILNET_PEER = "100.64.1.2"
INTERNET = "203.0.113.9"


@pytest.fixture(autouse=True)
def clean_token(monkeypatch):
    monkeypatch.delenv(cluster_auth.AUTH_TOKEN_ENV, raising=False)
    monkeypatch.delenv(cluster_auth.AUTH_TOKEN_FILE_ENV, raising=False)
    monkeypatch.delenv(ALLOW_PUBLIC_BIND_ENV, raising=False)
    monkeypatch.setattr(cluster_auth, "_process_token", "")
    monkeypatch.setattr(cluster_auth, "DEFAULT_NODE_TOKEN_FILE", "/nonexistent/token")


def req(method: str, path: str, remote: str, headers: dict | None = None) -> web.Request:
    transport = MagicMock()
    transport.get_extra_info.side_effect = lambda key, default=None: (
        (remote, 1234) if key == "peername" else default
    )
    return make_mocked_request(method, path, headers=headers or {}, transport=transport)


# --- Rules -------------------------------------------------------------------


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
@pytest.mark.parametrize("remote", ["127.0.0.1", TAILNET_PEER])
def test_every_method_that_can_change_state_needs_token(method, remote):
    assert requires_token(req(method, "/status", remote))


@pytest.mark.parametrize(
    "path",
    [
        "/files/data/unified_elo.db",
        "/files/models/canonical_hex8_2p.pth",
        "/%66iles/data/unified_elo.db",
        "/sync/file?path=x",
        "/elo/sync/db",
        "/elo/progress/db",
        "/work/claim?node_id=x",
        "/work/claim_batch",
        "/work/claim_evaluation",
        "/admin/purge_stale",
        "/admin/clear_nat_blocked",
    ],
)
@pytest.mark.parametrize("remote", ["127.0.0.1", "::1", TAILNET_PEER])
def test_gets_that_change_state_or_read_files_need_token_everywhere(path, remote):
    assert requires_token(req("GET", path, remote))
    assert requires_token(req("HEAD", path, remote))


@pytest.mark.parametrize("remote", ["127.0.0.1", "::1", "::ffff:127.0.0.1", TAILNET_PEER])
def test_unlisted_get_is_closed_even_from_loopback(remote):
    """With userspace Tailscale, every peer arrives from 127.0.0.1."""
    assert requires_token(req("GET", "/some/new/route", remote))


def test_status_pages_are_open_on_a_direct_connection():
    for path in OPEN_GET_PATHS:
        assert not requires_token(req("GET", path, TAILNET_PEER)), path


@pytest.mark.parametrize("header", ["X-Forwarded-For", "CF-Connecting-IP", "Forwarded", "Via"])
def test_proxied_request_only_gets_health(header):
    """cloudflared and nginx connect from 127.0.0.1."""
    headers = {header: INTERNET}
    assert requires_token(req("GET", "/some/new/route", "127.0.0.1", headers))
    assert requires_token(req("GET", "/status", "127.0.0.1", headers))
    assert not requires_token(req("GET", "/health", "127.0.0.1", headers))


# --- Every registered route, through the real middleware ----------------------


class _Orchestrator(RuntimeLifecycleMixin, HttpSessionMixin):
    """The real HTTP set-up, with every handler replaced by a stub."""

    def __init__(self, token: str = TOKEN, bind_hosts: list[str] | None = None, port: int = 0):
        self.auth_token = token
        self.bind_hosts = bind_hosts or ["127.0.0.1"]
        self.port = port
        self.node_id = "test"
        self.ringrift_path = "/nonexistent"
        self._force_relay_mode = False
        self._http_sites = []
        self.monitoring = MagicMock()
        self._leadership_sm = MagicMock()
        for name in (
            "_wire_sync_router_events",
            "_wire_cooldown_manager_probe",
            "_wire_connection_pool_dynamic_sizing",
            "_broadcast_leader_state_change",
        ):
            setattr(self, name, MagicMock())
        self._send_startup_peer_announcements = AsyncMock()
        self._init_hybrid_coordinator = AsyncMock()

    def __getattr__(self, name: str):
        if name.startswith("handle_"):
            async def handler(request: web.Request) -> web.Response:
                return web.Response(text="reached")

            return handler
        raise AttributeError(name)


async def _app(token: str = TOKEN) -> web.Application:
    orchestrator = _Orchestrator(token)
    with patch.object(_Orchestrator, "_bind_http_sites", AsyncMock()), patch(
        "scripts.verify_nfs_sync.verify_before_startup", return_value=True
    ):
        runner = await orchestrator._run_http_setup()
    await runner.cleanup()
    return orchestrator._http_app


def _routes(app: web.Application) -> set[tuple[str, str]]:
    found = set()
    for route in app.router.routes():
        path = route.resource.canonical
        for part in ("{path}", "{node_id}", "{job_id}", "{log_name}"):
            path = path.replace(part, "x")
        found.add((route.method, path))
    return found


@pytest.mark.asyncio
async def test_no_registered_route_is_reachable_without_token_unless_listed():
    app = await _app()
    routes = _routes(app)
    assert len(routes) > 150, "route registry did not load"
    assert ("POST", "/files/upload") in routes
    assert ("POST", "/tournament/start") in routes

    # A fresh application: the one above is already frozen by its runner.
    app = web.Application(middlewares=list(app.middlewares))

    async def reached(request: web.Request) -> web.Response:
        return web.Response(text="reached")

    app.router.add_route("*", "/{tail:.*}", reached)
    async with TestClient(TestServer(app)) as client:
        for method, path in sorted(routes):
            expected = 200 if method in ("GET", "HEAD") and path in OPEN_GET_PATHS else 401
            response = await client.request(method, path)
            assert response.status == expected, (method, path)
            wrong = await client.request(method, path, headers={"Authorization": "Bearer nope"})
            assert wrong.status == expected, (method, path)
            assert (await client.request(method, path, headers=AUTH)).status == 200, (method, path)


@pytest.mark.asyncio
async def test_missing_token_closes_the_service_instead_of_opening_it():
    middlewares = list((await _app(token="")).middlewares)
    app = web.Application(middlewares=middlewares)
    app.router.add_post("/files/upload", lambda request: web.Response())
    async with TestClient(TestServer(app)) as client:
        assert (await client.post("/files/upload")).status == 401
        assert (await client.post("/files/upload", headers={"Authorization": "Bearer "})).status == 401


# --- Start-up ------------------------------------------------------------------


def _init_settings(tmp_path, host="127.0.0.1", auth_token=None):
    self = MagicMock()
    self._get_yaml_tailscale_ip.return_value = None
    InitializationPhasesMixin._init_settings(
        self, "node", host, 8770, None, None, str(tmp_path), "127.0.0.1", 8770,
        auth_token, False, "disk", 300,
    )
    return self


def test_orchestrator_refuses_to_start_without_token(tmp_path):
    with pytest.raises(ValueError, match="no cluster auth token"):
        _init_settings(tmp_path)


def test_orchestrator_refuses_unreadable_token_file(tmp_path, monkeypatch):
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_FILE_ENV, str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="no cluster auth token"):
        _init_settings(tmp_path)


def test_installer_token_file_is_found_without_any_setting(tmp_path, monkeypatch):
    """Most launchers pass no token variable."""
    token_file = tmp_path / "cluster_auth_token"
    token_file.write_text(TOKEN)
    monkeypatch.setattr(cluster_auth, "DEFAULT_NODE_TOKEN_FILE", str(token_file))
    assert _init_settings(tmp_path).auth_token == TOKEN
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_FILE_ENV, str(tmp_path / "missing"))
    assert cluster_auth.load_cluster_auth_token() == ""


def test_token_given_as_argument_reaches_helpers_in_the_process(tmp_path):
    assert _init_settings(tmp_path, auth_token=TOKEN).auth_token == TOKEN
    assert cluster_auth.cluster_auth_headers("http://localhost:8770") == AUTH


# --- Who may receive the token ---------------------------------------------------

PUBLIC_PEER = "http://203.0.113.8:8770"


@pytest.mark.parametrize(
    ("url", "sent"),
    [
        ("http://localhost:8770/status", True),
        ("http://127.0.0.1:8770/status", True),
        ("http://[::1]:8770/status", True),
        (f"http://{TAILNET_PEER}:8770/heartbeat", True),
        ("http://[fd7a:115c:a1e0::1]:8770/heartbeat", True),
        ("http://192.168.1.5:8770/heartbeat", True),
        ("http://10.1.2.3:8770/heartbeat", True),
        ("http://172.16.1.5:8770/heartbeat", True),
        ("http://[::ffff:192.168.1.5]:8770/heartbeat", True),
        ("http://node1:8770/heartbeat", True),
        ("http://node1.tail1234.ts.net:8770/heartbeat", True),
        (f"https://{TAILNET_PEER}:8770/status", True),
        ("https://relay.example.com/status", True),  # named in the setting
        ("https://Relay.Example.com:443/status", True),
        ("http://relay.example.com/status", False),
        ("https://other.example.com/status", False),
        ("https://relay.example.com.evil.example/status", False),
        ("https://203.0.113.8/status", False),
        # Tailscale Funnel can publish anybody's ts.net name, over https only
        ("https://node1.other-tailnet.ts.net/status", False),
        (f"{PUBLIC_PEER}/heartbeat", False),
        ("http://[2001:db8::8]:8770/heartbeat", False),
        # The same address in IPv6: mapped, 6to4 and Teredo
        ("http://[::ffff:203.0.113.8]:8770/heartbeat", False),
        ("http://[2002:cb00:7108::1]:8770/heartbeat", False),
        ("http://[2001:0:cb00:7108::1]:8770/heartbeat", False),
        ("http://169.254.169.254/latest", False),  # Cloud providers answer here
        ("http://3405803784:8770/heartbeat", False),  # 203.0.113.8 as one number
        ("http://ssh5.gpu-host.example:8770/heartbeat", False),
        (f"http://{TAILNET_PEER}@203.0.113.8:8770/heartbeat", False),
        ("http://node1.ts.net.example.com:8770/heartbeat", False),
        ("http://203.0.113.8 node1.ts.net:8770/heartbeat", False),
        ("http://example.com%2fnode1.ts.net:8770/heartbeat", False),
        # Full-width and ideographic dots, which HTTP clients read as ordinary ones
        ("http://evil\u3002com:8770/heartbeat", False),
        ("http://evil\uff0ecom:8770/heartbeat", False),
        ("http://evil\uff61com:8770/heartbeat", False),
        ("http://evil.example\\@node1:8770/heartbeat", False),
        ("203.0.113.8:8770", False),
        ("", False),
    ],
)
def test_only_private_or_named_hosts_receive_the_token(monkeypatch, url, sent):
    monkeypatch.setenv(cluster_auth.HTTPS_HOSTS_ENV, "hub.example.com, relay.example.com")
    assert cluster_auth.cluster_auth_headers(url, TOKEN) == (AUTH if sent else {})
    orchestrator = SimpleNamespace(auth_token=TOKEN)
    assert HttpSessionMixin._auth_headers(orchestrator, url) == (AUTH if sent else {})


def test_no_public_host_is_named_by_default(monkeypatch):
    monkeypatch.delenv(cluster_auth.HTTPS_HOSTS_ENV, raising=False)
    assert cluster_auth.cluster_auth_headers("https://relay.example.com/status", TOKEN) == {}


def test_a_withheld_token_is_logged_once_and_not_shown(caplog):
    cluster_auth._warn_token_withheld.cache_clear()
    for path in ("a", "b"):
        assert cluster_auth.cluster_auth_headers(f"http://user:secret@203.0.113.8:8770/{path}", TOKEN) == {}
    (record,) = caplog.records
    assert "Not sending the cluster token to 203.0.113.8:8770" in record.message
    assert TOKEN not in caplog.text
    assert "secret" not in caplog.text


def test_no_token_means_no_header_and_no_warning(caplog):
    assert cluster_auth.cluster_auth_headers(PUBLIC_PEER) == {}
    assert cluster_auth.cluster_auth_headers("http://localhost:8770", "") == {}
    assert not caplog.records


def test_every_sender_names_the_address():
    """A header made without an address would skip the check above."""
    root = Path(cluster_auth.__file__).resolve().parents[2]
    handmade = re.compile(r"""_?auth_headers(_fn)?\(\)|Bearer \{(\w+\.)*(auth_)?token\}""")
    found = [
        f"{path.relative_to(root)}:{number}"
        for folder in ("app", "scripts")
        for path in (root / folder).rglob("*.py")
        if path != Path(cluster_auth.__file__).resolve()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if handmade.search(line)
    ]
    assert found == []


@pytest.mark.asyncio
async def test_the_shared_session_carries_no_token():
    orchestrator = type("Orchestrator", (HttpSessionMixin,), {"__init__": lambda self: None})()
    orchestrator.auth_token = TOKEN
    async with orchestrator.http_session as session:
        assert "Authorization" not in session.headers


@pytest.mark.asyncio
async def test_a_callers_token_is_not_passed_on_to_a_public_address():
    sent = {}

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def request(self, method, url, data, headers):
            sent[url] = headers
            raise ConnectionError("made-up peer")

    private = f"http://{TAILNET_PEER}:8770/x"
    public = f"{PUBLIC_PEER}/x"
    orchestrator = MagicMock(leader_id="leader")
    orchestrator._urls_for_peer.return_value = [public, private]
    headers = {**AUTH, "X-RingRift-Auth": TOKEN, "Content-Type": "application/json"}
    with patch("scripts.p2p.mixins.http_session_mixin.get_client_session", return_value=Session()):
        await HttpSessionMixin._proxy_to_leader(orchestrator, req("GET", "/x", TAILNET_PEER, headers))
    assert sent == {public: {"Content-Type": "application/json"}, private: headers}


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [AUTH, {"X-RingRift-Auth": TOKEN}, {}])
async def test_a_request_with_a_token_goes_to_the_private_address_first(headers):
    """The public one gets no token, and its 401 would end the search."""
    private = f"http://{TAILNET_PEER}:8770/x"
    public = f"{PUBLIC_PEER}/x"
    asked = []

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def request(self, method, url, data, headers):
            asked.append(url)
            answer = MagicMock(status=200 if url == private else 401, headers={})
            answer.read = AsyncMock(return_value=b"")
            answer.__aenter__ = AsyncMock(return_value=answer)
            answer.__aexit__ = AsyncMock(return_value=False)
            return answer

    orchestrator = MagicMock(leader_id="leader", node_id="n")
    orchestrator._urls_for_peer.return_value = [public, private]
    with patch("scripts.p2p.mixins.http_session_mixin.get_client_session", return_value=Session()):
        response = await HttpSessionMixin._proxy_to_leader(
            orchestrator, req("GET", "/x", TAILNET_PEER, headers)
        )
    assert asked == ([private] if headers else [public])
    assert response.status == (200 if headers else 401)


def test_node_registration_withholds_the_token_from_a_public_coordinator(monkeypatch):
    from scripts import node_resilience

    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)
    private = f"http://{TAILNET_PEER}:8770"
    node = node_resilience.NodeResilience(
        node_resilience.NodeConfig(
            node_id="n", coordinator_url=f"{PUBLIC_PEER},{private}", ai_service_dir=".", num_gpus=0
        )
    )
    monkeypatch.setattr(node, "get_public_ip", lambda: None)
    monkeypatch.setattr(node, "get_tailscale_ip", lambda: TAILNET_PEER)
    monkeypatch.setattr(node, "_get_ssh_port", lambda: 22)
    sent = {}

    def urlopen(request, timeout):
        sent[request.full_url] = request.get_header("Authorization")
        raise ConnectionError("made-up coordinator")

    monkeypatch.setattr(node_resilience.urllib.request, "urlopen", urlopen)
    assert not node.register_with_coordinator()
    assert sent == {f"{PUBLIC_PEER}/register": None, f"{private}/register": AUTH["Authorization"]}


# --- Where it listens ------------------------------------------------------------


def _tailscale(ipv4: str = "", ipv6: str = ""):
    return patch.object(NetworkUtils, "get_local_tailscale_ips", return_value=(ipv4, ipv6))


def test_default_is_loopback_and_tailscale_only():
    with _tailscale("100.64.1.1", "fd7a:115c:a1e0::1"):
        assert resolve_bind_hosts("auto") == ["127.0.0.1", "100.64.1.1", "fd7a:115c:a1e0::1"]


def test_default_refuses_to_start_without_tailscale():
    with _tailscale(), pytest.raises(ValueError, match="no Tailscale address"):
        resolve_bind_hosts("auto")


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.5", INTERNET, "example.com"])
def test_addresses_outside_tailscale_need_the_override(host, monkeypatch):
    with pytest.raises(ValueError, match="outside Tailscale"):
        resolve_bind_hosts(host)
    monkeypatch.setenv(ALLOW_PUBLIC_BIND_ENV, "1")
    assert resolve_bind_hosts(host)


def test_explicit_private_addresses():
    assert resolve_bind_hosts("127.0.0.1") == ["127.0.0.1"]
    assert resolve_bind_hosts("localhost") == ["127.0.0.1"]
    assert resolve_bind_hosts("100.64.1.1") == ["127.0.0.1", "100.64.1.1"]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.asyncio
async def test_real_socket_is_loopback_only_and_survives_restart():
    """An address that cannot be bound (userspace Tailscale) is skipped."""
    orchestrator = _Orchestrator(bind_hosts=["127.0.0.1", "192.0.2.1"], port=_free_port())
    orchestrator._http_app = web.Application()
    orchestrator._http_restart_count = 0
    import asyncio

    orchestrator._http_restart_lock = asyncio.Lock()
    orchestrator._http_runner = web.AppRunner(orchestrator._http_app)
    await orchestrator._http_runner.setup()
    try:
        await orchestrator._bind_http_sites(orchestrator._http_runner)
        assert {a[0] for a in orchestrator._http_runner.addresses} == {"127.0.0.1"}
        assert await orchestrator.restart_http_server()
        assert {a[0] for a in orchestrator._http_runner.addresses} == {"127.0.0.1"}
    finally:
        await orchestrator._http_runner.cleanup()


# --- Other ways in, and other ways to lose the token ------------------------------


def test_raft_requires_the_token():
    """PySyncObj unpickles network data unless a password is set."""
    with pytest.raises(ValueError, match="no cluster auth token"):
        cluster_auth.require_cluster_auth_token()


@pytest.mark.parametrize("module", ["app/p2p/raft_state.py", "scripts/p2p/consensus_mixin.py"])
def test_every_raft_config_sets_a_password(module):
    import ast
    from pathlib import Path

    tree = ast.parse((Path(__file__).parents[3] / module).read_text())
    configs = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "").endswith("SyncObjConf")
    ]
    assert configs
    for call in configs:
        assert "password" in {k.arg for k in call.keywords}, f"{module}:{call.lineno}"


def test_udp_discovery_never_sends_the_token_outside_tailscale():
    from scripts.p2p import loop_registry

    orchestrator = MagicMock()
    manager = SimpleNamespace(register=MagicMock())
    loop_registry._register_udp_discovery(orchestrator, manager, [])
    add_peer = manager.register.call_args[0][0]._add_peer
    with patch.object(loop_registry, "safe_create_task") as create_task:
        for address in (
            "192.168.1.66:8770",
            "node.tail1234.ts.net:8770",
            "evil.example/x.ts.net:8770",
            "evil.example#.ts.net:8770",
            "evil.example?.ts.net:8770",
            "100.64.1.9@evil.example:8770",
            "evil.example:80/.ts.net:8770",
            "[100.64.1.9].evil.example:8770",
        ):
            add_peer(address)
            create_task.assert_not_called()
        add_peer("100.64.1.9:8770")
        create_task.assert_called_once()


@pytest.mark.parametrize("char", list("/#?@: \n\\"))
def test_tailscale_names_cannot_carry_url_syntax(char):
    assert NetworkUtils.is_tailscale_host("node.tail1234.ts.net")
    assert not NetworkUtils.is_tailscale_host(f"evil.example{char}x.ts.net")


def test_remote_commands_do_not_contain_the_token(monkeypatch):
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)
    assert TOKEN not in cluster_auth.remote_curl_command("http://x/")
    assert TOKEN not in cluster_auth.remote_aria2_command("", "http://x/", "/tmp", "f")


def test_remote_commands_do_not_read_the_token_for_a_public_address():
    private = f"http://{TAILNET_PEER}/f"
    public = f"{PUBLIC_PEER}/f"
    assert "RR_TOKEN" in cluster_auth.remote_curl_command(private, url=private)
    assert cluster_auth.remote_curl_command(public, url=public) == f"curl {public}\n"
    assert "RR_TOKEN" in cluster_auth.remote_aria2_command("", private, "/data", "f")
    for urls in (public, [private, public]):
        command = cluster_auth.remote_aria2_command("", urls, "/data", "f")
        assert "RR_TOKEN" not in command
        assert public in command


def test_remote_curl_sends_the_nodes_own_token(tmp_path, monkeypatch):
    """Run the generated command in a real shell, with a body on stdin."""
    import http.server
    import shutil
    import subprocess
    import threading

    if not shutil.which("curl"):
        pytest.skip("curl not installed")
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            seen.append((body, self.headers.get("Authorization")))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n")
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_FILE_ENV, str(token_file))
    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        command = cluster_auth.remote_curl_command(
            f"-s -X POST -d @- http://127.0.0.1:{server.server_port}/"
        )
        subprocess.run(["/bin/sh", "-c", command], input=b"body", check=True, timeout=20)
    finally:
        server.shutdown()
    assert seen == [(b"body", f"Bearer {TOKEN}")]


def test_remote_aria2_passes_values_unchanged_and_runs_nothing(tmp_path):
    """A stub aria2c records its input; hostile names must stay plain text."""
    import subprocess

    stub = tmp_path / "bin" / "aria2c"
    stub.parent.mkdir()
    stub.write_text(f'#!/bin/sh\ncat > "{tmp_path}/input"\n')
    stub.chmod(0o755)
    name = "x$(touch pwned)`touch pwned`'$RR_TOKEN\".db"
    command = cluster_auth.remote_aria2_command("--split=16", f"http://h/{name}", "/data dir", name)
    subprocess.run(
        ["/bin/sh", "-c", command], check=True, timeout=20, cwd=tmp_path,
        env={"PATH": f"{stub.parent}:/usr/bin:/bin", cluster_auth.AUTH_TOKEN_ENV: TOKEN},
    )
    assert (tmp_path / "input").read_text().splitlines() == [
        f"http://h/{name}",
        "  dir=/data dir",
        f"  out={name}",
        f"  header=Authorization: Bearer {TOKEN}",
    ]
    assert not (tmp_path / "pwned").exists()


def test_remote_aria2_rejects_extra_lines():
    with pytest.raises(ValueError, match="control character"):
        cluster_auth.remote_aria2_command("", "http://h/f", "/data", "f\n  on-download-complete=/bin/sh")


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["a'b.db", "$(id).db", "a b.db", "-o.db", "a\nb.db", "a.db\n"])
async def test_push_sync_refuses_unsafe_file_names_before_any_transfer(name, tmp_path):
    from app.coordination.sync_push_mixin import _SAFE_FILE_NAME, SyncPushMixin

    assert _SAFE_FILE_NAME.fullmatch("canonical_hex8_2p.db")
    mixin = MagicMock()
    with patch("subprocess.run") as run, patch("asyncio.create_subprocess_exec") as execute:
        result = await SyncPushMixin.broadcast_sync_to_target(
            mixin, tmp_path / name, {"node_id": "n1", "host": "100.64.1.9"}
        )
    assert result["success"] is False
    assert "Unsafe file name" in result["error"]
    assert mixin.mock_calls == []
    run.assert_not_called()
    execute.assert_not_called()
