"""The data server must stay closed to strangers, and its clients must still get in.

Everything here runs over real sockets, and the downloads use the real aria2c.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import http.client
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.config import cluster_auth
from app.distributed import aria2_transport, torrent_generator
from app.distributed.aria2_transport import Aria2Config, Aria2Transport
from app.distributed.sync_coordinator import SyncCoordinator
from scripts import aria2_data_sync, distribute_models_aria2

TOKEN = "test-cluster-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOOPBACK = "127.0.0.1"
SECRET = b"not for serving"

needs_aria2 = pytest.mark.skipif(not shutil.which("aria2c"), reason="aria2c is not installed")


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
    with patch("app.config.cluster_listener.get_local_tailscale_ips", return_value=("", "")) as ips:
        yield ips


@pytest.fixture
def data(tmp_path, monkeypatch):
    """A data folder with one file of each kind, and files that must not leave it."""
    root = tmp_path / "ai-service"
    folders = {
        name: root / path
        for name, path in {
            "games": "data/games",
            "selfplay": "data/selfplay",
            "models": "models",
            "training": "data/training",
            "torrents": "data/torrents",
            "config": "config",
        }.items()
    }
    for folder in folders.values():
        folder.mkdir(parents=True)
    files = {
        "games/a.db": folders["games"] / "a.db",
        "games/s.db": folders["selfplay"] / "s.db",
        "models/m.pth": folders["models"] / "m.pth",
        "training/t.npz": folders["training"] / "t.npz",
        "torrents/t.torrent": folders["torrents"] / "t.torrent",
        "elo/unified_elo.db": root / "data" / "unified_elo.db",
    }
    for name, path in files.items():
        path.write_bytes(f"contents of {name}".encode())
    for secret in (
        tmp_path / "outside.db",
        root / ".env.local",
        folders["config"] / "hosts.yaml",
        root / "data" / "private.db",
    ):
        secret.write_bytes(SECRET)

    monkeypatch.setattr(aria2_data_sync, "ROOT", root)
    monkeypatch.setattr(aria2_data_sync, "GAMES_DIRS", [folders["games"], folders["selfplay"]])
    monkeypatch.setattr(aria2_data_sync, "MODELS_DIR", folders["models"])
    monkeypatch.setattr(aria2_data_sync, "TRAINING_DIR", folders["training"])
    monkeypatch.setattr(aria2_data_sync, "TORRENT_DIR", folders["torrents"])
    monkeypatch.setattr(aria2_data_sync, "ELO_DB_PATHS", [files["elo/unified_elo.db"]])
    return SimpleNamespace(root=root, outside=tmp_path / "outside.db", files=files, **folders)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind((LOOPBACK, 0))
        return sock.getsockname()[1]


def _accepts(port: int, host: str = LOOPBACK) -> bool:
    try:
        socket.create_connection((host, port), timeout=1).close()
    except OSError:
        return False
    return True


def _wait_until_up(port: int, seconds: float = 20) -> None:
    deadline = time.monotonic() + seconds
    while not _accepts(port):
        assert time.monotonic() < deadline, "the data server did not start"
        time.sleep(0.05)


@pytest.fixture
def server(data):
    """The real data server, started the way the ``serve`` command starts it."""
    port = _free_port()
    threading.Thread(target=aria2_data_sync.run_data_server, args=(port,), daemon=True).start()
    _wait_until_up(port)
    return SimpleNamespace(port=port, url=f"http://{LOOPBACK}:{port}", data=data)


def _request(port, path, headers=None, method="GET"):
    """Send the path exactly as given; urllib would tidy it up."""
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=5)
    try:
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def _make_game_databases(server) -> None:
    """Replace the made-up contents, as a client stores nothing else under the name of a database."""
    for name in ("games/a.db", "games/s.db"):
        server.data.files[name].unlink()
        with contextlib.closing(sqlite3.connect(server.data.files[name])) as conn:
            conn.execute("CREATE TABLE games (game_id TEXT)")


# --- Who gets in ---------------------------------------------------------------

ROUTES = [
    "/inventory.json",
    "/torrents.json",
    "/games/a.db",
    "/checksum/games/a.db",
    "/unified_elo.db",
    "/",
    "/health/",
    "/health?x=1",
]
BAD_HEADERS = {
    "none": {},
    "wrong": {"Authorization": "Bearer wrong"},
    "empty": {"Authorization": "Bearer "},
    "wrong scheme": {"Authorization": f"Basic {TOKEN}"},
    "not ascii": {"Authorization": "Bearer t\xe9st"},
    "claims to be local": {"X-Forwarded-For": LOOPBACK},
}


@pytest.mark.parametrize("path", ROUTES)
def test_refuses_without_the_token(server, token, path):
    for name, headers in BAD_HEADERS.items():
        assert _request(server.port, path, headers)[0] == 401, name


@pytest.mark.parametrize("path", ROUTES)
def test_refuses_everything_if_no_token_is_configured(server, path):
    for headers in ({}, AUTH, {"Authorization": "Bearer "}):
        assert _request(server.port, path, headers)[0] == 401


@pytest.mark.parametrize("method", ["HEAD", "POST", "PUT", "DELETE"])
def test_other_methods_need_the_token_too(server, token, method):
    for path in ("/health", "/games/a.db", "/config/hosts.yaml"):
        assert _request(server.port, path, method=method)[0] == 401
        assert _request(server.port, path, AUTH, method)[0] == 501


def test_only_the_plain_health_check_is_open(server):
    status, body = _request(server.port, "/health")
    assert (status, json.loads(body)) == (200, {"status": "ok"})
    for path in ("/health/", "/health?x=1", "/%68ealth", "/games/../health"):
        assert _request(server.port, path)[0] == 401, path


def test_a_silent_client_does_not_block_others(server):
    with socket.create_connection((LOOPBACK, server.port)):
        assert _request(server.port, "/health")[0] == 200


# --- What it serves ------------------------------------------------------------


def test_serves_every_category(server, token):
    for name in server.data.files:
        assert _request(server.port, f"/{name}")[0] == 401
        assert _request(server.port, f"/{name}", AUTH) == (200, f"contents of {name}".encode())
    assert _request(server.port, "/unified_elo.db", AUTH)[1] == b"contents of elo/unified_elo.db"

    inventory = json.loads(_request(server.port, "/inventory.json", AUTH)[1])
    assert set(inventory["files"]) == set(server.data.files) - {"torrents/t.torrent"}
    torrents = json.loads(_request(server.port, "/torrents.json", AUTH)[1])
    assert [t["torrent_file"] for t in torrents["torrents"]] == ["/torrents/t.torrent"]

    digest = hashlib.sha256(b"contents of games/a.db").hexdigest()
    for path in ("/checksum/games/a.db", "/checksum/a.db"):
        assert json.loads(_request(server.port, path, AUTH)[1])["checksum"] == digest


def test_serves_names_that_need_encoding(server, token):
    (server.data.games / "b c%2e.db").write_bytes(b"odd")
    assert _request(server.port, "/games/b%20c%252e.db", AUTH) == (200, b"odd")


def _escapes(data) -> dict[str, str]:
    absolute = str(data.outside)
    encoded = absolute.replace("/", "%2F")
    up = "../" * 12
    return {
        "absolute": f"/games/{absolute}",
        "absolute encoded": f"/games/{encoded}",
        "dots": f"/games/{up}{absolute[1:]}",
        "dots encoded": f"/games/{up.replace('.', '%2e')}{absolute[1:]}",
        "all encoded": f"/games/{up.replace('.', '%2E').replace('/', '%2F')}{encoded[3:]}",
        "sibling folder": "/games/../private.db",
        "sibling with the same start": "/games/../games-old/x.db",
        "models": f"/models/{absolute}",
        "training": f"/training/{absolute}",
        "torrents": f"/torrents/{absolute}",
        "elo": f"/elo/{absolute}",
        "elo sibling": "/elo/private.db",
        "checksum": f"/checksum/games/{absolute}",
        "checksum, no category": f"/checksum/{absolute}",
        "checksum dots": "/checksum/training/../private.db",
        "checksum elo sibling": "/checksum/elo/private.db",
        "no category: config": "/config/hosts.yaml",
        "no category: dotfile": "/.env.local",
        "no category: data": "/data/private.db",
        "listing": "/",
        "category listing": "/games/",
        "NUL byte": "/games/a.db%00",
        "long name": "/games/" + "a" * 5000,
    }


@pytest.mark.parametrize("case", _escapes(SimpleNamespace(outside="/x")))
def test_nothing_outside_the_data_folders(server, token, case):
    old = server.data.root / "data" / "games-old"
    old.mkdir()
    (old / "x.db").write_bytes(SECRET)
    path = _escapes(server.data)[case]
    assert _request(server.port, path)[0] == 401  # The same answer whether it exists or not
    status, body = _request(server.port, path, AUTH)
    assert status == 404
    assert SECRET not in body


def test_links_out_of_the_folder_are_neither_served_nor_listed(server, token):
    data = server.data
    (data.games / "link.db").symlink_to(data.outside)
    (data.games / "folder").symlink_to(data.outside.parent)
    (data.training / "link.npz").symlink_to(data.outside)
    (data.torrents / "link.torrent").symlink_to(data.outside)
    (data.games / "loop.db").symlink_to(data.games / "loop.db")
    (data.games / "inside.db").symlink_to(data.selfplay / "s.db")

    for path in (
        "games/link.db",
        "games/folder/outside.db",
        "training/link.npz",
        "torrents/link.torrent",
        "games/loop.db",
    ):
        assert _request(server.port, f"/{path}", AUTH)[0] == 404, path
        assert _request(server.port, f"/checksum/{path}", AUTH)[0] == 404, path
    # A link between two folders of the same category still works
    assert _request(server.port, "/games/inside.db", AUTH)[1] == b"contents of games/s.db"

    listed = json.loads(_request(server.port, "/inventory.json", AUTH)[1])["files"]
    assert "games/inside.db" in listed
    assert not {"games/link.db", "training/link.npz"} & set(listed)
    assert b"link" not in _request(server.port, "/torrents.json", AUTH)[1].split(b'"note"')[0]


def test_only_regular_files(server, token):
    os.mkfifo(server.data.games / "pipe.db")
    (server.data.games / "dir.db").mkdir()
    for name in ("pipe.db", "dir.db"):
        assert _request(server.port, f"/games/{name}")[0] == 401
        assert _request(server.port, f"/games/{name}", AUTH)[0] == 404


def test_an_error_reply_does_not_repeat_the_name(server, token):
    """The name is decoded, so repeating it would let it add headers."""
    connection = http.client.HTTPConnection(LOOPBACK, server.port, timeout=5)
    connection.request("GET", "/games/x%0d%0aX-Added:%20yes", headers=AUTH)
    response = connection.getresponse()
    assert response.status == 404
    assert "X-Added" not in response.headers
    assert b"X-Added" not in response.read()
    connection.close()


# --- Where it listens ----------------------------------------------------------


def test_listens_on_loopback_and_tailscale_only(data, tailscale):
    """Look at the addresses it binds. Only loopback is opened for real."""
    tailscale.return_value = ("100.64.1.1", "fd7a:115c:a1e0::1")
    port = _free_port()
    asked = []

    class RecordingSocket(socket.socket):
        def bind(self, address):
            if address[1] == port:
                asked.append(address[0])
                if address[0] != LOOPBACK:
                    raise OSError("not in this test")
            super().bind(address)

    with patch("socket.socket", RecordingSocket):
        threading.Thread(target=aria2_data_sync.run_data_server, args=(port,), daemon=True).start()
        deadline = time.monotonic() + 5
        while len(asked) < 3 and time.monotonic() < deadline:
            time.sleep(0.05)
    assert asked == [LOOPBACK, "100.64.1.1", "fd7a:115c:a1e0::1"]


def test_not_reachable_on_other_addresses(server):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.0.2.1", 9))  # Sends nothing; finds our own address
        except OSError:
            pytest.skip("no network")
        address = sock.getsockname()[0]
    if address.startswith("127."):
        pytest.skip("no network")
    assert _accepts(server.port)
    assert not _accepts(server.port, address)


# --- The clients ---------------------------------------------------------------


@contextlib.contextmanager
def _recorded_commands():
    """Record every process started, so tests can look for the token in it."""
    commands = []
    real_popen = subprocess.Popen.__init__

    def popen(self, args, *rest, **kwargs):
        commands.append(args)
        real_popen(self, args, *rest, **kwargs)

    with patch.object(subprocess.Popen, "__init__", popen):  # asyncio uses it too
        yield commands


@needs_aria2
@pytest.mark.asyncio
async def test_aria2_transport_gets_in_without_showing_the_token(server, token, tmp_path, caplog):
    caplog.set_level("DEBUG")
    big = os.urandom(5_000_000)  # Large enough for aria2c to ask for parts
    (server.data.models / "big.pth").write_bytes(big)
    _make_game_databases(server)
    transport = Aria2Transport(
        Aria2Config(data_server_port=server.port, enable_bittorrent=False, timeout=20, max_tries=1)
    )
    out = tmp_path / "out"
    try:
        with patch.object(aria2_transport, "data_server_headers", return_value={}):
            ok, _, _ = await transport.download_file([f"{server.url}/models/big.pth"], out, "no.pth")
            assert not ok  # The token is what lets it in
        with _recorded_commands() as commands:
            result = await transport.sync_games([server.url], out)
            assert (result.files_synced, result.errors) == (2, [])
            ok, size, error = await transport.download_file(
                [f"{server.url}/models/big.pth"], out, "copy.pth", hashlib.sha256(big).hexdigest()
            )
            assert (ok, size, error) == (True, len(big), "")
            ok, _, error = await transport.download_with_range(
                f"{server.url}/training/t.npz", out / "t.npz", resume=False
            )
            assert ok, error
    finally:
        await transport.close()
    received = out / "games" / f"{LOOPBACK}_{server.port}" / "a.db"
    assert received.read_bytes() == server.data.files["games/a.db"].read_bytes()
    assert len(commands) == 3
    assert TOKEN not in str(commands)
    assert TOKEN not in caplog.text


@pytest.mark.parametrize(
    ("urls", "sent"),
    [
        (["http://node1:8766/games/a.db"], True),
        (["http://100.64.1.1:8766/a", "http://node2:8766/a"], True),
        (["http://named:9000/a"], True),
        (["https://bucket.s3.amazonaws.com/a"], False),
        (["http://node1:8766/a", "https://bucket.s3.amazonaws.com/a"], False),
        (["http://8.8.8.8:8766/a"], False),
        (["http://[fd7a:115c:a1e0::1]:8766/a"], True),
        (["http://node1.example.ts.net:8766/a"], True),
        (["http://ssh5.gpu-host.example:8766/a"], False),
        (["http://node1:8766/a", "http://ssh5.gpu-host.example:8766/a"], False),
        (["http://134744072:8766/a"], False),
        (["http://0x8080808:8766/a"], False),
        (["http://node1:notaport/a"], False),
    ],
)
def test_the_token_only_goes_to_data_servers(token, urls, sent):
    transport = Aria2Transport()
    transport._data_servers.add(("http", "named", 9000))
    assert transport._auth_headers(*urls) == (AUTH if sent else {})


def test_aria2_input_cannot_gain_options():
    for bad in ("a\n  on-download-complete=/bin/sh", "a\tb", "a\0"):
        with pytest.raises(ValueError):
            aria2_transport.aria2_input_entry([bad], "x")
        with pytest.raises(ValueError):
            aria2_transport.aria2_input_entry(["http://h/x"], bad)


@needs_aria2
def test_script_commands_get_in_without_showing_the_token(server, token, tmp_path, monkeypatch):
    real_inventory = aria2_data_sync.build_local_inventory
    client = threading.get_ident()

    def inventory():
        """The server's threads list its files. This thread plays a node with none."""
        if threading.get_ident() == client:
            return aria2_data_sync.NodeDataInventory(url="local")
        return real_inventory()

    _make_game_databases(server)
    other = tmp_path / "other"
    monkeypatch.setattr(aria2_data_sync, "build_local_inventory", inventory)
    monkeypatch.setattr(aria2_data_sync, "ROOT", other)
    with _recorded_commands() as commands:
        aria2_data_sync.cluster_sync([server.url])
        ok, message = aria2_data_sync.download_with_aria2(
            "elo/unified_elo.db", [f"{server.url}/elo/unified_elo.db"], other
        )
    assert ok, message
    got = {
        str(p.relative_to(other)): p.read_bytes()
        for p in other.rglob("*")
        if p.is_file() and not p.name.endswith(".db-lock")  # Left by the comparison, and empty
    }
    received = f"data/games/synced/{LOOPBACK}_{server.port}"  # Where no database of this node can be
    assert got == {
        {"games/a.db": f"{received}/a.db", "games/s.db": f"{received}/s.db"}.get(name, name): path.read_bytes()
        for name, path in server.data.files.items()
        if name != "torrents/t.torrent"
    }
    assert commands
    assert TOKEN not in str(commands)


def test_script_ignores_paths_that_would_leave_the_node(token):
    """A node's inventory must not choose where the token goes or where files land."""
    entry = {"name": "claimed.db", "category": "elo"}
    paths = [
        "games/a.db",
        "games/m.pth",
        "training/x.db",
        "http://elsewhere/x.db",
        "//elsewhere/x.db",
        "/etc/x.db",
        "../x.db",
        "games/../../x.db",
        "games/a\nb.db",
        "games/",
        "games/..",
        "games/sub/x.db",
        "scripts/x.db",
        "models/x.py",
    ]
    reply = MagicMock()
    reply.__enter__.return_value.read.return_value = json.dumps(
        {"files": dict.fromkeys(paths, entry)}
    ).encode()
    with patch.object(aria2_data_sync, "urlopen", return_value=reply):
        inventory = aria2_data_sync.check_data_node("http://node:8766/")
    files = aria2_data_sync.aggregate_sources({"http://node:8766/": inventory})
    assert {source for f in files.values() for source in f.sources} == {
        "http://node:8766/games/a.db"
    }
    assert [(f.name, f.category) for f in files.values()] == [("a.db", "games")]


def test_model_distribution_uses_the_token_of_the_instance(token):
    urls = ["http://100.64.1.1:8766/models/m.pth", "http://100.64.1.2:8766/models/m.pth"]
    with patch.object(distribute_models_aria2.subprocess, "run") as run:
        run.return_value = SimpleNamespace(stdout="Downloaded", stderr="")
        distribute_models_aria2.distribute_model_to_instance("/x/m.pth", urls, "host", 22, "name")
    command = run.call_args[0][0][-1]
    assert TOKEN not in command
    assert "header=Authorization: Bearer" in command
    assert "\t".join(urls) in command
    check = subprocess.run(["bash", "-n"], input=command, text=True, capture_output=True)
    assert check.returncode == 0, check.stderr


def test_model_distribution_uses_private_addresses_only():
    nodes = [("a", "u", "203.0.113.7", "100.64.1.1"), ("b", "u", "203.0.113.8", "")]
    instance = {"name": "i", "host": "h", "port": 22}
    with (
        patch.object(distribute_models_aria2, "get_vast_instances", return_value=[instance]),
        patch.object(distribute_models_aria2, "distribute_model_to_instance") as send,
    ):
        send.return_value = ("i", True, "Downloaded")
        with patch.object(distribute_models_aria2, "SOURCE_NODES", nodes):
            distribute_models_aria2.distribute_models(["/x/m.pth"])
        assert send.call_args[0][1] == ["http://100.64.1.1:8766/models/m.pth"]
        send.reset_mock()
        with patch.object(distribute_models_aria2, "SOURCE_NODES", nodes[1:]):
            distribute_models_aria2.distribute_models(["/x/m.pth"])
        send.assert_not_called()


@pytest.mark.asyncio
async def test_database_sync_sends_the_token(token):
    from app.coordination.database_sync_manager import DatabaseSyncManager, SyncNodeInfo

    seen = []

    async def answer(reader, writer):
        seen.append(await reader.readuntil(b"\r\n\r\n"))
        writer.write(b"HTTP/1.0 404 Not Found\r\n\r\n")
        await writer.drain()
        writer.close()

    listener = await asyncio.start_server(answer, LOOPBACK, 0)
    port = listener.sockets[0].getsockname()[1]
    node = SyncNodeInfo(name="n", http_url=f"http://{LOOPBACK}:{port}")
    async with listener:
        assert not await DatabaseSyncManager._sync_via_http(SimpleNamespace(db_type="elo"), node)
    assert f"Authorization: Bearer {TOKEN}".encode() in seen[0]

    public = SyncNodeInfo(name="n", http_url="http://8.8.8.8:8766")
    with patch("aiohttp.ClientSession.get", side_effect=OSError) as get:
        assert not await DatabaseSyncManager._sync_via_http(SimpleNamespace(db_type="elo"), public)
    assert get.call_args.kwargs["headers"] == {}


def test_torrents_do_not_point_at_data_servers(tmp_path):
    file = tmp_path / "f.npz"
    file.write_bytes(b"x" * 100)
    s3 = "https://bucket.s3.amazonaws.com/f.npz"
    generator = torrent_generator.TorrentGenerator(torrents_dir=tmp_path / "torrents")
    info = generator.create_torrent_info(
        file, web_seeds=["http://100.64.1.1:8766/training/f.npz", s3]
    )
    assert info.web_seeds == [s3]
    torrent = Path(info.torrent_path).read_bytes()
    assert s3.encode() in torrent
    assert b"100.64.1.1" not in torrent


# --- Started by the coordinator ------------------------------------------------


@pytest.mark.asyncio
async def test_coordinator_hands_its_token_to_the_server(monkeypatch):
    """The coordinator may know the token from its command line only."""
    monkeypatch.setattr(cluster_auth, "_process_token", TOKEN)
    port = _free_port()
    coordinator = SyncCoordinator.__new__(SyncCoordinator)
    with _recorded_commands() as commands:
        assert await coordinator.start_data_server(port)
    try:
        await asyncio.to_thread(_wait_until_up, port, 60)
        assert (await asyncio.to_thread(_request, port, "/torrents.json", AUTH))[0] == 200
        assert (await asyncio.to_thread(_request, port, "/torrents.json"))[0] == 401
        assert commands[0][0] == sys.executable
        assert TOKEN not in str(commands)
    finally:
        await coordinator.stop_data_server()
