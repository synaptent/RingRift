"""The Elo coordinator, the model server and the Vast data server must stay closed to strangers.

Everything here runs over real sockets, and the downloads use the real aria2c.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.config import cluster_auth
from app.config.ports import DATA_SERVER_PORT
from app.distributed import circuit_breaker
from app.sync import cluster_hosts
from app.tournament.model_culling import ModelCullingController
from scripts import elo_db_sync, p2p_model_distribution, vast_p2p_setup
from tests.unit.distributed.test_data_server import (
    AUTH,
    BAD_HEADERS,
    LOOPBACK,
    TOKEN,
    _accepts,
    _free_port,
    _recorded_commands,
    _request,
    _wait_until_up,
    needs_aria2,
)

AI_SERVICE = Path(__file__).resolve().parents[3]
MATCH = {
    "participant_a": "a",
    "participant_b": "b",
    "board_type": "square8",
    "num_players": 2,
    "winner": "a",
    "game_length": 40,
    "duration_sec": 1.0,
    "timestamp": 1000.0,
    "tournament_id": None,
    "metadata": None,
    "worker": None,
}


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


def _elo_db(path: Path, *game_ids: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE match_history (participant_a, participant_b, board_type, num_players,"
            " winner, game_length, duration_sec, timestamp, tournament_id, game_id, metadata,"
            " worker, harness_type)"
        )
        conn.execute(
            "CREATE TABLE elo_ratings (participant_id, board_type, num_players, rating,"
            " games_played, wins, losses, draws, last_update, archived_at,"
            " PRIMARY KEY (participant_id, board_type, num_players))"
        )
    conn.close()
    elo_db_sync.merge_matches_into_db(path, [{**MATCH, "game_id": g} for g in game_ids])
    return path


def _games(path: Path) -> list[str]:
    conn = sqlite3.connect(path)
    try:
        return [row[0] for row in conn.execute("SELECT game_id FROM match_history ORDER BY 1")]
    finally:
        conn.close()


@pytest.fixture
def elo_db(tmp_path):
    return _elo_db(tmp_path / "coordinator" / "unified_elo.db", "first")


@pytest.fixture
def models_dir(tmp_path):
    folder = tmp_path / "models"
    (folder / ".torrents").mkdir(parents=True)
    (folder / "one.pth").write_bytes(b"model one")
    (folder / "two b%.pth").write_bytes(os.urandom(3_000_000))
    (folder / ".torrents" / "models.torrent").write_bytes(b"not a torrent")
    return folder


@pytest.fixture
def start(elo_db, models_dir, monkeypatch):
    """Start either server the way its command does, and return its thread."""
    monkeypatch.setattr(elo_db_sync.SyncHandler, "db_path", elo_db)
    monkeypatch.chdir(models_dir)  # The old model server changed the folder of the whole process

    def run(name: str, port: int) -> threading.Thread:
        target, args = {
            "elo": (elo_db_sync.run_coordinator, (port, elo_db)),
            "models": (p2p_model_distribution.serve_models, (models_dir, port)),
        }[name]
        thread = threading.Thread(target=target, args=args, daemon=True)
        thread.start()
        return thread

    return run


@pytest.fixture
def server(start):
    def run(name: str) -> int:
        port = _free_port()
        start(name, port)
        _wait_until_up(port)
        return port

    return run


# --- Who gets in ---------------------------------------------------------------

ROUTES = [
    ("elo", "GET", "/db"),
    ("elo", "GET", "/status"),
    ("elo", "GET", "/metrics"),
    ("elo", "POST", "/sync"),
    ("models", "GET", "/"),
    ("models", "GET", "/one.pth"),
    ("models", "HEAD", "/one.pth"),
    ("models", "GET", "/.torrents/models.torrent"),
]


def _send(port: int, method: str, path: str, headers: dict) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=5)
    body = json.dumps([{**MATCH, "game_id": "sent"}]) if method == "POST" else None
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


@pytest.mark.parametrize(("name", "method", "path"), ROUTES)
def test_refuses_without_the_token(server, token, elo_db, name, method, path):
    port = server(name)
    for case, headers in BAD_HEADERS.items():
        assert _send(port, method, path, headers)[0] == 401, case
    assert _games(elo_db) == ["first"]
    assert _send(port, method, path, AUTH)[0] == 200
    if method == "POST":
        assert _games(elo_db) == ["first", "sent"]


@pytest.mark.parametrize(("name", "method", "path"), ROUTES)
def test_refuses_everything_if_no_token_is_configured(server, elo_db, name, method, path):
    port = server(name)
    for headers in ({}, AUTH, {"Authorization": "Bearer "}):
        assert _send(port, method, path, headers)[0] == 401
    assert _games(elo_db) == ["first"]


@pytest.mark.parametrize("name", ["elo", "models"])
def test_only_the_plain_health_check_is_open(server, name):
    port = server(name)
    status, body = _request(port, "/health")
    assert (status, list(json.loads(body))) == (200, ["status"])
    for path in ("/health/", "/health?x=1", "/%68ealth"):
        assert _request(port, path)[0] == 401, path
    for method in ("HEAD", "POST", "PUT", "DELETE"):
        assert _request(port, "/health", method=method)[0] == 401, method


def test_a_refused_client_gets_the_answer_and_not_a_broken_connection(server, token):
    """The answer comes before the body has arrived."""
    port = server("elo")
    body = b"x" * 500_000
    with socket.create_connection((LOOPBACK, port), timeout=5) as sock:
        sock.sendall(b"POST /sync HTTP/1.0\r\nContent-Length: %d\r\n\r\n" % len(body))
        time.sleep(0.2)
        sock.sendall(body)
        assert sock.makefile("rb").readline().split()[1] == b"401"


# --- Where they listen ---------------------------------------------------------


@pytest.mark.parametrize("name", ["elo", "models"])
def test_listens_on_loopback_and_tailscale_only(start, tailscale, name):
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
        start(name, port)
        deadline = time.monotonic() + 5
        while len(asked) < 3 and time.monotonic() < deadline:
            time.sleep(0.05)
    assert asked == [LOOPBACK, "100.64.1.1", "fd7a:115c:a1e0::1"]


@pytest.mark.parametrize("name", ["elo", "models"])
def test_not_reachable_on_other_addresses(server, name):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.0.2.1", 9))  # Sends nothing; finds our own address
        except OSError:
            pytest.skip("no network")
        address = sock.getsockname()[0]
    if address.startswith("127."):
        pytest.skip("no network")
    port = server(name)
    assert _accepts(port)
    assert not _accepts(port, address)


# --- The Elo clients -----------------------------------------------------------


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """A node with one match of its own."""
    monkeypatch.setattr(elo_db_sync, "SYNC_STATE_FILE", tmp_path / "state.json")
    return _elo_db(tmp_path / "worker" / "unified_elo.db", "mine")


def test_elo_clients_get_in(server, monkeypatch, elo_db, worker):
    port = server("elo")
    target = {"name": "n", "ip": LOOPBACK, "port": port}
    monkeypatch.setattr(elo_db_sync, "get_all_sync_targets", lambda: [target])

    # The token is what lets them in
    elo_db_sync.push_to_coordinator(LOOPBACK, worker, port)
    elo_db_sync.cluster_sync_push(worker)
    elo_db_sync.pull_from_coordinator(LOOPBACK, worker, port, use_aria2=False)
    assert (_games(elo_db), _games(worker)) == (["first"], ["mine"])
    assert not elo_db_sync.check_node_reachable(LOOPBACK, port)
    assert not elo_db_sync.get_node_status(target)["reachable"]
    assert cluster_hosts.check_http_endpoint(LOOPBACK, port) is None

    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)
    assert elo_db_sync.check_node_reachable(LOOPBACK, port)
    assert elo_db_sync.get_node_status(target)["matches"] == 1
    assert cluster_hosts.check_http_endpoint(LOOPBACK, port)["matches"] == 1
    elo_db_sync.push_to_coordinator(LOOPBACK, worker, port)
    assert _games(elo_db) == ["first", "mine"]
    elo_db_sync.pull_from_coordinator(LOOPBACK, worker, port, use_aria2=False)
    assert _games(worker) == ["first", "mine"]

    elo_db_sync.merge_matches_into_db(
        worker, [{**MATCH, "game_id": "later", "timestamp": time.time() + 60}]
    )
    elo_db_sync.cluster_sync_push(worker)
    assert _games(elo_db) == ["first", "later", "mine"]


@needs_aria2
def test_elo_aria2_pull_gets_in_without_showing_the_token(server, monkeypatch, worker, capfd):
    port = server("elo")
    sources = [f"http://{LOOPBACK}:{port}/db", f"http://localhost:{port}/db"]
    assert not elo_db_sync.pull_with_aria2(sources, worker, timeout=5)
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)
    with _recorded_commands() as commands:
        assert elo_db_sync.pull_with_aria2(sources, worker, timeout=5)
    assert _games(worker) == ["first"]
    assert len(commands) == 1
    assert TOKEN not in str(commands)
    assert TOKEN not in "".join(capfd.readouterr())


def test_elo_token_stays_on_the_private_network(token):
    def sent(url):
        return elo_db_sync.cluster_request(url).get_header("Authorization")

    assert sent("http://100.64.1.1:8766/db") == AUTH["Authorization"]
    assert sent("http://8.8.8.8:8766/db") is None
    # Not among the headers that urllib repeats after a redirect
    assert "Authorization" not in elo_db_sync.cluster_request("http://100.64.1.1:8766/db").headers


def test_culling_hands_its_token_to_the_sync_script(monkeypatch):
    """The process may know the token from its command line only."""
    monkeypatch.setattr(cluster_auth, "_process_token", TOKEN)
    controller = ModelCullingController.__new__(ModelCullingController)
    with patch("app.tournament.model_culling.subprocess.run") as run:
        run.return_value = SimpleNamespace(returncode=0, stdout="", stderr="")
        controller._trigger_cluster_sync("square8_2p", 1)
    assert run.call_args.kwargs["env"][cluster_auth.AUTH_TOKEN_ENV] == TOKEN
    assert TOKEN not in str(run.call_args.args)


# --- The model clients ---------------------------------------------------------


def _contents(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.glob("*.pth")}


@needs_aria2
def test_model_download_gets_in_without_showing_the_token(
    server, monkeypatch, models_dir, tmp_path, capfd
):
    port = server("models")
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        p2p_model_distribution.download_models(LOOPBACK, port, out)

    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)
    with _recorded_commands() as commands:
        assert p2p_model_distribution.download_models(LOOPBACK, port, out)
    assert _contents(out) == _contents(models_dir)
    assert "aria2c" in str(commands)
    assert TOKEN not in str(commands)
    assert TOKEN not in "".join(capfd.readouterr())


@needs_aria2
def test_url_list_works_with_the_printed_command(
    server, monkeypatch, models_dir, tmp_path, capsys
):
    port = server("models")
    urls, out = tmp_path / "urls.txt", tmp_path / "out"
    p2p_model_distribution.generate_url_file(LOOPBACK, port, models_dir, urls)
    command = capsys.readouterr().out.partition("cluster token:\n")[2]
    assert command
    command = command.replace("/path/to/dest", str(out))

    assert subprocess.run(["bash", "-c", command], capture_output=True).returncode != 0
    assert _contents(out) == {}
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)
    subprocess.run(["bash", "-c", command], check=True, capture_output=True)
    assert _contents(out) == _contents(models_dir)


@needs_aria2
def test_swarm_sync_falls_back_to_http(server, monkeypatch, models_dir, tmp_path):
    port = server("models")
    out = tmp_path / "out"

    def sync():
        return p2p_model_distribution.sync_between_nodes([LOOPBACK], str(out), http_port=port)

    assert not sync()["success"]
    monkeypatch.setenv(cluster_auth.AUTH_TOKEN_ENV, TOKEN)
    with patch.object(p2p_model_distribution, "download_via_bittorrent", return_value=False):
        result = sync()
    assert (result["success"], result["mode"]) == (True, "http_fallback")
    assert (out / ".torrents" / "models.torrent").read_bytes() == b"not a torrent"
    assert _contents(out) == _contents(models_dir)


def test_swarm_torrents_do_not_point_at_model_servers(server, token, models_dir):
    port = server("models")
    with patch.object(p2p_model_distribution, "seed_torrent") as seed:
        seed.return_value = SimpleNamespace(pid=1)
        assert p2p_model_distribution.sync_between_nodes(
            [LOOPBACK], str(models_dir), http_port=port
        )["success"]
    torrent = seed.call_args.kwargs["torrent_path"].read_bytes()
    assert b"one.pth" in torrent
    assert b"url-list" not in torrent


# --- The Vast setup ------------------------------------------------------------


@pytest.fixture
def instance(tmp_path, monkeypatch):
    """This machine plays the instance: its own home, port and folders, and a pkill that kills nothing."""
    home = tmp_path / "home"
    checkout = home / "ringrift" / "ai-service"
    checkout.parent.mkdir(parents=True)
    checkout.symlink_to(AI_SERVICE)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {
        "pkill": f"echo \"$@\" >> {tmp_path}/pkill.log; exit 1",
        "aria2c": "exit 0",
        "python3": f'exec {sys.executable} "$@"',
    }.items():
        (bin_dir / name).write_text(f"#!/bin/sh\n{body}\n")
        (bin_dir / name).chmod(0o755)
    for name in ("DATA_PORT", "ARIA2_DATA_PORT", "ARIA2_RPC_PORT"):
        if hasattr(vast_p2p_setup, name):
            monkeypatch.setattr(vast_p2p_setup, name, _free_port())
    env = {
        **{k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        "HOME": str(home),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
    }
    sessions = []
    sent = []

    def ssh(host, port, command, timeout=30):
        sent.append(command)
        command = command.replace("/var/log/ringrift", str(tmp_path / "log"))
        command = command.replace("/tmp/setup", str(tmp_path / "setup"))
        command = command.replace("/etc/ringrift", str(tmp_path / "etc"))
        process = subprocess.Popen(
            ["bash", "-c", command], env=env, start_new_session=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        sessions.append(process.pid)
        output, _ = process.communicate(timeout=timeout)
        return process.returncode == 0, output

    monkeypatch.setattr(vast_p2p_setup, "run_vast_ssh_command", ssh)
    yield SimpleNamespace(env=env, checkout=checkout, sent=sent, pkill=tmp_path / "pkill.log")
    for pid in sessions:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)


def _set_up():
    """Run the setup that ``--components aria2`` runs."""
    run = {}
    machine = {"host": "h", "port": 22, "name": "n"}
    real = vast_p2p_setup.as_completed

    def as_completed(futures):
        for future in real(futures):
            run["result"] = future.result()
            yield future

    with (
        patch.object(vast_p2p_setup, "get_vast_instances", return_value=[machine]),
        patch.object(vast_p2p_setup, "as_completed", as_completed),
    ):
        vast_p2p_setup.deploy_to_all_vast(["aria2"])
    return run["result"][1:]


def test_vast_setup_starts_the_protected_data_server(instance):
    instance.env[cluster_auth.AUTH_TOKEN_ENV] = TOKEN
    ok, message = _set_up()
    assert ok, message
    port = vast_p2p_setup.DATA_PORT
    assert _request(port, "/health")[0] == 200
    assert _request(port, "/torrents.json")[0] == 401
    assert _request(port, "/torrents.json", {"Authorization": "Bearer wrong"})[0] == 401
    assert _request(port, "/torrents.json", AUTH)[0] == 200
    assert vast_p2p_setup.check_instance_status("h", 22, "n")["data_server"]
    assert TOKEN not in str(instance.sent)


def test_vast_setup_refuses_without_a_token(instance):
    ok, message = _set_up()
    assert not ok
    assert "No cluster auth token" in message
    assert not _accepts(vast_p2p_setup.DATA_PORT)


def test_vast_setup_does_not_leave_an_old_data_server_running(instance, tmp_path):
    """A checkout from before this change has a data server that answers everyone."""
    instance.env[cluster_auth.AUTH_TOKEN_ENV] = TOKEN
    instance.checkout.unlink()
    (instance.checkout / "scripts").mkdir(parents=True)
    (instance.checkout / "app").symlink_to(AI_SERVICE / "app")
    (instance.checkout / "health").write_text("{}")
    (instance.checkout / "inventory.json").write_text("{}")
    (instance.checkout / "scripts" / "aria2_data_sync.py").write_text(
        "import http.server, sys\n"
        "http.server.HTTPServer(('127.0.0.1', int(sys.argv[-1])),"
        " http.server.SimpleHTTPRequestHandler).serve_forever()\n"
    )
    ok, message = _set_up()
    assert not ok
    assert "update RingRift" in message
    deadline = time.monotonic() + 5
    while _accepts(vast_p2p_setup.DATA_PORT) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _accepts(vast_p2p_setup.DATA_PORT)


def test_vast_setup_stops_the_services_it_replaces(instance):
    """And not the shell that carries the script, which has the same words in it."""
    _set_up()
    patterns = [
        line.removeprefix("-f ").replace("[^ ]", r"[^\s]")
        for line in instance.pkill.read_text().splitlines()
    ]
    port = vast_p2p_setup.DATA_PORT
    for running in (
        "aria2c --enable-rpc --rpc-listen-port=6800 --daemon=true",
        f"python3 -m http.server {port} --bind 0.0.0.0",
        f"/x/venv/bin/python3.11 scripts/aria2_data_sync.py serve --port {port}",
        f"/x/venv/bin/python /x/scripts/aria2_data_sync.py serve --port {port}",
    ):
        assert any(re.search(p, running) for p in patterns), running
    shell = f"bash -c {instance.sent[0]}"
    assert not any(re.search(p, shell, re.DOTALL) for p in patterns)
    assert not any(re.search(p, "/bin/bash /tmp/setup_aria2.sh") for p in patterns)


def test_download_health_probe_asks_the_data_server():
    assert circuit_breaker.DEFAULT_HEALTH_PROBE_PORTS["aria2"] == (DATA_SERVER_PORT, "/health")
