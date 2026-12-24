"""Hostile file names must not run anything on the remote node.

The transfer helpers run for real here. Only ssh and scp are replaced: ssh runs the
command in a local shell whose home folder stands in for the remote node.
"""

import asyncio
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.sync_pull_mixin import SyncPullMixin
from app.coordination.sync_push_mixin import SyncPushMixin
from app.utils.remote_database import file_md5, install_command, push_database, replace_database, staged_path
from scripts.lib.transfer import (
    TransferConfig,
    base64_pull,
    base64_push,
    chunked_push,
    chunked_push_progressive,
    robust_pull,
    robust_push,
    rsync_pull,
    rsync_push,
    scp_pull,
    scp_push,
    verify_transfer,
)
from tests.unit.coordination.test_sync_integrity_safety import _make_sender

# Each command would create a file called "pwned" in the remote home folder
NAMES = [
    "plain.db",
    "with space.db",
    "a; touch pwned; b.db",
    "a & touch pwned & b.db",
    "$(touch pwned).db",
    "`touch pwned`.db",
    "a'; touch pwned; 'b.db",
    'a"; touch pwned; "b.db',
    'a"; import os; os.system("touch pwned") #.db',
    "a\ntouch pwned\nb.db",
    "back\\slash.db",
    "*.db",
    "-rf.db",
]
FOLDERS = ["", "~/", "~/new folder/", "$(touch pwned)/"]

FAKE_SSH = """#!/bin/sh
while case $1 in node|*@node) false ;; esac; do shift; done
shift
cd "$HOME" && exec /bin/sh -c "$*"
"""

# Like scp over SFTP, which takes the path literally apart from "~/"
FAKE_SCP = """#!/bin/sh
for arg; do source=$target; target=$arg; done
cd "$HOME"
source=${source#*@node:} target=${target#*@node:}
case $source in "~/"*) source=$HOME/${source#??} ;; esac
case $target in "~/"*) target=$HOME/${target#??} ;; esac
exec cp "$source" "$target"
"""


@pytest.fixture
def remote_home(tmp_path, monkeypatch):
    """Put the fake ssh and scp first on PATH and return the remote home folder."""
    tools = tmp_path / "tools"
    home = tmp_path / "home"
    tools.mkdir()
    home.mkdir()
    python = f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'
    for name, script in {"ssh": FAKE_SSH, "scp": FAKE_SCP, "python3": python}.items():
        (tools / name).write_text(script)
        (tools / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(home))
    return home


@pytest.fixture
def config():
    return TransferConfig(max_retries=1, retry_delay=0)


def files_in(folder: Path) -> list[Path]:
    return [path for path in folder.rglob("*") if path.is_file()]


@pytest.mark.parametrize("folder", FOLDERS)
@pytest.mark.parametrize("name", NAMES)
def test_base64_and_checksum(remote_home, tmp_path, config, folder, name):
    source = tmp_path / "source"
    source.write_bytes(b"\x00games\xff")
    remote_path = folder + name

    pushed = base64_push(source, "node", 22, remote_path, config)
    assert pushed.success, pushed.error
    assert pushed.checksum_verified
    assert verify_transfer(source, "node", remote_path, config)

    copy = tmp_path / "copy"
    pulled = base64_pull("node", 22, remote_path, copy, config)
    assert pulled.success, pulled.error
    assert copy.read_bytes() == source.read_bytes()

    assert files_in(remote_home) == [remote_home / (folder.removeprefix("~/") + name)]


@pytest.mark.parametrize("push", [chunked_push, chunked_push_progressive])
@pytest.mark.parametrize(
    ("folder", "name", "to_folder"),
    [("~/new folder/", name, False) for name in NAMES]
    + [("$(touch pwned)/", name, True) for name in NAMES]
    + [("", "$(touch pwned).db", False)],
)
def test_chunked_push(remote_home, tmp_path, config, push, folder, name, to_folder):
    source = tmp_path / "source" / name
    source.parent.mkdir()
    source.write_bytes(b"\x00games\xff" * 200_000)  # Two chunks

    remote_path = folder if to_folder else folder + name
    result = push(source, "node", 22, remote_path, config, chunk_size_mb=1)
    assert result.success, result.error

    target = remote_home / (folder.removeprefix("~/") + name)
    assert files_in(remote_home) == [target]
    assert target.read_bytes() == source.read_bytes()


@pytest.mark.parametrize("name", ["a'b.pth", "$(id).pth", "a;id.pth", "-o.pth", "../a.pth", "/a.pth"])
def test_model_sync_refuses_unsafe_names(name):
    from scripts import sync_models

    host = MagicMock()
    with patch("subprocess.run") as run, patch.object(sync_models, "SSHExecutor") as executor:
        for transfer in (sync_models.sync_model_to_host, sync_models.collect_model_from_host):
            success, message = transfer(host, name)
            assert success is False
            assert "Unsafe file name" in message
    run.assert_not_called()
    executor.assert_not_called()


@pytest.mark.parametrize("name", [name for name in NAMES if name != "plain.db"])
@pytest.mark.parametrize("copy", [scp_push, scp_pull, rsync_push, rsync_pull])
def test_scp_and_rsync_refuse_unsafe_paths(tmp_path, config, copy, name):
    local = tmp_path / "local"
    local.write_bytes(b"games")
    with patch("subprocess.run") as run:
        if copy in (scp_push, rsync_push):
            result = copy(local, "node", 22, name, config)
        else:
            result = copy("node", 22, name, local, config)
    assert not result.success
    assert "not safe" in result.error
    run.assert_not_called()


@pytest.mark.parametrize(
    ("push", "pull"),
    [
        (scp_push, scp_pull),
        pytest.param(
            rsync_push,
            rsync_pull,
            marks=pytest.mark.skipif(not shutil.which("rsync"), reason="rsync not installed"),
        ),
    ],
)
@pytest.mark.parametrize("remote_path", ["~/models/", "models/v1.2_a-b.pth", "~/models/a@b%+=,1.pth"])
def test_scp_and_rsync_copy(remote_home, tmp_path, monkeypatch, config, push, pull, remote_path):
    (remote_home / "models").mkdir()
    monkeypatch.chdir(tmp_path)
    # Without an absolute path this would be read as an option or as a host
    source = Path("-v:$(touch pwned).pth")
    source.write_bytes(b"\x00model\xff")

    pushed = push(source, "node", 22, remote_path, config)
    assert pushed.success, pushed.error
    [remote] = files_in(remote_home)
    assert remote.name == (source.name if remote_path.endswith("/") else Path(remote_path).name)
    assert remote.read_bytes() == source.read_bytes()

    if not remote_path.endswith("/"):
        pulled = pull("node", 22, remote_path, "-v:copy.pth", config)
        assert pulled.success, pulled.error
        assert (tmp_path / "-v:copy.pth").read_bytes() == source.read_bytes()


needs_rsync = pytest.mark.skipif(not shutil.which("rsync"), reason="rsync not installed")


@pytest.fixture
def database(tmp_path):
    """A database that is being written to, so its newest row is only in the WAL file."""
    path = tmp_path / "source" / "x.db"
    path.parent.mkdir()
    (path.parent / "other.db").write_bytes(b"not part of the database")
    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("CREATE TABLE games (id)")
    # A reader that is not finished keeps SQLite from emptying the WAL file
    reader = sqlite3.connect(path, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM games").fetchall()
    writer.execute("INSERT INTO games VALUES (7)")
    yield path
    reader.close()
    writer.close()


def names_in(folder: Path) -> list[str]:
    return sorted(str(path.relative_to(folder)) for path in files_in(folder))


def rows_in(path: Path) -> list[tuple]:
    connection = sqlite3.connect(path)
    try:
        return connection.execute("SELECT id FROM games").fetchall()
    finally:
        connection.close()


@needs_rsync
@pytest.mark.parametrize("push", [rsync_push, robust_push])
@pytest.mark.parametrize(
    ("remote_path", "expected"),
    [
        ("games/x.db", "games/x.db"),
        ("~/games/x.db", "games/x.db"),
        ("games/", "games/x.db"),
        ("games/copy.db", "games/copy.db"),
        ("games/.x.db.tmp", "games/.x.db.tmp"),
        ("x.db", "x.db"),
        ("copy.db", "copy.db"),
        (".", "x.db"),
    ],
)
def test_rsync_push_database(remote_home, database, config, push, remote_path, expected):
    for method in ("rsync", None):  # The second push has nothing to do
        pushed = push(database, "node", 22, remote_path, config)
        assert pushed.success, pushed.error
        assert method is None or pushed.method == method
        assert names_in(remote_home) == [expected]
    assert rows_in(remote_home / expected) == [(7,)]


@needs_rsync
def test_rsync_push_leaves_the_remote_folder_alone(remote_home, database, config):
    games = remote_home / "games"
    games.mkdir(mode=0o750)
    (games / "x.db").write_bytes(b"old")
    (games / "y.db").write_bytes(b"other")
    database.parent.chmod(0o700)
    assert rsync_push(database, "node", 22, "games/x.db", config, delete=True)
    assert (games / "y.db").read_bytes() == b"other"
    assert games.stat().st_mode & 0o777 == 0o750


@needs_rsync
@pytest.mark.parametrize("name", ["x.db", "copy.db"])
def test_push_reports_a_folder_in_place_of_the_database(remote_home, database, config, name):
    # Left behind by versions of rsync_push that made a folder called x.db
    nested = remote_home / "games" / name / "x.db"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"old copy")
    assert not rsync_push(database, "node", 22, f"games/{name}", config)
    pushed = robust_push(database, "node", 22, f"games/{name}", config)
    assert not pushed.success
    assert "is a folder" in pushed.error
    assert nested.read_bytes() == b"old copy"


@needs_rsync
@pytest.mark.parametrize("pull", [rsync_pull, robust_pull])
@pytest.mark.parametrize("name", ["x.db", "copy.db", "x.db.tmp", ""])
def test_rsync_pull_database(remote_home, database, tmp_path, config, pull, name):
    shutil.copytree(database.parent, remote_home / "games")
    folder = tmp_path / "pulled"
    folder.mkdir()
    for _ in range(2):
        pulled = pull("node", 22, "~/games/x.db", folder / name, config)
        assert pulled.success, pulled.error
        assert pulled.method.endswith("rsync")
        expected = name or "x.db"
        assert names_in(folder) == [expected, f"{expected}-shm", f"{expected}-wal"]
        assert list(folder.glob(".rsync*")) == []
    assert rows_in(folder / expected) == [(7,)]


@needs_rsync
def test_rsync_pull_database_into_a_new_folder(remote_home, tmp_path, config):
    (remote_home / "x.db").write_bytes(b"games")
    assert rsync_pull("node", 22, "x.db", f"{tmp_path}/new/", config)
    assert names_in(tmp_path / "new") == ["x.db"]


@needs_rsync
def test_rsync_pull_drops_the_wal_file_of_a_replaced_database(remote_home, tmp_path, config):
    (remote_home / "x.db").write_bytes(b"new")
    (tmp_path / "copy.db").write_bytes(b"old")
    (tmp_path / "copy.db-wal").write_bytes(b"old")
    assert rsync_pull("node", 22, "x.db", tmp_path / "copy.db", config)
    assert (tmp_path / "copy.db").read_bytes() == b"new"
    assert not (tmp_path / "copy.db-wal").exists()


@needs_rsync
@pytest.mark.parametrize("name", ["x.db", "copy.db"])
def test_failed_pulls_are_reported(remote_home, tmp_path, config, name):
    local = tmp_path / name
    missing = rsync_pull("node", 22, "x.db", local, config)
    assert not missing.success
    assert "not found" in missing.error

    (remote_home / "x.db").write_bytes(b"games")
    local.mkdir()
    for pull in (rsync_pull, robust_pull):
        pulled = pull("node", 22, "x.db", local, config)
        assert not pulled.success
        assert "is a folder" in pulled.error
    assert files_in(local) == []


@pytest.mark.parametrize("push", [robust_push, chunked_push, chunked_push_progressive])
@pytest.mark.parametrize("name", NAMES[1:])
def test_small_files_with_unsafe_names_still_copy(remote_home, tmp_path, config, push, name):
    source = tmp_path / "source.pth"
    source.write_bytes(b"\x00model\xff")

    pushed = push(source, "node", 22, f"~/new folder/{name}", config)
    assert pushed.success, pushed.error
    assert files_in(remote_home) == [remote_home / "new folder" / name]

    pulled = robust_pull("node", 22, f"~/new folder/{name}", tmp_path / "copy", config)
    assert pulled.success, pulled.error
    assert (tmp_path / "copy").read_bytes() == source.read_bytes()


def test_scp_bandwidth_limit_is_in_kilobits(tmp_path):
    source = tmp_path / "source"
    source.touch()
    config = TransferConfig(max_retries=1, bandwidth_limit=100, verify_checksum=False)
    with patch("subprocess.run", return_value=MagicMock(returncode=0)) as run:
        assert scp_push(source, "node", 22, "~/", config)
        assert scp_pull("node", 22, "~/source", source, config)
    for call in run.call_args_list:
        command = call.args[0]
        assert command[command.index("-l") + 1] == "800"


@pytest.fixture
def model_sync(remote_home, tmp_path, monkeypatch):
    """Set up a model to sync to a node where the first rsync always fails."""
    from app.distributed.hosts import HostConfig
    from scripts import sync_models

    local_dir = tmp_path / "models"
    local_dir.mkdir()
    (local_dir / "best.pth").write_bytes(b"\x00model\xff" * 1000)
    remote_dir = remote_home / "RingRift/ai-service/models"
    remote_dir.mkdir(parents=True)

    monkeypatch.setattr(sync_models, "LOCAL_MODELS_DIR", local_dir)
    monkeypatch.setattr(sync_models, "HAS_STORAGE_PROVIDER", False)
    monkeypatch.setattr(sync_models, "HAS_BANDWIDTH_MANAGER", False)
    monkeypatch.setattr(sync_models, "acquire_sync_lock", lambda *_, **__: True)
    monkeypatch.setattr(sync_models, "release_sync_lock", lambda _: None)
    monkeypatch.setattr(sync_models, "get_node_bandwidth_kbs", lambda _: 100_000)

    failure = {"stderr": "Connection reset by peer"}
    commands = []
    run = subprocess.run

    def fake_run(command, **kwargs):
        commands.append(command)
        if "--delay-updates" in command:
            if failure["stderr"] is None:
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            return subprocess.CompletedProcess(command, 12, "", failure["stderr"])
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)
    host = HostConfig(name="n1", ssh_host="node", ssh_user="lab", work_dir="~/RingRift")

    def sync():
        return sync_models.sync_model_to_host(host, "best.pth", skip_retry_queue=True)

    return MagicMock(sync=sync, failure=failure, commands=commands, local=local_dir, remote=remote_dir)


@pytest.mark.parametrize("stderr", ["Connection reset by peer", None])
def test_model_sync_fallback(model_sync, stderr):
    model_sync.failure["stderr"] = stderr
    success, message = model_sync.sync()
    assert success, message
    assert "(via " in message
    assert [path.name for path in files_in(model_sync.remote)] == ["best.pth"]
    assert (model_sync.remote / "best.pth").read_bytes() == (model_sync.local / "best.pth").read_bytes()
    text = str(model_sync.commands)
    assert "lab@node" in text
    assert "root@" not in text


def test_model_sync_fallback_hides_partial_copies(model_sync, monkeypatch):
    from scripts import sync_models

    def cut_short(local_path, host, port, remote_path, config):
        (model_sync.remote / Path(remote_path).name).write_bytes(b"part")
        return MagicMock(success=True, method="scp")

    monkeypatch.setattr(sync_models, "robust_push", cut_short)
    success, _ = model_sync.sync()
    assert not success
    assert not (model_sync.remote / "best.pth").exists()


SIDE_FILES = ("-wal", "-shm", "-journal")
PUSHES = [
    pytest.param(rsync_push, marks=needs_rsync),
    scp_push,
    base64_push,
    chunked_push,
    chunked_push_progressive,
    robust_push,
]


def leave_old_database(path: Path) -> None:
    """Leave a database and its WAL file as an earlier push of a database in use did."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "in-use"
        connection = sqlite3.connect(source, isolation_level=None)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE games (id)")
        connection.execute("INSERT INTO games VALUES (1)")
        for suffix in ("", "-wal"):
            shutil.copy(f"{source}{suffix}", f"{path}{suffix}")
        connection.close()


@pytest.fixture
def closed_database(tmp_path):
    """A database without side files, big enough for several chunks."""
    path = tmp_path / "data" / "x.db"
    path.parent.mkdir()
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE games (id)")
    connection.execute("INSERT INTO games VALUES (8)")
    connection.execute("CREATE TABLE filler AS SELECT randomblob(1500000)")
    connection.commit()
    connection.close()
    return path


def test_old_side_files_change_a_new_database(tmp_path, closed_database):
    """The reason for the tests below."""
    leave_old_database(tmp_path / "x.db")
    shutil.copy(closed_database, tmp_path / "x.db")
    assert rows_in(tmp_path / "x.db") == [(1,)]


@pytest.mark.parametrize("push", PUSHES)
@pytest.mark.parametrize("in_use", [False, True])
def test_push_replaces_the_side_files_too(remote_home, closed_database, database, config, push, in_use):
    target = remote_home / "games" / "x.db"
    leave_old_database(target)
    source, row = (database, 7) if in_use else (closed_database, 8)
    for _ in range(2):  # The second push has nothing to do
        pushed = push(source, "node", 22, "~/games/x.db", config)
        assert pushed.success, pushed.error
        assert names_in(remote_home) == ["games/x.db"]
    assert rows_in(target) == [(row,)]
    assert not list(source.parent.glob(".push_*"))


@pytest.mark.parametrize("push", PUSHES)
def test_push_that_fails_leaves_the_old_database_alone(remote_home, tmp_path, closed_database, config, push):
    target = remote_home / "games" / "x.db"
    leave_old_database(target)
    before = {path.name: path.read_bytes() for path in target.parent.iterdir()}
    # Every way to copy stops after a part of the data
    for tool in ("scp", "rsync", "base64", "python3"):
        (tmp_path / "tools" / tool).write_text(
            '#!/bin/sh\nfor last; do :; done\ncase $last in *@node:*) cd "$HOME"; '
            "printf half > \"${last#*@node:}\" ;; *) printf half ;; esac\nexit 1\n"
        )
        (tmp_path / "tools" / tool).chmod(0o755)
    assert not push(closed_database, "node", 22, "games/x.db", config).success
    assert {name: (target.parent / name).read_bytes() for name in before} == before
    assert rows_in(target) == [(1,)]


def test_copy_that_is_not_complete_is_not_put_in_place(remote_home, closed_database):
    target = remote_home / "x.db"
    leave_old_database(target)
    digest = file_md5(closed_database)
    Path(staged_path(str(target), digest)).write_bytes(closed_database.read_bytes()[:-1])
    assert subprocess.run(["sh", "-c", install_command(str(target), digest)]).returncode != 0
    assert rows_in(target) == [(1,)]


@pytest.mark.parametrize("deleted", range(5))
def test_switch_that_stops_halfway(remote_home, tmp_path, closed_database, config, deleted):
    target = remote_home / "x.db"
    leave_old_database(target)
    for suffix in SIDE_FILES:
        Path(f"{target}{suffix}").touch()
    digest = file_md5(closed_database)
    shutil.copy(closed_database, staged_path(str(target), digest))
    # The node goes down after deleting this many files
    (tmp_path / "tools" / "rm").write_text(
        f'#!/bin/sh\nshift\nn=0\nfor f; do n=$((n+1)); [ $n -le {deleted} ] && /bin/rm -f "$f"; done\nexit 1\n'
    )
    (tmp_path / "tools" / "rm").chmod(0o755)
    assert subprocess.run(["sh", "-c", install_command("~/x.db", digest)]).returncode != 0

    left = [suffix for suffix in ("", *SIDE_FILES) if Path(f"{target}{suffix}").exists()]
    assert left == ["", *SIDE_FILES][deleted:]
    if deleted == 0:
        assert rows_in(target) == [(1,)]
    else:
        assert not target.exists()

    (tmp_path / "tools" / "rm").unlink()
    assert base64_push(closed_database, "node", 22, "~/x.db", config)
    assert names_in(remote_home) == ["x.db"]
    assert rows_in(target) == [(8,)]


def test_push_leaves_a_database_in_use_alone_if_it_is_the_same(remote_home, closed_database, config):
    shutil.copy(closed_database, remote_home / "x.db")
    before = (remote_home / "x.db").stat()
    pushed = scp_push(closed_database, "node", 22, "x.db", config)
    assert pushed.success, pushed.error
    after = (remote_home / "x.db").stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_push_deletes_old_copies_that_were_never_finished(remote_home, closed_database, config):
    old = remote_home / f".x.db.{'0' * 12}.push"
    recent = remote_home / f".x.db.{'1' * 12}.push"
    other = remote_home / f".y.db.{'0' * 12}.push"
    for path in (old, recent, other):
        path.write_bytes(b"half")
    for path in (old, other):
        os.utime(path, (0, 0))
    assert scp_push(closed_database, "node", 22, "x.db", config)
    assert names_in(remote_home) == sorted([recent.name, other.name, "x.db"])


class Broadcast(SyncPushMixin):
    """Just enough of the sync daemon to run its transfers."""

    _sync_stats = MagicMock()

    def get_bandwidth_for_node(self, *args):
        return 100_000

    def _check_memory_for_sync(self, *args, **kwargs):
        return True

    async def _emit_sync_failure(self, *args):
        pass

    async def _emit_sync_stalled(self, *args):
        pass


@pytest.fixture
def broadcast(remote_home, closed_database, monkeypatch):
    """Return a function that sends the database with one method of the broadcast sync."""
    handler = partial(SimpleHTTPRequestHandler, directory=closed_database.parent)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (closed_database.parent / "files" / "data").mkdir(parents=True)
    (closed_database.parent / "files" / "data" / "games").symlink_to(closed_database.parent)
    monkeypatch.setattr("app.config.node_identity.get_tailscale_ip", lambda: "127.0.0.1")
    monkeypatch.setattr("app.config.ports.P2P_DEFAULT_PORT", server.server_port)
    monkeypatch.setattr("app.config.cluster_config.get_cluster_nodes", dict)
    monkeypatch.setattr(
        "app.coordination.rsync_command_builder.trigger_remote_pull", AsyncMock(return_value=False)
    )
    target = {"node_id": "node", "host": "node"}
    sync = Broadcast()

    def send(method):
        if method == "aria2c":
            send = sync._try_aria2_chunked_pull(closed_database, target, None, "~/games", "me", 0)
        elif method == "curl":
            send = sync._http_pull_fallback(closed_database, target, "me", "~/games", 0)
        elif method == "robust_push":
            send = sync._robust_push_fallback(closed_database, target, "me", "~/games", 0)
        else:
            sync._try_aria2_chunked_pull = AsyncMock(return_value=None)
            monkeypatch.setattr(
                "app.config.cluster_config.get_cluster_nodes",
                lambda: {"node": MagicMock(ssh_user="me", get_storage_path=lambda _: str(remote_home / "games"))},
            )
            send = sync.broadcast_sync_to_target(closed_database, target)
        return asyncio.run(send)

    yield send
    server.shutdown()
    server.server_close()


BROADCASTS = [
    pytest.param("aria2c", marks=pytest.mark.skipif(not shutil.which("aria2c"), reason="aria2c not installed")),
    pytest.param("curl", marks=pytest.mark.skipif(not shutil.which("curl"), reason="curl not installed")),
    pytest.param("rsync", marks=needs_rsync),
    "robust_push",
]


@pytest.mark.parametrize("method", BROADCASTS)
def test_broadcast_replaces_the_side_files_too(remote_home, broadcast, method):
    target = remote_home / "games" / "synced" / "x.db"
    leave_old_database(target)
    result = broadcast(method)
    assert result["success"], result
    assert names_in(remote_home) == ["games/synced/x.db"]
    assert rows_in(target) == [(8,)]


@pytest.mark.parametrize("method", BROADCASTS)
def test_broadcast_that_stops_leaves_the_old_database_alone(remote_home, tmp_path, broadcast, method):
    target = remote_home / "games" / "synced" / "x.db"
    leave_old_database(target)
    (tmp_path / "tools" / "mv").write_text("#!/bin/sh\nexit 1\n")
    (tmp_path / "tools" / "mv").chmod(0o755)
    (tmp_path / "tools" / "rm").write_text("#!/bin/sh\nexit 1\n")
    (tmp_path / "tools" / "rm").chmod(0o755)
    result = broadcast(method)
    assert not (result and result["success"])
    assert rows_in(target) == [(1,)]


@needs_rsync
def test_broadcast_reports_a_folder_in_place_of_the_database(remote_home, broadcast):
    (remote_home / "games" / "synced" / "x.db").mkdir(parents=True)
    result = broadcast("rsync")
    assert not result["success"]
    assert "is a folder" in result["error"]


def test_node_that_fetches_a_database_replaces_the_side_files_too(tmp_path, closed_database):
    target = tmp_path / "node" / "x.db"
    leave_old_database(target)
    replace_database(closed_database, target)
    assert names_in(target.parent) == ["x.db"]
    assert rows_in(target) == [(8,)]


@pytest.mark.parametrize("has_synced", [True, False])
def test_pull_lists_what_other_nodes_sent(remote_home, has_synced):
    games = remote_home / "games"
    names = ["own.db", ".x.db", "x.db.push", "other/x.db"]
    if has_synced:
        names += ["synced/a/x.db", "synced/b/x.db", "synced/b/older/x.db", "synced/b/.x.db.0123456789ab.push", "synced/x.db"]
    for name in names:
        (games / name).parent.mkdir(parents=True, exist_ok=True)
        (games / name).touch()

    def list_databases(folder):
        return asyncio.run(SyncPullMixin._list_remote_databases(MagicMock(), "node", "user", "key", folder))

    found = list_databases("~/games")
    assert found == ["own.db"] + ["synced/a/x.db", "synced/b/x.db"] * has_synced
    assert list_databases("~/none") == []


@needs_rsync
def test_push_during_which_a_game_is_saved_leaves_no_copy(remote_home, tmp_path):
    """Each such push would leave a whole database under another name."""
    source = tmp_path / "x.db"
    source.write_bytes(b"games")
    target = remote_home / "games" / "synced" / "x.db"
    push = partial(push_database, source, "user@node", "~/games/synced/x.db", "ssh", ["-a"], 60)
    assert asyncio.run(push()) == (0, b"")

    def digest_then_save(path):
        digest = file_md5(path)
        path.write_bytes(path.read_bytes() + b" and another")
        return digest

    source.write_bytes(b"games and one")
    with patch("app.utils.remote_database.file_md5", new=digest_then_save):
        for _ in range(2):
            returncode, _stderr = asyncio.run(push())
            assert returncode
    assert files_in(remote_home) == [target]
    assert target.read_bytes() == b"games"

    # Only its own copy goes, and only if it is wrong
    others = [target.with_name(f".x.db.{digit * 12}.push") for digit in "ab"]
    for other in others:
        other.write_bytes(b"of another push")
    with patch("app.utils.remote_database.install_command", return_value="false"):
        assert asyncio.run(push())[0]
    complete = Path(staged_path(str(target), file_md5(source)))
    assert set(files_in(remote_home)) == {target, complete, *others}
    assert complete.read_bytes() == source.read_bytes()

    assert asyncio.run(push()) == (0, b"")
    assert set(files_in(remote_home)) == {target, *others}
    assert target.read_bytes() == source.read_bytes()


@needs_rsync
@pytest.mark.parametrize("home", ["~", None])
def test_sent_and_pulled_copies_are_verified(remote_home, tmp_path, closed_database, home):
    """Most nodes have their games below ~/, and a copy that can't be verified counts as not sent."""
    games = f"{home or remote_home}/ringrift/games"
    node = MagicMock(best_ip="node", ssh_user="user", ssh_key="key")
    node.get_storage_path.return_value = games
    daemon = _make_sender(tmp_path, node_id="rented-1")
    with (
        patch("app.config.cluster_config.get_cluster_nodes", return_value={"node-b": node}),
        patch("app.config.cluster_config.get_node_bandwidth_kbs", return_value=0),
        patch("app.coordination.sync_mutex.acquire_sync_lock", return_value=True),
        patch("app.coordination.sync_mutex.release_sync_lock"),
        patch("app.coordination.sync_ephemeral_mixin._database_identity", return_value="0123456789ab"),
        patch("app.coordination.rsync_command_builder.should_use_rsync", return_value=True),
    ):
        assert asyncio.run(daemon._rsync_to_target(str(closed_database), "node-b"))
        assert daemon._sync_stats.databases_verified == 1

        [found] = asyncio.run(daemon._list_remote_databases("node", "user", "key", games))
        assert found == "synced/rented-1/x-0123456789ab.db"
        folder, _, name = found.rpartition("/")
        incoming = tmp_path / "incoming"
        incoming.mkdir()
        pulled = asyncio.run(daemon._rsync_pull("node", "user", "key", f"{games}/{folder}", name, incoming))
    assert pulled == incoming / name
    assert pulled.read_bytes() == closed_database.read_bytes()
    assert daemon._sync_stats.databases_verified == 2
    assert names_in(remote_home) == [f"ringrift/games/{found}"]


BROKEN_MD5 = {
    "missing": "exit 127",
    "stops": "head -c 5 >/dev/null; exit 1",
    "stops after a part of the answer": "echo 0123; exit 1",
    "says nothing": "exit 0",
}


def replace_md5(tmp_path, names, script):
    for name in names:
        (tmp_path / "tools" / name).write_text(f"#!/bin/sh\n{script}\n")
        (tmp_path / "tools" / name).chmod(0o755)


@needs_rsync
@pytest.mark.parametrize("names", [["md5sum"], ["md5sum", "md5"]])
@pytest.mark.parametrize("script", BROKEN_MD5.values(), ids=BROKEN_MD5)
def test_complete_copy_stays_if_its_hash_cannot_be_computed(remote_home, tmp_path, names, script):
    source = tmp_path / "x.db"
    source.write_bytes(b"games" * 1000)
    target = remote_home / "x.db"
    replace_md5(tmp_path, names, script)
    with patch("app.utils.remote_database.install_command", return_value="false"):
        push = push_database(source, "user@node", "~/x.db", "ssh", ["-a"], 60)
        assert asyncio.run(push)[0]
    staged = Path(staged_path(str(target), file_md5(source)))
    assert files_in(remote_home) == [staged]
    assert staged.read_bytes() == source.read_bytes()


@needs_rsync
@pytest.mark.parametrize("script", [*BROKEN_MD5.values(), f"echo {'0' * 32}"], ids=[*BROKEN_MD5, "differs"])
def test_pulled_copy_goes_only_if_its_hash_differs(remote_home, tmp_path, closed_database, script):
    source = remote_home / "games" / "x.db"
    source.parent.mkdir()
    shutil.copy(closed_database, source)
    replace_md5(tmp_path, ["md5sum"], script)
    daemon = _make_sender(tmp_path)
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    with patch("app.coordination.rsync_command_builder.should_use_rsync", return_value=True):
        pulled = asyncio.run(daemon._rsync_pull("node", "user", "key", "~/games", "x.db", incoming))
    assert daemon._sync_stats.databases_verified == 0
    if script.endswith("0" * 32):
        assert pulled is None
        assert files_in(incoming) == []
        assert daemon._sync_stats.databases_verification_failed == 1
    else:
        assert pulled == incoming / "x.db"
        assert pulled.read_bytes() == source.read_bytes()
        assert daemon._sync_stats.databases_verification_failed == 0


def test_list_database_folders(tmp_path):
    script = Path(__file__).parents[1] / "scripts" / "list_database_folders.py"

    def run(*folders):
        return subprocess.run([sys.executable, script, *folders], capture_output=True, text=True)

    games = tmp_path / "games"
    (games / "synced").mkdir(parents=True)
    (games / "y.db").write_bytes(b"a real database")
    assert run(games).returncode == 0

    (games / "synced" / "x.db").mkdir()
    (games / "synced" / "x.db" / "x.db").write_bytes(b"games")
    before = names_in(tmp_path)
    result = run(games)
    assert result.returncode == 1
    assert f"{games}/synced/x.db/ contains: x.db" in result.stdout
    assert "y.db" not in result.stdout
    assert names_in(tmp_path) == before

    assert run(games, tmp_path / "missing").returncode == 2
