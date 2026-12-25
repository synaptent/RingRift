"""Hostile file names must not run anything on the remote node.

The transfer helpers run for real here. Only ssh and scp are replaced: ssh runs the
command in a local shell whose home folder stands in for the remote node.
"""

import asyncio
import errno
import fcntl
import hashlib
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination import sync_pull_mixin
from app.coordination.sync_pull_mixin import SyncPullMixin, _run_command
from app.coordination.sync_push_mixin import SyncPushMixin
from app.distributed import resilient_transfer, sync_utils
from app.distributed.hosts import HostConfig
from app.distributed.resilient_transfer import ResilientTransfer, TransferRequest, TransferResult
from app.distributed.sync_utils import _fetch_remote_checksum
from app.utils import remote_database
from app.utils.remote_database import (
    CANNOT_CHECK_PREFIX,
    REPLACEMENT_REFUSED_PREFIX,
    DatabaseReplacementRefusedError,
    check_database_replacement,
    file_md5,
    install_command,
    push_database,
    replace_database,
    replace_database_in_thread,
    staged_path,
)
from scripts.lib import transfer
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
    return [path for path in folder.rglob("*") if path.is_file() and not path.name.endswith("-lock")]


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
    writer.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
    writer.execute("INSERT INTO games VALUES ('1')")
    # A reader that is not finished keeps SQLite from emptying the WAL file
    reader = sqlite3.connect(path, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM games").fetchall()
    writer.execute("INSERT INTO games VALUES ('7')")
    yield path
    reader.close()
    writer.close()


def names_in(folder: Path) -> list[str]:
    return sorted(str(path.relative_to(folder)) for path in files_in(folder))


def rows_in(path: Path) -> list[tuple]:
    connection = sqlite3.connect(path)
    try:
        return connection.execute("SELECT game_id FROM games ORDER BY game_id").fetchall()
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
    assert rows_in(remote_home / expected) == [("1",), ("7",)]


@needs_rsync
def test_rsync_push_leaves_the_remote_folder_alone(remote_home, database, config):
    games = remote_home / "games"
    games.mkdir(mode=0o750)
    (games / "x.db").write_bytes(b"")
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
    for side_files in (["-shm", "-wal"], [] if name != "x.db.tmp" else ["-shm", "-wal"]):
        pulled = pull("node", 22, "~/games/x.db", folder / name, config)
        assert pulled.success, pulled.error
        assert pulled.method.endswith("rsync")
        expected = name or "x.db"
        # A database that replaces another one arrives as a single file
        assert names_in(folder) == [expected, *(f"{expected}{suffix}" for suffix in side_files)]
        assert list(folder.glob(".rsync*")) == []
    assert rows_in(folder / expected) == [("1",), ("7",)]


@needs_rsync
def test_rsync_pull_database_into_a_new_folder(remote_home, tmp_path, config):
    (remote_home / "x.db").write_bytes(b"games")
    assert rsync_pull("node", 22, "x.db", f"{tmp_path}/new/", config)
    assert names_in(tmp_path / "new") == ["x.db"]


@needs_rsync
def test_rsync_pull_drops_the_wal_file_of_a_replaced_database(remote_home, tmp_path, config):
    new = _make_games_db(remote_home / "x.db", {"0": 10, "1": 10}).read_bytes()
    _make_games_db(tmp_path / "copy.db", {"0": 10})
    (tmp_path / "copy.db-wal").write_bytes(b"old")
    assert rsync_pull("node", 22, "x.db", tmp_path / "copy.db", config)
    assert (tmp_path / "copy.db").read_bytes() == new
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
        connection.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        connection.execute("INSERT INTO games VALUES ('1')")
        for suffix in ("", "-wal"):
            shutil.copy(f"{source}{suffix}", f"{path}{suffix}")
        connection.close()


@pytest.fixture
def closed_database(tmp_path):
    """A database without side files, big enough for several chunks."""
    path = tmp_path / "data" / "x.db"
    path.parent.mkdir()
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
    connection.execute("INSERT INTO games VALUES ('1')")
    connection.execute("INSERT INTO games VALUES ('8')")
    connection.execute("CREATE TABLE filler AS SELECT randomblob(1500000)")
    connection.commit()
    connection.close()
    return path


def test_old_side_files_change_a_new_database(tmp_path, closed_database):
    """The reason for the tests below."""
    leave_old_database(tmp_path / "x.db")
    shutil.copy(closed_database, tmp_path / "x.db")
    assert rows_in(tmp_path / "x.db") == [("1",)]


@pytest.mark.parametrize("push", PUSHES)
@pytest.mark.parametrize("in_use", [False, True])
def test_push_replaces_the_side_files_too(remote_home, closed_database, database, config, push, in_use):
    target = remote_home / "games" / "x.db"
    leave_old_database(target)
    source, rows = (database, [("1",), ("7",)]) if in_use else (closed_database, [("1",), ("8",)])
    for _ in range(2):  # The second push has nothing to do
        pushed = push(source, "node", 22, "~/games/x.db", config)
        assert pushed.success, pushed.error
        assert names_in(remote_home) == ["games/x.db"]
    assert rows_in(target) == rows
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
    assert rows_in(target) == [("1",)]


def test_copy_that_is_not_complete_is_not_put_in_place(remote_home, closed_database):
    target = remote_home / "x.db"
    leave_old_database(target)
    digest = file_md5(closed_database)
    Path(staged_path(str(target), digest)).write_bytes(closed_database.read_bytes()[:-1])
    assert subprocess.run(["sh", "-c", install_command(str(target), digest)]).returncode != 0
    assert rows_in(target) == [("1",)]


@pytest.mark.parametrize("deleted", range(5))
def test_switch_that_stops_halfway(remote_home, tmp_path, closed_database, config, deleted):
    target = remote_home / "x.db"
    leave_old_database(target)
    for suffix in SIDE_FILES:
        Path(f"{target}{suffix}").touch()
    digest = file_md5(closed_database)
    shutil.copy(closed_database, staged_path(str(target), digest))
    # The node goes down after deleting this many files (inside the locked python3 switch)
    python = tmp_path / "tools" / "python3"
    works = python.read_text()
    stopper = tmp_path / "stop_halfway.py"
    stopper.write_text(
        "import os, sys\n"
        f"left = {deleted}\n"
        "real_unlink = os.unlink\n"
        "def stop_unlink(path):\n"
        "    global left\n"
        "    if left <= 0:\n"
        "        os._exit(1)\n"
        "    left -= 1\n"
        "    real_unlink(path)\n"
        "os.unlink = stop_unlink\n"
        "real_replace = os.replace\n"
        "os.replace = lambda src, dst: os._exit(1) if dst.endswith('/x.db') else real_replace(src, dst)\n"
        "code = sys.argv[2]\n"
        "sys.argv = ['-c', *sys.argv[3:]]\n"
        "exec(compile(code, '<install>', 'exec'), {'__name__': '__main__'})\n"
    )
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{stopper}" "$@"\n')
    python.chmod(0o755)
    assert subprocess.run(["sh", "-c", install_command("~/x.db", digest)]).returncode != 0

    left = [suffix for suffix in ("", *SIDE_FILES) if Path(f"{target}{suffix}").exists()]
    assert left == ["", *SIDE_FILES][deleted:]
    if deleted == 0:
        assert rows_in(target) == [("1",)]
    else:
        assert not target.exists()

    python.write_text(works)
    assert base64_push(closed_database, "node", 22, "~/x.db", config)
    assert names_in(remote_home) == ["x.db"]
    assert rows_in(target) == [("1",), ("8",)]


def test_push_leaves_a_database_in_use_alone_if_it_is_the_same(remote_home, closed_database, config):
    shutil.copy(closed_database, remote_home / "x.db")
    before = (remote_home / "x.db").stat()
    pushed = scp_push(closed_database, "node", 22, "x.db", config)
    assert pushed.success, pushed.error
    after = (remote_home / "x.db").stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


@pytest.mark.parametrize("arrived", ["just now", "long ago"])
def test_push_deletes_old_copies_that_were_never_finished(remote_home, tmp_path, closed_database, config, arrived):
    old = remote_home / f".x.db.{'0' * 12}.push"
    recent = remote_home / f".x.db.{'1' * 12}.push"
    other = remote_home / f".y.db.{'0' * 12}.push"
    for path in (old, recent, other):
        path.write_bytes(b"half")
    os.utime(old, (0, 0))  # As rsync does if the source is old. That doesn't count
    if arrived == "long ago":
        # The arrival time can't be changed, so find looks for the opposite
        find = tmp_path / "tools" / "find"
        find.write_text(f'#!/bin/bash\nexec {shutil.which("find")} "${{@/#+60/-60}}"\n')
        find.chmod(0o755)
    assert scp_push(closed_database, "node", 22, "x.db", config)
    kept = [old.name, recent.name] if arrived == "just now" else []
    assert names_in(remote_home) == sorted([*kept, other.name, "x.db"])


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
    assert rows_in(target) == [("1",), ("8",)]


@pytest.mark.parametrize("method", BROADCASTS)
def test_broadcast_that_stops_leaves_the_old_database_alone(remote_home, tmp_path, broadcast, method):
    target = remote_home / "games" / "synced" / "x.db"
    leave_old_database(target)
    (tmp_path / "tools" / "python3").write_text("#!/bin/sh\nexit 1\n")
    (tmp_path / "tools" / "python3").chmod(0o755)
    result = broadcast(method)
    assert not (result and result["success"])
    assert rows_in(target) == [("1",)]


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
    assert rows_in(target) == [("1",), ("8",)]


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
    assert list(found) == ["own.db"] + ["synced/a/x.db", "synced/b/x.db"] * has_synced
    assert list_databases("~/none") == {}


@needs_rsync
def test_push_during_which_a_game_is_saved_leaves_no_copy(remote_home, tmp_path):
    """Each such push would leave a whole database under another name."""
    source = _make_games_db(tmp_path / "x.db", {"0": 10})
    before = source.read_bytes()
    target = remote_home / "games" / "synced" / "x.db"

    def save_game():
        with closing(sqlite3.connect(source)) as connection:
            connection.execute("INSERT INTO games SELECT COUNT(*), 10 FROM games")
            connection.commit()

    push = partial(push_database, source, "user@node", "~/games/synced/x.db", "ssh", ["-a"], 60)
    assert asyncio.run(push()) == (0, b"")

    def digest_then_save(path):
        digest = file_md5(path)
        save_game()
        return digest

    save_game()
    with patch("app.utils.remote_database.file_md5", new=digest_then_save):
        for _ in range(2):
            returncode, _stderr = asyncio.run(push())
            assert returncode
    assert files_in(remote_home) == [target]
    assert target.read_bytes() == before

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
    replace_md5(tmp_path, ["md5sum", "md5"], script)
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


# =============================================================================
# Item 1 (Batch 20): A copy with fewer games never replaces one with more
# =============================================================================


def _make_games_db(path: Path, games: dict[str, int], *, wal: bool = False) -> Path:
    """Create a SQLite database with (game_id, total_moves) rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        if wal:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, total_moves INTEGER)")
        conn.executemany("INSERT INTO games VALUES (?, ?)", games.items())
        conn.commit()
    finally:
        conn.close()
    return path


def _make_rating_db(path: Path, ratings: dict[str, float]) -> Path:
    """Create a SQLite database without a games table (e.g., Elo ratings)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE elo_ratings (model_id TEXT PRIMARY KEY, rating REAL)")
        conn.executemany("INSERT INTO elo_ratings VALUES (?, ?)", ratings.items())
        conn.commit()
    finally:
        conn.close()
    return path


def _run_install_shell(
    remote_home: Path,
    target_arg: str,
    staged_source: Path,
    *,
    env_override: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Stage staged_source at staged_path(target_arg, digest) and run install_command()."""
    digest = file_md5(staged_source)
    staged_rel = staged_path(target_arg, digest)
    if staged_rel.startswith("~/"):
        staged_local = remote_home / staged_rel[2:]
    elif os.path.isabs(staged_rel):
        staged_local = Path(staged_rel)
    else:
        staged_local = remote_home / staged_rel
    staged_local.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(staged_source, staged_local)

    env = dict(os.environ)
    env["HOME"] = str(remote_home)
    env.pop("PYTHONPATH", None)  # Prove the remote command does not import app
    if env_override:
        env.update(env_override)
    proc = subprocess.run(
        ["/bin/sh", "-c", install_command(target_arg, digest)],
        cwd=str(remote_home),
        env=env,
        capture_output=True,
        text=True,
    )
    return proc, staged_local


def test_install_refuses_when_target_has_game_lacking_in_staged(remote_home, tmp_path):
    target = _make_games_db(remote_home / "games" / "x.db", {"g1": 10, "g2": 20, "g3": 30})
    staged_src = _make_games_db(tmp_path / "src.db", {"g1": 10})
    before = target.read_bytes()

    proc, staged_local = _run_install_shell(remote_home, "~/games/x.db", staged_src)

    assert proc.returncode != 0
    assert REPLACEMENT_REFUSED_PREFIX in proc.stderr
    assert "2" in proc.stderr
    assert not staged_local.exists()
    assert target.read_bytes() == before


def test_install_refuses_when_staged_has_same_games_with_fewer_moves(remote_home, tmp_path):
    target = _make_games_db(remote_home / "games" / "x.db", {"g1": 25, "g2": 40})
    staged_src = _make_games_db(tmp_path / "src.db", {"g1": 25, "g2": 15})
    before = target.read_bytes()

    proc, staged_local = _run_install_shell(remote_home, "~/games/x.db", staged_src)

    assert proc.returncode != 0
    assert REPLACEMENT_REFUSED_PREFIX in proc.stderr
    assert "1" in proc.stderr
    assert not staged_local.exists()
    assert target.read_bytes() == before


def test_install_succeeds_when_staged_has_all_games_and_more_and_is_idempotent(remote_home, tmp_path):
    target = _make_games_db(remote_home / "games" / "x.db", {"g1": 10, "g2": 20})
    staged_src = _make_games_db(tmp_path / "src.db", {"g1": 10, "g2": 25, "g3": 30})
    digest = file_md5(staged_src)

    proc1, staged_local = _run_install_shell(remote_home, "~/games/x.db", staged_src)
    assert proc1.returncode == 0, proc1.stderr
    assert not staged_local.exists()
    assert rows_in(target) == [("g1",), ("g2",), ("g3",)]

    # Running the command twice after it already succeeded still succeeds
    env = dict(os.environ)
    env["HOME"] = str(remote_home)
    env.pop("PYTHONPATH", None)
    proc2 = subprocess.run(
        ["/bin/sh", "-c", install_command("~/games/x.db", digest)],
        cwd=str(remote_home),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert rows_in(target) == [("g1",), ("g2",), ("g3",)]


def test_install_succeeds_with_no_target_and_with_zero_byte_target_without_sidecars(remote_home, tmp_path):
    staged_src = _make_games_db(tmp_path / "src.db", {"g1": 12})

    # No target
    proc, staged_local = _run_install_shell(remote_home, "~/games/fresh.db", staged_src)
    assert proc.returncode == 0, proc.stderr
    assert not staged_local.exists()
    assert rows_in(remote_home / "games" / "fresh.db") == [("g1",)]

    # 0-byte target without side files
    empty = remote_home / "games" / "empty.db"
    empty.write_bytes(b"")
    proc2, staged_local2 = _run_install_shell(remote_home, "~/games/empty.db", staged_src)
    assert proc2.returncode == 0, proc2.stderr
    assert not staged_local2.exists()
    assert rows_in(empty) == [("g1",)]

    # 0-byte target WITH a -wal side file must NOT be replaced or opened
    empty_wal = remote_home / "games" / "empty_wal.db"
    empty_wal.write_bytes(b"")
    wal = remote_home / "games" / "empty_wal.db-wal"
    wal.write_bytes(b"unsaved-wal-bytes")
    proc3, staged_local3 = _run_install_shell(remote_home, "~/games/empty_wal.db", staged_src)
    assert proc3.returncode != 0
    assert REPLACEMENT_REFUSED_PREFIX in proc3.stderr
    assert staged_local3.exists()
    assert empty_wal.read_bytes() == b""
    assert wal.read_bytes() == b"unsaved-wal-bytes"


def test_install_refuses_when_target_is_damaged(remote_home, tmp_path):
    target = remote_home / "games" / "damaged.db"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"not a sqlite database at all")
    staged_src = _make_games_db(tmp_path / "src.db", {"g1": 10})

    proc, staged_local = _run_install_shell(remote_home, "~/games/damaged.db", staged_src)
    assert proc.returncode != 0
    assert REPLACEMENT_REFUSED_PREFIX in proc.stderr
    assert staged_local.exists()
    assert target.read_bytes() == b"not a sqlite database at all"


def test_install_refuses_a_database_that_is_locked(remote_home, tmp_path):
    """It may be in the middle of a change, so it can't be read as if nobody used it."""
    target = _make_games_db(remote_home / "x.db", {"g1": 10})
    staged = _make_games_db(tmp_path / "x.db", {"g1": 10, "g2": 20})
    connect = sqlite3.connect
    with (
        closing(connect(target, isolation_level=None)) as writer,
        patch("sqlite3.connect", new=lambda *args, timeout, **kwargs: connect(*args, **kwargs, timeout=0)),
    ):
        writer.execute("PRAGMA journal_mode=MEMORY")
        writer.execute("BEGIN EXCLUSIVE")
        assert "locked" in check_database_replacement(str(staged), str(target))
    assert check_database_replacement(str(staged), str(target)) is None


def test_install_counts_games_only_in_target_wal_without_modifying_target(remote_home, tmp_path):
    target = remote_home / "games" / "wal_only.db"
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = sqlite3.connect(target, isolation_level=None)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, total_moves INTEGER)")
    writer.execute("INSERT INTO games VALUES ('g1', 10)")
    reader = sqlite3.connect(target, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM games").fetchall()
    # g2 lives ONLY in target-wal because reader holds an open snapshot
    writer.execute("INSERT INTO games VALUES ('g2', 20)")

    try:
        before_db = target.read_bytes()
        before_wal = Path(f"{target}-wal").read_bytes()
        assert len(before_wal) > 0

        # Staged copy lacks g2 (which is only in -wal) -> MUST refuse
        lacking = _make_games_db(tmp_path / "lacking.db", {"g1": 10})
        proc, staged_local = _run_install_shell(remote_home, "~/games/wal_only.db", lacking)
        assert proc.returncode != 0
        assert REPLACEMENT_REFUSED_PREFIX in proc.stderr
        assert "1" in proc.stderr
        assert not staged_local.exists()
        assert target.read_bytes() == before_db
        assert Path(f"{target}-wal").read_bytes() == before_wal
    finally:
        reader.close()
        writer.close()

    # Staged copy HAS both g1 and g2 -> allowed
    fuller = _make_games_db(tmp_path / "fuller.db", {"g1": 10, "g2": 20, "g3": 30})
    proc2, staged_local2 = _run_install_shell(remote_home, "~/games/wal_only.db", fuller)
    assert proc2.returncode == 0, proc2.stderr
    assert not staged_local2.exists()
    assert rows_in(target) == [("g1",), ("g2",), ("g3",)]


def test_install_replaces_rating_database_without_games_table(remote_home, tmp_path):
    target = _make_rating_db(remote_home / "elo.db", {"model-a": 1500.0, "model-b": 1600.0})
    staged_src = _make_rating_db(tmp_path / "new_elo.db", {"model-c": 1700.0})

    proc, staged_local = _run_install_shell(remote_home, "~/elo.db", staged_src)
    assert proc.returncode == 0, proc.stderr
    assert not staged_local.exists()
    conn = sqlite3.connect(target)
    try:
        assert conn.execute("SELECT model_id, rating FROM elo_ratings").fetchall() == [("model-c", 1700.0)]
    finally:
        conn.close()


@pytest.mark.parametrize(
    "rel_target",
    [
        "~/new folder/with space.db",
        "~/new folder/a'; touch pwned; 'b.db",
        '~/new folder/a"; touch pwned; "b.db',
    ],
)
def test_install_handles_names_with_quotes_and_spaces_safely(remote_home, tmp_path, rel_target):
    target_local = remote_home / rel_target.removeprefix("~/")
    _make_games_db(target_local, {"g1": 10, "g2": 20})

    # Refusal path with hostile filename must not execute embedded commands
    smaller = _make_games_db(tmp_path / "smaller.db", {"g1": 10})
    proc_refuse, staged_refuse = _run_install_shell(remote_home, rel_target, smaller)
    assert proc_refuse.returncode != 0
    assert REPLACEMENT_REFUSED_PREFIX in proc_refuse.stderr
    assert not staged_refuse.exists()
    assert not (remote_home / "pwned").exists()
    assert rows_in(target_local) == [("g1",), ("g2",)]

    # Superset path with hostile filename must replace safely and not create pwned
    larger = _make_games_db(tmp_path / "larger.db", {"g1": 10, "g2": 20, "g3": 30})
    proc_ok, staged_ok = _run_install_shell(remote_home, rel_target, larger)
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert not staged_ok.exists()
    assert not (remote_home / "pwned").exists()
    assert rows_in(target_local) == [("g1",), ("g2",), ("g3",)]


def test_install_keeps_the_copy_if_the_check_crashes(remote_home, tmp_path):
    target = _make_games_db(remote_home / "x.db", {"g1": 10})
    before = target.read_bytes()
    source = _make_games_db(tmp_path / "x.db", {"g1": 10, "g2": 20})
    python = tmp_path / "tools" / "python3"
    works = python.read_text()
    push = partial(push_database, source, "user@node", "~/x.db", "ssh", ["-a"], 60)

    python.write_text("#!/bin/sh\necho out of memory >&2\nexit 1\n")
    returncode, stderr = asyncio.run(push())
    assert returncode
    assert b"out of memory" in stderr
    staged = Path(staged_path(str(target), file_md5(source)))
    assert set(files_in(remote_home)) == {target, staged}
    assert target.read_bytes() == before
    assert staged.read_bytes() == source.read_bytes()

    python.write_text(works)
    assert asyncio.run(push()) == (0, b"")
    assert files_in(remote_home) == [target]
    assert target.read_bytes() == source.read_bytes()


def test_install_refuses_when_python3_is_missing(remote_home, tmp_path):
    target = _make_games_db(remote_home / "games" / "x.db", {"g1": 10})
    staged_src = _make_games_db(tmp_path / "src.db", {"g1": 10, "g2": 20})
    before = target.read_bytes()

    # Build a PATH with standard POSIX tools (sh, rm, mv, cut, md5/md5sum) but NO python3
    no_py_bin = tmp_path / "no_py_bin"
    no_py_bin.mkdir()
    for tool in ("rm", "mv", "cut", "md5", "md5sum", "sh"):
        found = shutil.which(tool)
        if found:
            (no_py_bin / tool).symlink_to(found)

    proc, staged_local = _run_install_shell(
        remote_home,
        "~/games/x.db",
        staged_src,
        env_override={"PATH": str(no_py_bin)},
    )
    assert proc.returncode != 0
    assert REPLACEMENT_REFUSED_PREFIX in proc.stderr
    assert "python3" in proc.stderr
    assert staged_local.exists()
    assert target.read_bytes() == before


def test_replace_database_refuses_missing_games(tmp_path):
    target = _make_games_db(tmp_path / "target.db", {"g1": 10, "g2": 20})
    staged = _make_games_db(tmp_path / "staged.db", {"g1": 10})
    before = target.read_bytes()

    with pytest.raises(DatabaseReplacementRefusedError) as exc_info:
        replace_database(staged, target)
    assert REPLACEMENT_REFUSED_PREFIX in str(exc_info.value)
    assert "1 target games" in str(exc_info.value)
    assert target.read_bytes() == before


@needs_rsync
@pytest.mark.parametrize("fault", ["locked", "damaged"])
def test_copy_stays_if_the_target_cannot_be_read(remote_home, tmp_path, fault):
    target = _make_games_db(remote_home / "x.db", {"g1": 10})
    if fault == "damaged":
        target.write_bytes(b"not a database")
    source = _make_games_db(tmp_path / "x.db", {"g1": 10, "g2": 20})
    push = partial(push_database, source, "user@node", "~/x.db", "ssh", ["-a"], 60)
    python = tmp_path / "tools" / "python3"
    impatient = python.read_text().replace('"$@"', '-c "$(printf %s "$2" | sed s/timeout=30.0/timeout=0/)" "$3" "$4"')
    python.write_text(impatient)
    with closing(sqlite3.connect(target, isolation_level=None)) as writer:
        if fault == "locked":
            writer.execute("BEGIN EXCLUSIVE")
        with pytest.raises(DatabaseReplacementRefusedError, match=fault if fault == "locked" else "not a database"):
            asyncio.run(push())
        staged = Path(staged_path(str(target), file_md5(source)))
        assert staged.read_bytes() == source.read_bytes()
    if fault == "locked":
        assert asyncio.run(push()) == (0, b"")
        assert files_in(remote_home) == [target]


def _make_full_db(path: Path, status: str, moves: int, *, table: bool = True) -> Path:
    """Make a database with a good game, and with another whose moves may be gone.

    "stopped" is a game that was saved at the move limit, "active" one that is still played.
    """
    completed_at = None if status == "active" else "2026-01-01"
    path.unlink(missing_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, game_status TEXT, total_moves INTEGER, completed_at TEXT)")
        conn.execute("INSERT INTO games VALUES ('good', 'completed', 1, '2026-01-01')")
        if status:
            saved_status = "active" if status == "stopped" else status
            conn.execute("INSERT INTO games VALUES ('other', ?, 3, ?)", (saved_status, completed_at))
        if table:
            conn.execute("CREATE TABLE game_moves (game_id TEXT, move_number INTEGER)")
            conn.execute("INSERT INTO game_moves VALUES ('good', 1)")
            conn.executemany("INSERT INTO game_moves VALUES ('other', ?)", [(number,) for number in range(moves)])
        conn.commit()
    return path


@pytest.mark.parametrize(
    ("old", "new", "allowed"),
    [
        (("completed", 3), ("completed", 3), True),
        (("completed", 3), ("completed", 0), False),
        (("completed", 3), ("completed", 2), False),
        (("completed", 3), ("active", 3), False),
        (("completed", 3), ("", 0), False),
        (("abandoned", 3), ("", 0), False),
        (("active", 3), ("", 0), True),
        (("active", 3), ("completed", 3), True),
        (("stopped", 3), ("", 0), False),
        (("stopped", 3), ("stopped", 0), False),
        (("stopped", 3), ("stopped", 3), True),
        (("completed", 3), ("stopped", 3), True),
    ],
)
def test_only_a_finished_game_with_all_its_moves_blocks(tmp_path, old, new, allowed):
    target = _make_full_db(tmp_path / "old.db", *old)
    staged = _make_full_db(tmp_path / "new.db", *new)
    refusal = check_database_replacement(str(staged), str(target))
    if allowed:
        assert refusal is None
    else:
        assert "1 target games missing or shorter" in refusal


def test_every_game_counts_if_none_has_an_end_time(tmp_path):
    target = _make_full_db(tmp_path / "old.db", "active", 3)
    staged = _make_full_db(tmp_path / "new.db", "", 0)
    for path in (target, staged):
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("ALTER TABLE games RENAME COLUMN completed_at TO other")
    assert "1 target games missing or shorter" in check_database_replacement(str(staged), str(target))


def test_copy_without_a_table_for_moves_is_refused(tmp_path):
    target = _make_full_db(tmp_path / "old.db", "completed", 3)
    staged = _make_full_db(tmp_path / "new.db", "completed", 0, table=False)
    assert "2 target games missing or shorter" in check_database_replacement(str(staged), str(target))
    assert check_database_replacement(str(target), str(staged)) is None


def _make_moves_db(path: Path, columns: str, *rows: str) -> Path:
    path.unlink(missing_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, total_moves INTEGER)")
        conn.execute("INSERT INTO games VALUES ('g', 2)")
        conn.execute(f"CREATE TABLE game_moves (game_id TEXT, {columns})")
        conn.executemany("INSERT INTO game_moves VALUES ('g', ?)", [(row,) for row in rows])
        conn.commit()
    return path


@pytest.mark.parametrize(
    ("old", "new", "allowed"),
    [
        (("move_json", "{}", "{}"), ("move_json", "{}", "{}"), True),
        (("move_json", "{}", "{}"), ("move_json", "{}", ""), False),
        (("move_json", "{}", "{}"), ("move_json", None, None), False),
        (("move_json", "{}", "{}"), ("other", "{}", "{}"), False),
        (("move_json", "", None), ("move_json", "", None), True),
        (("other", "{}", "{}"), ("move_json", "{}", "{}"), True),
        (("other", "{}", "{}"), ("other", "{}"), False),
    ],
)
def test_rows_without_a_move_do_not_count(tmp_path, old, new, allowed):
    target = _make_moves_db(tmp_path / "old.db", *old)
    staged = _make_moves_db(tmp_path / "new.db", *new)
    assert (check_database_replacement(str(staged), str(target)) is None) is allowed


@needs_rsync
def test_killed_check_is_not_a_refusal(remote_home, tmp_path):
    """bash prints the whole command then, with the source of the check in it."""
    target = _make_games_db(remote_home / "x.db", {"g1": 10})
    source = _make_games_db(tmp_path / "x.db", {"g1": 10, "g2": 20})
    assert REPLACEMENT_REFUSED_PREFIX not in install_command(str(target), file_md5(source))
    ssh = tmp_path / "tools" / "ssh"
    ssh.write_text(ssh.read_text().replace("exec /bin/sh -c", "exec /bin/bash -c"))
    (tmp_path / "tools" / "python3").write_text("#!/bin/sh\nkill -9 $$\n")
    returncode, stderr = asyncio.run(push_database(source, "user@node", "~/x.db", "ssh", ["-a"], 60))
    assert returncode
    assert b"check_database_replacement" in stderr
    assert set(files_in(remote_home)) == {target, Path(staged_path(str(target), file_md5(source)))}


def test_replace_database_refuses_a_damaged_copy(tmp_path):
    """The table of the games can still be readable, so comparing the games is not enough."""
    target = _make_games_db(tmp_path / "target.db", {"g1": 10})
    before = target.read_bytes()
    staged = _make_games_db(tmp_path / "staged.db", {"g1": 10, "g2": 20})
    with closing(sqlite3.connect(staged)) as conn:
        conn.execute("CREATE TABLE more AS SELECT 1")
        conn.commit()
    damaged = bytearray(staged.read_bytes())
    damaged[-4096:] = bytes(4096)
    staged.write_bytes(damaged)
    assert check_database_replacement(str(staged), str(target)) is None
    # Not a refusal, as another way of sending it may work
    with pytest.raises(sqlite3.DatabaseError, match="is damaged"):
        replace_database(staged, target)
    assert target.read_bytes() == before

    # Later copies could not be compared with it
    with pytest.raises(sqlite3.DatabaseError, match="is damaged"):
        replace_database(staged, tmp_path / "new.db")
    assert not (tmp_path / "new.db").exists()


def test_cancelled_transfer_loses_no_database(tmp_path):
    """The thread that replaces it goes on, so its files must not be deleted before it is done."""
    target = _make_games_db(tmp_path / "games" / "x.db", {"g1": 10})
    source = _make_games_db(tmp_path / "source.db", {"g1": 10, "g2": 20})
    is_checking = threading.Event()

    def check_slowly(*args):
        refusal = check_database_replacement(*args)
        is_checking.set()
        time.sleep(0.5)
        return refusal

    async def receive(request, _transports):
        shutil.copy(source, request.target_path)
        return TransferResult(success=True)

    async def cancel_twice():
        transfer = ResilientTransfer()
        with patch.object(transfer, "_transfer", new=receive):
            task = asyncio.create_task(transfer.transfer(TransferRequest("node", "x.db", target)))
            while not is_checking.is_set():
                await asyncio.sleep(0.01)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0.05)
            with pytest.raises(asyncio.CancelledError):
                await task

    with patch("app.utils.remote_database.check_database_replacement", new=check_slowly):
        asyncio.run(cancel_twice())
    assert rows_in(target) == [("g1",), ("g2",)]
    assert files_in(target.parent) == [target]


def test_transfer_push_passes_refusal_reason_without_retrying_install(remote_home, tmp_path):
    target = _make_games_db(remote_home / "games" / "x.db", {"g1": 10, "g2": 20})
    smaller = _make_games_db(tmp_path / "smaller.db", {"g1": 10})
    before = target.read_bytes()
    retry_cfg = TransferConfig(max_retries=3, retry_delay=0)

    with patch("scripts.lib.transfer._run_on_node", wraps=transfer._run_on_node) as run_spy:
        result = base64_push(smaller, "node", 22, "~/games/x.db", retry_cfg)

    assert not result.success
    assert REPLACEMENT_REFUSED_PREFIX in result.error
    assert "1" in result.error
    assert target.read_bytes() == before
    # Not tried again, as the answer would be the same
    install_calls = [c for c in run_spy.call_args_list if "check_database_replacement" in c.args[2]]
    assert len(install_calls) == 1


@needs_rsync
def test_broadcast_refusal_logs_once_and_skips_repeat_until_content_changes(remote_home, tmp_path, monkeypatch, caplog):
    target = _make_games_db(remote_home / "games" / "synced" / "x.db", {"g1": 10, "g2": 20})
    smaller = _make_games_db(tmp_path / "source" / "x.db", {"g1": 10})
    before = target.read_bytes()

    monkeypatch.setattr("app.config.node_identity.get_tailscale_ip", lambda: None)
    monkeypatch.setattr(
        "app.config.cluster_config.get_cluster_nodes",
        lambda: {"node": MagicMock(ssh_user="me", get_storage_path=lambda _: str(remote_home / "games"))},
    )
    monkeypatch.setattr(
        "app.coordination.rsync_command_builder.trigger_remote_pull", AsyncMock(return_value=False)
    )

    sync = Broadcast()
    target_info = {"node_id": "node", "host": "node"}

    with (
        caplog.at_level("WARNING"),
        patch(
            "app.coordination.sync_push_mixin.push_database",
            wraps=push_database,
        ) as push_spy,
    ):
        res1 = asyncio.run(sync.sync_to_target_with_retry(smaller, target_info, max_retries=3))
        # The first push compacted the file, so it counts as changed once
        for _ in range(3):
            res2 = asyncio.run(sync.sync_to_target_with_retry(smaller, target_info, max_retries=3))

    assert not res1["success"]
    assert REPLACEMENT_REFUSED_PREFIX in res1["error"]
    assert not res2["success"]
    assert push_spy.await_count == 2
    assert target.read_bytes() == before
    refusal_warnings = [r for r in caplog.records if r.levelname == "WARNING" and REPLACEMENT_REFUSED_PREFIX in r.message]
    assert len(refusal_warnings) == 2

    # A game saved during a push that is refused goes with the next one
    def save_game(database):
        with closing(sqlite3.connect(database)) as connection:
            connection.execute("INSERT INTO games SELECT 'new' || COUNT(*), 5 FROM games")
            connection.commit()

    async def save_during_push(database, *args):
        try:
            return await push_database(database, *args)
        finally:
            save_game(database)

    save_game(smaller)
    with patch("app.coordination.sync_push_mixin.push_database", side_effect=save_during_push) as push_spy:
        for _ in range(2):
            assert not asyncio.run(sync.sync_to_target_with_retry(smaller, target_info, max_retries=3))["success"]
    assert push_spy.await_count == 2

    # The games there may have been collected in the meantime
    with (
        patch("app.coordination.sync_mixin_base.REFUSED_PUSH_PAUSE", 0),
        patch("app.coordination.sync_push_mixin.push_database", wraps=push_database) as push_spy,
    ):
        assert not asyncio.run(sync.sync_to_target_with_retry(smaller, target_info, max_retries=3))["success"]
    assert push_spy.await_count == 1

    # Add the missing game to source -> content changed -> now tried again and succeeds
    conn = sqlite3.connect(smaller)
    conn.execute("INSERT INTO games VALUES ('g2', 20)")
    conn.execute("INSERT INTO games VALUES ('g3', 30)")
    conn.commit()
    conn.close()

    res3 = asyncio.run(sync.sync_to_target_with_retry(smaller, target_info, max_retries=3))
    assert res3["success"], res3
    assert {("g1",), ("g2",), ("g3",)} < set(rows_in(target))


@needs_rsync
@pytest.mark.parametrize("cancel", [False, True])
def test_stopped_pull_leaves_no_late_file(remote_home, tmp_path, closed_database, cancel):
    """The way that is tried next writes to the same place."""
    shutil.copy(closed_database, remote_home / "x.db")
    ssh = tmp_path / "tools" / "ssh"
    ssh.write_text(ssh.read_text().replace("exec /bin/sh", "sleep 1; exec /bin/sh"))
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    daemon = _make_sender(tmp_path)

    async def pull():
        pulling = asyncio.create_task(daemon._rsync_pull("node", "user", "key", "~", "x.db", incoming))
        if cancel:
            await asyncio.sleep(0.5)
            pulling.cancel()
        await asyncio.wait([pulling])
        assert pulling.cancelled() is cancel
        await asyncio.sleep(1.5)

    def run_shortly(cmd, timeout):
        return _run_command(cmd, timeout if cancel else 0.5)

    with (
        patch("app.coordination.rsync_command_builder.should_use_rsync", return_value=True),
        patch("app.coordination.sync_pull_mixin._run_command", new=run_shortly),
        patch.object(daemon, "_robust_pull_fallback", AsyncMock(return_value=None)) as fallback,
    ):
        asyncio.run(pull())
    assert fallback.await_count == (not cancel)
    assert files_in(incoming) == []


def test_run_command_stops_a_program_that_ignores_the_first_signal(tmp_path):
    ticks = tmp_path / "ticks"
    script = f"trap '' TERM; for i in $(seq 200); do echo >> {ticks}; sleep 0.1; done"
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(_run_command(["sh", "-c", script], 0.5))
    size = ticks.stat().st_size
    assert size
    time.sleep(0.5)
    assert ticks.stat().st_size == size


def test_run_command_leaves_no_program_running_if_cancelled_twice(tmp_path):
    ticks = tmp_path / "ticks"
    script = f"trap '' TERM; for i in $(seq 200); do echo >> {ticks}; sleep 0.1; done"

    async def cancel_twice():
        running = asyncio.create_task(_run_command(["sh", "-c", script], 60))
        for _ in range(2):
            await asyncio.sleep(0.5)
            running.cancel()
        await asyncio.wait([running])
        assert running.cancelled()

    asyncio.run(cancel_twice())
    size = ticks.stat().st_size
    assert size
    time.sleep(0.5)
    assert ticks.stat().st_size == size


@pytest.mark.parametrize("script", BROKEN_MD5.values(), ids=BROKEN_MD5)
def test_sha256_of_a_remote_file_is_right_or_missing(remote_home, tmp_path, script):
    """Another value would mean that a good copy is damaged."""
    file = remote_home / "x.db"
    file.write_bytes(b"games" * 1000)
    replace_md5(tmp_path, ["sha256sum"], script)
    host = HostConfig(name="node", ssh_host="node", ssh_user="user")
    checksum = _fetch_remote_checksum(host, "~/x.db")
    assert checksum in (hashlib.sha256(file.read_bytes()).hexdigest(), None)
    assert checksum or script != BROKEN_MD5["missing"]


def test_transfer_does_not_block_the_program(remote_home, tmp_path):
    _make_games_db(remote_home / "x.db", {"g1": 10})
    ssh = tmp_path / "tools" / "ssh"
    ssh.write_text(ssh.read_text().replace("exec /bin/sh", "sleep 0.5; exec /bin/sh"))
    host = HostConfig(name="node", ssh_host="node", ssh_user="user")
    pauses = []

    async def transfer():
        async def watch():
            while True:
                start = time.monotonic()
                await asyncio.sleep(0.01)
                pauses.append(time.monotonic() - start)

        watching = asyncio.create_task(watch())
        request = TransferRequest("node", "~/x.db", tmp_path / "x.db", file_type="db")
        result = await ResilientTransfer().transfer(request, transports=["base64"])
        watching.cancel()
        return result

    with patch("app.distributed.hosts.load_remote_hosts", return_value={"node": host}):
        assert asyncio.run(transfer()).success
    assert max(pauses) < 0.4


@needs_rsync
def test_cancelled_transfer_leaves_no_late_folder(remote_home, tmp_path):
    _make_games_db(remote_home / "x.db", {"g1": 10})
    host = HostConfig(name="node", ssh_host="node", ssh_user="user")
    request = TransferRequest("node", "~/x.db", tmp_path / "pulled" / "x.db", file_type="db")
    transfer = ResilientTransfer()
    started = threading.Event()

    def fetch_slowly(*_args, **_kwargs):
        started.set()
        time.sleep(0.5)

    async def cancel():
        transferring = asyncio.create_task(transfer.transfer(request, transports=["rsync_verified"]))
        await asyncio.to_thread(started.wait, 10)
        transferring.cancel()
        await asyncio.wait([transferring])
        assert transferring.cancelled()

    with (
        patch("app.distributed.hosts.load_remote_hosts", return_value={"node": host}),
        patch.object(transfer, "_fetch_remote_checksum", AsyncMock(return_value=None)),
        patch.object(sync_utils, "_fetch_remote_checksum", new=fetch_slowly),
    ):
        asyncio.run(cancel())  # Waits for the thread too
    assert started.is_set()
    assert list((tmp_path / "pulled").iterdir()) == []


@needs_rsync
@pytest.mark.parametrize("transport", ["rsync_verified", "base64"])
def test_transfer_succeeds_if_the_source_changes_after_its_checksum(remote_home, tmp_path, monkeypatch, transport):
    source = _make_games_db(remote_home / "x.db", {"g1": 10})
    monkeypatch.setattr(sync_utils, "QUARANTINE_DIR", tmp_path / "quarantine")
    monkeypatch.setattr(resilient_transfer, "RETRY_DELAY_SECONDS", 0)
    host = HostConfig(name="node", ssh_host="node", ssh_user="user")
    transfer = ResilientTransfer()
    fetch = transfer._fetch_remote_checksum
    checksums = []

    async def fetch_and_change(request):
        checksums.append(await fetch(request))
        if len(checksums) == 1:
            with closing(sqlite3.connect(source)) as conn, conn:
                conn.execute("CREATE TABLE more AS SELECT randomblob(50000)")
        return checksums[-1]

    request = TransferRequest("node", "~/x.db", tmp_path / "pulled" / "x.db", file_type="db")
    with (
        patch("app.distributed.hosts.load_remote_hosts", return_value={"node": host}),
        patch.object(transfer, "_fetch_remote_checksum", new=fetch_and_change),
    ):
        result = asyncio.run(transfer.transfer(request, transports=[transport]))

    assert result.success, result.error
    assert result.verification_passed
    assert result.retries == 1
    assert len(checksums) == 2
    assert files_in(tmp_path / "pulled") == [request.target_path]
    assert request.target_path.read_bytes() == source.read_bytes()
    assert not (tmp_path / "quarantine").exists()


@needs_rsync
def test_rsync_pull_large_file_below_home_uses_resilient_transfer(remote_home, tmp_path, closed_database):

    source = remote_home / "games" / "big.db"
    source.parent.mkdir()
    shutil.copy(closed_database, source)
    # Also verify macOS fallback when sha256sum is absent
    replace_md5(tmp_path, ["sha256sum"], "exit 127")

    daemon = _make_sender(tmp_path)
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    host = HostConfig(name="node", ssh_host="node", ssh_user="user")

    with (
        patch.object(sync_pull_mixin, "LARGE_FILE_THRESHOLD_BYTES", 1),
        patch.object(resilient_transfer, "LARGE_FILE_THRESHOLD", 1),
        patch.object(resilient_transfer, "MAX_RETRIES", 1),
        patch.object(resilient_transfer, "RETRY_DELAY_SECONDS", 0),
        patch("app.distributed.hosts.load_remote_hosts", return_value={"node": host}),
        patch.object(resilient_transfer.ResilientTransfer, "_get_aria2_transport", AsyncMock(return_value=None)),
        patch.object(daemon, "_resilient_pull", wraps=daemon._resilient_pull) as resilient_spy,
    ):
        pulled = asyncio.run(
            daemon._rsync_pull("node", "user", "key", "~/games", "big.db", incoming, source_node="node")
        )

    resilient_spy.assert_awaited_once()
    assert pulled == incoming / "big.db"
    assert pulled.read_bytes() == source.read_bytes()
    assert daemon._sync_stats.databases_verified == 1


@pytest.mark.parametrize("transport", ["base64", "chunked"])
def test_resilient_transfer_ssh_fallbacks_fetch_below_home(remote_home, tmp_path, transport):

    source = _make_games_db(remote_home / "games" / "big.db", {"g1": 10, "g2": 20})
    if transport == "chunked":
        # >5MB so _transfer_via_chunked exercises the dd loop rather than delegating to base64
        with closing(sqlite3.connect(source)) as conn:
            conn.execute("CREATE TABLE filler AS SELECT randomblob(?)", (6 * 1024 * 1024,))
            conn.commit()
        # Keep the real /bin/sh `< ~/games/big.db | base64` redirection while avoiding 6M 1-byte syscalls
        dd = tmp_path / "tools" / "dd"
        dd.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "args = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)\n"
            "data = sys.stdin.buffer.read()\n"
            "skip, count = int(args.get('skip', 0)), int(args.get('count', len(data)))\n"
            "sys.stdout.buffer.write(data[skip:skip + count])\n"
        )
        dd.chmod(0o755)

    target = tmp_path / "pulled" / "big.db"
    host = HostConfig(name="node", ssh_host="node", ssh_user="user")
    rt = ResilientTransfer()

    with (
        patch.object(resilient_transfer, "MAX_RETRIES", 1),
        patch.object(resilient_transfer, "RETRY_DELAY_SECONDS", 0),
        patch("app.distributed.hosts.load_remote_hosts", return_value={"node": host}),
    ):
        result = asyncio.run(
            rt.transfer(
                TransferRequest(
                    source_node="node",
                    source_path="~/games/big.db",
                    target_path=target,
                    file_type="db",
                ),
                transports=[transport],
            )
        )

    assert result.success, result.error
    assert result.verification_passed
    assert result.transport_used == transport
    assert target.read_bytes() == source.read_bytes()


@pytest.fixture(scope="module")
def sample_played_game():
    """A game played to its end, as only a whole game passes the replay check. So all of merge_pulled runs."""
    from app.game_engine import GameEngine
    from app.models import BoardType, GameStatus
    from app.training.initial_state import create_initial_state
    from app.training.search_policy import policy_moves

    rng = random.Random(1)
    initial = state = create_initial_state(BoardType.HEX8, num_players=2)
    moves = []
    while state.game_status == GameStatus.ACTIVE:
        moves.append(rng.choice(policy_moves(state)))
        state = GameEngine.apply_move(state, moves[-1])
    return moves, (initial, state)


def _write_replay_db(path: Path, sample_played_game, games: dict[str, str]) -> Path:
    """Create or append real GameReplayDB games ({game_id: game_status})."""
    from app.db import GameReplayDB

    moves, states = sample_played_game
    path.parent.mkdir(parents=True, exist_ok=True)
    db = GameReplayDB(str(path))
    for game_id in games:
        db.store_game(
            game_id=game_id,
            initial_state=states[0],
            final_state=states[-1],
            moves=moves,
            metadata={"source": "test"},
            store_history_entries=False,  # 20 MB for each game, and large files are pulled in another way
        )
    db.close()
    with closing(sqlite3.connect(path)) as conn, conn:
        for game_id, status in games.items():
            conn.execute("UPDATE games SET game_status = ? WHERE game_id = ?", (status, game_id))
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for suffix in ("-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)
    return path


def _run_pull_round(daemon, tmp_path):
    node = MagicMock(best_ip="node", ssh_user="user", ssh_key="key")
    node.get_storage_path.return_value = "~/ringrift/ai-service/data/games"
    with (
        patch("app.config.cluster_config.get_cluster_nodes", return_value={"node": node}),
        patch("app.coordination.rsync_command_builder.should_use_rsync", return_value=True),
    ):
        return asyncio.run(daemon._pull_from_node("node", base_dir=tmp_path))


@needs_rsync
def test_pull_skips_unchanged_and_fetches_new_db_game(remote_home, tmp_path, sample_played_game):
    remote_db = remote_home / "ringrift" / "ai-service" / "data" / "games" / "selfplay_hex8_2p.db"
    _write_replay_db(remote_db, sample_played_game, {"g1": "completed"})
    daemon = _make_sender(tmp_path)

    with patch.object(daemon, "_rsync_pull", wraps=daemon._rsync_pull) as pull_spy:
        assert _run_pull_round(daemon, tmp_path) == 1
        assert pull_spy.await_count == 1

        # Unchanged remote DB and unchanged canonical -> skipped without rsync
        assert _run_pull_round(daemon, tmp_path) == 0
        assert pull_spy.await_count == 1

        # New game written to remote DB -> fetched and merged
        _write_replay_db(remote_db, sample_played_game, {"g2": "completed"})
        assert _run_pull_round(daemon, tmp_path) == 1
        assert pull_spy.await_count == 2

        # Unchanged again -> skipped
        assert _run_pull_round(daemon, tmp_path) == 0
        assert pull_spy.await_count == 2

    canonical = tmp_path / "data" / "games" / "canonical_hex8_2p.db"
    assert rows_in(canonical) == [("g1",), ("g2",)]


@needs_rsync
def test_pull_of_a_linked_database_leaves_the_file_behind_the_link_alone(remote_home, tmp_path, sample_played_game):
    """The same path often exists on both computers. Here it is the same file."""
    own = _write_replay_db(tmp_path / "own.db", sample_played_game, {"g1": "completed", "running": "active"})
    link = remote_home / "ringrift" / "ai-service" / "data" / "games" / "selfplay_hex8_2p.db"
    link.parent.mkdir(parents=True)
    link.symlink_to(own)
    before = own.read_bytes()
    daemon = _make_sender(tmp_path)

    assert _run_pull_round(daemon, tmp_path) == 1
    [kept] = (tmp_path / "data" / "games" / "pulled" / "node").rglob("*.db")
    assert not kept.is_symlink()
    assert own.read_bytes() == before

    _write_replay_db(own, sample_played_game, {"g2": "completed"})  # The link itself doesn't change
    assert _run_pull_round(daemon, tmp_path) == 1
    assert rows_in(tmp_path / "data" / "games" / "canonical_hex8_2p.db") == [("g1",), ("g2",)]


@needs_rsync
def test_new_games_of_one_database_do_not_fetch_the_others_again(remote_home, tmp_path, sample_played_game):
    games = remote_home / "ringrift" / "ai-service" / "data" / "games"
    for name, played in {"a": {"a": "completed", "running": "active"}, "b": {"b": "completed"}}.items():
        _write_replay_db(games / f"selfplay_hex8_2p_{name}.db", sample_played_game, played)
    daemon = _make_sender(tmp_path)
    fetched = []

    async def pull(*args, **kwargs):
        fetched.append(args[4])
        return await SyncPullMixin._rsync_pull(daemon, *args, **kwargs)

    with patch.object(daemon, "_rsync_pull", new=pull):
        assert _run_pull_round(daemon, tmp_path) == 2
        fetched.clear()
        _write_replay_db(games / "selfplay_hex8_2p_a.db", sample_played_game, {"new": "completed"})
        assert _run_pull_round(daemon, tmp_path) == 1
        assert _run_pull_round(daemon, tmp_path) == 0
    assert fetched == ["selfplay_hex8_2p_a.db"] * 2  # Its running game isn't merged yet
    assert rows_in(tmp_path / "data" / "games" / "canonical_hex8_2p.db") == [("a",), ("b",), ("new",)]


@needs_rsync
def test_pull_fetches_when_new_game_is_only_in_wal(remote_home, tmp_path, sample_played_game):
    remote_db = remote_home / "ringrift" / "ai-service" / "data" / "games" / "selfplay_hex8_2p.db"
    _write_replay_db(remote_db, sample_played_game, {"g1": "completed"})
    daemon = _make_sender(tmp_path)

    with patch.object(daemon, "_rsync_pull", wraps=daemon._rsync_pull) as pull_spy:
        assert _run_pull_round(daemon, tmp_path) == 1
        assert pull_spy.await_count == 1

        before = remote_db.stat()
        with closing(sqlite3.connect(remote_db)) as conn:
            conn.execute("PRAGMA wal_autocheckpoint = 0")
            conn.execute("UPDATE games SET source = 'changed'")
            conn.commit()
            assert remote_db.with_name(remote_db.name + "-wal").stat().st_size
            after = remote_db.stat()
            assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
            _run_pull_round(daemon, tmp_path)
            assert pull_spy.await_count == 2


@needs_rsync
def test_pull_fetches_when_listing_has_no_size_or_time(remote_home, tmp_path, sample_played_game):
    remote_db = remote_home / "ringrift" / "ai-service" / "data" / "games" / "selfplay_hex8_2p.db"
    _write_replay_db(remote_db, sample_played_game, {"g1": "completed"})
    replace_md5(tmp_path, ["stat"], "exit 127")
    daemon = _make_sender(tmp_path)

    with patch.object(daemon, "_rsync_pull", wraps=daemon._rsync_pull) as pull_spy:
        assert _run_pull_round(daemon, tmp_path) == 1
        assert _run_pull_round(daemon, tmp_path) == 0
        assert pull_spy.await_count == 2


@needs_rsync
def test_pull_fetches_again_when_merge_was_incomplete(remote_home, tmp_path, sample_played_game):
    remote_db = remote_home / "ringrift" / "ai-service" / "data" / "games" / "selfplay_hex8_2p.db"
    _write_replay_db(remote_db, sample_played_game, {"finished": "completed", "unfinished": "active"})
    daemon = _make_sender(tmp_path)

    with patch.object(daemon, "_rsync_pull", wraps=daemon._rsync_pull) as pull_spy:
        assert _run_pull_round(daemon, tmp_path) == 1
        assert _run_pull_round(daemon, tmp_path) == 0
        assert pull_spy.await_count == 2


@needs_rsync
def test_pull_forgets_when_canonical_changes_or_is_replaced(remote_home, tmp_path, sample_played_game):
    remote_db = remote_home / "ringrift" / "ai-service" / "data" / "games" / "selfplay_hex8_2p.db"
    _write_replay_db(remote_db, sample_played_game, {"g1": "completed"})
    canonical = tmp_path / "data" / "games" / "canonical_hex8_2p.db"
    daemon = _make_sender(tmp_path)

    with patch.object(daemon, "_rsync_pull", wraps=daemon._rsync_pull) as pull_spy:
        assert _run_pull_round(daemon, tmp_path) == 1
        assert _run_pull_round(daemon, tmp_path) == 0
        assert pull_spy.await_count == 1

        # Replace canonical with a copy missing g1 -> cache forgotten, g1 recovered
        canonical.unlink()
        assert _run_pull_round(daemon, tmp_path) == 1
        assert pull_spy.await_count == 2
        assert rows_in(canonical) == [("g1",)]


@needs_rsync
@pytest.mark.parametrize("before_merge", [True, False])
@pytest.mark.parametrize("lost", [("a",), ("a", "new")])
def test_games_that_canonical_loses_during_a_merge_come_back(
    remote_home, tmp_path, sample_played_game, lost, before_merge
):
    games = remote_home / "ringrift" / "ai-service" / "data" / "games"
    for name in "ab":
        _write_replay_db(games / f"selfplay_hex8_2p_{name}.db", sample_played_game, {name: "completed"})
    canonical = tmp_path / "data" / "games" / "canonical_hex8_2p.db"
    daemon = _make_sender(tmp_path)
    merge = sync_pull_mixin.merge_pulled
    changes = []

    def change_canonical():
        if changes:
            return
        changes.append(lost)
        with closing(sqlite3.connect(canonical)) as conn, conn:
            for table in ("game_moves", "games"):
                conn.executemany(f"DELETE FROM {table} WHERE game_id = ?", [(game,) for game in lost])

    def merge_and_change(*args):
        if before_merge:
            change_canonical()
        result = merge(*args)
        if not before_merge:
            change_canonical()
        return result

    assert _run_pull_round(daemon, tmp_path) == 2
    _write_replay_db(games / "selfplay_hex8_2p_b.db", sample_played_game, {"new": "completed"})
    with patch.object(sync_pull_mixin, "merge_pulled", new=merge_and_change):
        _run_pull_round(daemon, tmp_path)
    assert changes
    assert ("a",) not in rows_in(canonical)
    _run_pull_round(daemon, tmp_path)
    assert rows_in(canonical) == [("a",), ("b",), ("new",)]
    with patch.object(daemon, "_rsync_pull", wraps=daemon._rsync_pull) as pull_spy:
        assert _run_pull_round(daemon, tmp_path) == 0
    assert pull_spy.await_count == 0


@needs_rsync
def test_pull_fetches_again_after_a_day(remote_home, tmp_path, monkeypatch, sample_played_game):
    remote_db = remote_home / "ringrift" / "ai-service" / "data" / "games" / "selfplay_hex8_2p.db"
    _write_replay_db(remote_db, sample_played_game, {"g1": "completed"})
    daemon = _make_sender(tmp_path)

    with patch.object(daemon, "_rsync_pull", wraps=daemon._rsync_pull) as pull_spy:
        assert _run_pull_round(daemon, tmp_path) == 1
        assert _run_pull_round(daemon, tmp_path) == 0
        assert pull_spy.await_count == 1

        monkeypatch.setattr(sync_pull_mixin, "MERGED_FILE_MAX_AGE_SECONDS", 0)
        assert _run_pull_round(daemon, tmp_path) == 0
        assert pull_spy.await_count == 2


@needs_rsync
def test_pull_does_not_remember_another_file_than_the_listed_one(remote_home, tmp_path, sample_played_game):
    remote_db = remote_home / "ringrift" / "ai-service" / "data" / "games" / "selfplay_hex8_2p.db"
    _write_replay_db(remote_db, sample_played_game, {"g1": "completed", "g2": "completed", "g3": "completed"})
    old = _write_replay_db(tmp_path / "old" / "selfplay_hex8_2p.db", sample_played_game, {"g1": "completed"})
    assert old.stat().st_size != remote_db.stat().st_size
    daemon = _make_sender(tmp_path)

    async def pull_old(*args, **kwargs):
        return Path(shutil.copy(old, args[5]))

    with patch.object(daemon, "_rsync_pull", new=pull_old):
        assert _run_pull_round(daemon, tmp_path) == 1
    assert _run_pull_round(daemon, tmp_path) == 2
    assert rows_in(tmp_path / "data" / "games" / "canonical_hex8_2p.db") == [("g1",), ("g2",), ("g3",)]


@needs_rsync
def test_pull_does_not_miss_game_saved_during_download(remote_home, tmp_path, sample_played_game):
    remote_db = remote_home / "ringrift" / "ai-service" / "data" / "games" / "selfplay_hex8_2p.db"
    _write_replay_db(remote_db, sample_played_game, {"g1": "completed"})
    daemon = _make_sender(tmp_path)
    orig_pull = daemon._rsync_pull
    saved_during_first = []

    async def pull_while_writing(*args, **kwargs):
        pulled = await orig_pull(*args, **kwargs)
        if not saved_during_first:
            saved_during_first.append(True)
            _write_replay_db(remote_db, sample_played_game, {"g2": "completed"})
        return pulled

    with patch.object(daemon, "_rsync_pull", side_effect=pull_while_writing) as pull_spy:
        assert _run_pull_round(daemon, tmp_path) == 1
        assert pull_spy.await_count == 1
        # The stamp was read before the first download, so g2 is fetched in the next round
        assert _run_pull_round(daemon, tmp_path) == 1
        assert pull_spy.await_count == 2

    canonical = tmp_path / "data" / "games" / "canonical_hex8_2p.db"
    assert rows_in(canonical) == [("g1",), ("g2",)]


# =============================================================================
# Item 1 (Batch 22): Lock around check_database_replacement and switch
# =============================================================================


@needs_rsync
def test_two_concurrent_push_database_refuse_one_without_losing_games(remote_home, tmp_path):
    target = _make_games_db(remote_home / "x.db", {"a": 10})
    src_b = _make_games_db(tmp_path / "b.db", {"a": 10, "b": 10})
    src_c = _make_games_db(tmp_path / "c.db", {"a": 10, "c": 10})

    # Make both install_command python3 processes arrive at the lock together
    gate = tmp_path / "gate"
    python = tmp_path / "tools" / "python3"
    python.write_text(
        "#!/bin/sh\n"
        f'echo $$ >> "{gate}"\n'
        f'i=0; while [ "$(wc -l < "{gate}")" -lt 2 ] && [ $i -lt 200 ]; do sleep 0.01; i=$((i+1)); done\n'
        f'exec "{sys.executable}" "$@"\n'
    )
    python.chmod(0o755)

    async def run_both():
        return await asyncio.gather(
            push_database(src_b, "user@node", "~/x.db", "ssh", ["-a"], 60),
            push_database(src_c, "user@node", "~/x.db", "ssh", ["-a"], 60),
            return_exceptions=True,
        )

    res_b, res_c = asyncio.run(run_both())
    results = [("b", res_b), ("c", res_c)]
    succeeded = [name for name, res in results if res == (0, b"")]
    refused = [
        (name, res)
        for name, res in results
        if isinstance(res, DatabaseReplacementRefusedError) and not str(res).startswith(CANNOT_CHECK_PREFIX)
    ]
    assert len(succeeded) == 1, results
    assert len(refused) == 1, results
    assert rows_in(target) == [("a",), (succeeded[0],)]
    assert files_in(remote_home) == [target]
    assert (remote_home / ".x.db-lock").exists()
    # The lock file is ignored when listing databases
    found = asyncio.run(SyncPullMixin._list_remote_databases(MagicMock(), "node", "user", "key", "~"))
    assert list(found) == ["x.db"]


def test_two_concurrent_replace_database_in_thread_refuse_one(tmp_path):
    target = _make_games_db(tmp_path / "x.db", {"a": 10})
    staged_b = _make_games_db(tmp_path / "b.db", {"a": 10, "b": 10})
    staged_c = _make_games_db(tmp_path / "c.db", {"a": 10, "c": 10})
    barrier = threading.Barrier(2, timeout=5)
    orig_replace = remote_database.replace_database

    def synchronized_replace(staged, dst):
        barrier.wait()
        return orig_replace(staged, dst)

    async def run_both():
        return await asyncio.gather(
            replace_database_in_thread(staged_b, target),
            replace_database_in_thread(staged_c, target),
            return_exceptions=True,
        )

    with patch.object(remote_database, "replace_database", new=synchronized_replace):
        res_b, res_c = asyncio.run(run_both())

    results = [("b", res_b), ("c", res_c)]
    succeeded = [name for name, res in results if res is None]
    refused = [
        (name, res)
        for name, res in results
        if isinstance(res, DatabaseReplacementRefusedError) and not str(res).startswith(CANNOT_CHECK_PREFIX)
    ]
    assert len(succeeded) == 1, results
    assert len(refused) == 1, results
    assert rows_in(target) == [("a",), (succeeded[0],)]
    assert (tmp_path / ".x.db-lock").exists()


@needs_rsync
def test_concurrent_push_and_replace_share_same_lock_across_tilde_and_full_path(remote_home, tmp_path):
    target = _make_games_db(remote_home / "x.db", {"a": 10})
    src_b = _make_games_db(tmp_path / "b.db", {"a": 10, "b": 10})
    staged_c = _make_games_db(tmp_path / "c.db", {"a": 10, "c": 10})

    # Hold the lock in check_database_replacement inside replace_database_in_thread long enough
    # for push_database (targeting ~/x.db) to contend on the exact same lock file
    in_check = threading.Event()
    orig_check = remote_database.check_database_replacement

    def slow_check(staged, dst):
        in_check.set()
        time.sleep(0.2)
        return orig_check(staged, dst)

    async def run_both():
        local_task = asyncio.create_task(replace_database_in_thread(staged_c, target))
        await asyncio.to_thread(in_check.wait, 5)
        push_task = asyncio.create_task(push_database(src_b, "user@node", "~/x.db", "ssh", ["-a"], 60))
        return await asyncio.gather(push_task, local_task, return_exceptions=True)

    with patch.object(remote_database, "check_database_replacement", new=slow_check):
        res_push, res_local = asyncio.run(run_both())

    assert res_local is None
    assert isinstance(res_push, DatabaseReplacementRefusedError)
    assert not str(res_push).startswith(CANNOT_CHECK_PREFIX)
    assert rows_in(target) == [("a",), ("c",)]
    lock_files = [p for p in remote_home.iterdir() if p.name.endswith("-lock")]
    assert lock_files == [remote_home / ".x.db-lock"]


@needs_rsync
def test_killed_process_holding_lock_does_not_block_next_replacement(remote_home, tmp_path):
    target = _make_games_db(remote_home / "x.db", {"a": 10})
    src = _make_games_db(tmp_path / "src.db", {"a": 10, "b": 10})
    lock_file = remote_home / ".x.db-lock"

    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import fcntl, sys, time; "
            f"f = open({str(lock_file)!r}, 'ab'); "
            "fcntl.flock(f.fileno(), fcntl.LOCK_EX); "
            "print('locked', flush=True); "
            "time.sleep(60)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "locked"
    finally:
        holder.kill()
        holder.wait()

    assert asyncio.run(push_database(src, "user@node", "~/x.db", "ssh", ["-a"], 60)) == (0, b"")
    assert rows_in(target) == [("a",), ("b",)]


def test_linked_folder_and_home_folder_use_the_same_lock(remote_home, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(remote_home))
    (tmp_path / "link").symlink_to(remote_home)
    locks = {remote_database._lock_path(f"{folder}/x.db") for folder in (remote_home, tmp_path / "link", "~")}
    assert locks == {remote_home.resolve() / ".x.db-lock"}


def test_copy_that_vanishes_during_the_wait_leaves_the_old_database(remote_home, tmp_path):
    """Two senders with the same content share the name of the copy, and the first one moves it."""
    target = remote_home / "x.db"
    with closing(sqlite3.connect(target)) as conn:
        conn.execute("CREATE TABLE ratings (name TEXT)")  # Without a games table there is nothing to compare
    before = target.read_bytes()
    staged = _make_games_db(tmp_path / "staged.db", {"a": 10})

    with open(remote_home / ".x.db-lock", "ab") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        with ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(replace_database, staged, target)
            time.sleep(0.5)
            staged.unlink()
            fcntl.flock(held.fileno(), fcntl.LOCK_UN)
            with pytest.raises(FileNotFoundError):
                waiting.result()
    assert target.read_bytes() == before


@pytest.fixture
def pushed(remote_home):
    """An old database on the node, and a complete copy for it that looks two hours old."""
    target = _make_games_db(remote_home / "x.db", {"a": 10})
    source = _make_games_db(remote_home / "source.db", {"a": 10, "b": 10})
    digest = file_md5(source)
    staged = source.rename(staged_path(str(target), digest))
    os.utime(staged, (time.time() - 7200,) * 2)
    return target, staged, digest


def _start_again(staged: Path) -> None:
    """Do what "curl -o" does if the same database is sent again and the connection drops."""
    content = staged.read_bytes() if staged.exists() else b"x" * 9000
    staged.write_bytes(content[: len(content) // 2])


@pytest.mark.parametrize("other_push", ["prepares", "sends the same"])
def test_other_push_during_the_check_does_no_harm(pushed, other_push):
    target, staged, digest = pushed

    def check(copy, database):
        refusal = check_database_replacement(copy, database)
        if other_push == "prepares":
            subprocess.run(["sh", "-c", remote_database.prepare_command(str(target), "f" * 32)], check=True)
        else:
            _start_again(staged)
        return refusal

    with patch.object(remote_database, "check_database_replacement", new=check):
        assert remote_database._replace_locked(str(staged), str(target), digest) is None
    assert file_md5(target) == digest
    assert rows_in(target) == [("a",), ("b",)]


def test_copy_that_is_being_written_again_is_not_used(pushed):
    """The other push opened the file before it got its new name."""
    target, staged, digest = pushed
    before = target.read_bytes()
    content = staged.read_bytes()
    with open(staged, "wb") as other:
        other.write(content[:5000])
        other.flush()
        # The shell looked at the digest before that
        assert remote_database._replace_locked(str(staged), str(target), digest) == remote_database.INCOMPLETE_COPY
        assert target.read_bytes() == before
        other.write(content[5000:])
    assert remote_database._replace_locked(str(staged), str(target), digest) is None
    assert rows_in(target) == [("a",), ("b",)]


def test_refused_copy_gets_its_name_back(pushed):
    target, staged, digest = pushed
    before = target.read_bytes()
    with patch.object(remote_database, "check_database_replacement", return_value=f"{CANNOT_CHECK_PREFIX} busy"):
        assert remote_database._replace_locked(str(staged), str(target), digest) == f"{CANNOT_CHECK_PREFIX} busy"
    assert set(files_in(target.parent)) == {target, staged}
    assert file_md5(staged) == digest
    assert target.read_bytes() == before


def test_old_database_stays_if_the_switch_fails(pushed):
    target, staged, digest = pushed
    before = target.read_bytes()
    real_replace = os.replace

    def replace(source, destination):
        if str(destination) == str(target):
            raise OSError(errno.EIO, "Input/output error")
        real_replace(source, destination)

    with patch.object(os, "replace", new=replace), pytest.raises(OSError, match="Input/output"):
        remote_database._replace_locked(str(staged), str(target), digest)
    assert target.read_bytes() == before
    assert file_md5(staged) == digest


def _stop_the_switch(pushed, deleted: int) -> Path:
    """Stop as if killed after deleting this many files of an old database with side files."""
    target, staged, digest = pushed
    for suffix in SIDE_FILES:
        Path(f"{target}{suffix}").touch()
    left = [deleted]
    real_unlink = os.unlink

    def unlink(path):
        if not left[0]:
            raise KeyboardInterrupt
        left[0] -= 1
        real_unlink(path)

    with (
        patch.object(remote_database, "check_database_replacement", return_value=None),
        patch.object(os, "unlink", new=unlink),
        pytest.raises(KeyboardInterrupt),
    ):
        remote_database._replace_locked(str(staged), str(target), digest)
    checked = target.with_name(".x.db-checked")
    assert file_md5(checked) == digest
    return checked


@needs_rsync
@pytest.mark.parametrize("deleted", [1, 2, 3])
def test_copy_of_a_switch_that_stopped_halfway_is_put_back(remote_home, tmp_path, pushed, caplog, deleted):
    target, _, digest = pushed
    checked = _stop_the_switch(pushed, deleted)
    assert not target.exists()
    subprocess.run(["sh", "-c", remote_database.prepare_command(str(target), "f" * 32).replace("+60", "-60")], check=True)
    assert file_md5(checked) == digest  # Not even if it is old

    # The next sender knows nothing of game b
    source = _make_games_db(tmp_path / "other.db", {"a": 10, "c": 10})
    with pytest.raises(DatabaseReplacementRefusedError, match="1 target games missing"):
        asyncio.run(push_database(source, "user@node", "~/x.db", "ssh", ["-a"], 60))
    assert f"{checked} is {target} now" in caplog.text
    assert file_md5(target) == digest
    assert files_in(remote_home) == [target]


@needs_rsync
def test_copy_of_a_switch_that_stopped_halfway_is_named_if_there_is_a_new_database(remote_home, tmp_path, pushed):
    target, *_ = pushed
    checked = _stop_the_switch(pushed, 3)
    _make_games_db(target, {"c": 10})
    source = _make_games_db(tmp_path / "c.db", {"c": 10, "d": 10})
    with pytest.raises(DatabaseReplacementRefusedError, match=f"cannot check: {checked} is left"):
        asyncio.run(push_database(source, "user@node", "~/x.db", "ssh", ["-a"], 60))
    assert rows_in(target) == [("c",)]
    assert rows_in(checked) == [("a",), ("b",)]

    everything = _make_games_db(tmp_path / "all.db", {"a": 10, "b": 10, "c": 10})
    assert asyncio.run(push_database(everything, "user@node", "~/x.db", "ssh", ["-a"], 60)) == (0, b"")
    assert rows_in(target) == [("a",), ("b",), ("c",)]
    assert not checked.exists()


def test_refusal_is_not_hidden_by_an_error_of_the_clean_up(tmp_path, monkeypatch):
    source = _make_games_db(tmp_path / "x.db", {"a": 10})
    refusal = f"{remote_database.REPLACEMENT_REFUSED_PREFIX} 1 target games missing or shorter in staged copy"
    answers = [(0, b""), (0, b""), (3, refusal.encode())]  # Preparation, copy, installation

    async def start(*_command, **_kwargs):
        if not answers:
            raise OSError("the node doesn't answer any more")
        returncode, stderr = answers.pop(0)
        return MagicMock(returncode=returncode, communicate=AsyncMock(return_value=(b"", stderr)))

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    with pytest.raises(DatabaseReplacementRefusedError, match="1 target games missing"):
        asyncio.run(push_database(source, "user@node", "~/x.db", "ssh", ["-a"], 60))
    assert not answers


def test_older_clean_up_does_not_take_the_copy_that_is_being_checked(pushed):
    """Senders with older code still delete copies whose mtime is more than an hour ago."""
    target, staged, digest = pushed

    def check(copy, database):
        command = remote_database.prepare_command(str(target), "f" * 32).replace("-cmin", "-mmin")
        subprocess.run(["sh", "-c", command], check=True)
        return check_database_replacement(copy, database)

    with patch.object(remote_database, "check_database_replacement", new=check):
        assert remote_database._replace_locked(str(staged), str(target), digest) is None
    assert file_md5(target) == digest


def test_lock_file_of_another_user_can_be_used(pushed):
    target, staged, digest = pushed
    lock = target.with_name(".x.db-lock")
    lock.touch()
    lock.chmod(0o444)
    assert remote_database._replace_locked(str(staged), str(target), digest) is None
    assert file_md5(target) == digest


def test_disk_without_locks_says_that_it_cannot_check(pushed):
    target, staged, digest = pushed
    with patch.object(fcntl, "flock", side_effect=OSError(errno.ENOTSUP, "Operation not supported")):
        refusal = remote_database._replace_locked(str(staged), str(target), digest)
    assert refusal.startswith(CANNOT_CHECK_PREFIX)
    assert set(files_in(target.parent)) == {target, staged}


@needs_rsync
def test_held_lock_times_out_as_cannot_check_and_keeps_copy(remote_home, tmp_path, monkeypatch):
    monkeypatch.setattr(remote_database, "LOCK_WAIT_SECONDS", 0.2)
    target = _make_games_db(remote_home / "x.db", {"a": 10})
    before = target.read_bytes()
    src = _make_games_db(tmp_path / "src.db", {"a": 10, "b": 10})
    staged_local = _make_games_db(tmp_path / "staged_local.db", {"a": 10, "c": 10})
    lock_file = remote_home / ".x.db-lock"

    with open(lock_file, "ab") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        with pytest.raises(DatabaseReplacementRefusedError, match=CANNOT_CHECK_PREFIX):
            asyncio.run(push_database(src, "user@node", "~/x.db", "ssh", ["-a"], 60))
        staged_remote = Path(staged_path(str(target), file_md5(src)))
        assert staged_remote.read_bytes() == src.read_bytes()
        assert target.read_bytes() == before

        with pytest.raises(DatabaseReplacementRefusedError, match=CANNOT_CHECK_PREFIX):
            replace_database(staged_local, target)
        assert staged_local.exists()
        assert target.read_bytes() == before

    # Once the lock is released, pushing installs the kept copy cleanly
    assert asyncio.run(push_database(src, "user@node", "~/x.db", "ssh", ["-a"], 60)) == (0, b"")
    assert rows_in(target) == [("a",), ("b",)]


# =============================================================================
# Item 2 (Batch 22): ResilientTransfer skips unavailable transports immediately
# =============================================================================


@needs_rsync
def test_large_file_arrives_by_rsync_without_waiting_on_unavailable_transports(remote_home, tmp_path, monkeypatch):
    source = _make_games_db(remote_home / "games" / "big.db", {"g1": 10, "g2": 20})
    target = tmp_path / "pulled" / "big.db"
    host = HostConfig(name="node", ssh_host="node", ssh_user="user")
    monkeypatch.setattr(resilient_transfer, "LARGE_FILE_THRESHOLD", 1)

    with (
        patch("app.distributed.hosts.load_remote_hosts", return_value={"node": host}),
        patch("app.distributed.resilient_transfer.asyncio.sleep", new_callable=AsyncMock) as sleep_mock,
    ):
        result = asyncio.run(
            ResilientTransfer().transfer(
                TransferRequest(
                    source_node="node",
                    source_path="~/games/big.db",
                    target_path=target,
                    file_type="db",
                )
            )
        )

    assert result.success, result.error
    assert result.verification_passed
    assert result.transport_used == "rsync_verified"
    assert result.retries == 0
    assert sleep_mock.await_count == 0
    assert target.read_bytes() == source.read_bytes()


# =============================================================================
# Item 3 (Batch 22): Cancelled _robust_pull_fallback leaves nothing in incoming
# =============================================================================


@needs_rsync
def test_cancelled_robust_pull_fallback_leaves_nothing_in_incoming_and_next_round_fetches(
    remote_home, tmp_path, sample_played_game
):
    remote_db = remote_home / "ringrift" / "ai-service" / "data" / "games" / "selfplay_hex8_2p.db"
    _write_replay_db(remote_db, sample_played_game, {"g1": "completed"})

    # Make the fallback's rsync/ssh transfer stay in flight for 0.6s while cancelled
    delay_flag = tmp_path / "delay_ssh"
    delay_flag.touch()
    ssh = tmp_path / "tools" / "ssh"
    ssh.write_text(
        ssh.read_text().replace(
            "exec /bin/sh",
            f'if [ -e "{delay_flag}" ]; then sleep 0.6; fi; exec /bin/sh',
        )
    )

    daemon = _make_sender(tmp_path)
    node = MagicMock(best_ip="node", ssh_user="user", ssh_key="key")
    node.get_storage_path.return_value = "~/ringrift/ai-service/data/games"
    incoming_dir = tmp_path / "data" / "games" / "pulled" / "node" / "incoming"
    node_dir = tmp_path / "data" / "games" / "pulled" / "node"
    started = threading.Event()
    orig_robust_pull = transfer.robust_pull

    def spy_robust_pull(*args, **kwargs):
        started.set()
        return orig_robust_pull(*args, **kwargs)

    async def timeout_direct_rsync(cmd, timeout):
        if cmd and cmd[0] == "rsync":
            raise asyncio.TimeoutError
        return await _run_command(cmd, timeout)

    async def run_and_cancel():
        task = asyncio.create_task(daemon._pull_from_node("node", base_dir=tmp_path))
        await asyncio.to_thread(started.wait, 10)
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with (
        patch("app.config.cluster_config.get_cluster_nodes", return_value={"node": node}),
        patch("app.coordination.rsync_command_builder.should_use_rsync", return_value=True),
        patch.object(sync_pull_mixin, "_run_command", new=timeout_direct_rsync),
        patch("scripts.lib.transfer.robust_pull", side_effect=spy_robust_pull),
    ):
        asyncio.run(run_and_cancel())

    assert started.is_set()
    time.sleep(2.0)
    assert list(incoming_dir.iterdir()) == []
    assert list(node_dir.glob("older-*")) == []

    # Next round fetches and merges the database with nothing set aside
    delay_flag.unlink()
    assert _run_pull_round(daemon, tmp_path) == 1
    assert rows_in(tmp_path / "data" / "games" / "canonical_hex8_2p.db") == [("g1",)]
    assert list(node_dir.glob("older-*")) == []


# =============================================================================
# Item 1 (Batch 23): Large file fetched once when the node has no checksum tool
# =============================================================================


def _make_remote_bin(tmp_path: Path, tools: tuple[str, ...]) -> Path:
    """Build a bin folder containing only the named standard tools (plus python3)."""
    remote_bin = tmp_path / "remote_bin"
    remote_bin.mkdir(exist_ok=True)
    for name in tools:
        found = shutil.which(name)
        if found and not (remote_bin / name).exists():
            (remote_bin / name).symlink_to(found)
    if not (remote_bin / "python3").exists():
        (remote_bin / "python3").symlink_to(sys.executable)
    return remote_bin


@needs_rsync
def test_large_file_without_remote_checksum_tool_is_fetched_once(
    remote_home, tmp_path, monkeypatch, sample_played_game
):
    remote_db = remote_home / "ringrift" / "ai-service" / "data" / "games" / "selfplay_hex8_2p.db"
    _write_replay_db(remote_db, sample_played_game, {"g1": "completed"})

    real_rsync = shutil.which("rsync")
    assert real_rsync is not None
    remote_bin = _make_remote_bin(
        tmp_path,
        ("sh", "find", "stat", "paste", "cut", "cat", "mkdir", "rm", "mv", "cp", "ls", "rsync"),
    )

    rsync_log = tmp_path / "rsync_calls.log"
    rsync_wrapper = tmp_path / "tools" / "rsync"
    rsync_wrapper.write_text(
        f'#!/bin/sh\necho "$*" >> "{rsync_log}"\nexec "{real_rsync}" "$@"\n'
    )
    rsync_wrapper.chmod(0o755)

    ssh = tmp_path / "tools" / "ssh"
    ssh.write_text(
        ssh.read_text().replace("exec /bin/sh", f'PATH="{remote_bin}" exec /bin/sh')
    )

    daemon = _make_sender(tmp_path)
    node = MagicMock(best_ip="node", ssh_user="user", ssh_key="key")
    node.get_storage_path.return_value = "~/ringrift/ai-service/data/games"
    host = HostConfig(name="node", ssh_host="node", ssh_user="user")
    monkeypatch.setattr(sync_pull_mixin, "LARGE_FILE_THRESHOLD_BYTES", 1)
    monkeypatch.setattr(resilient_transfer, "LARGE_FILE_THRESHOLD", 1)

    with (
        patch("app.config.cluster_config.get_cluster_nodes", return_value={"node": node}),
        patch("app.distributed.hosts.load_remote_hosts", return_value={"node": host}),
        patch("app.coordination.rsync_command_builder.should_use_rsync", return_value=True),
    ):
        pulled = asyncio.run(daemon._pull_from_node("node", base_dir=tmp_path))

    assert pulled == 1
    assert rows_in(tmp_path / "data" / "games" / "canonical_hex8_2p.db") == [("g1",)]
    assert len(rsync_log.read_text().splitlines()) == 1
    assert daemon._sync_stats.databases_verified == 0
    assert daemon._sync_stats.databases_verification_failed == 0


# =============================================================================
# Item 2 (Batch 23): Honest remote checksums (md5-only, unreadable, ~/space)
# =============================================================================


def test_compute_remote_checksum_on_node_with_only_md5(remote_home, tmp_path):
    from app.coordination.sync_integrity import compute_remote_checksum, verify_sync_checksum

    local_db = _make_games_db(tmp_path / "local.db", {"g1": 10})
    remote_db = remote_home / "games" / "x.db"
    remote_db.parent.mkdir(parents=True, exist_ok=True)
    remote_db.write_bytes(local_db.read_bytes())

    remote_bin = _make_remote_bin(tmp_path, ("sh", "cut", "md5"))
    if not (remote_bin / "md5").exists():
        md5_script = remote_bin / "md5"
        md5_script.write_text(
            f"#!{sys.executable}\n"
            "import hashlib, sys\n"
            "assert sys.argv[1:] == ['-q']\n"
            "print(hashlib.md5(sys.stdin.buffer.read()).hexdigest())\n"
        )
        md5_script.chmod(0o755)
    ssh = tmp_path / "tools" / "ssh"
    ssh.write_text(
        ssh.read_text().replace("exec /bin/sh", f'PATH="{remote_bin}" exec /bin/sh')
    )

    digest = asyncio.run(
        compute_remote_checksum("node", "~/games/x.db", ssh_user="user", algorithm="md5")
    )
    assert digest == file_md5(local_db)

    verified = asyncio.run(
        verify_sync_checksum(str(local_db), "~/games/x.db", ssh_host="node", ssh_user="user", algorithm="md5")
    )
    assert verified[0] is True
    assert not verified.is_not_checked


def test_database_sync_manager_unreadable_remote_file_returns_none_not_mismatch(
    remote_home, tmp_path, monkeypatch
):
    from app.tournament import elo_sync_manager
    from app.tournament.elo_sync_manager import EloSyncManager

    monkeypatch.setattr(elo_sync_manager, "SYNC_STATE_PATH", tmp_path / "elo_state.json")
    local_db = _make_games_db(tmp_path / "local.db", {"g1": 10})
    unreadable = _make_games_db(remote_home / "unreadable.db", {"g1": 10})
    different = _make_games_db(remote_home / "different.db", {"g1": 10, "g2": 12})
    mgr = EloSyncManager(db_path=local_db, coordinator_host="192.0.2.1")

    unreadable.chmod(0o000)
    try:
        with patch("app.config.cluster_config.get_cluster_nodes", return_value={}):
            assert asyncio.run(mgr._compute_remote_checksum("node", "~/unreadable.db")) is None
            assert asyncio.run(mgr._verify_push("node", "~/unreadable.db")) is True
            # A readable file with different bytes still fails verification
            diff_sum = asyncio.run(mgr._compute_remote_checksum("node", "~/different.db"))
            assert diff_sum == hashlib.sha256(different.read_bytes()).hexdigest()
            assert asyncio.run(mgr._verify_push("node", "~/different.db")) is False
    finally:
        unreadable.chmod(0o644)


def test_remote_checksums_below_home_with_space_in_folder_name(remote_home, tmp_path, monkeypatch):
    from app.coordination.sync_integrity import compute_remote_checksum
    from app.tournament import elo_sync_manager
    from app.tournament.elo_sync_manager import EloSyncManager

    monkeypatch.setattr(elo_sync_manager, "SYNC_STATE_PATH", tmp_path / "elo_state.json")
    local_db = _make_games_db(tmp_path / "local.db", {"g1": 10})
    remote_db = remote_home / "my games" / "x.db"
    remote_db.parent.mkdir(parents=True, exist_ok=True)
    remote_db.write_bytes(local_db.read_bytes())

    expected_sha256 = hashlib.sha256(local_db.read_bytes()).hexdigest()
    expected_md5 = file_md5(local_db)
    host = HostConfig(name="node", ssh_host="node", ssh_user="user")
    mgr = EloSyncManager(db_path=local_db, coordinator_host="192.0.2.1")

    with patch("app.config.cluster_config.get_cluster_nodes", return_value={}):
        assert (
            asyncio.run(compute_remote_checksum("node", "~/my games/x.db", ssh_user="user", algorithm="md5"))
            == expected_md5
        )
        assert asyncio.run(mgr._compute_remote_checksum("node", "~/my games/x.db")) == expected_sha256
        assert asyncio.run(mgr._verify_push("node", "~/my games/x.db")) is True
        assert _fetch_remote_checksum(host, "~/my games/x.db") == expected_sha256
