"""Hostile file names must not run anything on the remote node.

The transfer helpers run for real here. Only ssh and scp are replaced: ssh runs the
command in a local shell whose home folder stands in for the remote node.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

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
