"""Hostile file names must not run anything on the remote node.

The transfer helpers run for real here. Only ssh and scp are replaced: ssh runs the
command in a local shell whose home folder stands in for the remote node.
"""

import os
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
for command; do :; done
cd "$HOME" && exec /bin/sh -c "$command"
"""

# Like scp over SFTP, which takes the path literally apart from "~/"
FAKE_SCP = """#!/bin/sh
for arg; do source=$target; target=$arg; done
target=${target#*:}
case $target in "~/"*) target=$HOME/${target#??} ;; esac
cd "$HOME" && exec cp "$source" "$target"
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
