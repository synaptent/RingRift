"""The general copy tools must not replace a local database with one that lacks games."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from scripts import cluster_file_sync, http_pull
from scripts.lib import transfer
from tests.unit.coordination.test_backup_databases import games, leftovers
from tests.unit.made_databases import make


@pytest.fixture
def config() -> transfer.TransferConfig:
    return transfer.TransferConfig(max_retries=1, retry_delay=0)


def _copy(source: Path, target: Path):
    return transfer.copy_local(source, target, verify_checksum=False)


def test_local_copy_with_all_games_replaces_the_old_one(tmp_path):
    new, old = tmp_path / "new" / "a.db", tmp_path / "old" / "a.db"
    make(old, "one")
    make(new, "one", "two")
    assert _copy(new, old).success
    assert games(old) == {"one", "two"}
    assert not leftovers(old.parent)


@pytest.mark.parametrize("target", ["old/a.db", "old"])
def test_local_copy_that_lacks_a_game_changes_nothing(tmp_path, target):
    new, old = tmp_path / "new" / "a.db", tmp_path / "old" / "a.db"
    make(old, "one", "two")
    make(new, "one", "three")
    result = _copy(new, tmp_path / target)
    assert not result.success
    assert "Kept" in result.error
    assert games(old) == {"one", "two"}
    assert games(new) == {"one", "three"}
    assert not leftovers(old.parent)


def test_damaged_copy_changes_nothing(tmp_path):
    new, old = tmp_path / "new.db", tmp_path / "old" / "a.db"
    make(old, "one")
    new.write_bytes(b"no database")
    assert not _copy(new, old).success
    assert games(old) == {"one"}
    assert not leftovers(old.parent)


def test_link_to_a_database_stays_a_link(tmp_path):
    new, real, link = tmp_path / "new.db", tmp_path / "drive" / "a.db", tmp_path / "a.db"
    make(real, "one")
    make(new, "one", "two")
    link.symlink_to(real)
    assert _copy(new, link).success
    assert link.is_symlink()
    assert games(real) == {"one", "two"}


def test_first_copy_and_other_files_are_copied_as_before(tmp_path):
    make(tmp_path / "new.db", "one")
    assert _copy(tmp_path / "new.db", tmp_path / "folder" / "a.db").success
    assert games(tmp_path / "folder" / "a.db") == {"one"}
    for content in ("first", "second"):
        (tmp_path / "x.json").write_text(content)
        assert _copy(tmp_path / "x.json", tmp_path / "folder" / "x.json").success
        assert (tmp_path / "folder" / "x.json").read_text() == content


@pytest.mark.parametrize("name", ["scp_pull", "rsync_pull", "base64_pull", "http_pull", "robust_pull"])
def test_every_pull_compares(tmp_path, config, name):
    """The pulls themselves are replaced, as this is about what surrounds them."""
    old, new = tmp_path / "old" / "a.db", tmp_path / "new.db"
    make(old, "one", "two")
    make(new, "one")
    host = ("node",) if name == "http_pull" else ("node", 22)
    rest = () if name == "http_pull" else (config,)
    inner = getattr(transfer, name).__wrapped__
    received = []

    def pull(host, port, remote_path, local_path, config):
        received.append(local_path)
        shutil.copy(new, local_path)
        return transfer.TransferResult(success=True)

    def pull_over_http(host, remote_path, local_path):
        return pull(host, 0, remote_path, local_path, None)

    guarded = transfer._keeps_games(pull_over_http if name == "http_pull" else pull)
    assert inner is not getattr(transfer, name)
    assert not guarded(*host, "data/games/a.db", old, *rest).success
    assert games(old) == {"one", "two"}
    assert received[0] != old
    make(new, "two")
    assert guarded(*host, "data/games/a.db", old, *rest).success
    assert games(old) == {"one", "two"}
    assert not leftovers(old.parent)


def test_failed_pull_leaves_the_database(tmp_path, config):
    old = tmp_path / "a.db"
    make(old, "one")

    def pull(host, port, remote_path, local_path, config):
        Path(local_path).write_bytes(b"half")
        return transfer.TransferResult(success=False, error="connection lost")

    result = transfer._keeps_games(pull)("node", 22, "a.db", old, config)
    assert (result.success, result.error) == (False, "connection lost")
    assert games(old) == {"one"}
    assert not leftovers(tmp_path)


def test_http_download_keeps_games(tmp_path, monkeypatch):
    old, new = tmp_path / "old" / "a.db", tmp_path / "new.db"
    make(old, "one", "two")
    make(new, "one")
    monkeypatch.setattr(http_pull, "_download", lambda url, path, sha256=None: bool(shutil.copy(new, path)))
    assert not http_pull.download_file("http://node/a.db", old)
    assert games(old) == {"one", "two"}
    make(new, "two")
    assert http_pull.download_file("http://node/a.db", old)
    assert games(old) == {"one", "two"}
    assert not leftovers(old.parent)


def test_cluster_file_sync_leaves_databases_to_the_comparing_functions(tmp_path, monkeypatch):
    calls = []

    def record(name):
        return lambda *args, **kwargs: calls.append(name) or cluster_file_sync.TransferResult(success=True)

    monkeypatch.setattr(cluster_file_sync, "get_instance_ssh_info", lambda instance: ("node", 22))
    for name in ("robust_pull", "robust_push"):
        monkeypatch.setattr(cluster_file_sync.transfer, name, record(name))
    for name in ("scp_transfer", "rsync_transfer", "chunked_transfer"):
        monkeypatch.setattr(cluster_file_sync, name, record(name))
    config = cluster_file_sync.TransferConfig()
    make(tmp_path / "a.db", "one")
    (tmp_path / "a.pth").write_text("network")
    cluster_file_sync.smart_push(tmp_path / "a.db", "1", "/games/", config)
    cluster_file_sync.smart_push(tmp_path / "a.pth", "1", "/models/", config)
    cluster_file_sync.pull_file("node", 22, "/games/a.db", tmp_path, config)
    cluster_file_sync.pull_file("node", 22, "/models/a.pth", tmp_path, config)
    assert calls == ["robust_push", "scp_transfer", "robust_pull", "scp_transfer"]


def test_folder_and_aria2_copies_leave_databases_out(tmp_path, monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        raise OSError("not in a test")

    monkeypatch.setattr(cluster_file_sync.subprocess, "run", run)
    monkeypatch.setattr(cluster_file_sync.shutil, "which", lambda name: name)
    config = cluster_file_sync.TransferConfig(max_retries=1)
    cluster_file_sync.rsync_transfer(tmp_path, "node", 22, "/games", config, verify_checksum=False)
    assert "--exclude=*.db" in commands[0]
    assert not cluster_file_sync.aria2_download("http://node/a.db?x=1", tmp_path).success
    assert len(commands) == 1
