"""Scripts that copy databases between computers must not lose games, also when started by hand."""

from __future__ import annotations

import asyncio
import io
import os
import subprocess
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.coordination.backup_databases import SECOND_FOLDER
from app.coordination.database_downloads import folder_below
from scripts import aria2_data_sync, deploy_lps_ablation, dynamic_data_distribution, sync_all_nodes, sync_selfplay_data
from scripts.aria2_data_sync import DataFile, NodeDataInventory, plan_sync
from scripts.vastai_termination_guard import GuardConfig, VastaiTerminationGuard
from tests.unit.coordination.test_backup_databases import (
    games,
    leftovers,
    make as make_with_wal,
)
from tests.unit.coordination.test_database_copies import FAKE_SSH
from tests.unit.made_databases import make


@pytest.fixture(autouse=True)
def tools(tmp_path, monkeypatch) -> Path:
    """An ssh that runs the command on this computer, and room for other made-up programs."""
    folder = tmp_path / "tools"
    folder.mkdir()
    (folder / "ssh").write_text(FAKE_SSH)
    (folder / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    return folder


def test_two_nodes_and_two_folders_keep_their_own_databases(tmp_path, monkeypatch):
    ours = tmp_path / "ours"
    monkeypatch.setattr(sync_selfplay_data, "LOCAL_GAMES_DIR", ours / "games")
    monkeypatch.setattr(sync_selfplay_data, "LOCAL_SELFPLAY_DIR", ours / "selfplay")
    make(ours / "games" / "a.db", "ours")
    for node in ("node1", "node2"):
        for folder in ("games", "games/old", "selfplay/run"):
            source = tmp_path / node / "data" / folder / "a.db"
            make(source, f"{node} {folder}")
            assert not sync_selfplay_data.sync_database(node, str(source)).errors

    assert games(ours / "games" / "a.db") == {"ours"}
    for node in ("node1", "node2"):
        assert games(ours / "games" / "synced" / node / "a.db") == {f"{node} games"}
        assert games(ours / "games" / "synced" / node / "old" / "a.db") == {f"{node} games/old"}
        assert games(ours / "selfplay" / node / "run" / "a.db") == {f"{node} selfplay/run"}


def test_a_node_that_starts_anew_keeps_its_earlier_copy(tmp_path):
    node = sync_all_nodes.NodeInfo(name="node1", ssh_host="192.0.2.1", ssh_key="/no key")
    source, target = tmp_path / "data" / "games" / "a.db", tmp_path / "synced" / "node1" / "a.db"
    make(source, "one", "two")
    assert sync_all_nodes.sync_database(node, str(source), str(target))
    source.unlink()
    make(source, "three")
    assert sync_all_nodes.sync_database(node, str(source), str(target))
    assert games(target) == {"one", "two"}
    assert games(target.parent / SECOND_FOLDER / "a.db") == {"three"}
    source.write_bytes(b"no database")
    assert not sync_all_nodes.sync_database(node, str(source), str(target))
    assert not leftovers(target.parent)


def test_only_changed_databases_are_fetched_also_if_they_got_smaller(tmp_path):
    node = sync_all_nodes.NodeInfo(name="node1", ssh_host="192.0.2.1", ssh_key="/no key", ringrift_path=str(tmp_path))
    source, folder = tmp_path / "data" / "games" / "a.db", tmp_path / "synced" / "node1"

    def sync(dry_run: bool = False) -> tuple[int, int]:
        databases = sync_all_nodes.get_remote_databases(node)
        return sync_all_nodes.sync_changed(node, databases, folder, 0, dry_run)

    make(source, *(f"game {number}" for number in range(500)))
    size = source.stat().st_size
    assert sync(dry_run=True) == (1, 0)
    assert sync() == (1, 0)
    assert sync() == (0, 1)
    source.unlink()
    make(source, "new")
    assert source.stat().st_size < size
    assert sync() == (1, 0)
    assert len(games(folder / "a.db")) == 500
    assert games(folder / SECOND_FOLDER / "a.db") == {"new"}

    # The node has a second copy of its own, and a link
    make(source.parent / SECOND_FOLDER / "a.db", "its second")
    (source.parent / "linked.db").symlink_to(source)
    assert len(sync_all_nodes.get_remote_databases(node)) == 3
    sync()
    assert games(folder / "their_second" / "a.db") == {"its second"}
    assert games(folder / SECOND_FOLDER / "a.db") == {"new"}


def test_a_database_whose_games_are_in_its_wal_file_is_not_too_small(tmp_path):
    node = sync_all_nodes.NodeInfo(name="node1", ssh_host="192.0.2.1", ssh_key="/no key", ringrift_path=str(tmp_path))
    source = tmp_path / "data" / "games" / "a.db"
    with closing(make_with_wal(source, *(f"game {number}" for number in range(500)), keep_open=True)):
        size, [listed] = source.stat().st_size, sync_all_nodes.get_remote_databases(node)
        assert listed["size"] == size + source.with_name("a.db-wal").stat().st_size
        limit = (size + 1) / 1024 / 1024
        assert sync_all_nodes.sync_changed(node, [listed], tmp_path / "synced", limit, dry_run=False) == (1, 0)
    assert len(games(tmp_path / "synced" / "a.db")) == 500


def test_folders_of_other_computers_stay_inside():
    assert folder_below("/x/data/games/a.db", "data/games") == Path()
    assert folder_below("/x/data/games/b/c/a.db", "data/games") == Path("b/c")
    # Our own second copies are in a folder with this name
    assert folder_below(f"/x/data/games/b/{SECOND_FOLDER}/a.db", "data/games") == Path("b", f"their_{SECOND_FOLDER}")
    for path in ("/x/data/games/../a.db", "/x/data/games/b c/a.db"):
        with pytest.raises(OSError, match="aren't safe"):
            folder_below(path, "data/games")


def test_the_general_aria2_download_leaves_databases_out():
    files = {
        path: DataFile(name=path.split("/")[1], path=path, size_bytes=1, mtime=1.0, category=path.split("/")[0])
        for path in ("games/a.db", "elo/unified_elo.db", "training/a.npz")
    }
    plan = plan_sync(files, NodeDataInventory(url=""))
    assert [file.path for file in plan.files_to_download] == ["training/a.npz"]


def test_the_aria2_games_go_below_synced(tmp_path, monkeypatch, caplog):
    calls = []

    class Transport:
        def __init__(self, config):
            assert config.enabled and not config.enable_bittorrent

        async def sync_games(self, *args):
            calls.append(args)
            return SimpleNamespace(files_synced=2, files_failed=1, errors=["not stored"])

        async def close(self):
            calls.append("closed")

    monkeypatch.setattr(aria2_data_sync, "Aria2Transport", Transport)
    monkeypatch.setattr(aria2_data_sync, "ROOT", tmp_path)
    monkeypatch.setattr(aria2_data_sync, "check_aria2", lambda: True)
    assert aria2_data_sync.sync_games(["a source"], 5) == (2, 1)
    assert aria2_data_sync.sync_games(["a source"], 5, dry_run=True) == (1, 0)
    assert "not stored" in caplog.text
    folder = tmp_path / "data" / "games" / "synced"
    assert calls == [(["a source"], folder, 5, False), "closed", (["a source"], folder, 5, True), "closed"]


def test_a_distributed_file_never_replaces_another(tmp_path, tools, monkeypatch):
    (tools / "wget").write_text('#!/bin/sh\necho new > "$3"\n')
    (tools / "wget").chmod(0o755)
    monkeypatch.setattr(dynamic_data_distribution.DataDistributionDaemon, "_load_node_configs", lambda _: None)
    daemon = dynamic_data_distribution.DataDistributionDaemon()
    node = dynamic_data_distribution.NodeConfig("node", "user@192.0.2.1", "/no key", str(tmp_path / "node"))
    folder = tmp_path / "node" / "data" / "games"
    folder.mkdir(parents=True)
    (folder / "a.db").write_text("old\n")

    for name in ("a.db", "b.db"):
        info = {"name": name, "url": f"http://192.0.2.2/{name}", "dest": "games"}
        assert asyncio.run(daemon._download_file(node, info, dynamic_data_distribution.DistributionStats()))
    assert {path.name: path.read_text() for path in folder.iterdir()} == {"a.db": "old\n", "b.db": "new\n"}


def test_only_safe_names_of_a_listing_reach_the_nodes(monkeypatch):
    listing = b'<a href="a.db"> <a href="$(touch x).db"> <a href="../b.db"> <a href="c;d.db"> <a href="-e.db">'
    monkeypatch.setattr(dynamic_data_distribution.DataDistributionDaemon, "_load_node_configs", lambda _: None)
    monkeypatch.setattr(dynamic_data_distribution.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(listing))
    daemon = dynamic_data_distribution.DataDistributionDaemon()
    files = asyncio.run(daemon._get_available_files("canonical_games"))
    assert [file["name"] for file in files] == ["a.db"]


def test_deploying_code_deletes_nothing_and_sends_no_games(tmp_path, monkeypatch):
    ours, theirs = tmp_path / "ours" / "ai-service", tmp_path / "theirs" / "ai-service"
    for folder in (ours, theirs):
        make(folder / "data" / "other" / "a.db", folder.parent.name)
    (ours / "code.py").write_text("new")
    (theirs / "code.py").write_text("old")
    (theirs / "notes.txt").write_text("theirs")

    def check():
        assert (theirs / "code.py").read_text() == "new"
        assert (theirs / "notes.txt").read_text() == "theirs"
        assert games(theirs / "data" / "other" / "a.db") == {"theirs"}

    commands = []
    host = deploy_lps_ablation.HostConfig("user", "192.0.2.1", 22)
    monkeypatch.setattr(deploy_lps_ablation, "LOCAL_AI_SERVICE", ours)
    monkeypatch.setattr(deploy_lps_ablation, "REMOTE_BASE", str(theirs.parent))
    monkeypatch.setattr(deploy_lps_ablation, "REMOTE_AI_SERVICE", str(theirs))
    real_run = subprocess.run

    def run(command, **kwargs):
        commands.append(command)
        if command[0] == "scp":  # Leaves the archive where it is, and the next command unpacks it there
            return subprocess.CompletedProcess(command, 0, "", "")
        if command[0] == "ssh":
            if "pip install" in command[-1]:
                return subprocess.CompletedProcess(command, 0, "", "")
            command = ["/bin/sh", "-c", command[-1].replace("/tmp/ringrift", f"{tmp_path}/ringrift")]
        return real_run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    assert deploy_lps_ablation.deploy_to_host(host)[1]
    check()
    (theirs / "code.py").write_text("old")
    assert deploy_lps_ablation.deploy_via_tarball(host)[1]
    check()
    assert not any("--delete" in part or "rm -rf" in part for command in commands for part in command)


def test_a_rented_computer_saves_into_its_own_folder(tmp_path):
    central, ram = tmp_path / "central", tmp_path / "ram"

    def save(instance: str, *game_ids: str) -> bool:
        for path in ram.glob("*.db"):
            path.unlink()
        make(ram / "a.db", *game_ids)
        config = GuardConfig(instance_id=instance, data_dir=str(ram), sync_target=f"user@192.0.2.1:{central}/")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("signal.signal", lambda *_: None)
            guard = VastaiTerminationGuard(config)
            patch.setattr(guard, "_write_pre_sync_manifest", lambda _: None)
            patch.setattr(guard, "_notify_ephemeral_guard", lambda *_: None)
            return guard._sync_emergency_blocking()

    make(central / "a.db", "central")
    assert save("first", "one", "two")
    assert save("other", "three")
    assert save("first", "four")  # Started anew
    assert games(central / "a.db") == {"central"}
    assert games(central / "first" / "a.db") == {"one", "two"}
    assert games(central / "first" / SECOND_FOLDER / "a.db") == {"four"}
    assert games(central / "other" / "a.db") == {"three"}


@pytest.mark.parametrize("name", ["sync_cluster_data.sh", "local_data_sync.sh"])
def test_a_deprecated_script_refuses_options(tools, name):
    started = tools / "started"
    (tools / "python3").write_text(f'#!/bin/sh\ntouch "{started}"\n')
    (tools / "python3").chmod(0o755)
    script = Path(sync_all_nodes.__file__).with_name(name)
    done = subprocess.run(["bash", script, "--dry-run"], capture_output=True, text=True)
    assert done.returncode == 64
    assert "Nothing was synced" in done.stderr
    assert not started.exists()
