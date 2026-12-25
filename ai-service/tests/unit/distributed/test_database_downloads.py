"""Databases copied from other computers must not cost us games that only an earlier copy has."""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.coordination import rsync_command_builder
from app.coordination.backup_databases import SECOND_FOLDER
from app.coordination.cluster_consolidation_daemon import CANONICAL_CONFIGS, ClusterConsolidationDaemon
from app.coordination.database_downloads import address_folder
from app.distributed import hosts, p2p_sync_client, sync_coordinator, unified_data_sync
from app.distributed.aria2_transport import (
    Aria2Transport,
    FileInfo,
    NodeInventory,
    SyncResult as Aria2Result,
)
from app.distributed.hosts import HostConfig
from app.distributed.p2p_sync_client import P2PFallbackSync, P2PSyncClient
from app.distributed.sync_coordinator import SyncCoordinator
from app.distributed.unified_data_sync import UnifiedDataSyncService
from app.utils import resource_guard
from scripts.p2p.handlers import file_download
from scripts.p2p.handlers.file_download import FileDownloadHandler
from tests.unit.coordination.test_backup_databases import games, leftovers, make as make_with_wal
from tests.unit.coordination.test_database_copies import FAKE_SSH
from tests.unit.made_databases import make

ADDRESS = "192.0.2.1"


@pytest.fixture(autouse=True)
def ssh(tmp_path, monkeypatch):
    """An ssh that runs the command on this computer."""
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "ssh").write_text(FAKE_SSH)
    (tools / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")


def content(folder: Path, *game_ids: str) -> bytes:
    """Return a database file with these games."""
    path = folder / f"made-{time.monotonic_ns()}.db"
    make(path, *game_ids)
    data = path.read_bytes()
    path.unlink()
    return data


# --- aria2 ---------------------------------------------------------------------


def aria2_with(monkeypatch, files: dict[str, bytes]) -> Aria2Transport:
    """A transport for which each source has one a.db, with this content."""
    transport = Aria2Transport()

    async def discover(urls):
        found = []
        for url in urls:
            info = FileInfo(
                name="a.db", path="games/a.db", size_bytes=1, mtime=time.time() + 60, category="games", sources=[url]
            )
            found.append(NodeInventory(url=url, files={"games/a.db": info}, reachable=True))
        return found, {}

    async def download(sources, output_dir, _category, expected_checksums=None):
        for name, urls in sources.items():
            (output_dir / name).write_bytes(files[urls[0]])
        return Aria2Result(success=True, files_synced=len(sources))

    monkeypatch.setattr(transport, "discover_sources", discover)
    monkeypatch.setattr(transport, "download_batch", download)
    return transport


def test_aria2_never_mixes_two_computers_or_drops_games(tmp_path, monkeypatch):
    first, other, target = f"http://{ADDRESS}:8766", "http://192.0.2.2:8766", tmp_path / "games"
    files = {first: content(tmp_path, "one", "two"), other: content(tmp_path, "other")}
    transport = aria2_with(monkeypatch, files)
    make(target / "a.db", "ours")

    result = asyncio.run(transport.sync_games([first, other], target))
    assert (result.success, result.files_synced) == (True, 2)
    assert games(target / "a.db") == {"ours"}
    assert games(target / "192.0.2.1_8766" / "a.db") == {"one", "two"}
    assert games(target / "192.0.2.2_8766" / "a.db") == {"other"}

    files[first] = content(tmp_path, "three")
    assert asyncio.run(transport.sync_games([first], target)).success
    assert games(target / "192.0.2.1_8766" / "a.db") == {"one", "two"}
    assert games(target / "192.0.2.1_8766" / SECOND_FOLDER / "a.db") == {"three"}
    assert not leftovers(target)


def test_aria2_does_not_store_a_damaged_copy(tmp_path, monkeypatch):
    url, target = f"http://{ADDRESS}:8766", tmp_path / "games"
    transport = aria2_with(monkeypatch, {url: b"no database"})
    result = asyncio.run(transport.sync_games([url], target))
    assert (result.success, result.files_synced, result.files_failed) == (False, 0, 1)
    assert not list(target.rglob("*.db"))
    assert not leftovers(target)


@pytest.mark.parametrize(
    ("host", "name"), [("192.0.2.1", "192.0.2.1_1"), ("2001:db8::1", "2001_db8__1_1"), ("../x", "_x_1")]
)
def test_the_folder_of_an_address_stays_inside(host, name):
    assert address_folder(host, 1) == name


# --- ssh -----------------------------------------------------------------------


def test_the_sync_coordinator_never_writes_into_our_own_databases(tmp_path, monkeypatch):
    ours = tmp_path / "ai-service" / "data" / "games"
    make(ours / "canonical_a.db", "ours")
    computers = {}
    for name in ("first", "other"):
        work_dir = tmp_path / name / "ai-service"
        make(work_dir / "data" / "games" / "canonical_a.db", name)
        computers[name] = HostConfig(name=name, ssh_host=ADDRESS, ssh_user="user", work_dir=str(work_dir))
    monkeypatch.setattr(hosts, "load_remote_hosts", lambda: computers)
    monkeypatch.setattr(resource_guard, "check_memory", lambda **_: True)
    monkeypatch.setattr(sync_coordinator, "HAS_CIRCUIT_BREAKER", False)
    coordinator = SyncCoordinator.__new__(SyncCoordinator)
    coordinator._database_copies = None
    coordinator._config = SimpleNamespace(fallback_chain=["ssh"], enable_ssh=True, ssh_timeout=30)
    coordinator._provider = SimpleNamespace(
        has_shared_storage=False, selfplay_dir=ours.parent / "selfplay", should_skip_rsync_to=lambda _: False
    )

    stats = asyncio.run(coordinator.sync_games(["a source"]))
    assert (stats.files_synced, stats.errors, stats.transport_used) == (2, [], "ssh")
    assert games(ours / "canonical_a.db") == {"ours"}
    assert games(ours / "synced" / "first" / "canonical_a.db") == {"first"}
    assert games(ours / "synced" / "other" / "canonical_a.db") == {"other"}


def test_the_ssh_step_of_the_fallback_keeps_both_copies(tmp_path):
    source, target = tmp_path / "node" / "a.db", tmp_path / "synced" / "node"
    fallback = P2PFallbackSync()

    def sync():
        return asyncio.run(fallback.sync_with_fallback("node", ADDRESS, "user", 22, str(source.parent), target))

    make(source, "one", "two")
    assert sync() == (True, 2, "ssh")
    source.unlink()
    make(source, "three")
    assert sync() == (True, 3, "ssh")
    assert games(target / "a.db") == {"one", "two"}
    assert games(target / SECOND_FOLDER / "a.db") == {"three"}


def test_aggregation_merges_every_copy_of_a_host(tmp_path, monkeypatch):
    monkeypatch.setattr(unified_data_sync, "AI_SERVICE_ROOT", tmp_path)
    monkeypatch.setattr(UnifiedDataSyncService, "_is_aggregator_node", lambda _: True)
    host = SimpleNamespace(name="node", enabled=True, ssh_user="user", ssh_host=ADDRESS, ssh_port=22)
    service = UnifiedDataSyncService.__new__(UnifiedDataSyncService)
    service.hosts, service._database_copies = {"node": host}, None
    service.config = SimpleNamespace(excluded_nodes=[], ssh_timeout=30, rsync_timeout=60, rsync_bandwidth_limit_kbps=0)
    monkeypatch.setattr(service, "_build_ssh_args", lambda _: "-p 22")
    found = []

    async def merge(path, _host_name):
        found.append(games(path))
        return 1

    monkeypatch.setattr(service, "_merge_into_aggregated", merge)

    def merged(remote: Path) -> list[set[str]]:
        found.clear()
        host.remote_db_path = str(remote)
        asyncio.run(service._aggregate_from_cluster())
        return sorted(found, key=sorted)

    games_dir = tmp_path / "node" / "games"
    make(games_dir / "a.db", "one", "two")
    make(games_dir / "run 1" / "a.db", "in a folder with an unsafe name")
    make(games_dir / "old" / "deep" / "a.db", "other")
    make(games_dir / "synced" / "sender" / "a.db", "sent")
    pulled = []
    pull = service._pull_databases

    async def note(host, folder, *rest):
        pulled.append(folder)
        return await pull(host, folder, *rest)

    monkeypatch.setattr(service, "_pull_databases", note)
    assert merged(games_dir) == [{"one", "two"}, {"other"}, {"sent"}]
    assert pulled == [str(games_dir), str(games_dir / "old" / "deep")]  # What senders left comes along
    make(tmp_path / "anew" / "games" / "a.db", "three")
    assert merged(tmp_path / "anew" / "games") == [{"one", "two"}, {"other"}, {"sent"}, {"three"}]


def test_a_replica_with_other_games_is_not_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(unified_data_sync, "AI_SERVICE_ROOT", tmp_path)
    make(tmp_path / "all.db", "one")
    fuller, empty = tmp_path / "fuller" / "all.db", tmp_path / "empty" / "all.db"
    make(fuller, "one", "two")
    service = SimpleNamespace(
        _is_aggregator_node=lambda: True,
        hosts={},
        config=SimpleNamespace(
            replica_nodes=[{"host": ADDRESS, "path": str(path)} for path in (fuller, empty)],
            aggregator_db="all.db",
            rsync_bandwidth_limit_kbps=0,
            ssh_timeout=5,
            rsync_timeout=60,
        ),
    )
    assert asyncio.run(UnifiedDataSyncService._replicate_to_nodes(service)) == 1
    assert games(fuller) == {"one", "two"}
    assert games(empty) == {"one"}


# --- HTTP ----------------------------------------------------------------------


class Response:
    status = 200
    headers: dict[str, str] = {}

    def __init__(self, data: bytes):
        async def chunks(_size):
            yield data

        self.content = SimpleNamespace(iter_chunked=chunks)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


def test_a_download_does_not_drop_games(tmp_path, monkeypatch):
    monkeypatch.setattr(p2p_sync_client, "HAS_CIRCUIT_BREAKER", False)
    client, target = P2PSyncClient(), tmp_path / "synced" / "a.db"

    def download(data: bytes, name: str = "a.db") -> bool:
        session = SimpleNamespace(get=lambda *_, **__: Response(data))
        monkeypatch.setattr(client, "_get_session", AsyncMock(return_value=session))
        return asyncio.run(client._download_file(ADDRESS, 1, f"data/games/{name}", target.with_name(name)))[0]

    assert download(content(tmp_path, "one", "two"))
    assert download(content(tmp_path, "three"))
    assert games(target) == {"one", "two"}
    assert games(target.parent / SECOND_FOLDER / "a.db") == {"three"}
    assert not download(b"no database")
    assert not download(b"anything", "a.db-wal")
    assert games(target) == {"one", "two"}
    assert sorted(path.name for path in target.parent.iterdir() if path.name[0] != ".") == ["a.db", SECOND_FOLDER]


class Field:
    def __init__(self, name: str, data: bytes):
        self.name, self._data = name, data

    async def read_chunk(self, _size):
        data, self._data = self._data, b""
        return data

    async def read(self):
        return self._data


def test_an_upload_does_not_drop_games(tmp_path, monkeypatch):
    if file_download.web is None:
        pytest.skip("aiohttp is not installed")
    monkeypatch.setattr(FileDownloadHandler, "_find_ai_service_root", lambda _: tmp_path)
    handler, target = FileDownloadHandler(SimpleNamespace(node_id="us")), tmp_path / "data" / "games" / "a.db"

    def upload(data: bytes, path: str = "data/games/a.db") -> int:
        async def fields():
            yield Field("file", data)
            yield Field("path", path.encode())

        request = SimpleNamespace(multipart=AsyncMock(return_value=fields()))
        return asyncio.run(handler.handle_file_upload(request)).status

    assert upload(content(tmp_path, "one")) == 200
    assert upload(content(tmp_path, "one", "two")) == 200
    assert games(target) == {"one", "two"}
    assert upload(content(tmp_path, "three")) == 409
    assert upload(b"no database") == 400
    assert games(target) == {"one", "two"}
    # Only .db files are compared, so nothing else replaces a database
    assert upload(b"old", "data/games/b.sqlite") == 200
    assert upload(b"new", "data/games/b.sqlite") == 409
    assert (target.parent / "b.sqlite").read_bytes() == b"old"
    assert not leftovers(target.parent)


# --- Daemons -------------------------------------------------------------------


def test_the_consolidation_daemon_keeps_both_copies(tmp_path):
    target = tmp_path / "cluster_synced" / "node_a.db"
    daemon = ClusterConsolidationDaemon.__new__(ClusterConsolidationDaemon)

    def copy(data: bytes) -> bool:
        async def download(_host, _user, _remote, local):
            local.write_bytes(data)
            return True

        daemon._download_database = download
        return asyncio.run(daemon._rsync_database(ADDRESS, "user", "a.db", target))

    assert copy(content(tmp_path, "one", "two"))
    assert copy(content(tmp_path, "three"))
    assert games(target) == {"one", "two"}
    assert games(target.parent / SECOND_FOLDER / target.name) == {"three"}
    assert not copy(b"no database")
    assert games(target) == {"one", "two"}


def test_the_consolidation_daemon_copies_the_file_behind_a_link_and_its_wal(tmp_path, monkeypatch):
    monkeypatch.setattr(rsync_command_builder, "should_use_rsync", lambda: True)
    node, target = tmp_path / "node", tmp_path / "cluster_synced" / "node_a_selfplay.db"
    make(node / "storage" / "selfplay.db", "one")
    (node / "games").mkdir()
    (node / "games" / "selfplay.db").symlink_to(node / "storage" / "selfplay.db")
    daemon = ClusterConsolidationDaemon.__new__(ClusterConsolidationDaemon)
    daemon._daemon_config = SimpleNamespace(ssh_connect_timeout=1, ssh_timeout_seconds=10)

    def copy(name: str, to: Path) -> bool:
        return asyncio.run(daemon._rsync_database(ADDRESS, "user", f"{node}/games/{name}", to))

    assert copy("selfplay.db", target)
    assert not target.is_symlink()
    assert games(target) == {"one"}

    with closing(make_with_wal(node / "games" / "tournament.db", "in the wal", keep_open=True)):
        assert copy("tournament.db", target.with_name("node_a_tournament.db"))
    assert games(target.with_name("node_a_tournament.db")) == {"in the wal"}

    assert not copy("gauntlet.db", target)
    assert games(target) == {"one"}
    assert not leftovers(target.parent)


def test_the_consolidation_daemon_also_merges_second_copies(tmp_path):
    synced = tmp_path / "cluster_synced"
    for path in ("node_a.db", f"{SECOND_FOLDER}/node_a.db", ".node_b.db.x/node_b.db"):
        make(synced / path, path)
    daemon = ClusterConsolidationDaemon.__new__(ClusterConsolidationDaemon)
    daemon._daemon_config = SimpleNamespace(synced_dir=synced, canonical_dir=tmp_path)
    daemon._merge_config = AsyncMock(return_value={})
    asyncio.run(daemon._merge_all_configs())
    assert daemon._merge_config.await_count == len(CANONICAL_CONFIGS)
    found = daemon._merge_config.await_args.kwargs["synced_dbs"]
    assert set(found) == {synced / "node_a.db", synced / SECOND_FOLDER / "node_a.db"}
