"""POST /sync/push must never replace a database with one that lacks some of its games."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import shutil
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination import sync_push_daemon
from app.coordination.sync_push_daemon import SyncPushDaemon
from app.distributed import cluster_manifest
from scripts.p2p.handlers import sync
from scripts.p2p.handlers.sync import SyncHandlersMixin
from scripts.p2p.managers.sync_planner import SyncPlanner


class Receiver(SyncHandlersMixin):
    node_id = "coordinator"


@pytest.fixture
def receiver(tmp_path, monkeypatch):
    """Store in tmp_path only: no real drive, manifest or bucket."""
    (tmp_path / "data" / "games").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sync, "OWC_MOUNT_PATHS", [])
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: SimpleNamespace(used=1, total=100))
    monkeypatch.setattr(cluster_manifest, "get_cluster_manifest", MagicMock())
    monkeypatch.delenv("RINGRIFT_S3_BUCKET", raising=False)
    return Receiver()


def make(path: Path, *game_ids: str, keep_open: bool = False) -> sqlite3.Connection | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    if keep_open:
        conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, game_status TEXT, completed_at TEXT)")
    conn.executemany("INSERT INTO games VALUES (?, 'completed', 'now')", [(game_id,) for game_id in game_ids])
    conn.commit()
    if keep_open:
        return conn
    conn.close()
    return None


def games(path: Path) -> set[str]:
    with closing(sqlite3.connect(path)) as conn:
        return {row[0] for row in conn.execute("SELECT game_id FROM games")}


def send(receiver: Receiver, content: bytes, file_path: str = "data/games/a.db") -> tuple[int, dict]:
    data = {
        "file_path": file_path,
        "checksum": hashlib.sha256(content).hexdigest(),
        "file_size": len(content),
        "source_node": "node",
        "content": base64.b64encode(content).decode(),
    }
    response = asyncio.run(receiver.handle_sync_push(SimpleNamespace(json=AsyncMock(return_value=data))))
    return response.status, json.loads(response.body)


def test_a_fuller_database_replaces_the_old_one(receiver, tmp_path):
    target = tmp_path / "data" / "games" / "a.db"
    for ids in (["one"], ["one", "two"]):
        source = tmp_path / f"{len(ids)}.db"
        make(source, *ids)
        status, answer = send(receiver, source.read_bytes())
        assert (status, answer["checksum_verified"]) == (200, True)
        assert games(target) == set(ids)
    assert [path.name for path in target.parent.iterdir() if not path.name.endswith("-lock")] == ["a.db"]


@pytest.mark.parametrize("content", ["fewer games", "damaged"])
def test_a_worse_database_changes_nothing(receiver, tmp_path, content):
    target, source = tmp_path / "data" / "games" / "a.db", tmp_path / "source.db"
    make(target, "one", "two")
    make(source, "two", "three")
    before = target.read_bytes()
    data = source.read_bytes()
    if content == "damaged":
        data = data[:100] + b"\xff" * (len(data) - 100)

    status, answer = send(receiver, data)
    assert status == (409 if content == "fewer games" else 400)
    assert "error" in answer
    assert target.read_bytes() == before
    assert [path.name for path in target.parent.iterdir() if not path.name.endswith("-lock")] == ["a.db"]


RESERVED = [
    "data/games/a.db-wal",
    "data/games/a.db-wal/",
    "data/games/a.db-WAL",
    "data/games/a.DB",
    "data/games/a.Db/",
    "data/games/a.db-journal",
    "data/games/.a.db-checked",
    "data/games/.a.DB-Checked",
    "data/games/.a.db-lock",
    "data/games/.a.db.0123456789ab.push",
    "data/games/.a.db.xxxxxxxxxxxx.push.own",
    "data/games/.a.db-lock/x.json",
    "data/games/a.db-wal/x.json",
    "data/games/.a.db-checked/x.json",
    "data/games/a.db/x.json",
]


@pytest.mark.parametrize(
    "name",
    [
        *RESERVED,
        "data/../../outside.db",
        "/x/data/../y.db",
    ],
)
def test_side_files_and_other_folders_are_refused(receiver, tmp_path, name):
    status, _ = send(receiver, b"x", name)
    assert status == 400
    assert not list((tmp_path / "data" / "games").iterdir())
    assert not (tmp_path.parent / "outside.db").exists()


@pytest.mark.parametrize("name", RESERVED)
def test_a_pull_makes_no_file_or_folder_with_such_a_name(tmp_path, name):
    planner = SyncPlanner("node", tmp_path / "data", dict, MagicMock(), threading.Lock(), lambda: False)
    # Without an address, so nothing can be fetched
    result = asyncio.run(planner.handle_sync_pull_request(
        "", 0, "other", [name.removeprefix("data/")], data_dir=tmp_path / "data", auth_headers_fn=lambda _url: {}
    ))
    assert result["error"].startswith("invalid_path:")
    assert not list((tmp_path / "data").iterdir())


def test_unfinished_copies_are_not_offered_to_other_nodes(tmp_path):
    for name in ("games/a.db", "games/.a.db.x1y2/a.db", "selfplay/b/b.db", "selfplay/b/.b.db.x1y2/b.db"):
        make(tmp_path / name, "one")
    planner = SyncPlanner("node", tmp_path, dict, MagicMock(), threading.Lock(), lambda: False)
    manifest = planner.collect_local_manifest(use_cache=False)
    assert sorted(file.path for file in manifest.files) == ["games/a.db", "selfplay/b/b.db"]


def test_database_with_a_slash_at_its_end_is_compared_too(receiver, tmp_path):
    target, source = tmp_path / "data" / "games" / "a.db", tmp_path / "source.db"
    make(target, "one", "two")
    make(source, "one")
    assert send(receiver, source.read_bytes(), "data/games/a.db/")[0] == 409
    assert games(target) == {"one", "two"}


@pytest.mark.parametrize("name", ["data/training/a.npz", "data/games/a.db.json", "data/games/.a.json"])
def test_other_files_are_stored_as_before(receiver, tmp_path, name):
    assert send(receiver, b"new", name)[0] == 200
    assert (tmp_path / name).read_bytes() == b"new"


def test_a_large_file_is_confirmed_only_if_it_is_here(receiver, tmp_path):
    """Its sender doesn't send the content. The file can only have come another way."""
    target, content = tmp_path / "data" / "games" / "a.db", b"whole file"
    data = {
        "file_path": "data/games/a.db",
        "checksum": hashlib.sha256(content).hexdigest(),
        "file_size": len(content),
        "source_node": "node",
        "pull_required": True,
    }

    def announce() -> bool:
        response = asyncio.run(receiver.handle_sync_push(SimpleNamespace(json=AsyncMock(return_value=data))))
        assert response.status == 200
        return json.loads(response.body)["checksum_verified"]

    manifest = cluster_manifest.get_cluster_manifest.return_value
    assert not announce()
    for other in (content[:5], b"other file"):
        target.write_bytes(other)
        assert not announce()
    manifest.register_sync_receipt.assert_not_called()

    target.write_bytes(content)
    assert announce()
    assert manifest.register_sync_receipt.call_args.args[0].verified


@pytest.fixture
def sender(tmp_path):
    """A sender with a real manifest, for the files in tmp_path/games."""
    daemon = SyncPushDaemon()
    daemon._manifest = cluster_manifest.ClusterManifest(tmp_path / "manifest.db")
    daemon._coordinator_url = "http://192.0.2.1"
    daemon._get_data_dir = lambda: tmp_path / "games"
    daemon._emit_event = AsyncMock()
    daemon._session = MagicMock()
    daemon._session.post.return_value.__aexit__ = AsyncMock(return_value=None)
    return daemon


def answer(daemon: SyncPushDaemon, status: int, verified: bool) -> None:
    result = {"checksum_verified": verified, "node_id": "coordinator"}
    response = MagicMock(status=status, json=AsyncMock(return_value=result), text=AsyncMock(return_value=""))
    daemon._session.post.return_value.__aenter__ = AsyncMock(return_value=response)


def make_old(path: Path, *game_ids: str) -> None:
    make(path, *game_ids)
    old = time.time() - 2 * 86_400
    os.utime(path, (old, old))


@pytest.mark.parametrize(("status", "size"), [(200, 50), (200, 0), (409, 50), (400, 50)])
def test_an_unconfirmed_file_stays_unsent_but_lets_others_through(sender, tmp_path, monkeypatch, status, size):
    monkeypatch.setattr(sync_push_daemon, "MAX_INLINE_SIZE_MB", size)
    # It rewrites a file, which then waits a day like any that was just written to
    monkeypatch.setattr(sync_push_daemon, "prepare_database_for_transfer", lambda _path: (True, ""))
    sender.config.max_files_per_cycle = 1
    for name in ("a.db", "b.db"):
        make_old(tmp_path / "games" / name, name)

    answer(sender, status, verified=False)
    assert asyncio.run(sender._push_pending_files()) == 0
    assert len(sender._manifest.get_pending_sync_files(data_dir=tmp_path / "games")) == 2

    answer(sender, 200, verified=True)
    assert asyncio.run(sender._push_pending_files()) == 1  # The other one
    [unsent] = sender._manifest.get_pending_sync_files(data_dir=tmp_path / "games")
    assert asyncio.run(sender._push_pending_files()) == 0  # It waits
    monkeypatch.setattr(sync_push_daemon, "NOT_TAKEN_WAIT_SECONDS", -1.0)
    assert asyncio.run(sender._push_pending_files()) == 1
    assert Path(sender._session.post.call_args.kwargs["json"]["file_path"]) == unsent
    assert not sender._manifest.get_pending_sync_files(data_dir=tmp_path / "games")


def test_files_that_are_too_large_let_others_through(sender, tmp_path):
    sender.config.max_files_per_cycle = 1
    sender.config.max_file_size_mb = 0.05
    for name, count in (("a.db", 5000), ("b.db", 1), ("c.db", 5000)):  # Whichever way they are sorted
        make_old(tmp_path / "games" / name, *map(str, range(count)))
    answer(sender, 200, verified=True)

    assert sum(asyncio.run(sender._push_pending_files()) for _ in range(3)) == 1
    unsent = sender._manifest.get_pending_sync_files(data_dir=tmp_path / "games")
    assert {path.name for path in unsent} == {"a.db", "c.db"}


@pytest.mark.parametrize("changed", ["a.db", "a.db-wal"])
def test_a_file_that_changed_after_it_was_sent_is_sent_again(sender, tmp_path, changed):
    folder = tmp_path / "games"
    make_old(folder / "a.db", "one")
    answer(sender, 200, verified=True)
    assert asyncio.run(sender._push_pending_files()) == 1
    assert not sender._manifest.get_pending_sync_files(max_age_hours=0, data_dir=folder)

    (folder / changed).touch()
    if changed == "a.db-wal":
        (folder / changed).write_bytes(b"new games")
    later = time.time() + 60
    os.utime(folder / changed, (later, later))
    with patch.object(cluster_manifest.time, "time", return_value=later + 60):
        assert sender._manifest.get_pending_sync_files(max_age_hours=0, data_dir=folder) == [folder / "a.db"]


def test_sender_brings_in_the_wal_file_or_waits(tmp_path):
    source = tmp_path / "a.db"
    daemon = SyncPushDaemon()
    daemon._manifest = MagicMock()
    daemon._coordinator_url = "http://192.0.2.1"
    answer = MagicMock(status=200, json=AsyncMock(return_value={"checksum_verified": True}))
    daemon._session = MagicMock()
    daemon._session.post.return_value.__aenter__ = AsyncMock(return_value=answer)
    daemon._session.post.return_value.__aexit__ = AsyncMock(return_value=None)

    with closing(make(source, "one", keep_open=True)):
        assert not asyncio.run(daemon._push_file(source))  # In use, so its -wal can't be brought in
        daemon._session.post.assert_not_called()
    assert asyncio.run(daemon._push_file(source))
    sent = tmp_path / "sent" / "a.db"
    sent.parent.mkdir()
    sent.write_bytes(base64.b64decode(daemon._session.post.call_args.kwargs["json"]["content"]))
    assert games(sent) == {"one"}
