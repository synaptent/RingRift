"""POST /sync/push must never replace a database with one that lacks some of its games."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.coordination.sync_push_daemon import SyncPushDaemon
from app.distributed import cluster_manifest
from scripts.p2p.handlers import sync
from scripts.p2p.handlers.sync import SyncHandlersMixin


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


@pytest.mark.parametrize(
    "name",
    [
        "data/games/a.db-wal",
        "data/games/a.db-wal/",
        "data/games/a.db-WAL",
        "data/games/a.db-journal",
        "data/../../outside.db",
        "/x/data/../y.db",
    ],
)
def test_side_files_and_other_folders_are_refused(receiver, tmp_path, name):
    status, _ = send(receiver, b"x", name)
    assert status == 400
    assert not list((tmp_path / "data" / "games").iterdir())
    assert not (tmp_path.parent / "outside.db").exists()


@pytest.mark.parametrize("name", ["data/games/a.DB", "data/games/a.db/"])
def test_other_spellings_of_a_database_are_compared_too(receiver, tmp_path, name):
    target, source = tmp_path / "data" / "games" / Path(name).name, tmp_path / "source.db"
    make(target, "one", "two")
    make(source, "one")
    assert send(receiver, source.read_bytes(), name)[0] == 409
    assert games(target) == {"one", "two"}


def test_other_files_are_stored_as_before(receiver, tmp_path):
    assert send(receiver, b"new", "data/training/a.npz")[0] == 200
    assert (tmp_path / "data" / "training" / "a.npz").read_bytes() == b"new"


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
