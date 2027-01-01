"""WAL-snapshot download integrity regression tests for P2P HTTP DB endpoints."""

from __future__ import annotations

import asyncio
import shutil
import sqlite3
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from scripts.p2p.handlers.elo_sync import EloSyncHandlersMixin
from scripts.p2p.handlers.sync import SyncHandlersMixin

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


class _TestEloHandler(EloSyncHandlersMixin):
    def __init__(self, ringrift_path: Path) -> None:
        self.node_id = "test-node"
        self.ringrift_path = str(ringrift_path)
        self.elo_sync_manager = None
        self.sync_in_progress = False


class _TestSyncHandler(SyncHandlersMixin):
    def __init__(self, data_dir: Path) -> None:
        self.node_id = "test-node"
        self.auth_token = ""
        self._data_dir = data_dir

    def get_data_directory(self) -> Path:
        return self._data_dir


def _create_wal_db(
    db_path: Path,
    base_ids: list[str],
    wal_only_ids: list[str],
) -> None:
    """Create a WAL-mode SQLite DB with *wal_only_ids* committed only in -wal."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE records (id TEXT PRIMARY KEY)")
        for rid in base_ids:
            conn.execute("INSERT INTO records VALUES (?)", (rid,))
        conn.commit()
    finally:
        conn.close()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA wal_autocheckpoint = 0")
        for rid in wal_only_ids:
            conn.execute("INSERT INTO records VALUES (?)", (rid,))
        conn.commit()
        wal_path = Path(f"{db_path}-wal")
        assert wal_path.exists() and wal_path.stat().st_size > 0
        raw_db = db_path.read_bytes()
        raw_wal = wal_path.read_bytes()
    finally:
        conn.close()
    db_path.write_bytes(raw_db)
    Path(f"{db_path}-wal").write_bytes(raw_wal)


def _read_record_ids(db_bytes: bytes, tmp_path: Path, name: str) -> set[str]:
    out = tmp_path / name
    out.write_bytes(db_bytes)
    conn = sqlite3.connect(str(out))
    try:
        return {row[0] for row in conn.execute("SELECT id FROM records").fetchall()}
    finally:
        conn.close()


def test_handle_elo_sync_download_includes_uncheckpointed_wal(tmp_path: Path) -> None:
    """GET /elo/sync/db must ship committed WAL rows from unified_elo.db."""
    db_path = tmp_path / "ai-service" / "data" / "unified_elo.db"
    _create_wal_db(db_path, ["m_base"], ["m_wal_1", "m_wal_2"])

    handler = _TestEloHandler(tmp_path)
    resp = asyncio.run(handler.handle_elo_sync_download(SimpleNamespace()))

    assert resp.status == 200
    assert _read_record_ids(resp.body, tmp_path, "dl_elo.db") == {"m_base", "m_wal_1", "m_wal_2"}


def test_handle_elo_progress_download_includes_uncheckpointed_wal(tmp_path: Path) -> None:
    """GET /elo/progress/db must ship committed WAL rows from elo_progress.db."""
    db_path = tmp_path / "ai-service" / "data" / "elo_progress.db"
    _create_wal_db(db_path, ["snap_base"], ["snap_wal_1"])

    handler = _TestEloHandler(tmp_path)
    resp = asyncio.run(handler.handle_elo_progress_download(SimpleNamespace()))

    assert resp.status == 200
    assert _read_record_ids(resp.body, tmp_path, "dl_progress.db") == {"snap_base", "snap_wal_1"}


def test_handle_sync_file_includes_uncheckpointed_wal_for_db(tmp_path: Path) -> None:
    """GET /sync/file?path=games/selfplay.db must ship committed WAL rows."""
    data_dir = tmp_path / "data"
    db_path = data_dir / "games" / "selfplay.db"
    _create_wal_db(db_path, ["game_base"], ["game_wal_1", "game_wal_2"])

    async def _fetch() -> tuple[int, bytes]:
        handler = _TestSyncHandler(data_dir)
        app = web.Application()
        app.router.add_get("/sync/file", handler.handle_sync_file)
        async with (
            TestClient(TestServer(app, host="127.0.0.1")) as client,
            client.get("/sync/file", params={"path": "games/selfplay.db"}) as resp,
        ):
            return resp.status, await resp.read()

    status, body = asyncio.run(_fetch())

    assert status == 200
    assert _read_record_ids(body, tmp_path, "dl_sync.db") == {"game_base", "game_wal_1", "game_wal_2"}


def test_p2p_db_download_endpoints_fail_closed_and_preserve_wal_on_empty_db(tmp_path: Path) -> None:
    """0-byte .db beside non-empty -wal must return HTTP 500 and leave -wal untouched."""
    wal_bytes = b"pending-wal-frames" * 4

    elo_db = tmp_path / "ai-service" / "data" / "unified_elo.db"
    elo_db.parent.mkdir(parents=True, exist_ok=True)
    elo_db.write_bytes(b"")
    elo_wal = Path(f"{elo_db}-wal")
    elo_wal.write_bytes(wal_bytes)

    prog_db = tmp_path / "ai-service" / "data" / "elo_progress.db"
    prog_db.write_bytes(b"")
    prog_wal = Path(f"{prog_db}-wal")
    prog_wal.write_bytes(wal_bytes)

    elo_handler = _TestEloHandler(tmp_path)
    resp_elo = asyncio.run(elo_handler.handle_elo_sync_download(SimpleNamespace()))
    assert resp_elo.status == 500
    assert elo_wal.exists() and elo_wal.read_bytes() == wal_bytes

    resp_prog = asyncio.run(elo_handler.handle_elo_progress_download(SimpleNamespace()))
    assert resp_prog.status == 500
    assert prog_wal.exists() and prog_wal.read_bytes() == wal_bytes

    sync_data = tmp_path / "sync_data"
    sync_db = sync_data / "games" / "empty.db"
    sync_db.parent.mkdir(parents=True, exist_ok=True)
    sync_db.write_bytes(b"")
    sync_wal = Path(f"{sync_db}-wal")
    sync_wal.write_bytes(wal_bytes)

    async def _fetch_empty() -> int:
        handler = _TestSyncHandler(sync_data)
        app = web.Application()
        app.router.add_get("/sync/file", handler.handle_sync_file)
        async with (
            TestClient(TestServer(app, host="127.0.0.1")) as client,
            client.get("/sync/file", params={"path": "games/empty.db"}) as resp,
        ):
            return resp.status

    assert asyncio.run(_fetch_empty()) == 500
    assert sync_wal.exists() and sync_wal.read_bytes() == wal_bytes


def test_p2p_db_downloads_return_507_when_temp_space_insufficient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP DB snapshot endpoints must check temp-dir free space and return 507."""
    ringrift_root = tmp_path / "repo"
    elo_db = ringrift_root / "ai-service" / "data" / "unified_elo.db"
    prog_db = ringrift_root / "ai-service" / "data" / "elo_progress.db"
    _create_wal_db(elo_db, ["base"], ["wal_only"])
    _create_wal_db(prog_db, ["base"], ["wal_only"])

    sync_data = tmp_path / "sync_data"
    sync_db = sync_data / "games" / "live.db"
    _create_wal_db(sync_db, ["base"], ["wal_only"])

    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: _DiskUsage(total=1024 * 1024, used=1024 * 1024 - 1024, free=1024),
    )

    elo_handler = _TestEloHandler(ringrift_root)
    resp_elo = asyncio.run(elo_handler.handle_elo_sync_download(SimpleNamespace()))
    assert resp_elo.status == 507

    resp_prog = asyncio.run(elo_handler.handle_elo_progress_download(SimpleNamespace()))
    assert resp_prog.status == 507

    async def _fetch_sync() -> int:
        handler = _TestSyncHandler(sync_data)
        app = web.Application()
        app.router.add_get("/sync/file", handler.handle_sync_file)
        async with (
            TestClient(TestServer(app, host="127.0.0.1")) as client,
            client.get("/sync/file", params={"path": "games/live.db"}) as resp,
        ):
            return resp.status

    assert asyncio.run(_fetch_sync()) == 507
