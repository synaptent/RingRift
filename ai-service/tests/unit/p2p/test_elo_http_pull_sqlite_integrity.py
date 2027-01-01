"""Regression tests for SQLite validation, stale WAL sidecar cleanup,
permission preservation, and temp-file cleanup in Elo HTTP DB pulls
(scripts/p2p/loops/elo_sync_loop.py and scripts/production_elo_sync.py).
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import production_elo_sync
from scripts.p2p.loops.elo_sync_loop import EloSyncLoop


def _make_standalone_db_bytes(tmp_path: Path, name: str, rows: list[tuple[str, float]]) -> bytes:
    path = tmp_path / name
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE ratings (model_id TEXT PRIMARY KEY, elo REAL)")
        conn.executemany("INSERT INTO ratings VALUES (?, ?)", rows)
        conn.commit()
    return path.read_bytes()


def _make_wal_db(db_path: Path, base_rows: list[tuple[str, float]], wal_rows: list[tuple[str, float]]) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE ratings (model_id TEXT PRIMARY KEY, elo REAL)")
    conn.executemany("INSERT INTO ratings VALUES (?, ?)", base_rows)
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.executemany("INSERT INTO ratings VALUES (?, ?)", wal_rows)
    conn.commit()
    assert db_path.with_name(f"{db_path.name}-wal").stat().st_size > 0
    return conn


class _FakeResponse:
    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self._body = body

    async def read(self) -> bytes:
        return self._body

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *_args) -> bool:
        return False


class _FakeSession:
    def __init__(self, status: int, body: bytes) -> None:
        self._resp = _FakeResponse(status, body)

    def get(self, _url: str, **_kwargs) -> _FakeResponse:
        return self._resp

    async def __aenter__(self) -> _FakeSession:
        return self

    async def __aexit__(self, *_args) -> bool:
        return False


@pytest.mark.asyncio
async def test_elo_sync_loop_rejects_corrupt_http_payload_and_leaves_no_temp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RINGRIFT_IS_COORDINATOR", "false")
    monkeypatch.setenv("RINGRIFT_COORDINATOR_URL", "http://127.0.0.1:8770")

    good_bytes = _make_standalone_db_bytes(tmp_path, "seed.db", [("m1", 1600.0)])
    live_path = tmp_path / "data" / "elo_progress.db"
    live_path.parent.mkdir(parents=True, exist_ok=True)
    live_path.write_bytes(good_bytes)
    os.chmod(live_path, 0o644)

    loop = EloSyncLoop(get_elo_sync_manager=lambda: None, get_sync_in_progress=lambda: False)
    fake_session = _FakeSession(200, b"<html>502 Bad Gateway</html>")

    with patch("aiohttp.ClientSession", return_value=fake_session):
        await loop._sync_elo_progress()

    assert live_path.read_bytes() == good_bytes
    assert list(live_path.parent.glob("*.db")) == [live_path]


@pytest.mark.asyncio
async def test_elo_sync_loop_clears_stale_wal_sidecars_and_preserves_mode_on_valid_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RINGRIFT_IS_COORDINATOR", "false")
    monkeypatch.setenv("RINGRIFT_COORDINATOR_URL", "http://127.0.0.1:8770")

    live_path = tmp_path / "data" / "elo_progress.db"
    writer = _make_wal_db(live_path, [("old_base", 1500.0)], [("old_wal", 1550.0)])
    os.chmod(live_path, 0o644)

    fresh_bytes = _make_standalone_db_bytes(tmp_path, "fresh.db", [("fresh_model", 2100.0)])
    loop = EloSyncLoop(get_elo_sync_manager=lambda: None, get_sync_in_progress=lambda: False)
    fake_session = _FakeSession(200, fresh_bytes)

    try:
        with patch("aiohttp.ClientSession", return_value=fake_session):
            await loop._sync_elo_progress()
    finally:
        writer.close()

    for suffix in ("-wal", "-shm", "-journal"):
        assert not live_path.with_name(f"{live_path.name}{suffix}").exists()
    assert (live_path.stat().st_mode & 0o777) == 0o644
    with closing(sqlite3.connect(live_path)) as conn:
        assert conn.execute("SELECT model_id, elo FROM ratings").fetchall() == [
            ("fresh_model", 2100.0)
        ]
    assert list(live_path.parent.glob("*.db")) == [live_path]


@pytest.mark.asyncio
async def test_production_elo_sync_rejects_corrupt_payload_and_preserves_existing_db(
    tmp_path: Path,
) -> None:
    good_bytes = _make_standalone_db_bytes(tmp_path, "seed_prod.db", [("m1", 1700.0)])
    live_path = tmp_path / "data" / "unified_elo.db"
    live_path.parent.mkdir(parents=True, exist_ok=True)
    live_path.write_bytes(good_bytes)

    session = _FakeSession(200, b"not a sqlite database at all")
    ok = await production_elo_sync.pull_database(
        session, "http://127.0.0.1:8770", "/elo/sync/db", live_path, "unified_elo.db"
    )

    assert ok is False
    assert live_path.read_bytes() == good_bytes
    assert list(live_path.parent.glob("*.db")) == [live_path]


@pytest.mark.asyncio
async def test_production_elo_sync_clears_stale_wal_sidecars_and_sets_0644(
    tmp_path: Path,
) -> None:
    live_path = tmp_path / "data" / "unified_elo.db"
    writer = _make_wal_db(live_path, [("old_base", 1500.0)], [("old_wal", 1550.0)])

    fresh_bytes = _make_standalone_db_bytes(tmp_path, "fresh_prod.db", [("fresh_prod", 2250.0)])
    session = _FakeSession(200, fresh_bytes)

    try:
        ok = await production_elo_sync.pull_database(
            session, "http://127.0.0.1:8770", "/elo/sync/db", live_path, "unified_elo.db"
        )
    finally:
        writer.close()

    assert ok is True
    for suffix in ("-wal", "-shm", "-journal"):
        assert not live_path.with_name(f"{live_path.name}{suffix}").exists()
    assert (live_path.stat().st_mode & 0o777) == 0o644
    with closing(sqlite3.connect(live_path)) as conn:
        assert conn.execute("SELECT model_id, elo FROM ratings").fetchall() == [
            ("fresh_prod", 2250.0)
        ]
    assert list(live_path.parent.glob("*.db")) == [live_path]
