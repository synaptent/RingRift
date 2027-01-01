"""Read-only SQLite, WAL safety, and non-blocking tests for GET /admin/velocity."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from pathlib import Path

import pytest
from fastapi import HTTPException

from app import main as app_main


def _create_closed_wal_elo_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                board_type TEXT,
                num_players INTEGER,
                rating REAL,
                participant_id TEXT,
                games_played INTEGER,
                archived_at TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO elo_ratings VALUES (?, ?, ?, ?, ?, NULL)",
            ("hex8", 2, 1850.5, "candidate_a", 120),
        )
        conn.execute(
            "INSERT INTO elo_ratings VALUES (?, ?, ?, ?, ?, NULL)",
            ("square8", 2, 2050.0, "candidate_b", 200),
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    for suffix in ("-wal", "-shm"):
        sidecar = db_path.with_name(db_path.name + suffix)
        if sidecar.exists():
            sidecar.unlink()


def test_admin_velocity_preserves_wal_beside_empty_elo_db(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """GET /admin/velocity must never open an empty Elo DB read-write and delete its -wal."""
    fake_main_file = tmp_path / "app" / "main.py"
    db_path = tmp_path / "data" / "unified_elo.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_bytes(b"")
    wal_path = tmp_path / "data" / "unified_elo.db-wal"
    wal_bytes = b"pending-elo-wal-frames"
    wal_path.write_bytes(wal_bytes)

    monkeypatch.setattr(app_main, "__file__", str(fake_main_file))

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(app_main.admin_velocity_dashboard(_=True))

    assert exc_info.value.status_code == 500
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


def test_admin_velocity_offloads_sqlite_read_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """GET /admin/velocity must offload SQLite queries off the uvicorn asyncio event loop."""
    fake_main_file = tmp_path / "app" / "main.py"
    db_path = tmp_path / "data" / "unified_elo.db"
    _create_closed_wal_elo_db(db_path)
    monkeypatch.setattr(app_main, "__file__", str(fake_main_file))

    entered = threading.Event()
    release = threading.Event()
    observed: dict[str, object] = {}
    orig_connect = sqlite3.connect

    def slow_connect(*args, **kwargs):
        observed["thread_id"] = threading.get_ident()
        entered.set()
        observed["unblocked_by_event_loop"] = release.wait(timeout=0.15)
        return orig_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", slow_connect)

    async def _driver() -> tuple[dict[str, object], int]:
        loop_thread_id = threading.get_ident()
        task = asyncio.create_task(app_main.admin_velocity_dashboard(_=True))

        async def _unblock() -> None:
            for _ in range(200):
                if entered.is_set():
                    release.set()
                    return
                await asyncio.sleep(0.002)

        unblocker = asyncio.create_task(_unblock())
        try:
            result = await task
        finally:
            release.set()
            await unblocker
        return result, loop_thread_id

    result, loop_thread_id = asyncio.run(_driver())

    assert observed["unblocked_by_event_loop"] is True
    assert observed["thread_id"] != loop_thread_id
    assert result["total_configs"] == 2
    assert result["configs_met"] == 1
    assert result["configs_unmet"] == 1
    assert result["configs"][0]["config"] == "square8_2p"
    assert result["configs"][1]["config"] == "hex8_2p"
