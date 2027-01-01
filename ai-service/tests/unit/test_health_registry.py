"""Regression tests for live /health and /ready probes in health_registry and app.main."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app import main as app_main
from app.distributed import health_registry
from app.distributed.health_registry import HealthLevel, HealthRegistry


def test_check_disk_falls_back_to_existing_parent_when_data_dir_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing DATA_DIR on a fresh deployment must not turn /health and /ready into 503."""
    missing_dir = tmp_path / "not_created_yet" / "nested"
    monkeypatch.setattr("app.utils.paths.DATA_DIR", missing_dir)

    seen_paths: list[str] = []

    def fake_disk_usage(path: str):
        seen_paths.append(path)
        if not Path(path).exists():
            raise FileNotFoundError(path)
        return MagicMock(percent=40.0, free=50 * 1024**3)

    with patch("psutil.disk_usage", side_effect=fake_disk_usage):
        status = health_registry.check_disk()

    assert status.level == HealthLevel.OK, f"unexpected status: {status.message}"
    assert status.healthy is True
    assert seen_paths == [str(tmp_path)]
    assert status.details["path"] == str(tmp_path)


def test_check_system_resources_does_not_block_with_cpu_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """System resource check must use non-blocking psutil.cpu_percent(interval=None)."""
    seen_intervals: list[float | None] = []

    def fake_cpu_percent(interval: float | None = None) -> float:
        seen_intervals.append(interval)
        return 12.5

    fake_mem = MagicMock(percent=40.0, available=4 * 1024**3)
    fake_disk = MagicMock(percent=30.0, free=50 * 1024**3)

    with (
        patch("psutil.cpu_percent", side_effect=fake_cpu_percent),
        patch("psutil.virtual_memory", return_value=fake_mem),
        patch("psutil.disk_usage", return_value=fake_disk),
    ):
        status = HealthRegistry()._check_system_resources()

    assert status.level == HealthLevel.OK
    assert seen_intervals == [None]


def test_check_database_preserves_wal_and_detects_corrupt_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Health DB check must open read-only, preserve pending WAL files, and detect corruption."""
    games_dir = tmp_path / "games"
    games_dir.mkdir()

    good_db = games_dir / "good.db"
    conn = sqlite3.connect(good_db)
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
    conn.commit()
    conn.close()

    empty_db = games_dir / "empty.db"
    empty_db.write_bytes(b"")
    wal_file = games_dir / "empty.db-wal"
    wal_bytes = b"pending-wal-data"
    wal_file.write_bytes(wal_bytes)

    corrupt_db = games_dir / "corrupt.db"
    corrupt_db.write_bytes(b"definitely not a sqlite database header")

    monkeypatch.setattr("app.utils.paths.DATA_DIR", tmp_path)

    status = health_registry.check_database()

    assert wal_file.exists(), "health probe deleted pending -wal sidecar beside 0-byte DB"
    assert wal_file.read_bytes() == wal_bytes
    assert status.level == HealthLevel.WARNING
    assert status.details["valid_count"] == 1
    assert set(status.details["invalid_files"]) == {"empty.db", "corrupt.db"}


def test_builtin_elo_database_check_preserves_wal_and_closes_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unreadable Elo DB must warn (not fail /health with 503), preserve WAL, and close on error."""
    elo_db = tmp_path / "unified_elo.db"
    elo_db.write_bytes(b"")
    elo_wal = tmp_path / "unified_elo.db-wal"
    elo_wal.write_bytes(b"uncheckpointed-elo-wal")

    monkeypatch.setattr("app.distributed.db_utils.get_db_path", lambda *_a, **_kw: elo_db)
    monkeypatch.setattr("app.utils.paths.DATA_DIR", tmp_path)
    registry = HealthRegistry()

    status = registry._check_database()
    assert status.level == HealthLevel.WARNING
    assert elo_wal.exists(), "_check_database deleted pending -wal sidecar beside 0-byte Elo DB"
    assert elo_wal.read_bytes() == b"uncheckpointed-elo-wal"

    fake_mem = MagicMock(percent=40.0, available=4 * 1024**3)
    fake_disk = MagicMock(percent=40.0, free=50 * 1024**3)
    with (
        patch("psutil.cpu_percent", return_value=10.0),
        patch("psutil.virtual_memory", return_value=fake_mem),
        patch("psutil.disk_usage", return_value=fake_disk),
    ):
        payload = health_registry.health_endpoint_handler()
    assert payload["status"] == "healthy"
    assert payload["components"]["database_connectivity"] == "warning"
    assert any("database_connectivity" in w for w in payload["warnings"])
    assert elo_wal.exists()

    fake_conn = MagicMock()
    fake_conn.execute.side_effect = sqlite3.DatabaseError("boom")
    with (
        patch("app.utils.sqlite_utils.open_readonly_sqlite", return_value=fake_conn),
        patch("sqlite3.connect", return_value=fake_conn),
    ):
        err_status = registry._check_database()

    assert err_status.level == HealthLevel.WARNING
    fake_conn.close.assert_called_once()


@pytest.mark.asyncio
async def test_health_and_ready_routes_offload_sync_checks_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health and GET /ready must offload blocking probes off the asyncio event loop."""
    loop_thread = threading.current_thread()
    health_threads: list[threading.Thread] = []
    ready_threads: list[threading.Thread] = []

    def fake_health_handler() -> dict[str, str]:
        health_threads.append(threading.current_thread())
        return {"status": "healthy"}

    def fake_ready_check() -> bool:
        ready_threads.append(threading.current_thread())
        return True

    monkeypatch.setattr(health_registry, "health_endpoint_handler", fake_health_handler)
    monkeypatch.setattr(health_registry, "readiness_check", fake_ready_check)

    health_resp = await app_main.health_check()
    ready_resp = await app_main.readiness_check()

    assert health_resp.status_code == 200
    assert ready_resp.status_code == 200
    assert len(health_threads) == 1
    assert health_threads[0] is not loop_thread
    assert len(ready_threads) == 1
    assert ready_threads[0] is not loop_thread
