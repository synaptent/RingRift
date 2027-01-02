"""Regression tests for live /health and /ready probes in health_registry and app.main."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.distributed import health_registry
from app.distributed.health_registry import ComponentHealthStatus, HealthLevel, HealthRegistry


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


def test_broken_db_symlink_warns_without_failing_health_and_ready_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken .db symlink in data/games must produce WARNING, keeping /health and /ready at 200."""
    games_dir = tmp_path / "games"
    games_dir.mkdir()

    good_db = games_dir / "good.db"
    conn = sqlite3.connect(good_db)
    conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
    conn.commit()
    conn.close()

    broken_link = games_dir / "aaa_offline_drive.db"
    broken_link.symlink_to(tmp_path / "unmounted" / "missing.db")

    loop_link = games_dir / "aab_loop.db"
    loop_link.symlink_to(loop_link)

    monkeypatch.setattr("app.utils.paths.DATA_DIR", tmp_path)
    monkeypatch.setattr(
        "app.distributed.db_utils.get_db_path",
        lambda *_a, **_kw: tmp_path / "missing_elo.db",
    )

    status = health_registry.check_database()
    assert status.level == HealthLevel.WARNING
    assert status.healthy is True
    assert status.details["valid_count"] == 1
    assert "aaa_offline_drive.db" in status.details["invalid_files"]
    assert "aab_loop.db" in status.details["invalid_files"]

    fake_mem = MagicMock(percent=40.0, available=4 * 1024**3)
    fake_disk = MagicMock(percent=40.0, free=50 * 1024**3)
    with (
        patch("psutil.cpu_percent", return_value=10.0),
        patch("psutil.virtual_memory", return_value=fake_mem),
        patch("psutil.disk_usage", return_value=fake_disk),
    ):
        client = TestClient(app_main.app)
        health_resp = client.get("/health")
        ready_resp = client.get("/ready")

    assert health_resp.status_code == 200
    assert health_resp.json()["components"]["database"] == "warning"
    assert ready_resp.status_code == 200
    assert ready_resp.json() == {"ready": True}


def test_registry_tracks_counts_cleans_history_on_unregister_and_honors_nonpositive_limit() -> None:
    """run_check tracks check/error counts, unregister clears history, and limit<=0 returns []."""
    registry = HealthRegistry()
    name = "unit_test_counter_check"
    outcomes = iter(
        [
            ComponentHealthStatus.ok("fine"),
            ComponentHealthStatus.error("down"),
            ComponentHealthStatus.warning("slow"),
        ]
    )

    registry.register(name, lambda: next(outcomes), override=True)
    try:
        r1 = registry.run_check(name)
        r2 = registry.run_check(name)
        r3 = registry.run_check(name)

        assert (r1.check_count, r1.error_count) == (1, 0)
        assert (r2.check_count, r2.error_count) == (2, 1)
        assert (r3.check_count, r3.error_count) == (3, 1)
        assert registry.get_check_history(name, limit=0) == []
        assert registry.get_check_history(name, limit=-3) == []
        assert len(registry.get_check_history(name, limit=2)) == 2
    finally:
        assert registry.unregister(name) is True

    assert registry.get_check_history(name) == []
    assert name not in registry._check_history


def test_health_registry_concurrent_init_waits_for_full_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent /health and /ready threads must never observe a half-initialized HealthRegistry."""
    saved_instance = HealthRegistry._instance
    saved_registry = health_registry._registry
    entered_builtin = threading.Event()
    allow_builtin_finish = threading.Event()
    orig_register_builtin = HealthRegistry._register_builtin_checks

    def slow_register_builtin(self: HealthRegistry) -> None:
        entered_builtin.set()
        assert allow_builtin_finish.wait(timeout=5.0)
        orig_register_builtin(self)

    HealthRegistry._instance = None
    health_registry._registry = None
    monkeypatch.setattr(HealthRegistry, "_register_builtin_checks", slow_register_builtin)

    errors: list[BaseException] = []
    checks_seen_by_second_thread: list[list[str]] = []
    second_thread_finished = threading.Event()

    def init_first() -> None:
        try:
            health_registry.get_registry()
        except BaseException as exc:  # noqa: BLE001 - captured for assertion
            errors.append(exc)

    def init_second() -> None:
        try:
            assert entered_builtin.wait(timeout=5.0)
            reg = health_registry.get_registry()
            checks_seen_by_second_thread.append(reg.list_checks())
        except BaseException as exc:  # noqa: BLE001 - captured for assertion
            errors.append(exc)
        finally:
            second_thread_finished.set()

    try:
        t1 = threading.Thread(target=init_first)
        t2 = threading.Thread(target=init_second)
        t1.start()
        t2.start()
        assert entered_builtin.wait(timeout=5.0)
        # While thread 1 is still initializing built-in checks, thread 2 must
        # block on the class lock rather than returning a partial singleton.
        returned_early = second_thread_finished.wait(timeout=0.15)
        allow_builtin_finish.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
    finally:
        allow_builtin_finish.set()
        HealthRegistry._instance = saved_instance
        health_registry._registry = saved_registry

    assert not errors, f"Concurrent HealthRegistry init raised: {errors!r}"
    assert returned_early is False
    assert checks_seen_by_second_thread == [["system_resources", "database_connectivity"]]


def test_health_registry_resource_checks_flag_nonfinite_psutil_readings_and_stay_json_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-finite psutil readings must produce WARNING with strict RFC 8259 JSON-safe details."""
    import json

    monkeypatch.setattr("app.utils.paths.DATA_DIR", tmp_path)
    bad_mem = MagicMock(percent=float("nan"), available=float("inf"))
    bad_disk = MagicMock(percent=float("nan"), free=float("-inf"))

    with (
        patch("psutil.cpu_percent", return_value=float("nan")),
        patch("psutil.virtual_memory", return_value=bad_mem),
        patch("psutil.disk_usage", return_value=bad_disk),
    ):
        sys_status = HealthRegistry()._check_system_resources()
        mem_status = health_registry.check_memory()
        disk_status = health_registry.check_disk()

    assert sys_status.level == HealthLevel.WARNING
    assert "CPU" in sys_status.message
    assert "memory" in sys_status.message.lower()
    assert "disk" in sys_status.message.lower()
    assert mem_status.level == HealthLevel.WARNING
    assert disk_status.level == HealthLevel.WARNING

    # All details must serialize cleanly under strict JSON (no NaN / Infinity).
    for status in (sys_status, mem_status, disk_status):
        json.dumps(status.to_dict(), allow_nan=False)
    assert sys_status.details["cpu_percent"] is None
    assert sys_status.details["memory_percent"] is None
    assert sys_status.details["memory_available_gb"] is None
    assert sys_status.details["disk_percent"] is None
    assert sys_status.details["disk_free_gb"] is None
    assert mem_status.details["percent"] is None
    assert mem_status.details["available_mb"] is None
    assert disk_status.details["percent"] is None
    assert disk_status.details["free_gb"] is None
