"""Parity and correctness regression tests for app.distributed.health_checks."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.distributed import health_checks
from app.distributed.health_checks import (
    ComponentHealth,
    HealthChecker,
    HealthRecoveryIntegration,
    check_socket_connections,
)


def test_sqlite_checks_close_connections_on_query_error(tmp_path) -> None:
    """check_data_sync, check_evaluation, and check_coordinator must close SQLite connections
    even when queries fail (e.g., missing table), preventing FD leaks.
    """
    empty_db = tmp_path / "empty.db"
    init_conn = sqlite3.connect(str(empty_db))
    init_conn.execute("CREATE TABLE unrelated (id INTEGER)")
    init_conn.commit()
    init_conn.close()

    opened_conns: list[MagicMock] = []
    real_open = health_checks.open_readonly_sqlite

    def tracking_open(*args, **kwargs):
        real_conn = real_open(*args, **kwargs)
        wrapper = MagicMock(wraps=real_conn)
        wrapper.closed = False

        def _close() -> None:
            wrapper.closed = True
            real_conn.close()

        wrapper.close.side_effect = _close
        opened_conns.append(wrapper)
        return wrapper

    checker = HealthChecker(merged_db_path=empty_db)
    checker.elo_db_path = empty_db
    checker.coordinator_db_path = empty_db

    with patch("app.distributed.health_checks.open_readonly_sqlite", side_effect=tracking_open):
        h_sync = checker.check_data_sync()
        h_eval = checker.check_evaluation()
        h_coord = checker.check_coordinator()

    assert h_sync.status == "error"
    assert h_eval.status == "error"
    assert h_coord.status == "error"
    assert len(opened_conns) == 3
    assert all(c.closed for c in opened_conns), "Leaked open SQLite connection(s) on query error"


def test_check_socket_connections_classifies_unix_sockets_correctly() -> None:
    """AF_UNIX sockets with SOCK_STREAM/SOCK_DGRAM must be counted under 'unix', not 'tcp'/'udp'."""
    unix_stream = SimpleNamespace(family=socket.AF_UNIX, type=socket.SOCK_STREAM, status="NONE")
    unix_dgram = SimpleNamespace(family=socket.AF_UNIX, type=socket.SOCK_DGRAM, status="NONE")
    tcp_sock = SimpleNamespace(family=socket.AF_INET, type=socket.SOCK_STREAM, status="ESTABLISHED")
    udp_sock = SimpleNamespace(family=socket.AF_INET, type=socket.SOCK_DGRAM, status="NONE")

    mock_proc = MagicMock()
    mock_proc.connections.return_value = [unix_stream, unix_dgram, tcp_sock, udp_sock]

    with patch("app.distributed.health_checks.psutil.Process", return_value=mock_proc):
        result = check_socket_connections()

    assert result["total"] == 4
    assert result["by_type"]["unix"] == 2
    assert result["by_type"]["tcp"] == 1
    assert result["by_type"]["udp"] == 1


def test_check_training_handles_non_dict_report_json(tmp_path) -> None:
    """check_training must not crash with AttributeError if training_report.json contains non-dict JSON."""
    run_dir = tmp_path / "logs" / "unified_training" / "run_001"
    run_dir.mkdir(parents=True)
    (run_dir / "training_report.json").write_text("null", encoding="utf-8")

    checker = HealthChecker()
    with patch("app.distributed.health_checks.AI_SERVICE_ROOT", tmp_path):
        health = checker.check_training()

    assert health.status == "warning"
    assert "unreadable" in health.message.lower()


def test_check_training_ignores_loose_files_and_marks_failed_run_unhealthy(tmp_path) -> None:
    """check_training must ignore loose non-directory files (e.g. .DS_Store) and mark
    failed training runs as healthy=False.
    """
    runs_dir = tmp_path / "logs" / "unified_training"
    run_dir = runs_dir / "run_001"
    run_dir.mkdir(parents=True)
    (run_dir / "training_report.json").write_text(json.dumps({"success": False}), encoding="utf-8")

    # Create a newer loose file inside unified_training/
    loose_file = runs_dir / ".DS_Store"
    loose_file.write_text("junk", encoding="utf-8")
    future = time.time() + 60.0
    os.utime(loose_file, (future, future))

    checker = HealthChecker()
    with patch("app.distributed.health_checks.AI_SERVICE_ROOT", tmp_path):
        health = checker.check_training()

    assert "run_001" in health.message
    assert health.status == "warning"
    assert health.healthy is False


def test_check_evaluation_treats_naive_sqlite_iso_timestamp_as_utc(tmp_path) -> None:
    """SQLite CURRENT_TIMESTAMP produces naive UTC strings ('YYYY-MM-DD HH:MM:SS').
    check_evaluation must interpret naive ISO timestamps as UTC, not local timezone.
    """
    db_path = tmp_path / "elo.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE match_history (id INTEGER PRIMARY KEY, timestamp TEXT)")
        # 5 minutes ago in UTC, naive format (exactly as SQLite CURRENT_TIMESTAMP emits)
        utc_now = datetime.now(timezone.utc)
        naive_utc = utc_now.strftime("%Y-%m-%d %H:%M:%S")
        conn.execute("INSERT INTO match_history (timestamp) VALUES (?)", (naive_utc,))
        conn.commit()
    finally:
        conn.close()

    checker = HealthChecker()
    checker.elo_db_path = db_path
    health = checker.check_evaluation()

    assert health.status == "ok"
    assert abs(health.details["age_seconds"]) < 60.0


def test_check_evaluation_rejects_nan_or_unparseable_timestamp(tmp_path) -> None:
    """Non-finite (NaN) timestamps in match_history must NOT silently pass as healthy 'ok'."""
    db_path = tmp_path / "elo_nan.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE match_history (id INTEGER PRIMARY KEY, timestamp REAL)")
        conn.execute("INSERT INTO match_history (timestamp) VALUES (1e999 - 1e999)")
        conn.commit()
    finally:
        conn.close()

    # SQLite stores 1e999 - 1e999 as NULL; test explicit float('nan') via mock cursor
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_cursor.fetchone.side_effect = [(float("nan"),), (5,)]
    mock_conn.cursor.return_value = mock_cursor

    checker = HealthChecker()
    checker.elo_db_path = db_path
    with patch("app.distributed.health_checks.open_readonly_sqlite", return_value=mock_conn):
        health = checker.check_evaluation()

    assert health.healthy is False
    assert health.status == "warning"


def test_check_coordinators_handles_non_dict_entries_and_degraded_status() -> None:
    """check_coordinators must survive non-dict coordinator entries and surface degraded/warning
    coordinators as status='warning', healthy=False.
    """
    payload = {
        "coordinators": {
            "sync_coordinator": {"status": "degraded"},
            "broken_entry": None,
            "bandwidth_manager": {"status": "running"},
        }
    }
    checker = HealthChecker()
    with (
        patch("app.distributed.health_checks.HAS_COORDINATOR_METRICS", True),
        patch("app.distributed.health_checks.collect_all_coordinator_metrics_sync", return_value=payload),
    ):
        health = checker.check_coordinators()

    assert health.healthy is False
    assert health.status == "warning"
    assert "sync_coordinator" in health.message


def test_check_resources_flags_nan_readings_and_unknown_fd_status() -> None:
    """check_resources must flag NaN sensor readings and unknown FD/socket checks instead of
    silently reporting healthy 'ok'.
    """
    mock_mem = SimpleNamespace(percent=float("nan"), available=8 * 1024**3)
    mock_disk = SimpleNamespace(percent=40.0, free=100 * 1024**3)

    checker = HealthChecker()
    with (
        patch("app.distributed.health_checks.psutil.virtual_memory", return_value=mock_mem),
        patch("app.distributed.health_checks.psutil.disk_usage", return_value=mock_disk),
        patch("app.distributed.health_checks.psutil.cpu_percent", return_value=20.0),
        patch(
            "app.distributed.health_checks.check_file_descriptors",
            return_value={"status": "unknown", "count": -1, "limit": -1, "percent_used": 0, "message": "FD check failed"},
        ),
        patch(
            "app.distributed.health_checks.check_socket_connections",
            return_value={"status": "ok", "total": 10, "by_type": {"tcp": 10}, "issues": []},
        ),
    ):
        health = checker.check_resources()

    assert health.healthy is False
    assert health.status == "warning"
    assert "memory" in health.message.lower()


def test_check_file_resources_reports_unknown_not_ok_when_subcheck_fails() -> None:
    """When check_socket_connections fails with status='unknown' and non-empty issues,
    check_file_resources must NOT return healthy=True, status='ok'.
    """
    checker = HealthChecker()
    with (
        patch(
            "app.distributed.health_checks.check_file_descriptors",
            return_value={"status": "ok", "count": 50, "limit": 1024, "percent_used": 4.9, "message": "OK"},
        ),
        patch(
            "app.distributed.health_checks.check_socket_connections",
            return_value={
                "status": "unknown",
                "total": -1,
                "by_type": {},
                "by_status": {},
                "issues": ["Check failed: access denied"],
                "message": "Failed to check socket connections: access denied",
            },
        ),
    ):
        health = checker.check_file_resources()

    assert health.healthy is False
    assert health.status == "unknown"


@pytest.mark.asyncio
async def test_check_and_recover_triggers_recovery_for_warning_only_components() -> None:
    """check_coordinator() returns status='warning' for stale tasks (leaving summary.healthy=True).
    check_and_recover() must still track consecutive warnings and invoke cleanup_stale_jobs().
    """
    ok = ComponentHealth(name="ok", healthy=True, status="ok")
    stale_coord = ComponentHealth(
        name="coordinator",
        healthy=False,
        status="warning",
        message="3 stale tasks detected",
        details={"task_count": 3, "stale_count": 3},
    )
    recovery_mgr = MagicMock()
    recovery_mgr.cleanup_stale_jobs = AsyncMock()

    integration = HealthRecoveryIntegration(recovery_manager=recovery_mgr, auto_recover=True)
    integration._recovery_cooldown = 0

    with (
        patch.object(integration.checker, "check_data_sync", return_value=ok),
        patch.object(integration.checker, "check_training", return_value=ok),
        patch.object(integration.checker, "check_evaluation", return_value=ok),
        patch.object(integration.checker, "check_coordinator", return_value=stale_coord),
        patch.object(integration.checker, "check_coordinators", return_value=ok),
        patch.object(integration.checker, "check_resources", return_value=ok),
        patch.object(integration, "_emit_recovery_event", new_callable=AsyncMock),
    ):
        await integration.check_and_recover()
        await integration.check_and_recover()

    recovery_mgr.cleanup_stale_jobs.assert_awaited_once()


@pytest.mark.asyncio
async def test_check_and_recover_resets_recovered_component_counter_independently() -> None:
    """When component A returns to 'ok' while component B remains in 'error', A's failure counter
    must be reset instead of staying permanently elevated.
    """
    ok_sync = ComponentHealth(name="data_sync", healthy=True, status="ok")
    err_eval = ComponentHealth(name="evaluation", healthy=False, status="error", message="DB corrupt")
    ok = ComponentHealth(name="ok", healthy=True, status="ok")

    integration = HealthRecoveryIntegration(auto_recover=False)
    integration._consecutive_failures["data_sync"] = 4

    with (
        patch.object(integration.checker, "check_data_sync", return_value=ok_sync),
        patch.object(integration.checker, "check_training", return_value=ok),
        patch.object(integration.checker, "check_evaluation", return_value=err_eval),
        patch.object(integration.checker, "check_coordinator", return_value=ok),
        patch.object(integration.checker, "check_coordinators", return_value=ok),
        patch.object(integration.checker, "check_resources", return_value=ok),
    ):
        await integration.check_and_recover()

    assert "data_sync" not in integration._consecutive_failures
    assert integration._consecutive_failures["evaluation"] == 1


@pytest.mark.asyncio
async def test_check_and_recover_notifier_only_and_noop_does_not_burn_cooldown() -> None:
    """1) Notifier-only setup (recovery_manager=None) must still trigger escalation on failure 5.
    2) Failure #1/#2 of data_sync (no action taken) must NOT burn recovery cooldown and block failure #3.
    """
    ok = ComponentHealth(name="ok", healthy=True, status="ok")
    err_sync = ComponentHealth(name="data_sync", healthy=False, status="error", message="Sync down")
    recovery_mgr = MagicMock()
    recovery_mgr.restart_data_sync = AsyncMock()

    integration = HealthRecoveryIntegration(recovery_manager=recovery_mgr, auto_recover=True)
    integration._recovery_cooldown = 300  # Realistic 5-minute cooldown

    with (
        patch.object(integration.checker, "check_data_sync", return_value=err_sync),
        patch.object(integration.checker, "check_training", return_value=ok),
        patch.object(integration.checker, "check_evaluation", return_value=ok),
        patch.object(integration.checker, "check_coordinator", return_value=ok),
        patch.object(integration.checker, "check_coordinators", return_value=ok),
        patch.object(integration.checker, "check_resources", return_value=ok),
        patch.object(integration, "_emit_recovery_event", new_callable=AsyncMock),
    ):
        # Failures 1 and 2 take no recovery action, so failure 3 MUST NOT be blocked by cooldown
        await integration.check_and_recover()
        await integration.check_and_recover()
        await integration.check_and_recover()

    recovery_mgr.restart_data_sync.assert_awaited_once()

    # Notifier-only integration must escalate at failure 5 without requiring a recovery_manager
    notifier = MagicMock()
    notifier.send_alert = AsyncMock()
    notify_only = HealthRecoveryIntegration(recovery_manager=None, notifier=notifier, auto_recover=True)
    notify_only._recovery_cooldown = 300
    notify_only._consecutive_failures["evaluation"] = 4
    err_eval = ComponentHealth(name="evaluation", healthy=False, status="error", message="Elo DB dead")

    with (
        patch.object(notify_only.checker, "check_data_sync", return_value=ok),
        patch.object(notify_only.checker, "check_training", return_value=ok),
        patch.object(notify_only.checker, "check_evaluation", return_value=err_eval),
        patch.object(notify_only.checker, "check_coordinator", return_value=ok),
        patch.object(notify_only.checker, "check_coordinators", return_value=ok),
        patch.object(notify_only.checker, "check_resources", return_value=ok),
        patch.object(notify_only, "_emit_recovery_event", new_callable=AsyncMock),
    ):
        await notify_only.check_and_recover()

    notifier.send_alert.assert_awaited_once()


@pytest.mark.asyncio
async def test_trigger_recovery_escalation_marks_completed_and_protects_details() -> None:
    """Successful escalation must emit RECOVERY_COMPLETED (not RECOVERY_FAILED), and
    _notify_escalation must handle colliding detail keys without clobbering canonical fields.
    """
    notifier = MagicMock()
    notifier.send_alert = AsyncMock()
    integration = HealthRecoveryIntegration(notifier=notifier, auto_recover=True)
    integration._recovery_cooldown = 0

    emitted: list[tuple] = []

    async def capture_event(event_type, component, failure_count, message, **kwargs):
        emitted.append((event_type, component, kwargs))

    component = ComponentHealth(
        name="evaluation",
        healthy=False,
        status="error",
        message="DB offline",
        details={"component": "spoofed", "status": "ok", "extra": 123},
    )

    with (
        patch.object(health_checks, "HAS_EVENT_BUS", True),
        patch.object(integration, "_emit_recovery_event", side_effect=capture_event),
    ):
        await integration._trigger_recovery(component, failure_count=5)

    assert notifier.send_alert.await_count == 1
    sent_details = notifier.send_alert.call_args.kwargs["details"]
    assert sent_details["component"] == "evaluation"
    assert sent_details["status"] == "error"
    assert sent_details["extra"] == 123
    assert any(kw.get("action") == "escalate_to_human" and kw.get("success") is True for _, _, kw in emitted)


@pytest.mark.asyncio
async def test_health_recovery_validates_check_interval_and_resets_running_on_cancel() -> None:
    """HealthRecoveryIntegration must reject non-positive/NaN/bool check_interval, and
    cancelling start_monitoring() must reset _running to False.
    """
    for bad in (0, -5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="check_interval"):
            HealthRecoveryIntegration(check_interval=bad)  # type: ignore[arg-type]

    integration = HealthRecoveryIntegration(check_interval=60, auto_recover=False)
    ok = ComponentHealth(name="ok", healthy=True, status="ok")

    with (
        patch.object(integration.checker, "check_data_sync", return_value=ok),
        patch.object(integration.checker, "check_training", return_value=ok),
        patch.object(integration.checker, "check_evaluation", return_value=ok),
        patch.object(integration.checker, "check_coordinator", return_value=ok),
        patch.object(integration.checker, "check_coordinators", return_value=ok),
        patch.object(integration.checker, "check_resources", return_value=ok),
    ):
        task = asyncio.create_task(integration.start_monitoring())
        await asyncio.sleep(0.05)
        assert integration.get_status()["running"] is True
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert integration.get_status()["running"] is False
