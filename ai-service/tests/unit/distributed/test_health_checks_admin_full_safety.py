"""Regression tests for GET /admin/health/full safety in app.distributed.health_checks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.distributed import health_checks
from app.distributed.health_checks import ComponentHealth, HealthChecker
from app.main import app


def _healthy_fd_and_sockets():
    fd = {
        "count": 32,
        "limit": 1024,
        "hard_limit": 4096,
        "percent_used": 3.125,
        "status": "ok",
        "message": "File descriptors: 32/1024 (3.1%)",
    }
    sock = {
        "total": 4,
        "by_type": {"tcp": 4, "udp": 0, "unix": 0, "other": 0},
        "by_status": {"LISTEN": 4},
        "issues": [],
        "status": "ok",
        "message": "Sockets: 4 (TCP: 4, UDP: 0)",
    }
    return fd, sock


def _stub_other_checks(checker: HealthChecker, monkeypatch: pytest.MonkeyPatch, *, skip: set[str]) -> None:
    mapping = {
        "data_sync": "check_data_sync",
        "training": "check_training",
        "evaluation": "check_evaluation",
        "coordinator": "check_coordinator",
        "coordinator_managers": "check_coordinators",
        "resources": "check_resources",
    }
    for name, method in mapping.items():
        if name in skip:
            continue
        monkeypatch.setattr(
            checker,
            method,
            lambda n=name: ComponentHealth(name=n, healthy=True, status="ok", message="ok"),
        )


def test_check_resources_sanitizes_nonfinite_details_for_strict_json() -> None:
    """Non-finite psutil readings flagged in issues must not leak raw NaN/Inf into details."""
    fd, sock = _healthy_fd_and_sockets()
    bad_mem = SimpleNamespace(percent=float("nan"), available=float("inf"))
    bad_disk = SimpleNamespace(percent=float("inf"), free=float("-inf"))

    checker = HealthChecker()
    with (
        patch.object(health_checks.psutil, "virtual_memory", return_value=bad_mem),
        patch.object(health_checks.psutil, "disk_usage", return_value=bad_disk),
        patch.object(health_checks.psutil, "cpu_percent", return_value=float("-inf")),
        patch.object(health_checks, "check_file_descriptors", return_value=fd),
        patch.object(health_checks, "check_socket_connections", return_value=sock),
    ):
        result = checker.check_resources()

    assert result.healthy is False
    assert result.status == "warning"
    assert "Memory invalid reading" in result.message
    assert "Disk invalid reading" in result.message
    assert "CPU invalid reading" in result.message
    # Strict RFC 8259 JSON serialization must succeed without NaN/Infinity.
    json.dumps(result.details, allow_nan=False)
    assert result.details["memory_percent"] is None
    assert result.details["memory_available_gb"] is None
    assert result.details["disk_percent"] is None
    assert result.details["disk_free_gb"] is None
    assert result.details["cpu_percent"] is None


def test_admin_health_full_survives_non_directory_training_runs_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stray file or unreadable logs/unified_training must warn, not 500 GET /admin/health/full."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "unified_training").write_text("not a directory", encoding="utf-8")

    monkeypatch.setattr(health_checks, "AI_SERVICE_ROOT", tmp_path)
    checker = HealthChecker()
    _stub_other_checks(checker, monkeypatch, skip={"training"})

    with (
        patch.object(health_checks, "get_health_summary", side_effect=checker.check_all),
        patch("app.main.ADMIN_API_KEY", "test-admin-key"),
    ):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/admin/health/full", headers={"X-Admin-Key": "test-admin-key"})

    assert response.status_code == 200
    body = response.json()
    training = body["components"]["training"]
    assert training["healthy"] is False
    assert training["status"] == "warning"
    assert "Failed to scan training runs" in training["message"]


def test_admin_health_full_survives_merged_db_stat_toctou(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A merged DB disappearing between exists() and stat() must report error, not 500 /admin/health/full."""
    db_path = tmp_path / "selfplay.db"
    db_path.write_bytes(b"")

    checker = HealthChecker(merged_db_path=db_path)
    _stub_other_checks(checker, monkeypatch, skip={"data_sync"})

    real_stat = Path.stat

    def raising_stat(self: Path, *args, **kwargs):
        if self == db_path:
            raise FileNotFoundError(f"disappeared: {self}")
        return real_stat(self, *args, **kwargs)

    with (
        patch.object(Path, "exists", autospec=True, side_effect=lambda p: p == db_path),
        patch.object(Path, "stat", autospec=True, side_effect=raising_stat),
        patch.object(health_checks, "get_health_summary", side_effect=checker.check_all),
        patch("app.main.ADMIN_API_KEY", "test-admin-key"),
    ):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/admin/health/full", headers={"X-Admin-Key": "test-admin-key"})

    assert response.status_code == 200
    body = response.json()
    assert body["healthy"] is False
    data_sync = body["components"]["data_sync"]
    assert data_sync["healthy"] is False
    assert data_sync["status"] == "error"
    assert "not found" in data_sync["message"].lower()


def test_admin_health_full_isolates_unexpected_component_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unexpected error in one component check must not abort remaining checks or 500 /admin/health/full."""
    checker = HealthChecker()
    monkeypatch.setattr(
        checker,
        "check_data_sync",
        lambda: (_ for _ in ()).throw(RuntimeError("unexpected probe crash")),
    )
    _stub_other_checks(checker, monkeypatch, skip={"data_sync"})

    with (
        patch.object(health_checks, "get_health_summary", side_effect=checker.check_all),
        patch("app.main.ADMIN_API_KEY", "test-admin-key"),
    ):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/admin/health/full", headers={"X-Admin-Key": "test-admin-key"})

    assert response.status_code == 200
    body = response.json()
    assert body["healthy"] is False
    assert body["components"]["data_sync"]["status"] == "error"
    assert "unexpected probe crash" in body["components"]["data_sync"]["message"]
    assert body["components"]["resources"]["status"] == "ok"


def test_check_socket_connections_prefers_net_connections_without_deprecation_warning() -> None:
    """check_socket_connections must use psutil.Process.net_connections() when available."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        result = health_checks.check_socket_connections()

    deprecations = [
        w for w in caught
        if issubclass(w.category, DeprecationWarning) and "connections" in str(w.message)
    ]
    assert deprecations == [], f"Unexpected psutil deprecation warnings: {[str(w.message) for w in deprecations]}"
    assert result["status"] in ("ok", "warning", "critical", "unknown")


def test_check_socket_connections_works_when_legacy_connections_method_removed() -> None:
    """Simulate psutil 7.x where Process.connections() is removed and only net_connections() exists."""
    import socket

    fake_conn = SimpleNamespace(
        family=socket.AF_INET,
        type=socket.SOCK_STREAM,
        status="LISTEN",
    )

    class _Psutil7Process:
        def net_connections(self, kind: str = "all"):
            assert kind == "all"
            return [fake_conn]

    with patch.object(health_checks.psutil, "Process", return_value=_Psutil7Process()):
        result = health_checks.check_socket_connections()

    assert result["status"] == "ok"
    assert result["total"] == 1
    assert result["by_type"]["tcp"] == 1
    assert result["by_status"]["LISTEN"] == 1
