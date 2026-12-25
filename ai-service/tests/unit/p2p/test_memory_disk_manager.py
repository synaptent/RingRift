"""Recorder-only tests for MemoryDiskManager disk_monitor cooldown and fallback log guard."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from scripts.p2p.managers import memory_disk_manager as mdm
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def guard_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


class _FakeOrchestrator:
    def __init__(self, ai_service_dir: Path, disk_percent: float = 95.0) -> None:
        self._ai_service_dir = ai_service_dir
        self.ringrift_path = ai_service_dir.parent
        self.disk_percent = disk_percent

    def _get_ai_service_path(self) -> str:
        return str(self._ai_service_dir)

    def _get_resource_usage(self) -> dict[str, float]:
        return {
            "cpu_percent": 10.0,
            "memory_percent": 20.0,
            "disk_percent": self.disk_percent,
        }


@pytest.mark.asyncio
async def test_disk_monitor_runs_at_most_once_per_hour_and_skipped_is_not_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-disk cycles run disk_monitor.py at most once/hour; skipped cycles are not marked successful."""
    ai_dir = tmp_path / "ringrift" / "ai-service"
    monitor_path = ai_dir / "scripts" / "disk_monitor.py"
    monitor_path.parent.mkdir(parents=True)
    monitor_path.write_text("# stub\n", encoding="utf-8")

    now = [10_000.0]
    monkeypatch.setattr(mdm.time, "monotonic", lambda: now[0])

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(mdm.subprocess, "run", fake_run)

    orch = _FakeOrchestrator(ai_dir, disk_percent=float(mdm.DISK_CRITICAL_THRESHOLD) + 1.0)
    manager = mdm.MemoryDiskManager(orchestrator=orch)

    # First call launches disk_monitor.py
    first = await manager.cleanup_local_disk()
    assert first["success"] is True
    assert first["method"] == "disk_monitor"
    assert len(recorded_cmds) == 1
    assert "--force" in recorded_cmds[0]
    assert manager._stats.disk_cleanups == 1

    # Second call 10 minutes later is skipped and must not look like a successful cleanup
    now[0] += 600.0
    second = await manager.cleanup_local_disk()
    assert second["success"] is False
    assert second["skipped"] is True
    assert second["reason"] == "cooldown"
    assert second["method"] == "none"
    assert len(recorded_cmds) == 1
    assert manager._stats.disk_cleanups == 1

    # Full-disk warning / critical health status stays intact while cooldown is active
    health = manager.health_check()
    assert health["healthy"] is False
    assert health["status"] == "critical"

    # After 1 hour (3600s), disk_monitor.py may run again
    now[0] += 3000.0
    third = await manager.cleanup_local_disk()
    assert third["success"] is True
    assert third["method"] == "disk_monitor"
    assert len(recorded_cmds) == 2
    assert manager._stats.disk_cleanups == 2


@pytest.mark.asyncio
async def test_failed_disk_monitor_run_still_respects_hourly_cooldown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing disk_monitor.py run does not cause immediate retries on every job cycle."""
    ai_dir = tmp_path / "ringrift" / "ai-service"
    monitor_path = ai_dir / "scripts" / "disk_monitor.py"
    monitor_path.parent.mkdir(parents=True)
    monitor_path.write_text("# stub\n", encoding="utf-8")

    now = [20_000.0]
    monkeypatch.setattr(mdm.time, "monotonic", lambda: now[0])

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="disk still full")

    monkeypatch.setattr(mdm.subprocess, "run", fake_run)

    manager = mdm.MemoryDiskManager(orchestrator=_FakeOrchestrator(ai_dir, disk_percent=92.0))

    first = await manager.cleanup_local_disk()
    assert first["success"] is False
    assert "error" in first
    assert len(calls) == 1

    now[0] += 300.0
    second = await manager.cleanup_local_disk()
    assert second["success"] is False
    assert second["skipped"] is True
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_fallback_log_cleanup_skips_game_files_using_may_hold_games(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback *.log cleanup must consult may_hold_games() and skip game-named, .bak, quarantine, and linked files."""
    ai_dir = tmp_path / "ringrift" / "ai-service"
    log_dir = ai_dir / "logs"
    (log_dir / "quarantine").mkdir(parents=True)
    (ai_dir / "data" / "games").mkdir(parents=True)

    old_mtime = time.time() - (10 * 86400)

    def make_old(path: Path, content: bytes = b"x") -> Path:
        path.write_bytes(content)
        os.utime(path, (old_mtime, old_mtime))
        return path

    protected = [
        make_old(log_dir / "games.db.log"),
        make_old(log_dir / "selfplay.jsonl.log"),
        make_old(log_dir / "gauntlet_x.2026-03-06.bak.log"),
        make_old(log_dir / "quarantine" / "old.log"),
    ]
    real_db = make_old(ai_dir / "data" / "games" / "real.db")
    symlink_log = log_dir / "alias.log"
    symlink_log.symlink_to(real_db)

    old_ordinary = make_old(log_dir / "worker.log")
    fresh_ordinary = log_dir / "recent.log"
    fresh_ordinary.write_bytes(b"fresh")

    recorded_unlinks: list[Path] = []

    def record_unlink(self: Path, missing_ok: bool = False) -> None:
        recorded_unlinks.append(self)

    monkeypatch.setattr(Path, "unlink", record_unlink)

    # disk_monitor.py does not exist in ai_dir -> exercises fallback
    manager = mdm.MemoryDiskManager(orchestrator=_FakeOrchestrator(ai_dir, disk_percent=85.0))
    result = await manager.cleanup_local_disk()

    assert result["success"] is True
    assert result["method"] == "fallback_logs"
    assert recorded_unlinks == [old_ordinary]
    assert result["cleaned_files"] == [str(old_ordinary)]
    for path in [*protected, symlink_log, real_db, fresh_ordinary]:
        assert path not in recorded_unlinks
