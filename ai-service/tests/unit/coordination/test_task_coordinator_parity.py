"""Parity & regression tests for app.coordination.task_coordinator.

Covers concrete runtime bugs:
1. OrchestratorLock FD leaks on blocking timeout and flock unlock failure.
2. RateLimiter backward clock-skew token poisoning and non-positive/NaN acquire.
3. TaskCoordinator.can_spawn_task() token burn on denied probes and cooldown clock-skew lock.
4. TaskCoordinator.get_tasks(task_type=..., node_id=...) ignoring node_id filter.
5. TaskHeartbeatMonitor.health_check() enum status & healthy boolean contract.
6. TaskInfo.is_timed_out() missing "timed_out" status & negative runtime_seconds on clock skew.
7. TaskRegistry corrupt metadata_json / null timeout_seconds / unknown task_type & close() lifecycle.
8. NaN/Inf resource telemetry fail-closed handling across _check_resources, recovery, and health_check.
9. Check-for-orphans & lifecycle event emission safety with None heartbeat and clock skew.
10. CoordinatedTask auto-generated task_id same-second collision.
11. wire_task_coordinator_events() idempotency, uppercase task_type, and safe pid coercion.
12. Boundary guards on cleanup_stale_tasks(<=0/NaN) and get_throttle_factor_for_task(NaN/OOB).
"""

from __future__ import annotations

import asyncio
import errno
import math
import os
import sqlite3
import tempfile
import time
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.protocols import CoordinatorStatus
from app.coordination.task_coordinator import (
    CoordinatedTask,
    CoordinatorState,
    OrchestratorLock,
    RateLimiter,
    TaskCoordinator,
    TaskHeartbeatMonitor,
    TaskInfo,
    TaskRegistry,
    TaskType,
    wire_task_coordinator_events,
)


@pytest.fixture
def isolated_coordinator(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Provide an isolated TaskCoordinator instance backed by tmp_path."""
    TaskCoordinator.reset_instance()
    monkeypatch.setenv("RINGRIFT_COORDINATOR_DIR", str(tmp_path))
    coord = TaskCoordinator.get_instance()
    coord.limits.spawn_cooldown_seconds = 0.0
    yield coord
    TaskCoordinator.reset_instance()


def test_orchestrator_lock_closes_fd_on_blocking_timeout_and_release_error() -> None:
    """Blocking acquire timeout and release flock errors must not leak open FDs."""
    lock_name = f"parity_fd_{uuid.uuid4().hex[:8]}"
    holder = OrchestratorLock(lock_name=lock_name)
    contender = OrchestratorLock(lock_name=lock_name)

    try:
        assert holder.acquire(blocking=False) is True
        # Contender times out in blocking mode; FD must be closed and cleared.
        assert contender.acquire(blocking=True, timeout=0.05) is False
        assert contender._fd is None

        # Even if flock(LOCK_UN) raises OSError, release() must still close the FD.
        fd_to_close = holder._fd
        assert fd_to_close is not None
        with patch("app.coordination.task_coordinator.fcntl.flock", side_effect=OSError("unlock err")):
            holder.release()
        assert holder._fd is None
        with pytest.raises(OSError) as exc_info:
            os.fstat(fd_to_close)
        assert exc_info.value.errno == errno.EBADF
    finally:
        holder.release()
        contender.release()


def test_rate_limiter_resists_clock_skew_and_rejects_invalid_tokens() -> None:
    """RateLimiter must not go negative on backward wall-clock jumps or mint tokens on <=0."""
    limiter = RateLimiter(rate=1.0, burst=5)
    assert limiter.acquire(1) is True

    # Simulate wall-clock jump backward by 1000s (e.g., NTP correction)
    with patch("app.coordination.task_coordinator.time.time", return_value=time.time() - 1000.0):
        avail = limiter.tokens_available()
        assert avail >= 3.5
        assert limiter.acquire(1) is True

    # Non-positive or NaN token requests must be rejected without mutating balance
    before = limiter.tokens_available()
    assert limiter.acquire(0) is False
    assert limiter.acquire(-10) is False
    assert limiter.acquire(float("nan")) is False  # type: ignore[arg-type]
    assert limiter.tokens_available() <= limiter.burst
    assert limiter.tokens_available() == pytest.approx(before, abs=0.2)


def test_can_spawn_task_does_not_burn_tokens_on_denied_spawn_and_handles_cooldown_skew(
    isolated_coordinator: TaskCoordinator,
) -> None:
    """Denied admission checks must not consume rate-limiter tokens; future _last_spawn must not lock forever."""
    coord = isolated_coordinator
    coord._selfplay_limiter = RateLimiter(rate=0.0, burst=2)
    coord._spawn_limiter = RateLimiter(rate=0.0, burst=2)
    coord.limits.max_selfplay_per_node = 0  # Force denial at per-node limit

    for _ in range(5):
        allowed, reason = coord.can_spawn_task(
            TaskType.SELFPLAY,
            "node-1",
            check_resources=False,
            check_backpressure=False,
            check_health=False,
        )
        assert allowed is False
        assert "limit" in reason.lower()

    # Tokens must be completely untouched by denied probes
    assert coord._selfplay_limiter.tokens_available() == pytest.approx(2.0)
    assert coord._spawn_limiter.tokens_available() == pytest.approx(2.0)

    # Also test partial-limiter failure: if global limiter is empty, selfplay limiter must not burn
    coord.limits.max_selfplay_per_node = 10
    coord._spawn_limiter = RateLimiter(rate=0.0, burst=0)
    allowed, reason = coord.can_spawn_task(
        TaskType.SELFPLAY,
        "node-1",
        check_resources=False,
        check_backpressure=False,
        check_health=False,
    )
    assert allowed is False
    assert "rate limit" in reason.lower()
    assert coord._selfplay_limiter.tokens_available() == pytest.approx(2.0)

    # Backward clock skew on _last_spawn (timestamp in future) must not trap node in cooldown forever
    coord._spawn_limiter = RateLimiter(rate=0.0, burst=2)
    coord.limits.spawn_cooldown_seconds = 60.0
    coord._last_spawn["node-1"] = time.time() + 3600.0
    allowed, reason = coord.can_spawn_task(
        TaskType.SELFPLAY,
        "node-1",
        check_resources=False,
        check_backpressure=False,
        check_health=False,
    )
    assert allowed is True
    assert reason == "OK"


def test_get_tasks_filters_by_both_task_type_and_node_id(
    isolated_coordinator: TaskCoordinator,
) -> None:
    """Passing both task_type and node_id to get_tasks() must apply BOTH filters."""
    coord = isolated_coordinator
    coord.register_task("sp-n1", TaskType.SELFPLAY, "node-1")
    coord.register_task("sp-n2", TaskType.SELFPLAY, "node-2")
    coord.register_task("tr-n1", TaskType.TRAINING, "node-1")

    filtered = coord.get_tasks(task_type=TaskType.SELFPLAY, node_id="node-1")
    assert [t.task_id for t in filtered] == ["sp-n1"]


def test_heartbeat_monitor_health_check_uses_enum_status_and_healthy_flag(
    tmp_path: Path,
) -> None:
    """TaskHeartbeatMonitor.health_check() must return CoordinatorStatus enums and accurate healthy booleans."""
    registry = TaskRegistry(tmp_path / "hb.db")
    monitor = TaskHeartbeatMonitor(registry=registry, timeout_seconds=300.0, check_interval_seconds=60.0)
    try:
        # Stopped state
        stopped_hc = monitor.health_check()
        assert stopped_hc.healthy is False
        assert stopped_hc.status == CoordinatorStatus.STOPPED

        # Degraded state (_running=True but thread missing/dead)
        monitor._running = True
        monitor._thread = None
        degraded_hc = monitor.health_check()
        assert degraded_hc.healthy is False
        assert degraded_hc.status == CoordinatorStatus.DEGRADED

        # Running state
        monitor._running = False
        monitor.start()
        running_hc = monitor.health_check()
        assert running_hc.healthy is True
        assert running_hc.status == CoordinatorStatus.RUNNING
    finally:
        monitor.stop()
        if hasattr(registry, "close"):
            registry.close()


def test_task_info_timed_out_terminal_status_and_clock_skew_runtime() -> None:
    """TaskInfo.is_timed_out() must return False for 'timed_out' and runtime_seconds() must be >= 0."""
    old_timed_out = TaskInfo(
        task_id="t-1",
        task_type=TaskType.SELFPLAY,
        node_id="node-1",
        started_at=time.time() - 10_000.0,
        status="timed_out",
        timeout_seconds=60.0,
    )
    assert old_timed_out.is_timed_out() is False

    future_started = TaskInfo(
        task_id="t-2",
        task_type=TaskType.SELFPLAY,
        node_id="node-1",
        started_at=time.time() + 500.0,
        status="running",
        timeout_seconds=60.0,
    )
    assert future_started.runtime_seconds() == 0.0
    assert future_started.is_timed_out() is False


def test_task_registry_corrupt_rows_and_close_lifecycle(tmp_path: Path) -> None:
    """TaskRegistry must survive corrupt JSON / null timeout / unknown task_type and close connections cleanly."""
    db_path = tmp_path / "corrupt.db"
    registry = TaskRegistry(db_path)

    now = time.time()
    # Insert valid task, corrupt metadata task, null timeout_seconds task, and unknown task_type task
    registry.conn.execute(
        """
        INSERT INTO tasks (task_id, task_type, node_id, started_at, pid, status, metadata_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("bad-json", "selfplay", "node-1", now - 10, 0, "running", "{corrupt-json", "2026-01-01"),
    )
    registry.conn.execute(
        """
        INSERT INTO tasks (task_id, task_type, node_id, started_at, pid, status, metadata_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("null-timeout", "selfplay", "node-1", now - 10, 0, "running", '{"timeout_seconds": null}', "2026-01-01"),
    )
    registry.conn.execute(
        """
        INSERT INTO tasks (task_id, task_type, node_id, started_at, pid, status, metadata_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("unknown-type", "bogus_future_type", "node-1", now - 10, 0, "running", "{}", "2026-01-01"),
    )
    registry.conn.commit()

    running = registry.get_all_running_tasks()
    ids = {t.task_id for t in running}
    assert ids == {"bad-json", "null-timeout"}

    null_to = registry.get_task("null-timeout")
    assert null_to is not None
    assert math.isfinite(null_to.timeout_seconds) and null_to.timeout_seconds > 0
    assert null_to.is_timed_out() is False

    assert registry.get_task("unknown-type") is None

    # Registry must support close() and actually close the underlying SQLite connection
    conn_ref = registry.conn
    assert hasattr(registry, "close")
    registry.close()
    with pytest.raises(sqlite3.ProgrammingError):
        conn_ref.execute("SELECT 1")


def test_nan_resource_telemetry_fails_closed_everywhere(
    isolated_coordinator: TaskCoordinator,
) -> None:
    """NaN resource percentages must never bypass resource checks, auto-resume, or report healthy."""
    coord = isolated_coordinator
    coord._resource_cache["node-nan"] = {
        "cpu_percent": 10.0,
        "memory_percent": float("nan"),
        "disk_percent": float("nan"),
        "updated_at": time.time(),
    }

    # 1. _check_resources must deny spawning (fail-closed)
    denied, reason = coord._check_resources("node-nan")
    assert denied is True
    assert "invalid" in reason.lower() or "critical" in reason.lower()

    # 2. health_check must report degraded (not healthy)
    hc = coord.health_check()
    assert hc.status == CoordinatorStatus.DEGRADED

    # 3. _check_resource_recovery must NOT auto-resume when cached metrics are NaN
    coord._paused_due_to_resources = True
    coord.state = CoordinatorState.PAUSED
    with patch("psutil.disk_usage", return_value=MagicMock(percent=10.0)), patch(
        "psutil.virtual_memory", return_value=MagicMock(percent=10.0)
    ):
        coord._check_resource_recovery()
    assert coord.get_state() == CoordinatorState.PAUSED


@pytest.mark.asyncio
async def test_orphan_check_and_completion_events_handle_none_heartbeat_and_clock_skew(
    isolated_coordinator: TaskCoordinator,
) -> None:
    """None last_heartbeat must not crash check_for_orphans, and emitted durations must be >= 0."""
    coord = isolated_coordinator
    # Stop the coordinator's background heartbeat thread so its initial pass cannot
    # mark our test orphan before the explicit monitor.check_for_orphans() call below.
    coord._heartbeat_monitor.stop()
    now = time.time()

    # Register an orphaned task with explicit last_heartbeat: None in metadata
    orphan = TaskInfo(
        task_id="orphan-none-hb",
        task_type=TaskType.SELFPLAY,
        node_id="node-1",
        started_at=now - 600.0,
        metadata={"last_heartbeat": None},
    )
    coord.registry.register_task(orphan)

    emitted: list[tuple[str, dict]] = []

    async def _capture_emit(event_type: str, payload: dict, **kwargs):
        emitted.append((event_type, payload))

    async def _drain_tasks() -> None:
        current = asyncio.current_task()
        pending = [t for t in asyncio.all_tasks() if t is not current]
        if pending:
            await asyncio.gather(*pending)

    with patch("app.coordination.task_coordinator.safe_emit_event_async", side_effect=_capture_emit):
        monitor = TaskHeartbeatMonitor(registry=coord.registry, timeout_seconds=300.0)
        orphans = monitor.check_for_orphans()
        await _drain_tasks()

    assert len(orphans) == 1
    assert any(ev == "TASK_ORPHANED" and p["last_heartbeat_seconds_ago"] >= 0 for ev, p in emitted)

    # Emit completion event for a task whose started_at is in the future (clock skew)
    future_task = TaskInfo(
        task_id="future-task",
        task_type=TaskType.SELFPLAY,
        node_id="node-1",
        started_at=now + 120.0,
    )
    emitted.clear()
    with patch("app.coordination.task_coordinator.safe_emit_event_async", side_effect=_capture_emit):
        coord._emit_task_event(future_task, True, {})
        await _drain_tasks()

    assert len(emitted) == 1
    assert emitted[0][1]["duration_seconds"] == 0.0


@pytest.mark.asyncio
async def test_coordinated_task_auto_id_unique_within_same_second(
    isolated_coordinator: TaskCoordinator,
) -> None:
    """Two CoordinatedTask instances created in the same second must have distinct task_ids."""
    with patch("app.coordination.task_coordinator.time.time", return_value=1_700_000_000.25):
        t1 = CoordinatedTask(TaskType.SELFPLAY, "localhost")
        t2 = CoordinatedTask(TaskType.SELFPLAY, "localhost")

    assert t1.task_id.startswith("selfplay_localhost_")
    assert t2.task_id.startswith("selfplay_localhost_")
    assert t1.task_id != t2.task_id


def test_wire_task_coordinator_events_is_idempotent_and_normalizes_payloads(
    isolated_coordinator: TaskCoordinator,
) -> None:
    """wire_task_coordinator_events() must not duplicate subscriptions and must handle uppercase types / bad pid."""
    handlers: dict = {}

    def _capture_sub(event_type, cb):
        handlers.setdefault(event_type, []).append(cb)

    with patch("app.coordination.event_router.subscribe", side_effect=_capture_sub):
        coord1 = wire_task_coordinator_events()
        coord2 = wire_task_coordinator_events()

    assert coord1 is coord2
    # Each of the 5 lifecycle event types must be subscribed exactly once
    assert all(len(cbs) == 1 for cbs in handlers.values())
    assert len(handlers) == 5

    # Uppercase task_type + non-numeric pid must register cleanly instead of failing
    from app.coordination.event_router import DataEventType

    spawn_cb = handlers[DataEventType.TASK_SPAWNED][0]
    spawn_cb({"task_id": "upper-1", "task_type": "SELFPLAY", "node_id": "node-1", "pid": "not-an-int"})
    task = coord1.registry.get_task("upper-1")
    assert task is not None
    assert task.task_type == TaskType.SELFPLAY
    assert task.pid == 0


def test_cleanup_stale_tasks_and_throttle_factor_boundary_guards(
    isolated_coordinator: TaskCoordinator,
) -> None:
    """cleanup_stale_tasks must reject <=0/NaN max_age_hours; throttle factor must clamp NaN/OOB."""
    coord = isolated_coordinator
    coord.register_task("fresh-1", TaskType.SELFPLAY, "node-1")

    assert coord.registry.cleanup_stale_tasks(max_age_hours=-1.0) == 0
    assert coord.registry.cleanup_stale_tasks(max_age_hours=0.0) == 0
    assert coord.registry.cleanup_stale_tasks(max_age_hours=float("nan")) == 0
    assert coord.registry.get_task("fresh-1") is not None

    with patch("app.coordination.task_coordinator.HAS_QUEUE_MONITOR", True), patch(
        "app.coordination.task_coordinator.get_queue_for_task", return_value="dummy_queue"
    ):
        with patch("app.coordination.task_coordinator.get_throttle_factor", return_value=float("nan")):
            assert coord.get_throttle_factor_for_task(TaskType.SELFPLAY) == 1.0
        with patch("app.coordination.task_coordinator.get_throttle_factor", return_value=-0.5):
            assert coord.get_throttle_factor_for_task(TaskType.SELFPLAY) == 0.0
        with patch("app.coordination.task_coordinator.get_throttle_factor", return_value=2.5):
            assert coord.get_throttle_factor_for_task(TaskType.SELFPLAY) == 1.0
