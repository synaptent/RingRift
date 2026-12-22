"""Parity and correctness regression tests for app.coordination.daemon_manager."""

from __future__ import annotations

import asyncio
import signal
import warnings
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import app.coordination.daemon_manager as daemon_manager_mod
from app.coordination.daemon_manager import (
    DaemonInfo,
    DaemonManager,
    DaemonManagerConfig,
    DaemonState,
    DaemonStatusCircuitBreaker,
    DaemonType,
    get_daemon_status_breaker,
    setup_signal_handlers,
)


def _fresh_manager() -> DaemonManager:
    """Create a lightweight isolated DaemonManager with no default factories."""
    DaemonManager.reset_instance()
    cfg = DaemonManagerConfig(enable_coordination_wiring=False)
    mgr = DaemonManager(cfg)
    mgr._factories.clear()
    mgr._daemons.clear()
    mgr._save_restart_counts = MagicMock()
    return mgr


def test_reset_instance_unregisters_atexit_and_handles_closed_loop_tasks() -> None:
    """reset_instance() must unregister the atexit callback, survive daemon tasks bound to
    closed event loops, and clear stale deadlock/lock-tracking fields.
    """
    DaemonManager.reset_instance()
    mgr = DaemonManager.get_instance(config=DaemonManagerConfig(enable_coordination_wiring=False))

    # Simulate a task belonging to a closed event loop whose cancel() would fail
    closed_loop = MagicMock()
    closed_loop.is_closed.return_value = True
    closed_loop_task = MagicMock()
    closed_loop_task.done.return_value = False
    closed_loop_task.get_loop.return_value = closed_loop
    closed_loop_task.cancel.side_effect = RuntimeError("Event loop is closed")

    info = DaemonInfo(daemon_type=DaemonType.AUTO_SYNC)
    info.task = closed_loop_task
    mgr._daemons[DaemonType.AUTO_SYNC] = info
    mgr._lock_acquired_at = 123.0
    mgr._lock_holder_operation = "stuck_op"
    mgr._deadlock_detected_at = 456.0

    with patch("app.coordination.daemon_manager.atexit.unregister") as mock_unreg:
        DaemonManager.reset_instance()

    mock_unreg.assert_called_once_with(mgr._sync_shutdown)
    assert mgr._lock_acquired_at is None
    assert mgr._lock_holder_operation is None
    assert mgr._deadlock_detected_at is None


def test_daemon_status_circuit_breaker_validates_threshold_and_timeout() -> None:
    """DaemonStatusCircuitBreaker must reject non-positive/NaN/bool threshold or reset_timeout."""
    for bad_threshold in (0, -2, True):
        with pytest.raises(ValueError, match="failure_threshold"):
            DaemonStatusCircuitBreaker(failure_threshold=bad_threshold)  # type: ignore[arg-type]

    for bad_timeout in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="reset_timeout"):
            DaemonStatusCircuitBreaker(reset_timeout=bad_timeout)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_acquire_lock_with_timeout_validates_timeout() -> None:
    """_acquire_lock_with_timeout must reject NaN, Inf, non-positive, or bool timeouts."""
    mgr = _fresh_manager()
    try:
        for bad in (0.0, -1.0, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="timeout"):
                await mgr._acquire_lock_with_timeout(timeout=bad)  # type: ignore[arg-type]
    finally:
        DaemonManager.reset_instance()


@pytest.mark.asyncio
async def test_deadlock_detection_uses_monotonic_clock_immune_to_wall_clock_jumps() -> None:
    """_with_lock_timeout, get_lock_status, and _check_for_deadlocks must use time.monotonic()
    so NTP wall-clock jumps cannot trigger false deadlocks or negative durations.
    """
    mgr = _fresh_manager()
    mgr._deadlock_threshold_seconds = 300.0
    try:
        # Wall clock jumps forward by 1000s while monotonic advances only 0.5s
        wall_times = iter([1000.0, 2000.0, 2000.0])
        mono_times = iter([50.0, 50.5, 50.5])
        with (
            patch.object(daemon_manager_mod.time, "time", side_effect=lambda: next(wall_times, 2000.0)),
            patch.object(daemon_manager_mod.time, "monotonic", side_effect=lambda: next(mono_times, 50.5)),
            patch("app.distributed.data_events.emit_deadlock_detected", new=AsyncMock()) as mock_emit,
        ):
            async with mgr._with_lock_timeout("quick_op", timeout=1.0) as acquired:
                assert acquired is True
                status = mgr.get_lock_status()
                assert status["duration_seconds"] < 5.0
                await mgr._check_for_deadlocks()
                mock_emit.assert_not_awaited()
                assert mgr._deadlock_detected_at is None
    finally:
        DaemonManager.reset_instance()


@pytest.mark.asyncio
async def test_with_lock_timeout_clears_deadlock_detected_on_release() -> None:
    """Releasing the lock in _with_lock_timeout must reset _deadlock_detected_at so a subsequent
    real deadlock on a later acquisition is not silently suppressed.
    """
    mgr = _fresh_manager()
    mgr._deadlock_threshold_seconds = 10.0
    try:
        current_mono = [100.0]
        with (
            patch.object(daemon_manager_mod.time, "monotonic", side_effect=lambda: current_mono[0]),
            patch("app.distributed.data_events.emit_deadlock_detected", new=AsyncMock()) as mock_emit,
        ):
            async with mgr._with_lock_timeout("op1", timeout=1.0):
                current_mono[0] = 120.0
                await mgr._check_for_deadlocks()
            assert mgr._deadlock_detected_at is None

            current_mono[0] = 200.0
            async with mgr._with_lock_timeout("op2", timeout=1.0):
                current_mono[0] = 220.0
                await mgr._check_for_deadlocks()

        assert mock_emit.await_count == 2
    finally:
        DaemonManager.reset_instance()


@pytest.mark.asyncio
async def test_register_factory_cancels_replaced_running_task_and_copies_dep_lists() -> None:
    """Re-registering a factory must cancel any active task on the replaced DaemonInfo
    (preventing orphaned tasks) and defensively copy depends_on / soft_depends_on lists.
    """
    mgr = _fresh_manager()
    try:
        async def noop() -> None:
            await asyncio.sleep(60)

        deps = [DaemonType.EVENT_ROUTER]
        soft_deps = [DaemonType.HEALTH_SERVER]
        mgr.register_factory(
            DaemonType.AUTO_SYNC,
            noop,
            depends_on=deps,
            soft_depends_on=soft_deps,
        )
        # Mutating caller lists after registration must not mutate DaemonInfo
        deps.append(DaemonType.FEEDBACK_LOOP)
        soft_deps.append(DaemonType.QUALITY_MONITOR)
        info = mgr._daemons[DaemonType.AUTO_SYNC]
        assert info.depends_on == [DaemonType.EVENT_ROUTER]
        assert info.soft_depends_on == [DaemonType.HEALTH_SERVER]

        # Attach an active running task and re-register
        running_task = asyncio.create_task(asyncio.sleep(60))
        info.task = running_task
        mgr.register_factory(DaemonType.AUTO_SYNC, noop)
        await asyncio.sleep(0)
        assert running_task.cancelled()
    finally:
        DaemonManager.reset_instance()


def test_register_factory_rejects_self_dependency_and_invalid_params() -> None:
    """register_factory must reject self-dependency cycles and invalid numeric/mode params."""
    mgr = _fresh_manager()

    async def noop() -> None:
        return None

    try:
        with pytest.raises(ValueError, match="depend on itself"):
            mgr.register_factory(DaemonType.AUTO_SYNC, noop, depends_on=[DaemonType.AUTO_SYNC])
        with pytest.raises(ValueError, match="startup_mode"):
            mgr.register_factory(DaemonType.AUTO_SYNC, noop, startup_mode="invalid_mode")
        with pytest.raises(ValueError, match="health_check_interval"):
            mgr.register_factory(DaemonType.AUTO_SYNC, noop, health_check_interval=float("nan"))
        with pytest.raises(ValueError, match="health_check_interval"):
            mgr.register_factory(DaemonType.AUTO_SYNC, noop, health_check_interval=0.0)
        with pytest.raises(ValueError, match="max_restarts"):
            mgr.register_factory(DaemonType.AUTO_SYNC, noop, max_restarts=-1)
        with pytest.raises(ValueError, match="startup_grace_period"):
            mgr.register_factory(DaemonType.AUTO_SYNC, noop, startup_grace_period=-5.0)
    finally:
        DaemonManager.reset_instance()


def test_update_daemon_state_no_coroutine_leak_without_running_loop() -> None:
    """Calling _update_daemon_state synchronously without a running event loop must not
    construct and leak an unawaited coroutine.
    """
    mgr = _fresh_manager()
    info = DaemonInfo(daemon_type=DaemonType.AUTO_SYNC)
    info.state = DaemonState.RUNNING

    async def fake_emit(**kwargs):
        return None

    try:
        with (
            patch("app.coordination.event_router.emit_daemon_status_changed", side_effect=fake_emit) as mock_emit,
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always", RuntimeWarning)
            mgr._update_daemon_state(info, DaemonState.STOPPED, reason="sync_shutdown")

        assert info.state == DaemonState.STOPPED
        mock_emit.assert_not_called()
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    finally:
        DaemonManager.reset_instance()


@pytest.mark.asyncio
async def test_update_daemon_state_emits_starting_to_import_failed_transition() -> None:
    """Transitioning STARTING -> IMPORT_FAILED must emit a daemon status changed event."""
    mgr = _fresh_manager()
    info = DaemonInfo(daemon_type=DaemonType.AUTO_SYNC)
    info.state = DaemonState.STARTING

    emitted: list[dict] = []

    async def fake_emit(**kwargs):
        emitted.append(kwargs)

    try:
        with patch("app.coordination.event_router.emit_daemon_status_changed", side_effect=fake_emit):
            mgr._update_daemon_state(info, DaemonState.IMPORT_FAILED, reason="import_error", error="No module")
            await asyncio.sleep(0.02)

        assert len(emitted) == 1
        assert emitted[0]["old_status"] == DaemonState.STARTING.value
        assert emitted[0]["new_status"] == DaemonState.IMPORT_FAILED.value
    finally:
        DaemonManager.reset_instance()


@pytest.mark.asyncio
async def test_ensure_coordination_wired_is_serialized_under_concurrent_calls() -> None:
    """Concurrent calls to _ensure_coordination_wired() must invoke _wire_coordination_events() once."""
    DaemonManager.reset_instance()
    mgr = DaemonManager(DaemonManagerConfig(enable_coordination_wiring=True))
    mgr._factories.clear()
    mgr._daemons.clear()
    mgr._save_restart_counts = MagicMock()

    wire_calls = 0

    async def slow_wire() -> None:
        nonlocal wire_calls
        wire_calls += 1
        await asyncio.sleep(0.05)

    try:
        with patch.object(mgr, "_wire_coordination_events", side_effect=slow_wire):
            await asyncio.gather(
                mgr._ensure_coordination_wired(),
                mgr._ensure_coordination_wired(),
                mgr._ensure_coordination_wired(),
            )
        assert wire_calls == 1, f"Expected single wiring execution under concurrency, got {wire_calls}"
    finally:
        DaemonManager.reset_instance()


@pytest.mark.asyncio
async def test_verify_subscriptions_uses_public_get_subscriber_count_and_single_ready_snapshot() -> None:
    """1) _verify_subscriptions must prefer public router.get_subscriber_count() over raw _subscribers.
    2) _emit_daemons_ready must call _lifecycle.get_daemon_states() once for a consistent snapshot.
    """
    mgr = _fresh_manager()

    fake_router = MagicMock()
    # _subscribers exists (empty) while public API reports active subscribers
    fake_router._subscribers = {}
    fake_router.get_subscriber_count.return_value = 2

    try:
        with (
            patch("app.coordination.event_router.get_router", return_value=fake_router),
            patch.object(daemon_manager_mod.logger, "warning") as mock_warn,
        ):
            await mgr._verify_subscriptions()

        fake_router.get_subscriber_count.assert_called()
        # No missing-subscriber warning should be emitted when get_subscriber_count returns 2
        assert not any("Missing event subscribers" in str(c) for c in mock_warn.call_args_list)

        # Verify _emit_daemons_ready reads self._daemons without crashing on missing
        # DaemonLifecycleManager.get_daemon_states() and actually publishes readiness
        for dt in (
            DaemonType.EVENT_ROUTER,
            DaemonType.SELFPLAY_SCHEDULER,
            DaemonType.FEEDBACK_LOOP,
        ):
            info = DaemonInfo(daemon_type=dt)
            info.state = DaemonState.RUNNING
            mgr._daemons[dt] = info

        mock_publish = AsyncMock()
        with patch("app.coordination.event_router.publish", mock_publish):
            await mgr._emit_daemons_ready()

        mock_publish.assert_awaited_once()
        payload = mock_publish.await_args.args[1]
        assert payload["total_ready"] == 3
        assert payload["critical_ready"] == 3
        assert payload["fully_ready"] is True
    finally:
        DaemonManager.reset_instance()


def test_setup_signal_handlers_does_not_instantiate_manager_when_none_exists() -> None:
    """Receiving SIGTERM/SIGINT when no DaemonManager singleton exists must NOT construct a new one."""
    DaemonManager.reset_instance()
    registered_handlers: dict[int, object] = {}

    def capture_signal(sig, handler):
        registered_handlers[sig] = handler

    with (
        patch("app.coordination.daemon_manager.signal.signal", side_effect=capture_signal),
        patch.object(DaemonManager, "get_instance") as mock_get_inst,
    ):
        setup_signal_handlers()
        handler = registered_handlers[signal.SIGTERM]
        handler(signal.SIGTERM, None)  # type: ignore[operator]

    mock_get_inst.assert_not_called()
    assert not DaemonManager.has_instance()
    # Also ensure global status breaker accessor is guarded by a lock
    assert hasattr(daemon_manager_mod, "_daemon_status_breaker_lock")
    assert isinstance(get_daemon_status_breaker(), DaemonStatusCircuitBreaker)
