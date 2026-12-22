"""Parity & regression tests for DataPipelineOrchestrator, PipelineCircuitBreaker & DataPipelineHandler."""

from __future__ import annotations

import asyncio
import math
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.coordination import data_pipeline_orchestrator as dpo_mod
from app.coordination.data_pipeline_orchestrator import (
    DataPipelineOrchestrator,
    PipelineCircuitBreaker,
    wire_pipeline_events,
)
from app.coordination.pipeline_shared import IterationRecord
from app.coordination.protocols import CoordinatorStatus


def _make_orchestrator(tmp_path: Path, **kwargs) -> DataPipelineOrchestrator:
    with patch.object(DataPipelineOrchestrator, "init_persistence"):
        orch = DataPipelineOrchestrator(
            config=SimpleNamespace(circuit_breaker_enabled=False),
            **kwargs,
        )
    return orch


def test_data_pipeline_handler_health_check_handles_health_check_result_object(tmp_path: Path):
    """DataPipelineHandler.health_check must not crash with AttributeError on HealthCheckResult."""
    assert dpo_mod.HAS_HANDLER_BASE
    with (
        patch.object(DataPipelineOrchestrator, "init_persistence"),
        patch.object(DataPipelineOrchestrator, "subscribe_to_events", return_value=True),
        patch.object(DataPipelineOrchestrator, "subscribe_to_data_events", return_value=True),
    ):
        handler = dpo_mod.DataPipelineHandler(auto_trigger=False)

    handler._orchestrator._coordinator_status = CoordinatorStatus.RUNNING
    handler._orchestrator._subscribed = True
    result = handler.health_check()
    assert result.healthy is True
    assert result.status == CoordinatorStatus.RUNNING
    assert isinstance(result.details, dict)


def test_wire_pipeline_events_handles_missing_config_with_training_overrides():
    """wire_pipeline_events must not AttributeError when _config is None and overrides are passed."""
    old = dpo_mod._pipeline_orchestrator
    try:
        with (
            patch.object(DataPipelineOrchestrator, "init_persistence"),
            patch.object(DataPipelineOrchestrator, "subscribe_to_events", return_value=True),
            patch.object(DataPipelineOrchestrator, "subscribe_to_data_events", return_value=True),
            patch("app.coordination.coordinator_config.get_config", side_effect=ImportError("no cfg")),
        ):
            orch = wire_pipeline_events(
                auto_trigger=False,
                training_epochs=25,
                training_batch_size=512,
                training_model_version="v5",
            )
            assert orch._config is not None
            assert orch._config.training_epochs == 25
            assert orch._config.training_batch_size == 512
            assert orch._config.training_model_version == "v5"
    finally:
        dpo_mod._pipeline_orchestrator = old


def test_circuit_breaker_closes_sqlite_connections_on_error_and_survives_corrupt_load(tmp_path: Path):
    """PipelineCircuitBreaker must close SQLite connections on errors and survive corrupt persisted state."""
    db_path = tmp_path / "cb.db"
    cb = PipelineCircuitBreaker(failure_threshold=2, recovery_timeout=300.0, db_path=db_path)

    # Corrupt DB row: invalid JSON + NULL updated_at
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT OR REPLACE INTO circuit_breaker_state "
        "(id, state, failure_count, success_count, last_failure_time, failures_by_stage, updated_at) "
        "VALUES (1, 'open', 2, NULL, NULL, '{bad-json', ?)",
        (time.time(),),
    )
    conn.commit()
    conn.close()

    # Track connection closure when _save_state encounters an error mid-execute
    closed_flags: list[bool] = []

    class FailingConn:
        def cursor(self):
            return self

        def execute(self, *_args, **_kwargs):
            raise sqlite3.OperationalError("disk full")

        def commit(self):
            pass

        def close(self):
            closed_flags.append(True)

    with patch("app.coordination.data_pipeline_orchestrator.connect_safe", return_value=FailingConn()):
        cb._save_state()
    assert closed_flags == [True]

    # Loading corrupt JSON / NULL success_count must still restore cleanly without throwing away breaker state
    cb2 = PipelineCircuitBreaker(failure_threshold=2, recovery_timeout=300.0, db_path=db_path)
    assert cb2._failures_by_stage == {}
    assert cb2._success_count == 0
    assert cb2.is_open is True


def test_circuit_breaker_validates_bounds_and_resets_fallback_last_failure_time(tmp_path: Path):
    """Invalid failure_threshold<=0 / NaN recovery_timeout must be guarded, and reset() clears fallback failure time."""
    db_path = tmp_path / "cb_bounds.db"
    with patch.object(dpo_mod, "_HAS_CANONICAL_CIRCUIT_BREAKER", False):
        cb = PipelineCircuitBreaker(
            failure_threshold=0,
            recovery_timeout=float("nan"),
            half_open_max_calls=0,
            db_path=db_path,
        )
        assert cb._failure_threshold >= 1
        assert math.isfinite(cb._recovery_timeout) and cb._recovery_timeout > 0.0
        cb.record_failure("export", "boom")
        assert cb._fallback_last_failure_time > 0.0
        cb.reset()
        assert cb._fallback_last_failure_time == 0.0


@pytest.mark.asyncio
async def test_stop_cancels_pending_retry_tasks_and_resets_subscription_flags(tmp_path: Path):
    """stop() must cancel pending retry tasks and reset subscription flags for clean restart."""
    orch = _make_orchestrator(tmp_path)
    orch._coordinator_status = CoordinatorStatus.RUNNING
    orch._subscribed = True
    orch._data_events_subscribed = True

    async def sleeper():
        await asyncio.sleep(60)

    retry_task = asyncio.create_task(sleeper())
    orch._pending_retries[("training", "hex8_2p")] = retry_task

    with (
        patch.object(orch, "stop_auto_snapshots", new=AsyncMock()),
        patch.object(orch, "save_snapshot", new=AsyncMock()),
        patch("app.coordination.data_pipeline_orchestrator.unregister_coordinator"),
    ):
        await orch.stop()

    assert retry_task.cancelled() or retry_task.done()
    assert orch._pending_retries == {}
    assert orch._subscribed is False


def test_subscribe_to_data_events_is_idempotent(tmp_path: Path):
    """Calling subscribe_to_data_events() twice must not register 40+ duplicate subscriptions."""
    orch = _make_orchestrator(tmp_path)
    calls: list[tuple] = []

    def fake_subscribe(event_type, handler):
        calls.append((event_type, handler))

    with patch("app.coordination.event_router.subscribe", side_effect=fake_subscribe):
        assert orch.subscribe_to_data_events() is True
        first_count = len(calls)
        assert first_count > 10
        assert orch.subscribe_to_data_events() is True
        assert len(calls) == first_count


def test_persistence_zero_max_history_and_restore_idempotency_and_none_safety(tmp_path: Path):
    """max_history=0 must not slice [-0:] (entire list), and restore must replace (not duplicate) & handle None."""
    orch = _make_orchestrator(tmp_path, max_history=0)
    orch._completed_iterations.append(
        IterationRecord(iteration=1, start_time=1.0, end_time=2.0, success=True)
    )
    persisted = orch._get_state_for_persistence()
    assert persisted["completed_iterations"] == []

    orch2 = _make_orchestrator(tmp_path, max_history=10)
    state = {
        "current_stage": "training",
        "current_iteration": 3,
        "last_quality_score": float("nan"),
        "quality_check_history": None,
        "completed_iterations": [{"iteration": 1, "start_time": 1.0, "end_time": 2.0, "success": True}, None],
        "transitions": None,
    }
    orch2._restore_state_from_persistence(state)
    orch2._restore_state_from_persistence(state)
    assert len(orch2._completed_iterations) == 1
    assert orch2._quality_check_history == []
    assert math.isfinite(orch2._last_quality_score)


def test_uptime_and_pause_duration_clamp_clock_skew_and_zero_pause_time(tmp_path: Path):
    """uptime_seconds and paused health_check pause_duration must never be negative or ~1.7B seconds."""
    orch = _make_orchestrator(tmp_path)
    orch._coordinator_status = CoordinatorStatus.RUNNING
    orch._start_time = time.time() + 3600.0
    assert orch.uptime_seconds == 0.0

    orch._paused = True
    orch._pause_reason = "disk_pressure"
    orch._pause_time = 0.0
    hc = orch.health_check()
    assert hc.details["pause_duration"] == 0.0

    orch._pause_time = time.time() + 3600.0
    hc2 = orch.health_check()
    assert hc2.details["pause_duration"] == 0.0


def test_get_board_config_coerces_string_players_and_handles_none_config_key(tmp_path: Path):
    """_get_board_config must coerce string num_players='4' to int 4 and survive config_key=None."""
    orch = _make_orchestrator(tmp_path)
    bt, np_int = orch._get_board_config(metadata={"board_type": "hex8", "num_players": "4"})
    assert bt == "hex8"
    assert np_int == 4 and isinstance(np_int, int)

    bt2, np_int2 = orch._get_board_config(metadata={"config_key": None})
    assert bt2 is None and np_int2 is None


@pytest.mark.asyncio
async def test_on_local_event_survives_none_payload_and_reads_event_type_attr(tmp_path: Path):
    """_on_local_event must handle None payload and fall back to event.event_type."""
    orch = _make_orchestrator(tmp_path)
    with patch("app.coordination.event_router.get_event_payload", return_value=None):
        await orch._on_local_event(SimpleNamespace(event_type="LOCAL_NPZ_CREATED"))


def test_reset_pipeline_orchestrator_helper_exists_and_resets_singleton(tmp_path: Path):
    """reset_pipeline_orchestrator must exist and cleanly reset the singleton."""
    assert hasattr(dpo_mod, "reset_pipeline_orchestrator")
    old = dpo_mod._pipeline_orchestrator
    try:
        dpo_mod._pipeline_orchestrator = None
        with patch.object(DataPipelineOrchestrator, "init_persistence"):
            o1 = dpo_mod.get_pipeline_orchestrator()
            dpo_mod.reset_pipeline_orchestrator()
            o2 = dpo_mod.get_pipeline_orchestrator()
            assert o1 is not o2
    finally:
        dpo_mod._pipeline_orchestrator = old


def test_circuit_breaker_auto_recovery_ignores_backward_clock_skew(tmp_path: Path):
    """Future last_failure_time from backward clock skew must not crash or miscompute recovery."""
    db_path = tmp_path / "cb_skew.db"
    with patch.object(dpo_mod, "_HAS_CANONICAL_CIRCUIT_BREAKER", False):
        cb = PipelineCircuitBreaker(failure_threshold=1, recovery_timeout=60.0, db_path=db_path)
        cb.record_failure("training", "err")
        cb._fallback_last_failure_time = time.time() + 3600.0
        assert cb._check_auto_recovery() is False
        assert cb.is_open is True

        # Future updated_at from backward clock skew must be treated as invalid/stale rather than keeping OPEN
        conn = sqlite3.connect(db_path)
        conn.execute("UPDATE circuit_breaker_state SET updated_at = ? WHERE id = 1", (time.time() + 3600.0,))
        conn.commit()
        conn.close()
        cb2 = PipelineCircuitBreaker(failure_threshold=1, recovery_timeout=60.0, db_path=db_path)
        assert cb2.is_closed is True
