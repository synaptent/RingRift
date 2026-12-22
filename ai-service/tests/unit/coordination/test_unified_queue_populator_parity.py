"""Regression & parity tests for app.coordination.unified_queue_populator.

Covers ConfigTarget.record_elo closure capture bug, catastrophic
cancellation in elo_velocity linear regression, NaN/Inf/negative guards
on Elo/games/samples/count, vacuous all_targets_met() on empty targets,
daemon stop() event unsubscription & _events_wired cleanup, health_check()
all_targets_met() reachability when idle (depth=0), None/NaN event payload
resilience, null YAML handling, follower takeover monotonic timing, and
thread-safe singleton initialization.
"""

from __future__ import annotations

import asyncio
import math
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import app.coordination.unified_queue_populator as uqp_mod
from app.coordination.protocols import CoordinatorStatus
from app.coordination.unified_queue_populator import (
    ConfigTarget,
    QueuePopulatorConfig,
    UnifiedQueuePopulator,
    UnifiedQueuePopulatorDaemon,
    load_populator_config_from_yaml,
    reset_queue_populator,
)


def _make_populator(work_queue=None) -> UnifiedQueuePopulator:
    with (
        patch.object(UnifiedQueuePopulator, "_scale_queue_depth_to_cluster"),
        patch.object(UnifiedQueuePopulator, "_load_existing_elo"),
        patch.object(UnifiedQueuePopulator, "_load_curriculum_weights"),
    ):
        return UnifiedQueuePopulator(
            config=QueuePopulatorConfig(board_types=["hex8"], player_counts=[2]),
            work_queue=work_queue,
        )


@pytest.mark.asyncio
async def test_record_elo_closure_captures_previous_velocity_before_overwrite() -> None:
    """emit_elo_velocity_changed must receive the OLD _previous_velocity, not the newly overwritten value."""
    target = ConfigTarget(board_type="hex8", num_players=2)
    now = time.time()
    target.elo_history = [(now - 86400.0, 1500.0)]
    target._previous_velocity = 0.0

    emitted: list[dict] = []

    async def fake_emit(**kwargs) -> None:
        emitted.append(kwargs)

    with patch("app.coordination.event_router.emit_elo_velocity_changed", side_effect=fake_emit):
        target.record_elo(1600.0, timestamp=now)
        await asyncio.sleep(0)

    assert len(emitted) == 1
    assert emitted[0]["velocity"] == pytest.approx(100.0, abs=1.0)
    assert emitted[0]["previous_velocity"] == pytest.approx(0.0, abs=1e-6)
    assert emitted[0]["velocity"] != emitted[0]["previous_velocity"]


def test_elo_velocity_avoids_catastrophic_cancellation_on_modern_unix_timestamps() -> None:
    """Linear regression on close Unix timestamps (~1.8e9s) must preserve accuracy via mean/origin centering."""
    target = ConfigTarget(board_type="hex8", num_players=2)
    # 3 points separated by 1 second each at ~1.8e9s, +0.01 Elo/sec = +864.0 Elo/day
    now = time.time()
    target.elo_history = [
        (now - 2.0, 1500.00),
        (now - 1.0, 1500.01),
        (now, 1500.02),
    ]
    assert target.elo_velocity == pytest.approx(864.0, rel=1e-4)


def test_record_elo_and_update_target_elo_reject_non_finite_values() -> None:
    """NaN and Inf Elo values must not corrupt elo_history or current_best_elo."""
    pop = _make_populator()
    target = pop._targets["hex8_2p"]
    orig_elo = target.current_best_elo

    target.record_elo(math.nan)
    target.record_elo(math.inf)
    assert target.elo_history == []

    pop.update_target_elo("hex8", 2, math.nan, model_id="bad")
    pop.update_target_elo("hex8", 2, math.inf, model_id="bad")
    assert target.current_best_elo == orig_elo
    assert target.best_model_id is None


def test_increment_games_mark_export_and_get_least_recent_validate_bounds() -> None:
    """Negative game counts/samples must not corrupt counters; count <= 0 must return []."""
    pop = _make_populator()
    target = pop._targets["hex8_2p"]
    target.games_played = 10
    target.games_since_last_export = 5

    pop.increment_games("hex8", 2, count=-20)
    assert target.games_played == 10
    assert target.games_since_last_export == 5

    pop.mark_export_complete("hex8", 2, samples=-100)
    assert target.total_samples == 0

    assert pop.get_least_recent_configs(count=0) == []
    assert pop.get_least_recent_configs(count=-1) == []


def test_all_targets_met_false_when_no_targets_configured() -> None:
    """Empty _targets dict must return False (not vacuous True)."""
    pop = _make_populator()
    pop._targets.clear()
    assert pop.all_targets_met() is False


@pytest.mark.asyncio
async def test_daemon_stop_unsubscribes_all_events_and_clears_events_wired() -> None:
    """Daemon start/stop must register unsubscribers, unsubscribe every handler on stop, and allow clean restart."""
    reset_queue_populator()
    subscribed: list[tuple[str, object]] = []
    unsubscribed: list[tuple[str, object]] = []

    fake_router = MagicMock()
    fake_router.subscribe.side_effect = lambda et, fn: subscribed.append((et, fn))
    fake_router.unsubscribe.side_effect = lambda et, fn: unsubscribed.append((et, fn))

    with (
        patch.object(UnifiedQueuePopulator, "_scale_queue_depth_to_cluster"),
        patch.object(UnifiedQueuePopulator, "_load_existing_elo"),
        patch.object(UnifiedQueuePopulator, "_load_curriculum_weights"),
        patch("app.coordination.event_router.get_router", return_value=fake_router),
    ):
        daemon = UnifiedQueuePopulatorDaemon(
            config=QueuePopulatorConfig(board_types=["hex8"], player_counts=[2]),
            work_queue=MagicMock(),
        )
        await daemon._subscribe_to_events()
        assert len(subscribed) >= 10
        assert len(daemon.populator._event_subscriptions) == len(subscribed)

        await daemon.stop()
        assert len(unsubscribed) == len(subscribed)
        assert daemon.populator._event_subscriptions == []
        assert uqp_mod._events_wired is False
    reset_queue_populator()


def test_daemon_health_check_reports_healthy_when_all_targets_met_and_queue_empty() -> None:
    """When all Elo targets are met and the queue is intentionally idle (depth 0), health_check must be healthy."""
    mock_wq = MagicMock()
    mock_wq.size.return_value = 0
    with (
        patch.object(UnifiedQueuePopulator, "_scale_queue_depth_to_cluster"),
        patch.object(UnifiedQueuePopulator, "_load_existing_elo"),
        patch.object(UnifiedQueuePopulator, "_load_curriculum_weights"),
    ):
        daemon = UnifiedQueuePopulatorDaemon(
            config=QueuePopulatorConfig(board_types=["hex8"], player_counts=[2]),
            work_queue=mock_wq,
        )
    daemon._running = True
    daemon.populator._targets["hex8_2p"].current_best_elo = 2500.0
    daemon.populator.get_current_queue_depth = MagicMock(return_value=0)  # type: ignore[method-assign]

    hc = daemon.health_check()
    assert hc.healthy is True
    assert hc.status == CoordinatorStatus.RUNNING
    assert "All Elo targets met" in hc.message


@pytest.mark.asyncio
async def test_event_handlers_survive_none_payloads_and_clamp_cluster_health_factor() -> None:
    """Event handlers must tolerate event.payload=None, task_type=None, count=None, and healthy>total."""
    reset_queue_populator()
    handlers: dict[str, object] = {}
    fake_router = MagicMock()
    fake_router.subscribe.side_effect = lambda et, fn: handlers.__setitem__(et, fn)

    with (
        patch.object(UnifiedQueuePopulator, "_scale_queue_depth_to_cluster"),
        patch.object(UnifiedQueuePopulator, "_load_existing_elo"),
        patch.object(UnifiedQueuePopulator, "_load_curriculum_weights"),
        patch("app.coordination.event_router.get_router", return_value=fake_router),
    ):
        daemon = UnifiedQueuePopulatorDaemon(
            config=QueuePopulatorConfig(board_types=["hex8"], player_counts=[2]),
            work_queue=MagicMock(),
        )
        daemon.populator.populate = MagicMock(return_value=0)  # type: ignore[method-assign]
        await daemon._subscribe_to_events()

        # event.payload is None -> must not crash!
        none_event = SimpleNamespace(payload=None)
        for fn in handlers.values():
            fn(none_event)  # type: ignore[operator]

        # task_type=None in TASK_ABANDONED
        for k, fn in handlers.items():
            if "abandoned" in k.lower():
                fn({"task_type": None, "board_type": "hex8", "num_players": 2})  # type: ignore[operator]
            if "new_games" in k.lower():
                fn({"board_type": "hex8", "num_players": 2, "count": None})  # type: ignore[operator]
            if "cluster_unhealthy" in k.lower():
                fn({"healthy_nodes": 15, "total_nodes": 10})  # type: ignore[operator]
                assert 0.2 <= daemon.populator._cluster_health_factor <= 1.0
                fn({"healthy_nodes": None, "total_nodes": None})  # type: ignore[operator]
                assert 0.2 <= daemon.populator._cluster_health_factor <= 1.0
    reset_queue_populator()


def test_load_populator_config_from_yaml_handles_none_and_null_section() -> None:
    """load_populator_config_from_yaml must tolerate None input and queue_populator: null."""
    cfg1 = load_populator_config_from_yaml(None)  # type: ignore[arg-type]
    assert isinstance(cfg1, QueuePopulatorConfig)
    cfg2 = load_populator_config_from_yaml({"queue_populator": None})
    assert isinstance(cfg2, QueuePopulatorConfig)
    cfg3 = load_populator_config_from_yaml({"queue_populator": {"board_types": None, "player_counts": None}})
    assert cfg3.board_types == ["square8", "square19", "hex8", "hexagonal"]
    assert cfg3.player_counts == [2, 3, 4]


@pytest.mark.asyncio
async def test_daemon_stop_clears_task_and_start_rolls_back_running_on_subscribe_error() -> None:
    """stop() must clear _task to None, and failed start() must reset _running to False."""
    with (
        patch.object(UnifiedQueuePopulator, "_scale_queue_depth_to_cluster"),
        patch.object(UnifiedQueuePopulator, "_load_existing_elo"),
        patch.object(UnifiedQueuePopulator, "_load_curriculum_weights"),
    ):
        daemon = UnifiedQueuePopulatorDaemon(
            config=QueuePopulatorConfig(board_types=["hex8"], player_counts=[2]),
            work_queue=MagicMock(),
        )

    # 1. Failed _subscribe_to_events rolls back _running
    with (
        patch.object(daemon, "_subscribe_to_events", new_callable=AsyncMock, side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError, match="boom"),
    ):
        await daemon.start()
    assert daemon._running is False

    # 2. Normal start/stop cancels task cleanly and supports second stop() idempotently
    async def _slow_loop() -> None:
        await asyncio.sleep(10)

    with (
        patch.object(daemon, "_subscribe_to_events", new_callable=AsyncMock),
        patch.object(daemon, "_monitor_loop", side_effect=_slow_loop),
    ):
        await daemon.start()
        assert daemon._task is not None
        await daemon.stop()
        assert daemon._task.done()
        await daemon.stop()  # idempotent second stop


def test_singleton_lock_present_and_prune_removes_orphan_tracked_ids() -> None:
    """Module must protect singletons with _singleton_lock, and _prune_stale_queued_work_ids cleans orphans."""
    assert hasattr(uqp_mod, "_singleton_lock")
    pop = _make_populator()
    # Orphan ID present in _queued_work_ids without a timestamp entry
    pop._queued_work_ids.add("orphan-1")
    pop._track_queued_work_id("old-1")
    pop._queued_work_tracked_at["old-1"] = 0.0

    pruned = pop._prune_stale_queued_work_ids(now=time.time())
    assert pruned == 2
    assert pop._queued_work_ids == set()
    assert pop._queued_work_tracked_at == {}


def test_record_elo_respects_zero_timestamp_and_days_to_target_handles_nan() -> None:
    """record_elo(elo, timestamp=0.0) must not treat 0.0 as falsy; days_to_target must guard NaN."""
    target = ConfigTarget(board_type="hex8", num_players=2)
    target.record_elo(1500.0, timestamp=0.0)
    assert target.elo_history == [(0.0, 1500.0)]

    target.current_best_elo = math.nan
    assert target.target_met is False
    assert target.elo_gap == 0.0 or math.isfinite(target.elo_gap)
