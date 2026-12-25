"""Parity & regression tests for UnifiedEventRouter & event_router module hardening."""

from __future__ import annotations

import asyncio
import functools
import math
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination import event_router as er_mod
from app.coordination.event_router import (
    RouterEvent,
    UnifiedEventRouter,
    _compute_content_hash,
    _is_dlq_retry_event,
    validate_event_wiring,
)
from app.distributed.data_events import DataEventType


def _make_router(**kwargs) -> UnifiedEventRouter:
    return UnifiedEventRouter(enable_cross_process_polling=False, **kwargs)


@pytest.mark.asyncio
async def test_validate_event_flow_health_check_and_get_status_do_not_crash_on_non_empty_history():
    """validate_event_flow(), health_check(), and get_status() must not crash slicing deque _event_history[-20:]."""
    router = _make_router()
    try:
        router.subscribe("TRAINING_COMPLETED", lambda _e: None)
        await router.publish(
            "TRAINING_COMPLETED",
            {"config": "hex8_2p"},
            source="test",
            route_to_data_bus=False,
            route_to_stage_bus=False,
            route_to_cross_process=False,
        )
        flow = router.validate_event_flow()
        assert "TRAINING_COMPLETED" in flow["recent_event_types"]
        hc = router.health_check()
        assert hc.healthy is True
        status = router.get_status()
        assert status["healthy"] is True
    finally:
        router.stop()


@pytest.mark.asyncio
async def test_get_history_handles_zero_limit_zero_since_and_normalized_event_type():
    """get_history(limit<=0) returns [], since=0.0 filters properly, and event_type is normalized."""
    router = _make_router()
    try:
        await router.publish(
            "TRAINING_COMPLETE",  # alias -> TRAINING_COMPLETED
            {"config": "hex8_2p"},
            source="test",
            route_to_data_bus=False,
            route_to_stage_bus=False,
            route_to_cross_process=False,
        )
        assert router.get_history(limit=0) == []
        assert router.get_history(limit=-5) == []
        # Querying by alias or enum must normalize and match!
        matched_alias = router.get_history(event_type="TRAINING_COMPLETE")
        matched_enum = router.get_history(event_type=DataEventType.TRAINING_COMPLETED)
        assert len(matched_alias) == 1
        assert len(matched_enum) == 1
        # since=0.0 must still be applied (not ignored as falsy)
        ev = router._event_history[0]
        ev.timestamp = -10.0
        assert router.get_history(since=0.0) == []
    finally:
        router.stop()


def test_stop_updates_is_running_and_dispatch_sync_after_stop_does_not_crash():
    """stop() must set is_running=False and _dispatch_sync must not crash or leak coro when thread_pool is None."""
    router = _make_router()
    assert router.is_running is True

    async def async_cb(_event):
        return None

    router.subscribe("TRAINING_COMPLETED", async_cb)
    router.stop()
    assert router.is_running is False
    assert router.get_status()["running"] is False

    # Dispatching after stop must not crash with AttributeError on None _thread_pool
    ev = RouterEvent(event_type="TRAINING_COMPLETED", payload={"x": 1}, source="test")
    router._dispatch_sync(ev)


def test_unsubscribe_cleans_empty_buckets_for_orphaned_and_validate_event_wiring():
    """After last subscriber unsubscribes, event must not be reported as subscribed by wiring/orphan checks."""
    old_router = er_mod._router
    router = _make_router()
    er_mod._router = router
    try:
        cb = lambda _e: None  # noqa: E731
        for ev_name in ("training_completed", "evaluation_completed", "model_promoted", "sync_completed"):
            router.subscribe(ev_name, cb)
        assert validate_event_wiring(log_warnings=False)["valid"] is True

        # Unsubscribe the only subscriber for training_completed
        assert router.unsubscribe("training_completed", cb) is True
        wiring = validate_event_wiring(log_warnings=False)
        assert wiring["valid"] is False
        assert "training_completed" in wiring["missing_critical"]

        router._events_routed["TRAINING_COMPLETED"] = 1
        orphans = router.get_orphaned_events()
        assert "TRAINING_COMPLETED" in orphans["emitted_no_subscribers"]
    finally:
        router.stop()
        er_mod._router = old_router


@pytest.mark.asyncio
async def test_dlq_replay_loop_has_initialized_attributes_and_runs_cleanly():
    """_dlq_replay_interval and _dlq_events_replayed must be initialized in __init__ so _dlq_replay_loop works."""
    router = _make_router()
    try:
        assert hasattr(router, "_dlq_replay_interval")
        assert hasattr(router, "_dlq_events_replayed")
        router._dlq_replay_interval = 0.01

        calls = 0

        async def fake_replay(min_age_seconds: float = 300) -> int:
            nonlocal calls
            calls += 1
            if calls >= 1:
                raise asyncio.CancelledError()
            return 2

        with patch.object(router, "replay_stale_dlq_events", side_effect=fake_replay):
            await asyncio.wait_for(router._dlq_replay_loop(), timeout=2.0)
        assert calls == 1
    finally:
        router.stop()


def test_content_hash_is_order_independent_for_nested_dicts_and_handles_none_payload():
    """_compute_content_hash must match across nested dict key orders and handle payload=None safely."""
    h1 = _compute_content_hash("EV", {"nested": {"a": 1, "b": 2}})
    h2 = _compute_content_hash("EV", {"nested": {"b": 2, "a": 1}})
    assert h1 == h2

    ev = RouterEvent(event_type="EV", payload=None)  # type: ignore[arg-type]
    assert len(ev.content_hash) == 16
    assert ev.payload == {}


def test_parse_handler_timeout_guards_invalid_and_non_positive_env(monkeypatch):
    """_parse_handler_timeout must fall back to 120.0 on malformed, NaN, or <= 0 env values."""
    assert hasattr(er_mod, "_parse_handler_timeout")
    monkeypatch.setenv("RINGRIFT_EVENT_HANDLER_TIMEOUT", "not-a-float")
    assert er_mod._parse_handler_timeout() == 120.0
    monkeypatch.setenv("RINGRIFT_EVENT_HANDLER_TIMEOUT", "nan")
    assert er_mod._parse_handler_timeout() == 120.0
    monkeypatch.setenv("RINGRIFT_EVENT_HANDLER_TIMEOUT", "-5")
    assert er_mod._parse_handler_timeout() == 120.0
    monkeypatch.setenv("RINGRIFT_EVENT_HANDLER_TIMEOUT", "45.5")
    assert er_mod._parse_handler_timeout() == 45.5


def test_reset_clears_dedup_timeout_and_cross_process_degradation_counters():
    """router.reset() must clear duplicates_prevented, handler_timeouts, and cross_process degradation state."""
    router = _make_router()
    try:
        router._duplicates_prevented = 5
        router._content_duplicates_prevented = 3
        router._handler_timeouts = 2
        router._cross_process_failures = 4
        router._cross_process_degraded = True
        router._last_cp_failure_time = time.time()

        router.reset()
        stats = router.get_stats()
        assert stats["duplicates_prevented"] == 0
        assert stats["content_duplicates_prevented"] == 0
        assert stats["handler_timeouts"] == 0
        assert stats["cross_process_failures"] == 0
        assert stats["cross_process_degraded"] is False
        assert stats["last_cp_failure_time"] == 0.0
    finally:
        router.stop()


@pytest.mark.asyncio
async def test_publish_handles_nan_timestamp_and_non_json_payload_on_cp_degraded():
    """publish() must survive timestamp=NaN/1e20 and non-JSON-serializable Path objects when cp_publish returns -1."""
    router = _make_router()
    try:
        with patch("app.coordination.event_router.cp_publish", return_value=-1):
            ev = await router.publish(
                "TRAINING_COMPLETED",
                {"timestamp": float("nan"), "model_path": Path("/tmp/model.pth")},
                source="test",
                route_to_data_bus=False,
                route_to_stage_bus=True,
                route_to_cross_process=True,
            )
        assert ev.event_type == "TRAINING_COMPLETED"
        assert router._cross_process_degraded is True
        assert router._cross_process_failures == 1
    finally:
        router.stop()


def test_dispatch_sync_handles_functools_partial_async_callback_without_name_attribute():
    """_dispatch_sync must use getattr(callback, '__name__', ...) instead of crashing on functools.partial."""
    router = _make_router()
    try:
        ran = asyncio.Event()

        async def _handler(tag: str, _event: RouterEvent) -> None:
            _ = tag
            ran.set()

        partial_cb = functools.partial(_handler, "tag1")
        assert not hasattr(partial_cb, "__name__")
        router.subscribe("TRAINING_COMPLETED", partial_cb)

        ev = RouterEvent(event_type="TRAINING_COMPLETED", payload={"ok": True}, source="test")
        # Must not raise or log AttributeError: 'functools.partial' object has no attribute '__name__'
        with (
            patch.object(router._thread_pool, "submit", side_effect=lambda fn, coro: coro.close()),
            patch.object(er_mod.logger, "error") as mock_error,
        ):
            router._dispatch_sync(ev)
        mock_error.assert_not_called()
    finally:
        router.stop()


def test_is_dlq_retry_event_handles_none_source():
    """_is_dlq_retry_event must return False (not crash AttributeError) when event.source is None."""
    ev = RouterEvent(event_type="TRAINING_COMPLETED", payload={}, source=None)  # type: ignore[arg-type]
    assert _is_dlq_retry_event(ev) is False


def test_router_validates_dedup_bounds_and_handles_max_history_zero():
    """Invalid max_seen_events<=0 or NaN dedup_ttl_seconds must be bounded, and _max_history=0 keeps history empty."""
    router = _make_router(max_seen_events=0, dedup_ttl_seconds=float("nan"))
    try:
        assert router._max_seen_events >= 1
        assert math.isfinite(router._dedup_ttl_seconds) and router._dedup_ttl_seconds >= 0.0
        router._max_history = 0
        ev = RouterEvent(event_type="TRAINING_COMPLETED", payload={"i": 1}, source="test")
        router._dispatch_sync(ev)
        assert len(router._event_history) == 0
    finally:
        router.stop()
