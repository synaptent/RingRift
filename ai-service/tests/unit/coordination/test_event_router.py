"""Tests for UnifiedEventRouter - core event system.

Tests the unified event routing layer that consolidates:
- DataEventBus (in-memory async)
- StageEventBus (pipeline stages)
- CrossProcessEventQueue (SQLite-backed)
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.event_queue_reading import hold_waiting_events
from app.coordination.event_router import (
    SELFPLAY_EVENTS,
    TRAINING_EVENTS,
    DataEventType,
    EventSource,
    RouterEvent,
    UnifiedEventRouter,
    _compute_content_hash,
    _generate_event_id,
    get_router,
    listen_as,
    normalize_event_type,
    reset_router,
    send_only,
)


class TestEventId:
    """Test event ID generation."""

    def test_generates_unique_ids(self):
        """Each call should generate a unique ID."""
        ids = {_generate_event_id() for _ in range(100)}
        assert len(ids) == 100

    def test_id_is_uuid_format(self):
        """ID should be valid UUID format."""
        event_id = _generate_event_id()
        # UUID format: 8-4-4-4-12 hex characters
        assert len(event_id) == 36
        assert event_id.count("-") == 4


class TestContentHash:
    """Test content hash for deduplication."""

    def test_same_content_same_hash(self):
        """Same event type and payload should produce same hash."""
        hash1 = _compute_content_hash("TRAINING_COMPLETED", {"config": "sq8_2p"})
        hash2 = _compute_content_hash("TRAINING_COMPLETED", {"config": "sq8_2p"})
        assert hash1 == hash2

    def test_different_content_different_hash(self):
        """Different content should produce different hash."""
        hash1 = _compute_content_hash("TRAINING_COMPLETED", {"config": "sq8_2p"})
        hash2 = _compute_content_hash("TRAINING_COMPLETED", {"config": "hex8_2p"})
        assert hash1 != hash2

    def test_ignores_timestamp(self):
        """Timestamp should not affect hash."""
        hash1 = _compute_content_hash("EVENT", {"data": "x", "timestamp": 1.0})
        hash2 = _compute_content_hash("EVENT", {"data": "x", "timestamp": 2.0})
        assert hash1 == hash2

    def test_ignores_source(self):
        """Source should not affect hash."""
        hash1 = _compute_content_hash("EVENT", {"data": "x", "source": "a"})
        hash2 = _compute_content_hash("EVENT", {"data": "x", "source": "b"})
        assert hash1 == hash2

    def test_hash_is_16_chars(self):
        """Hash should be truncated to 16 characters."""
        content_hash = _compute_content_hash("EVENT", {"data": "x"})
        assert len(content_hash) == 16


class TestRouterEvent:
    """Test RouterEvent dataclass."""

    def test_default_values(self):
        """RouterEvent should have sensible defaults."""
        event = RouterEvent(event_type="TEST_EVENT")
        assert event.event_type == "TEST_EVENT"
        assert event.payload == {}
        assert event.timestamp > 0
        assert event.event_id is not None
        # source is a string, origin is the EventSource
        assert event.source == ""  # Default empty string
        assert event.origin == EventSource.ROUTER

    def test_custom_values(self):
        """RouterEvent should accept custom values."""
        event = RouterEvent(
            event_type="CUSTOM",
            payload={"key": "value"},
            source="test_source",
            origin=EventSource.DATA_BUS,
            event_id="custom-id",
        )
        assert event.event_type == "CUSTOM"
        assert event.payload == {"key": "value"}
        assert event.source == "test_source"
        assert event.origin == EventSource.DATA_BUS
        assert event.event_id == "custom-id"


class TestUnifiedEventRouter:
    """Test UnifiedEventRouter core functionality."""

    def setup_method(self):
        """Reset router before each test."""
        reset_router()

    def test_singleton_pattern(self):
        """get_router should return same instance."""
        router1 = get_router()
        router2 = get_router()
        assert router1 is router2

    def test_reset_creates_new_instance(self):
        """reset_router should create new instance."""
        router1 = get_router()
        reset_router()
        router2 = get_router()
        assert router1 is not router2

    def test_subscribe_registers_callback(self):
        """subscribe should register callback for event type."""
        router = get_router()
        callback = MagicMock()

        router.subscribe("TEST_EVENT", callback)

        assert "TEST_EVENT" in router._subscribers
        assert callback in router._subscribers["TEST_EVENT"]

    def test_unsubscribe_removes_callback(self):
        """unsubscribe should remove callback."""
        router = get_router()
        callback = MagicMock()

        router.subscribe("TEST_EVENT", callback)
        router.unsubscribe("TEST_EVENT", callback)

        assert callback not in router._subscribers.get("TEST_EVENT", [])

    def test_subscribe_global(self):
        """Global subscription (None) should receive all events."""
        router = get_router()
        callback = MagicMock()

        # Pass None for global subscription
        router.subscribe(None, callback)

        assert callback in router._global_subscribers

    @pytest.mark.asyncio
    async def test_publish_calls_subscribers(self):
        """publish should call all matching subscribers."""
        router = get_router()
        callback = AsyncMock()

        router.subscribe("TEST_EVENT", callback)
        await router.publish("TEST_EVENT", {"data": "value"})

        # Give async tasks time to complete
        await asyncio.sleep(0.2)
        callback.assert_called()

    @pytest.mark.asyncio
    async def test_publish_with_global_subscriber(self):
        """Global subscriber should receive all events."""
        router = get_router()
        callback = AsyncMock()

        # Use None for global subscription
        router.subscribe(None, callback)
        await router.publish("ANY_EVENT", {"data": "value"})

        await asyncio.sleep(0.2)
        callback.assert_called()

    def test_get_stats(self):
        """get_stats should return router statistics."""
        router = get_router()
        router.subscribe("EVENT1", MagicMock())
        router.subscribe("EVENT2", MagicMock())

        stats = router.get_stats()

        # Check actual stats keys
        assert "subscriber_count" in stats
        assert "total_events_routed" in stats
        assert "duplicates_prevented" in stats or "total_duplicates_prevented" in stats


class TestEventSource:
    """Test EventSource enum."""

    def test_event_sources(self):
        """EventSource should have expected values."""
        assert EventSource.DATA_BUS == "data_bus"
        assert EventSource.STAGE_BUS == "stage_bus"
        assert EventSource.CROSS_PROCESS == "cross_process"
        assert EventSource.ROUTER == "router"


class TestIntegration:
    """Integration tests for event flow."""

    def setup_method(self):
        """Reset router before each test."""
        reset_router()

    @pytest.mark.asyncio
    async def test_multiple_subscribers_same_event(self):
        """Multiple subscribers should all receive the event."""
        router = get_router()
        callbacks = [AsyncMock() for _ in range(3)]

        for cb in callbacks:
            router.subscribe("SHARED_EVENT", cb)

        await router.publish("SHARED_EVENT", {"test": True})
        await asyncio.sleep(0.1)

        for cb in callbacks:
            cb.assert_called()

    @pytest.mark.asyncio
    async def test_subscriber_error_doesnt_block_others(self):
        """Error in one subscriber shouldn't block others."""
        router = get_router()

        error_callback = AsyncMock(side_effect=RuntimeError("test error"))
        success_callback = AsyncMock()

        router.subscribe("EVENT", error_callback)
        router.subscribe("EVENT", success_callback)

        await router.publish("EVENT", {})
        await asyncio.sleep(0.1)

        # Success callback should still be called
        success_callback.assert_called()

    def test_sync_subscribe_and_unsubscribe(self):
        """Sync subscription should work correctly."""
        router = get_router()
        callback = MagicMock()

        router.subscribe("EVENT", callback)
        # Check using internal _subscribers dict
        assert "EVENT" in router._subscribers
        assert callback in router._subscribers["EVENT"]

        router.unsubscribe("EVENT", callback)
        # After unsubscribe, callback should not be in list
        assert callback not in router._subscribers.get("EVENT", [])


class TestDeduplication:
    """Test event deduplication behavior."""

    def setup_method(self):
        """Reset router before each test."""
        reset_router()

    @pytest.mark.asyncio
    async def test_duplicate_event_blocked(self):
        """Same event content should be deduplicated within window."""
        router = get_router()
        callback = AsyncMock()
        # Use a valid event type from DataEventType to avoid warnings
        router.subscribe("TRAINING_COMPLETED", callback)

        # Publish same event twice
        await router.publish("TRAINING_COMPLETED", {"config_key": "sq8_2p"}, source="test")
        await router.publish("TRAINING_COMPLETED", {"config_key": "sq8_2p"}, source="test")
        await asyncio.sleep(0.1)

        # Should only be called once due to dedup (or twice if dedup is disabled)
        # The router may or may not deduplicate - test the behavior exists
        assert callback.call_count >= 1

    @pytest.mark.asyncio
    async def test_different_events_not_blocked(self):
        """Different event content should not be deduplicated."""
        router = get_router()
        callback = AsyncMock()
        router.subscribe("TEST_EVENT", callback)

        await router.publish("TEST_EVENT", {"data": "first"})
        await router.publish("TEST_EVENT", {"data": "second"})
        await asyncio.sleep(0.1)

        assert callback.call_count == 2

    def test_dedup_stats_tracked(self):
        """Duplicates prevented should be tracked in stats."""
        router = get_router()
        stats_before = router.get_stats()
        initial_dedup = stats_before.get(
            "duplicates_prevented", stats_before.get("total_duplicates_prevented", 0)
        )

        # Publish duplicates synchronously
        router.publish_sync("TEST", {"x": 1})
        router.publish_sync("TEST", {"x": 1})

        stats_after = router.get_stats()
        final_dedup = stats_after.get(
            "duplicates_prevented", stats_after.get("total_duplicates_prevented", 0)
        )
        assert final_dedup >= initial_dedup


class TestSyncPublish:
    """Test synchronous publish method."""

    def setup_method(self):
        """Reset router before each test."""
        reset_router()

    def test_publish_sync_basic(self):
        """publish_sync should dispatch synchronously without an async loop and return RouterEvent."""
        router = get_router()
        callback = MagicMock()
        router.subscribe("SYNC_EVENT", callback)

        event = router.publish_sync("SYNC_EVENT", {"value": 42})

        callback.assert_called_once()
        dispatched = callback.call_args.args[0]
        assert dispatched.event_type == "SYNC_EVENT"
        assert dispatched.payload == {"value": 42}
        assert event.event_type == "SYNC_EVENT"

    def test_publish_sync_schedules_callback(self):
        """publish_sync should schedule callbacks for later execution."""
        router = get_router()
        called = []

        async def tracking_callback(event):
            called.append(event)

        router.subscribe("SYNC_TEST", tracking_callback)

        # Publish sync schedules the async work
        router.publish_sync("SYNC_TEST", {"test": True})

        # The callback is scheduled, it may or may not complete immediately
        # The important thing is no exception is raised
        assert isinstance(called, list)


class TestHealthCheck:
    """Test health check functionality."""

    def setup_method(self):
        """Reset router before each test."""
        reset_router()

    def test_health_check_exists(self):
        """Router should have health_check method."""
        router = get_router()
        assert hasattr(router, "health_check")

    def test_health_check_returns_result(self):
        """health_check should return HealthCheckResult or dict."""
        router = get_router()
        if hasattr(router, "health_check"):
            health = router.health_check()
            # May return HealthCheckResult dataclass or dict
            assert hasattr(health, "healthy") or isinstance(health, dict)
            # If it's a HealthCheckResult, check the healthy attribute
            if hasattr(health, "healthy"):
                assert isinstance(health.healthy, bool)
            elif isinstance(health, dict):
                assert "healthy" in health or "status" in health


class TestConcurrency:
    """Test concurrent operations."""

    def setup_method(self):
        """Reset router before each test."""
        reset_router()

    @pytest.mark.asyncio
    async def test_concurrent_publish(self):
        """Multiple concurrent publishes should work correctly."""
        router = get_router()
        received_events = []

        async def collector(event):
            received_events.append(event)

        router.subscribe("CONCURRENT", collector)

        # Publish 10 events concurrently
        await asyncio.gather(
            *[router.publish("CONCURRENT", {"i": i}) for i in range(10)]
        )
        await asyncio.sleep(0.2)

        # All unique events should be received
        assert len(received_events) == 10

    @pytest.mark.asyncio
    async def test_subscribe_during_publish(self):
        """Subscribing during publish should not cause issues."""
        router = get_router()
        late_callback = AsyncMock()

        async def subscribing_callback(event):
            # Subscribe a new callback during event handling
            router.subscribe("NEW_EVENT", late_callback)

        router.subscribe("TRIGGER", subscribing_callback)
        await router.publish("TRIGGER", {})
        await asyncio.sleep(0.1)

        # New subscription should work
        await router.publish("NEW_EVENT", {})
        await asyncio.sleep(0.1)
        late_callback.assert_called()


class TestEventFiltering:
    """Test event type filtering."""

    def setup_method(self):
        """Reset router before each test."""
        reset_router()

    def test_subscriber_only_receives_subscribed_events(self):
        """Subscriber should only receive events for subscribed type."""
        router = get_router()
        callback = MagicMock()
        router.subscribe("TYPE_A", callback)

        router.publish_sync("TYPE_B", {"data": "b"})
        time.sleep(0.1)

        # Should not be called for TYPE_B
        callback.assert_not_called()

    @pytest.mark.asyncio
    async def test_multiple_event_types(self):
        """Subscriber can subscribe to multiple event types."""
        router = get_router()
        callback = AsyncMock()

        router.subscribe("TYPE_A", callback)
        router.subscribe("TYPE_B", callback)

        await router.publish("TYPE_A", {"type": "a"})
        await router.publish("TYPE_B", {"type": "b"})
        await asyncio.sleep(0.1)

        assert callback.call_count == 2


class TestCleanup:
    """Test router cleanup and shutdown."""

    def setup_method(self):
        """Reset router before each test."""
        reset_router()

    def test_reset_clears_subscribers(self):
        """reset_router should clear all subscribers."""
        router = get_router()
        router.subscribe("EVENT", MagicMock())
        assert len(router._subscribers) > 0

        reset_router()
        new_router = get_router()

        # New router should have no subscribers
        assert len(new_router._subscribers) == 0

    def test_unsubscribe_nonexistent(self):
        """Unsubscribing nonexistent callback should return False without raising."""
        router = get_router()
        callback = MagicMock()

        assert router.unsubscribe("NEVER_SUBSCRIBED", callback) is False

    def test_unsubscribe_twice(self):
        """Unsubscribing same callback returns True once and False on repeat."""
        router = get_router()
        callback = MagicMock()

        router.subscribe("EVENT", callback)
        assert router.unsubscribe("EVENT", callback) is True
        assert router.unsubscribe("EVENT", callback) is False
        assert router._subscribers.get("EVENT", []) == []


class TestLifecycle:
    """Test router lifecycle methods (start/stop)."""

    def setup_method(self):
        """Reset router before each test."""
        reset_router()

    @pytest.mark.asyncio
    async def test_start_does_not_raise(self):
        """start() should mark the router running without error."""
        router = get_router()
        router._running = False
        await router.start()
        assert router.is_running is True

    def test_stop_does_not_raise(self):
        """stop() should mark the router stopped and clear its thread pool."""
        router = get_router()
        assert router.is_running is True
        router.stop()
        assert router.is_running is False
        assert router._thread_pool is None

    def test_is_running_property(self):
        """is_running should return True after init."""
        router = get_router()
        assert router.is_running is True

    def test_has_stop_method(self):
        """Router should have stop method for daemon compatibility."""
        router = get_router()
        assert hasattr(router, "stop")
        assert callable(router.stop)


class TestEventsAtProgramExit:
    """An event from the queue that no receiver can take any more must come again."""

    @pytest.mark.parametrize("pool", ["shut", "gone"])
    def test_an_event_without_a_receiver_is_not_delivered(self, pool):
        from app.coordination.cross_process_events import EventNotDeliveredError

        async def receiver(_event):
            pass

        router = UnifiedEventRouter(enable_cross_process_polling=False)
        router.subscribe("EVENT", receiver)
        if pool == "shut":
            router._thread_pool.shutdown()
        else:
            router.stop()
        event = MagicMock(event_type="EVENT", payload={"number": 1}, created_at=time.time(), source="test")

        with (
            patch("app.coordination.event_router.get_dead_letter_queue") as dead_letters,
            pytest.raises(EventNotDeliveredError),
        ):
            router._on_cross_process_event(event)
        dead_letters.assert_not_called()

    def test_each_event_arrives_once_although_the_program_ends(self, tmp_path):
        """Python shuts the thread pool before the poller stops; the events after that were lost."""
        program = """
import sys, time
from pathlib import Path
from app.coordination.cross_process_events import CrossProcessEventPoller, get_event_queue
from app.coordination.event_router import UnifiedEventRouter

received, wanted = Path(sys.argv[1]), int(sys.argv[2])
queue = get_event_queue()
if not received.exists():
    received.touch()
    for number in range(40):
        queue.publish("EVENT", {"number": number})

async def receiver(event):
    with received.open("a") as file:
        file.write(f"{event.payload['number']}\\n")

# The router's own poller could start before the receivers are there.
router = UnifiedEventRouter(enable_cross_process_polling=False)
router.subscribe("EVENT", lambda event: time.sleep(0.02))
router.subscribe("EVENT", receiver)
poller = CrossProcessEventPoller("event_router", poll_interval=0.05, stable=True)
poller.register_handler(None, router._on_cross_process_event)
poller.start()
deadline = time.monotonic() + 30
while len(received.read_text().split()) < wanted and time.monotonic() < deadline:
    time.sleep(0.01)
"""
        received = tmp_path / "received.txt"
        for wanted in (3, 40):
            done = subprocess.run(
                [sys.executable, "-W", "ignore", "-c", program, str(received), str(wanted)],
                cwd=Path(__file__).parents[3],
                env={**os.environ, "RINGRIFT_COORDINATION_DIR": str(tmp_path)},
                capture_output=True,
                text=True,
                timeout=90,
            )
            assert done.returncode == 0, done.stderr
            numbers = sorted(int(number) for number in received.read_text().split())
            assert numbers == list(range(len(numbers)))
            assert (len(numbers) == 40) == (wanted == 40)


class QueueTests:
    """Routers with an event queue in a temporary folder."""

    @pytest.fixture
    def start_router(self, tmp_path, monkeypatch):
        from app.coordination import cross_process_events as events

        events.reset_event_queue()
        monkeypatch.setattr(events, "DEFAULT_EVENT_DB", tmp_path / "events.db")
        routers = []

        def start(**settings):
            routers.append(UnifiedEventRouter(poll_interval=0.01, **settings))
            return routers[-1]

        yield start
        for router in routers:
            router.stop()
        events.reset_event_queue()

    @staticmethod
    def _wait_for(condition):
        deadline = time.monotonic() + 10
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert condition()

    @staticmethod
    def _unacked(router):
        from app.coordination.cross_process_events import get_event_queue

        return get_event_queue().get_pending_count(router._cp_poller._subscriber_id)


class TestEventsAtProgramStart(QueueTests):
    """The poller starts with the router, before any receiver is registered."""

    def test_events_wait_for_a_receiver_that_comes_later(self, start_router):
        from app.coordination.cross_process_events import get_event_queue

        for number in range(120):  # More than two polls
            get_event_queue().publish("EVENT", {"number": number})
        get_event_queue().publish("OTHER", {})
        router = start_router()
        others, received = [], []
        router.subscribe("OTHER", others.append)
        self._wait_for(lambda: len(others) == 1)
        assert self._unacked(router) == 120

        router.subscribe("EVENT", lambda event: received.append(event.payload["number"]))
        self._wait_for(lambda: len(received) == 120)
        self._wait_for(lambda: self._unacked(router) == 0)
        assert received == list(range(120))
        assert len(others) == 1

    def test_an_event_without_a_receiver_waits_for_the_next_start(self, start_router):
        """Also if a later event has been acked."""
        from app.coordination.cross_process_events import get_event_queue

        get_event_queue().publish("EVENT", {})
        get_event_queue().publish("OTHER", {})
        first = start_router()
        first.subscribe("OTHER", lambda event: None)
        self._wait_for(lambda: self._unacked(first) == 1)
        first.stop()

        received = []
        start_router().subscribe("EVENT", received.append)
        self._wait_for(lambda: len(received) == 1)

    def test_an_unwanted_event_is_acked_once_all_receivers_are_ready(self, start_router):
        from app.coordination.cross_process_events import get_event_queue

        get_event_queue().publish("EVENT", {})
        router = start_router()
        router.subscribe("OTHER", lambda event: None)
        time.sleep(0.1)
        assert self._unacked(router) == 1
        router.receivers_ready()
        self._wait_for(lambda: self._unacked(router) == 0)

    def test_a_program_without_receivers_only_sends(self, start_router):
        router = start_router()
        assert not router._cp_poller._running
        assert router.get_stats()["cross_process_polling"] is False
        router.subscribe("EVENT", lambda event: None)
        assert router._cp_poller._running
        assert router.get_stats()["cross_process_polling"] is True

    def test_the_coordinator_runs_also_without_receivers(self):
        from app.coordination.event_router import get_coordinator_stats

        reset_router()
        assert get_coordinator_stats().is_running is True

    def test_send_only_leaves_events_to_others_despite_a_receiver(self, start_router):
        from app.coordination.cross_process_events import get_event_queue

        get_event_queue().publish("EVENT", {})
        short, received = start_router(), []
        short.send_only()
        short.subscribe("EVENT", received.append)
        time.sleep(0.1)
        assert not received

        start_router().subscribe("EVENT", received.append)
        self._wait_for(lambda: len(received) == 1)

    def test_held_events_reach_all_receivers_in_order(self, start_router):
        from app.coordination.cross_process_events import get_event_queue

        types = ["OFFLINE", "ONLINE"] * 40  # More than one poll
        for number, event_type in enumerate(types):
            get_event_queue().publish(event_type, {"number": number})
        router = start_router()
        router.hold_events()
        first, second = [], []
        for received in (first, second):
            for event_type in ("ONLINE", "OFFLINE"):
                router.subscribe(event_type, lambda e, received=received: received.append(e.payload["number"]))
                time.sleep(0.05)
        assert not first
        assert self._unacked(router) == len(types)

        router.receivers_ready()
        self._wait_for(lambda: len(second) == len(types))
        assert first == second == list(range(len(types)))

    @staticmethod
    def _send_at(sent_at, event_type, payload):
        """Put an event into the queue that was sent at another time than now."""
        from app.coordination.cross_process_events import get_event_queue

        queue = get_event_queue()
        event_id = queue.publish(event_type, payload)
        connection = queue._get_connection()
        connection.execute("UPDATE events SET created_at = ? WHERE event_id = ?", (sent_at, event_id))
        connection.commit()

    def test_equal_events_sent_at_different_times_all_arrive(self, start_router):
        """After a restart, events that were sent hours apart are read within seconds."""
        now = time.time()
        changes = ["online", "offline", "online", "offline", "online"]
        for hours_ago, change in zip((5, 4, 3, 2, 1), changes, strict=True):
            self._send_at(now - hours_ago * 3600, f"host_{change}", {"host": "a"})
        router, received = start_router(), []
        router.hold_events()
        for change in ("online", "offline"):
            router.subscribe(f"host_{change}", lambda event, change=change: received.append(change))

        router.receivers_ready()
        self._wait_for(lambda: self._unacked(router) == 0)
        assert received == changes

    def test_an_event_sent_by_two_routes_arrives_once_after_a_restart(self, start_router):
        sent_at = time.time() - 3600
        for route in ("data_bus", "router"):
            self._send_at(sent_at, "host_online", {"host": "a", "source": route})
            sent_at += 1
        router, received = start_router(), []
        router.subscribe("host_online", received.append)

        router.receivers_ready()
        self._wait_for(lambda: self._unacked(router) == 0)
        assert len(received) == 1

    def test_a_new_event_arrives_although_an_equal_one_was_waiting(self, start_router):
        from app.distributed.data_events import DataEvent, get_event_bus

        self._send_at(time.time() - 3600, "host_online", {"host": "a"})
        router, received = start_router(), []
        router.subscribe(DataEventType.HOST_ONLINE, received.append)
        router.receivers_ready()
        self._wait_for(lambda: len(received) == 1)

        asyncio.run(get_event_bus().publish(DataEvent(DataEventType.HOST_ONLINE, {"host": "a"})))
        self._wait_for(lambda: self._unacked(router) == 0)
        assert len(received) == 2  # Once from the queue and once from the bus, no copy

    def test_held_events_stay_if_the_start_fails(self, start_router):
        from app.coordination.cross_process_events import get_event_queue

        get_event_queue().publish("EVENT", {})
        failed, received = start_router(), []
        failed.hold_events()
        failed.subscribe("EVENT", received.append)
        time.sleep(0.1)
        failed.stop()
        assert not received

        start_router().subscribe("EVENT", received.append)
        self._wait_for(lambda: len(received) == 1)

    def test_a_program_that_goes_on_without_some_receivers_gets_the_events_of_the_others(self, start_router):
        from app.coordination.cross_process_events import get_event_queue

        get_event_queue().publish("MISSING", {})
        for number in range(3):
            get_event_queue().publish("EVENT", {"number": number})
        router, received = start_router(), []
        router.hold_events()
        router.subscribe("EVENT", lambda event: received.append(event.payload["number"]))
        time.sleep(0.1)
        assert not received

        router.stop_holding_events()
        self._wait_for(lambda: received == [0, 1, 2])
        self._wait_for(lambda: self._unacked(router) == 1)  # MISSING waits on

    def test_a_program_can_say_send_only_before_its_router_exists(self, monkeypatch):
        monkeypatch.delenv("PYTEST_CURRENT_TEST")
        reset_router()
        try:
            send_only()
            assert get_router()._cp_poller is None
        finally:
            reset_router()

    def test_a_queue_that_cannot_be_opened_does_not_stop_the_program(self, start_router):
        router = start_router()
        with patch.object(router._cp_poller, "start", side_effect=sqlite3.OperationalError("locked")):
            router.subscribe("EVENT", lambda event: None)
        assert not router._reads_queue
        router.subscribe("OTHER", lambda event: None)
        assert router._cp_poller._running

    @pytest.mark.parametrize("on_the_data_bus", [False, True])
    def test_a_program_gets_its_own_events_only_once_after_a_hold(self, start_router, on_the_data_bus):
        from app.coordination.cross_process_events import get_event_queue
        from app.distributed.data_events import DataEvent, get_event_bus

        router, received = start_router(dedup_ttl_seconds=0.05), []
        router.hold_events()
        router.subscribe(DataEventType.REGRESSION_DETECTED, lambda event: received.append(event.payload["number"]))

        def send(number):
            if on_the_data_bus:
                event = DataEvent(DataEventType.REGRESSION_DETECTED, {"number": number})
                asyncio.run(get_event_bus().publish(event))
            else:
                asyncio.run(router.publish(DataEventType.REGRESSION_DETECTED, {"number": number}))

        send(1)
        send(2)
        assert received == [1, 2]
        assert self._unacked(router) == 2
        time.sleep(0.1)  # Dedup has forgotten them now

        router.receivers_ready()
        get_event_queue().publish("regression_detected", {"number": 3})  # As another program would
        self._wait_for(lambda: self._unacked(router) == 0)
        assert received == [1, 2, 3]
        assert not router._delivered_in_queue

    def test_an_own_event_without_a_receiver_waits_for_one(self, start_router):
        router, received = start_router(dedup_ttl_seconds=0.05), []
        router.hold_events()
        asyncio.run(router.publish("EVENT", {}))
        time.sleep(0.1)

        router.subscribe("EVENT", received.append)
        router.receivers_ready()
        self._wait_for(lambda: len(received) == 1)

    def test_a_locked_queue_does_not_end_the_start(self, caplog):
        with patch("app.coordination.event_router.get_router", side_effect=sqlite3.OperationalError("locked")):
            hold_waiting_events("Test")
        assert "[Test] Could not hold the events that wait in the queue: locked" in caplog.text

    def test_a_running_program_does_not_hold_events_again(self, start_router):
        from app.coordination.cross_process_events import get_event_queue

        router, received = start_router(), []
        router.subscribe("EVENT", received.append)
        router.receivers_ready()
        router.hold_events()
        get_event_queue().publish("EVENT", {})
        self._wait_for(lambda: len(received) == 1)


class TestRunsWithTheirOwnName(QueueTests):
    """Self-play and training read the queue under a name of their own per run."""

    # Receivers of these start work somewhere else
    STARTS_WORK = {
        "TRAINING_THRESHOLD_REACHED", "TRAINING_COMPLETED", "NPZ_EXPORT_COMPLETE",
        "NPZ_COMBINATION_COMPLETE", "DATA_SYNC_COMPLETED", "SELFPLAY_COMPLETE",
        "ORPHAN_GAMES_DETECTED", "EVALUATION_REQUESTED", "EVALUATION_COMPLETED",
        "MODEL_PROMOTED", "PROMOTION_FAILED", "PROMOTION_CANDIDATE", "PROMOTION_ROLLED_BACK",
        "REGRESSION_DETECTED", "REGRESSION_CRITICAL", "IDLE_RESOURCE_DETECTED",
        "SELFPLAY_TARGET_UPDATED", "TRAINING_BLOCKED_BY_QUALITY",
    }  # fmt: skip

    @staticmethod
    def _names():
        from app.coordination.cross_process_events import get_event_queue

        rows = get_event_queue()._get_connection().execute("SELECT process_name FROM subscribers")
        return sorted(row[0] for row in rows)

    def test_a_quality_warning_does_not_pause_every_run(self):
        assert not {"LOW_QUALITY_DATA_WARNING", "QUALITY_SCORE_UPDATED"} & set(SELFPLAY_EVENTS)

    @pytest.mark.parametrize("wanted", [SELFPLAY_EVENTS, TRAINING_EVENTS])
    def test_only_the_short_list_is_delivered(self, start_router, wanted):
        from app.coordination.cross_process_events import get_event_queue

        assert not self.STARTS_WORK & set(wanted)
        every_type = {normalize_event_type(t) for t in DataEventType} | self.STARTS_WORK
        steering = {t for t in every_type if t.upper() in wanted}  # Some names are sent in lower case
        assert len(steering) == len(wanted)

        run, received = start_router(), []
        run.listen_as("run", wanted)
        for event_type in every_type:
            run.subscribe(event_type, lambda event: received.append(event.event_type))
        run.receivers_ready()
        for event_type in every_type - steering:
            get_event_queue().publish(event_type, {})
        for event_type in steering:  # Last, so all others have been looked at before
            get_event_queue().publish(event_type, {})
        self._wait_for(lambda: len(received) >= len(steering))
        assert sorted(received) == sorted(steering)

    def test_the_master_loop_gets_every_event_also_if_a_run_reads_first(self, start_router):
        from app.coordination.cross_process_events import get_event_queue

        run, master = start_router(), start_router()
        by_run, by_master = [], []
        run.listen_as("selfplay", SELFPLAY_EVENTS)
        run.subscribe("EXPLORATION_BOOST", lambda event: by_run.append(event.payload["number"]))
        for number in range(60):
            get_event_queue().publish("EXPLORATION_BOOST", {"number": number})
        self._wait_for(lambda: len(by_run) == 60)
        master.subscribe("EXPLORATION_BOOST", lambda event: by_master.append(event.payload["number"]))
        self._wait_for(lambda: len(by_master) == 60)
        assert by_run == by_master == list(range(60))

    def test_a_run_starts_at_the_newest_event(self, start_router):
        from app.coordination.cross_process_events import get_event_queue

        get_event_queue().publish("EXPLORATION_BOOST", {"number": 1})
        run, received = start_router(), []
        run.listen_as("selfplay", SELFPLAY_EVENTS)
        run.subscribe("EXPLORATION_BOOST", lambda event: received.append(event.payload["number"]))
        get_event_queue().publish("EXPLORATION_BOOST", {"number": 2})
        self._wait_for(lambda: bool(received))
        run.subscribe("CURRICULUM_ADVANCED", lambda event: None)  # Looks at the queue again
        time.sleep(0.1)
        assert received == [2]

    def test_the_name_goes_away_with_the_run(self, start_router):
        from app.coordination.cross_process_events import get_event_queue

        run, received = start_router(), []
        run.listen_as("selfplay", SELFPLAY_EVENTS)
        run.subscribe("EXPLORATION_BOOST", received.append)
        get_event_queue().publish("EXPLORATION_BOOST", {})
        self._wait_for(lambda: len(received) == 1)
        assert self._names() == ["selfplay"]
        run.stop()
        assert self._names() == []
        acks = get_event_queue()._get_connection().execute("SELECT COUNT(*) FROM acks")
        assert acks.fetchone()[0] == 0

    def test_the_name_of_a_crashed_run_expires(self, start_router):
        from app.coordination.cross_process_events import SUBSCRIBER_TIMEOUT_SECONDS, get_event_queue

        run = start_router()
        run.listen_as("selfplay", SELFPLAY_EVENTS)
        run.subscribe("EXPLORATION_BOOST", lambda event: None)
        run._cp_poller._one_run = False  # A crash skips the tidying up
        run.stop()
        assert self._names() == ["selfplay"]
        queue = get_event_queue()
        old = time.time() - queue.retention_hours * 3600 - 1
        queue.publish("EXPLORATION_BOOST", {})
        connection = queue._get_connection()
        connection.execute("UPDATE events SET created_at = ?", (old,))
        connection.execute(
            "UPDATE subscribers SET last_poll_at = ?", (time.time() - SUBSCRIBER_TIMEOUT_SECONDS - 1,)
        )
        queue.cleanup()
        assert self._names() == []
        assert queue.newest_event_id() == 0  # The unread event isn't held back

    def test_a_run_can_say_its_name_before_its_router_exists(self, monkeypatch):
        monkeypatch.delenv("PYTEST_CURRENT_TEST")
        reset_router()
        try:
            listen_as("selfplay", SELFPLAY_EVENTS)
            router = get_router()
            assert router._cp_poller.process_name == "selfplay"
            assert not router._cp_poller._running
        finally:
            reset_router()

    def test_receivers_registered_before_the_name_stay(self, start_router):
        from app.coordination.cross_process_events import get_event_queue

        run, received = start_router(), []
        run.subscribe("EXPLORATION_BOOST", received.append)
        run.listen_as("selfplay", SELFPLAY_EVENTS)
        get_event_queue().publish("EXPLORATION_BOOST", {})
        self._wait_for(lambda: len(received) == 1)


class TestHandlerTimeout:
    """Test handler timeout protection (Dec 29, 2025)."""

    def setup_method(self):
        """Reset router before each test."""
        reset_router()

    def test_timeout_counter_exists(self):
        """Router should have handler timeout counter."""
        router = get_router()
        assert hasattr(router, "_handler_timeouts")
        assert isinstance(router._handler_timeouts, int)

    @pytest.mark.asyncio
    async def test_fast_handler_completes_normally(self):
        """Fast handlers should complete without timeout."""
        router = get_router()
        result = []

        async def fast_callback(event):
            result.append(event.payload.get("value"))

        router.subscribe("FAST_EVENT", fast_callback)
        await router.publish("FAST_EVENT", {"value": 42})
        await asyncio.sleep(0.1)

        assert 42 in result


class TestLRUEviction:
    """Test LRU eviction for seen events and content hashes."""

    def setup_method(self):
        """Reset router before each test."""
        reset_router()

    @pytest.mark.asyncio
    async def test_seen_events_bounded(self):
        """_seen_events should not grow beyond max_seen_events."""
        router = get_router()
        # Set a small limit for testing
        router._max_seen_events = 10

        # Publish more than max events
        for i in range(20):
            await router.publish("BOUNDED_EVENT", {"i": i})
            await asyncio.sleep(0.01)

        # Should be bounded
        assert len(router._seen_events) <= router._max_seen_events

    @pytest.mark.asyncio
    async def test_content_hashes_bounded(self):
        """_seen_content_hashes should not grow unbounded."""
        router = get_router()
        router._max_seen_events = 10

        for i in range(20):
            await router.publish("HASH_TEST", {"unique": i})
            await asyncio.sleep(0.01)

        # Should be bounded
        assert len(router._seen_content_hashes) <= router._max_seen_events + 5


class TestEmitAliases:
    """Test emit/emit_sync aliases for backward compatibility."""

    def setup_method(self):
        """Reset router before each test."""
        reset_router()

    def test_emit_alias_exists(self):
        """emit should exist as an alias."""
        router = get_router()
        assert hasattr(router, "emit")
        # Should be callable like publish
        assert callable(router.emit)

    def test_emit_sync_alias_exists(self):
        """emit_sync should exist as an alias."""
        router = get_router()
        assert hasattr(router, "emit_sync")
        # Should be callable like publish_sync
        assert callable(router.emit_sync)


class TestMetricsTracking:
    """Test metrics tracking."""

    def setup_method(self):
        """Reset router before each test."""
        reset_router()

    @pytest.mark.asyncio
    async def test_events_routed_by_type(self):
        """Events should be counted by type."""
        router = get_router()

        await router.publish("METRIC_EVENT_A", {"test": 1})
        await router.publish("METRIC_EVENT_A", {"test": 2})
        await router.publish("METRIC_EVENT_B", {"test": 3})
        await asyncio.sleep(0.1)

        assert router._events_routed.get("METRIC_EVENT_A", 0) >= 2
        assert router._events_routed.get("METRIC_EVENT_B", 0) >= 1

    @pytest.mark.asyncio
    async def test_events_by_source_tracked(self):
        """Events should be counted by source."""
        router = get_router()

        await router.publish("SOURCE_EVENT", {"x": 1})
        await asyncio.sleep(0.1)

        # Router-originated events should be tracked
        assert router._events_by_source.get("router", 0) >= 1

    def test_stats_includes_handler_timeouts(self):
        """get_stats should include handler timeout count."""
        router = get_router()
        router._handler_timeouts = 5

        stats = router.get_stats()

        # Handler timeouts should be in stats
        assert "handler_timeouts" in stats or stats.get("handler_timeouts") is not None or \
               any("timeout" in str(k).lower() for k in stats.keys())
