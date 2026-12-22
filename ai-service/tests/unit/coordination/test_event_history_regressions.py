"""Regression tests for unified router history."""

import pytest

from app.coordination.event_router import UnifiedEventRouter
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
