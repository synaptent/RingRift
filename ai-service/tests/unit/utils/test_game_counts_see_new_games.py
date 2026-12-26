"""The two tools that count stored games forget their old numbers when new games arrive."""

import asyncio

import pytest

from app.coordination import event_router
from app.distributed.data_events import DataEventType
from app.utils.game_discovery import GameDiscovery
from app.utils.unified_game_aggregator import UnifiedGameAggregator


@pytest.fixture
def router(monkeypatch):
    """A router of its own that keeps its messages inside this test."""
    router = event_router.UnifiedEventRouter()
    monkeypatch.setattr(event_router, "get_event_router", lambda: router)
    return router


@pytest.mark.parametrize("event", [DataEventType.DATA_SYNC_COMPLETED, DataEventType.SELFPLAY_COMPLETE])
@pytest.mark.parametrize("make", [lambda folder: GameDiscovery(folder), lambda folder: UnifiedGameAggregator()])
def test_new_games_clear_the_stored_numbers(tmp_path, router, make, event):
    counter = make(tmp_path)
    counter.wire_to_events()
    counter._cache["square8_2p"] = "old number"

    own_subscribers_only = {
        "route_to_data_bus": False,
        "route_to_stage_bus": False,
        "route_to_cross_process": False,
    }
    asyncio.run(router.publish(event, {"config_key": "square8_2p"}, source="test", **own_subscribers_only))

    assert not counter._cache
