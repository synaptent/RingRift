"""Focused parity, lifecycle, and edge-case tests for app.distributed.sync_orchestrator."""

from __future__ import annotations

import asyncio
import math
import warnings
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore", PendingDeprecationWarning)
    from app.distributed import sync_orchestrator as so_mod
    from app.distributed.sync_orchestrator import (
        SyncOrchestrator,
        SyncOrchestratorConfig,
        get_sync_orchestrator,
        reset_sync_orchestrator,
    )


def test_config_validates_intervals_quality_and_max_games():
    with pytest.raises(ValueError, match="data_sync_interval_seconds"):
        SyncOrchestratorConfig(data_sync_interval_seconds=0.0)
    with pytest.raises(ValueError, match="model_sync_interval_seconds"):
        SyncOrchestratorConfig(model_sync_interval_seconds=-10.0)
    with pytest.raises(ValueError, match="elo_sync_interval_seconds"):
        SyncOrchestratorConfig(elo_sync_interval_seconds=float("nan"))
    with pytest.raises(ValueError, match="min_quality_for_priority_sync"):
        SyncOrchestratorConfig(min_quality_for_priority_sync=1.5)
    with pytest.raises(ValueError, match="max_games_per_sync"):
        SyncOrchestratorConfig(max_games_per_sync=0)


def test_sync_data_for_config_reads_total_files_synced_from_cluster_stats():
    orch = SyncOrchestrator()
    # ClusterSyncStats uses total_files_synced (not files_synced!)
    cluster_stats = SimpleNamespace(total_files_synced=42, categories={"games": 42})
    coord = MagicMock()
    coord.full_cluster_sync = AsyncMock(return_value=cluster_stats)
    orch._data_sync_coordinator = coord

    res = asyncio.run(orch.sync_data_for_config("hex8_2p", priority=True))
    assert res.success is True
    assert res.items_synced == 42
    assert res.details["config_key"] == "hex8_2p"


def test_sync_data_falls_back_when_categories_have_no_data_entries():
    orch = SyncOrchestrator()
    cluster_stats = SimpleNamespace(
        total_files_synced=5,
        total_bytes_transferred=100,
        total_high_quality_games=2,
        categories={"games": 5},
    )
    coord = MagicMock()
    coord.full_cluster_sync = AsyncMock(return_value=cluster_stats)
    orch._data_sync_coordinator = coord

    # Passing non-data categories previously passed categories=[] to full_cluster_sync
    res = asyncio.run(orch.sync_data(categories=["models"]))
    assert res.success is True
    call_kwargs = coord.full_cluster_sync.call_args.kwargs
    assert len(call_kwargs["categories"]) == 2


def test_shutdown_unsubscribes_sync_triggers_and_quality_events():
    orch = SyncOrchestrator()
    orch.state.initialized = True

    router_subs: list[tuple] = []
    router_unsubs: list[tuple] = []

    class FakeRouter:
        def subscribe(self, ev, cb):
            router_subs.append((ev, cb))

        def unsubscribe(self, ev, cb):
            router_unsubs.append((ev, cb))

    bus_subs: list[tuple] = []
    bus_unsubs: list[tuple] = []

    class FakeBus:
        def subscribe(self, ev, cb):
            bus_subs.append((ev, cb))

        def unsubscribe(self, ev, cb):
            bus_unsubs.append((ev, cb))

    with (
        patch("app.coordination.event_router.get_router", return_value=FakeRouter()),
        patch("app.coordination.event_router.get_event_bus", return_value=FakeBus()),
    ):
        asyncio.run(orch._subscribe_to_sync_triggers())
        # Calling a second time must be idempotent (no duplicate subscriptions)
        asyncio.run(orch._subscribe_to_sync_triggers())
        asyncio.run(orch._subscribe_to_quality_events())
        asyncio.run(orch._subscribe_to_quality_events())

        assert len(router_subs) == 3
        assert len(bus_subs) == 3

        asyncio.run(orch.shutdown())

    assert len(router_unsubs) == 3
    assert len(bus_unsubs) == 3


def test_low_quality_warning_recognizes_canonical_low_quality_ratio_and_deprioritizes():
    orch = SyncOrchestrator()
    captured_handlers: dict[str, object] = {}

    class FakeBus:
        def subscribe(self, ev, cb):
            captured_handlers[ev.name] = cb

    with patch("app.coordination.event_router.get_event_bus", return_value=FakeBus()):
        asyncio.run(orch._subscribe_to_quality_events())

    handler = captured_handlers["LOW_QUALITY_DATA_WARNING"]
    # Canonical DataQualityOrchestrator / UnifiedQuality payload uses low_quality_ratio
    event = SimpleNamespace(
        payload={"config": "square8_2p", "low_quality_ratio": 0.65, "low_quality_count": 50}
    )
    asyncio.run(handler(event))
    assert "square8_2p" in orch._deprioritized_configs


def test_get_quality_driven_sync_priority_respects_deprioritized_and_handles_nan():
    orch = SyncOrchestrator()
    orch._deprioritized_configs.add("deprio_cfg")

    fake_configs = {
        "deprio_cfg": SimpleNamespace(
            config_key="deprio_cfg",
            is_ready_for_training=True,
            avg_quality_score=0.95,
            last_update_time=1000.0,
            has_active_warning=False,
        ),
        "nan_cfg": SimpleNamespace(
            config_key="nan_cfg",
            is_ready_for_training=True,
            avg_quality_score=float("nan"),
            last_update_time=1000.0,
            has_active_warning=False,
        ),
        "good_cfg": SimpleNamespace(
            config_key="good_cfg",
            is_ready_for_training=True,
            avg_quality_score=0.85,
            last_update_time=1000.0,
            has_active_warning=False,
        ),
    }
    orch._quality_orchestrator = SimpleNamespace(
        get_configs_ready_for_training=lambda: [],
        _configs=fake_configs,
    )

    order = orch.get_quality_driven_sync_priority()
    # good_cfg must rank ahead of nan_cfg and deprio_cfg
    assert order[0] == "good_cfg"
    assert order.index("good_cfg") < order.index("deprio_cfg")
    assert order.index("good_cfg") < order.index("nan_cfg")


def test_reinitialize_clears_stale_init_errors():
    orch = SyncOrchestrator(
        SyncOrchestratorConfig(
            enable_data_sync=False,
            enable_model_sync=False,
            enable_elo_sync=False,
            enable_registry_sync=False,
        )
    )
    orch.state.errors.append("previous failure")
    orch.state.initialized = False

    ok = asyncio.run(orch.initialize())
    assert ok is True
    assert orch.state.errors == []


def test_run_scheduler_run_once_exits_on_error_without_sleeping():
    orch = SyncOrchestrator(
        SyncOrchestratorConfig(
            enable_data_sync=True,
            enable_model_sync=False,
            enable_elo_sync=False,
            enable_registry_sync=False,
        )
    )
    orch.state.initialized = True
    sleep_mock = AsyncMock()

    # Bound the pre-fix infinite loop via CancelledError on the 2nd iteration
    with (
        patch.object(orch, "_subscribe_to_sync_triggers", AsyncMock()),
        patch.object(
            orch,
            "sync_data",
            AsyncMock(side_effect=[RuntimeError("boom"), asyncio.CancelledError()]),
        ),
        patch("asyncio.sleep", sleep_mock),
    ):
        asyncio.run(orch.run_scheduler(run_once=True))

    # Must NOT sleep 10s or loop infinitely when run_once=True
    sleep_mock.assert_not_awaited()
    assert orch.state.sync_errors == 1


def test_sync_duration_uses_monotonic_clock_immune_to_wall_clock_jumps():
    orch = SyncOrchestrator()
    cluster_stats = SimpleNamespace(
        total_files_synced=1,
        total_bytes_transferred=10,
        total_high_quality_games=1,
        categories={},
    )
    coord = MagicMock()
    coord.full_cluster_sync = AsyncMock(return_value=cluster_stats)
    orch._data_sync_coordinator = coord

    with (
        patch("app.distributed.sync_orchestrator.time.time", side_effect=[1000.0, 900.0, 900.0]),
        patch("app.distributed.sync_orchestrator.time.perf_counter", side_effect=[50.0, 50.5]),
    ):
        res = asyncio.run(orch.sync_data())

    assert res.success is True
    assert res.duration_seconds == pytest.approx(0.5)
    assert res.duration_seconds >= 0.0


def test_health_check_clamps_error_rate_and_handles_future_last_sync():
    orch = SyncOrchestrator()
    orch.state.initialized = True
    orch.state.total_syncs = 1
    orch.state.sync_errors = 5  # Multiple individual component failures in 1 cycle
    orch.state.last_data_sync = 1000.0

    with patch("app.distributed.sync_orchestrator.time.time", return_value=950.0):
        hc = orch.health_check()

    assert 0.0 <= hc.details["error_rate"] <= 1.0
    assert hc.details["last_sync_age_seconds"] >= 0.0
    assert math.isfinite(hc.details["error_rate"])


def test_quality_events_accept_dict_events_and_ignore_non_finite_avg_quality():
    orch = SyncOrchestrator()
    orch._deprioritized_configs.add("hex8_2p")
    captured_handlers: dict[str, object] = {}

    class FakeBus:
        def subscribe(self, ev, cb):
            captured_handlers[ev.name] = cb

    with patch("app.coordination.event_router.get_event_bus", return_value=FakeBus()):
        asyncio.run(orch._subscribe_to_quality_events())

    dist_handler = captured_handlers["QUALITY_DISTRIBUTION_CHANGED"]
    # Plain dict event + NaN must not crash or spuriously clear deprioritized config
    asyncio.run(dist_handler({"config": "hex8_2p", "avg_quality": float("nan")}))
    assert "hex8_2p" in orch._deprioritized_configs

    # Plain dict event with good avg_quality recovers config cleanly
    asyncio.run(dist_handler({"config": "hex8_2p", "avg_quality": 0.9}))
    assert "hex8_2p" not in orch._deprioritized_configs


def test_singleton_lock_present_and_reset_clears_instance():
    assert hasattr(so_mod, "_sync_orchestrator_lock")
    reset_sync_orchestrator()
    try:
        o1 = get_sync_orchestrator()
        o2 = get_sync_orchestrator()
        assert o1 is o2
    finally:
        reset_sync_orchestrator()
