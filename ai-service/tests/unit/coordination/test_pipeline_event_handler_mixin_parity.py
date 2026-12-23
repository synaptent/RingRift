"""Parity and correctness regression tests for app.coordination.pipeline_event_handler_mixin."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.data_pipeline_orchestrator import PipelineStage
from app.coordination.pipeline_event_handler_mixin import PipelineEventHandlerMixin


class _Harness(PipelineEventHandlerMixin):
    """Minimal concrete host for PipelineEventHandlerMixin parity tests."""

    def __init__(self) -> None:
        self._current_stage = PipelineStage.IDLE
        self._current_iteration = 1
        self.auto_trigger = True
        self.auto_trigger_sync = True
        self.auto_trigger_export = True
        self._paused = False
        self._pause_reason: str | None = None
        self._backpressure_active = False
        self._resource_constraints: dict[str, Any] = {}
        self._stage_metadata: dict[str, Any] = {}
        self._quality_distribution: dict[str, Any] = {}
        self._last_quality_update = 0.0
        self._cache_invalidation_count = 0
        self._pending_cache_refresh = False
        self._active_optimization: str | None = None
        self._optimization_run_id: str | None = None
        self._optimization_start_time = 0.0
        self._stats: dict[str, int] = {"total_games": 0}
        self.circuit_breaker: Any = None
        self.last_training_result: Any = None
        self.orphan_sync_calls: list[tuple[Any, Any, Any]] = []
        self.export_calls: list[int] = []
        self.pause_calls: list[str] = []

    def _should_process_stage_data_event(self, event_name: str) -> bool:
        return True

    def _current_iteration_for_data_event(self) -> int:
        return self._current_iteration

    async def _on_training_complete(self, result: Any) -> None:
        self.last_training_result = result

    async def _trigger_orphan_recovery_sync(
        self, source_node: Any, config_key: Any, orphan_count: Any
    ) -> None:
        self.orphan_sync_calls.append((source_node, config_key, orphan_count))

    async def _pause_pipeline(self, reason: str) -> None:
        self._paused = True
        self._pause_reason = reason
        self.pause_calls.append(reason)

    async def _resume_pipeline(self) -> None:
        self._paused = False
        self._pause_reason = None

    def _has_critical_constraints(self) -> bool:
        return any(
            str(c.get("severity", "")).lower() == "critical"
            for c in self._resource_constraints.values()
        )

    def _transition_to(
        self, stage: PipelineStage, iteration: int, success: bool = True, metadata: dict | None = None
    ) -> None:
        self._current_stage = stage
        self._current_iteration = iteration

    async def _auto_trigger_export(self, iteration: int) -> None:
        self.export_calls.append(iteration)


@pytest.mark.asyncio
async def test_on_data_training_completed_preserves_zero_losses() -> None:
    """final_train_loss=0.0 and final_val_loss=0.0 must be preserved, not dropped by `or`."""
    h = _Harness()
    event = SimpleNamespace(
        payload={
            "config_key": "hex8_2p",
            "final_train_loss": 0.0,
            "train_loss": 0.9,
            "final_val_loss": 0.0,
            "best_val_loss": 0.8,
        }
    )
    await h._on_data_training_completed(event)
    assert h.last_training_result.train_loss == 0.0
    assert h.last_training_result.val_loss == 0.0


@pytest.mark.asyncio
async def test_orphan_handlers_ignore_negative_and_none_counts() -> None:
    """Negative or None orphan/registered counts must not corrupt _orphan_games_pending or crash."""
    h = _Harness()
    h._orphan_games_pending = 20

    await h._on_orphan_games_detected(SimpleNamespace(payload={"orphan_count": -10, "config_key": "hex8_2p"}))
    await h._on_orphan_games_detected(SimpleNamespace(payload={"orphan_count": None, "config_key": "hex8_2p"}))
    assert h._orphan_games_pending == 20
    assert h.orphan_sync_calls == []

    with patch("app.coordination.pipeline_event_handler_mixin.safe_emit_event") as mock_emit:
        await h._on_orphan_games_registered(SimpleNamespace(payload={"registered_count": -5, "config_key": "hex8_2p"}))
        await h._on_orphan_games_registered(SimpleNamespace(payload={"registered_count": None, "config_key": "hex8_2p"}))
    assert h._orphan_games_pending == 20
    mock_emit.assert_not_called()


@pytest.mark.asyncio
async def test_orphan_and_consolidation_parse_board_and_players_from_config_key() -> None:
    """When only config_key='square8_4p' is provided, emitted new_games_available must derive
    board_type='square8' and num_players=4 instead of None/'unknown'/2, and empty payloads
    must not add 'None_Nonep' to _consolidations_in_progress.
    """
    h = _Harness()
    emitted: list[dict] = []

    def capture(event_type: str, payload: dict, **kwargs):
        emitted.append(payload)

    with patch("app.coordination.pipeline_event_handler_mixin.safe_emit_event", side_effect=capture):
        await h._on_orphan_games_registered(
            SimpleNamespace(payload={"registered_count": 12, "config_key": "square8_4p"})
        )
        await h._on_consolidation_started(SimpleNamespace(payload={}))
        await h._on_consolidation_complete(
            SimpleNamespace(payload={"config_key": "hex8_3p", "games_consolidated": 30})
        )

    assert emitted[0]["board_type"] == "square8"
    assert emitted[0]["num_players"] == 4
    assert emitted[1]["board_type"] == "hex8"
    assert emitted[1]["num_players"] == 3
    assert not getattr(h, "_consolidations_in_progress", set())


@pytest.mark.asyncio
async def test_quality_score_updated_ignores_nan_and_none_scores() -> None:
    """NaN/Inf/None quality scores must be ignored so they cannot poison the 10-game rolling average."""
    h = _Harness()
    for _ in range(9):
        await h._on_quality_score_updated(SimpleNamespace(payload={"quality_score": 0.1, "config_key": "hex8_2p"}))

    # Inject corrupt NaN and None scores
    await h._on_quality_score_updated(SimpleNamespace(payload={"quality_score": float("nan"), "config_key": "hex8_2p"}))
    await h._on_quality_score_updated(SimpleNamespace(payload={"quality_score": None, "config_key": "hex8_2p"}))
    await h._on_quality_score_updated(SimpleNamespace(payload={"quality_score": 0.1, "config_key": "hex8_2p"}))

    assert len(h._recent_quality_scores) == 10
    assert all(s == 0.1 for s in h._recent_quality_scores)


@pytest.mark.asyncio
async def test_handlers_accept_dict_events_and_null_payloads_safely() -> None:
    """Handlers previously accessing event.payload directly must accept raw dict events and
    event.payload=None without crashing with AttributeError/TypeError.
    """
    h = _Harness()

    # Raw dict events (as some event routers pass)
    await h._on_quality_distribution_changed({"distribution": {"high": 0.8, "low": 0.1}})
    assert h._quality_distribution == {"high": 0.8, "low": 0.1}

    await h._on_quality_distribution_changed(SimpleNamespace(payload={"distribution": None}))
    await h._on_cache_invalidated({"invalidation_type": "model", "count": 3, "target_id": "m1"})
    assert h._cache_invalidation_count == 3

    await h._on_optimization_triggered({"event_type": "cmaes_triggered", "run_id": "r1"})
    assert h._active_optimization == "cmaes"

    await h._on_backpressure_activated({"source": "queue", "level": "low"})
    assert h._backpressure_active is True
    await h._on_backpressure_released({"source": "queue"})
    assert h._backpressure_active is False


@pytest.mark.asyncio
async def test_on_sync_checksum_failed_handles_none_checksums_and_source_path() -> None:
    """_on_sync_checksum_failed must not crash on expected_checksum=None / actual_checksum=None."""
    h = _Harness()
    event = SimpleNamespace(
        payload={
            "source_path": "/data/games/hex8_2p.db",
            "expected_checksum": None,
            "actual_checksum": None,
            "target_node": "gpu-1",
        }
    )
    with patch("app.coordination.pipeline_event_handler_mixin.logger") as mock_logger:
        await h._on_sync_checksum_failed(event)

    assert mock_logger.warning.called
    logged = str(mock_logger.warning.call_args[0][0])
    assert "/data/games/hex8_2p.db" in logged


@pytest.mark.asyncio
async def test_on_s3_backup_completed_handles_none_fields_and_negative_count() -> None:
    """_on_s3_backup_completed must not crash when uploaded_count, duration_seconds, or promotions is None."""
    h = _Harness()
    await h._on_s3_backup_completed(
        SimpleNamespace(
            payload={
                "uploaded_count": None,
                "bucket": "b1",
                "duration_seconds": None,
                "promotions": None,
            }
        )
    )
    await h._on_s3_backup_completed(
        SimpleNamespace(payload={"uploaded_count": -5, "bucket": "b1", "duration_seconds": 1.0})
    )
    assert h._s3_backup_stats["backups_completed"] == 2
    assert h._s3_backup_stats["files_backed_up"] == 0


@pytest.mark.asyncio
async def test_on_npz_combination_failed_handles_none_circuit_breaker_and_complete_none_samples() -> None:
    """_on_npz_combination_failed must not crash when self.circuit_breaker is None, and
    _on_npz_combination_complete must handle total_samples=None safely.
    """
    h = _Harness()
    h.circuit_breaker = None  # Explicit attribute set to None

    with patch("app.coordination.pipeline_event_handler_mixin.safe_emit_event") as mock_emit:
        await h._on_npz_combination_failed(SimpleNamespace(payload={"config_key": "hex8_2p", "error": "oom"}))
        await h._on_npz_combination_complete(
            SimpleNamespace(payload={"config_key": "hex8_2p", "output_path": "/tmp/a.npz", "total_samples": None})
        )

    # Only the failed fallback emits training_threshold_reached; total_samples=None does not crash or emit
    assert mock_emit.call_count == 1


@pytest.mark.asyncio
async def test_on_game_synced_respects_pause_and_handles_none_fields() -> None:
    """_on_game_synced must not crash on games_pushed=None / target_nodes=None and must NOT
    auto-trigger export while the pipeline is paused or when games_pushed <= 0.
    """
    h = _Harness()
    h._current_stage = PipelineStage.DATA_SYNC
    h._paused = True

    await h._on_game_synced(
        SimpleNamespace(payload={"node_id": "n1", "games_pushed": 50, "target_nodes": None})
    )
    assert h._games_synced_count == 50
    assert h.export_calls == [], "Must not auto-trigger export while pipeline is paused"

    h._paused = False
    await h._on_game_synced(
        SimpleNamespace(payload={"node_id": "n1", "games_pushed": None, "target_nodes": None})
    )
    assert h.export_calls == [], "Must not auto-trigger export when 0 games were pushed"


@pytest.mark.asyncio
async def test_on_training_threshold_reached_respects_pause_and_skips_empty_config() -> None:
    """_on_training_threshold_reached must not auto-trigger export while paused and must skip
    predictive sync when config_key is empty.
    """
    h = _Harness()
    h._current_stage = PipelineStage.IDLE
    h._paused = True

    with patch.object(h, "_trigger_predictive_sync_if_needed", new=AsyncMock()) as mock_pred:
        await h._on_training_threshold_reached(SimpleNamespace(payload={"config_key": "", "games": 100}))
        mock_pred.assert_not_awaited()

        await h._on_training_threshold_reached(SimpleNamespace(payload={"config_key": "hex8_2p", "games": 100}))
        assert h.export_calls == [], "Must not auto-trigger export while pipeline is paused"


@pytest.mark.asyncio
async def test_predict_training_node_and_predictive_sync_handle_none_and_object_jobs() -> None:
    """_predict_training_node must handle queue=None and object-based WorkItem jobs, and
    _trigger_predictive_sync_if_needed must handle get_sync_facade() returning None cleanly.
    """
    h = _Harness()

    # WorkItem object (attribute access instead of dict.get)
    job_obj = SimpleNamespace(target_node="gpu-node-7")
    fake_queue = MagicMock()
    fake_queue.get_pending_jobs.return_value = [job_obj]

    with patch("app.coordination.work_queue.get_work_queue", return_value=fake_queue):
        node = await h._predict_training_node("hex8_2p")
    assert node == "gpu-node-7"

    # get_work_queue() returning None must return None cleanly
    with patch("app.coordination.work_queue.get_work_queue", return_value=None):
        assert await h._predict_training_node("hex8_2p") is None

    # get_sync_facade() returning None must not raise AttributeError inside predictive sync
    with (
        patch.object(h, "_predict_training_node", new=AsyncMock(return_value="remote-gpu-9")),
        patch("app.coordination.sync_facade.get_sync_facade", return_value=None),
    ):
        await h._trigger_predictive_sync_if_needed("hex8_2p")


@pytest.mark.asyncio
async def test_new_games_and_cache_invalidated_reject_negative_and_fallback_none() -> None:
    """_on_new_games_available must fall through None keys to next alias and ignore negative counts;
    _on_cache_invalidated must ignore negative/None counts.
    """
    h = _Harness()
    await h._on_new_games_available(
        SimpleNamespace(payload={"config_key": "hex8_2p", "new_games": None, "count": 25})
    )
    await h._on_new_games_available(
        SimpleNamespace(payload={"config_key": "hex8_2p", "new_games": -10})
    )
    assert h._new_games_tracker["hex8_2p"] == 25
    assert h._stats["total_games"] == 25

    await h._on_cache_invalidated(SimpleNamespace(payload={"invalidation_type": "game", "count": -5}))
    await h._on_cache_invalidated(SimpleNamespace(payload={"invalidation_type": "game", "count": None}))
    assert h._cache_invalidation_count == 0


@pytest.mark.asyncio
async def test_severity_and_level_checks_are_case_insensitive() -> None:
    """Uppercase severity/level strings ('CRITICAL', 'HIGH', 'SEVERE') must still pause/flag."""
    h = _Harness()
    h._current_stage = PipelineStage.TRAINING

    await h._on_resource_constraint_detected(
        SimpleNamespace(payload={"resource_type": "disk", "severity": "CRITICAL", "current_value": 96, "threshold": 90})
    )
    assert h._paused is True

    h._paused = False
    h._pause_reason = None
    await h._on_backpressure_activated(SimpleNamespace(payload={"source": "sync", "level": "HIGH"}))
    assert h._paused is True

    await h._on_regression_detected(SimpleNamespace(payload={"config_key": "hex8_2p", "severity": "SEVERE"}))
    assert h._stage_metadata.get("regression_detected") is True


@pytest.mark.asyncio
async def test_promotion_candidates_and_new_databases_are_bounded_and_null_safe() -> None:
    """_promotion_candidates and _new_databases must be bounded (preventing unbounded memory growth)
    and tolerate win_rate_vs_heuristic=None.
    """
    h = _Harness()
    for i in range(600):
        await h._on_promotion_candidate(
            SimpleNamespace(payload={"model_id": f"m{i}", "win_rate_vs_heuristic": None if i == 0 else 0.6})
        )
        await h._on_database_created(
            SimpleNamespace(payload={"db_path": f"/data/g{i}.db", "board_type": "hex8", "num_players": 2})
        )

    assert len(h._promotion_candidates) <= 500
    assert len(h._new_databases) <= 500
    assert h._promotion_candidates[-1]["model_id"] == "m599"
    assert h._new_databases[-1]["db_path"] == "/data/g599.db"
