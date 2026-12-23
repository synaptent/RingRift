"""Regression & parity tests for app.coordination.pipeline_stages.PipelineStagesMixin.

Covers retry-task cancellation race in _pending_retries, empty/NaN NPZ
quality gate bypass, SQLite FD leak & coverage clamping in orphan quality
checks, malformed env-var resilience, prefixed DB config-key extraction,
NaN _last_quality_score crash in _trigger_data_regeneration, clock-skew
transition/pause handling & max_history=0 trim bug, None/NaN event payload
guards, _emit_priority_sync_request error handling, and NaN cluster resource
metrics.
"""

from __future__ import annotations

import asyncio
import math
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from app.coordination.pipeline_shared import IterationRecord, PipelineStage
from app.coordination.pipeline_stages import PipelineStagesMixin


class _Harness(PipelineStagesMixin):
    """Minimal concrete host for PipelineStagesMixin unit tests."""

    def __init__(self) -> None:
        self._current_stage = PipelineStage.IDLE
        self._current_iteration = 0
        self._stage_start_times: dict[PipelineStage, float] = {}
        self._stage_durations: dict[PipelineStage, list[float]] = {}
        self._transitions: list = []
        self._iteration_records: dict[int, IterationRecord] = {}
        self._stage_callbacks: dict[PipelineStage, list] = {}
        self._last_transition_time = 0.0
        self.max_history = 10
        self.quality_gate_threshold = 0.6
        self.quality_gate_min_high_quality_pct = 0.3
        self._last_quality_score = 0.5
        self._quality_check_history: list[float] = []
        self._paused = False
        self._pause_reason: str | None = None
        self._pause_time = 0.0
        self._backpressure_active = False
        self._circuit_breaker = None
        self._cluster_monitor = None
        self._cluster_monitor_last_check = 0.0
        self._cluster_monitor_ttl = 60.0
        self._last_constraint_emit: dict[str, float] = {}
        self._resource_constraints: dict[str, dict] = {}
        self._active_optimization: str | None = None
        self._optimization_run_id: str | None = None
        self._optimization_start_time = 0.0
        self._quality_distribution: dict[str, float] = {}
        self._pending_cache_refresh = False
        self._stage_retry_counts: dict[tuple[str, str], int] = {}
        self._pending_retries: dict[tuple[str, str], asyncio.Task] = {}
        self._events_processed = 0
        self._errors: list[str] = []

    def _get_board_config(self) -> tuple[str, int]:
        return ("hex8", 2)

    def _record_event_processed(self) -> None:
        self._events_processed += 1

    def _record_error(self, msg: str) -> None:
        self._errors.append(msg)

    async def _trigger_training(self, _board: str, _players: int) -> None:
        return None


@pytest.mark.asyncio
async def test_cancelled_old_retry_task_does_not_pop_new_pending_retry() -> None:
    """Cancelling retry task 1 when scheduling task 2 must not cause task 1's finally to delete task 2."""
    h = _Harness()
    key = (PipelineStage.TRAINING.value, "hex8_2p")

    with patch("app.coordination.pipeline_stages.STAGE_RETRY_DELAY_SECONDS", 10.0):
        assert await h.handle_stage_failure(PipelineStage.TRAINING, "hex8_2p", "err1") is True
        task1 = h._pending_retries[key]
        await asyncio.sleep(0)  # Let task1 enter its try/sleep block before cancellation
        # Second failure cancels task1 and stores task2
        assert await h.handle_stage_failure(PipelineStage.TRAINING, "hex8_2p", "err2") is True
        task2 = h._pending_retries[key]
        assert task2 is not task1

        # Let task1 finish unwinding its CancelledError finally block
        await asyncio.gather(task1, return_exceptions=True)

        # task2 MUST still be tracked in _pending_retries!
        assert h._pending_retries.get(key) is task2

        task2.cancel()
        await asyncio.gather(task2, return_exceptions=True)


@pytest.mark.asyncio
async def test_quality_gate_rejects_empty_and_nan_quality_scores(tmp_path: Path) -> None:
    """Empty or NaN quality_scores NPZ must fail the quality gate instead of bypassing it."""
    h = _Harness()

    empty_npz = tmp_path / "empty_scores.npz"
    np.savez(empty_npz, quality_scores=np.array([], dtype=np.float32))
    assert await h._check_training_data_quality(str(empty_npz), iteration=1) is False
    assert all(math.isfinite(x) for x in h._quality_check_history)

    nan_npz = tmp_path / "nan_scores.npz"
    np.savez(nan_npz, quality_scores=np.array([0.8, np.nan, 0.9], dtype=np.float32))
    assert await h._check_training_data_quality(str(nan_npz), iteration=2) is False
    assert all(math.isfinite(x) for x in h._quality_check_history)


@pytest.mark.asyncio
async def test_estimate_data_quality_handles_empty_policy_and_value_arrays(tmp_path: Path) -> None:
    """Empty policy/value arrays must not produce RuntimeWarnings or bogus 1.0 perfect scores."""
    h = _Harness()
    npz_path = tmp_path / "empty_pv.npz"
    np.savez(
        npz_path,
        policy=np.zeros((0, 4), dtype=np.float32),
        value=np.zeros((0,), dtype=np.float32),
    )
    with np.load(npz_path) as data:
        score = await h._estimate_data_quality(data, str(npz_path))
    assert math.isfinite(score)
    assert score <= 0.65  # Empty arrays must not receive a bogus 1.0 score from min(1.0, nan)


def test_check_orphan_game_quality_closes_conn_on_error_and_clamps_coverage(
    tmp_path: Path,
) -> None:
    """SQLite connection must close on query error, and orphaned move rows must not push score > 1.0."""
    h = _Harness()

    # 1. Connection closed on error (missing games table)
    bad_db = tmp_path / "bad.db"
    bad_db.write_bytes(b"")
    real_conn = sqlite3.connect(str(bad_db))
    close_spy = MagicMock(wraps=real_conn.close)

    class _TrackedConn:
        def cursor(self):
            return real_conn.cursor()

        def close(self):
            return close_spy()

    with patch("app.coordination.pipeline_stages.connect_safe", return_value=_TrackedConn()):
        res = h._check_orphan_game_quality(str(bad_db), "hex8_2p")
    assert close_spy.call_count == 1
    assert res["reason"].startswith("error_")

    # 2. Coverage clamped to <= 1.0 when moves table has extra orphaned game_ids
    good_db = tmp_path / "orphan_moves.db"
    conn = sqlite3.connect(str(good_db))
    conn.execute("CREATE TABLE games (game_id TEXT, winner INT)")
    conn.execute("CREATE TABLE moves (game_id TEXT, ply INT)")
    # 1 unfinished game (completion=0.0) with 0 moves, plus 50 stale game_ids in moves!
    conn.execute("INSERT INTO games VALUES ('g0', NULL)")
    for i in range(50):
        conn.execute("INSERT INTO moves VALUES (?, 1)", (f"stale_{i}",))
    conn.commit()
    conn.close()

    res2 = h._check_orphan_game_quality(str(good_db), "hex8_2p")
    assert 0.0 <= float(res2["score"]) <= 1.0


def test_extract_config_from_db_path_handles_prefixed_filenames() -> None:
    """Prefixed selfplay DB paths like selfplay_gumbel_hex8_2p.db must extract 'hex8_2p'."""
    h = _Harness()
    assert h._extract_config_from_db_path("/data/selfplay_hex8_2p.db") == "hex8_2p"
    assert h._extract_config_from_db_path("/data/selfplay_gumbel_hex8_2p.db") == "hex8_2p"
    assert h._extract_config_from_db_path("/data/merged_mcts_square19_4p.db") == "square19_4p"
    assert h._extract_config_from_db_path("/data/canonical_hexagonal_3p.db") == "hexagonal_3p"


@pytest.mark.asyncio
async def test_trigger_data_regeneration_survives_nan_last_quality_score() -> None:
    """NaN _last_quality_score must not crash int(200 * (1 - quality_score)) with ValueError."""
    h = _Harness()
    h._last_quality_score = math.nan
    published: list[dict] = []

    async def fake_publish(**kwargs) -> None:
        published.append(kwargs)

    with patch("app.coordination.event_router.publish", side_effect=fake_publish):
        await h._trigger_data_regeneration("hex8", 2, iteration=1)

    assert len(published) == 1
    assert 100 <= published[0]["payload"]["target_games"] <= 500
    assert math.isfinite(published[0]["payload"]["quality_score"])


def test_transition_to_handles_clock_skew_backwards_and_max_history_zero() -> None:
    """Backwards wall-clock jump must not permanently freeze transitions; max_history=0 must not keep all."""
    h = _Harness()
    h.max_history = 10
    # Simulate _last_transition_time stuck in the future due to NTP step backwards
    h._last_transition_time = time.time() + 3600.0
    h._stage_start_times[PipelineStage.IDLE] = time.time() + 100.0

    h._transition_to(PipelineStage.SELFPLAY, iteration=1)
    assert h._current_stage == PipelineStage.SELFPLAY
    assert len(h._transitions) == 1
    assert h._transitions[-1].duration_seconds >= 0.0

    # Now test max_history=0 trimming (Python list[-0:] previously kept everything!)
    h.max_history = 0
    h._last_transition_time = 0.0
    h._transition_to(PipelineStage.DATA_SYNC, iteration=1)
    assert len(h._transitions) == 0


@pytest.mark.asyncio
async def test_malformed_env_vars_do_not_crash_orphan_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-numeric RINGRIFT_ORPHAN_* env vars must fall back to defaults instead of crashing."""
    h = _Harness()
    monkeypatch.setenv("RINGRIFT_ORPHAN_RESYNC_THRESHOLD", "not-an-int")
    monkeypatch.setenv("RINGRIFT_ORPHAN_QUALITY_MIN", "bad-float")
    monkeypatch.setenv("RINGRIFT_ORPHAN_QUALITY_BOOST", "nan")

    with patch.object(h, "_emit_orphan_resync_trigger") as mock_resync:
        await h._on_orphan_games_detected(
            {"host": "n1", "orphan_count": 2, "orphan_paths": None, "total_games": 150}
        )
        assert mock_resync.call_count == 1

    # Missing file returns database_not_found cleanly despite bad env vars
    res = h._check_orphan_game_quality(str(tmp_path / "missing.db"), "hex8_2p")
    assert res["reason"] == "database_not_found"


@pytest.mark.asyncio
async def test_orphan_registered_handles_none_paths_without_error() -> None:
    """_on_orphan_games_registered must handle registered_paths=None gracefully."""
    h = _Harness()
    await h._on_orphan_games_registered(
        {"host": "n1", "registered_count": 0, "games_recovered": 0, "registered_paths": None}
    )
    assert h._errors == []
    assert h._events_processed == 1


def test_event_handlers_guard_none_and_nan_numeric_payload_fields() -> None:
    """None/NaN fields in regression, quality, partition, checksum, and data-stale events must not crash or poison."""
    h = _Harness()

    # 1. Regression with elo_loss=None and NaN
    h._on_regression_detected({"config_key": "hex8_2p", "elo_loss": None})
    assert h._errors == []
    h._on_regression_detected({"config_key": "hex8_2p", "elo_loss": math.nan})
    assert h._errors == []
    assert math.isfinite(h._last_regression["loss"])

    # 2. Quality score update with NaN must not poison _quality_distribution
    h._on_quality_score_updated({"config_key": "hex8_2p", "quality_score": math.nan})
    assert "hex8_2p" not in h._quality_distribution

    # 3. Partition healed with None fields
    h._on_partition_healed({"partitions_healed": None, "duration_ms": None})
    assert h._errors == []

    # 4. Sync checksum failed with None checksums
    h._on_sync_checksum_failed({"file_path": "/a.db", "expected_checksum": None, "actual_checksum": None})
    assert h._errors == []

    # 5. Data stale with None/NaN age
    with patch.object(h, "_emit_priority_sync_request"):
        h._on_data_stale({"config_key": "hex8_2p", "data_age_hours": None, "threshold_hours": None})
    assert h._errors == []


def test_emit_priority_sync_request_passes_source_and_catches_runtime_error() -> None:
    """_emit_priority_sync_request must pass source= and not crash _on_data_stale on RuntimeError."""
    h = _Harness()
    captured: list[tuple] = []

    def ok_publish(*args, **kwargs) -> None:
        captured.append((args, kwargs))

    with patch("app.coordination.event_router.publish_sync", side_effect=ok_publish):
        h._emit_priority_sync_request("hex8_2p", "stale_data")
    assert len(captured) == 1
    assert captured[0][1].get("source") == "data_pipeline_orchestrator"

    # RuntimeError from event router must be caught cleanly
    with patch("app.coordination.event_router.publish_sync", side_effect=RuntimeError("bus down")):
        h._on_data_stale({"config_key": "hex8_2p", "data_age_hours": 30.0})
    assert h._errors == []
    assert h._events_processed == 1


def test_cluster_resources_rejects_nan_telemetry_and_pause_duration_non_negative() -> None:
    """NaN disk metrics must not silently pass resource checks; pause duration must be >= 0."""
    h = _Harness()
    fake_monitor = MagicMock()
    fake_monitor.get_cluster_status.return_value = SimpleNamespace(
        avg_disk_usage=math.nan,
        total_disk_free_gb=math.nan,
        nodes_training=0,
        active_nodes=1,
    )
    h._cluster_monitor = fake_monitor
    h._cluster_monitor_last_check = time.time()

    with patch("app.coordination.cluster_status_monitor.ClusterMonitor", return_value=fake_monitor):
        assert h._check_cluster_resources() is False

    # Pause info with clock skew (future _pause_time) must clamp duration >= 0.0
    h._paused = True
    h._pause_reason = "disk"
    h._pause_time = time.time() + 120.0
    info = h.get_pause_info()
    assert info is not None
    assert info["duration_seconds"] >= 0.0
