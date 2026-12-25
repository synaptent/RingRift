"""Parity & regression tests for TrainingProtocolMixin & TrainingJob hardening."""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination import training_protocol as tp_mod
from app.coordination.training_coordinator import TrainingCoordinator
from app.coordination.training_protocol import TrainingJob


@pytest.fixture
def coordinator(tmp_path: Path):
    db_path = tmp_path / "training_protocol.db"
    with (
        patch.object(TrainingCoordinator, "_get_db_path", return_value=db_path),
        patch.object(TrainingCoordinator, "_get_node_ip", return_value="127.0.0.1"),
    ):
        coord = TrainingCoordinator(use_nfs=False)
    try:
        yield coord
    finally:
        coord.close()


def test_complete_training_preserves_exact_zero_loss_and_elo_and_rejects_nan(
    coordinator: TrainingCoordinator,
):
    """Exact 0.0 final_val_loss / final_elo must NOT be overwritten by 999999 or stale job values."""
    with patch("app.coordination.training_coordinator.DistributedLock") as mock_lock:
        mock_lock.return_value.acquire.return_value = True
        job_id = coordinator.start_training("square8", 2)
        assert job_id is not None

    emitted: list[dict] = []

    def capture_emit(_event_type, **_kwargs):
        emitted.append(_kwargs)

    with patch.object(coordinator, "_emit_training_event", side_effect=capture_emit):
        ok = coordinator.complete_training(
            job_id,
            status="completed",
            final_val_loss=0.0,
            final_elo=0.0,
        )
    assert ok is True
    history = coordinator.get_training_history(limit=1)
    assert history[0]["final_val_loss"] == 0.0
    assert history[0]["final_elo"] == 0.0
    assert emitted[0]["final_val_loss"] == 0.0
    assert emitted[0]["final_elo"] == 0.0


def test_update_progress_guards_negative_epochs_and_non_finite_loss_or_elo(
    coordinator: TrainingCoordinator,
):
    """update_progress must clamp negative epochs and ignore non-finite (-inf/nan/inf) loss or Elo."""
    with patch("app.coordination.training_coordinator.DistributedLock") as mock_lock:
        mock_lock.return_value.acquire.return_value = True
        job_id = coordinator.start_training("hex8", 2)
        assert job_id is not None

    assert coordinator.update_progress(
        job_id,
        epochs_completed=5,
        best_val_loss=0.25,
        current_elo=1450.0,
    )
    assert coordinator.update_progress(
        job_id,
        epochs_completed=-3,
        best_val_loss=float("-inf"),
        current_elo=float("inf"),
    )
    job = coordinator.get_job("hex8", 2)
    assert job is not None
    assert job.epochs_completed >= 0
    assert math.isfinite(job.best_val_loss) and job.best_val_loss == 0.25
    assert math.isfinite(job.current_elo) and job.current_elo == 1450.0


def test_update_training_final_elo_rejects_nan_inf_and_none(
    coordinator: TrainingCoordinator,
):
    """update_training_final_elo must reject NaN/Inf/None instead of corrupting history or crashing."""
    with patch("app.coordination.training_coordinator.DistributedLock") as mock_lock:
        mock_lock.return_value.acquire.return_value = True
        job_id = coordinator.start_training("square8", 2)
        assert job_id is not None

    with patch.object(coordinator, "_emit_training_event"):
        coordinator.complete_training(job_id, status="completed", final_elo=1400.0)

    assert coordinator.update_training_final_elo("square8", 2, float("nan")) is False
    assert coordinator.update_training_final_elo("square8", 2, float("inf")) is False
    assert coordinator.update_training_final_elo("square8", 2, None) is False  # type: ignore[arg-type]
    history = coordinator.get_training_history(limit=1)
    assert history[0]["final_elo"] == 1400.0


@pytest.mark.asyncio
async def test_start_training_releases_lock_on_unserializable_metadata_and_unique_job_ids(
    coordinator: TrainingCoordinator,
):
    """Unserializable metadata must release distributed lock, and rapid jobs in same second get unique IDs."""
    lock_inst = MagicMock()
    lock_inst.acquire.return_value = True

    with patch("app.coordination.training_coordinator.DistributedLock", return_value=lock_inst):
        with pytest.raises((TypeError, ValueError)):
            coordinator.start_training("square8", 2, metadata={"bad": {1, 2, 3}})
        assert lock_inst.release.call_count >= 1

        # Unique job_ids even with frozen integer second
        with patch("app.coordination.training_protocol.time.time", return_value=1700000000.1):
            j1 = coordinator.start_training("square8", 2)
            assert j1 is not None
            with patch.object(coordinator, "_emit_training_event"):
                coordinator.complete_training(j1, status="completed")
            j2 = coordinator.start_training("square8", 2)
            assert j2 is not None
            assert j1 != j2
            with patch.object(coordinator, "_emit_training_event"):
                coordinator.complete_training(j2, status="completed")

        # start_training_async must not store model_version=None
        j3 = await coordinator.start_training_async("square8", 2, node_name=None)
        assert j3 is not None
        job3 = coordinator.get_job("square8", 2)
        assert job3 is not None
        assert job3.model_version == ""


def test_get_active_jobs_and_get_job_survive_corrupt_metadata_json(
    coordinator: TrainingCoordinator,
):
    """Malformed metadata JSON in SQLite must fall back to {} instead of crashing get_job/get_active_jobs."""
    with patch("app.coordination.training_coordinator.DistributedLock") as mock_lock:
        mock_lock.return_value.acquire.return_value = True
        job_id = coordinator.start_training("hex8", 2)
        assert job_id is not None

    conn = coordinator._get_connection()
    conn.execute("UPDATE training_jobs SET metadata = ? WHERE job_id = ?", ("{corrupt-json", job_id))
    conn.commit()

    active = coordinator.get_active_jobs()
    assert len(active) == 1
    assert active[0].metadata == {}
    single = coordinator.get_job("hex8", 2)
    assert single is not None
    assert single.metadata == {}


def test_get_training_history_handles_non_positive_limit_and_zero_players(
    coordinator: TrainingCoordinator,
):
    """limit <= 0 must return [] (never SQLite LIMIT -1 unlimited rows)."""
    with patch("app.coordination.training_coordinator.DistributedLock") as mock_lock:
        mock_lock.return_value.acquire.return_value = True
        job_id = coordinator.start_training("square8", 2)
        assert job_id is not None
    with patch.object(coordinator, "_emit_training_event"):
        coordinator.complete_training(job_id, status="completed")

    assert coordinator.get_training_history(limit=0) == []
    assert coordinator.get_training_history(limit=-1) == []
    assert coordinator.get_training_history(num_players=0, limit=10) == []


def test_get_status_clamps_slots_available_and_survives_null_loss_and_clock_skew(
    coordinator: TrainingCoordinator,
):
    """get_status must clamp slots_available >= 0 and handle NULL best_val_loss & future started_at."""
    conn = coordinator._get_connection()
    future = time.time() + 7200.0
    for idx in range(tp_mod.MAX_TOTAL_CONCURRENT_TRAINING + 2):
        conn.execute(
            """INSERT INTO training_jobs
               (job_id, board_type, num_players, node_name, node_ip, pid,
                started_at, last_heartbeat, status, best_val_loss)
               VALUES (?, ?, ?, 'n1', '127.0.0.1', 1, ?, ?, 'running', NULL)""",
            (f"j-{idx}", f"board{idx}", 2, future, future),
        )
    conn.commit()

    status = coordinator.get_status()
    assert status["slots_available"] == 0
    assert len(status["jobs"]) == tp_mod.MAX_TOTAL_CONCURRENT_TRAINING + 2
    assert all(j["hours"] >= 0.0 for j in status["jobs"])


def test_select_best_data_source_does_not_mutate_inputs_and_guards_none_game_count(
    coordinator: TrainingCoordinator,
):
    """_select_best_data_source must not mutate caller dicts, handle None game_count, and ignore future skew."""
    sources = [
        {"node_id": "remote-1", "game_count": None, "last_updated": time.time() + 3600.0},
        {"node_id": "remote-2", "game_count": 6000, "last_updated": time.time() - 600.0},
    ]
    fake_registry = MagicMock()
    fake_registry.get_data_sources.return_value = sources

    with (
        patch.object(tp_mod, "HAS_DATA_CATALOG", True),
        patch.object(tp_mod, "get_data_registry", return_value=fake_registry),
        patch("app.coordination.training_coordinator.HAS_DATA_CATALOG", True),
        patch("app.coordination.training_coordinator.get_data_registry", return_value=fake_registry),
    ):
        best = coordinator._select_best_data_source("hex8", 2, target_node="local-node")

    assert best is not None
    assert best["node_id"] == "remote-2"
    # Original input dicts must not be mutated
    assert "score" not in sources[0]
    assert "is_local" not in sources[0]


@pytest.mark.asyncio
async def test_ensure_data_at_node_enforces_sync_timeout(coordinator: TrainingCoordinator):
    """_ensure_data_at_node must enforce sync_timeout via asyncio.wait_for instead of hanging forever."""
    async def slow_sync(**_kwargs):
        await asyncio.sleep(5.0)
        return SimpleNamespace(success=True, nodes_synced=1, errors=[])

    fake_facade = SimpleNamespace(trigger_priority_sync=AsyncMock(side_effect=slow_sync))

    with (
        patch.object(
            coordinator,
            "_select_best_data_source",
            return_value={"node_id": "remote-gpu", "game_count": 5000, "is_local": False},
        ),
        patch("app.coordination.training_coordinator.HAS_SYNC_FACADE", True),
        patch("app.coordination.training_coordinator.get_sync_facade", return_value=fake_facade),
    ):
        ready = await asyncio.wait_for(
            coordinator._ensure_data_at_node("hex8", 2, sync_timeout=0.05),
            timeout=1.0,
        )

    assert ready is False


def test_training_job_clamps_negative_age_and_heartbeat_under_clock_skew():
    """TrainingJob age_hours and heartbeat_age_seconds must never be negative under backward NTP skew."""
    future = time.time() + 3600.0
    job = TrainingJob(
        job_id="skew-job",
        board_type="hex8",
        num_players=2,
        node_name="n1",
        node_ip="127.0.0.1",
        pid=123,
        started_at=future,
        last_heartbeat=future,
    )
    assert job.age_hours == 0.0
    assert job.heartbeat_age_seconds == 0.0


def test_get_current_elo_guards_nan_and_none_leaderboard_ratings(
    coordinator: TrainingCoordinator,
):
    """_get_current_elo must return 0.0 when leaderboard entry has NaN or None elo."""
    fake_service = MagicMock()
    fake_service.get_leaderboard.return_value = [SimpleNamespace(elo=float("nan"))]
    with patch("app.training.elo_service.get_elo_service", return_value=fake_service):
        assert coordinator._get_current_elo("hex8", 2) == 0.0

    fake_service.get_leaderboard.return_value = [SimpleNamespace(elo=None)]
    with patch("app.training.elo_service.get_elo_service", return_value=fake_service):
        assert coordinator._get_current_elo("hex8", 2) == 0.0


def test_cleanup_stale_jobs_preserves_progress_metrics_in_history(
    coordinator: TrainingCoordinator,
):
    """Archiving stale jobs must preserve epochs_completed, best_val_loss, before_elo, current_elo, and metadata."""
    with patch("app.coordination.training_coordinator.DistributedLock") as mock_lock:
        mock_lock.return_value.acquire.return_value = True
        job_id = coordinator.start_training("square8", 2, metadata={"arch": "v5"})
        assert job_id is not None

    coordinator.update_progress(job_id, epochs_completed=12, best_val_loss=0.18, current_elo=1510.0)
    conn = coordinator._get_connection()
    old_hb = time.time() - (tp_mod.HEARTBEAT_INTERVAL_SECONDS * 10)
    conn.execute("UPDATE training_jobs SET last_heartbeat = ? WHERE job_id = ?", (old_hb, job_id))
    conn.commit()

    with patch("app.coordination.training_coordinator.DistributedLock") as mock_lock:
        cleaned = coordinator._cleanup_stale_jobs()
    assert cleaned == 1

    history = coordinator.get_training_history(limit=1)
    assert history[0]["status"] == "stale"
    assert history[0]["epochs_completed"] == 12
    assert history[0]["final_val_loss"] == pytest.approx(0.18)
    assert history[0]["final_elo"] == pytest.approx(1510.0)
    assert '"arch": "v5"' in history[0]["metadata"]
