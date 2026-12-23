"""Parity & regression tests for TrainingCoordinator & TrainingCoordinatorDaemon hardening."""

from __future__ import annotations

import math
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.coordination import training_coordinator as tc_mod
from app.coordination.protocols import CoordinatorStatus
from app.coordination.training_coordinator import (
    TrainingCoordinator,
    TrainingCoordinatorDaemon,
    get_training_coordinator,
    training_slot,
    wire_training_events,
)


@pytest.fixture
def coordinator(tmp_path: Path):
    db_path = tmp_path / "training_coordinator.db"
    with (
        patch.object(TrainingCoordinator, "_get_db_path", return_value=db_path),
        patch.object(TrainingCoordinator, "_get_node_ip", return_value="127.0.0.1"),
    ):
        coord = TrainingCoordinator(use_nfs=False)
    try:
        yield coord
    finally:
        coord.close()


def test_resume_training_for_config_actually_resumes_paused_job_and_cluster_healthy_recovers(
    coordinator: TrainingCoordinator,
):
    """Paused jobs must actually be resumable via _resume_training_for_config and _on_cluster_healthy."""
    with patch("app.coordination.training_coordinator.DistributedLock") as mock_lock:
        mock_lock.return_value.acquire.return_value = True
        job_id = coordinator.start_training("square8", 2)
        assert job_id is not None

    assert coordinator._pause_training_for_config("square8_2p", reason="maintenance") is True
    assert coordinator.get_job("square8", 2) is None  # Paused, not running

    # Previously called get_job() (status='running' only), making resume 100% dead code!
    assert coordinator._resume_training_for_config("square8_2p") is True
    resumed_job = coordinator.get_job("square8", 2)
    assert resumed_job is not None
    assert resumed_job.job_id == job_id
    assert resumed_job.status == "running"


def test_wire_training_events_uses_valid_update_progress_and_complete_training_signatures(
    coordinator: TrainingCoordinator,
):
    """wire_training_events handlers must call real TrainingCoordinator signatures and preserve 0.0 loss."""
    with patch("app.coordination.training_coordinator.DistributedLock") as mock_lock:
        mock_lock.return_value.acquire.return_value = True
        job_id = coordinator.start_training("hex8", 2)
        assert job_id is not None

    subscribed: dict[object, object] = {}

    def fake_subscribe(event_type, handler):
        subscribed[event_type] = handler

    with (
        patch("app.coordination.training_coordinator.get_training_coordinator", return_value=coordinator),
        patch("app.coordination.event_router.subscribe", side_effect=fake_subscribe),
    ):
        wire_training_events()

    from app.coordination.event_router import DataEventType

    # TRAINING_PROGRESS must update epochs_completed and exact 0.0 loss without TypeError
    progress_handler = subscribed[DataEventType.TRAINING_PROGRESS]
    progress_handler({"job_id": job_id, "epoch": 7, "loss": 0.0, "val_loss": 0.99})
    job = coordinator.get_job("hex8", 2)
    assert job is not None
    assert job.epochs_completed == 7
    assert job.best_val_loss == 0.0

    # TRAINING_FAILED must mark job failed without TypeError on unexpected 'error' kwarg
    failed_handler = subscribed[DataEventType.TRAINING_FAILED]
    with patch.object(coordinator, "_emit_training_event"):
        failed_handler({"job_id": job_id, "error": "oom_killed"})
    assert coordinator.get_job("hex8", 2) is None
    history = coordinator.get_training_history(limit=1)
    assert history and history[0]["status"] == "failed"


def test_get_training_coordinator_calls_registry_register_not_protocol_register(tmp_path: Path):
    """get_training_coordinator must register with registry_register (orchestrator_registry), not protocols.register_coordinator."""
    old_coord = tc_mod._coordinator
    tc_mod._coordinator = None
    db_path = tmp_path / "singleton.db"
    mock_reg = MagicMock()
    try:
        with (
            patch.object(TrainingCoordinator, "_get_db_path", return_value=db_path),
            patch.object(TrainingCoordinator, "_get_node_ip", return_value="127.0.0.1"),
            patch.object(tc_mod, "HAS_COORDINATOR_REGISTRY", True),
            patch.object(tc_mod, "registry_register", mock_reg),
        ):
            coord = get_training_coordinator(use_nfs=False)
            try:
                # At least one registration call with name="training_coordinator" via registry_register
                matching = [
                    c for c in mock_reg.call_args_list
                    if c.kwargs.get("name") == "training_coordinator"
                ]
                assert len(matching) == 1
            finally:
                coord.close()
    finally:
        tc_mod._coordinator = old_coord


def test_daemon_health_check_uses_running_state_and_coordinator_status_enum(
    coordinator: TrainingCoordinator,
):
    """TrainingCoordinatorDaemon.health_check must report unhealthy when stopped and use CoordinatorStatus enum."""
    with patch(
        "app.coordination.training_coordinator.get_training_coordinator",
        return_value=coordinator,
    ):
        daemon = TrainingCoordinatorDaemon(use_nfs=False)

    daemon._running = False
    res_stopped = daemon.health_check()
    assert res_stopped.healthy is False
    assert isinstance(res_stopped.status, CoordinatorStatus)

    daemon._running = True
    res_running = daemon.health_check()
    assert res_running.healthy is True
    assert res_running.status == CoordinatorStatus.RUNNING


@pytest.mark.asyncio
async def test_daemon_on_quality_updated_handles_none_and_nan_quality_score(
    coordinator: TrainingCoordinator,
):
    """QUALITY_SCORE_UPDATED with quality_score=None or NaN must not crash or falsely unblock."""
    with patch(
        "app.coordination.training_coordinator.get_training_coordinator",
        return_value=coordinator,
    ):
        daemon = TrainingCoordinatorDaemon(use_nfs=False)

    daemon._quality_blocked_configs.add("hex8_2p")
    await daemon._on_quality_updated({"config_key": "hex8_2p", "quality_score": None})
    await daemon._on_quality_updated({"config_key": "hex8_2p", "quality_score": float("nan")})
    assert daemon.is_quality_blocked("hex8_2p") is True

    await daemon._on_quality_updated({"config_key": "hex8_2p", "quality_score": 0.85})
    assert daemon.is_quality_blocked("hex8_2p") is False


def test_capacity_and_node_unhealthy_guard_none_nan_and_accept_dict_events(
    coordinator: TrainingCoordinator,
):
    """_on_capacity_changed and _on_node_unhealthy must ignore NaN/None and accept raw dict events."""
    coordinator._cluster_capacity = 0.6
    coordinator._on_capacity_changed({"capacity": float("nan")})
    assert coordinator._cluster_capacity == 0.6
    coordinator._on_capacity_changed(SimpleNamespace(payload={"capacity": None}))
    assert coordinator._cluster_capacity == 0.6
    coordinator._on_capacity_changed({"capacity": 0.4})
    assert coordinator._cluster_capacity == 0.4

    coordinator._on_node_unhealthy({"node_id": "n1", "total_nodes": None, "healthy_nodes": None})
    assert coordinator._cluster_capacity == 0.4
    coordinator._on_node_unhealthy({"node_id": "n2", "total_nodes": 10, "healthy_nodes": 5})
    assert coordinator._cluster_capacity == 0.5


def test_regression_handlers_handle_uppercase_severity_none_numbers_and_empty_model_id(
    coordinator: TrainingCoordinator,
):
    """Uppercase SEVERE/CRITICAL severity must pause/rollback, None Elo fields must not crash, empty model_id skips rollback."""
    with (
        patch.object(coordinator, "_pause_training_for_config") as mock_pause,
        patch.object(coordinator, "_trigger_model_rollback") as mock_rollback,
    ):
        coordinator._on_regression_detected(
            {
                "config_key": "hex8_2p",
                "model_id": "cand_hex8_2p",
                "severity": "CRITICAL",
                "elo_drop": None,
                "current_elo": None,
                "previous_elo": None,
            }
        )
        mock_pause.assert_called_once()
        mock_rollback.assert_called_once()

    with (
        patch.object(coordinator, "_pause_training_for_config"),
        patch.object(coordinator, "_trigger_model_rollback") as mock_rollback2,
        patch.object(coordinator, "_emit_via_router"),
    ):
        coordinator._on_regression_critical(
            {"config_key": "hex8_2p", "model_id": "", "elo_drop": None}
        )
        mock_rollback2.assert_not_called()

    with (
        patch.object(coordinator, "_resume_training_for_config") as mock_resume,
        patch.object(coordinator, "_emit_via_router"),
    ):
        coordinator._on_regression_cleared({"config_key": "hex8_2p", "elo_recovered": None})
        mock_resume.assert_called_once_with("hex8_2p")


def test_quality_sync_and_promotion_handlers_survive_none_fields_and_dict_events(
    coordinator: TrainingCoordinator,
):
    """Quality/sync/promotion handlers must accept dict events and survive None/NaN numeric fields."""
    with patch.object(coordinator, "_emit_training_event"):
        coordinator._on_low_quality_warning(
            {"config_key": "hex8_2p", "quality_score": None, "threshold": None}
        )
    with (
        patch.object(coordinator, "_pause_training_for_config", return_value=False),
        patch.object(coordinator, "_emit_via_router"),
        patch.object(coordinator, "_emit_selfplay_acceleration_for_quality"),
    ):
        coordinator._on_training_blocked_by_quality(
            {"config_key": "hex8_2p", "quality_score": None}
        )
    coordinator._on_data_sync_completed(
        {"sync_type": "selfplay", "config_key": "hex8_2p", "duration_seconds": None}
    )
    assert coordinator._pending_training_trigger is True
    coordinator._on_model_promoted(
        {"config_key": "hex8_2p", "model_id": "m1", "elo_gain": None}
    )


def test_rollback_and_promotion_rolled_back_accept_dict_events(
    coordinator: TrainingCoordinator,
):
    """_on_training_rollback_needed and _on_promotion_rolled_back must handle dict events, not only objects with .payload."""
    with patch.object(coordinator, "_pause_training_for_config", return_value=True) as mock_pause, \
         patch.object(coordinator, "_emit_via_router"):
        coordinator._on_promotion_rolled_back(
            {"config_key": "square8_2p", "model_id": "m1", "from_version": "2", "to_version": "1"}
        )
        mock_pause.assert_called_once()

    fake_mgr = MagicMock()
    fake_mgr.rollback.return_value = SimpleNamespace(success=True, rolled_back_to="v1", error=None)
    with (
        patch.object(coordinator, "_pause_training_for_config", return_value=True),
        patch.object(coordinator, "_emit_via_router"),
        patch("app.training.rollback_manager.get_rollback_manager", return_value=fake_mgr),
    ):
        coordinator._on_training_rollback_needed(
            {"model_id": "m1", "config_key": "square8_2p", "reason": "regression"}
        )
        fake_mgr.rollback.assert_called_once()


def test_training_slot_handles_zero_timeout_and_releases_on_base_exception(
    coordinator: TrainingCoordinator,
):
    """training_slot(timeout=0) must attempt acquisition once, and BaseException must still release the slot."""
    with (
        patch("app.coordination.training_coordinator.get_training_coordinator", return_value=coordinator),
        patch("app.coordination.training_coordinator.DistributedLock") as mock_lock,
        patch.object(coordinator, "_emit_training_event"),
    ):
        mock_lock.return_value.acquire.return_value = True

        # timeout=0 must still try once and acquire when free
        with training_slot("square8", 2, timeout=0) as job_id:
            assert job_id is not None

        assert coordinator.can_start_training("square8", 2) is True

        # KeyboardInterrupt (BaseException, not Exception) must release slot as failed
        with pytest.raises(KeyboardInterrupt), training_slot("square8", 2, timeout=5) as job_id2:
            assert job_id2 is not None
            raise KeyboardInterrupt("stop")

        assert coordinator.get_job("square8", 2) is None
        assert coordinator.can_start_training("square8", 2) is True


def test_get_node_ip_falls_back_when_tailscale_returns_empty_and_takes_first_line(
    coordinator: TrainingCoordinator,
):
    """Empty tailscale stdout must fall back to hostname/127.0.0.1; multi-line output returns first IP."""
    empty_proc = subprocess.CompletedProcess(["tailscale", "ip", "-4"], 0, stdout="   \n", stderr="")
    with (
        patch("subprocess.run", return_value=empty_proc),
        patch("socket.gethostbyname", return_value="10.0.0.5"),
    ):
        assert coordinator._get_node_ip() == "10.0.0.5"

    multi_proc = subprocess.CompletedProcess(
        ["tailscale", "ip", "-4"], 0, stdout="100.64.0.1\n100.64.0.2\n", stderr=""
    )
    with patch("subprocess.run", return_value=multi_proc):
        assert coordinator._get_node_ip() == "100.64.0.1"


def test_uptime_seconds_clamps_backward_clock_skew_and_reset_helper_exists(
    coordinator: TrainingCoordinator,
):
    """uptime_seconds must not be negative under backward NTP skew, and reset_training_coordinator must exist."""
    coordinator._start_time = time.time() + 3600.0
    assert coordinator.uptime_seconds >= 0.0
    assert math.isfinite(coordinator.uptime_seconds)
    assert hasattr(tc_mod, "reset_training_coordinator")
