"""Regression tests for task_lifecycle_integration.py and ebmo_online_learner.py parity/correctness."""

from __future__ import annotations

import math
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from app.ai.ebmo_online_learner import (
    EBMOOnlineAI,
    EBMOOnlineConfig,
    EBMOOnlineLearner,
)
from app.training.task_lifecycle_integration import (
    HeartbeatSender,
    TrainingTaskTracker,
    TrainingTaskType,
    reset_training_task_tracker,
    training_task_context,
)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from app.ai.ebmo_network import EBMOConfig, EBMONetwork


def _small_ebmo_network() -> EBMONetwork:
    cfg = EBMOConfig(
        board_size=8,
        num_input_channels=14,
        num_global_features=20,
        action_feature_dim=14,
        state_embed_dim=16,
        action_embed_dim=16,
        energy_hidden_dim=32,
        action_hidden_dim=16,
        num_residual_blocks=1,
        residual_filters=16,
    )
    return EBMONetwork(cfg)


# =============================================================================
# task_lifecycle_integration.py Regression Tests
# =============================================================================


class TestTaskLifecycleIntegrationParity:
    """Parity and correctness regressions for app.training.task_lifecycle_integration."""

    def teardown_method(self) -> None:
        reset_training_task_tracker()

    def test_heartbeat_sender_validates_interval_and_stops_immediately(self) -> None:
        """HeartbeatSender rejects non-positive/NaN interval and wakes up immediately on stop()."""
        tracker = MagicMock()
        with pytest.raises(ValueError, match="interval"):
            HeartbeatSender(task_id="t1", tracker=tracker, interval=0.0)

        with pytest.raises(ValueError, match="interval"):
            HeartbeatSender(task_id="t1", tracker=tracker, interval=float("nan"))

        sender = HeartbeatSender(task_id="t1", tracker=tracker, interval=60.0)
        sender.start()
        time.sleep(0.02)
        t0 = time.monotonic()
        sender.stop()
        elapsed = time.monotonic() - t0
        # Must not wait for the 60 s interval; generous bound so a busy machine does not fail it
        assert elapsed < 5.0

    def test_tracker_register_validates_empty_ids_interval_and_iteration(self) -> None:
        """Task registration methods must reject blank IDs, invalid intervals, and negative iteration."""
        tracker = TrainingTaskTracker(node_id="test-node")
        tracker._coordinator = MagicMock()

        with pytest.raises(ValueError, match="job_id"):
            tracker.register_job("", "hex8_2p", auto_heartbeat=False)

        with pytest.raises(ValueError, match="heartbeat_interval"):
            tracker.register_job("j1", "hex8_2p", auto_heartbeat=True, heartbeat_interval=0.0)

        with pytest.raises(ValueError, match="loader_id"):
            tracker.register_data_loader("   ", "hex8_2p")

        with pytest.raises(ValueError, match="eval_id"):
            tracker.register_evaluation("", "hex8_2p")

        with pytest.raises(ValueError, match="iteration"):
            tracker.register_selfplay("sp1", "hex8_2p", iteration=-1)

    def test_tracker_complete_isolates_event_emission_errors(self) -> None:
        """complete() must not crash if safe_emit_event raises RuntimeError."""
        tracker = TrainingTaskTracker(node_id="test-node")
        tracker._coordinator = MagicMock()
        info = tracker.register_job("job-err", "hex8_2p", auto_heartbeat=False)

        with patch(
            "app.coordination.event_emission_helpers.safe_emit_event",
            side_effect=RuntimeError("event bus offline"),
        ):
            tracker.complete(info.task_id, success=True, result={"loss": 0.1})

        assert tracker.get_task(info.task_id) is None

    def test_tracker_heartbeat_validates_step_and_filters_non_finite_metrics(self) -> None:
        """heartbeat() rejects negative step and drops NaN/Inf metric values."""
        tracker = TrainingTaskTracker(node_id="test-node")
        tracker._coordinator = MagicMock()
        tracker._coordinator.update_heartbeat.return_value = True
        info = tracker.register_job("job-hb", "hex8_2p", auto_heartbeat=False)

        with pytest.raises(ValueError, match="step"):
            tracker.heartbeat(info.task_id, step=-1)

        tracker.heartbeat(
            info.task_id,
            step=10,
            metrics={"loss": 0.25, "bad_nan": float("nan"), "bad_inf": float("inf")},
        )
        task = tracker.get_task(info.task_id)
        assert task is not None
        assert task.step == 10
        assert task.metrics == {"loss": 0.25}

    def test_tracker_shutdown_stops_all_heartbeats_and_clears_tasks(self) -> None:
        """shutdown() must stop all heartbeat threads and clear tracked tasks."""
        tracker = TrainingTaskTracker(node_id="test-node")
        tracker._coordinator = MagicMock()
        tracker.register_job("job-sd", "hex8_2p", auto_heartbeat=True, heartbeat_interval=60.0)
        assert len(tracker.get_all_tasks()) == 1

        tracker.shutdown()
        assert tracker.get_all_tasks() == []
        assert tracker._heartbeat_threads == {}

    def test_training_task_context_forwards_kwargs_for_data_loading_and_handles_keyboard_interrupt(
        self,
    ) -> None:
        """training_task_context forwards node_id for DATA_LOADING and fails task on KeyboardInterrupt."""
        reset_training_task_tracker()
        with training_task_context(
            TrainingTaskType.DATA_LOADING,
            "dl-1",
            "hex8_2p",
            node_id="gpu-node-7",
        ) as info:
            assert info.node_id == "gpu-node-7"

        # KeyboardInterrupt (BaseException) must still trigger fail() and clean up
        with (
            pytest.raises(KeyboardInterrupt),
            training_task_context(
                TrainingTaskType.TRAINING_JOB,
                "job-kb",
                "hex8_2p",
                auto_heartbeat=False,
            ) as kb_info,
        ):
            raise KeyboardInterrupt("user ctrl-c")

        from app.training.task_lifecycle_integration import get_training_task_tracker

        assert get_training_task_tracker().get_task(kb_info.task_id) is None

    def test_tracker_reregister_job_replaces_heartbeat_with_new_interval(self) -> None:
        """Re-registering an existing job_id with a new heartbeat_interval updates the sender."""
        tracker = TrainingTaskTracker(node_id="test-node")
        tracker._coordinator = MagicMock()
        info = tracker.register_job("dup-job", "hex8_2p", auto_heartbeat=True, heartbeat_interval=60.0)
        old_sender = tracker._heartbeat_threads[info.task_id]

        tracker.register_job("dup-job", "hex8_2p", auto_heartbeat=True, heartbeat_interval=15.0)
        new_sender = tracker._heartbeat_threads[info.task_id]
        try:
            assert new_sender is not old_sender
            assert new_sender.interval == pytest.approx(15.0)
        finally:
            tracker.shutdown()


# =============================================================================
# ebmo_online_learner.py Regression Tests
# =============================================================================


class TestEBMOOnlineLearnerParity:
    """Parity and correctness regressions for app.ai.ebmo_online_learner."""

    def test_ebmo_online_config_validates_bounds(self) -> None:
        """EBMOOnlineConfig must reject invalid buffer, LR, gamma, td_lambda, weights, board_size."""
        with pytest.raises(ValueError, match="buffer_size"):
            EBMOOnlineConfig(buffer_size=0)

        with pytest.raises(ValueError, match="min_games_before_update"):
            EBMOOnlineConfig(min_games_before_update=0)

        with pytest.raises(ValueError, match="learning_rate"):
            EBMOOnlineConfig(learning_rate=0.0)

        with pytest.raises(ValueError, match="td_lambda"):
            EBMOOnlineConfig(td_lambda=1.5)

        with pytest.raises(ValueError, match="gamma"):
            EBMOOnlineConfig(gamma=-0.1)

        with pytest.raises(ValueError, match="batch_size"):
            EBMOOnlineConfig(batch_size=0)

        with pytest.raises(ValueError, match="gradient_clip"):
            EBMOOnlineConfig(gradient_clip=-1.0)

        with pytest.raises(ValueError, match="td_weight"):
            EBMOOnlineConfig(td_weight=float("nan"))

        with pytest.raises(ValueError, match="board_size"):
            EBMOOnlineConfig(board_size=1)

    def test_ebmo_online_learner_draw_single_transition_does_not_crash_backward(self) -> None:
        """A single-transition draw game (no TD or outcome terms) must not crash on backward()."""
        net = _small_ebmo_network()
        learner = EBMOOnlineLearner(net, device="cpu", config=EBMOOnlineConfig())

        dummy_state = MagicMock()
        dummy_move = MagicMock()
        with (
            patch.object(
                net,
                "encode_state_from_game",
                return_value=torch.zeros(16, requires_grad=True),
            ),
            patch.object(
                learner.feature_extractor,
                "extract_tensor",
                return_value=torch.zeros(1, 14),
            ),
        ):
            learner.record_transition(dummy_state, dummy_move, player=1, next_state=None)
            metrics = learner.update_from_game(winner=None)

        assert metrics.get("status") == "no_samples"
        assert learner.total_updates == 0

    def test_ebmo_online_learner_skips_non_finite_loss_and_preserves_weights(self) -> None:
        """Non-finite loss in _update_from_games must skip optimizer.step() and recent_losses."""
        net = _small_ebmo_network()
        learner = EBMOOnlineLearner(net, device="cpu", config=EBMOOnlineConfig())
        learner.record_transition(MagicMock(), MagicMock(), player=1, next_state=None)

        nan_tensor = torch.tensor(float("nan"), requires_grad=True)
        with patch.object(
            learner,
            "_compute_game_losses",
            return_value=(nan_tensor, nan_tensor, 1),
        ):
            metrics = learner.update_from_game(winner=1)

        assert metrics.get("status") == "non_finite_loss"
        assert learner.total_updates == 0
        assert len(learner.recent_losses) == 0
        assert all(torch.isfinite(p).all() for p in net.parameters())

    def test_ebmo_online_learner_td_step_update_validates_reward_and_restores_eval_on_error(
        self,
    ) -> None:
        """td_step_update rejects NaN reward and restores eval mode even when forward raises."""
        net = _small_ebmo_network()
        net.eval()
        learner = EBMOOnlineLearner(net, device="cpu", config=EBMOOnlineConfig())

        with pytest.raises(ValueError, match="reward"):
            learner.td_step_update(
                MagicMock(), MagicMock(), 1, MagicMock(), MagicMock(), reward=float("nan")
            )

        with (
            patch.object(net, "encode_state_from_game", side_effect=RuntimeError("encode boom")),
            pytest.raises(RuntimeError, match="encode boom"),
        ):
            learner.td_step_update(
                MagicMock(), MagicMock(), 1, MagicMock(), MagicMock(), reward=0.0
            )
        assert net.training is False

    def test_ebmo_online_learner_save_checkpoint_atomic_and_load_validates_dict(
        self, tmp_path: Path
    ) -> None:
        """save_checkpoint writes atomically; load_checkpoint validates dict payload."""
        net = _small_ebmo_network()
        learner = EBMOOnlineLearner(net, device="cpu", config=EBMOOnlineConfig())
        ckpt_path = tmp_path / "sub" / "online.pt"
        learner.save_checkpoint(str(ckpt_path))
        original_bytes = ckpt_path.read_bytes()
        assert not list(ckpt_path.parent.glob("*.tmp*"))

        def partial_write_then_fail(_obj: object, target: object) -> None:
            Path(str(target)).write_bytes(b"PARTIAL_CORRUPT")
            raise OSError("disk full")

        with (
            patch("torch.save", side_effect=partial_write_then_fail),
            pytest.raises(OSError, match="disk full"),
        ):
            learner.save_checkpoint(str(ckpt_path))

        assert ckpt_path.read_bytes() == original_bytes
        assert not list(ckpt_path.parent.glob("*.tmp*"))

        with (
            patch("app.utils.torch_utils.safe_load_checkpoint", return_value=["not_a_dict"]),
            pytest.raises(TypeError, match="dict"),
        ):
            learner.load_checkpoint(str(ckpt_path))

    def test_ebmo_online_ai_reset_for_new_game_clears_aborted_learner_transitions(self) -> None:
        """reset_for_new_game must discard uncommitted transitions from an aborted game."""
        wrapper = object.__new__(EBMOOnlineAI)
        wrapper.ai = MagicMock()
        wrapper.enable_online_learning = True
        net = _small_ebmo_network()
        wrapper.learner = EBMOOnlineLearner(net, device="cpu", config=EBMOOnlineConfig())
        wrapper._last_state = SimpleNamespace(current_player=1)
        wrapper._last_move = MagicMock()
        wrapper.learner.record_transition(MagicMock(), MagicMock(), player=1, next_state=None)
        assert len(wrapper.learner._current_transitions) == 1

        wrapper.reset_for_new_game()
        assert wrapper._last_state is None
        assert wrapper._last_move is None
        assert wrapper.learner._current_transitions == []
        assert wrapper.learner._current_players == set()

    def test_ebmo_online_ai_end_game_guards_none_last_move(self) -> None:
        """end_game must not record a Transition(move=None) when _last_move is None."""
        wrapper = object.__new__(EBMOOnlineAI)
        wrapper.ai = MagicMock()
        wrapper.enable_online_learning = True
        wrapper.learner = MagicMock()
        wrapper.learner.update_from_game.return_value = {"status": "buffering"}
        wrapper._last_state = SimpleNamespace(current_player=1)
        wrapper._last_move = None

        wrapper.end_game(winner=1)
        wrapper.learner.record_transition.assert_not_called()
        wrapper.learner.update_from_game.assert_called_once_with(1)
