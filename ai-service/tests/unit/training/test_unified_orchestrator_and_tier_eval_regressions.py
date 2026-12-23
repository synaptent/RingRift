"""Regression tests for UnifiedTrainingOrchestrator and tier_eval_config."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from app.models import AIType, BoardType
from app.training.tier_eval_config import (
    HeuristicTierSpec,
    TierEvaluationConfig,
    TierOpponentConfig,
    get_tier_config,
)
from app.training.unified_orchestrator import (
    CheckpointWrapper,
    OnlineLearningWrapper,
    OrchestratorConfig,
    UnifiedTrainingOrchestrator,
)


class _TinyLinearModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TestUnifiedOrchestratorRegressions:
    def test_train_step_uses_augmented_batch_features_and_targets(self):
        model = _TinyLinearModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        seen_inputs: list[torch.Tensor] = []
        seen_targets: list[torch.Tensor] = []

        def loss_fn(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            seen_targets.append(targets.detach().clone())
            return ((outputs - targets) ** 2).mean()

        orig_forward = model.forward

        def spy_forward(x: torch.Tensor) -> torch.Tensor:
            seen_inputs.append(x.detach().clone())
            return orig_forward(x)

        model.forward = spy_forward  # type: ignore[method-assign]

        cfg = OrchestratorConfig(
            enable_augmentation=True,
            enable_enhancements=True,
            enable_distributed=False,
            enable_hot_buffer=False,
            enable_background_eval=False,
            enable_quality_bridge=False,
            enable_curriculum_feedback=False,
            enable_rollback=False,
            auto_resume=False,
            verbose=False,
        )
        orch = UnifiedTrainingOrchestrator(model, cfg, optimizer=optimizer, loss_fn=loss_fn)
        orch._initialized = True

        raw_x = torch.zeros(2, 4)
        aug_x = torch.full((2, 4), 7.0)
        raw_p = torch.zeros(2, 2)
        aug_p = torch.full((2, 2), 3.0)
        raw_v = torch.ones(2, 1)

        fake_enh = MagicMock()
        fake_enh.available = True
        fake_enh.augment_batch.return_value = (aug_x, [aug_p], [raw_v])
        orch._enhancements = fake_enh

        orch.train_step((raw_x, raw_p, raw_v))

        assert len(seen_inputs) == 1
        assert torch.allclose(seen_inputs[0], aug_x)
        assert len(seen_targets) == 1
        assert torch.allclose(seen_targets[0], aug_p)

    def test_train_step_respects_cpu_model_device_even_when_cuda_available(self):
        model = _TinyLinearModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        def loss_fn(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return ((outputs - targets) ** 2).mean()

        cfg = OrchestratorConfig(
            enable_augmentation=False,
            enable_enhancements=False,
            enable_distributed=False,
            verbose=False,
        )
        orch = UnifiedTrainingOrchestrator(model, cfg, optimizer=optimizer, loss_fn=loss_fn)
        orch._initialized = True

        x = torch.randn(2, 4)
        y = torch.randn(2, 2)

        with patch.object(torch.cuda, "is_available", return_value=True):
            # Calling .cuda() on a CPU-only box or CPU model would crash;
            # train_step must move tensors to the model's actual device (CPU).
            metrics = orch.train_step((x, y))

        assert math.isfinite(metrics["loss"])

    def test_train_step_and_checkpoint_wrapper_guard_non_positive_intervals(self):
        model = _TinyLinearModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        cfg = OrchestratorConfig(
            log_interval=0,
            checkpoint_interval=0,
            improvement_feedback_interval=0,
            enable_augmentation=False,
            enable_enhancements=False,
            enable_distributed=False,
            verbose=True,
        )
        orch = UnifiedTrainingOrchestrator(
            model,
            cfg,
            optimizer=optimizer,
            loss_fn=lambda out, tgt: ((out - tgt) ** 2).mean(),
        )
        orch._initialized = True
        orch._improvement_optimizer = MagicMock()

        metrics = orch.train_step((torch.randn(2, 4), torch.randn(2, 2)))
        assert math.isfinite(metrics["loss"])

        ckpt_wrapper = CheckpointWrapper(cfg)
        ckpt_wrapper._manager = SimpleNamespace()  # non-unified manager fallback
        assert ckpt_wrapper.should_save(epoch=1, loss=0.5, step=10) is False

    def test_cleanup_unsubscribes_all_watchers_and_resets_state_even_on_error(self):
        model = _TinyLinearModel()
        orch = UnifiedTrainingOrchestrator(model, OrchestratorConfig())
        orch._initialized = True

        elo_w = MagicMock()
        plateau_w = MagicMock()
        tourn_w = MagicMock()
        rollback_h = MagicMock()

        orch._elo_watcher = elo_w
        orch._plateau_watcher = plateau_w
        orch._tournament_watcher = tourn_w
        orch._rollback_handler = rollback_h
        orch.stop_background_services = MagicMock(side_effect=RuntimeError("stop boom"))
        orch._distributed = MagicMock()

        orch.cleanup()

        orch._distributed.cleanup.assert_called_once()
        elo_w.unsubscribe.assert_called_once()
        plateau_w.unsubscribe.assert_called_once()
        tourn_w.unsubscribe.assert_called_once()
        rollback_h.unsubscribe.assert_called_once()
        assert orch._initialized is False
        assert orch._elo_watcher is None
        assert orch._plateau_watcher is None
        assert orch._tournament_watcher is None
        assert orch._rollback_handler is None

    def test_initialize_logs_snake_case_active_components_accurately(self, caplog):
        model = _TinyLinearModel()
        cfg = OrchestratorConfig(
            enable_distributed=False,
            enable_hot_buffer=False,
            enable_enhancements=False,
            enable_quality_bridge=False,
            enable_background_eval=False,
            enable_online_learning=False,
            enable_curriculum_feedback=False,
            enable_rollback=False,
            enable_improvement_optimizer=False,
            auto_resume=False,
        )
        orch = UnifiedTrainingOrchestrator(model, cfg)

        # Pretend HotBuffer & BackgroundEval initialized cleanly
        def fake_hot_init(*args, **kwargs):
            orch._hot_buffer._buffer = object()

        def fake_bg_init(*args, **kwargs):
            orch._background_eval._evaluator = object()

        orch._hot_buffer.initialize = fake_hot_init
        orch._background_eval.initialize = fake_bg_init
        orch._checkpoint.initialize = lambda: None

        with caplog.at_level("INFO"):
            orch.initialize()

        assert any(
            "HotBuffer" in rec.message and "BackgroundEval" in rec.message
            for rec in caplog.records
        )

    def test_try_resume_supports_state_dict_key_and_skips_empty_state(self):
        model = _TinyLinearModel()
        target_state = {k: v.clone() + 1.0 for k, v in model.state_dict().items()}

        orch = UnifiedTrainingOrchestrator(model, OrchestratorConfig())
        orch._checkpoint._manager = object()
        orch._checkpoint.load_latest = MagicMock(
            return_value={
                "state_dict": target_state,
                "step": 42,
                "epoch": 3,
            }
        )

        orch._try_resume()
        assert orch.step == 42
        assert orch.epoch == 3
        for k, v in model.state_dict().items():
            assert torch.allclose(v, target_state[k])

        # A checkpoint without weights must not be reported as resumed
        orch._checkpoint.load_latest = MagicMock(return_value={"progress": {"global_step": 50, "epoch": 4}})
        with pytest.raises(ValueError, match="no model weights"):
            orch._try_resume()
        assert orch.step == 42
        assert orch.epoch == 3

    def test_nan_losses_do_not_poison_training_quality_or_online_stats(self):
        model = _TinyLinearModel()
        orch = UnifiedTrainingOrchestrator(model, OrchestratorConfig())
        orch._loss_history = [1.0 - i * 0.01 for i in range(15)] + [float("nan"), float("inf")]
        orch._val_loss_history = [1.0 + i * 0.01 for i in range(15)] + [float("nan")]

        quality = orch.get_training_quality()
        assert quality["last_loss"] is not None
        assert math.isfinite(quality["last_loss"])
        assert math.isfinite(quality["loss_trend"])
        assert math.isfinite(quality["train_val_gap"])

        ol = OnlineLearningWrapper(OrchestratorConfig())
        ol._metrics_history = [
            SimpleNamespace(td_loss=0.4, outcome_loss=0.2),
            SimpleNamespace(td_loss=float("nan"), outcome_loss=float("inf")),
            SimpleNamespace(td_loss=0.6, outcome_loss=0.4),
        ]
        stats = ol.get_stats()
        assert stats["avg_td_loss"] == pytest.approx(0.5)
        assert stats["avg_outcome_loss"] == pytest.approx(0.3)

    def test_board_type_enum_normalized_and_hex_channels_in_auto_tune(self):
        cfg = OrchestratorConfig(board_type=BoardType.HEX8, num_players=3)  # type: ignore[arg-type]
        assert cfg.board_type == "hex8"

        model = _TinyLinearModel()
        orch = UnifiedTrainingOrchestrator(model, cfg)
        captured: dict[str, object] = {}

        def fake_tune(**kwargs):
            captured.update(kwargs)
            return cfg.batch_size

        with patch("app.training.config.auto_tune_batch_size", side_effect=fake_tune):
            orch._auto_tune_batch_size(torch)

        # Hex boards have 16 base channels * 4 frames = 64, spatial 9x9 for hex8
        assert captured["feature_shape"] == (64, 9, 9)

    def test_run_distillation_reports_epochs_trained_not_interval_epochs(self):
        model = _TinyLinearModel()
        orch = UnifiedTrainingOrchestrator(model, OrchestratorConfig())
        fake_enh = MagicMock()
        fake_enh.available = True
        fake_enh.run_distillation.return_value = True
        fake_enh.get_distillation_stats.return_value = {
            "available_teachers": 2,
            "interval_epochs": 5,
            "epochs_trained": 2,
        }
        orch._enhancements = fake_enh

        res = orch.run_distillation(dataloader=[1, 2])
        assert res["success"] is True
        assert res["teachers_used"] == 2
        assert res["epochs_trained"] == 2


class TestTierEvalConfigRegressions:
    def test_get_tier_config_strips_whitespace_and_rejects_non_string(self):
        assert get_tier_config(" d2 ").tier_name == "D2"
        with pytest.raises(TypeError):
            get_tier_config(None)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            get_tier_config(2)  # type: ignore[arg-type]

    def test_tier_opponent_config_validates_fields(self):
        with pytest.raises(ValueError):
            TierOpponentConfig(id="  ", description="x", difficulty=1)
        with pytest.raises(ValueError):
            TierOpponentConfig(id="r1", description="x", difficulty=0)
        with pytest.raises(ValueError):
            TierOpponentConfig(id="r1", description="x", difficulty=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            TierOpponentConfig(id="r1", description="x", difficulty=1, weight=float("nan"))
        with pytest.raises(ValueError):
            TierOpponentConfig(id="r1", description="x", difficulty=1, weight=0.0)
        with pytest.raises(ValueError):
            TierOpponentConfig(id="r1", description="x", difficulty=1, games=0)
        with pytest.raises(ValueError):
            TierOpponentConfig(id="r1", description="x", difficulty=1, role="bogus")  # type: ignore[arg-type]

    def test_tier_evaluation_config_validates_fields_and_duplicate_opponents(self):
        with pytest.raises(ValueError):
            TierEvaluationConfig(
                tier_name="D2",
                display_name="D2",
                board_type=BoardType.SQUARE8,
                num_players=1,
                num_games=100,
                candidate_difficulty=2,
                time_budget_ms=None,
            )
        with pytest.raises(ValueError):
            TierEvaluationConfig(
                tier_name="D2",
                display_name="D2",
                board_type=BoardType.SQUARE8,
                num_players=2,
                num_games=0,
                candidate_difficulty=2,
                time_budget_ms=None,
            )
        with pytest.raises(ValueError):
            TierEvaluationConfig(
                tier_name="D2",
                display_name="D2",
                board_type=BoardType.SQUARE8,
                num_players=2,
                num_games=100,
                candidate_difficulty=2,
                time_budget_ms=None,
                min_win_rate_vs_previous_tier=float("nan"),
            )
        with pytest.raises(ValueError):
            TierEvaluationConfig(
                tier_name="D2",
                display_name="D2",
                board_type=BoardType.SQUARE8,
                num_players=2,
                num_games=100,
                candidate_difficulty=2,
                time_budget_ms=None,
                promotion_confidence=1.5,
            )
        dup = TierOpponentConfig(id="same", description="a", difficulty=1, ai_type=AIType.RANDOM)
        with pytest.raises(ValueError):
            TierEvaluationConfig(
                tier_name="D2",
                display_name="D2",
                board_type=BoardType.SQUARE8,
                num_players=2,
                num_games=100,
                candidate_difficulty=2,
                time_budget_ms=None,
                opponents=[dup, dup],
            )

    def test_heuristic_tier_spec_validates_fields(self):
        with pytest.raises(ValueError):
            HeuristicTierSpec(
                id="",
                name="Test",
                board_type=BoardType.SQUARE8,
                num_players=2,
                eval_pool_id="v1",
                num_games=64,
                candidate_profile_id="c",
                baseline_profile_id="b",
            )
        with pytest.raises(ValueError):
            HeuristicTierSpec(
                id="s1",
                name="Test",
                board_type=BoardType.SQUARE8,
                num_players=1,
                eval_pool_id="v1",
                num_games=64,
                candidate_profile_id="c",
                baseline_profile_id="b",
            )
        with pytest.raises(ValueError):
            HeuristicTierSpec(
                id="s1",
                name="Test",
                board_type=BoardType.SQUARE8,
                num_players=2,
                eval_pool_id="v1",
                num_games=0,
                candidate_profile_id="c",
                baseline_profile_id="b",
            )
