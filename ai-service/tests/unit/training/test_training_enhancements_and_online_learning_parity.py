"""Regression tests for training_enhancements.py and online_learning.py parity & validation."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch.nn as nn
import torch.optim as optim

from app.training import (
    online_learning as ol,
    training_enhancements as te,
)
from app.training.online_learning import (
    OnlineLearner,
    OnlineLearningConfig,
    OnlineLearningMetrics,
    OnlineLearningStats,
    TDStepLearner,
    create_online_learner,
    get_online_learning_config,
)
from app.training.training_enhancements import (
    TrainingConfig,
    create_training_enhancements,
)


def _make_model_and_optimizer() -> tuple[nn.Module, optim.Optimizer]:
    model = nn.Linear(4, 2)
    optimizer = optim.SGD(model.parameters(), lr=1e-3)
    return model, optimizer


# =============================================================================
# training_enhancements.py tests
# =============================================================================


class TestCreateTrainingEnhancementsWiringAndValidation:
    """Tests for create_training_enhancements() config forwarding and validation."""

    def test_epoch_based_validation_with_none_interval_steps_does_not_crash(self) -> None:
        """TrainingConfig allows validation_interval_steps=None for epoch-based validation."""
        model, optimizer = _make_model_and_optimizer()
        cfg = TrainingConfig(
            validation_interval_steps=None,
            validation_interval_epochs=1.5,
        )

        enhancements = create_training_enhancements(model, optimizer, cfg.to_dict())
        val_mgr = enhancements["validation_manager"]

        assert val_mgr.interval_epochs == pytest.approx(1.5)
        assert val_mgr.interval_steps > 0
        assert isinstance(val_mgr.should_validate(step=0, epoch=1), bool)

    def test_forwards_all_training_config_to_dict_settings(self, tmp_path: Path) -> None:
        """Settings emitted by TrainingConfig.to_dict() must not be silently dropped."""
        model, optimizer = _make_model_and_optimizer()
        cfg = TrainingConfig(
            learning_rate=2e-3,
            min_lr=5e-6,
            max_lr=0.05,
            warmup_epochs=3,
            early_stopping_patience=12,
            early_stopping_min_delta=5e-4,
            elo_patience=7,
            elo_min_improvement=8.5,
            halt_on_spike=True,
            max_consecutive_anomalies=4,
            keep_checkpoints_on_disk=True,
            calibration_check_interval=9,
            lr_scheduler="warm_restarts",
        )
        cfg_dict = cfg.to_dict()
        cfg_dict["checkpoint_dir"] = tmp_path

        enhancements = create_training_enhancements(model, optimizer, cfg_dict)

        adaptive_lr = enhancements["adaptive_lr"]
        assert adaptive_lr.base_lr == pytest.approx(2e-3)
        assert adaptive_lr.min_lr == pytest.approx(5e-6)
        assert adaptive_lr.max_lr == pytest.approx(0.05)
        assert adaptive_lr.warmup_epochs == 3

        early_stopping = enhancements["early_stopping"]
        assert early_stopping.patience == 12
        assert early_stopping.min_delta == pytest.approx(5e-4)
        assert early_stopping.elo_patience == 7
        assert early_stopping.elo_min_improvement == pytest.approx(8.5)

        anomaly = enhancements["anomaly_detector"]
        assert anomaly.halt_on_spike is True
        assert anomaly.max_consecutive_anomalies == 4

        ckpt_avg = enhancements["checkpoint_averager"]
        assert ckpt_avg.keep_on_disk is True
        assert ckpt_avg.checkpoint_dir == tmp_path

        calibration = enhancements["calibration"]
        assert calibration.check_interval == 9

    def test_accepts_training_config_instance_directly(self) -> None:
        """Passing a TrainingConfig instance directly must work instead of raising AttributeError."""
        model, optimizer = _make_model_and_optimizer()
        cfg = TrainingConfig(learning_rate=3e-3, min_lr=1e-5, max_lr=0.02, elo_patience=6)

        enhancements = create_training_enhancements(model, optimizer, cfg)

        assert enhancements["adaptive_lr"].base_lr == pytest.approx(3e-3)
        assert enhancements["adaptive_lr"].min_lr == pytest.approx(1e-5)
        assert enhancements["adaptive_lr"].max_lr == pytest.approx(0.02)
        assert enhancements["early_stopping"].elo_patience == 6

    def test_keep_checkpoints_on_disk_without_checkpoint_dir_raises(self) -> None:
        """keep_checkpoints_on_disk=True without checkpoint_dir causes silent checkpoint loss."""
        model, optimizer = _make_model_and_optimizer()

        with pytest.raises(ValueError, match="checkpoint_dir"):
            create_training_enhancements(
                model,
                optimizer,
                {"keep_checkpoints_on_disk": True},
            )

    def test_freshness_knobs_handle_none_and_reject_non_positive_or_nan(self) -> None:
        """Explicit None keeps default; 0/negative/NaN must raise instead of ZeroDivisionError later."""
        model, optimizer = _make_model_and_optimizer()

        enhancements = create_training_enhancements(
            model,
            optimizer,
            {"freshness_decay_hours": None, "freshness_weight": None},
        )
        scorer = enhancements["quality_scorer"]
        if hasattr(scorer, "weights"):
            assert scorer.weights.recency_half_life_hours > 0
            assert 0.0 <= scorer.weights.recency_weight <= 1.0
        else:
            assert scorer.freshness_decay_hours > 0
            assert 0.0 <= scorer.freshness_weight <= 1.0

        for bad_cfg in (
            {"freshness_decay_hours": 0.0},
            {"freshness_decay_hours": -12.0},
            {"freshness_decay_hours": float("nan")},
            {"freshness_decay_hours": float("inf")},
            {"freshness_weight": -0.1},
            {"freshness_weight": 1.5},
            {"freshness_weight": float("nan")},
        ):
            with pytest.raises(ValueError):
                create_training_enhancements(model, optimizer, bad_cfg)

    @pytest.mark.parametrize(
        "bad_cfg",
        [
            {"avg_checkpoints": 0},
            {"avg_checkpoints": -2},
            {"avg_checkpoints": True},
            {"accumulation_steps": 0},
            {"accumulation_steps": -1},
            {"max_grad_norm": -0.5},
            {"max_grad_norm": float("nan")},
            {"base_lr": 0.0},
            {"base_lr": -1e-3},
            {"base_lr": float("nan")},
            {"min_lr": 0.05, "max_lr": 0.01},
            {"patience": -1},
            {"lambda_ewc": -10.0},
            {"lambda_ewc": float("inf")},
            {"calibration_threshold": 0.0},
            {"calibration_check_interval": 0},
            {"loss_spike_threshold": 0.0},
            {"gradient_norm_threshold": -1.0},
            {"validation_interval_steps": 0},
            {"validation_interval_epochs": 0.0},
            {"validation_subset_size": 0.0},
            {"validation_subset_size": 1.5},
            {"validation_subset_size": float("nan")},
            {"hard_example_buffer_size": 0},
            {"hard_example_fraction": -0.1},
            {"hard_example_fraction": 1.2},
            {"hard_example_percentile": 101.0},
            {"min_samples_before_mining": -1},
            {"lr_scheduler": "warm_restarts", "warm_restart_t0": 0},
            {"lr_scheduler": "warm_restarts", "warm_restart_t_mult": 0},
            {"lr_scheduler": "warm_restarts", "warm_restart_eta_min": -1e-6},
            {"lr_scheduler": "warm_restarts", "warmup_steps": -5},
        ],
    )
    def test_rejects_invalid_numeric_hyperparameters(self, bad_cfg: dict[str, object]) -> None:
        """Invalid, non-finite, or out-of-range hyperparameters must fail fast with ValueError."""
        model, optimizer = _make_model_and_optimizer()
        with pytest.raises(ValueError):
            create_training_enhancements(model, optimizer, bad_cfg)

    def test_warm_restarts_scheduler_case_and_whitespace_normalized(self) -> None:
        """lr_scheduler=' Warm_Restarts ' must still create warm_restarts_scheduler."""
        model, optimizer = _make_model_and_optimizer()
        enhancements = create_training_enhancements(
            model,
            optimizer,
            {"lr_scheduler": " Warm_Restarts "},
        )
        assert "warm_restarts_scheduler" in enhancements

    def test_module_all_exports_backward_compat_symbols(self) -> None:
        """Documented re-exported symbols must be listed in __all__."""
        expected = {
            "CalibrationAutomation",
            "GameQualityScore",
            "HAS_DISTILLATION",
            "HAS_UNIFIED_QUALITY",
            "HardExample",
            "PerSampleLossRecord",
            "QualityWeightedSampler",
            "average_checkpoints",
            "set_reproducible_seed",
        }
        assert expected.issubset(set(te.__all__))


# =============================================================================
# online_learning.py tests
# =============================================================================


class TestOnlineLearningValidationAndFactories:
    """Tests for OnlineLearningConfig, metrics/stats, protocols, and factory functions."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"buffer_size": 0},
            {"buffer_size": -5},
            {"buffer_size": True},
            {"min_games_before_update": 0},
            {"min_games_before_update": -1},
            {"buffer_size": 5, "min_games_before_update": 6},
            {"batch_size": 0},
            {"batch_size": -2},
            {"learning_rate": 0.0},
            {"learning_rate": -1e-5},
            {"learning_rate": float("nan")},
            {"learning_rate": float("inf")},
            {"gradient_clip": -0.1},
            {"gradient_clip": float("nan")},
            {"td_weight": -0.5},
            {"td_weight": float("nan")},
            {"outcome_weight": -0.5},
            {"outcome_weight": float("inf")},
            {"td_weight": 0.0, "outcome_weight": 0.0},
            {"gamma": -0.01},
            {"gamma": 1.01},
            {"gamma": float("nan")},
            {"td_lambda": -0.1},
            {"td_lambda": 1.5},
            {"td_lambda": float("nan")},
            {"winner_energy_target": float("nan")},
            {"loser_energy_target": float("inf")},
            {"board_size": 0},
            {"board_size": -8},
        ],
    )
    def test_online_learning_config_rejects_invalid_values(
        self,
        kwargs: dict[str, object],
    ) -> None:
        """OnlineLearningConfig must fail fast on deadlocking, out-of-range, or non-finite values."""
        with pytest.raises(ValueError):
            OnlineLearningConfig(**kwargs)  # type: ignore[arg-type]

    def test_get_online_learning_config_rejects_dunder_and_non_field_overrides(self) -> None:
        """hasattr()-based override allowed overwriting __doc__ or methods instead of rejecting."""
        with pytest.raises(ValueError, match="Unknown config key"):
            get_online_learning_config("default", __doc__="corrupted")

        with pytest.raises(ValueError, match="Unknown config key"):
            get_online_learning_config("default", validate="corrupted")

    def test_get_online_learning_config_revalidates_overrides_and_cross_field_invariants(
        self,
    ) -> None:
        """Overrides must be validated (including min_games_before_update <= buffer_size)."""
        with pytest.raises(ValueError):
            get_online_learning_config("default", learning_rate=float("nan"))

        # "conservative" sets min_games_before_update=5; overriding buffer_size=2 deadlocks updates.
        with pytest.raises(ValueError):
            get_online_learning_config("conservative", buffer_size=2)

    def test_create_online_learner_revalidates_mutated_config_and_normalizes_type(self) -> None:
        """Mutated config must be rejected, None model rejected, and mixed-case 'EBMO' accepted."""
        model = nn.Linear(4, 2)

        with pytest.raises(ValueError, match="model"):
            create_online_learner(None)  # type: ignore[arg-type]

        mutated = OnlineLearningConfig(buffer_size=5, min_games_before_update=2)
        mutated.min_games_before_update = 10
        with pytest.raises(ValueError):
            create_online_learner(model, config=mutated)

        learner = create_online_learner(model, learner_type=" EBMO ", config=OnlineLearningConfig())
        assert isinstance(learner, OnlineLearner)
        assert isinstance(learner, TDStepLearner)

    def test_create_online_learner_import_error_references_canonical_module(self) -> None:
        """When HAS_EBMO_ONLINE is False, ImportError must point to app.ai.ebmo_online_learner."""
        model = nn.Linear(4, 2)
        with (
            patch.object(ol, "HAS_EBMO_ONLINE", False),
            pytest.raises(ImportError, match=r"app\.ai\.ebmo_online_learner"),
        ):
            create_online_learner(model, learner_type="ebmo")

    def test_metrics_and_stats_reject_nan_inf_and_negative_counts(self) -> None:
        """OnlineLearningMetrics and OnlineLearningStats must reject NaN/Inf and negative counts."""
        for bad_metrics in (
            {"total_loss": math.nan},
            {"td_loss": math.inf},
            {"outcome_loss": -math.inf},
            {"samples": -1},
            {"games": -1},
            {"buffer_size": -1},
        ):
            with pytest.raises(ValueError):
                OnlineLearningMetrics(**bad_metrics)  # type: ignore[arg-type]

        for bad_stats in (
            {"games_trained": -1},
            {"total_updates": -1},
            {"buffer_size": -1},
            {"buffer_capacity": -1},
            {"avg_recent_loss": math.nan},
            {"learning_rate": -1e-5},
            {"learning_rate": math.inf},
        ):
            with pytest.raises(ValueError):
                OnlineLearningStats(**bad_stats)  # type: ignore[arg-type]
