"""Regression tests for PostEpochHandler and IntegratedTrainingManager edge cases."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from app.models import BoardType
from app.training.integrated_enhancements import (
    IntegratedEnhancementsConfig,
    IntegratedTrainingManager,
    create_integrated_manager,
)
from app.training.post_epoch_handler import (
    EpochMetrics,
    PostEpochConfig,
    PostEpochHandler,
)


def _make_context(save_path: str, *, dataset: object | None = None) -> SimpleNamespace:
    model = nn.Linear(4, 2)
    train_loader = SimpleNamespace(dataset=dataset if dataset is not None else [1, 2, 3])
    return SimpleNamespace(
        is_main_process=True,
        model_to_save=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        epoch_scheduler=None,
        early_stopper=None,
        async_checkpointer=None,
        checkpoint_averager=None,
        calibration_tracker=None,
        training_facade=None,
        hard_example_miner=None,
        enhancements_manager=None,
        heartbeat_monitor=None,
        training_breaker=None,
        train_loader=train_loader,
        save_path=save_path,
        config=SimpleNamespace(board_type=BoardType.HEX8, epochs=10),
        resolved=SimpleNamespace(num_players=2, checkpoint_dir="/tmp/ckpts"),
    )


class TestPostEpochHandlerRegressions:
    def test_save_best_model_handles_pt_extension_and_dot_pth_parent_dir(self, tmp_path):
        parent = tmp_path / "models.pth"
        parent.mkdir()
        save_path = str(parent / "canonical_hex8_2p.pt")
        ctx = _make_context(save_path)
        handler = PostEpochHandler(PostEpochConfig(emit_events=False))
        metrics = EpochMetrics(
            epoch=0,
            avg_train_loss=1.0,
            avg_val_loss=0.8,
            avg_policy_accuracy=0.5,
            learning_rate=1e-3,
        )

        saved_paths: list[str] = []
        with patch(
            "app.training.post_epoch_handler.save_model_checkpoint",
            side_effect=lambda _m, path, **kw: saved_paths.append(path),
        ):
            assert handler._save_best_model(ctx, metrics) is True

        assert len(saved_paths) == 2
        assert saved_paths[0] == save_path
        assert saved_paths[1] != save_path
        assert saved_paths[1].startswith(str(parent / "canonical_hex8_2p_"))
        assert saved_paths[1].endswith(".pt")

    def test_checkpoint_averaging_handles_pt_extension_and_dot_pth_parent_dir(self, tmp_path):
        parent = tmp_path / "dir.pth"
        parent.mkdir()
        save_path = str(parent / "best.pt")
        ctx = _make_context(save_path)
        averager = MagicMock()
        averager.num_stored = 3
        averager.get_averaged_state_dict.return_value = ctx.model_to_save.state_dict()
        ctx.checkpoint_averager = averager
        handler = PostEpochHandler(PostEpochConfig(emit_events=False))
        metrics = EpochMetrics(
            epoch=9,
            avg_train_loss=0.5,
            avg_val_loss=0.4,
            avg_policy_accuracy=0.7,
            learning_rate=1e-4,
        )

        saved_paths: list[str] = []
        with patch(
            "app.training.post_epoch_handler.save_model_checkpoint",
            side_effect=lambda _m, path, **kw: saved_paths.append(path),
        ):
            handler._apply_checkpoint_averaging(ctx, metrics, ctx.model_to_save)

        assert saved_paths == [str(parent / "best_averaged.pt"), save_path]
        averager.cleanup.assert_called_once()

    def test_emit_early_stopped_event_uses_board_type_value_and_handles_none_best_elo(self):
        ctx = _make_context("/tmp/model.pth")
        early_stopper = SimpleNamespace(
            best_loss=0.42,
            best_elo=None,
            counter=5,
            restore_best_weights=MagicMock(),
        )
        ctx.early_stopper = early_stopper
        handler = PostEpochHandler(PostEpochConfig(emit_events=True))
        metrics = EpochMetrics(
            epoch=4,
            avg_train_loss=0.5,
            avg_val_loss=0.45,
            avg_policy_accuracy=0.6,
            learning_rate=1e-3,
        )

        emitted: list[tuple[str, dict]] = []
        with (
            patch("app.training.post_epoch_handler.HAS_TRAINING_EVENTS", True),
            patch(
                "app.training.post_epoch_handler.safe_emit_event",
                side_effect=lambda name, payload, **kw: emitted.append((name, payload)),
            ),
            patch("app.training.post_epoch_handler.save_checkpoint"),
            patch("app.training.post_epoch_handler.save_model_checkpoint"),
        ):
            result = SimpleNamespace(
                checkpoint_saved=False,
                checkpoint_path="",
                best_model_saved=False,
            )
            handler._handle_early_stop(ctx, metrics, result)

        assert len(emitted) == 1
        event_name, payload = emitted[0]
        assert event_name == "TRAINING_EARLY_STOPPED"
        assert payload["config_key"] == "hex8_2p"
        assert payload["best_elo"] is None

    def test_non_positive_intervals_do_not_raise_zero_division(self):
        ctx = _make_context("/tmp/model.pth")
        ctx.calibration_tracker = MagicMock()
        handler = PostEpochHandler(
            PostEpochConfig(
                calibration_interval=0,
                trend_interval=0,
                plateau_interval=-1,
                emit_events=True,
            )
        )
        metrics = EpochMetrics(
            epoch=9,
            avg_train_loss=0.5,
            avg_val_loss=0.5,
            avg_policy_accuracy=0.5,
            learning_rate=1e-3,
            epoch_losses=[{"val_loss": 0.5} for _ in range(10)],
        )
        epoch_record: dict = {}

        handler._compute_calibration(ctx, metrics, epoch_record)
        ctx.calibration_tracker.compute_current_calibration.assert_not_called()

        with patch("app.training.post_epoch_handler.HAS_TRAINING_EVENTS", True):
            anomaly, plateau = handler._emit_loss_events(ctx, metrics)
        assert anomaly is False
        assert plateau is False

    def test_check_regression_guards_infinite_best_val_loss_and_nan_val_loss(self):
        ctx = _make_context("/tmp/model.pth")
        handler = PostEpochHandler(PostEpochConfig(enable_regression_detection=True))
        detector = MagicMock()
        detector.check_regression.return_value = None

        with (
            patch("app.training.post_epoch_handler.HAS_REGRESSION_DETECTOR", True),
            patch(
                "app.training.post_epoch_handler.get_regression_detector",
                return_value=detector,
            ),
        ):
            # Epoch 2 reached without prior finite best_val_loss must not pass -inf baseline.
            metrics = EpochMetrics(
                epoch=2,
                avg_train_loss=0.6,
                avg_val_loss=0.55,
                avg_policy_accuracy=0.5,
                learning_rate=1e-3,
            )
            assert handler._check_regression(ctx, metrics) is False
            _, kwargs = detector.set_baseline.call_args
            assert math.isfinite(kwargs["elo"])
            assert kwargs["elo"] == pytest.approx(-550.0)

            # NaN avg_val_loss must be skipped cleanly.
            detector.reset_mock()
            nan_metrics = EpochMetrics(
                epoch=3,
                avg_train_loss=0.6,
                avg_val_loss=float("nan"),
                avg_policy_accuracy=0.5,
                learning_rate=1e-3,
            )
            assert handler._check_regression(ctx, nan_metrics) is False
            detector.check_regression.assert_not_called()

    def test_non_finite_val_loss_does_not_overwrite_best_model_or_poison_loss_events(self):
        ctx = _make_context("/tmp/model.pth")
        handler = PostEpochHandler(
            PostEpochConfig(
                emit_events=True,
                emit_prometheus=False,
                emit_dashboard=False,
                enable_regression_detection=False,
                enable_distillation=False,
                checkpoint_interval=0,
            )
        )
        metrics_neg_inf = EpochMetrics(
            epoch=0,
            avg_train_loss=0.5,
            avg_val_loss=float("-inf"),
            avg_policy_accuracy=0.5,
            learning_rate=1e-3,
        )
        with patch("app.training.post_epoch_handler.save_model_checkpoint") as mock_save:
            result = handler.handle_epoch_end(ctx, metrics_neg_inf)
        assert result.best_model_saved is False
        assert handler._best_val_loss == float("inf")
        mock_save.assert_not_called()

        # Non-finite history entries must not poison anomaly calculation.
        metrics_spike = EpochMetrics(
            epoch=4,
            avg_train_loss=0.5,
            avg_val_loss=5.0,
            avg_policy_accuracy=0.5,
            learning_rate=1e-3,
            epoch_losses=[
                {"val_loss": float("nan")},
                {"val_loss": 1.0},
                {"val_loss": 1.0},
                {"val_loss": 1.0},
            ],
        )
        with (
            patch("app.training.post_epoch_handler.HAS_TRAINING_EVENTS", True),
            patch("app.training.post_epoch_handler.safe_emit_event") as mock_emit,
        ):
            anomaly, _ = handler._emit_loss_events(ctx, metrics_spike)
        assert anomaly is True
        mock_emit.assert_called_once()

    def test_save_best_model_handles_iterable_dataset_without_len_and_facade_mean_loss_fallback(
        self, tmp_path
    ):
        class IterableOnlyDataset:
            def __iter__(self):
                return iter([])

        ctx = _make_context(str(tmp_path / "model.pth"), dataset=IterableOnlyDataset())
        ctx.training_facade = MagicMock()
        ctx.training_facade.on_epoch_end.return_value = {
            "mining_active": True,
            "tracked_samples": 100,
            "hard_examples_fraction": 0.2,
            "mean_per_sample_loss": 0.75,
            "curriculum_lr_scale": 1.0,
        }
        handler = PostEpochHandler(PostEpochConfig(emit_events=False))
        metrics = EpochMetrics(
            epoch=0,
            avg_train_loss=0.8,
            avg_val_loss=0.7,
            avg_policy_accuracy=0.5,
            learning_rate=1e-3,
        )

        with patch("app.training.post_epoch_handler.save_model_checkpoint") as mock_save:
            assert handler._save_best_model(ctx, metrics) is True
        assert mock_save.call_count == 2
        assert mock_save.call_args_list[0].kwargs["training_info"]["samples_seen"] == 0

        record: dict = {}
        handler._log_training_stats(ctx, metrics, record)
        assert record["facade_mean_loss"] == pytest.approx(0.75)


class TestIntegratedEnhancementsRegressions:
    def test_should_reanalyze_rejects_nan_current_elo(self):
        cfg = IntegratedEnhancementsConfig(
            reanalysis_enabled=True,
            reanalysis_min_elo_delta=50.0,
            reanalysis_interval_steps=0,
        )
        mgr = IntegratedTrainingManager(cfg, model=None, board_type="hex8")
        mgr._reanalysis_engine = SimpleNamespace(
            config=SimpleNamespace(min_model_elo_delta=50.0, reanalysis_interval_hours=0.0)
        )
        for rating in (float("nan"), None):  # None: the latest check gave no rating
            mgr._background_evaluator = SimpleNamespace(get_current_elo=lambda rating=rating: rating)
            mgr._step = 1000
            assert mgr.should_reanalyze() is False

    def test_get_best_checkpoints_returns_empty_when_num_teachers_non_positive(self, tmp_path):
        for elo in (1500, 1600, 1700):
            (tmp_path / f"model_elo{elo}.pt").write_bytes(b"x")
        cfg = IntegratedEnhancementsConfig(distillation_num_teachers=-1)
        mgr = IntegratedTrainingManager(cfg, model=None, board_type="hex8")
        mgr.set_checkpoint_dir(tmp_path)
        assert mgr._get_best_checkpoints() == []

        cfg_zero = IntegratedEnhancementsConfig(distillation_num_teachers=0)
        mgr_zero = IntegratedTrainingManager(cfg_zero, model=None, board_type="hex8")
        mgr_zero.set_checkpoint_dir(tmp_path)
        assert mgr_zero._get_best_checkpoints() == []

    def test_apply_gradient_surgery_empty_losses_returns_tensor(self):
        cfg = IntegratedEnhancementsConfig(gradient_surgery_enabled=False)
        mgr = IntegratedTrainingManager(cfg, model=None, board_type="hex8")
        out = mgr.apply_gradient_surgery(nn.Linear(2, 2), {})
        assert isinstance(out, torch.Tensor)
        assert float(out.item()) == 0.0

    def test_get_metrics_passes_current_step_to_batch_scheduler(self):
        cfg = IntegratedEnhancementsConfig(batch_scheduling_enabled=False)
        mgr = IntegratedTrainingManager(cfg, model=None, board_type="hex8")
        mgr._step = 42
        scheduler = MagicMock()
        scheduler.get_batch_size.return_value = 128
        mgr._batch_scheduler = scheduler

        metrics = mgr.get_metrics()
        assert metrics["batch_size"] == 128
        scheduler.get_batch_size.assert_called_once_with(42)

    def test_create_integrated_manager_ignores_non_dataclass_dunder_attributes(self):
        mgr = create_integrated_manager(
            {
                "batch_initial_size": 128,
                "__doc__": "injected",
                "nonexistent_key": 999,
            }
        )
        assert mgr.config.batch_initial_size == 128
        assert mgr.config.__doc__ != "injected"
        assert not hasattr(mgr.config, "nonexistent_key")

    def test_context_manager_exit_saves_checkpoints_even_if_stop_raises(self):
        cfg = IntegratedEnhancementsConfig()
        mgr = IntegratedTrainingManager(cfg, model=None, board_type="hex8")
        mgr.stop_background_services = MagicMock(side_effect=RuntimeError("thread stop boom"))
        mgr.save_checkpoints = MagicMock()

        with pytest.raises(RuntimeError, match="thread stop boom"):
            mgr.__exit__(None, None, None)

        mgr.save_checkpoints.assert_called_once()

    def test_reanalysis_leaves_the_network_on_the_trainers_device(self, monkeypatch, tmp_path):
        # The trainer and get_device() can choose differently, e.g. with RINGRIFT_FORCE_CPU on a Mac.
        monkeypatch.chdir(tmp_path)  # The engine makes its cache folder here
        monkeypatch.setattr("app.training.reanalysis.get_device", lambda **_kwargs: torch.device("meta"))
        model = nn.Linear(2, 2)
        manager = IntegratedTrainingManager(IntegratedEnhancementsConfig(), model=model)
        manager._init_reanalysis()
        assert manager._reanalysis_engine.device == torch.device("cpu")
        assert model.weight.device == torch.device("cpu")
