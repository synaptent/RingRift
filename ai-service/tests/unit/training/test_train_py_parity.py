"""Regression tests for app/training/train.py live bugs and parity guarantees."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.models import BoardType
from app.training import train as train_mod
from app.training.config import TrainConfig
from app.training.train import train_model


class _TinyValuePolicyModel(nn.Module):
    """Minimal deterministic model returning (value_pred[B, 1], policy_logits[B, P])."""

    def __init__(self, policy_size: int = 8, constant_value: float | None = None, nan_policy: bool = False):
        super().__init__()
        self.policy_size = policy_size
        self.val_head = nn.Linear(4, 1)
        self.pol_head = nn.Linear(4, policy_size)
        self._constant_value = constant_value
        self._nan_policy = nan_policy

    def forward(self, features: torch.Tensor, globals_vec: torch.Tensor):
        _ = features
        x = globals_vec
        v = self.val_head(x)
        if self._constant_value is not None:
            # Keep grad_fn attached while producing exact target value
            v = v * 0.0 + self._constant_value
        p = self.pol_head(x)
        if self._nan_policy:
            p = torch.full_like(p, float("nan"))
        return v, p


def _make_mock_runtime(
    *,
    quality_trainer: object | None = None,
    enhancements_manager: object | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        hot_buffer=None,
        enhancements_manager=enhancements_manager,
        checkpoint_averager=None,
        hard_example_miner=None,
        training_facade=None,
        quality_trainer=quality_trainer,
        amp_enabled=False,
        amp_torch_dtype=torch.float32,
        use_grad_scaler=False,
        scaler=None,
        gradient_surgeon=None,
        use_gradient_surgery=False,
        metrics_collector=None,
    )


def _make_mock_metadata(policy_size: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        board_size=8,
        policy_size=policy_size,
        encoding_channels=4,
        hex_num_players=2,
        use_hex_model=False,
        use_hex_v3=False,
        use_hex_v4=False,
        use_hex_v5=False,
        use_hex_v5_large=False,
        detected_num_heuristics=0,
        config_feature_version=2,
        hex_radius=None,
    )


def _make_mock_model_artifacts(
    model: nn.Module,
    *,
    lr: float = 0.01,
    early_stopper: object | None = None,
    plateau_scheduler: object | None = None,
) -> SimpleNamespace:
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    return SimpleNamespace(
        model=model,
        optimizer=optimizer,
        epoch_scheduler=None,
        plateau_scheduler=plateau_scheduler,
        eval_feedback_handler=None,
        early_stopper=early_stopper,
        start_epoch=0,
        resume_rng_state=None,
    )


def _make_mock_pipeline(
    train_loader: DataLoader | None = None,
    val_loader: DataLoader | None = None,
    *,
    use_streaming: bool = False,
    train_streaming_loader: object | None = None,
    val_streaming_loader: object | None = None,
    total_samples: int = 16,
    num_games: int | None = 3,
) -> SimpleNamespace:
    return SimpleNamespace(
        use_streaming=use_streaming,
        train_streaming_loader=train_streaming_loader,
        val_streaming_loader=val_streaming_loader,
        train_loader=train_loader,
        val_loader=val_loader,
        train_sampler=None,
        val_sampler=None,
        full_dataset=None,
        train_size=total_samples,
        val_size=4,
        value_only_training=False,
        value_weights_in_batch=False,
        total_samples=total_samples,
        num_games=num_games,
    )


def _make_run_support(
    *,
    anomaly_detector: object | None = None,
    heartbeat_monitor: object | None = None,
    shutdown_handler: object | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        dist_metrics=None,
        heartbeat_monitor=heartbeat_monitor,
        best_val_loss=float("inf"),
        best_train_loss_at_best_val=float("inf"),
        avg_val_loss=float("inf"),
        avg_train_loss=float("inf"),
        avg_policy_accuracy=None,
        epoch_losses=[],
        epochs_completed=0,
        training_completed_normally=False,
        training_exception=None,
        training_start_time=0.0,
        final_checkpoint_path=None,
        total_samples=0,
        config_label="square8_2p",
        loss_monitor=None,
        training_breaker=None,
        anomaly_detector=anomaly_detector,
        adaptive_clipper=None,
        fixed_clip_norm=1.0,
        gradient_clip_mode="fixed",
        anomaly_step=0,
        training_state=SimpleNamespace(epoch=0, avg_val_loss=float("inf"), best_val_loss=float("inf")),
        shutdown_handler=shutdown_handler,
        rollback_handler=None,
        last_good_checkpoint_path=None,
        last_good_epoch=0,
        circuit_breaker_rollbacks=0,
        max_circuit_breaker_rollbacks=3,
    )


def _run_patched_train(
    tmp_path: Path,
    *,
    config: TrainConfig,
    model: nn.Module,
    pipeline: SimpleNamespace | None,
    runtime: SimpleNamespace | None = None,
    run_support: SimpleNamespace | None = None,
    model_artifacts: SimpleNamespace | None = None,
    distributed: bool = False,
    extra_kwargs: dict[str, object] | None = None,
    extra_patches: list[object] | None = None,
):
    rt = runtime if runtime is not None else _make_mock_runtime()
    ma = model_artifacts if model_artifacts is not None else _make_mock_model_artifacts(model)
    rs = run_support if run_support is not None else _make_run_support()
    ckpt_services = SimpleNamespace(async_checkpointer=MagicMock(), calibration_tracker=None)
    def epoch_rep_side_effect(**kw: object) -> SimpleNamespace:
        epoch_num = int(kw["epoch"])  # type: ignore[arg-type]
        return SimpleNamespace(
            skip_checkpoint_on_regression=False,
            epochs_completed=epoch_num + 1,
            epoch_record={"epoch": epoch_num + 1},
        )

    patches = [
        patch.object(train_mod, "run_pre_training_validation"),
        patch.object(train_mod, "validate_training_data"),
        patch.object(train_mod, "initialize_training_runtime_setup", return_value=rt),
        patch.object(train_mod, "prepare_dataset_metadata_context", return_value=_make_mock_metadata()),
        patch.object(train_mod, "prepare_training_model_artifacts", return_value=ma),
        patch.object(train_mod, "initialize_checkpoint_services", return_value=ckpt_services),
        patch.object(train_mod, "prepare_training_data_pipeline", return_value=pipeline),
        patch.object(train_mod, "initialize_training_run_support", return_value=rs),
        patch.object(train_mod, "maybe_run_lr_finder"),
        patch.object(train_mod, "handle_epoch_reporting_and_feedback", side_effect=epoch_rep_side_effect),
        patch.object(train_mod, "save_periodic_checkpoint", return_value=str(tmp_path / "ckpt.pth")),
        patch.object(train_mod, "save_best_model_artifacts"),
        patch.object(train_mod, "save_early_stop_artifacts", return_value=str(tmp_path / "early.pth")),
        patch.object(train_mod, "finalize_training_checkpoints", return_value=str(tmp_path / "final.pth")),
        patch.object(train_mod, "HAS_EVENT_BUS", False),
        patch.object(train_mod, "HAS_PROMETHEUS", False),
        patch.object(torch.backends.mps, "is_available", return_value=False),
        patch.object(torch.cuda, "is_available", return_value=False),
    ]
    if extra_patches:
        patches.extend(extra_patches)

    from contextlib import ExitStack

    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        result = train_model(
            config=config,
            data_path=str(tmp_path / "dummy.npz"),
            save_path=str(tmp_path / "best.pth"),
            checkpoint_dir=str(tmp_path / "ckpts"),
            distributed=distributed,
            enable_outcome_weighted_policy=False,
            enable_quality_weighting=rt.quality_trainer is not None,
            use_integrated_enhancements=False,
            enable_graceful_shutdown=False,
            **(extra_kwargs or {}),
        )
    return result, ckpt_services, ma


# =============================================================================
# 1. Quality-weighted scalar value loss (B, 1) - (B,) outer-broadcast corruption
# =============================================================================


class TestQualityWeightedScalarValueLoss:
    """Scalar value_pred (B, 1) minus value_targets (B,) must NOT broadcast into (B, B)."""

    def test_perfect_scalar_predictions_have_zero_value_loss_with_quality_weighting(
        self, tmp_path: Path
    ) -> None:
        # Build a model whose value_pred[:, 0] exactly equals value_targets ([+1, -1, +1, -1])
        class ExactValueModel(nn.Module):
            policy_size = 8

            def __init__(self) -> None:
                super().__init__()
                self.bias = nn.Parameter(torch.zeros(1))
                self.pol = nn.Linear(4, 8)

            def forward(self, features: torch.Tensor, globals_vec: torch.Tensor):
                # globals_vec[:, 0] stores the exact scalar target (+1/-1)
                v = globals_vec[:, 0:1] + self.bias * 0.0  # shape (B, 1)
                return v, self.pol(globals_vec)

        feats = torch.zeros(4, 4, 8, 8)
        targets = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float32)  # shape (4,)
        globs = torch.zeros(4, 4)
        globs[:, 0] = targets
        # Zero policy targets so total loss is purely value_weight * value_loss
        pol_targets = torch.zeros(4, 8)

        ds = TensorDataset(feats, globs, targets, pol_targets)
        loader = DataLoader(ds, batch_size=4, shuffle=False)

        quality_trainer = SimpleNamespace(
            ranking_weight=0.0,
            ranking_margin=0.1,
            quality_weight=0.5,
            min_quality_weight=0.2,
            quality_stats={},
        )

        config = TrainConfig(
            board_type=BoardType.SQUARE8,
            epochs_per_iter=1,
            batch_size=4,
            value_weight=1.0,
            policy_weight=0.0,
            entropy_weight=0.0,
        )
        model = ExactValueModel()
        result, _, _ = _run_patched_train(
            tmp_path,
            config=config,
            model=model,
            pipeline=_make_mock_pipeline(train_loader=loader, val_loader=loader),
            runtime=_make_mock_runtime(quality_trainer=quality_trainer),
        )

        # With (B,1)-(B,) broadcasting bug, train loss was ~2.0 instead of 0.0!
        assert result["final_train_loss"] == pytest.approx(0.0, abs=1e-5)


class TestQualityWeightWithoutPolicyTarget:
    """A sample without a policy target has nothing that could be rated as sharp: it counts normally."""

    @staticmethod
    def _run(tmp_path: Path, pol_targets: torch.Tensor, *, ranking_weight: float = 0.0):
        """One step on a batch in which only the first value is wrong, by 1. Returns the loss and the statistics."""
        rows = pol_targets.shape[0]
        targets = torch.zeros(rows)
        targets[0] = 1.0
        loader = DataLoader(
            TensorDataset(torch.zeros(rows, 4, 8, 8), torch.zeros(rows, 4), targets, pol_targets), batch_size=rows
        )
        quality_trainer = SimpleNamespace(
            ranking_weight=ranking_weight,
            ranking_margin=5.0,
            quality_weight=0.5,
            min_quality_weight=0.1,
            quality_stats={},
        )
        config = TrainConfig(
            board_type=BoardType.SQUARE8,
            epochs_per_iter=1,
            batch_size=rows,
            value_weight=1.0,
            policy_weight=0.0,
            entropy_weight=0.0,
        )
        result, _, _ = _run_patched_train(
            tmp_path,
            config=config,
            model=_TinyValuePolicyModel(constant_value=0.0),
            pipeline=_make_mock_pipeline(train_loader=loader, val_loader=loader),
            runtime=_make_mock_runtime(quality_trainer=quality_trainer),
        )
        return result["final_train_loss"], quality_trainer.quality_stats

    def test_its_value_counts_once(self, tmp_path: Path) -> None:
        pol_targets = torch.zeros(4, 8)
        pol_targets[1, 0] = 1.0  # sharp
        pol_targets[2, :2] = 0.5
        pol_targets[3, :] = 1 / 8  # flat
        loss, _ = self._run(tmp_path, pol_targets)
        assert loss == pytest.approx(1 / 4)

    def test_a_sharp_target_still_counts_more(self, tmp_path: Path) -> None:
        pol_targets = torch.zeros(2, 8)
        pol_targets[0, 0] = 1.0  # sharp: score 1
        pol_targets[1, :] = 1 / 8  # flat: score 0, raised to 0.1
        loss, _ = self._run(tmp_path, pol_targets)
        assert loss == pytest.approx((0.5 * 1.0 / 0.55 + 0.5) / 2, rel=1e-4)

    def test_it_is_not_ranked_against_the_others(self, tmp_path: Path) -> None:
        pol_targets = torch.zeros(2, 8)
        pol_targets[1, :] = 1 / 8
        _, stats = self._run(tmp_path, pol_targets, ranking_weight=0.1)
        assert stats["ranking_loss"] == 0.0


# =============================================================================
# 2. Streaming gradient accumulation len(generator) crash
# =============================================================================


class TestStreamingGradientAccumulation:
    """Streaming loaders yield generators with no __len__; accumulation_steps > 1 must not crash."""

    def test_streaming_with_gradient_accumulation_steps_gt_1_succeeds(
        self, tmp_path: Path
    ) -> None:
        class FakeStreamingLoader:
            has_multi_player_values = False
            holdout = "val"

            def __init__(self, n_batches: int) -> None:
                self._n = n_batches

            def set_epoch(self, epoch: int) -> None:
                pass

            def __len__(self) -> int:
                return self._n

            def __iter__(self):
                for _ in range(self._n):
                    feats = torch.zeros(2, 4, 8, 8)
                    globs = torch.zeros(2, 4)
                    vals = torch.ones(2)
                    pols = torch.zeros(2, 8)
                    pols[:, 0] = 1.0
                    yield (feats, globs), (vals, pols)

        config = TrainConfig(
            board_type=BoardType.SQUARE8,
            epochs_per_iter=1,
            batch_size=2,
        )
        config.use_prefetch = False
        config.gradient_accumulation_steps = 3  # Not dividing 2 batches evenly

        model = _TinyValuePolicyModel()
        stream_loader = FakeStreamingLoader(n_batches=2)
        result, _, _ = _run_patched_train(
            tmp_path,
            config=config,
            model=model,
            pipeline=_make_mock_pipeline(
                use_streaming=True,
                train_streaming_loader=stream_loader,
                val_streaming_loader=stream_loader,
            ),
        )
        assert result["epochs_completed"] == 1


# =============================================================================
# 3. Anomaly detector must block backward/optimizer.step BEFORE weight corruption
# =============================================================================


class TestAnomalyDetectorPreBackwardGuard:
    """When anomaly_detector flags a batch, optimizer.step() must NOT run and corrupt weights."""

    def test_anomalous_batch_skips_backward_and_optimizer_step(self, tmp_path: Path) -> None:
        feats = torch.ones(2, 4, 8, 8)
        globs = torch.ones(2, 4)
        vals = torch.tensor([float("nan"), float("nan")])  # Produces NaN value_loss
        pols = torch.zeros(2, 8)
        pols[:, 0] = 1.0
        ds = TensorDataset(feats, globs, vals, pols)
        loader = DataLoader(ds, batch_size=2, shuffle=False)

        val_ds = TensorDataset(feats, globs, torch.ones(2), pols)
        val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

        model = _TinyValuePolicyModel()
        initial_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}

        anomaly_detector = MagicMock()
        anomaly_detector.check_loss.return_value = True
        anomaly_detector.get_summary.return_value = {
            "consecutive_anomalies": 1,
            "total_anomalies": 1,
        }

        config = TrainConfig(board_type=BoardType.SQUARE8, epochs_per_iter=1, batch_size=2)
        _run_patched_train(
            tmp_path,
            config=config,
            model=model,
            pipeline=_make_mock_pipeline(train_loader=loader, val_loader=val_loader),
            run_support=_make_run_support(anomaly_detector=anomaly_detector),
        )

        # Weights must remain finite and untouched (no NaN weight corruption!)
        for k, v in model.state_dict().items():
            assert torch.all(torch.isfinite(v)), f"Parameter {k} corrupted with NaN/Inf!"
            assert torch.equal(v, initial_weights[k]), f"Parameter {k} was stepped despite anomaly!"


# =============================================================================
# 4. All-NaN policy_pred diagnostic crash
# =============================================================================


class TestAllNanPolicyPredDiagnostic:
    """All-NaN policy_pred must raise ValueError cleanly instead of RuntimeError on empty .min()."""

    def test_all_nan_policy_pred_raises_value_error_not_runtime_error(
        self, tmp_path: Path
    ) -> None:
        feats = torch.zeros(2, 4, 8, 8)
        globs = torch.zeros(2, 4)
        vals = torch.ones(2)
        pols = torch.zeros(2, 8)
        pols[:, 0] = 1.0
        loader = DataLoader(TensorDataset(feats, globs, vals, pols), batch_size=2)

        model = _TinyValuePolicyModel(nan_policy=True)
        config = TrainConfig(board_type=BoardType.SQUARE8, epochs_per_iter=1, batch_size=2)

        with pytest.raises(ValueError, match="NaN/Inf in policy predictions"):
            _run_patched_train(
                tmp_path,
                config=config,
                model=model,
                pipeline=_make_mock_pipeline(train_loader=loader, val_loader=loader),
            )


# =============================================================================
# 5. Validation policy accuracy ignores zero-policy (value-only) samples
# =============================================================================


class TestValidationPolicyAccuracyMasking:
    """Zero-policy samples must not be scored as target move index 0."""

    def test_zero_policy_samples_excluded_from_val_policy_accuracy(
        self, tmp_path: Path
    ) -> None:
        class PredictIndexTwoModel(nn.Module):
            policy_size = 8

            def __init__(self) -> None:
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))

            def forward(self, features: torch.Tensor, globals_vec: torch.Tensor):
                b = features.size(0)
                v = torch.zeros(b, 1) + self.dummy * 0.0
                logits = torch.full((b, 8), -5.0)
                logits[:, 2] = 5.0  # Always predicts index 2
                return v, logits + self.dummy * 0.0

        feats = torch.zeros(4, 4, 8, 8)
        globs = torch.zeros(4, 4)
        vals = torch.zeros(4)
        # 1 valid policy sample with target at index 2; 3 value-only samples with all-zero policy
        pols = torch.zeros(4, 8)
        pols[0, 2] = 1.0
        loader = DataLoader(TensorDataset(feats, globs, vals, pols), batch_size=4)

        observed_accs: list[float] = []

        def capture_report(**kw):
            observed_accs.append(kw["avg_policy_accuracy"])
            return SimpleNamespace(
                skip_checkpoint_on_regression=False,
                epochs_completed=kw["epoch"] + 1,
                epoch_record={"epoch": kw["epoch"] + 1},
            )

        config = TrainConfig(board_type=BoardType.SQUARE8, epochs_per_iter=1, batch_size=4)
        _run_patched_train(
            tmp_path,
            config=config,
            model=PredictIndexTwoModel(),
            pipeline=_make_mock_pipeline(train_loader=loader, val_loader=loader),
            extra_patches=[
                patch.object(
                    train_mod,
                    "handle_epoch_reporting_and_feedback",
                    side_effect=capture_report,
                ),
            ],
        )

        # 1 out of 1 valid policy samples matched (1.0), NOT 1 out of 4 (0.25)!
        assert observed_accs == [pytest.approx(1.0)]


# =============================================================================
# 6. TRAINING_SUMMARY and TRAINING_COMPLETED report the samples and the games
# =============================================================================


class TestTrainingSummarySampleCounts:
    """Both must use pipeline_context.total_samples and num_games, not 0 or the number of files."""

    @pytest.mark.parametrize("num_games, printed", [(7, "7"), (None, "unknown")])
    def test_training_summary_prints_nonzero_samples_and_games(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], num_games: int | None, printed: str
    ) -> None:
        feats = torch.zeros(2, 4, 8, 8)
        globs = torch.zeros(2, 4)
        vals = torch.ones(2)
        pols = torch.zeros(2, 8)
        pols[:, 0] = 1.0
        loader = DataLoader(TensorDataset(feats, globs, vals, pols), batch_size=2)

        config = TrainConfig(board_type=BoardType.SQUARE8, epochs_per_iter=1, batch_size=2)
        router = MagicMock()
        _run_patched_train(
            tmp_path,
            config=config,
            model=_TinyValuePolicyModel(),
            pipeline=_make_mock_pipeline(
                train_loader=loader,
                val_loader=loader,
                total_samples=1234,
                num_games=num_games,
            ),
            extra_patches=[
                patch.object(train_mod, "HAS_EVENT_BUS", True),
                patch.object(train_mod, "get_router", return_value=router),
            ],
        )

        captured = capsys.readouterr().out
        assert f"samples=1234 games={printed} " in captured

        events = [call.args[0] for call in router.publish_sync.call_args_list]
        completed = [e.payload for e in events if e.event_type == train_mod.DataEventType.TRAINING_COMPLETED]
        assert completed
        for payload in completed:
            assert (payload["training_samples"], payload["training_games"]) == (1234, num_games)


# =============================================================================
# 7. Early-stop event uses canonical board_type.value (square8_2p)
# =============================================================================


class TestEarlyStopEventConfigKey:
    """TRAINING_EARLY_STOPPED must emit 'square8_2p', not 'BoardType.SQUARE8_2p'."""

    def test_early_stop_emits_canonical_board_type_value(self, tmp_path: Path) -> None:
        feats = torch.zeros(2, 4, 8, 8)
        globs = torch.zeros(2, 4)
        vals = torch.ones(2)
        pols = torch.zeros(2, 8)
        pols[:, 0] = 1.0
        loader = DataLoader(TensorDataset(feats, globs, vals, pols), batch_size=2)

        early_stopper = MagicMock()
        early_stopper.should_stop.return_value = True
        early_stopper.best_loss = 0.25
        early_stopper.best_elo = float("-inf")
        early_stopper.counter = 5

        emitted_keys: list[str] = []

        async def fake_emit(**kw):
            emitted_keys.append(kw["config_key"])

        config = TrainConfig(board_type=BoardType.SQUARE8, epochs_per_iter=1, batch_size=2)
        model = _TinyValuePolicyModel()
        _run_patched_train(
            tmp_path,
            config=config,
            model=model,
            pipeline=_make_mock_pipeline(train_loader=loader, val_loader=loader),
            model_artifacts=_make_mock_model_artifacts(model, early_stopper=early_stopper),
            extra_patches=[
                patch.object(train_mod, "MIN_TRAINING_EPOCHS", 0),
                patch("app.coordination.event_router.emit_training_early_stopped", side_effect=fake_emit),
            ],
        )

        assert emitted_keys == ["square8_2p"]


# =============================================================================
# 8. Empty pipeline returns structured dict & cleans up DDP / async checkpointer
# =============================================================================


class TestEmptyPipelineAndCleanupLifecycle:
    """pipeline_context=None must return a dict and tear down DDP/async_checkpointer."""

    def test_pipeline_none_returns_dict_and_cleans_up_resources(self, tmp_path: Path) -> None:
        config = TrainConfig(board_type=BoardType.SQUARE8, epochs_per_iter=1, batch_size=2)
        model = _TinyValuePolicyModel()
        cleanup_mock = MagicMock()

        result, ckpt_services, _ = _run_patched_train(
            tmp_path,
            config=config,
            model=model,
            pipeline=None,
            distributed=True,
            extra_patches=[
                patch.object(train_mod, "setup_distributed"),
                patch.object(train_mod, "get_world_size", return_value=2),
                patch.object(train_mod, "get_rank", return_value=0),
                patch.object(train_mod, "is_main_process", return_value=True),
                patch.object(train_mod, "seed_everything"),
                patch.object(train_mod, "cleanup_distributed", cleanup_mock),
            ],
        )

        assert isinstance(result, dict)
        assert result["epochs_completed"] == 0
        ckpt_services.async_checkpointer.shutdown.assert_called_once()
        cleanup_mock.assert_called_once()


# =============================================================================
# 9. Gauntlet feedback / plateau scheduler NaN/negative guards
# =============================================================================


class TestFeedbackAndSchedulerGuards:
    """NaN/negative gauntlet LR updates must be ignored rather than corrupting optimizer LR."""

    def test_nan_and_negative_gauntlet_lr_updates_are_ignored(self, tmp_path: Path) -> None:
        feats = torch.zeros(2, 4, 8, 8)
        globs = torch.zeros(2, 4)
        vals = torch.ones(2)
        pols = torch.zeros(2, 8)
        pols[:, 0] = 1.0
        loader = DataLoader(TensorDataset(feats, globs, vals, pols), batch_size=2)

        model = _TinyValuePolicyModel()
        ma = _make_mock_model_artifacts(model, lr=0.01)
        config = TrainConfig(board_type=BoardType.SQUARE8, epochs_per_iter=1, batch_size=2)

        bad_updates = {
            "learning_rate": {"value": float("nan"), "reason": "bad_nan"},
            "lr_multiplier": {"value": -2.0, "reason": "bad_neg"},
        }
        _run_patched_train(
            tmp_path,
            config=config,
            model=model,
            pipeline=_make_mock_pipeline(train_loader=loader, val_loader=loader),
            model_artifacts=ma,
            extra_patches=[
                patch(
                    "app.coordination.gauntlet_feedback_controller.get_pending_hyperparameter_updates",
                    return_value=bad_updates,
                ),
            ],
        )

        assert ma.optimizer.param_groups[0]["lr"] == pytest.approx(0.01)


def test_skipped_window_start_does_not_reuse_stepped_gradients(tmp_path: Path) -> None:
    config = TrainConfig(board_type=BoardType.SQUARE8, epochs_per_iter=1, batch_size=2)
    config.use_prefetch = False
    config.gradient_accumulation_steps = 2
    data = TensorDataset(torch.zeros(8, 4, 8, 8), torch.zeros(8, 4), torch.ones(8), torch.zeros(8, 8))
    loader = DataLoader(data, batch_size=2)
    support = _make_run_support()
    allowed = iter([True, True, False, True])
    support.training_breaker = MagicMock()
    support.training_breaker.can_execute.side_effect = lambda key: (
        next(allowed) if key == "batch_processing" else True
    )
    model = _TinyValuePolicyModel()
    pending = []

    def observe(module, inputs):
        if module.training:
            pending.append(module.val_head.bias.grad is not None)

    model.register_forward_pre_hook(observe)
    _run_patched_train(
        tmp_path,
        config=config,
        model=model,
        pipeline=_make_mock_pipeline(train_loader=loader, val_loader=loader),
        run_support=support,
    )
    # The first two batches accumulate normally. Batch 2 is blocked before
    # the window reset, so batch 3 must start without the previous update.
    assert pending == [False, True, False]


@pytest.mark.parametrize("mass", [float("nan"), float("inf"), 0.2, 2.0])
def test_bad_policy_target_stops_before_forward(tmp_path: Path, mass: float) -> None:
    config = TrainConfig(board_type=BoardType.SQUARE8, epochs_per_iter=1, batch_size=2)
    config.use_prefetch = False
    policy = torch.zeros(2, 8)
    policy[1, 0] = mass
    data = TensorDataset(torch.zeros(2, 4, 8, 8), torch.zeros(2, 4), torch.ones(2), policy)
    loader = DataLoader(data, batch_size=2)
    model = _TinyValuePolicyModel()
    with patch.object(model, "forward", side_effect=AssertionError("forward reached")):
        with pytest.raises(ValueError, match="Policy targets"):
            _run_patched_train(
                tmp_path,
                config=config,
                model=model,
                pipeline=_make_mock_pipeline(train_loader=loader, val_loader=loader),
            )
