"""Regression tests for app/training/model_factory.py and app/training/train_step.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from app.ai.neural_net import HexNeuralNet_v4, HexNeuralNet_v5_Heavy
from app.models import BoardType
from app.training.model_factory import (
    ModelConfig,
    compute_in_channels,
    create_model,
    get_effective_architecture,
    validate_model_value_head,
)
from app.training.train_step import (
    TrainStepConfig,
    TrainStepContext,
    compute_policy_loss,
    compute_value_loss,
    run_training_step,
    validate_policy_targets,
)

# =============================================================================
# train_step.py regression tests
# =============================================================================


class TestTrainStepLiveBugs:
    """Tests for scalar 2D value_targets slice, masked outcome policy NaN, grad accum, rank_loss=0, NaN value_pred."""

    def test_compute_value_loss_scalar_slices_2d_multiplayer_targets(self) -> None:
        """When use_multi_player=False with 2D value_targets (B, 4), must slice [:, 0] instead of crashing."""
        value_pred = torch.tensor([[1.0], [-1.0], [0.5], [0.0]])
        # Player 1 target matches value_pred exactly; other player slots differ
        value_targets = torch.tensor(
            [
                [1.0, -1.0, -1.0, -1.0],
                [-1.0, 1.0, 0.0, 0.0],
                [0.5, -0.5, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )

        loss = compute_value_loss(
            value_pred=value_pred,
            value_targets=value_targets,
            num_players=4,
            use_multi_player=False,
            value_criterion=nn.MSELoss(),
            device=torch.device("cpu"),
        )

        assert torch.isfinite(loss)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)

    def test_outcome_weighted_policy_loss_with_masked_logits_does_not_produce_nan(self) -> None:
        """0.0 * -inf on masked spatial policy heads must NOT produce NaN when outcome weighting is enabled."""
        policy_pred = torch.tensor(
            [
                [-1e9, 2.0, 1.0, -1e9],
                [-1e9, 0.5, 1.5, -1e9],
            ],
            requires_grad=True,
        )
        policy_targets = torch.tensor(
            [
                [0.0, 0.7, 0.3, 0.0],
                [0.0, 0.2, 0.8, 0.0],
            ]
        )
        value_targets = torch.tensor([1.0, -1.0])
        config = TrainStepConfig(
            enable_outcome_weighted_policy=True,
            outcome_weight_scale=0.5,
        )

        loss, _log_probs = compute_policy_loss(
            policy_pred, policy_targets, config, value_targets, torch.device("cpu")
        )

        assert torch.isfinite(loss), f"Expected finite loss, got {loss}"
        loss.backward()
        assert policy_pred.grad is not None
        assert torch.all(torch.isfinite(policy_pred.grad))

    def test_gradient_accumulation_does_not_wipe_grads_after_skipped_batch(self) -> None:
        """Skipping a batch mid-accumulation must NOT zero accumulated gradients on the next even batch_idx."""

        class TinyModel(nn.Module):
            policy_size = 4

            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.zeros(1))

            def forward(self, features: torch.Tensor, globals_vec: torch.Tensor):
                b = features.size(0)
                v = self.w.expand(b, 1)
                p = torch.zeros(b, 4) + self.w * 0.0
                return v, p

        model = TinyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        breaker = MagicMock()
        # Batch 0 allowed, Batch 1 skipped by breaker, Batch 2 allowed
        breaker.can_execute.side_effect = [True, False, True]

        config = TrainStepConfig(
            gradient_accumulation_steps=2,
            policy_weight=0.0,
            value_weight=1.0,
            gradient_clip_max_norm=100.0,
        )
        ctx = TrainStepContext(
            model=model,
            optimizer=optimizer,
            device=torch.device("cpu"),
            config=config,
            training_breaker=breaker,
        )

        def make_batch(target_val: float):
            return (
                torch.zeros(2, 1, 2, 2),
                torch.zeros(2, 4),
                torch.full((2,), target_val),
                torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
            )

        # Batch 0: w=0, target=+2 -> loss=4 -> scaled by /2 -> grad = -2
        r0 = run_training_step(ctx, make_batch(2.0), batch_idx=0)
        assert not r0.skipped
        assert r0.grad_norm is None  # Still accumulating

        # Batch 1: skipped by circuit breaker
        r1 = run_training_step(ctx, make_batch(0.0), batch_idx=1)
        assert r1.skipped

        # Batch 2 (even batch_idx=2!): w=0, target=0 -> grad = 0.
        # If batch 2 mistakenly zeroed grads on batch_idx % 2 == 0, total grad would be 0
        # and model.w would stay 0.0 instead of stepping to +2.0!
        r2 = run_training_step(ctx, make_batch(0.0), batch_idx=2)
        assert not r2.skipped
        assert r2.grad_norm is not None
        assert model.w.item() == pytest.approx(2.0, abs=1e-5)

    def test_gradient_surgeon_receives_scaled_task_losses_under_accumulation(self) -> None:
        """When gradient_accumulation_steps > 1, task_losses passed to gradient_surgeon must be divided by accum_steps."""

        class TinyModel(nn.Module):
            policy_size = 4

            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.zeros(1))

            def forward(self, features: torch.Tensor, globals_vec: torch.Tensor):
                b = features.size(0)
                return self.w.expand(b, 1), torch.zeros(b, 4) + self.w * 0.0

        seen_value_losses: list[float] = []
        surgeon = MagicMock()

        def fake_surgery(model, task_losses):
            seen_value_losses.append(float(task_losses["value"].item()))
            sum(task_losses.values()).backward()

        surgeon.apply_surgery.side_effect = fake_surgery

        model = TinyModel()
        ctx = TrainStepContext(
            model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            device=torch.device("cpu"),
            config=TrainStepConfig(gradient_accumulation_steps=4, policy_weight=0.0),
            gradient_surgeon=surgeon,
        )
        batch = (
            torch.zeros(2, 1, 2, 2),
            torch.zeros(2, 4),
            torch.full((2,), 2.0),  # MSE = 4.0 -> scaled by /4 => 1.0
            torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        )
        run_training_step(ctx, batch, batch_idx=0)
        assert seen_value_losses == [pytest.approx(1.0, abs=1e-5)]

    def test_run_training_step_preserves_zero_rank_loss_instead_of_none(self) -> None:
        """When rank_loss tensor is 0.0, result.rank_loss must be 0.0 (not None)."""

        class RankModel(nn.Module):
            policy_size = 4

            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.zeros(1))

            def forward(self, features: torch.Tensor, globals_vec: torch.Tensor):
                b = features.size(0)
                v = torch.tensor([[1.0, -1.0]]).expand(b, 2) + self.w * 0.0
                p = torch.zeros(b, 4) + self.w * 0.0
                # Exact rank distribution: player 0 is rank 0 (prob 1), player 1 is rank 1 (prob 1)
                rank_dist = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]).expand(b, 2, 2) + self.w * 0.0
                return v, p, rank_dist

        model = RankModel()
        ctx = TrainStepContext(
            model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            device=torch.device("cpu"),
            config=TrainStepConfig(use_multi_player_loss=True, num_players=2),
        )
        batch = (
            torch.zeros(2, 1, 2, 2),
            torch.zeros(2, 4),
            torch.tensor([[1.0, -1.0], [1.0, -1.0]]),
            torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        )
        res = run_training_step(ctx, batch, batch_idx=0)
        assert res.rank_loss is not None
        assert res.rank_loss == pytest.approx(0.0, abs=1e-6)

    def test_run_training_step_skips_nan_value_pred_without_corrupting_weights(self) -> None:
        """NaN value_pred must skip the batch cleanly rather than corrupting model weights."""

        class NanValueModel(nn.Module):
            policy_size = 4

            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.ones(1))

            def forward(self, features: torch.Tensor, globals_vec: torch.Tensor):
                b = features.size(0)
                return torch.full((b, 1), float("nan")) * self.w, torch.zeros(b, 4) + self.w

        model = NanValueModel()
        ctx = TrainStepContext(
            model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
            device=torch.device("cpu"),
            config=TrainStepConfig(),
        )
        batch = (
            torch.zeros(2, 1, 2, 2),
            torch.zeros(2, 4),
            torch.ones(2),
            torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        )
        res = run_training_step(ctx, batch, batch_idx=0)
        assert res.skipped is True
        assert res.error is not None
        assert torch.isfinite(model.w).all()
        assert model.w.item() == pytest.approx(1.0)

    def test_validate_policy_targets_rejects_nan_and_train_step_config_validates_bounds(
        self,
    ) -> None:
        """NaN policy targets must raise ValueError, and invalid TrainStepConfig must fail fast."""
        nan_targets = torch.tensor([[float("nan"), 1.0, 0.0, 0.0]])
        valid_mask = torch.tensor([True])
        with pytest.raises(ValueError, match="NaN/Inf"):
            validate_policy_targets(nan_targets, valid_mask, batch_idx=0)

        for bad_kwargs in (
            {"gradient_accumulation_steps": 0},
            {"gradient_accumulation_steps": -2},
            {"policy_label_smoothing": -0.1},
            {"policy_label_smoothing": 1.5},
            {"policy_label_smoothing": float("nan")},
            {"gradient_clip_max_norm": -1.0},
            {"policy_weight": -0.5},
            {"value_weight": float("nan")},
            {"num_players": 0},
        ):
            with pytest.raises(ValueError):
                TrainStepConfig(**bad_kwargs)  # type: ignore[arg-type]


# =============================================================================
# model_factory.py regression tests
# =============================================================================


class TestModelFactoryLiveBugs:
    """Tests for RingRiftCNN_v2 num_players, Hex v4/v5 creation, in_channels, arch defaults, and Sequential value_head."""

    def test_create_model_square_v2_preserves_3p_and_4p_num_players(self) -> None:
        """RingRiftCNN_v2 must honor config.num_players=3/4 even when multi_player=False."""
        cfg = ModelConfig(
            board_type=BoardType.SQUARE8,
            board_size=8,
            policy_size=64,
            in_channels=56,
            history_length=3,
            num_players=3,
            multi_player=False,
            model_version="v2",
            num_res_blocks=1,
            num_filters=16,
        )
        model = create_model(cfg)
        assert model.num_players == 3
        validate_model_value_head(model, expected_players=3)

    def test_create_model_hex_v4_and_v5_heavy_instantiate_requested_architecture(self) -> None:
        """Hex v4 and v5-heavy must instantiate HexNeuralNet_v4 / HexNeuralNet_v5_Heavy, not HexNeuralNet_v2."""
        cfg_v4 = ModelConfig(
            board_type=BoardType.HEX8,
            board_size=9,
            policy_size=4500,
            in_channels=64,
            history_length=3,
            num_players=2,
            model_version="v4",
            num_res_blocks=1,
            num_filters=16,
        )
        m_v4 = create_model(cfg_v4)
        assert isinstance(m_v4, HexNeuralNet_v4)

        cfg_v5 = ModelConfig(
            board_type=BoardType.HEX8,
            board_size=9,
            policy_size=4500,
            in_channels=56,
            history_length=3,
            num_players=2,
            model_version="v5-heavy",
            num_res_blocks=2,
            num_filters=16,
        )
        m_v5 = create_model(cfg_v5)
        assert isinstance(m_v5, HexNeuralNet_v5_Heavy)

    def test_compute_in_channels_and_effective_architecture_for_v4_and_v5(self) -> None:
        """compute_in_channels and get_effective_architecture must match train.py contracts for v4/v5."""
        assert compute_in_channels(BoardType.HEX8, history_length=3, model_version="v2") == 40
        assert compute_in_channels(BoardType.HEX8, history_length=3, model_version="v3") == 64
        assert compute_in_channels(BoardType.HEX8, history_length=3, model_version="v4") == 64
        assert compute_in_channels(BoardType.HEX8, history_length=3, model_version="v5-heavy") == 64

        assert get_effective_architecture("v4", BoardType.HEX8) == (13, 128)
        assert get_effective_architecture("v5-heavy", BoardType.SQUARE8) == (11, 160)
        assert get_effective_architecture("v5-heavy-large", BoardType.HEX8) == (20, 256)

    def test_validate_model_value_head_checks_linear_before_tanh_in_sequential(self) -> None:
        """nn.Sequential(..., nn.Linear(16, 2), nn.Tanh()) must fail validation when expected_players=4."""

        class SeqValueHeadModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.value_head = nn.Sequential(
                    nn.Linear(16, 8),
                    nn.ReLU(),
                    nn.Linear(8, 2),
                    nn.Tanh(),
                )

        model = SeqValueHeadModel()
        with pytest.raises(ValueError, match="value_head output mismatch"):
            validate_model_value_head(model, expected_players=4)

        # Matching expected_players=2 passes cleanly
        validate_model_value_head(model, expected_players=2)

    def _prepare(self, tmp_path, fake_model, ckpt_file, *, initial=True, strict=False):
        from app.training.config import TrainConfig
        from app.training.model_factory import prepare_training_model_artifacts

        cfg = TrainConfig(board_type=BoardType.HEX8, epochs_per_iter=1, batch_size=4)
        with (
            patch("app.training.model_factory.create_training_model", return_value=fake_model),
            patch(
                "app.ai.neural_net.architecture_registry.get_encoder_version_from_checkpoint",
                return_value="v2",
            ),
            patch(
                "app.ai.neural_net.architecture_registry.get_model_version_from_checkpoint",
                return_value="v2",
            ),
        ):
            return prepare_training_model_artifacts(
                config=cfg,
                model_version="v2",
                model_type="cnn",
                board_size=9,
                policy_size=64,
                num_players=2,
                encoding_channels=40,
                hex_radius=4,
                hex_num_players=2,
                use_hex_model=True,
                use_hex_v3=False,
                use_hex_v4=False,
                use_hex_v5=False,
                use_hex_v5_large=False,
                detected_num_heuristics=None,
                effective_blocks=1,
                effective_filters=8,
                multi_player=False,
                dropout=0.0,
                config_feature_version=2,
                distributed=False,
                is_main=True,
                device=torch.device("cpu"),
                enhancements_manager=None,
                gradient_checkpointing=False,
                auto_tune_batch_size=False,
                target_memory_fraction=None,
                safe_mode=False,
                save_path=str(tmp_path / "unused.pth" if initial else ckpt_file),
                init_weights_path=str(ckpt_file) if initial else None,
                init_weights_strict=strict,
                resume_path=None,
                find_unused_parameters=False,
                warmup_epochs=0,
                lr_scheduler=None,
                lr_min=1e-6,
                lr_t0=10,
                lr_t_mult=2,
                freeze_policy=False,
                early_stopping_patience=0,
                elo_early_stopping_patience=0,
                elo_min_improvement=5.0,
                checkpoint_dir=str(tmp_path / "ckpts"),
                data_path_str="dummy.npz",
                has_training_enhancements=False,
                evaluation_feedback_handler_cls=None,
            )

    def test_prepare_training_model_artifacts_does_not_swallow_value_head_mismatch_after_load(
        self, tmp_path
    ) -> None:
        """Value head mismatch after loading init_weights must raise ValueError, not be silently swallowed."""
        ckpt_file = tmp_path / "init.pth"
        ckpt_file.write_bytes(b"placeholder")
        fake_model = _TinyNetwork()

        def corrupt_value_head(*args, **kwargs):
            fake_model.num_players = 4
            return {"missing_keys": [], "unexpected_keys": []}

        with (
            patch("app.training.checkpointing.load_weights_only", side_effect=corrupt_value_head),
            pytest.raises(ValueError, match="Model value head mismatch"),
        ):
            self._prepare(tmp_path, fake_model, ckpt_file)

    @pytest.mark.parametrize("source", ["transfer", "strict", "save", "public"])
    def test_rejected_weights_leave_every_parameter_and_buffer_fresh(self, tmp_path, source):
        from app.training.model_factory import load_model_weights

        model = _TinyNetwork()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        # A compatible trunk is copied before PyTorch reports the incompatible head,
        # even when strict=False. The fallback must not train on that partial copy.
        weights = {k: torch.full_like(v, 7) for k, v in before.items()}
        weights["value_fc2.weight"] = torch.ones(4, 8)
        path = tmp_path / "mixed.pth"
        torch.save({"model_state_dict": weights}, path)
        if source == "public":
            assert not load_model_weights(model, str(path), torch.device("cpu"))
        else:
            artifacts = self._prepare(
                tmp_path, model, path, initial=source != "save", strict=source == "strict"
            )
            assert artifacts.model is model
        for name, value in model.state_dict().items():
            assert torch.equal(value, before[name]), name

    def test_failed_restore_cannot_report_a_fresh_start(self, tmp_path):
        from app.training.model_factory import load_model_weights

        model = _TinyNetwork()
        path = tmp_path / "init.pth"
        torch.save(model.state_dict(), path)
        with (
            patch.object(
                model, "load_state_dict",
                side_effect=[RuntimeError("load failed"), RuntimeError("restore failed")],
            ),
            pytest.raises(RuntimeError, match="restore failed"),
        ):
            load_model_weights(model, str(path), torch.device("cpu"))

    @pytest.mark.parametrize("initial", [True, False])
    def test_accepted_weights_stay_loaded(self, tmp_path, initial):
        model = _TinyNetwork()
        bias = model.value_fc2.bias.detach().clone()
        weights = {k: torch.full_like(v, 7) for k, v in model.state_dict().items()}
        if initial:
            # A deliberately partial transfer is allowed without strict matching.
            del weights["value_fc2.bias"]
        path = tmp_path / "accepted.pth"
        torch.save(weights, path)
        artifacts = self._prepare(tmp_path, model, path, initial=initial)
        if initial:
            assert torch.equal(model.value_fc2.bias, bias)
        for name, value in weights.items():
            assert torch.equal(artifacts.model.state_dict()[name], value), name


class _TinyNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_players = 2
        self.conv1 = nn.Conv2d(40, 8, 1)
        self.value_fc2 = nn.Linear(8, 2)
        self.register_buffer("seen", torch.zeros(1))
