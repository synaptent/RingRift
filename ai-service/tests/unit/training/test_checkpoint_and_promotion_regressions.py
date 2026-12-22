"""Regression tests for checkpoint_unified.py and promotion_controller.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.training.checkpoint_unified import (
    CheckpointType,
    TrainingProgress,
    UnifiedCheckpointConfig,
    UnifiedCheckpointManager,
)
from app.training.promotion_controller import (
    ABTestConfig,
    ABTestManager,
    PromotionController,
    PromotionCriteria,
    PromotionDecision,
    PromotionType,
    RollbackCriteria,
    RollbackMonitor,
)


class TestCheckpointUnifiedRegressions:
    def test_save_checkpoint_same_second_generates_unique_ids_without_overwriting(self, tmp_path):
        """Two saves at identical epoch/step/type within 1 second must not collide or overwrite."""
        mgr = UnifiedCheckpointManager(
            UnifiedCheckpointConfig(checkpoint_dir=tmp_path, verify_hash=True)
        )
        progress = TrainingProgress(epoch=1, global_step=100)

        m1 = mgr.save_checkpoint({"w": [1]}, progress, metrics={"loss": 0.5})
        m2 = mgr.save_checkpoint({"w": [2]}, progress, metrics={"loss": 0.4})

        assert m1.checkpoint_id != m2.checkpoint_id
        assert m1.file_path != m2.file_path
        assert Path(m1.file_path).exists()
        assert Path(m2.file_path).exists()
        d1 = mgr.load_checkpoint(checkpoint_id=m1.checkpoint_id)
        d2 = mgr.load_checkpoint(checkpoint_id=m2.checkpoint_id)
        assert d1 is not None and d1["model_state_dict"] == {"w": [1]}
        assert d2 is not None and d2["model_state_dict"] == {"w": [2]}

    def test_save_best_if_improved_rejects_nan_and_inf_metrics(self, tmp_path):
        """NaN/Inf metric values must never be saved as BEST or poison best selection."""
        mgr = UnifiedCheckpointManager(UnifiedCheckpointConfig(checkpoint_dir=tmp_path))
        progress = TrainingProgress(epoch=1, global_step=10)

        best = mgr.save_best_if_improved({"w": [1]}, progress, "loss", 0.5)
        assert best is not None

        assert mgr.save_best_if_improved({"w": [2]}, progress, "loss", float("nan")) is None
        assert mgr.save_best_if_improved({"w": [3]}, progress, "loss", float("inf")) is None
        assert mgr.get_best_checkpoint("loss").checkpoint_id == best.checkpoint_id

    def test_nan_loss_does_not_poison_adaptive_last_loss(self, tmp_path):
        """Saving a checkpoint with NaN loss must not permanently poison _last_loss."""
        mgr = UnifiedCheckpointManager(
            UnifiedCheckpointConfig(checkpoint_dir=tmp_path, min_interval_epochs=1)
        )
        mgr.save_checkpoint({"w": [1]}, TrainingProgress(epoch=1, global_step=10), metrics={"loss": 1.0})
        mgr.save_checkpoint({"w": [2]}, TrainingProgress(epoch=2, global_step=20), metrics={"loss": float("nan")})

        assert math.isfinite(mgr._last_loss)
        assert mgr._last_loss == pytest.approx(1.0)
        assert mgr.should_save(epoch=3, loss=0.5) is True
        assert mgr.should_save(epoch=3, loss=float("nan")) is False

    def test_cleanup_handles_non_positive_keep_every_n_epochs_without_divzero(self, tmp_path):
        """keep_every_n_epochs <= 0 must not raise ZeroDivisionError during cleanup."""
        mgr = UnifiedCheckpointManager(
            UnifiedCheckpointConfig(
                checkpoint_dir=tmp_path,
                max_checkpoints=1,
                keep_best=1,
                keep_every_n_epochs=0,
            )
        )
        mgr.save_checkpoint({"w": [1]}, TrainingProgress(epoch=1, global_step=10), metrics={"loss": 0.9})
        mgr.save_checkpoint({"w": [2]}, TrainingProgress(epoch=2, global_step=20), metrics={"loss": 0.8})
        assert len(mgr.checkpoints) >= 1

    def test_load_metadata_recovers_from_invalid_enum_or_non_dict_json(self, tmp_path):
        """Corrupt checkpoints.json with invalid enum/timestamp/non-dict must not crash __init__."""
        meta_path = tmp_path / "checkpoints.json"
        meta_path.write_text(
            json.dumps(
                {
                    "checkpoints": [
                        {
                            "checkpoint_id": "bad",
                            "checkpoint_type": "not_a_real_type",
                            "epoch": 1,
                            "global_step": 1,
                            "timestamp": "not-a-timestamp",
                            "metrics": {},
                            "training_config": {},
                            "file_path": "/tmp/x.pt",
                            "file_hash": "",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        mgr = UnifiedCheckpointManager(UnifiedCheckpointConfig(checkpoint_dir=tmp_path))
        assert mgr.checkpoints == []

    def test_save_checkpoint_is_atomic_leaving_no_corrupt_target_on_save_failure(self, tmp_path):
        """If torch.save fails partway through, no partial .pt file should be left behind."""
        mgr = UnifiedCheckpointManager(UnifiedCheckpointConfig(checkpoint_dir=tmp_path))

        def _failing_save(_data, path):
            Path(path).write_bytes(b"corrupt-partial")
            raise OSError("disk full")

        fake_torch = SimpleNamespace(save=_failing_save)
        with (
            patch("app.training.checkpoint_unified.get_torch", return_value=fake_torch),
            pytest.raises(OSError, match="disk full"),
        ):
            mgr.save_checkpoint({"w": [1]}, TrainingProgress(epoch=1, global_step=1))

        assert list(tmp_path.glob("*.pt")) == []
        assert list(tmp_path.glob("*.tmp*")) == []


class TestPromotionControllerRegressions:
    def test_standard_promotion_rejects_nan_metrics(self):
        """NaN Elo/win_rate must never bypass promotion gates or crash int(nan)."""
        mock_elo = MagicMock()
        mock_elo.get_rating.return_value = SimpleNamespace(
            rating=float("nan"),
            games_played=200,
            win_rate=float("nan"),
        )
        ctrl = PromotionController(
            criteria=PromotionCriteria(min_games_played=100, min_win_rate=0.52),
            elo_service=mock_elo,
        )
        decision = ctrl.evaluate_promotion(
            model_id="square8_2p_v2",
            board_type="square8",
            num_players=2,
            promotion_type=PromotionType.STAGING,
        )
        assert decision.should_promote is False

    def test_tier_promotion_execution_does_not_crash_missing_board_type_attr(self):
        """_execute_tier_promotion must not crash with AttributeError on decision.board_type."""
        ctrl = PromotionController()
        decision = PromotionDecision(
            model_id="square8_2p_v5",
            promotion_type=PromotionType.TIER,
            should_promote=True,
            reason="Met D4 threshold",
            current_elo=1750.0,
            target_tier="D4",
        )
        fake_registry = {"tiers": {"D3": {"promoted_model": "square8_2p_v4"}}}
        saved = {}

        def _save(reg):
            saved.update(reg)

        with (
            patch(
                "app.training.tier_promotion_registry.load_square8_two_player_registry",
                return_value=fake_registry,
            ),
            patch(
                "app.training.tier_promotion_registry.save_square8_two_player_registry",
                side_effect=_save,
            ),
        ):
            ok = ctrl._execute_tier_promotion(decision)

        assert ok is True
        assert saved["tiers"]["D4"]["promoted_model"] == "square8_2p_v5"

    def test_tier_promotion_reason_distinguishes_insufficient_games_from_low_elo(self):
        """When Elo >= threshold but games < tier_games_required, reason must cite games, not low Elo."""
        mock_elo = MagicMock()
        mock_elo.get_rating.return_value = SimpleNamespace(rating=1900.0, games_played=10)
        ctrl = PromotionController(
            criteria=PromotionCriteria(tier_elo_threshold=1700.0, tier_games_required=100),
            elo_service=mock_elo,
        )
        decision = ctrl.evaluate_promotion(
            model_id="square8_2p_v5",
            promotion_type=PromotionType.TIER,
            target_tier="D4",
        )
        assert decision.should_promote is False
        assert "games" in decision.reason.lower()
        assert "< tier D4 threshold" not in decision.reason

    def test_ab_test_rejects_nan_traffic_split_and_preserves_zero_win_rate(self):
        """ABTestManager must reject NaN traffic_split and preserve 0.0 win_rate (not 0.5)."""
        mock_elo = MagicMock()
        mock_elo.get_rating.side_effect = [
            SimpleNamespace(rating=1500.0, games_played=100, win_rate=0.0),
            SimpleNamespace(rating=1600.0, games_played=100, win_rate=1.0),
        ]
        mgr = ABTestManager(elo_service=mock_elo)

        bad_cfg = ABTestConfig(
            test_id="nan_split",
            control_model_id="v1",
            treatment_model_id="v2",
            traffic_split=float("nan"),
        )
        assert mgr.start_test(bad_cfg) is False

        good_cfg = ABTestConfig(
            test_id="zero_wr",
            control_model_id="v1",
            treatment_model_id="v2",
            traffic_split=0.5,
        )
        assert mgr.start_test(good_cfg) is True
        res = mgr.analyze_test("zero_wr")
        assert res is not None
        assert res.control_win_rate == 0.0
        assert res.treatment_win_rate == 1.0

    def test_ab_test_calculate_confidence_guards_negative_games_and_nan_diff(self):
        """_calculate_confidence must not raise math domain error on negative games or return NaN."""
        mgr = ABTestManager()
        assert mgr._calculate_confidence(50.0, -5, 100) == 0.0
        assert mgr._calculate_confidence(50.0, 100, -1) == 0.0
        assert mgr._calculate_confidence(float("nan"), 100, 100) == 0.0
        assert mgr._calculate_confidence(float("inf"), 100, 100) == 0.0

    def test_rollback_monitor_at_risk_false_when_zero_consecutive_regressions(self):
        """With consecutive_checks_required=1, 0 consecutive regressions must not mark at_risk=True."""
        monitor = RollbackMonitor(criteria=RollbackCriteria(consecutive_checks_required=1))
        monitor._regression_history["m1"] = [("2026-12-22T00:00:00", 10.0)]
        status = monitor.get_regression_status("m1")
        assert status["consecutive_regressions"] == 0
        assert status["at_risk"] is False
