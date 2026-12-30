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
    def test_reusing_inputs_cannot_rewrite_the_best_checkpoint(self, tmp_path):
        manager = UnifiedCheckpointManager(UnifiedCheckpointConfig(checkpoint_dir=tmp_path))
        metrics = {"loss": 0.25}
        config = {"params": {"lr": 0.01}}
        model_config = {"layers": [16, 8]}
        first = manager.save_checkpoint(
            {"w": [4]}, TrainingProgress(epoch=4), metrics=metrics,
            training_config=config, model_config=model_config,
        )
        metrics["loss"] = 0.8
        config["params"]["lr"] = 0.02
        model_config["layers"][0] = 32
        manager.save_checkpoint({"w": [5]}, TrainingProgress(epoch=5), metrics={"loss": 0.4})

        restored = UnifiedCheckpointManager(manager.config)
        best = restored.load_checkpoint(best_by_metric="loss")
        assert best["metadata"].checkpoint_id == first.checkpoint_id
        assert best["metadata"].metrics == best["metrics"] == {"loss": 0.25}
        assert best["metadata"].training_config == best["training_config"] == {"params": {"lr": 0.01}}
        assert best["metadata"].model_config == best["_versioning_metadata"]["config"] == {"layers": [16, 8]}

    def test_async_save_records_submission_step_and_tensor_values(self, tmp_path):
        import torch

        manager = UnifiedCheckpointManager(UnifiedCheckpointConfig(checkpoint_dir=tmp_path, async_save=True))
        weights = torch.tensor([4.0])
        optimizer = {"state": {0: {"step": torch.tensor(10)}}}
        scheduler = {"milestones": [3]}
        progress = TrainingProgress(epoch=4, global_step=10, extra_state={"last": [9]})
        metrics = {"loss": 0.25}
        config = {"layers": [16]}

        # The training loop advances while the worker is waiting for a previous write.
        with manager._save_lock:
            pending = manager.save_checkpoint(
                {"w": weights}, progress, optimizer_state=optimizer, scheduler_state=scheduler,
                metrics=metrics, training_config=config,
            )
            weights.add_(1)
            optimizer["state"][0]["step"].add_(1)
            scheduler["milestones"].append(5)
            progress.epoch = 5
            progress.global_step = 11
            progress.extra_state["last"].append(10)
            metrics["loss"] = 0.8
            config["layers"].append(32)
        manager.wait_for_async_save()
        saved = manager.load_checkpoint()
        assert saved["progress"]["epoch"] == saved["metadata"].epoch == pending.epoch == 4
        assert saved["progress"]["global_step"] == saved["metadata"].global_step == 10
        assert saved["progress"]["extra_state"] == {"last": [9]}
        assert saved["model_state_dict"]["w"].item() == 4
        assert saved["optimizer_state_dict"]["state"][0]["step"].item() == 10
        assert saved["scheduler_state_dict"] == {"milestones": [3]}
        assert pending.metrics == saved["metrics"] == {"loss": 0.25}
        assert pending.training_config == saved["training_config"] == {"layers": [16]}

    @pytest.mark.parametrize("background", [False, True])
    def test_editing_save_result_does_not_change_the_stored_metrics(self, tmp_path, background):
        manager = UnifiedCheckpointManager(
            UnifiedCheckpointConfig(checkpoint_dir=tmp_path, async_save=background)
        )
        reply = manager.save_checkpoint({"w": [4]}, TrainingProgress(), metrics={"loss": 0.25})
        reply.metrics["loss"] = 99.0
        manager.wait_for_async_save()
        assert manager.get_best_checkpoint().metrics == {"loss": 0.25}

    def test_checkpoint_reads_do_not_expose_the_managers_index(self, tmp_path):
        manager = UnifiedCheckpointManager(UnifiedCheckpointConfig(checkpoint_dir=tmp_path))
        first = manager.save_checkpoint({"w": [4]}, TrainingProgress(epoch=4), metrics={"loss": 0.25})
        for result in (
            manager.get_latest_checkpoint(),
            manager.get_best_checkpoint(),
            manager.list_checkpoints()[0],
            manager.list_checkpoints(CheckpointType.REGULAR)[0],
            manager.load_checkpoint()["metadata"],
        ):
            result.metrics["loss"] = 99.0
        manager.save_checkpoint({"w": [5]}, TrainingProgress(epoch=5), metrics={"loss": 0.4})
        assert UnifiedCheckpointManager(manager.config).get_best_checkpoint().checkpoint_id == first.checkpoint_id

    @pytest.mark.asyncio
    async def test_checkpoint_observer_gets_its_own_metrics(self, tmp_path):
        import asyncio

        from app.training import checkpoint_unified

        observed = []

        async def observe(*, metrics, **kwargs):
            observed.append(metrics.pop("loss"))

        manager = UnifiedCheckpointManager(UnifiedCheckpointConfig(checkpoint_dir=tmp_path))
        with (
            patch.object(checkpoint_unified, "HAS_CHECKPOINT_EVENTS", True),
            patch.object(checkpoint_unified, "emit_checkpoint_saved", observe),
        ):
            manager.save_checkpoint({"w": [4]}, TrainingProgress(), metrics={"loss": 0.25})
            await asyncio.sleep(0)
        assert observed == [0.25]
        assert manager.get_latest_checkpoint().metrics == {"loss": 0.25}

    def test_synchronous_save_passes_weights_through_without_cloning(self, tmp_path):
        manager = UnifiedCheckpointManager(UnifiedCheckpointConfig(checkpoint_dir=tmp_path))
        weights = {"w": [4]}
        optimizer = {"step": [10]}

        def save(data, path):
            assert data["model_state_dict"] is weights
            assert data["optimizer_state_dict"] is optimizer
            Path(path).write_bytes(b"synthetic")

        with patch("app.training.checkpoint_unified.get_torch", return_value=SimpleNamespace(save=save)):
            manager.save_checkpoint(weights, TrainingProgress(), optimizer_state=optimizer)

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

    @pytest.mark.parametrize("rating", [1800, 2000, 2100])
    def test_archive_capacity_does_not_block_rotation(self, tmp_path, rating):
        from app.training import checkpoint_unified
        from app.training.model_preservation import ModelPreservationService, PreservationConfig

        service = ModelPreservationService(PreservationConfig(
            preservation_dir=tmp_path / "archive", max_preserved_per_config=1,
        ))
        config = UnifiedCheckpointConfig(
            checkpoint_dir=tmp_path / "input", board_type="hex8", num_players=2,
            max_checkpoints=1, keep_best=0, keep_every_n_epochs=0,
        )
        seed = tmp_path / "seed.pth"
        seed.write_bytes(b"older champion")
        with (
            patch.object(checkpoint_unified, "HAS_PRESERVATION", True),
            patch.object(checkpoint_unified, "get_preservation_service", return_value=service),
            patch.object(service, "_get_preservation_threshold", return_value=1500),
            patch.object(service, "_get_elo_for_hash", return_value=(2000, 100, None)) as lookup,
        ):
            old = service.preserve_checkpoint(seed, "hex8", 2)
            assert old is not None and old.is_file()
            lookup.return_value = (rating, 100, None)
            manager = UnifiedCheckpointManager(config)
            first = manager.save_checkpoint({"w": [4]}, TrainingProgress(epoch=4))
            original = Path(first.file_path).read_bytes()
            with patch.object(service, "preserve_checkpoint", wraps=service.preserve_checkpoint) as copy:
                manager.save_checkpoint({"w": [5]}, TrainingProgress(epoch=5))
                manager._cleanup_checkpoints()
                assert copy.call_count == int(rating >= 2000)

        assert [c.epoch for c in UnifiedCheckpointManager(config).list_checkpoints()] == [5]
        assert not Path(first.file_path).exists()
        champion, = service.get_preserved_models("hex8", 2)
        assert Path(champion.preserved_path).read_bytes() == (original if rating >= 2000 else seed.read_bytes())

    @pytest.mark.parametrize("failure", ["unavailable", "decision", "copy", "missing", "same", "unlink"])
    def test_failed_preservation_keeps_original_indexed_until_retry(self, tmp_path, failure):
        from app.training import checkpoint_unified

        config = UnifiedCheckpointConfig(
            checkpoint_dir=tmp_path, board_type="hex8", num_players=2,
            max_checkpoints=1, keep_best=0, keep_every_n_epochs=0,
        )
        manager = UnifiedCheckpointManager(config)
        first = manager.save_checkpoint({"w": [4]}, TrainingProgress(epoch=4))
        source = Path(first.file_path)
        original = source.read_bytes()
        backup = tmp_path / "preserved.pth"
        service = MagicMock()
        service.should_preserve.return_value = True
        service.preserve_checkpoint.return_value = backup

        with (
            patch.object(checkpoint_unified, "HAS_PRESERVATION", True),
            patch.object(checkpoint_unified, "get_preservation_service", return_value=service) as get_service,
        ):
            if failure == "unavailable":
                get_service.side_effect = OSError("not ready")
            elif failure == "decision":
                service.should_preserve.side_effect = RuntimeError("unavailable")
            elif failure == "copy":
                # ModelPreservationService returns None when its copy fails.
                service.preserve_checkpoint.return_value = None
            elif failure == "same":
                service.preserve_checkpoint.return_value = source
            elif failure == "unlink":
                backup.write_bytes(original)
            # "missing" returns a destination that is no longer on disk.
            unlink = Path.unlink

            def remove(path, *args, **kwargs):
                if failure == "unlink" and path == source:
                    raise PermissionError("busy")
                return unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", remove):
                second = manager.save_checkpoint({"w": [5]}, TrainingProgress(epoch=5))

            restored = UnifiedCheckpointManager(config)
            assert [c.epoch for c in restored.list_checkpoints()] == [4, 5]
            assert source.read_bytes() == original
            assert restored.load_checkpoint(first.checkpoint_id)["model_state_dict"] == {"w": [4]}

            get_service.side_effect = None
            service.should_preserve.side_effect = None
            service.preserve_checkpoint.return_value = backup
            backup.write_bytes(original)
            restored._cleanup_checkpoints()
            assert not source.exists()
            assert backup.read_bytes() == original
            assert UnifiedCheckpointManager(config).list_checkpoints() == [second]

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
