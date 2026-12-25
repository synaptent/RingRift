"""Regression tests for fault_tolerance.py and background_eval.py."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from app.training.background_eval import (
    BackgroundEvalConfig,
    BackgroundEvaluator,
    EvalResult,
)
from app.training.fault_tolerance import (
    DistributedFaultHandler,
    FaultTolerantTrainer,
    HeartbeatMonitor,
    NonRecoverableError,
    RecoverableError,
    RetryPolicy,
    TrainingErrorHandler,
    _LegacyCheckpointManager,
)


class TestFaultToleranceRegressions:
    def test_training_error_handler_counts_total_recoveries_after_failure(self):
        """record_success() after a prior failure must increment total_recoveries."""
        handler = TrainingErrorHandler(max_retries=3, min_batch_size=8)

        with pytest.raises(RecoverableError), handler.safe_training_step(batch_size=32):
            raise RuntimeError("transient gpu glitch")

        assert handler.get_stats()["consecutive_failures"] == 1

        with handler.safe_training_step(batch_size=32) as ctx:
            ctx.record_success()

        stats = handler.get_stats()
        assert stats["consecutive_failures"] == 0
        assert stats["total_recoveries"] == 1

    def test_handle_oom_never_increases_batch_size_when_below_min(self):
        """OOM when current_batch_size <= min_batch_size must raise NonRecoverableError, never increase."""
        handler = TrainingErrorHandler(min_batch_size=8, batch_reduction_factor=0.5)
        with pytest.raises(NonRecoverableError):
            handler.handle_oom(current_batch_size=4)

    def test_retry_policy_get_policy_returns_defensive_copy(self):
        """Mutating RetryPolicy.get_policy('standard') must not mutate RetryPolicy.STANDARD."""
        orig = dict(RetryPolicy.STANDARD)
        policy = RetryPolicy.get_policy("standard")
        policy["max_retries"] = 999
        assert orig == RetryPolicy.STANDARD

    def test_fault_tolerant_trainer_should_checkpoint_handles_non_positive_intervals(self, tmp_path):
        """Non-positive checkpoint_interval_steps or epochs must not raise ZeroDivisionError."""
        trainer = FaultTolerantTrainer(
            checkpoint_dir=tmp_path / "ckpts",
            checkpoint_interval_steps=0,
            checkpoint_interval_epochs=0,
        )
        trainer.progress.global_step = 10
        trainer.progress.epoch = 2
        trainer.progress.batch_idx = 0
        assert trainer.should_checkpoint() is False

    def test_save_best_checkpoint_preserves_new_metric_value_and_ignores_nan(self, tmp_path):
        """save_best_checkpoint must not overwrite metric_value with stale _current_metrics and must ignore NaN."""
        trainer = FaultTolerantTrainer(checkpoint_dir=tmp_path / "ckpts")
        trainer._current_metrics = {"loss": 5.0, "acc": 0.8}

        saved_metrics: list[dict[str, float]] = []

        def fake_save(**kwargs):
            saved_metrics.append(dict(kwargs["metrics"]))
            return SimpleNamespace(checkpoint_id="best_1")

        trainer.checkpoint_manager.save_checkpoint = fake_save  # type: ignore[method-assign]

        # NaN metric must be ignored and must not poison best_metric
        assert trainer.save_best_checkpoint({"w": 1}, "loss", float("nan")) is None
        assert trainer.progress.best_metric is None

        # Valid best metric must NOT be overwritten by stale _current_metrics['loss'] = 5.0
        res = trainer.save_best_checkpoint({"w": 1}, "loss", 0.25)
        assert res is not None
        assert saved_metrics[-1]["loss"] == pytest.approx(0.25)
        assert saved_metrics[-1]["acc"] == pytest.approx(0.8)

    def test_heartbeat_monitor_stop_is_prompt_and_check_external_handles_corrupt_timestamp(
        self, tmp_path
    ):
        """HeartbeatMonitor.stop() must wake promptly instead of sleeping 30s; corrupt timestamp returns False."""
        monitor = HeartbeatMonitor(heartbeat_interval=30.0, timeout_threshold=120.0)
        monitor.start()
        t0 = time.monotonic()
        monitor.stop()
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0

        bad_hb = tmp_path / "hb.json"
        bad_hb.write_text('{"timestamp": "not-a-valid-iso-date"}', encoding="utf-8")
        assert HeartbeatMonitor.check_external_heartbeat(bad_hb) is False

        list_hb = tmp_path / "list_hb.json"
        list_hb.write_text("[1, 2, 3]", encoding="utf-8")
        assert HeartbeatMonitor.check_external_heartbeat(list_hb) is False

    def test_legacy_checkpoint_manager_zero_keep_every_n_and_nan_best_checkpoint(self, tmp_path):
        """_LegacyCheckpointManager must not divide by zero on keep_every_n_epochs=0 or pick NaN best."""
        mgr = _LegacyCheckpointManager(
            checkpoint_dir=tmp_path / "legacy",
            max_checkpoints=1,
            keep_best=1,
            keep_every_n_epochs=0,
        )
        from datetime import datetime

        from app.training.fault_tolerance import CheckpointMetadata, CheckpointType

        p1 = tmp_path / "legacy" / "a.pt"
        p2 = tmp_path / "legacy" / "b.pt"
        p1.write_bytes(b"a")
        p2.write_bytes(b"b")
        mgr.checkpoints = [
            CheckpointMetadata(
                checkpoint_id="a",
                checkpoint_type=CheckpointType.REGULAR,
                epoch=1,
                global_step=1,
                timestamp=datetime.now(),
                metrics={"loss": float("nan")},
                training_config={},
                file_path=str(p1),
                file_hash="h1",
            ),
            CheckpointMetadata(
                checkpoint_id="b",
                checkpoint_type=CheckpointType.REGULAR,
                epoch=2,
                global_step=2,
                timestamp=datetime.now(),
                metrics={"loss": 0.5},
                training_config={},
                file_path=str(p2),
                file_hash="h2",
            ),
        ]
        # Must not raise ZeroDivisionError
        mgr._cleanup_checkpoints({"loss": 0.5})
        best = mgr.get_best_checkpoint("loss", lower_is_better=True)
        assert best is not None and best.checkpoint_id == "b"

    def test_distributed_fault_handler_zero_timeout_does_not_fallback_to_default(self, tmp_path):
        """Explicit timeout=0.0 must return promptly instead of falling back to default timeout."""
        handler = DistributedFaultHandler(world_size=2, rank=0, coordinator_path=tmp_path, timeout=2.0)
        t0 = time.monotonic()
        ok = handler.barrier("sync_test", timeout=0.0)
        assert ok is False
        assert time.monotonic() - t0 < 0.5


class TestBackgroundEvalRegressions:
    def test_placeholder_eval_zero_wins_does_not_poison_elo_with_neg_inf(self, tmp_path):
        """0% win rate in placeholder eval must not produce -inf Elo."""
        cfg = BackgroundEvalConfig(
            games_per_eval=4,
            baselines=["random", "heuristic"],
            checkpoint_dir=str(tmp_path / "ckpts"),
            auto_checkpoint=False,
        )
        ev = BackgroundEvaluator(model_getter=lambda: {}, config=cfg, use_real_games=False)
        with patch.object(np.random, "binomial", return_value=0):
            res = ev._run_placeholder_evaluation(step=100)
        assert math.isfinite(res.elo_estimate)

    def test_placeholder_eval_empty_baselines_does_not_divide_by_zero(self, tmp_path):
        """Empty baselines list must not raise ZeroDivisionError."""
        cfg = BackgroundEvalConfig(
            games_per_eval=10,
            baselines=[],
            checkpoint_dir=str(tmp_path / "ckpts"),
            auto_checkpoint=False,
        )
        ev = BackgroundEvaluator(model_getter=lambda: {}, config=cfg, use_real_games=False)
        res = ev._run_placeholder_evaluation(step=50)
        assert math.isfinite(res.elo_estimate)
        assert ev.last_eval_step == 50

    def test_real_evaluation_updates_last_eval_step_and_does_not_block_on_timeout(self, tmp_path):
        """Real eval must update last_eval_step on success and return promptly when timed out."""
        cfg = BackgroundEvalConfig(
            games_per_eval=1,  # < len(baselines) -> must clamp games_per >= 1
            baselines=["random", "heuristic"],
            checkpoint_dir=str(tmp_path / "ckpts"),
            auto_checkpoint=False,
            eval_timeout_seconds=0.1,
        )
        ev = BackgroundEvaluator(
            model_getter=lambda: {"path": str(tmp_path / "m.pth")},
            config=cfg,
            board_type="hex8",
            use_real_games=True,
        )

        seen_games_per: list[int] = []

        def fake_gauntlet(**kwargs):
            seen_games_per.append(kwargs["games_per_opponent"])
            return SimpleNamespace(
                opponent_results={"random": {"win_rate": 0.8}, "heuristic": {"win_rate": 0.6}},
                estimated_elo=1600.0,
                total_games=2,
                win_rate=0.7,
                passes_baseline_gating=True,
                failed_baselines=[],
            )

        with patch("app.training.game_gauntlet.run_baseline_gauntlet", fake_gauntlet):
            res = ev._run_real_evaluation(step=500, model_info={"path": str(tmp_path / "m.pth")})
        assert res.elo_estimate == pytest.approx(1600.0)
        assert ev.last_eval_step == 500
        assert seen_games_per == [1]

        # Hung gauntlet must time out promptly (not wait for ThreadPoolExecutor.__exit__ wait=True!)
        release_event = __import__("threading").Event()

        def hung_gauntlet(**_kwargs):
            release_event.wait(timeout=3.0)
            return fake_gauntlet(games_per_opponent=1)

        try:
            with patch("app.training.game_gauntlet.run_baseline_gauntlet", hung_gauntlet):
                t0 = time.monotonic()
                with pytest.raises(RuntimeError, match=r"No rating at step 600.*timed out"):
                    ev._run_real_evaluation(step=600, model_info={"path": str(tmp_path / "m.pth")})
                elapsed = time.monotonic() - t0
            assert elapsed < 1.0
        finally:
            release_event.set()

    def test_process_result_ignores_nan_elo_without_poisoning_current_or_best(self, tmp_path):
        """Non-finite elo_estimate in _process_result must not corrupt current_elo or best_elo."""
        cfg = BackgroundEvalConfig(
            checkpoint_dir=str(tmp_path / "ckpts"),
            auto_checkpoint=False,
        )
        ev = BackgroundEvaluator(model_getter=lambda: {}, config=cfg, use_real_games=False)
        ev.current_elo = 1520.0
        ev.best_elo = 1550.0

        bad_res = EvalResult(
            step=200,
            timestamp=time.time(),
            elo_estimate=float("nan"),
            elo_std=20.0,
            games_played=10,
            win_rate=0.5,
            baseline_results={},
        )
        ev._process_result(bad_res)
        assert ev.current_elo == pytest.approx(1520.0)
        assert ev.best_elo == pytest.approx(1550.0)
        assert ev.elo_history == []
