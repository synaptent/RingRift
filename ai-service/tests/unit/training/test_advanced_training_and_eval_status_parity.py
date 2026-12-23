"""Regression tests for Wave 44: advanced_training.py and evaluation_status.py.

Covers verified bugs in:
- evaluation_status.py:
  1. backfill_from_elo_ratings() SQLite OperationalError (nonexistent column
     `games_played` instead of `games_evaluated` & ambiguous `participant_id`)
  2. register_model() returning rowid instead of None on duplicate conflict AND
     not updating `source` when upgrading remote -> local
  3. record_evaluation_result() accepting NaN/Inf elo_rating and negative games_evaluated
  4. register_models_batch() leaving uncommitted transaction on non-SQLite error
  5. get_unevaluated_models() / get_stale_evaluations() / get_models_by_status()
     returning all rows on limit <= 0 (SQLite LIMIT -1) & invalid source handling
- advanced_training.py:
  6. SmartCheckpointManager.should_save() computing (inf - loss) / inf == NaN on
     first call & rejecting non-finite losses
  7. ProgressiveLayerUnfreezing._update_optimizer_params() dropping optimizer
     defaults (crashing Adam/AdamW optimizer.step() with KeyError: 'betas')
  8. MemoryEfficientAttention._chunked_attention() wrong causal mask diagonal
     leaking future tokens across chunks
  9. ElasticTrainingManager lexicographic sorting deleting elastic_step_10.pt
     immediately after saving and loading elastic_step_9.pt instead
  10. SWAWithRestarts.step() ZeroDivisionError when total_epochs <= 0 &
      CMAESAutoTuner.step() rejecting NaN/Inf metrics
  11. ABModelTester.record_game() self-play double-recording & Elo corruption +
      extreme Elo overflow guard
  12. UncertaintySampler / UncertaintyWeightedSampler NaN on negative/NaN scores
"""

from __future__ import annotations

import math
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from app.training.advanced_training import (
    ABModelTester,
    CMAESAutoTuner,
    ElasticTrainingManager,
    MemoryEfficientAttention,
    PlateauConfig,
    ProgressiveLayerUnfreezing,
    SmartCheckpointManager,
    SWAWithRestarts,
    UncertaintyConfig,
    UncertaintySampler,
    UncertaintyWeightedSampler,
)
from app.training.evaluation_status import (
    EvaluationStatus,
    EvaluationStatusTracker,
    ModelSource,
)

# =============================================================================
# evaluation_status.py regression tests
# =============================================================================


class TestEvaluationStatusParity:
    def test_backfill_from_elo_ratings_succeeds_without_sql_errors(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "unified_elo.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE participants (
                participant_id TEXT PRIMARY KEY,
                model_path TEXT
            );
            CREATE TABLE elo_ratings (
                participant_id TEXT,
                board_type TEXT,
                num_players INTEGER,
                rating REAL,
                games_played INTEGER,
                last_update REAL,
                PRIMARY KEY (participant_id, board_type, num_players)
            );
            INSERT INTO participants VALUES ('m1', '/models/m1.pth');
            INSERT INTO elo_ratings VALUES ('m1', 'hex8', 2, 1625.0, 40, 1700000000.0);
            INSERT INTO elo_ratings VALUES ('m_zero', 'hex8', 2, 1500.0, 0, 1700000000.0);
            """
        )
        conn.commit()
        conn.close()

        tracker = EvaluationStatusTracker(db_path)
        try:
            count = tracker.backfill_from_elo_ratings()
            assert count == 1

            status = tracker.get_model_status("m1", "hex8", 2)
            assert status is not None
            assert status.status == EvaluationStatus.EVALUATED
            assert status.elo_rating == pytest.approx(1625.0)
            assert status.games_evaluated == 40
            assert status.model_path == "/models/m1.pth"
        finally:
            tracker.close()

    def test_register_model_returns_none_on_duplicate_and_upgrades_remote_to_local_source(
        self, tmp_path: Path
    ) -> None:
        tracker = EvaluationStatusTracker(tmp_path / "eval.db")
        try:
            row_id = tracker.register_model(
                model_path="/owc/m1.pth",
                board_type="hex8",
                num_players=2,
                source="owc",
                model_sha256="sha_m1",
            )
            assert row_id is not None

            # Re-registering existing model with local copy must return None (already existed)
            # AND update both model_path and source to local!
            dup_id = tracker.register_model(
                model_path="/local/m1.pth",
                board_type="hex8",
                num_players=2,
                source="local",
                model_sha256="sha_m1",
            )
            assert dup_id is None

            rec = tracker.get_model_status("sha_m1", "hex8", 2)
            assert rec is not None
            assert rec.model_path == "/local/m1.pth"
            assert rec.source == ModelSource.LOCAL
        finally:
            tracker.close()

    def test_record_evaluation_result_rejects_non_finite_elo_and_negative_games(
        self, tmp_path: Path
    ) -> None:
        tracker = EvaluationStatusTracker(tmp_path / "eval.db")
        try:
            tracker.register_model(
                model_path="/local/m1.pth",
                board_type="hex8",
                num_players=2,
                model_sha256="sha_m1",
            )

            with pytest.raises(ValueError, match="elo_rating"):
                tracker.record_evaluation_result("sha_m1", "hex8", 2, "default", float("nan"), 10)

            with pytest.raises(ValueError, match="elo_rating"):
                tracker.record_evaluation_result("sha_m1", "hex8", 2, "default", float("inf"), 10)

            with pytest.raises(ValueError, match="games_evaluated"):
                tracker.record_evaluation_result("sha_m1", "hex8", 2, "default", 1550.0, -5)
        finally:
            tracker.close()

    def test_register_models_batch_rolls_back_cleanly_on_malformed_entry(
        self, tmp_path: Path
    ) -> None:
        tracker = EvaluationStatusTracker(tmp_path / "eval.db")
        try:
            with pytest.raises(KeyError):
                tracker.register_models_batch(
                    [
                        {
                            "model_path": "/local/ok.pth",
                            "board_type": "hex8",
                            "num_players": 2,
                            "model_sha256": "sha_ok",
                        },
                        {"board_type": "hex8", "num_players": 2},  # Missing model_path -> KeyError
                    ]
                )

            # Subsequent batch must NOT fail with "cannot start a transaction within a transaction"
            added = tracker.register_models_batch(
                [
                    {
                        "model_path": "/local/after.pth",
                        "board_type": "hex8",
                        "num_players": 2,
                        "model_sha256": "sha_after",
                    }
                ]
            )
            assert added == 1
            # First aborted batch must have been rolled back
            assert tracker.get_model_status("sha_ok", "hex8", 2) is None
        finally:
            tracker.close()

    def test_query_limits_non_positive_return_empty_not_all_rows(
        self, tmp_path: Path
    ) -> None:
        tracker = EvaluationStatusTracker(tmp_path / "eval.db")
        try:
            tracker.register_model(
                model_path="/local/m1.pth",
                board_type="hex8",
                num_players=2,
                model_sha256="sha_m1",
            )
            assert tracker.get_unevaluated_models(limit=-1) == []
            assert tracker.get_unevaluated_models(limit=0) == []
            assert tracker.get_models_by_status(EvaluationStatus.PENDING, limit=-1) == []
            assert tracker.get_stale_evaluations(max_age_days=0.0, limit=-1) == []
        finally:
            tracker.close()


# =============================================================================
# advanced_training.py regression tests
# =============================================================================


class _TwoLayerNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(8, 8)
        self.head = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.encoder(x)))


class TestAdvancedTrainingParity:
    def test_smart_checkpoint_manager_first_epoch_improvement_and_nan_guard(
        self, tmp_path: Path
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            mgr = SmartCheckpointManager(
                save_dir=tmp_path / "ckpts",
                min_interval_epochs=1,
                max_interval_epochs=10,
                improvement_threshold=0.01,
            )

        # Simulate adaptive interval grown > 1 before first finite loss
        mgr._adaptive_interval = 5
        # First finite loss over _last_loss=inf must trigger significant improvement (not inf/inf=NaN)
        assert mgr.should_save(epoch=0, loss=1.5) is True
        assert mgr._adaptive_interval == mgr.min_interval

        # NaN / Inf losses must never trigger save
        assert mgr.should_save(epoch=2, loss=float("nan")) is False
        assert mgr.should_save(epoch=2, loss=float("inf")) is False

    def test_progressive_layer_unfreezing_preserves_adamw_defaults_on_step(self) -> None:
        model = _TwoLayerNet()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        unfreezer = ProgressiveLayerUnfreezing(
            model,
            unfreeze_schedule={1: ["encoder"]},
            lr_multipliers={"encoder": 0.1},
        )
        unfreezer.freeze_layers(["encoder"])
        unfrozen = unfreezer.step(epoch=1, optimizer=optimizer)
        assert len(unfrozen) > 0

        # Optimizer step must succeed without KeyError: 'betas' / 'weight_decay'
        x = torch.randn(2, 8)
        loss = model(x).sum()
        loss.backward()
        optimizer.step()

    def test_chunked_attention_causal_mask_matches_exact_full_causal_attention(self) -> None:
        torch.manual_seed(0)
        q = torch.randn(1, 6, 2, 4)
        k = torch.randn(1, 6, 2, 4)
        v = torch.randn(1, 6, 2, 4)

        attn_chunked = MemoryEfficientAttention(chunk_size=2, use_flash_attention=False, dropout=0.0)
        attn_full = MemoryEfficientAttention(chunk_size=6, use_flash_attention=False, dropout=0.0)
        attn_chunked.training = False
        attn_full.training = False

        out_chunked = attn_chunked._chunked_attention(q, k, v, attn_mask=None, is_causal=True)
        out_full = attn_full._chunked_attention(q, k, v, attn_mask=None, is_causal=True)

        # Chunked causal output must match exact full causal attention (no future token leakage)
        assert torch.allclose(out_chunked, out_full, atol=1e-5)

    def test_elastic_checkpoint_sorts_numerically_across_step_9_and_step_10(
        self, tmp_path: Path
    ) -> None:
        model = _TwoLayerNet()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        mgr = ElasticTrainingManager(checkpoint_dir=tmp_path / "elastic")

        for step in (2, 5, 9, 10):
            mgr.save_elastic_checkpoint(model, optimizer, step=step)

        # Step 10 must NOT be deleted by lexicographic sort ("10" < "2")
        assert (tmp_path / "elastic" / "elastic_step_10.pt").exists()
        assert not (tmp_path / "elastic" / "elastic_step_2.pt").exists()

        loaded_step = mgr.load_elastic_checkpoint(model, optimizer)
        assert loaded_step == 10

    def test_swa_zero_total_epochs_and_cmaes_non_finite_metric_guards(self) -> None:
        model = _TwoLayerNet()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        swa = SWAWithRestarts(model)
        assert swa.step(epoch=0, total_epochs=0, optimizer=optimizer) is False

        tuner = CMAESAutoTuner(plateau_config=PlateauConfig(metric="elo", patience=3))
        tuner.step(current_elo=1500.0)
        tuner.step(current_elo=float("inf"))
        tuner.step(current_elo=float("nan"))
        assert tuner._best_metric == 1500.0
        assert len(tuner._metric_history) == 1

    def test_ab_model_tester_ignores_self_play_and_handles_extreme_elo(self) -> None:
        tester = ABModelTester(min_games=1)
        tester.register_model("m1", initial_elo=1500.0)
        tester.record_game("m1", "m1", winner="m1")

        # Self-play must not double-record or mutate Elo
        assert tester._elo_ratings["m1"] == 1500.0
        assert len(tester._results["m1"]) == 0

        # Extreme Elo gap must not raise OverflowError
        tester.register_model("m2", initial_elo=100000.0)
        tester.record_game("m1", "m2", winner="m1")
        assert math.isfinite(tester._elo_ratings["m1"])
        assert math.isfinite(tester._elo_ratings["m2"])

    def test_uncertainty_sampler_handles_negative_and_nan_scores_safely(self) -> None:
        model = _TwoLayerNet()
        cfg = UncertaintyConfig(uncertainty_scale="sqrt")
        sampler = UncertaintySampler(model, cfg)

        weights = sampler.compute_sample_weights(torch.tensor([-0.5, float("nan"), 0.2, 1.0]))
        assert torch.isfinite(weights).all()
        assert float(weights.mean()) == pytest.approx(1.0, abs=1e-5)
        # Valid higher uncertainty (1.0) must still outweigh lower (0.2), not collapse to uniform
        assert float(weights[3]) > float(weights[2])

        weighted = UncertaintyWeightedSampler(
            dataset_size=4,
            uncertainty_scores=np.array([-0.5, np.nan, 0.2, 1.0], dtype=np.float64),
            config=cfg,
        )
        assert np.isfinite(weighted.weights).all()
        assert float(weighted.weights.sum()) == pytest.approx(1.0, abs=1e-6)
        assert float(weighted.weights[3]) > float(weighted.weights[2])
