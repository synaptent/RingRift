"""Regression tests for nnue_dataset.py and curriculum_feedback.py (Wave 35)."""

from __future__ import annotations

import asyncio
import gzip
import json
import math
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.ai.nnue import get_feature_dim
from app.models import BoardType
from app.training.curriculum_feedback import (
    CurriculumFeedback,
    EarlyStopToCurriculumWatcher,
    EpochToCurriculumWatcher,
    PlateauToCurriculumWatcher,
    PromotionToCurriculumWatcher,
    QualityFeedbackWatcher,
    TournamentToCurriculumWatcher,
)
from app.training.initial_state import create_initial_state
from app.training.nnue_dataset import (
    NNUEDatasetConfig,
    NNUESample,
    NNUESQLiteDataset,
    NNUEStreamingDataset,
    PrioritizedExperienceSampler,
    extract_features_batch_gpu,
    extract_features_from_state,
    validate_nnue_dataset,
    validate_nnue_sample,
)


def _create_compressed_snapshot_db(db_path: Path) -> None:
    """Create a minimal SQLite replay DB with gzip-compressed BLOB snapshots."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                winner INTEGER,
                game_status TEXT DEFAULT 'completed',
                total_moves INTEGER DEFAULT 20
            );
            CREATE TABLE game_state_snapshots (
                game_id TEXT NOT NULL,
                move_number INTEGER NOT NULL,
                state_json BLOB NOT NULL,
                compressed INTEGER DEFAULT 0
            );
            """
        )
        state = create_initial_state(BoardType.SQUARE8, num_players=2)
        raw_json = state.model_dump_json().encode("utf-8")
        compressed_blob = gzip.compress(raw_json)

        conn.execute(
            """
            INSERT INTO games (game_id, board_type, num_players, winner, game_status, total_moves)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("compressed-game-1", "square8", 2, 1, "completed", 20),
        )
        conn.execute(
            """
            INSERT INTO game_state_snapshots (game_id, move_number, state_json, compressed)
            VALUES (?, ?, ?, ?)
            """,
            ("compressed-game-1", 10, sqlite3.Binary(compressed_blob), 1),
        )
        conn.commit()
    finally:
        conn.close()


# =============================================================================
# nnue_dataset.py regression tests
# =============================================================================


class TestNNUEDatasetRegressions:
    """Regression tests for bugs in app.training.nnue_dataset."""

    def test_extract_features_from_state_recognizes_hex8_not_hexagonal(self):
        """'hex8' must map to BoardType.HEX8, not BoardType.HEXAGONAL."""
        state_dict = {
            "rings": {"0,0,0": {"owner": 1}},
            "stacks": {"1,-1,0": {"owner": 2, "height": 2}},
        }
        features = extract_features_from_state(
            state_dict,
            board_type="hex8",
            num_players=2,
            current_player=1,
        )
        assert features.shape == (get_feature_dim(BoardType.HEX8),)
        assert np.any(features != 0.0)

    def test_extract_features_from_state_4p_stack_fallback_no_index_error(self):
        """Board-only fallback with 4 players must not overflow feature_dim."""
        # Create many keys so at least one hashes into the upper half of feature_dim // 4
        stacks = {f"cell_{i}": {"owner": 4, "height": 3} for i in range(64)}
        features = extract_features_from_state(
            {"stacks": stacks},
            board_type="square8",
            num_players=4,
            current_player=1,
        )
        assert features.shape == (get_feature_dim(BoardType.SQUARE8),)
        assert np.any(features != 0.0)

    def test_compressed_blob_snapshots_extracted_by_sqlite_and_streaming(self, tmp_path: Path):
        """Gzip-compressed BLOB snapshots (bytes) must not crash with bytes.encode()."""
        db_path = tmp_path / "compressed_replay.db"
        _create_compressed_snapshot_db(db_path)

        config = NNUEDatasetConfig(
            board_type=BoardType.SQUARE8,
            num_players=2,
            min_game_length=1,
            sample_every_n_moves=1,
            require_canonical_schema=False,
            allow_unchecked_games=True,  # It isn't a whole game
        )

        sqlite_ds = NNUESQLiteDataset(
            db_paths=[str(db_path)],
            config=config,
            use_gpu_extraction=False,
        )
        assert len(sqlite_ds) == 2

        streaming_ds = NNUEStreamingDataset(
            db_paths=[str(db_path)],
            config=config,
            shuffle_games=False,
            buffer_size=1,
        )
        streamed = list(streaming_ds)
        assert len(streamed) == 2

    def test_save_to_cache_handles_bare_filename_and_empty_dataset(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """_save_to_cache must handle bare filenames (no dirname) and empty datasets."""
        monkeypatch.chdir(tmp_path)
        config = NNUEDatasetConfig(board_type=BoardType.SQUARE8, num_players=2)

        # 1. Bare filename with non-empty dataset
        ds = NNUESQLiteDataset(db_paths=[], config=config)
        ds.samples.append(
            NNUESample(
                features=np.ones(get_feature_dim(BoardType.SQUARE8), dtype=np.float32),
                value=1.0,
                player_number=1,
                game_id="g1",
                move_number=5,
            )
        )
        ds._save_to_cache("bare_cache.npz")
        assert (tmp_path / "bare_cache.npz").exists()

        # 2. Empty dataset cache save & reload round-trip
        empty_ds = NNUESQLiteDataset(db_paths=[], config=config)
        empty_cache = tmp_path / "empty_cache.npz"
        empty_ds._save_to_cache(str(empty_cache))
        assert empty_cache.exists()

        reloaded = NNUESQLiteDataset(
            db_paths=[],
            config=config,
            cache_path=str(empty_cache),
        )
        assert len(reloaded) == 0

    def test_prioritized_sampler_rejects_non_finite_errors_and_empty_inputs(self):
        """PrioritizedExperienceSampler must handle NaN/Inf errors, empty batches, and size=0."""
        sampler = PrioritizedExperienceSampler(dataset_size=4)
        sampler.update_priorities([0, 1], np.array([float("nan"), float("inf")], dtype=np.float32))
        probs = sampler._compute_probabilities()
        assert np.all(np.isfinite(probs))
        assert np.isclose(probs.sum(), 1.0)
        assert len(list(sampler)) == 4

        empty_weights = sampler.get_importance_weights([])
        assert empty_weights.numel() == 0

        zero_sampler = PrioritizedExperienceSampler(dataset_size=0)
        assert list(zero_sampler) == []
        stats = zero_sampler.get_stats()
        assert stats["seen_ratio"] == 0.0
        assert stats["mean_priority"] == 0.0

    def test_validate_nnue_sample_rejects_2d_features_and_categorizes_nan_inf_values(self):
        """validate_nnue_sample must enforce 1D feature shape and categorize NaN/Inf values."""
        feature_dim = 16

        bad_2d = NNUESample(
            features=np.ones((feature_dim, 2), dtype=np.float32),
            value=0.5,
            player_number=1,
            game_id="g1",
            move_number=1,
        )
        ok, err = validate_nnue_sample(bad_2d, feature_dim)
        assert not ok
        assert err is not None

        nan_val = NNUESample(
            features=np.ones(feature_dim, dtype=np.float32),
            value=float("nan"),
            player_number=1,
            game_id="g2",
            move_number=2,
        )
        inf_val = NNUESample(
            features=np.ones(feature_dim, dtype=np.float32),
            value=float("inf"),
            player_number=1,
            game_id="g3",
            move_number=3,
        )
        result = validate_nnue_dataset([nan_val, inf_val], feature_dim, log_errors=False)
        assert result.nan_count == 1
        assert result.inf_count == 1
        assert result.value_out_of_range == 0

    def test_extract_features_batch_gpu_empty_shape_and_length_mismatch(self):
        """extract_features_batch_gpu must return (0, feature_dim) on empty input and check lengths."""
        empty = extract_features_batch_gpu([], [], BoardType.SQUARE8)
        assert empty.shape == (0, get_feature_dim(BoardType.SQUARE8))

        state = create_initial_state(BoardType.SQUARE8, num_players=2)
        with pytest.raises(ValueError, match="length"):
            extract_features_batch_gpu([state], [1, 2], BoardType.SQUARE8)


# =============================================================================
# curriculum_feedback.py regression tests
# =============================================================================


class TestCurriculumFeedbackRegressions:
    """Regression tests for bugs in app.training.curriculum_feedback."""

    def test_promotion_watcher_handles_first_promotion_for_unseen_config(self):
        """_on_model_promoted must not raise KeyError when config_key has no prior metrics."""
        fb = CurriculumFeedback()
        watcher = PromotionToCurriculumWatcher(feedback=fb)
        event = SimpleNamespace(payload={"config_key": "hex8_2p", "new_elo": 1620.0})

        watcher._on_model_promoted(event)

        metrics = fb.get_config_metrics("hex8_2p")
        assert metrics.model_count == 1
        assert fb.get_weight("hex8_2p") == pytest.approx(1.0)

    def test_early_stop_watcher_uses_get_weight_and_set_weight(self):
        """EarlyStopToCurriculumWatcher._on_early_stopped must work without AttributeError."""
        fb = CurriculumFeedback()
        watcher = EarlyStopToCurriculumWatcher(feedback=fb, auto_export=False)
        event = SimpleNamespace(
            payload={
                "config_key": "square8_2p",
                "reason": "loss_stagnation",
                "epoch": 15,
                "epochs_without_improvement": 8,
            }
        )

        asyncio.run(watcher._on_early_stopped(event))

        assert watcher.get_stats()["events_processed"] == 1
        assert fb.get_weight("square8_2p") > 1.0
        assert fb.get_weight("square8_2p") <= fb.weight_max

    def test_curriculum_feedback_ignores_non_finite_elo_and_weights(self):
        """NaN/Inf Elo or weights must never poison metrics or curriculum weights."""
        fb = CurriculumFeedback()
        fb.record_game("square8_2p", winner=1, model_elo=1550.0)
        fb.record_game("square8_2p", winner=1, model_elo=float("nan"))
        fb.record_promotion("square8_2p", promoted=True, new_elo=float("inf"))

        metrics = fb.get_config_metrics("square8_2p")
        assert math.isfinite(metrics.avg_elo)
        assert math.isfinite(metrics.elo_trend)

        fb.set_weight("square8_2p", 1.4)
        fb.set_weight("square8_2p", float("nan"))
        assert fb.get_weight("square8_2p") == pytest.approx(1.4)

    def test_quality_feedback_watcher_ignores_nan_quality_score(self):
        """NaN quality_score must not fall through to HIGH_QUALITY_MULTIPLIER or poison history."""
        watcher = QualityFeedbackWatcher(auto_export=False)
        watcher._on_quality_score_updated(
            SimpleNamespace(payload={"config_key": "hex8_2p", "quality_score": 0.1})
        )
        assert watcher.get_budget_multiplier("hex8_2p") == watcher.LOW_QUALITY_MULTIPLIER

        watcher._on_quality_score_updated(
            SimpleNamespace(payload={"config_key": "hex8_2p", "quality_score": float("nan")})
        )
        summary = watcher.get_quality_summary("hex8_2p")
        assert math.isfinite(summary["avg_quality"])
        assert watcher.get_budget_multiplier("hex8_2p") == watcher.LOW_QUALITY_MULTIPLIER

    def test_epoch_watcher_guards_zero_interval_and_non_finite_loss(self):
        """EpochToCurriculumWatcher must not divide by zero or poison history with NaN/Inf loss."""
        fb = CurriculumFeedback()
        watcher = EpochToCurriculumWatcher(
            feedback=fb,
            check_interval_epochs=0,
            auto_export=False,
        )
        watcher._on_epoch_completed(
            SimpleNamespace(payload={"config_key": "square8_2p", "epoch": 1, "val_loss": 0.5})
        )
        assert watcher.check_interval_epochs >= 1

        watcher2 = EpochToCurriculumWatcher(
            feedback=fb,
            check_interval_epochs=2,
            auto_export=False,
        )
        watcher2._on_epoch_completed(
            SimpleNamespace(payload={"config_key": "square8_2p", "epoch": 1, "val_loss": 0.5})
        )
        watcher2._on_epoch_completed(
            SimpleNamespace(payload={"config_key": "square8_2p", "epoch": 2, "val_loss": float("inf")})
        )
        watcher2._on_epoch_completed(
            SimpleNamespace(payload={"config_key": "square8_2p", "epoch": 3, "val_loss": float("nan")})
        )
        assert all(math.isfinite(loss) for _, loss in watcher2.get_loss_history("square8_2p"))
        assert watcher2.get_stats()["adjustments_made"] == 0

    def test_plateau_and_tournament_watchers_persist_and_export_adjusted_weights(
        self,
        tmp_path: Path,
    ):
        """Plateau and Tournament watchers must persist adjusted weights and export them."""
        fb = CurriculumFeedback()
        fb.update_model_count("hex8_2p", 3)

        plateau_export = tmp_path / "plateau_weights.json"
        plateau = PlateauToCurriculumWatcher(
            feedback=fb,
            plateau_weight_boost=0.35,
            rebalance_cooldown_seconds=0,
            auto_export=True,
            export_path=str(plateau_export),
        )
        base_weight = fb.get_curriculum_weights()["hex8_2p"]
        triggered = plateau._maybe_rebalance("hex8_2p", current_elo=1500.0, plateau_duration_games=60)
        assert triggered is True
        expected_plateau = round(min(fb.weight_max, base_weight + 0.35), 3)
        assert fb.get_weight("hex8_2p") == pytest.approx(expected_plateau)
        exported = json.loads(plateau_export.read_text(encoding="utf-8"))
        assert exported["weights"]["hex8_2p"] == pytest.approx(expected_plateau)

        fb2 = CurriculumFeedback()
        fb2.update_model_count("square8_2p", 3)
        tourney_export = tmp_path / "tourney_weights.json"
        tourney = TournamentToCurriculumWatcher(
            feedback=fb2,
            weight_adjustment=0.25,
            rebalance_cooldown_seconds=0,
            auto_export=True,
            export_path=str(tourney_export),
        )
        base_weight2 = fb2.get_curriculum_weights()["square8_2p"]
        adjusted = tourney._maybe_adjust_curriculum("square8_2p", win_rate=0.2, elo=1450.0)
        assert adjusted is True
        expected_tourney = round(min(fb2.weight_max, base_weight2 + 0.25), 3)
        assert fb2.get_weight("square8_2p") == pytest.approx(expected_tourney)
        exported2 = json.loads(tourney_export.read_text(encoding="utf-8"))
        assert exported2["weights"]["square8_2p"] == pytest.approx(expected_tourney)
