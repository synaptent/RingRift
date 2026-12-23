"""Regression tests for Wave 41: feedback_accelerator.py and composite_participant.py.

Covers verified bugs in:
- feedback_accelerator.py:
  1. SQLite connection FD leak in _get_connection() context manager
  2. TrainingIntensity.PAUSED bypassed when optimizer_should_fast_track() is True
  3. Module-level record_training_complete(config_key, success=True) silently
     converting success to False due to default loss_improved=False
  4. _on_evaluation_completed falsy-zero new_elo=0.0 and missing config_key fallback
  5. NaN/Inf Elo poisoning ConfigMomentum, DB NOT NULL crash, and lookback < 2 slice bug
  6. _load_state crashing on unknown/corrupt enum values in persisted DB
  7. record_games_generated allowing negative increments
- composite_participant.py:
  8. encode_config_hash: ebmo bool fallback ("deTrue" unparseable), minimax/maxn/brs
     key-order sensitivity, and NaN/Inf float crash
  9. decode_config_hash: NaN/Inf tokens injected into decoded config
  10. is_composite_id / parse_composite_participant_id accepting empty segments ("::")
  11. ModelType.from_model_path missing "v5-heavy" hyphenated variant & parent-dir pollution
  12. get_participant_category & is_multiplayer_nnue_participant misclassifying
      normalized canonical_nnue_* / canonical_nnue_mp_* participant IDs
  13. strip_version_suffix missing _v5-heavy / _v3.1 & parse_participant clobbering
      original config_hash
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import app.training.feedback_accelerator as fa_module
from app.training.composite_participant import (
    STANDARD_ALGORITHM_CONFIGS,
    ModelType,
    ParticipantCategory,
    decode_config_hash,
    encode_config_hash,
    get_participant_category,
    is_composite_id,
    is_multiplayer_nnue_participant,
    make_composite_participant_id,
    parse_composite_participant_id,
    parse_participant,
    strip_version_suffix,
)
from app.training.feedback_accelerator import (
    ConfigMomentum,
    FeedbackAccelerator,
    MomentumState,
    TrainingIntensity,
    _on_evaluation_completed,
    record_training_complete,
)


@pytest.fixture
def isolated_accelerator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an isolated FeedbackAccelerator backed by a temporary SQLite DB."""
    db_path = tmp_path / "accelerator.db"
    FeedbackAccelerator._instance = None
    fa_module._accelerator = None
    monkeypatch.setattr(fa_module, "FEEDBACK_DB_PATH", db_path)
    with patch.object(FeedbackAccelerator, "_auto_wire_events"):
        acc = FeedbackAccelerator()
        fa_module._accelerator = acc
    yield acc, db_path
    FeedbackAccelerator._instance = None
    fa_module._accelerator = None


# =============================================================================
# feedback_accelerator.py regression tests
# =============================================================================


class TestFeedbackAcceleratorParity:
    def test_get_connection_closes_sqlite_connection_on_exit(
        self, isolated_accelerator
    ) -> None:
        acc, _ = isolated_accelerator
        with acc._get_connection() as conn:
            conn.execute("SELECT 1").fetchone()

        # Connection must be closed after exiting the context manager
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")

    def test_paused_intensity_never_trains_even_when_fast_track_is_true(
        self, isolated_accelerator
    ) -> None:
        acc, _ = isolated_accelerator
        acc.record_elo_update("hex8_2p", 1550.0, 100)
        acc.record_games_generated("hex8_2p", 500)
        acc.set_intensity("hex8_2p", TrainingIntensity.PAUSED)

        with (
            patch("app.training.feedback_accelerator.get_dynamic_threshold", return_value=50),
            patch("app.training.feedback_accelerator.optimizer_should_fast_track", return_value=True),
        ):
            decision = acc.get_training_decision("hex8_2p")

        assert decision.should_train is False
        assert decision.intensity == TrainingIntensity.PAUSED
        assert decision.epochs_multiplier == 0.0

    def test_module_record_training_complete_preserves_success_by_default(
        self, isolated_accelerator
    ) -> None:
        acc, _ = isolated_accelerator
        with patch.object(acc, "record_training_complete") as mock_complete:
            record_training_complete("hex8_2p", success=True, games_used=100)

        mock_complete.assert_called_once()
        assert mock_complete.call_args.kwargs["success"] is True

    def test_on_evaluation_completed_handles_zero_elo_and_config_key(
        self, isolated_accelerator
    ) -> None:
        acc, _ = isolated_accelerator
        event = MagicMock()
        event.payload = {
            "config_key": "hex8_2p",
            "new_elo": 0.0,
            "elo": 1500.0,
            "games_played": 25,
            "model_id": "broken_v1",
        }

        _on_evaluation_completed(event)

        momentum = acc.get_config_momentum("hex8_2p")
        assert momentum is not None
        assert momentum.current_elo == 0.0

    def test_non_finite_elo_rejected_and_invalid_trend_lookback_safe(
        self, isolated_accelerator
    ) -> None:
        acc, _ = isolated_accelerator
        acc.record_elo_update("hex8_2p", 1520.0, 50)
        acc.record_elo_update("hex8_2p", 1560.0, 100)

        # NaN and Inf updates must not crash SQLite or poison current_elo
        acc.record_elo_update("hex8_2p", float("nan"), 120)
        acc.record_elo_update("hex8_2p", float("inf"), 130)

        momentum = acc.get_config_momentum("hex8_2p")
        assert momentum is not None
        assert momentum.current_elo == 1560.0
        assert len(momentum.elo_history) == 2
        assert math.isfinite(momentum.get_elo_trend())

        # lookback < 2 must return 0.0 instead of slicing [-0:] (all history)
        assert momentum.get_elo_trend(lookback=0) == 0.0
        assert momentum.get_elo_trend(lookback=1) == 0.0
        assert momentum.get_elo_trend(lookback=-3) == 0.0

        # Direct ConfigMomentum.add_snapshot also rejects NaN
        cm = ConfigMomentum(config_key="sq8_2p")
        cm.add_snapshot(1500.0, 10)
        cm.add_snapshot(float("nan"), 20)
        assert cm.current_elo == 1500.0
        assert len(cm.elo_history) == 1

    def test_load_state_survives_unknown_enum_values_in_db(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db_path = tmp_path / "corrupt_enum.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE config_momentum (
                config_key TEXT PRIMARY KEY,
                current_elo REAL DEFAULT 1500,
                momentum_state TEXT DEFAULT 'stable',
                intensity TEXT DEFAULT 'normal',
                games_since_training INTEGER DEFAULT 0,
                last_training_time REAL DEFAULT 0,
                consecutive_improvements INTEGER DEFAULT 0,
                consecutive_plateaus INTEGER DEFAULT 0,
                last_promotion_elo REAL DEFAULT 1500,
                total_promotions INTEGER DEFAULT 0,
                updated_at REAL DEFAULT 0
            );
            CREATE TABLE elo_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                config_key TEXT NOT NULL,
                elo REAL NOT NULL,
                games_played INTEGER NOT NULL,
                model_id TEXT,
                timestamp REAL NOT NULL
            );
            INSERT INTO config_momentum (config_key, current_elo, momentum_state, intensity)
            VALUES ('hex8_2p', 1550.0, 'legacy_unknown_state', 'adjusted');
            """
        )
        conn.commit()
        conn.close()

        FeedbackAccelerator._instance = None
        monkeypatch.setattr(fa_module, "FEEDBACK_DB_PATH", db_path)
        try:
            with patch.object(FeedbackAccelerator, "_auto_wire_events"):
                acc = FeedbackAccelerator()
            momentum = acc.get_config_momentum("hex8_2p")
            assert momentum is not None
            assert momentum.momentum_state == MomentumState.STABLE
            assert momentum.intensity == TrainingIntensity.NORMAL
        finally:
            FeedbackAccelerator._instance = None

    def test_record_games_generated_ignores_negative_counts(
        self, isolated_accelerator
    ) -> None:
        acc, _ = isolated_accelerator
        acc.record_games_generated("hex8_2p", 40)
        acc.record_games_generated("hex8_2p", -100)
        assert acc._configs["hex8_2p"].games_since_training == 40


# =============================================================================
# composite_participant.py regression tests
# =============================================================================


class TestCompositeParticipantParity:
    def test_encode_config_hash_handles_bool_fallback_nnue_priority_and_nan(self) -> None:
        # Standard ebmo config has primary key direct_eval=True -> must encode "de1", not "deTrue"
        ebmo_hash = encode_config_hash(STANDARD_ALGORITHM_CONFIGS["ebmo"], "ebmo")
        assert ebmo_hash == "de1"
        decoded_ebmo = decode_config_hash(ebmo_hash, "ebmo")
        assert decoded_ebmo["direct_eval"] is True

        # Minimax/MaxN/BRS must prioritize depth regardless of dict key insertion order
        reordered_minimax = {"use_nnue": True, "alpha_beta": True, "depth": 6}
        assert encode_config_hash(reordered_minimax, "minimax") == "dp6"

        # Non-finite float must not crash with ValueError/OverflowError
        nan_hash = encode_config_hash({"temperature": float("nan")}, "policy_only")
        assert isinstance(nan_hash, str)
        assert "nan" not in nan_hash.lower()

    def test_decode_config_hash_rejects_non_finite_numeric_tokens(self) -> None:
        decoded_neg_inf = decode_config_hash("t-inf", "policy_only")
        assert math.isfinite(decoded_neg_inf["temperature"])
        assert (
            decoded_neg_inf["temperature"]
            == STANDARD_ALGORITHM_CONFIGS["policy_only"]["temperature"]
        )

        decoded_overflow = decode_config_hash("b1e500", "gumbel_mcts")
        assert math.isfinite(decoded_overflow["budget"])
        assert decoded_overflow["budget"] == STANDARD_ALGORITHM_CONFIGS["gumbel_mcts"]["budget"]

    def test_composite_id_validation_rejects_empty_segments(self) -> None:
        for bad_id in ("::", ":mcts:s800", "model::s800", "model:mcts:", " :mcts:s800"):
            assert is_composite_id(bad_id) is False
            with pytest.raises(ValueError):
                parse_composite_participant_id(bad_id)

    def test_model_type_from_model_path_handles_hyphenated_v5_heavy_and_parent_dirs(
        self,
    ) -> None:
        assert (
            ModelType.from_model_path("models/canonical_hex8_2p_v5-heavy.pth")
            == ModelType.NN_V5_HEAVY
        )
        # Parent directory containing "v5" must not override a v2 model filename
        assert (
            ModelType.from_model_path("/data/v5_archive/canonical_hex8_2p_v2.pth")
            == ModelType.NN_V2
        )

    def test_normalized_canonical_nnue_ids_classify_consistently(self) -> None:
        pid_2p = make_composite_participant_id("canonical_nnue_v1_sq8_2p", "minimax")
        assert pid_2p.startswith("ringrift_best_nnue_v1_sq8_2p:")
        assert get_participant_category(pid_2p) == ParticipantCategory.NNUE

        pid_mp = make_composite_participant_id("canonical_nnue_mp_v1_hex8_4p", "maxn")
        assert pid_mp.startswith("ringrift_best_nnue_mp_v1_hex8_4p:")
        assert get_participant_category(pid_mp) == ParticipantCategory.NNUE_MP
        assert is_multiplayer_nnue_participant(pid_mp) is True

    def test_strip_version_suffix_and_parse_participant_preserve_contract(self) -> None:
        assert (
            strip_version_suffix("ringrift_best_hex8_2p_v5-heavy-large")
            == "ringrift_best_hex8_2p"
        )
        assert strip_version_suffix("ringrift_best_hex8_2p_v3.1") == "ringrift_best_hex8_2p"

        parsed = parse_participant("ringrift_v5:brs:abc123")
        assert parsed.config_hash == "abc123"
