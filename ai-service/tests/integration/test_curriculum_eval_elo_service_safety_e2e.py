"""End-to-end tests for CurriculumFeedback, EvaluationStatusTracker, and EloService integrity.

Verifies real SQLite persistence, checkpoint validation, atomic JSON export,
and negative controls across:
1. CurriculumFeedback (`app/training/curriculum_feedback.py`)
2. EvaluationStatusTracker (`app/training/evaluation_status.py`)
3. EloService (`app/training/elo_service.py`)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from app.training.curriculum_feedback import CurriculumFeedback
from app.training.elo_service import EloService
from app.training.evaluation_status import EvaluationStatus, EvaluationStatusTracker


def test_curriculum_feedback_nan_bool_guards_atomic_export_and_unsubscribe(
    tmp_path: Path,
) -> None:
    """Prove CurriculumFeedback rejects NaN/bool stages & weights, exports JSON atomically, and unsubscribes cleanly."""
    mock_router = MagicMock()
    with patch("app.coordination.event_router.get_router", return_value=mock_router):
        fb = CurriculumFeedback()
        assert fb._curriculum_advanced_subscribed is True
        assert mock_router.subscribe.call_count == 2

        # 1. Negative controls: NaN/bool/negative stages in event or manual API must NOT clamp weight to 2.0
        fb.set_weight("hex8_2p", 1.1)
        assert fb.get_weight("hex8_2p") == 1.1
        # bool weight must be ignored (not coerced to 1.0)
        assert fb.set_weight("hex8_2p", True) == 1.1  # type: ignore[arg-type]
        assert fb.set_weight("hex8_2p", float("nan")) == 1.1

        for bad_stage in (float("nan"), True, -1, "3"):
            fb._on_curriculum_advanced({"config": "hex8_2p", "new_stage": bad_stage})
        assert fb.get_curriculum_stage("hex8_2p") == 0
        assert fb.get_weight("hex8_2p") == 1.1

        fb._on_curriculum_advanced(["not-a-dict"])
        fb._on_training_early_stopped(None)

        with pytest.raises(ValueError):
            fb.advance_stage("hex8_2p", True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            fb.advance_stage("hex8_2p", -2)

        # 2. record_game & record_promotion must ignore bool Elo (not corrupt avg_elo to 1.0)
        fb.record_game("hex8_2p", winner=1, model_elo=1640.0)
        fb.record_game("hex8_2p", winner=1, model_elo=True)  # type: ignore[arg-type]
        metrics = fb.get_config_metrics("hex8_2p")
        assert metrics.avg_elo > 1500.0

        with patch.object(fb, "_emit_curriculum_updated"):
            fb.record_promotion("hex8_2p", promoted=True, new_elo=True)  # type: ignore[arg-type]
        assert fb.get_config_metrics("hex8_2p").avg_elo > 1500.0

        # 3. Atomic export_weights_json rejects NaN override and leaves zero temp files
        out_file = tmp_path / "weights.json"
        fb.export_weights_json(str(out_file))
        parsed = json.loads(out_file.read_text())
        assert "hex8_2p" in parsed["weights"]
        assert not list(tmp_path.glob("*.tmp"))

        with pytest.raises(ValueError):
            fb.export_weights_json(str(out_file), weights_override={"hex8_2p": float("nan")})
        # Existing valid file stays intact after failed NaN export
        assert json.loads(out_file.read_text())["weights"] == parsed["weights"]
        assert not list(tmp_path.glob("*.tmp"))

        # 4. Unsubscribe cleanup resets subscription flag cleanly
        fb.unsubscribe_events()
        assert fb._curriculum_advanced_subscribed is False
        assert mock_router.unsubscribe.call_count == 2


def test_evaluation_status_tracker_validation_closed_db_recovery_and_backfill(
    tmp_path: Path,
) -> None:
    """Prove EvaluationStatusTracker validates inputs, recovers after closed connection, and backfills safely."""
    db_path = tmp_path / "unified_elo.db"
    tracker = EvaluationStatusTracker(db_path=db_path)

    # 1. Negative controls on registration, staleness thresholds, limits, and games_evaluated
    with pytest.raises(ValueError):
        tracker.register_model("", "hex8", 2)
    with pytest.raises(ValueError):
        tracker.register_model("m.pth", "", 2)
    with pytest.raises(ValueError):
        tracker.register_model("m.pth", "hex8", True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        tracker.register_model("m.pth", "hex8", 1)

    sha = "a" * 64
    row_id = tracker.register_model(
        "models/canonical_hex8_2p.pth",
        board_type="hex8",
        num_players=2,
        source="local",
        model_sha256=sha,
    )
    assert row_id is not None

    with pytest.raises(ValueError):
        tracker.record_evaluation_result(sha, "hex8", 2, "default", float("nan"), 10)
    with pytest.raises(ValueError):
        tracker.record_evaluation_result(sha, "hex8", 2, "default", 1500.0, 1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        tracker.get_stale_evaluations(max_age_days=float("nan"))
    with pytest.raises(ValueError):
        tracker.mark_stale_evaluations(max_age_days=-1.0)
    with pytest.raises(ValueError):
        tracker.mark_stale_evaluations(max_age_days=True)  # type: ignore[arg-type]

    # bool limit returns [] cleanly
    assert tracker.get_unevaluated_models(limit=True) == []  # type: ignore[arg-type]
    assert tracker.get_models_by_status(EvaluationStatus.PENDING, limit=True) == []  # type: ignore[arg-type]

    # 2. Record valid evaluation, close connection externally, and verify transparent reconnect
    assert tracker.record_evaluation_result(sha, "hex8", 2, "default", 1620.0, 30) is True
    tracker._get_connection().close()
    status = tracker.get_model_status(sha, "hex8", 2, "default")
    assert status is not None
    assert status.status == EvaluationStatus.EVALUATED
    assert status.elo_rating == 1620.0
    assert status.games_evaluated == 30

    # 3. Backfill from EloService's elo_ratings table is idempotent
    elo_svc = EloService(db_path=db_path, enforce_single_writer=False, use_raft=False)
    elo_svc.record_match("cand_a", "cand_b", winner="cand_a", board_type="hex8", num_players=2)
    backfilled1 = tracker.backfill_from_elo_ratings()
    assert backfilled1 == 2
    backfilled2 = tracker.backfill_from_elo_ratings()
    assert backfilled2 == 0
    tracker.close()


def test_elo_service_upsert_preservation_v4_player_validation_and_negative_controls(
    tmp_path: Path,
) -> None:
    """Prove EloService preserves deployable/composite columns on upsert, validates v4 player heads, and rejects bad match/harness values."""
    db_path = tmp_path / "elo.db"
    svc = EloService(db_path=db_path, enforce_single_writer=False, use_raft=False)

    # 1. Re-registering a deployable composite participant must NOT wipe is_deployable or composite columns
    comp_id = svc.register_composite_participant(
        nn_id="canonical_hex8_2p",
        ai_type="gumbel_mcts",
        config={"players": 2},
        board_type="hex8",
        num_players=2,
        nn_model_path="models/canonical_hex8_2p.pth",
    )
    svc.register_participant(
        participant_id=comp_id,
        ai_type="gumbel_mcts",
        use_neural_net=True,
        model_path="models/canonical_hex8_2p.pth",
        is_deployable=True,
    )
    # Re-register composite again (previously INSERT OR REPLACE reset is_deployable back to 0!)
    svc.register_composite_participant(
        nn_id="canonical_hex8_2p",
        ai_type="gumbel_mcts",
        config={"players": 2},
        board_type="hex8",
        num_players=2,
        nn_model_path="models/canonical_hex8_2p.pth",
    )
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT is_composite, nn_model_id, is_deployable FROM participants WHERE participant_id = ?",
            (comp_id,),
        ).fetchone()
    assert row is not None
    assert row["is_composite"] == 1
    assert row["nn_model_id"] == "canonical_hex8_2p"
    assert row["is_deployable"] == 1

    # 2. v4 checkpoint (value_fc3.weight with 4 players, no top-level num_players) MUST be caught when registering as 2p
    v4_ckpt_path = tmp_path / "v4_hex8_4p.pth"
    torch.save(
        {
            "model_state_dict": {
                "conv1.weight": torch.randn(8, 16, 5, 5),
                "value_fc3.weight": torch.randn(4, 16),
                "value_fc3.bias": torch.randn(4),
            }
        },
        v4_ckpt_path,
    )
    is_valid_2p, actual_np = svc._validate_model_player_count(str(v4_ckpt_path), expected_num_players=2)
    assert is_valid_2p is False
    assert actual_np == 4
    is_valid_4p, actual_np_4p = svc._validate_model_player_count(str(v4_ckpt_path), expected_num_players=4)
    assert is_valid_4p is True
    assert actual_np_4p == 4

    # 3. Negative controls: bool/negative/NaN inputs rejected in record_match & record_multi_harness_evaluation
    with pytest.raises(ValueError):
        svc.record_match("", "p2", "p2", "hex8", 2)
    with pytest.raises(ValueError):
        svc.record_match("p1", "p2", "p1", "hex8", True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        svc.record_match("p1", "p2", "p1", "hex8", 2, game_length=-5)
    with pytest.raises(ValueError):
        svc.record_match("p1", "p2", "p1", "hex8", 2, duration_sec=float("nan"))

    with pytest.raises(ValueError):
        svc.record_multi_harness_evaluation(
            model_path="models/canonical_hex8_2p.pth",
            board_type="hex8",
            num_players=2,
            harness_results={"gumbel_mcts": {"elo": True, "games_played": 10}},
        )
    with pytest.raises(ValueError):
        svc.record_multi_harness_evaluation(
            model_path="models/canonical_hex8_2p.pth",
            board_type="hex8",
            num_players=2,
            harness_results={"gumbel_mcts": {"elo": 1550.0, "games_played": -1}},
        )


def test_record_match_stores_numpy_counts_as_numbers(tmp_path: Path) -> None:
    """Numpy counts are valid input and must not reach SQLite as raw bytes."""
    db_path = tmp_path / "numpy_counts.db"
    svc = EloService(db_path=db_path, enforce_single_writer=False, use_raft=False)
    svc.record_match(
        "p1", "p2", "p1", "hex8", np.int64(2), game_length=np.int64(41), duration_sec=np.float32(1.5)
    )
    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute("SELECT game_length, duration_sec, num_players FROM match_history").fetchone()
    assert row == (41, 1.5, 2)
