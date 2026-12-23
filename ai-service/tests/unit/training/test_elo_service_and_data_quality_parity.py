"""RED->GREEN regression tests for app.training.elo_service and app.training.data_quality."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from app.training.data_quality import (
    TrainingDataValidator,
    validate_database_for_export,
    validate_multiplayer_training_data,
)
from app.training.elo_service import EloService


class TestDataQualityParity:
    def test_validate_database_for_export_detects_corrupted_3p_place_ring_in_move_json(
        self, tmp_path: Path
    ):
        db_path = tmp_path / "corrupt_3p.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                winner INTEGER,
                total_moves INTEGER NOT NULL,
                game_status TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE game_moves (
                game_id TEXT NOT NULL,
                move_number INTEGER NOT NULL,
                move_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO games VALUES ('g1', 'hex8', 3, 1, 10, 'completed')"
        )
        corrupt_move = json.dumps({"type": "place_ring", "player": 1, "to": None})
        for i in range(10):
            conn.execute(
                "INSERT INTO game_moves VALUES ('g1', ?, ?)",
                (i, corrupt_move),
            )
        conn.commit()
        conn.close()

        valid, msg = validate_database_for_export(db_path, board_type="hex8", num_players=3)
        assert valid is False
        assert "PLACE_RING with to=None" in msg

    def test_validate_multiplayer_training_data_rejects_nan_inf_and_handles_empty(
        self, tmp_path: Path
    ):
        nan_npz = tmp_path / "nan_mp.npz"
        values_mp = np.ones((20, 3), dtype=np.float32) * 0.5
        values_mp[3, 1] = np.nan
        np.savez(
            nan_npz,
            features=np.zeros((20, 4, 8, 8), dtype=np.float32),
            values_mp=values_mp,
            num_players=np.full(20, 3, dtype=np.int32),
        )
        res_nan = validate_multiplayer_training_data(nan_npz, expected_players=3, min_samples=5)
        assert res_nan.valid is False
        assert any("NaN" in e or "Inf" in e for e in res_nan.errors)

        empty_npz = tmp_path / "empty_mp.npz"
        np.savez(
            empty_npz,
            features=np.zeros((0, 4, 8, 8), dtype=np.float32),
            values_mp=np.zeros((0, 3), dtype=np.float32),
            num_players=np.zeros((0,), dtype=np.int32),
        )
        res_empty = validate_multiplayer_training_data(
            empty_npz, expected_players=3, min_samples=1
        )
        assert res_empty.valid is False
        assert res_empty.num_samples == 0

    def test_validate_labels_rejects_nan_and_inf_in_policy_values(self, tmp_path: Path):
        npz_path = tmp_path / "nan_policy.npz"
        policy_indices = np.empty(2, dtype=object)
        policy_values = np.empty(2, dtype=object)
        policy_indices[0] = np.array([0, 1], dtype=np.int32)
        policy_values[0] = np.array([0.5, np.nan], dtype=np.float32)
        policy_indices[1] = np.array([0, 1], dtype=np.int32)
        policy_values[1] = np.array([0.5, 0.5], dtype=np.float32)
        np.savez(
            npz_path,
            features=np.zeros((2, 4, 8, 8), dtype=np.float32),
            values=np.array([0.5, -0.5], dtype=np.float32),
            policy_indices=policy_indices,
            policy_values=policy_values,
        )

        validator = TrainingDataValidator()
        assert validator.validate_labels(npz_path) is False

    def test_validate_npz_file_rejects_policy_values_length_mismatch(self, tmp_path: Path):
        npz_path = tmp_path / "mismatch_policy.npz"
        np.savez(
            npz_path,
            features=np.zeros((4, 2, 8, 8), dtype=np.float32),
            values=np.zeros((4,), dtype=np.float32),
            policy_indices=np.zeros((4, 2), dtype=np.int32),
            policy_values=np.zeros((2, 2), dtype=np.float32),
        )
        validator = TrainingDataValidator()
        assert validator.validate_npz_file(npz_path) is False

    def test_check_feature_distribution_preserves_both_nan_and_inf_warnings(self, tmp_path: Path):
        npz_path = tmp_path / "nan_and_inf.npz"
        features = np.zeros((2, 2, 4, 4), dtype=np.float32)
        features[0, 0, 0, 0] = np.nan
        features[0, 1, 0, 0] = np.inf
        np.savez(npz_path, features=features, values=np.zeros(2, dtype=np.float32))

        validator = TrainingDataValidator()
        stats = validator.check_feature_distribution(npz_path)
        assert "NaN" in stats.get("warning", "")
        assert "Inf" in stats.get("warning", "")


class TestEloServiceParity:
    def test_transaction_rolls_back_on_non_sqlite_exceptions(self, tmp_path: Path):
        svc = EloService(db_path=tmp_path / "elo.db", enforce_single_writer=False, use_raft=False)
        with pytest.raises(RuntimeError, match="mid-transaction failure"), svc._transaction() as conn:
            conn.execute(
                "INSERT INTO participants (participant_id, ai_type) VALUES (?, ?)",
                ("uncommitted_model", "neural_net"),
            )
            raise RuntimeError("mid-transaction failure")

        # Next transaction must NOT silently commit the rolled-back write!
        with svc._transaction() as conn:
            conn.execute(
                "INSERT INTO participants (participant_id, ai_type) VALUES (?, ?)",
                ("good_model", "neural_net"),
            )

        rows = svc.execute_query(
            "SELECT participant_id FROM participants WHERE participant_id = ?",
            ("uncommitted_model",),
        )
        assert rows == []

    def test_record_match_rejects_invalid_winner_and_invalid_num_players(
        self, tmp_path: Path
    ):
        svc = EloService(db_path=tmp_path / "elo.db", enforce_single_writer=False, use_raft=False)
        with pytest.raises(ValueError, match="winner"):
            svc.record_match("m1", "m2", winner="typo_m3", board_type="square8", num_players=2)

        with pytest.raises(ValueError, match="num_players"):
            svc.record_match("m1", "m2", winner="m1", board_type="square8", num_players=1)

    def test_record_multi_harness_evaluation_preserves_peak_rating_and_rejects_nonfinite(
        self, tmp_path: Path
    ):
        svc = EloService(db_path=tmp_path / "elo.db", enforce_single_writer=False, use_raft=False)
        ids = svc.record_multi_harness_evaluation(
            model_path="models/test_model.pth",
            board_type="hex8",
            num_players=2,
            harness_results={"gumbel_mcts": {"elo": 1750.0, "games_played": 20, "wins": 15}},
        )
        pid = ids["gumbel_mcts"]

        # Re-evaluating at a lower Elo must preserve peak_rating == 1750.0
        svc.record_multi_harness_evaluation(
            model_path="models/test_model.pth",
            board_type="hex8",
            num_players=2,
            harness_results={"gumbel_mcts": {"elo": 1680.0, "games_played": 30, "wins": 20}},
        )
        rows = svc.execute_query(
            "SELECT rating, peak_rating FROM elo_ratings WHERE participant_id = ? AND board_type = 'hex8' AND num_players = 2",
            (pid,),
        )
        assert rows[0]["rating"] == pytest.approx(1680.0)
        assert rows[0]["peak_rating"] == pytest.approx(1750.0)

        with pytest.raises(ValueError, match="finite"):
            svc.record_multi_harness_evaluation(
                model_path="models/test_model.pth",
                board_type="hex8",
                num_players=2,
                harness_results={"gumbel_mcts": {"elo": float("nan"), "games_played": 5}},
            )

    def test_participant_alias_resolves_multi_hop_and_ignores_self_alias_or_cycles(
        self, tmp_path: Path
    ):
        svc = EloService(db_path=tmp_path / "elo.db", enforce_single_writer=False, use_raft=False)
        svc._create_participant_alias("m_v1", "m_v1", "hash1")
        assert svc._resolve_participant_alias("m_v1") == "m_v1"

        svc._create_participant_alias("m_v1", "m_v2", "hash1")
        svc._create_participant_alias("m_v2", "m_v3", "hash1")
        assert svc._resolve_participant_alias("m_v3") == "m_v1"

        # Introduce a cycle directly and verify bounded termination
        with svc._transaction() as conn:
            conn.execute(
                "INSERT INTO participant_aliases (primary_participant_id, alias_participant_id, content_sha256) VALUES (?, ?, ?)",
                ("m_v3", "m_v1", "hash1"),
            )
        resolved = svc._resolve_participant_alias("m_v3")
        assert resolved in ("m_v1", "m_v2", "m_v3")
