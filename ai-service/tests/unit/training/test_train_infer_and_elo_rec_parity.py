"""RED->GREEN regression tests for train_dataset_inference.py and elo_recording.py (Wave 53)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.models import BoardType
from app.training.elo_recording import (
    EloMatchSpec,
    HarnessType,
    ModelType,
    _detect_from_checkpoint,
    detect_model_type,
    record_baseline_calibration_match,
    record_gauntlet_match,
    record_selfplay_match,
    safe_record_elo,
    validate_harness_compatibility,
)
from app.training.train_dataset_inference import (
    _read_npz_metadata,
    infer_dataset_metadata,
)

# =============================================================================
# train_dataset_inference.py RED->GREEN tests
# =============================================================================


class TestTrainDatasetInferenceParity:
    def test_streaming_square8_and_hex_v5_infer_correct_encoding_channels(self):
        """Square streaming fallback must be 56ch (14*4) and hex v5-heavy 64ch (16*4), NOT 40ch."""
        sq_cfg = SimpleNamespace(
            board_type=BoardType.SQUARE8,
            history_length=3,
            feature_version=1,
            model_id="ringrift_sq8_2p",
        )
        sq_res = infer_dataset_metadata(
            data_path="",
            config=sq_cfg,
            num_players=2,
            model_version="v2",
            use_streaming=True,
            BoardType=BoardType,
            get_policy_size_for_board=lambda _bt: 7000,
            normalize_board_type=lambda bt: bt.value,
        )
        assert sq_res.encoding_channels == 56

        hex_v5_cfg = SimpleNamespace(
            board_type=BoardType.HEX8,
            history_length=3,
            feature_version=3,
            model_id="ringrift_hex8_2p",
        )
        hex_v5_res = infer_dataset_metadata(
            data_path="",
            config=hex_v5_cfg,
            num_players=2,
            model_version="v5-heavy",
            use_streaming=True,
            BoardType=BoardType,
            get_policy_size_for_board=lambda _bt: 4500,
            normalize_board_type=lambda bt: bt.value,
        )
        assert hex_v5_res.use_hex_v5 is True
        assert hex_v5_res.encoding_channels == 64

    def test_non_default_history_length_square_dataset_accepted(self, tmp_path):
        """A valid square8 dataset with history_length=1 (14*2=28ch) must not raise ENCODING MISMATCH."""
        npz_path = tmp_path / "sq8_h1.npz"
        np.savez(
            npz_path,
            features=np.zeros((2, 28, 8, 8), dtype=np.float32),
            globals=np.zeros((2, 20), dtype=np.float32),
            history_length=np.asarray(1),
            feature_version=np.asarray(1),
            policy_encoding=np.asarray("board_aware"),
        )
        cfg = SimpleNamespace(
            board_type=BoardType.SQUARE8,
            history_length=1,
            feature_version=1,
            model_id="ringrift_sq8_2p",
        )
        res = infer_dataset_metadata(
            data_path=str(npz_path),
            config=cfg,
            num_players=2,
            model_version="v2",
            use_streaming=False,
            BoardType=BoardType,
            get_policy_size_for_board=lambda _bt: 7000,
            normalize_board_type=lambda bt: bt.value,
        )
        assert res.encoding_channels == 28

    def test_infer_dataset_metadata_works_with_default_optional_refs_and_none_model_id(self):
        """Default BoardType/get_policy_size_for_board=None and model_id=None must not crash."""
        cfg = SimpleNamespace(
            board_type=BoardType.HEX8,
            history_length=3,
            feature_version=1,
            model_id=None,
        )
        res = infer_dataset_metadata(
            data_path="",
            config=cfg,
            num_players=2,
            model_version="v2",
            use_streaming=True,
        )
        assert res.board_size == 9
        assert res.use_hex_model is True
        assert res.encoding_channels == 40
        assert res.policy_size > 0

    def test_read_npz_metadata_supports_pol_indices_and_handles_none_entries(self, tmp_path):
        """parallel_selfplay writes pol_indices; object arrays with None entries must not abort metadata read."""
        npz_path = tmp_path / "pol.npz"
        pol = np.empty(2, dtype=object)
        pol[0] = None
        pol[1] = np.array([3, 17, 41], dtype=np.int64)
        np.savez(
            npz_path,
            features=np.zeros((2, 56, 8, 8), dtype=np.float32),
            globals=np.zeros((2, 20), dtype=np.float32),
            pol_indices=pol,
            history_length=np.asarray(3),
        )
        meta = _read_npz_metadata(str(npz_path), distributed=False, is_main=True)
        assert meta.in_channels == 56
        assert meta.globals_dim == 20
        assert meta.history_length == 3
        assert meta.inferred_policy_size == 42

    def test_hex_model_rejects_sq19_and_square_model_id_mismatch_on_resume(self):
        cfg = SimpleNamespace(
            board_type=BoardType.HEX8,
            history_length=3,
            feature_version=1,
            model_id="ringrift_sq19_2p",
        )
        with pytest.raises(ValueError, match="HexNeuralNet"):
            infer_dataset_metadata(
                data_path="",
                config=cfg,
                num_players=2,
                model_version="v2",
                use_streaming=True,
                resume_path="fake_ckpt.pth",
                detect_tier_from_checkpoint=lambda *_a, **_kw: None,
            )


# =============================================================================
# elo_recording.py RED->GREEN tests
# =============================================================================


class TestEloRecordingParity:
    def test_elo_match_spec_does_not_mutate_caller_metadata_and_validates_fields(self):
        shared_meta = {"source": "gauntlet"}
        spec1 = EloMatchSpec(
            participant_a="nnue_v1",
            participant_b="heuristic",
            winner="nnue_v1",
            board_type="hex8",
            num_players=2,
            harness_type=HarnessType.MINIMAX,
            metadata=shared_meta,
        )
        assert "model_type_a" not in shared_meta
        assert spec1.metadata["model_type_a"] == "nnue"

        # Invalid winner (neither participant_a, participant_b, nor None) must raise
        with pytest.raises(ValueError, match="winner"):
            EloMatchSpec(
                participant_a="model_a",
                participant_b="model_b",
                winner="typo_model",
                board_type="hex8",
                num_players=2,
                harness_type=HarnessType.GUMBEL_MCTS,
            )

        # Invalid num_players / same participant / negative duration / NaN duration
        with pytest.raises(ValueError, match="num_players"):
            EloMatchSpec(
                participant_a="a",
                participant_b="b",
                winner="a",
                board_type="hex8",
                num_players=1,
                harness_type=HarnessType.HEURISTIC,
            )
        with pytest.raises(ValueError, match="distinct"):
            EloMatchSpec(
                participant_a="same",
                participant_b="same",
                winner="same",
                board_type="hex8",
                num_players=2,
                harness_type=HarnessType.HEURISTIC,
            )
        with pytest.raises(ValueError, match="duration_sec"):
            EloMatchSpec(
                participant_a="a",
                participant_b="b",
                winner="a",
                board_type="hex8",
                num_players=2,
                harness_type=HarnessType.HEURISTIC,
                duration_sec=float("nan"),
            )

    def test_safe_record_elo_clears_error_fields_when_recording_succeeds_despite_validation_warnings(self):
        """Informational validation warnings must not leave result.error set when result.success is True."""
        spec = EloMatchSpec(
            participant_a="model_a",
            participant_b="model_b",
            winner="model_a",
            board_type="hex8",
            num_players=3,
            harness_type=HarnessType.MINIMAX,  # triggers informational 2p warning
        )
        mock_service = MagicMock()
        mock_service.get_rating.return_value = SimpleNamespace(rating=1500.0)
        mock_service.record_match.return_value = SimpleNamespace(match_id="m_123")

        with (
            patch("app.training.elo_service.get_elo_service", return_value=mock_service),
            patch("app.training.elo_recording._emit_elo_event"),
        ):
            res = safe_record_elo(spec, use_dlq=False)

        assert res.success is True
        assert len(res.validation_errors) > 0
        assert res.error is None
        assert res.error_type is None

    def test_record_gauntlet_and_selfplay_accept_string_harness_and_validate_winners(self):
        mock_service = MagicMock()
        mock_service.get_rating.return_value = SimpleNamespace(rating=1500.0)
        mock_service.record_match.return_value = SimpleNamespace(match_id="m_1")

        with (
            patch("app.training.elo_service.get_elo_service", return_value=mock_service),
            patch("app.training.elo_recording._emit_elo_event"),
        ):
            res_g = record_gauntlet_match(
                model_id="canonical_hex8_2p",
                baseline="heuristic",
                model_won=True,
                board_type="hex8",
                num_players=2,
                harness_type=cast(Any, "gumbel_mcts"),
            )
            assert res_g.success is True

            res_s = record_selfplay_match(
                model_id="canonical_hex8_2p",
                board_type="hex8",
                num_players=2,
                harness_type=cast(Any, "gumbel_mcts"),
                winner_player=0,
            )
            assert res_s.success is True

        # Out-of-range winner_player in selfplay must raise instead of awarding p1
        with pytest.raises(ValueError, match="winner_player"):
            record_selfplay_match(
                model_id="m",
                board_type="hex8",
                num_players=2,
                harness_type=HarnessType.GUMBEL_MCTS,
                winner_player=5,
            )

        # Unknown winner in baseline calibration must raise instead of silently recording a draw
        with pytest.raises(ValueError, match="winner"):
            record_baseline_calibration_match(
                baseline_a="random",
                baseline_b="heuristic",
                winner="typo_baseline",
                board_type="hex8",
                num_players=2,
            )

    def test_detect_model_type_handles_baseline_directory_paths_nnue_baseline_and_none_metadata(self, tmp_path):
        # Model checkpoint inside a directory named 'baseline_run' is still NEURAL_NET, not NONE
        assert detect_model_type("runs/baseline_2026/best_model.pth") == ModelType.NEURAL_NET
        # NNUE model with 'baseline' in its name is NNUE, not NONE
        assert detect_model_type("ringrift_nnue_baseline_v1") == ModelType.NNUE
        # Regular baselines still return NONE
        assert detect_model_type("heuristic") == ModelType.NONE
        assert detect_model_type("none:random:d2") == ModelType.NONE

        # Checkpoint with metadata={"model_type": None} must not crash
        ckpt = tmp_path / "m.pth"
        ckpt.write_bytes(b"fake")
        with patch(
            "app.utils.torch_utils.safe_load_checkpoint",
            return_value={"metadata": {"model_type": None, "architecture": None}},
        ):
            assert _detect_from_checkpoint(ckpt) == ModelType.NEURAL_NET

    def test_validate_harness_compatibility_checks_policy_only_maxn_and_brs_lower_bound(self):
        # POLICY_ONLY requires a neural model
        errs_pol = validate_harness_compatibility(HarnessType.POLICY_ONLY, ModelType.NONE, 2)
        assert len(errs_pol) >= 1

        # BRS and MAXN reject < 2 players
        errs_brs = validate_harness_compatibility(HarnessType.BRS, ModelType.NNUE, 1)
        assert len(errs_brs) >= 1
        errs_maxn = validate_harness_compatibility(HarnessType.MAXN, ModelType.NNUE, 1)
        assert len(errs_maxn) >= 1
