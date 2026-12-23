"""Regression tests for data_validation.py and unified_data_validator.py parity/integrity fixes."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.training.data_validation import (
    DataValidator,
    DataValidatorConfig,
    ValidationIssueType,
    validate_npz_header,
)
from app.training.nnue_dataset import NNUESample
from app.training.unified_data_validator import (
    UnifiedDataValidator,
    ValidationType,
)


class TestDataValidatorParityFixes:
    """Tests covering live bugs in app/training/data_validation.py."""

    def test_validate_npz_closes_npz_handle(self, tmp_path: Path) -> None:
        """validate_npz must close the NpzFile handle to avoid FD leaks."""
        npz_path = tmp_path / "sample.npz"
        np.savez_compressed(
            npz_path,
            values=np.array([0.1, -0.2, 0.5], dtype=np.float32),
            features=np.ones((3, 4, 4), dtype=np.float32),
        )

        closed = {"flag": False}
        real_safe_load = __import__(
            "app.training.data_validation", fromlist=["safe_load_npz"]
        ).safe_load_npz

        class TrackingNpz:
            def __init__(self, inner):
                self._inner = inner

            def keys(self):
                return self._inner.keys()

            def __iter__(self):
                return iter(self._inner)

            def __getitem__(self, key):
                return self._inner[key]

            def close(self):
                closed["flag"] = True
                return self._inner.close()

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                closed["flag"] = True
                return self._inner.__exit__(exc_type, exc_val, exc_tb)

        def wrapped_loader(*args, **kwargs):
            return TrackingNpz(real_safe_load(*args, **kwargs))

        with patch("app.training.data_validation.safe_load_npz", side_effect=wrapped_loader):
            validator = DataValidator()
            result = validator.validate_npz(npz_path)

        assert result.valid is True
        assert closed["flag"] is True

    def test_validate_arrays_populates_and_resets_policy_sum_stats(self) -> None:
        """validate_arrays must copy policy_sum_stats to ValidationResult and reset between calls."""
        validator = DataValidator()

        res_with_policy = validator.validate_arrays(
            {
                "values": np.array([0.5, -0.5], dtype=np.float32),
                "policy_values": np.array([[0.25, 0.75], [0.4, 0.6]], dtype=np.float32),
            }
        )
        assert res_with_policy.valid is True
        assert res_with_policy.policy_sum_stats is not None
        assert res_with_policy.policy_sum_stats["min"] == pytest.approx(1.0)
        assert res_with_policy.policy_sum_stats["max"] == pytest.approx(1.0)
        assert res_with_policy.policy_sum_stats["mean"] == pytest.approx(1.0)

        # Subsequent call without policy_values must NOT inherit stale stats.
        res_without_policy = validator.validate_arrays(
            {"values": np.array([0.1, 0.2], dtype=np.float32)}
        )
        assert res_without_policy.valid is True
        assert res_without_policy.policy_sum_stats is None

    def test_validate_policies_2d_negative_reports_exact_sample_indices(self) -> None:
        """2D policy_values negative checks must report exact row indices, not idx // action_dim."""
        policies = np.full((6, 64), 1.0 / 64.0, dtype=np.float32)
        # Corrupt rows 2 and 5 with negative probabilities while keeping sum = 1.0
        policies[2, 0] = -0.25
        policies[2, 1] += 0.25
        policies[5, 10] = -0.10
        policies[5, 11] += 0.10

        validator = DataValidator()
        result = validator.validate_arrays(
            {
                "values": np.zeros(6, dtype=np.float32),
                "policy_values": policies,
            }
        )

        assert result.valid is False
        neg_issues = [
            i for i in result.issues if i.issue_type == ValidationIssueType.POLICY_NEGATIVE
        ]
        reported_indices = sorted(i.sample_index for i in neg_issues)
        assert reported_indices == [2, 5]
        assert result.samples_with_issues == 2

    def test_validate_policies_detects_nan_and_inf(self) -> None:
        """NaN and Inf entries in policy_values must fail validation, never silently pass."""
        validator = DataValidator()

        nan_result = validator.validate_arrays(
            {
                "values": np.array([0.0, 0.0], dtype=np.float32),
                "policy_values": np.array([[0.5, 0.5], [np.nan, 0.5]], dtype=np.float32),
            }
        )
        assert nan_result.valid is False
        assert any(i.sample_index == 1 for i in nan_result.issues)

        canceling_inf_result = validator.validate_arrays(
            {
                "values": np.array([0.0, 0.0], dtype=np.float32),
                "policy_values": np.array([[0.5, 0.5], [np.inf, -np.inf]], dtype=np.float32),
            }
        )
        assert canceling_inf_result.valid is False
        assert any(
            i.issue_type == ValidationIssueType.FEATURE_INF and i.sample_index == 1
            for i in canceling_inf_result.issues
        )

    def test_validate_policies_allow_empty_does_not_mask_negative_or_canceling_sums(self) -> None:
        """allow_empty_policies=True should only exempt all-zero policies, not negative/canceling ones."""
        validator = DataValidator(DataValidatorConfig(allow_empty_policies=True))
        result = validator.validate_arrays(
            {
                "values": np.zeros(4, dtype=np.float32),
                "policy_values": np.array(
                    [
                        [0.5, 0.5],      # Valid
                        [0.0, 0.0],      # Empty (allowed)
                        [-0.5, -0.5],    # Sum = -1.0 (NOT empty!)
                        [1.0, -1.0],     # Sum = 0.0 via cancellation (NOT empty!)
                    ],
                    dtype=np.float32,
                ),
            }
        )
        assert result.valid is False
        sum_issue_rows = sorted(
            i.sample_index
            for i in result.issues
            if i.issue_type == ValidationIssueType.POLICY_SUM_INVALID
        )
        assert sum_issue_rows == [2, 3]

    def test_validate_arrays_detects_dimension_mismatch(self) -> None:
        """validate_arrays must emit DIMENSION_MISMATCH when array sample counts disagree."""
        validator = DataValidator()
        result = validator.validate_arrays(
            {
                "values": np.zeros(10, dtype=np.float32),
                "features": np.zeros((7, 4, 4), dtype=np.float32),
                "policy_values": np.full((8, 4), 0.25, dtype=np.float32),
            }
        )
        assert result.valid is False
        dim_issues = [
            i for i in result.issues if i.issue_type == ValidationIssueType.DIMENSION_MISMATCH
        ]
        assert len(dim_issues) == 2

    def test_validate_arrays_max_issues_zero_still_marks_invalid(self) -> None:
        """Even when max_issues_to_report == 0, invalid data must NOT report valid=True."""
        validator = DataValidator(DataValidatorConfig(max_issues_to_report=0))
        result = validator.validate_arrays({"values": np.array([0.0, 5.0, -3.0])})
        assert result.valid is False
        assert len(result.issues) == 0
        assert result.samples_with_issues == 2

    def test_validate_values_2d_multiplayer_does_not_crash(self) -> None:
        """2D multiplayer value targets (N, P) must validate cleanly without TypeError."""
        validator = DataValidator()
        values_2d = np.array(
            [
                [0.5, -0.5, 0.0, 0.0],
                [1.5, -0.5, 0.0, -2.0],
                [-0.2, 0.2, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        result = validator.validate_arrays({"values": values_2d})
        assert result.valid is False
        oor_issues = [
            i for i in result.issues if i.issue_type == ValidationIssueType.VALUE_OUT_OF_RANGE
        ]
        assert [i.sample_index for i in oor_issues] == [1]

    def test_validate_npz_header_removesuffix_and_populates_shape(self, tmp_path: Path) -> None:
        """validate_npz_header must strip only trailing .npy and populate shape metadata."""
        npz_path = tmp_path / "named.npz"
        np.savez_compressed(
            npz_path,
            **{
                "part.npy_v2": np.zeros((12, 5), dtype=np.float32),
                "values": np.zeros((12,), dtype=np.float32),
            },
        )

        header = validate_npz_header(npz_path)
        assert header.valid is True
        assert "part.npy_v2" in header.array_info
        assert "part_v2" not in header.array_info
        assert header.array_info["part.npy_v2"].get("shape") == (12, 5)
        assert header.array_info["values"].get("shape") == (12,)
        assert "(12, 5)" in header.summary()

    def test_validate_npz_header_rejects_empty_zip_archive(self, tmp_path: Path) -> None:
        """A valid ZIP file containing zero .npy entries must fail NPZ header validation."""
        empty_zip = tmp_path / "empty_archive.npz"
        with zipfile.ZipFile(empty_zip, "w"):
            pass

        header = validate_npz_header(empty_zip)
        assert header.valid is False
        assert header.error is not None
        assert "no arrays" in header.error.lower()


class TestUnifiedDataValidatorParityFixes:
    """Tests covering live bugs in app/training/unified_data_validator.py."""

    def test_emit_validation_event_never_emits_failure_on_valid_result(self, tmp_path: Path) -> None:
        """Valid validation results must NOT emit DataEventType.QUALITY_CHECK_FAILED."""
        from app.distributed.data_events import DataEventType

        npz_path = tmp_path / "good.npz"
        np.savez_compressed(
            npz_path,
            values=np.array([0.2, -0.3], dtype=np.float32),
            policy_values=np.array([[0.5, 0.5], [0.2, 0.8]], dtype=np.float32),
        )

        published = []
        fake_bus = MagicMock()
        fake_bus.publish_sync.side_effect = published.append

        validator = UnifiedDataValidator()
        with patch("app.coordination.event_router.get_event_bus", return_value=fake_bus):
            res = validator.validate_training_file(npz_path)

        assert res.is_valid is True
        assert len(published) == 1
        assert published[0].event_type != DataEventType.QUALITY_CHECK_FAILED
        assert published[0].event_type == DataEventType.QUALITY_SCORE_UPDATED

    def test_validate_nnue_dataset_works_with_real_nnue_samples(self) -> None:
        """validate_nnue_dataset must work with real nnue_dataset.DataValidationResult fields."""
        validator = UnifiedDataValidator()

        valid_samples = [
            NNUESample(
                features=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                value=1.0,
                player_number=1,
                game_id="g1",
                move_number=0,
            ),
            NNUESample(
                features=np.array([0.5, -1.0, 2.0, 0.25], dtype=np.float32),
                value=-1.0,
                player_number=2,
                game_id="g1",
                move_number=1,
            ),
        ]
        valid_res = validator.validate_nnue_dataset(valid_samples, feature_dim=4, log_errors=False)
        assert valid_res.is_valid is True
        assert valid_res.total_items == 2
        assert valid_res.items_with_issues == 0
        assert not any(i.issue_type == "validation_error" for i in valid_res.issues)

        invalid_samples = [
            NNUESample(
                features=np.array([np.nan, 1.0, 2.0, 3.0], dtype=np.float32),
                value=0.0,
                player_number=1,
                game_id="g2",
                move_number=0,
            ),
            NNUESample(
                features=np.array([1.0, 2.0], dtype=np.float32),  # wrong dim
                value=0.5,
                player_number=1,
                game_id="g2",
                move_number=1,
            ),
            NNUESample(
                features=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                value=3.5,  # out of range
                player_number=1,
                game_id="g2",
                move_number=2,
            ),
        ]
        invalid_res = validator.validate_nnue_dataset(
            invalid_samples, feature_dim=4, log_errors=False
        )
        assert invalid_res.is_valid is False
        assert invalid_res.items_with_issues == 3
        issue_types = {i.issue_type for i in invalid_res.issues}
        assert "validation_error" not in issue_types
        assert "nan_inf_values" in issue_types
        assert "value_out_of_range" in issue_types
        assert "feature_dim_mismatch" in issue_types

    def test_validate_database_preserves_integrity_error_details(self, tmp_path: Path) -> None:
        """validate_database must surface errors from stats['errors'], not drop them."""
        missing_db = tmp_path / "does_not_exist.db"
        validator = UnifiedDataValidator()
        res = validator.validate_database(missing_db)

        assert res.is_valid is False
        assert len(res.issues) >= 1
        combined_msg = " ".join(i.message for i in res.issues).lower()
        assert "does not exist" in combined_msg

    def test_validate_training_file_forwards_config_and_metadata(self, tmp_path: Path) -> None:
        """validate_training_file must honor custom config kwarg and preserve policy_sum_stats."""
        npz_path = tmp_path / "wide_range.npz"
        np.savez_compressed(
            npz_path,
            values=np.array([1.5, -1.5], dtype=np.float32),
            policy_values=np.array([[0.5, 0.5], [0.3, 0.7]], dtype=np.float32),
        )

        validator = UnifiedDataValidator()
        strict_res = validator.validate_training_file(npz_path)
        assert strict_res.is_valid is False

        custom_cfg = DataValidatorConfig(min_value=-2.0, max_value=2.0)
        relaxed_res = validator.validate_training_file(npz_path, config=custom_cfg)
        assert relaxed_res.is_valid is True
        assert "policy_sum_stats" in relaxed_res.metadata
        assert relaxed_res.metadata["policy_sum_stats"]["mean"] == pytest.approx(1.0)

    def test_validate_territory_dataset_sets_total_items_and_distinct_error_lines(
        self, tmp_path: Path
    ) -> None:
        """validate_territory_dataset must report actual total_items and distinct errored line count."""
        jsonl_path = tmp_path / "territory.jsonl"
        lines = [
            json.dumps({"missing": "required_fields"}),  # line 1 -> multiple missing-field errors
            "not valid json",                             # line 2 -> 1 JSON error
            "",                                           # blank line ignored
            json.dumps({"missing": "again"}),            # line 4 -> multiple missing-field errors
        ]
        jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        validator = UnifiedDataValidator()
        res = validator.validate_territory_dataset(jsonl_path)

        assert res.is_valid is False
        assert res.total_items == 3
        assert res.items_with_issues == 3

    def test_validate_records_unknown_extension_and_dispatches_game_parity(
        self, tmp_path: Path
    ) -> None:
        """validate() must record unknown-extension failures and support ValidationType.GAME_PARITY."""
        validator = UnifiedDataValidator()
        unknown_res = validator.validate(tmp_path / "mystery.xyz")
        assert unknown_res.is_valid is False
        assert validator.get_stats()["validations_run"] == 1
        assert validator.get_stats()["validations_failed"] == 1

        fake_divergence = SimpleNamespace(
            diverged_at=4,
            mismatch_kinds=["board_hash"],
            mismatch_context={"step": 4},
            to_dict=lambda: {"diverged_at": 4},
        )
        db_path = tmp_path / "games.db"
        with patch(
            "app.db.parity_validator.validate_game_parity",
            return_value=fake_divergence,
        ):
            parity_res = validator.validate(
                db_path,
                validation_type=ValidationType.GAME_PARITY,
                game_id="game-123",
            )

        assert parity_res.is_valid is False
        assert parity_res.validation_type == ValidationType.GAME_PARITY
        assert any(i.issue_type == "parity_divergence" for i in parity_res.issues)
        assert validator.get_stats()["validations_run"] == 2
        assert validator.get_stats()["validations_failed"] == 2
