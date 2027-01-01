"""Regression tests ensuring parity_validator closes every GameReplayDB it opens."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.db.parity_validator import (
    ParityMode,
    ParityValidationError,
    ValidationBackend,
    populate_ts_hashes_from_validation,
    validate_database_python_only,
    validate_database_with_ts_hashes,
    validate_game_auto,
    validate_game_parity,
)


def test_validate_game_auto_closes_db_on_python_only_and_ts_hashes() -> None:
    """validate_game_auto must close its GameReplayDB for both TS_HASHES and PYTHON_ONLY."""
    for backend, patch_target, fake_result in (
        (
            ValidationBackend.PYTHON_ONLY,
            "app.db.parity_validator.validate_game_python_only",
            SimpleNamespace(
                passed=True,
                error_message=None,
                moves_replayed=1,
                total_moves=1,
                error_at_move=None,
                replay_time_ms=1.0,
            ),
        ),
        (
            ValidationBackend.TS_HASHES,
            "app.db.parity_validator.validate_game_against_ts_hashes",
            SimpleNamespace(
                passed=True,
                error_message=None,
                moves_checked=1,
                total_ts_hashes=1,
                diverged_at=None,
                mismatch_kind=None,
            ),
        ),
    ):
        mock_db = MagicMock()
        with (
            patch("app.db.parity_validator.get_validation_backend", return_value=backend),
            patch("app.db.parity_validator.GameReplayDB", return_value=mock_db),
            patch(patch_target, return_value=fake_result),
        ):
            res = validate_game_auto("/tmp/sample.db", "g1")
        assert res["passed"] is True
        mock_db.close.assert_called_once()


def test_validate_game_auto_does_not_leak_db_on_ts_path() -> None:
    """When TS backend succeeds or raises, validate_game_auto must not leak a DB handle."""
    mock_db = MagicMock()
    with (
        patch("app.db.parity_validator.get_validation_backend", return_value=ValidationBackend.TS),
        patch("app.db.parity_validator.GameReplayDB", return_value=mock_db) as mock_cls,
        patch("app.db.parity_validator.validate_game_parity", return_value=None),
    ):
        res = validate_game_auto("/tmp/sample.db", "g1")
    assert res["passed"] is True
    assert mock_cls.call_count == 0 or mock_db.close.call_count == mock_cls.call_count


def test_validate_game_parity_closes_db_on_missing_game_and_strict_error() -> None:
    """validate_game_parity must close GameReplayDB on early return and ParityValidationError."""
    missing_db = MagicMock()
    missing_db.get_game_metadata.return_value = None
    with (
        patch("app.db.parity_validator.GameReplayDB", return_value=missing_db),
        patch("app.db.parity_validator.get_parity_mode", return_value=ParityMode.WARN),
    ):
        assert validate_game_parity("/tmp/sample.db", "missing") is None
    missing_db.close.assert_called_once()

    err_db = MagicMock()
    err_db.get_game_metadata.return_value = {"board_type": "square8"}
    err_db.get_moves.return_value = []
    with (
        patch("app.db.parity_validator.GameReplayDB", return_value=err_db),
        patch("app.db.parity_validator._run_ts_replay", side_effect=RuntimeError("boom")),
        pytest.raises(ParityValidationError),
    ):
        validate_game_parity("/tmp/sample.db", "g1", mode=ParityMode.STRICT)
    err_db.close.assert_called_once()


def test_validate_database_python_only_closes_db_on_return_and_error() -> None:
    """validate_database_python_only must close GameReplayDB on normal return and exception."""
    ok_db = MagicMock()
    ok_db.query_games.return_value = []
    with patch("app.db.parity_validator.GameReplayDB", return_value=ok_db):
        res = validate_database_python_only("/tmp/sample.db")
    assert res["error"] == "no_games"
    ok_db.close.assert_called_once()

    err_db = MagicMock()
    err_db.query_games.side_effect = RuntimeError("db error")
    with (
        patch("app.db.parity_validator.GameReplayDB", return_value=err_db),
        pytest.raises(RuntimeError, match="db error"),
    ):
        validate_database_python_only("/tmp/sample.db")
    err_db.close.assert_called_once()


def test_validate_database_with_ts_hashes_closes_db_on_early_returns() -> None:
    """validate_database_with_ts_hashes must close GameReplayDB when no TS hashes exist."""
    no_hash_db = MagicMock()
    with (
        patch("app.db.parity_validator.GameReplayDB", return_value=no_hash_db),
        patch("app.db.parity_validator.count_games_with_ts_hashes", return_value=0),
    ):
        res = validate_database_with_ts_hashes("/tmp/sample.db")
    assert res["error"] == "no_ts_hashes"
    no_hash_db.close.assert_called_once()

    no_match_db = MagicMock()
    no_match_db.query_games.return_value = [{"game_id": "g1"}]
    with (
        patch("app.db.parity_validator.GameReplayDB", return_value=no_match_db),
        patch("app.db.parity_validator.count_games_with_ts_hashes", return_value=1),
        patch("app.db.parity_validator.has_ts_hashes", return_value=False),
    ):
        res = validate_database_with_ts_hashes("/tmp/sample.db")
    assert res["error"] == "no_games_with_ts_hashes"
    no_match_db.close.assert_called_once()


def test_populate_ts_hashes_from_validation_closes_db_on_return_and_error() -> None:
    """populate_ts_hashes_from_validation must close GameReplayDB on early return and error."""
    empty_db = MagicMock()
    empty_db.query_games.return_value = []
    with (
        patch("app.db.parity_validator._is_ts_replay_available", return_value=True),
        patch("app.db.parity_validator.GameReplayDB", return_value=empty_db),
    ):
        res = populate_ts_hashes_from_validation("/tmp/sample.db")
    assert res["total_games"] == 0
    empty_db.close.assert_called_once()

    err_db = MagicMock()
    err_db.query_games.side_effect = RuntimeError("query failed")
    with (
        patch("app.db.parity_validator._is_ts_replay_available", return_value=True),
        patch("app.db.parity_validator.GameReplayDB", return_value=err_db),
        pytest.raises(RuntimeError, match="query failed"),
    ):
        populate_ts_hashes_from_validation("/tmp/sample.db")
    err_db.close.assert_called_once()
