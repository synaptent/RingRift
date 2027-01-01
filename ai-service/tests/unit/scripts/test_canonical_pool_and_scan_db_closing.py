"""Regression tests ensuring canonical pool builder and scanner close GameReplayDB handles."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scripts import (
    build_canonical_training_pool_db as pool_builder,
    scan_canonical_games as scanner,
)


def test_validate_single_config_closes_db_on_success_and_error(tmp_path: Path) -> None:
    """_validate_single_config must close its GameReplayDB on return and exception."""
    db_ok = MagicMock()
    with (
        patch.object(pool_builder, "GameReplayDB", return_value=db_ok),
        patch.object(
            pool_builder,
            "validate_canonical_config_for_game",
            return_value=SimpleNamespace(is_canonical=True, issues=[]),
        ),
    ):
        gid, failure = pool_builder._validate_single_config(tmp_path / "a.db", "g1")
    assert gid == "g1" and failure is None
    db_ok.close.assert_called_once()

    db_err = MagicMock()
    with (
        patch.object(pool_builder, "GameReplayDB", return_value=db_err),
        patch.object(
            pool_builder,
            "validate_canonical_config_for_game",
            side_effect=RuntimeError("boom"),
        ),
    ):
        gid, failure = pool_builder._validate_single_config(tmp_path / "a.db", "g1")
    assert gid == "g1" and failure is not None and failure.reason == "config_validation_error"
    db_err.close.assert_called_once()


def test_extract_noncanonical_config_failures_sequential_closes_db(tmp_path: Path) -> None:
    """Sequential config extraction must close its GameReplayDB after iterating games."""
    db = MagicMock()
    with (
        patch.object(pool_builder, "GameReplayDB", return_value=db),
        patch.object(
            pool_builder,
            "validate_canonical_config_for_game",
            return_value=SimpleNamespace(is_canonical=True, issues=[]),
        ),
    ):
        failures = pool_builder._extract_noncanonical_config_failures(
            tmp_path / "a.db", ["g1", "g2"], parallel_workers=1
        )
    assert failures == {}
    db.close.assert_called_once()


def test_validate_single_history_closes_db_on_success_and_error(tmp_path: Path) -> None:
    """_validate_single_history must close its GameReplayDB on return and exception."""
    db_ok = MagicMock()
    with (
        patch.object(pool_builder, "GameReplayDB", return_value=db_ok),
        patch.object(
            pool_builder,
            "validate_canonical_history_for_game",
            return_value=SimpleNamespace(is_canonical=True, issues=[]),
        ),
    ):
        gid, failure = pool_builder._validate_single_history(tmp_path / "a.db", "g1")
    assert gid == "g1" and failure is None
    db_ok.close.assert_called_once()

    db_err = MagicMock()
    with (
        patch.object(pool_builder, "GameReplayDB", return_value=db_err),
        patch.object(
            pool_builder,
            "validate_canonical_history_for_game",
            side_effect=RuntimeError("boom"),
        ),
    ):
        gid, failure = pool_builder._validate_single_history(tmp_path / "a.db", "g1")
    assert gid == "g1" and failure is not None and failure.reason == "history_validation_error"
    db_err.close.assert_called_once()


def test_extract_noncanonical_history_failures_sequential_closes_db(tmp_path: Path) -> None:
    """Sequential history extraction must close its GameReplayDB after iterating games."""
    db = MagicMock()
    with (
        patch.object(pool_builder, "GameReplayDB", return_value=db),
        patch.object(
            pool_builder,
            "validate_canonical_history_for_game",
            return_value=SimpleNamespace(is_canonical=True, issues=[]),
        ),
    ):
        failures = pool_builder._extract_noncanonical_history_failures(
            tmp_path / "a.db", ["g1", "g2"], parallel_workers=1
        )
    assert failures == {}
    db.close.assert_called_once()


def test_ensure_db_initialized_closes_db(tmp_path: Path) -> None:
    """_ensure_db_initialized must close the GameReplayDB it creates."""
    db = MagicMock()
    target = tmp_path / "new_pool.db"
    with patch.object(pool_builder, "GameReplayDB", return_value=db):
        pool_builder._ensure_db_initialized(target)
    db.close.assert_called_once()


def test_fast_validate_game_closes_db_on_candidate_invalid_and_error(tmp_path: Path) -> None:
    """fast_validate_game must close its GameReplayDB across all outcomes."""
    for structure, canonical, expected_status in (
        ("invalid", True, "invalid"),
        ("good", False, "non_canonical_history"),
        ("good", True, "candidate"),
    ):
        db = MagicMock()
        report = SimpleNamespace(
            is_canonical=canonical,
            first_violation_move=3,
            first_violation_reason="bad_phase",
        )
        with (
            patch("app.db.game_replay.GameReplayDB", return_value=db),
            patch(
                "scripts.check_ts_python_replay_parity.classify_game_structure",
                return_value=(structure, "reason"),
            ),
            patch(
                "scripts.check_ts_python_replay_parity.validate_canonical_history_for_game",
                return_value=report,
            ),
        ):
            res = scanner.fast_validate_game(tmp_path / "scan.db", "g1")
        assert res.status == expected_status
        db.close.assert_called_once()

    db_err = MagicMock()
    with (
        patch("app.db.game_replay.GameReplayDB", return_value=db_err),
        patch(
            "scripts.check_ts_python_replay_parity.classify_game_structure",
            side_effect=RuntimeError("boom"),
        ),
    ):
        res = scanner.fast_validate_game(tmp_path / "scan.db", "g1")
    assert res.status == "error"
    db_err.close.assert_called_once()
