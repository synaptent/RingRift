"""Regression tests ensuring unified_recording and generate_canonical_selfplay close GameReplayDB handles."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.db.unified_recording import (
    RecordingConfig,
    UnifiedGameRecorder,
    record_game_unified,
)
from scripts import generate_canonical_selfplay as gen_canonical


def test_unified_game_recorder_closes_db_on_exit_and_enter_failure(tmp_path: Path) -> None:
    """UnifiedGameRecorder must close its owned GameReplayDB on __exit__ and on __enter__ failure."""
    cfg = RecordingConfig(board_type="square8", num_players=2, db_path=str(tmp_path / "u.db"))
    initial_state = MagicMock()

    db_ok = MagicMock()
    recorder_ok = MagicMock()
    with (
        patch("app.db.unified_recording.is_recording_enabled", return_value=True),
        patch("app.db.unified_recording.GameReplayDB", return_value=db_ok),
        patch("app.db.unified_recording.GameRecorder", return_value=recorder_ok),UnifiedGameRecorder(cfg, initial_state)
    ):
        pass
    recorder_ok.__exit__.assert_called_once()
    db_ok.close.assert_called_once()

    db_enter_err = MagicMock()
    recorder_err = MagicMock()
    recorder_err.__enter__.side_effect = RuntimeError("enter failed")
    with (
        patch("app.db.unified_recording.is_recording_enabled", return_value=True),
        patch("app.db.unified_recording.GameReplayDB", return_value=db_enter_err),
        patch("app.db.unified_recording.GameRecorder", return_value=recorder_err),
        pytest.raises(RuntimeError, match="enter failed"),UnifiedGameRecorder(cfg, initial_state)
    ):
        pass
    db_enter_err.close.assert_called_once()


def test_record_game_unified_closes_db_on_success_and_error(tmp_path: Path) -> None:
    """record_game_unified must close its GameReplayDB on both normal return and exception."""
    cfg = RecordingConfig(board_type="square8", num_players=2, db_path=str(tmp_path / "r.db"))
    initial_state = MagicMock()
    final_state = MagicMock()

    db_ok = MagicMock()
    with (
        patch("app.db.unified_recording.is_recording_enabled", return_value=True),
        patch("app.db.unified_recording.GameReplayDB", return_value=db_ok),
        patch("app.db.unified_recording.record_completed_game", return_value="g1"),
    ):
        assert record_game_unified(cfg, initial_state, final_state, []) == "g1"
    db_ok.close.assert_called_once()

    db_err = MagicMock()
    with (
        patch("app.db.unified_recording.is_recording_enabled", return_value=True),
        patch("app.db.unified_recording.GameReplayDB", return_value=db_err),
        patch(
            "app.db.unified_recording.record_completed_game_with_parity_check",
            side_effect=RuntimeError("parity boom"),
        ),
        pytest.raises(RuntimeError, match="parity boom"),
    ):
        record_game_unified(cfg, initial_state, final_state, [], with_parity_check=True)
    db_err.close.assert_called_once()


def test_canonical_history_check_closes_db_on_return_and_error(tmp_path: Path) -> None:
    """_run_canonical_history_check must close its GameReplayDB on return and error."""
    db_ok = MagicMock()
    db_ok._get_conn.return_value.__enter__.return_value.execute.return_value.fetchall.return_value = []
    with patch.object(gen_canonical, "GameReplayDB", return_value=db_ok):
        summary = gen_canonical._run_canonical_history_check(
            db_path=tmp_path / "h.db", max_games=None, stop_after_first_failure=False
        )
    assert summary["games_checked"] == 0
    db_ok.close.assert_called_once()

    db_err = MagicMock()
    db_err._get_conn.side_effect = RuntimeError("conn failed")
    with (
        patch.object(gen_canonical, "GameReplayDB", return_value=db_err),
        pytest.raises(RuntimeError, match="conn failed"),
    ):
        gen_canonical._run_canonical_history_check(
            db_path=tmp_path / "h.db", max_games=None, stop_after_first_failure=False
        )
    db_err.close.assert_called_once()


def test_canonical_config_check_closes_db_on_return_and_error(tmp_path: Path) -> None:
    """_run_canonical_config_check must close its GameReplayDB on return and error."""
    db_ok = MagicMock()
    db_ok._get_conn.return_value.__enter__.return_value.execute.return_value.fetchall.return_value = []
    with patch.object(gen_canonical, "GameReplayDB", return_value=db_ok):
        summary = gen_canonical._run_canonical_config_check(
            db_path=tmp_path / "c.db", max_games=None, stop_after_first_failure=False
        )
    assert summary["games_checked"] == 0
    db_ok.close.assert_called_once()

    db_err = MagicMock()
    db_err._get_conn.side_effect = RuntimeError("conn failed")
    with (
        patch.object(gen_canonical, "GameReplayDB", return_value=db_err),
        pytest.raises(RuntimeError, match="conn failed"),
    ):
        gen_canonical._run_canonical_config_check(
            db_path=tmp_path / "c.db", max_games=None, stop_after_first_failure=False
        )
    db_err.close.assert_called_once()
