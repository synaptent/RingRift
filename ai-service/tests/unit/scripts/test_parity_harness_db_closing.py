"""Regression tests ensuring check_ts_python_replay_parity closes every GameReplayDB."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

from scripts import check_ts_python_replay_parity as parity


def test_check_game_parity_closes_db_on_errors_and_early_return(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """check_game_parity must close GameReplayDB on missing initial state, missing game, and non-canonical return."""
    db_missing_init = MagicMock()
    db_missing_init.get_initial_state.return_value = None
    monkeypatch.setattr(parity, "GameReplayDB", lambda *a, **k: db_missing_init)
    with pytest.raises(ValueError, match="missing initial state"):
        parity.check_game_parity(tmp_path / "a.db", "g1", read_only_snapshot=True)
    db_missing_init.close.assert_called_once()

    db_missing_meta = MagicMock()
    db_missing_meta.get_game_metadata.return_value = None
    monkeypatch.setattr(parity, "GameReplayDB", lambda *a, **k: db_missing_meta)
    with pytest.raises(RuntimeError, match="not found"):
        parity.check_game_parity(tmp_path / "a.db", "g1")
    db_missing_meta.close.assert_called_once()

    db_noncanon = MagicMock()
    db_noncanon.get_game_metadata.return_value = {"total_moves": 1}
    monkeypatch.setattr(parity, "GameReplayDB", lambda *a, **k: db_noncanon)
    monkeypatch.setattr(parity, "classify_game_structure", lambda *a, **k: ("good", None))
    fake_report = Mock(is_canonical=False, issues=[Mock(reason="bad_phase")])
    monkeypatch.setattr(parity, "validate_canonical_history_for_game", lambda *a, **k: fake_report)
    res = parity.check_game_parity(tmp_path / "a.db", "g1")
    assert res.structure == "non_canonical_history"
    db_noncanon.close.assert_called_once()


def test_trace_game_closes_db_on_missing_and_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """trace_game must close GameReplayDB when game is missing or TS replay raises."""
    db_missing = Mock()
    db_missing.get_game_metadata.return_value = None
    monkeypatch.setattr(parity, "GameReplayDB", lambda *a, **k: db_missing)
    assert parity.trace_game(tmp_path / "a.db", "missing") is False
    db_missing.close.assert_called_once()

    db_ts_err = Mock()
    db_ts_err.get_game_metadata.return_value = {"total_moves": 2}
    monkeypatch.setattr(parity, "GameReplayDB", lambda *a, **k: db_ts_err)
    monkeypatch.setattr(parity, "classify_game_structure", lambda *a, **k: ("good", None))
    monkeypatch.setattr(
        parity,
        "summarize_python_initial_state",
        lambda *a, **k: parity.StateSummary(0, 1, "ring_placement", "active", "h0"),
    )
    monkeypatch.setattr(parity, "run_ts_replay", Mock(side_effect=RuntimeError("ts fail")))
    assert parity.trace_game(tmp_path / "a.db", "g1") is False
    db_ts_err.close.assert_called_once()


def test_main_trace_closes_lookup_db_for_regular_db_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--trace-game lookup must close GameReplayDB for non-temp DBs before running trace_game."""
    opened: list[Mock] = []
    closed_before_trace: list[int] = []

    def fake_open(*args, **kwargs):
        db = Mock()
        db.get_game_metadata.return_value = {"total_moves": 1}
        opened.append(db)
        return db

    def fake_trace(*args, **kwargs):
        closed_before_trace.append(opened[0].close.call_count)
        return True

    monkeypatch.setattr(parity, "GameReplayDB", fake_open)
    monkeypatch.setattr(parity, "find_dbs", lambda path: [tmp_path / "regular.db"])
    monkeypatch.setattr(parity, "replay_database_kind", lambda *a, **k: "replay")
    monkeypatch.setattr(parity, "trace_game", fake_trace)
    monkeypatch.setattr(sys, "argv", ["checker", "--trace-game", "g1"])

    parity.main()

    assert len(opened) == 1
    assert closed_before_trace == [1]
    opened[0].close.assert_called_once()


def test_main_sweep_closes_outer_db_for_regular_db_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Main sweep loop must close GameReplayDB for regular (non-temp) DB paths."""
    opened: list[Mock] = []

    def fake_open(*args, **kwargs):
        db = Mock()
        db.query_replay_ids.return_value = []
        opened.append(db)
        return db

    monkeypatch.setattr(parity, "GameReplayDB", fake_open)
    monkeypatch.setattr(parity, "find_dbs", lambda path: [tmp_path / "regular.db"])
    monkeypatch.setattr(parity, "replay_database_kind", lambda *a, **k: "replay")
    monkeypatch.setattr(sys, "argv", ["checker"])

    with pytest.raises(SystemExit) as exc_info:
        parity.main()

    assert exc_info.value.code == 1
    assert len(opened) == 1
    opened[0].close.assert_called_once()
