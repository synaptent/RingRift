"""Regression tests ensuring measure_game_quality, mine_critical_positions, and backfill_heuristics close GameReplayDB handles."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.models import BoardType
from scripts import backfill_heuristics, measure_game_quality, mine_critical_positions


def test_measure_games_closes_db_on_return_and_count_mismatch(tmp_path: Path) -> None:
    """measure_games must close its GameReplayDB on both normal return and RuntimeError."""
    db_path = tmp_path / "games.db"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("CREATE TABLE games (game_id TEXT)")
        conn.execute("INSERT INTO games VALUES ('g1')")

    db_err = MagicMock()
    db_err.get_game_metadata.side_effect = RuntimeError("metadata boom")
    with (
        patch.object(measure_game_quality, "Judge", return_value=MagicMock(used=lambda: 0.0)),
        patch.object(measure_game_quality, "GameReplayDB", return_value=db_err) as mock_cls,
        pytest.raises(RuntimeError, match="only 0 started"),
    ):
        measure_game_quality.measure_games(db_path, BoardType.HEX8, started=0, cpu_seconds=1.0, check_seconds=1.0)
    assert mock_cls.call_count == 0 or db_err.close.call_count == mock_cls.call_count

    with (
        patch.object(measure_game_quality, "Judge", return_value=MagicMock(used=lambda: 0.0)),
        patch.object(measure_game_quality, "GameReplayDB", return_value=db_err),
        pytest.raises(RuntimeError, match="metadata boom"),
    ):
        measure_game_quality.measure_games(db_path, BoardType.HEX8, started=1, cpu_seconds=1.0, check_seconds=1.0)
    db_err.close.assert_called_once()

    db_ok = MagicMock()
    db_ok.get_game_metadata.return_value = {"metadata_json": "{}"}
    db_ok.get_initial_state.return_value = None
    db_ok.get_moves.return_value = []
    with (
        patch.object(measure_game_quality, "Judge", return_value=MagicMock(used=lambda: 0.0)),
        patch.object(measure_game_quality, "GameReplayDB", return_value=db_ok),
    ):
        report = measure_game_quality.measure_games(
            db_path, BoardType.HEX8, started=1, cpu_seconds=1.0, check_seconds=1.0
        )
    assert report["games_in_database"] == 1
    db_ok.close.assert_called_once()


def test_iterate_db_trajectories_closes_db_on_exhaustion_and_early_close() -> None:
    """iterate_db_trajectories must close GameReplayDB on exhaustion and early generator close."""
    db_exhaust = MagicMock()
    db_exhaust.iterate_games.return_value = iter([])
    db_exhaust.unreadable_games = []
    with patch.object(mine_critical_positions, "GameReplayDB", return_value=db_exhaust):
        assert list(mine_critical_positions.iterate_db_trajectories("/tmp/c.db", limit=5)) == []
    db_exhaust.close.assert_called_once()

    db_early = MagicMock()
    db_early.iterate_games.return_value = iter([({"game_id": "g1"}, MagicMock(), [])])
    db_early.unreadable_games = []
    with (
        patch.object(mine_critical_positions, "GameReplayDB", return_value=db_early),
        patch.object(mine_critical_positions, "load_trajectory_from_db", return_value=MagicMock()),
    ):
        gen = mine_critical_positions.iterate_db_trajectories("/tmp/c.db", limit=5)
        next(gen)
        gen.close()
    db_early.close.assert_called_once()


def test_backfill_game_and_database_close_dbs() -> None:
    """backfill_game and backfill_database must close GameReplayDB on early return and before worker writes."""
    db_game = MagicMock()
    with (
        patch.object(backfill_heuristics, "GameReplayDB", return_value=db_game),
        patch.object(backfill_heuristics, "get_moves_without_heuristics", return_value=[]),
    ):
        assert backfill_heuristics.backfill_game("/tmp/b.db", "g1") == ("g1", 0, 0, 0.0)
    db_game.close.assert_called_once()

    db_scan = MagicMock()
    closed_before_game: list[int] = []

    def fake_backfill_game(*args, **kwargs):
        closed_before_game.append(db_scan.close.call_count)
        return ("g1", 1, 0, 0.01)

    with (
        patch.object(backfill_heuristics, "GameReplayDB", return_value=db_scan),
        patch.object(backfill_heuristics, "get_games_needing_backfill", return_value=[("g1", 1)]),
        patch.object(backfill_heuristics, "backfill_game", side_effect=fake_backfill_game),
    ):
        stats = backfill_heuristics.backfill_database("/tmp/b.db", workers=1)
    assert stats["total_moves"] == 1
    assert closed_before_game == [1]
    db_scan.close.assert_called_once()
