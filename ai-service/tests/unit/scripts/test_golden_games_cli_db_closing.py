"""Regression tests ensuring golden-game CLI scripts close every GameReplayDB handle."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from scripts import extract_golden_games, find_golden_candidates, list_golden_games


def test_extract_games_closes_source_and_dest_dbs_on_return_and_error(tmp_path: Path) -> None:
    """extract_games must close both source and destination GameReplayDB instances."""
    src_ok, dest_ok = MagicMock(), MagicMock()
    src_ok.get_game_metadata.return_value = None
    with patch.object(extract_golden_games, "GameReplayDB", side_effect=[src_ok, dest_ok]):
        extract_golden_games.extract_games(str(tmp_path / "src.db"), ["g1"], str(tmp_path / "out.db"))
    src_ok.close.assert_called_once()
    dest_ok.close.assert_called_once()

    src_err, dest_err = MagicMock(), MagicMock()
    src_err.get_game_metadata.side_effect = RuntimeError("read failed")
    with (
        patch.object(extract_golden_games, "GameReplayDB", side_effect=[src_err, dest_err]),
        pytest.raises(RuntimeError, match="read failed"),
    ):
        extract_golden_games.extract_games(str(tmp_path / "src.db"), ["g1"], str(tmp_path / "out2.db"))
    src_err.close.assert_called_once()
    dest_err.close.assert_called_once()


def test_extract_games_preserves_existing_dest_when_source_cannot_be_opened(tmp_path: Path) -> None:
    """If opening the source DB fails, extract_games must not delete an existing target file."""
    existing_dest = tmp_path / "golden.db"
    existing_dest.write_bytes(b"existing-golden-games")

    with (
        patch.object(extract_golden_games, "GameReplayDB", side_effect=OSError("unreadable source")),
        pytest.raises(OSError, match="unreadable source"),
    ):
        extract_golden_games.extract_games(str(tmp_path / "bad_src.db"), ["g1"], str(existing_dest))

    assert existing_dest.exists()
    assert existing_dest.read_bytes() == b"existing-golden-games"


def test_find_candidates_in_db_closes_db_on_return_and_error(tmp_path: Path) -> None:
    """find_candidates_in_db must close GameReplayDB on both normal return and query error."""
    db_ok = MagicMock()
    db_ok._get_conn.return_value.__enter__.return_value.execute.return_value.fetchall.return_value = []
    with patch.object(find_golden_candidates, "GameReplayDB", return_value=db_ok):
        candidates = find_golden_candidates.find_candidates_in_db(
            tmp_path / "cand.db",
            min_moves=1,
            require_clean_invariants=False,
            require_pie_rule=False,
            board_type_filter=None,
            num_players_filter=None,
            termination_filter=None,
        )
    assert candidates == []
    db_ok.close.assert_called_once()

    db_err = MagicMock()
    db_err._get_conn.side_effect = RuntimeError("query failed")
    with (
        patch.object(find_golden_candidates, "GameReplayDB", return_value=db_err),
        pytest.raises(RuntimeError, match="query failed"),
    ):
        find_golden_candidates.find_candidates_in_db(
            tmp_path / "cand.db",
            min_moves=1,
            require_clean_invariants=False,
            require_pie_rule=False,
            board_type_filter=None,
            num_players_filter=None,
            termination_filter=None,
        )
    db_err.close.assert_called_once()


def test_list_golden_games_closes_every_db_in_fixture_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """list_golden_games.main must close each GameReplayDB it opens."""
    fixtures_dir = tmp_path / "ai-service" / "tests" / "fixtures" / "golden_games"
    fixtures_dir.mkdir(parents=True)
    (fixtures_dir / "a.db").write_bytes(b"")
    (fixtures_dir / "b.db").write_bytes(b"")

    fake_script = tmp_path / "ai-service" / "scripts" / "list_golden_games.py"
    fake_script.parent.mkdir(parents=True)
    fake_script.write_text("")
    monkeypatch.setattr(list_golden_games, "__file__", str(fake_script))

    dbs = [MagicMock(), MagicMock()]
    for db in dbs:
        db._get_conn.return_value.__enter__.return_value.execute.return_value.fetchall.return_value = []

    with patch.object(list_golden_games, "GameReplayDB", side_effect=dbs):
        list_golden_games.main()

    assert capsys.readouterr().out.strip() == "[]"
    for db in dbs:
        db.close.assert_called_once()
