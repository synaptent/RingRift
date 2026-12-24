"""A game whose moves can't be read is reported. It neither stops the reading of the
other games nor passes for a game without moves."""

import sqlite3
import sys
from contextlib import closing

import pytest

from app.db import GameReplayDB
from app.db.replay_serialization import UnreadableMovesError
from app.db.validation import validate_game
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import cleanup_useless_replay_dbs, merge_game_dbs
from scripts.check_canonical_phase_history import check_db
from scripts.export_replay_dataset_parallel import load_games_from_db

DAMAGE = {
    "empty": "UPDATE game_moves SET move_json = '' WHERE game_id = 'b'",
    "wrapped": "UPDATE game_moves SET move_json = json_object('move_json', move_json) WHERE game_id = 'b'",
    "one move": "UPDATE game_moves SET move_json = '{' WHERE game_id = 'b' AND move_number = 3",
}


def _run_sql(path, *statements):
    with closing(sqlite3.connect(path)) as conn, conn:
        return [conn.execute(sql).fetchall() for sql in statements][-1]


def _make_db(path, game_ids="abc"):
    initial = state = create_initial_state(BoardType.SQUARE8, num_players=2)
    moves = []
    for _ in range(8):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        requirement = GameEngine.get_phase_requirement(state, state.current_player)
        moves.append(legal[0] if legal else GameEngine.synthesize_bookkeeping_move(requirement, state))
        state = GameEngine.apply_move(state, moves[-1])
    path.parent.mkdir(parents=True, exist_ok=True)
    db = GameReplayDB(str(path))
    for game_id in game_ids:
        db.store_game(game_id=game_id, initial_state=initial, final_state=state, moves=moves,
                      metadata={}, store_history_entries=False)
    db.close()
    return path


def _drop_move_json(path):
    """Leave only the columns that a database made without move_json has filled."""
    _run_sql(
        path,
        "DROP TRIGGER enforce_moves_on_insert",
        "CREATE TABLE bare AS SELECT game_id, move_number, player, NULL AS position_q, NULL AS position_r, "
        "move_type FROM game_moves",
        "DROP TABLE game_moves",
        "ALTER TABLE bare RENAME TO game_moves",
    )


@pytest.fixture(params=DAMAGE)
def damaged(request, tmp_path):
    path = _make_db(tmp_path / "games.db")
    _run_sql(path, DAMAGE[request.param])
    return path


def test_other_games_are_still_read(damaged, caplog):
    db = GameReplayDB(str(damaged))
    for iterate in (db.iterate_games, db.iterate_games_with_probs):
        db.unreadable_games.clear()
        assert {game[0]["game_id"]: len(game[2]) for game in iterate()} == {"a": 8, "c": 8}
        assert db.unreadable_games.keys() == {"b"}
    assert "left out 1 games whose moves can't be read" in caplog.text
    assert db.get_moves_batch(["b"]) == {}
    assert len(db.get_moves("a")) == 8
    with pytest.raises(UnreadableMovesError, match="game b"):
        db.get_moves("b")
    db.close()


def test_database_without_move_json(tmp_path):
    path = _make_db(tmp_path / "games.db")
    _drop_move_json(path)
    db = GameReplayDB(str(path))
    assert list(db.iterate_games()) == []
    assert db.unreadable_games.keys() == {"a", "b", "c"}
    with pytest.raises(UnreadableMovesError, match="move 0 has no usable"):
        db.get_moves("a")
    db.close()


def test_game_without_moves_is_not_unreadable(tmp_path):
    path = _make_db(tmp_path / "games.db")
    _run_sql(path, "DELETE FROM game_moves WHERE game_id = 'b'")
    db = GameReplayDB(str(path))
    assert db.get_moves("b") == []
    assert db.get_moves_batch(["b"]) == {"b": []}
    assert db.unreadable_games == {}
    db.close()


def test_checks_do_not_pass_it(damaged):
    db = GameReplayDB(str(damaged))
    result = validate_game(db, "b")
    db.close()
    assert not result.valid
    assert "can't be read" in result.error
    assert check_db(str(damaged), ["b"]) == 1
    assert check_db(str(damaged), ["a"]) == 0


def test_merge_counts_it_as_an_error(damaged, tmp_path):
    target = GameReplayDB(str(tmp_path / "merged.db"))
    stats = merge_game_dbs._merge_single_db(
        target, str(damaged), on_conflict="skip", seen_game_ids=None,
        store_history_entries=False, compress_states=False,
    )
    target.close()
    assert (stats["merged"], stats["errors"]) == (2, 1)


def test_strict_export_refuses_it(damaged):
    args = {"db_paths": [str(damaged)], "board_type": BoardType.SQUARE8, "num_players": 2}
    assert len(load_games_from_db(**args)) == 2
    with pytest.raises(ValueError, match="1 games have moves that can't be read"):
        load_games_from_db(**args, strict_sources=True)


def test_cleanup_never_deletes_it(tmp_path, monkeypatch):
    path = _make_db(tmp_path / "data" / "games" / "lost.db")
    _drop_move_json(path)
    monkeypatch.setattr(cleanup_useless_replay_dbs, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["cleanup", "--delete"])
    cleanup_useless_replay_dbs.main()
    # The file alone proves nothing: closing the reader makes a deleted one again, empty
    assert _run_sql(path, "SELECT COUNT(*) FROM games") == [(3,)]
