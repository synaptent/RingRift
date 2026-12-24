"""Rebuilding lost moves: made-up damaged databases, real replays."""

import sqlite3
from contextlib import closing

import pytest

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.training.initial_state import create_initial_state
from scripts.rebuild_lost_moves import rebuild


def _play(seed):
    """Play a whole hex8 game, preferring captures and moves that differ by seed."""
    initial = state = create_initial_state(BoardType.HEX8, num_players=2)
    moves = []
    while state.game_status == GameStatus.ACTIVE and len(moves) < 600:
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[(seed * 7 + len(moves) * 13) % len(legal)]
        else:
            requirement = GameEngine.get_phase_requirement(state, state.current_player)
            move = GameEngine.synthesize_bookkeeping_move(requirement, state)
        moves.append(move)
        state = GameEngine.apply_move(state, move, trace_mode=True)
    assert state.game_status == GameStatus.COMPLETED
    return initial, state, moves


@pytest.fixture(scope="module")
def games():
    return {f"g{seed}": _play(seed) for seed in range(2)}


def _run_sql(path, *statements):
    with closing(sqlite3.connect(path)) as conn, conn:
        return [conn.execute(sql).fetchall() for sql in statements][-1]


@pytest.fixture
def original(games, tmp_path):
    path = tmp_path / "originals" / "canonical_hex8_2p.db"
    _make_db(path, games)
    return path


def _make_db(path, games):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = GameReplayDB(str(path))
    for game_id, (initial, final, moves) in games.items():
        db.store_game(game_id=game_id, initial_state=initial, final_state=final, moves=moves,
                      metadata={"source": "test"}, store_history_entries=False)
    db.close()
    _close(path)


def _close(path):
    _run_sql(path, "PRAGMA wal_checkpoint(TRUNCATE)")


def _lose_moves(path):
    _run_sql(path, "ALTER TABLE game_moves DROP COLUMN move_json")
    _close(path)


def _rebuild(original, output, others=(), **kwargs):
    return rebuild(original, output, list(others), **{"sample": None, "seed": 0, "max_cpu_seconds": None} | kwargs)


def _moves(moves):
    return [(m.type, m.player, m.from_pos, m.to, m.capture_target) for m in moves]


@pytest.mark.parametrize("stored_start", [True, False])
def test_moves_come_back_from_the_saved_position(original, games, tmp_path, stored_start):
    _lose_moves(original)
    if not stored_start:
        _run_sql(original, "DROP TABLE game_initial_state")
        _close(original)
    before = original.read_bytes()
    files = set(original.parent.iterdir())

    report = _rebuild(original, tmp_path / "new.db")

    assert report["verdicts"]["exact"] == 2, report["games"]
    assert report["origins"] == {"saved position": 2}
    assert original.read_bytes() == before
    assert set(original.parent.iterdir()) == files
    db = GameReplayDB(str(tmp_path / "new.db"))
    assert db.query_games() == []  # Excluded from training
    for game_id, (_, final, moves) in games.items():
        assert _moves(db.get_moves(game_id)) == _moves(moves)
        assert db.get_state_at_move(game_id, len(moves) - 1).winner == final.winner
        assert db.get_game_metadata(game_id)["source"] == "test"
    db.close()


def test_moves_in_a_second_layer_of_json(original, tmp_path):
    _run_sql(
        original,
        "UPDATE game_moves SET move_json = json_object('move_number', move_number, 'move_json', move_json) "
        "WHERE game_id = 'g0'",
        "DELETE FROM game_state_snapshots WHERE json_array_length(state_json, '$.moveHistory') = 0",
    )
    _close(original)
    report = _rebuild(original, tmp_path / "new.db")
    assert (report["affected"], report["verdicts"]["exact"]) == (1, 1), report["games"]
    assert report["origins"] == {"stored moves": 1}


def test_moves_from_another_file(original, games, tmp_path):
    other = tmp_path / "copy" / "other.db"
    _make_db(other, {"g0": games["g0"]})
    _lose_moves(original)
    _run_sql(original, "UPDATE game_state_snapshots SET state_json = json_set(state_json, '$.moveHistory', json('[]'))")
    _close(original)
    report = _rebuild(original, tmp_path / "new.db", [other])
    assert report["verdicts"] == {
        "exact": 1, "different end": 0, "no replay": 0, "not checkable": 0, "no moves": 1,
    }, report["games"]


@pytest.mark.parametrize(
    ("change", "verdict"),
    [
        ("UPDATE games SET winner = 3 - winner WHERE game_id = 'g0'", "different end"),
        ("UPDATE game_state_snapshots SET state_json = json_set(state_json, '$.players[0].eliminatedRings', 1) "
         "WHERE game_id = 'g0'", "different end"),
        ("UPDATE game_state_snapshots SET state_json = json_set(state_json, '$.moveHistory[0].placementCount', 1 + "
         "(json_extract(state_json, '$.moveHistory[0].placementCount') = 1)) WHERE game_id = 'g0'", "changed"),
        ("DELETE FROM game_state_snapshots WHERE game_id = 'g0'", "no moves"),
    ],
)
def test_only_an_exact_game_is_written(original, tmp_path, change, verdict):
    _lose_moves(original)
    _run_sql(original, change)
    _close(original)
    report = _rebuild(original, tmp_path / "new.db")
    verdicts = {game["game_id"]: game["verdict"] for game in report["games"]}
    assert verdicts["g1"] == "exact"
    assert verdicts["g0"] in (("different end", "no replay") if verdict == "changed" else (verdict,))
    assert _run_sql(tmp_path / "new.db", "SELECT game_id FROM games") == [("g1",)]


def test_never_replaces_a_file(original, tmp_path):
    _lose_moves(original)
    existing = tmp_path / "new.db"
    existing.write_text("keep")
    with pytest.raises(FileExistsError):
        _rebuild(original, existing)
    assert existing.read_text() == "keep"
    with pytest.raises(ValueError, match="another folder"):
        _rebuild(original, original.with_name("new.db"))
    assert not original.with_name("new.db").exists()


def test_limits(original, tmp_path):
    _lose_moves(original)
    assert _rebuild(original, tmp_path / "1.db", sample=1)["tried"] == 1
    assert _rebuild(original, tmp_path / "2.db", max_cpu_seconds=-1)["tried"] == 0
