"""A game whose moves can't be read is reported. It neither stops the reading of the
other games nor passes for a game without moves."""

import json
import pickle
import sqlite3
import sys
from contextlib import closing
from unittest.mock import patch

import pytest

from app.ai.nnue_policy import NNUEPolicyDataset, NNUEPolicyDatasetConfig
from app.db import GameReplayDB
from app.db.parity_validator import validate_database_python_only, validate_game_against_ts_hashes
from app.db.replay_serialization import UnreadableMovesError
from app.db.replay_validation import ReplayIntegrityError
from app.db.validation import validate_game
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from app.training.nnue_dataset import NNUEDatasetConfig, NNUESQLiteDataset
from scripts import cleanup_useless_replay_dbs, merge_game_dbs
from scripts.check_canonical_phase_history import check_db
from scripts.distill_cnn_to_nnue import extract_games_from_db
from scripts.export_replay_dataset_parallel import load_games_from_db

DAMAGE = {
    "empty": "UPDATE game_moves SET move_json = '' WHERE game_id = 'b'",
    "wrapped with another type": "UPDATE game_moves SET move_json = json_object('move_type', 'other', "
    "'move_json', move_json) WHERE game_id = 'b'",
    "no rows": "DELETE FROM game_moves WHERE game_id = 'b'",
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


@pytest.mark.parametrize("encoded", [False, True])
def test_legacy_columns_decode_integers_before_cube_arithmetic(tmp_path, encoded):
    path = _make_db(tmp_path / "legacy.db", "a")
    _drop_move_json(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        q, r = ("-2", "1") if encoded else (-2, 1)
        conn.execute("UPDATE game_moves SET position_q = ?, position_r = ?", (q, r))

    with GameReplayDB(str(path), read_only_snapshot=True) as db:
        moves = db.get_moves("a")
        assert len(moves) == 8
        assert moves[0].to.to_key() == "-2,1,1"
        assert db.get_moves_batch(["a"]) == {"a": moves}
        assert db.get_moves("a", 1, 3) == moves[1:3]


@pytest.mark.parametrize(
    "damage",
    ["position_q = 'broken'", "position_r = 1.25", "player = 'broken'"],
)
def test_bad_column_move_only_excludes_its_own_game(tmp_path, damage):
    path = _make_db(tmp_path / "legacy.db")
    _drop_move_json(path)
    _run_sql(
        path,
        "UPDATE game_moves SET position_q = 1, position_r = -2",
        f"UPDATE game_moves SET {damage} WHERE game_id = 'b' AND move_number = 3",
    )
    with GameReplayDB(str(path), read_only_snapshot=True) as db:
        batch = db.get_moves_batch(["a", "b", "c"])
        assert set(batch) == {"a", "c"}
        assert len(batch["a"]) == len(batch["c"]) == 8
        assert set(db.unreadable_games) == {"b"}
        assert "move 3" in db.unreadable_games["b"]
        with pytest.raises(UnreadableMovesError, match=r"game b.*move 3"):
            db.get_moves("b")
        assert len(db.get_moves("b", end=3)) == 3
        for iterator in (db.iterate_games, db.iterate_games_with_probs):
            assert {game["game_id"] for game, *_ in iterator()} == {"a", "c"}


@pytest.mark.parametrize("layout", ["normalized", "inline"])
def test_snapshot_without_policy_column_returns_games_without_probabilities(tmp_path, layout):
    path = _make_db(tmp_path / "legacy.db", "a")
    if layout == "inline":
        _run_sql(
            path,
            "ALTER TABLE games ADD COLUMN moves",
            "UPDATE games SET moves = (SELECT json_group_array(move_json) FROM "
            "(SELECT move_json FROM game_moves ORDER BY move_number))",
            "DROP TRIGGER enforce_moves_on_insert",
            "DROP TABLE game_moves",
        )
    else:
        _run_sql(path, "ALTER TABLE game_moves DROP COLUMN move_probs")

    with GameReplayDB(str(path), read_only_snapshot=True) as db:
        (game,) = db.iterate_games_with_probs()
        assert game[0]["game_id"] == "a"
        assert game[2] == db.get_moves("a")
        assert len(game[2]) == 8
        assert game[3] == {}


@pytest.mark.parametrize(("kind", "requested", "alias"), [
    ("INTEGER", "007", "7"),
    ("TEXT COLLATE NOCASE", "MIXED", "mixed"),
])
@pytest.mark.parametrize("layout", ["json", "columns", "inline"])
def test_batch_moves_keep_the_callers_game_id(tmp_path, kind, requested, alias, layout):
    path = _make_db(tmp_path / "alias.db", [requested])
    if layout == "inline":
        _run_sql(
            path,
            "ALTER TABLE games RENAME TO original",
            f"CREATE TABLE games (game_id {kind} PRIMARY KEY, moves TEXT, total_moves INTEGER)",
            f"INSERT INTO games SELECT '{alias}', json_group_array(move_json), 8 FROM "
            "(SELECT move_json FROM game_moves ORDER BY move_number)",
            "DROP TABLE game_moves",
        )
    else:
        fields = "move_json" if layout == "json" else "move_type, player, position_q, position_r"
        values = "move_json" if layout == "json" else "move_type, player, 1, -2"
        _run_sql(
            path,
            "ALTER TABLE game_moves RENAME TO original",
            f"CREATE TABLE game_moves (game_id {kind}, move_number INTEGER, {fields}, move_probs TEXT)",
            f"INSERT INTO game_moves SELECT '{alias}', move_number, {values}, NULL "
            "FROM original ORDER BY move_number DESC",
            "CREATE INDEX by_game ON game_moves(game_id, move_number)",
            "UPDATE game_moves SET move_probs = json_object('p', 1.0) WHERE move_number = 3",
        )

    with GameReplayDB(str(path), read_only_snapshot=True) as db:
        one = db.get_moves(requested)
        assert len(one) == 8
        keys = [requested, alias, requested]
        assert db.get_moves_batch(keys) == {requested: one, alias: one}
        assert not db.unreadable_games
        if layout != "inline":
            policy = {3: {"p": 1.0}}
            assert db.get_move_probs_batch(keys) == {requested: policy, alias: policy}
            (game,) = db.iterate_games_with_probs()
            assert game[0]["game_id"] == requested
            assert game[2:] == (one, policy)


def test_policy_lookup_and_errors_follow_the_requested_game_id(tmp_path):
    path = _make_db(tmp_path / "legacy.db", ["007"])
    _run_sql(
        path,
        "ALTER TABLE game_moves RENAME TO original",
        "CREATE TABLE game_moves (game_id INTEGER, move_number INTEGER, move_json TEXT, move_probs TEXT)",
        "INSERT INTO game_moves SELECT game_id, move_number, move_json, json_object('p', 1.0) FROM original",
        "DELETE FROM game_moves WHERE move_number = 2",
    )
    with (
        GameReplayDB(str(path), read_only_snapshot=True) as db,
        pytest.raises(ValueError, match="game 007: Non-contiguous move numbers"),
    ):
        db.get_move_probs_batch(["007"])


@pytest.mark.parametrize("mode", ["read_only_snapshot", "read_only", "ordinary"])
def test_invalid_move_text_does_not_abort_the_batch(tmp_path, mode):
    path = _make_db(tmp_path / "damaged.db")
    _run_sql(path, "UPDATE game_moves SET move_json=CAST(X'ff' AS TEXT) WHERE game_id='b' AND move_number=3")
    options = {} if mode == "ordinary" else {mode: True}
    with GameReplayDB(str(path), **options) as db:
        assert set(db.get_moves_batch(["a", "b", "c"])) == {"a", "c"}
        assert set(db.unreadable_games) == {"b"}
        assert len(db.get_moves("b", end=3)) == 3
        with pytest.raises(UnreadableMovesError, match="game b"):
            db.get_moves("b")
        assert db.get_state_at_move("b", 2) is not None
        with pytest.raises(ReplayIntegrityError, match="Unreadable move 4"):
            db.get_state_at_move("b", 3)
        for iterator in (db.iterate_games, db.iterate_games_with_probs):
            assert {game["game_id"] for game, *_ in iterator()} == {"a", "c"}


def test_valid_utf16_database_still_reads_unicode_move_ids(tmp_path):
    path = tmp_path / "utf16.db"
    _run_sql(path, "PRAGMA encoding='UTF-16le'", "CREATE TABLE keep_encoding (id INTEGER)")
    _make_db(path, "a")
    assert _run_sql(path, "PRAGMA encoding") == [("UTF-16le",)]
    _run_sql(path, """UPDATE game_moves SET move_json=json_set(move_json, '$.id', '白♟') WHERE move_number=0""")
    with GameReplayDB(str(path), read_only_snapshot=True) as db:
        assert db.get_moves("a")[0].id == "白♟"
        assert db.get_moves_batch(["a"])["a"][0].id == "白♟"


def test_snapshot_still_rejects_malformed_stored_probabilities(tmp_path):
    path = _make_db(tmp_path / "bad-policy.db", "a")
    _run_sql(path, "UPDATE game_moves SET move_probs = '{' WHERE move_number = 2")
    with (
        GameReplayDB(str(path), read_only_snapshot=True) as db,
        pytest.raises(ValueError, match="game a: Malformed move_probs"),
    ):
        list(db.iterate_games_with_probs())


@pytest.mark.parametrize("mode", ["read_only_snapshot", "read_only", "ordinary"])
@pytest.mark.parametrize("normalized", [False, True])
def test_invalid_inline_text_only_excludes_games_that_need_it(tmp_path, mode, normalized):
    path = _make_db(tmp_path / "inline.db")
    _run_sql(
        path,
        "ALTER TABLE games ADD COLUMN moves TEXT",
        "UPDATE games SET moves=(SELECT json_group_array(move_json) FROM game_moves WHERE game_moves.game_id=games.game_id)",
        "UPDATE games SET moves=CAST(X'ff' AS TEXT) WHERE game_id='b'",
        "DELETE FROM game_moves WHERE game_id='a'" if normalized else "DELETE FROM game_moves",
    )
    options = {} if mode == "ordinary" else {mode: True}
    expected = {"a", "b", "c"} if normalized else {"a", "c"}
    with GameReplayDB(str(path), **options) as db:
        assert set(db.get_moves_batch(list("abc"))) == expected
        if normalized:
            assert len(db.get_moves("b")) == 8
        else:
            with pytest.raises(UnreadableMovesError, match="game b"):
                db.get_moves("b")
        for iterator in (db.iterate_games, db.iterate_games_with_probs):
            db.unreadable_games.clear()
            assert {g["game_id"] for g, *_ in iterator()} == expected
            assert set(db.unreadable_games) == set("abc") - expected
        assert db.get_game_metadata("b")["moves"] == b"\xff"
        assert db.get_game_with_players("b")["moves"] == b"\xff"
        assert {g["game_id"] for g in db.query_games(require_moves=True)} == ({"b", "c"} if normalized else set())


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le"])
def test_inline_text_preserves_metadata_and_other_column_errors(tmp_path, encoding):
    path = tmp_path / "unicode.db"
    _run_sql(path, f"PRAGMA encoding='{encoding}'", "CREATE TABLE keep_encoding (id INTEGER)")
    _make_db(path)
    _run_sql(
        path,
        'ALTER TABLE games ADD COLUMN "a""b" TEXT DEFAULT \'白♟\'',
        "ALTER TABLE games ADD COLUMN moves TEXT",
        "UPDATE game_moves SET move_json=json_set(move_json, '$.id', '白♟') WHERE game_id='a'",
        "UPDATE games SET moves=(SELECT json_group_array(move_json) FROM game_moves WHERE game_moves.game_id=games.game_id)",
        "UPDATE games SET moves=X'5b5d' WHERE game_id='b'",
        "UPDATE games SET moves=NULL WHERE game_id='c'",
        "DELETE FROM game_moves WHERE game_id='a'",
    )
    with GameReplayDB(str(path), read_only_snapshot=True) as db:
        assert db.get_moves("a")[0].id == db.get_moves_batch(["a"])["a"][0].id == "白♟"
        metadata = {g["game_id"]: g for g in db.query_games()}
        assert metadata["a"]['a"b'] == "白♟"
        assert isinstance(metadata["a"]["moves"], str)
        assert metadata["b"]["moves"] == b"[]"
        assert metadata["c"]["moves"] is None
        assert set(metadata["a"]) == {row[1] for row in _run_sql(path, "PRAGMA table_info(games)")}
    if encoding == "UTF-8":
        _run_sql(path, """UPDATE games SET "a""b"=CAST(X'ff' AS TEXT)""")
        with GameReplayDB(str(path), read_only_snapshot=True) as db, pytest.raises(sqlite3.OperationalError):
            db.query_games()


def test_non_json_sqlite_value_does_not_stop_inline_batch(tmp_path):
    path = _make_db(tmp_path / "legacy.db")
    _run_sql(
        path,
        "ALTER TABLE games ADD COLUMN moves",
        "DELETE FROM game_moves WHERE game_id = 'b'",
        "UPDATE games SET moves = 7 WHERE game_id = 'b'",
    )
    with GameReplayDB(str(path), read_only_snapshot=True) as db:
        assert set(db.get_moves_batch(["a", "b", "c"])) == {"a", "c"}
        assert set(db.unreadable_games) == {"b"}
        with pytest.raises(UnreadableMovesError, match="game b"):
            db.get_moves("b")


def test_database_with_neither_move_json_nor_positions(tmp_path):
    path = _make_db(tmp_path / "games.db")
    _drop_move_json(path)
    _run_sql(path, "ALTER TABLE game_moves DROP COLUMN position_q")
    db = GameReplayDB(str(path))
    assert list(db.iterate_games()) == []
    assert db.unreadable_games.keys() == {"a", "b", "c"}
    with pytest.raises(UnreadableMovesError, match="its 8 rows in game_moves have neither"):
        db.get_moves("a")
    db.close()


@pytest.mark.parametrize("inner", ["move_json", "json(move_json)"])
def test_second_layer_of_json_is_read(tmp_path, inner):
    path = _make_db(tmp_path / "games.db")
    _run_sql(
        path,
        "UPDATE game_moves SET move_json = json_object('move_number', move_number, 'player', player, "
        f"'move_type', move_type, 'move_json', {inner}) WHERE game_id = 'b'",
    )
    db = GameReplayDB(str(path))
    assert db.get_moves("b") == db.get_moves("a")
    assert [len(moves) for _, _, moves in db.iterate_games()] == [8, 8, 8]
    assert db.unreadable_games == {}
    assert db.get_state_at_move("b", 7).board == db.get_state_at_move("a", 7).board
    db.close()


@pytest.mark.parametrize(
    ("change", "readable"),
    [
        (lambda moves: json.dumps(moves), True),
        (lambda moves: json.dumps([json.dumps(move) for move in moves]), True),
        (lambda moves: json.dumps(json.dumps(moves)), True),
        (lambda moves: json.dumps([{"move_json": move} for move in moves]), True),
        (lambda moves: json.dumps([{"move_json": json.dumps(move)} for move in moves]), True),
        (lambda moves: json.dumps([{"player": 9, "move_json": move} for move in moves]), False),
        (lambda moves: json.dumps([{"move_type": "other", "move_json": move} for move in moves]), False),
        (lambda moves: json.dumps(moves)[:300], False),
        (lambda moves: json.dumps({"moves": moves}), False),
        (lambda moves: "[1,2]", False),
        (lambda moves: "[]", False),
        (lambda moves: None, False),
    ],
)
def test_moves_column(tmp_path, change, readable):
    """Both readers agree."""
    path = _make_db(tmp_path / "games.db")
    moves = [json.loads(move) for (move,) in _run_sql(path, "SELECT move_json FROM game_moves WHERE game_id = 'b'")]
    _run_sql(path, "DELETE FROM game_moves WHERE game_id = 'b'", "ALTER TABLE games ADD COLUMN moves TEXT")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE games SET moves = ? WHERE game_id = 'b'", (change(moves),))
    db = GameReplayDB(str(path))
    batch = db.get_moves_batch(["b"])
    if readable:
        assert batch["b"] == db.get_moves("b") == db.get_moves("a")
        assert len(db.get_moves("b", 2, 5)) == 3
    else:
        assert batch == {}
        assert db.unreadable_games.keys() == {"b"}
        with pytest.raises(UnreadableMovesError):
            db.get_moves("b")
    db.close()


def test_range_past_the_last_move_is_empty(tmp_path):
    path = _make_db(tmp_path / "games.db")
    db = GameReplayDB(str(path))
    assert db.get_moves("a", start=8) == []
    db.close()
    _run_sql(path, "ALTER TABLE game_moves DROP COLUMN move_json", *(
        f"ALTER TABLE game_moves ADD COLUMN {column} INTEGER DEFAULT 1" for column in ("position_q", "position_r")
    ))
    db = GameReplayDB(str(path))
    assert len(db.get_moves("a")) == 8
    assert db.get_moves("a", start=8) == []
    db.close()


def test_error_can_leave_a_worker_process():
    error = pickle.loads(pickle.dumps(UnreadableMovesError("b", "why")))
    assert (type(error), error.game_id, str(error)) == (
        UnreadableMovesError, "b", "The moves of game b can't be read: why"
    )


def test_game_with_0_moves_is_not_unreadable(tmp_path):
    path = _make_db(tmp_path / "games.db")
    _run_sql(
        path,
        "DELETE FROM game_moves WHERE game_id = 'b'",
        "UPDATE games SET total_moves = 0, game_status = 'active' WHERE game_id = 'b'",
    )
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


def test_parity_check_goes_on_with_the_other_games(tmp_path):
    path = _make_db(tmp_path / "games.db")
    _run_sql(path, DAMAGE["one move"])
    result = validate_database_python_only(path, update_status=False)
    assert (result["passed"], result["failed"]) == (2, 1)
    assert result["failed_games"][0][0] == "b"
    assert "can't be read" in result["failed_games"][0][1]
    db = GameReplayDB(str(path))
    with patch("app.db.parity_validator.get_ts_hashes", return_value={0: None}):
        ts_result = validate_game_against_ts_hashes(db, "b")
    db.close()
    assert not ts_result.passed
    assert "can't be read" in ts_result.error_message


def test_nnue_dataset_leaves_it_out(damaged, caplog):
    _run_sql(
        damaged,
        "DELETE FROM game_state_snapshots",
        "UPDATE games SET game_status = 'completed', winner = 1, schema_version = 99 WHERE game_id != 'b'",
        "DROP TRIGGER enforce_moves_on_complete",
        "UPDATE games SET game_status = 'completed', winner = 1, schema_version = 99",
    )
    # All three games stop in the middle, so none passes the replay check
    config = NNUEDatasetConfig(sample_every_n_moves=1, min_game_length=1, allow_unchecked_games=True)
    dataset = NNUESQLiteDataset([str(damaged)], config)
    assert {sample.game_id for sample in dataset.samples} == {"a", "c"}
    assert dataset.unreadable_games.keys() == {"b"}
    assert "Left out 1 games whose moves can't be read" in caplog.text


@pytest.mark.parametrize("num_workers", [1, 2])
def test_nnue_policy_dataset_leaves_it_out(damaged, caplog, num_workers):
    _run_sql(
        damaged,
        "DROP TRIGGER enforce_moves_on_complete",
        "UPDATE games SET game_status = 'completed', winner = 1",
    )
    config = NNUEPolicyDatasetConfig(sample_every_n_moves=1, min_game_length=1, allow_unchecked_games=True)
    dataset = NNUEPolicyDataset([str(damaged)], config, num_workers=num_workers)
    assert {sample.game_id for sample in dataset.samples} == {"a", "c"}
    assert dataset.unreadable_games.keys() == {"b"}
    assert "Left out 1 games that fail the replay check or can't be read" in caplog.text


@pytest.mark.parametrize("num_workers", [1, 2])
def test_policy_requires_the_whole_recording(tmp_path, num_workers):
    path = _make_db(tmp_path / "legacy_policy.db", ["good", "tail", "gap", "renumbered", "extra", "other", "one"])
    _run_sql(
        path,
        "DROP TRIGGER enforce_moves_on_complete",
        "UPDATE games SET game_status = 'completed', winner = 1",
        "DELETE FROM game_moves WHERE game_id = 'tail' AND move_number = 7",
        "DELETE FROM game_moves WHERE game_id = 'gap' AND move_number = 4",
        "UPDATE game_moves SET move_number = 8 WHERE game_id = 'renumbered' AND move_number = 7",
        "UPDATE games SET total_moves = 7 WHERE game_id = 'extra'",
        # Some legacy policy archives number SQL rows from one. Preserve their sample indices.
        "UPDATE game_moves SET move_number = -move_number - 1 WHERE game_id = 'one'",
        "UPDATE game_moves SET move_number = -move_number WHERE game_id = 'one'",
    )
    config = NNUEPolicyDatasetConfig(sample_every_n_moves=1, min_game_length=1, allow_unchecked_games=True)
    dataset = NNUEPolicyDataset([str(path)], config, num_workers=num_workers)
    assert {sample.game_id for sample in dataset.samples} == {"good", "other", "one"}
    assert min(sample.move_number for sample in dataset.samples if sample.game_id == "one") == 1
    assert dataset.unreadable_games.keys() == {"tail", "gap", "renumbered", "extra"}
    assert "numbered from 0 to 8" in dataset.unreadable_games["renumbered"]


@pytest.mark.parametrize("num_workers", [1, 2])
def test_policy_one_invalid_text_cell_does_not_drop_healthy_games(tmp_path, num_workers):
    path = _make_db(tmp_path / "legacy_text.db", "abcdef")
    _run_sql(
        path,
        "DROP TRIGGER enforce_moves_on_complete",
        "UPDATE games SET game_status = 'completed', winner = 1",
        "UPDATE game_moves SET move_json = CAST(X'ff' AS TEXT) WHERE game_id = 'b' AND move_number = 3",
    )
    config = NNUEPolicyDatasetConfig(sample_every_n_moves=1, min_game_length=1, allow_unchecked_games=True)
    dataset = NNUEPolicyDataset([str(path)], config, num_workers=num_workers)
    assert {sample.game_id for sample in dataset.samples} == set("acdef")
    assert dataset.unreadable_games.keys() == {"b"}


@pytest.mark.parametrize(("num_workers", "limit"), [(1, None), (2, None), (1, 1), (2, 1)])
def test_policy_discards_the_prefix_if_replay_fails_later(tmp_path, num_workers, limit):
    path = _make_db(tmp_path / "legacy_actions.db", "ab")
    _run_sql(
        path,
        "DROP TRIGGER enforce_moves_on_complete",
        "UPDATE games SET game_status = 'completed', winner = 1",
        # Keep all eight rows, but try to move a stack instead of placing the second player's ring.
        "UPDATE game_moves SET move_json = json_set((SELECT move_json FROM game_moves "
        "WHERE game_id = 'a' AND move_number = 5), '$.moveNumber', 5) "
        "WHERE game_id = 'a' AND move_number = 4",
    )
    config = NNUEPolicyDatasetConfig(sample_every_n_moves=1, min_game_length=1, allow_unchecked_games=True)
    dataset = NNUEPolicyDataset([str(path)], config, num_workers=num_workers, max_samples=limit)
    assert {sample.game_id for sample in dataset.samples} == {"b"}
    # A capped parallel run can finish before the worker reading "a" returns.
    if not limit or num_workers == 1 or dataset.unreadable_games:
        assert dataset.unreadable_games.keys() == {"a"}
        assert "move 4" in dataset.unreadable_games["a"]
    if limit:
        assert len(dataset) == limit


@pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le"])
def test_policy_preserves_wrapped_search_targets(tmp_path, encoding):
    path = tmp_path / "legacy_search.db"
    _run_sql(path, f"PRAGMA encoding='{encoding}'", "CREATE TABLE keep_encoding (id INTEGER)")
    _make_db(path, "a")
    _run_sql(
        path,
        "DROP TRIGGER enforce_moves_on_complete",
        "UPDATE games SET game_status = 'completed', winner = 1",
        "UPDATE game_moves SET move_json = json_object('move_json', json_set(move_json, "
        "'$.mctsPolicy', json_object('0', 3, '1', 1), '$.id', '白♟')) WHERE move_number = 0",
    )
    config = NNUEPolicyDatasetConfig(sample_every_n_moves=1, min_game_length=1, allow_unchecked_games=True)
    dataset = NNUEPolicyDataset([str(path)], config, num_workers=1)
    assert dataset.unreadable_games == {}
    assert dataset.samples[0].mcts_visit_distribution[:2].tolist() == [0.75, 0.25]


def test_policy_workers_keep_the_same_decisions_and_visit_targets(tmp_path):
    path = _make_db(tmp_path / "legacy_workers.db", "ab")
    _run_sql(
        path,
        "DROP TRIGGER enforce_moves_on_complete",
        "UPDATE games SET game_status = 'completed', winner = 1",
        "UPDATE game_moves SET move_json = json_object('move_json', json_set(move_json, "
        "'$.mcts_policy', json_object('0', 3, '1', 1))) WHERE move_number = 0",
    )
    config = NNUEPolicyDatasetConfig(
        sample_every_n_moves=1, min_game_length=1, allow_unchecked_games=True, winner_weight_boost=2,
    )
    serial, parallel = [NNUEPolicyDataset([str(path)], config, num_workers=n) for n in (1, 2)]
    assert serial.unreadable_games == parallel.unreadable_games == {}
    expected = {(game, number) for game in "ab" for number in (0, 1, 4, 5)}

    def by_position(dataset):
        return {(sample.game_id, sample.move_number): dataset[i] for i, sample in enumerate(dataset.samples)}

    left, right = by_position(serial), by_position(parallel)
    assert right["a", 0][-1][:2].tolist() == [0.75, 0.25]
    assert left.keys() == right.keys() == expected
    for key in expected:
        assert all(a.equal(b) for a, b in zip(left[key], right[key], strict=True))


def test_named_search_targets_keep_distinct_placements_and_explicit_exclusions(tmp_path):
    from app.training.search_policy import search_key

    state = create_initial_state(BoardType.SQUARE8, num_players=2)
    one, two = GameEngine.get_valid_moves(state, 1)[:2]
    assert one.to == two.to and (one.placement_count, two.placement_count) == (1, 2)
    target = {search_key(one): 1, search_key(two): 3}
    action = two.model_dump(mode="json", by_alias=True)
    path = tmp_path / "legacy_policy.jsonl"
    games = [
        {"game_id": name, "board_type": "square8", "num_players": 2, "game_status": "completed",
         "winner": 1, "moves": [{**action, "mcts_policy": target, "policy_target": enabled}]}
        for name, enabled in [("searched", True), ("unsearched", False)]
    ]
    path.write_text("".join(json.dumps(game) + "\n" for game in games))
    config = NNUEPolicyDatasetConfig(sample_every_n_moves=1, min_game_length=1, allow_unchecked_games=True)
    dataset = NNUEPolicyDataset([], config, num_workers=1, jsonl_paths=[str(path)])
    assert [sample.game_id for sample in dataset.samples] == ["searched"]
    assert dataset.samples[0].target_move_idx == 1
    assert dataset.samples[0].mcts_visit_distribution[:2].tolist() == [0.25, 0.75]


def test_policy_replays_without_sampling_unsearched_or_corrupt_targets(tmp_path):
    path = _make_db(tmp_path / "legacy_targets.db", "a")
    _run_sql(
        path,
        "DROP TRIGGER enforce_moves_on_complete",
        "UPDATE games SET game_status = 'completed', winner = 1",
        "UPDATE game_moves SET move_json = json_set(move_json, '$.policy_target', json('false')) WHERE move_number=0",
        "UPDATE game_moves SET move_json = json_set(move_json, '$.mctsPolicy', json_object('0', -2, '1', 3)) "
        "WHERE move_number=1",
    )
    config = NNUEPolicyDatasetConfig(sample_every_n_moves=1, min_game_length=1, allow_unchecked_games=True)
    dataset = NNUEPolicyDataset([str(path)], config, num_workers=1)
    assert [sample.move_number for sample in dataset.samples] == [4, 5]


def test_policy_keeps_marker_top_and_bottom_distinct_at_the_same_destination():
    from app.ai.nnue_policy import _find_move_index_static, _visit_distribution
    from app.models import Move, MoveType, Position
    from app.training.search_policy import search_key

    move = Move(id="decision", type=MoveType.MOVE_STACK, player=1, from_pos=Position(x=0, y=0), to=Position(x=0, y=2))
    choices = [move.model_copy(update={"leaves": value}) for value in (None, "top", "bottom")]
    assert [_find_move_index_static(action, choices) for action in choices] == [0, 1, 2]
    visits = {search_key(choices[2]): 2, search_key(choices[0]): 1, search_key(choices[1]): 1}
    assert _visit_distribution({"mcts_policy": visits}, 4, choices).tolist() == [0.25, 0.25, 0.5, 0.0]
    with pytest.raises(ValueError, match="ambiguous"):
        _visit_distribution({"mcts_policy": {search_key(choices[0]): 1}}, 4, choices)
    clipped = _visit_distribution({"mcts_policy": {"0": 1, "2": 3}}, 2, choices)
    assert clipped.tolist() == [1.0, 0.0]
    with pytest.raises(ValueError, match="unknown"):
        _visit_distribution({"mcts_policy": {"0": 1, "3": 3}}, 2, choices)


def test_cnn_distillation_leaves_it_out(damaged, caplog):
    _run_sql(
        damaged,
        "DROP TRIGGER enforce_moves_on_complete",
        "UPDATE games SET game_status = 'completed', winner = 1",
    )
    games = extract_games_from_db(damaged, BoardType.SQUARE8, 2, min_game_length=1)
    assert {game["game_id"]: len(game["moves"]) for game in games} == {"a": 8, "c": 8}
    assert "Left out 1 games" in caplog.text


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
    (game,) = load_games_from_db(**args)  # All three have the same moves
    assert {copy.game_id for copy in game["copies"]} == {"a", "c"}
    with pytest.raises(ValueError, match="1 games have moves that can't be read"):
        load_games_from_db(**args, strict_sources=True)


def test_cleanup_never_deletes_it(tmp_path, monkeypatch):
    path = _make_db(tmp_path / "data" / "games" / "lost.db")
    _drop_move_json(path)
    monkeypatch.setattr(cleanup_useless_replay_dbs, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["cleanup"])
    cleanup_useless_replay_dbs.main()
    # The file alone proves nothing: closing the reader makes a deleted one again, empty
    assert _run_sql(path, "SELECT COUNT(*) FROM games") == [(3,)]
