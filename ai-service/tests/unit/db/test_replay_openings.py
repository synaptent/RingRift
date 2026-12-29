"""Opening reads must distinguish absent records from damaged records."""

import gzip
import sqlite3
from contextlib import closing

import pytest

from app.db import parity_validator as parity
from app.db.game_replay import GameReplayDB
from app.db.replay_validation import ReplayIntegrityError
from app.db.validation import validate_all_games
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts.scan_canonical_phase_dbs import scan_databases


@pytest.fixture
def openings(tmp_path):
    path = tmp_path / "openings.db"
    with GameReplayDB(str(path)) as db:
        for name in ("before", "bad", "after"):
            state = create_initial_state(BoardType.HEX8, num_players=3)
            state.id = name
            db._create_placeholder_game(name, state)
            db._store_initial_state(name, state)
        with db._get_conn() as conn:
            conn.execute(
                "UPDATE game_initial_state SET initial_state_json=?, compressed=1 WHERE game_id='after'",
                (gzip.compress(state.model_dump_json(by_alias=True).encode()),),
            )
    return path


def change(path, sql, *params):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(sql, params)


@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize(
    ("data", "flag"),
    [
        (b"not a gzip stream", 1),
        (gzip.compress(b"opening")[:-3], 1),
        (b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03\xff", 1),
        ("text mislabelled as compressed", 1),
        (gzip.compress(b"\x80"), 1),
        ('{"players": "private-sentinel"}', 0),
        ("{", 0),
    ],
)
def test_damaged_opening_is_not_recreated_or_allowed_to_hide_its_neighbors(openings, data, flag, snapshot, caplog):
    change(openings, "UPDATE game_initial_state SET initial_state_json=?, compressed=? WHERE game_id='bad'", data, flag)
    with GameReplayDB(str(openings), read_only_snapshot=snapshot) as db:
        states = db.get_initial_states_batch(["bad", "before", "after", "bad", "unknown"])
        assert states["before"].id == "before" and states["after"].id == "after"
        assert states["bad"] is states["unknown"] is None
        assert set(db.unreadable_games) == {"bad"}
        assert "initial state" in db.unreadable_games["bad"]
        assert "private-sentinel" not in caplog.text
        with pytest.raises(ValueError, match=r"initial state.*bad"):
            db.get_initial_state("bad")
        with pytest.raises(ReplayIntegrityError, match="Unreadable initial state"):
            db.get_state_at_move("bad", -1)
        for read in (db.iterate_games, db.iterate_games_with_probs):
            db.unreadable_games.clear()
            assert {row[1].id for row in read()} == {"before", "after"}
            assert set(db.unreadable_games) == {"bad"}


def test_validation_reports_damage_and_checks_the_other_games(openings):
    change(openings, "UPDATE game_initial_state SET initial_state_json=x'1f8b', compressed=1 WHERE game_id='bad'")
    reports = {r.game_id: r for r in validate_all_games(str(openings))}
    assert reports["before"].valid and reports["after"].valid
    assert not reports["bad"].valid and "initial state" in reports["bad"].error


@pytest.mark.parametrize("name", ["initial_state_json", "state_json"])
@pytest.mark.parametrize("compressed", [False, True])
def test_single_and_batch_accept_the_same_legacy_schema(openings, name, compressed):
    if not compressed:
        change(openings, "DELETE FROM game_initial_state WHERE game_id='after'")
        change(openings, "ALTER TABLE game_initial_state DROP COLUMN compressed")
    if name == "state_json":
        change(openings, "ALTER TABLE game_initial_state RENAME COLUMN initial_state_json TO state_json")
    with GameReplayDB(str(openings), read_only_snapshot=True) as db:
        game_id = "after" if compressed else "before"
        single = db.get_initial_state(game_id, allow_default=False)
        assert single.id == game_id
        assert db.get_initial_states_batch([game_id]) == {game_id: single}
        assert db.get_state_at_move(game_id, -1) == single


def test_absent_opening_keeps_existing_default_policy(openings):
    change(openings, "DELETE FROM game_initial_state WHERE game_id='bad'")
    with GameReplayDB(str(openings)) as db:
        assert db.get_initial_state("bad", allow_default=False) is None
        for state in (db.get_initial_state("bad"), db.get_initial_states_batch(["bad"])["bad"]):
            assert state.board.type == BoardType.HEX8 and len(state.players) == 3
        assert not db.unreadable_games
    with GameReplayDB(str(openings), read_only_snapshot=True) as db:
        assert db.get_initial_state("bad") is db.get_initial_states_batch(["bad"])["bad"] is None


def test_bad_fallback_metadata_is_local_to_the_missing_opening(openings):
    change(openings, "DELETE FROM game_initial_state WHERE game_id='bad'")
    change(openings, "UPDATE games SET board_type='unknown' WHERE game_id='bad'")
    with GameReplayDB(str(openings)) as db:
        assert {row[1].id for row in db.iterate_games()} == {"before", "after"}
        assert set(db.unreadable_games) == {"bad"}
        with pytest.raises(ValueError, match=r"initial state.*bad"):
            db.get_initial_state("bad")


def test_schema_errors_are_not_reported_as_bad_games(openings):
    change(openings, "ALTER TABLE game_initial_state RENAME COLUMN initial_state_json TO unexpected")
    with GameReplayDB(str(openings), read_only_snapshot=True) as db:
        with pytest.raises(sqlite3.OperationalError):
            db.get_initial_states_batch(["before", "after"])
        assert not db.unreadable_games


@pytest.mark.parametrize("field", ["initial_state_json", "compressed"])
def test_invalid_text_cell_and_valid_compressed_neighbor(openings, field):
    change(openings, f"UPDATE game_initial_state SET {field}=CAST(x'ff' AS TEXT) WHERE game_id='bad'")
    with GameReplayDB(str(openings), read_only_snapshot=True) as db:
        states = db.get_initial_states_batch(["bad", "after"])
        assert states["bad"] is None and states["after"].id == "after"
        assert set(db.unreadable_games) == {"bad"}


def test_legacy_integer_keys_preserve_requested_game_ids(openings):
    change(openings, "ALTER TABLE game_initial_state RENAME TO original")
    change(openings, "CREATE TABLE game_initial_state (game_id INTEGER PRIMARY KEY, state_json TEXT)")
    change(openings, "INSERT INTO game_initial_state SELECT 7, initial_state_json FROM original WHERE game_id='before'")
    with GameReplayDB(str(openings), read_only_snapshot=True) as db:
        single = db.get_initial_state("7")
        assert single.id == "before"
        assert db.get_initial_states_batch(["7", "8"]) == {"7": single, "8": None}


def test_conflicting_legacy_rows_cannot_silently_pick_an_opening(openings):
    change(openings, "ALTER TABLE game_initial_state RENAME TO original")
    change(openings, "CREATE TABLE game_initial_state AS SELECT * FROM original")
    change(
        openings,
        "INSERT INTO game_initial_state SELECT 'bad', initial_state_json, compressed FROM original WHERE game_id='after'",
    )
    with GameReplayDB(str(openings), read_only_snapshot=True) as db:
        assert db.get_initial_states_batch(["bad"]) == {"bad": None}
        assert set(db.unreadable_games) == {"bad"}
        with pytest.raises(ValueError, match=r"initial state.*bad"):
            db.get_initial_state("bad")


def make_corrupt_game(path):
    with GameReplayDB(str(path)) as db:
        start = db.get_initial_state("before")
        move = GameEngine.get_valid_moves(start, start.current_player)[0]
        for name in ("before", "bad", "after"):
            db._store_move(name, 0, 1, move, phase=start.current_phase.value)
    change(path, "UPDATE games SET total_moves=1")
    change(path, "UPDATE game_initial_state SET initial_state_json=x'1f8b', compressed=1 WHERE game_id='bad'")


def test_python_parity_rejects_only_the_unreadable_game(openings):
    make_corrupt_game(openings)
    result = parity.validate_database_python_only(openings, update_status=False)
    assert (result["passed"], result["failed"]) == (2, 1)
    assert result["failed_games"][0][0] == "bad"
    assert "initial state" in result["failed_games"][0][1]


def test_stored_hash_check_stops_before_comparing_a_damaged_opening(openings, monkeypatch):
    make_corrupt_game(openings)
    monkeypatch.setattr(parity, "get_ts_hashes", lambda *_: {0: None})
    with GameReplayDB(str(openings), read_only_snapshot=True) as db:
        result = parity.validate_game_against_ts_hashes(db, "bad")
        assert not result.passed and result.moves_checked == 0
        assert "initial state" in result.error_message


@pytest.mark.parametrize(
    "damage",
    [
        "DELETE FROM game_initial_state WHERE game_id='bad'",
        "UPDATE game_initial_state SET initial_state_json='{}' WHERE game_id='bad'",
    ],
)
def test_empty_move_list_does_not_certify_a_missing_or_damaged_snapshot(openings, damage):
    change(openings, damage)
    with GameReplayDB(str(openings), read_only_snapshot=True) as db:
        assert parity.validate_game_python_only(db, "after").passed
        result = parity.validate_game_python_only(db, "bad")
        assert not result.passed and "initial state" in result.error_message


def test_phase_scan_treats_unreadable_openings_as_input_errors(openings):
    make_corrupt_game(openings)
    report = scan_databases(openings.parent, openings.name, delete_bad_dbs=False)
    assert report["report"]["input_errors"] == [str(openings)]
    assert not report["bad_db_set"]
