"""Clean up a database without losing a real game. Every database here is made up."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from app.tournament.unified_elo_db import EloDatabase
from app.training.elo_merge import merge_matches, read_matches
from app.training.elo_service import EloService
from scripts.fix_elo_database import add_game_ids, deduplicate_matches

BOARD = ("square8", 2)


def query(db: Path, sql: str, *values) -> list[tuple]:
    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(sql, values).fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


def ids(db: Path) -> list[str | None]:
    return [row[0] for row in query(db, "SELECT game_id FROM match_history ORDER BY rowid")]


def set_metadata(db: Path, game_id: str, **hashes: str) -> None:
    query(db, "UPDATE match_history SET metadata = ? WHERE game_id = ?",
          json.dumps({"content_sha256": hashes}), game_id)


@pytest.fixture
def db(tmp_path):
    """Four games between the same players, with the same winner, in the same second."""
    path = tmp_path / "old.db"
    database = EloDatabase(path)
    for number in range(4):
        database.record_match_and_update(["m1", "m2"], [0, 1], *BOARD, "t", game_id=f"g{number}")
    query(path, "UPDATE match_history SET timestamp = 1000 + rowid / 10.0")
    return path


def copy_row(db: Path, game_id: str, **changes) -> None:
    """Save a match again. Older files have no rule that each id is there only once."""
    query(db, "DROP INDEX IF EXISTS idx_match_game_id")
    names = [row[1] for row in query(db, "PRAGMA table_info(match_history)") if row[1] != "id"]
    query(db, f"INSERT INTO match_history ({', '.join(names)}) SELECT "
              f"{', '.join('?' if name in changes else name for name in names)} FROM match_history WHERE game_id = ?",
          *(changes[name] for name in names if name in changes), game_id)


def test_different_games_in_one_second_stay_and_are_listed(db, capsys):
    assert deduplicate_matches(db) == 0
    assert ids(db) == ["g0", "g1", "g2", "g3"]
    out = capsys.readouterr().out
    assert "KEPT 4 matches" in out
    assert "m1 vs m2, winner m1, square8 2p, time 1970-01-01T00:16:40+00:00: g0, g1, g2, g3" in out


def test_the_same_game_id_is_one_game(db):
    set_metadata(db, "g0", m1="A", m2="B")
    copy_row(db, "g0", metadata=None, timestamp=2000.0)
    copy_row(db, "g1", worker="other")
    before = query(db, "SELECT * FROM match_history")
    assert deduplicate_matches(db, dry_run=True) == 2
    assert query(db, "SELECT * FROM match_history") == before
    assert deduplicate_matches(db) == 2
    assert sorted(ids(db)) == ["g0", "g1", "g2", "g3"]
    # The row that says which models played is the one that stays
    assert query(db, "SELECT timestamp FROM match_history WHERE game_id = 'g0'") == [(1000.1,)]


@pytest.mark.parametrize("change", [
    {"winner": "m2", "winner_id": "m2"}, {"board_type": "hex8"},
    {"participant_ids": '["m1", "m3"]', "participant_b": "m3"},
])
def test_an_id_that_was_used_for_two_results_removes_nothing(db, capsys, change):
    copy_row(db, "g0", **change)
    assert deduplicate_matches(db) == 0
    assert len(ids(db)) == 5
    assert "g0: 2 results" in capsys.readouterr().out


@pytest.mark.parametrize(("change", "removed"), [
    ({}, 1), ({"timestamp": 1000.2}, 0), ({"tournament_id": "u"}, 0), ({"game_length": 7}, 0),
])
def test_without_an_id_every_column_has_to_agree(db, change, removed):
    copy_row(db, "g0", **change)
    query(db, "UPDATE match_history SET game_id = NULL WHERE game_id = 'g0'")
    assert deduplicate_matches(db) == removed
    assert len(ids(db)) == 5 - removed


def test_other_third_players_make_another_game(tmp_path, capsys):
    db = tmp_path / "three.db"
    database = EloDatabase(db)
    for number, third in enumerate(("m3", "m4")):
        database.record_match_and_update(["m1", "m2", third], [0, 1, 2], "square8", 3, "t", game_id=f"g{number}")
    query(db, "UPDATE match_history SET timestamp = 1000")
    assert deduplicate_matches(db) == 0
    assert "KEPT" not in capsys.readouterr().out


def test_another_order_behind_the_winner_is_another_result(tmp_path):
    db = tmp_path / "three.db"
    EloDatabase(db).record_match_and_update(["m1", "m2", "m3"], [0, 1, 2], "square8", 3, "t", game_id="g0")
    copy_row(db, "g0", worker="other")
    query(db, "UPDATE match_history SET worker = 'first' WHERE rowid = 1")
    assert deduplicate_matches(db) == 1
    copy_row(db, "g0", rankings="[0, 2, 1]")
    assert deduplicate_matches(db) == 0


@pytest.mark.parametrize("shared", [False, True])
def test_a_database_of_the_service_keeps_every_match_and_id(tmp_path, shared, capsys):
    db = tmp_path / "service.db"
    service = EloService(db_path=db, enforce_single_writer=False, use_raft=False)
    for _ in range(3):
        service.record_match("m1", "m2", "m1", *BOARD)
    if shared:
        EloDatabase(db).close()  # Adds the empty column game_id
    query(db, "UPDATE match_history SET timestamp = '2026-12-24T00:00:00+00:00'")
    before = query(db, "SELECT * FROM match_history")
    assert deduplicate_matches(db) == 0
    assert "KEPT 3 matches" in capsys.readouterr().out
    assert add_game_ids(db) == 0
    assert query(db, "SELECT * FROM match_history") == before


def test_a_table_without_row_numbers(tmp_path):
    db = tmp_path / "bare.db"
    query(db, "CREATE TABLE match_history (participant_a, participant_b, winner, board_type, num_players, timestamp, game_id)")
    for _ in range(2):
        query(db, "INSERT INTO match_history VALUES ('m1', 'm2', 'm1', 'square8', 2, 1000, NULL)")
    assert deduplicate_matches(db) == 1
    assert add_game_ids(db) == 1
    assert ids(db) == ["m1|m2|square8|2|1000.000000"]


def test_new_ids_are_those_that_merges_use(db, tmp_path, capsys):
    """Another node that has the same matches without ids still knows them."""
    copy_row(db, "g1", worker="other")
    query(db, "UPDATE match_history SET game_id = NULL WHERE game_id IN ('g0', 'g1')")
    query(db, "UPDATE match_history SET participant_a = '', participant_ids = '' WHERE game_id = 'g3'")
    query(db, "UPDATE match_history SET game_id = '' WHERE game_id = 'g3'")
    conn = sqlite3.connect(db)
    theirs = [row for row in read_matches(conn) if row["participant_a"]]
    conn.close()

    assert add_game_ids(db, dry_run=True) == 2
    assert ids(db) == [None, None, "g2", "", None]
    assert add_game_ids(db) == 2
    assert ids(db) == [
        "m1|m2|square8|2|1000.100000", "m1|m2|square8|2|1000.200000", "g2", "", None,
    ]
    assert "KEPT 2 without one" in capsys.readouterr().out
    assert merge_matches(db, theirs)[0] == 0
    assert add_game_ids(db) == 0
