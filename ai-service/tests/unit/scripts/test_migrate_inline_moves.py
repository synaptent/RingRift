"""Migration must preserve the range and contents read from a legacy replay."""

import json
import sqlite3
import sys
from contextlib import closing

import pytest

from app.db.game_replay import GameReplayDB
from scripts import migrate_inline_moves_to_table as migration


def _moves():
    return [
        {"id": str(i), "type": kind, "player": player, "moveNumber": i + 1, **extra}
        for i, (kind, player, extra) in enumerate(
            [
                ("place_ring", 1, {"to": {"x": 2, "y": 2}, "thinkTime": 25}),
                ("move_stack", 1, {"from": {"x": 2, "y": 2}, "to": {"x": 2, "y": 3}, "leaves": "bottom"}),
                ("no_line_action", 1, {}),
                ("no_territory_action", 1, {}),
                ("place_ring", 2, {"to": {"x": 5, "y": 5}, "extra": "keep"}),
            ]
        )
    ]


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "legacy_#1?.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, moves TEXT)")
        conn.execute("INSERT INTO games VALUES ('b', ?)", (json.dumps(_moves()),))
    return path


@pytest.mark.parametrize("table_exists", [False, True])
def test_dry_run_then_migrate_keeps_the_first_and_last_move_and_does_not_repeat(archive, table_exists):
    with closing(sqlite3.connect(archive)) as conn, conn:
        if table_exists:
            migration.ensure_game_moves_table(conn)
        original = conn.execute("SELECT moves FROM games").fetchone()[0]
    with GameReplayDB(str(archive), read_only=True) as db:
        moves = db.get_moves("b")
    before = archive.read_bytes()
    preview = migration.migrate_database(archive, dry_run=True)
    assert archive.read_bytes() == before
    assert (preview["errors"], preview["games_migrated"], preview["moves_inserted"]) == (0, 1, 0)

    stats = migration.migrate_database(archive)
    assert (stats["errors"], stats["games_migrated"], stats["moves_inserted"]) == (0, 1, 5)
    with GameReplayDB(str(archive), read_only=True) as db:
        assert db.get_moves("b", 0, 1) == moves[:1]
        assert db.get_moves("b", 4, 5) == moves[-1:]
        assert db.get_moves_batch(["b"]) == {"b": moves}
        assert [row["turnNumber"] for row in db.get_move_records("b")] == [0, 0, 0, 0, 1]
    with closing(sqlite3.connect(archive)) as conn:
        assert conn.execute("SELECT moves FROM games").fetchone()[0] == original
        assert conn.execute("SELECT phase, think_time_ms FROM game_moves WHERE move_number = 0").fetchone() == (
            "ring_placement",
            25,
        )
        last = conn.execute("SELECT move_json FROM game_moves WHERE move_number = 4").fetchone()[0]
        assert json.loads(last)["extra"] == "keep"
    repeat = migration.migrate_database(archive)
    assert (repeat["errors"], repeat["games_migrated"], repeat["moves_inserted"]) == (0, 0, 0)


def test_bad_games_cannot_hide_the_rest_of_the_archive_or_create_partial_histories(archive, monkeypatch):
    moves = _moves()
    wrapped = [{"move_json": json.dumps(m) if i % 2 else m} for i, m in enumerate(moves)]
    with closing(sqlite3.connect(archive)) as conn, conn:
        migration.ensure_game_moves_table(conn)
        conn.executemany(
            "INSERT INTO games VALUES (?, ?)",
            [
                ("a", "{" * 120),
                ("c", json.dumps(moves[:2])),
                ("d", json.dumps([*moves, None])),
                ("e", json.dumps([*moves, moves[-1]])),
                ("f", json.dumps([*moves[:-1], dict(moves[-1], phase="game_over")])),
                ("g", json.dumps(json.dumps(wrapped))),
            ],
        )
    # Deterministic bound for the old loop, which kept selecting the first bad row.
    connect = sqlite3.connect

    def bounded(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_progress_handler(lambda: 1, 50_000)
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", bounded)
        stats = migration.migrate_database(archive, batch_size=1)
    assert (stats["games_migrated"], stats["games_skipped"], stats["moves_inserted"]) == (2, 5, 10)
    with closing(connect(archive)) as conn:
        assert conn.execute("SELECT DISTINCT game_id FROM game_moves ORDER BY 1").fetchall() == [("b",), ("g",)]
    with GameReplayDB(str(archive), read_only=True) as db:
        assert db.get_moves("g") == db.get_moves("b")


def test_never_claim_a_partial_insert(archive):
    with closing(sqlite3.connect(archive)) as conn, conn:
        migration.ensure_game_moves_table(conn)
        conn.execute("""
            CREATE TRIGGER skip_one BEFORE INSERT ON game_moves WHEN NEW.move_number = 2
            BEGIN SELECT RAISE(IGNORE); END
        """)
    stats = migration.migrate_database(archive)
    assert stats["errors"] and stats["games_migrated"] == stats["moves_inserted"] == 0
    with closing(sqlite3.connect(archive)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM game_moves").fetchone() == (0,)


def test_skip_short_archive_without_creating_an_empty_table(archive):
    with closing(sqlite3.connect(archive)) as conn, conn:
        conn.execute("UPDATE games SET moves = ?", (json.dumps(_moves()[:1]),))
    stats = migration.migrate_database(archive)
    assert (stats["errors"], stats["games_skipped"], stats["moves_inserted"]) == (0, 1, 0)
    with closing(sqlite3.connect(archive)) as conn:
        assert not conn.execute("PRAGMA table_info(game_moves)").fetchall()


@pytest.mark.parametrize("extra", [{"turnNumber": 2**63}, {"thinkTime": -(2**63) - 1}, {"thinkTime": 2**63}])
def test_out_of_range_values_do_not_block_the_next_game(archive, extra):
    moves = _moves()
    moves[0].update(extra)
    with closing(sqlite3.connect(archive)) as conn, conn:
        conn.execute("INSERT INTO games VALUES ('a', ?)", (json.dumps(moves),))
    for dry in (True, False):
        stats = migration.migrate_database(archive, batch_size=1, dry_run=dry)
        assert (stats["games_migrated"], stats["games_skipped"], stats["errors"]) == (1, 1, 1)
        assert stats["moves_inserted"] == (0 if dry else 5)


def test_empty_placeholders_and_wrapper_turns(archive):
    wrapped = [{"move_json": move, "turn_number": 7 if i < 4 else 8} for i, move in enumerate(_moves())]
    with closing(sqlite3.connect(archive)) as conn, conn:
        conn.execute("UPDATE games SET moves = ?", (json.dumps(wrapped),))
        conn.executemany("INSERT INTO games VALUES (?, ?)", [("a", ""), ("c", "null")])
    stats = migration.migrate_database(archive)
    assert (stats["games_migrated"], stats["games_skipped"], stats["errors"]) == (1, 2, 0)
    with GameReplayDB(str(archive), read_only=True) as db:
        assert [r["turnNumber"] for r in db.get_move_records("b")] == [7, 7, 7, 7, 8]


def test_cli_rejects_zero_batch_size(archive, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["migrate", "--db", str(archive), "--batch-size", "0"])
    with pytest.raises(SystemExit, match="2"):
        migration.main()


def test_old_table_and_zero_based_numbers_preserve_existing_rows_and_extra_fields(archive):
    moves = _moves()
    for i, move in enumerate(moves):
        move["moveNumber"] = i
        move["moveType"] = move.pop("type")
        move["turnNumber"] = 12 if i < 4 else 13
    with closing(sqlite3.connect(archive)) as conn, conn:
        conn.execute("""
            CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, turn_number INTEGER,
                player INTEGER, phase TEXT, move_type TEXT, move_json TEXT, UNIQUE(game_id, move_number))
        """)
        conn.execute("INSERT INTO game_moves (game_id, move_number, move_json) VALUES ('b', 0, 'existing')")
        conn.execute("INSERT INTO games VALUES ('a', ?)", (json.dumps(moves),))
    stats = migration.migrate_database(archive, batch_size=1)
    assert (stats["games_migrated"], stats["moves_inserted"], stats["errors"]) == (1, 5, 0)
    with closing(sqlite3.connect(archive)) as conn:
        assert conn.execute("SELECT move_json FROM game_moves WHERE game_id = 'b'").fetchall() == [("existing",)]
        last = conn.execute(
            "SELECT turn_number, move_json FROM game_moves WHERE game_id='a' AND move_number=4"
        ).fetchone()
        assert last[0] == 13
        assert json.loads(last[1]) == dict(moves[4], type="place_ring", moveNumber=5)


def test_bad_text_and_contradictions_are_reported_even_in_preview(archive):
    moves = _moves()
    with closing(sqlite3.connect(archive)) as conn, conn:
        conn.execute("ALTER TABLE games ADD COLUMN total_moves INTEGER DEFAULT 5")
        conn.execute("ALTER TABLE games ADD COLUMN num_players INTEGER DEFAULT 2")
        conn.execute("INSERT INTO games (game_id, moves) VALUES ('a', CAST(X'80' AS TEXT))")
        conn.execute("INSERT INTO games VALUES ('c', ?, 6, 2)", (json.dumps(moves),))
        for key, extra in [("d", {"player": 3}), ("e", {"moveType": "swap_sides"}), ("f", {"to": None})]:
            conn.execute(
                "INSERT INTO games VALUES (?, ?, 5, 2)", (key, json.dumps([*moves[:4], dict(moves[4], **extra)]))
            )
    for dry in (True, False):
        stats = migration.migrate_database(archive, dry_run=dry)
        assert (stats["games_migrated"], stats["games_skipped"], stats["errors"]) == (1, 5, 5)
        assert stats["moves_inserted"] == (0 if dry else 5)


def test_one_game_helper_rolls_back_only_its_own_writes(archive):
    with closing(sqlite3.connect(archive)) as conn:
        migration.ensure_game_moves_table(conn)
        conn.execute("INSERT INTO games VALUES ('a', NULL)")
        conn.execute("""
            CREATE TRIGGER stop_one BEFORE INSERT ON game_moves WHEN NEW.move_number = 3
            BEGIN SELECT RAISE(FAIL, 'fail at 3'); END
        """)
        with pytest.raises(sqlite3.IntegrityError, match="fail at 3"):
            migration.migrate_game(conn, "b", json.dumps(_moves()))
        assert conn.execute("SELECT COUNT(*) FROM game_moves").fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM games").fetchone() == (2,)
        conn.execute("DROP TRIGGER stop_one")
        assert migration.migrate_game(conn, "b", json.dumps(_moves())) == 5
        assert migration.migrate_game(conn, "b", json.dumps(_moves())) == 0
        conn.rollback()
        assert conn.execute("SELECT COUNT(*) FROM game_moves").fetchone() == (0,)


def test_no_canonical_write_or_opening_an_empty_file_beside_a_wal(archive):
    canonical = archive.rename(archive.with_name("canonical_example.db"))
    before = canonical.read_bytes()
    assert migration.migrate_database(canonical, dry_run=True)["games_migrated"] == 1
    assert migration.migrate_database(canonical)["errors"] == 1
    assert canonical.read_bytes() == before

    empty = archive.with_name("legacy_empty.db")
    empty.touch()
    wal = empty.with_name(empty.name + "-wal")
    wal.write_bytes(b"keep")
    for dry in (True, False):
        assert migration.migrate_database(empty, dry_run=dry)["errors"] == 1
        assert wal.read_bytes() == b"keep"


def test_missing_numbers_use_array_order_and_conflicting_numbers_stay_inline(archive):
    moves = _moves()
    with closing(sqlite3.connect(archive)) as conn, conn:
        bad = [dict(moves[0], move_number=9), *moves[1:]]
        conn.execute("UPDATE games SET moves = ?", (json.dumps(bad),))
        for move in moves:
            move.pop("moveNumber")
        conn.execute("INSERT INTO games VALUES ('a', ?)", (json.dumps(moves),))
    stats = migration.migrate_database(archive)
    assert (stats["games_migrated"], stats["games_skipped"], stats["errors"]) == (1, 1, 1)
    with GameReplayDB(str(archive), read_only=True) as db:
        assert [m.move_number for m in db.get_moves("a")] == [1, 2, 3, 4, 5]
        assert db.get_move_records("b") == []


@pytest.mark.parametrize("conflict", [{"move_number": 7}, {"phase": "movement"}, {"player": 3}])
def test_conflicting_wrapper_cannot_replace_inline_history(archive, conflict):
    moves = _moves()
    moves[0]["phase"] = "ring_placement"
    moves[0] = {"move_json": moves[0], **conflict}
    with closing(sqlite3.connect(archive)) as conn, conn:
        conn.execute("UPDATE games SET moves = ?", (json.dumps(moves),))
    stats = migration.migrate_database(archive)
    assert (stats["games_migrated"], stats["errors"]) == (0, 1)
    with closing(sqlite3.connect(archive)) as conn:
        assert not conn.execute("PRAGMA table_info(game_moves)").fetchall()
