"""Only disposable synthetic files are visible to the audit in these tests."""

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from scripts import audit_and_cleanup_databases as audit


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = (tmp_path / "experimental ?# test.db").resolve()
    connect = sqlite3.connect

    def guarded(name, *args, **kwargs):
        assert str(name) == str(path) or str(name).startswith(path.as_uri() + "?")
        return connect(name, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", guarded)
    return path


def create(db: Path, *, missing=1, payload=True):
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE games(game_id TEXT PRIMARY KEY, total_moves INTEGER, source TEXT);
            CREATE TABLE game_moves(game_id TEXT, move_number INTEGER);
            CREATE TABLE game_state_snapshots(game_id TEXT, state_json TEXT);
            CREATE TABLE game_states(game_id TEXT, state_json TEXT);
            INSERT INTO games VALUES ('played',1,'synthetic');
            INSERT INTO game_moves VALUES ('played',1);
            """
        )
        if payload:
            conn.execute("ALTER TABLE game_moves ADD COLUMN move_json TEXT DEFAULT '{}'")
        for n in range(missing):
            conn.execute("INSERT INTO games VALUES (?,25,NULL)", (str(n),))
            conn.execute("INSERT INTO game_state_snapshots VALUES (?, 'saved')", (str(n),))
            conn.execute("INSERT INTO game_states VALUES (?, 'legacy')", (str(n),))


@pytest.mark.parametrize("missing", [1, 9, 10])
@pytest.mark.parametrize("payload", [True, False])
def test_cleanup_preserves_saved_positions_even_above_old_threshold(db, missing, payload):
    create(db, missing=missing, payload=payload)
    before = db.read_bytes()
    action, removed = audit.cleanup_database(str(db), dry_run=False)
    assert db.is_file() and db.read_bytes() == before
    assert removed == 0 and action.startswith("review")
    result = audit.audit_database(str(db))
    assert result.recommendation == "review"
    assert result.games_without_moves == missing


def test_rows_for_unrelated_game_cannot_mask_missing_game(db):
    create(db)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT INTO game_moves VALUES ('unrelated',1,'{}')")
    result = audit.audit_database(str(db))
    assert (result.games_with_moves, result.games_without_moves) == (1, 1)
    assert result.recommendation == "review"


def test_missing_payload_column_even_with_full_row_coverage(db):
    create(db, missing=0, payload=False)
    result = audit.audit_database(str(db))
    assert result.recommendation == "review"
    assert "move_json" in result.reason


@pytest.mark.parametrize("problem", ["missing", "broken", "foreign", "empty", "no_table"])
def test_unknown_input_never_recommends_removal(db, problem):
    if problem == "broken":
        db.write_bytes(b"not SQLite")
    if problem in {"foreign", "empty", "no_table"}:
        create(db)
        with closing(sqlite3.connect(db)) as conn:
            conn.execute(
                {"foreign": "DROP TABLE games", "empty": "DELETE FROM games", "no_table": "DROP TABLE game_moves"}[
                    problem
                ]
            )
            conn.commit()
    before = db.read_bytes() if db.exists() else None
    assert audit.audit_database(str(db)).recommendation in {"review", "skip"}
    assert audit.cleanup_database(str(db), dry_run=False)[1] == 0
    assert (db.read_bytes() if db.exists() else None) == before


@pytest.mark.parametrize("suffix", ["-wal", "-journal", "-shm"])
def test_refuse_pending_files_without_opening(db, suffix, monkeypatch):
    create(db)
    Path(str(db) + suffix).touch()
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_kw: pytest.fail("pending database opened"))
    assert audit.audit_database(str(db)).recommendation == "skip"


def test_closed_wal_database_stays_closed(db):
    create(db, missing=0)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    assert audit.audit_database(str(db)).recommendation == "keep"
    assert sorted(db.parent.iterdir()) == [db]


@pytest.mark.parametrize("args,code", [([], 0), (["--cleanup", "--dry-run"], 0), (["--cleanup"], 2)])
def test_cli_reports_missing_move_rows_as_review_only(db, monkeypatch, capsys, args, code):
    create(db, payload=False)
    before = db.read_bytes()
    monkeypatch.setattr(sys, "argv", ["audit", "--json", "--path", str(db.parent), *args])
    assert audit.main() == code
    assert db.read_bytes() == before
    output = capsys.readouterr().out
    result = json.loads(output.split("JSON OUTPUT:")[1])
    assert result["summary"]["to_delete"] == result["summary"]["to_filter"] == 0
    assert result["summary"]["to_review"] == 1
    assert "move_json" in result["databases"][0]["reason"]
    assert "snapshot" in output.lower()


def test_zero_normalized_rows_is_reviewable_even_when_every_game_has_a_snapshot(db):
    create(db, missing=2, payload=False)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT INTO game_state_snapshots VALUES ('played', 'only record')")
        conn.execute("DELETE FROM game_moves")
    before = db.read_bytes()
    assert audit.cleanup_database(str(db), dry_run=False)[1] == 0
    assert db.read_bytes() == before
    result = audit.audit_database(str(db))
    assert result.recommendation == "review"
    assert (result.total_games, result.games_without_moves, result.percent_empty) == (3, 3, 100)
    assert "move_json" in result.reason


@pytest.mark.parametrize("change", ["sidecar", "replacement"])
def test_changed_during_scan_discards_counts(db, change, monkeypatch):
    create(db)
    connect = sqlite3.connect

    def changed(*args, **kwargs):
        conn = connect(*args, **kwargs)
        if change == "sidecar":
            Path(str(db) + "-wal").touch()
        else:
            other = db.with_name("experimental_replacement.db")
            other.write_bytes(db.read_bytes())
            other.replace(db)
        return conn

    monkeypatch.setattr(sqlite3, "connect", changed)
    result = audit.audit_database(str(db))
    assert result.recommendation == "skip"
    assert result.total_games == 0


def test_alias_can_have_a_separate_pending_journal(db, monkeypatch):
    create(db)
    alias = db.with_name("experimental_alias.db")
    alias.hardlink_to(db)
    Path(str(alias) + "-journal").touch()
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_kw: pytest.fail("aliased database opened"))
    assert audit.audit_database(str(db)).recommendation == "skip"
