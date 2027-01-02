"""Structural validation must never rewrite its training sources."""

import gzip
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from scripts import validate_training_data as validator


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = (tmp_path / "experimental audit ?#1.db").resolve()
    connect = sqlite3.connect

    def guarded(name, *args, **kwargs):
        assert str(name) == str(path) or str(name).startswith(path.as_uri() + "?")
        return connect(name, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", guarded)
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(
            """
            CREATE TABLE games(game_id TEXT PRIMARY KEY, game_status TEXT, board_type TEXT,
                num_players INTEGER, total_moves INTEGER, winner INTEGER);
            CREATE TABLE game_state_snapshots(game_id TEXT, state_json TEXT);
            CREATE TABLE game_initial_state(game_id TEXT, initial_state_json TEXT);
            CREATE TABLE game_moves(game_id TEXT, move_number INTEGER, move_json TEXT);
            INSERT INTO games VALUES ('short', 'completed', 'square8', 2, 5, 1);
            INSERT INTO game_state_snapshots VALUES ('short', 'snapshot-only');
            """
        )
    return path


def cli(monkeypatch, path, *args):
    monkeypatch.setattr(sys, "argv", ["validator", str(path), *args])
    return validator.main()


def test_api_cannot_remove_short_game_or_its_only_snapshot(db):
    before = db.read_bytes()
    stats = validator.validate_sqlite_db(str(db), fix=True)
    assert db.read_bytes() == before
    assert stats.errors and "read-only" in stats.errors[0]


@pytest.mark.parametrize("whole_dir", [True, False])
@pytest.mark.parametrize("options", [("--fix",), ("--delete-unusable",), ("--delete-unusable", "--fix")])
def test_cli_refuses_destructive_flags(db, monkeypatch, capsys, options, whole_dir):
    before = db.read_bytes()
    result = cli(monkeypatch, db.parent if whole_dir else db, *options)
    assert db.exists() and db.read_bytes() == before
    assert result == 2
    assert "read-only" in capsys.readouterr().err


def test_failed_query_is_incomplete_and_never_a_delete_signal(db, monkeypatch, capsys):
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("ALTER TABLE game_state_snapshots RENAME COLUMN game_id TO other_id")
    before = db.read_bytes()
    stats = validator.validate_sqlite_db(str(db))
    assert stats.errors and not stats.entirely_unusable
    assert cli(monkeypatch, db, "--json") == 1
    report = json.loads(capsys.readouterr().out)
    assert report["files_with_issues"] == 1
    assert report["details"][0]["errors"]
    assert db.read_bytes() == before


@pytest.mark.parametrize("compressed", [True, False])
def test_jsonl_fix_preserves_filtered_records(tmp_path, compressed):
    data = tmp_path / ("experimental_training.jsonl.gz" if compressed else "experimental_training.jsonl")
    row = {
        "game_status": "completed",
        "board_type": "hex8",
        "num_players": 2,
        "winner": 2,
        "moves": [{"n": n} for n in range(10)],
        "initial_state": {"n": 0},
    }
    raw = (json.dumps(row) + "\n" + json.dumps({**row, "moves": []}) + "\n").encode()
    data.write_bytes(gzip.compress(raw) if compressed else raw)
    before = data.read_bytes()
    read = validator.validate_jsonl_file(str(data))
    assert (read.total_games, read.valid_games, read.invalid_games) == (2, 1, 1)
    stats = validator.validate_jsonl_file(str(data), fix=True)
    assert data.read_bytes() == before
    assert stats.errors and "read-only" in stats.errors[0]


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_skip_pending_archive_before_connecting(db, monkeypatch, suffix):
    Path(str(db) + suffix).touch()
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_kw: pytest.fail("opened live file"))
    stats = validator.validate_sqlite_db(str(db))
    assert stats.errors and not stats.entirely_unusable


def test_closed_wal_does_not_gain_sidecars(db):
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    stats = validator.validate_sqlite_db(str(db))
    assert stats.too_short == 1
    assert sorted(db.parent.iterdir()) == [db]


@pytest.mark.parametrize(
    "mode,valid",
    [
        ("no_rows", 0),
        ("snapshot", 1),
        ("missing_payload_column", 0),
        ("start_and_moves", 1),
        ("truncated", 0),
        ("duplicate", 0),
        ("gap", 0),
        ("blank", 0),
        ("missing_start", 0),
        ("empty_snapshot", 0),
    ],
)
def test_replay_evidence_must_belong_to_this_game(db, mode, valid):
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT INTO games VALUES ('long','completed','hex8',2,10,1)")
        if mode in ("snapshot", "empty_snapshot"):
            conn.execute("INSERT INTO game_state_snapshots VALUES ('long',?)", ("saved" if mode == "snapshot" else "",))
        elif mode != "no_rows":
            if mode != "missing_start":
                conn.execute("INSERT INTO game_initial_state VALUES ('long','saved')")
            conn.executemany(
                "INSERT INTO game_moves VALUES ('long',?,?)",
                [(i, "" if mode == "blank" else "{}") for i in range(1 if mode == "truncated" else 10)],
            )
            if mode in ("duplicate", "gap"):
                conn.execute(
                    "UPDATE game_moves SET move_number=? WHERE move_number=3", (8 if mode == "duplicate" else 11,)
                )
            if mode == "missing_payload_column":
                conn.execute("ALTER TABLE game_moves RENAME COLUMN move_json TO missing")
    stats = validator.validate_sqlite_db(str(db))
    assert not stats.errors
    assert stats.total_games == 2 and stats.too_short == 1
    assert stats.valid_games == valid
    assert stats.invalid_games == 2 - valid
    if not valid:
        assert stats.missing_moves or stats.missing_initial_state


def test_empty_scan_is_an_error(tmp_path, monkeypatch):
    assert cli(monkeypatch, tmp_path) != 0


def test_jsonl_partial_or_wrong_type_history_cannot_pass_on_declared_count(tmp_path):
    path = tmp_path / "experimental_partial.jsonl"
    record = {
        "status": "completed",
        "winner": 2,
        "boardType": "square8",
        "numPlayers": 2,
        "initialState": {"ply": 0},
        "totalMoves": 10,
        "moveHistory": [{"n": n} for n in range(10)],
    }
    rows = [
        {**record, "moveHistory": "not a list of moves"},
        {**record, "moveHistory": [{}]},
        {**record, "totalMoves": "10"},
        [],
        record,
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    stats = validator.validate_jsonl_file(str(path))
    assert not stats.errors
    assert (stats.total_games, stats.invalid_games, stats.valid_games) == (5, 4, 1)


def test_case_insensitive_child_cannot_supply_another_games_snapshot(db):
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("ALTER TABLE game_state_snapshots RENAME TO old_snapshots")
        conn.execute("CREATE TABLE game_state_snapshots(game_id TEXT COLLATE NOCASE, state_json TEXT)")
        conn.execute("INSERT INTO games VALUES ('SHORT','completed','hex8',2,10,1)")
        conn.execute("INSERT INTO game_state_snapshots VALUES ('short','snapshot-only')")
    stats = validator.validate_sqlite_db(str(db))
    assert (stats.invalid_games, stats.valid_games) == (2, 0)


def test_incomplete_gzip_is_an_error_even_with_valid_prefix(tmp_path, monkeypatch, capsys):
    path = tmp_path / "experimental_truncated.jsonl.gz"
    path.write_bytes(gzip.compress(b"{}\n")[:-4])
    before = path.read_bytes()
    assert cli(monkeypatch, path, "--json") == 1
    report = json.loads(capsys.readouterr().out)
    assert report["structural_only"] is True
    assert report["files_with_issues"] == 1 and report["entirely_unusable"] == 0
    assert report["details"][0]["errors"] and not report["files_deleted"]
    assert path.read_bytes() == before


def test_read_only_structural_scan_of_short_game(db, monkeypatch, capsys):
    before = db.read_bytes()
    assert cli(monkeypatch, db, "--verbose") == 1
    output = capsys.readouterr().out
    assert "STRUCTURAL CHECK ONLY" in output
    assert "NO CANDIDATES" in output and "Too short" in output
    assert db.read_bytes() == before


def test_find_data_files_non_recursive_skips_directories_and_sorts(tmp_path):
    (tmp_path / "subdir.db").mkdir()
    (tmp_path / "subdir.jsonl").mkdir()
    (tmp_path / "b.db").write_bytes(b"")
    (tmp_path / "a.db").write_bytes(b"")
    (tmp_path / "z.jsonl").write_text("")
    (tmp_path / "a.jsonl.gz").write_bytes(b"")

    dbs, jsonls = validator.find_data_files(str(tmp_path), recursive=False)
    assert [Path(p).name for p in dbs] == ["a.db", "b.db"]
    assert [Path(p).name for p in jsonls] == ["a.jsonl.gz", "z.jsonl"]


def test_explicit_unsupported_file_reports_error_instead_of_silent_skip(tmp_path, monkeypatch, capsys):
    valid_jsonl = tmp_path / "good.jsonl"
    row = {
        "game_status": "completed",
        "board_type": "hex8",
        "num_players": 2,
        "winner": 1,
        "moves": [{"n": n} for n in range(10)],
        "initial_state": {"n": 0},
    }
    valid_jsonl.write_text(json.dumps(row) + "\n")
    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("not training data\n")

    monkeypatch.setattr(sys, "argv", ["validator", str(valid_jsonl), str(unsupported), "--json"])
    assert validator.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert report["total_files"] == 2
    assert report["files_with_issues"] == 1
    bad_entry = next(d for d in report["details"] if d["path"] == str(unsupported))
    assert any("unsupported" in err.lower() for err in bad_entry["errors"])


def test_symlink_sidecar_next_to_alias_is_rejected(db, tmp_path):
    link_dir = tmp_path / "links"
    link_dir.mkdir()
    alias = link_dir / "alias.db"
    alias.symlink_to(db)
    Path(f"{alias}-wal").write_bytes(b"pending")

    stats = validator.validate_sqlite_db(str(alias))
    assert stats.errors and "sidecar" in stats.errors[0].lower()
