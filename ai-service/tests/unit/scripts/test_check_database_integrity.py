"""Exercise the integrity checker as a CLI with synthetic SQLite files."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from scripts import check_database_integrity as checker


def replay(path):
    path.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE games(game_id TEXT);
            CREATE TABLE game_moves(game_id TEXT, move_number INTEGER, move_type TEXT, move_json TEXT);
            INSERT INTO games VALUES ('one');
            INSERT INTO game_moves VALUES ('one', 0, 'place_ring', '{"to":{"x":1,"y":2}}');
        """)
    return path


def run(root, *inputs, expected=0):
    proc = subprocess.run(
        [sys.executable, checker.__file__, "--json", *map(str, inputs)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == expected, proc.stderr
    return json.loads(proc.stdout)


@pytest.mark.parametrize("absolute", [True, False])
@pytest.mark.parametrize("pattern", ["*.db", "**/*.db"])
def test_globs_keep_hidden_and_nested_matches(tmp_path, absolute, pattern):
    first = replay(tmp_path / ".first.db")
    second = replay(tmp_path / "inner" / "second.db")
    report = run(tmp_path, tmp_path / pattern if absolute else pattern)
    expected = [first, second] if "**" in pattern else [first]
    assert {row["path"] for row in report["databases"]} == {
        str(p if absolute else p.relative_to(tmp_path)) for p in expected
    }
    assert report["summary"] == {
        "total_databases": len(expected),
        "clean": len(expected),
        "with_issues": 0,
        "total_issues": 0,
    }


@pytest.mark.parametrize(
    "inputs", [["absent*.db"], ["good.db", "absent*.db"], ["absent*.db", "good.db"], ["absent.db"]]
)
def test_a_missing_input_cannot_be_hidden_by_a_clean_database(tmp_path, inputs):
    replay(tmp_path / "good.db")
    report = run(tmp_path, *inputs, expected=1)
    assert [row["path"] for row in report["databases"]] == inputs
    assert report["summary"]["with_issues"] == 1
    assert report["summary"]["clean"] == len(inputs) - 1
    assert list(tmp_path.iterdir()) == [tmp_path / "good.db"]


@pytest.mark.parametrize("name", ["copy?.db", "copy[1].db", "copy #1%20.db"])
def test_existing_literal_path_takes_precedence(tmp_path, name):
    replay(tmp_path / name)
    (tmp_path / "copy1.db").write_bytes(b"other")
    report = run(tmp_path, name)
    assert report["databases"] == [{"path": name, "games": 1, "moves": 1, "issues": []}]


@pytest.mark.parametrize("directory", [True, False])
def test_an_unreadable_match_does_not_stop_the_report(tmp_path, directory):
    replay(tmp_path / "a.db")
    replay(tmp_path / "c.db")
    bad = tmp_path / "b.db"
    if directory:
        bad.mkdir()
    else:
        bad.write_bytes(b"not a database" * 100)
    report = run(tmp_path, "a.db", "b.db", "c.db", expected=1)
    assert report["summary"]["clean"] == 2
    first, broken, last = report["databases"]
    assert first["path"] == "a.db" and last["path"] == "c.db"
    assert broken["issues"][0]["type"] == "check_failed"


@pytest.mark.parametrize("name", ["copy?.db", "copy[1].db"])
def test_missing_literal_is_not_replaced_by_another_database(tmp_path, name):
    replay(tmp_path / "copy1.db")
    report = run(tmp_path, name, expected=1)
    assert report["databases"][0]["issues"][0]["type"] == "file_not_found"


def test_file_removed_before_open_is_not_recreated(tmp_path, monkeypatch):
    path = replay(tmp_path / "example #1?.db")
    connect = sqlite3.connect

    def move_then_open(*args, **kwargs):
        path.rename(tmp_path / "saved.db")
        return connect(*args, **kwargs)

    monkeypatch.setattr(checker.sqlite3, "connect", move_then_open)
    report = checker.check_database_integrity(str(path))
    assert not path.exists()
    assert report.issues[0].issue_type == "check_failed"


def test_literal_star_does_not_hide_corrupt_siblings(tmp_path):
    # Exercise the same two-file scan on Windows, where '*' is not a legal filename.
    clean = "a.db" if os.name == "nt" else "*.db"
    replay(tmp_path / clean)
    (tmp_path / "bad.db").write_bytes(b"not a database" * 100)
    report = run(tmp_path, "*.db", expected=1)
    assert [item["path"] for item in report["databases"]] == [clean, "bad.db"]
    assert report["summary"]["clean"] == report["summary"]["with_issues"] == 1


@pytest.mark.parametrize("named", ["good.db", "missing.db"])
def test_all_and_named_inputs_cannot_mask_each_other(tmp_path, named):
    if named == "missing.db":
        (tmp_path / "data").mkdir()
        replay(tmp_path / "data" / "games" / "good.db")
    else:
        replay(tmp_path / named)
    result = subprocess.run(
        [sys.executable, checker.__file__, "--all", named],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 2
    assert "--all" in result.stderr and "databases" in result.stderr


def test_stat_failure_is_reported(tmp_path, monkeypatch):
    def inaccessible(_path):
        raise PermissionError("permission denied")

    with monkeypatch.context() as patch:
        patch.setattr(checker.Path, "stat", inaccessible)
        report = checker.check_database_integrity(str(tmp_path / "blocked.db"))
    assert report.issues[0].issue_type == "check_failed"


def test_python310_cantopen_fallback_without_sqlite_errorcode(tmp_path, monkeypatch):
    """Closed WAL fallback must work on Python 3.10 where sqlite3.SQLITE_CANTOPEN and sqlite_errorcode are absent."""
    db_path = replay(tmp_path / "wal_py310.db")
    real_connect = sqlite3.connect
    calls = []

    def fake_connect(database, *args, **kwargs):
        calls.append(database)
        if isinstance(database, str) and database.endswith("?mode=ro"):
            conn = real_connect(database, *args, **kwargs)

            class _FakeRoConn:
                def execute(self, _sql):
                    raise sqlite3.OperationalError("unable to open database file")

                def close(self):
                    conn.close()

            return _FakeRoConn()
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(checker.sqlite3, "connect", fake_connect)
    monkeypatch.delattr(checker.sqlite3, "SQLITE_CANTOPEN", raising=False)

    report = checker.check_database_integrity(str(db_path))
    assert report.is_clean is True, report.issues
    assert report.total_games == 1
    assert any(u.endswith("?mode=rw") for u in calls)


def test_symlink_target_wal_prevents_rw_fallback(tmp_path, monkeypatch):
    """A -wal sidecar beside a symlink's resolved target must block the mode=rw fallback."""
    target_dir = tmp_path / "target"
    link_dir = tmp_path / "link"
    target_dir.mkdir()
    link_dir.mkdir()

    real_db = replay(target_dir / "real.db")
    (target_dir / "real.db-wal").write_bytes(b"pending-target-wal")
    alias = link_dir / "alias.db"
    alias.symlink_to(real_db)

    opened_rw = False
    real_connect = sqlite3.connect

    def fake_connect(database, *args, **kwargs):
        nonlocal opened_rw
        if isinstance(database, str) and database.endswith("?mode=rw"):
            opened_rw = True
        if isinstance(database, str) and database.endswith("?mode=ro"):
            conn = real_connect(database, *args, **kwargs)

            class _FakeRoConn:
                def execute(self, _sql):
                    err = sqlite3.OperationalError("unable to open database file")
                    if hasattr(sqlite3, "SQLITE_CANTOPEN"):
                        err.sqlite_errorcode = sqlite3.SQLITE_CANTOPEN
                    raise err

                def close(self):
                    conn.close()

            return _FakeRoConn()
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(checker.sqlite3, "connect", fake_connect)
    report = checker.check_database_integrity(str(alias))
    assert not report.is_clean
    assert report.issues[0].issue_type == "check_failed"
    assert opened_rw is False


def test_find_all_databases_and_globs_skip_db_directories_but_keep_broken_symlinks(tmp_path):
    """Discovery and globs skip *.db directories while preserving broken symlinks for loud failure."""
    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)
    good = replay(games_dir / "good.db")
    (games_dir / "folder.db").mkdir()
    broken = games_dir / "broken.db"
    broken.symlink_to(games_dir / "missing_target.db")

    found = checker.find_all_databases(str(games_dir))
    assert found == sorted([str(good), str(broken)])

    # Glob in CLI skips directory and reports only good.db as clean
    (tmp_path / "dir.db").mkdir()
    replay(tmp_path / "ok.db")
    report = run(tmp_path, "*.db", expected=0)
    assert [row["path"] for row in report["databases"]] == ["ok.db"]


def test_all_json_emits_valid_json_when_no_databases_found(tmp_path):
    """--all --json must emit valid JSON on stdout even when no databases exist."""
    report = run(tmp_path, "--all", expected=1)
    assert report == {
        "databases": [],
        "summary": {
            "total_databases": 0,
            "clean": 0,
            "with_issues": 0,
            "total_issues": 0,
        },
    }
