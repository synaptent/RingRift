"""Exercise the local cluster helpers only, on new disposable SQLite files."""

import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import pytest

from scripts import cluster_cleanup_orphan_games as cleanup


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    targets = tuple((tmp_path / name).resolve() for name in ("experimental ?# short.db", "experimental bad.db"))
    allowed = set()
    for target in targets:
        assert target.parent == tmp_path.resolve() and not target.exists()
        allowed.update((str(target), target.as_uri() + "?mode=ro", target.as_uri() + "?mode=rw"))
    connect = sqlite3.connect

    def guarded(path, *args, **kwargs):
        assert str(path) in allowed
        return connect(path, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("No subprocesses or discovery in local cleanup tests")

    monkeypatch.setattr(sqlite3, "connect", guarded)
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(cleanup, "find_local_databases", forbidden)
    return targets


def archive(db: Path) -> None:
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""
            CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER,
                total_moves INTEGER, created_at TEXT, game_status TEXT, moves TEXT, moves_json TEXT);
            CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_json TEXT);
            CREATE TABLE game_players (game_id TEXT);
            CREATE TABLE game_initial_state (game_id TEXT);
            CREATE TABLE game_history_entries (game_id TEXT);
            CREATE TABLE game_state_snapshots (game_id TEXT);
            INSERT INTO games VALUES ('item','hex8',2,6,'now','completed',NULL,NULL);
            INSERT INTO game_players VALUES ('item');
            INSERT INTO game_initial_state VALUES ('item');
        """)


def dump(db: Path) -> list[str]:
    with closing(sqlite3.connect(db)) as conn:
        return list(conn.iterdump())


def add_moves(db: Path, n: int) -> None:
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executemany("INSERT INTO game_moves VALUES ('item', ?, '{}')", [(i,) for i in range(n)])


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_short_recorded_games_survive(files, n):
    db, _ = files
    archive(db)
    add_moves(db, n)
    before = dump(db)
    result = cleanup.cleanup_database(db, dry_run=False)
    assert dump(db) == before
    assert result == (0, 1)
    assert cleanup.count_orphan_games(db) == (0, 1)


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE games SET game_status='active'",
        "UPDATE games SET game_status='paused'",
        "UPDATE games SET game_status='abandoned'",
        "UPDATE games SET total_moves=0",
        "UPDATE games SET moves='[{}]'",
        "UPDATE games SET moves_json='[{}]'",
        "INSERT INTO game_history_entries VALUES ('item')",
        "INSERT INTO game_state_snapshots VALUES ('item')",
    ],
)
def test_execution_protects_other_evidence_and_uncertain_cases(files, sql):
    db, _ = files
    archive(db)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(sql)
    before = dump(db)
    preview = cleanup.count_orphan_games(db)
    actual = cleanup.cleanup_database(db, dry_run=False)
    assert dump(db) == before
    assert preview == (0, 1)
    assert actual == (0, 1)


def test_only_completed_orphan_and_its_setup_removed(files, monkeypatch):
    db, _ = files
    archive(db)
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""
            INSERT INTO games VALUES ('live','hex8',2,3,'now','active',NULL,NULL);
            INSERT INTO game_players VALUES ('live');
            INSERT INTO game_initial_state VALUES ('live');
        """)
    monkeypatch.setattr(cleanup, "find_local_databases", lambda _: [db])
    before = db.read_bytes()
    counted = cleanup.count_orphan_games(db)
    predicted = cleanup.cleanup_database(db)
    preview = cleanup.cleanup_local(db.parent)
    assert db.read_bytes() == before
    applied = cleanup.cleanup_local(db.parent, dry_run=False)
    with closing(sqlite3.connect(db)) as conn:
        for table in ("games", "game_players", "game_initial_state"):
            assert conn.execute(f"SELECT game_id FROM {table}").fetchall() == [("live",)]
    assert counted == (1, 2)
    assert predicted == (0, 1)
    for stats in (preview, applied):
        assert not stats.errors
        assert stats.databases_processed == stats.orphans_found == stats.games_preserved == 1
    assert preview.orphans_removed == 0
    assert applied.orphans_removed == 1
    assert cleanup.cleanup_database(db, dry_run=False) == (0, 1)


@pytest.mark.parametrize("fault", ["missing", "no_moves", "unknown"])
@pytest.mark.parametrize("operation", ["count", "preview", "apply"])
def test_unsupported_databases_are_visible_and_untouched(files, fault, operation):
    _, db = files
    if fault != "missing":
        archive(db)
        with closing(sqlite3.connect(db)) as conn:
            conn.execute(
                "DROP TABLE game_moves" if fault == "no_moves" else "ALTER TABLE game_moves DROP COLUMN move_json"
            )
    before = db.read_bytes() if db.exists() else None
    try:
        with pytest.raises(sqlite3.DatabaseError) as error:
            if operation == "count":
                cleanup.count_orphan_games(db)
            else:
                cleanup.cleanup_database(db, dry_run=operation == "preview")
        assert str(db) in str(error.value)
    finally:
        assert (db.read_bytes() if db.exists() else None) == before


def test_local_skips_bad_file_and_reports_one_good_result(files, monkeypatch):
    good, bad = files
    archive(good)
    bad.write_bytes(b"not sqlite")
    monkeypatch.setattr(cleanup, "find_local_databases", lambda _: [bad, good])
    stats = cleanup.cleanup_local(good.parent, dry_run=False)
    assert len(stats.errors) == 1 and str(bad) in stats.errors[0]
    assert bad.read_bytes() == b"not sqlite"
    assert stats.databases_processed == stats.orphans_found == stats.orphans_removed == 1
    assert stats.games_preserved == 0
    assert cleanup.count_orphan_games(good) == (0, 0)


def test_denied_setup_delete_rolls_back_and_reports_failure(files, monkeypatch):
    db, _ = files
    archive(db)
    before = dump(db)
    connect = sqlite3.connect

    def guarded(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_authorizer(
            lambda action, name, *_: sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_DELETE and name == "game_players"
            else sqlite3.SQLITE_OK
        )
        return conn

    monkeypatch.setattr(sqlite3, "connect", guarded)
    monkeypatch.setattr(cleanup, "find_local_databases", lambda _: [db])
    stats = cleanup.cleanup_local(db.parent, dry_run=False)
    assert dump(db) == before
    assert len(stats.errors) == 1 and str(db) in stats.errors[0]
    assert stats.orphans_removed == stats.databases_processed == 0


def test_late_move_protects_preview_candidate(files):
    db, _ = files
    archive(db)
    assert cleanup.count_orphan_games(db) == (1, 1)
    add_moves(db, 1)
    before = dump(db)
    result = cleanup.cleanup_database(db, dry_run=False)
    assert dump(db) == before
    assert result == (0, 1)


def test_snapshot_total_before_and_after_cleanup(files):
    db, _ = files
    archive(db)
    assert cleanup.cleanup_orphan_games(db).total_games == 1
    assert cleanup.cleanup_database(db, dry_run=False) == (1, 0)
    assert cleanup.cleanup_orphan_games(db).total_games == 0


def test_unknown_layout_has_no_usable_total(files):
    db, _ = files
    archive(db)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("ALTER TABLE games RENAME COLUMN game_status TO status")
    before = dump(db)
    result = cleanup.cleanup_orphan_games(db, dry_run=False)
    assert result.error and result.total_games is None
    assert dump(db) == before
