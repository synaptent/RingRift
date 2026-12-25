"""Setting up or upgrading a game database is one step: others see none of it, or all of it."""

from __future__ import annotations

import multiprocessing
import sqlite3
import threading
from contextlib import closing

import pytest

from app.db import game_replay
from app.db.game_replay import SCHEMA_SQL, SCHEMA_VERSION, GameReplayDB
from app.utils.retry import RetryConfig

ROUNDS = 20
QUICK_RETRY = RetryConfig(max_attempts=20, base_delay=0.01, max_delay=0.05, jitter=0)

OLD_TABLES = """
CREATE TABLE games (
    game_id TEXT PRIMARY KEY, board_type TEXT NOT NULL, num_players INTEGER NOT NULL, rng_seed INTEGER,
    created_at TEXT NOT NULL, completed_at TEXT, game_status TEXT NOT NULL, winner INTEGER, termination_reason TEXT,
    total_moves INTEGER NOT NULL, total_turns INTEGER NOT NULL, duration_ms INTEGER, source TEXT,
    schema_version INTEGER NOT NULL
);
CREATE TABLE game_moves (
    game_id TEXT NOT NULL, move_number INTEGER NOT NULL, turn_number INTEGER NOT NULL, player INTEGER NOT NULL,
    phase TEXT NOT NULL, move_type TEXT NOT NULL, move_json TEXT NOT NULL, timestamp TEXT, think_time_ms INTEGER,
    PRIMARY KEY (game_id, move_number)
);
INSERT INTO games (game_id, board_type, num_players, created_at, game_status, total_moves, total_turns, schema_version)
VALUES ('old game', 'square8', 2, '2025-01-01', 'active', 0, 0, 1);
"""
NO_VERSION = "CREATE TABLE schema_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);"


@pytest.fixture(autouse=True)
def quick_retry(monkeypatch):
    monkeypatch.setattr(game_replay, "DATABASE_LOCK_RETRY_CONFIG", QUICK_RETRY)


@pytest.fixture(params=["WAL", "DELETE"])
def journal_mode(request):
    return request.param


@pytest.fixture(params=["new", "old", "old, with an empty version table"])
def make_file(request):
    """Prepare a file that the next opening has to set up."""

    def make(path):
        if request.param != "new":
            with closing(sqlite3.connect(path)) as conn:
                conn.executescript(OLD_TABLES + (NO_VERSION if "empty" in request.param else ""))
        return path

    make.games = [] if request.param == "new" else ["old game"]
    return make


def _look(path):
    """Return the version, and the tables, indexes and triggers with their columns."""
    with closing(sqlite3.connect(path)) as conn:
        parts = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'")}
        columns = {(part, row[1]) for part in parts for row in conn.execute(f"PRAGMA table_info({part})")}
        version = None
        if "schema_metadata" in parts:
            version = conn.execute("SELECT value FROM schema_metadata WHERE key = 'schema_version'").fetchone()
        return version and int(version[0]), parts | columns


def _script(path):
    with closing(sqlite3.connect(path)) as conn:
        return sorted(conn.execute("SELECT type, name, sql FROM sqlite_master"), key=str)


def _games(path):
    with closing(sqlite3.connect(path)) as conn:
        return [row[0] for row in conn.execute("SELECT game_id FROM games")]


def _open_all(paths, journal_mode, start, errors):
    """Open each file at the same moment as the other thread or process does."""
    game_replay.DATABASE_LOCK_RETRY_CONFIG = QUICK_RETRY  # A new process has its own
    for path in paths:
        start.wait(60)
        try:
            GameReplayDB(str(path), journal_mode=journal_mode).close()
        except Exception as error:  # noqa: BLE001 - the test reports them all
            errors.put(f"{path.name}: {error!r}")


@pytest.mark.parametrize("kind", ["threads", "processes"])
def test_two_open_the_same_file_at_once(tmp_path, make_file, journal_mode, kind):
    context = multiprocessing.get_context("spawn")
    paths = [make_file(tmp_path / f"{number}.db") for number in range(ROUNDS)]
    errors = context.Queue()
    worker, start = (
        (threading.Thread, threading.Barrier(2)) if kind == "threads" else (context.Process, context.Barrier(2)))
    workers = [worker(target=_open_all, args=(paths, journal_mode, start, errors)) for _ in range(2)]
    for one in workers:
        one.start()
    for one in workers:
        one.join(120)

    found = []
    while not errors.empty():
        found.append(errors.get())
    assert found == []
    for path in paths:
        assert _look(path)[0] == SCHEMA_VERSION
        assert _games(path) == make_file.games


def test_others_see_nothing_before_all_is_done(tmp_path, make_file, journal_mode, monkeypatch):
    path = make_file(tmp_path / "games.db")
    before = _look(path)
    seen = []
    set_version = GameReplayDB._set_schema_version

    def look_first(self, conn, version):
        set_version(self, conn, version)
        seen.append(_look(path))

    monkeypatch.setattr(GameReplayDB, "_set_schema_version", look_first)
    GameReplayDB(str(path), journal_mode=journal_mode).close()

    assert seen
    assert all(one == before for one in seen)
    assert _look(path)[0] == SCHEMA_VERSION


def test_a_setup_that_fails_leaves_the_file_as_it_was(tmp_path, make_file, journal_mode, monkeypatch):
    path = make_file(tmp_path / "games.db")
    before = _look(path)
    set_version = GameReplayDB._set_schema_version

    def fail_at_the_end(self, conn, version):
        set_version(self, conn, version)
        if version == SCHEMA_VERSION:
            raise OSError("made up")

    with monkeypatch.context() as patch:
        patch.setattr(GameReplayDB, "_set_schema_version", fail_at_the_end)
        with pytest.raises(OSError, match="made up"):
            GameReplayDB(str(path), journal_mode=journal_mode)
    assert _look(path) == before

    GameReplayDB(str(path), journal_mode=journal_mode).close()
    assert _look(path)[0] == SCHEMA_VERSION
    assert _games(path) == make_file.games


def test_an_upgrade_that_sqlite_undoes_by_itself_is_an_error(tmp_path, monkeypatch):
    """As after a full disk. Some steps only log their errors, and the version must not be raised then."""
    path = tmp_path / "games.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(OLD_TABLES)
    before = _look(path)
    upgrade = GameReplayDB._migrate_v14_to_v15

    def undone(self, conn):
        conn.execute("ROLLBACK")
        upgrade(self, conn)

    with monkeypatch.context() as patch:
        patch.setattr(GameReplayDB, "_migrate_v14_to_v15", undone)
        with pytest.raises(sqlite3.OperationalError, match="undid the change to schema version 15"):
            GameReplayDB(str(path))
    assert _look(path)[0] == before[0]
    assert _games(path) == ["old game"]

    GameReplayDB(str(path)).close()
    assert _look(path)[0] == SCHEMA_VERSION


def test_a_new_database_has_everything_in_the_script(tmp_path):
    GameReplayDB(str(tmp_path / "games.db")).close()
    with closing(sqlite3.connect(tmp_path / "script.db")) as conn:
        conn.executescript(SCHEMA_SQL)

    assert _script(tmp_path / "games.db") == _script(tmp_path / "script.db")


def test_opening_a_finished_database_waits_for_nobody(tmp_path, monkeypatch):
    path = tmp_path / "games.db"
    GameReplayDB(str(path)).close()
    monkeypatch.setattr(game_replay, "SQLITE_BUSY_TIMEOUT_MS", 50)

    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        GameReplayDB(str(path)).close()


def test_a_newer_database_is_refused_and_not_changed(tmp_path):
    path = tmp_path / "games.db"
    GameReplayDB(str(path)).close()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE schema_metadata SET value = ?", (SCHEMA_VERSION + 1,))
    before = _look(path)

    with pytest.raises(ValueError, match="newer than"):
        GameReplayDB(str(path))

    assert _look(path) == before
