"""A game database that is locked or full: the caller gets the true error, and nothing half-written stays.

All databases here are small real files, and a second connection holds the lock.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from app.db import game_replay
from app.db.game_replay import GameReplayDB
from app.errors import DiskSpaceError
from app.utils import disk_utils
from app.utils.retry import RetryConfig

INSERT = "INSERT INTO schema_metadata (key, value) VALUES (?, ?)"


@pytest.fixture(autouse=True)
def short_waits(monkeypatch):
    monkeypatch.setattr(game_replay, "SQLITE_TIMEOUT", 0.05)
    monkeypatch.setattr(game_replay, "SQLITE_BUSY_TIMEOUT_MS", 50)
    monkeypatch.setattr(game_replay, "DATABASE_LOCK_RETRY_CONFIG", RetryConfig(max_attempts=3, base_delay=0.001, jitter=0))


@pytest.fixture(params=["WAL", "DELETE"])
def db(request, tmp_path):
    with GameReplayDB(str(tmp_path / "games.db"), journal_mode=request.param) as database:
        yield database


@pytest.fixture
def other(db):
    """A second connection to the same file."""
    with closing(sqlite3.connect(db._db_path, isolation_level=None)) as connection:
        yield connection


def _stored(other):
    return [row[0] for row in other.execute("SELECT key FROM schema_metadata WHERE key LIKE 'test%'")]


def test_a_lock_during_writing_reaches_the_caller(db, other):
    other.execute("BEGIN IMMEDIATE")
    rounds = []

    with pytest.raises(sqlite3.OperationalError, match="database is locked"), db._get_conn() as conn:
        rounds.append(1)
        conn.execute(INSERT, ("test", "1"))

    other.execute("ROLLBACK")
    assert rounds == [1]
    assert _stored(other) == []


@pytest.mark.parametrize("db", ["DELETE"], indirect=True)
def test_a_lock_at_the_commit_reaches_the_caller(db, other):
    # Without WAL, a reader doesn't stop the writing, only the commit
    other.execute("BEGIN")
    assert _stored(other) == []
    written = []

    with pytest.raises(sqlite3.OperationalError, match="database is locked"), db._get_conn() as conn:
        conn.execute(INSERT, ("test", "1"))
        written.append(1)

    other.execute("ROLLBACK")
    assert written == [1]
    assert _stored(other) == []


def test_the_caller_can_repeat_its_whole_write(db, other):
    def write():
        with db._get_conn() as conn:
            conn.execute(INSERT, ("test 1", "1"))
            conn.execute(INSERT, ("test 2", "2"))

    other.execute("BEGIN IMMEDIATE")
    with pytest.raises(sqlite3.OperationalError):
        write()
    other.execute("ROLLBACK")

    write()

    assert _stored(other) == ["test 1", "test 2"]


def test_a_full_disk_is_reported_as_one(db, other, monkeypatch):
    monkeypatch.setattr(game_replay, "handle_enospc_error", lambda *args, **details: disk_utils.handle_enospc_error(
        *args, **details, emit_event=False))

    with pytest.raises(DiskSpaceError) as raised, db._get_conn() as conn:
        conn.execute(INSERT, ("test", "1"))
        conn.execute("PRAGMA max_page_count = 1")  # No page more than the file has now
        conn.execute(INSERT, ("test, large", "x" * 1_000_000))

    assert "full" in str(raised.value.__cause__)
    assert _stored(other) == []


def test_another_error_in_the_block_undoes_what_was_written(db, other):
    with pytest.raises(ValueError, match="made up"), db._get_conn() as conn:
        conn.execute(INSERT, ("test", "1"))
        raise ValueError("made up")

    assert _stored(other) == []


@pytest.fixture
def opened(monkeypatch):
    """The connections the database opens."""
    connections = []
    connect = sqlite3.connect

    def remember(*args, **details):
        connections.append(connect(*args, **details))
        return connections[-1]

    monkeypatch.setattr(game_replay.sqlite3, "connect", remember)
    return connections


def _lock_against_connecting(db, other):
    """Changing the journal mode needs the whole file, so connecting has to wait for this lock."""
    other.execute(f"PRAGMA journal_mode = {'DELETE' if db._journal_mode == 'WAL' else 'WAL'}")
    other.execute("BEGIN IMMEDIATE")
    other.execute(INSERT, ("other", "1"))


def _closed(connection):
    try:
        connection.execute("SELECT 1")
    except sqlite3.ProgrammingError:
        return True
    return False


def test_connecting_is_tried_again(db, other, opened, monkeypatch):
    _lock_against_connecting(db, other)
    # The second try follows at once, the third after a pause. Closing gives up the lock;
    # leaving WAL also needs the file for itself.
    monkeypatch.setattr("time.sleep", lambda seconds: other.close())
    rounds = []

    with db._get_conn() as conn:
        rounds.append(1)
        conn.execute(INSERT, ("test", "1"))

    assert rounds == [1]
    assert len(opened) == 3
    assert all(_closed(connection) for connection in opened)
    with db._get_conn() as conn:
        assert _stored(conn) == ["test"]


def test_connecting_is_given_up_after_the_last_try(db, other, opened):
    _lock_against_connecting(db, other)

    with pytest.raises(sqlite3.OperationalError, match="database is locked"), db._get_conn():
        pytest.fail("there is no connection")

    other.execute("ROLLBACK")
    assert len(opened) == 3
    assert all(_closed(connection) for connection in opened)


def test_another_connect_error_is_not_tried_again(db, opened):
    db._db_path = db._db_path.with_name("text.db")
    db._db_path.write_text("not a database " * 100)

    with pytest.raises(sqlite3.DatabaseError, match="not a database"), db._get_conn():
        pytest.fail("there is no connection")

    assert len(opened) == 1
    assert _closed(opened[0])
    db._closed = True  # Nothing to tidy up in this file
