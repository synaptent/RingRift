"""Setting up a canonical database is one step: others see none of it, or all of it."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from app.coordination import canonical_schema
from app.coordination.canonical_schema import ensure_canonical_schema
from app.db.game_replay import GameReplayDB

OLD_TABLES = """
CREATE TABLE games (
    game_id TEXT PRIMARY KEY, board_type TEXT NOT NULL, num_players INTEGER NOT NULL, created_at TEXT NOT NULL,
    game_status TEXT NOT NULL, total_moves INTEGER NOT NULL, total_turns INTEGER NOT NULL,
    schema_version INTEGER NOT NULL
);
INSERT INTO games VALUES ('old game', 'square8', 2, '2025-01-01', 'active', 0, 0, 1);
"""


@pytest.fixture(params=["new", "old"])
def canonical(request, tmp_path):
    path = tmp_path / "canonical_square8_2p.db"
    if request.param == "old":
        with closing(sqlite3.connect(path)) as conn:
            conn.executescript(OLD_TABLES)
    return path


def _look(path):
    """Return the tables and indexes with their columns, and the games."""
    with closing(sqlite3.connect(path)) as conn:
        parts = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'")}
        columns = {(part, row[1]) for part in parts for row in conn.execute(f"PRAGMA table_info({part})")}
        games = [row[0] for row in conn.execute("SELECT game_id FROM games")] if "games" in parts else []
        return parts | columns, games


def _in_the_middle(monkeypatch, action):
    """Do something when the tables are made, but not all of their columns."""
    stored_columns = canonical_schema._stored_columns
    calls = []

    def act():
        calls.append(1)
        action()
        return stored_columns()

    monkeypatch.setattr(canonical_schema, "_stored_columns", act)
    return calls


def test_others_see_nothing_before_all_is_done(monkeypatch, canonical):
    before = _look(canonical)
    seen = []
    calls = _in_the_middle(monkeypatch, lambda: seen.append(_look(canonical)))

    ensure_canonical_schema(canonical)

    assert calls
    assert all(one == before for one in seen)
    after, games = _look(canonical)
    assert {("games", "consolidated_at"), ("game_moves", "move_json"), "replay_checks", "idx_moves_game_id"} <= after
    assert games == before[1]


def test_a_setup_that_fails_leaves_the_file_as_it_was(monkeypatch, canonical):
    before = _look(canonical)
    columns = canonical_schema._stored_columns()

    with monkeypatch.context() as patch:
        patch.setattr(canonical_schema, "_stored_columns", lambda: [*columns, ("no_such_table", "a TEXT")])
        with pytest.raises(sqlite3.OperationalError, match="no_such_table"):
            ensure_canonical_schema(canonical)
    assert _look(canonical) == before

    ensure_canonical_schema(canonical)
    GameReplayDB(str(canonical)).close()
    assert _look(canonical)[1] == before[1]


def test_other_tables_may_have_any_name(canonical):
    with closing(sqlite3.connect(canonical)) as conn, conn:
        conn.execute("""CREATE TABLE "made-up ""name" (a TEXT)""")
        conn.execute("""CREATE INDEX "made-up index" ON "made-up ""name" (a)""")
    for _ in range(2):
        ensure_canonical_schema(canonical)
    with closing(sqlite3.connect(canonical)) as conn:
        assert canonical_schema._columns(conn, 'made-up "name') == {"a"}
        assert "consolidated_at" in canonical_schema._columns(conn, "games")


def test_a_lock_is_not_taken_for_a_column_that_exists(monkeypatch, canonical):
    monkeypatch.setattr(canonical_schema, "SQLITE_TIMEOUT", 0.05)
    with closing(sqlite3.connect(canonical, isolation_level=None)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            ensure_canonical_schema(canonical)


def test_a_finished_database_is_not_changed_and_waits_for_nobody(monkeypatch, canonical):
    ensure_canonical_schema(canonical)
    monkeypatch.setattr(canonical_schema, "SQLITE_TIMEOUT", 0.05)
    before = _look(canonical)
    with closing(sqlite3.connect(canonical, isolation_level=None)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        ensure_canonical_schema(canonical)
    assert _look(canonical) == before
