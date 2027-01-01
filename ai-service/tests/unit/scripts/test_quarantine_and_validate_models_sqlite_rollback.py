"""Tests for atomic SQLite rollback in quarantine_bad_games and validate_models."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scripts import quarantine_bad_games, validate_models


class _SpyConnection:
    """Wrapper around sqlite3.Connection recording rollback/commit/close calls."""

    def __init__(self, inner: sqlite3.Connection, *, fail_on_sql_substring: str | None = None) -> None:
        self._inner = inner
        self._fail_on_sql_substring = fail_on_sql_substring
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def __enter__(self) -> _SpyConnection:
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.commits += 1
        else:
            self.rollbacks += 1
        return self._inner.__exit__(exc_type, exc_val, exc_tb)

    def execute(self, sql: str, *args, **kwargs):
        if self._fail_on_sql_substring and self._fail_on_sql_substring in sql:
            raise sqlite3.OperationalError("simulated write failure")
        return self._inner.execute(sql, *args, **kwargs)

    def cursor(self, *args, **kwargs):
        cur = self._inner.cursor(*args, **kwargs)
        if not self._fail_on_sql_substring:
            return cur
        needle = self._fail_on_sql_substring

        class _SpyCursor:
            def execute(self, sql: str, *a, **kw):
                if needle in sql:
                    raise sqlite3.OperationalError("simulated write failure")
                return cur.execute(sql, *a, **kw)

            def __getattr__(self, name: str):
                return getattr(cur, name)

        return _SpyCursor()

    def commit(self) -> None:
        self.commits += 1
        self._inner.commit()

    def rollback(self) -> None:
        self.rollbacks += 1
        self._inner.rollback()

    def close(self) -> None:
        self.closed = True
        self._inner.close()

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value) -> None:
        if name in {"_inner", "_fail_on_sql_substring", "commits", "rollbacks", "closed"}:
            super().__setattr__(name, value)
        else:
            setattr(self._inner, name, value)


def _create_games_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                winner INTEGER,
                termination_reason TEXT,
                total_moves INTEGER,
                excluded_from_training INTEGER DEFAULT 0
            )
            """
        )
        conn.executemany(
            "INSERT INTO games VALUES (?, ?, ?, ?, ?)",
            [
                ("bad-1", None, "aborted", 2, 0),
                ("good-1", 1, "ring_elimination_completed", 30, 1),
            ],
        )
        conn.commit()
    finally:
        conn.close()


def test_quarantine_and_unquarantine_roll_back_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """quarantine_games and unquarantine_valid_games must roll back via `with conn:` on error."""
    db_path = tmp_path / "games.db"
    _create_games_db(db_path)

    real_connect = quarantine_bad_games.sqlite3.connect
    spies: list[_SpyConnection] = []

    def _spy_connect(*args, **kwargs):
        spy = _SpyConnection(real_connect(*args, **kwargs), fail_on_sql_substring="UPDATE games")
        spies.append(spy)
        return spy

    monkeypatch.setattr(quarantine_bad_games, "get_problematic_games", lambda _c: {"short": ["bad-1"]})
    monkeypatch.setattr(quarantine_bad_games.sqlite3, "connect", _spy_connect)

    q_stats = quarantine_bad_games.quarantine_games(db_path, dry_run=False)
    uq_stats = quarantine_bad_games.unquarantine_valid_games(db_path, dry_run=False)

    assert q_stats["errors"]
    assert uq_stats["errors"]
    assert len(spies) == 2
    assert all(s.rollbacks == 1 and s.closed for s in spies)


def test_validate_models_update_elo_database_rolls_back_partial_deletes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """update_elo_database must roll back elo_ratings/match_history deletes if rating_history delete fails."""
    db_path = tmp_path / "elo.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE elo_ratings (participant_id TEXT PRIMARY KEY)")
        conn.execute("CREATE TABLE match_history (model_a_id TEXT, model_b_id TEXT)")
        conn.execute("CREATE TABLE rating_history (participant_id TEXT)")
        conn.execute("INSERT INTO elo_ratings VALUES ('bad_model')")
        conn.execute("INSERT INTO match_history VALUES ('bad_model', 'other')")
        conn.execute("INSERT INTO rating_history VALUES ('bad_model')")
        conn.commit()
    finally:
        conn.close()

    real_connect = validate_models.sqlite3.connect
    spies: list[_SpyConnection] = []

    def _spy_connect(*args, **kwargs):
        spy = _SpyConnection(
            real_connect(*args, **kwargs),
            fail_on_sql_substring="DELETE FROM rating_history",
        )
        spies.append(spy)
        return spy

    monkeypatch.setattr(validate_models.sqlite3, "connect", _spy_connect)

    with pytest.raises(sqlite3.OperationalError, match="simulated write failure"):
        validate_models.update_elo_database(db_path, [Path("bad_model.pth")], dry_run=False)

    assert len(spies) == 1
    assert spies[0].rollbacks == 1
    assert spies[0].closed

    check = real_connect(str(db_path))
    try:
        assert check.execute("SELECT COUNT(*) FROM elo_ratings").fetchone()[0] == 1
        assert check.execute("SELECT COUNT(*) FROM match_history").fetchone()[0] == 1
    finally:
        check.close()
