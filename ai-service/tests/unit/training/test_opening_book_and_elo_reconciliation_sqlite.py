"""Tests for read-only SQLite loading and rollback transactions in opening_book and elo_reconciliation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.training import elo_reconciliation, opening_book


class _SpyConnection:
    """Wrapper around a real sqlite3.Connection that records rollback/commit/close calls."""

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


def test_opening_book_load_from_db_succeeds_in_readonly_dir_and_protects_wal(
    tmp_path: Path,
) -> None:
    """OpeningBook._load_from_db must use open_readonly_sqlite (works in read-only dir & protects -wal)."""
    ro_dir = tmp_path / "ro_book"
    ro_dir.mkdir()
    book = opening_book.OpeningBook("square8", 2, book_dir=ro_dir)
    book.add_openings(
        [
            opening_book.Opening(
                opening_id="op1",
                board_type="square8",
                num_players=2,
                moves=[{"type": "place_ring"}],
                move_count=1,
            )
        ]
    )

    book.db_path.chmod(0o444)
    ro_dir.chmod(0o555)
    try:
        book.openings = []
        book._load_from_db()
        assert [o.opening_id for o in book.openings] == ["op1"]
    finally:
        ro_dir.chmod(0o755)
        book.db_path.chmod(0o644)

    # Empty DB beside a -wal file must raise OperationalError without deleting the -wal file
    wal_dir = tmp_path / "wal_guard"
    wal_dir.mkdir()
    book2 = opening_book.OpeningBook("square8", 2, book_dir=wal_dir)
    book2.db_path.write_bytes(b"")
    wal_path = Path(f"{book2.db_path}-wal")
    wal_path.write_bytes(b"UNCHECKPOINTED_WAL")
    with pytest.raises(sqlite3.OperationalError):
        book2._load_from_db()
    assert wal_path.exists()
    assert wal_path.read_bytes() == b"UNCHECKPOINTED_WAL"


def test_opening_book_update_methods_roll_back_and_close_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpeningBook write methods must roll back via `with conn:` and close on write error."""
    book = opening_book.OpeningBook("square8", 2, book_dir=tmp_path)
    book.add_openings(
        [
            opening_book.Opening(
                opening_id="op1",
                board_type="square8",
                num_players=2,
                moves=[{"type": "place_ring"}],
                move_count=1,
            )
        ]
    )

    real_connect = opening_book.sqlite3.connect
    spies: list[_SpyConnection] = []

    def _spy_connect(*args, **kwargs):
        spy = _SpyConnection(real_connect(*args, **kwargs), fail_on_sql_substring="UPDATE openings")
        spies.append(spy)
        return spy

    monkeypatch.setattr(opening_book.sqlite3, "connect", _spy_connect)

    with pytest.raises(sqlite3.OperationalError, match="simulated write failure"):
        book._update_usage_in_db("op1")

    with pytest.raises(sqlite3.OperationalError, match="simulated write failure"):
        book.update_stats("op1", game_length=20, p1_won=True)

    assert len(spies) == 2
    assert all(s.rollbacks == 1 and s.closed for s in spies)


def test_elo_reconciler_merge_matches_rolls_back_partial_writes_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EloReconciler._merge_matches must roll back all inserted match rows if participant insert fails."""
    db_path = tmp_path / "elo.db"
    reconciler = elo_reconciliation.EloReconciler(local_db_path=db_path)

    real_connect = elo_reconciliation.sqlite3.connect
    spies: list[_SpyConnection] = []

    def _spy_connect(*args, **kwargs):
        spy = _SpyConnection(
            real_connect(*args, **kwargs),
            fail_on_sql_substring="INSERT OR IGNORE INTO participants",
        )
        spies.append(spy)
        return spy

    monkeypatch.setattr(elo_reconciliation.sqlite3, "connect", _spy_connect)

    matches = [
        {
            "match_id": "m-rollback-1",
            "player1_id": "p1",
            "player2_id": "p2",
            "winner_id": "p1",
            "board_type": "square8",
            "num_players": 2,
            "timestamp": "2026-01-01T00:00:00+00:00",
        }
    ]

    with pytest.raises(sqlite3.OperationalError, match="simulated write failure"):
        reconciler._import_matches("remote-node", "2026-01-01T00:00:00+00:00", matches)

    assert len(spies) == 1
    assert spies[0].rollbacks >= 1
    assert spies[0].closed

    # Verify zero partial match rows persisted
    conn = real_connect(str(db_path))
    try:
        rows = conn.execute("SELECT match_id FROM match_history").fetchall()
        assert rows == []
    finally:
        conn.close()
