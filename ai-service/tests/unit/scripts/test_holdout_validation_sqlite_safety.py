"""Tests for read-only SQLite queries and write rollback in holdout_validation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from scripts import holdout_validation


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


def test_readonly_queries_do_not_create_missing_holdout_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read-only holdout queries must return empty results without creating a missing DB or parent dir."""
    missing_db = tmp_path / "missing_dir" / "holdout.db"
    monkeypatch.setattr(holdout_validation, "HOLDOUT_DB_PATH", missing_db)

    stats = holdout_validation.get_holdout_stats()
    summary = holdout_validation.get_stratified_summary("square8", 2)
    overfit = holdout_validation.check_for_overfitting()
    features, values = holdout_validation.extract_positions_for_config("square8", 2)

    assert stats == {
        "total_games": 0,
        "total_positions": 0,
        "by_config": {},
        "recent_evaluations": [],
    }
    assert summary["phases"] == {}
    assert overfit == []
    assert len(features) == 0 and len(values) == 0
    assert not missing_db.exists()
    assert not missing_db.parent.exists()


def test_readonly_queries_succeed_in_readonly_dir_and_protect_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read-only holdout queries must work in read-only directories and refuse empty DB beside -wal."""
    ro_dir = tmp_path / "ro_holdout"
    ro_dir.mkdir()
    db_path = ro_dir / "holdout.db"
    monkeypatch.setattr(holdout_validation, "HOLDOUT_DB_PATH", db_path)

    conn = holdout_validation.get_db_connection()
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO holdout_games (game_id, board_type, num_players, source_file, reserved_at, num_positions)
                VALUES ('g1', 'square8', 2, 'src.db', '2026-01-01T00:00:00', 12)
                """
            )
            conn.execute(
                """
                INSERT INTO evaluations (model_path, board_type, num_players, holdout_loss, holdout_accuracy, train_loss, num_samples, evaluated_at, overfit_gap)
                VALUES ('m1.pth', 'square8', 2, 0.5, 0.7, 0.1, 12, '2026-01-01T00:00:00', 0.4)
                """
            )
            conn.execute(
                """
                INSERT INTO stratified_evaluations (model_path, board_type, num_players, phase, loss, accuracy, num_samples, evaluated_at)
                VALUES ('m1.pth', 'square8', 2, 'opening', 0.3, 0.8, 12, '2026-01-01T00:00:00')
                """
            )
    finally:
        conn.close()

    db_path.chmod(0o444)
    ro_dir.chmod(0o555)
    try:
        assert holdout_validation.get_holdout_stats()["total_games"] == 1
        assert "opening" in holdout_validation.get_stratified_summary("square8", 2)["phases"]
        assert len(holdout_validation.check_for_overfitting(threshold=0.1)) == 1
    finally:
        ro_dir.chmod(0o755)
        db_path.chmod(0o644)

    # Empty DB beside a -wal file must raise OperationalError without deleting the -wal file
    wal_dir = tmp_path / "wal_guard"
    wal_dir.mkdir()
    wal_db = wal_dir / "holdout.db"
    wal_db.write_bytes(b"")
    wal_path = Path(f"{wal_db}-wal")
    wal_path.write_bytes(b"UNCHECKPOINTED_WAL")
    monkeypatch.setattr(holdout_validation, "HOLDOUT_DB_PATH", wal_db)

    with pytest.raises(sqlite3.OperationalError):
        holdout_validation.get_holdout_stats()

    assert wal_path.exists()
    assert wal_path.read_bytes() == b"UNCHECKPOINTED_WAL"


def test_evaluate_model_stratified_rolls_back_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """evaluate_model_stratified must roll back prior phase inserts if a later phase insert fails."""
    db_path = tmp_path / "holdout.db"
    monkeypatch.setattr(holdout_validation, "HOLDOUT_DB_PATH", db_path)
    init_conn = holdout_validation.get_db_connection()
    init_conn.close()

    real_get_conn = holdout_validation.get_db_connection
    spies: list[_SpyConnection] = []
    insert_count = {"n": 0}

    class _FailOnSecondInsert(_SpyConnection):
        def execute(self, sql: str, *args, **kwargs):
            if "INSERT INTO stratified_evaluations" in sql:
                insert_count["n"] += 1
                if insert_count["n"] == 2:
                    raise sqlite3.OperationalError("simulated second phase failure")
            return super().execute(sql, *args, **kwargs)

    def _spy_get_conn():
        spy = _FailOnSecondInsert(real_get_conn())
        spies.append(spy)
        return spy

    monkeypatch.setattr(holdout_validation, "get_db_connection", _spy_get_conn)
    monkeypatch.setattr(
        holdout_validation,
        "_positions",
        lambda *_a, **_kw: {
            "opening": [(np.zeros(4, dtype=np.float32), 1.0)],
            "midgame": [(np.zeros(4, dtype=np.float32), -1.0)],
            "endgame": [],
        },
    )
    monkeypatch.setattr(holdout_validation, "_holdout_model", lambda *_a, **_kw: object())
    monkeypatch.setattr(holdout_validation, "_metrics", lambda *_a, **_kw: (0.2, 0.8))

    with pytest.raises(sqlite3.OperationalError, match="simulated second phase failure"):
        holdout_validation.evaluate_model_stratified("m1.pth", "square8", 2)

    assert len(spies) == 1
    assert spies[0].rollbacks == 1
    assert spies[0].closed

    check = sqlite3.connect(str(db_path))
    try:
        assert check.execute("SELECT COUNT(*) FROM stratified_evaluations").fetchone()[0] == 0
    finally:
        check.close()


def test_readonly_queries_treat_missing_legacy_tables_as_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older holdout DB without stratified_evaluations/evaluations must return empty results."""
    legacy_db = tmp_path / "legacy_holdout.db"
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.execute(
            """
            CREATE TABLE holdout_games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                source_file TEXT NOT NULL,
                reserved_at TEXT NOT NULL,
                num_positions INTEGER DEFAULT 0,
                game_data TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO holdout_games (game_id, board_type, num_players, source_file, reserved_at, num_positions)
            VALUES ('g1', 'square8', 2, 'src.db', '2026-01-01T00:00:00', 10)
            """
        )
        conn.commit()
    finally:
        conn.close()

    monkeypatch.setattr(holdout_validation, "HOLDOUT_DB_PATH", legacy_db)

    summary = holdout_validation.get_stratified_summary("square8", 2)
    assert summary["phases"] == {}
    assert summary["weakest_phase"] is None
    assert summary["strongest_phase"] is None

    assert holdout_validation.check_for_overfitting() == []

    stats = holdout_validation.get_holdout_stats()
    assert stats["total_games"] == 1
    assert stats["total_positions"] == 10
    assert stats["recent_evaluations"] == []


def test_reserve_games_from_db_streams_inserts_inside_single_transaction_and_rolls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """reserve_games_from_db must insert row-by-row inside one transaction and roll back on failure."""
    source_db = tmp_path / "source.db"
    sconn = sqlite3.connect(str(source_db))
    try:
        sconn.execute(
            "CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, total_moves INTEGER)"
        )
        sconn.executemany(
            "INSERT INTO games VALUES (?, ?, ?, ?)",
            [("g1", "square8", 2, 10), ("g2", "square8", 2, 12)],
        )
        sconn.commit()
    finally:
        sconn.close()

    holdout_db = tmp_path / "holdout.db"
    monkeypatch.setattr(holdout_validation, "HOLDOUT_DB_PATH", holdout_db)
    monkeypatch.setattr(holdout_validation, "is_holdout_game", lambda *_a, **_kw: True)

    real_get_conn = holdout_validation.get_db_connection
    spies: list[_SpyConnection] = []
    insert_count = {"n": 0}

    class _FailOnSecondReserve(_SpyConnection):
        def execute(self, sql: str, *args, **kwargs):
            if "INSERT OR IGNORE INTO holdout_games" in sql:
                insert_count["n"] += 1
                if insert_count["n"] == 2:
                    raise sqlite3.OperationalError("simulated reserve failure")
            return super().execute(sql, *args, **kwargs)

    def _spy_get_conn():
        spy = _FailOnSecondReserve(real_get_conn())
        spies.append(spy)
        return spy

    monkeypatch.setattr(holdout_validation, "get_db_connection", _spy_get_conn)

    with pytest.raises(sqlite3.OperationalError, match="simulated reserve failure"):
        holdout_validation.reserve_games_from_db(source_db, holdout_percent=100, dry_run=False)

    assert len(spies) == 1
    assert spies[0].rollbacks == 1
    assert spies[0].closed

    check = sqlite3.connect(str(holdout_db))
    try:
        assert check.execute("SELECT COUNT(*) FROM holdout_games").fetchone()[0] == 0
    finally:
        check.close()
