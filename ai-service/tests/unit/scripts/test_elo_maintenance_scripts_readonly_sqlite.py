"""Regression tests for read-only/closing SQLite handles in Elo maintenance scripts."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import (
    archive_stale_elo_entries,
    audit_stale_elo,
    cleanup_phantom_elo_entries,
    consolidate_elo_entries,
)


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(monkeypatch: pytest.MonkeyPatch, *modules: Any) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    for mod in (*modules, sqlite_utils):
        if hasattr(mod, "sqlite3"):
            monkeypatch.setattr(mod.sqlite3, "connect", _tracking_connect)
    return opened


def test_audit_stale_elo_reads_valid_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_db = tmp_path / "elo.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        """
        CREATE TABLE elo_ratings (
            participant_id TEXT,
            board_type TEXT,
            num_players INTEGER,
            rating REAL,
            games_played INTEGER,
            wins INTEGER,
            losses INTEGER,
            draws INTEGER,
            last_update REAL
        )
        """
    )
    conn.execute(
        "INSERT INTO elo_ratings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("canonical_hex8_2p:gumbel_mcts:d8", "hex8", 2, 1650.0, 25, 18, 7, 0, 1700000000.0),
    )
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, audit_stale_elo)
    report = audit_stale_elo.audit_elo_database(valid_db, model_dirs=[tmp_path], config_filter="hex8_2p")
    assert report.total_entries == 1
    assert len(report.top_models) == 1
    assert report.top_models[0]["participant_id"] == "canonical_hex8_2p:gumbel_mcts:d8"
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: schema error closes connection
    opened.clear()
    with pytest.raises(sqlite3.Error):
        audit_stale_elo.audit_elo_database(broken_db, model_dirs=[tmp_path])
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-audit-elo-wal")

    with pytest.raises(sqlite3.OperationalError):
        audit_stale_elo.audit_elo_database(empty_db, model_dirs=[tmp_path])
    assert wal.exists() and wal.read_bytes() == b"pending-audit-elo-wal"


def test_archive_stale_elo_entries_dry_run_and_stats_preserve_wal_and_read_valid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    valid_db = tmp_path / "elo.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        """
        CREATE TABLE elo_ratings (
            participant_id TEXT,
            board_type TEXT,
            num_players INTEGER,
            rating REAL,
            games_played INTEGER,
            wins INTEGER,
            losses INTEGER,
            draws INTEGER,
            last_update REAL,
            archived_at REAL
        )
        """
    )
    conn.execute(
        "CREATE TABLE participants (participant_id TEXT, ai_type TEXT, model_path TEXT, created_at REAL, last_seen REAL)"
    )
    conn.executemany(
        "INSERT INTO elo_ratings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("stale_m1", "hex8", 2, 1500.0, 0, 0, 0, 0, 1700000000.0, None),
            ("active_m2", "hex8", 2, 1650.0, 20, 14, 6, 0, 1700000000.0, None),
        ],
    )
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, archive_stale_elo_entries)
    monkeypatch.setattr(sys, "argv", ["archive_stale_elo_entries.py", "--db", str(valid_db)])
    archive_stale_elo_entries.main()
    out = capsys.readouterr().out
    assert "Found 1 stale Elo entries" in out
    assert "Would archive 1 entries" in out
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Verify dry-run did NOT create archived_elo_ratings table
    check_conn = sqlite3.connect(valid_db)
    tables = {r[0] for r in check_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    check_conn.close()
    assert "archived_elo_ratings" not in tables

    # Negative control: empty DB beside pending -wal preserves -wal in dry-run and --stats
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-archive-elo-wal")

    for argv in (
        ["archive_stale_elo_entries.py", "--db", str(empty_db)],
        ["archive_stale_elo_entries.py", "--db", str(empty_db), "--stats"],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(sqlite3.OperationalError):
            archive_stale_elo_entries.main()
    assert wal.exists() and wal.read_bytes() == b"pending-archive-elo-wal"


def test_cleanup_phantom_elo_get_phantom_entries_reads_valid_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_db = tmp_path / "elo.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        "CREATE TABLE participants (participant_id TEXT, model_path TEXT, ai_type TEXT)"
    )
    conn.execute(
        "CREATE TABLE elo_ratings (participant_id TEXT, board_type TEXT, num_players INTEGER, rating REAL, games_played INTEGER)"
    )
    conn.execute(
        "INSERT INTO participants VALUES ('ghost_model', '/nonexistent/ghost_model.pth', 'neural_net')"
    )
    conn.execute(
        "INSERT INTO elo_ratings VALUES ('ghost_model', 'hex8', 2, 1550.0, 12)"
    )
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, cleanup_phantom_elo_entries)
    res = cleanup_phantom_elo_entries.get_phantom_entries(valid_db, config_filter="hex8_2p")
    assert len(res["phantoms"]) == 1
    assert res["phantoms"][0]["participant_id"] == "ghost_model"
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: schema error closes connection
    opened.clear()
    with pytest.raises(sqlite3.Error):
        cleanup_phantom_elo_entries.get_phantom_entries(broken_db)
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-phantom-elo-wal")

    with pytest.raises(sqlite3.OperationalError):
        cleanup_phantom_elo_entries.get_phantom_entries(empty_db)
    assert wal.exists() and wal.read_bytes() == b"pending-phantom-elo-wal"


def test_consolidate_elo_entries_reads_valid_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_db = tmp_path / "elo.db"
    conn = sqlite3.connect(valid_db)
    conn.execute(
        """
        CREATE TABLE elo_ratings (
            participant_id TEXT,
            board_type TEXT,
            num_players INTEGER,
            rating REAL,
            games_played INTEGER,
            wins INTEGER,
            losses INTEGER,
            draws INTEGER
        )
        """
    )
    conn.executemany(
        "INSERT INTO elo_ratings VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("canonical_hex8_2p", "hex8", 2, 1700.0, 40, 28, 10, 2),
            ("unplayed_model", "hex8", 2, 1500.0, 0, 0, 0, 0),
        ],
    )
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, consolidate_elo_entries)
    participants = consolidate_elo_entries.get_participants_from_db(valid_db)
    assert len(participants) == 1
    assert participants[0].participant_id == "canonical_hex8_2p"
    assert participants[0].games_played == 40
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-consolidate-elo-wal")

    with pytest.raises(sqlite3.OperationalError):
        consolidate_elo_entries.get_participants_from_db(empty_db)
    assert wal.exists() and wal.read_bytes() == b"pending-consolidate-elo-wal"
