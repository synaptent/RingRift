"""Regression tests for read-only/closing SQLite handles in consolidate & archive scripts."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import (
    archive_processed_jsonl,
    consolidate_elo_databases,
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
        if kwargs.get("factory") in (None, sqlite3.Connection):
            kwargs["factory"] = _TrackingConnection
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    for mod in (*modules, sqlite_utils):
        if hasattr(mod, "sqlite3"):
            monkeypatch.setattr(mod.sqlite3, "connect", _tracking_connect)
    return opened


def test_consolidate_elo_databases_imports_valid_and_preserves_pending_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    old_db = tmp_path / "old_elo.db"
    conn = sqlite3.connect(old_db)
    conn.execute(
        """
        CREATE TABLE match_history (
            model_a TEXT,
            model_b TEXT,
            board_type TEXT,
            num_players INTEGER,
            winner TEXT,
            game_length INTEGER,
            duration_sec REAL,
            timestamp REAL,
            tournament_id TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO match_history VALUES ('m1', 'm2', 'hex8', 2, 'm1', 42, 3.5, 1700000000.0, 't1')"
    )
    conn.commit()
    conn.close()

    recorded: list[dict[str, Any]] = []

    class _FakeEloDB:
        def record_match_and_update(self, **kwargs: Any) -> None:
            recorded.append(kwargs)

    opened = _install_tracker(monkeypatch, consolidate_elo_databases)
    imported = consolidate_elo_databases.import_from_old_db(_FakeEloDB(), old_db)
    assert imported == 1
    assert recorded[0]["participant_ids"] == ["m1", "m2"]
    assert recorded[0]["rankings"] == [0, 1]
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-elo-consol-wal")

    with pytest.raises(sqlite3.OperationalError):
        consolidate_elo_databases.import_from_old_db(_FakeEloDB(), empty_db)
    assert wal.exists() and wal.read_bytes() == b"pending-elo-consol-wal"

    # Multi-DB main() dry-run: empty DB sorted before valid DB still imports valid DB, warns, and exits 1
    monkeypatch.setattr(consolidate_elo_databases, "find_elo_databases", lambda _d: [empty_db, old_db])
    monkeypatch.setattr(consolidate_elo_databases, "find_tournament_jsonl_files", lambda _d: [])
    monkeypatch.setattr(sys, "argv", ["consolidate_elo_databases.py", "--dry-run"])
    with pytest.raises(SystemExit) as exc:
        consolidate_elo_databases.main()
    assert exc.value.code != 0
    captured = capsys.readouterr()
    assert str(empty_db) in captured.err
    assert "Total from databases: 1 matches" in captured.out
    assert wal.exists() and wal.read_bytes() == b"pending-elo-consol-wal"


def test_archive_processed_jsonl_verify_in_db_reads_valid_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jsonl_file = tmp_path / "games.jsonl"
    jsonl_file.write_text('{"game_id": "g1"}\n', encoding="utf-8")

    valid_db = tmp_path / "valid.db"
    conn = sqlite3.connect(valid_db)
    conn.execute("CREATE TABLE games (game_id TEXT)")
    conn.execute("INSERT INTO games VALUES ('g1')")
    conn.commit()
    conn.close()

    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    archiver = archive_processed_jsonl.JSONLArchiver(archive_dir=tmp_path / "arch")
    opened = _install_tracker(monkeypatch, archive_processed_jsonl)

    assert archiver.verify_in_db(jsonl_file, valid_db) is True
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 1: schema error returns False and closes connection
    opened.clear()
    assert archiver.verify_in_db(jsonl_file, broken_db) is False
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control 2: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-jsonl-arch-wal")

    assert archiver.verify_in_db(jsonl_file, empty_db) is False
    assert wal.exists() and wal.read_bytes() == b"pending-jsonl-arch-wal"
