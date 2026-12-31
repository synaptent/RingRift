"""Regression tests for read-only/closing SQLite handles in audit and data-quality scripts."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import audit_parity_compliance, data_quality_monitor, scan_canonical_games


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
        monkeypatch.setattr(mod.sqlite3, "connect", _tracking_connect)
    return opened


def test_data_quality_monitor_closes_connections_on_early_return_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_games_db = tmp_path / "no_games.db"
    conn = sqlite3.connect(no_games_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    zero_games_db = tmp_path / "zero_games.db"
    conn = sqlite3.connect(zero_games_db)
    conn.execute("CREATE TABLE games (game_id TEXT)")
    conn.commit()
    conn.close()

    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-dqm-wal")

    analyzer = data_quality_monitor.DatabaseAnalyzer()
    opened = _install_tracker(monkeypatch, data_quality_monitor)

    r1 = analyzer.analyze(no_games_db)
    assert r1.error == "No games table found"
    r2 = analyzer.analyze(zero_games_db)
    assert r2.total_games == 0
    r3 = analyzer.analyze(empty_db)
    assert r3.error is not None

    assert wal.exists() and wal.read_bytes() == b"pending-dqm-wal"
    assert len(opened) >= 2
    leaked = [c for c in opened if not c.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} DataQualityMonitor SQLite connections"


def test_scan_canonical_games_reads_close_on_error_and_preserve_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-scan-wal")

    opened = _install_tracker(monkeypatch, scan_canonical_games)

    assert scan_canonical_games.has_games_tables(broken_db) is False
    assert scan_canonical_games.get_existing_game_ids(broken_db) == set()
    assert scan_canonical_games.has_games_tables(empty_db) is False
    assert scan_canonical_games.get_existing_game_ids(empty_db) == set()
    with pytest.raises(sqlite3.OperationalError):
        list(scan_canonical_games.inventory_games(empty_db, scan_canonical_games.ScanState()))

    assert wal.exists() and wal.read_bytes() == b"pending-scan-wal"
    assert len(opened) >= 2
    leaked = [c for c in opened if not c.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} scan_canonical_games SQLite connections"


def test_audit_parity_compliance_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-audit-wal")

    opened = _install_tracker(monkeypatch, audit_parity_compliance)

    r1 = audit_parity_compliance.test_database_parity(str(broken_db))
    assert r1["compliant"] is False and r1["error_msg"] is not None
    r2 = audit_parity_compliance.test_database_parity(str(empty_db))
    assert r2["compliant"] is False and r2["error_msg"] is not None

    assert wal.exists() and wal.read_bytes() == b"pending-audit-wal"
    assert len(opened) >= 1
    leaked = [c for c in opened if not c.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} audit_parity_compliance SQLite connections"
