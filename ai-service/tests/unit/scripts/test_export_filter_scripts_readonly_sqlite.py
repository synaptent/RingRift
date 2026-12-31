"""Regression tests for read-only/closing SQLite handles in export/filter scripts."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.utils import sqlite_utils
from scripts import (
    auto_export_training_data,
    export_jsonl_db_to_npz,
    filter_training_data,
    scheduled_npz_export,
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


def test_auto_export_count_available_games_preserves_pending_wal(tmp_path: Path) -> None:
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-auto-export-wal")

    count = auto_export_training_data.count_available_games([empty_db])
    assert count == 0
    assert wal.exists() and wal.read_bytes() == b"pending-auto-export-wal"


def test_scheduled_npz_export_find_databases_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir = tmp_path / "selfplay_repository" / "raw" / "run1"
    raw_dir.mkdir(parents=True)
    broken_db = raw_dir / "jsonl_aggregated.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    raw_dir2 = tmp_path / "selfplay_repository" / "raw" / "run2"
    raw_dir2.mkdir(parents=True)
    empty_db = raw_dir2 / "jsonl_aggregated.db"
    empty_db.write_bytes(b"")
    wal = raw_dir2 / "jsonl_aggregated.db-wal"
    wal.write_bytes(b"pending-sched-wal")

    monkeypatch.setattr(scheduled_npz_export, "OWC_DATA_PATH", tmp_path)
    exporter = scheduled_npz_export.ScheduledExportDaemon(output_dir=tmp_path / "out")

    opened = _install_tracker(monkeypatch, scheduled_npz_export)
    dbs = exporter._find_databases("hex8", 2)
    assert dbs == []
    assert wal.exists() and wal.read_bytes() == b"pending-sched-wal"
    assert len(opened) >= 1
    assert all(c.closed_by_caller for c in opened), "Leaked SQLite connection in _find_databases"


def test_filter_training_data_get_elo_ratings_preserves_pending_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_db = tmp_path / "elo.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "elo.db-wal"
    wal.write_bytes(b"pending-filter-elo-wal")

    monkeypatch.setattr(filter_training_data, "ELO_DB_PATH", empty_db)
    ratings = filter_training_data.get_elo_ratings()
    assert ratings == {}
    assert wal.exists() and wal.read_bytes() == b"pending-filter-elo-wal"


def test_export_jsonl_db_to_npz_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, export_jsonl_db_to_npz)
    with pytest.raises(sqlite3.Error):
        export_jsonl_db_to_npz.export_database(
            str(broken_db),
            str(tmp_path / "out.npz"),
            "hex8",
            2,
        )
    assert len(opened) == 1
    assert opened[0].closed_by_caller, "Leaked SQLite connection in export_jsonl_db_to_npz"

    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-jsonl-export-wal")

    with pytest.raises(sqlite3.OperationalError):
        export_jsonl_db_to_npz.export_database(
            str(empty_db),
            str(tmp_path / "out2.npz"),
            "hex8",
            2,
        )
    assert wal.exists() and wal.read_bytes() == b"pending-jsonl-export-wal"
