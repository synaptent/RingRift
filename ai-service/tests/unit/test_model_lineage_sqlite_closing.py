"""Regression tests for read-only/closing SQLite handles in app.model_lineage."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app import model_lineage
from app.utils import sqlite_utils


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(monkeypatch: pytest.MonkeyPatch) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    monkeypatch.setattr(model_lineage.sqlite3, "connect", _tracking_connect)
    monkeypatch.setattr(sqlite_utils.sqlite3, "connect", _tracking_connect)
    return opened


def test_model_lineage_closes_connections_on_query_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_db = tmp_path / "broken_lineage.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    monkeypatch.setattr(model_lineage, "LINEAGE_DB_PATH", broken_db)
    opened = _install_tracker(monkeypatch)

    for fn in (
        lambda: model_lineage.get_model_metadata("m1"),
        lambda: model_lineage.get_model_ancestry("m1"),
        lambda: model_lineage.get_model_descendants("m1"),
        lambda: model_lineage.export_lineage_report(),
        lambda: model_lineage.find_by_hash("deadbeef"),
    ):
        with pytest.raises(sqlite3.Error):
            fn()

    assert len(opened) == 5
    leaked = [c for c in opened if not c.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} model_lineage SQLite connections on error"


def test_model_lineage_reads_preserve_pending_wal_beside_empty_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_db = tmp_path / "pending_lineage.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending_lineage.db-wal"
    wal.write_bytes(b"pending-wal-data")

    monkeypatch.setattr(model_lineage, "LINEAGE_DB_PATH", empty_db)
    with pytest.raises(sqlite3.OperationalError):
        model_lineage.get_model_metadata("m1")

    assert wal.exists() and wal.read_bytes() == b"pending-wal-data"


def test_model_lineage_write_and_read_roundtrip_closes_all_connections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "lineage.db"
    model_file = tmp_path / "model.pth"
    model_file.write_bytes(b"model-weights-v1")

    monkeypatch.setattr(model_lineage, "LINEAGE_DB_PATH", db_path)
    opened = _install_tracker(monkeypatch)

    model_id = model_lineage.register_model(str(model_file), "hex8", 2)
    model_lineage.update_performance(model_id, "elo", 1550.0)
    meta = model_lineage.get_model_metadata(model_id)
    assert meta is not None and meta.performance["elo"] == 1550.0
    assert model_lineage.find_by_hash(meta.model_hash) == model_id
    report = model_lineage.export_lineage_report()
    assert report["stats"]["total_models"] == 1

    assert len(opened) >= 6
    assert all(c.closed_by_caller for c in opened)
