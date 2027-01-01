"""Regression tests for read-only/closing SQLite handles in registry_backup and registry_sync_manager."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.training import registry_backup, registry_sync_manager
from app.utils import sqlite_utils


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


def test_registry_backup_closes_connections_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Schema-less DB causes _get_registry_stats() to fail on SELECT COUNT(*) FROM models
    broken_db = tmp_path / "broken_registry.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, registry_backup)
    manager = registry_backup.RegistryBackupManager(
        registry_path=broken_db,
        backup_dir=tmp_path / "backups",
    )
    stats = manager._get_registry_stats()
    assert stats == {"model_count": 0, "version_count": 0}
    assert len(opened) == 1
    assert opened[0].closed_by_caller, "Leaked SQLite connection in _get_registry_stats()"

    # 2. Empty DB beside non-empty -wal must not delete -wal during _get_registry_stats()
    empty_db = tmp_path / "pending_registry.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending_registry.db-wal"
    wal.write_bytes(b"pending-wal-data")
    wal_manager = registry_backup.RegistryBackupManager(
        registry_path=empty_db,
        backup_dir=tmp_path / "backups_wal",
    )
    assert wal_manager._get_registry_stats() == {"model_count": 0, "version_count": 0}
    assert wal.exists() and wal.read_bytes() == b"pending-wal-data"

    # 3. verify_backup() closes connection even when query raises sqlite3.Error
    opened.clear()
    corrupt_backup_dir = tmp_path / "backups_verify"
    corrupt_backup_dir.mkdir()
    backup_file = corrupt_backup_dir / "bad_backup.db"
    backup_file.write_bytes(b"not a valid sqlite database")
    verify_mgr = registry_backup.RegistryBackupManager(
        registry_path=broken_db,
        backup_dir=corrupt_backup_dir,
    )
    meta = registry_backup.BackupMetadata(
        backup_id="bad_backup",
        timestamp="2026-12-31T00:00:00",
        reason="test",
        registry_path=str(broken_db),
        db_size_bytes=backup_file.stat().st_size,
        db_hash=verify_mgr._compute_hash(backup_file),
        model_count=0,
        version_count=0,
        source_host="host-1",
        created_by="test",
    )
    verify_mgr._backups.append(meta)
    result = verify_mgr.verify_backup("bad_backup")
    assert result["valid"] is False
    assert all(c.closed_by_caller for c in opened), "Leaked SQLite connection in verify_backup()"


def test_registry_sync_manager_closes_connections_and_avoids_unbound_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_local = tmp_path / "broken_local.db"
    conn = sqlite3.connect(broken_local)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, registry_sync_manager)
    sync_mgr = registry_sync_manager.RegistrySyncManager(registry_path=broken_local)

    # 1. _update_local_stats() closes connection on missing-table error
    sync_mgr._update_local_stats()
    assert len(opened) >= 1
    assert all(c.closed_by_caller for c in opened), "Leaked SQLite connection in _update_local_stats()"

    # 2. _merge_registry_data() closes connection on missing-table/bad-payload error
    opened.clear()
    ok = asyncio.run(sync_mgr._merge_registry_data({"models": [], "versions": []}, "host-1"))
    assert ok is False
    assert len(opened) >= 1
    assert all(c.closed_by_caller for c in opened), "Leaked SQLite connection in _merge_registry_data()"


def test_registry_sync_manager_merge_databases_unreadable_remote_returns_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_local = tmp_path / "local.db"
    conn = sqlite3.connect(broken_local)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch, registry_sync_manager)
    sync_mgr = registry_sync_manager.RegistrySyncManager(registry_path=broken_local)

    missing_remote = tmp_path / "does_not_exist" / "remote.db"
    merged = asyncio.run(sync_mgr._merge_databases(missing_remote))
    assert merged is False
    assert all(c.closed_by_caller for c in opened), "Leaked SQLite connection in _merge_databases()"
