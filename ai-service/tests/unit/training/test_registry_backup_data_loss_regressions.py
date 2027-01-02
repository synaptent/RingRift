"""Regression tests for data-loss and corruption bugs in RegistryBackupManager."""

from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

import pytest

from app.training import registry_backup
from app.training.registry_backup import RegistryBackupManager


def _init_registry_db(db_path: Path, models: list[str], *, wal: bool = False) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        if wal:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS models (model_id TEXT PRIMARY KEY, name TEXT, created_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS versions (id INTEGER PRIMARY KEY AUTOINCREMENT, model_id TEXT, version INTEGER, stage TEXT)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS tags (model_id TEXT, version INTEGER, tag TEXT)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS stage_transitions (id INTEGER PRIMARY KEY AUTOINCREMENT, model_id TEXT, version INTEGER, from_stage TEXT, to_stage TEXT)"
        )
        for m in models:
            conn.execute(
                "INSERT INTO models VALUES (?, ?, ?)",
                (m, m, "2027-01-01T00:00:00"),
            )
            conn.execute(
                "INSERT INTO versions (model_id, version, stage) VALUES (?, 1, 'production')",
                (m,),
            )
        conn.commit()
    finally:
        conn.close()


def _model_ids(db_path: Path) -> list[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        return [row[0] for row in conn.execute("SELECT model_id FROM models ORDER BY model_id").fetchall()]
    finally:
        conn.close()


def test_restore_backup_clears_stale_wal_sidecars_on_wal_registry(tmp_path: Path) -> None:
    """Restoring over a WAL-mode registry with an uncheckpointed -wal must not corrupt or replay stale WAL."""
    db_path = tmp_path / "registry.db"
    backup_dir = tmp_path / "backups"
    _init_registry_db(db_path, ["good_model"], wal=True)

    mgr = RegistryBackupManager(registry_path=db_path, backup_dir=backup_dir)
    backup_path = mgr.create_backup(reason="good baseline")
    assert backup_path is not None
    backup_id = backup_path.parent.name

    # Write unwanted post-backup data into the WAL while leaving it uncheckpointed on disk.
    writer = sqlite3.connect(str(db_path))
    try:
        writer.execute("PRAGMA wal_autocheckpoint = 0")
        writer.execute("INSERT INTO models VALUES ('bad_post_backup', 'bad', '2027-01-01T00:00:01')")
        writer.execute("INSERT INTO versions (model_id, version, stage) VALUES ('bad_post_backup', 1, 'staging')")
        writer.commit()
        # Hold a WAL file on disk by copying it before closing (or keeping wal_autocheckpoint=0 + reader)
        reader = sqlite3.connect(str(db_path))
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM models").fetchone()
        writer.close()
        wal_path = Path(f"{db_path}-wal")
        assert wal_path.exists() and wal_path.stat().st_size > 0
        wal_bytes = wal_path.read_bytes()
        shm_path = Path(f"{db_path}-shm")
        shm_bytes = shm_path.read_bytes() if shm_path.exists() else None
    finally:
        reader.close()

    # Recreate the realistic post-crash state: WAL file with uncheckpointed frames beside registry.db.
    Path(f"{db_path}-wal").write_bytes(wal_bytes)
    if shm_bytes is not None:
        Path(f"{db_path}-shm").write_bytes(shm_bytes)

    res = mgr.restore_backup(backup_id, create_pre_restore_backup=False)
    assert res["success"] is True
    assert res["restored_models"] == 1
    assert _model_ids(db_path) == ["good_model"]
    restored_wal = Path(f"{db_path}-wal")
    assert not restored_wal.exists() or restored_wal.stat().st_size == 0


def test_restore_backup_same_second_pre_restore_backup_does_not_overwrite_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calling restore_backup with create_pre_restore_backup=True in the same second must not overwrite the target backup."""
    db_path = tmp_path / "registry.db"
    backup_dir = tmp_path / "backups"
    _init_registry_db(db_path, ["good_v1"])

    class _FrozenDatetime(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 1, 1, 6, 40, 0, tzinfo=tz)

    monkeypatch.setattr(registry_backup, "datetime", _FrozenDatetime)

    mgr = RegistryBackupManager(registry_path=db_path, backup_dir=backup_dir)
    backup_path = mgr.create_backup(reason="good baseline")
    assert backup_path is not None
    backup_id = backup_path.parent.name

    # Mutate live DB in the same frozen second.
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("INSERT INTO models VALUES ('bad_v2', 'bad', '2027-01-01T06:40:00')")
        conn.execute("INSERT INTO versions (model_id, version, stage) VALUES ('bad_v2', 1, 'staging')")

    res = mgr.restore_backup(backup_id, create_pre_restore_backup=True)

    assert res["success"] is True
    assert res["restored_models"] == 1
    assert _model_ids(db_path) == ["good_v1"]
    assert mgr.verify_backup(backup_id)["valid"] is True


def test_restore_backup_does_not_rotate_out_target_backup_when_at_max_backups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-restore backup rotation at max_backups must never delete the backup currently being restored."""
    db_path = tmp_path / "registry.db"
    backup_dir = tmp_path / "backups"
    _init_registry_db(db_path, ["good_oldest"])

    tick = {"sec": 0}

    class _SteppingDatetime(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            tick["sec"] += 1
            return cls(2027, 1, 1, 6, 40, tick["sec"], tzinfo=tz)

    monkeypatch.setattr(registry_backup, "datetime", _SteppingDatetime)

    mgr = RegistryBackupManager(registry_path=db_path, backup_dir=backup_dir, max_backups=2)
    oldest_path = mgr.create_backup(reason="oldest good")
    assert oldest_path is not None
    oldest_id = oldest_path.parent.name

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("INSERT INTO models VALUES ('newer_bad', 'bad', '2027-01-01T06:40:05')")
        conn.execute("INSERT INTO versions (model_id, version, stage) VALUES ('newer_bad', 1, 'staging')")

    newer_path = mgr.create_backup(reason="newer bad")
    assert newer_path is not None

    # Now at max_backups=2; restoring oldest_id with pre-restore backup must NOT rotate out oldest_id!
    res = mgr.restore_backup(oldest_id, create_pre_restore_backup=True)

    assert res["success"] is True, f"Restore failed: {res}"
    assert res["restored_models"] == 1
    assert _model_ids(db_path) == ["good_oldest"]
    assert oldest_path.exists()


def test_create_backup_records_stats_from_snapshot_not_live_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backup metadata counts must come from the backed-up snapshot so concurrent writes cannot break verify_backup."""
    db_path = tmp_path / "registry.db"
    backup_dir = tmp_path / "backups"
    _init_registry_db(db_path, ["m1"])

    mgr = RegistryBackupManager(registry_path=db_path, backup_dir=backup_dir)
    real_get_stats = mgr._get_registry_stats

    def _mutate_live_db_before_stats(*args, **kwargs):
        # Simulate another process inserting a model right after sqlite backup completes.
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO models VALUES ('concurrent_m2', 'm2', '2027-01-01T06:40:00')"
            )
            conn.execute(
                "INSERT INTO versions (model_id, version, stage) VALUES ('concurrent_m2', 1, 'staging')"
            )
        return real_get_stats(*args, **kwargs)

    monkeypatch.setattr(mgr, "_get_registry_stats", _mutate_live_db_before_stats)

    backup_path = mgr.create_backup(reason="concurrent write test")
    assert backup_path is not None
    backup_id = backup_path.parent.name

    verification = mgr.verify_backup(backup_id)
    assert verification["valid"] is True, f"Verification failed: {verification}"


def test_restore_backup_preserves_existing_registry_and_cleans_temp_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If staging fails during restore_backup, the existing registry must remain intact with no temp files."""
    db_path = tmp_path / "registry.db"
    backup_dir = tmp_path / "backups"
    _init_registry_db(db_path, ["v1"])

    mgr = RegistryBackupManager(registry_path=db_path, backup_dir=backup_dir)
    backup_path = mgr.create_backup(reason="baseline")
    assert backup_path is not None
    backup_id = backup_path.parent.name

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("INSERT INTO models VALUES ('v2_live', 'v2', '2027-01-01T06:40:00')")
        conn.execute("INSERT INTO versions (model_id, version, stage) VALUES ('v2_live', 1, 'staging')")

    class _FailingBackupConn(sqlite3.Connection):
        def backup(self, *_a, **_kw):
            raise OSError("simulated disk full during restore")

    # Patch open_readonly_sqlite inside registry_backup to return a connection whose backup() fails
    real_open_ro = registry_backup.open_readonly_sqlite
    calls = {"count": 0}

    def _failing_open_ro(path, *args, **kwargs):
        if Path(path) == backup_path:
            calls["count"] += 1
            # First call is verify_backup(); second call is the restore staging backup().
            if calls["count"] >= 2:
                return _FailingBackupConn(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
        return real_open_ro(path, *args, **kwargs)

    monkeypatch.setattr(registry_backup, "open_readonly_sqlite", _failing_open_ro)

    res = mgr.restore_backup(backup_id, create_pre_restore_backup=False)
    assert res["success"] is False
    assert "simulated disk full" in res["error"]
    assert _model_ids(db_path) == ["v1", "v2_live"]
    assert [p.name for p in tmp_path.iterdir() if ".restore." in p.name] == []
