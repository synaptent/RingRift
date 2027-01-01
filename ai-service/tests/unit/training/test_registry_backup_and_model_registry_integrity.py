"""Tests for max_backups=1 pre-restore backup protection, file-mode preservation,
and register_model storage rollback on DB failure in registry_backup and model_registry.
"""

from __future__ import annotations

import datetime as dt
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from app.training import registry_backup
from app.training.model_registry import ModelRegistry, ModelType
from app.training.registry_backup import RegistryBackupManager


def _init_registry_db(db_path: Path, model_ids: list[str]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.executescript(
            """
            CREATE TABLE models (model_id TEXT PRIMARY KEY, name TEXT, created_at TEXT);
            CREATE TABLE versions (
                model_id TEXT, version INTEGER, stage TEXT,
                PRIMARY KEY (model_id, version)
            );
            CREATE TABLE tags (model_id TEXT, version INTEGER, tag TEXT);
            CREATE TABLE stage_transitions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT, version INTEGER, from_stage TEXT, to_stage TEXT
            );
            """
        )
        for mid in model_ids:
            conn.execute(
                "INSERT INTO models VALUES (?, ?, ?)",
                (mid, mid, "2027-01-01T10:00:00"),
            )
            conn.execute(
                "INSERT INTO versions VALUES (?, 1, 'production')",
                (mid,),
            )
        conn.commit()


def test_restore_backup_with_max_backups_1_preserves_both_target_and_pre_restore_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With max_backups=1, create_backup during restore must protect the pre-restore backup itself."""
    db_path = tmp_path / "registry.db"
    backup_dir = tmp_path / "backups"
    _init_registry_db(db_path, ["v1_good"])

    tick = {"sec": 0}

    class _SteppingDatetime(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            tick["sec"] += 1
            return cls(2027, 1, 1, 11, 0, tick["sec"], tzinfo=tz)

    monkeypatch.setattr(registry_backup, "datetime", _SteppingDatetime)

    mgr = RegistryBackupManager(registry_path=db_path, backup_dir=backup_dir, max_backups=1)
    first_backup = mgr.create_backup(reason="baseline")
    assert first_backup is not None
    first_id = first_backup.parent.name

    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("INSERT INTO models VALUES ('v2_live', 'v2', '2027-01-01T11:00:05')")
        conn.execute("INSERT INTO versions VALUES ('v2_live', 1, 'staging')")
        conn.commit()

    res = mgr.restore_backup(first_id, create_pre_restore_backup=True)

    assert res["success"] is True, res
    pre_restore_path = Path(res["pre_restore_backup"])
    pre_restore_id = pre_restore_path.parent.name
    assert first_backup.exists()
    assert pre_restore_path.exists()
    assert mgr.verify_backup(first_id)["valid"] is True
    assert mgr.verify_backup(pre_restore_id)["valid"] is True


def test_restore_backup_preserves_registry_file_permissions(tmp_path: Path) -> None:
    """restore_backup must keep existing registry.db permissions instead of clamping to 0600."""
    db_path = tmp_path / "registry.db"
    backup_dir = tmp_path / "backups"
    _init_registry_db(db_path, ["m1"])
    os.chmod(db_path, 0o644)

    mgr = RegistryBackupManager(registry_path=db_path, backup_dir=backup_dir)
    backup_path = mgr.create_backup(reason="perm test")
    assert backup_path is not None

    res = mgr.restore_backup(backup_path.parent.name, create_pre_restore_backup=False)
    assert res["success"] is True
    assert (db_path.stat().st_mode & 0o777) == 0o644


def test_register_model_cleans_up_copied_storage_file_on_db_failure(tmp_path: Path) -> None:
    """If create_version fails in SQLite, register_model must remove the newly copied storage file."""
    reg = ModelRegistry(registry_dir=tmp_path / "registry")
    try:
        src_model = tmp_path / "candidate.pth"
        src_model.write_bytes(b"MODEL_WEIGHTS" * 32)

        with (
            patch.object(reg.db, "create_version", side_effect=sqlite3.OperationalError("database is locked")),
            pytest.raises(sqlite3.OperationalError, match="database is locked"),
        ):
            reg.register_model(
                name="Hex8 Policy",
                model_path=src_model,
                model_type=ModelType.POLICY_VALUE,
                model_id="hex8_policy",
            )

        storage_file = reg.model_storage_dir / "hex8_policy" / "v1.pth"
        assert not storage_file.exists()
        assert list((reg.model_storage_dir / "hex8_policy").glob("*.tmp")) == []
    finally:
        reg.close()


def test_concurrent_same_version_registration_does_not_overwrite_or_delete_winner(
    tmp_path: Path,
) -> None:
    """Two registrations reading the same next version: the failing second INSERT must
    neither overwrite nor delete the first registration's published v1.pth file.
    """
    reg = ModelRegistry(registry_dir=tmp_path / "registry")
    try:
        winner_src = tmp_path / "winner.pth"
        winner_bytes = b"WINNER_MODEL_WEIGHTS" * 32
        winner_src.write_bytes(winner_bytes)

        loser_src = tmp_path / "loser.pth"
        loser_src.write_bytes(b"LOSER_MODEL_WEIGHTS" * 32)

        # First registration wins version 1
        model_id, version = reg.register_model(
            name="Raced Model",
            model_path=winner_src,
            model_type=ModelType.POLICY_VALUE,
            model_id="raced_model",
        )
        assert (model_id, version) == ("raced_model", 1)
        published = reg.model_storage_dir / "raced_model" / "v1.pth"
        assert published.read_bytes() == winner_bytes

        # Second registration saw the same next version (1) before the first committed;
        # its DB INSERT raises IntegrityError and must leave winner's v1.pth intact.
        with (
            patch.object(reg.db, "get_next_version", return_value=1),
            pytest.raises(sqlite3.IntegrityError),
        ):
            reg.register_model(
                name="Raced Model",
                model_path=loser_src,
                model_type=ModelType.POLICY_VALUE,
                model_id="raced_model",
            )

        assert published.exists()
        assert published.read_bytes() == winner_bytes
        assert list((reg.model_storage_dir / "raced_model").glob("*.tmp")) == []
    finally:
        reg.close()


def test_export_model_preserves_existing_permissions(tmp_path: Path) -> None:
    """export_model must preserve existing destination file permissions instead of clobbering."""
    reg = ModelRegistry(registry_dir=tmp_path / "registry")
    try:
        src_model = tmp_path / "candidate.pth"
        src_model.write_bytes(b"WEIGHTS" * 32)
        os.chmod(src_model, 0o600)

        model_id, version = reg.register_model(
            name="Export Test",
            model_path=src_model,
            model_type=ModelType.POLICY_VALUE,
            model_id="export_test",
        )

        dest = tmp_path / "exported" / "model.pth"
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"OLD")
        os.chmod(dest, 0o644)
        meta = dest.with_suffix(".json")
        meta.write_text("{}")
        os.chmod(meta, 0o644)

        reg.export_model(model_id, version, dest)
        assert (dest.stat().st_mode & 0o777) == 0o644
        assert (meta.stat().st_mode & 0o777) == 0o644
    finally:
        reg.close()
