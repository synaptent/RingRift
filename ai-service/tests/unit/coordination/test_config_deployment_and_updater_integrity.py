"""Regression tests for atomic backups, rollback safety, and temp cleanup in config_deployment and config_updater."""

from __future__ import annotations

import os
import shutil
import stat
import time
from pathlib import Path

import pytest
import yaml

from app.coordination.config_deployment import AtomicConfigDeployer
from app.coordination.node_availability.config_updater import ConfigUpdater


def test_atomic_config_deployer_rollback_preserves_live_config_on_mid_copy_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Interrupted rollback_local() must never truncate/corrupt the live distributed_hosts.yaml."""
    config_path = tmp_path / "distributed_hosts.yaml"
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    live_text = "hosts:\n  node-1:\n    status: ready\n"
    config_path.write_text(live_text, encoding="utf-8")
    (backup_dir / "distributed_hosts.1700000000.yaml").write_text(
        "hosts:\n  node-1:\n    status: offline\n",
        encoding="utf-8",
    )

    deployer = AtomicConfigDeployer(config_path=config_path, backup_dir=backup_dir)

    def _failing_copyfileobj(fsrc, fdst, *args, **kwargs):
        fdst.write(b"partial-truncated-yaml")
        fdst.flush()
        raise OSError("simulated disk full during rollback")

    monkeypatch.setattr(shutil, "_HAS_FCOPYFILE", False, raising=False)
    monkeypatch.setattr(shutil, "_USE_CP_SENDFILE", False, raising=False)
    monkeypatch.setattr(shutil, "copyfileobj", _failing_copyfileobj)

    assert deployer.rollback_local() is False
    assert config_path.read_text(encoding="utf-8") == live_text
    assert list(tmp_path.glob("*.tmp")) == []


def test_atomic_config_deployer_preserves_same_second_backups_and_rolls_back_to_newest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Rapid apply_config_atomic() calls in the same second must not overwrite backups, and rollback picks newest."""
    config_path = tmp_path / "distributed_hosts.yaml"
    backup_dir = tmp_path / "backups"
    config_path.write_text("version: 0\n", encoding="utf-8")

    deployer = AtomicConfigDeployer(config_path=config_path, backup_dir=backup_dir)
    monkeypatch.setattr(time, "time", lambda: 1700000000.0)

    for version in range(1, 13):
        ok, _ = deployer.apply_config_atomic(f"version: {version}\n", config_path)
        assert ok is True

    backups = list(backup_dir.glob("distributed_hosts.*.yaml"))
    assert len(backups) == 12
    assert {p.read_text(encoding="utf-8").strip() for p in backups} == {
        f"version: {v}" for v in range(12)
    }

    # Latest backup must be version 11 (not version 9 due to lexicographic _10 < _2 sorting)
    assert deployer.rollback_local() is True
    assert config_path.read_text(encoding="utf-8").strip() == "version: 11"


def test_config_updater_preserves_same_second_backups_and_atomic_backup_copy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Same-second _create_backup() calls must not clobber earlier backups or leave partial backups."""
    config_path = tmp_path / "distributed_hosts.yaml"
    config_path.write_text("hosts:\n  node-a:\n    status: v1\n", encoding="utf-8")

    updater = ConfigUpdater(config_path=config_path, dry_run=False, max_backups=10)

    class _FixedDatetime:
        @staticmethod
        def now():
            from datetime import datetime

            return datetime(2027, 1, 1, 9, 0, 0)

    monkeypatch.setattr(
        "app.coordination.node_availability.config_updater.datetime",
        _FixedDatetime,
    )

    first_backup = updater._create_backup()
    assert first_backup is not None and first_backup.exists()
    config_path.write_text("hosts:\n  node-a:\n    status: v2\n", encoding="utf-8")
    second_backup = updater._create_backup()
    assert second_backup is not None and second_backup.exists()
    assert first_backup != second_backup
    assert "status: v1" in first_backup.read_text(encoding="utf-8")
    assert "status: v2" in second_backup.read_text(encoding="utf-8")

    # Failed backup copy must not leave a truncated backup file behind
    def _failing_copyfileobj(fsrc, fdst, *args, **kwargs):
        fdst.write(b"partial-backup")
        fdst.flush()
        raise OSError("simulated disk full during backup")

    monkeypatch.setattr(shutil, "_HAS_FCOPYFILE", False, raising=False)
    monkeypatch.setattr(shutil, "_USE_CP_SENDFILE", False, raising=False)
    monkeypatch.setattr(shutil, "copyfileobj", _failing_copyfileobj)

    before_files = set(updater.backup_dir.iterdir())
    assert updater._create_backup() is None
    assert set(updater.backup_dir.iterdir()) == before_files


def test_config_updater_cleans_temp_on_base_exception_and_rotates_nonpositive_max_backups(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """_write_config_atomic must clean up on BaseException and _rotate_backups must handle max_backups <= 0."""
    config_path = tmp_path / "distributed_hosts.yaml"
    original = {"hosts": {"node-1": {"status": "ready"}}}
    config_path.write_text(yaml.safe_dump(original), encoding="utf-8")

    updater = ConfigUpdater(config_path=config_path, dry_run=False, max_backups=-1)

    def _interrupt_dump(*_args, **_kwargs):
        raise KeyboardInterrupt("simulated interrupt")

    monkeypatch.setattr(yaml, "safe_dump", _interrupt_dump)
    with pytest.raises(KeyboardInterrupt):
        updater._write_config_atomic({"hosts": {"node-1": {"status": "offline"}}})

    leftover_temps = [p for p in tmp_path.iterdir() if p != config_path]
    assert leftover_temps == []
    assert yaml.safe_load(config_path.read_text(encoding="utf-8")) == original

    # Negative max_backups must remove all backups rather than keeping all-but-one via backups[-1:]
    backup_dir = updater.backup_dir
    for idx in range(3):
        b = backup_dir / f"distributed_hosts_20270101_00000{idx}.yaml"
        b.write_text(f"backup: {idx}\n", encoding="utf-8")
        os.utime(b, (1700000000 + idx, 1700000000 + idx))

    updater._rotate_backups()
    assert list(backup_dir.glob("distributed_hosts_*.yaml")) == []


def test_atomic_config_deployer_apply_preserves_existing_mode_and_uses_umask_for_new_file(
    tmp_path: Path,
) -> None:
    """apply_config_atomic must preserve an existing file's mode and apply 0666 & ~umask to new files."""
    backup_dir = tmp_path / "backups"

    # 1. Existing file with explicit 0o644 mode keeps 0o644 after atomic overwrite
    existing_cfg = tmp_path / "distributed_hosts.yaml"
    existing_cfg.write_text("version: old\n", encoding="utf-8")
    os.chmod(existing_cfg, 0o644)
    assert stat.S_IMODE(existing_cfg.stat().st_mode) == 0o644

    deployer = AtomicConfigDeployer(config_path=existing_cfg, backup_dir=backup_dir)
    ok, _ = deployer.apply_config_atomic("version: new\n", existing_cfg)
    assert ok is True
    assert stat.S_IMODE(existing_cfg.stat().st_mode) == 0o644

    # Existing file with restricted 0o640 mode also keeps 0o640
    os.chmod(existing_cfg, 0o640)
    ok, _ = deployer.apply_config_atomic("version: newer\n", existing_cfg)
    assert ok is True
    assert stat.S_IMODE(existing_cfg.stat().st_mode) == 0o640

    # 2. Brand-new file gets normal kernel-created mode (0o666 & ~umask), not 0o600
    probe = tmp_path / "umask_probe.yaml"
    probe.write_text("probe\n", encoding="utf-8")
    expected_new_mode = stat.S_IMODE(probe.stat().st_mode)
    probe.unlink()

    new_cfg = tmp_path / "brand_new_hosts.yaml"
    ok, _ = deployer.apply_config_atomic("version: fresh\n", new_cfg)
    assert ok is True
    assert stat.S_IMODE(new_cfg.stat().st_mode) == expected_new_mode

