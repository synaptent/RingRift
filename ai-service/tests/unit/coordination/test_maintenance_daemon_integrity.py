"""Regression tests for atomic log rotation, retention count, and WAL-aware VACUUM caps in MaintenanceDaemon."""

from __future__ import annotations

import gzip
import shutil
import sqlite3
from pathlib import Path

import pytest

from app.coordination.maintenance_daemon import MaintenanceConfig, MaintenanceDaemon


def _write_gz(path: Path, payload: bytes) -> None:
    with gzip.open(path, "wb") as f:
        f.write(payload)


def _read_gz(path: Path) -> bytes:
    with gzip.open(path, "rb") as f:
        return f.read()


@pytest.mark.asyncio
async def test_rotate_logs_preserves_existing_backups_and_active_log_on_compression_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """If gzip compression fails mid-write, existing backups and active log must remain intact."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()

    log_file = logs_dir / "service.log"
    original_log = b"active-log-entry\n" * 200
    log_file.write_bytes(original_log)

    backup_1 = logs_dir / "service.log.1.gz"
    backup_2 = logs_dir / "service.log.2.gz"
    _write_gz(backup_1, b"backup-gen-2")
    _write_gz(backup_2, b"backup-gen-1")

    def _failing_copyfileobj(fsrc, fdst, *args, **kwargs):
        fdst.write(b"partial-corrupt-payload")
        raise OSError("simulated disk full during gzip")

    monkeypatch.setattr(shutil, "copyfileobj", _failing_copyfileobj)

    daemon = MaintenanceDaemon(
        config=MaintenanceConfig(
            log_max_size_mb=0.001,
            log_backup_count=3,
            dry_run=False,
        )
    )
    daemon._ai_service_dir = tmp_path

    await daemon._rotate_logs()

    assert log_file.read_bytes() == original_log
    assert backup_1.exists() and _read_gz(backup_1) == b"backup-gen-2"
    assert backup_2.exists() and _read_gz(backup_2) == b"backup-gen-1"
    assert not (logs_dir / "service.log.3.gz").exists()
    assert list(logs_dir.glob("*.tmp")) == []


@pytest.mark.asyncio
async def test_rotate_logs_retains_full_log_backup_count_and_respects_zero(
    tmp_path: Path,
) -> None:
    """log_backup_count=3 must retain .1.gz, .2.gz, and .3.gz (not delete .2.gz early)."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    log_file = logs_dir / "worker.log"

    daemon = MaintenanceDaemon(
        config=MaintenanceConfig(
            log_max_size_mb=0.001,
            log_backup_count=3,
            dry_run=False,
        )
    )
    daemon._ai_service_dir = tmp_path

    for gen in (1, 2, 3, 4):
        log_file.write_bytes(f"gen-{gen}-".encode() * 300)
        await daemon._rotate_logs()

    b1 = logs_dir / "worker.log.1.gz"
    b2 = logs_dir / "worker.log.2.gz"
    b3 = logs_dir / "worker.log.3.gz"
    b4 = logs_dir / "worker.log.4.gz"

    assert b1.exists() and _read_gz(b1).startswith(b"gen-4-")
    assert b2.exists() and _read_gz(b2).startswith(b"gen-3-")
    assert b3.exists() and _read_gz(b3).startswith(b"gen-2-")
    assert not b4.exists()

    # log_backup_count=0 must truncate without creating .1.gz
    zero_log = logs_dir / "ephemeral.log"
    zero_log.write_bytes(b"ephemeral-" * 300)
    zero_daemon = MaintenanceDaemon(
        config=MaintenanceConfig(
            log_max_size_mb=0.001,
            log_backup_count=0,
            dry_run=False,
        )
    )
    zero_daemon._ai_service_dir = tmp_path
    await zero_daemon._rotate_logs()
    assert not (logs_dir / "ephemeral.log.1.gz").exists()
    assert zero_log.stat().st_size < 3000


@pytest.mark.asyncio
async def test_vacuum_databases_counts_wal_size_against_max_size_limit(
    tmp_path: Path,
) -> None:
    """_vacuum_databases must include non-empty -wal bytes when enforcing db_vacuum_max_size_bytes."""
    games_dir = tmp_path / "data" / "games"
    games_dir.mkdir(parents=True)

    db_path = games_dir / "large_wal.db"
    writer = sqlite3.connect(str(db_path))
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, payload TEXT)")
        writer.commit()
        writer.executemany(
            "INSERT INTO items VALUES (?, ?)",
            [(i, "x" * 2048) for i in range(60)],
        )
        writer.commit()

        # Keep a second connection open only while measuring/running the capped check
        # so SQLite does not auto-checkpoint the WAL before _vacuum_databases inspects it.
        main_size = db_path.stat().st_size
        wal_path = Path(f"{db_path}-wal")
        assert wal_path.exists()
        wal_size = wal_path.stat().st_size
        assert wal_size > main_size

        # Cap sits above main_size but below main_size + wal_size
        cap = main_size + (wal_size // 2)
        daemon = MaintenanceDaemon(
            config=MaintenanceConfig(
                dry_run=False,
                db_vacuum_max_size_bytes=cap,
            )
        )
        daemon._ai_service_dir = tmp_path

        await daemon._vacuum_databases()
        assert daemon._maintenance_stats.databases_vacuumed == 0
    finally:
        writer.close()

    # Negative control: when cap exceeds total DB size, VACUUM runs cleanly
    daemon_big_cap = MaintenanceDaemon(
        config=MaintenanceConfig(
            dry_run=False,
            db_vacuum_max_size_bytes=main_size + wal_size + 1024 * 1024,
        )
    )
    daemon_big_cap._ai_service_dir = tmp_path

    await daemon_big_cap._vacuum_databases()
    assert daemon_big_cap._maintenance_stats.databases_vacuumed == 1
