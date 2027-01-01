"""Data-loss and WAL-corruption regression tests for app.distributed.manifest_replication."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.distributed.manifest_replication import ManifestReplicator, ReplicaHost


def _create_manifest_db(
    db_path: Path,
    game_ids: list[str],
    *,
    wal_only_ids: list[str] = (),
) -> None:
    """Create a manifest DB, optionally leaving *wal_only_ids* uncheckpointed in -wal."""
    conn = sqlite3.connect(str(db_path))
    try:
        if wal_only_ids:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS synced_games (
                game_id TEXT PRIMARY KEY,
                config_key TEXT,
                synced_at REAL
            )
            """
        )
        now = time.time()
        for gid in game_ids:
            conn.execute("INSERT INTO synced_games VALUES (?, 'hex8_2p', ?)", (gid, now))
        conn.commit()
    finally:
        conn.close()

    if wal_only_ids:
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("PRAGMA wal_autocheckpoint = 0")
            now = time.time()
            for gid in wal_only_ids:
                conn.execute("INSERT INTO synced_games VALUES (?, 'hex8_2p', ?)", (gid, now))
            conn.commit()
            wal_path = Path(f"{db_path}-wal")
            assert wal_path.exists() and wal_path.stat().st_size > 0
            raw_db = db_path.read_bytes()
            raw_wal = wal_path.read_bytes()
        finally:
            conn.close()
        db_path.write_bytes(raw_db)
        Path(f"{db_path}-wal").write_bytes(raw_wal)


def _read_synced_game_ids(db_path: Path) -> set[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        return {row[0] for row in conn.execute("SELECT game_id FROM synced_games").fetchall()}
    finally:
        conn.close()


def test_backup_to_external_drive_captures_uncheckpointed_wal_rows(tmp_path: Path) -> None:
    """External backup must include committed rows sitting only in -wal."""
    local_db = tmp_path / "data_manifest.db"
    _create_manifest_db(local_db, ["base_game"], wal_only_ids=["wal_only_game"])

    backup_dir = tmp_path / "external"
    backup_dir.mkdir()
    external_latest = backup_dir / "data_manifest.db"

    replicator = ManifestReplicator(
        local_manifest_path=local_db,
        replica_hosts=[],
        external_backup_path=external_latest,
    )
    replicator._last_external_backup = 0.0

    assert asyncio.run(replicator._backup_to_external_drive()) is True
    assert _read_synced_game_ids(external_latest) == {"base_game", "wal_only_game"}
    versioned = list(backup_dir.glob("data_manifest.*.db"))
    assert len(versioned) == 1
    assert _read_synced_game_ids(versioned[0]) == {"base_game", "wal_only_game"}


def test_backup_to_external_drive_preserves_existing_latest_on_copy_failure(tmp_path: Path) -> None:
    """A failed backup update must never delete the previously good latest backup."""
    local_db = tmp_path / "data_manifest.db"
    _create_manifest_db(local_db, ["new_game"])

    backup_dir = tmp_path / "external"
    backup_dir.mkdir()
    external_latest = backup_dir / "data_manifest.db"
    _create_manifest_db(external_latest, ["prior_good_game"])

    replicator = ManifestReplicator(
        local_manifest_path=local_db,
        replica_hosts=[],
        external_backup_path=external_latest,
    )
    replicator._last_external_backup = 0.0

    real_copy2 = __import__("shutil").copy2

    def fail_on_latest_copy(src, dst, *args, **kwargs):
        dst_path = Path(dst)
        # Allow the versioned backup to succeed, then fail when updating latest.
        if dst_path == external_latest or ".latest-" in dst_path.name:
            raise OSError("simulated external drive disconnect")
        return real_copy2(src, dst, *args, **kwargs)

    with patch("app.distributed.manifest_replication.shutil.copy2", side_effect=fail_on_latest_copy):
        assert asyncio.run(replicator._backup_to_external_drive()) is False

    # The previous good latest backup must still be intact and readable.
    assert external_latest.exists()
    assert _read_synced_game_ids(external_latest) == {"prior_good_game"}


def test_recover_from_external_drive_cleans_stale_wal_and_preserves_wal_in_bak(
    tmp_path: Path,
) -> None:
    """Restoring from external backup must not let stale local -wal replay over it."""
    local_db = tmp_path / "data_manifest.db"
    _create_manifest_db(local_db, ["old_base"], wal_only_ids=["stale_wal_row"])

    backup_dir = tmp_path / "external"
    backup_dir.mkdir()
    external_backup = backup_dir / "data_manifest.db"
    _create_manifest_db(external_backup, ["good_external_game"])

    replicator = ManifestReplicator(
        local_manifest_path=local_db,
        replica_hosts=[],
        external_backup_path=external_backup,
    )

    assert asyncio.run(replicator.recover_from_external_drive()) is True

    # Stale local -wal must NOT replay over the restored manifest DB.
    assert _read_synced_game_ids(local_db) == {"good_external_game"}
    wal_path = Path(f"{local_db}-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0

    # Pre-recovery backup must preserve both base and WAL rows from the prior local DB.
    bak_path = local_db.with_suffix(".db.bak")
    assert bak_path.exists()
    assert _read_synced_game_ids(bak_path) == {"old_base", "stale_wal_row"}


def test_recover_from_host_stages_before_replacing_and_cleans_stale_wal(tmp_path: Path) -> None:
    """Failed rsync must leave local DB untouched; successful rsync must clear stale -wal."""
    local_db = tmp_path / "data_manifest.db"
    _create_manifest_db(local_db, ["local_base"], wal_only_ids=["stale_local_wal"])

    remote_source = tmp_path / "remote_manifest.db"
    _create_manifest_db(remote_source, ["replica_game_1", "replica_game_2"])

    host = ReplicaHost(name="replica-1", ssh_host="192.0.2.10", remote_path="/remote/data_manifest.db")
    replicator = ManifestReplicator(local_manifest_path=local_db, replica_hosts=[host])

    # Case 1: rsync writes corrupt bytes and exits non-zero -> local DB must NOT be modified.
    async def fake_failed_rsync(cmd: str, **_kwargs):
        dest_token = cmd.strip().split()[-1]
        Path(dest_token).write_bytes(b"corrupt-partial-rsync-output")
        proc = AsyncMock()
        proc.returncode = 23
        proc.communicate = AsyncMock(return_value=(b"", b"partial transfer"))
        return proc

    with patch("asyncio.create_subprocess_shell", side_effect=fake_failed_rsync):
        assert asyncio.run(replicator._recover_from_host(host)) is False

    # Local DB and its WAL must remain completely intact!
    assert _read_synced_game_ids(local_db) == {"local_base", "stale_local_wal"}

    # Re-create WAL state so we also test stale-WAL cleanup on a successful recovery.
    _create_manifest_db(local_db, ["local_base2"], wal_only_ids=["stale_local_wal2"])

    async def fake_ok_rsync(cmd: str, **_kwargs):
        dest_token = cmd.strip().split()[-1]
        Path(dest_token).write_bytes(remote_source.read_bytes())
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    with patch("asyncio.create_subprocess_shell", side_effect=fake_ok_rsync):
        assert asyncio.run(replicator._recover_from_host(host)) is True

    assert _read_synced_game_ids(local_db) == {"replica_game_1", "replica_game_2"}
    wal_path = Path(f"{local_db}-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0


def test_replicate_to_host_sends_wal_complete_snapshot(tmp_path: Path) -> None:
    """Replicating a WAL-mode local manifest must ship uncheckpointed WAL rows to replicas."""
    local_db = tmp_path / "data_manifest.db"
    _create_manifest_db(local_db, ["base_row"], wal_only_ids=["wal_row"])

    host = ReplicaHost(name="replica-1", ssh_host="192.0.2.10", remote_path="/remote/data_manifest.db")
    replicator = ManifestReplicator(local_manifest_path=local_db, replica_hosts=[host])

    captured_remote = tmp_path / "received_by_remote.db"

    async def fake_subprocess(cmd: str, **_kwargs):
        proc = AsyncMock()
        proc.returncode = 0
        if cmd.startswith("ssh ") and "mkdir -p" in cmd:
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc
        if cmd.startswith("rsync "):
            tokens = cmd.strip().split()
            src_token = tokens[-2]
            captured_remote.write_bytes(Path(src_token).read_bytes())
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc
        if "sha256sum" in cmd:
            digest = replicator._compute_checksum(captured_remote)
            proc.communicate = AsyncMock(return_value=(f"{digest}\n".encode(), b""))
            return proc
        raise AssertionError(f"Unexpected command: {cmd}")

    with patch("asyncio.create_subprocess_shell", side_effect=fake_subprocess):
        assert asyncio.run(replicator._replicate_to_host(host)) is True

    assert captured_remote.exists()
    assert _read_synced_game_ids(captured_remote) == {"base_row", "wal_row"}


def test_recover_from_external_drive_spares_healthy_local_and_recovers_corrupt_local(
    tmp_path: Path,
) -> None:
    """Bad external backup must leave healthy local untouched; corrupt local still recovers."""
    local_db = tmp_path / "data_manifest.db"
    _create_manifest_db(local_db, ["healthy_base"], wal_only_ids=["healthy_wal"])

    backup_dir = tmp_path / "external"
    backup_dir.mkdir()
    bad_external = backup_dir / "bad_manifest.db"
    bad_external.write_bytes(b"not-a-sqlite-db")

    replicator_bad = ManifestReplicator(
        local_manifest_path=local_db,
        replica_hosts=[],
        external_backup_path=bad_external,
    )
    assert asyncio.run(replicator_bad.recover_from_external_drive()) is False
    assert _read_synced_game_ids(local_db) == {"healthy_base", "healthy_wal"}

    # Now corrupt local_db and verify recovery from a good external backup still succeeds
    # and saves the corrupt bytes to .db.bak.
    good_external = backup_dir / "good_manifest.db"
    _create_manifest_db(good_external, ["recovered_game"])
    local_db.write_bytes(b"corrupt-local-manifest")
    Path(f"{local_db}-wal").unlink(missing_ok=True)

    replicator_good = ManifestReplicator(
        local_manifest_path=local_db,
        replica_hosts=[],
        external_backup_path=good_external,
    )
    assert asyncio.run(replicator_good.recover_from_external_drive()) is True
    assert _read_synced_game_ids(local_db) == {"recovered_game"}
    assert local_db.with_suffix(".db.bak").read_bytes() == b"corrupt-local-manifest"


def test_replicate_then_add_local_wal_rows_recover_if_needed_leaves_local_alone(
    tmp_path: Path,
) -> None:
    """Replicate a WAL DB, add local rows, restart: recover_if_needed must keep local DB."""
    import os
    import shutil

    local_db = tmp_path / "data_manifest.db"
    wal_path = Path(f"{local_db}-wal")

    # Create a WAL-mode DB with enough uncheckpointed WAL rows that the standalone
    # snapshot is much larger (>10%) than the raw .db file, and backdate both files
    # so snapshot creation time ("now") would otherwise look >60s newer than local.
    initial_wal_ids = [f"wal_game_{i:03d}" for i in range(250)]
    _create_manifest_db(local_db, ["base_game"], wal_only_ids=initial_wal_ids)
    old_db_mtime = time.time() - 3600.0
    old_wal_mtime = time.time() - 1800.0
    os.utime(local_db, (old_db_mtime, old_db_mtime))
    os.utime(wal_path, (old_wal_mtime, old_wal_mtime))

    host = ReplicaHost(name="replica-1", ssh_host="192.0.2.10", remote_path="/remote/data_manifest.db")
    replicator = ManifestReplicator(local_manifest_path=local_db, replica_hosts=[host])
    remote_replica = tmp_path / "remote_replica.db"

    async def fake_replicate_subprocess(cmd: str, **_kwargs):
        proc = AsyncMock()
        proc.returncode = 0
        if cmd.startswith("ssh ") and "mkdir -p" in cmd:
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc
        if cmd.startswith("rsync "):
            tokens = cmd.strip().split()
            src_token = tokens[-2]
            # rsync -az preserves source mtime (just like shutil.copy2).
            shutil.copy2(src_token, remote_replica)
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc
        if "sha256sum" in cmd:
            digest = replicator._compute_checksum(remote_replica)
            proc.communicate = AsyncMock(return_value=(f"{digest}\n".encode(), b""))
            return proc
        raise AssertionError(f"Unexpected command: {cmd}")

    with patch("asyncio.create_subprocess_shell", side_effect=fake_replicate_subprocess):
        assert asyncio.run(replicator._replicate_to_host(host)) is True

    # The shipped snapshot must carry the newest pre-copy mtime (from -wal), not "now",
    # and must be >10% larger than the raw .db file so the size rule is genuinely exercised.
    assert abs(remote_replica.stat().st_mtime - old_wal_mtime) < 2.0
    assert remote_replica.stat().st_size > local_db.stat().st_size * 1.1

    # Add more rows locally (uncheckpointed in -wal, keeping the main .db at old_db_mtime).
    conn = sqlite3.connect(str(local_db))
    try:
        conn.execute("PRAGMA wal_autocheckpoint = 0")
        now = time.time()
        for gid in ("local_new_1", "local_new_2", "local_new_3"):
            conn.execute("INSERT INTO synced_games VALUES (?, 'hex8_2p', ?)", (gid, now))
        conn.commit()
        raw_db = local_db.read_bytes()
        raw_wal = wal_path.read_bytes()
    finally:
        conn.close()
    local_db.write_bytes(raw_db)
    wal_path.write_bytes(raw_wal)
    os.utime(local_db, (old_db_mtime, old_db_mtime))

    # Simulate restart with a fresh ManifestReplicator checking the replica.
    restarted = ManifestReplicator(local_manifest_path=local_db, replica_hosts=[host])
    remote_stat = remote_replica.stat()
    remote_info = (
        restarted._compute_checksum(remote_replica),
        float(int(remote_stat.st_mtime)),
        remote_stat.st_size,
    )

    recover_mock = AsyncMock(return_value=True)
    with (
        patch.object(restarted, "_get_remote_manifest_info", new=AsyncMock(return_value=remote_info)),
        patch.object(restarted, "_recover_from_host", new=recover_mock),
    ):
        assert asyncio.run(restarted.recover_if_needed()) is False

    recover_mock.assert_not_awaited()
    assert {"base_game", "wal_game_000", "local_new_1", "local_new_2", "local_new_3"}.issubset(
        _read_synced_game_ids(local_db)
    )
