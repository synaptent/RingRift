"""Regression tests proving disk-pressure cleanup never deletes game databases.

Covers:
- app.coordination.sync_push_daemon.SyncPushDaemon._safe_cleanup / _run_cycle
- app.distributed.cluster_manifest.ClusterManifest.run_disk_cleanup
- app.utils.resource_guard.cleanup_old_games / trigger_disk_cleanup / check_disk_and_cleanup
"""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.coordination.auto_sync_daemon import AutoSyncConfig, AutoSyncDaemon
from app.coordination.sync_push_daemon import SyncPushConfig, SyncPushDaemon, reset_sync_push_daemon
from app.distributed.cluster_manifest import (
    ClusterManifest,
    DiskCleanupPolicy,
    NodeCapacity,
    SyncReceipt,
    reset_cluster_manifest,
)
from app.utils import resource_guard


def _make_game_db(db_path: Path, game_ids: list[str]) -> bytes:
    """Create a real SQLite game database with games and return its exact bytes."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                metadata_json TEXT
            )
            """
        )
        for gid in game_ids:
            conn.execute(
                "INSERT INTO games VALUES (?, 'hex8', 2, '{\"quality_score\": 0.2}')",
                (gid,),
            )
        conn.commit()
    finally:
        conn.close()
    return db_path.read_bytes()


def _read_game_ids(db_path: Path) -> list[str]:
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        return [r[0] for r in conn.execute("SELECT game_id FROM games ORDER BY game_id").fetchall()]
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_sync_push_daemon_never_deletes_db_even_with_manifest_receipts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """SyncPushDaemon must report space and keep DBs, sidecars, and receipts even with N+ receipts."""
    reset_sync_push_daemon()
    reset_cluster_manifest()
    manifest = ClusterManifest(db_path=tmp_path / "data" / "coordination" / "cluster_manifest.db")
    try:
        games_dir = tmp_path / "data" / "games"
        db_path = games_dir / "selfplay_001.db"
        orig_bytes = _make_game_db(db_path, ["g1", "g2"])
        wal_path = Path(f"{db_path}-wal")
        shm_path = Path(f"{db_path}-shm")
        wal_bytes = b"wal-payload"
        shm_bytes = b"shm-payload"
        wal_path.write_bytes(wal_bytes)
        shm_path.write_bytes(shm_bytes)

        # Register 2 verified receipts in manifest without any actual remote copy
        for node in ("node-a", "node-b"):
            manifest.register_sync_receipt(
                SyncReceipt(
                    file_path=str(db_path),
                    file_checksum="deadbeef",
                    synced_to=node,
                    synced_at=time.time(),
                    verified=True,
                    file_size=len(orig_bytes),
                    source_node="local",
                )
            )
        assert manifest.is_safe_to_delete(str(db_path), min_copies=2) is True

        config = SyncPushConfig(
            enabled=True,
            data_dir=str(games_dir),
            push_threshold_percent=50.0,
            urgent_threshold_percent=70.0,
            cleanup_threshold_percent=75.0,
            min_copies_before_delete=2,
        )
        daemon = SyncPushDaemon(config)
        daemon._manifest = manifest

        with caplog.at_level(logging.INFO):
            deleted = await daemon._safe_cleanup()

        assert deleted == 0
        assert db_path.exists() and db_path.read_bytes() == orig_bytes
        assert wal_path.exists() and wal_path.read_bytes() == wal_bytes
        assert shm_path.exists() and shm_path.read_bytes() == shm_bytes
        assert _read_game_ids(db_path) == ["g1", "g2"]
        assert len(manifest.get_sync_receipts(str(db_path))) == 2
        assert "selfplay_001.db" in caplog.text

        # Full disk cycle still pushes urgently even though cleanup deletes nothing
        with (
            patch.object(daemon, "_get_disk_usage", return_value=85.0),
            patch.object(daemon, "_discover_coordinator", new_callable=AsyncMock),
            patch.object(daemon, "_push_pending_files", new_callable=AsyncMock, return_value=1) as mock_push,
        ):
            await daemon._run_cycle()
            mock_push.assert_awaited_once_with(urgent=True)
        assert db_path.exists() and db_path.read_bytes() == orig_bytes
    finally:
        manifest.close()
        reset_cluster_manifest()
        reset_sync_push_daemon()


def test_cluster_manifest_run_disk_cleanup_keeps_databases_and_training_files(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """run_disk_cleanup must never delete .db files (or -wal/-shm) or .npz training files."""
    reset_cluster_manifest()
    manifest = ClusterManifest(db_path=tmp_path / "data" / "coordination" / "cluster_manifest.db")
    try:
        games_dir = tmp_path / "data" / "games"
        training_dir = tmp_path / "data" / "training"
        training_dir.mkdir(parents=True, exist_ok=True)

        old_db = games_dir / "old_selfplay.db"
        orig_db_bytes = _make_game_db(old_db, ["g1", "g2", "g3"])
        wal_path = Path(f"{old_db}-wal")
        shm_path = Path(f"{old_db}-shm")
        wal_path.write_bytes(b"wal-data")
        shm_path.write_bytes(b"shm-data")

        old_npz = training_dir / "old_hex8_2p.npz"
        old_npz.write_bytes(b"N" * 8192)

        old_mtime = time.time() - (20 * 86400)
        os.utime(old_db, (old_mtime, old_mtime))
        os.utime(old_npz, (old_mtime, old_mtime))

        for node in ("n1", "n2", "n3"):
            manifest.register_game("g1", node, str(old_db), "hex8", 2)
            manifest.register_npz(str(old_npz), node)

        policy = DiskCleanupPolicy(
            trigger_usage_percent=70.0,
            min_age_days=1,
            min_replicas_before_delete=2,
        )

        high_capacity = NodeCapacity(
            node_id=manifest.node_id,
            total_bytes=100_000,
            used_bytes=85_000,
            free_bytes=15_000,
            usage_percent=85.0,
        )

        with (
            patch.object(manifest, "update_local_capacity", return_value=high_capacity),
            caplog.at_level(logging.INFO),
        ):
            result = manifest.run_disk_cleanup(policy=policy, data_dir=games_dir)

        assert result.triggered is True
        assert result.databases_reported == 1
        assert old_db.exists() and old_db.read_bytes() == orig_db_bytes
        assert wal_path.exists() and wal_path.read_bytes() == b"wal-data"
        assert shm_path.exists() and shm_path.read_bytes() == b"shm-data"
        assert _read_game_ids(old_db) == ["g1", "g2", "g3"]
        assert "old_selfplay.db" in caplog.text
        # The -wal file keeps the database from being read, so no game count may be claimed
        assert "0 games" not in caplog.text

        # A training file can come from games whose moves are lost, so it stays too
        assert old_npz.read_bytes() == b"N" * 8192
        assert result.npz_reported == 1
        assert "old_hex8_2p.npz" in caplog.text
    finally:
        manifest.close()
        reset_cluster_manifest()


@pytest.mark.asyncio
async def test_auto_sync_daemon_still_pauses_sync_on_full_disk(tmp_path: Path) -> None:
    """When disk stays full because DBs are kept, AutoSyncDaemon._check_disk_capacity still returns False."""
    reset_cluster_manifest()
    manifest = ClusterManifest(db_path=tmp_path / "data" / "coordination" / "cluster_manifest.db")
    try:
        games_dir = tmp_path / "data" / "games"
        old_db = games_dir / "old_selfplay.db"
        orig_bytes = _make_game_db(old_db, ["g1"])
        old_mtime = time.time() - (20 * 86400)
        os.utime(old_db, (old_mtime, old_mtime))
        for node in ("n1", "n2", "n3"):
            manifest.register_game("g1", node, str(old_db), "hex8", 2)

        with patch.object(AutoSyncDaemon, "_detect_provider", return_value="local"):
            daemon = AutoSyncDaemon(
                config=AutoSyncConfig(
                    max_disk_usage_percent=70.0,
                    target_disk_usage_percent=60.0,
                    auto_cleanup_enabled=True,
                )
            )
        daemon._cluster_manifest = manifest

        full_capacity = NodeCapacity(
            node_id=manifest.node_id,
            total_bytes=100_000,
            used_bytes=92_000,
            free_bytes=8_000,
            usage_percent=92.0,
        )
        with patch.object(manifest, "update_local_capacity", return_value=full_capacity):
            can_sync = await daemon._check_disk_capacity()

        assert can_sync is False
        assert old_db.exists() and old_db.read_bytes() == orig_bytes
    finally:
        manifest.close()
        reset_cluster_manifest()


def test_resource_guard_cleanup_old_games_keeps_synced_dbs_while_cleaning_tmp_and_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """cleanup_old_games and EMERGENCY trigger_disk_cleanup never delete synced DBs, but still clean tmp/logs."""
    synced_dir = tmp_path / "data" / "games" / "synced" / "node1"
    ancient_db = synced_dir / "ancient.db"
    recent_db = synced_dir / "recent.db"
    ancient_bytes = _make_game_db(ancient_db, ["a1"])
    recent_bytes = _make_game_db(recent_db, ["r1", "r2"])

    old_40d = time.time() - (40 * 86400)
    old_20d = time.time() - (20 * 86400)
    os.utime(ancient_db, (old_40d, old_40d))
    os.utime(recent_db, (old_20d, old_20d))

    # Non-database files that SHOULD still be cleaned under EMERGENCY pressure
    tmp_file = tmp_path / "scratch.tmp"
    tmp_file.write_text("temporary")
    two_hours_ago = time.time() - 7200
    os.utime(tmp_file, (two_hours_ago, two_hours_ago))

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    old_log = logs_dir / "worker.log"
    old_log.write_text("old log line\n")
    ten_days_ago = time.time() - (10 * 86400)
    os.utime(old_log, (ten_days_ago, ten_days_ago))
    # Recorded games next to the logs and half-finished copies must stay
    game_files = [
        logs_dir / name for name in ("soak.log.jsonl", "soak.log.jsonl.gz", "games.log.db", "games.log.sqlite")
    ] + [tmp_path / name for name in ("x.db.tmp", "~x.db", "soak.jsonl.tmp", "soak.jsonl.part")]
    for game_file in game_files:
        game_file.write_text("recorded games")
        os.utime(game_file, (ten_days_ago, ten_days_ago))

    with (
        patch.object(resource_guard, "get_ai_service_root", return_value=tmp_path),
        caplog.at_level(logging.INFO),
    ):
        files_30, bytes_30 = resource_guard.cleanup_old_games(keep_days=30)
        assert (files_30, bytes_30) == (0, 0)

        files_14, bytes_14 = resource_guard.cleanup_old_games(keep_days=14)
        assert (files_14, bytes_14) == (0, 0)

        resource_guard.trigger_disk_cleanup(resource_guard.DiskPressureLevel.EMERGENCY)

        # Full-disk check still returns disk_ok=False and EMERGENCY level
        with patch.object(resource_guard, "get_disk_usage", return_value=(95.0, 0.5, 100.0)):
            disk_ok, level = resource_guard.check_disk_and_cleanup(required_gb=2.0, auto_cleanup=True)
            assert disk_ok is False
            assert level == resource_guard.DiskPressureLevel.EMERGENCY

    # Databases and contents are completely preserved
    assert ancient_db.exists() and ancient_db.read_bytes() == ancient_bytes
    assert _read_game_ids(ancient_db) == ["a1"]
    assert recent_db.exists() and recent_db.read_bytes() == recent_bytes
    assert _read_game_ids(recent_db) == ["r1", "r2"]
    assert "synced" in caplog.text.lower()

    # Temp and log cleanup stayed intact
    assert not tmp_file.exists()
    assert not old_log.exists()
    assert all(game_file.read_text() == "recorded games" for game_file in game_files)
