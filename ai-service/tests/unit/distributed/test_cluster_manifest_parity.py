"""Parity & regression tests for app.distributed.cluster_manifest.

Covers 12 concrete runtime & data-safety bugs:
1. run_disk_cleanup() ZeroDivisionError on total_bytes=0 and negative final_usage_percent clamp.
2. SQL LIKE wildcard injection & substring collisions in _get_db_replication_count, _get_npz_replication_count, and get_torrent_for_file.
3. find_across_all_sources() and get_games_by_node_and_config() crashes/mis-parses on multi-underscore & invalid config_keys.
4. find_across_all_sources() misclassifying virtual "s3"/"owc" database rows as DataSource.P2P.
5. get_cluster_stats() emitting None key in games_by_config when num_players IS NULL.
6. _analyze_database_for_cleanup() dropping exact 0.0 quality_score back to 0.5.
7. CleanupCandidate.cleanup_priority NaN propagation & negative age_days on future mtime clock skew.
8. Corrupt JSON resilience across torrent registry methods.
9. Malformed payload resilience in import_remote_state() and real-time event handlers.
10. Fail-closed bounds in is_safe_to_delete(min_copies<=0) and get_pending_sync_files(NaN/negative max_age_hours).
11. _init_db() SQLite connection cleanup on migration failure & thread-safe reset_cluster_manifest().
12. Unknown DataSource resilience in find_external_storage_for_config() and non-positive min_seeders guard in get_well_seeded_torrents().
"""

from __future__ import annotations

import math
import os
import sqlite3
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.distributed.cluster_manifest import (
    CleanupCandidate,
    ClusterManifest,
    DataSource,
    DataType,
    DiskCleanupPolicy,
    NodeCapacity,
    _cluster_manifest_lock,
    reset_cluster_manifest,
)


@pytest.fixture
def manifest(tmp_path: Path):
    """Create an isolated ClusterManifest backed by tmp_path."""
    reset_cluster_manifest()
    m = ClusterManifest(db_path=tmp_path / "data" / "cluster_manifest.db")
    yield m
    m.close()
    reset_cluster_manifest()


def test_run_disk_cleanup_dry_run_guards_zero_total_bytes_and_negative_usage(
    manifest: ClusterManifest, tmp_path: Path
) -> None:
    """run_disk_cleanup(dry_run=True) must never divide by zero, report negative usage, or count DB deletes."""
    games_dir = tmp_path / "games"
    games_dir.mkdir(parents=True, exist_ok=True)
    old_db = games_dir / "old_selfplay.db"
    old_db.write_bytes(b"x" * 4096)
    old_mtime = time.time() - (20 * 86400)
    os.utime(old_db, (old_mtime, old_mtime))

    training_dir = tmp_path / "training"
    training_dir.mkdir(parents=True, exist_ok=True)
    old_npz = training_dir / "old_hex8_2p.npz"
    old_npz.write_bytes(b"z" * 4096)
    os.utime(old_npz, (old_mtime, old_mtime))

    for node in ("n1", "n2", "n3"):
        manifest.register_game("g1", node, str(old_db), "hex8", 2)
        manifest.register_npz(str(old_npz), node)

    policy = DiskCleanupPolicy(
        trigger_usage_percent=70.0,
        target_usage_percent=50.0,
        min_age_days=1,
        min_replicas_before_delete=3,
        dry_run=True,
    )

    # Case 1: total_bytes == 0 with negative free_bytes would previously ZeroDivisionError
    with patch.object(
        manifest,
        "update_local_capacity",
        return_value=NodeCapacity(
            node_id=manifest.node_id,
            total_bytes=0,
            used_bytes=0,
            free_bytes=-1,
            usage_percent=85.0,
        ),
    ):
        res_zero = manifest.run_disk_cleanup(policy=policy, data_dir=games_dir)
    assert res_zero.triggered is True
    assert res_zero.databases_deleted == 0
    assert res_zero.npz_deleted == 1
    assert 0.0 <= res_zero.final_usage_percent <= 100.0

    # Case 2: bytes_freed > total_bytes must clamp final_usage_percent to >= 0.0
    with patch.object(
        manifest,
        "update_local_capacity",
        return_value=NodeCapacity(
            node_id=manifest.node_id,
            total_bytes=1000,
            used_bytes=800,
            free_bytes=200,
            usage_percent=80.0,
        ),
    ):
        res_clamp = manifest.run_disk_cleanup(policy=policy, data_dir=games_dir)
    assert res_clamp.databases_deleted == 0
    assert res_clamp.npz_deleted == 1
    assert res_clamp.bytes_freed >= 4096
    assert res_clamp.final_usage_percent == 0.0


def test_replication_count_and_torrent_lookup_escape_like_wildcards_and_boundary(
    manifest: ClusterManifest,
) -> None:
    """Replication counts & torrent lookup must not inflate on suffix substrings or SQL LIKE wildcards."""
    # Register games in similarly named DBs that must NOT match hex8_2p.db
    manifest.register_game("g1", "n1", "/data/canonical_hex8_2p.db")
    manifest.register_game("g2", "n2", "/data/canonical_hex8_2p.db")
    manifest.register_game("g3", "n3", "/data/hex8X2p.db")  # '_' wildcard trap!

    assert manifest._get_db_replication_count(Path("/tmp/hex8_2p.db")) == 0

    # Same for NPZ replication count
    manifest.register_npz("/data/backup_hex8_2p.npz", "n1")
    manifest.register_npz("/data/hex8X2p.npz", "n2")
    assert manifest._get_npz_replication_count(Path("/tmp/hex8_2p.npz")) == 0

    # Exact path-boundary match must still work
    manifest.register_game("g4", "n4", "/remote/dir/hex8_2p.db")
    manifest.register_game("g5", "n5", "hex8_2p.db")
    assert manifest._get_db_replication_count(Path("/tmp/hex8_2p.db")) == 2

    # Torrent lookup must escape '_' wildcard
    manifest.register_torrent("a" * 40, "data/hex8X2p.db", "data/hex8X2p.torrent")
    assert manifest.get_torrent_for_file("hex8_2p.db") is None


def test_find_across_all_sources_and_games_by_node_handle_multi_word_and_invalid_config_key(
    manifest: ClusterManifest,
) -> None:
    """Multi-underscore board types and malformed config_keys must not crash or mis-parse."""
    # Malformed config key must not raise ValueError
    empty = manifest.find_across_all_sources("invalid_config_key")
    assert all(len(v) == 0 for v in empty.values())

    # Multi-underscore board_type e.g. hex_v2_2p
    manifest.register_game("g-multi", "node-1", "/data/hex_v2.db", board_type="hex_v2", num_players=2)
    counts = manifest.get_games_by_node_and_config("hex_v2_2p")
    assert counts == {"node-1": 1}

    manifest.register_database(
        db_path="/data/hex_v2.db",
        node_id="node-1",
        board_type="hex_v2",
        num_players=2,
        config_key="hex_v2_2p",
        game_count=42,
    )
    sources = manifest.find_across_all_sources("hex_v2_2p")
    assert any(loc["db_path"] == "/data/hex_v2.db" for loc in sources[DataSource.P2P])


def test_find_across_all_sources_routes_virtual_s3_and_owc_nodes_out_of_p2p(
    manifest: ClusterManifest,
) -> None:
    """Virtual node_ids 's3' and 'owc' registered via upload events must not be misclassified as P2P."""
    manifest.register_database(
        db_path="s3/games/hex8_2p.db",
        node_id="s3",
        board_type="hex8",
        num_players=2,
        config_key="hex8_2p",
        game_count=100,
    )
    manifest.register_database(
        db_path="/Volumes/OWC/hex8_2p.db",
        node_id="owc",
        board_type="hex8",
        num_players=2,
        config_key="hex8_2p",
        game_count=200,
    )

    sources = manifest.find_across_all_sources("hex8_2p")
    assert sources[DataSource.P2P] == []
    assert any(loc.get("s3_key") == "s3/games/hex8_2p.db" for loc in sources[DataSource.S3])
    assert any(loc.get("owc_path") == "/Volumes/OWC/hex8_2p.db" for loc in sources[DataSource.OWC])


def test_get_cluster_stats_excludes_null_num_players_from_games_by_config(
    manifest: ClusterManifest,
) -> None:
    """games_by_config must never contain a None key when num_players is NULL."""
    manifest.register_game("g-partial", "node-a", "/data/a.db", board_type="hex8", num_players=None)
    manifest.register_game("g-complete", "node-a", "/data/b.db", board_type="hex8", num_players=2)

    stats = manifest.get_cluster_stats()
    assert None not in stats["games_by_config"]
    assert stats["games_by_config"] == {"hex8_2p": 1}


def test_analyze_database_for_cleanup_preserves_zero_quality_score(
    manifest: ClusterManifest, tmp_path: Path
) -> None:
    """Exact 0.0 quality_score in game DB metadata must be preserved instead of falling back to 0.5."""
    db_path = tmp_path / "low_quality.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE games (board_type TEXT, num_players INTEGER, metadata_json TEXT)")
    conn.execute(
        "INSERT INTO games VALUES (?, ?, ?)",
        ("hex8", 2, '{"quality_score": 0.0}'),
    )
    conn.commit()
    conn.close()

    old_mtime = time.time() - (15 * 86400)
    os.utime(db_path, (old_mtime, old_mtime))

    for node in ("n1", "n2", "n3"):
        manifest.register_game("g1", node, str(db_path), "hex8", 2)

    policy = DiskCleanupPolicy(min_age_days=1, min_replicas_before_delete=3)
    candidate = manifest._analyze_database_for_cleanup(db_path, time.time(), 86400.0, policy)
    assert candidate is not None
    assert candidate.quality_score == 0.0


def test_cleanup_candidate_priority_guards_nan_and_negative_age() -> None:
    """NaN or negative age/quality must produce finite, well-ordered cleanup_priority."""
    nan_cand = CleanupCandidate(
        path=Path("/tmp/nan.db"),
        data_type=DataType.GAME,
        size_bytes=1024,
        age_days=float("nan"),
        quality_score=float("nan"),
        replication_count=-5,
    )
    neg_cand = CleanupCandidate(
        path=Path("/tmp/future.db"),
        data_type=DataType.GAME,
        size_bytes=1024,
        age_days=-30.0,
        quality_score=0.5,
        replication_count=0,
    )
    assert math.isfinite(nan_cand.cleanup_priority)
    assert math.isfinite(neg_cand.cleanup_priority)
    assert neg_cand.cleanup_priority >= 0.0


def test_torrent_methods_survive_corrupt_json_rows(manifest: ClusterManifest) -> None:
    """Corrupt seeders/web_seeds JSON in torrent_metadata must not crash torrent queries or updates."""
    now = time.time()
    info_hash = "b" * 40
    with manifest._connection() as conn:
        conn.execute(
            """
            INSERT INTO torrent_metadata
            (info_hash, file_path, torrent_path, file_size, piece_size, piece_count,
             seeders, web_seeds, created_at, last_seen)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (info_hash, "data/a.db", "data/a.torrent", 100, 262144, 1, "{corrupt", '"not-list"', now, now),
        )
        conn.commit()

    meta = manifest.get_torrent(info_hash)
    assert meta is not None
    assert meta.seeders == []
    assert meta.web_seeds == []
    assert manifest.get_torrent_seeders(info_hash) == []
    assert len(manifest.list_all_torrents()) == 1
    assert manifest.add_seeder(info_hash, "node-x") is True
    assert manifest.get_torrent_seeders(info_hash) == ["node-x"]
    assert manifest.remove_seeder(info_hash, "node-x") is True


@pytest.mark.asyncio
async def test_import_remote_state_and_event_handlers_handle_malformed_payloads(
    manifest: ClusterManifest,
) -> None:
    """Malformed remote gossip entries & event payloads must be skipped without aborting valid data."""
    assert manifest.import_remote_state(None) == 0  # type: ignore[arg-type]

    imported = manifest.import_remote_state(
        {
            "node_id": "remote-1",
            "games": [
                {"missing_keys": True},
                "not-a-dict",
                {"game_id": "valid-g1", "db_path": "/data/valid.db"},
            ],
            "models": [{"no_path": True}],
            "npz_files": [None],
            "checkpoints": [{}],
            "capacity": "bad-capacity",
        }
    )
    assert imported == 1
    assert len(manifest.find_game("valid-g1")) == 1

    # Event handlers must survive None / non-dict payloads & bad items in backup_details
    await manifest._on_new_games_available(None)
    await manifest._on_s3_upload(None)
    await manifest._on_owc_upload(None)
    await manifest._on_backup_completed(
        {
            "success": True,
            "backup_details": [
                "not-a-dict",
                {
                    "config_key": "hex8_2p",
                    "s3_key": "games/hex8_2p.db",
                    "s3_bucket": "test-bucket",
                    "game_count": 77,
                },
            ],
        }
    )
    ext = manifest.find_external_storage_for_config("hex8_2p")
    assert len(ext) == 1
    assert ext[0].game_count == 77


def test_is_safe_to_delete_and_pending_sync_files_fail_closed_on_invalid_bounds(
    manifest: ClusterManifest, tmp_path: Path
) -> None:
    """is_safe_to_delete(min_copies<=0) must return False; invalid max_age_hours must return []."""
    assert manifest.is_safe_to_delete("never_synced.db", min_copies=0) is False
    assert manifest.is_safe_to_delete("never_synced.db", min_copies=-2) is False

    games_dir = tmp_path / "pending_games"
    games_dir.mkdir(parents=True, exist_ok=True)
    active_db = games_dir / "active.db"
    active_db.write_bytes(b"writing")

    assert manifest.get_pending_sync_files(max_age_hours=float("nan"), data_dir=games_dir) == []
    assert manifest.get_pending_sync_files(max_age_hours=-1.0, data_dir=games_dir) == []


def test_init_db_closes_connection_on_migration_error_and_reset_uses_lock(
    tmp_path: Path,
) -> None:
    """_init_db() must close its SQLite connection if migration raises; reset_cluster_manifest() must lock."""
    db_path = tmp_path / "fail_init.db"
    real_conn = sqlite3.connect(db_path)
    close_called = False

    class _SpyConn:
        def __getattr__(self, name):
            return getattr(real_conn, name)

        def close(self):
            nonlocal close_called
            close_called = True
            real_conn.close()

    spy = _SpyConn()
    with (
        patch("app.distributed.cluster_manifest.sqlite3.connect", return_value=spy),
        patch.object(ClusterManifest, "_migrate_schema", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError, match="boom"),
    ):
        ClusterManifest(db_path=db_path)
    assert close_called is True

    # reset_cluster_manifest() must synchronize on _cluster_manifest_lock
    entered = threading.Event()
    finished = threading.Event()
    with _cluster_manifest_lock:
        def _run_reset():
            entered.set()
            reset_cluster_manifest()
            finished.set()

        t = threading.Thread(target=_run_reset)
        t.start()
        assert entered.wait(timeout=2.0)
        time.sleep(0.05)
        assert not finished.is_set(), "reset_cluster_manifest() did not acquire _cluster_manifest_lock"
    t.join(timeout=2.0)
    assert finished.is_set()


def test_external_storage_skips_unknown_source_and_well_seeded_guards_non_positive(
    manifest: ClusterManifest,
) -> None:
    """Unknown DataSource rows must be skipped cleanly; min_seeders <= 0 must not return unseeded torrents."""
    now = time.time()
    manifest.register_s3_location("games/ok.db", "hex8_2p", game_count=10, s3_bucket="b")
    with manifest._connection() as conn:
        conn.execute(
            """
            INSERT INTO external_storage_locations
            (config_key, source, path, game_count, file_size, board_type, num_players,
             registered_at, last_verified, s3_bucket, owc_host)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
            """,
            ("hex8_2p", "future_tape_store", "/tape/1", 99, 0, "hex8", 2, now, now),
        )
        conn.commit()

    entries = manifest.find_external_storage_for_config("hex8_2p")
    assert len(entries) == 1
    assert entries[0].source == DataSource.S3

    manifest.register_torrent("c" * 40, "data/c.db", "data/c.torrent")
    manifest.remove_seeder("c" * 40, manifest.node_id)
    assert manifest.get_well_seeded_torrents(min_seeders=0) == []
    assert manifest.get_well_seeded_torrents(min_seeders=-1) == []
