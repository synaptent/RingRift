"""Regression & parity tests for DataLocationRegistry & RegistryCache.

Covers data-preservation, cache invalidation/aliasing/concurrency,
peer-sync hardening, checkpoint best-marking safety, partial DB filters,
and SQLite limit/schema edge cases.
"""

from __future__ import annotations

import math
import sqlite3
import tempfile
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from app.distributed.data_location_registry import (
    CacheEntry,
    DataLocationRegistry,
    RegistryCache,
)


@pytest.fixture
def temp_db_path() -> Generator[Path, None, None]:
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir) / "parity_manifest.db"


@pytest.fixture
def connection_factory(temp_db_path: Path):
    conn = sqlite3.connect(str(temp_db_path))
    cursor = conn.cursor()
    cursor.executescript(
        """
        CREATE TABLE IF NOT EXISTS game_locations (
            game_id TEXT NOT NULL,
            node_id TEXT NOT NULL,
            db_path TEXT NOT NULL,
            board_type TEXT,
            num_players INTEGER,
            engine_mode TEXT,
            registered_at REAL NOT NULL,
            last_seen REAL NOT NULL,
            is_consolidated INTEGER DEFAULT 0,
            consolidated_at REAL DEFAULT 0,
            canonical_db TEXT,
            PRIMARY KEY (game_id, node_id)
        );
        CREATE TABLE IF NOT EXISTS model_locations (
            model_path TEXT NOT NULL,
            node_id TEXT NOT NULL,
            board_type TEXT,
            num_players INTEGER,
            model_version TEXT,
            file_size INTEGER DEFAULT 0,
            registered_at REAL NOT NULL,
            last_seen REAL NOT NULL,
            PRIMARY KEY (model_path, node_id)
        );
        CREATE TABLE IF NOT EXISTS npz_locations (
            npz_path TEXT NOT NULL,
            node_id TEXT NOT NULL,
            board_type TEXT,
            num_players INTEGER,
            sample_count INTEGER DEFAULT 0,
            file_size INTEGER DEFAULT 0,
            registered_at REAL NOT NULL,
            last_seen REAL NOT NULL,
            PRIMARY KEY (npz_path, node_id)
        );
        CREATE TABLE IF NOT EXISTS checkpoint_locations (
            checkpoint_path TEXT NOT NULL,
            node_id TEXT NOT NULL,
            config_key TEXT,
            board_type TEXT,
            num_players INTEGER,
            epoch INTEGER DEFAULT 0,
            step INTEGER DEFAULT 0,
            loss REAL DEFAULT 0.0,
            file_size INTEGER DEFAULT 0,
            is_best INTEGER DEFAULT 0,
            registered_at REAL NOT NULL,
            last_seen REAL NOT NULL,
            PRIMARY KEY (checkpoint_path, node_id)
        );
        CREATE TABLE IF NOT EXISTS database_locations (
            db_path TEXT NOT NULL,
            node_id TEXT NOT NULL,
            board_type TEXT,
            num_players INTEGER,
            config_key TEXT,
            game_count INTEGER DEFAULT 0,
            file_size INTEGER DEFAULT 0,
            engine_mode TEXT,
            registered_at REAL NOT NULL,
            last_seen REAL NOT NULL,
            PRIMARY KEY (db_path, node_id)
        );
        CREATE TABLE IF NOT EXISTS node_capacity (
            node_id TEXT PRIMARY KEY,
            total_bytes INTEGER DEFAULT 0,
            used_bytes INTEGER DEFAULT 0,
            free_bytes INTEGER DEFAULT 0,
            usage_percent REAL DEFAULT 0.0,
            last_updated REAL NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    @contextmanager
    def factory() -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(str(temp_db_path))
        try:
            yield connection
        finally:
            connection.close()

    return factory


@pytest.fixture
def registry(temp_db_path: Path, connection_factory) -> DataLocationRegistry:
    return DataLocationRegistry(
        db_path=temp_db_path,
        connection_factory=connection_factory,
        node_id="local-node",
    )


def test_reregistering_consolidated_game_preserves_consolidation_and_registered_at(
    registry: DataLocationRegistry,
) -> None:
    """Re-registering a consolidated game (single or batch) must not wipe consolidation state."""
    registry.register_game("g-cons", "node-1", "/db1.db", "hex8", 2)
    orig = registry.find_game("g-cons")[0]
    registry.mark_games_consolidated(["g-cons"], "/canonical_hex8_2p.db", "hex8", 2)

    time.sleep(0.01)
    # Single re-registration
    registry.register_game("g-cons", "node-1", "/db1.db", "hex8", 2)
    after_single = registry.find_game("g-cons")[0]
    assert after_single.is_consolidated is True
    assert after_single.canonical_db == "/canonical_hex8_2p.db"
    assert after_single.consolidated_at > 0
    assert after_single.registered_at == pytest.approx(orig.registered_at)

    time.sleep(0.01)
    # Batch re-registration
    registry.register_games_batch([("g-cons", "node-1", "/db1.db")], "hex8", 2)
    after_batch = registry.find_game("g-cons")[0]
    assert after_batch.is_consolidated is True
    assert after_batch.canonical_db == "/canonical_hex8_2p.db"
    assert after_batch.registered_at == pytest.approx(orig.registered_at)
    assert after_batch.last_seen > orig.registered_at


def test_register_games_batch_invalidates_game_cache(
    registry: DataLocationRegistry,
) -> None:
    """register_games_batch must invalidate previously cached find_game entries."""
    # Warm negative cache
    assert registry.find_game("g-batch-cache") == []

    registry.register_games_batch(
        [("g-batch-cache", "node-1", "/db1.db")],
        board_type="hex8",
        num_players=2,
    )
    locs = registry.find_game("g-batch-cache")
    assert len(locs) == 1
    assert locs[0].node_id == "node-1"


def test_mark_games_consolidated_invalidates_game_cache(
    registry: DataLocationRegistry,
) -> None:
    """mark_games_consolidated must invalidate cached find_game entries."""
    registry.register_game("g-cache-cons", "node-1", "/db1.db", "hex8", 2)
    # Warm positive cache with is_consolidated=False
    cached_before = registry.find_game("g-cache-cons")
    assert len(cached_before) == 1
    assert cached_before[0].is_consolidated is False

    marked = registry.mark_games_consolidated(["g-cache-cons"], "/canonical.db")
    assert marked == 1

    cached_after = registry.find_game("g-cache-cons")
    assert len(cached_after) == 1
    assert cached_after[0].is_consolidated is True
    assert cached_after[0].canonical_db == "/canonical.db"


def test_sync_model_locations_handles_malformed_entries_and_invalidates_cache(
    registry: DataLocationRegistry,
) -> None:
    """Peer sync must skip bad/NaN entries, preserve old last_seen, and invalidate caches."""
    # Warm negative caches for both model and config
    assert registry.find_model("models/peer_ok.pth") == []
    assert registry.find_models_for_config("hex8", 2) == []

    now = time.time()
    older_valid_ts = now - 600.0
    peer_locations = [
        # Valid entry with registered_at=None (previously crashed with TypeError in max())
        {
            "model_path": "models/peer_ok.pth",
            "node_id": "peer-1",
            "board_type": "hex8",
            "num_players": 2,
            "registered_at": None,
            "last_seen": older_valid_ts,
        },
        # NaN last_seen (previously bypassed age filter!)
        {
            "model_path": "models/nan.pth",
            "node_id": "peer-2",
            "board_type": "hex8",
            "num_players": 2,
            "last_seen": float("nan"),
        },
        # Missing required fields
        {"model_path": None, "node_id": "peer-3", "last_seen": now},
        {"model_path": "models/no_node.pth", "node_id": "", "last_seen": now},
        # Non-dict entry
        "bad-entry",  # type: ignore[list-item]
    ]

    synced = registry.sync_model_locations_from_peers(peer_locations)
    assert synced == 1

    # Caches must be invalidated
    found = registry.find_model("models/peer_ok.pth")
    assert len(found) == 1
    # Should NOT falsely bump last_seen to `now` when registered_at was omitted/None
    assert found[0].last_seen == pytest.approx(older_valid_ts, abs=1.0)
    assert len(registry.find_models_for_config("hex8", 2)) == 1
    assert registry.find_model("models/nan.pth") == []


def test_mark_checkpoint_as_best_invalidates_caches_and_guards_missing_target(
    registry: DataLocationRegistry,
) -> None:
    """mark_checkpoint_as_best must invalidate caches and not wipe current best if target missing."""
    registry.register_checkpoint("ckpt1.pth", "node-1", "hex8_2p", epoch=1, is_best=True)
    registry.register_checkpoint("ckpt2.pth", "node-1", "hex8_2p", epoch=5, is_best=False)

    # Warm all checkpoint caches
    assert registry.find_checkpoint("ckpt1.pth")[0].is_best is True
    assert registry.find_checkpoint("ckpt2.pth")[0].is_best is False
    assert [c.checkpoint_path for c in registry.find_checkpoints_for_config("hex8_2p", only_best=True)] == [
        "ckpt1.pth"
    ]

    # Marking a nonexistent checkpoint must NOT wipe ckpt1.pth as best!
    registry.mark_checkpoint_as_best("hex8_2p", "does_not_exist.pth")
    assert registry.find_checkpoint("ckpt1.pth")[0].is_best is True
    assert [c.checkpoint_path for c in registry.find_checkpoints_for_config("hex8_2p", only_best=True)] == [
        "ckpt1.pth"
    ]

    # Marking an existing checkpoint must switch best AND invalidate caches
    registry.mark_checkpoint_as_best("hex8_2p", "ckpt2.pth")
    assert registry.find_checkpoint("ckpt1.pth")[0].is_best is False
    assert registry.find_checkpoint("ckpt2.pth")[0].is_best is True
    assert [c.checkpoint_path for c in registry.find_checkpoints_for_config("hex8_2p", only_best=True)] == [
        "ckpt2.pth"
    ]


def test_reregistering_with_changed_config_invalidates_old_config_cache(
    registry: DataLocationRegistry,
) -> None:
    """Re-registering a model/NPZ/checkpoint under a new config must evict old config cache."""
    registry.register_model("m.pth", "node-1", "hex8", 2)
    assert len(registry.find_models_for_config("hex8", 2)) == 1
    registry.register_model("m.pth", "node-1", "square8", 4)
    assert registry.find_models_for_config("hex8", 2) == []
    assert len(registry.find_models_for_config("square8", 4)) == 1

    registry.register_npz("d.npz", "node-1", "hex8", 2, sample_count=100)
    assert len(registry.find_npz_for_config("hex8", 2)) == 1
    registry.register_npz("d.npz", "node-1", "square8", 4, sample_count=100)
    assert registry.find_npz_for_config("hex8", 2) == []
    assert len(registry.find_npz_for_config("square8", 4)) == 1

    registry.register_checkpoint("c.pth", "node-1", "hex8_2p", epoch=1, is_best=True)
    assert len(registry.find_checkpoints_for_config("hex8_2p", only_best=True)) == 1
    registry.register_checkpoint("c.pth", "node-1", "square8_4p", epoch=1, is_best=True)
    assert registry.find_checkpoints_for_config("hex8_2p", only_best=True) == []
    assert len(registry.find_checkpoints_for_config("square8_4p", only_best=True)) == 1


def test_cached_find_results_return_defensive_copies(
    registry: DataLocationRegistry,
) -> None:
    """Mutating a list returned by find_* must not poison the internal cache."""
    registry.register_game("g-copy", "node-1", "/db1.db", "hex8", 2)
    first = registry.find_game("g-copy")
    assert len(first) == 1
    first.clear()
    second = registry.find_game("g-copy")
    assert len(second) == 1

    registry.register_model("m-copy.pth", "node-1", "hex8", 2)
    m_first = registry.find_model("m-copy.pth")
    m_first.clear()
    assert len(registry.find_model("m-copy.pth")) == 1


def test_find_databases_for_config_respects_partial_filters(
    registry: DataLocationRegistry,
) -> None:
    """Passing only board_type or only num_players must filter instead of returning all rows."""
    registry.register_database("/hex2.db", "node-1", board_type="hex8", num_players=2, game_count=10)
    registry.register_database("/hex4.db", "node-1", board_type="hex8", num_players=4, game_count=20)
    registry.register_database("/sq2.db", "node-1", board_type="square8", num_players=2, game_count=30)

    hex_only = registry.find_databases_for_config(board_type="hex8")
    assert {d["db_path"] for d in hex_only} == {"/hex2.db", "/hex4.db"}

    two_p_only = registry.find_databases_for_config(num_players=2)
    assert {d["db_path"] for d in two_p_only} == {"/hex2.db", "/sq2.db"}


def test_nonpositive_limits_do_not_return_unbounded_rows(
    registry: DataLocationRegistry,
) -> None:
    """SQLite LIMIT -1 is unlimited; limit <= 0 must return [] cleanly."""
    registry.register_game("g-lim-1", "node-1", "/db1.db", "hex8", 2)
    registry.register_game("g-lim-2", "node-1", "/db1.db", "hex8", 2)

    assert registry.get_unconsolidated_games("hex8", 2, limit=0) == []
    assert registry.get_unconsolidated_games("hex8", 2, limit=-1) == []
    assert registry.get_under_replicated_games(min_copies=2, board_type="hex8", num_players=2, limit=0) == []
    assert registry.get_under_replicated_games(min_copies=2, board_type="hex8", num_players=2, limit=-1) == []
    assert registry.get_under_replicated_games(min_copies=0, board_type="hex8", num_players=2) == []


def test_get_game_locations_backfills_missing_metadata_from_other_nodes(
    registry: DataLocationRegistry,
) -> None:
    """If node-1 lacks board_type/num_players, node-2 metadata should still populate the summary."""
    registry.register_game("g-meta", "node-1", "/db1.db", board_type=None, num_players=None)
    registry.register_game("g-meta", "node-2", "/db2.db", board_type="hex8", num_players=2)

    locs = registry.get_game_locations()
    assert locs["g-meta"]["board_type"] == "hex8"
    assert locs["g-meta"]["num_players"] == 2
    assert set(locs["g-meta"]["locations"]) == {"node-1", "node-2"}


def test_registry_cache_validates_ttl_and_is_thread_safe() -> None:
    """RegistryCache must reject invalid TTLs and safely handle concurrent mutations/prefix invalidation."""
    with pytest.raises(ValueError, match="ttl_seconds"):
        RegistryCache(ttl_seconds=-1.0)
    with pytest.raises(ValueError, match="ttl_seconds"):
        RegistryCache(ttl_seconds=float("nan"))

    assert CacheEntry(value="x", ttl_seconds=float("nan")).is_valid() is False
    assert CacheEntry(value="x", timestamp=float("nan"), ttl_seconds=30.0).is_valid() is False

    cache = RegistryCache(ttl_seconds=60.0)
    assert hasattr(cache, "_lock")

    errors: list[Exception] = []

    def writer(tid: int) -> None:
        try:
            for i in range(200):
                cache.set(f"game:{tid}:{i}", [i])
                cache.get(f"game:{tid}:{i}")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def invalidator() -> None:
        try:
            for _ in range(100):
                cache.invalidate_prefix("game:")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(t,)) for t in range(4)]
    threads.append(threading.Thread(target=invalidator))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_checkpoint_loss_validation_and_count_gpu_nodes_missing_table(
    temp_db_path: Path,
    registry: DataLocationRegistry,
) -> None:
    """Non-finite checkpoint loss must raise ValueError; count_gpu_nodes must tolerate missing node_capacity table."""
    with pytest.raises(ValueError, match="loss"):
        registry.register_checkpoint("bad.pth", "node-1", "hex8_2p", loss=math.nan)
    with pytest.raises(ValueError, match="loss"):
        registry.register_checkpoint("bad_inf.pth", "node-1", "hex8_2p", loss=math.inf)

    # Minimal DB without node_capacity table
    minimal_db = temp_db_path.parent / "minimal.db"
    conn = sqlite3.connect(str(minimal_db))
    conn.execute(
        """
        CREATE TABLE model_locations (
            model_path TEXT NOT NULL,
            node_id TEXT NOT NULL,
            board_type TEXT,
            num_players INTEGER,
            model_version TEXT,
            file_size INTEGER DEFAULT 0,
            registered_at REAL NOT NULL,
            last_seen REAL NOT NULL,
            PRIMARY KEY (model_path, node_id)
        )
        """
    )
    conn.commit()
    conn.close()

    @contextmanager
    def minimal_factory() -> Generator[sqlite3.Connection, None, None]:
        c = sqlite3.connect(str(minimal_db))
        try:
            yield c
        finally:
            c.close()

    min_reg = DataLocationRegistry(minimal_db, minimal_factory, "local")
    min_reg.register_model("m1.pth", "gpu-1", "hex8", 2)
    min_reg.register_model("m1.pth", "gpu-2", "hex8", 2)
    assert min_reg.count_gpu_nodes() == 2
