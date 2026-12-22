"""Focused parity and edge-case tests for app.distributed.unified_wal."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import pytest

from app.distributed.unified_wal import (
    ConnectionPool,
    IngestionWAL,
    UnifiedWAL,
    WALEntryStatus,
    WriteAheadLog,
    get_unified_wal,
    reset_wal_instance,
)


def test_init_accepts_str_db_path_and_validates_config_bounds(tmp_path: Path):
    db_str = str(tmp_path / "subdir" / "str_wal.db")
    wal = UnifiedWAL(db_str)
    try:
        assert isinstance(wal.db_path, Path)
        assert wal.db_path.exists()
    finally:
        wal.close()

    with pytest.raises(ValueError, match="max_pending"):
        UnifiedWAL(tmp_path / "bad1.db", max_pending=0)
    with pytest.raises(ValueError, match="checkpoint_interval"):
        UnifiedWAL(tmp_path / "bad2.db", checkpoint_interval=0)
    with pytest.raises(ValueError, match="max_retries"):
        UnifiedWAL(tmp_path / "bad3.db", max_retries=0)


def test_connection_pool_close_all_closes_worker_thread_connections(tmp_path: Path):
    db_path = tmp_path / "pool_threads.db"
    pool = ConnectionPool(db_path)
    captured: list[sqlite3.Connection] = []

    def worker():
        with pool.get_connection() as conn:
            conn.execute("SELECT 1")
            captured.append(conn)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(captured) == 2
    pool.close_all()

    for conn in captured:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")


def test_unified_wal_context_manager_and_reset_close_pool(tmp_path: Path):
    db_path = tmp_path / "ctx_wal.db"
    captured: list[sqlite3.Connection] = []
    with UnifiedWAL(db_path) as wal, wal._get_connection() as conn:
        captured.append(conn)
        conn.execute("SELECT 1")
    with pytest.raises(sqlite3.ProgrammingError):
        captured[0].execute("SELECT 1")

    reset_wal_instance()
    try:
        singleton = get_unified_wal(tmp_path / "singleton.db")
        with singleton._get_connection() as conn:
            singleton_conn = conn
            conn.execute("SELECT 1")
        reset_wal_instance()
        with pytest.raises(sqlite3.ProgrammingError):
            singleton_conn.execute("SELECT 1")
    finally:
        reset_wal_instance()


def test_increment_retry_does_not_double_increment_and_handles_missing_entry(tmp_path: Path):
    with UnifiedWAL(tmp_path / "retry.db", max_retries=3) as wal:
        # Missing entry must return False, not True
        assert wal.increment_retry(999999) is False

        eid = wal.append_sync_entry("g1", "host1", "db1", "h1")
        assert wal.increment_retry(eid) is True
        assert wal.increment_retry(eid) is True
        assert wal.increment_retry(eid) is False

        failed = wal.get_failed_entries()
        assert len(failed) == 1
        assert failed[0].entry_id == eid
        assert failed[0].status == WALEntryStatus.FAILED
        # Previously mark_failed() incremented retry_count a second time -> 4 instead of 3!
        assert failed[0].retry_count == 3


def test_checkpoint_records_entries_compacted(tmp_path: Path):
    with UnifiedWAL(tmp_path / "ckpt.db", checkpoint_interval=2, auto_compact=True) as wal:
        e1 = wal.append_sync_entry("g1", "h1", "d1", "hash1")
        wal.mark_processed([e1])
        # Backdate processed entry so auto_compact removes it on next checkpoint
        old_ts = time.time() - 48 * 3600
        with wal._get_connection() as conn:
            conn.execute("UPDATE wal_entries SET updated_at = ? WHERE entry_id = ?", (old_ts, e1))
            conn.commit()

        # Second append hits checkpoint_interval=2 -> triggers _create_checkpoint() + compact()
        wal.append_sync_entry("g2", "h1", "d1", "hash2")

        with wal._get_connection() as conn:
            row = conn.execute(
                "SELECT entries_compacted FROM wal_checkpoints ORDER BY checkpoint_id DESC LIMIT 1"
            ).fetchone()
        assert row is not None
        assert row[0] == 1


def test_append_ingestion_batch_enforces_max_pending_atomically(tmp_path: Path):
    with UnifiedWAL(tmp_path / "cap.db", max_pending=2) as wal:
        wal.append_ingestion_entry("g0", {"m": 1}, "h1")
        # Adding 2 more would exceed max_pending=2 -> must reject atomically with 0 partial inserts
        with pytest.raises(RuntimeError, match="WAL full"):
            wal.append_ingestion_batch([("g1", {"m": 2}), ("g2", {"m": 3})], "h1")
        assert len(wal.get_pending_ingestion_entries()) == 1


def test_append_ingestion_rejects_nan_in_game_data(tmp_path: Path):
    with UnifiedWAL(tmp_path / "nan.db") as wal:
        with pytest.raises(ValueError):
            wal.append_ingestion_entry("g_nan", {"score": float("nan")}, "h1")
        with pytest.raises(ValueError):
            wal.append_ingestion_batch([("g_inf", {"score": float("inf")})], "h1")
        assert wal.get_pending_ingestion_entries() == []


def test_mark_methods_chunk_large_batches_and_confirm_synced_handles_empty(tmp_path: Path):
    with WriteAheadLog(tmp_path / "chunk.db") as wal:
        assert wal.confirm_synced([]) == 0

        entries = [(f"g{i}", "h1", "d1", f"hash{i}") for i in range(1100)]
        assert wal.append_sync_batch(entries) == 1100
        pending_ids = [e.entry_id for e in wal.get_pending_sync_entries(limit=2000)]
        assert len(pending_ids) == 1100

        # Chunked update handles >999 SQLite variable count cleanly
        assert wal.mark_synced(pending_ids) == 1100
        assert wal.mark_processed(pending_ids) == 1100


def test_ingestion_wal_get_unprocessed_honors_offset(tmp_path: Path):
    with IngestionWAL(tmp_path) as wal:
        wal.append({"game_id": "g1", "n": 1})
        wal.append({"game_id": "g2", "n": 2})
        wal.append({"game_id": "g3", "n": 3})

        page = wal.get_unprocessed(limit=2, offset=1)
        assert [e.game_id for e in page] == ["g2", "g3"]


def test_compact_and_cleanup_validate_thresholds_and_support_subhour(tmp_path: Path):
    with WriteAheadLog(tmp_path / "compact.db") as wal:
        with pytest.raises(ValueError, match="older_than_hours"):
            wal.compact(older_than_hours=-1)
        with pytest.raises(ValueError, match="older_than_days"):
            wal.cleanup_failed(older_than_days=-1)

        eid = wal.append("g_old", "h1", "d1", "hash_old")
        wal.mark_processed([eid])
        # Entry is 120 seconds old; cleanup_confirmed(older_than_seconds=60) MUST remove it
        with wal._get_connection() as conn:
            conn.execute(
                "UPDATE wal_entries SET updated_at = ? WHERE entry_id = ?",
                (time.time() - 120, eid),
            )
            conn.commit()
        assert wal.cleanup_confirmed(older_than_seconds=60) == 1


def test_query_methods_reject_negative_limit_and_offset(tmp_path: Path):
    with UnifiedWAL(tmp_path / "limits.db") as wal:
        with pytest.raises(ValueError, match="limit"):
            wal.get_pending_entries(limit=-1)
        with pytest.raises(ValueError, match="offset"):
            wal.get_pending_entries(limit=10, offset=-1)
        with pytest.raises(ValueError, match="limit"):
            wal.get_synced_unconfirmed(limit=-1)
        with pytest.raises(ValueError, match="limit"):
            wal.get_failed_entries(limit=-1)


def test_append_sync_batch_rolls_back_on_error(tmp_path: Path):
    with UnifiedWAL(tmp_path / "rollback.db") as wal:
        # Second tuple has None for NOT NULL game_id -> must roll back first insert atomically
        with pytest.raises(sqlite3.IntegrityError):
            wal.append_sync_batch(
                [
                    ("g_ok", "h1", "d1", "hash_ok"),
                    (None, "h1", "d1", "hash_bad"),  # type: ignore[list-item]
                ]
            )
        assert wal.get_pending_sync_entries() == []
