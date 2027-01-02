"""Tests for rollback-journal & 0-byte-sidecar safety and mode preservation in
atomic_copy, source-aware _verify_push, subprocess reaping on timeout/cancellation,
and temp-dir cleanup on cancellation in DatabaseSyncManager.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.database_sync_manager import DatabaseSyncManager, atomic_copy


class _DummySyncManager(DatabaseSyncManager):
    async def _merge_databases(self, remote_db_path: Path) -> bool:
        return True

    def _update_local_stats(self) -> None:
        pass

    def _get_remote_db_path(self) -> str:
        return "ai-service/data/test.db"

    def _get_remote_count_query(self) -> str:
        return "SELECT 1"


def _create_hot_rollback_journal_db(tmp_path: Path) -> Path:
    """Create a SQLite DB with a live non-empty rollback -journal representing an uncommitted write."""
    live_db = tmp_path / "live_src.db"
    conn = sqlite3.connect(str(live_db))
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA cache_size=2")
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, payload TEXT)")
    conn.executemany(
        "INSERT INTO items (payload) VALUES (?)",
        [(f"committed-{i}-" + "x" * 200,) for i in range(40)],
    )
    conn.commit()

    # Begin an uncommitted transaction large enough to spill pages & write a non-empty -journal
    conn.execute("BEGIN IMMEDIATE")
    conn.executemany(
        "UPDATE items SET payload = ? WHERE id = ?",
        [(f"uncommitted-{i}-" + "y" * 200, i + 1) for i in range(40)],
    )
    journal_path = Path(f"{live_db}-journal")
    assert journal_path.exists() and journal_path.stat().st_size > 0

    # Snapshot the raw .db + -journal pair as if the writer crashed mid-transaction
    crashed_db = tmp_path / "crashed_src.db"
    shutil.copy2(live_db, crashed_db)
    shutil.copy2(journal_path, Path(f"{crashed_db}-journal"))
    conn.rollback()
    conn.close()
    return crashed_db


def test_atomic_copy_recovers_rollback_journal_refuses_zero_byte_sidecar_and_preserves_mode(
    tmp_path: Path,
) -> None:
    # 1. Rollback -journal must be folded/rolled back via snapshot instead of raw copy2
    crashed_src = _create_hot_rollback_journal_db(tmp_path)
    dst_db = tmp_path / "out" / "restored.db"
    dst_db.parent.mkdir()
    dst_db.write_bytes(b"old-placeholder")
    os.chmod(dst_db, 0o644)

    atomic_copy(crashed_src, dst_db)

    assert (dst_db.stat().st_mode & 0o777) == 0o644
    with sqlite3.connect(str(dst_db)) as conn:
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        payloads = [row[0] for row in conn.execute("SELECT payload FROM items")]
    assert len(payloads) == 40
    assert all(p.startswith("committed-") for p in payloads)

    # 2. 0-byte .db beside a 0-byte -wal must fail closed and leave existing dst + sidecar intact
    empty_src = tmp_path / "empty_src.db"
    empty_src.write_bytes(b"")
    Path(f"{empty_src}-wal").write_bytes(b"")

    existing_bytes = dst_db.read_bytes()
    dst_wal = Path(f"{dst_db}-wal")
    dst_wal.write_bytes(b"existing-dst-wal")

    with pytest.raises((sqlite3.Error, OSError)):
        atomic_copy(empty_src, dst_db)

    assert dst_db.read_bytes() == existing_bytes
    assert dst_wal.read_bytes() == b"existing-dst-wal"


@pytest.mark.asyncio
async def test_rsync_push_with_retry_verifies_pushed_source_file_not_live_db(
    tmp_path: Path,
) -> None:
    live_db = tmp_path / "live.db"
    live_db.write_bytes(b"live-db-with-different-bytes")
    snapshot_db = tmp_path / "snapshot.db"
    snapshot_bytes = b"clean-snapshot-payload"
    snapshot_db.write_bytes(snapshot_bytes)
    expected_sha = hashlib.sha256(snapshot_bytes).hexdigest()

    mgr = _DummySyncManager(
        db_path=live_db,
        state_path=tmp_path / "state.json",
        db_type="elo",
        p2p_url="http://127.0.0.1:8770",
    )

    with (
        patch.object(mgr, "_rsync_push", new=AsyncMock(return_value=True)),
        patch.object(mgr, "_compute_remote_checksum", new=AsyncMock(return_value=expected_sha)),
    ):
        ok = await mgr._rsync_push_with_retry(
            host="10.0.0.2",
            remote_path="/remote/elo.db.incoming",
            ssh_port=22,
            max_retries=1,
            verify=True,
            source=snapshot_db,
        )

    assert ok is True


@pytest.mark.asyncio
async def test_compute_remote_checksum_kills_and_reaps_on_timeout_and_cancellation(
    tmp_path: Path,
) -> None:
    mgr = _DummySyncManager(
        db_path=tmp_path / "live.db",
        state_path=tmp_path / "state.json",
        db_type="elo",
        p2p_url="http://127.0.0.1:8770",
    )

    timeout_proc = AsyncMock()
    timeout_proc.kill = MagicMock()
    timeout_proc.wait = AsyncMock(return_value=-9)
    timeout_proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError())
    with patch("asyncio.create_subprocess_exec", return_value=timeout_proc):
        res = await mgr._compute_remote_checksum("10.0.0.2", "/remote/elo.db", timeout=1.0)
    assert res is None
    timeout_proc.kill.assert_called_once()
    timeout_proc.wait.assert_awaited_once()

    cancel_proc = AsyncMock()
    cancel_proc.kill = MagicMock()
    cancel_proc.wait = AsyncMock(return_value=-9)
    cancel_proc.communicate = AsyncMock(side_effect=asyncio.CancelledError())
    with (
        patch("asyncio.create_subprocess_exec", return_value=cancel_proc),
        pytest.raises(asyncio.CancelledError),
    ):
        await mgr._compute_remote_checksum("10.0.0.2", "/remote/elo.db", timeout=1.0)
    cancel_proc.kill.assert_called_once()
    cancel_proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_rsync_push_kills_and_reaps_on_cancellation(tmp_path: Path) -> None:
    live_db = tmp_path / "live.db"
    live_db.write_bytes(b"payload")
    mgr = _DummySyncManager(
        db_path=live_db,
        state_path=tmp_path / "state.json",
        db_type="elo",
        p2p_url="http://127.0.0.1:8770",
    )

    cancel_proc = AsyncMock()
    cancel_proc.kill = MagicMock()
    cancel_proc.wait = AsyncMock(return_value=-9)
    cancel_proc.communicate = AsyncMock(side_effect=asyncio.CancelledError())

    with (
        patch("asyncio.create_subprocess_exec", return_value=cancel_proc),
        pytest.raises(asyncio.CancelledError),
    ):
        await mgr._rsync_push("10.0.0.2", "/remote/live.db", source=live_db)

    cancel_proc.kill.assert_called_once()
    cancel_proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_rsync_pull_cleans_up_temp_dir_on_cancellation(tmp_path: Path) -> None:
    mgr = _DummySyncManager(
        db_path=tmp_path / "live.db",
        state_path=tmp_path / "state.json",
        db_type="elo",
        p2p_url="http://127.0.0.1:8770",
    )
    created_dirs: list[Path] = []

    async def cancel_fetch(_remote_host, _remote_path, tmp_dir: Path, *_args, **_kwargs):
        created_dirs.append(tmp_dir)
        (tmp_dir / "partial.db").write_bytes(b"partial-data")
        raise asyncio.CancelledError()

    with (
        patch("app.utils.resource_guard.check_memory", return_value=True),
        patch("app.coordination.backup_databases.fetch_with_wal", side_effect=cancel_fetch),
        pytest.raises(asyncio.CancelledError),
    ):
        await mgr._rsync_pull("10.0.0.2", "/remote/elo.db")

    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()
