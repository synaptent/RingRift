"""Data-loss and WAL-corruption regression tests for app.coordination.database_sync_manager."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.database_sync_manager import (
    DatabaseSyncManager,
    SyncNodeInfo,
    atomic_copy,
)


class _DummySyncManager(DatabaseSyncManager):
    async def _merge_databases(self, remote_db_path: Path) -> bool:
        return True

    def _update_local_stats(self) -> None:
        return None

    def _get_remote_db_path(self) -> str:
        return "data/test.db"

    def _get_remote_count_query(self) -> str:
        return "SELECT COUNT(*) FROM items"


def _create_items_db(
    db_path: Path,
    item_ids: list[str],
    *,
    wal_only_ids: list[str] = (),
) -> None:
    """Create a tiny SQLite DB, optionally leaving *wal_only_ids* uncheckpointed in -wal."""
    conn = sqlite3.connect(str(db_path))
    try:
        if wal_only_ids:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE items (item_id TEXT PRIMARY KEY)")
        for iid in item_ids:
            conn.execute("INSERT INTO items VALUES (?)", (iid,))
        conn.commit()
    finally:
        conn.close()

    if wal_only_ids:
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("PRAGMA wal_autocheckpoint = 0")
            for iid in wal_only_ids:
                conn.execute("INSERT INTO items VALUES (?)", (iid,))
            conn.commit()
            wal_path = Path(f"{db_path}-wal")
            assert wal_path.exists() and wal_path.stat().st_size > 0
            raw_db = db_path.read_bytes()
            raw_wal = wal_path.read_bytes()
        finally:
            conn.close()
        db_path.write_bytes(raw_db)
        Path(f"{db_path}-wal").write_bytes(raw_wal)


def _read_item_ids(db_path: Path) -> set[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        return {row[0] for row in conn.execute("SELECT item_id FROM items").fetchall()}
    finally:
        conn.close()


def test_atomic_copy_preserves_source_wal_and_cleans_stale_dest_wal(tmp_path: Path) -> None:
    """atomic_copy on .db must fold source -wal rows in and remove stale destination -wal."""
    src_db = tmp_path / "src.db"
    _create_items_db(src_db, ["remote_base"], wal_only_ids=["remote_wal_row"])

    dst_db = tmp_path / "dst.db"
    _create_items_db(dst_db, ["old_local_base"], wal_only_ids=["stale_local_wal"])

    atomic_copy(src_db, dst_db)

    assert _read_item_ids(dst_db) == {"remote_base", "remote_wal_row"}
    wal_path = Path(f"{dst_db}-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0


def test_atomic_copy_refuses_to_silently_drop_nonempty_wal_on_corrupt_source(
    tmp_path: Path,
) -> None:
    """When src has a non-empty -wal that cannot be snapshotted, atomic_copy must raise."""
    src_db = tmp_path / "bad_src.db"
    src_db.write_bytes(b"not-a-sqlite-db")
    Path(f"{src_db}-wal").write_bytes(b"pending-wal-frames")

    dst_db = tmp_path / "good_dst.db"
    _create_items_db(dst_db, ["existing_good_row"])

    with pytest.raises((sqlite3.Error, OSError)):
        atomic_copy(src_db, dst_db)

    # Destination DB must remain completely intact.
    assert _read_item_ids(dst_db) == {"existing_good_row"}


def test_sync_via_http_rejects_corrupt_payload_before_replacing_local_db(tmp_path: Path) -> None:
    """HTTP 200 returning HTML/corrupt bytes must NOT overwrite self.db_path when enable_merge=False."""
    local_db = tmp_path / "local_elo.db"
    _create_items_db(local_db, ["local_rating_1", "local_rating_2"])

    mgr = _DummySyncManager(
        db_path=local_db,
        state_path=tmp_path / "sync_state.json",
        db_type="test_elo",
        enable_merge=False,
        require_move_data=False,
    )
    node = SyncNodeInfo(name="node-1", http_url="http://192.0.2.10:8770")

    class _FakeResponse:
        status = 200

        async def read(self) -> bytes:
            return b"<html>502 Bad Gateway disguised as 200</html>"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

    class _FakeSession:
        def get(self, *_args, **_kwargs):
            return _FakeResponse()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

    with patch("aiohttp.ClientSession", return_value=_FakeSession()):
        ok = asyncio.run(mgr._sync_via_http(node))

    assert ok is False
    assert _read_item_ids(local_db) == {"local_rating_1", "local_rating_2"}


def test_rsync_pull_replace_mode_preserves_remote_wal_and_clears_stale_local_wal(
    tmp_path: Path,
) -> None:
    """_rsync_pull(enable_merge=False) must keep remote -wal rows and clear stale local -wal."""
    local_db = tmp_path / "local.db"
    _create_items_db(local_db, ["stale_base"], wal_only_ids=["stale_wal"])

    remote_source = tmp_path / "remote_src.db"
    _create_items_db(remote_source, ["fresh_base"], wal_only_ids=["fresh_wal"])

    mgr = _DummySyncManager(
        db_path=local_db,
        state_path=tmp_path / "sync_state.json",
        db_type="test_elo",
        enable_merge=False,
        require_move_data=False,
    )

    async def fake_fetch_with_wal(_target, _remote_path, tmp_dir: Path, *_args, **_kwargs) -> Path:
        pulled = tmp_dir / "pulled.db"
        pulled.write_bytes(remote_source.read_bytes())
        Path(f"{pulled}-wal").write_bytes(Path(f"{remote_source}-wal").read_bytes())
        return pulled

    with (
        patch("app.utils.resource_guard.check_memory", return_value=True),
        patch("app.coordination.backup_databases.fetch_with_wal", side_effect=fake_fetch_with_wal),
    ):
        ok = asyncio.run(mgr._rsync_pull(host="192.0.2.10", remote_path="/remote/test.db"))

    assert ok is True
    assert _read_item_ids(local_db) == {"fresh_base", "fresh_wal"}
    wal_path = Path(f"{local_db}-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0


def test_rsync_push_reaps_subprocess_on_timeout(tmp_path: Path) -> None:
    """Timed-out _rsync_push must await proc.wait() after proc.kill()."""
    local_db = tmp_path / "local.db"
    _create_items_db(local_db, ["row_1"])

    mgr = _DummySyncManager(
        db_path=local_db,
        state_path=tmp_path / "sync_state.json",
        db_type="test_elo",
    )

    hung_proc = MagicMock()
    hung_proc.returncode = None
    hung_proc.kill = MagicMock()
    hung_proc.wait = AsyncMock(return_value=-9)

    async def slow_communicate():
        await asyncio.sleep(5)
        return b"", b""

    hung_proc.communicate = slow_communicate

    with (
        patch("app.coordination.database_sync_manager.checkpoint_database", return_value=True),
        patch("asyncio.create_subprocess_exec", return_value=hung_proc),
    ):
        ok = asyncio.run(mgr._rsync_push(host="192.0.2.10", remote_path="/remote/test.db", timeout=0.05))

    assert ok is False
    hung_proc.kill.assert_called_once()
    hung_proc.wait.assert_awaited_once()
