"""Regression tests for SQLite closing, read-only WAL safety, and parameter binding in unified_data_sync.

Verifies:
1. _LegacyDataManifest closes SQLite connections deterministically even when
   reads or writes raise sqlite3.Error.
2. UnifiedDataSyncService._merge_into_aggregated() preserves pending -wal
   sidecars beside 0-byte source DBs, closes both source_conn and agg_conn on
   error, and handles apostrophes in host_name / source_db.name safely.
3. UnifiedDataSyncService._validate_synced_files() and _sync_host_ssh() open
   synced DBs read-only, preserving pending -wal sidecars beside 0-byte DBs.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.distributed import unified_data_sync as uds
from app.utils import sqlite_utils


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass tracking explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(monkeypatch: pytest.MonkeyPatch) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        if kwargs.get("factory") in (None, sqlite3.Connection):
            kwargs["factory"] = _TrackingConnection
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    monkeypatch.setattr(uds.sqlite3, "connect", _tracking_connect)
    monkeypatch.setattr(sqlite_utils.sqlite3, "connect", _tracking_connect)
    return opened


def _make_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> uds.UnifiedDataSyncService:
    monkeypatch.setattr(uds, "AI_SERVICE_ROOT", tmp_path)
    config = uds.SyncConfig(aggregator_db="data/games/aggregated.db")
    service = uds.UnifiedDataSyncService.__new__(uds.UnifiedDataSyncService)
    service.config = config
    service.manifest = None
    service._pull_databases = AsyncMock(return_value=0)
    return service


class TestLegacyDataManifestSqliteClosing:
    """_LegacyDataManifest must close SQLite handles even on error."""

    def test_closes_connection_when_write_and_read_fail(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db_path = tmp_path / "legacy_manifest.db"
        manifest = uds._LegacyDataManifest(db_path)

        # Drop tables to force sqlite3.OperationalError inside read/write methods.
        with sqlite3.connect(db_path) as conn:
            conn.execute("DROP TABLE synced_games")
            conn.execute("DROP TABLE dead_letter_queue")
        conn.close()

        opened = _install_tracker(monkeypatch)
        with pytest.raises(sqlite3.OperationalError):
            manifest.is_game_synced("g1")
        with pytest.raises(sqlite3.OperationalError):
            manifest.mark_games_synced(["g1"], "host-1", "src.db")
        with pytest.raises(sqlite3.OperationalError):
            manifest.get_dead_letter_count()

        assert len(opened) == 3
        assert all(c.closed_by_caller for c in opened)


class TestUnifiedDataSyncReadonlyAndClosing:
    """Read-only inspection and aggregation paths must close handles and preserve -wal."""

    @pytest.mark.asyncio
    async def test_merge_into_aggregated_preserves_wal_and_closes_on_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = _make_service(tmp_path, monkeypatch)

        # 1. Empty source DB beside pending -wal must NOT delete -wal
        empty_src = tmp_path / "pending.db"
        empty_src.write_bytes(b"")
        wal = tmp_path / "pending.db-wal"
        wal.write_bytes(b"pending-merge-wal")

        merged = await service._merge_into_aggregated(empty_src, "host-1")
        assert merged == 0
        assert wal.exists() and wal.read_bytes() == b"pending-merge-wal"

        # 2. Valid source with apostrophe in host_name merges cleanly & closes handles
        good_src = tmp_path / "good.db"
        conn = sqlite3.connect(good_src)
        conn.execute(
            "CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, moves_json TEXT)"
        )
        conn.execute(
            "INSERT INTO games VALUES ('g1', 'hex8', 2, '[{\"m\": 1}]')"
        )
        conn.commit()
        conn.close()

        opened = _install_tracker(monkeypatch)
        merged = await service._merge_into_aggregated(good_src, "node's-1")
        assert merged == 1
        assert len(opened) == 2
        assert all(c.closed_by_caller for c in opened)

        # 3. Error during merge closes both source_conn and agg_conn
        agg_path = tmp_path / service.config.aggregator_db
        with sqlite3.connect(agg_path) as aconn:
            aconn.execute(
                """
                CREATE TRIGGER fail_insert_agg
                BEFORE INSERT ON games
                BEGIN
                    SELECT RAISE(ABORT, 'injected agg failure');
                END;
                """
            )
        aconn.close()

        opened.clear()
        merged_err = await service._merge_into_aggregated(good_src, "host-2")
        assert merged_err == 0
        assert len(opened) >= 2
        assert all(c.closed_by_caller for c in opened)

    @pytest.mark.asyncio
    async def test_validate_synced_files_and_sync_host_ssh_preserve_empty_db_wal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        service = _make_service(tmp_path, monkeypatch)
        sync_dir = tmp_path / "synced"
        sync_dir.mkdir()

        empty_db = sync_dir / "pending_sync.db"
        empty_db.write_bytes(b"")
        wal = sync_dir / "pending_sync.db-wal"
        wal.write_bytes(b"pending-sync-wal")

        result = await service._validate_synced_files("host-1", sync_dir)
        assert result["valid"] is False
        assert wal.exists() and wal.read_bytes() == b"pending-sync-wal"

        host = uds.HostConfig(name="host-1", ssh_host="192.0.2.10")
        count, err = await service._sync_host_ssh(host, sync_dir)
        assert count == 0
        assert err == ""
        assert wal.exists() and wal.read_bytes() == b"pending-sync-wal"
