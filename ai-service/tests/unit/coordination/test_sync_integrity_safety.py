"""Safety tests for SQLite integrity status classification."""

from __future__ import annotations

import asyncio
import logging
import shutil
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.auto_sync_daemon import AutoSyncDaemon
from app.coordination.sync_ephemeral_mixin import SyncEphemeralMixin
from app.coordination.sync_integrity import (
    _SQLITE_HEADER_MAGIC,
    ChecksumStatus,
    ChecksumVerificationResult,
    IntegrityStatus,
    SqliteIntegrityResult,
    check_sqlite_integrity,
    prepare_database_for_transfer,
    verified_database_copy,
    verify_and_retry_sync,
    verify_sync_checksum,
)
from app.coordination.sync_push_mixin import SyncPushMixin
from app.coordination.sync_strategies import AutoSyncConfig, SyncStats
from tests.fixtures.only_inside import only_inside


@pytest.fixture(autouse=True)
def _restrict_to_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


def _create_valid_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('g1')")
        conn.commit()
    finally:
        conn.close()


def _make_daemon(tmp_path: Path) -> AutoSyncDaemon:
    pending_file = tmp_path / "ephemeral_pending_writes.jsonl"
    config = AutoSyncConfig(enabled=True, use_cluster_manifest=False, enable_quality_extraction=False)
    with (
        patch.object(AutoSyncDaemon, "_init_cluster_manifest"),
        patch.object(AutoSyncDaemon, "_detect_provider", return_value="test"),
        patch.object(AutoSyncDaemon, "_check_nfs_mount", return_value=False),
        patch.object(AutoSyncDaemon, "_is_cluster_leader", return_value=False),
        patch.object(AutoSyncDaemon, "_init_pending_writes_file"),
    ):
        daemon = AutoSyncDaemon(config=config)
    daemon._pending_writes_file = pending_file
    assert daemon._pending_writes_file.parent == tmp_path
    return daemon


class TestCheckSqliteIntegrityThreeWayStatus:
    """check_sqlite_integrity must separate healthy, damaged, and not checked."""

    def test_healthy_database_returns_two_tuple_with_healthy_status(self, tmp_path: Path) -> None:
        db_path = tmp_path / "healthy.db"
        _create_valid_db(db_path)

        result = check_sqlite_integrity(db_path)
        is_valid, errors = result

        assert isinstance(result, SqliteIntegrityResult)
        assert is_valid is True
        assert errors == []
        assert result.status == IntegrityStatus.HEALTHY
        assert not result.is_damaged
        assert not result.is_not_checked

    def test_non_sqlite_file_reports_damaged_via_notadb(self, tmp_path: Path) -> None:
        db_path = tmp_path / "garbage.db"
        db_path.write_bytes(b"definitely not a sqlite database payload" * 16)

        result = check_sqlite_integrity(db_path)
        is_valid, errors = result

        assert is_valid is False
        assert errors
        assert result.status == IntegrityStatus.DAMAGED
        assert result.is_damaged

    def test_corrupted_sqlite_pages_report_damaged(self, tmp_path: Path) -> None:
        db_path = tmp_path / "corrupt.db"
        _create_valid_db(db_path)
        raw = bytearray(db_path.read_bytes())
        # Corrupt page bytes well past the 100-byte header so SQLite reports corruption.
        for i in range(100, min(len(raw), 4096)):
            raw[i] = 0xFF
        db_path.write_bytes(bytes(raw))

        result = check_sqlite_integrity(db_path)
        is_valid, errors = result

        assert is_valid is False
        assert errors
        assert result.status == IntegrityStatus.DAMAGED

    def test_locked_database_is_not_checked_not_damaged(self, tmp_path: Path) -> None:
        db_path = tmp_path / "busy.db"
        _create_valid_db(db_path)

        writer = sqlite3.connect(str(db_path), isolation_level=None)
        try:
            writer.execute("BEGIN EXCLUSIVE")
            result = check_sqlite_integrity(db_path, timeout_seconds=0.15)
        finally:
            writer.execute("ROLLBACK")
            writer.close()

        is_valid, errors = result
        assert is_valid is False
        assert errors
        assert result.status == IntegrityStatus.NOT_CHECKED
        assert result.is_not_checked
        assert not result.is_damaged

    @pytest.mark.parametrize("fast", [False, True])
    @pytest.mark.parametrize("damaged", [False, True])
    def test_wal_database_without_its_wal_file_is_checked(self, tmp_path: Path, fast: bool, damaged: bool) -> None:
        """A closed database, or a pulled copy. macOS's SQLite can't open it with mode=ro."""
        source = tmp_path / "source.db"
        conn = sqlite3.connect(str(source))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.commit()
        conn.close()
        copy = tmp_path / "copy" / "games.db"
        copy.parent.mkdir()
        content = source.read_bytes()
        copy.write_bytes(content[:100] + b"\xff" * 400 + content[500:] if damaged else content)

        result = check_sqlite_integrity(copy, use_fast_check=fast)

        assert result.status == (IntegrityStatus.DAMAGED if damaged else IntegrityStatus.HEALTHY)

    def test_timeout_is_not_checked_not_damaged(self, tmp_path: Path) -> None:
        db_path = tmp_path / "slow.db"
        _create_valid_db(db_path)

        def slow_connect(*args, **kwargs):
            import time

            time.sleep(2.0)
            return sqlite3.connect(str(db_path))

        with patch("app.coordination.sync_integrity.sqlite3.connect", side_effect=slow_connect):
            result = check_sqlite_integrity(db_path, timeout_seconds=0.05)

        is_valid, errors = result
        assert is_valid is False
        assert any("timed out" in err.lower() for err in errors)
        assert result.status == IntegrityStatus.NOT_CHECKED

    def test_unreadable_cantopen_and_missing_are_not_checked(self, tmp_path: Path) -> None:
        missing_res = check_sqlite_integrity(tmp_path / "missing.db")
        assert missing_res[0] is False
        assert missing_res.status == IntegrityStatus.NOT_CHECKED

        dir_res = check_sqlite_integrity(tmp_path)
        assert dir_res[0] is False
        assert dir_res.status == IntegrityStatus.NOT_CHECKED

        db_path = tmp_path / "cantopen.db"
        _create_valid_db(db_path)
        err = sqlite3.OperationalError("unable to open database file")
        err.sqlite_errorcode = sqlite3.SQLITE_CANTOPEN
        with patch("app.coordination.sync_integrity.sqlite3.connect", side_effect=err):
            cantopen_res = check_sqlite_integrity(db_path)

        assert cantopen_res[0] is False
        assert cantopen_res.status == IntegrityStatus.NOT_CHECKED

    def test_fast_check_distinguishes_damaged_from_not_checked(self, tmp_path: Path) -> None:
        corrupt_db = tmp_path / "fast_corrupt.db"
        corrupt_db.write_bytes(_SQLITE_HEADER_MAGIC + b"\x00" * 100)
        corrupt_res = check_sqlite_integrity(corrupt_db, use_fast_check=True)
        assert corrupt_res[0] is False
        assert corrupt_res.status == IntegrityStatus.DAMAGED

    @pytest.mark.parametrize("fast", [False, True])
    def test_empty_database_keeps_its_wal(self, tmp_path: Path, fast: bool) -> None:
        """Opening it would delete the -wal file, which can hold every game."""
        db_path = tmp_path / "empty.db"
        db_path.touch()
        wal = tmp_path / "empty.db-wal"
        wal.write_bytes(b"games that were never moved into the database")

        result = check_sqlite_integrity(db_path, use_fast_check=fast)

        assert result.status == IntegrityStatus.NOT_CHECKED
        assert wal.read_bytes() == b"games that were never moved into the database"

    def test_fast_check_of_an_empty_file_is_not_checked(self, tmp_path: Path) -> None:
        zero_db = tmp_path / "zero.db"
        zero_db.write_bytes(b"")
        zero_res = check_sqlite_integrity(zero_db, use_fast_check=True)
        assert zero_res[0] is False
        assert zero_res.status == IntegrityStatus.NOT_CHECKED


class TestAutoSyncDaemonVerificationSafety:
    """AutoSyncDaemon must leave not-checked DBs in place and retry next round."""

    @pytest.mark.asyncio
    async def test_busy_database_is_not_checked_kept_in_place_and_retried(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        games_dir = tmp_path / "data" / "games"
        games_dir.mkdir(parents=True)
        db_path = games_dir / "canonical_hex8_2p.db"
        _create_valid_db(db_path)

        daemon = _make_daemon(tmp_path)
        daemon._emit_sync_verification_failed = AsyncMock()  # type: ignore[method-assign]

        writer = sqlite3.connect(str(db_path), isolation_level=None)
        try:
            writer.execute("BEGIN EXCLUSIVE")
            with (
                caplog.at_level(logging.INFO),
                patch(
                    "app.coordination.auto_sync_daemon.check_sqlite_integrity",
                    side_effect=lambda p, **kw: check_sqlite_integrity(
                        p, use_fast_check=kw.get("use_fast_check", False), timeout_seconds=0.1
                    ),
                ),
            ):
                ok_round1 = await daemon._verify_synced_databases(data_dir=games_dir)
        finally:
            writer.execute("ROLLBACK")
            writer.close()

        assert ok_round1 is True
        assert db_path.exists()
        assert not (games_dir / "quarantine").exists()
        assert daemon._sync_stats.databases_verified == 0
        assert daemon._sync_stats.databases_verification_failed == 0
        assert daemon._sync_stats.databases_verification_not_checked == 1
        assert daemon.get_status()["stats"]["databases_verification_not_checked"] == 1
        assert daemon.get_metrics()["databases_verification_not_checked"] == 1
        daemon._emit_sync_verification_failed.assert_not_called()
        assert "not checked" in caplog.text.lower()

        # Next round after writer finishes: same DB is verified as healthy.
        ok_round2 = await daemon._verify_synced_databases(data_dir=games_dir)
        assert ok_round2 is True
        assert db_path.exists()
        assert daemon._sync_stats.databases_verified == 1
        assert daemon._sync_stats.databases_verification_failed == 0
        assert daemon._sync_stats.databases_verification_not_checked == 1

    @pytest.mark.asyncio
    async def test_damaged_database_is_reported_but_left_in_place(
        self, tmp_path: Path
    ) -> None:
        games_dir = tmp_path / "data" / "games"
        games_dir.mkdir(parents=True)
        db_path = games_dir / "canonical_hex8_2p.db"
        db_path.write_bytes(b"not a valid sqlite file at all" * 16)

        daemon = _make_daemon(tmp_path)
        emitted: list[tuple[str, str]] = []

        async def _record_emit(db_name: str, error: str) -> None:
            emitted.append((db_name, error))

        daemon._emit_sync_verification_failed = _record_emit  # type: ignore[method-assign]

        ok = await daemon._verify_synced_databases(data_dir=games_dir)
        await asyncio.sleep(0)

        assert ok is False
        assert db_path.exists()
        assert not (games_dir / "quarantine").exists()
        assert daemon._sync_stats.databases_verification_failed == 1
        assert daemon._sync_stats.databases_verification_not_checked == 0
        assert len(emitted) == 1
        assert emitted[0][0] == "canonical_hex8_2p.db"

        # Others slow down at each event, so there is one per version of the file
        assert await daemon._verify_synced_databases(data_dir=games_dir) is False
        await asyncio.sleep(0)
        assert len(emitted) == 1
        db_path.write_bytes(b"another file that is not valid" * 17)
        assert await daemon._verify_synced_databases(data_dir=games_dir) is False
        await asyncio.sleep(0)
        assert len(emitted) == 2


class TestVerifyAndRetrySyncSafety:
    """verify_and_retry_sync must never delete remote files and must separate
    checksum differences from could-not-be-checked errors.
    """

    @pytest.mark.asyncio
    async def test_verify_sync_checksum_separates_match_different_and_not_checked(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "source.db"
        src.write_bytes(b"source-payload")
        same = tmp_path / "same.db"
        same.write_bytes(b"source-payload")
        diff = tmp_path / "diff.db"
        diff.write_bytes(b"different-payload")

        match_res = await verify_sync_checksum(str(src), str(same))
        assert isinstance(match_res, ChecksumVerificationResult)
        assert match_res == (True, "")
        assert match_res.status == ChecksumStatus.MATCH

        diff_res = await verify_sync_checksum(str(src), str(diff))
        assert diff_res[0] is False
        assert diff_res.status == ChecksumStatus.DIFFERENT
        assert diff_res.is_different
        assert not diff_res.is_not_checked

        missing_res = await verify_sync_checksum(str(src), str(tmp_path / "missing.db"))
        assert missing_res[0] is False
        assert missing_res.status == ChecksumStatus.NOT_CHECKED
        assert missing_res.is_not_checked
        assert not missing_res.is_different

        with patch(
            "app.coordination.sync_integrity.compute_remote_checksum",
            new=AsyncMock(return_value=None),
        ):
            remote_err = await verify_sync_checksum(
                str(src), "/remote/games/source.db", ssh_host="192.0.2.10"
            )
        assert remote_err[0] is False
        assert remote_err.status == ChecksumStatus.NOT_CHECKED
        assert remote_err.is_not_checked

    @pytest.mark.asyncio
    async def test_verify_and_retry_sync_never_deletes_remote_on_difference(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "source.db"
        src.write_bytes(b"source-data")
        retry_calls = 0

        async def safe_retry() -> bool:
            nonlocal retry_calls
            retry_calls += 1
            return True

        with (
            patch(
                "app.coordination.sync_integrity.compute_remote_checksum",
                new=AsyncMock(return_value="0" * 32),
            ),
            patch("asyncio.create_subprocess_exec", new=AsyncMock()) as mock_exec,
            patch(
                "app.coordination.sync_integrity._emit_sync_checksum_failed",
                new=AsyncMock(),
            ) as mock_emit,
        ):
            res = await verify_and_retry_sync(
                source_path=str(src),
                dest_path="/remote/games/source.db",
                ssh_host="192.0.2.11",
                sync_func=safe_retry,
                max_retries=1,
            )

        assert res[0] is False
        assert res.status == ChecksumStatus.DIFFERENT
        assert retry_calls == 1
        mock_exec.assert_not_awaited()
        mock_emit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_verify_and_retry_sync_does_not_delete_or_retry_when_not_checked(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "source.db"
        src.write_bytes(b"source-data")
        retry_calls = 0

        async def should_not_run() -> bool:
            nonlocal retry_calls
            retry_calls += 1
            return True

        with (
            patch(
                "app.coordination.sync_integrity.compute_remote_checksum",
                new=AsyncMock(return_value=None),
            ),
            patch("asyncio.create_subprocess_exec", new=AsyncMock()) as mock_exec,
            patch(
                "app.coordination.sync_integrity._emit_sync_checksum_failed",
                new=AsyncMock(),
            ) as mock_emit,
        ):
            res = await verify_and_retry_sync(
                source_path=str(src),
                dest_path="/remote/games/source.db",
                ssh_host="192.0.2.12",
                sync_func=should_not_run,
                max_retries=2,
            )

        assert res[0] is False
        assert res.status == ChecksumStatus.NOT_CHECKED
        assert retry_calls == 0
        mock_exec.assert_not_awaited()
        mock_emit.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "remote_checksum,expected_not_checked",
        [("0" * 32, False), (None, True)],
    )
    async def test_sync_push_mixin_does_not_repush_on_checksum_failure(
        self, tmp_path: Path, remote_checksum: str | None, expected_not_checked: bool
    ) -> None:
        class _PushHost(SyncPushMixin):
            def __init__(self) -> None:
                self.node_id = "coordinator-test"
                self._stats = SyncStats()

            def get_bandwidth_for_node(self, node_id: str, provider: str) -> int:
                return 10000

            def _check_memory_for_sync(self, label: str) -> bool:
                return True

            async def _try_aria2_chunked_pull(self, *args, **kwargs):
                return None

            async def _emit_sync_failure(self, *args, **kwargs):
                pass

            async def _emit_sync_stalled(self, *args, **kwargs):
                pass

        src = tmp_path / "canonical_hex8_2p.db"
        _create_valid_db(src)
        host = _PushHost()
        node_cfg = MagicMock()
        node_cfg.ssh_user = "tester"
        node_cfg.get_storage_path.return_value = "/remote/data/games"

        subprocess_cmds: list[tuple[str, ...]] = []

        async def fake_exec(*cmd, **kwargs):
            subprocess_cmds.append(cmd)
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        with (
            patch(
                "app.coordination.sync_integrity.prepare_database_for_transfer",
                return_value=(True, "ok"),
            ),
            patch(
                "app.config.cluster_config.get_cluster_nodes",
                return_value={"node-a": node_cfg},
            ),
            patch(
                "app.coordination.rsync_command_builder.trigger_remote_pull",
                new=AsyncMock(return_value=False),
            ),
            patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
            patch(
                "app.coordination.sync_integrity.compute_remote_checksum",
                new=AsyncMock(return_value=remote_checksum),
            ),
            patch(
                "app.coordination.sync_integrity._emit_sync_checksum_failed",
                new=AsyncMock(),
            ),
        ):
            res = await host.broadcast_sync_to_target(
                src,
                {"node_id": "node-a", "host": "192.0.2.20", "verify_checksum": True},
            )

        assert res["success"] is False
        # Initial push runs prepare + rsync + install (3 commands); no retry push or rm -f.
        assert len(subprocess_cmds) == 3
        assert sum(1 for c in subprocess_cmds if c[0] == "rsync") == 1
        assert not any("rm -f --" in " ".join(c) for c in subprocess_cmds)
        if expected_not_checked:
            assert host._stats.databases_verification_not_checked == 1
            assert host._stats.databases_verification_failed == 0
        else:
            assert host._stats.databases_verification_failed == 1
            assert host._stats.databases_verification_not_checked == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "remote_checksum,expected_not_checked",
        [("0" * 32, False), (None, True)],
    )
    async def test_sync_ephemeral_mixin_does_not_repush_on_checksum_failure(
        self, tmp_path: Path, remote_checksum: str | None, expected_not_checked: bool
    ) -> None:
        class _EphemeralHost(SyncEphemeralMixin):
            def __init__(self) -> None:
                self.node_id = "ephemeral-test"
                self._stats = SyncStats()
                self._circuit_breaker = None

            async def _emit_sync_failure(self, *args, **kwargs):
                pass

            async def _emit_sync_stalled(self, *args, **kwargs):
                pass

        src = tmp_path / "selfplay_hex8_2p.db"
        _create_valid_db(src)
        host = _EphemeralHost()
        host._direct_rsync = AsyncMock(return_value=True)  # type: ignore[method-assign]

        node_cfg = MagicMock()
        node_cfg.best_ip = "192.0.2.30"
        node_cfg.ssh_user = "tester"
        node_cfg.ssh_key = "/nonexistent/key"
        node_cfg.get_storage_path.return_value = "/remote/data/games"

        router = MagicMock()
        router.get_node_capability.return_value = MagicMock()

        with (
            patch("app.db.write_lock.is_database_safe_to_sync", return_value=True),
            patch(
                "app.coordination.sync_integrity.prepare_database_for_transfer",
                return_value=(True, "ok"),
            ),
            patch("app.coordination.sync_mutex.acquire_sync_lock", return_value=True),
            patch("app.coordination.sync_mutex.release_sync_lock"),
            patch("app.coordination.sync_router.get_sync_router", return_value=router),
            patch(
                "app.config.cluster_config.get_cluster_nodes",
                return_value={"node-b": node_cfg},
            ),
            patch(
                "app.coordination.sync_integrity.compute_remote_checksum",
                new=AsyncMock(return_value=remote_checksum),
            ),
            patch(
                "app.coordination.sync_integrity._emit_sync_checksum_failed",
                new=AsyncMock(),
            ),
        ):
            ok = await host._rsync_to_target(str(src), "node-b", verify_checksum=True)

        assert ok is False
        # Initial push calls _direct_rsync once (rsync_with_bandwidth_limit is absent); no retry push.
        assert host._direct_rsync.await_count == 1
        if expected_not_checked:
            assert host._stats.databases_verification_not_checked == 1
            assert host._stats.databases_verification_failed == 0
        else:
            assert host._stats.databases_verification_failed == 1
            assert host._stats.databases_verification_not_checked == 0


class TestPrepareDatabaseForTransferSafety:
    """prepare_database_for_transfer must never unlink -wal/-shm by hand, must check
    wal_checkpoint(TRUNCATE) and journal_mode=DELETE results, and callers must not
    count an unprepared copy as complete.
    """

    def test_stray_wal_and_shm_are_never_unlinked_and_return_false(self, tmp_path: Path) -> None:
        db_path = tmp_path / "stray.db"
        _create_valid_db(db_path)
        wal_path = tmp_path / "stray.db-wal"
        shm_path = tmp_path / "stray.db-shm"
        wal_path.write_bytes(b"uncheckpointed-wal-data")
        shm_path.write_bytes(b"shm-data")

        ok, msg = prepare_database_for_transfer(db_path)

        assert ok is False
        assert "wal" in msg.lower()
        assert wal_path.read_bytes() == b"uncheckpointed-wal-data"
        assert shm_path.read_bytes() == b"shm-data"

    def test_wal_written_after_close_is_never_unlinked_and_returns_false(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "race.db"
        _create_valid_db(db_path)
        wal_path = tmp_path / "race.db-wal"
        shm_path = tmp_path / "race.db-shm"

        real_connect = sqlite3.connect

        def connect_with_post_close_writer(*args, **kwargs):
            real_conn = real_connect(*args, **kwargs)
            wrapper = MagicMock(wraps=real_conn)
            wrapper.__enter__.return_value = wrapper
            wrapper.__exit__.side_effect = real_conn.__exit__

            def close_and_spawn_wal() -> None:
                real_conn.close()
                # Simulate another program reopening the DB in WAL mode and writing games
                wal_path.write_bytes(b"new-games-written-after-close")
                shm_path.write_bytes(b"new-shm")

            wrapper.close.side_effect = close_and_spawn_wal
            return wrapper

        with patch(
            "app.coordination.sync_integrity.sqlite3.connect",
            side_effect=connect_with_post_close_writer,
        ):
            ok, msg = prepare_database_for_transfer(db_path)

        assert ok is False
        assert "wal" in msg.lower()
        assert wal_path.read_bytes() == b"new-games-written-after-close"
        assert shm_path.read_bytes() == b"new-shm"

    def test_zero_byte_db_with_wal_is_refused_without_opening_sqlite(self, tmp_path: Path) -> None:
        db_path = tmp_path / "zero.db"
        wal_path = tmp_path / "zero.db-wal"
        db_path.write_bytes(b"")
        wal_path.write_bytes(b"games-only-in-wal")

        ok, msg = prepare_database_for_transfer(db_path)

        assert ok is False
        assert "0 bytes" in msg
        assert wal_path.read_bytes() == b"games-only-in-wal"

    def test_busy_wal_checkpoint_returns_false_and_keeps_wal(self, tmp_path: Path) -> None:
        db_path = tmp_path / "busy_wal.db"
        _create_valid_db(db_path)

        reader = sqlite3.connect(str(db_path), isolation_level=None)
        writer = sqlite3.connect(str(db_path), isolation_level=None)
        try:
            writer.execute("PRAGMA journal_mode=WAL")
            writer.execute("PRAGMA wal_autocheckpoint=0")
            reader.execute("BEGIN DEFERRED")
            reader.execute("SELECT COUNT(*) FROM games").fetchone()
            writer.execute("BEGIN IMMEDIATE")
            writer.execute("INSERT INTO games VALUES ('g2')")
            writer.execute("COMMIT")

            wal_path = tmp_path / "busy_wal.db-wal"
            assert wal_path.exists() and wal_path.stat().st_size > 0

            ok, msg = prepare_database_for_transfer(db_path)

            assert ok is False
            assert "busy" in msg.lower() or "locked" in msg.lower() or "incomplete" in msg.lower()
            assert wal_path.exists() and wal_path.stat().st_size > 0
        finally:
            reader.execute("ROLLBACK")
            reader.close()
            writer.close()

    def test_failed_journal_mode_delete_returns_false(self, tmp_path: Path) -> None:
        db_path = tmp_path / "stuck_wal.db"
        _create_valid_db(db_path)

        fake_conn = MagicMock()

        def fake_execute(sql: str):
            cur = MagicMock()
            if sql == "PRAGMA journal_mode":
                cur.fetchone.return_value = ("wal",)
            elif sql == "PRAGMA wal_checkpoint(TRUNCATE)":
                cur.fetchone.return_value = (0, 2, 2)
            elif sql == "PRAGMA journal_mode=DELETE":
                cur.fetchone.return_value = ("wal",)
            return cur

        fake_conn.__enter__.return_value = fake_conn
        fake_conn.__exit__.return_value = False
        fake_conn.execute.side_effect = fake_execute

        with patch("app.coordination.sync_integrity.sqlite3.connect", return_value=fake_conn):
            ok, msg = prepare_database_for_transfer(db_path)

        assert ok is False
        assert "DELETE" in msg

    def test_verified_database_copy_stops_when_prepare_fails(self, tmp_path: Path) -> None:
        src = tmp_path / "src.db"
        dst = tmp_path / "dst.db"
        _create_valid_db(src)
        dst.write_bytes(b"existing-backup")

        with patch(
            "app.coordination.sync_integrity.prepare_database_for_transfer",
            return_value=(False, "WAL checkpoint incomplete (busy=1, log=4, checkpointed=0)"),
        ):
            ok, msg = verified_database_copy(src, dst, prepare_source=True)

        assert ok is False
        assert "prepare" in msg.lower()
        assert dst.read_bytes() == b"existing-backup"

    @pytest.mark.asyncio
    async def test_broadcast_sync_stops_when_prepare_fails(self, tmp_path: Path) -> None:
        class _PushHost(SyncPushMixin):
            def __init__(self) -> None:
                self.node_id = "coordinator-test"
                self._stats = SyncStats()

            def get_bandwidth_for_node(self, node_id: str, provider: str) -> int:
                return 10000

            def _check_memory_for_sync(self, label: str) -> bool:
                return True

            async def _try_aria2_chunked_pull(self, *args, **kwargs):
                raise AssertionError("transfer must not start when prepare fails")

            async def _emit_sync_failure(self, *args, **kwargs):
                pass

            async def _emit_sync_stalled(self, *args, **kwargs):
                pass

        src = tmp_path / "canonical_hex8_2p.db"
        _create_valid_db(src)
        host = _PushHost()

        with patch(
            "app.coordination.sync_integrity.prepare_database_for_transfer",
            return_value=(False, "WAL file still present"),
        ):
            res = await host.broadcast_sync_to_target(
                src, {"node_id": "node-a", "host": "192.0.2.40"}
            )

        assert res["success"] is False
        assert "prepare" in res["error"].lower()

    @pytest.mark.asyncio
    async def test_ephemeral_rsync_stops_when_prepare_fails(self, tmp_path: Path) -> None:
        class _EphemeralHost(SyncEphemeralMixin):
            def __init__(self) -> None:
                self.node_id = "ephemeral-test"
                self._stats = SyncStats()
                self._circuit_breaker = None

            async def _emit_sync_failure(self, *args, **kwargs):
                pass

            async def _emit_sync_stalled(self, *args, **kwargs):
                pass

        src = tmp_path / "selfplay_hex8_2p.db"
        _create_valid_db(src)
        host = _EphemeralHost()
        host._direct_rsync = AsyncMock(return_value=True)  # type: ignore[method-assign]

        with (
            patch("app.db.write_lock.is_database_safe_to_sync", return_value=True),
            patch(
                "app.coordination.sync_integrity.prepare_database_for_transfer",
                return_value=(False, "WAL checkpoint incomplete (busy=1, log=3, checkpointed=0)"),
            ),
        ):
            ok = await host._rsync_to_target(str(src), "node-b")

        assert ok is False
        host._direct_rsync.assert_not_awaited()
