"""Safety tests for SQLite integrity status classification."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import shutil
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.auto_sync_daemon import AutoSyncDaemon
from app.coordination.sync_ephemeral_mixin import SyncEphemeralMixin
from app.coordination.sync_integrity import (
    _SQLITE_HEADER_MAGIC,
    ChecksumVerificationResult,
    IntegrityStatus,
    SqliteIntegrityResult,
    check_sqlite_integrity,
    prepare_database_for_transfer,
    verify_pushed_copy,
    verify_sync_checksum,
)
from app.coordination.sync_push_mixin import SyncPushMixin
from app.coordination.sync_strategies import AutoSyncConfig, SyncStats
from app.db import GameReplayDB
from app.utils.remote_database import push_database
from scripts.p2p.managers.sync_planner import SyncPlanner  # Here, as torch writes cache files at its first import
from tests.fixtures.only_inside import only_inside
from tests.unit.coordination.test_sync_pull_mixin_safety import played


@pytest.fixture(autouse=True)
def _restrict_to_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


def _create_valid_db(
    db_path: Path,
    game_id: str = "g1",
    created_at: str = "2026-12-24T00:00:00Z",
) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE games (game_id TEXT PRIMARY KEY, created_at TEXT NOT NULL DEFAULT '')"
        )
        conn.execute(
            "INSERT INTO games (game_id, created_at) VALUES (?, ?)",
            (game_id, created_at),
        )
        conn.commit()
    finally:
        conn.close()


def _make_daemon(tmp_path: Path, node_id: str = "node-sender") -> AutoSyncDaemon:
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
    daemon.node_id = node_id
    daemon._pending_writes_file = pending_file
    assert daemon._pending_writes_file.parent == tmp_path
    return daemon


def _create_large_db(db_path: Path) -> Path:
    _create_valid_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executemany(
            "INSERT INTO games (game_id) VALUES (?)",
            [(f"{n:04}" * 50,) for n in range(400)],
        )
        conn.commit()
    return db_path


def _overwrite_page(db_path: Path, number: int = 10) -> None:
    with db_path.open("r+b") as file:
        file.seek(4096 * (number - 1))
        file.write(b"\xff" * 4096)


def _checksum(result: tuple | OSError):
    """Let the comparison with a pushed copy end like this."""
    outcome = {"side_effect": result} if isinstance(result, OSError) else {
        "return_value": ChecksumVerificationResult(*result)
    }
    return patch("app.coordination.sync_integrity.verify_pushed_copy", new=AsyncMock(**outcome))


def _verification_counts(daemon: AutoSyncDaemon) -> dict[str, int]:
    counters = ("databases_verified", "databases_verification_failed", "databases_verification_not_checked")
    return {name: getattr(daemon._sync_stats, name) for name in counters if getattr(daemon._sync_stats, name)}


def _make_planner(data_dir: Path, contents: list[bytes]):
    """Return a SyncPlanner, and a session whose requests get these files one after another."""
    def respond(content: bytes) -> AsyncMock:
        async def iter_chunked(_size: int):
            yield content[:100]
            await asyncio.sleep(0.01)
            yield content[100:]

        response = MagicMock(status=200, content=MagicMock(iter_chunked=iter_chunked))
        return AsyncMock(__aenter__=AsyncMock(return_value=response), __aexit__=AsyncMock(return_value=False))

    session = AsyncMock(__aexit__=AsyncMock(return_value=False), get=MagicMock(side_effect=map(respond, contents)))
    session.__aenter__.return_value = session
    planner = SyncPlanner(
        node_id="receiver",
        data_directory=data_dir,
        get_peers=dict,
        get_self_info=MagicMock,
        peers_lock=threading.Lock(),
        is_leader=lambda: False,
    )
    return planner, session


def _make_sender(tmp_path: Path, node_id: str = "node-sender") -> AutoSyncDaemon:
    """Make a real daemon that tells nobody about its transfers and has no other way to send."""
    daemon = _make_daemon(tmp_path, node_id=node_id)
    daemon._circuit_breaker = None
    daemon._emit_sync_failure = AsyncMock()
    daemon._emit_sync_stalled = AsyncMock()
    daemon._check_memory_for_sync = MagicMock(return_value=True)
    daemon._try_aria2_chunked_pull = AsyncMock(return_value=None)
    daemon.get_bandwidth_for_node = MagicMock(return_value=10000)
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


class TestVerifyPushedCopySafety:
    """A copy on another computer is never deleted or pushed again because its checksum differs."""

    @pytest.mark.asyncio
    async def test_difference_and_missing_checksum_are_told_apart(self, tmp_path: Path) -> None:
        source, same, other = (tmp_path / name for name in ("source.db", "same.db", "other.db"))
        source.write_bytes(b"payload")
        same.write_bytes(b"payload")
        other.write_bytes(b"other payload")

        assert await verify_sync_checksum(str(source), str(same)) == (True, "")
        different = await verify_sync_checksum(str(source), str(other))
        assert not different[0] and not different.is_not_checked
        missing = await verify_sync_checksum(str(source), str(tmp_path / "missing.db"))
        assert not missing[0] and missing.is_not_checked

    @pytest.mark.asyncio
    @pytest.mark.parametrize("remote_checksum", ["0" * 32, None])
    async def test_only_a_difference_is_announced(self, tmp_path: Path, remote_checksum: str | None) -> None:
        source = tmp_path / "source.db"
        source.write_bytes(b"payload")
        with (
            patch(
                "app.coordination.sync_integrity.compute_remote_checksum",
                new=AsyncMock(return_value=remote_checksum),
            ),
            patch("asyncio.create_subprocess_exec", new=AsyncMock()) as run,
            patch("app.coordination.sync_integrity._emit_sync_checksum_failed", new=AsyncMock()) as emit,
        ):
            result = await verify_pushed_copy(str(source), "/remote/games/source.db", ssh_host="192.0.2.11")

        assert result[0] is False
        assert result.is_not_checked == (remote_checksum is None)
        assert emit.await_count == (remote_checksum is not None)
        run.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("arrived", [True, False])
    async def test_pull_that_arrived_is_not_taken_as_failed(self, tmp_path: Path, arrived: bool) -> None:
        daemon = _make_daemon(tmp_path)
        result = MagicMock(success=arrived, verification_passed=arrived, bytes_transferred=1)
        with patch("app.distributed.resilient_transfer.ResilientTransfer") as transfer:
            transfer.return_value.transfer = AsyncMock(return_value=result)
            pulled = await daemon._resilient_pull("node-a", "/remote/games", "x.db", tmp_path)
        assert pulled == (tmp_path / "x.db" if arrived else None)
        counter = "databases_verified" if arrived else "databases_verification_failed"
        assert _verification_counts(daemon) == {counter: 1}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "checksum_result,counter",
        [
            ((True, ""), "databases_verified"),
            ((False, "different"), "databases_verification_failed"),
            ((False, "no answer", True), "databases_verification_not_checked"),
            (OSError("no answer"), "databases_verification_not_checked"),
        ],
    )
    async def test_sync_push_mixin_does_not_repush_on_checksum_failure(
        self, tmp_path: Path, checksum_result: tuple | OSError, counter: str
    ) -> None:
        src = tmp_path / "canonical_hex8_2p.db"
        _create_valid_db(src)
        host = _make_sender(tmp_path)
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
            _checksum(checksum_result),
            patch("asyncio.sleep", new=AsyncMock()),
        ):
            res = await host.sync_to_target_with_retry(
                src, {"node_id": "node-a", "host": "192.0.2.20", "verify_checksum": True}, max_retries=2
            )

        assert res["success"] is (checksum_result == (True, ""))
        # A push runs prepare, rsync and install. Only one that couldn't be checked is repeated.
        pushes = 2 if counter == "databases_verification_not_checked" else 1
        assert len(subprocess_cmds) == 3 * pushes
        assert sum(1 for c in subprocess_cmds if c[0] == "rsync") == pushes
        assert not any("rm -f --" in " ".join(c) for c in subprocess_cmds)
        assert _verification_counts(host) == {counter: pushes}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "checksum_result,counter",
        [
            ((True, ""), "databases_verified"),
            ((False, "different"), "databases_verification_failed"),
            ((False, "no answer", True), "databases_verification_not_checked"),
            (OSError("no answer"), "databases_verification_not_checked"),
        ],
    )
    async def test_sync_ephemeral_mixin_does_not_repush_on_checksum_failure(
        self, tmp_path: Path, checksum_result: tuple | OSError, counter: str
    ) -> None:
        src = tmp_path / "selfplay_hex8_2p.db"
        _create_valid_db(src)
        host = _make_sender(tmp_path)
        host._direct_rsync = AsyncMock(return_value=True)  # type: ignore[method-assign]

        node_cfg = MagicMock()
        node_cfg.best_ip = "192.0.2.30"
        node_cfg.ssh_user = "tester"
        node_cfg.ssh_key = "/nonexistent/key"
        node_cfg.get_storage_path.return_value = "/remote/data/games"

        with (
            patch("app.db.write_lock.is_database_safe_to_sync", return_value=True),
            patch(
                "app.coordination.sync_integrity.prepare_database_for_transfer",
                return_value=(True, "ok"),
            ),
            patch("app.coordination.sync_mutex.acquire_sync_lock", return_value=True),
            patch("app.coordination.sync_mutex.release_sync_lock"),
            patch(
                "app.config.cluster_config.get_cluster_nodes",
                return_value={"node-b": node_cfg},
            ),
            _checksum(checksum_result),
        ):
            ok = await host._rsync_to_target(str(src), "node-b")

        assert ok is (checksum_result == (True, ""))
        # Initial push calls _direct_rsync once; no retry push.
        assert host._direct_rsync.await_count == 1
        assert _verification_counts(host) == {counter: 1}


class TestPrepareDatabaseForTransferSafety:
    """A -wal is brought in by SQLite or stays, and nobody sends a database without it."""

    @pytest.mark.parametrize("empty", [False, True])
    def test_wal_that_does_not_belong_to_the_database_stays(self, tmp_path: Path, empty: bool) -> None:
        db_path = tmp_path / "stray.db"
        _create_valid_db(db_path)
        if empty:
            db_path.write_bytes(b"")
        wal_path = tmp_path / "stray.db-wal"
        wal_path.write_bytes(b"games")

        ok, _ = prepare_database_for_transfer(db_path)

        assert ok is False
        assert wal_path.read_bytes() == b"games"

    def test_wal_written_during_the_preparation_stays(self, tmp_path: Path) -> None:
        db_path = tmp_path / "race.db"
        _create_valid_db(db_path)
        wal_path = tmp_path / "race.db-wal"

        # Without a real VACUUM, which would remove a file that isn't a real -wal
        with (
            patch(
                "app.coordination.pulled_databases.fold_wal_in",
                side_effect=lambda _path: wal_path.write_bytes(b"new games"),
            ),
            patch("app.coordination.sync_integrity.sqlite3.connect", return_value=MagicMock()),
        ):
            ok, msg = prepare_database_for_transfer(db_path)

        assert ok is False
        assert "in use" in msg
        assert wal_path.read_bytes() == b"new games"

    def test_open_database_is_refused_and_keeps_its_wal(self, tmp_path: Path) -> None:
        db_path = tmp_path / "open.db"
        _create_valid_db(db_path)
        with closing(sqlite3.connect(db_path)) as writer:
            writer.execute("PRAGMA journal_mode=WAL")
            writer.execute("INSERT INTO games (game_id) VALUES ('g2')")
            writer.commit()
            assert prepare_database_for_transfer(db_path)[0] is False
            assert writer.execute("SELECT COUNT(*) FROM games").fetchone() == (2,)

        assert prepare_database_for_transfer(db_path)[0] is True
        alone = tmp_path / "alone" / "open.db"
        alone.parent.mkdir()
        alone.write_bytes(db_path.read_bytes())
        with closing(sqlite3.connect(alone)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM games").fetchone() == (2,)

    def test_program_between_two_games_does_not_block_the_transfer(self, tmp_path: Path, played) -> None:
        """GameReplayDB only has the database open while it saves a game."""
        db_path = tmp_path / "games.db"
        db = GameReplayDB(str(db_path))
        moves, states = played
        for game_id in ("first", "second"):
            db.store_game(game_id=game_id, initial_state=states[0], final_state=states[8], moves=moves[:8])
            assert prepare_database_for_transfer(db_path) == (True, "Database prepared for transfer")
        with closing(sqlite3.connect(db_path)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM games").fetchone() == (2,)
        db.close()

    def test_recent_preparation_does_not_hide_a_new_wal(self, tmp_path: Path) -> None:
        db_path = tmp_path / "again.db"
        _create_valid_db(db_path)
        assert prepare_database_for_transfer(db_path)[0] is True
        (tmp_path / "again.db-wal").write_bytes(b"games")
        assert prepare_database_for_transfer(db_path)[0] is False

    @pytest.mark.parametrize("damaged", [False, True])
    def test_full_disk_only_lets_a_sound_database_go(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damaged: bool
    ) -> None:
        class FullDisk(sqlite3.Connection):
            def execute(self, sql, *args):
                if sql == "VACUUM":
                    raise sqlite3.OperationalError("database or disk is full")
                return super().execute(sql, *args)

        db_path = _create_large_db(tmp_path / "large.db")
        if damaged:
            _overwrite_page(db_path)
        monkeypatch.setattr(
            "app.coordination.sync_integrity.sqlite3.connect", functools.partial(sqlite3.connect, factory=FullDisk)
        )
        assert prepare_database_for_transfer(db_path)[0] is not damaged

    @pytest.mark.asyncio
    async def test_damaged_database_is_not_sent(self, tmp_path: Path) -> None:
        """It would replace the copy on the other node, perhaps the last good one."""
        db_path = _create_large_db(tmp_path / "canonical_hex8_2p.db")
        _overwrite_page(db_path)
        daemon = _make_sender(tmp_path)
        daemon._direct_rsync = AsyncMock()
        with patch("asyncio.create_subprocess_exec", new=AsyncMock()) as run:
            pushed = await daemon.broadcast_sync_to_target(db_path, {"node_id": "node-a", "host": "192.0.2.40"})
            assert await daemon._rsync_to_target(str(db_path), "node-b") is False
        assert pushed["success"] is False
        assert "damaged" in pushed["error"] or "malformed" in pushed["error"]
        run.assert_not_awaited()
        daemon._try_aria2_chunked_pull.assert_not_awaited()
        daemon._direct_rsync.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_broadcast_sync_stops_when_prepare_fails(self, tmp_path: Path) -> None:
        src = tmp_path / "canonical_hex8_2p.db"
        _create_valid_db(src)
        host = _make_sender(tmp_path)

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
        src = tmp_path / "selfplay_hex8_2p.db"
        _create_valid_db(src)
        host = _make_sender(tmp_path)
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


class TestPendingGamesStayUntilSent:
    """A rented computer can vanish, so no game may be forgotten before it has been sent."""

    @staticmethod
    def _daemon(tmp_path: Path, sent: dict[str, bool]) -> AutoSyncDaemon:
        """Make a daemon with games 1 and 3 in a.db and game 2 in b.db."""
        daemon = _make_sender(tmp_path)
        daemon._is_ephemeral = True
        daemon._wal_initialized = True
        daemon._wal_path = tmp_path / "pending.jsonl"
        daemon._emit_game_synced = AsyncMock()
        daemon._emit_sync_failed = AsyncMock()
        daemon._get_ephemeral_sync_targets = AsyncMock(return_value=["node-a", "node-b"])
        daemon._send_prepared = AsyncMock(side_effect=lambda db_path, _target, **_: sent[Path(db_path).name])
        for game_id, name in (("1", "a.db"), ("2", "b.db"), ("3", "a.db")):
            (tmp_path / name).touch()
            game = {"game_id": game_id, "db_path": str(tmp_path / name), "synced": False}
            daemon._pending_games.append(game)
            daemon._append_to_wal(game)
        return daemon

    @staticmethod
    def _pending(daemon: AutoSyncDaemon) -> list[str]:
        return [game["game_id"] for game in daemon._pending_games]

    @pytest.mark.asyncio
    async def test_games_of_an_unsent_database_go_with_the_final_push(self, tmp_path: Path) -> None:
        sent = {"a.db": False, "b.db": True}
        daemon = self._daemon(tmp_path, sent)

        assert await daemon._push_pending_games_with_confirmation() is False

        assert self._pending(daemon) == ["1", "3"]
        assert [json.loads(line)["game_id"] for line in daemon._wal_path.read_text().splitlines()] == [
            "1",
            "3",
        ]
        daemon._emit_game_synced.assert_awaited_once_with(
            games_pushed=1, target_nodes=["node-a"], db_paths=[str(tmp_path / "b.db")]
        )

        # After a restart, only the unsent games are recovered from the WAL
        restarted = _make_sender(tmp_path)
        restarted._is_ephemeral = True
        restarted._wal_initialized = True
        restarted._wal_path = daemon._wal_path
        restarted._load_ephemeral_wal()
        assert self._pending(restarted) == ["1", "3"]

        sent["a.db"] = True
        await daemon._final_sync()

        assert self._pending(daemon) == []
        assert daemon._wal_path.read_text() == ""
        assert daemon._sync_stats.games_synced == 3

    @pytest.mark.asyncio
    async def test_cancelled_push_and_game_saved_meanwhile_are_kept(self, tmp_path: Path) -> None:
        daemon = self._daemon(tmp_path, {})
        daemon._send_prepared = AsyncMock(side_effect=asyncio.CancelledError)
        with pytest.raises(asyncio.CancelledError):
            await daemon._push_pending_games()
        assert self._pending(daemon) == ["1", "2", "3"]

        async def save_another(db_path: str, _target: str, **_) -> bool:
            if db_path.endswith("a.db"):
                daemon._pending_games.append({"game_id": "4", "db_path": db_path, "synced": False})
            return True

        daemon._send_prepared = save_another
        assert await daemon._push_pending_games_with_confirmation() is True
        assert self._pending(daemon) == ["4"]
        assert daemon._wal_path.read_text()

    @pytest.mark.asyncio
    async def test_final_push_waits_for_one_that_fails_and_tries_again(self, tmp_path: Path) -> None:
        daemon = self._daemon(tmp_path, {})
        started, stop = asyncio.Event(), asyncio.Event()

        async def fail_in_first_push(_db_path: str, _target: str, **_) -> bool:
            started.set()
            await stop.wait()
            return running.done()

        daemon._send_prepared = fail_in_first_push
        running = asyncio.create_task(daemon._push_pending_games_with_confirmation())
        await started.wait()
        final = asyncio.create_task(daemon._final_sync())
        await asyncio.sleep(0)
        assert not final.done()

        stop.set()
        assert await running is False
        await final
        assert self._pending(daemon) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("gone", [True, False])
    async def test_older_database_that_cannot_be_sent_does_not_fail_a_new_game(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, gone: bool
    ) -> None:
        daemon = self._daemon(tmp_path, {"a.db": False, "b.db": True})
        if gone:
            (tmp_path / "a.db").unlink()

        with caplog.at_level(logging.ERROR):
            assert await daemon.on_game_complete({"game_id": "4"}, tmp_path / "b.db") is True

        daemon._emit_sync_failed.assert_not_called()
        assert self._pending(daemon) == ([] if gone else ["1", "3"])
        assert ("Can't send games ['1', '3']" in caplog.text) is gone
        assert bool(daemon._wal_path.read_text()) is not gone

    @pytest.mark.asyncio
    async def test_file_of_waiting_games_stays_if_it_cannot_be_replaced(self, tmp_path: Path) -> None:
        daemon = self._daemon(tmp_path, {"a.db": False, "b.db": True})
        before = daemon._wal_path.read_text()
        with patch("app.coordination.sync_ephemeral_mixin.os.replace", side_effect=OSError("disk full")):
            await daemon._push_pending_games()
        assert daemon._wal_path.read_text() == before
        assert not list(tmp_path.glob(".*.tmp"))

    @pytest.mark.asyncio
    async def test_on_game_complete_returns_false_if_another_push_dropped_entry(
        self, tmp_path: Path
    ) -> None:
        daemon = _make_sender(tmp_path)
        daemon._is_ephemeral = True
        daemon._wal_initialized = True
        daemon._wal_path = tmp_path / "pending.jsonl"
        daemon._wal_path.touch()
        daemon._emit_sync_failed = AsyncMock()
        daemon._get_ephemeral_sync_targets = AsyncMock(return_value=["node-a"])

        # Simulate another push removing the pending entry without marking it synced,
        # so _push_pending_games_with_confirmation() sees an empty list and returns True.
        async def drop_unsynced(*_args, **_kwargs) -> bool:
            daemon._pending_games.clear()
            return True

        daemon._push_pending_games_with_confirmation = AsyncMock(side_effect=drop_unsynced)  # type: ignore[method-assign]
        ok = await daemon.on_game_complete({"game_id": "dropped-1"}, tmp_path / "missing.db")
        await asyncio.sleep(0)

        assert ok is False
        daemon._emit_sync_failed.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_database_that_cannot_be_prepared_is_tried_a_tenth_of_the_time(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        daemon = self._daemon(tmp_path, {"b.db": True})
        now = 1000.0
        tries: list[str] = []

        def prepare(db_path: Path) -> tuple[bool, str]:
            nonlocal now
            tries.append(db_path.name)
            if db_path.name == "b.db":
                return True, "ok"
            now += 20  # Seconds that the complete check takes
            return False, "it is damaged"

        with (
            patch("app.coordination.sync_ephemeral_mixin.time.monotonic", side_effect=lambda: now),
            patch("app.coordination.sync_integrity.prepare_database_for_transfer", side_effect=prepare),
            caplog.at_level(logging.ERROR),
        ):
            await daemon._push_pending_games()
            assert tries == ["a.db", "b.db"]  # Once, though there are two targets

            now += 179
            await daemon._push_pending_games()
            assert tries == ["a.db", "b.db"]
            now += 1
            await daemon._push_pending_games()
            assert tries == ["a.db", "b.db", "a.db"]

            await daemon._final_sync()  # The last chance, so without waiting
            assert tries == ["a.db", "b.db", "a.db", "a.db"]

        assert self._pending(daemon) == ["1", "3"]
        assert caplog.text.count("it is damaged") == 3

    @pytest.mark.asyncio
    async def test_push_to_first_prepares_once_across_multiple_targets(
        self, tmp_path: Path
    ) -> None:
        good_db = tmp_path / "good.db"
        _create_valid_db(good_db)
        daemon = _make_sender(tmp_path)
        daemon._direct_rsync = AsyncMock(side_effect=[False, True])  # type: ignore[method-assign]
        node_cfg = MagicMock()
        node_cfg.best_ip = "192.0.2.55"
        node_cfg.ssh_user = "tester"
        node_cfg.ssh_key = "/nonexistent/key"
        node_cfg.get_storage_path.return_value = "/remote/data/games"

        with (
            patch("app.db.write_lock.is_database_safe_to_sync", return_value=True),
            patch(
                "app.coordination.sync_integrity.prepare_database_for_transfer",
                return_value=(True, "ok"),
            ) as mock_prepare,
            patch("app.coordination.sync_mutex.acquire_sync_lock", return_value=True),
            patch("app.coordination.sync_mutex.release_sync_lock"),
            patch(
                "app.config.cluster_config.get_cluster_nodes",
                return_value={"t1": node_cfg, "t2": node_cfg},
            ),
            _checksum((True, "")),
        ):
            chosen = await daemon._push_to_first(str(good_db), ["t1", "t2"])

        assert chosen == "t2"
        assert mock_prepare.call_count == 1
        assert daemon._direct_rsync.await_count == 2


class TestEphemeralPushTargetSafety:
    """Ephemeral pushes must land under {games}/synced/{node_id}/{stem}-{identity}.db via staging."""

    @staticmethod
    def _remote_node(games_path: str = "/remote/data/games") -> MagicMock:
        node = MagicMock()
        node.best_ip = "192.0.2.50"
        node.ssh_user = "tester"
        node.ssh_key = "/nonexistent/key"
        node.get_storage_path.return_value = games_path
        return node

    @staticmethod
    async def _push_and_record(
        host: AutoSyncDaemon,
        db_path: Path,
        node_cfg: MagicMock,
    ) -> tuple[bool, list[tuple[str, ...]], list[dict[str, object]]]:
        commands: list[tuple[str, ...]] = []
        checksum_calls: list[dict[str, object]] = []

        async def fake_exec(*cmd, **kwargs):
            commands.append(cmd)
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        async def fake_verify(**kwargs):
            checksum_calls.append(kwargs)
            return ChecksumVerificationResult(True, "")

        with (
            patch("app.db.write_lock.is_database_safe_to_sync", return_value=True),
            patch("app.coordination.sync_mutex.acquire_sync_lock", return_value=True),
            patch("app.coordination.sync_mutex.release_sync_lock"),
            patch("app.config.cluster_config.get_cluster_nodes", return_value={"node-b": node_cfg}),
            patch("app.config.cluster_config.get_node_bandwidth_kbs", return_value=0),
            patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
            patch("app.coordination.sync_integrity.verify_pushed_copy", side_effect=fake_verify),
        ):
            ok = await host._rsync_to_target(str(db_path), "node-b")
        return ok, commands, checksum_calls

    @pytest.mark.asyncio
    async def test_two_nodes_with_same_filename_get_distinct_targets_and_staged_commands(
        self, tmp_path: Path
    ) -> None:
        from app.coordination.sync_ephemeral_mixin import _database_identity
        from app.utils.remote_database import file_md5, install_command, prepare_command, staged_path

        dir_a = tmp_path / "node_a"
        dir_b = tmp_path / "node_b"
        dir_a.mkdir()
        dir_b.mkdir()
        db_a = dir_a / "selfplay.db"
        db_b = dir_b / "selfplay.db"
        _create_valid_db(db_a, game_id="g1", created_at="2026-12-24T01:00:00Z")
        _create_valid_db(db_b, game_id="g1", created_at="2026-12-24T01:00:00Z")

        node_cfg = self._remote_node("/remote/data/games")
        host_a = _make_sender(tmp_path, node_id="ephemeral-1.prod_a")
        host_b = _make_sender(tmp_path, node_id="ephemeral-2.prod_b")

        ok_a, cmds_a, checks_a = await self._push_and_record(host_a, db_a, node_cfg)
        ok_b, cmds_b, checks_b = await self._push_and_record(host_b, db_b, node_cfg)

        assert ok_a is True and ok_b is True
        ident_a = _database_identity(db_a)
        ident_b = _database_identity(db_b)
        assert ident_a is not None and ident_b is not None
        expected_a = f"/remote/data/games/synced/ephemeral-1.prod_a/selfplay-{ident_a}.db"
        expected_b = f"/remote/data/games/synced/ephemeral-2.prod_b/selfplay-{ident_b}.db"
        assert expected_a != expected_b

        # Commands are prepare, rsync (to staged_path, no -wal/-shm), install
        assert len(cmds_a) == 3
        digest_a = file_md5(db_a)
        assert cmds_a[0][0] == "ssh" and cmds_a[0][-1] == prepare_command(expected_a, digest_a)
        assert cmds_a[1][0] == "rsync"
        assert cmds_a[1][-2] == str(db_a)
        assert cmds_a[1][-1] == f"tester@192.0.2.50:{staged_path(expected_a, digest_a)}"
        assert not any("-wal" in arg or "-shm" in arg for arg in cmds_a[1])
        assert cmds_a[2][0] == "ssh" and cmds_a[2][-1] == install_command(expected_a, digest_a)

        # Checksum verification inspects the new target, never /remote/data/games/selfplay.db
        assert checks_a[0]["dest_path"] == expected_a
        assert checks_b[0]["dest_path"] == expected_b
        for cmd in (*cmds_a, *cmds_b):
            joined = " ".join(cmd)
            assert "/remote/data/games/selfplay.db" not in joined
            assert not joined.endswith(":/remote/data/games/")

    @pytest.mark.asyncio
    async def test_grown_database_keeps_target_and_fresh_database_gets_new_target(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "selfplay_hex8_2p.db"
        _create_valid_db(db_path, game_id="game-1", created_at="2026-12-24T01:00:00Z")
        node_cfg = self._remote_node("/remote/data/games")
        host = _make_sender(tmp_path, node_id="ephemeral-1")

        ok1, _, checks1 = await self._push_and_record(host, db_path, node_cfg)
        assert ok1 is True
        target1 = checks1[0]["dest_path"]

        # Append a second game to the same database -> lowest rowid unchanged -> same target
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute(
                "INSERT INTO games (game_id, created_at) VALUES (?, ?)",
                ("game-2", "2026-12-24T02:00:00Z"),
            )
            conn.commit()
        ok2, _, checks2 = await self._push_and_record(host, db_path, node_cfg)
        assert ok2 is True
        assert checks2[0]["dest_path"] == target1

        # Fresh database under the same file name -> new target
        db_path.unlink()
        _create_valid_db(db_path, game_id="game-1", created_at="2026-12-24T03:00:00Z")
        ok3, _, checks3 = await self._push_and_record(host, db_path, node_cfg)
        assert ok3 is True
        assert checks3[0]["dest_path"] != target1
        assert str(checks3[0]["dest_path"]).startswith(
            "/remote/data/games/synced/ephemeral-1/selfplay_hex8_2p-"
        )

    @pytest.mark.asyncio
    async def test_database_without_games_is_not_sent(self, tmp_path: Path) -> None:
        db_path = tmp_path / "empty_games.db"
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute(
                "CREATE TABLE games (game_id TEXT PRIMARY KEY, created_at TEXT NOT NULL DEFAULT '')"
            )
            conn.commit()
        node_cfg = self._remote_node("/remote/data/games")
        host = _make_sender(tmp_path, node_id="ephemeral-1")

        ok, cmds, checks = await self._push_and_record(host, db_path, node_cfg)
        assert ok is False
        assert cmds == []
        assert checks == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_node_id", [".", "..", "../escape", "host/sub", "host name", "-flag", ""])
    async def test_unsafe_node_id_is_rejected(self, tmp_path: Path, bad_node_id: str) -> None:
        db_path = tmp_path / "selfplay.db"
        _create_valid_db(db_path)
        node_cfg = self._remote_node("/remote/data/games")
        host = _make_sender(tmp_path, node_id=bad_node_id)

        ok, cmds, checks = await self._push_and_record(host, db_path, node_cfg)
        assert ok is False
        assert cmds == []
        assert checks == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_name", ["bad name.db", "a;b.db", "-flag.db"])
    async def test_unsafe_db_name_is_rejected(self, tmp_path: Path, bad_name: str) -> None:
        db_path = tmp_path / bad_name
        _create_valid_db(db_path)
        node_cfg = self._remote_node("/remote/data/games")
        host = _make_sender(tmp_path, node_id="ephemeral-1")

        ok, cmds, checks = await self._push_and_record(host, db_path, node_cfg)
        assert ok is False
        assert cmds == []
        assert checks == []

    @pytest.mark.parametrize("still_running", [True, False])
    def test_transfer_longer_than_the_write_through_limit_arrives(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, still_running: bool
    ) -> None:
        """Also under asyncio.run(), which cancels what is left in the background."""
        db_path = tmp_path / "selfplay.db"
        _create_valid_db(db_path)
        daemon = _make_sender(tmp_path)
        daemon._is_ephemeral = True
        daemon.config.ephemeral_write_through = True
        daemon.config.ephemeral_write_through_timeout = 0.05
        daemon._pending_writes_file = tmp_path / "pending_writes.jsonl"
        daemon._get_ephemeral_sync_targets = AsyncMock(return_value=["node-b"])
        daemon._emit_sync_failed = AsyncMock()
        daemon._emit_sync_stalled = AsyncMock()
        monkeypatch.setattr("app.config.thresholds.RSYNC_TIMEOUT", 30 if still_running else 0.1)
        transfers: list[MagicMock] = []
        first_rsync_started: asyncio.Event | None = None
        real_sleep = asyncio.sleep
        real_wait_for = asyncio.wait_for

        async def run(*command: str, **_kwargs) -> MagicMock:
            proc = MagicMock(returncode=0, finished=False)
            attempt_index = len(transfers) if command[0] == "rsync" else -1
            if command[0] == "rsync":
                transfers.append(proc)

            async def communicate() -> tuple[bytes, bytes]:
                if attempt_index == 0:
                    assert first_rsync_started is not None
                    first_rsync_started.set()
                    await asyncio.Event().wait()
                elif attempt_index > 0:
                    if not still_running:
                        await asyncio.Event().wait()
                    await real_sleep(0)
                proc.finished = True
                return b"", b""

            proc.communicate = communicate
            return proc

        async def gated_wait_for(awaitable, timeout):
            # Cancel the write-through wait only once the first rsync is in flight,
            # so slow pre-transfer setup cannot time out before rsync spawns and
            # the outer write-through timeout cannot race RSYNC_TIMEOUT=0.1s.
            if timeout == daemon.config.ephemeral_write_through_timeout and first_rsync_started is not None:
                task = asyncio.ensure_future(awaitable)
                started = asyncio.create_task(first_rsync_started.wait())
                try:
                    await asyncio.wait({task, started}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    started.cancel()
                return await real_wait_for(task, timeout=0)
            return await real_wait_for(awaitable, timeout=timeout)

        node = MagicMock(best_ip="192.0.2.50", ssh_user="tester", ssh_key="key")
        node.get_storage_path.return_value = "/games"

        async def exercise() -> bool:
            nonlocal first_rsync_started
            first_rsync_started = asyncio.Event()
            return await daemon.on_game_complete({"game_id": "1"}, db_path)

        with (
            patch("app.config.cluster_config.get_cluster_nodes", return_value={"node-b": node}),
            patch("app.config.cluster_config.get_node_bandwidth_kbs", return_value=0),
            patch("app.coordination.sync_mutex.acquire_sync_lock", return_value=True),
            patch("app.coordination.sync_mutex.release_sync_lock"),
            patch(
                "app.coordination.sync_integrity.verify_pushed_copy",
                new=AsyncMock(return_value=ChecksumVerificationResult(True, "")),
            ),
            patch("asyncio.sleep", new=lambda _seconds: real_sleep(0)),
            patch("asyncio.wait_for", side_effect=gated_wait_for),
            patch("asyncio.create_subprocess_exec", side_effect=run),
        ):
            arrived = asyncio.run(exercise())

        assert arrived is still_running
        assert transfers[0].kill.called  # By the write-through limit
        if still_running:
            assert len(transfers) == 2
            assert transfers[1].finished
            transfers[1].kill.assert_not_called()
        else:
            assert all(proc.kill.called for proc in transfers)
            assert "1" in daemon._pending_writes_file.read_text()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cancelled", [False, True])
    async def test_transfer_that_is_cut_off_does_not_run_on(self, tmp_path: Path, cancelled: bool) -> None:
        db_path = tmp_path / "selfplay.db"
        _create_valid_db(db_path)
        started = asyncio.Event()

        async def never_ends() -> None:
            started.set()
            await asyncio.Event().wait()

        proc = MagicMock(communicate=never_ends)
        with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as run:
            push = asyncio.create_task(
                push_database(db_path, "tester@192.0.2.50", "/games/x.db", "ssh", [], 60 if cancelled else 0.01)
            )
            await started.wait()
            if cancelled:
                push.cancel()
            with pytest.raises(asyncio.CancelledError if cancelled else asyncio.TimeoutError):
                await push
        proc.kill.assert_called_once_with()
        run.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_failed_transfer_is_not_put_in_place(self, tmp_path: Path) -> None:
        db_path = tmp_path / "selfplay.db"
        _create_valid_db(db_path)
        commands: list[str] = []

        async def run(*command: str, **_kwargs) -> MagicMock:
            commands.append(command[0])
            failed = command[0] == "rsync"
            return MagicMock(returncode=12 * failed, communicate=AsyncMock(return_value=(b"", b"reset" * failed)))

        with patch("asyncio.create_subprocess_exec", side_effect=run):
            result = await push_database(db_path, "tester@192.0.2.50", "/games/x.db", "ssh", [], 60)
        assert result == (12, b"reset")
        assert commands == ["ssh", "rsync"]

    def test_game_discovery_finds_ephemeral_synced_databases(self, tmp_path: Path) -> None:
        from app.utils.game_discovery import GameDiscovery

        db_path = tmp_path / "data" / "games" / "synced" / "ephemeral-1" / "selfplay-abcdef012345.db"
        db_path.parent.mkdir(parents=True)
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute(
                "CREATE TABLE games ("
                "game_id TEXT PRIMARY KEY, board_type TEXT NOT NULL, "
                "num_players INTEGER NOT NULL, winner INTEGER, created_at TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_json TEXT)"
            )
            conn.execute(
                "INSERT INTO games VALUES ('g1', 'hex8', 2, 1, '2026-12-24T00:00:00Z')"
            )
            conn.commit()

        discovery = GameDiscovery(root_path=tmp_path)
        found = discovery.find_databases_for_config("hex8", 2, use_cache=False)
        assert [info.path for info in found] == [db_path]
        assert found[0].game_count == 1

    @pytest.mark.asyncio
    async def test_ephemeral_push_refusal_skips_circuit_breaker_and_repeat_until_content_changes(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from app.utils.remote_database import REPLACEMENT_REFUSED_PREFIX, DatabaseReplacementRefusedError

        db_path = tmp_path / "selfplay.db"
        _create_valid_db(db_path, game_id="g1", created_at="2026-12-24T01:00:00Z")
        node_cfg = self._remote_node("/remote/data/games")
        host = _make_sender(tmp_path, node_id="ephemeral-1")
        host._circuit_breaker = MagicMock()
        host._circuit_breaker.allow_request.return_value = True

        refusal_line = f"{REPLACEMENT_REFUSED_PREFIX} 3 target games missing or shorter in staged copy"
        push_mock = AsyncMock(side_effect=DatabaseReplacementRefusedError(refusal_line))

        with (
            caplog.at_level("WARNING", logger="app.coordination.sync_ephemeral_mixin"),
            patch("app.db.write_lock.is_database_safe_to_sync", return_value=True),
            patch("app.coordination.sync_mutex.acquire_sync_lock", return_value=True),
            patch("app.coordination.sync_mutex.release_sync_lock"),
            patch("app.config.cluster_config.get_cluster_nodes", return_value={"node-b": node_cfg}),
            patch("app.config.cluster_config.get_node_bandwidth_kbs", return_value=0),
            patch("app.coordination.sync_ephemeral_mixin.push_database", push_mock),
        ):
            ok1 = await host._rsync_to_target(str(db_path), "node-b")
            ok2 = await host._rsync_to_target(str(db_path), "node-b")
            assert push_mock.await_count == 1  # Not tried again for the same content

            # But the last push before the computer stops tries it again
            host._pending_games = [{"game_id": "g1", "db_path": str(db_path), "synced": False}]
            host._get_ephemeral_sync_targets = AsyncMock(return_value=["node-b"])
            host._emit_sync_failed = AsyncMock()
            await host._push_pending_games()
            assert push_mock.await_count == 1
            await host._push_pending_games(force=True)
            assert push_mock.await_count == 2

        assert ok1 is False and ok2 is False
        host._circuit_breaker.record_failure.assert_not_called()
        warnings = [r for r in caplog.records if r.levelname == "WARNING" and REPLACEMENT_REFUSED_PREFIX in r.message]
        assert len(warnings) == 2

        # Add a new game -> content changes -> tried again and succeeds
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute(
                "INSERT INTO games (game_id, created_at) VALUES (?, ?)",
                ("g2", "2026-12-24T02:00:00Z"),
            )
            conn.commit()
        push_mock.side_effect = None
        push_mock.return_value = (0, b"")
        with (
            patch("app.db.write_lock.is_database_safe_to_sync", return_value=True),
            patch("app.coordination.sync_mutex.acquire_sync_lock", return_value=True),
            patch("app.coordination.sync_mutex.release_sync_lock"),
            patch("app.config.cluster_config.get_cluster_nodes", return_value={"node-b": node_cfg}),
            patch("app.config.cluster_config.get_node_bandwidth_kbs", return_value=0),
            patch("app.coordination.sync_ephemeral_mixin.push_database", push_mock),
            patch(
                "app.coordination.sync_integrity.verify_pushed_copy",
                new=AsyncMock(return_value=ChecksumVerificationResult(True, "")),
            ),
        ):
            ok3 = await host._rsync_to_target(str(db_path), "node-b")
        assert ok3 is True
        assert push_mock.await_count == 3
        host._circuit_breaker.record_success.assert_called_once_with("node-b")

    @pytest.mark.asyncio
    async def test_broadcast_aria2_and_remote_pull_refusals_do_not_fall_through(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from app.coordination.sync_push_mixin import SyncPushMixin
        from app.utils.remote_database import REPLACEMENT_REFUSED_PREFIX

        class _Broadcaster(SyncPushMixin):
            _sync_stats = MagicMock()

            def get_bandwidth_for_node(self, *args):
                return 100_000

            def _check_memory_for_sync(self, *args, **kwargs):
                return True

            async def _emit_sync_failure(self, *args):
                pass

            async def _emit_sync_stalled(self, *args):
                pass

        db_path = tmp_path / "selfplay.db"
        _create_valid_db(db_path, game_id="g1")
        refusal_line = f"{REPLACEMENT_REFUSED_PREFIX} 2 target games missing or shorter in staged copy"
        target = {"node_id": "node-b", "host": "192.0.2.50"}

        # 1. aria2 refusal stops immediately without calling trigger_remote_pull or push_database
        aria2_proc = MagicMock(
            returncode=1,
            communicate=AsyncMock(return_value=(b"", refusal_line.encode())),
        )
        remote_pull_mock = AsyncMock(return_value=False)
        push_mock = AsyncMock(return_value=(0, b""))
        sender1 = _Broadcaster()
        with (
            caplog.at_level("WARNING", logger="app.coordination.sync_push_mixin"),
            patch("app.config.node_identity.get_tailscale_ip", return_value="192.0.2.1"),
            patch("app.config.cluster_config.get_cluster_nodes", return_value={}),
            patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=aria2_proc)),
            patch("app.coordination.rsync_command_builder.trigger_remote_pull", remote_pull_mock),
            patch("app.coordination.sync_push_mixin.push_database", push_mock),
        ):
            res = await sender1.sync_to_target_with_retry(db_path, target, max_retries=3)
        assert not res["success"]
        assert aria2_proc.communicate.await_count == 1
        assert refusal_line in res["error"]
        remote_pull_mock.assert_not_awaited()
        push_mock.assert_not_awaited()

        # 2. remote_pull (sync_planner replace_database) refusal stops without calling push_database
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.text.return_value = json.dumps({"success": False, "error": f"games/selfplay.db: {refusal_line}"})
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session.post = MagicMock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_resp),
                __aexit__=AsyncMock(return_value=False),
            )
        )
        sender2 = _Broadcaster()
        with (
            patch("app.config.node_identity.get_tailscale_ip", return_value=None),
            patch("app.config.cluster_config.get_cluster_nodes", return_value={}),
            patch("aiohttp.ClientSession", return_value=mock_session),
            patch("app.coordination.sync_push_mixin.push_database", push_mock),
        ):
            res2 = await sender2.sync_to_target_with_retry(db_path, target, max_retries=3)
        assert not res2["success"]
        assert refusal_line in res2["error"]
        push_mock.assert_not_awaited()
        assert mock_session.post.call_count == 1  # Not retried 3 times

    @pytest.mark.asyncio
    async def test_sync_planner_pull_stops_on_replacement_refusal_and_removes_partial(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from app.utils.remote_database import REPLACEMENT_REFUSED_PREFIX

        data_dir = tmp_path / "data"
        target_db = data_dir / "games" / "x.db"
        target_db.parent.mkdir(parents=True)
        with closing(sqlite3.connect(target_db)) as conn:
            conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, total_moves INTEGER)")
            conn.execute("INSERT INTO games VALUES ('g1', 10)")
            conn.execute("INSERT INTO games VALUES ('g2', 20)")
            conn.commit()
        before = target_db.read_bytes()

        smaller_db = tmp_path / "smaller.db"
        with closing(sqlite3.connect(smaller_db)) as conn:
            conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, total_moves INTEGER)")
            conn.execute("INSERT INTO games VALUES ('g1', 10)")
            conn.commit()
        smaller_bytes = smaller_db.read_bytes()

        planner, mock_session = _make_planner(data_dir, [smaller_bytes] * 4)
        with (
            caplog.at_level("WARNING", logger="scripts.p2p.managers.sync_planner"),
            patch("scripts.p2p.network.get_client_session", return_value=mock_session),
        ):
            res = await planner.handle_sync_pull_request(
                source_host="192.0.2.10",
                source_port=8770,
                source_reported_host="192.0.2.11",
                source_reported_port=8771,
                source_node_id="sender",
                files=["games/x.db"],
                data_dir=data_dir,
                auth_headers_fn=lambda _url: {},
            )

        assert res["success"] is False
        assert REPLACEMENT_REFUSED_PREFIX in res["error"]
        assert "1" in res["error"]
        # Refusal broke out of both port and source loops (tried once, not 4 times)
        assert mock_session.get.call_count == 1
        assert target_db.read_bytes() == before
        assert not target_db.with_name("x.db.partial").exists()
        warnings = [r for r in caplog.records if r.levelname == "WARNING" and REPLACEMENT_REFUSED_PREFIX in r.message]
        assert len(warnings) == 1

    @pytest.mark.asyncio
    async def test_two_pulls_of_a_file_do_not_mix(self, tmp_path: Path) -> None:
        """A sender that timed out asks again, while the first pull may still go on."""
        from app.utils.remote_database import replace_database

        def make_database(count: int) -> bytes:
            path = tmp_path / f"{count}.db"
            with closing(sqlite3.connect(path)) as conn:
                conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, total_moves INTEGER)")
                conn.executemany("INSERT INTO games VALUES (?, 10)", [(number,) for number in range(count)])
                conn.commit()
            return path.read_bytes()

        contents = [make_database(count) for count in (100, 2000)]
        replaced = []

        def replace_slowly(staged: Path, target: Path) -> None:
            before = staged.read_bytes()
            time.sleep(0.2)
            replaced.append(staged.read_bytes())
            assert replaced[-1] == before
            replace_database(staged, target)

        data_dir = tmp_path / "data"
        planner, session = _make_planner(data_dir, contents)
        with (
            patch("scripts.p2p.network.get_client_session", return_value=session),
            patch("app.utils.remote_database.replace_database", new=replace_slowly),
        ):
            results = await asyncio.gather(
                *(
                    planner.handle_sync_pull_request(
                        source_host="192.0.2.10",
                        source_port=8770,
                        source_reported_host=None,
                        source_reported_port=None,
                        source_node_id="sender",
                        files=["games/x.db"],
                        data_dir=data_dir,
                        auth_headers_fn=lambda _url: {},
                    )
                    for _ in contents
                )
            )
        assert [result["success"] for result in results] == [True, True], results
        assert replaced == contents
        assert sorted(path.name for path in (data_dir / "games").iterdir()) == [".x.db-lock", "x.db"]
        assert not planner._pull_locks
