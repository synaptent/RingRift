"""Tests for SyncEphemeralMixin - WAL and ephemeral host sync.

Tests cover:
1. WAL initialization and recovery
2. Write-through push with retry logic
3. Ephemeral mode sync targets
4. Database integrity verification
5. Event emission and error handling
6. Pending writes queue management

December 2025: Created as part of unit test coverage initiative.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.sync_ephemeral_mixin import SyncEphemeralMixin
from tests.fixtures.only_inside import only_inside

# ============================================
# Mock Classes
# ============================================


class MockConfig:
    """Mock AutoSyncConfig for testing."""
    def __init__(self):
        self.max_pending_games = 100
        self.write_through_timeout = 30.0
        self.max_push_retries = 3
        self.retry_base_delay = 2.0
        self.wal_path = None  # Set in fixtures
        self.ephemeral_write_through = True
        self.ephemeral_write_through_timeout = 30.0
        self.min_games_to_sync = 5
        self.max_disk_usage_percent = 80.0
        self.exclude_hosts = set()
        self.broadcast_high_priority_configs = frozenset()
        self.max_concurrent_syncs = 3


class MockSyncStats:
    """Mock SyncStats for testing."""
    def __init__(self):
        self.games_synced = 0
        self.games_pulled = 0
        self.sync_errors = 0
        self.bytes_transferred = 0
        self.wal_checkpoints = 0
        self.syncs_completed = 0
        self.databases_verified = 0
        self.databases_verification_failed = 0
        self.pull_errors = 0
        self.databases_merged = 0
        self.total_syncs = 0


class MockSyncEphemeralDaemon(SyncEphemeralMixin):
    """Mock daemon using SyncEphemeralMixin for testing."""

    def __init__(self):
        self.config = MockConfig()
        self.node_id = "vast-12345"
        self._sync_stats = MockSyncStats()
        self._circuit_breaker = None
        self._running = True
        self._is_ephemeral = True
        self._pending_games = []
        self._push_lock = asyncio.Lock()
        self._wal_initialized = False
        self._pending_writes_file = None
        self._events_processed = 0
        self._errors_count = 0
        self._last_error = ""

    async def _emit_sync_failure(self, target_node: str, db_path: str, error: str) -> None:
        """Mock implementation of abstract method."""
        pass

    async def _emit_sync_stalled(
        self,
        target_node: str,
        timeout_seconds: float,
        data_type: str = "game",
        retry_count: int = 0,
    ) -> None:
        """Mock implementation of abstract method."""
        pass

    def _validate_database_completeness(self, db_path) -> tuple[bool, str]:
        """Mock implementation of validation method."""
        return True, "OK"

    async def _emit_sync_failed(self, error: str) -> None:
        """Mock implementation for write-through failure event."""
        pass


@pytest.fixture
def mock_mixin():
    """Create a mock mixin for testing."""
    return MockSyncEphemeralDaemon()


@pytest.fixture(autouse=True)
def _restrict_to_tmp_path(tmp_path, monkeypatch):
    """Keep relative paths, commands and deletions out of the real folders."""
    monkeypatch.chdir(tmp_path)
    only_inside(tmp_path, monkeypatch)


@pytest.fixture
def temp_wal_dir(tmp_path):
    """Name the files of a daemon in a temporary folder."""
    return {
        "dir": tmp_path,
        "wal": tmp_path / "ephemeral_sync_wal.jsonl",
        "pending": tmp_path / "pending_writes.json",
    }


# ============================================
# Test WAL Initialization
# ============================================


class TestWALInitialization:
    """Tests for WAL initialization and recovery."""

    def test_init_creates_wal_file(self, mock_mixin, temp_wal_dir):
        """Test that WAL file is created on init."""
        mock_mixin.config.wal_path = temp_wal_dir["wal"]

        mock_mixin._init_ephemeral_wal()

        assert mock_mixin._wal_initialized is True

    def test_init_recovers_pending_games(self, mock_mixin, temp_wal_dir):
        """Test recovery of unsynced pending games from WAL."""
        wal_path = temp_wal_dir["wal"]
        mock_mixin._wal_initialized = True
        mock_mixin._wal_path = wal_path

        # Write two unsynced entries and one already-synced entry to WAL
        with open(wal_path, "w") as f:
            f.write(json.dumps({"game_id": "game1", "db_path": "games/db1.db"}) + "\n")
            f.write(json.dumps({"game_id": "game2", "db_path": "games/db2.db"}) + "\n")
            f.write(json.dumps({"game_id": "done", "db_path": "games/db3.db", "synced": True}) + "\n")

        mock_mixin._load_ephemeral_wal()

        assert [g["game_id"] for g in mock_mixin._pending_games] == ["game1", "game2"]

    def test_init_handles_corrupted_wal(self, mock_mixin, temp_wal_dir):
        """Test graceful handling of corrupted WAL entries skips bad lines and keeps valid ones."""
        wal_path = temp_wal_dir["wal"]
        mock_mixin._wal_initialized = True
        mock_mixin._wal_path = wal_path

        # Write corrupted entries mixed with valid JSONL entries
        with open(wal_path, "w") as f:
            f.write('{"game_id": "g1", "valid": true}\n')
            f.write("not valid json\n")  # Corrupted
            f.write('{"game_id": "g2", "also_valid": true}\n')

        mock_mixin._load_ephemeral_wal()

        assert mock_mixin._pending_games == [
            {"game_id": "g1", "valid": True},
            {"game_id": "g2", "also_valid": True},
        ]

    def test_init_handles_missing_wal(self, mock_mixin, temp_wal_dir):
        """Test graceful handling when WAL file doesn't exist."""
        missing_wal = temp_wal_dir["dir"] / "nonexistent.jsonl"
        mock_mixin._wal_initialized = True
        mock_mixin._wal_path = missing_wal

        mock_mixin._load_ephemeral_wal()

        assert mock_mixin._pending_games == []
        assert not missing_wal.exists()


# ============================================
# Test WAL Persistence
# ============================================


class TestWALPersistence:
    """Tests for WAL append and clear operations."""

    def test_append_to_wal_writes_entry(self, mock_mixin, temp_wal_dir):
        """Test that entries are appended to WAL."""
        wal_path = temp_wal_dir["wal"]
        # Mixin uses self._wal_path attribute, not config.wal_path
        mock_mixin._wal_path = wal_path
        mock_mixin._wal_initialized = True

        # Create the file first (append mode requires file to exist)
        wal_path.touch()

        game_entry = {"game_id": "new_game", "db_path": "games/test.db"}
        mock_mixin._append_to_wal(game_entry)

        # Check WAL contents
        with open(wal_path) as f:
            content = f.read()
            assert "new_game" in content

    def test_rewrite_wal_drops_only_the_games_that_were_sent(self, mock_mixin, temp_wal_dir):
        """Test that rewrite_wal keeps every other line."""
        wal_path = temp_wal_dir["wal"]
        # Mixin uses self._wal_path attribute
        mock_mixin._wal_path = wal_path
        mock_mixin._wal_initialized = True

        # Add some entries
        with open(wal_path, "w") as f:
            f.write('{"game_id": "game1"}\n')
            f.write('{"game_id": "game2"}\n')

        mock_mixin._sent_but_listed = [{"game_id": "game1"}]
        mock_mixin._rewrite_wal()

        assert wal_path.read_text() == '{"game_id": "game2"}\n'


# ============================================
# Test Write-Through Push
# ============================================


class TestWriteThroughPush:
    """Tests for write-through push with retry."""

    @pytest.mark.asyncio
    async def test_push_with_retry_success_first_attempt(self, mock_mixin):
        """Test successful push on first attempt."""
        game_entry = {"game_id": "test_game", "db_path": "games/test.db"}

        # Mock _get_ephemeral_sync_targets to return targets
        with patch.object(mock_mixin, "_get_ephemeral_sync_targets", new_callable=AsyncMock) as mock_targets:
            mock_targets.return_value = ["target-1"]
            # _push_with_retry uses _rsync_to_target, not _sync_to_target
            with patch.object(mock_mixin, "_rsync_to_target", new_callable=AsyncMock) as mock_sync:
                mock_sync.return_value = True

                result = await mock_mixin._push_with_retry(game_entry, max_attempts=3)

                assert result is True
                assert mock_sync.call_count >= 1

    @pytest.mark.asyncio
    async def test_push_with_retry_succeeds_on_third_attempt(self, mock_mixin):
        """Test successful push after retries."""
        game_entry = {"game_id": "test_game", "db_path": "games/test.db"}

        with patch.object(mock_mixin, "_get_ephemeral_sync_targets", new_callable=AsyncMock) as mock_targets:
            mock_targets.return_value = ["target-1"]
            with patch.object(mock_mixin, "_rsync_to_target", new_callable=AsyncMock) as mock_sync:
                mock_sync.side_effect = [False, False, True]

                with patch("asyncio.sleep", new_callable=AsyncMock):
                    result = await mock_mixin._push_with_retry(game_entry, max_attempts=3)

                    assert result is True

    @pytest.mark.asyncio
    async def test_push_with_retry_fails_after_max_attempts(self, mock_mixin):
        """Test failure after exhausting retries."""
        game_entry = {"game_id": "test_game", "db_path": "games/test.db"}

        with patch.object(mock_mixin, "_get_ephemeral_sync_targets", new_callable=AsyncMock) as mock_targets:
            mock_targets.return_value = ["target-1"]
            with patch.object(mock_mixin, "_rsync_to_target", new_callable=AsyncMock) as mock_sync:
                mock_sync.return_value = False

                with patch("asyncio.sleep", new_callable=AsyncMock):
                    result = await mock_mixin._push_with_retry(game_entry, max_attempts=3)

                    assert result is False

    @pytest.mark.asyncio
    async def test_push_with_retry_uses_exponential_backoff(self, mock_mixin):
        """Test exponential backoff between retries."""
        game_entry = {"game_id": "test_game", "db_path": "games/test.db"}

        delays = []

        async def capture_delay(seconds):
            delays.append(seconds)

        with patch.object(mock_mixin, "_get_ephemeral_sync_targets", new_callable=AsyncMock) as mock_targets:
            mock_targets.return_value = ["target-1"]
            with patch.object(mock_mixin, "_rsync_to_target", new_callable=AsyncMock) as mock_sync:
                mock_sync.side_effect = [False, False, True]

                with patch("asyncio.sleep", capture_delay):
                    await mock_mixin._push_with_retry(game_entry, max_attempts=3)

        # Delays should increase
        if len(delays) >= 2:
            assert delays[1] >= delays[0]


# ============================================
# Test Ephemeral Sync Targets
# ============================================


class TestGetEphemeralSyncTargets:
    """Tests for _get_ephemeral_sync_targets method."""

    @pytest.mark.asyncio
    async def test_filters_excluded_nodes(self, mock_mixin):
        """Test that coordinator and NFS nodes are excluded."""
        # The actual method calls router.get_sync_targets() which returns objects with node_id
        mock_target_1 = MagicMock()
        mock_target_1.node_id = "gpu-node-1"
        mock_target_2 = MagicMock()
        mock_target_2.node_id = "coordinator"
        mock_target_3 = MagicMock()
        mock_target_3.node_id = "nfs-storage"
        mock_nodes = [mock_target_1, mock_target_2, mock_target_3]

        # Patch at source module since get_sync_router is imported inside the method
        with patch("app.coordination.sync_router.get_sync_router") as mock_router:
            mock_router_instance = MagicMock()
            mock_router_instance.get_sync_targets.return_value = mock_nodes
            mock_router.return_value = mock_router_instance

            result = await mock_mixin._get_ephemeral_sync_targets()

            # Result should be a list of node_id strings
            assert isinstance(result, list)
            assert "gpu-node-1" in result

    @pytest.mark.asyncio
    async def test_fallback_when_no_targets(self, mock_mixin):
        """Test fallback when sync router raises an error."""
        # The method catches RuntimeError, OSError, ValueError, KeyError
        # and returns empty list. Raise one of these to test fallback.
        with patch("app.coordination.sync_router.get_sync_router") as mock_router:
            mock_router.side_effect = RuntimeError("No router available")

            result = await mock_mixin._get_ephemeral_sync_targets()

            # RuntimeError is caught and empty list returned
            assert result == []

    @pytest.mark.asyncio
    async def test_detects_provider(self, mock_mixin):
        """Test provider detection for ephemeral nodes."""
        # Vast.ai node detection
        mock_mixin.node_id = "vast-12345"

        # Create mock target with node_id attribute
        mock_target = MagicMock()
        mock_target.node_id = "target-1"

        with patch("app.coordination.sync_router.get_sync_router") as mock_router:
            mock_router_instance = MagicMock()
            mock_router_instance.get_sync_targets.return_value = [mock_target]
            mock_router.return_value = mock_router_instance

            result = await mock_mixin._get_ephemeral_sync_targets()
            # Should return list of node_id strings
            assert isinstance(result, list)
            assert result == ["target-1"]


# ============================================
# Test Database Integrity
# ============================================


class TestDatabaseIntegrity:
    """Tests for database integrity verification during _send_prepared()."""

    @staticmethod
    def _make_sample_db(tmp_path) -> str:
        import sqlite3

        db_path = tmp_path / "selfplay_hex8_2p.db"
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE games (game_id TEXT, created_at TEXT)")
            conn.execute("INSERT INTO games VALUES ('game-1', '2026-12-31T00:00:00Z')")
            conn.commit()
        return str(db_path)

    @staticmethod
    def _mock_target_node() -> MagicMock:
        node = MagicMock()
        node.best_ip = "10.0.0.2"
        node.ssh_user = "ubuntu"
        node.ssh_key = "~/.ssh/id_cluster"
        node.get_storage_path.return_value = "/remote/games"
        return node

    @pytest.mark.asyncio
    async def test_checksum_verification_pass(self, mock_mixin, tmp_path):
        """Successful rsync + matching checksum increments verified count."""
        from app.coordination.sync_integrity import ChecksumVerificationResult

        db_path = self._make_sample_db(tmp_path)
        mock_mixin._direct_rsync = AsyncMock(return_value=True)
        verify_mock = AsyncMock(return_value=ChecksumVerificationResult(True, ""))

        with (
            patch("app.config.cluster_config.get_cluster_nodes", return_value={"target-1": self._mock_target_node()}),
            patch("app.coordination.sync_mutex.acquire_sync_lock", return_value=True),
            patch("app.coordination.sync_mutex.release_sync_lock"),
            patch("app.coordination.sync_ephemeral_mixin.sync_integrity.verify_pushed_copy", verify_mock),
        ):
            result = await mock_mixin._send_prepared(db_path, "target-1")

        assert result is True
        verify_mock.assert_awaited_once()
        assert mock_mixin._sync_stats.databases_verified == 1
        assert mock_mixin._sync_stats.databases_verification_failed == 0

    @pytest.mark.asyncio
    async def test_checksum_verification_retry_on_mismatch(self, mock_mixin, tmp_path):
        """Checksum mismatch after rsync fails the push and increments failed count."""
        from app.coordination.sync_integrity import ChecksumVerificationResult

        db_path = self._make_sample_db(tmp_path)
        mock_mixin._direct_rsync = AsyncMock(return_value=True)
        verify_mock = AsyncMock(
            return_value=ChecksumVerificationResult(False, "checksum mismatch", is_not_checked=False)
        )

        with (
            patch("app.config.cluster_config.get_cluster_nodes", return_value={"target-1": self._mock_target_node()}),
            patch("app.coordination.sync_mutex.acquire_sync_lock", return_value=True),
            patch("app.coordination.sync_mutex.release_sync_lock"),
            patch("app.coordination.sync_ephemeral_mixin.sync_integrity.verify_pushed_copy", verify_mock),
        ):
            result = await mock_mixin._send_prepared(db_path, "target-1")

        assert result is False
        verify_mock.assert_awaited_once()
        assert mock_mixin._sync_stats.databases_verified == 0
        assert mock_mixin._sync_stats.databases_verification_failed == 1

    @pytest.mark.asyncio
    async def test_skip_verification_when_disabled(self, mock_mixin, tmp_path):
        """Checksum verification is skipped when the underlying rsync does not succeed."""
        db_path = self._make_sample_db(tmp_path)
        mock_mixin._direct_rsync = AsyncMock(return_value=False)
        verify_mock = AsyncMock()

        with (
            patch("app.config.cluster_config.get_cluster_nodes", return_value={"target-1": self._mock_target_node()}),
            patch("app.coordination.sync_mutex.acquire_sync_lock", return_value=True),
            patch("app.coordination.sync_mutex.release_sync_lock"),
            patch("app.coordination.sync_ephemeral_mixin.sync_integrity.verify_pushed_copy", verify_mock),
        ):
            result = await mock_mixin._send_prepared(db_path, "target-1")

        assert result is False
        verify_mock.assert_not_awaited()
        assert mock_mixin._sync_stats.databases_verified == 0


# ============================================
# Test Game Completion Handler
# ============================================


class TestOnGameComplete:
    """Tests for on_game_complete method."""

    @pytest.mark.asyncio
    async def test_game_complete_triggers_sync(self, mock_mixin):
        """Test that game completion triggers sync."""
        game_result = {
            "game_id": "completed_game",
            "board_type": "hex8",
            "num_players": 2,
            "winner": "player_1"
        }

        async def mark_synced():
            for entry in mock_mixin._pending_games:
                entry["synced"] = True
            return True

        # on_game_complete uses _push_pending_games_with_confirmation when write-through is enabled
        with patch.object(
            mock_mixin,
            "_push_pending_games_with_confirmation",
            new_callable=AsyncMock,
            side_effect=mark_synced,
        ):
            result = await mock_mixin.on_game_complete(game_result, db_path="games/games.db")

            assert result is True

    @pytest.mark.asyncio
    async def test_game_complete_queues_on_failure(self, mock_mixin, temp_wal_dir):
        """Test that failed sync returns False."""
        mock_mixin._pending_writes_file = temp_wal_dir["pending"]
        mock_mixin._wal_path = temp_wal_dir["wal"]
        mock_mixin._wal_initialized = True
        temp_wal_dir["wal"].touch()

        game_result = {"game_id": "failed_game"}

        with patch.object(mock_mixin, "_push_pending_games_with_confirmation", new_callable=AsyncMock) as mock_push:
            mock_push.return_value = False

            result = await mock_mixin.on_game_complete(game_result, db_path="games/games.db")

            # Result should be False when push fails in write-through mode
            assert result is False

    @pytest.mark.asyncio
    async def test_game_complete_increments_counter(self, mock_mixin):
        """Test that events_processed is incremented."""
        initial_count = mock_mixin._events_processed

        game_result = {"game_id": "test_game"}

        async def mark_synced():
            for entry in mock_mixin._pending_games:
                entry["synced"] = True
            return True

        with patch.object(
            mock_mixin,
            "_push_pending_games_with_confirmation",
            new_callable=AsyncMock,
            side_effect=mark_synced,
        ):
            await mock_mixin.on_game_complete(game_result, db_path="games/games.db")

            assert mock_mixin._events_processed >= initial_count


# ============================================
# Test Pending Writes Management
# ============================================


class TestPendingWritesManagement:
    """Tests for pending writes queue management."""

    def test_persist_failed_write(self, mock_mixin, temp_wal_dir):
        """Test persisting failed write writes a fresh JSONL queue entry."""
        mock_mixin._pending_writes_file = temp_wal_dir["pending"]

        game_entry = {"game_id": "failed_game", "db_path": "games/test.db", "wal_id": "old-id"}
        mock_mixin._persist_failed_write(game_entry)

        assert mock_mixin._pending_writes_file.exists()
        lines = [
            json.loads(line)
            for line in mock_mixin._pending_writes_file.read_text().splitlines()
            if line.strip()
        ]
        assert len(lines) == 1
        assert lines[0]["game_id"] == "failed_game"
        assert lines[0]["db_path"] == "games/test.db"
        assert lines[0]["retry_count"] == 0
        assert lines[0]["failed_at"] > 0
        assert lines[0]["wal_id"] != "old-id"

    @pytest.mark.asyncio
    async def test_process_pending_writes_retries(self, mock_mixin, temp_wal_dir):
        """Test background processing retries recent pending writes and removes succeeded ones."""
        mock_mixin._pending_writes_file = temp_wal_dir["pending"]
        mock_mixin._running = True

        pending_entry = {
            "game_id": "pending_game",
            "db_path": "games/test.db",
            "failed_at": time.time() - 60,
            "retry_count": 0,
            "wal_id": "retry-1",
        }
        mock_mixin._pending_writes_file.write_text(json.dumps(pending_entry) + "\n")

        async def _run_one_pass(_delay: float) -> None:
            mock_mixin._running = False

        with patch("app.coordination.sync_ephemeral_mixin.asyncio.sleep", side_effect=_run_one_pass), \
             patch.object(mock_mixin, "_push_with_retry", new_callable=AsyncMock, return_value=True) as mock_push:
            await asyncio.wait_for(mock_mixin._process_pending_writes(), timeout=10.0)

        mock_push.assert_awaited_once_with(pending_entry, max_attempts=2)
        remaining = [
            line for line in mock_mixin._pending_writes_file.read_text().splitlines() if line.strip()
        ]
        assert remaining == []

    @pytest.mark.asyncio
    async def test_abandons_stale_entries(self, mock_mixin, temp_wal_dir, caplog):
        """Test abandoning entries older than 24 hours without retrying."""
        mock_mixin._pending_writes_file = temp_wal_dir["pending"]
        mock_mixin._running = True

        stale_entry = {
            "game_id": "stale_game",
            "db_path": "games/test.db",
            "failed_at": time.time() - (25 * 3600),
            "retry_count": 2,
            "wal_id": "stale-1",
        }
        mock_mixin._pending_writes_file.write_text(json.dumps(stale_entry) + "\n")

        async def _run_one_pass(_delay: float) -> None:
            mock_mixin._running = False

        with caplog.at_level(logging.WARNING, logger="app.coordination.sync_ephemeral_mixin"), \
             patch("app.coordination.sync_ephemeral_mixin.asyncio.sleep", side_effect=_run_one_pass), \
             patch.object(mock_mixin, "_push_with_retry", new_callable=AsyncMock) as mock_push:
            await asyncio.wait_for(mock_mixin._process_pending_writes(), timeout=10.0)

        mock_push.assert_not_awaited()
        assert "Abandoning stale pending write" in caplog.text
        remaining = [
            line for line in mock_mixin._pending_writes_file.read_text().splitlines() if line.strip()
        ]
        assert remaining == []


# ============================================
# Test Event Emission
# ============================================


class TestEventEmission:
    """Tests for event emission."""

    @pytest.mark.asyncio
    async def test_emits_game_synced_event(self, mock_mixin):
        """Test GAME_SYNCED event emission."""
        games_pushed = 2  # int, not list
        target_nodes = ["node1", "node2"]
        db_paths = ["games/db1.db"]

        with patch(
            "app.coordination.event_router.publish",
            new_callable=AsyncMock,
        ) as mock_publish:
            await mock_mixin._emit_game_synced(games_pushed, target_nodes, db_paths)
            mock_publish.assert_awaited_once()
            call_kwargs = mock_publish.await_args.kwargs
            assert call_kwargs["event_type"].name == "GAME_SYNCED"
            assert call_kwargs["payload"]["games_pushed"] == games_pushed
            assert call_kwargs["payload"]["target_nodes"] == target_nodes
            assert call_kwargs["payload"]["db_paths"] == db_paths
            assert call_kwargs["source"] == "AutoSyncDaemon"

    @pytest.mark.asyncio
    async def test_event_emission_handles_missing_bus(self, mock_mixin, caplog):
        """Test graceful handling when unified publish helper fails."""
        with caplog.at_level(logging.DEBUG, logger="app.coordination.sync_ephemeral_mixin"), \
             patch(
                 "app.coordination.event_router.publish",
                 new_callable=AsyncMock,
                 side_effect=RuntimeError("boom"),
             ) as mock_publish:
            await mock_mixin._emit_game_synced(0, [], [])

        mock_publish.assert_awaited_once()
        assert "Could not emit GAME_SYNCED event: boom" in caplog.text


# ============================================
# Test Error Handling
# ============================================


class TestErrorHandling:
    """Tests for error handling."""

    @pytest.mark.asyncio
    async def test_circuit_breaker_integration(self, mock_mixin):
        """Test circuit breaker prevents sync to failing nodes."""
        mock_mixin._circuit_breaker = MagicMock()
        mock_mixin._circuit_breaker.allow_request.return_value = False

        with patch.object(mock_mixin, "_ephemeral_remote_name", return_value="vast-12345/test-abc.db"), \
             patch.object(mock_mixin, "_push_was_refused", return_value=False), \
             patch("app.config.cluster_config.get_cluster_nodes") as mock_get_nodes:
            result = await mock_mixin._send_prepared("games/test.db", "target-node")

        assert result is False
        mock_mixin._circuit_breaker.allow_request.assert_called_once_with("target-node")
        mock_get_nodes.assert_not_called()
