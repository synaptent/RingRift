"""Tests for EloSyncManager.

Tests cover:
- Initialization and state management
- Circuit breaker behavior
- Merge-based conflict resolution
- Node discovery
- Match insertion and sync
"""

import asyncio
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.distributed.circuit_breaker import CircuitState
from app.tournament.elo_sync_manager import (
    EloSyncManager,
    NodeInfo,
    SyncState,
)


@pytest.fixture
def temp_db_dir():
    """Create a temporary directory for test databases."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def elo_db(temp_db_dir):
    """Create a test Elo database with schema."""
    db_path = temp_db_dir / "test_elo.db"
    conn = sqlite3.connect(db_path)

    # Create the unified_elo schema (match_history table)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS match_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            participant_a TEXT NOT NULL,
            participant_b TEXT NOT NULL,
            board_type TEXT DEFAULT 'square8',
            num_players INTEGER DEFAULT 2,
            winner TEXT,
            game_length INTEGER,
            duration_sec REAL,
            timestamp REAL NOT NULL,
            tournament_id TEXT,
            game_id TEXT UNIQUE,
            metadata TEXT,
            worker TEXT,
            harness_type TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS ratings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            player_id TEXT UNIQUE NOT NULL,
            elo REAL DEFAULT 1500.0,
            games_played INTEGER DEFAULT 0,
            wins INTEGER DEFAULT 0,
            losses INTEGER DEFAULT 0,
            draws INTEGER DEFAULT 0,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_match_history_game_id ON match_history(game_id);
        CREATE INDEX IF NOT EXISTS idx_match_history_timestamp ON match_history(timestamp);
        CREATE INDEX IF NOT EXISTS idx_ratings_player_id ON ratings(player_id);
    """)
    conn.commit()
    conn.close()

    return db_path


@pytest.fixture
def sync_manager(elo_db, temp_db_dir):
    """Create an EloSyncManager instance for testing."""
    state_path = temp_db_dir / "sync_state.json"

    # Patch the state path
    with patch('app.tournament.elo_sync_manager.SYNC_STATE_PATH', state_path):
        manager = EloSyncManager(
            db_path=elo_db,
            coordinator_host="test-coordinator",
            sync_interval=60,
        )
        yield manager


class TestSyncState:
    """Tests for SyncState dataclass."""

    def test_default_values(self):
        """Test SyncState has correct defaults."""
        state = SyncState()
        assert state.last_sync_timestamp == 0
        assert state.last_sync_hash == ""
        assert state.local_match_count == 0
        assert state.synced_from == ""
        assert state.sync_errors == []
        assert state.pending_matches == []
        assert state.merge_conflicts == 0
        assert state.total_syncs == 0
        assert state.successful_syncs == 0

    def test_sync_errors_are_independent(self):
        """Test that sync_errors list is independent per instance."""
        state1 = SyncState()
        state2 = SyncState()
        state1.sync_errors.append("error1")
        assert state2.sync_errors == []


class TestNodeInfo:
    """Tests for NodeInfo dataclass."""

    def test_minimal_node(self):
        """Test NodeInfo with minimal configuration."""
        node = NodeInfo(name="test-node")
        assert node.name == "test-node"
        assert node.tailscale_ip is None
        assert node.ssh_port == 22
        assert node.is_coordinator is False

    def test_full_node_config(self):
        """Test NodeInfo with full configuration."""
        node = NodeInfo(
            name="lambda-h100",
            tailscale_ip="100.64.0.1",
            ssh_host="lambda-h100.local",
            ssh_port=22,
            http_url="http://lambda-h100:8080",
            is_coordinator=True,
            vast_ssh_host="ssh7.vast.ai",
            vast_ssh_port=14398,
        )
        assert node.name == "lambda-h100"
        assert node.tailscale_ip == "100.64.0.1"
        assert node.is_coordinator is True
        assert node.vast_ssh_port == 14398


class TestEloSyncManagerInitialization:
    """Tests for EloSyncManager initialization."""

    def test_initialization(self, sync_manager, elo_db):
        """Test basic initialization."""
        assert sync_manager.db_path == elo_db
        assert sync_manager.coordinator_host == "test-coordinator"
        assert sync_manager.sync_interval == 60
        assert sync_manager.enable_merge is True

    def test_circuit_breaker_initialized(self, sync_manager):
        """Test circuit breaker is properly initialized."""
        assert sync_manager._circuit_breaker is not None
        # Circuit should start in closed state (allowing operations)
        assert sync_manager._circuit_breaker.can_execute("test-node") is True

    def test_state_defaults(self, sync_manager):
        """Test default sync state is created."""
        assert sync_manager.state is not None
        assert sync_manager.state.last_sync_timestamp == 0


class TestCircuitBreakerIntegration:
    """Tests for circuit breaker integration."""

    def test_circuit_records_failures(self, sync_manager):
        """Test that failures are recorded in circuit breaker."""
        node_name = "failing-node"

        # Record multiple failures
        for _ in range(3):
            sync_manager._circuit_breaker.record_failure(node_name)

        # Circuit should be open after threshold
        assert sync_manager._circuit_breaker.can_execute(node_name) is False

    def test_circuit_records_success(self, sync_manager):
        """Test that success resets failure count."""
        node_name = "recovering-node"

        # Record 2 failures (below threshold)
        sync_manager._circuit_breaker.record_failure(node_name)
        sync_manager._circuit_breaker.record_failure(node_name)

        # Record success
        sync_manager._circuit_breaker.record_success(node_name)

        # Should still be able to execute
        assert sync_manager._circuit_breaker.can_execute(node_name) is True

    def test_different_nodes_independent(self, sync_manager):
        """Test that circuit breakers are independent per node."""
        # Fail node1 past threshold
        for _ in range(5):
            sync_manager._circuit_breaker.record_failure("node1")

        # node2 should still be available
        assert sync_manager._circuit_breaker.can_execute("node1") is False
        assert sync_manager._circuit_breaker.can_execute("node2") is True


class TestMatchInsertion:
    """Tests for match insertion functionality."""

    def test_insert_matches_locally(self, sync_manager, elo_db):
        """Test inserting matches into local database."""
        import time

        # Use correct schema: participant_a, participant_b, etc.
        matches = [
            {
                "game_id": "test-game-001",
                "participant_a": "model_v1",
                "participant_b": "model_v2",
                "winner": "model_v1",
                "board_type": "square8",
                "num_players": 2,
                "timestamp": time.time(),
            },
            {
                "game_id": "test-game-002",
                "participant_a": "model_v2",
                "participant_b": "model_v1",
                "winner": "model_v1",
                "board_type": "square8",
                "num_players": 2,
                "timestamp": time.time(),
            },
        ]

        inserted = sync_manager._insert_matches_locally(matches)
        assert inserted == 2

        # Verify matches are in database
        conn = sqlite3.connect(elo_db)
        cursor = conn.execute("SELECT COUNT(*) FROM match_history")
        count = cursor.fetchone()[0]
        conn.close()

        assert count == 2

    def test_insert_duplicate_matches_ignored(self, sync_manager, elo_db):
        """Test that duplicate game_ids are ignored."""
        import time

        match = {
            "game_id": "duplicate-game",
            "participant_a": "model_v1",
            "participant_b": "model_v2",
            "winner": "model_v1",
            "board_type": "square8",
            "num_players": 2,
            "timestamp": time.time(),
        }

        # Insert twice
        inserted1 = sync_manager._insert_matches_locally([match])
        inserted2 = sync_manager._insert_matches_locally([match])

        assert inserted1 == 1
        assert inserted2 == 0  # Duplicate ignored

        # Only one match in database
        conn = sqlite3.connect(elo_db)
        cursor = conn.execute("SELECT COUNT(*) FROM match_history")
        count = cursor.fetchone()[0]
        conn.close()

        assert count == 1


class TestStateManagement:
    """Tests for sync state persistence."""

    def test_save_and_load_state(self, sync_manager, temp_db_dir):
        """Test state is correctly saved and loaded."""
        state_path = temp_db_dir / "sync_state.json"

        # Modify state
        sync_manager.state.last_sync_timestamp = 1234567890.0
        sync_manager.state.synced_from = "test-node"
        sync_manager.state.local_match_count = 42

        # Save state by writing directly to the state path used by manager
        with patch('app.tournament.elo_sync_manager.SYNC_STATE_PATH', state_path):
            sync_manager._save_state()

            # Create new manager and load state
            new_manager = EloSyncManager(
                db_path=sync_manager.db_path,
                coordinator_host="test-coordinator",
            )
            new_manager._load_state()

        # These fields are persisted
        assert new_manager.state.last_sync_timestamp == 1234567890.0
        assert new_manager.state.synced_from == "test-node"


class TestSyncCallbacks:
    """Tests for sync completion callbacks."""

    @pytest.mark.asyncio
    async def test_sync_complete_callback(self, sync_manager):
        """Test sync complete callback is called."""
        callback_called = []

        def on_complete(node_name, method, state):
            callback_called.append((node_name, method, state))

        sync_manager.on_sync_complete(on_complete)
        await sync_manager._notify_sync_complete("test-node", "tailscale")

        assert len(callback_called) == 1
        assert callback_called[0] == ("test-node", "tailscale", sync_manager._db_state)

    @pytest.mark.asyncio
    async def test_sync_failed_callback(self, sync_manager):
        """Test sync failed callback is called."""
        callback_called = []

        def on_failed(node_name, reason, state):
            callback_called.append((node_name, reason, state))

        sync_manager.on_sync_failed(on_failed)
        await sync_manager._notify_sync_failed("test-node", "Error 1")

        assert len(callback_called) == 1
        assert callback_called[0] == ("test-node", "Error 1", sync_manager._db_state)


class TestGetStatus:
    """Tests for status reporting."""

    def test_get_status_returns_dict(self, sync_manager):
        """Test get_status returns a dictionary with expected keys."""
        status = sync_manager.get_status()

        assert isinstance(status, dict)
        # These are the actual keys returned by get_status
        assert "local_matches" in status
        assert "last_sync" in status
        assert "synced_from" in status
        assert "db_hash" in status
        assert "nodes_known" in status
        assert "coordinator" in status
        assert "recent_errors" in status

    def test_get_status_reflects_state(self, sync_manager):
        """Test status reflects current sync state."""
        sync_manager.state.local_match_count = 100
        sync_manager.state.synced_from = "lambda-h100"

        status = sync_manager.get_status()

        assert status["local_matches"] == 100
        assert status["synced_from"] == "lambda-h100"


class TestVastInstances:
    """Tests for Vast.ai instance configuration."""

    def test_vast_instances_defined(self):
        """Static Vast instance mapping remains optional under dynamic discovery."""
        assert isinstance(EloSyncManager.VAST_INSTANCES, dict)

        for _name, config in EloSyncManager.VAST_INSTANCES.items():
            assert "host" in config
            assert "port" in config
            assert isinstance(config["port"], int)

    def test_vast_instance_node_creation(self):
        """Test creating NodeInfo from a Vast-style SSH config."""
        vast_config = {"host": "ssh7.vast.ai", "port": 14398}
        node = NodeInfo(
            name="4xRTX5090",
            vast_ssh_host=vast_config["host"],
            vast_ssh_port=vast_config["port"],
        )
        assert node.vast_ssh_host == vast_config["host"]
        assert node.vast_ssh_port == vast_config["port"]


class TestDatabaseMerge:
    """Tests for database merge functionality."""

    @pytest.mark.asyncio
    async def test_merge_adds_new_matches(self, sync_manager, elo_db, temp_db_dir):
        """Test that merge adds new matches from remote."""
        import time

        # Create remote db with same schema (match_history table)
        remote_db = temp_db_dir / "remote_elo.db"
        conn = sqlite3.connect(remote_db)
        conn.executescript("""
            CREATE TABLE match_history (
                id INTEGER PRIMARY KEY,
                participant_a TEXT NOT NULL,
                participant_b TEXT NOT NULL,
                board_type TEXT DEFAULT 'square8',
                num_players INTEGER DEFAULT 2,
                winner TEXT,
                game_length INTEGER,
                duration_sec REAL,
                timestamp REAL NOT NULL,
                tournament_id TEXT,
                game_id TEXT UNIQUE,
                metadata TEXT,
                worker TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)
        conn.execute("""
            INSERT INTO match_history (game_id, participant_a, participant_b, winner,
                               board_type, num_players, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, ("remote-game-001", "model_a", "model_b", "model_a", "square8", 2, time.time()))
        conn.commit()
        conn.close()

        # Insert local match
        sync_manager._insert_matches_locally([{
            "game_id": "local-game-001",
            "participant_a": "model_c",
            "participant_b": "model_d",
            "winner": "model_d",
            "board_type": "square8",
            "num_players": 2,
            "timestamp": time.time(),
        }])

        # Merge
        result = await sync_manager._merge_databases(remote_db)
        assert result is True

        # Verify both matches exist
        conn = sqlite3.connect(elo_db)
        cursor = conn.execute("SELECT COUNT(*) FROM match_history")
        count = cursor.fetchone()[0]
        conn.close()

        assert count == 2  # Both local and remote match


def _make_match_db(path, extra_cols="", rows=(), with_harness=False):
    """Create a temp match_history db; rows are (id, game_id, a, b) tuples."""
    conn = sqlite3.connect(path)
    conn.executescript(f"""
        CREATE TABLE match_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            participant_a TEXT NOT NULL,
            participant_b TEXT NOT NULL,
            winner TEXT,
            timestamp REAL NOT NULL,
            game_id TEXT UNIQUE
            {", harness_type TEXT DEFAULT 'dflt'" if with_harness else ""}
            {extra_cols}
        );
    """)
    for row_id, game_id, a, b in rows:
        conn.execute(
            "INSERT INTO match_history (id, participant_a, participant_b, winner, timestamp, game_id)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (row_id, a, b, a, 1000.0 + row_id, game_id),
        )
    conn.commit()
    conn.close()


class TestDatabaseMergeIdCollisions:
    """Merge must not depend on remote primary keys."""

    @pytest.fixture
    def local_db(self, temp_db_dir):
        return temp_db_dir / "merge_local.db"

    @pytest.fixture
    def manager(self, local_db):
        return EloSyncManager(db_path=local_db)

    @staticmethod
    def _game_ids(db):
        conn = sqlite3.connect(db)
        try:
            return sorted(r[0] for r in conn.execute("SELECT game_id FROM match_history"))
        finally:
            conn.close()

    def test_same_ids_different_matches_all_kept(self, manager, local_db, temp_db_dir):
        _make_match_db(local_db, rows=[(1, "l1", "a", "b"), (2, "l2", "a", "c")])
        remote = temp_db_dir / "r.db"
        _make_match_db(remote, rows=[(1, "r1", "x", "y"), (2, "r2", "x", "z"), (3, "r3", "y", "z")])

        inserted = manager._merge_databases_sync(remote)

        assert inserted == 3
        assert self._game_ids(local_db) == ["l1", "l2", "r1", "r2", "r3"]

    def test_existing_game_id_not_duplicated_or_counted(self, manager, local_db, temp_db_dir):
        _make_match_db(local_db, rows=[(1, "same", "a", "b")])
        remote = temp_db_dir / "r.db"
        _make_match_db(remote, rows=[(1, "same", "a", "b"), (2, "new", "x", "y")])

        inserted = manager._merge_databases_sync(remote)

        assert inserted == 1
        assert self._game_ids(local_db) == ["new", "same"]

    def test_remote_extra_column_ignored(self, manager, local_db, temp_db_dir):
        _make_match_db(local_db, rows=[(1, "l1", "a", "b")])
        remote = temp_db_dir / "r.db"
        _make_match_db(remote, extra_cols=", remote_only TEXT", rows=[(1, "r1", "x", "y")])

        inserted = manager._merge_databases_sync(remote)

        assert inserted == 1
        assert self._game_ids(local_db) == ["l1", "r1"]

    def test_remote_missing_local_column_uses_default(self, manager, local_db, temp_db_dir):
        _make_match_db(local_db, with_harness=True, rows=[(1, "l1", "a", "b")])
        remote = temp_db_dir / "r.db"
        _make_match_db(remote, rows=[(1, "r1", "x", "y")])

        inserted = manager._merge_databases_sync(remote)

        assert inserted == 1
        conn = sqlite3.connect(local_db)
        try:
            harness = conn.execute(
                "SELECT harness_type FROM match_history WHERE game_id = 'r1'"
            ).fetchone()[0]
        finally:
            conn.close()
        assert harness == "dflt"

    def test_merging_twice_adds_nothing(self, manager, local_db, temp_db_dir):
        _make_match_db(local_db, rows=[(1, "l1", "a", "b")])
        remote_rows = [(1, "r1", "x", "y"), (2, "r2", "x", "z")]
        first = temp_db_dir / "r1.db"
        second = temp_db_dir / "r2.db"
        _make_match_db(first, rows=remote_rows)
        _make_match_db(second, rows=remote_rows)

        assert manager._merge_databases_sync(first) == 2
        assert manager._merge_databases_sync(second) == 0
        assert self._game_ids(local_db) == ["l1", "r1", "r2"]


def _make_variant_db(path, col_a, col_b, rows=()):
    """Create a match_history db with custom participant column names."""
    conn = sqlite3.connect(path)
    conn.execute(
        f"CREATE TABLE match_history (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        f"{col_a} TEXT NOT NULL, {col_b} TEXT NOT NULL, timestamp REAL NOT NULL, "
        f"game_id TEXT UNIQUE)"
    )
    for row_id, game_id, a, b in rows:
        conn.execute(
            f"INSERT INTO match_history (id, {col_a}, {col_b}, timestamp, game_id) "
            f"VALUES (?, ?, ?, ?, ?)",
            (row_id, a, b, 1000.0 + row_id, game_id),
        )
    conn.commit()
    conn.close()


class TestDatabaseMergeCrossSchema:
    """Participant columns are mapped between schema variants."""

    @pytest.fixture
    def local_db(self, temp_db_dir):
        return temp_db_dir / "xs_local.db"

    @pytest.fixture
    def manager(self, local_db):
        return EloSyncManager(db_path=local_db)

    @staticmethod
    def _rows(db, col_a, col_b):
        conn = sqlite3.connect(db)
        try:
            return conn.execute(
                f"SELECT game_id, {col_a}, {col_b} FROM match_history ORDER BY game_id"
            ).fetchall()
        finally:
            conn.close()

    @pytest.mark.parametrize(
        ("local_cols", "remote_cols"),
        [
            (("participant_a", "participant_b"), ("model_a", "model_b")),
            (("model_a", "model_b"), ("participant_a", "participant_b")),
            (("participant_a", "participant_b"), ("model_a_id", "model_b_id")),
        ],
    )
    def test_participants_mapped_between_variants(
        self, manager, local_db, temp_db_dir, local_cols, remote_cols
    ):
        _make_variant_db(local_db, *local_cols, rows=[(1, "l1", "a", "b")])
        remote = temp_db_dir / "r.db"
        _make_variant_db(remote, *remote_cols, rows=[(1, "r1", "x", "y"), (2, "r2", "z", "w")])

        assert manager._merge_databases_sync(remote) == 2
        assert self._rows(local_db, *local_cols) == [
            ("l1", "a", "b"),
            ("r1", "x", "y"),
            ("r2", "z", "w"),
        ]

    def test_unmappable_remote_fails_and_leaves_local_unchanged(
        self, manager, local_db, temp_db_dir
    ):
        _make_variant_db(local_db, "participant_a", "participant_b", rows=[(1, "l1", "a", "b")])
        remote = temp_db_dir / "r.db"
        _make_variant_db(remote, "foo_a", "foo_b", rows=[(1, "r1", "x", "y")])

        with pytest.raises(ValueError, match="participant column"):
            manager._merge_databases_sync(remote)
        assert self._rows(local_db, "participant_a", "participant_b") == [("l1", "a", "b")]

    @pytest.mark.asyncio
    async def test_unmappable_remote_reports_failure_to_caller(
        self, manager, local_db, temp_db_dir
    ):
        _make_variant_db(local_db, "participant_a", "participant_b", rows=[(1, "l1", "a", "b")])
        remote = temp_db_dir / "r.db"
        _make_variant_db(remote, "foo_a", "foo_b", rows=[(1, "r1", "x", "y")])

        assert await manager._merge_databases(remote) is False
        assert self._rows(local_db, "participant_a", "participant_b") == [("l1", "a", "b")]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_interrupted_elo_sync_keeps_prior_state_and_allows_retry(sync_manager, temp_db_dir):
    state_path = temp_db_dir / 'sync_state.json'
    sync_manager.state.local_match_count = 37
    sync_manager._save_state()
    before = state_path.read_bytes()
    files = set(temp_db_dir.iterdir())
    sync_manager.state.local_match_count = 38
    with patch('app.utils.file_utils.os.replace', side_effect=OSError('disk full')):
        sync_manager._save_state()
    assert state_path.read_bytes() == before
    assert set(temp_db_dir.iterdir()) == files
    sync_manager._save_state()
    sync_manager._load_state()
    assert sync_manager.state.local_match_count == 38
    assert state_path.read_bytes() != before
