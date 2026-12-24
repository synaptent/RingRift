"""Tests for Data Cleanup Daemon.

Checks that it reports poor quality databases, and never moves or deletes one.

December 27, 2025: Created as part of coordination test coverage improvement.
"""

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.data_cleanup_daemon import (
    CleanupConfig,
    CleanupStats,
    DataCleanupDaemon,
    DatabaseAssessment,
    get_cleanup_daemon,
    reset_cleanup_daemon,
)
from app.coordination.protocols import CoordinatorStatus


@pytest.fixture(autouse=True)
def cleanup_singleton():
    """Reset singleton after each test."""
    reset_cleanup_daemon()
    yield
    reset_cleanup_daemon()


@pytest.fixture
def temp_data_dir(tmp_path):
    """Create a temporary data directory with test databases."""
    data_dir = tmp_path / "data" / "games"
    data_dir.mkdir(parents=True)
    return data_dir


@pytest.fixture
def mock_config(temp_data_dir):
    """Create a test configuration."""
    return CleanupConfig(
        enabled=True,
        scan_interval_seconds=60,
        quality_threshold_report=0.3,
        move_coverage_threshold=0.1,
        quality_sample_size=5,
        data_dir=temp_data_dir,
        require_canonical_pattern=False,  # Allow cleanup of all DBs for testing
    )


@pytest.fixture
def daemon(mock_config):
    """Create a test daemon instance."""
    return DataCleanupDaemon(config=mock_config)


def create_test_database(db_path: Path, num_games: int = 50, quality: float = 0.5) -> None:
    """Create a minimal test database with games."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS games (
            game_id TEXT PRIMARY KEY,
            game_status TEXT DEFAULT 'completed',
            winner INTEGER,
            termination_reason TEXT DEFAULT 'score',
            total_moves INTEGER DEFAULT 20,
            board_type TEXT DEFAULT 'square8',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS game_moves (
            game_id TEXT,
            move_number INTEGER,
            move_type TEXT,
            PRIMARY KEY (game_id, move_number)
        )
    """)

    # Insert test games with quality-appropriate settings
    for i in range(num_games):
        game_id = f"game_{i}"
        winner = 0 if quality < 0.2 else (i % 4)
        term_reason = "unknown" if quality < 0.2 else "score"
        moves = 5 if quality < 0.2 else 20

        conn.execute(
            "INSERT INTO games (game_id, winner, termination_reason, total_moves) VALUES (?, ?, ?, ?)",
            (game_id, winner, term_reason, moves)
        )

        # Add moves for good quality games
        if quality >= 0.3:
            for m in range(moves):
                conn.execute(
                    "INSERT INTO game_moves (game_id, move_number, move_type) VALUES (?, ?, ?)",
                    (game_id, m, "place")
                )

    conn.commit()
    conn.close()


# =============================================================================
# Config Tests
# =============================================================================


class TestCleanupConfig:
    """Tests for CleanupConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = CleanupConfig()
        assert config.enabled is True
        assert config.quality_threshold_report == 0.3
        assert config.move_coverage_threshold == 0.1
        assert config.require_canonical_pattern is True

    def test_custom_values(self):
        """Test custom configuration values."""
        config = CleanupConfig(
            enabled=False,
            quality_threshold_report=0.2,
        )
        assert config.enabled is False
        assert config.quality_threshold_report == 0.2


# =============================================================================
# DatabaseAssessment Tests
# =============================================================================


class TestDatabaseAssessment:
    """Tests for DatabaseAssessment dataclass."""

    def test_basic_creation(self):
        """Test basic assessment creation."""
        assessment = DatabaseAssessment(
            path="/data/test.db",
            total_games=100,
            quality_score=0.7,
            move_coverage=0.9,
            valid_victory_types=0.85,
        )
        assert assessment.path == "/data/test.db"
        assert assessment.total_games == 100
        assert assessment.quality_score == 0.7
        assert assessment.issues == []

    def test_path_conversion(self):
        """Test that Path objects are converted to strings."""
        assessment = DatabaseAssessment(
            path=Path("/data/test.db"),
            total_games=50,
            quality_score=0.5,
            move_coverage=0.8,
            valid_victory_types=0.9,
        )
        assert isinstance(assessment.path, str)
        assert assessment.path == "/data/test.db"

    def test_issues_list(self):
        """Test issues list tracking."""
        assessment = DatabaseAssessment(
            path="/data/test.db",
            total_games=10,
            quality_score=0.1,
            move_coverage=0.05,
            valid_victory_types=0.3,
            issues=["Low quality", "Low move coverage"],
        )
        assert len(assessment.issues) == 2
        assert "Low quality" in assessment.issues


# =============================================================================
# CleanupStats Tests
# =============================================================================


class TestCleanupStats:
    """Tests for CleanupStats dataclass."""

    def test_default_values(self):
        """Test stats initialize to zero."""
        stats = CleanupStats()
        assert stats.items_scanned == 0
        assert stats.databases_reported == 0

    def test_backward_compat_aliases(self):
        """Test backward compatibility aliases."""
        stats = CleanupStats()
        stats.items_scanned = 10

        assert stats.databases_scanned == 10

    def test_record_database_scan(self):
        """Test recording database scans."""
        stats = CleanupStats()
        stats.record_database_scan(5)
        assert stats.items_scanned == 5
        assert stats.last_scan_time > 0


# =============================================================================
# Daemon Initialization Tests
# =============================================================================


class TestDataCleanupDaemonInit:
    """Tests for daemon initialization."""

    def test_default_initialization(self):
        """Test daemon initializes with defaults."""
        daemon = DataCleanupDaemon()
        assert daemon.config is not None
        assert daemon._running is False
        # HandlerBase initializes to STOPPED until start() is called
        assert daemon._status == CoordinatorStatus.STOPPED

    def test_custom_config(self, mock_config):
        """Test daemon with custom config."""
        daemon = DataCleanupDaemon(config=mock_config)
        assert daemon.config.enabled is True
        assert daemon.config.scan_interval_seconds == 60

    def test_name_property(self, daemon):
        """Test name property."""
        assert daemon.name == "DataCleanupDaemon"

    def test_uptime_before_start(self, daemon):
        """Test uptime is zero before start."""
        assert daemon.uptime_seconds == 0.0


# =============================================================================
# Lifecycle Tests
# =============================================================================


class TestDaemonLifecycle:
    """Tests for daemon lifecycle."""

    @pytest.mark.asyncio
    async def test_start_disabled(self, mock_config):
        """Test that disabled daemon starts but _run_cycle does nothing."""
        mock_config.enabled = False
        daemon = DataCleanupDaemon(config=mock_config)

        with patch.object(daemon, "_run_cycle", new_callable=AsyncMock):
            await daemon.start()

        # HandlerBase still sets RUNNING, but _run_cycle() returns early when disabled
        assert daemon._status == CoordinatorStatus.RUNNING
        assert daemon._running
        await daemon.stop()

    @pytest.mark.asyncio
    async def test_start_idempotent(self, daemon):
        """Test that starting twice is safe."""
        with patch.object(daemon, "_run_cycle", new_callable=AsyncMock):
            await daemon.start()
            await daemon.start()  # Should not error

        assert daemon._running is True
        await daemon.stop()

    @pytest.mark.asyncio
    async def test_stop_cancels_task(self, daemon):
        """Test that stop cancels background loop."""
        with patch.object(daemon, "_run_cycle", new_callable=AsyncMock):
            await daemon.start()

        # HandlerBase uses _loop_task for the background loop
        assert daemon._running is True

        await daemon.stop()

        assert daemon._status == CoordinatorStatus.STOPPED
        assert not daemon._running

    @pytest.mark.asyncio
    async def test_stop_idempotent(self, daemon):
        """Test that stopping twice is safe."""
        await daemon.stop()
        await daemon.stop()  # Should not error
        assert daemon._status == CoordinatorStatus.STOPPED


# =============================================================================
# Database Assessment Tests
# =============================================================================


class TestDatabaseAssessment:
    """Tests for database assessment."""

    def test_assess_empty_database(self, daemon, temp_data_dir):
        """Test assessment of empty database."""
        db_path = temp_data_dir / "empty.db"
        create_test_database(db_path, num_games=0)

        assessment = daemon._assess_database(db_path)

        assert assessment.total_games == 0
        assert assessment.quality_score == 0.0

    def test_assess_database_with_games(self, daemon, temp_data_dir):
        """Test assessment of database with games."""
        db_path = temp_data_dir / "test.db"
        create_test_database(db_path, num_games=50, quality=0.8)

        with patch("app.quality.unified_quality.compute_game_quality_from_params") as mock_quality:
            mock_quality.return_value = MagicMock(quality_score=0.8)
            assessment = daemon._assess_database(db_path)

        assert assessment.total_games == 50
        assert assessment.sampled_games > 0

    def test_assess_database_quality_module_missing(self, daemon, temp_data_dir):
        """Test fallback when quality module not available."""
        db_path = temp_data_dir / "test.db"
        create_test_database(db_path, num_games=20)

        with patch.dict("sys.modules", {"app.quality.unified_quality": None}):
            with patch("builtins.__import__", side_effect=ImportError):
                assessment = daemon._assess_database(db_path)

        assert assessment.quality_score == 0.5  # Default fallback
        assert "Quality module not available" in assessment.issues


# =============================================================================
# Scan and Cleanup Tests
# =============================================================================


class TestScanAndCleanup:
    """Tests for scan and cleanup logic."""

    @pytest.mark.asyncio
    async def test_scan_no_databases(self, daemon):
        """Test scan with no databases."""
        await daemon._scan_and_cleanup()
        assert daemon._cleanup_stats.databases_scanned == 0

    @pytest.mark.asyncio
    async def test_scan_skips_canonical(self, daemon, temp_data_dir, mock_config):
        """Test that canonical databases are skipped when configured."""
        mock_config.require_canonical_pattern = True
        daemon = DataCleanupDaemon(config=mock_config)

        db_path = temp_data_dir / "canonical_hex8_2p.db"
        create_test_database(db_path, num_games=50)

        with patch.object(daemon, "_assess_database") as mock_assess:
            mock_assess.return_value = DatabaseAssessment(
                path=str(db_path),
                total_games=50,
                quality_score=0.05,  # Very low - would normally delete
                move_coverage=0.9,
                valid_victory_types=0.9,
            )
            await daemon._scan_and_cleanup()

        assert daemon._cleanup_stats.databases_reported == 0
        assert not daemon._audit_path.exists()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "games, quality, coverage, reason",
        [
            (100, 0.05, 0.9, "Low quality: 0.05"),
            (50, 0.9, 0.05, "Low move coverage: 5.0%"),
            (0, 0.0, 0.0, "No games"),
        ],
    )
    async def test_scan_reports_once_and_changes_nothing(
        self, daemon, temp_data_dir, games, quality, coverage, reason
    ):
        db_path = temp_data_dir / "poor.db"
        create_test_database(db_path, num_games=games)
        before = db_path.read_bytes()
        assessment = DatabaseAssessment(str(db_path), games, quality, coverage, 0.9)

        with patch.object(daemon, "_assess_database", return_value=assessment):
            await daemon._scan_and_cleanup()
            assert (await daemon.scan_now()) == {"scanned": 1, "reported": 1}

        entries = [json.loads(line) for line in daemon._audit_path.read_text().splitlines()]
        assert [(e["action"], e["reason"]) for e in entries] == [("report", reason)]
        assert db_path.read_bytes() == before
        assert sorted(p.name for p in temp_data_dir.iterdir()) == ["cleanup_audit.jsonl", "poor.db"]

    @pytest.mark.asyncio
    async def test_a_real_scan_does_not_change_the_file(self, daemon, temp_data_dir):
        db_path = temp_data_dir / "poor.db"
        create_test_database(db_path, num_games=20, quality=0.1)
        before = db_path.read_bytes()

        await daemon._scan_and_cleanup()

        assert daemon._cleanup_stats.databases_reported == 1
        assert db_path.read_bytes() == before

    @pytest.mark.asyncio
    async def test_a_program_can_save_its_first_game_after_the_scan(self, daemon, temp_data_dir):
        db_path = temp_data_dir / "new.db"
        create_test_database(db_path, num_games=0)

        await daemon._on_start()
        await daemon._scan_and_cleanup()

        with sqlite3.connect(db_path) as conn:  # Fails if the file was moved
            conn.execute("INSERT INTO games (game_id) VALUES ('first')")


# =============================================================================
# Event Handler Tests
# =============================================================================


class TestEventHandlers:
    """Tests for event handlers."""

    @pytest.mark.asyncio
    async def test_on_quality_alert_triggers_scan(self, daemon):
        """Test that quality alert triggers immediate scan."""
        daemon._running = True

        with patch.object(daemon, "_scan_and_cleanup", new_callable=AsyncMock) as mock_scan:
            event = SimpleNamespace(
                payload={
                    "database": "/path/to/bad.db",
                    "quality_score": 0.1,
                }
            )
            await daemon._on_quality_alert(event)

            mock_scan.assert_called_once()

    @pytest.mark.asyncio
    async def test_on_sync_completed_triggers_scan(self, daemon):
        """Test that sync completed triggers scan for significant sync."""
        daemon._running = True

        with patch.object(daemon, "_scan_and_cleanup", new_callable=AsyncMock) as mock_scan:
            event = SimpleNamespace(
                payload={
                    "games_synced": 500,  # > 100 threshold
                }
            )
            await daemon._on_sync_completed(event)

            mock_scan.assert_called_once()

    @pytest.mark.asyncio
    async def test_on_sync_completed_skips_small_sync(self, daemon):
        """Test that small sync doesn't trigger scan."""
        daemon._running = True

        with patch.object(daemon, "_scan_and_cleanup", new_callable=AsyncMock) as mock_scan:
            event = SimpleNamespace(
                payload={
                    "games_synced": 50,  # < 100 threshold
                }
            )
            await daemon._on_sync_completed(event)

            mock_scan.assert_not_called()


# =============================================================================
# Status and Metrics Tests
# =============================================================================


class TestStatusAndMetrics:
    """Tests for status and metrics methods."""

    def test_get_status(self, daemon):
        """Test get_status returns expected fields."""
        daemon._running = True
        daemon._cleanup_stats.items_scanned = 100
        daemon._cleanup_stats.databases_reported = 5

        status = daemon.get_status()

        assert status["running"] is True
        # January 2026: HandlerBase migrated - cleanup stats are under cleanup_stats key
        assert status["cleanup_stats"]["databases_scanned"] == 100
        assert status["cleanup_stats"]["databases_reported"] == 5
        assert "config" in status
        assert "directories" in status

    def test_get_metrics(self, daemon):
        """Test get_metrics returns protocol-compliant format.

        January 2026: HandlerBase get_metrics() returns _get_health_details() plus
        cleanup-specific fields. The 'status' key is NOT in get_metrics() -
        it's in get_status() instead. get_metrics() returns 'running' (boolean).

        Note: databases_scanned is a read-only property aliasing items_scanned.
        """
        daemon._running = True
        daemon._status = CoordinatorStatus.RUNNING
        daemon._cleanup_stats.items_scanned = 50  # databases_scanned is property for items_scanned

        metrics = daemon.get_metrics()

        assert metrics["name"] == "DataCleanupDaemon"
        assert metrics["running"] is True  # get_metrics has 'running', not 'status'
        assert metrics["databases_scanned"] == 50


# =============================================================================
# Health Check Tests
# =============================================================================


class TestHealthCheck:
    """Tests for health check."""

    def test_health_check_stopped(self, daemon):
        """Test health check when stopped.

        January 2026: HandlerBase health_check returns unhealthy when not running.
        A stopped daemon is NOT healthy - it should be started to be healthy.
        """
        daemon._running = False
        daemon._status = CoordinatorStatus.STOPPED

        result = daemon.health_check()

        # HandlerBase returns unhealthy when _running=False
        assert result.healthy is False
        assert result.status == CoordinatorStatus.STOPPED

    def test_health_check_disabled(self, mock_config):
        """Test health check when disabled but running.

        January 2026: When disabled, daemon still runs but _run_cycle does nothing.
        health_check() returns healthy=True with "disabled" message.
        """
        mock_config.enabled = False
        daemon = DataCleanupDaemon(config=mock_config)
        # Need to be running for health check to pass base class check
        daemon._running = True
        daemon._status = CoordinatorStatus.RUNNING

        result = daemon.health_check()

        assert result.healthy is True
        assert "disabled" in result.message.lower()

    def test_health_check_error_state(self, daemon):
        """Test health check in error state.

        January 2026: The daemon's health_check() doesn't explicitly check for ERROR status.
        It relies on base class which only checks _running. When running, it's considered healthy
        even with ERROR status. The status is just informational.
        """
        daemon._running = True
        daemon._status = CoordinatorStatus.ERROR
        daemon._last_error = "Test error"

        result = daemon.health_check()

        # Note: Daemon considers running daemons healthy regardless of status
        # ERROR status is informational; actual health is based on _running
        assert result.healthy is True
        assert result.status == CoordinatorStatus.ERROR

    def test_health_check_stale_scan(self, daemon):
        """Test health check with stale scan returns degraded status."""
        daemon._running = True
        daemon._status = CoordinatorStatus.RUNNING
        daemon._cleanup_stats.last_scan_time = time.time() - 3600  # 1 hour ago
        daemon.config.scan_interval_seconds = 60  # 1 minute interval

        result = daemon.health_check()

        # Degraded is still healthy=True but with degraded status
        assert result.status == CoordinatorStatus.DEGRADED
        assert "No scan" in result.message

    def test_health_check_running_ok(self, daemon):
        """Test health check when running normally."""
        daemon._running = True
        daemon._status = CoordinatorStatus.RUNNING
        daemon._cleanup_stats.last_scan_time = time.time()

        result = daemon.health_check()

        assert result.healthy is True


# =============================================================================
# Singleton Tests
# =============================================================================


class TestSingleton:
    """Tests for singleton pattern."""

    def test_get_cleanup_daemon_returns_singleton(self):
        """Test singleton access."""
        daemon1 = get_cleanup_daemon()
        daemon2 = get_cleanup_daemon()
        assert daemon1 is daemon2

    def test_reset_cleanup_daemon(self):
        """Test singleton reset."""
        daemon1 = get_cleanup_daemon()
        reset_cleanup_daemon()
        daemon2 = get_cleanup_daemon()
        assert daemon1 is not daemon2


# =============================================================================
# Audit Logging Tests
# =============================================================================


class TestAuditLogging:
    """Tests for audit log functionality."""

    def test_log_audit_action(self, daemon, temp_data_dir):
        """Test audit log writing."""
        assessment = DatabaseAssessment(
            path=str(temp_data_dir / "test.db"),
            total_games=100,
            quality_score=0.1,
            move_coverage=0.8,
            valid_victory_types=0.7,
            issues=["Low quality"],
        )

        daemon._log_audit_action("report", temp_data_dir / "test.db", assessment, "Test reason")

        # Check audit file was written
        with open(daemon._audit_path) as f:
            lines = f.readlines()

        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["action"] == "report"
        assert entry["reason"] == "Test reason"
        assert entry["quality_score"] == 0.1


# =============================================================================
# Scan Now Tests
# =============================================================================


class TestScanNow:
    """Tests for immediate scan trigger."""

    @pytest.mark.asyncio
    async def test_scan_now_returns_counts(self, daemon):
        """Test scan_now returns scan counts."""
        with patch.object(daemon, "_scan_and_cleanup", new_callable=AsyncMock):
            result = await daemon.scan_now()

        assert "scanned" in result
        assert "reported" in result

    @pytest.mark.asyncio
    async def test_scan_now_tracks_deltas(self, daemon, temp_data_dir):
        """Test scan_now tracks changes from scan."""
        # Pre-populate some stats
        daemon._cleanup_stats.items_scanned = 10

        with patch.object(daemon, "_scan_and_cleanup", new_callable=AsyncMock) as mock:
            async def increment_stats():
                daemon._cleanup_stats.items_scanned += 5
            mock.side_effect = increment_stats

            result = await daemon.scan_now()

        assert result["scanned"] == 5
