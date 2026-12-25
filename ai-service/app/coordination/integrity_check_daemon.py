"""Integrity Check Daemon for RingRift Data Quality.

This daemon periodically scans game databases for integrity issues,
specifically focusing on games without move data (orphan games).

Features:
- Periodic scanning of all game databases
- Detection of games without move data
- Quarantine markers for later review
- Expiry of old markers without deleting games or saved positions
- Event emission for monitoring

December 2025: Created for Phase 6 of Move Data Integrity Enforcement.
December 2025: Migrated from BaseDaemon to HandlerBase pattern.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
from contextlib import closing, suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.coordination.contracts import CoordinatorStatus
from app.coordination.handler_base import HandlerBase, HealthCheckResult
from app.utils.file_names import is_pulled_copy
from app.utils.sqlite_utils import open_readonly_sqlite

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class IntegrityCheckConfig:
    """Configuration for IntegrityCheckDaemon.

    December 2025: Simplified - no longer inherits from DaemonConfig.
    HandlerBase uses cycle_interval directly.

    Attributes:
        check_interval_seconds: How often to scan for integrity issues (default: 1 hour)
        data_dir: Directory containing game databases
        quarantine_after_days: Days to keep quarantine markers (default: 7)
        max_orphans_per_scan: Max orphan games to process per scan (default: 1000)
        emit_events: Whether to emit events for monitoring
    """

    check_interval_seconds: int = 3600  # 1 hour
    data_dir: str = ""
    quarantine_after_days: int = 7
    max_orphans_per_scan: int = 1000
    emit_events: bool = True

    @classmethod
    def from_env(cls, prefix: str = "RINGRIFT_INTEGRITY") -> IntegrityCheckConfig:
        """Load configuration from environment variables."""
        config = cls()

        # Check interval
        interval_key = f"{prefix}_INTERVAL"
        if os.environ.get(interval_key):
            with suppress(ValueError):
                config.check_interval_seconds = int(os.environ[interval_key])

        # Daemon-specific env vars
        if os.environ.get(f"{prefix}_DATA_DIR"):
            config.data_dir = os.environ.get(f"{prefix}_DATA_DIR", "")

        if os.environ.get(f"{prefix}_QUARANTINE_DAYS"):
            with suppress(ValueError):
                config.quarantine_after_days = int(os.environ.get(f"{prefix}_QUARANTINE_DAYS", "7"))

        if os.environ.get(f"{prefix}_MAX_ORPHANS"):
            with suppress(ValueError):
                config.max_orphans_per_scan = int(os.environ.get(f"{prefix}_MAX_ORPHANS", "1000"))

        return config


# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class OrphanGame:
    """Information about an orphan game (game without move data)."""

    game_id: str
    db_path: str
    board_type: str
    num_players: int
    total_moves: int  # Claimed moves in games table
    created_at: str
    game_status: str


@dataclass
class IntegrityCheckResult:
    """Result of an integrity check scan."""

    scan_time: str = ""
    databases_scanned: int = 0
    orphan_games_found: int = 0
    orphan_games_quarantined: int = 0
    orphan_games_cleaned: int = 0  # Expired marker count. No game is deleted.
    errors: list[str] = field(default_factory=list)
    details_by_db: dict[str, int] = field(default_factory=dict)


# =============================================================================
# Daemon Implementation
# =============================================================================


def _open_archive(db_path: Path) -> sqlite3.Connection:
    # Discovery and writes are separate steps. Never recreate a moved archive.
    return sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=rw", uri=True)


def _require_marker_table(conn: sqlite3.Connection) -> None:
    """Permit only direct DML on the known metadata table, inside the writer lock."""
    fields = {"game_id", "detected_at", "reason", "original_status", "board_type", "num_players"}
    columns = conn.execute("PRAGMA table_xinfo(orphaned_games)").fetchall()
    if {row[1] for row in columns} != fields or [row[1] for row in columns if row[5]] != ["game_id"]:
        raise sqlite3.DatabaseError("Unrecognized quarantine marker schema")
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name='orphaned_games' COLLATE NOCASE"
    ).fetchone():
        raise sqlite3.DatabaseError("Unexpected quarantine trigger")

    # Foreign-key cascades can also change other tables without an explicit trigger.
    def authorize(action, table, column, database, source):
        if action in (sqlite3.SQLITE_DELETE, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_INSERT) and (
            database != "main" or table != "orphaned_games" or source is not None
        ):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(authorize)


class IntegrityCheckDaemon(HandlerBase):
    """Periodic data integrity validation daemon.

    Records games with no normalized move rows at scan time. Expiration
    applies only to the observation, never to the game or its history.

    December 2025: Migrated to HandlerBase pattern.
    - Uses HandlerBase singleton (get_instance/reset_instance)
    - Uses _stats for metrics tracking
    """

    DAEMON_NAME = "integrity_check"

    def __init__(self, config: IntegrityCheckConfig | None = None):
        """Initialize IntegrityCheckDaemon.

        Args:
            config: Configuration. If None, loads from environment.
        """
        self._daemon_config = config or IntegrityCheckConfig.from_env()

        # Default data directory
        if not self._daemon_config.data_dir:
            self._daemon_config.data_dir = str(Path(__file__).parent.parent.parent / "data" / "games")

        super().__init__(
            name="IntegrityCheckDaemon",
            config=self._daemon_config,
            cycle_interval=float(self._daemon_config.check_interval_seconds),
        )

        # Daemon-specific state
        self._last_result: IntegrityCheckResult | None = None
        self._total_orphans_found = 0
        self._total_orphans_cleaned = 0

    @property
    def config(self) -> IntegrityCheckConfig:
        """Get daemon configuration."""
        return self._daemon_config

    async def _run_cycle(self) -> None:
        """Run one integrity check cycle."""
        logger.info("Starting integrity check cycle...")

        result = IntegrityCheckResult(scan_time=datetime.now(timezone.utc).isoformat())

        try:
            # Find all game databases
            databases = self._find_databases()
            result.databases_scanned = len(databases)

            if not databases:
                logger.warning(f"No databases found in {self.config.data_dir}")
                self._last_result = result
                return

            # Check each database for orphan games
            for db_path in databases:
                try:
                    orphans = await self._check_database(db_path)
                    result.details_by_db[str(db_path)] = len(orphans)

                    if orphans:
                        result.orphan_games_found += len(orphans)
                        logger.warning(f"Found {len(orphans)} orphan games in {db_path.name}")

                        # Quarantine orphan games
                        quarantined = await self._quarantine_orphans(db_path, orphans)
                        result.orphan_games_quarantined += quarantined

                    # Never expire markers after a failed scan or quarantine write.
                    result.orphan_games_cleaned += await self._cleanup_quarantine(db_path)
                except Exception as e:
                    error_msg = f"Error checking {db_path.name}: {e}"
                    result.errors.append(error_msg)
                    logger.exception(error_msg)

            # Update totals
            self._total_orphans_found += result.orphan_games_found
            self._total_orphans_cleaned += result.orphan_games_cleaned

            # Emit event if configured
            if self.config.emit_events and result.orphan_games_found > 0:
                await self._emit_integrity_event(result)

            logger.info(
                f"Integrity check complete: "
                f"{result.databases_scanned} DBs scanned, "
                f"{result.orphan_games_found} orphans found, "
                f"{result.orphan_games_quarantined} quarantined, "
                f"{result.orphan_games_cleaned} markers expired"
            )

        except Exception as e:
            result.errors.append(f"Cycle error: {e}")
            logger.exception("Error in integrity check cycle")

        self._last_result = result

    def _find_databases(self) -> list[Path]:
        """Find all game databases to check."""
        data_dir = Path(self.config.data_dir)
        if not data_dir.exists():
            return []

        databases = []
        for pattern in ["*.db", "**/*.db"]:
            databases.extend(data_dir.glob(pattern))

        # Filter out non-game databases
        databases = [
            db
            for db in databases
            if not is_pulled_copy(db, data_dir)  # Nothing else may write to these
            and "jsonl" not in db.name and "sync" not in db.name and "elo" not in db.name and "registry" not in db.name
        ]

        return list(set(databases))

    async def _check_database(self, db_path: Path) -> list[OrphanGame]:
        """Check a database for orphan games.

        Args:
            db_path: Path to database

        Returns:
            List of OrphanGame objects
        """
        orphans: list[OrphanGame] = []

        def _check_sync() -> list[OrphanGame]:
            conn = open_readonly_sqlite(db_path)
            try:
                # Check if game_moves table exists
                cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='game_moves'")
                has_moves_table = cursor.fetchone() is not None

                if not has_moves_table:
                    # No moves table means all games might be orphans, but we can't verify
                    return []

                # Find games with no moves
                cursor = conn.execute(
                    """
                    SELECT g.game_id, g.board_type, g.num_players, g.total_moves,
                           g.created_at, g.game_status
                    FROM games g
                    LEFT JOIN game_moves m ON g.game_id = m.game_id
                    WHERE m.game_id IS NULL
                    LIMIT ?
                """,
                    (self.config.max_orphans_per_scan,),
                )

                results = []
                for row in cursor:
                    results.append(
                        OrphanGame(
                            game_id=row[0],
                            db_path=str(db_path),
                            board_type=row[1],
                            num_players=row[2],
                            total_moves=row[3],
                            created_at=row[4],
                            game_status=row[5],
                        )
                    )

                return results
            finally:
                conn.close()

        # Run sync DB operation in executor to avoid blocking
        loop = asyncio.get_running_loop()
        orphans = await loop.run_in_executor(None, _check_sync)

        return orphans

    async def _quarantine_orphans(self, db_path: Path, orphans: list[OrphanGame]) -> int:
        """Record observations without moving games. Count only newly inserted markers."""

        def _quarantine_sync() -> int:
            with closing(_open_archive(db_path)) as conn, conn:
                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS orphaned_games (
                        game_id TEXT PRIMARY KEY,
                        detected_at TEXT NOT NULL,
                        reason TEXT,
                        original_status TEXT,
                        board_type TEXT,
                        num_players INTEGER
                    )
                    """
                )
                _require_marker_table(conn)
                detected_at = datetime.now(timezone.utc).isoformat()
                # A writer may have completed a turn or replaced a row since discovery.
                # Read the current metadata and recheck eligibility under the same lock.
                cursor = conn.executemany(
                    """INSERT OR IGNORE INTO orphaned_games
                           (game_id, detected_at, reason, original_status, board_type, num_players)
                       SELECT g.game_id, ?, 'No normalized move rows at scan', g.game_status, g.board_type, g.num_players
                       FROM games g
                       WHERE g.game_id = ? COLLATE BINARY
                         AND g.game_status IN ('completed', 'finished', 'complete')
                         AND NOT EXISTS (SELECT 1 FROM game_moves m WHERE m.game_id = g.game_id)""",
                    ((detected_at, orphan.game_id) for orphan in orphans),
                )
                return cursor.rowcount

        return await asyncio.to_thread(_quarantine_sync)

    async def _cleanup_quarantine(self, db_path: Path) -> int:
        """Expire observations only. An old marker says nothing about recoverability."""

        def _cleanup_sync() -> int:
            with closing(_open_archive(db_path)) as conn, conn:
                if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='orphaned_games'").fetchone():
                    return 0
                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("BEGIN IMMEDIATE")
                _require_marker_table(conn)
                # Accept both the daemon's ISO timestamps and SQLite's space separator.
                # Missing or unparseable timestamps cannot establish expiry.
                cursor = conn.execute(
                    "DELETE FROM orphaned_games WHERE julianday(detected_at) < julianday('now', ?)",
                    (f"-{self.config.quarantine_after_days} days",),
                )
                return cursor.rowcount

        return await asyncio.to_thread(_cleanup_sync)

    async def _emit_integrity_event(self, result: IntegrityCheckResult) -> None:
        """Emit event about integrity issues found."""
        try:
            from app.coordination.event_router import DataEventType, get_event_bus

            bus = get_event_bus()
            await bus.publish(
                DataEventType.QUALITY_DEGRADED,
                {
                    "source": "IntegrityCheckDaemon",
                    "event_type": "orphan_games_detected",
                    "orphan_games_found": result.orphan_games_found,
                    "databases_scanned": result.databases_scanned,
                    "details": result.details_by_db,
                    "scan_time": result.scan_time,
                },
            )
        except Exception as e:
            logger.exception("Failed to emit integrity event: %s", e)

    def health_check(self) -> HealthCheckResult:
        """Return daemon health status."""
        is_healthy = self.is_running

        details = {
            "running": self.is_running,
            "total_orphans_found": self._total_orphans_found,
            "total_orphans_cleaned": self._total_orphans_cleaned,
            "data_dir": self.config.data_dir,
        }

        if self._last_result:
            details["last_scan"] = self._last_result.scan_time
            details["last_orphans_found"] = self._last_result.orphan_games_found
            details["last_errors"] = len(self._last_result.errors)

        return HealthCheckResult(
            healthy=is_healthy,
            status=CoordinatorStatus.RUNNING if is_healthy else CoordinatorStatus.STOPPED,
            message="Integrity check daemon running" if is_healthy else "Daemon not running",
            details=details,
        )

    def get_status(self) -> dict[str, Any]:
        """Get daemon status for monitoring dashboards.

        Returns:
            Dict with running state, config, stats, and last scan results.
        """
        status = {
            "running": self._running,
            "config": {
                "check_interval_seconds": self.config.check_interval_seconds,
                "data_dir": self.config.data_dir,
                "quarantine_after_days": self.config.quarantine_after_days,
                "max_orphans_per_scan": self.config.max_orphans_per_scan,
            },
            "stats": {
                "cycles_completed": self._stats.cycles_completed,
                "last_activity": (
                    datetime.fromtimestamp(self._stats.last_activity).isoformat()
                    if self._stats.last_activity > 0
                    else None
                ),
                "errors_count": self._stats.errors_count,
                "total_orphans_found": self._total_orphans_found,
                "total_orphans_cleaned": self._total_orphans_cleaned,
            },
        }

        if self._last_result:
            status["last_scan"] = {
                "scan_time": self._last_result.scan_time,
                "databases_scanned": self._last_result.databases_scanned,
                "orphan_games_found": self._last_result.orphan_games_found,
                "orphan_games_quarantined": self._last_result.orphan_games_quarantined,
                "errors": self._last_result.errors,
            }

        return status


# =============================================================================
# Singleton Access (using HandlerBase class methods)
# =============================================================================


def get_integrity_check_daemon() -> IntegrityCheckDaemon:
    """Get or create the singleton IntegrityCheckDaemon instance.

    Uses HandlerBase.get_instance() for thread-safe singleton access.
    """
    return IntegrityCheckDaemon.get_instance()


def reset_integrity_check_daemon() -> None:
    """Reset the singleton instance (for testing).

    Uses HandlerBase.reset_instance() for thread-safe cleanup.
    """
    IntegrityCheckDaemon.reset_instance()
