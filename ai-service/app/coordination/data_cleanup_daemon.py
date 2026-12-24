"""Automatic Data Cleanup Daemon (December 2025).

Reports poor quality game databases, and never moves or deletes one. Findings go
to cleanup_audit.jsonl.

January 2026: Migrated to HandlerBase for unified lifecycle and event handling.

Usage:
    from app.coordination.data_cleanup_daemon import DataCleanupDaemon

    daemon = DataCleanupDaemon.get_instance()
    await daemon.start()
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from app.coordination.handler_base import HandlerBase, HealthCheckResult, CoordinatorStatus
# December 2025: Use consolidated daemon stats base class
from app.coordination.daemon_stats import CleanupDaemonStats
from app.utils.sqlite_utils import connect_safe

logger = logging.getLogger(__name__)

# Import centralized thresholds
try:
    from app.config.thresholds import (
        CLEANUP_MOVE_COVERAGE_THRESHOLD,
        CLEANUP_QUALITY_THRESHOLD_REPORT,
        CLEANUP_SCAN_INTERVAL_SECONDS,
        SYNC_QUALITY_SAMPLE_SIZE,
    )
except ImportError:
    # Fallback if thresholds not available
    CLEANUP_QUALITY_THRESHOLD_REPORT = 0.3
    CLEANUP_MOVE_COVERAGE_THRESHOLD = 0.1
    CLEANUP_SCAN_INTERVAL_SECONDS = 3600
    SYNC_QUALITY_SAMPLE_SIZE = 20


@dataclass
class CleanupConfig:
    """Configuration for data cleanup daemon.

    Thresholds are loaded from app.config.thresholds for centralized configuration.
    """

    enabled: bool = True
    scan_interval_seconds: int = CLEANUP_SCAN_INTERVAL_SECONDS
    # Quality thresholds - from centralized config
    quality_threshold_report: float = CLEANUP_QUALITY_THRESHOLD_REPORT
    move_coverage_threshold: float = CLEANUP_MOVE_COVERAGE_THRESHOLD
    # Sampling
    quality_sample_size: int = SYNC_QUALITY_SAMPLE_SIZE * 2  # More samples for cleanup
    # Directories
    data_dir: Path = field(default_factory=lambda: Path("data/games"))
    # Safety
    require_canonical_pattern: bool = True  # Only report non-canonical DBs


@dataclass
class DatabaseAssessment:
    """Assessment result for a single database."""

    path: str
    total_games: int
    quality_score: float
    move_coverage: float
    valid_victory_types: float
    issues: list[str] = field(default_factory=list)
    sampled_games: int = 0

    def __post_init__(self):
        if isinstance(self.path, Path):
            self.path = str(self.path)


@dataclass
class CleanupStats(CleanupDaemonStats):
    """Statistics from cleanup operations.

    December 2025: Now extends CleanupDaemonStats for consistent tracking.
    Inherits: items_scanned, items_cleaned, items_quarantined, bytes_reclaimed,
              record_cleanup(), is_healthy(), to_dict(), etc.
    """

    # DataCleanup-specific fields
    databases_reported: int = 0  # Poor quality databases in the last scan

    # Backward compatibility alias
    @property
    def databases_scanned(self) -> int:
        """Alias for items_scanned (backward compatibility)."""
        return self.items_scanned

    def record_database_scan(self, scanned: int = 1) -> None:
        """Record databases scanned."""
        self.items_scanned += scanned
        self.last_scan_time = time.time()


class DataCleanupDaemon(HandlerBase):
    """Daemon that reports poor quality game databases.

    It never moves or deletes one: its games may still be recovered, and a
    program may have created an empty one for its first game. Findings (no games,
    quality < 30%, move coverage < 10%) go to cleanup_audit.jsonl.

    January 2026: Migrated to HandlerBase for unified lifecycle, event
    handling, singleton management, and health checks.
    """

    def __init__(self, config: CleanupConfig | None = None):
        daemon_config = config or CleanupConfig()

        super().__init__(
            name="DataCleanupDaemon",
            config=daemon_config,
            cycle_interval=float(daemon_config.scan_interval_seconds),
        )

        self.node_id = socket.gethostname()
        self._cleanup_stats = CleanupStats()

        # Resolve directories
        base_dir = Path(__file__).resolve().parent.parent.parent
        self._data_dir = base_dir / daemon_config.data_dir
        self._reported: dict[Path, str] = {}
        self._audit_path = self._data_dir / "cleanup_audit.jsonl"

        logger.info(
            f"DataCleanupDaemon initialized: "
            f"report_threshold={daemon_config.quality_threshold_report}"
        )

    # =========================================================================
    # Backward Compatibility
    # =========================================================================

    @property
    def config(self) -> CleanupConfig:
        """Backward-compatible config access.

        January 2026: HandlerBase stores config as _config, this provides
        the old public API for tests and external callers.
        """
        return self._config

    # =========================================================================
    # HandlerBase Overrides
    # =========================================================================

    def _get_event_subscriptions(self) -> dict[str, Callable[[dict[str, Any]], Any]]:
        """Return event subscriptions for reactive cleanup.

        January 2026: Migrated from _subscribe_to_events() to HandlerBase pattern.
        The daemon responds to:
        - DATA_QUALITY_ALERT: Immediate scan when quality issues detected
        - DATA_SYNC_COMPLETED: Scan new data after sync completes
        """
        return {
            "data_quality_alert": self._on_quality_alert,
            "data_sync_completed": self._on_sync_completed,
        }

    async def _on_start(self) -> None:
        """Called when daemon starts."""
        logger.info(
            f"[{self.name}] Started: interval={self._cycle_interval}s, "
            f"data_dir={self._data_dir}"
        )

    async def _run_cycle(self) -> None:
        """Main work loop - scan and cleanup databases."""
        if not self._config.enabled:
            return

        await self._scan_and_cleanup()
        self._cleanup_stats.last_scan_time = time.time()

    async def _on_quality_alert(self, event: Any) -> None:
        """Handle DATA_QUALITY_ALERT - trigger immediate scan.

        Quality alerts indicate poor quality data has been detected.
        We immediately trigger a cleanup scan instead of waiting.
        """
        try:
            payload = self._get_payload(event)
            db_path = payload.get("database") or payload.get("db_path")
            quality_score = payload.get("quality_score", 0.0)

            logger.info(
                f"[{self.name}] Quality alert received: "
                f"db={db_path}, quality={quality_score:.1%}"
            )

            # Trigger immediate scan
            if self._running:
                await self._scan_and_cleanup()
                self._record_success()
        except (KeyError, TypeError, ValueError) as e:
            self._record_error(f"Error handling quality alert: {e}")

    async def _on_sync_completed(self, event: Any) -> None:
        """Handle DATA_SYNC_COMPLETED - scan for quality after sync.

        After new data is synced, we scan to check quality of newly
        received databases.
        """
        try:
            payload = self._get_payload(event)
            games_synced = payload.get("games_synced", 0)

            if games_synced > 100:  # Only scan if significant data was synced
                logger.info(
                    f"[{self.name}] Sync completed ({games_synced} games), "
                    "triggering quality scan"
                )
                if self._running:
                    await self._scan_and_cleanup()
                    self._record_success()
        except (KeyError, TypeError, ValueError) as e:
            self._record_error(f"Error handling sync completed: {e}")

    async def _scan_and_cleanup(self) -> None:
        """Scan all databases and report poor quality ones."""
        if not self._data_dir.exists():
            logger.debug(f"Data directory not found: {self._data_dir}")
            return

        databases = list(self._data_dir.glob("*.db"))
        databases = [
            db
            for db in databases
            if not db.name.startswith(".")
            and "manifest" not in db.name
            and "schema" not in db.name
        ]

        if not databases:
            logger.debug("No databases found to scan")
            return

        logger.info(f"Scanning {len(databases)} databases for quality")

        reported = 0

        for db_path in databases:
            try:
                # Jan 3, 2026: Wrap blocking SQLite in asyncio.to_thread()
                assessment = await asyncio.to_thread(self._assess_database, db_path)
                self._cleanup_stats.record_database_scan()

                # Skip canonical databases if configured
                if self._config.require_canonical_pattern:
                    if db_path.name.startswith("canonical_"):
                        logger.debug(f"Skipping canonical database: {db_path.name}")
                        continue

                if assessment.total_games == 0:
                    reason = "No games"
                elif assessment.quality_score < self._config.quality_threshold_report:
                    reason = f"Low quality: {assessment.quality_score:.2f}"
                elif assessment.move_coverage < self._config.move_coverage_threshold:
                    reason = f"Low move coverage: {assessment.move_coverage:.1%}"
                else:
                    self._reported.pop(db_path, None)
                    continue
                self._report_database(db_path, assessment, reason)
                reported += 1

            except (RuntimeError, OSError, sqlite3.Error) as e:
                logger.warning(f"Failed to assess {db_path.name}: {e}")

        self._cleanup_stats.databases_reported = reported
        if reported:
            logger.info(f"Scan complete: {reported} poor quality databases, all left in place")

    def _assess_database(self, db_path: Path) -> DatabaseAssessment:
        """Assess database quality by sampling recent games."""
        try:
            from app.quality.unified_quality import compute_game_quality_from_params
        except ImportError:
            # Fallback if quality module not available
            return DatabaseAssessment(
                path=str(db_path),
                total_games=0,
                quality_score=0.5,  # Assume medium quality
                move_coverage=1.0,
                valid_victory_types=1.0,
                issues=["Quality module not available"],
            )

        conn = connect_safe(db_path, timeout=10.0, wal_mode=False)  # Leave its mode alone

        try:
            # Get total game count
            cursor = conn.execute("SELECT COUNT(*) FROM games")
            total_games = cursor.fetchone()[0]

            if total_games == 0:
                return DatabaseAssessment(
                    path=str(db_path),
                    total_games=0,
                    quality_score=0.0,
                    move_coverage=0.0,
                    valid_victory_types=0.0,
                    issues=["No games in database"],
                )

            # Sample recent games
            cursor = conn.execute(
                """
                SELECT game_id, game_status, winner, termination_reason,
                       total_moves, board_type
                FROM games
                ORDER BY created_at DESC
                LIMIT ?
            """,
                (self._config.quality_sample_size,),
            )
            games = cursor.fetchall()

            # Check move coverage
            try:
                cursor = conn.execute(
                    """
                    SELECT COUNT(DISTINCT g.game_id)
                    FROM games g
                    JOIN game_moves m ON g.game_id = m.game_id
                    ORDER BY g.created_at DESC
                    LIMIT ?
                """,
                    (self._config.quality_sample_size,),
                )
                games_with_moves = cursor.fetchone()[0]
                move_coverage = games_with_moves / max(len(games), 1)
            except sqlite3.OperationalError:
                # game_moves table might not exist
                move_coverage = 1.0  # Assume OK if table doesn't exist

            # Check victory types
            from app.utils.victory_type import is_valid_victory_type

            valid_victory = 0
            for g in games:
                if is_valid_victory_type(g["termination_reason"]):
                    valid_victory += 1
            valid_victory_pct = valid_victory / max(len(games), 1)

            # Compute quality scores
            quality_scores = []
            issues = []

            for g in games:
                try:
                    q = compute_game_quality_from_params(
                        game_id=g["game_id"],
                        game_status=g["game_status"],
                        winner=g["winner"],
                        termination_reason=g["termination_reason"],
                        total_moves=g["total_moves"],
                        board_type=g["board_type"] or "square8",
                    )
                    quality_scores.append(q.quality_score)
                except (KeyError, TypeError, ValueError) as e:
                    issues.append(f"Quality error: {e}")
                    quality_scores.append(0.3)

            avg_quality = sum(quality_scores) / max(len(quality_scores), 1)

            # Add issues for low scores
            if avg_quality < self._config.quality_threshold_report:
                issues.append(f"Low quality: {avg_quality:.2f}")
            if move_coverage < self._config.move_coverage_threshold:
                issues.append(f"Low move coverage: {move_coverage:.1%}")
            if valid_victory_pct < 0.5:
                issues.append(f"Low valid victory types: {valid_victory_pct:.1%}")

            return DatabaseAssessment(
                path=str(db_path),
                total_games=total_games,
                quality_score=avg_quality,
                move_coverage=move_coverage,
                valid_victory_types=valid_victory_pct,
                issues=issues,
                sampled_games=len(games),
            )

        finally:
            conn.close()

    def _report_database(self, db_path: Path, assessment: DatabaseAssessment, reason: str) -> None:
        """Log a poor quality database, once per finding. The file stays where it is."""
        if self._reported.get(db_path) == reason:
            return
        self._reported[db_path] = reason
        logger.warning(f"{db_path.name} left in place: {reason}")
        self._log_audit_action("report", db_path, assessment, reason)
        self._record_success()

    def _log_audit_action(
        self,
        action: str,
        db_path: Path,
        assessment: DatabaseAssessment,
        reason: str,
    ) -> None:
        """Log cleanup action to audit file."""
        try:
            with open(self._audit_path, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "action": action,
                            "path": str(db_path),
                            "reason": reason,
                            "quality_score": assessment.quality_score,
                            "total_games": assessment.total_games,
                            "move_coverage": assessment.move_coverage,
                            "valid_victory_types": assessment.valid_victory_types,
                            "issues": assessment.issues,
                            "timestamp": datetime.now().isoformat(),
                            "node_id": self.node_id,
                        }
                    )
                    + "\n"
                )
        except (OSError, IOError) as e:
            logger.error(f"Failed to write audit log: {e}")

    def get_status(self) -> dict[str, Any]:
        """Get daemon status."""
        base_status = super().get_status()
        return {
            **base_status,
            "node_id": self.node_id,
            "config": {
                "enabled": self._config.enabled,
                "scan_interval_seconds": self._config.scan_interval_seconds,
                "quality_threshold_report": self._config.quality_threshold_report,
                "move_coverage_threshold": self._config.move_coverage_threshold,
            },
            "cleanup_stats": {
                "databases_scanned": self._cleanup_stats.databases_scanned,
                "databases_reported": self._cleanup_stats.databases_reported,
                "last_scan_time": self._cleanup_stats.last_scan_time,
            },
            "directories": {
                "data_dir": str(self._data_dir),
                "audit_path": str(self._audit_path),
            },
        }

    def get_metrics(self) -> dict[str, Any]:
        """Get daemon metrics in protocol-compliant format."""
        base_metrics = self._get_health_details()
        return {
            **base_metrics,
            # Cleanup-specific metrics
            "databases_scanned": self._cleanup_stats.databases_scanned,
            "databases_reported": self._cleanup_stats.databases_reported,
        }

    def health_check(self) -> HealthCheckResult:
        """Check daemon health.

        January 2026: Migrated to use HandlerBase patterns.
        """
        # Use base class for common checks
        base_result = super().health_check()
        if not base_result.healthy:
            return base_result

        if not self._config.enabled:
            return HealthCheckResult(
                healthy=True,
                status=CoordinatorStatus.STOPPED,
                message="Daemon disabled by configuration",
            )

        # Check for stale scan
        if self._cleanup_stats.last_scan_time > 0:
            scan_age = time.time() - self._cleanup_stats.last_scan_time
            if scan_age > self._config.scan_interval_seconds * 3:
                return HealthCheckResult(
                    healthy=True,
                    status=CoordinatorStatus.DEGRADED,
                    message=f"No scan in {scan_age:.0f}s (interval: {self._config.scan_interval_seconds}s)",
                    details={
                        **base_result.details,
                        "seconds_since_last_scan": scan_age,
                    },
                )

        # Return healthy with cleanup-specific details
        return HealthCheckResult(
            healthy=True,
            status=self._status,
            message="Operating normally",
            details={
                **base_result.details,
                "databases_scanned": self._cleanup_stats.databases_scanned,
                "databases_reported": self._cleanup_stats.databases_reported,
            },
        )

    async def scan_now(self) -> dict[str, int]:
        """Trigger an immediate scan cycle.

        Returns:
            Dict with scan results (scanned, reported counts).
        """
        before = self._cleanup_stats.databases_scanned
        await self._scan_and_cleanup()
        return {
            "scanned": self._cleanup_stats.databases_scanned - before,
            "reported": self._cleanup_stats.databases_reported,
        }


# ============================================================================
# Singleton Access (HandlerBase provides get_instance/reset_instance)
# ============================================================================


def get_cleanup_daemon() -> DataCleanupDaemon:
    """Get the singleton DataCleanupDaemon instance.

    January 2026: Now uses HandlerBase singleton pattern.
    """
    return DataCleanupDaemon.get_instance()


def reset_cleanup_daemon() -> None:
    """Reset the singleton (for testing).

    January 2026: Now uses HandlerBase singleton pattern.
    """
    DataCleanupDaemon.reset_instance()


__all__ = [
    "CleanupConfig",
    "CleanupStats",
    "DataCleanupDaemon",
    "DatabaseAssessment",
    "get_cleanup_daemon",
    "reset_cleanup_daemon",
]
