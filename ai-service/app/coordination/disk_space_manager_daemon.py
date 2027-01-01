"""Disk Space Manager Daemon.

Proactive disk space management for training nodes and coordinators.
Monitors disk usage and triggers cleanup before reaching critical thresholds.

Features:
- Proactive cleanup at 70% (aligned with DISK_SYNC_TARGET_PERCENT)
- Removes old logs and old checkpoints
- Deletes a game database only if it is an owc_import whose games are all in the canonical ones
- Config-aware: prioritizes keeping data for active training configs
- Event-driven: emits DISK_CLEANUP_TRIGGERED, DISK_SPACE_LOW events

December 2025: Created for permanent disk management solution.

Usage:
    from app.coordination.disk_space_manager_daemon import (
        DiskSpaceManagerDaemon,
        DiskSpaceConfig,
        get_disk_space_daemon,
    )

    # Start the daemon
    daemon = get_disk_space_daemon()
    await daemon.start()

    # Check current disk status
    status = daemon.get_disk_status()
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config.s3_switch import S3_SWITCH, s3_enabled
from app.config.thresholds import DISK_CRITICAL_PERCENT, DISK_PRODUCTION_HALT_PERCENT
from app.coordination.canonical_schema import find_game_not_in_canonical, import_version
from app.coordination.handler_base import HandlerBase, HealthCheckResult
from app.coordination.event_utils import parse_config_key
from app.coordination.contracts import CoordinatorStatus
from app.coordination.sync_policy import DEFAULT_INTERNAL_WRITE_MIN_FREE_GB

logger = logging.getLogger(__name__)

_OWC_PATH = Path("/Volumes/RingRift-Data")


# =============================================================================
# Protected Patterns - NEVER DELETE THESE
# =============================================================================

# CRITICAL: Files matching these patterns must NEVER be deleted by cleanup.
# This is a safety measure to prevent accidental data loss.
PROTECTED_PATTERNS = [
    "canonical_*.db",       # Canonical game databases - source of truth
    "unified_elo*.db",      # Elo ratings database
    "registry.db",          # Model registry
    "coordination.db",      # Coordination state
    "work_queue.db",        # Active work queue
    "*_backup*.db",         # Backup files
    "*.npz",                # Training data files - always protected
    #                       # Mar 1, 2026: Moved from COORDINATOR_PROTECTED_PATTERNS
    #                       # to PROTECTED_PATTERNS. NPZ files are critical for training
    #                       # and take 1-17 minutes to re-export. Deleting them causes
    #                       # training pipeline stalls (all 12 NPZ files were deleted
    #                       # by S3-backed cleanup on Feb 28, halting training for hours).
    #                       # The S3 re-download path in training_executor.py is a fallback,
    #                       # not a primary data flow.
]

# Phase 6 Step 11: Additional coordinator-only protections (currently empty
# since NPZ protection was moved to PROTECTED_PATTERNS above).
COORDINATOR_PROTECTED_PATTERNS: list[str] = []

# Directories that should never have files auto-deleted
PROTECTED_DIRECTORIES = [
    "coordination",         # State databases
    "model_registry",       # Model metadata
    "registry_backups",     # Registry backups
]


def _may_hold_games(file: Path) -> bool:
    """Whether a log can be the only record of a game, by its name and folder (soak.jsonl.log)."""
    return any(part in file.name.lower() for part in (".jsonl", ".db", ".sqlite", ".bak")) or any(
        "quarantine" in folder.lower() for folder in file.parts[:-1]
    )


def _size(file: Path) -> int:
    """Its size in bytes; 0 if there is no such file."""
    try:
        return file.stat().st_size
    except FileNotFoundError:
        return 0


def _is_protected_file(file_path: Path) -> bool:
    """Check if a file is protected from deletion.

    CRITICAL: This function must be called before any file deletion.
    Protected files include canonical databases, training data, and
    coordination state.

    Phase 6 Step 11: Coordinator nodes additionally protect NPZ files
    via COORDINATOR_PROTECTED_PATTERNS. Non-coordinator nodes can delete
    NPZ files if verified in S3.
    """
    import fnmatch

    filename = file_path.name

    # Check filename patterns
    for pattern in PROTECTED_PATTERNS:
        if fnmatch.fnmatch(filename, pattern):
            logger.debug(f"Protected file (pattern {pattern}): {filename}")
            return True

    # Phase 6 Step 11: Check coordinator-only protected patterns
    # NPZ files are only protected on coordinator nodes
    try:
        from app.config.env import env
        if env.is_coordinator:
            for pattern in COORDINATOR_PROTECTED_PATTERNS:
                if fnmatch.fnmatch(filename, pattern):
                    logger.debug(
                        f"Protected file (coordinator pattern {pattern}): {filename}"
                    )
                    return True
    except ImportError:
        # If env not available, be conservative and protect NPZ files
        for pattern in COORDINATOR_PROTECTED_PATTERNS:
            if fnmatch.fnmatch(filename, pattern):
                logger.debug(
                    f"Protected file (coordinator pattern {pattern}, "
                    f"env unavailable - conservative): {filename}"
                )
                return True

    # Check parent directories
    for parent in file_path.parents:
        if parent.name in PROTECTED_DIRECTORIES:
            logger.debug(f"Protected file (directory {parent.name}): {filename}")
            return True

    return False


# =============================================================================
# Disk Write Gate (Phase 2.3 - Dec 29, 2025)
# =============================================================================
#
# Global write gate to prevent writes when disk is critically full.
# Writers should call can_write_to_disk() before large write operations.
# The DiskSpaceManagerDaemon automatically blocks writes when disk usage > 70%
# and allows writes again when usage drops below target (50%).

import threading

_disk_write_lock = threading.Lock()
_disk_write_allowed = True
_disk_write_block_reason: str | None = None


def can_write_to_disk() -> bool:
    """Check if disk writes are currently allowed.

    Usage in writers (e.g., GameReplayDB, selfplay_runner):
        from app.coordination.disk_space_manager_daemon import can_write_to_disk

        if not can_write_to_disk():
            raise DiskSpaceError("Disk writes blocked due to low disk space")

    Returns:
        True if writes are allowed, False if writes are blocked.
    """
    with _disk_write_lock:
        return _disk_write_allowed


def get_disk_write_status() -> tuple[bool, str | None]:
    """Get disk write status and reason if blocked.

    Returns:
        Tuple of (is_allowed, block_reason). block_reason is None if allowed.
    """
    with _disk_write_lock:
        return _disk_write_allowed, _disk_write_block_reason


def block_disk_writes(reason: str = "disk_space_critical") -> None:
    """Block disk writes globally.

    Called by DiskSpaceManagerDaemon when disk usage exceeds critical threshold.
    Can also be called programmatically for maintenance operations.

    Args:
        reason: Human-readable reason for the block (for logging/debugging)
    """
    global _disk_write_allowed, _disk_write_block_reason
    with _disk_write_lock:
        if _disk_write_allowed:
            _disk_write_allowed = False
            _disk_write_block_reason = reason
            logger.warning(f"Disk writes BLOCKED: {reason}")


def allow_disk_writes() -> None:
    """Allow disk writes globally.

    Called by DiskSpaceManagerDaemon when disk usage drops below target threshold.
    """
    global _disk_write_allowed, _disk_write_block_reason
    with _disk_write_lock:
        if not _disk_write_allowed:
            _disk_write_allowed = True
            previous_reason = _disk_write_block_reason
            _disk_write_block_reason = None
            logger.info(f"Disk writes ALLOWED (was blocked: {previous_reason})")


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class DiskSpaceConfig:
    """Configuration for disk space management."""

    # Daemon control
    enabled: bool = True

    # P1.3 Dec 2025: Reduced from 30 minutes to 5 minutes
    # 30-minute interval allowed disk to fill silently during active selfplay
    check_interval_seconds: int = 300

    # Thresholds (percentages) - from app.config.thresholds (canonical source)
    # Phase 6 Step 10: Lowered from 75% to 70% to match DISK_SYNC_TARGET_PERCENT
    proactive_cleanup_threshold: int = 70  # Start cleanup before production halt (85)
    warning_threshold: int = DISK_PRODUCTION_HALT_PERCENT - 5  # 80 - warn approaching halt
    critical_threshold: int = DISK_CRITICAL_PERCENT  # 90 - block writes
    emergency_threshold: int = 95  # Emergency mode

    # Target after cleanup - aligned with auto_sync_daemon target_disk_usage_percent
    target_disk_usage: int = 50  # Clean down to 50%

    # Minimum free space (GB)
    # March 2026: Increased from 50 to 100GB. A single OWC import can be 30GB+,
    # so 50GB left only 1-2 imports of headroom before critical.
    min_free_gb: int = 100

    # Immediate sync backoff threshold. When free space drops below this,
    # sync/import daemons that can write to internal disk must stop before the
    # percentage-based critical gate catches up.
    sync_backoff_free_gb: float = DEFAULT_INTERNAL_WRITE_MIN_FREE_GB

    # Data paths to manage (relative to ai-service root)
    logs_dir: str = "logs"
    user_logs_dir: str = field(
        default_factory=lambda: os.environ.get(
            "RINGRIFT_USER_LOGS_DIR",
            str(Path.home() / "Library" / "Logs" / "RingRift"),
        )
    )
    games_dir: str = "data/games"
    training_dir: str = "data/training"
    checkpoints_dir: str = "data/checkpoints"
    model_registry_dir: str = "data/model_registry"

    # Retention policies (days)
    log_retention_days: int = 7
    max_user_log_mb: int = 1024
    checkpoint_retention_days: int = 14

    # Keep at least N newest files per category
    min_checkpoints_per_config: int = 3
    min_logs_to_keep: int = 10

    # Cleanup priorities (lower = delete first)
    cleanup_priorities: list[str] = field(
        default_factory=lambda: [
            "logs",  # 1. Old logs first
            "cache",  # 2. Pip/torch cache
            "owc_imports",  # 3. Old owc_imports staging files (Mar 2026)
            "s3_backed_data",  # 4. Files verified in S3 (non-coordinator only)
            "old_checkpoints",  # 5. Old checkpoints (keep N newest)
        ]
    )

    # owc_imports retention (days) - files older than this are removed if all their
    # games are in the canonical databases. The others stay, and are named in a warning.
    owc_imports_retention_days: int = 3
    gauntlet_temp_retention_days: int = 1

    # Enable actual cleanup (set False for dry-run)
    enable_cleanup: bool = True

    # Enable event emission
    emit_events: bool = True

    @classmethod
    def from_env(cls, prefix: str = "RINGRIFT_DISK_SPACE") -> "DiskSpaceConfig":
        """Load configuration from environment variables."""
        # Start with defaults
        config = cls()

        # Base config env vars
        if os.environ.get(f"{prefix}_ENABLED"):
            config.enabled = os.environ[f"{prefix}_ENABLED"].lower() == "true"
        if os.environ.get(f"{prefix}_CHECK_INTERVAL"):
            config.check_interval_seconds = int(os.environ[f"{prefix}_CHECK_INTERVAL"])

        # Disk-specific env vars
        env_vars = {
            "PROACTIVE_THRESHOLD": ("proactive_cleanup_threshold", int),
            "WARNING_THRESHOLD": ("warning_threshold", int),
            "CRITICAL_THRESHOLD": ("critical_threshold", int),
            "TARGET_USAGE": ("target_disk_usage", int),
            "MIN_FREE_GB": ("min_free_gb", int),
            "SYNC_BACKOFF_FREE_GB": ("sync_backoff_free_gb", float),
            "LOG_RETENTION_DAYS": ("log_retention_days", int),
            "MAX_USER_LOG_MB": ("max_user_log_mb", int),
            "GAUNTLET_TEMP_RETENTION_DAYS": ("gauntlet_temp_retention_days", int),
            "ENABLE_CLEANUP": ("enable_cleanup", lambda x: x == "1"),
            "EMIT_EVENTS": ("emit_events", lambda x: x == "1"),
        }

        for env_suffix, (attr, converter) in env_vars.items():
            env_key = f"{prefix}_{env_suffix}"
            if os.environ.get(env_key):
                try:
                    setattr(config, attr, converter(os.environ[env_key]))
                except (ValueError, TypeError):
                    pass

        return config


# =============================================================================
# Disk Status
# =============================================================================


@dataclass
class DiskStatus:
    """Disk usage status."""

    path: str
    total_gb: float
    used_gb: float
    free_gb: float
    usage_percent: float
    needs_cleanup: bool
    is_warning: bool
    is_critical: bool
    is_emergency: bool

    @classmethod
    def from_path(cls, path: str, config: DiskSpaceConfig) -> "DiskStatus":
        """Get disk status for a path."""
        try:
            usage = shutil.disk_usage(path)
            total_gb = usage.total / (1024**3)
            used_gb = usage.used / (1024**3)
            free_gb = usage.free / (1024**3)
            usage_percent = (usage.used / usage.total) * 100

            return cls(
                path=path,
                total_gb=round(total_gb, 2),
                used_gb=round(used_gb, 2),
                free_gb=round(free_gb, 2),
                usage_percent=round(usage_percent, 1),
                needs_cleanup=usage_percent >= config.proactive_cleanup_threshold,
                is_warning=usage_percent >= config.warning_threshold,
                is_critical=usage_percent >= config.critical_threshold,
                is_emergency=usage_percent >= config.emergency_threshold,
            )
        except OSError as e:
            logger.error(f"Failed to get disk status for {path}: {e}")
            return cls(
                path=path,
                total_gb=0,
                used_gb=0,
                free_gb=0,
                usage_percent=100,  # Assume full on error
                needs_cleanup=True,
                is_warning=True,
                is_critical=True,
                is_emergency=False,
            )


# =============================================================================
# Disk Space Manager Daemon
# =============================================================================


class DiskSpaceManagerDaemon(HandlerBase):
    """Proactive disk space management daemon.

    Monitors disk usage and automatically cleans up when thresholds are exceeded.
    Emits events for coordination with other daemons.
    """

    _DAEMON_NAME = "DiskSpaceManagerDaemon"

    def __init__(self, config: DiskSpaceConfig | None = None):
        self._daemon_config = config or DiskSpaceConfig.from_env()
        super().__init__(
            name=self._DAEMON_NAME,
            config=self._daemon_config,
            cycle_interval=float(self._daemon_config.check_interval_seconds),
        )
        self.node_id = socket.gethostname()
        self._root_path = self._find_ai_service_root()
        self._last_cleanup_time: float = 0.0
        self._bytes_cleaned: int = 0
        self._cleanups_performed: int = 0
        self._current_status: DiskStatus | None = None
        # owc_imports that stay: when each was looked at, its version then, and why it stays
        self._imports_kept: dict[Path, tuple[float, tuple[int, ...], str]] = {}
        self._last_kept_files_warning: float = 0.0
        self._last_owc_check: float = 0.0
        self._last_owc_measurement: float = 0.0

    @property
    def config(self) -> DiskSpaceConfig:
        """Return daemon configuration."""
        return self._daemon_config

    def _find_ai_service_root(self) -> Path:
        """Find ai-service root directory."""
        # Try from current file
        current = Path(__file__).resolve()
        for parent in current.parents:
            if (parent / "app" / "coordination").exists():
                return parent

        # Fallback to environment
        env_root = os.environ.get("AI_SERVICE_ROOT")
        if env_root:
            return Path(env_root)

        # Last resort: current working directory
        return Path.cwd()

    async def _run_cycle(self) -> None:
        """Main daemon cycle - check disk and cleanup if needed."""
        self._current_status = DiskStatus.from_path(str(self._root_path), self.config)

        logger.info(
            f"[{self.name}] Disk status: "
            f"{self._current_status.usage_percent:.1f}% used "
            f"({self._current_status.free_gb:.1f}GB free)"
        )

        if self._current_status.free_gb < self.config.sync_backoff_free_gb:
            reason = (
                f"sync_backoff_low_free_disk:{self._current_status.free_gb:.1f}GB"
                f"<{self.config.sync_backoff_free_gb:.1f}GB"
            )
            block_disk_writes(reason)
            logger.warning(
                "disk_safety_belt_active free_gb=%.2f threshold_gb=%.2f path=%s",
                self._current_status.free_gb,
                self.config.sync_backoff_free_gb,
                self._current_status.path,
            )

        # Mar 18, 2026: Monitor OWC drive if mounted. OWC filling to 100%
        # caused a 7-day pipeline stall (queue_populator crash loop).
        await asyncio.to_thread(self._check_owc_disk_space)

        # Emit events if thresholds exceeded
        if self.config.emit_events:
            await self._emit_status_events(self._current_status)

        # March 2026: ALWAYS run lightweight retention-based cleanups every cycle,
        # regardless of disk usage percentage. This prevents owc_imports and old
        # logs from accumulating on large disks where percentage thresholds are
        # never reached (e.g., 926GB disk at 43% usage = 400GB used, but 70%
        # threshold = 648GB — cleanup would never trigger).
        if self.config.enable_cleanup:
            retention_freed = await asyncio.to_thread(self._cleanup_old_owc_imports)
            retention_freed += self._cleanup_old_logs()
            retention_freed += self._truncate_oversized_user_logs()
            retention_freed += self._cleanup_stale_gauntlet_temp_files()
            # Mar 2026: Enforce candidate model TTL to prevent unbounded accumulation.
            # Without this, candidate_*.pth files accumulate indefinitely (514 files,
            # 26GB observed on nebius-h100-1's 96GB disk).
            retention_freed += self._cleanup_expired_candidates()
            if retention_freed > 0:
                self._bytes_cleaned += retention_freed
                logger.info(
                    f"[{self.name}] Retention cleanup freed "
                    f"{retention_freed / (1024**3):.1f}GB"
                )

        if self._current_status.needs_cleanup:
            await asyncio.to_thread(self._warn_about_kept_files)

        # Full cleanup if disk usage exceeds threshold
        if self._current_status.needs_cleanup and self.config.enable_cleanup:
            await self._perform_cleanup(self._current_status)

        # P1.2 Dec 2025: Periodic WAL checkpoint for SQLite databases
        # WAL files accumulate until checkpoint - run every cycle (5 min)
        self._checkpoint_databases()

    async def _emit_status_events(self, status: DiskStatus) -> None:
        """Emit disk status events."""
        try:
            from app.distributed.data_events import (
                emit_disk_space_low,
            )

            if status.is_critical or status.is_emergency:
                await emit_disk_space_low(
                    host=self.node_id,
                    usage_percent=status.usage_percent,
                    free_gb=status.free_gb,
                    threshold=self.config.critical_threshold,
                    source=self.name,
                )
        except ImportError:
            logger.debug("data_events module not available for event emission")
        except Exception as e:
            logger.debug(f"Failed to emit disk status event: {e}")

    async def _perform_cleanup(self, status: DiskStatus) -> None:
        """Perform cleanup operations based on priority."""
        logger.info(f"[{self.name}] Starting cleanup (target: {self.config.target_disk_usage}%)")

        # Phase 2.3 Dec 29, 2025: Block writes if disk usage exceeds critical threshold
        # This prevents new writes from competing with cleanup operations
        if status.is_critical or status.is_emergency:
            block_disk_writes(
                reason=f"disk_usage_{status.usage_percent:.1f}%_exceeds_critical_{self.config.critical_threshold}%"
            )

        bytes_freed = 0
        for priority in self.config.cleanup_priorities:
            if status.usage_percent <= self.config.target_disk_usage:
                break  # Target reached

            # December 30, 2025: Wrap sync cleanup methods with asyncio.to_thread
            # to avoid blocking the event loop during file I/O operations
            if priority == "logs":
                bytes_freed += await asyncio.to_thread(self._cleanup_old_logs)
            elif priority == "cache":
                bytes_freed += await asyncio.to_thread(self._cleanup_cache)
            elif priority == "owc_imports":
                bytes_freed += await asyncio.to_thread(self._cleanup_old_owc_imports)
            elif priority == "s3_backed_data":
                # Phase 6 Step 10: Clean up files verified in S3 (non-coordinator only)
                bytes_freed += await asyncio.to_thread(self._cleanup_s3_backed_files)
            elif priority == "old_checkpoints":
                bytes_freed += await asyncio.to_thread(self._cleanup_old_checkpoints)

            # Refresh status
            status = DiskStatus.from_path(str(self._root_path), self.config)

        self._bytes_cleaned += bytes_freed
        self._cleanups_performed += 1
        self._last_cleanup_time = time.time()

        freed_mb = bytes_freed / (1024 * 1024)
        logger.info(
            f"[{self.name}] Cleanup complete: "
            f"freed {freed_mb:.1f}MB, now at {status.usage_percent:.1f}%"
        )

        # Re-allow writes only when both percentage and absolute free-space
        # safety gates are clear.
        if (
            status.usage_percent < self.config.critical_threshold
            and status.free_gb >= self.config.sync_backoff_free_gb
        ):
            allow_disk_writes()

        # Emit cleanup event
        if self.config.emit_events and bytes_freed > 0:
            await self._emit_cleanup_event(bytes_freed)

    async def _emit_cleanup_event(self, bytes_freed: int) -> None:
        """Emit cleanup completed event."""
        try:
            from app.coordination.event_router import DataEventType, publish

            await publish(
                DataEventType.DISK_CLEANUP_TRIGGERED,
                {
                    "host": self.node_id,
                    "bytes_freed": bytes_freed,
                    "cleanups_performed": self._cleanups_performed,
                    "source": self.name,
                },
            )
        except Exception as e:
            logger.debug(f"Failed to emit cleanup event: {e}")

    def _checkpoint_databases(self) -> None:
        """Checkpoint WAL for all SQLite databases.

        P1.2 Dec 2025: SQLite WAL files grow unbounded until checkpoint.
        This runs TRUNCATE checkpoint to reclaim space in WAL files.

        Dec 29, 2025 Enhancement: Now checkpoints ALL database directories:
        - games/ (selfplay databases)
        - coordination/ (pipeline state, delivery ledger, tasks, etc.)
        - Root data/ (unified_elo.db, cluster_manifest.db, work_queue.db, etc.)
        """
        try:
            from app.coordination.wal_sync_utils import checkpoint_database

            checkpointed = 0
            errors = 0

            # Directories to checkpoint
            checkpoint_dirs = [
                self._root_path / self.config.games_dir,  # games/
                self._root_path / "coordination",  # coordination databases
                self._root_path,  # Root level databases (unified_elo.db, etc.)
            ]

            for dir_path in checkpoint_dirs:
                if not dir_path.exists():
                    continue

                # For root path, don't recurse (avoid double-processing subdirs)
                pattern = "*.db" if dir_path == self._root_path else "**/*.db"

                for db_file in dir_path.glob(pattern):
                    if db_file.name.startswith("."):
                        continue  # Skip hidden files

                    # Check if WAL file exists (only checkpoint if needed)
                    wal_file = db_file.with_suffix(db_file.suffix + "-wal")
                    if not wal_file.exists():
                        continue  # No WAL file, skip

                    # Check WAL file size - only checkpoint if > 1MB
                    try:
                        wal_size = wal_file.stat().st_size
                        if wal_size < 1024 * 1024:  # < 1MB
                            continue  # Small WAL, skip
                        if not _size(db_file):
                            continue  # SQLite would delete the WAL file, which can hold games
                    except OSError:
                        continue

                    try:
                        if checkpoint_database(db_file, truncate=True):
                            checkpointed += 1
                            logger.debug(
                                f"[{self.name}] Checkpointed {db_file.name} "
                                f"(WAL was {wal_size / 1024:.0f}KB)"
                            )
                    except Exception as e:
                        errors += 1
                        logger.debug(f"Checkpoint failed for {db_file.name}: {e}")

            if checkpointed > 0:
                logger.info(
                    f"[{self.name}] WAL checkpoint complete: "
                    f"{checkpointed} databases checkpointed"
                    + (f", {errors} errors" if errors > 0 else "")
                )

        except ImportError:
            logger.debug("wal_sync_utils not available for WAL checkpoint")
        except Exception as e:
            logger.debug(f"WAL checkpoint cycle error: {e}")

    def _cleanup_old_logs(self) -> int:
        """Remove old log files, except those that may hold games."""
        bytes_freed = 0
        logs_path = self._root_path / self.config.logs_dir
        if not logs_path.exists():
            return 0

        cutoff = time.time() - (self.config.log_retention_days * 86400)
        log_files = [f for f in logs_path.glob("**/*.log") if not _may_hold_games(f)]
        log_files.sort(key=lambda f: f.stat().st_mtime)

        # Keep at least min_logs_to_keep newest files
        files_to_check = log_files[:-self.config.min_logs_to_keep] if len(log_files) > self.config.min_logs_to_keep else []

        for log_file in files_to_check:
            try:
                if log_file.stat().st_mtime < cutoff:
                    size = log_file.stat().st_size
                    log_file.unlink()
                    bytes_freed += size
                    logger.debug(f"Removed old log: {log_file.name}")
            except (OSError, PermissionError) as e:
                logger.debug(f"Failed to remove log {log_file}: {e}")

        return bytes_freed

    def _truncate_oversized_user_logs(self) -> int:
        """Truncate launchd/user logs that exceed the configured size cap.

        macOS launchd writes stdout/stderr directly to files such as
        ~/Library/Logs/RingRift/p2p.log. Those files may be actively open, so
        truncating in place is safer than unlinking or renaming them.
        """
        bytes_freed = 0
        logs_path = Path(self.config.user_logs_dir).expanduser()
        if not logs_path.exists():
            return 0

        max_bytes = max(1, self.config.max_user_log_mb) * 1024 * 1024
        for log_file in logs_path.glob("*.log"):
            try:
                if log_file.is_symlink() or not log_file.is_file() or _may_hold_games(log_file):
                    continue
                size = log_file.stat().st_size
                if size <= max_bytes:
                    continue
                with open(log_file, "r+b") as handle:
                    handle.truncate(0)
                bytes_freed += size
                logger.warning(
                    "[%s] Truncated oversized user log: %s (freed %.1fGB)",
                    self.name,
                    log_file,
                    size / (1024**3),
                )
            except (OSError, PermissionError) as e:
                logger.debug("Failed to truncate user log %s: %s", log_file, e)

        return bytes_freed

    def _cleanup_stale_gauntlet_temp_files(self) -> int:
        """Remove stale hidden gauntlet DB temp files left by interrupted syncs.

        rsync and local copy operations can leave files like
        ``.gauntlet_hex8_2p.db.XYZ`` in ``data/games``. They are not canonical
        DBs, are invisible to normal size audits, and can accumulate tens of GB.
        Visible ``gauntlet_*.db`` files are intentionally not touched here.
        """
        bytes_freed = 0
        games_path = self._root_path / self.config.games_dir
        if not games_path.exists():
            return 0

        cutoff = time.time() - (self.config.gauntlet_temp_retention_days * 86400)
        for temp_file in games_path.glob(".gauntlet_*.db.*"):
            try:
                if temp_file.is_symlink() or not temp_file.is_file():
                    continue
                stat = temp_file.stat()
                if stat.st_mtime >= cutoff and stat.st_size > 0:
                    continue
                size = stat.st_size
                temp_file.unlink()
                bytes_freed += size
                logger.warning(
                    "[%s] Removed stale gauntlet temp file: %s (freed %.1fGB)",
                    self.name,
                    temp_file,
                    size / (1024**3),
                )
            except (OSError, PermissionError) as e:
                logger.debug("Failed to remove gauntlet temp file %s: %s", temp_file, e)

        return bytes_freed

    def _cleanup_cache(self) -> int:
        """Remove pip/torch cache."""
        bytes_freed = 0
        cache_dirs = [
            Path.home() / ".cache" / "pip",
            Path.home() / ".cache" / "torch",
            Path.home() / ".cache" / "huggingface",
        ]

        for cache_dir in cache_dirs:
            if cache_dir.exists():
                try:
                    # Get size before removal
                    size = sum(f.stat().st_size for f in cache_dir.rglob("*") if f.is_file())
                    shutil.rmtree(cache_dir, ignore_errors=True)
                    bytes_freed += size
                    logger.debug(f"Cleared cache: {cache_dir}")
                except (OSError, PermissionError) as e:
                    logger.debug(f"Failed to clear cache {cache_dir}: {e}")

        return bytes_freed

    def _why_import_stays(self, db_file: Path) -> str | None:
        """Return why an owc_import can't be deleted, or None if all its games are safe.

        This reads the whole import, so one that stays is looked at again only after a day,
        or once it has changed. If a crash left it with a WAL file, the check writes that
        into it, which makes it a new file.
        """
        version = import_version(db_file)
        checked_at, checked_version, reason = self._imports_kept.get(db_file, (0.0, (), ""))
        if checked_version == version and time.time() - checked_at < 86400:
            return reason

        games_path = self._root_path / self.config.games_dir
        try:
            game = find_game_not_in_canonical(
                db_file, lambda board_type, num_players: games_path / f"canonical_{board_type}_{num_players}p.db"
            )
            if game is None:
                if import_version(db_file) == version:
                    self._imports_kept.pop(db_file, None)
                    return None
                reason = "it was changed while it was checked"
            else:
                reason = f"game {game} isn't in full in its canonical database"
        except Exception as e:  # Whatever went wrong, the import isn't known to be safe
            reason = f"it can't be checked: {e}"
        self._imports_kept[db_file] = (time.time(), version, reason)
        return reason

    def _cleanup_old_owc_imports(self) -> int:
        """Remove old owc_imports staging files whose games are all in the canonical databases.

        DataConsolidationDaemon merges these copies and then deletes them. This catches
        those it left behind: files older than owc_imports_retention_days (default 3),
        and the oldest ones if together they take more than 50GB.

        An import that has a game its canonical database doesn't have is never deleted,
        however full the disk is. It is named in a warning instead. So is a WAL file whose
        database is empty or missing, as all its games may be in there. SQLite would delete
        it on opening an empty database.
        """
        bytes_freed = 0
        owc_path = self._root_path / self.config.games_dir / "owc_imports"
        if not owc_path.exists():
            return 0

        cutoff = time.time() - (self.config.owc_imports_retention_days * 86400)
        max_staging_bytes = 50 * (1024**3)  # 50GB max staging size

        imports: list[tuple[Path, os.stat_result]] = []
        kept: list[str] = []

        for db_file in owc_path.glob("*.db"):
            try:
                stat = db_file.stat()
                if stat.st_size:  # An empty one frees nothing, and may be a copy that has just started
                    imports.append((db_file, stat))
            except OSError as e:
                logger.debug(f"Failed to clean owc_import {db_file.name}: {e}")

        imports.sort(key=lambda item: item[1].st_mtime)  # Oldest first
        self._imports_kept = {f: kept for f, kept in self._imports_kept.items() if f.exists()}
        kept_before = {f: checked_at for f, (checked_at, _, _) in self._imports_kept.items()}
        for wal in owc_path.glob("*.db-wal"):
            if (size := _size(wal)) and not _size(wal.with_name(wal.name.removesuffix("-wal"))):
                reason = "its database is empty or missing"
                kept.append(f"{wal.name} ({size / (1024**3):.1f}GB: {reason})")
                if time.time() - self._imports_kept.get(wal, (0.0, (), ""))[0] >= 86400:  # Name it once a day
                    self._imports_kept[wal] = (time.time(), (), reason)
        total_remaining = sum(stat.st_size for _, stat in imports)
        for db_file, stat in imports:
            is_old = stat.st_mtime < cutoff
            if not is_old and total_remaining <= max_staging_bytes:
                break
            try:
                reason = self._why_import_stays(db_file)
                if reason is not None:
                    kept.append(f"{db_file.name} ({stat.st_size / (1024**3):.1f}GB: {reason})")
                    continue
                bytes_freed += self._delete_import(db_file)
                total_remaining -= stat.st_size
                logger.info(
                    f"[{self.name}] Removed {'old owc_import' if is_old else 'owc_import (staging cap)'}: "
                    f"{db_file.name} ({stat.st_size / (1024**3):.1f}GB, "
                    f"{(time.time() - stat.st_mtime) / 86400:.0f} days old)"
                )
            except OSError as e:
                logger.debug(f"Failed to clean owc_import {db_file.name}: {e}")

        # Every cycle while the disk is filling up, else only after looking at one again
        filling_up = self._current_status is not None and self._current_status.needs_cleanup
        checked = {f: checked_at for f, (checked_at, _, _) in self._imports_kept.items()} != kept_before
        if kept and (filling_up or checked):
            disk = f"The disk is {self._current_status.usage_percent:.0f}% full. " if filling_up else ""
            if total_remaining > max_staging_bytes:
                disk += f"The folder has {total_remaining / (1024**3):.0f}GB, over its limit of 50GB. "
            logger.warning(
                f"[{self.name}] {disk}Not deleting {len(kept)} owc_imports, as they may hold the only "
                f"copy of a game: {'; '.join(kept)}"
            )

        if bytes_freed > 0:
            logger.info(
                f"[{self.name}] owc_imports cleanup freed "
                f"{bytes_freed / (1024**3):.1f}GB"
            )
        return bytes_freed

    @staticmethod
    def _delete_import(db_file: Path) -> int:
        """Delete a database with its WAL/SHM files, and return their size."""
        size = 0
        for file in (db_file, *(db_file.with_name(db_file.name + ext) for ext in ("-wal", "-shm"))):
            if file.exists():
                size += file.stat().st_size
                file.unlink()
        return size

    def _active_model_symlink_targets(self) -> set[Path]:
        """Return resolved paths targeted by active canonical/best model symlinks."""
        targets: set[Path] = set()
        models_path = self._root_path / "models"
        if models_path.exists():
            for pattern in ("canonical_*.pth", "ringrift_best_*.pth"):
                for link in models_path.glob(pattern):
                    if link.is_symlink():
                        try:
                            targets.add(link.resolve())
                        except OSError:
                            continue
        checkpoints_path = self._root_path / self.config.checkpoints_dir
        if checkpoints_path.exists():
            for link in checkpoints_path.glob("**/best*.pth"):
                if link.is_symlink():
                    try:
                        targets.add(link.resolve())
                    except OSError:
                        continue
        return targets

    def _cleanup_old_checkpoints(self) -> int:
        """Remove old model checkpoints, keeping N newest per config."""
        bytes_freed = 0
        checkpoints_path = self._root_path / self.config.checkpoints_dir
        if not checkpoints_path.exists():
            return 0

        active_targets = self._active_model_symlink_targets()

        # Group checkpoints by config pattern
        checkpoint_groups: dict[str, list[Path]] = {}
        for pth_file in checkpoints_path.glob("**/*.pth"):
            if pth_file.is_symlink() or _is_protected_file(pth_file):
                continue
            try:
                if pth_file.resolve() in active_targets:
                    continue
            except OSError:
                continue
            # Extract config from filename (e.g., "hex8_2p_v5_epoch10.pth" -> "hex8_2p")
            name = pth_file.stem
            parsed = parse_config_key(name)
            if parsed:
                config_key = f"{parsed.board_type}_{parsed.num_players}p"
            else:
                # Fallback: try first two underscore-separated parts
                parts = name.split("_")
                config_key = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else parts[0]

            if config_key not in checkpoint_groups:
                checkpoint_groups[config_key] = []
            checkpoint_groups[config_key].append(pth_file)

        # Keep newest N per config
        for config_key, files in checkpoint_groups.items():
            sorted_files = sorted(files, key=lambda f: f.stat().st_mtime, reverse=True)
            to_remove = sorted_files[self.config.min_checkpoints_per_config:]

            for old_file in to_remove:
                try:
                    size = old_file.stat().st_size
                    old_file.unlink()
                    bytes_freed += size
                    logger.debug(f"Removed old checkpoint: {old_file.name}")
                except (OSError, PermissionError) as e:
                    logger.debug(f"Failed to remove checkpoint {old_file}: {e}")

        return bytes_freed

    def _cleanup_expired_candidates(self) -> int:
        """Remove expired candidate model files based on TTL policy.

        Mar 2026: Candidate models (candidate_*.pth) were previously protected
        from all deletion, causing unbounded accumulation (514 files, 26GB on
        a 96GB disk). This method enforces:

        1. Per-config limit: Keep at most MAX_CANDIDATES_PER_CONFIG newest
           candidates per board_type/num_players config.
        2. Evaluated TTL: Delete candidates older than EVALUATED_TTL_HOURS
           if they've already been evaluated (gauntlet result exists).
        3. Absolute TTL: Delete any candidate older than ABSOLUTE_TTL_DAYS
           regardless of evaluation status.

        Returns:
            Number of bytes freed.
        """
        MAX_CANDIDATES_PER_CONFIG = 5
        EVALUATED_TTL_HOURS = 48
        ABSOLUTE_TTL_DAYS = 7

        models_path = self._root_path / "models"
        if not models_path.exists():
            return 0

        now = time.time()
        bytes_freed = 0
        files_deleted = 0

        active_targets = self._active_model_symlink_targets()

        # Collect all candidate files with metadata
        candidates: list[tuple[Path, float, str]] = []  # (path, mtime, config_key)
        for pth_file in models_path.glob("candidate_*.pth"):
            if pth_file.is_symlink():
                continue
            try:
                if pth_file.resolve() in active_targets:
                    continue
                stat = pth_file.stat()
                # Parse config from filename (e.g. candidate_hex8_2p.pth or
                # candidate_hex8_2p_abc123.pth -> hex8_2p).
                name = pth_file.stem
                parsed = parse_config_key(name)
                if parsed:
                    config_key = f"{parsed.board_type}_{parsed.num_players}p"
                else:
                    parts = name.split("_")
                    config_key = "_".join(parts[1:-1]) if len(parts) >= 3 else "unknown"
                candidates.append((pth_file, stat.st_mtime, config_key))
            except OSError:
                continue

        if not candidates:
            return 0

        # Rule 3: Absolute TTL — delete anything older than ABSOLUTE_TTL_DAYS
        absolute_cutoff = now - (ABSOLUTE_TTL_DAYS * 86400)
        expired_absolute = [
            (p, m, c) for p, m, c in candidates if m < absolute_cutoff
        ]
        for pth_file, mtime, config_key in expired_absolute:
            try:
                size = pth_file.stat().st_size
                age_days = (now - mtime) / 86400
                pth_file.unlink()
                bytes_freed += size
                files_deleted += 1
                logger.info(
                    f"[{self.name}] Deleted expired candidate: {pth_file.name} "
                    f"(age={age_days:.1f}d > {ABSOLUTE_TTL_DAYS}d TTL, "
                    f"freed {size / 1024 / 1024:.1f}MB)"
                )
            except OSError as e:
                logger.debug(f"Failed to delete candidate {pth_file}: {e}")

        # Remove deleted files from candidates list
        deleted_paths = {p for p, _, _ in expired_absolute}
        candidates = [(p, m, c) for p, m, c in candidates if p not in deleted_paths]

        # Rule 1: Per-config limit — keep only newest MAX_CANDIDATES_PER_CONFIG
        from collections import defaultdict
        by_config: dict[str, list[tuple[Path, float]]] = defaultdict(list)
        for pth_file, mtime, config_key in candidates:
            by_config[config_key].append((pth_file, mtime))

        for config_key, config_candidates in by_config.items():
            if len(config_candidates) <= MAX_CANDIDATES_PER_CONFIG:
                continue
            # Sort newest first, delete excess
            config_candidates.sort(key=lambda x: x[1], reverse=True)
            excess = config_candidates[MAX_CANDIDATES_PER_CONFIG:]
            for pth_file, mtime in excess:
                try:
                    size = pth_file.stat().st_size
                    age_hours = (now - mtime) / 3600
                    pth_file.unlink()
                    bytes_freed += size
                    files_deleted += 1
                    logger.info(
                        f"[{self.name}] Deleted excess candidate: {pth_file.name} "
                        f"(config={config_key}, {len(config_candidates)} > "
                        f"{MAX_CANDIDATES_PER_CONFIG} limit, age={age_hours:.0f}h, "
                        f"freed {size / 1024 / 1024:.1f}MB)"
                    )
                except OSError as e:
                    logger.debug(f"Failed to delete candidate {pth_file}: {e}")

        if files_deleted > 0:
            logger.info(
                f"[{self.name}] Candidate TTL cleanup: deleted {files_deleted} files, "
                f"freed {bytes_freed / 1024 / 1024:.1f}MB"
            )

        return bytes_freed

    def _check_owc_disk_space(self) -> None:
        """Monitor OWC external drive free space and log warnings.

        Mar 18, 2026: OWC filling to 100% (34MB free on 7.3TB) caused the
        queue_populator to enter a crash loop with 742+ consecutive disk I/O
        errors. The pipeline was stalled for 7 days because nothing monitored
        OWC free space. This method adds that monitoring.

        Measuring the files that only a person may delete can take long on this drive,
        so they are named at most once an hour.
        """
        if not _OWC_PATH.exists():
            return

        _OWC_CHECK_INTERVAL = 300.0  # Check every 5 minutes
        now = time.time()
        if (now - self._last_owc_check) < _OWC_CHECK_INTERVAL:
            return
        self._last_owc_check = now

        try:
            stat = os.statvfs(str(_OWC_PATH))
            free_bytes = stat.f_bavail * stat.f_frsize
            total_bytes = stat.f_blocks * stat.f_frsize
            free_gb = free_bytes / (1024**3)
            usage_pct = ((total_bytes - free_bytes) / total_bytes * 100) if total_bytes > 0 else 0

            OWC_WARNING_GB = 500  # Warn below 500GB
            OWC_CRITICAL_GB = 100  # Critical below 100GB
            kept = ""
            if free_gb < OWC_WARNING_GB and now - self._last_owc_measurement >= 3600:
                self._last_owc_measurement = now
                kept = self._files_only_a_person_may_delete(_OWC_PATH / "ai-service-live" / "data")

            if free_gb < OWC_CRITICAL_GB:
                logger.error(
                    f"[{self.name}] OWC CRITICAL: {free_gb:.1f}GB free "
                    f"({usage_pct:.1f}% used). Pipeline will stall if OWC fills!{kept}"
                )
            elif free_gb < OWC_WARNING_GB:
                logger.warning(
                    f"[{self.name}] OWC WARNING: {free_gb:.1f}GB free "
                    f"({usage_pct:.1f}% used).{kept}"
                )
            else:
                logger.info(
                    f"[{self.name}] OWC: {free_gb:.1f}GB free ({usage_pct:.1f}% used)"
                )
        except OSError:
            pass  # OWC may be unmounted

    @staticmethod
    def _files_only_a_person_may_delete(data_path: Path) -> str:
        """Name the files below data_path that take much space and may hold the only copy of a game.

        These are quarantined files, .bak databases, and evaluation databases (gauntlet,
        calibration, tournament) from 10GB on. This daemon used to empty the quarantine,
        rename the evaluation databases to .bak, and delete a .bak after 7 days. It can't
        tell whether their games are stored elsewhere, and renaming a database that is
        being written to can lose games, so it does none of this any more.

        Returns:
            Text to put after a warning about disk space; empty if there are none.
        """
        games_path = data_path / "games"
        large = 10 * 1024**3
        files = [(file, 0) for file in (*data_path.glob("quarantine/*"), *games_path.glob("*.bak"))]
        for pattern in ("gauntlet_*.db", "baseline_calibration_*.db", "tournament_*.db"):
            files += [(file, large) for file in games_path.glob(pattern)]

        sizes: dict[Path, int] = {}
        for file, min_size in files:
            if file.is_symlink():
                continue
            try:
                parts = file.rglob("*") if file.is_dir() else [file]
                size = sum(part.stat().st_size for part in parts if part.is_file())
            except OSError as e:
                logger.debug(f"Failed to get the size of {file}: {e}")
                continue
            if size >= min_size:
                sizes[file] = size
        if not sizes:
            return ""

        largest = sorted(sizes, key=lambda file: sizes[file], reverse=True)
        names = [f"{file.relative_to(data_path)} ({sizes[file] / 1024**3:.1f}GB)" for file in largest[:20]]
        if len(largest) > 20:
            names.append(f"and {len(largest) - 20} smaller ones")
        return (
            f" {len(sizes)} files in {data_path} take {sum(sizes.values()) / 1024**3:.1f}GB. This "
            f"daemon never deletes them, as they may hold the only copy of a game: {', '.join(names)}"
        )

    def _warn_about_kept_files(self) -> None:
        """While the disk is filling up, name the files that only a person may delete, once an hour."""
        now = time.time()
        if now - self._last_kept_files_warning < 3600:
            return
        self._last_kept_files_warning = now
        if kept := self._files_only_a_person_may_delete(self._root_path / "data"):
            logger.warning(f"[{self.name}] The disk is {self._current_status.usage_percent:.0f}% full.{kept}")

    def _cleanup_s3_backed_files(self) -> int:
        """Remove local files that are verified to exist in S3 (oldest first).

        Phase 6 Step 10: On non-coordinator nodes, training data and model files
        that are confirmed in S3 can be safely deleted to reclaim disk space.
        Files are deleted oldest-first to maximize space recovery.

        Only runs on non-coordinator nodes since coordinators are the source of
        truth for data and need to keep local copies. While RINGRIFT_S3_ENABLED is off,
        nobody knows what is in S3, so nothing is deleted.

        Returns:
            Number of bytes freed.
        """
        if not s3_enabled():
            logger.info(f"[{self.name}] No file is deleted for being in S3, as {S3_SWITCH} is off")
            return 0

        try:
            from app.config.env import env
            if env.is_coordinator:
                logger.debug(
                    f"[{self.name}] Skipping S3-backed cleanup - "
                    "coordinator nodes keep local copies"
                )
                return 0
        except ImportError:
            logger.debug(f"[{self.name}] Cannot determine coordinator status, skipping S3 cleanup")
            return 0

        bytes_freed = 0
        files_deleted = 0

        # Collect candidate files: NPZ training data and non-canonical models
        candidate_files: list[Path] = []

        # Training data (NPZ files)
        training_path = self._root_path / self.config.training_dir
        if training_path.exists():
            candidate_files.extend(training_path.glob("*.npz"))

        # Model files (non-canonical, non-best)
        active_targets = self._active_model_symlink_targets()
        models_path = self._root_path / "models"
        if models_path.exists():
            for pth_file in models_path.glob("*.pth"):
                # Skip actively used model files
                if pth_file.name.startswith("canonical_"):
                    continue
                if pth_file.name.startswith("ringrift_best_"):
                    continue
                # Mar 2026: Skip recent candidates — needed for evaluation and
                # promotion. Expired candidates are handled by _cleanup_expired_candidates().
                if pth_file.name.startswith("candidate_"):
                    try:
                        age_days = (time.time() - pth_file.stat().st_mtime) / 86400
                        if age_days < 7:  # Within absolute TTL
                            continue
                    except OSError:
                        continue
                if pth_file.is_symlink():
                    continue
                try:
                    if pth_file.resolve() in active_targets:
                        continue
                except OSError:
                    continue
                candidate_files.append(pth_file)

        # Sort by modification time (oldest first) to maximize space recovery
        candidate_files.sort(key=lambda f: f.stat().st_mtime)

        for file_path in candidate_files:
            # Skip protected files
            if _is_protected_file(file_path):
                continue

            try:
                if self._verify_in_s3(str(file_path)):
                    size = file_path.stat().st_size
                    file_path.unlink()
                    bytes_freed += size
                    files_deleted += 1
                    logger.info(
                        f"[{self.name}] S3-backed delete: {file_path.name} "
                        f"(verified in S3, freed {size / 1024 / 1024:.1f}MB)"
                    )
            except (OSError, PermissionError) as e:
                logger.debug(f"Failed to delete S3-backed file {file_path}: {e}")

        if files_deleted > 0:
            logger.info(
                f"[{self.name}] S3-backed cleanup: deleted {files_deleted} files, "
                f"freed {bytes_freed / 1024 / 1024:.1f}MB"
            )

        return bytes_freed

    def _verify_in_s3(self, file_path: str) -> bool:
        """Verify that a local file exists in S3.

        Phase 6 Step 10: Uses `aws s3api head-object` to check if the file
        exists in the S3 bucket without downloading it.

        Args:
            file_path: Local file path to verify in S3.

        Returns:
            True if the object exists in S3, False otherwise, and while S3 may not be asked.
        """
        if not s3_enabled():
            return False

        bucket = "ringrift-models-20251214"
        path = Path(file_path)
        file_name = path.name
        local_size: int | None = None
        if path.exists():
            try:
                local_size = path.stat().st_size
            except OSError as e:
                logger.debug(f"[{self.name}] Cannot stat {file_name} for S3 verification: {e}")
                return False
            if local_size <= 0:
                return False

        # Determine S3 key based on file type
        if file_name.endswith(".npz"):
            key = f"consolidated/training/{file_name}"
        elif file_name.endswith(".pth"):
            key = f"consolidated/models/{file_name}"
        else:
            logger.debug(f"[{self.name}] Unknown file type for S3 verification: {file_name}")
            return False

        try:
            result = subprocess.run(
                [
                    "aws", "s3api", "head-object",
                    "--bucket", bucket,
                    "--key", key,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0:
                try:
                    metadata = json.loads(result.stdout or "")
                except (ValueError, TypeError) as e:
                    logger.warning(
                        f"[{self.name}] Unparseable S3 head-object output for {file_name}: {e}"
                    )
                    return False
                content_length = metadata.get("ContentLength") if isinstance(metadata, dict) else None
                if (
                    not isinstance(content_length, int)
                    or isinstance(content_length, bool)
                    or content_length <= 0
                ):
                    logger.warning(
                        f"[{self.name}] Invalid S3 ContentLength for {file_name}: "
                        f"{content_length!r}; keeping local copy"
                    )
                    return False
                if local_size is not None and content_length != local_size:
                    logger.warning(
                        f"[{self.name}] S3 size mismatch for {file_name}: "
                        f"remote={content_length}, local={local_size}; keeping local copy"
                    )
                    return False
                logger.debug(f"[{self.name}] Verified in S3: s3://{bucket}/{key} ({content_length}B)")
                return True
            logger.debug(
                f"[{self.name}] Not in S3: s3://{bucket}/{key} "
                f"(rc={result.returncode})"
            )
            return False
        except subprocess.TimeoutExpired:
            logger.debug(f"[{self.name}] S3 verification timed out for {file_name}")
            return False
        except (OSError, FileNotFoundError) as e:
            logger.debug(f"[{self.name}] S3 verification error for {file_name}: {e}")
            return False

    def get_disk_status(self) -> DiskStatus | None:
        """Get current disk status."""
        if self._current_status is None:
            self._current_status = DiskStatus.from_path(str(self._root_path), self.config)
        return self._current_status

    def health_check(self) -> HealthCheckResult:
        """Return health check result for daemon protocol."""
        status = self.get_disk_status()
        details = {
            "running": self._running,
            "disk_usage_percent": status.usage_percent if status else None,
            "free_gb": status.free_gb if status else None,
            "bytes_cleaned_total": self._bytes_cleaned,
            "cleanups_performed": self._cleanups_performed,
            "last_cleanup_time": self._last_cleanup_time,
            "uptime_seconds": self.uptime_seconds,
            "cycles_completed": self._stats.cycles_completed,
            "errors_count": self._stats.errors_count,
            "sync_backoff_active": (
                status.free_gb < self.config.sync_backoff_free_gb if status else None
            ),
            "sync_backoff_free_gb": self.config.sync_backoff_free_gb,
        }

        if not self._running:
            return HealthCheckResult(
                healthy=False,
                status=CoordinatorStatus.STOPPED,
                message=f"{self.name} is not running",
                details=details,
            )

        # Unhealthy if disk is critical
        if status and status.is_critical:
            return HealthCheckResult(
                healthy=False,
                status=CoordinatorStatus.DEGRADED,
                message=f"Disk usage critical: {status.usage_percent:.1f}%",
                details=details,
            )

        return HealthCheckResult(
            healthy=True,
            status=CoordinatorStatus.RUNNING,
            message=f"{self.name} healthy, disk at {status.usage_percent:.1f}%" if status else "Running",
            details=details,
        )

    def get_status(self) -> dict[str, Any]:
        """Get daemon status for monitoring."""
        health = self.health_check()
        status = self.get_disk_status()
        return {
            "name": self.name,
            "running": self._running,
            "uptime_seconds": self.uptime_seconds,
            "config": {
                "proactive_threshold": self.config.proactive_cleanup_threshold,
                "warning_threshold": self.config.warning_threshold,
                "target_usage": self.config.target_disk_usage,
                "enable_cleanup": self.config.enable_cleanup,
                "sync_backoff_free_gb": self.config.sync_backoff_free_gb,
            },
            "disk": {
                "usage_percent": status.usage_percent if status else None,
                "free_gb": status.free_gb if status else None,
                "needs_cleanup": status.needs_cleanup if status else None,
                "sync_backoff_active": (
                    status.free_gb < self.config.sync_backoff_free_gb if status else None
                ),
            },
            "health": {
                "healthy": health.healthy,
                "status": health.status.value if hasattr(health.status, "value") else str(health.status),
                "message": health.message,
            },
            **health.details,
        }


# =============================================================================
# Singleton Access
# =============================================================================


def get_disk_space_daemon() -> DiskSpaceManagerDaemon:
    """Get the singleton DiskSpaceManagerDaemon instance."""
    return DiskSpaceManagerDaemon.get_instance()


def reset_disk_space_daemon() -> None:
    """Reset the singleton (for testing)."""
    DiskSpaceManagerDaemon.reset_instance()


# =============================================================================
# Coordinator-Specific Configuration (December 27, 2025)
# =============================================================================


@dataclass
class CoordinatorDiskConfig(DiskSpaceConfig):
    """More aggressive disk management for coordinator-only nodes.

    Coordinator nodes don't run training/selfplay, so they can:
    - Copy training files and models to remote storage before cleanup
    - Remove logs and checkpoints sooner
    - Have lower thresholds for triggering cleanup
    """

    # More aggressive thresholds for coordinators
    proactive_cleanup_threshold: int = 50  # Start earlier
    target_disk_usage: int = 40  # Clean down further
    min_free_gb: int = 100  # Keep more free space

    # Shorter retention for coordinators
    log_retention_days: int = 3
    checkpoint_retention_days: int = 7

    # Remote sync configuration
    remote_sync_enabled: bool = True
    remote_host: str = "mac-studio"
    remote_base_path: str = "/Volumes/RingRift-Data"
    sync_before_cleanup: bool = True

    # Coordinator-specific cleanup priorities
    cleanup_priorities: list[str] = field(
        default_factory=lambda: [
            "logs",  # 1. Old logs first
            "cache",  # 2. Pip/torch cache
            "synced_training",  # 3. Training data that's been synced
            "old_checkpoints",  # 4. Old checkpoints
        ]
    )

    @classmethod
    def for_coordinator(cls) -> "CoordinatorDiskConfig":
        """Create config for coordinator nodes."""
        config = cls()
        # Override from environment
        if os.environ.get("RINGRIFT_COORDINATOR_REMOTE_HOST"):
            config.remote_host = os.environ["RINGRIFT_COORDINATOR_REMOTE_HOST"]
        if os.environ.get("RINGRIFT_COORDINATOR_REMOTE_PATH"):
            config.remote_base_path = os.environ["RINGRIFT_COORDINATOR_REMOTE_PATH"]
        return config


class CoordinatorDiskManager(DiskSpaceManagerDaemon):
    """Disk manager for coordinator-only nodes with remote sync.

    December 27, 2025: Created for permanent coordinator disk management.

    Features beyond base DiskSpaceManager:
    - Copies training files, models and the model registry to remote storage (OWC)
      before cleanup, but no games
    - More aggressive cleanup thresholds
    """

    _DAEMON_NAME = "CoordinatorDiskManager"

    def __init__(self, config: CoordinatorDiskConfig | None = None):
        super().__init__(config or CoordinatorDiskConfig.for_coordinator())
        self._sync_stats: dict[str, int] = {
            "files_synced": 0,
            "bytes_synced": 0,
            "sync_errors": 0,
        }

    @property
    def config(self) -> CoordinatorDiskConfig:
        """Return coordinator daemon configuration."""
        return self._daemon_config  # type: ignore

    async def _perform_cleanup(self, status: DiskStatus) -> None:
        """Perform cleanup with remote sync first."""
        config = self.config
        if not isinstance(config, CoordinatorDiskConfig):
            return await super()._perform_cleanup(status)

        # Step 1: Sync valuable data to remote before cleanup
        if config.sync_before_cleanup and config.remote_sync_enabled:
            logger.info(f"[{self.name}] Syncing data to {config.remote_host} before cleanup")
            await self._sync_to_remote()

        # Step 2: Perform regular cleanup
        await super()._perform_cleanup(status)

        # Step 3: Additional coordinator-specific cleanup
        for priority in config.cleanup_priorities:
            if status.usage_percent <= config.target_disk_usage:
                break

            if priority == "synced_training":
                self._cleanup_synced_training()

            status = DiskStatus.from_path(str(self._root_path), config)

    async def _sync_to_remote(self) -> None:
        """Copy training files, models and the model registry to remote storage.

        Games are left out: rsync replaces a file of the same name, even if the one on
        the drive has more games. That holds for data/games and for the databases and
        JSONL files that some tools put into data/training.

        December 2025: Uses asyncio.create_subprocess_exec to avoid blocking the event loop.
        """
        config = self.config
        if not isinstance(config, CoordinatorDiskConfig):
            return

        remote_host = config.remote_host
        remote_base = config.remote_base_path

        logger.info(f"[{self.name}] Not copying games to {remote_host}: that could replace a file with more games")
        no_games = [f"--exclude=*{ending}*" for ending in (".db", ".sqlite", ".jsonl")]
        sync_dirs = [
            ("data/training", f"{remote_base}/training_data/coordinator_backup"),
            ("models", f"{remote_base}/trained_models/coordinator_backup"),
            ("data/model_registry", f"{remote_base}/model_registry"),
        ]

        for local_dir, remote_path in sync_dirs:
            local_path = self._root_path / local_dir
            if not local_path.exists():
                continue

            try:
                # Use rsync with progress for monitoring (non-blocking). Without --partial, as that
                # puts what an interrupted copy got so far in the place of the file on the drive
                proc = await asyncio.create_subprocess_exec(
                    "rsync",
                    "-avz",
                    "--progress",
                    *(no_games if local_dir == "data/training" else ()),
                    f"{local_path}/",
                    f"{remote_host}:{remote_path}/",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    stdout, stderr = await asyncio.wait_for(
                        proc.communicate(), timeout=3600.0  # 1 hour timeout
                    )
                    if proc.returncode == 0:
                        logger.info(f"Synced {local_dir} to {remote_host}:{remote_path}")
                        self._sync_stats["files_synced"] += 1
                    else:
                        stderr_text = stderr.decode()[:200] if stderr else "unknown error"
                        logger.warning(f"Sync failed for {local_dir}: {stderr_text}")
                        self._sync_stats["sync_errors"] += 1
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    logger.warning(f"Sync timed out for {local_dir}")
                    self._sync_stats["sync_errors"] += 1
            except Exception as e:
                logger.warning(f"Sync error for {local_dir}: {e}")
                self._sync_stats["sync_errors"] += 1

    def _cleanup_synced_training(self) -> int:
        """Remove training NPZ files that have been synced.

        DISABLED: NPZ files are never auto-deleted for safety.
        Training data is critical and should only be deleted manually.

        December 27, 2025: Disabled after data loss incident.
        """
        # CRITICAL: NPZ files are in COORDINATOR_PROTECTED_PATTERNS - never auto-delete on coordinator
        logger.debug("_cleanup_synced_training: Disabled for safety - NPZ files are protected on coordinator")
        return 0

    def health_check(self) -> HealthCheckResult:
        """Return health check result with coordinator-specific sync stats.

        December 27, 2025: Override to include sync statistics in health check.
        """
        result = super().health_check()
        # Add sync stats to details
        if result.details:
            result.details["sync_stats"] = self._sync_stats
            result.details["remote_host"] = (
                self.config.remote_host
                if isinstance(self.config, CoordinatorDiskConfig)
                else None
            )
            result.details["remote_sync_enabled"] = (
                self.config.remote_sync_enabled
                if isinstance(self.config, CoordinatorDiskConfig)
                else False
            )
        # Check if sync errors are too high
        if self._sync_stats.get("sync_errors", 0) > 5:
            return HealthCheckResult(
                healthy=False,
                status=CoordinatorStatus.DEGRADED,
                message=f"High sync error count: {self._sync_stats['sync_errors']}",
                details=result.details,
            )
        return result

    def get_status(self) -> dict[str, Any]:
        """Get daemon status including sync statistics."""
        status = super().get_status()
        status["sync_stats"] = self._sync_stats
        return status


# Coordinator daemon singleton


def get_coordinator_disk_daemon() -> CoordinatorDiskManager:
    """Get the singleton CoordinatorDiskManager instance."""
    return CoordinatorDiskManager.get_instance()


def reset_coordinator_disk_daemon() -> None:
    """Reset the coordinator singleton (for testing)."""
    CoordinatorDiskManager.reset_instance()
