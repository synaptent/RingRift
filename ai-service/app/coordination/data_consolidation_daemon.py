"""DataConsolidationDaemon - Consolidates scattered selfplay games into canonical databases.

This daemon solves the critical gap in the training pipeline where selfplay games
are generated across 30+ cluster nodes but never consolidated into canonical databases.

Event-Driven Flow:
    SELFPLAY_COMPLETE → DataConsolidationDaemon._on_selfplay_complete()
        ↓ (triggers consolidation for that config)
    Merge games into canonical_{board}_{n}p.db
        ↓ (deduplicate by game_id)
    CONSOLIDATION_COMPLETE → DataPipelineOrchestrator._on_consolidation_complete()
        ↓ (now safe to export from consolidated database)
    Downstream NPZ export, training, etc.

December 2025: Created as part of training data pipeline remediation.
"""

from __future__ import annotations

import asyncio
import logging
import random
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.coordination.canonical_replay_check import (
    SECONDS_PER_ROUND,
    ReplayRound,
    accept_copy,
    failing_files,
    warn_about_failing_files,
)
from app.coordination.canonical_schema import (
    CREATE_MOVES_TRIGGER,
    DROP_MOVES_TRIGGER,
    _columns,
    _connect_read_only,
    _open_read_only,
    copy_game_data,
    ensure_canonical_schema,
    find_game_not_in_canonical,
    import_version,
    read_moves,
)
from app.coordination.handler_base import HandlerBase, HealthCheckResult
from app.coordination.event_utils import make_config_key, parse_config_key
from app.coordination.event_emission_helpers import safe_emit_event
from app.coordination.health_check_helper import HealthCheckHelper
from app.coordination.contracts import CoordinatorStatus
from app.config.thresholds import SQLITE_TIMEOUT
from app.db.move_data_validator import MIN_MOVES_REQUIRED
from app.utils.file_names import is_pulled_copy
from app.utils.sqlite_utils import connect_safe

logger = logging.getLogger(__name__)

__all__ = [
    "DataConsolidationDaemon",
    "ConsolidationConfig",
    "ConsolidationStats",
    "get_consolidation_daemon",
    "reset_consolidation_daemon",
]

@dataclass
class ConsolidationConfig:
    """Configuration for the consolidation daemon."""

    # Daemon control
    enabled: bool = True
    check_interval_seconds: int = 300

    # Base paths
    data_dir: Path = field(default_factory=lambda: Path("data/games"))
    canonical_dir: Path = field(default_factory=lambda: Path("data/games"))

    # Consolidation thresholds
    min_games_for_consolidation: int = 50  # Minimum new games before consolidating

    # Database settings - use central validator's constant for consistency
    @property
    def min_moves_for_valid(self) -> int:
        """Minimum moves for a valid game (from central MoveDataValidator)."""
        return MIN_MOVES_REQUIRED

    # Note: min_moves_for_valid is now a property, default was 5
    batch_size: int = 100  # Games per batch during merge

    # Time for the replay check in one round of one config. The games left over wait for the next round
    replay_check_seconds: float = SECONDS_PER_ROUND

    # Safety
    deduplicate: bool = True  # Deduplicate by game_id
    validate_before_merge: bool = True  # Check game validity before merging

    # Concurrency (December 2025: Parallelization optimization)
    max_concurrent_consolidations: int = 3  # Max parallel config consolidations

    @classmethod
    def from_env(cls) -> "ConsolidationConfig":
        """Load configuration from environment variables."""
        import os

        return cls(
            enabled=os.getenv("RINGRIFT_CONSOLIDATION_ENABLED", "true").lower() == "true",
            check_interval_seconds=int(os.getenv("RINGRIFT_CONSOLIDATION_INTERVAL", "300")),
            data_dir=Path(os.getenv("RINGRIFT_DATA_DIR", "data/games")),
            canonical_dir=Path(os.getenv("RINGRIFT_CANONICAL_DIR", "data/games")),
            min_games_for_consolidation=int(os.getenv("RINGRIFT_CONSOLIDATION_MIN_GAMES", "50")),
            max_concurrent_consolidations=int(os.getenv("RINGRIFT_CONSOLIDATION_MAX_CONCURRENT", "3")),
        )


@dataclass
class ConsolidationStats:
    """Statistics for a consolidation operation."""
    config_key: str = ""
    source_dbs_scanned: int = 0
    games_scanned: int = 0
    games_valid: int = 0
    games_merged: int = 0
    games_duplicate: int = 0
    games_invalid: int = 0
    games_left_out: dict[str, int] = field(default_factory=dict)  # Failed the replay check, by reason
    games_waiting: int = 0  # Not checked yet. They have neither failed nor got in
    files_with_errors: int = 0  # Couldn't be read or merged. Nobody knows what is in them
    start_time: float = 0.0
    end_time: float = 0.0
    success: bool = False
    error: str | None = None

    @property
    def complete(self) -> bool:
        """Tell whether the round looked at every game."""
        return self.success and not self.games_waiting and not self.files_with_errors

    @property
    def duration_seconds(self) -> float:
        if self.end_time > 0:
            return self.end_time - self.start_time
        return time.time() - self.start_time


# All supported configurations
ALL_CONFIGS = [
    ("hex8", 2), ("hex8", 3), ("hex8", 4),
    ("square8", 2), ("square8", 3), ("square8", 4),
    ("square19", 2), ("square19", 3), ("square19", 4),
    ("hexagonal", 2), ("hexagonal", 3), ("hexagonal", 4),
]


class DataConsolidationDaemon(HandlerBase):
    """Daemon that consolidates scattered selfplay games into canonical databases.

    Subscribes to:
    - NEW_GAMES_AVAILABLE: New games generated (from selfplay)
    - SELFPLAY_COMPLETE: Selfplay batch finished

    Emits:
    - CONSOLIDATION_STARTED: Beginning consolidation for a config
    - CONSOLIDATION_COMPLETE: Consolidation finished (triggers export)
    """

    def __init__(self, config: ConsolidationConfig | None = None):
        """Initialize the consolidation daemon.

        Args:
            config: Configuration for consolidation behavior
        """
        self._daemon_config = config or ConsolidationConfig.from_env()
        super().__init__(
            name="DataConsolidationDaemon",
            config=self._daemon_config,
            cycle_interval=float(self._daemon_config.check_interval_seconds),
        )

        # State tracking
        self._pending_configs: set[str] = set()  # Configs needing consolidation
        self._last_consolidation: dict[str, float] = {}  # config_key -> timestamp
        self._stats_history: list[ConsolidationStats] = []
        self._subscribed = False

        # Lock for thread-safe operations
        self._lock = asyncio.Lock()

        # Concurrency control (December 2025: Parallelization optimization)
        self._consolidation_semaphore = asyncio.Semaphore(
            self._daemon_config.max_concurrent_consolidations
        )

    @property
    def config(self) -> ConsolidationConfig:
        """Return daemon configuration."""
        return self._daemon_config

    async def _on_start(self) -> None:
        """Called after daemon starts - subscribe to events and trigger initial scan.

        CRITICAL: The initial consolidation scan ensures that games generated
        before this daemon started are consolidated. Without this, canonical
        databases remain empty until NEW_GAMES_AVAILABLE or SELFPLAY_COMPLETE
        events arrive, which may never happen for historical data.

        Dec 30, 2025: Added eligibility check (Phase 3.5 of distributed data pipeline).
        Consolidation only runs on eligible nodes based on disk space, role, etc.
        """
        # Phase 3.5: Check eligibility before running consolidation
        if not await self._check_node_eligibility():
            logger.info("[DataConsolidationDaemon] Node not eligible for consolidation, skipping")
            return

        await self._subscribe_to_events()

        # CRITICAL: Trigger initial consolidation for all configs
        # This ensures historical data is consolidated on daemon startup
        logger.info("[DataConsolidationDaemon] Starting initial consolidation scan...")
        try:
            results = await self.trigger_all_consolidations()
            total_merged = sum(s.games_merged for s in results.values())
            logger.info(
                f"[DataConsolidationDaemon] Initial consolidation complete: "
                f"{total_merged} games merged across {len(results)} configs"
            )
        except Exception as e:
            logger.warning(f"[DataConsolidationDaemon] Initial consolidation failed: {e}")

    async def _on_stop(self) -> None:
        """Called before daemon stops - unsubscribe from events."""
        await self._unsubscribe_from_events()

    async def _run_cycle(self) -> None:
        """Run one consolidation cycle.

        This is called by BaseDaemon's _protected_loop() with proper
        error handling and interval sleeping.
        """
        # Feb 2026: Skip consolidation on coordinator nodes to prevent
        # local disk from filling with canonical_*.db files (100GB+)
        try:
            from app.config.env import env
            if not env.consolidation_enabled:
                logger.debug("Consolidation disabled on this node (coordinator mode)")
                return
        except ImportError:
            pass

        # February 2026: Block when coordinator is low on RAM/disk
        from app.utils.resource_guard import coordinator_resource_gate
        if not coordinator_resource_gate("DATA_CONSOLIDATION"):
            return

        await self._process_pending_consolidations()

    async def _subscribe_to_events(self) -> None:
        """Subscribe to relevant events."""
        if self._subscribed:
            return

        try:
            from app.coordination.event_router import subscribe
            from app.distributed.data_events import DataEventType

            # Subscribe to events that indicate new games are available
            subscribe(DataEventType.NEW_GAMES_AVAILABLE, self._on_new_games_available)
            subscribe(DataEventType.SELFPLAY_COMPLETE, self._on_selfplay_complete)

            self._subscribed = True
            logger.info("[DataConsolidationDaemon] Subscribed to NEW_GAMES_AVAILABLE, SELFPLAY_COMPLETE")

        except ImportError as e:
            logger.warning(f"[DataConsolidationDaemon] Could not subscribe to events: {e}")

    async def _unsubscribe_from_events(self) -> None:
        """Unsubscribe from events on shutdown."""
        if not self._subscribed:
            return

        try:
            from app.coordination.event_router import unsubscribe
            from app.distributed.data_events import DataEventType

            unsubscribe(DataEventType.NEW_GAMES_AVAILABLE, self._on_new_games_available)
            unsubscribe(DataEventType.SELFPLAY_COMPLETE, self._on_selfplay_complete)

            self._subscribed = False

        except Exception as e:
            logger.warning(f"[DataConsolidationDaemon] Error unsubscribing from events: {e}")

    async def _check_node_eligibility(self) -> bool:
        """Check if this node is eligible to run consolidation.

        Dec 30, 2025: Phase 3.5 of distributed data pipeline architecture.

        Eligibility is based on:
        - Node role (coordinator, gpu_training, backbone, etc.)
        - Available disk space
        - Node-specific consolidation_enabled setting

        Returns:
            True if this node should run consolidation, False otherwise
        """
        try:
            from app.coordination.consolidation_eligibility import get_eligibility_manager
            from app.config.env import env

            manager = get_eligibility_manager()
            node_id = env.node_id

            is_eligible, reason = manager.is_node_eligible(node_id)

            if is_eligible:
                logger.info(f"[DataConsolidationDaemon] Node {node_id} eligible: {reason}")
            else:
                logger.info(f"[DataConsolidationDaemon] Node {node_id} not eligible: {reason}")

            return is_eligible

        except ImportError as e:
            # ConsolidationEligibilityManager not available - allow consolidation
            logger.debug(f"[DataConsolidationDaemon] Eligibility check unavailable: {e}")
            return True
        except Exception as e:
            # Error checking eligibility - allow consolidation as fallback
            logger.warning(f"[DataConsolidationDaemon] Eligibility check error: {e}")
            return True

    def _on_new_games_available(self, event: Any) -> None:
        """Handle NEW_GAMES_AVAILABLE event.

        Payload schema (standardized December 2025):
        - new_games: int - Number of new games available (canonical key)
        - config_key: str - Configuration key (e.g., "hex8_2p")
        - host/source: str - Source of the games

        Backward-compatible aliases: games_added, games_count, count, game_count
        """
        try:
            payload = event.payload if hasattr(event, "payload") else event
            config_key = payload.get("config_key", "")
            # Read with fallback chain for backward compatibility (canonical: new_games)
            games_added = payload.get(
                "new_games",
                payload.get("games_added", payload.get("games_count", payload.get("count", 0)))
            )

            if config_key and games_added > 0:
                self._pending_configs.add(config_key)
                logger.debug(
                    f"[DataConsolidationDaemon] Queued {config_key} for consolidation "
                    f"({games_added} new games)"
                )
        except Exception as e:
            logger.debug(f"[DataConsolidationDaemon] Error handling NEW_GAMES_AVAILABLE: {e}")

    def _on_selfplay_complete(self, event: Any) -> None:
        """Handle SELFPLAY_COMPLETE event."""
        try:
            payload = event.payload if hasattr(event, "payload") else event
            config_key = payload.get("config_key", payload.get("config", ""))
            board_type = payload.get("board_type", "")
            num_players = payload.get("num_players", 0)

            if not config_key and board_type and num_players:
                config_key = make_config_key(board_type, num_players)

            if config_key:
                self._pending_configs.add(config_key)
                logger.debug(f"[DataConsolidationDaemon] Queued {config_key} for consolidation")

        except Exception as e:
            logger.debug(f"[DataConsolidationDaemon] Error handling SELFPLAY_COMPLETE: {e}")

    async def _process_pending_consolidations(self) -> None:
        """Process all pending consolidations in parallel.

        December 2025: Parallelized for 2-3x speedup on multi-config consolidation.
        Uses semaphore to limit concurrent consolidations (default: 3).
        """
        # February 2026: Block when coordinator is low on RAM/disk
        from app.utils.resource_guard import coordinator_resource_gate
        if not coordinator_resource_gate("DATA_CONSOLIDATION"):
            return

        async with self._lock:
            if not self._pending_configs:
                return

            # Copy and clear pending set
            configs_to_process = list(self._pending_configs)
            self._pending_configs.clear()

        # Filter configs that pass validation and cooldown check
        valid_configs: list[tuple[str, str, int]] = []  # (config_key, board_type, num_players)
        cooling_down: list[str] = []
        for config_key in configs_to_process:
            # Parse config key using canonical utility
            parsed = parse_config_key(config_key)
            if not parsed:
                continue
            board_type = parsed.board_type
            num_players = parsed.num_players

            # Check if enough time has passed since last consolidation
            last_time = self._last_consolidation.get(config_key, 0)
            if time.time() - last_time < 60.0:  # Minimum 1 minute between consolidations
                cooling_down.append(config_key)
                continue

            valid_configs.append((config_key, board_type, num_players))

        # Their new games still have to be consolidated, in a later cycle
        async with self._lock:
            self._pending_configs.update(cooling_down)

        if not valid_configs:
            return

        # Process configs in parallel with semaphore limiting concurrency
        async def consolidate_with_semaphore(
            config_key: str, board_type: str, num_players: int
        ) -> ConsolidationStats | None:
            """Consolidate a single config with semaphore protection."""
            async with self._consolidation_semaphore:
                try:
                    stats = await self._consolidate_config(board_type, num_players)

                    if stats.success:
                        self._last_consolidation[config_key] = time.time()
                        self._stats_history.append(stats)

                        # Keep only recent history
                        if len(self._stats_history) > 100:
                            self._stats_history = self._stats_history[-100:]

                        logger.info(
                            f"[DataConsolidationDaemon] "
                            f"{'Consolidated' if stats.complete else 'Not finished with'} {config_key}: "
                            f"{stats.games_merged} games merged, "
                            f"{stats.games_duplicate} duplicates, "
                            f"{sum(stats.games_left_out.values())} left out by the replay check, "
                            f"{stats.games_waiting} waiting for it, "
                            f"{stats.files_with_errors} files with errors, "
                            f"duration={stats.duration_seconds:.1f}s"
                        )
                    else:
                        logger.warning(
                            f"[DataConsolidationDaemon] Failed to consolidate {config_key}: {stats.error}"
                        )
                    return stats

                except Exception as e:
                    logger.error(f"[DataConsolidationDaemon] Error consolidating {config_key}: {e}")
                    return None

        # Run consolidations in parallel
        tasks = [
            consolidate_with_semaphore(config_key, board_type, num_players)
            for config_key, board_type, num_players in valid_configs
        ]

        if tasks:
            logger.debug(
                f"[DataConsolidationDaemon] Processing {len(tasks)} configs in parallel "
                f"(max concurrent: {self.config.max_concurrent_consolidations})"
            )
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _consolidate_config(
        self,
        board_type: str,
        num_players: int,
    ) -> ConsolidationStats:
        """Consolidate all games for a specific config into the canonical database.

        Args:
            board_type: Board type (hex8, square8, etc.)
            num_players: Number of players (2, 3, 4)

        Returns:
            ConsolidationStats with results
        """
        config_key = make_config_key(board_type, num_players)
        stats = ConsolidationStats(config_key=config_key, start_time=time.time())

        try:
            # Emit start event
            await self._emit_consolidation_started(config_key, board_type, num_players)

            # Find all source databases (via thread pool to avoid blocking)
            source_dbs = await asyncio.to_thread(
                self._find_source_databases, board_type, num_players
            )
            stats.source_dbs_scanned = len(source_dbs)

            if not source_dbs:
                stats.success = True
                stats.end_time = time.time()
                logger.debug(f"[DataConsolidationDaemon] No source databases found for {config_key}")
                return stats

            # Get or create canonical database (via thread pool to avoid blocking)
            canonical_db = self._get_canonical_db_path(board_type, num_players)
            await asyncio.to_thread(ensure_canonical_schema, canonical_db)

            # Get existing game IDs to avoid duplicates (via thread pool)
            existing_ids = await asyncio.to_thread(
                self._get_existing_game_ids, canonical_db
            )

            replay = ReplayRound(canonical_db, self.config.replay_check_seconds)
            not_merged: set[Path] = set()

            # Merge from each source database
            for source_db in source_dbs:
                try:
                    merge_stats = await self._merge_database(
                        source_db=source_db,
                        target_db=canonical_db,
                        board_type=board_type,
                        num_players=num_players,
                        existing_ids=existing_ids,
                        replay=replay,
                    )
                    if merge_stats.get("left_out") or merge_stats.get("waiting"):
                        not_merged.add(source_db)

                    stats.games_scanned += merge_stats.get("scanned", 0)
                    stats.games_valid += merge_stats.get("valid", 0)
                    stats.games_merged += merge_stats.get("merged", 0)
                    stats.games_duplicate += merge_stats.get("duplicate", 0)
                    stats.games_invalid += merge_stats.get("invalid", 0)

                    # Update existing_ids with newly merged games
                    existing_ids.update(merge_stats.get("new_ids", set()))

                except Exception as e:
                    logger.warning(f"[DataConsolidationDaemon] Error merging {source_db}: {e}")
                    replay.files_with_errors.add(source_db)

            stats.files_with_errors = len(replay.files_with_errors)
            stats.games_left_out = dict(replay.failed)
            stats.games_waiting = replay.waiting
            if replay.waiting:
                self._pending_configs.add(config_key)  # The next cycle goes on with them
            warn_about_failing_files()

            stats.success = True
            stats.end_time = time.time()

            # Delete an import once each of its games, of any config, is in its canonical
            # database with the same moves, result and starting position. Until then it stays,
            # also in DiskSpaceManagerDaemon.
            owc_dir = self.config.data_dir / "owc_imports"
            for source_db in source_dbs:
                try:
                    # Check if source is inside owc_imports directory (not owc_imports_backup)
                    if source_db.resolve().is_relative_to(owc_dir.resolve()):
                        if source_db in not_merged:
                            logger.info(
                                f"[DataConsolidationDaemon] Keeping {source_db.name}: "
                                f"the replay check hasn't passed all of its games"
                            )
                            continue
                        version = import_version(source_db)
                        missing = await asyncio.to_thread(
                            find_game_not_in_canonical, source_db, self._get_canonical_db_path
                        )
                        if missing is not None:
                            logger.info(
                                f"[DataConsolidationDaemon] Keeping {source_db.name}: game {missing} "
                                f"isn't in its canonical database with the same moves, result and start"
                            )
                            continue
                        if import_version(source_db) != version:
                            logger.info(
                                f"[DataConsolidationDaemon] Keeping {source_db.name}: "
                                f"it was changed while it was checked"
                            )
                            continue
                        source_db.unlink(missing_ok=True)
                        # Clean up WAL/SHM files
                        for ext in ["-wal", "-shm"]:
                            wal = source_db.with_name(source_db.name + ext)
                            wal.unlink(missing_ok=True)
                        logger.info(
                            f"[DataConsolidationDaemon] Cleaned up "
                            f"owc_imports source: {source_db.name} "
                            f"(merged={stats.games_merged}, "
                            f"dupes={stats.games_duplicate})"
                        )
                except Exception as e:
                    logger.warning(
                        f"[DataConsolidationDaemon] Could not clean up {source_db.name}: {e}"
                    )

            # Emit completion event
            await self._emit_consolidation_complete(
                config_key=config_key,
                board_type=board_type,
                num_players=num_players,
                canonical_db=str(canonical_db),
                games_merged=stats.games_merged,
                total_games=len(existing_ids),
                games_left_out=stats.games_left_out,
                games_waiting=stats.games_waiting,
                files_with_errors=stats.files_with_errors,
            )

        except Exception as e:
            stats.error = str(e)
            stats.end_time = time.time()
            logger.error(f"[DataConsolidationDaemon] Consolidation failed for {config_key}: {e}")

        return stats

    def _find_source_databases(self, board_type: str, num_players: int) -> list[Path]:
        """Find all source databases containing games for a config."""
        source_dbs: set[Path] = set()  # Use set to avoid duplicates

        # Search patterns for selfplay, gauntlet, and tournament databases
        # NOTE: owc_imports and synced are critical - they contain 176K+ games (68GB)
        # that would otherwise never reach canonical databases for training
        # Jan 2026: Added gauntlet/tournament/evaluation directories for training data integration
        search_dirs = [
            self.config.data_dir,
            self.config.data_dir / "selfplay",
            self.config.data_dir / "p2p_gpu",
            self.config.data_dir / "owc_imports",  # OWC external drive archives
            self.config.data_dir / "synced",       # P2P synced databases
            self.config.data_dir / "gauntlet",     # Gauntlet evaluation games
            self.config.data_dir / "tournament",   # Tournament games
            self.config.data_dir / "evaluation",   # Model evaluation games
        ]

        for search_dir in search_dirs:
            if not search_dir.exists():
                continue

            # Find all .db files
            for db_path in search_dir.glob("**/*.db"):
                if is_pulled_copy(db_path, self.config.data_dir):
                    continue  # The pull step checks and merges these itself

                # Skip actual canonical databases (we don't want to merge canonical into itself)
                # Only skip files that ARE canonical DBs (canonical_<board>_<n>p.db in the
                # canonical directory), not imported files that happen to have "canonical"
                # in their name (e.g., owc_imports/selfplay_repository_node_canonical_hex8_2p.db)
                if db_path.name.startswith("canonical_") and db_path.parent == self.config.canonical_dir:
                    continue

                # Resolve to absolute path for deduplication
                resolved_path = db_path.resolve()

                # Check if this DB has games for our config
                if resolved_path not in source_dbs and self._has_games_for_config(db_path, board_type, num_players):
                    source_dbs.add(resolved_path)

        sources = list(source_dbs)
        random.shuffle(sources)  # So that a file that takes up the time of a round isn't always first
        return sources

    def _has_games_for_config(self, db_path: Path, board_type: str, num_players: int) -> bool:
        """Check if a database has games for the specified config, or may have some but can't be read."""
        try:
            with _open_read_only(db_path) as conn:
                if not {"board_type", "num_players"} <= _columns(conn, "games"):
                    return False
                cursor = conn.execute("""
                    SELECT COUNT(*) FROM games
                    WHERE board_type = ? AND num_players = ?
                    LIMIT 1
                """, (board_type, num_players))
                count = cursor.fetchone()[0]
                return count > 0
        except (sqlite3.Error, OSError):
            return db_path.exists()  # The merge then fails and reports it

    def _get_canonical_db_path(self, board_type: str, num_players: int) -> Path:
        """Get the path to the canonical database for a config."""
        return self.config.canonical_dir / f"canonical_{board_type}_{num_players}p.db"

    def _get_existing_game_ids(self, db_path: Path) -> set[str]:
        """Get set of existing game IDs in a database."""
        if not db_path.exists():
            return set()

        # December 27, 2025: Use context manager to prevent connection leaks
        try:
            with connect_safe(db_path, timeout=SQLITE_TIMEOUT, row_factory=None) as conn:
                cursor = conn.execute("SELECT game_id FROM games")
                game_ids = {row[0] for row in cursor.fetchall()}
                return game_ids
        except sqlite3.Error as e:
            logger.warning(f"[DataConsolidationDaemon] Could not read game IDs from {db_path}: {e}")
            return set()

    def _merge_database_sync(
        self,
        source_db: Path,
        target_db: Path,
        board_type: str,
        num_players: int,
        existing_ids: set[str],
        replay: ReplayRound | None = None,
    ) -> dict[str, Any]:
        """Synchronous helper to merge games from source database into target.

        December 29, 2025: Extracted from async _merge_database() to run via
        asyncio.to_thread() and avoid blocking the event loop.

        Args:
            source_db: Source database path
            target_db: Target (canonical) database path
            board_type: Board type filter
            num_players: Player count filter
            existing_ids: Set of game IDs already in target
            replay: Replay check of this round

        Returns:
            Dict with merge statistics
        """
        replay = replay or ReplayRound(target_db, self.config.replay_check_seconds)
        stats = {
            "scanned": 0,
            "valid": 0,
            "merged": 0,
            "duplicate": 0,
            "invalid": 0,
            "left_out": 0,
            "waiting": 0,
            "new_ids": set(),
        }

        # December 27, 2025: Use try/finally to prevent connection leaks
        source_conn = None
        target_conn = None
        try:
            source_conn = _connect_read_only(source_db)
            source_conn.row_factory = sqlite3.Row

            # Query games for this config
            cursor = source_conn.execute("""
                SELECT * FROM games
                WHERE board_type = ? AND num_players = ?
                AND game_status IN ('completed', 'finished', 'victory')
            """, (board_type, num_players))

            # December 29, 2025: Fetch all rows first for batch move counting
            all_rows = cursor.fetchall()
            source_columns = [desc[0] for desc in cursor.description]

            # December 29, 2025: Batch pre-fetch move counts to avoid N+1 queries
            # This reduces O(n) database round trips to O(1)
            move_counts: dict[str, int] = {}
            if self.config.validate_before_merge:
                candidate_ids = [
                    row["game_id"]
                    for row in all_rows
                    if row["game_id"] not in existing_ids
                    and (row["total_moves"] or 0) >= self.config.min_moves_for_valid
                ]
                move_counts = self._batch_count_moves(source_conn, candidate_ids)

            new_rows = []
            for row in all_rows:
                stats["scanned"] += 1
                game_id = row["game_id"]

                # Skip duplicates
                if game_id in existing_ids:
                    stats["duplicate"] += 1
                    continue

                # Validate game - check both reported and actual move counts
                total_moves = row["total_moves"] or 0
                if total_moves < self.config.min_moves_for_valid:
                    stats["invalid"] += 1
                    continue

                # December 29, 2025: Use pre-fetched move counts (O(1) lookup vs O(n) queries)
                if self.config.validate_before_merge:
                    actual_moves = move_counts.get(game_id, 0)
                    if actual_moves < self.config.min_moves_for_valid:
                        logger.debug(
                            f"[DataConsolidationDaemon] Skipping {game_id}: "
                            f"actual moves ({actual_moves}) < min ({self.config.min_moves_for_valid})"
                        )
                        stats["invalid"] += 1
                        continue

                stats["valid"] += 1
                new_rows.append(row)

            # Before the canonical database is locked, as it takes long
            checked = replay.check(source_db, [row["game_id"] for row in new_rows])
            stats["left_out"] = len(checked.failed)
            stats["waiting"] = checked.waiting
            if not checked.passed:
                return stats

            target_conn = connect_safe(target_db, timeout=SQLITE_TIMEOUT, row_factory=None)

            # January 2026: Temporarily disable enforce_moves_on_insert trigger
            # The trigger requires moves to exist before game insert, but we need
            # to insert game first (FK constraint) then copy moves.
            # All in one transaction, so that a failed merge puts the trigger back.
            target_conn.execute("BEGIN")
            target_conn.execute(DROP_MOVES_TRIGGER)

            # December 29, 2025: Filter to only columns that exist in target
            # This prevents INSERT errors when source has columns target doesn't have
            target_columns = {row[1] for row in target_conn.execute("PRAGMA table_info(games)")}
            columns = [col for col in source_columns if col in target_columns]
            column_indices = [source_columns.index(col) for col in columns]
            logger.debug(f"[DataConsolidationDaemon] Using {len(columns)}/{len(source_columns)} columns")

            now = time.time()
            for row in new_rows:
                game_id = row["game_id"]
                if game_id not in checked.passed:
                    continue

                # Insert game into target
                try:
                    # December 29, 2025: Create copies for each row to avoid shared list mutation
                    # The columns list is defined once from cursor.description, but we may
                    # need to add consolidated_at. Using copies prevents the bug where
                    # len(cols) != len(values) on subsequent iterations.
                    cols = columns.copy()

                    # December 29, 2025: Extract only values for columns that exist in target
                    # Use column_indices to get values in the same order as filtered columns
                    raw_row = list(row)
                    values = [raw_row[i] for i in column_indices]

                    # Add/update consolidated_at
                    if "consolidated_at" in cols:
                        idx = cols.index("consolidated_at")
                        values[idx] = now
                    else:
                        cols.append("consolidated_at")
                        values.append(now)

                    placeholders = ",".join("?" * len(cols))
                    target_conn.execute("SAVEPOINT merge_game")
                    inserted = target_conn.execute(
                        f"INSERT INTO games ({','.join(cols)}) VALUES ({placeholders}) "
                        "ON CONFLICT (game_id) DO NOTHING",
                        values
                    )
                    if not inserted.rowcount:
                        target_conn.execute("RELEASE merge_game")
                        stats["duplicate"] += 1
                        continue

                    # Copy related tables (moves, initial_state, snapshots, players)
                    copy_game_data(source_conn, target_conn, game_id)
                    accept_copy(target_conn, game_id, checked.passed[game_id])

                    # January 2026: Post-insert validation to prevent orphan games
                    # Verify that the game has at least MIN_MOVES_REQUIRED moves
                    move_count = len(read_moves(target_conn, game_id))

                    if move_count < MIN_MOVES_REQUIRED:
                        # Remove the orphan game with everything copied for it
                        target_conn.execute("ROLLBACK TO merge_game")
                        target_conn.execute("RELEASE merge_game")
                        stats["orphans_prevented"] = stats.get("orphans_prevented", 0) + 1
                        logger.debug(
                            f"[DataConsolidationDaemon] Prevented orphan game {game_id}: "
                            f"only {move_count} moves (need {MIN_MOVES_REQUIRED})"
                        )
                        # Emit event for monitoring
                        safe_emit_event(
                            "orphan_game_prevented",
                            {
                                "game_id": game_id,
                                "move_count": move_count,
                                "min_required": MIN_MOVES_REQUIRED,
                                "source": "data_consolidation_daemon",
                            },
                            context="DataConsolidation",
                        )
                        continue  # Skip counting this as merged

                    target_conn.execute("RELEASE merge_game")
                    stats["merged"] += 1
                    stats["new_ids"].add(game_id)

                except Exception as e:  # Any error, or a part of the game would stay
                    if not target_conn.in_transaction:
                        raise  # SQLite has undone the whole transaction, not just this game
                    target_conn.execute("ROLLBACK TO merge_game")
                    target_conn.execute("RELEASE merge_game")
                    logger.warning(f"[DataConsolidationDaemon] Error inserting game {game_id}: {e}")
                    stats["invalid"] += 1

            # January 2026: Recreate the enforce_moves_on_insert trigger after consolidation
            # This maintains database integrity for other operations that insert games
            target_conn.execute(CREATE_MOVES_TRIGGER)
            target_conn.commit()

        except sqlite3.Error as e:
            logger.warning(f"[DataConsolidationDaemon] Database error during merge of {source_db}: {e}")
            replay.files_with_errors.add(source_db)
            stats["merged"] = 0
            stats["new_ids"] = set()
        finally:
            # December 27, 2025: Ensure connections are always closed
            if source_conn:
                source_conn.close()
            if target_conn:
                target_conn.close()

        return stats

    async def _merge_database(
        self,
        source_db: Path,
        target_db: Path,
        board_type: str,
        num_players: int,
        existing_ids: set[str],
        replay: ReplayRound | None = None,
    ) -> dict[str, Any]:
        """Merge games from source database into target database.

        December 29, 2025: Refactored to use asyncio.to_thread() to avoid
        blocking the event loop during SQLite operations.

        Args:
            source_db: Source database path
            target_db: Target (canonical) database path
            board_type: Board type filter
            num_players: Player count filter
            existing_ids: Set of game IDs already in target

        Returns:
            Dict with merge statistics
        """
        return await asyncio.to_thread(
            self._merge_database_sync,
            source_db,
            target_db,
            board_type,
            num_players,
            existing_ids,
            replay,
        )

    def _batch_count_moves(
        self,
        conn: sqlite3.Connection,
        game_ids: list[str],
    ) -> dict[str, int]:
        """Count actual moves for multiple games in a single query.

        December 29, 2025: Optimized batch query to replace N+1 pattern.
        Uses GROUP BY to fetch all move counts in O(1) round trips.

        Args:
            conn: SQLite connection to query
            game_ids: List of game IDs to check

        Returns:
            Dict mapping game_id -> move count (0 if not found)
        """
        if not game_ids:
            return {}

        # In chunks, as SQLite limits the number of placeholders in a query. An error is
        # for the caller: without the counts, every game would look invalid.
        counts: dict[str, int] = {}
        for start in range(0, len(game_ids), 500):
            chunk = game_ids[start : start + 500]
            placeholders = ",".join("?" * len(chunk))
            cursor = conn.execute(
                f"""SELECT game_id, COUNT(*) as move_count
                    FROM game_moves
                    WHERE game_id IN ({placeholders})
                    GROUP BY game_id""",
                chunk,
            )
            counts.update((row[0], row[1]) for row in cursor)
        return counts

    async def _emit_consolidation_started(
        self,
        config_key: str,
        board_type: str,
        num_players: int,
    ) -> None:
        """Emit CONSOLIDATION_STARTED event."""
        safe_emit_event(
            "consolidation_started",
            {
                "config_key": config_key,
                "board_type": board_type,
                "num_players": num_players,
                "timestamp": time.time(),
                "source": "data_consolidation_daemon",
            },
            context="DataConsolidation",
        )

    async def _emit_consolidation_complete(
        self,
        config_key: str,
        board_type: str,
        num_players: int,
        canonical_db: str,
        games_merged: int,
        total_games: int,
        games_left_out: dict[str, int],
        games_waiting: int,
        files_with_errors: int,
    ) -> None:
        """Emit CONSOLIDATION_COMPLETE event.

        Its "complete" is False if games still wait for the replay check, or a file couldn't be read or merged.
        """
        safe_emit_event(
            "consolidation_complete",
            {
                "config_key": config_key,
                "board_type": board_type,
                "num_players": num_players,
                "canonical_db": canonical_db,
                "games_merged": games_merged,
                "total_games": total_games,
                "games_left_out": games_left_out,
                "games_waiting": games_waiting,
                "files_with_errors": files_with_errors,
                "complete": not games_waiting and not files_with_errors,
                "timestamp": time.time(),
                "source": "data_consolidation_daemon",
            },
            context="DataConsolidation",
        )
        logger.debug(
            f"[DataConsolidationDaemon] Emitted CONSOLIDATION_COMPLETE for {config_key}: "
            f"merged={games_merged}, total={total_games}"
        )

    async def trigger_consolidation(self, config_key: str) -> ConsolidationStats | None:
        """Manually trigger consolidation for a specific config.

        Args:
            config_key: Config key (e.g., "hex8_2p")

        Returns:
            ConsolidationStats if successful, None otherwise
        """
        parsed = parse_config_key(config_key)
        if not parsed:
            return None

        return await self._consolidate_config(parsed.board_type, parsed.num_players)

    async def trigger_all_consolidations(self) -> dict[str, ConsolidationStats]:
        """Trigger consolidation for all configs.

        Returns:
            Dict mapping config_key to ConsolidationStats
        """
        results = {}

        for board_type, num_players in ALL_CONFIGS:
            config_key = make_config_key(board_type, num_players)
            stats = await self._consolidate_config(board_type, num_players)
            results[config_key] = stats

        return results

    def get_status(self) -> dict[str, Any]:
        """Get daemon status."""
        return {
            "running": self._running,
            "subscribed": self._subscribed,
            "pending_configs": list(self._pending_configs),
            "last_consolidation": dict(self._last_consolidation),
            "files_with_failing_games": failing_files(),
            "recent_stats": [
                {
                    "config_key": s.config_key,
                    "games_merged": s.games_merged,
                    "games_left_out": s.games_left_out,
                    "games_waiting": s.games_waiting,
                    "files_with_errors": s.files_with_errors,
                    "success": s.success,
                    "complete": s.complete,
                    "duration": s.duration_seconds,
                }
                for s in self._stats_history[-10:]
            ],
        }

    def health_check(self) -> HealthCheckResult:
        """Return health check result for DaemonManager integration.

        December 2025: Updated to use CoordinatorStatus enum and HandlerStats.
        """
        details = {
            "running": self._running,
            "subscribed": self._subscribed,
            "pending_count": len(self._pending_configs),
            "recent_consolidations": len(self._stats_history),
            "files_consolidated": sum(s.games_merged for s in self._stats_history),
            "last_consolidation": self._last_consolidation,
            "cycles_completed": self._stats.cycles_completed,
            "errors_count": self._stats.errors_count,
        }

        if not self._running:
            return HealthCheckResult(
                healthy=False,
                status=CoordinatorStatus.STOPPED,
                message="DataConsolidationDaemon is not running",
                details=details,
            )

        if not self._subscribed:
            return HealthCheckResult(
                healthy=False,
                status=CoordinatorStatus.DEGRADED,
                message="DataConsolidationDaemon not subscribed to events",
                details=details,
            )

        # Check error rate in recent consolidations using HealthCheckHelper
        recent = self._stats_history[-20:] if self._stats_history else []
        if recent:
            error_count = sum(1 for s in recent if not s.success)
            is_healthy, msg = HealthCheckHelper.check_error_rate(
                errors=error_count,
                cycles=len(recent),
                threshold=0.5,
            )
            if not is_healthy:
                return HealthCheckResult(
                    healthy=False,
                    status=CoordinatorStatus.DEGRADED,
                    message=f"DataConsolidationDaemon {msg}",
                    details=details,
                )

        return HealthCheckResult(
            healthy=True,
            status=CoordinatorStatus.RUNNING,
            message=f"DataConsolidationDaemon healthy ({len(self._stats_history)} consolidations)",
            details=details,
        )


def get_consolidation_daemon() -> DataConsolidationDaemon:
    """Get the singleton DataConsolidationDaemon instance."""
    return DataConsolidationDaemon.get_instance()


def reset_consolidation_daemon() -> None:
    """Reset the singleton instance (for testing)."""
    DataConsolidationDaemon.reset_instance()
