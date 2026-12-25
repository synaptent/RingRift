"""ClusterConsolidationDaemon - Pulls games from cluster nodes into canonical databases.

This daemon solves the critical gap in the training pipeline where selfplay games
are generated on 30+ cluster nodes but never reach the coordinator's canonical
databases for training.

The Problem:
    AutoSyncDaemon syncs game DBs BETWEEN cluster nodes (P2P gossip), but NOT
    to canonical databases. consolidate_selfplay.py only looks at local
    data/selfplay/p2p_hybrid/ directories, which are empty on the coordinator.

    Result: Games accumulate on cluster nodes but training starves.

The Solution:
    1. Get list of alive peers from P2P status
    2. For each peer with selfplay data, rsync their games.db to local
    3. Merge synced DBs into canonical databases using INSERT OR IGNORE
    4. Emit CONSOLIDATION_COMPLETE to trigger training pipeline

Event-Driven Flow:
    NEW_GAMES_AVAILABLE → ClusterConsolidationDaemon._on_new_games()
        ↓ (triggers priority sync from that node)
    rsync games from cluster nodes
        ↓
    Merge into canonical_{board}_{n}p.db
        ↓ (deduplicate by game_id)
    CONSOLIDATION_COMPLETE → DataPipelineOrchestrator

January 2026: Created as part of P2P & Training Loop stability improvements.
Fixes the critical handoff failure between distributed selfplay and training.
"""

from __future__ import annotations

import asyncio
import logging
import random
import os
import shutil
import socket
import sqlite3
import subprocess
import tempfile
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
    read_moves,
)
from app.coordination.handler_base import HandlerBase, HealthCheckResult
from app.coordination.contracts import CoordinatorStatus
from app.coordination.event_utils import make_config_key
from app.coordination.event_emission_helpers import safe_emit_event
from app.config.thresholds import SQLITE_TIMEOUT, SQLITE_MERGE_TIMEOUT
from app.utils.file_names import databases_below
from app.utils.sqlite_utils import connect_safe

logger = logging.getLogger(__name__)

__all__ = [
    "ClusterConsolidationDaemon",
    "ClusterConsolidationConfig",
    "get_cluster_consolidation_daemon",
    "reset_cluster_consolidation_daemon",
]

# All canonical configurations
CANONICAL_CONFIGS = [
    ("hex8", 2), ("hex8", 3), ("hex8", 4),
    ("square8", 2), ("square8", 3), ("square8", 4),
    ("square19", 2), ("square19", 3), ("square19", 4),
    ("hexagonal", 2), ("hexagonal", 3), ("hexagonal", 4),
]


@dataclass
class ClusterConsolidationConfig:
    """Configuration for the cluster consolidation daemon."""

    # Daemon control
    enabled: bool = True
    cycle_interval_seconds: int = 300  # 5 minutes default

    # Base paths
    synced_dir: Path = field(default_factory=lambda: Path("data/games/cluster_synced"))
    canonical_dir: Path = field(default_factory=lambda: Path("data/games"))

    # Sync settings
    sync_timeout_seconds: int = 120  # Per-node sync timeout
    max_concurrent_syncs: int = 1  # Feb 2026: 5 → 1 to prevent OOM
    remote_db_path: str = "ringrift/ai-service/data/games/selfplay.db"

    # Merge settings
    min_moves_for_valid: int = 5  # Minimum moves for a valid game
    batch_commit_size: int = 100  # Commit every N games
    # Time for the replay check in one round of one config. The games left over wait for the next round
    replay_check_seconds: float = SECONDS_PER_ROUND

    # Transport settings (Tailscale -> SSH -> skip)
    prefer_tailscale: bool = True
    ssh_timeout_seconds: int = 30
    ssh_connect_timeout: int = 10

    # Coordinator detection
    coordinator_only: bool = True  # Only run on coordinator nodes

    @classmethod
    def from_env(cls) -> "ClusterConsolidationConfig":
        """Load configuration from environment variables."""
        return cls(
            enabled=os.getenv("RINGRIFT_CLUSTER_CONSOLIDATION_ENABLED", "true").lower() == "true",
            cycle_interval_seconds=int(os.getenv("RINGRIFT_CLUSTER_CONSOLIDATION_INTERVAL", "300")),
            synced_dir=Path(os.getenv("RINGRIFT_CLUSTER_SYNCED_DIR", "data/games/cluster_synced")),
            canonical_dir=Path(os.getenv("RINGRIFT_CANONICAL_DIR", "data/games")),
            max_concurrent_syncs=int(os.getenv("RINGRIFT_CLUSTER_MAX_CONCURRENT_SYNCS", "1")),
            coordinator_only=os.getenv("RINGRIFT_CLUSTER_CONSOLIDATION_COORDINATOR_ONLY", "true").lower() == "true",
        )


@dataclass
class SyncStats:
    """Statistics for a sync cycle."""
    nodes_attempted: int = 0
    nodes_synced: int = 0
    nodes_failed: int = 0
    games_merged: int = 0
    games_duplicate: int = 0
    games_left_out: int = 0  # Failed the replay check
    games_waiting: int = 0  # Not checked yet. They have neither failed nor got in
    files_with_errors: int = 0  # Couldn't be read or merged. Nobody knows what is in them
    duration_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """Tell whether the cycle had no error and looked at every game that is here."""
        return not (self.games_waiting or self.files_with_errors or self.errors)


class ClusterConsolidationDaemon(HandlerBase):
    """Daemon that pulls games from cluster nodes and merges into canonical DBs.

    This is the critical missing piece that bridges distributed selfplay
    (on 30+ cluster nodes) with the training pipeline (needs canonical DBs).

    Subscribes to:
    - NEW_GAMES_AVAILABLE: Priority sync from specific node
    - DATA_SYNC_COMPLETED: Sync completed, trigger merge

    Emits:
    - CONSOLIDATION_STARTED: Beginning sync cycle
    - CONSOLIDATION_COMPLETE: Games merged (triggers training pipeline)
    """

    def __init__(self, config: ClusterConsolidationConfig | None = None):
        """Initialize the cluster consolidation daemon.

        Args:
            config: Configuration for consolidation behavior
        """
        self._daemon_config = config or ClusterConsolidationConfig.from_env()
        super().__init__(
            name="ClusterConsolidation",
            config=self._daemon_config,
            cycle_interval=float(self._daemon_config.cycle_interval_seconds),
        )

        # State tracking
        self._priority_nodes: set[str] = set()  # Nodes to sync ASAP
        self._last_sync_time: dict[str, float] = {}  # node_id -> timestamp
        self._sync_stats_history: list[SyncStats] = []
        self._subscribed = False
        self._is_coordinator: bool | None = None

        # Concurrency control
        self._sync_semaphore = asyncio.Semaphore(self._daemon_config.max_concurrent_syncs)
        self._lock = asyncio.Lock()

    @property
    def config(self) -> ClusterConsolidationConfig:
        """Return daemon configuration."""
        return self._daemon_config

    async def _on_start(self) -> None:
        """Called after daemon starts."""
        # Check if we should run (coordinator only by default)
        if self._daemon_config.coordinator_only and not self._is_coordinator_node():
            logger.info("[ClusterConsolidation] Not a coordinator node, skipping")
            self._status = CoordinatorStatus.STOPPED
            return

        # Ensure directories exist
        self._daemon_config.synced_dir.mkdir(parents=True, exist_ok=True)
        self._daemon_config.canonical_dir.mkdir(parents=True, exist_ok=True)

        await self._subscribe_to_events()

        # Initial sync on startup
        logger.info("[ClusterConsolidation] Starting initial sync cycle...")
        try:
            await self._run_sync_cycle()
        except Exception as e:
            logger.warning(f"[ClusterConsolidation] Initial sync failed: {e}")

    async def _on_stop(self) -> None:
        """Called before daemon stops."""
        await self._unsubscribe_from_events()

    async def _run_cycle(self) -> None:
        """Run one sync and merge cycle.

        Called by HandlerBase's main loop.
        """
        if self._daemon_config.coordinator_only and not self._is_coordinator_node():
            return

        # February 2026: Block when coordinator is low on RAM/disk
        from app.utils.resource_guard import coordinator_resource_gate
        if not coordinator_resource_gate("CLUSTER_CONSOLIDATION"):
            return

        await self._run_sync_cycle()

    def _is_coordinator_node(self) -> bool:
        """Check if this node is a coordinator.

        Coordinators typically have IS_COORDINATOR=true or are mac-studio/local-mac.
        """
        if self._is_coordinator is not None:
            return self._is_coordinator

        # Check environment
        is_coordinator = os.environ.get("RINGRIFT_IS_COORDINATOR", "").lower() == "true"

        # Also check common coordinator hostnames
        hostname = socket.gethostname().lower()
        coordinator_names = ("mac-studio", "local-mac", "coordinator", "macbook")
        is_coordinator = is_coordinator or any(n in hostname for n in coordinator_names)

        self._is_coordinator = is_coordinator
        return is_coordinator

    async def _subscribe_to_events(self) -> None:
        """Subscribe to relevant events."""
        if self._subscribed:
            return

        try:
            from app.coordination.event_router import subscribe
            from app.distributed.data_events import DataEventType

            subscribe(DataEventType.NEW_GAMES_AVAILABLE, self._on_new_games_available)
            subscribe(DataEventType.SELFPLAY_COMPLETE, self._on_selfplay_complete)

            self._subscribed = True
            logger.info("[ClusterConsolidation] Subscribed to events")

        except ImportError as e:
            logger.warning(f"[ClusterConsolidation] Could not subscribe to events: {e}")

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
            logger.warning(f"[ClusterConsolidation] Error unsubscribing: {e}")

    def _on_new_games_available(self, event: Any) -> None:
        """Handle NEW_GAMES_AVAILABLE event - queue priority sync."""
        try:
            payload = event.payload if hasattr(event, "payload") else event
            source_node = payload.get("source", payload.get("host", payload.get("node_id", "")))
            if source_node:
                self._priority_nodes.add(source_node)
                logger.debug(f"[ClusterConsolidation] Priority sync queued for {source_node}")
        except Exception as e:
            logger.debug(f"[ClusterConsolidation] Error handling NEW_GAMES_AVAILABLE: {e}")

    def _on_selfplay_complete(self, event: Any) -> None:
        """Handle SELFPLAY_COMPLETE event - queue priority sync."""
        try:
            payload = event.payload if hasattr(event, "payload") else event
            source_node = payload.get("node_id", payload.get("host", ""))
            if source_node:
                self._priority_nodes.add(source_node)
        except Exception as e:
            logger.debug(f"[ClusterConsolidation] Error handling SELFPLAY_COMPLETE: {e}")

    async def _run_sync_cycle(self) -> None:
        """Run a full sync cycle: get peers, sync, merge."""
        stats = SyncStats()
        start_time = time.time()

        try:
            # Get alive peers from P2P
            peers = await self._get_alive_peers()
            if not peers:
                logger.debug("[ClusterConsolidation] No alive peers found")
                return

            # Filter to nodes that have selfplay data
            sync_nodes = await self._filter_sync_candidates(peers)
            if not sync_nodes:
                logger.debug("[ClusterConsolidation] No nodes with new data to sync")
                return

            stats.nodes_attempted = len(sync_nodes)
            logger.info(f"[ClusterConsolidation] Syncing from {len(sync_nodes)} nodes")

            # Sync from each node in parallel
            sync_tasks = [
                self._sync_from_node(node_id, node_info)
                for node_id, node_info in sync_nodes.items()
            ]
            results = await asyncio.gather(*sync_tasks, return_exceptions=True)

            # Count successes/failures
            for result in results:
                if isinstance(result, Exception):
                    stats.nodes_failed += 1
                    stats.errors.append(str(result))
                elif result:
                    stats.nodes_synced += 1
                else:
                    stats.nodes_failed += 1

            # Clear priority nodes that were synced
            self._priority_nodes.clear()

            # Merge synced databases into canonical
            merge_stats = await self._merge_all_configs()
            stats.games_merged = merge_stats.get("merged", 0)
            stats.games_duplicate = merge_stats.get("duplicate", 0)
            stats.games_left_out = merge_stats.get("left_out", 0)
            stats.games_waiting = merge_stats.get("waiting", 0)
            stats.files_with_errors = len(merge_stats["files_with_errors"])
            stats.errors.extend(merge_stats["errors"])
            warn_about_failing_files()

        except Exception as e:
            logger.error(f"[ClusterConsolidation] Sync cycle error: {e}")
            stats.errors.append(str(e))

        finally:
            stats.duration_seconds = time.time() - start_time
            self._sync_stats_history.append(stats)

            # Keep only recent history
            if len(self._sync_stats_history) > 50:
                self._sync_stats_history = self._sync_stats_history[-50:]

            if stats.nodes_synced > 0 or stats.games_merged > 0:
                logger.info(
                    f"[ClusterConsolidation] Cycle {'complete' if stats.complete else 'not finished'}: "
                    f"synced {stats.nodes_synced}/{stats.nodes_attempted} nodes, "
                    f"merged {stats.games_merged} games, "
                    f"{stats.games_left_out} left out by the replay check, {stats.games_waiting} waiting for it, "
                    f"{stats.files_with_errors} files with errors, "
                    f"duration={stats.duration_seconds:.1f}s"
                )

    async def _get_alive_peers(self) -> list[dict[str, Any]]:
        """Get list of alive peers from P2P status.

        Returns:
            List of peer info dicts with node_id, host, etc.
        """
        try:
            from app.coordination.p2p_integration import get_p2p_alive_nodes

            nodes = await get_p2p_alive_nodes()
            # Convert to dicts for easier handling
            return [
                {
                    "node_id": n.node_id,
                    "host": n.host or n.node_id,
                    "provider": n.provider,
                    "has_gpu": n.has_gpu,
                }
                for n in nodes
                if n.node_id != socket.gethostname()  # Exclude self
            ]
        except ImportError as e:
            logger.debug(f"[ClusterConsolidation] P2P integration unavailable: {e}")
            return []
        except Exception as e:
            logger.warning(f"[ClusterConsolidation] Error getting peers: {e}")
            return []

    async def _filter_sync_candidates(
        self,
        peers: list[dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """Filter peers to those that should be synced.

        Priority nodes are always included. Others are included if enough time
        has passed since last sync.

        Args:
            peers: List of peer info dicts

        Returns:
            Dict of node_id -> node_info for candidates
        """
        candidates = {}
        now = time.time()
        min_interval = 60.0  # Minimum 1 minute between syncs to same node

        for peer in peers:
            node_id = peer.get("node_id", "")
            if not node_id:
                continue

            # Priority nodes always sync
            if node_id in self._priority_nodes:
                candidates[node_id] = peer
                continue

            # Others: check time since last sync
            last_sync = self._last_sync_time.get(node_id, 0)
            if now - last_sync >= min_interval:
                candidates[node_id] = peer

        return candidates

    async def _sync_from_node(
        self,
        node_id: str,
        node_info: dict[str, Any],
    ) -> bool:
        """Sync game databases from a single node.

        Uses rsync over SSH with Tailscale fallback.
        Mar 2026: Extended to sync tournament_*.db and gauntlet_*.db alongside
        selfplay.db. These contain high-quality training data that was previously
        silently lost on GPU nodes.

        Args:
            node_id: Node identifier
            node_info: Node information dict

        Returns:
            True if sync successful
        """
        async with self._sync_semaphore:
            try:
                host = await self._get_best_host(node_id, node_info)
                if not host:
                    logger.debug(f"[ClusterConsolidation] No reachable host for {node_id}")
                    return False

                ssh_user = self._get_ssh_user(node_id, node_info)
                any_success = False

                # Sync selfplay.db (original behavior)
                local_path = self._daemon_config.synced_dir / f"{node_id}_selfplay.db"
                success = await self._rsync_database(
                    host=host,
                    user=ssh_user,
                    remote_path=self._daemon_config.remote_db_path,
                    local_path=local_path,
                )
                if success:
                    any_success = True

                # Mar 2026: Also sync tournament and gauntlet DBs.
                # These are per-config files (tournament_hex8_2p.db, etc.)
                remote_games_dir = str(Path(self._daemon_config.remote_db_path).parent)
                for prefix in ("tournament", "gauntlet"):
                    for config in ("hex8_2p", "hex8_3p", "hex8_4p",
                                   "square8_2p", "square8_3p", "square8_4p",
                                   "square19_2p", "square19_3p", "square19_4p",
                                   "hexagonal_2p", "hexagonal_3p", "hexagonal_4p"):
                        db_name = f"{prefix}_{config}.db"
                        remote_path = f"{remote_games_dir}/{db_name}"
                        local_db = self._daemon_config.synced_dir / f"{node_id}_{db_name}"
                        ok = await self._rsync_database(
                            host=host,
                            user=ssh_user,
                            remote_path=remote_path,
                            local_path=local_db,
                        )
                        if ok:
                            any_success = True

                if any_success:
                    self._last_sync_time[node_id] = time.time()
                    logger.debug(f"[ClusterConsolidation] Synced from {node_id}")

                return any_success

            except Exception as e:
                logger.debug(f"[ClusterConsolidation] Sync failed for {node_id}: {e}")
                return False

    async def _get_best_host(
        self,
        node_id: str,
        node_info: dict[str, Any],
    ) -> str | None:
        """Get the best reachable host for a node.

        Tries Tailscale IP first, then SSH host, then node_id.

        Args:
            node_id: Node identifier
            node_info: Node information dict

        Returns:
            Best host string or None if unreachable
        """
        # Try to get Tailscale IP from cluster config
        try:
            from app.config.cluster_config import get_cluster_nodes

            nodes = get_cluster_nodes()
            if node_id in nodes:
                cluster_node = nodes[node_id]
                if self._daemon_config.prefer_tailscale and cluster_node.tailscale_ip:
                    return cluster_node.tailscale_ip
                if cluster_node.ssh_host:
                    return cluster_node.ssh_host
        except ImportError:
            pass

        # Fallback to node_info
        host = node_info.get("host", node_id)
        if host:
            return host

        return None

    def _get_ssh_user(self, node_id: str, node_info: dict[str, Any]) -> str:
        """Get SSH user for a node.

        Args:
            node_id: Node identifier
            node_info: Node information dict

        Returns:
            SSH username
        """
        try:
            from app.config.cluster_config import get_cluster_nodes

            nodes = get_cluster_nodes()
            if node_id in nodes:
                return nodes[node_id].ssh_user
        except ImportError:
            pass

        # Provider-based defaults
        provider = node_info.get("provider", "").lower()
        if provider in ("vast", "runpod", "vultr"):
            return "root"

        return "ubuntu"

    async def _rsync_database(
        self,
        host: str,
        user: str,
        remote_path: str,
        local_path: Path,
    ) -> bool:
        """Copy a database from a remote host. If it lacks games of the earlier copy, both stay.

        Returns:
            True if successful
        """
        from app.coordination.database_downloads import INSTALL_ERRORS, install_download

        local_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=local_path.parent, prefix=f".{local_path.name}.") as temporary:
            copy = Path(temporary, local_path.name)
            if not await self._download_database(host, user, remote_path, copy):
                return False
            try:
                await install_download(copy, local_path)
            except INSTALL_ERRORS as e:
                logger.error(f"[ClusterConsolidation] Kept {local_path}, the copy from {host} isn't stored: {e}")
                return False
        return True

    async def _download_database(
        self,
        host: str,
        user: str,
        remote_path: str,
        local_path: Path,
    ) -> bool:
        """Copy a database file from a remote host. Returns whether it is complete."""
        # Feb 2026: Memory-aware transfer - try aria2/HTTP if memory is high
        try:
            from app.coordination.rsync_command_builder import should_use_rsync, aria2_pull_file
            if not should_use_rsync():
                db_name = Path(remote_path).name
                http_url = f"http://{host}:8766/games/{db_name}"
                logger.info(
                    f"[ClusterConsolidation] Memory-aware: using aria2 for {db_name} from {host}"
                )
                success, _bytes_dl, error = await aria2_pull_file(
                    http_url=http_url,
                    local_path=local_path.parent,
                    filename=local_path.name,
                )
                if success:
                    return True
                logger.info(
                    f"[ClusterConsolidation] aria2 fallback failed ({error}), using rsync"
                )
        except ImportError:
            pass

        # Build rsync command
        ssh_opts = f"-o ConnectTimeout={self._daemon_config.ssh_connect_timeout} -o StrictHostKeyChecking=no"
        remote_spec = f"{user}@{host}:{remote_path}"

        cmd = [
            "rsync",
            "-az",  # Archive mode, compress
            "--timeout", str(self._daemon_config.ssh_timeout_seconds),
            "-e", f"ssh {ssh_opts}",
            remote_spec,
            str(local_path),
        ]

        try:
            proc = await asyncio.wait_for(
                asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                ),
                timeout=float(self._daemon_config.sync_timeout_seconds),
            )
            stdout, stderr = await proc.communicate()

            if proc.returncode == 0:
                return True

            # Check for common non-fatal errors
            stderr_str = stderr.decode() if stderr else ""
            if "No such file" in stderr_str or "does not exist" in stderr_str:
                logger.debug(f"[ClusterConsolidation] No database on {host}")
                return False

            logger.debug(f"[ClusterConsolidation] rsync to {host} failed: {stderr_str}")
            return False

        except asyncio.TimeoutError:
            logger.debug(f"[ClusterConsolidation] rsync to {host} timed out")
            return False
        except Exception as e:
            logger.debug(f"[ClusterConsolidation] rsync error: {e}")
            return False

    async def _merge_all_configs(self) -> dict[str, Any]:
        """Merge all synced databases into canonical databases.

        Uses INSERT OR IGNORE for deduplication (preserves existing data).

        Returns:
            Dict with merge statistics
        """
        stats = {"merged": 0, "duplicate": 0, "left_out": 0, "waiting": 0, "files_with_errors": set(), "errors": []}

        # Find all synced databases
        synced_dbs = databases_below(self._daemon_config.synced_dir)
        if not synced_dbs:
            return stats
        random.shuffle(synced_dbs)  # So that a file that takes up the time of a round isn't always first

        # Merge into each canonical config
        for board_type, num_players in CANONICAL_CONFIGS:
            config_key = make_config_key(board_type, num_players)
            canonical_db = self._daemon_config.canonical_dir / f"canonical_{config_key}.db"

            try:
                config_stats = await self._merge_config(
                    config_key=config_key,
                    board_type=board_type,
                    num_players=num_players,
                    synced_dbs=synced_dbs,
                    canonical_db=canonical_db,
                )
                stats["merged"] += config_stats.get("merged", 0)
                stats["duplicate"] += config_stats.get("duplicate", 0)
                stats["left_out"] += config_stats.get("left_out", 0)
                stats["waiting"] += config_stats.get("waiting", 0)
                files_with_errors = config_stats.get("files_with_errors", set())
                stats["files_with_errors"] |= files_with_errors  # The same file can fail for several configs

                if config_stats.get("merged", 0) > 0:
                    await self._emit_consolidation_complete(
                        config_key=config_key,
                        games_merged=config_stats["merged"],
                        games_waiting=config_stats.get("waiting", 0),
                        files_with_errors=len(files_with_errors),
                        canonical_db=str(canonical_db),
                    )

            except Exception as e:
                logger.warning(f"[ClusterConsolidation] Merge error for {config_key}: {e}")
                stats["errors"].append(f"{config_key}: {e}")

        return stats

    async def _merge_config(
        self,
        config_key: str,
        board_type: str,
        num_players: int,
        synced_dbs: list[Path],
        canonical_db: Path,
    ) -> dict[str, int]:
        """Merge synced databases into a single canonical database.

        Uses INSERT OR IGNORE to prevent duplicates and preserve existing data.
        CRITICAL: Never deletes existing canonical data.

        Args:
            config_key: Config identifier (e.g., "hex8_2p")
            board_type: Board type to filter
            num_players: Player count to filter
            synced_dbs: List of synced database paths
            canonical_db: Target canonical database

        Returns:
            Dict with merge statistics
        """
        # Run merge in thread pool to avoid blocking
        return await asyncio.to_thread(
            self._merge_config_sync,
            config_key,
            board_type,
            num_players,
            synced_dbs,
            canonical_db,
        )

    def _merge_config_sync(
        self,
        config_key: str,
        board_type: str,
        num_players: int,
        synced_dbs: list[Path],
        canonical_db: Path,
    ) -> dict[str, int]:
        """Synchronous merge implementation.

        IMPORTANT: Uses INSERT OR IGNORE to deduplicate by game_id.
        This pattern ensures:
        1. Existing data is NEVER deleted (see incident Jan 2, 2026)
        2. Duplicate game_ids are silently ignored
        3. Only new games are added
        """
        stats: dict[str, Any] = {"merged": 0, "duplicate": 0, "scanned": 0, "left_out": 0, "waiting": 0}

        # Ensure canonical DB has correct schema
        ensure_canonical_schema(canonical_db)

        # Get existing game IDs for fast duplicate checking
        existing_ids = self._get_existing_game_ids(canonical_db)

        # Before the canonical database is locked, as it takes long
        replay = ReplayRound(canonical_db, self._daemon_config.replay_check_seconds)
        stats["files_with_errors"] = replay.files_with_errors
        passed: dict[Path, dict[str, str]] = {}
        for source_db in synced_dbs:
            try:
                new_ids = self._find_new_games(source_db, board_type, num_players, existing_ids, stats)
                passed[source_db] = replay.check(source_db, new_ids).passed
            except Exception as e:
                logger.warning(f"[ClusterConsolidation] Nothing merged from {source_db}: {e}")
                replay.files_with_errors.add(source_db)
        stats["left_out"] = sum(replay.failed.values())
        stats["waiting"] = replay.waiting
        if not any(passed.values()):
            return stats

        target_conn = None
        try:
            target_conn = connect_safe(canonical_db, timeout=SQLITE_MERGE_TIMEOUT, row_factory=None)

            # Temporarily disable enforce_moves_on_insert inside a single transaction
            # so games can be inserted before game_moves (FK constraint) while
            # guaranteeing the trigger is restored on rollback or commit.
            target_conn.execute("BEGIN")
            target_conn.execute(DROP_MOVES_TRIGGER)

            for source_db, passed_games in passed.items():
                try:
                    source_stats = self._merge_single_db(
                        source_db=source_db,
                        target_conn=target_conn,
                        existing_ids=existing_ids,
                        passed=passed_games,
                    )
                    stats["merged"] += source_stats.get("merged", 0)
                    stats["duplicate"] += source_stats.get("duplicate", 0)

                    # Update existing_ids with new games
                    existing_ids.update(source_stats.get("new_ids", set()))
                    if source_stats.get("broke_off"):
                        replay.files_with_errors.add(source_db)

                except Exception as e:
                    if not target_conn.in_transaction:
                        raise
                    logger.warning(f"[ClusterConsolidation] Nothing more merged from {source_db}: {e}")
                    replay.files_with_errors.add(source_db)

            target_conn.execute(CREATE_MOVES_TRIGGER)
            target_conn.commit()

        except Exception as e:
            if target_conn and target_conn.in_transaction:
                target_conn.rollback()
            stats["merged"] = 0
            replay.files_with_errors.update(path for path, games in passed.items() if games)
            logger.error(f"[ClusterConsolidation] Merge failed for {config_key}: {e}")
        finally:
            if target_conn:
                target_conn.close()

        return stats

    def _find_new_games(
        self,
        source_db: Path,
        board_type: str,
        num_players: int,
        existing_ids: set[str],
        stats: dict[str, int],
    ) -> list[str]:
        """Return the finished games of a config that canonical doesn't have, and count the others in stats."""
        new_ids = []
        with _open_read_only(source_db) as source_conn:
            if not {"board_type", "num_players"} <= _columns(source_conn, "games"):
                return new_ids  # It is for something else
            for game_id, total_moves in source_conn.execute("""
                SELECT game_id, total_moves FROM games
                WHERE board_type = ? AND num_players = ?
                AND game_status IN ('completed', 'finished', 'complete', 'victory')
            """, (board_type, num_players)):
                stats["scanned"] += 1
                if game_id in existing_ids:
                    stats["duplicate"] += 1
                elif (total_moves or 0) >= self._daemon_config.min_moves_for_valid:
                    new_ids.append(game_id)
        return new_ids

    def _merge_single_db(
        self,
        source_db: Path,
        target_conn: sqlite3.Connection,
        existing_ids: set[str],
        passed: dict[str, str],
    ) -> dict[str, Any]:
        """Merge games from a single source database.

        Args:
            source_db: Source database path
            target_conn: Target database connection
            existing_ids: Set of existing game IDs
            passed: Games that passed the replay check, with the fingerprint of what was checked

        Returns:
            Dict with merge stats
        """
        stats: dict[str, Any] = {"merged": 0, "duplicate": 0, "new_ids": set()}
        if not passed:
            return stats

        source_conn = None
        try:
            source_conn = _connect_read_only(source_db)
            source_conn.row_factory = sqlite3.Row
            cursor = source_conn.execute("SELECT * FROM games LIMIT 0")

            # Get target columns and precompute column mapping before iterating
            target_cursor = target_conn.execute("PRAGMA table_info(games)")
            target_columns = {row[1] for row in target_cursor.fetchall()}
            source_cols = [desc[0] for desc in cursor.description]
            common_cols = [c for c in source_cols if c in target_columns]
            col_indices = [source_cols.index(c) for c in common_cols]
            placeholders = ",".join("?" * len(common_cols))
            min_moves_required = max(5, self._daemon_config.min_moves_for_valid)

            for game_id, fingerprint in passed.items():
                # Skip games that came with another database of this round
                if game_id in existing_ids:
                    stats["duplicate"] += 1
                    continue

                # Insert game and related rows atomically via SAVEPOINT
                try:
                    raw_row = source_conn.execute("SELECT * FROM games WHERE game_id = ?", (game_id,)).fetchone()
                    values = [raw_row[i] for i in col_indices]

                    target_conn.execute("SAVEPOINT merge_game")
                    inserted = target_conn.execute(
                        f"INSERT INTO games ({','.join(common_cols)}) VALUES ({placeholders}) "
                        "ON CONFLICT (game_id) DO NOTHING",
                        values,
                    )
                    if not inserted.rowcount:
                        target_conn.execute("RELEASE merge_game")
                        stats["duplicate"] += 1
                        continue

                    # Copy related tables
                    copy_game_data(source_conn, target_conn, game_id)
                    accept_copy(target_conn, game_id, fingerprint)

                    # January 2026: Post-insert validation to prevent orphan games
                    move_count = len(read_moves(target_conn, game_id))

                    if move_count < min_moves_required:
                        # Roll back orphan game and all related rows copied for it
                        target_conn.execute("ROLLBACK TO merge_game")
                        target_conn.execute("RELEASE merge_game")
                        stats["orphans_prevented"] = stats.get("orphans_prevented", 0) + 1
                        logger.debug(
                            f"[ClusterConsolidation] Prevented orphan game {game_id}: "
                            f"only {move_count} moves (need {min_moves_required})"
                        )
                        safe_emit_event(
                            "orphan_game_prevented",
                            {
                                "game_id": game_id,
                                "move_count": move_count,
                                "min_required": min_moves_required,
                                "source": "cluster_consolidation_daemon",
                            },
                            context="ClusterConsolidation",
                        )
                        continue  # Skip counting as merged

                    target_conn.execute("RELEASE merge_game")
                    stats["merged"] += 1
                    stats["new_ids"].add(game_id)

                except Exception as e:  # Any error, or a part of the game would stay
                    if not target_conn.in_transaction:
                        raise
                    target_conn.execute("ROLLBACK TO merge_game")
                    target_conn.execute("RELEASE merge_game")
                    logger.warning(f"[ClusterConsolidation] Left out game {game_id}: {e}")

        except sqlite3.Error as e:
            if not target_conn.in_transaction:
                raise  # SQLite has undone the whole merge, not just this database
            logger.warning(f"[ClusterConsolidation] Nothing more merged from {source_db}: {e}")
            stats["broke_off"] = True
        finally:
            if source_conn:
                source_conn.close()

        return stats

    def _get_existing_game_ids(self, db_path: Path) -> set[str]:
        """Get set of existing game IDs in a database."""
        if not db_path.exists():
            return set()

        try:
            with connect_safe(db_path, timeout=SQLITE_TIMEOUT, row_factory=None) as conn:
                cursor = conn.execute("SELECT game_id FROM games")
                return {row[0] for row in cursor.fetchall()}
        except sqlite3.Error:
            return set()

    async def _emit_consolidation_complete(
        self,
        config_key: str,
        games_merged: int,
        canonical_db: str,
        games_waiting: int = 0,
        files_with_errors: int = 0,
    ) -> None:
        """Emit CONSOLIDATION_COMPLETE event."""
        safe_emit_event(
            "consolidation_complete",
            {
                "config_key": config_key,
                "games_merged": games_merged,
                "canonical_db": canonical_db,
                "games_waiting": games_waiting,
                "files_with_errors": files_with_errors,
                "complete": not games_waiting and not files_with_errors,
                "timestamp": time.time(),
                "source": "cluster_consolidation",
            },
            context="ClusterConsolidation",
        )
        logger.debug(f"[ClusterConsolidation] Emitted CONSOLIDATION_COMPLETE for {config_key}")

    def get_status(self) -> dict[str, Any]:
        """Get daemon status."""
        recent_stats = self._sync_stats_history[-10:] if self._sync_stats_history else []
        return {
            "running": self._running,
            "subscribed": self._subscribed,
            "is_coordinator": self._is_coordinator,
            "priority_nodes": list(self._priority_nodes),
            "last_sync_times": dict(self._last_sync_time),
            "files_with_failing_games": failing_files(),
            "recent_stats": [
                {
                    "nodes_synced": s.nodes_synced,
                    "games_merged": s.games_merged,
                    "games_left_out": s.games_left_out,
                    "games_waiting": s.games_waiting,
                    "files_with_errors": s.files_with_errors,
                    "complete": s.complete,
                    "duration": s.duration_seconds,
                }
                for s in recent_stats
            ],
        }

    def health_check(self) -> HealthCheckResult:
        """Return health check result for DaemonManager integration."""
        details = {
            "running": self._running,
            "subscribed": self._subscribed,
            "is_coordinator": self._is_coordinator,
            "priority_nodes_count": len(self._priority_nodes),
            "recent_syncs": len(self._sync_stats_history),
            "total_games_merged": sum(s.games_merged for s in self._sync_stats_history),
            "cycles_completed": self._stats.cycles_completed,
            "errors_count": self._stats.errors_count,
        }

        if not self._running:
            return HealthCheckResult(
                healthy=False,
                status=CoordinatorStatus.STOPPED,
                message="ClusterConsolidationDaemon is not running",
                details=details,
            )

        # Non-coordinator nodes are expected to not run
        if self._daemon_config.coordinator_only and not self._is_coordinator:
            return HealthCheckResult(
                healthy=True,
                status=CoordinatorStatus.RUNNING,
                message="ClusterConsolidationDaemon: not coordinator (expected)",
                details=details,
            )

        if not self._subscribed:
            return HealthCheckResult(
                healthy=False,
                status=CoordinatorStatus.DEGRADED,
                message="ClusterConsolidationDaemon not subscribed to events",
                details=details,
            )

        return HealthCheckResult(
            healthy=True,
            status=CoordinatorStatus.RUNNING,
            message=f"ClusterConsolidationDaemon healthy ({len(self._sync_stats_history)} syncs)",
            details=details,
        )


# Singleton pattern
_instance: ClusterConsolidationDaemon | None = None
_instance_lock = asyncio.Lock()


def get_cluster_consolidation_daemon() -> ClusterConsolidationDaemon:
    """Get the singleton ClusterConsolidationDaemon instance."""
    global _instance
    if _instance is None:
        _instance = ClusterConsolidationDaemon()
    return _instance


def reset_cluster_consolidation_daemon() -> None:
    """Reset the singleton instance (for testing)."""
    global _instance
    _instance = None
