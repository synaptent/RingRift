"""
Elo Database Synchronization Manager

Keeps unified_elo.db consistent across all cluster nodes using multiple transport methods.
Inherits from DatabaseSyncManager for common sync functionality.

December 2025: Migrated to DatabaseSyncManager base class (~670 LOC savings).

Features:
- Multi-transport failover (Tailscale → SSH → Vast.ai SSH → HTTP)
- Circuit breakers per node (exponential backoff on failures)
- Merge-based conflict resolution (preserves all matches by game_id)
- Local WAL queue for offline sync
- Gossip-based peer discovery

Integrates with:
- P2P Orchestrator (sync after game batches)
- Training Loop (sync before/after training)
- Tournament Scripts (sync after each round)
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import shlex
import sqlite3
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from app.coordination.database_sync_manager import (
    DatabaseSyncManager,
    DatabaseSyncState,
    SyncNodeInfo,
)
from app.coordination.sync_base import CircuitBreakerConfig
from app.training import elo_match_layout
from app.training.elo_algorithms import pairwise_base_k, pairwise_results
from app.training.elo_match_layout import epoch_seconds, insert_new_matches, match_columns
from app.utils.checksum_utils import compute_string_checksum
from app.utils.file_utils import write_atomic

logger = logging.getLogger(__name__)

# Default paths
DEFAULT_DB_PATH = Path(__file__).parent.parent.parent / "data" / "unified_elo.db"
SYNC_STATE_PATH = Path(__file__).parent.parent.parent / "data" / "elo_sync_state.json"
# December 2025: Default to True - all GPU nodes should receive Elo updates
# Previously defaulted to False, causing Vast.ai nodes to miss Elo sync
ENABLE_VAST_ELO_SYNC = os.getenv("RINGRIFT_ENABLE_VAST_ELO_SYNC", "true").lower() in ("1", "true", "yes")

# Runs on another node after the source of elo_match_layout, with the matches on standard input
REMOTE_INSERT = """
import sys

db = sqlite3.connect('/root/ringrift/ai-service/data/unified_elo.db')
inserted = insert_new_matches(db.cursor(), json.load(sys.stdin))
db.commit()
print(f'Inserted {len(inserted)} matches')
"""


@dataclass
class EloManagerSyncState(DatabaseSyncState):
    """Elo-specific sync state extending DatabaseSyncState.

    Adds Elo-specific fields:
    - pending_matches: WAL for offline sync
    - sync_errors: Recent error messages
    """

    pending_matches: list[dict] = field(default_factory=list)
    sync_errors: list[str] = field(default_factory=list)

    @property
    def local_match_count(self) -> int:
        """Backward-compatible alias for local_record_count."""
        return self.local_record_count

    @local_match_count.setter
    def local_match_count(self, value: int) -> None:
        self.local_record_count = value

    @property
    def last_sync_hash(self) -> str:
        """Backward-compatible alias for local_hash."""
        return self.local_hash

    @last_sync_hash.setter
    def last_sync_hash(self, value: str) -> None:
        self.local_hash = value

    def to_dict(self) -> dict[str, Any]:
        """Serialize state to dictionary."""
        base = super().to_dict()
        base.update({
            "pending_matches": self.pending_matches,
            "sync_errors": self.sync_errors[-10:],  # Keep last 10
        })
        return base

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EloManagerSyncState:
        """Deserialize state from dictionary."""
        if not isinstance(data, dict):
            raise ValueError(
                f"EloManagerSyncState.from_dict expects a dict/mapping, got {type(data).__name__}"
            )
        return cls(
            last_sync_timestamp=data.get("last_sync_timestamp", 0.0),
            synced_nodes=set(data.get("synced_nodes", [])),
            pending_syncs=set(data.get("pending_syncs", [])),
            failed_nodes=set(data.get("failed_nodes", [])),
            sync_count=data.get("sync_count", 0),
            last_error=data.get("last_error"),
            local_record_count=data.get("local_record_count", 0),
            local_hash=data.get("local_hash", ""),
            synced_from=data.get("synced_from", ""),
            merge_conflicts=data.get("merge_conflicts", 0),
            total_syncs=data.get("total_syncs", 0),
            successful_syncs=data.get("successful_syncs", 0),
            pending_matches=list(data.get("pending_matches", [])),
            sync_errors=list(data.get("sync_errors", []))[-50:],
        )


# Backward-compatible alias
SyncState = EloManagerSyncState


# NodeInfo alias for backward compatibility
NodeInfo = SyncNodeInfo


class EloSyncManager(DatabaseSyncManager):
    """
    Manages Elo database synchronization across cluster nodes.

    Inherits from DatabaseSyncManager for common functionality:
    - Multi-transport failover
    - Circuit breakers per node
    - State persistence
    - Node discovery

    Elo-specific features:
    - Merge-based conflict resolution preserving all matches
    - Rating recalculation after merge
    - Push new matches to cluster
    - Vast.ai instance auto-discovery

    Usage:
        sync_manager = EloSyncManager(db_path=Path("data/unified_elo.db"))
        await sync_manager.initialize()

        # After playing games:
        await sync_manager.push_new_matches(new_matches)

        # Periodic sync:
        await sync_manager.sync_with_cluster()

        # Before training:
        await sync_manager.ensure_latest()
    """

    # December 2025: Hardcoded Vast instances deprecated
    # Now using dynamic discovery from distributed_hosts.yaml via discover_nodes()
    # The base class get_ready_nodes() includes all active Vast.ai nodes
    VAST_INSTANCES: dict[str, dict[str, str | int]] = {}  # Empty - use dynamic discovery

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        coordinator_host: str = "nebius-backbone-1",
        sync_interval: int = 300,
        p2p_url: str | None = None,
        enable_merge: bool = True,
    ):
        if (
            isinstance(sync_interval, bool)
            or not isinstance(sync_interval, (int, float))
            or not math.isfinite(sync_interval)
            or sync_interval <= 0
        ):
            raise ValueError(
                f"sync_interval must be a finite positive number, got {sync_interval!r}"
            )
        super().__init__(
            db_path=Path(db_path),
            state_path=SYNC_STATE_PATH,
            db_type="elo",
            coordinator_host=coordinator_host,
            sync_interval=float(sync_interval),
            p2p_url=p2p_url,
            enable_merge=enable_merge,
            circuit_breaker_config=CircuitBreakerConfig(
                failure_threshold=3,
                recovery_timeout=60.0,
            ),
        )

        # Elo-specific state
        self._elo_state = EloManagerSyncState()
        self._initialized = False
        if SYNC_STATE_PATH.exists():
            self._load_elo_state()

        # January 7, 2026: TTL tracking for failed nodes auto-recovery
        # Nodes in failed_nodes list will be removed after TTL expires
        self._failed_node_times: dict[str, float] = {}
        self._failed_node_ttl_seconds: float = 14400.0  # 4 hours default

    def _load_elo_state(self) -> None:
        """Load Elo-specific state from disk."""
        try:
            with open(SYNC_STATE_PATH) as f:
                data = json.load(f)
                self._elo_state = EloManagerSyncState.from_dict(data)
        except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError) as e:
            logger.warning(f"Failed to load Elo sync state: {e}")

    def _save_elo_state(self) -> None:
        """Save Elo-specific state to disk."""
        try:
            SYNC_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            snapshot = json.dumps(self._elo_state.to_dict(), indent=2)
            write_atomic(SYNC_STATE_PATH, snapshot, sync=True)
        except (OSError, ValueError, TypeError) as e:
            logger.warning(f"Failed to save Elo sync state: {e}")

    def _load_state(self) -> None:
        """Backward-compatible state loader for older callers/tests."""
        self._load_elo_state()

    def _save_state(self) -> None:
        """Backward-compatible state saver for older callers/tests."""
        self._save_elo_state()

    def _decay_failed_nodes(self) -> int:
        """Remove nodes from failed_nodes list after TTL expires.

        January 7, 2026: Added to prevent permanent exclusion of nodes that
        had transient failures. Without TTL decay, 96/97 nodes were stuck
        in failed_nodes list, blocking Elo sync propagation.

        Returns:
            Number of nodes recovered from failed_nodes.
        """
        now = time.time()
        recovered = []

        # Update timestamps for newly failed nodes
        for node in self._elo_state.failed_nodes:
            if node not in self._failed_node_times:
                self._failed_node_times[node] = now

        # Remove nodes that have exceeded TTL (resync timestamp on backward clock skew)
        for node in list(self._elo_state.failed_nodes):
            added_time = self._failed_node_times.get(node, now)
            age_seconds = now - added_time
            if age_seconds < 0:
                self._failed_node_times[node] = now
                continue
            if age_seconds > self._failed_node_ttl_seconds:
                recovered.append(node)
                self._elo_state.failed_nodes.discard(node)
                self._failed_node_times.pop(node, None)
                # Also sync with base class state if it exists
                if hasattr(self, "_db_state") and hasattr(self._db_state, "failed_nodes"):
                    self._db_state.failed_nodes.discard(node)

        if recovered:
            self._save_elo_state()
            logger.info(
                f"[EloSync] TTL decay recovered {len(recovered)} nodes: "
                + ", ".join(recovered[:5]) + ("..." if len(recovered) > 5 else "")
            )

        # Cleanup timestamps for nodes no longer in failed_nodes
        for node in list(self._failed_node_times.keys()):
            if node not in self._elo_state.failed_nodes:
                self._failed_node_times.pop(node, None)

        return len(recovered)

    # Backward compatibility property
    @property
    def state(self) -> EloManagerSyncState:
        """Get Elo sync state (backward compatibility)."""
        return self._elo_state

    # =========================================================================
    # DatabaseSyncManager abstract method implementations
    # =========================================================================

    def _get_remote_db_path(self) -> str:
        """Get remote database path for rsync."""
        return "~/ringrift/ai-service/data/unified_elo.db"

    def _get_remote_count_query(self) -> str:
        """Get SQL query for counting remote records."""
        return "SELECT COUNT(*) FROM match_history"

    def _update_local_stats(self) -> None:
        """Update local database statistics."""
        if not self.db_path.exists():
            return

        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM match_history")
            self._elo_state.local_record_count = cursor.fetchone()[0]
            self._db_state.local_record_count = self._elo_state.local_record_count

            # Calculate hash for change detection
            cursor.execute("SELECT COUNT(*), MAX(timestamp) FROM match_history")
            count, max_ts = cursor.fetchone()
            hash_value = compute_string_checksum(f"{count}:{max_ts}", algorithm="md5")
            self._elo_state.local_hash = hash_value
            self._db_state.local_hash = hash_value
        except (sqlite3.Error, OSError, ValueError, TypeError) as e:
            logger.warning(f"Failed to update local stats: {e}")
        finally:
            if conn is not None:
                conn.close()

    async def _merge_databases(self, remote_db_path: Path) -> bool:
        """
        Merge remote database into local, preserving all unique matches.
        Uses game_id for deduplication if available, otherwise match signature.

        After merging match_history, recalculates all elo_ratings from scratch
        to ensure win/loss conservation invariant is maintained.

        Jan 2, 2026: Wrapped blocking SQLite operations with asyncio.to_thread()
        to avoid blocking the event loop.
        """
        if not remote_db_path.exists():
            return False

        try:
            # Run blocking SQLite operations in thread pool
            inserted = await asyncio.to_thread(
                self._merge_databases_sync, remote_db_path
            )

            if inserted > 0:
                logger.info(f"Merged {inserted} new matches from remote")
                self._elo_state.merge_conflicts += inserted
            else:
                logger.debug("No new matches to merge")

            return True

        except (sqlite3.Error, OSError, ValueError, TypeError, RuntimeError) as e:
            logger.error(f"Database merge failed: {e}")
            remote_db_path.unlink(missing_ok=True)
            return False

    @staticmethod
    def _match_history_columns(conn: sqlite3.Connection) -> set[str]:
        """Return the column names of the match_history table."""
        cursor = conn.execute("PRAGMA table_info(match_history)")
        return {row[1] for row in cursor.fetchall()}

    def _detect_schema_variant(
        self,
        conn: sqlite3.Connection,
        columns: set[str] | None = None,
        warn_on_unknown: bool = True,
    ) -> dict[str, str]:
        """Detect schema variant and return column mapping to canonical names.

        Jan 5, 2026: Added to handle 3 different schema variants across cluster:
        - Local coordinator: participant_a, participant_b
        - Some remotes: model_a, model_b
        - Others: model_a_id, model_b_id

        Returns:
            Dict mapping canonical names to actual column names in this database.
            Keys: 'model_a', 'model_b' (canonical)
            Values: actual column name in this database

        Args:
            columns: The table's column names, if the caller already has them.
            warn_on_unknown: Log a warning when no known participant columns exist.
        """
        if columns is None:
            columns = self._match_history_columns(conn)

        # Map to canonical internal keys (model_a, model_b)
        if "participant_a" in columns:
            return {"model_a": "participant_a", "model_b": "participant_b"}
        elif "model_a_id" in columns:
            return {"model_a": "model_a_id", "model_b": "model_b_id"}
        elif "model_a" in columns:
            return {"model_a": "model_a", "model_b": "model_b"}
        else:
            # Fallback to participant_a/participant_b (most common)
            if warn_on_unknown:
                logger.warning(f"Unknown schema variant, columns: {columns}. Using participant_a/b fallback.")
            return {"model_a": "participant_a", "model_b": "participant_b"}

    def _merge_databases_sync(self, remote_db_path: Path) -> int:
        """Synchronous helper for database merge operations.

        Jan 2, 2026: Extracted from async _merge_databases to avoid blocking
        the event loop with SQLite operations.

        Jan 5, 2026: Added schema detection for cross-cluster compatibility.

        Jan 12, 2026: C6 fix - Added transaction with savepoint for rollback
        on partial merge failure. Prevents database corruption from partial merges.

        Returns:
            Number of new matches inserted.
        """
        # Open both databases
        local_conn = sqlite3.connect(self.db_path)
        remote_conn = sqlite3.connect(remote_db_path)

        try:
            # C6 fix: Start transaction with savepoint for rollback on failure
            local_conn.execute("BEGIN IMMEDIATE")
            local_conn.execute("SAVEPOINT merge_start")

            # Columns are matched by name, and the remote row number is never copied
            match_columns(remote_conn)
            remote_conn.row_factory = sqlite3.Row
            remote_matches = map(dict, remote_conn.execute("SELECT * FROM match_history"))
            rejected: list[dict[str, Any]] = []
            inserted = len(insert_new_matches(local_conn.cursor(), remote_matches, rejected))
            if rejected:
                logger.warning(
                    f"[EloSync] Left out {len(rejected)} match(es) with no result, players or time"
                )

            # C6 fix: Release savepoint and commit on success
            local_conn.execute("RELEASE merge_start")
            local_conn.commit()
            remote_conn.close()

            # Cleanup temp file
            remote_db_path.unlink(missing_ok=True)

            # Recalculate ratings if we inserted new matches
            # NOTE: This runs AFTER commit, so savepoint is gone — errors here
            # should not attempt rollback to merge_start
            if inserted > 0:
                try:
                    self._recalculate_ratings_from_history_sync(local_conn)
                except (sqlite3.Error, OSError, ValueError, TypeError, RuntimeError) as e:
                    logger.warning(f"[EloSync] Rating recalculation failed (matches already merged): {e}")

            local_conn.close()
            return inserted

        except Exception as e:
            # C6 fix: Rollback to savepoint on failure to prevent partial merges
            try:
                local_conn.execute("ROLLBACK TO merge_start")
                local_conn.execute("ROLLBACK")
                logger.warning(f"[EloSync] Merge rolled back due to error: {e}")
            except sqlite3.Error as rollback_error:
                logger.error(f"[EloSync] Rollback failed: {rollback_error}")
            finally:
                local_conn.close()
                remote_conn.close()
            raise

    # =========================================================================
    # Elo-specific methods
    # =========================================================================

    async def initialize(self) -> None:
        """Initialize the sync manager."""
        self._load_elo_state()

        # Checkpoint WAL before discovery to ensure database consistency
        # WAL files may contain uncommitted changes that affect node stats
        from app.coordination.wal_sync_utils import checkpoint_database

        if self.db_path.exists():
            checkpoint_database(str(self.db_path))

        await self.discover_nodes()
        if not ENABLE_VAST_ELO_SYNC:
            self.nodes = {
                name: node
                for name, node in self.nodes.items()
                if not self._is_vast_node(name, node)
            }
        # Add known Vast instances
        if ENABLE_VAST_ELO_SYNC:
            for name, info in self.VAST_INSTANCES.items():
                if name not in self.nodes:
                    self.nodes[name] = SyncNodeInfo(
                        name=name,
                        vast_ssh_host=info["host"],
                        vast_ssh_port=info["port"],
                        remote_db_path=self._get_remote_db_path(),
                    )
        else:
            logger.debug("VAST ELO sync disabled; skipping VAST instance discovery")
        self._update_local_stats()
        self._initialized = True
        logger.info(f"EloSyncManager initialized: {self._elo_state.local_record_count} local matches")

    @staticmethod
    def _is_vast_node(name: str, node: SyncNodeInfo) -> bool:
        host = (node.ssh_host or node.vast_ssh_host or "").lower()
        return name.startswith("vast-") or host.endswith("vast.ai")

    async def start_background_sync(self) -> None:
        """Start background sync loop."""
        await self.start()

    async def stop_background_sync(self) -> None:
        """Stop background sync loop."""
        await self.stop()

    async def start(self) -> None:
        """Start the Elo sync manager with bi-directional sync.

        December 30, 2025: Override to add push step after pull.
        The coordinator pushes its authoritative data to cluster nodes
        after pulling any new data from them.

        This fixes the issue where cluster nodes had stale Elo data
        because the base class only pulled (never pushed).
        """
        if self._running:
            logger.warning("EloSyncManager already running")
            return

        self._running = True
        is_coordinator = os.environ.get("RINGRIFT_IS_COORDINATOR", "").lower() in ("true", "1", "yes")

        logger.info(
            f"Starting EloSyncManager (interval={self.sync_interval}s, "
            f"is_coordinator={is_coordinator})"
        )

        while self._running:
            try:
                # Step 0: TTL decay for failed nodes (January 7, 2026)
                # Prevents permanent exclusion of nodes after transient failures
                self._decay_failed_nodes()

                # Step 1: Pull from cluster (may get new matches from training nodes)
                await self.sync_with_cluster()

                # Step 2: Push to cluster (coordinator distributes authoritative data)
                # Only coordinator pushes to avoid conflicts
                if is_coordinator:
                    await self.push_to_cluster()

            except Exception as e:  # noqa: BLE001 - keep background sync loop alive on unexpected errors
                logger.error(f"Elo sync cycle error: {e}")

            await asyncio.sleep(self.sync_interval)

    async def sync_with_cluster(self) -> bool:
        """Synchronize with cluster nodes. Returns True if any sync succeeded."""
        self._elo_state.total_syncs += 1
        results = await super().sync_with_cluster()
        success = any(results.values())
        if success:
            self._elo_state.successful_syncs += 1
            self._save_elo_state()
        return success

    async def push_to_cluster(self) -> dict[str, bool]:
        """Push local Elo database to all cluster nodes.

        December 30, 2025: Added to fix sync issue where coordinator's
        authoritative data never reached cluster nodes. The existing
        sync_with_cluster() only pulls and merges, which doesn't help
        when cluster nodes have stale/empty data.

        This method pushes the coordinator's database to all nodes,
        enabling them to make promotion decisions with up-to-date Elo ratings.

        Returns:
            Dict mapping node name to push success status
        """
        if not self._initialized:
            await self.initialize()

        results: dict[str, bool] = {}
        self._update_local_stats()

        logger.info(
            f"[EloSync] Pushing {self._elo_state.local_record_count} matches "
            f"to {len(self.nodes)} cluster nodes"
        )

        for node_name, node_info in self.nodes.items():
            # Skip nodes in circuit breaker (using base class method)
            if not self._can_sync_with_node(node_name):
                logger.debug(f"[EloSync] Skipping {node_name} (circuit open)")
                results[node_name] = False
                continue

            # Try push with failover (Tailscale → SSH → Vast SSH)
            success = await self._push_to_node(node_name, node_info)
            results[node_name] = success

            if success:
                logger.info(f"[EloSync] Successfully pushed to {node_name}")
            else:
                logger.warning(f"[EloSync] Failed to push to {node_name}")

        successful = sum(results.values())
        logger.info(f"[EloSync] Push complete: {successful}/{len(results)} nodes updated")

        return results

    async def _push_to_node(self, node_name: str, node_info: SyncNodeInfo) -> bool:
        """Push database to a single node with transport failover."""
        remote_path = node_info.remote_db_path or self._get_remote_db_path()

        # Try Tailscale first (most reliable within mesh)
        if node_info.tailscale_ip:
            try:
                success = await self._rsync_push_with_retry(
                    host=node_info.tailscale_ip,
                    remote_path=remote_path,
                    ssh_port=22,
                    verify=True,
                )
                if success:
                    return True
            except (OSError, RuntimeError, ValueError, TypeError, asyncio.TimeoutError) as e:
                logger.debug(f"[EloSync] Tailscale push to {node_name} failed: {e}")

        # Try direct SSH
        if node_info.ssh_host:
            try:
                success = await self._rsync_push_with_retry(
                    host=node_info.ssh_host,
                    remote_path=remote_path,
                    ssh_port=node_info.ssh_port,
                    verify=True,
                )
                if success:
                    return True
            except (OSError, RuntimeError, ValueError, TypeError, asyncio.TimeoutError) as e:
                logger.debug(f"[EloSync] SSH push to {node_name} failed: {e}")

        # Try Vast.ai SSH
        if node_info.vast_ssh_host and node_info.vast_ssh_port:
            vast_path = f"/workspace/ringrift/{remote_path}"
            try:
                success = await self._rsync_push_with_retry(
                    host=node_info.vast_ssh_host,
                    remote_path=vast_path,
                    ssh_port=node_info.vast_ssh_port,
                    verify=True,
                )
                if success:
                    return True
            except (OSError, RuntimeError, ValueError, TypeError, asyncio.TimeoutError) as e:
                logger.debug(f"[EloSync] Vast SSH push to {node_name} failed: {e}")

        return False

    def _recalculate_ratings_from_history_sync(self, conn: sqlite3.Connection) -> bool:
        """
        Recalculate all ELO ratings from match history (sync version).

        Jan 2, 2026: Renamed from async _recalculate_ratings_from_history to
        sync _recalculate_ratings_from_history_sync for use within asyncio.to_thread().

        Jan 27, 2026: Added support for participant_ids JSON column. Newer matches
        store participants in JSON array instead of participant_a/participant_b columns.

        This ensures win/loss conservation after merging databases.
        Replays all matches chronologically to rebuild accurate ratings.

        Older layouts: ``winner``, ``winner_id`` and ``participant_ids`` and a
        participant column pair are each optional on their own (an absent one is
        read as NULL). The layout must still carry ``board_type`` and
        ``num_players`` (they key ``elo_ratings``, where both are NOT NULL),
        ``timestamp`` (replay order), some way to name the participants and some
        way to name the winner; otherwise one warning names what is missing and
        ``elo_ratings`` is left untouched.

        Returns:
            True if ratings were rebuilt. False if the layout cannot support it
            or every row had to be skipped; ``elo_ratings`` is then unchanged.
        """
        # ELO calculation constants
        INITIAL_RATING = 1500.0
        K_FACTOR = 32.0

        # Use shared pinning logic (covers random AND heuristic baselines)
        from app.config.thresholds import get_pinned_baseline_rating

        def expected_score(rating_a: float, rating_b: float) -> float:
            exponent = (rating_b - rating_a) / 400.0
            if exponent >= 300.0:
                return 0.0
            if exponent <= -300.0:
                return 1.0
            return 1.0 / (1.0 + 10.0 ** exponent)

        cur = conn.cursor()

        logger.info("Recalculating ratings from match history...")

        # Jan 5, 2026: Detect schema variant for this database
        columns = self._match_history_columns(conn)
        schema = self._detect_schema_variant(conn, columns, warn_on_unknown=False)
        model_a_col = schema["model_a"]
        model_b_col = schema["model_b"]
        has_pair = model_a_col in columns and model_b_col in columns

        missing = [name for name in ("timestamp", "board_type", "num_players") if name not in columns]
        if not has_pair and "participant_ids" not in columns:
            missing.append("participant_ids (or a participant column pair)")
        if "winner" not in columns and "winner_id" not in columns:
            missing.append("winner (or winner_id)")
        if missing:
            logger.warning(
                "[EloSync] Cannot recalculate ratings: match_history lacks required "
                f"column(s): {', '.join(missing)}; ratings left unchanged"
            )
            return False

        # Jan 27, 2026: Also select participant_ids JSON and winner_id columns for newer matches
        # Newer matches store participants in JSON array and winner in winner_id, old columns may be NULL
        # Column names below come only from fixed literals (the variant map and
        # the tuple), never from input; an absent optional column is read as NULL.
        def select_expr(name: str) -> str:
            return name if name in columns else f"NULL AS {name}"

        pair_a = model_a_col if has_pair else "NULL AS participant_a"
        pair_b = model_b_col if has_pair else "NULL AS participant_b"
        cur.execute(f"""
            SELECT {pair_a}, {pair_b}, {select_expr("winner")}, board_type, num_players,
                   timestamp, {select_expr("participant_ids")}, {select_expr("winner_id")},
                   {select_expr("rankings")}, {select_expr("id")}
            FROM match_history
            ORDER BY timestamp
        """)
        matches = cur.fetchall()
        # SQLite sorts all TEXT timestamps after all numeric timestamps; sort by
        # unified epoch seconds so mixed EloService/EloDatabase histories replay in order.
        def _timestamp_key(item: tuple[int, tuple[Any, ...]]) -> tuple[int, float, int]:
            idx, row = item
            ts = row[5]
            if ts is None:
                return (1, 0.0, idx)
            try:
                return (0, epoch_seconds(ts), idx)
            except (TypeError, ValueError):
                return (1, 0.0, idx)

        matches = [row for _, row in sorted(enumerate(matches), key=_timestamp_key)]

        # Initialize ratings storage
        ratings = defaultdict(lambda: {
            "rating": INITIAL_RATING,
            "peak_rating": INITIAL_RATING,
            "games_played": 0,
            "wins": 0,
            "losses": 0,
            "draws": 0,
        })

        # Replay all matches
        # Jan 27, 2026: Handle both old format (participant_a/b + winner columns) and
        # new format (participant_ids JSON + winner_id + rankings)
        skipped_matches = 0
        for (
            p_a,
            p_b,
            winner,
            board_type,
            num_players,
            _ts,
            participant_ids_json,
            winner_id,
            rankings_json,
            row_id,
        ) in matches:
            if (
                not isinstance(board_type, str)
                or not board_type.strip()
                or isinstance(num_players, bool)
                or not isinstance(num_players, int)
                or num_players < 2
            ):
                skipped_matches += 1
                continue

            parsed_participants: list[Any] | None = None
            if participant_ids_json:
                try:
                    raw_participants = json.loads(participant_ids_json)
                except (ValueError, TypeError):
                    raw_participants = None
                if isinstance(raw_participants, list):
                    parsed_participants = raw_participants

            parsed_rankings: list[int | float] | None = None
            if rankings_json:
                try:
                    raw_rankings = json.loads(rankings_json)
                except (ValueError, TypeError):
                    raw_rankings = None
                if (
                    isinstance(raw_rankings, list)
                    and all(
                        not isinstance(r, bool) and isinstance(r, (int, float)) and math.isfinite(r)
                        for r in raw_rankings
                    )
                ):
                    parsed_rankings = raw_rankings

            effective_winner = winner if winner is not None else winner_id
            pairings: list[tuple[str, str, str]] = []

            if parsed_participants is not None and len(parsed_participants) >= 3:
                if (
                    all(isinstance(v, str) and v.strip() for v in parsed_participants)
                    and len(set(parsed_participants)) == len(parsed_participants)
                ):
                    if parsed_rankings is not None and len(parsed_rankings) == len(parsed_participants):
                        pairings = [
                            (pa, pb, "draw" if pw is None else pw)
                            for pa, pb, pw in pairwise_results(parsed_participants, parsed_rankings)
                        ]
                    elif effective_winner in parsed_participants:
                        pairings = [
                            (effective_winner, other, effective_winner)
                            for other in parsed_participants
                            if other != effective_winner
                        ]
                if not pairings:
                    skipped_matches += 1
                    continue
            else:
                # Only the pairwise JSON service schema (or a TEXT-id EloService row
                # in a shared database) defines a NULL winner_id as a draw. A NULL
                # legacy winner on an integer-id row may instead mean an unfinished game.
                if (p_a is None or p_b is None) and parsed_participants is not None and len(parsed_participants) == 2:
                    p_a, p_b = parsed_participants
                    if effective_winner is None and (
                        (not has_pair and "winner" not in columns) or isinstance(row_id, str)
                    ):
                        effective_winner = "draw"

                # Unified Elo DB records 2-player draws with NULL winner/winner_id and
                # equal rankings (e.g. "[0, 0]" or "[1, 1]"). Recognize explicit tied
                # rankings as a draw while still skipping unfinished NULL-winner rows.
                if (
                    effective_winner is None
                    and parsed_rankings is not None
                    and len(parsed_rankings) == 2
                    and parsed_rankings[0] == parsed_rankings[1]
                ):
                    effective_winner = "draw"

                # Validate before indexing the defaultdict. Otherwise a bad result
                # manufactures two 1500-rated players with no games.
                if (
                    not all(isinstance(v, str) and v.strip() for v in (p_a, p_b))
                    or p_a == p_b
                    or effective_winner not in (p_a, p_b, "draw")
                ):
                    skipped_matches += 1
                    continue
                pairings = [(p_a, p_b, effective_winner)]

            pair_k = pairwise_base_k(K_FACTOR, num_players)
            for pa, pb, pair_winner in pairings:
                key_a = (board_type, num_players, pa)
                key_b = (board_type, num_players, pb)

                pinned_a = get_pinned_baseline_rating(pa)
                pinned_b = get_pinned_baseline_rating(pb)

                r_a = ratings[key_a]
                r_b = ratings[key_b]

                # Apply pinned baseline ratings BEFORE computing expected_score so
                # opponents get the right Elo delta on the very first game and pinned
                # baselines never have a bogus 1500.0 peak_rating.
                if pinned_a is not None:
                    r_a["rating"] = pinned_a
                    if r_a["games_played"] == 0:
                        r_a["peak_rating"] = pinned_a
                if pinned_b is not None:
                    r_b["rating"] = pinned_b
                    if r_b["games_played"] == 0:
                        r_b["peak_rating"] = pinned_b

                # Calculate expected scores
                exp_a = expected_score(r_a["rating"], r_b["rating"])
                exp_b = 1.0 - exp_a

                # Determine actual scores
                if pair_winner == pa:
                    score_a, score_b = 1.0, 0.0
                    r_a["wins"] += 1
                    r_b["losses"] += 1
                elif pair_winner == pb:
                    score_a, score_b = 0.0, 1.0
                    r_a["losses"] += 1
                    r_b["wins"] += 1
                elif pair_winner == "draw":
                    score_a, score_b = 0.5, 0.5
                    r_a["draws"] += 1
                    r_b["draws"] += 1
                else:
                    continue

                # Update ratings (unless pinned)
                if pinned_a is None:
                    r_a["rating"] += pair_k * (score_a - exp_a)
                else:
                    r_a["rating"] = pinned_a

                if pinned_b is None:
                    r_b["rating"] += pair_k * (score_b - exp_b)
                else:
                    r_b["rating"] = pinned_b

                r_a["games_played"] += 1
                r_b["games_played"] += 1

                for entry in (r_a, r_b):
                    entry["peak_rating"] = max(entry["peak_rating"], entry["rating"])

        if not ratings:
            logger.warning(
                f"[EloSync] Ratings NOT recalculated: all {skipped_matches} matches "
                "skipped - missing participants or winner; ratings left unchanged"
            )
            return False

        # Only rebuild configurations represented by non-candidate results.
        # Candidate scores belong to a single gauntlet, not cumulative Elo.
        eligible = {key: data for key, data in ratings.items() if not key[2].startswith("candidate_")}
        skipped_candidates = len(ratings) - len(eligible)
        if not eligible:
            logger.warning("[EloSync] No eligible ratings; ratings left unchanged")
            return False

        destination = {row[1] for row in cur.execute("PRAGMA table_info(elo_ratings)")}
        keys = ["board_type", "num_players", "participant_id"]
        fields = ["rating", "games_played", "wins", "losses", "draws", "last_update"]
        if not destination.issuperset(keys + fields):
            logger.warning("[EloSync] Unsupported elo_ratings layout; ratings left unchanged")
            return False
        fields += [f for f in ("peak_rating", "rating_deviation") if f in destination]
        names = ", ".join(keys + fields)
        marks = ", ".join("?" for _ in keys + fields)
        updates = ", ".join(f"{f}=excluded.{f}" for f in fields)
        now = time.time()
        configurations = {key[:2] for key in eligible}
        cur.execute("SAVEPOINT elo_rebuild")
        try:
            # Upsert keeps harness metadata on surviving participants. Prune
            # stale entries only after all replacement rows have been written.
            for key, data in eligible.items():
                values = dict(data, last_update=now, rating_deviation=350.0)
                cur.execute(
                    f"INSERT INTO elo_ratings ({names}) VALUES ({marks}) "
                    f"ON CONFLICT(participant_id, board_type, num_players) DO UPDATE SET {updates}",
                    (*key, *(values[f] for f in fields)),
                )
            existing = cur.execute("SELECT board_type, num_players, participant_id FROM elo_ratings")
            stale = [
                tuple(row) for row in existing
                if tuple(row)[:2] in configurations and tuple(row) not in eligible
            ]
            cur.executemany(
                "DELETE FROM elo_ratings WHERE board_type=? AND num_players=? AND participant_id=?",
                stale,
            )
            cur.execute("RELEASE elo_rebuild")
        except Exception:
            cur.execute("ROLLBACK TO elo_rebuild")
            cur.execute("RELEASE elo_rebuild")
            raise
        logger.info(
            f"Recalculated {len(ratings) - skipped_candidates} ratings from {len(matches)} matches"
            + (f" ({skipped_candidates} candidate entries excluded)" if skipped_candidates else "")
            + (f" ({skipped_matches} skipped - missing participants)" if skipped_matches else "")
        )
        return True

    async def push_new_matches(self, matches: list[dict]) -> int:
        """
        Push new matches to the cluster.
        Call after playing games locally.
        Returns number of matches inserted locally.
        """
        if not matches:
            return 0

        # First, insert locally. A match has the same time on every node.
        now = time.time()
        matches = [{"timestamp": now, **match} for match in matches]
        inserted = self._insert_matches_locally(matches)
        self._update_local_stats()

        # Then push to coordinator
        coordinator = self.nodes.get(self.coordinator_host)
        if coordinator:
            try:
                await self._push_matches_to_node(coordinator, matches)
            except (OSError, RuntimeError, ValueError, TypeError, asyncio.TimeoutError) as e:
                logger.warning(f"Failed to push matches to coordinator: {e}")
                self._elo_state.sync_errors.append(f"{datetime.now().isoformat()}: {e}")
                if len(self._elo_state.sync_errors) > 50:
                    del self._elo_state.sync_errors[:-50]

        self._save_elo_state()
        return inserted

    def _insert_matches_locally(self, matches: list[dict]) -> int:
        """Insert the matches that the local database does not have yet."""
        if not self.db_path.exists():
            return 0

        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.cursor()

            now = time.time()
            inserted = insert_new_matches(cursor, [{"timestamp": now, **match} for match in matches])

            conn.commit()
            return len(inserted)
        finally:
            conn.close()

    async def _push_matches_to_node(self, node: SyncNodeInfo, matches: list[dict]) -> None:
        """Push matches to a specific node."""
        host = node.tailscale_ip or node.ssh_host
        if not host:
            return

        # Create temporary JSON file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(matches, f)
            temp_file = f.name

        try:
            layout_source = Path(elo_match_layout.__file__).read_text(encoding="utf-8")
            result = await asyncio.create_subprocess_exec(
                "ssh", "-o", "ConnectTimeout=10", host,
                f"python3 -c {shlex.quote(layout_source + REMOTE_INSERT)}",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )

            with open(temp_file, "rb") as f:
                payload_bytes = f.read()

            try:
                stdout, stderr = await asyncio.wait_for(
                    result.communicate(input=payload_bytes),
                    timeout=30,
                )
            except asyncio.TimeoutError:
                result.kill()
                await result.wait()
                raise

            if result.returncode not in (0, None):
                err_msg = stderr.decode(errors="replace").strip() if stderr else ""
                raise RuntimeError(
                    f"Remote match push to {host} failed (exit code {result.returncode}): {err_msg}"
                )

            logger.info(f"Push result: {stdout.decode(errors='replace').strip()}")
        finally:
            if os.path.exists(temp_file):
                os.unlink(temp_file)

    def get_status(self) -> dict[str, Any]:
        """Get current sync status."""
        base_status = super().get_status()
        base_status.update({
            "initialized": getattr(self, "_initialized", False),
            "local_matches": self._elo_state.local_record_count,
            "last_sync": self._elo_state.last_sync_timestamp,
            "synced_from": self._elo_state.synced_from,
            "db_hash": self._elo_state.local_hash,
            "nodes_known": len(self.nodes),
            "nodes_list": list(self.nodes.keys()),
            "nodes_details": {
                name: {
                    "tailscale_ip": node.tailscale_ip,
                    "ssh_host": node.ssh_host,
                    "http_url": node.http_url,
                }
                for name, node in list(self.nodes.items())[:10]  # Limit output
            },
            "coordinator": self.coordinator_host,
            "recent_errors": self._elo_state.sync_errors[-5:],
            "total_syncs": self._elo_state.total_syncs,
            "successful_syncs": self._elo_state.successful_syncs,
        })
        return base_status


# Singleton instance for easy access
_sync_manager: EloSyncManager | None = None
_sync_manager_lock = threading.RLock()


def get_elo_sync_manager(
    db_path: Path | None = None,
    coordinator_host: str = "nebius-backbone-1"
) -> EloSyncManager:
    """Get or create the singleton EloSyncManager instance."""
    global _sync_manager
    with _sync_manager_lock:
        if _sync_manager is None:
            _sync_manager = EloSyncManager(
                db_path=db_path or DEFAULT_DB_PATH,
                coordinator_host=coordinator_host
            )
        return _sync_manager


def reset_elo_sync_manager() -> None:
    """Reset the singleton (for testing)."""
    global _sync_manager
    with _sync_manager_lock:
        _sync_manager = None


async def sync_elo_after_games(matches: list[dict]) -> int:
    """
    Convenience function to sync after playing games.
    Call this after each batch of games.
    """
    manager = get_elo_sync_manager()
    if not manager._elo_state.local_record_count:
        await manager.initialize()
    return await manager.push_new_matches(matches)


async def ensure_elo_synced() -> bool:
    """
    Convenience function to ensure database is synced.
    Call before training or making Elo-based decisions.
    """
    manager = get_elo_sync_manager()
    if not manager._elo_state.local_record_count:
        await manager.initialize()
    return await manager.sync_with_cluster()
